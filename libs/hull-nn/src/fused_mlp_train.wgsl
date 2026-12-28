// Fused SRAM-resident micro-MLP (4 -> 32 -> 32 -> 1, 1,249 params) forward +
// analytical backward + workgroup reduction + AdamW in ONE compute dispatch.
// Zero activation VRAM tape, f16 workgroup weight cache (<= 16 KiB Core limit),
// f32 master weights & Adam moments in L2. Verified with `hull check --wgsl`.

enable f16;

struct TrainCfg {
  lr: f32,
  beta1: f32,
  beta2: f32,
  eps: f32,
  wd: f32,
  step_offset: u32,
  _pad0: u32,
  _pad1: u32,
}

// Flat parameter layout (1,249 floats):
//   W1: [0..128)    (32 x 4)
//   B1: [128..160)  (32)
//   W2: [160..1184) (32 x 32)
//   B2: [1184..1216)(32)
//   W3: [1216..1248)(32)
//   B3: [1248]      (1)
const N_PARAMS: u32 = 1249u;
const WG: u32 = 128u;

@group(0) @binding(0) var<uniform> cfg: TrainCfg;
@group(0) @binding(1) var<storage, read_write> w_master: array<f32>;
@group(0) @binding(2) var<storage, read_write> m_state: array<f32>;
@group(0) @binding(3) var<storage, read_write> v_state: array<f32>;
@group(0) @binding(4) var<storage, read_write> metrics: array<f32>; // [0]=mse_loss, [1]=step_count

// 1,249 * 2B = 2,498B f16 weights + 1,249 * 4B = 4,996B grad accum + 512B loss scratch = 8,006B (< 16 KiB!)
var<workgroup> wg_w: array<f16, 1252>;
var<workgroup> wg_g: array<atomic<i32>, 1252>;
var<workgroup> wg_loss: array<f32, 128>;

fn hash_u32(v_in: u32) -> u32 {
  var v = v_in;
  v = (v ^ (v >> 16u)) * 0x7feb352du;
  v = (v ^ (v >> 15u)) * 0x846ca68bu;
  return v ^ (v >> 16u);
}

fn rand_signed(seed: u32) -> f32 {
  return f32(hash_u32(seed) & 0x00ffffffu) * (2.0 / 16777216.0) - 1.0;
}

// Synthetic multi-frequency alpine-ridge target oracle evaluated on-the-fly in-register (0 VRAM reads!)
fn target_fn(x: vec4f) -> f32 {
  let r = sin(x.x * 2.4 + 0.3 * x.y) * cos(x.y * 1.9 - 0.4 * x.z);
  let ridge = 1.0 - abs(sin(x.z * 1.7 + x.w * 1.3));
  return 0.55 * r + 0.45 * ridge * ridge;
}

fn gelu_f32(x: f32) -> f32 {
  let c = clamp(0.79788456 * (x + 0.044715 * x * x * x), -10.0, 10.0);
  return 0.5 * x * (1.0 + tanh(c));
}

fn dgelu_f32(x: f32) -> f32 {
  let inner = clamp(0.79788456 * (x + 0.044715 * x * x * x), -10.0, 10.0);
  let t = tanh(inner);
  let sech2 = 1.0 - t * t;
  let di = 0.79788456 * (1.0 + 0.134145 * x * x);
  return 0.5 * (1.0 + t) + 0.5 * x * sech2 * di;
}

// Fixed-point atomic gradient accumulator: clamping each sample's contribution
// to [-128.0, 128.0] at scale 16384 ensures 256 * 128 * 16384 = 536,870,912 < 2^31 - 1,
// making signed 32-bit atomic wraparound mathematically impossible.
const GRAD_SCALE: f32 = 16384.0;
const INV_GRAD_SCALE: f32 = 1.0 / 16384.0;

fn accum_grad(idx: u32, val: f32) {
  let q = i32(clamp(val, -128.0, 128.0) * GRAD_SCALE);
  atomicAdd(&wg_g[idx], q);
}

@compute @workgroup_size(128, 1, 1)
fn train_step(@builtin(local_invocation_index) lid: u32) {
  let step_u = u32(metrics[1]) + 1u;

  // 1. Load f32 master weights into f16 workgroup SRAM & zero gradient accumulators
  for (var p: u32 = lid; p < N_PARAMS; p += WG) {
    wg_w[p] = f16(w_master[p]);
    atomicStore(&wg_g[p], 0);
  }
  workgroupBarrier();

  // 2. Each of 128 threads evaluates 2 fresh on-GPU oracle samples (batch = 256)
  var local_loss: f32 = 0.0;
  let inv_batch: f32 = 1.0 / 256.0;
  for (var rep: u32 = 0u; rep < 2u; rep += 1u) {
    let base_seed = (step_u * 256u + lid * 2u + rep) * 4u + cfg.step_offset * 1024u;
    let x = vec4f(
      rand_signed(base_seed + 0u),
      rand_signed(base_seed + 1u),
      rand_signed(base_seed + 2u),
      rand_signed(base_seed + 3u),
    );
    let y_ref = target_fn(x);

    // Layer 1 forward (4 -> 32)
    var h1_pre: array<f32, 32>;
    var h1: array<f32, 32>;
    for (var j: u32 = 0u; j < 32u; j += 1u) {
      let row = j * 4u;
      let pre = f32(wg_w[row + 0u]) * x.x + f32(wg_w[row + 1u]) * x.y +
                f32(wg_w[row + 2u]) * x.z + f32(wg_w[row + 3u]) * x.w +
                f32(wg_w[128u + j]);
      h1_pre[j] = pre;
      h1[j] = gelu_f32(pre);
    }

    // Layer 2 forward (32 -> 32) + Layer 3 dot (32 -> 1)
    var h2_pre: array<f32, 32>;
    var pred: f32 = f32(wg_w[1248u]);
    for (var j: u32 = 0u; j < 32u; j += 1u) {
      var s: f32 = f32(wg_w[1184u + j]);
      let row = 160u + j * 32u;
      for (var k: u32 = 0u; k < 32u; k += 1u) {
        s += f32(wg_w[row + k]) * h1[k];
      }
      h2_pre[j] = s;
      pred += f32(wg_w[1216u + j]) * (gelu_f32(s) + h1[j]);
    }

    let err = pred - y_ref;
    local_loss += 0.5 * err * err;
    let d_out = err * inv_batch;

    // Layer 3 & 2 backward
    accum_grad(1248u, d_out);
    var d_h1: array<f32, 32>;
    for (var k: u32 = 0u; k < 32u; k += 1u) {
      d_h1[k] = 0.0;
    }
    for (var j: u32 = 0u; j < 32u; j += 1u) {
      let a2 = gelu_f32(h2_pre[j]) + h1[j];
      accum_grad(1216u + j, d_out * a2);
      let d_z2 = d_out * f32(wg_w[1216u + j]);
      d_h1[j] += d_z2; // skip connection
      let d_pre2 = d_z2 * dgelu_f32(h2_pre[j]);
      accum_grad(1184u + j, d_pre2);
      let row = 160u + j * 32u;
      for (var k: u32 = 0u; k < 32u; k += 1u) {
        accum_grad(row + k, d_pre2 * h1[k]);
        d_h1[k] += d_pre2 * f32(wg_w[row + k]);
      }
    }

    // Layer 1 backward
    for (var j: u32 = 0u; j < 32u; j += 1u) {
      let d_pre1 = d_h1[j] * dgelu_f32(h1_pre[j]);
      accum_grad(128u + j, d_pre1);
      let row = j * 4u;
      accum_grad(row + 0u, d_pre1 * x.x);
      accum_grad(row + 1u, d_pre1 * x.y);
      accum_grad(row + 2u, d_pre1 * x.z);
      accum_grad(row + 3u, d_pre1 * x.w);
    }
  }

  wg_loss[lid] = local_loss * inv_batch;
  workgroupBarrier();

  // 3. Parallel loss reduction
  for (var stride: u32 = 64u; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      wg_loss[lid] += wg_loss[lid + stride];
    }
    workgroupBarrier();
  }

  // 4. Parallel AdamW parameter update across all 1,249 master weights (f32 in L2)
  let tf = f32(step_u);
  let corr1 = max(1.0 - pow(cfg.beta1, tf), 1e-7);
  let corr2 = max(1.0 - pow(cfg.beta2, tf), 1e-7);
  for (var p: u32 = lid; p < N_PARAMS; p += WG) {
    let g = f32(atomicLoad(&wg_g[p])) * INV_GRAD_SCALE;
    let m = cfg.beta1 * m_state[p] + (1.0 - cfg.beta1) * g;
    let v = cfg.beta2 * v_state[p] + (1.0 - cfg.beta2) * g * g;
    m_state[p] = m;
    v_state[p] = v;
    let m_hat = m / corr1;
    let v_hat = v / corr2;
    w_master[p] = w_master[p] * (1.0 - cfg.lr * cfg.wd) - cfg.lr * m_hat / (sqrt(v_hat) + cfg.eps);
  }

  if (lid == 0u) {
    metrics[0] = wg_loss[0];
    metrics[1] = f32(step_u);
  }
}
