// Atomic-free, SRAM-resident micro-MLP (4 -> 32 -> 32 -> 1, 1,249 params)
// fusing forward + analytical backward + disjoint exact f32 gradient reduction
// + AdamW in ONE compute dispatch.
// WG=128 = 32 samples x 4 lanes/sample (8 neurons/lane -> <=64 live scalar regs,
// 0 atomics, 0 fixed-point underflow, 14,560B <= 16 KiB SRAM, multi-WG scaling).

enable f16;

struct TrainCfg {
  lr: f32,
  beta1: f32,
  beta2: f32,
  eps: f32,
  wd: f32,
  step_offset: u32,
  num_models: u32,
  _pad1: u32,
}

const N_PARAMS: u32 = 1249u;
const WG: u32 = 128u;
const TILE_S: u32 = 32u;
const TILES: u32 = 8u; // 8 tiles x 32 samples = 256 batch

@group(0) @binding(0) var<uniform> cfg: TrainCfg;
@group(0) @binding(1) var<storage, read_write> w_master: array<f32>;
@group(0) @binding(2) var<storage, read_write> m_state: array<f32>;
@group(0) @binding(3) var<storage, read_write> v_state: array<f32>;
@group(0) @binding(4) var<storage, read_write> metrics: array<f32>; // [wid*2 + 0]=mse_loss, [wid*2 + 1]=step_count

// 16B-aligned workgroup SRAM:
//   2512 + 5008 + 2048 + 2048 + 2048 + 256 + 128 + 512 = 14,560B (<= 16,384B Core limit)
var<workgroup> wg_w: array<f16, 1252>;
var<workgroup> wg_g: array<f32, 1252>;
var<workgroup> wg_h1: array<f16, 1024>;   // [32 samples x 32 hidden]
var<workgroup> wg_dp2: array<f16, 1024>;  // [32 samples x 32 d_pre2]
var<workgroup> wg_buf: array<f16, 1024>;  // reused: a2 (phase 1) -> d_pre1 (phase 2)
var<workgroup> wg_x: array<vec4h, 32>;
var<workgroup> wg_dout: array<f32, 32>;
var<workgroup> wg_part: array<f32, 128>;  // reused: pred quad-sum -> final loss reduction

fn hash_u32(v_in: u32) -> u32 {
  var v = v_in;
  v = (v ^ (v >> 16u)) * 0x7feb352du;
  v = (v ^ (v >> 15u)) * 0x846ca68bu;
  return v ^ (v >> 16u);
}

fn rand_signed(seed: u32) -> f32 {
  return f32(hash_u32(seed) & 0x00ffffffu) * (2.0 / 16777216.0) - 1.0;
}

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

@compute @workgroup_size(128, 1, 1)
fn train_step(
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wgid: vec3u,
) {
  let wid = wgid.x;
  let p_base = wid * N_PARAMS;
  let m_base = wid * 2u;
  let step_u = u32(metrics[m_base + 1u]) + 1u;

  for (var p: u32 = lid; p < N_PARAMS; p += WG) {
    wg_w[p] = f16(w_master[p_base + p]);
    wg_g[p] = 0.0;
  }
  workgroupBarrier();

  let sid = lid >> 2u;        // sample index within tile [0..31]
  let lane = lid & 3u;        // neuron quarter [0..3]
  let j0 = lane * 8u;         // 8 neurons owned per lane
  let s_off = sid * 32u;
  let inv_batch: f32 = 1.0 / 256.0;
  let stride_m = max(cfg.num_models, 1u);
  let batch_seq = (step_u + cfg.step_offset) * stride_m + wid;
  var local_loss: f32 = 0.0;

  for (var tile: u32 = 0u; tile < TILES; tile += 1u) {
    let base_seed = (batch_seq * 256u + tile * TILE_S + sid) * 4u;
    let x = vec4f(
      rand_signed(base_seed + 0u),
      rand_signed(base_seed + 1u),
      rand_signed(base_seed + 2u),
      rand_signed(base_seed + 3u),
    );
    if (lane == 0u) {
      wg_x[sid] = vec4h(x);
    }

    // Layer 1 forward: 8 neurons per lane (only 8 f32 regs!)
    var h1_pre: array<f32, 8>;
    for (var o: u32 = 0u; o < 8u; o += 1u) {
      let j = j0 + o;
      let row = j * 4u;
      let pre = f32(wg_w[row + 0u]) * x.x + f32(wg_w[row + 1u]) * x.y +
                f32(wg_w[row + 2u]) * x.z + f32(wg_w[row + 3u]) * x.w +
                f32(wg_w[128u + j]);
      h1_pre[o] = pre;
      wg_h1[s_off + j] = f16(gelu_f32(pre));
    }
    workgroupBarrier();

    // Layer 2 forward + Layer 3 partial dot: 8 neurons per lane
    var h2_pre: array<f32, 8>;
    var pred_part: f32 = 0.0;
    for (var o: u32 = 0u; o < 8u; o += 1u) {
      let j = j0 + o;
      var s: f32 = f32(wg_w[1184u + j]);
      let row = 160u + j * 32u;
      for (var k: u32 = 0u; k < 32u; k += 1u) {
        s += f32(wg_w[row + k]) * f32(wg_h1[s_off + k]);
      }
      h2_pre[o] = s;
      let a2 = gelu_f32(s) + f32(wg_h1[s_off + j]);
      wg_buf[s_off + j] = f16(a2);
      pred_part += f32(wg_w[1216u + j]) * a2;
    }
    wg_part[lid] = pred_part;
    workgroupBarrier();

    let q_base = sid * 4u;
    let pred = f32(wg_w[1248u]) + wg_part[q_base] + wg_part[q_base + 1u] + wg_part[q_base + 2u] + wg_part[q_base + 3u];
    let err = pred - target_fn(x);
    if (lane == 0u) {
      local_loss += 0.5 * err * err;
      wg_dout[sid] = err;
    }

    // Layer 2 local gradient: 8 neurons per lane
    for (var o: u32 = 0u; o < 8u; o += 1u) {
      let j = j0 + o;
      wg_dp2[s_off + j] = f16(err * f32(wg_w[1216u + j]) * dgelu_f32(h2_pre[o]));
    }
    workgroupBarrier();

    // Disjoint exact f32 reduction across all 128 threads:
    // Each thread owns 8 contiguous W2 entries (j = sid, k = j0..j0+7)
    let w2_row = 160u + sid * 32u + j0;
    for (var o: u32 = 0u; o < 8u; o += 1u) {
      let k = j0 + o;
      var gw2: f32 = 0.0;
      for (var s: u32 = 0u; s < TILE_S; s += 1u) {
        let so = s * 32u;
        gw2 += f32(wg_dp2[so + sid]) * f32(wg_h1[so + k]);
      }
      wg_g[w2_row + o] += gw2;
    }
    if (lane == 0u) {
      var gw3: f32 = 0.0;
      var gb2: f32 = 0.0;
      for (var s: u32 = 0u; s < TILE_S; s += 1u) {
        let so = s * 32u;
        gw3 += wg_dout[s] * f32(wg_buf[so + sid]);
        gb2 += f32(wg_dp2[so + sid]);
      }
      wg_g[1216u + sid] += gw3;
      wg_g[1184u + sid] += gb2;
      if (sid == 0u) {
        var gb3: f32 = 0.0;
        for (var s: u32 = 0u; s < TILE_S; s += 1u) {
          gb3 += wg_dout[s];
        }
        wg_g[1248u] += gb3;
      }
    }
    workgroupBarrier();

    // Layer 1 backward: 8 neurons per lane -> reuse wg_buf[s_off + k]
    for (var o: u32 = 0u; o < 8u; o += 1u) {
      let k = j0 + o;
      var dh1: f32 = err * f32(wg_w[1216u + k]);
      for (var j: u32 = 0u; j < 32u; j += 1u) {
        dh1 += f32(wg_dp2[s_off + j]) * f32(wg_w[160u + j * 32u + k]);
      }
      wg_buf[s_off + k] = f16(dh1 * dgelu_f32(h1_pre[o]));
    }
    workgroupBarrier();

    // Disjoint f32 reduction for W1 (128 weights = 1 per thread!) and B1 (32 weights)
    {
      var gw1: f32 = 0.0;
      for (var s: u32 = 0u; s < TILE_S; s += 1u) {
        let dp1 = f32(wg_buf[s * 32u + sid]);
        let sx = vec4f(wg_x[s]);
        gw1 += dp1 * sx[lane];
      }
      wg_g[sid * 4u + lane] += gw1;
    }
    if (lane == 0u) {
      var gb1: f32 = 0.0;
      for (var s: u32 = 0u; s < TILE_S; s += 1u) {
        gb1 += f32(wg_buf[s * 32u + sid]);
      }
      wg_g[128u + sid] += gb1;
    }
    workgroupBarrier();
  }

  // Parallel loss reduction across 128 threads (only lane==0 threads have nonzero loss)
  wg_part[lid] = local_loss * inv_batch;
  workgroupBarrier();
  for (var stride: u32 = 64u; stride > 0u; stride >>= 1u) {
    if (lid < stride) {
      wg_part[lid] += wg_part[lid + stride];
    }
    workgroupBarrier();
  }

  // Parallel AdamW update over exact f32 gradients (single inv_batch scale)
  let tf = f32(step_u);
  let corr1 = max(1.0 - pow(cfg.beta1, tf), 1e-7);
  let corr2 = max(1.0 - pow(cfg.beta2, tf), 1e-7);
  for (var p: u32 = lid; p < N_PARAMS; p += WG) {
    let idx = p_base + p;
    let g = wg_g[p] * inv_batch;
    let m = cfg.beta1 * m_state[idx] + (1.0 - cfg.beta1) * g;
    let v = cfg.beta2 * v_state[idx] + (1.0 - cfg.beta2) * g * g;
    m_state[idx] = m;
    v_state[idx] = v;
    let m_hat = m / corr1;
    let v_hat = v / corr2;
    w_master[idx] = w_master[idx] * (1.0 - cfg.lr * cfg.wd) - cfg.lr * m_hat / (sqrt(v_hat) + cfg.eps);
  }

  if (lid == 0u) {
    metrics[m_base + 0u] = wg_part[0];
    metrics[m_base + 1u] = f32(step_u);
  }
}
