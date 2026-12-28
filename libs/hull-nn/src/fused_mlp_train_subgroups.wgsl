// Subgroup-accelerated variant of `fused_mlp_train.wgsl`
// (`enable f16; enable subgroups;`). Keeps `lid`-indexed threadgroup tiles
// invariant to WGSL §15.5 invocation-to-subgroup mapping, and uses
// `subgroupAdd` + disjoint `wg_sg_counter` slots for final loss reduction.

enable f16;
enable subgroups;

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
const TILES: u32 = 8u;

@group(0) @binding(0) var<uniform> cfg: TrainCfg;
@group(0) @binding(1) var<storage, read_write> w_master: array<f32>;
@group(0) @binding(2) var<storage, read_write> m_state: array<f32>;
@group(0) @binding(3) var<storage, read_write> v_state: array<f32>;
@group(0) @binding(4) var<storage, read_write> metrics: array<f32>;

// 16B-aligned workgroup SRAM: 14,576B (<= 16,384B Core limit)
var<workgroup> wg_w: array<f16, 1252>;
var<workgroup> wg_g: array<f32, 1252>;
var<workgroup> wg_h1: array<f16, 1024>;
var<workgroup> wg_dp2: array<f16, 1024>;
var<workgroup> wg_buf: array<f16, 1024>;
var<workgroup> wg_x: array<vec4h, 32>;
var<workgroup> wg_dout: array<f32, 32>;
var<workgroup> wg_part: array<f32, 128>; // reused: pred quad-sum -> subgroup loss slots [0..31]
var<workgroup> wg_sg_counter: atomic<u32>;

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

  if (lid == 0u) {
    atomicStore(&wg_sg_counter, 0u);
  }
  for (var p: u32 = lid; p < N_PARAMS; p += WG) {
    wg_w[p] = f16(w_master[p_base + p]);
    wg_g[p] = 0.0;
  }
  workgroupBarrier();

  let sid = lid >> 2u;
  let lane = lid & 3u;
  let j0 = lane * 8u;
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

    for (var o: u32 = 0u; o < 8u; o += 1u) {
      let j = j0 + o;
      wg_dp2[s_off + j] = f16(err * f32(wg_w[1216u + j]) * dgelu_f32(h2_pre[o]));
    }
    workgroupBarrier();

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

    for (var o: u32 = 0u; o < 8u; o += 1u) {
      let k = j0 + o;
      var dh1: f32 = err * f32(wg_w[1216u + k]);
      for (var j: u32 = 0u; j < 32u; j += 1u) {
        dh1 += f32(wg_dp2[s_off + j]) * f32(wg_w[160u + j * 32u + k]);
      }
      wg_buf[s_off + k] = f16(dh1 * dgelu_f32(h1_pre[o]));
    }
    workgroupBarrier();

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

  // WGSL §15.5-sound subgroup loss reduction: independent of lid-to-subgroup mapping
  // and handles arbitrary/incomplete subgroups via `subgroupElect()`.
  let sg_sum = subgroupAdd(local_loss * inv_batch);
  if (subgroupElect()) {
    let slot = atomicAdd(&wg_sg_counter, 1u);
    wg_part[slot] = sg_sum;
  }
  workgroupBarrier();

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
    let n_sgs = atomicLoad(&wg_sg_counter);
    var total_loss: f32 = 0.0;
    for (var s: u32 = 0u; s < n_sgs; s += 1u) {
      total_loss += wg_part[s];
    }
    metrics[m_base + 0u] = total_loss;
    metrics[m_base + 1u] = f32(step_u);
  }
}
