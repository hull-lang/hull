// Low-M latency-optimized (WG=256, TILE_S=64, TILES=4) vectorized vec4<f16>
// SRAM-resident micro-MLP trainer (4 -> 32 -> 32 -> 1, 1,249 params).
// Zero wg_g / wg_buf / wg_dout: all gradients accumulate in f32 registers
// (15,312B <= 16,384B Core limit, <= 64 live scalar regs, 0 atomics).
// Empirical low-M winner (e.g. M <= 40 on M4 Max); use `fused_mlp_train.wgsl` (WG=128) for high M.

enable f16;

struct TrainCfg {
  lr: f32,
  beta1: f32,
  beta2: f32,
  eps: f32,
  wd: f32,
  step_offset: u32,
  num_models: u32,
  steps_per_dispatch: u32,
}

const N_PARAMS: u32 = 1249u;
const WG: u32 = 256u;
const TILE_S: u32 = 64u;
const TILES: u32 = 4u; // 4 tiles x 64 samples = 256 batch
const INV_BATCH: f32 = 1.0 / 256.0;

@group(0) @binding(0) var<uniform> cfg: TrainCfg;
@group(0) @binding(1) var<storage, read_write> w_master: array<f32>;
@group(0) @binding(2) var<storage, read_write> m_state: array<f32>;
@group(0) @binding(3) var<storage, read_write> v_state: array<f32>;
@group(0) @binding(4) var<storage, read_write> metrics: array<f32>;

// 16B-aligned workgroup SRAM:
//   256 + 64 + 2048 + 2048 + 64 + 64 + 16 + 4096 + 4096 + 512 + 2048 = 15,312B (<= 16,384B Core limit)
var<workgroup> wg_w1: array<vec4h, 32>;
var<workgroup> wg_b1: array<vec4h, 8>;
var<workgroup> wg_w2: array<vec4h, 256>;
var<workgroup> wg_w2t: array<vec4h, 256>;
var<workgroup> wg_b2: array<vec4h, 8>;
var<workgroup> wg_w3: array<vec4h, 8>;
var<workgroup> wg_b3: f32;
var<workgroup> wg_h1: array<vec4h, 512>;   // [64 samples x 8 vec4h], reused for dp1
var<workgroup> wg_dp2: array<vec4h, 512>;  // [64 samples x 8 vec4h]
var<workgroup> wg_x: array<vec4h, 64>;
var<workgroup> wg_part: array<f32, 512>;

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

fn gelu_and_deriv(x: f32) -> vec2f {
  let t = tanh(clamp(0.79788456 * (x + 0.044715 * x * x * x), -10.0, 10.0));
  let h = 0.5 * (1.0 + t);
  return vec2f(x * h, h + 0.5 * x * (1.0 - t * t) * 0.79788456 * (1.0 + 0.134145 * x * x));
}

fn load_vec4h(base: u32) -> vec4h {
  return vec4h(f16(w_master[base]), f16(w_master[base + 1u]), f16(w_master[base + 2u]), f16(w_master[base + 3u]));
}

fn adamw_update(idx: u32, g: f32, corr1: f32, corr2: f32) -> f32 {
  let m = cfg.beta1 * m_state[idx] + (1.0 - cfg.beta1) * g;
  let v = cfg.beta2 * v_state[idx] + (1.0 - cfg.beta2) * g * g;
  m_state[idx] = m;
  v_state[idx] = v;
  let nw = w_master[idx] * (1.0 - cfg.lr * cfg.wd) - cfg.lr * (m / corr1) / (sqrt(v / corr2) + cfg.eps);
  w_master[idx] = nw;
  return nw;
}

fn transpose_w2_one(q: u32) {
  let k = q >> 3u;
  let j_base = (q & 7u) * 4u;
  let k4 = k >> 2u;
  let kc = k & 3u;
  wg_w2t[q] = vec4h(
    wg_w2[(j_base + 0u) * 8u + k4][kc],
    wg_w2[(j_base + 1u) * 8u + k4][kc],
    wg_w2[(j_base + 2u) * 8u + k4][kc],
    wg_w2[(j_base + 3u) * 8u + k4][kc],
  );
}

@compute @workgroup_size(256, 1, 1)
fn train_step(
  @builtin(local_invocation_index) lid: u32,
  @builtin(workgroup_id) wgid: vec3u,
) {
  let p_base = wgid.x * N_PARAMS;
  let base_step = u32(metrics[wgid.x * 2u + 1u]);
  let n_steps = max(cfg.steps_per_dispatch, 1u);

  if (lid < 32u) {
    wg_w1[lid] = load_vec4h(p_base + lid * 4u);
  }
  if (lid < 8u) {
    wg_b1[lid] = load_vec4h(p_base + 128u + lid * 4u);
    wg_b2[lid] = load_vec4h(p_base + 1184u + lid * 4u);
    wg_w3[lid] = load_vec4h(p_base + 1216u + lid * 4u);
  }
  if (lid == 0u) {
    wg_b3 = w_master[p_base + 1248u];
  }
  wg_w2[lid] = load_vec4h(p_base + 160u + lid * 4u);
  workgroupBarrier();
  transpose_w2_one(lid);
  workgroupBarrier();

  let sid = lid >> 2u;
  let lane = lid & 3u;
  var last_loss: f32 = 0.0;

  for (var st: u32 = 0u; st < n_steps; st += 1u) {
    let step_u = base_step + st + 1u;
    let batch_key = hash_u32((step_u + cfg.step_offset) * max(cfg.num_models, 1u) + wgid.x);
    var gw2 = vec4f(0.0);
    var g_aux: f32 = 0.0; // 0..127: W1, 128..159: B1, 160..191: B2
    var gw3_0 = vec4f(0.0);
    var gw3_1 = vec4f(0.0);
    var local_gb3: f32 = 0.0;
    var local_loss: f32 = 0.0;

    for (var tile: u32 = 0u; tile < TILES; tile += 1u) {
      var tgt: f32 = 0.0;
      var h1_dg0: vec4h;
      var h1_dg1: vec4h;
      {
        let s_key = hash_u32(batch_key ^ (tile * TILE_S + sid));
        let x = vec4f(
          rand_signed(s_key + 0u),
          rand_signed(s_key + 1u),
          rand_signed(s_key + 2u),
          rand_signed(s_key + 3u),
        );
        let xh = vec4h(x);
        tgt = target_fn(x);
        if (lane == 0u) {
          wg_x[sid] = xh;
        }
        var a: vec4h;
        for (var c: u32 = 0u; c < 4u; c += 1u) {
          let gd = gelu_and_deriv(f32(dot(wg_w1[lane * 8u + c], xh)) + f32(wg_b1[lane * 2u][c]));
          a[c] = f16(gd.x);
          h1_dg0[c] = f16(gd.y);
        }
        wg_h1[sid * 8u + lane * 2u] = a;
        for (var c: u32 = 0u; c < 4u; c += 1u) {
          let gd = gelu_and_deriv(f32(dot(wg_w1[lane * 8u + 4u + c], xh)) + f32(wg_b1[lane * 2u + 1u][c]));
          a[c] = f16(gd.x);
          h1_dg1[c] = f16(gd.y);
        }
        wg_h1[sid * 8u + lane * 2u + 1u] = a;
      }
      workgroupBarrier();

      var a2_0: vec4h;
      var a2_1: vec4h;
      var h2_dg0: vec4h;
      var h2_dg1: vec4h;
      {
        for (var c: u32 = 0u; c < 4u; c += 1u) {
          let row4 = (lane * 8u + c) * 8u;
          var sh = wg_b2[lane * 2u][c];
          for (var k4: u32 = 0u; k4 < 8u; k4 += 1u) {
            sh += dot(wg_w2[row4 + k4], wg_h1[sid * 8u + k4]);
          }
          let gd = gelu_and_deriv(f32(sh));
          a2_0[c] = f16(gd.x + f32(wg_h1[sid * 8u + lane * 2u][c]));
          h2_dg0[c] = f16(gd.y);
        }
        for (var c: u32 = 0u; c < 4u; c += 1u) {
          let row4 = (lane * 8u + 4u + c) * 8u;
          var sh = wg_b2[lane * 2u + 1u][c];
          for (var k4: u32 = 0u; k4 < 8u; k4 += 1u) {
            sh += dot(wg_w2[row4 + k4], wg_h1[sid * 8u + k4]);
          }
          let gd = gelu_and_deriv(f32(sh));
          a2_1[c] = f16(gd.x + f32(wg_h1[sid * 8u + lane * 2u + 1u][c]));
          h2_dg1[c] = f16(gd.y);
        }
      }
      wg_part[lid] = f32(dot(wg_w3[lane * 2u], a2_0)) + f32(dot(wg_w3[lane * 2u + 1u], a2_1));
      workgroupBarrier();

      let err = (wg_b3 + wg_part[sid * 4u] + wg_part[sid * 4u + 1u] + wg_part[sid * 4u + 2u] + wg_part[sid * 4u + 3u]) - tgt;
      if (lane == 0u) {
        local_loss += 0.5 * err * err;
        local_gb3 += err;
      }
      gw3_0 = fma(vec4f(a2_0), vec4f(err), gw3_0);
      gw3_1 = fma(vec4f(a2_1), vec4f(err), gw3_1);
      wg_dp2[sid * 8u + lane * 2u] = vec4h(vec4f(wg_w3[lane * 2u]) * vec4f(h2_dg0) * err);
      wg_dp2[sid * 8u + lane * 2u + 1u] = vec4h(vec4f(wg_w3[lane * 2u + 1u]) * vec4f(h2_dg1) * err);
      workgroupBarrier();

      {
        let w2_j = lid >> 3u;
        for (var s: u32 = 0u; s < TILE_S; s += 1u) {
          let d = vec4f(f32(wg_dp2[s * 8u + (w2_j >> 2u)][w2_j & 3u]));
          gw2 = fma(vec4f(wg_h1[s * 8u + (lid & 7u)]), d, gw2);
        }
      }
      if (lid >= 160u && lid < 192u) {
        let bj = lid - 160u;
        for (var s: u32 = 0u; s < TILE_S; s += 1u) {
          g_aux += f32(wg_dp2[s * 8u + (bj >> 2u)][bj & 3u]);
        }
      }
      workgroupBarrier();

      {
        var dp: vec4h;
        for (var c: u32 = 0u; c < 4u; c += 1u) {
          let k_row4 = (lane * 8u + c) * 8u;
          var dh1_h = f16(err) * wg_w3[lane * 2u][c];
          for (var j4: u32 = 0u; j4 < 8u; j4 += 1u) {
            dh1_h += dot(wg_dp2[sid * 8u + j4], wg_w2t[k_row4 + j4]);
          }
          dp[c] = f16(f32(dh1_h) * f32(h1_dg0[c]));
        }
        wg_h1[sid * 8u + lane * 2u] = dp;
        for (var c: u32 = 0u; c < 4u; c += 1u) {
          let k_row4 = (lane * 8u + 4u + c) * 8u;
          var dh1_h = f16(err) * wg_w3[lane * 2u + 1u][c];
          for (var j4: u32 = 0u; j4 < 8u; j4 += 1u) {
            dh1_h += dot(wg_dp2[sid * 8u + j4], wg_w2t[k_row4 + j4]);
          }
          dp[c] = f16(f32(dh1_h) * f32(h1_dg1[c]));
        }
        wg_h1[sid * 8u + lane * 2u + 1u] = dp;
      }
      workgroupBarrier();

      if (lid < 128u) {
        let j = lid >> 2u;
        for (var s: u32 = 0u; s < TILE_S; s += 1u) {
          g_aux += f32(wg_h1[s * 8u + (j >> 2u)][j & 3u]) * f32(wg_x[s][lid & 3u]);
        }
      } else if (lid < 160u) {
        let j = lid - 128u;
        for (var s: u32 = 0u; s < TILE_S; s += 1u) {
          g_aux += f32(wg_h1[s * 8u + (j >> 2u)][j & 3u]);
        }
      }
      workgroupBarrier();
    }

    let corr1 = max(1.0 - pow(cfg.beta1, f32(step_u)), 1e-7);
    let corr2 = max(1.0 - pow(cfg.beta2, f32(step_u)), 1e-7);

    {
      var nw: vec4h;
      let w2_base = p_base + 160u + lid * 4u;
      for (var c: u32 = 0u; c < 4u; c += 1u) {
        nw[c] = f16(adamw_update(w2_base + c, gw2[c] * INV_BATCH, corr1, corr2));
      }
      wg_w2[lid] = nw;
    }
    if (lid < 128u) {
      _ = adamw_update(p_base + lid, g_aux * INV_BATCH, corr1, corr2);
    } else if (lid < 160u) {
      _ = adamw_update(p_base + 128u + (lid - 128u), g_aux * INV_BATCH, corr1, corr2);
    } else if (lid < 192u) {
      _ = adamw_update(p_base + 1184u + (lid - 160u), g_aux * INV_BATCH, corr1, corr2);
    }

    {
      for (var pair: u32 = 0u; pair < 2u; pair += 1u) {
        wg_part[lid * 2u + 0u] = gw3_0[pair * 2u + 0u];
        wg_part[lid * 2u + 1u] = gw3_0[pair * 2u + 1u];
        workgroupBarrier();
        if (lid < 8u) {
          let ln = lid >> 1u;
          let cc = lid & 1u;
          var sum: f32 = 0.0;
          for (var s: u32 = 0u; s < TILE_S; s += 1u) {
            sum += wg_part[(s * 4u + ln) * 2u + cc];
          }
          _ = adamw_update(p_base + 1216u + ln * 8u + pair * 2u + cc, sum * INV_BATCH, corr1, corr2);
        }
        workgroupBarrier();
      }
      for (var pair: u32 = 0u; pair < 2u; pair += 1u) {
        wg_part[lid * 2u + 0u] = gw3_1[pair * 2u + 0u];
        wg_part[lid * 2u + 1u] = gw3_1[pair * 2u + 1u];
        workgroupBarrier();
        if (lid < 8u) {
          let ln = lid >> 1u;
          let cc = lid & 1u;
          var sum: f32 = 0.0;
          for (var s: u32 = 0u; s < TILE_S; s += 1u) {
            sum += wg_part[(s * 4u + ln) * 2u + cc];
          }
          _ = adamw_update(p_base + 1216u + ln * 8u + 4u + pair * 2u + cc, sum * INV_BATCH, corr1, corr2);
        }
        workgroupBarrier();
      }
    }

    if (lane == 0u) {
      wg_part[sid] = local_gb3;
      wg_part[TILE_S + sid] = local_loss * INV_BATCH;
    }
    workgroupBarrier();
    if (lid == 0u) {
      var gb3_sum: f32 = 0.0;
      var loss_sum: f32 = 0.0;
      for (var s: u32 = 0u; s < TILE_S; s += 1u) {
        gb3_sum += wg_part[s];
        loss_sum += wg_part[TILE_S + s];
      }
      wg_b3 = adamw_update(p_base + 1248u, gb3_sum * INV_BATCH, corr1, corr2);
      last_loss = loss_sum;
    }

    if (st + 1u < n_steps) {
      storageBarrier();
      if (lid < 32u) {
        wg_w1[lid] = load_vec4h(p_base + lid * 4u);
      }
      if (lid < 8u) {
        wg_b1[lid] = load_vec4h(p_base + 128u + lid * 4u);
        wg_b2[lid] = load_vec4h(p_base + 1184u + lid * 4u);
        wg_w3[lid] = load_vec4h(p_base + 1216u + lid * 4u);
      }
      transpose_w2_one(lid);
      workgroupBarrier();
    }
  }

  if (lid == 0u) {
    metrics[wgid.x * 2u + 0u] = last_loss;
    metrics[wgid.x * 2u + 1u] = f32(base_step + n_steps);
  }
}
