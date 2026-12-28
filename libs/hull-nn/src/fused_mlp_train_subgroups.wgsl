// Subgroup-accelerated variant of `fused_mlp_train.wgsl`
// (`enable f16; enable subgroups;`). Keeps `lid`-indexed vec4<f16> tiles and
// deterministic `sid`-ordered B3 gradient reduction invariant to WGSL §15.5
// invocation-to-subgroup mapping, and uses `subgroupAdd` + disjoint
// `wg_sg_counter` slots `[0..WG-1]` for MSE loss reduction.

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
  steps_per_dispatch: u32,
}

const N_PARAMS: u32 = 1249u;
const WG: u32 = 128u;
const TILE_S: u32 = 32u;
const TILES: u32 = 8u;
const INV_BATCH: f32 = 1.0 / 256.0;

@group(0) @binding(0) var<uniform> cfg: TrainCfg;
@group(0) @binding(1) var<storage, read_write> w_master: array<f32>;
@group(0) @binding(2) var<storage, read_write> m_state: array<f32>;
@group(0) @binding(3) var<storage, read_write> v_state: array<f32>;
@group(0) @binding(4) var<storage, read_write> metrics: array<f32>;

// 16B-aligned workgroup SRAM: 10,976B (<= 16,384B Core limit)
var<workgroup> wg_w1: array<vec4h, 32>;
var<workgroup> wg_b1: array<vec4h, 8>;
var<workgroup> wg_w2: array<vec4h, 256>;
var<workgroup> wg_w2t: array<vec4h, 256>;
var<workgroup> wg_b2: array<vec4h, 8>;
var<workgroup> wg_w3: array<vec4h, 8>;
var<workgroup> wg_b3: f32;
var<workgroup> wg_h1: array<vec4h, 256>;
var<workgroup> wg_dp2: array<vec4h, 256>;
var<workgroup> wg_x: array<vec4h, 32>;
var<workgroup> wg_part: array<f32, 512>;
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

fn transpose_w2_slice(lid: u32) {
  for (var q: u32 = lid; q < 256u; q += WG) {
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
}

@compute @workgroup_size(128, 1, 1)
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
  for (var q: u32 = lid; q < 256u; q += WG) {
    wg_w2[q] = load_vec4h(p_base + 160u + q * 4u);
  }
  workgroupBarrier();
  transpose_w2_slice(lid);
  workgroupBarrier();

  let sid = lid >> 2u;
  let lane = lid & 3u;
  var last_loss: f32 = 0.0;

  for (var st: u32 = 0u; st < n_steps; st += 1u) {
    let step_u = base_step + st + 1u;
    let batch_key = hash_u32((step_u + cfg.step_offset) * max(cfg.num_models, 1u) + wgid.x);
    var gw2_0 = vec4f(0.0);
    var gw2_1 = vec4f(0.0);
    var gw1: f32 = 0.0;
    var g_b12: f32 = 0.0;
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
        for (var s: u32 = 0u; s < TILE_S; s += 1u) {
          let d = vec4f(f32(wg_dp2[s * 8u + (sid >> 2u)][sid & 3u]));
          gw2_0 = fma(vec4f(wg_h1[s * 8u + lane * 2u]), d, gw2_0);
          gw2_1 = fma(vec4f(wg_h1[s * 8u + lane * 2u + 1u]), d, gw2_1);
        }
      }
      if (lid >= 32u && lid < 64u) {
        let bj = lid - 32u;
        for (var s: u32 = 0u; s < TILE_S; s += 1u) {
          g_b12 += f32(wg_dp2[s * 8u + (bj >> 2u)][bj & 3u]);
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

      for (var s: u32 = 0u; s < TILE_S; s += 1u) {
        gw1 += f32(wg_h1[s * 8u + (sid >> 2u)][sid & 3u]) * f32(wg_x[s][lane]);
      }
      if (lid < 32u) {
        for (var s: u32 = 0u; s < TILE_S; s += 1u) {
          g_b12 += f32(wg_h1[s * 8u + (lid >> 2u)][lid & 3u]);
        }
      }
      workgroupBarrier();
    }

    let corr1 = max(1.0 - pow(cfg.beta1, f32(step_u)), 1e-7);
    let corr2 = max(1.0 - pow(cfg.beta2, f32(step_u)), 1e-7);

    {
      var nw0: vec4h;
      var nw1: vec4h;
      let w2_base = p_base + 160u + sid * 32u + lane * 8u;
      for (var c: u32 = 0u; c < 4u; c += 1u) {
        nw0[c] = f16(adamw_update(w2_base + c, gw2_0[c] * INV_BATCH, corr1, corr2));
        nw1[c] = f16(adamw_update(w2_base + 4u + c, gw2_1[c] * INV_BATCH, corr1, corr2));
      }
      wg_w2[sid * 8u + lane * 2u] = nw0;
      wg_w2[sid * 8u + lane * 2u + 1u] = nw1;
    }
    _ = adamw_update(p_base + sid * 4u + lane, gw1 * INV_BATCH, corr1, corr2);
    if (lid < 32u) {
      _ = adamw_update(p_base + 128u + lid, g_b12 * INV_BATCH, corr1, corr2);
    } else if (lid < 64u) {
      _ = adamw_update(p_base + 1184u + (lid - 32u), g_b12 * INV_BATCH, corr1, corr2);
    }

    {
      for (var c: u32 = 0u; c < 4u; c += 1u) {
        wg_part[lid * 4u + c] = gw3_0[c];
      }
      workgroupBarrier();
      if (lid < 16u) {
        let ln = lid >> 2u;
        let cc = lid & 3u;
        var sum: f32 = 0.0;
        for (var s: u32 = 0u; s < TILE_S; s += 1u) {
          sum += wg_part[(s * 4u + ln) * 4u + cc];
        }
        _ = adamw_update(p_base + 1216u + ln * 8u + cc, sum * INV_BATCH, corr1, corr2);
      }
      workgroupBarrier();
      for (var c: u32 = 0u; c < 4u; c += 1u) {
        wg_part[lid * 4u + c] = gw3_1[c];
      }
      workgroupBarrier();
      if (lid < 16u) {
        let ln = lid >> 2u;
        let cc = lid & 3u;
        var sum: f32 = 0.0;
        for (var s: u32 = 0u; s < TILE_S; s += 1u) {
          sum += wg_part[(s * 4u + ln) * 4u + cc];
        }
        _ = adamw_update(p_base + 1216u + ln * 8u + 4u + cc, sum * INV_BATCH, corr1, corr2);
      }
      workgroupBarrier();
    }

    // Deterministic `sid`-ordered B3 gradient reduction at [WG..WG+TILE_S-1]
    // (guarantees bit-exact multi-step parity) + WGSL §15.5-sound subgroup loss
    // reduction in disjoint slots [0..WG-1] (safe even for 1-lane incomplete subgroups).
    if (lid == 0u) {
      atomicStore(&wg_sg_counter, 0u);
    }
    if (lane == 0u) {
      wg_part[WG + sid] = local_gb3;
    }
    workgroupBarrier();
    let sg_loss = subgroupAdd(local_loss * INV_BATCH);
    if (subgroupElect()) {
      let slot = atomicAdd(&wg_sg_counter, 1u);
      wg_part[slot] = sg_loss;
    }
    workgroupBarrier();
    if (lid == 0u) {
      let n_sgs = atomicLoad(&wg_sg_counter);
      var loss_sum: f32 = 0.0;
      for (var s: u32 = 0u; s < n_sgs; s += 1u) {
        loss_sum += wg_part[s];
      }
      var gb3_sum: f32 = 0.0;
      for (var s: u32 = 0u; s < TILE_S; s += 1u) {
        gb3_sum += wg_part[WG + s];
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
      transpose_w2_slice(lid);
      workgroupBarrier();
    }
  }

  if (lid == 0u) {
    metrics[wgid.x * 2u + 0u] = last_loss;
    metrics[wgid.x * 2u + 1u] = f32(base_step + n_steps);
  }
}
