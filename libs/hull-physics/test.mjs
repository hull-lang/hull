import assert from "node:assert/strict";
import crypto from "node:crypto";
import { execFileSync } from "node:child_process";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = dirname(fileURLToPath(import.meta.url));
const HULL_BIN = process.env.HULL_BIN || "hull";
const PROG_JS_PATH = join(ROOT, "dist/wasm/program.js");

const GATE_FINITE = 1 << 0;
const GATE_PENETRATION = 1 << 1;
const GATE_ENERGY_BOUND = 1 << 2;
const ALL_STEP_GATES = GATE_FINITE | GATE_PENETRATION | GATE_ENERGY_BOUND;

// Ensure dist/wasm is built from src/solver.hull before testing
execFileSync(HULL_BIN, ["build", "src/solver.hull", "--target=wasm", "--out=dist/wasm"], {
  cwd: ROOT,
  encoding: "utf8",
});

const { HULL_LAYOUT, createProgram } = await import(PROG_JS_PATH);

function hashState(prog) {
  const buf = prog.memory.buffer;
  const h = crypto.createHash("sha256");
  for (const name of ["WorldState", "RigidBodies", "ClothParticles"]) {
    const t = HULL_LAYOUT.tables[name];
    h.update(new Uint8Array(buf, t.baseOffset, t.totalBytes));
  }
  return h.digest("hex");
}

let passed = 0;
function test(name, fn) {
  fn();
  passed += 1;
  console.log(`PASS [${passed}]: ${name}`);
}

// 1. Canonical IEEE-754 float bit packing parity
test("f32_to_canon_bits matches IEEE-754 DataView bits (incl. -0.0, subnormals, Inf, NaN)", () => {
  const prog = createProgram();
  const dv = new DataView(new ArrayBuffer(4));
  const cases = [
    0.0, -0.0, 1.0, -1.0, 0.5, -0.25, 3.1415927, -12345.678,
    1.17549435e-38, // smallest normal
    1.4e-45,        // smallest subnormal
    5.8774718e-39,  // mid subnormal
    3.4028235e38,   // FLT_MAX
    -3.4028235e38,
    Infinity, -Infinity, NaN,
  ];
  for (const x of cases) {
    const got = prog.actions.f32_to_canon_bits(x) >>> 0;
    let expected;
    if (Number.isNaN(x)) {
      expected = 0x7fc00000;
    } else if (x === 0) {
      expected = 0;
    } else {
      dv.setFloat32(0, x, true);
      expected = dv.getUint32(0, true);
    }
    assert.equal(got, expected, `Bit mismatch for ${x}: got 0x${got.toString(16)}, expected 0x${expected.toString(16)}`);
  }
});

// 2. Freefall gravity analytical check
test("freefall gravity matches analytical kinematics (y(t), vy(t))", () => {
  const prog = createProgram();
  const act = prog.actions;
  const ws = prog.tables.WorldState;
  const rb = prog.tables.RigidBodies;

  act.init_world();
  ws.linear_damping[0] = 1.0;
  ws.angular_damping[0] = 1.0;
  ws.substeps[0] = 4;
  const g = -9.81;
  ws.gravity_y[0] = g;

  const y0 = 100.0;
  const v0 = 2.5;
  const id = act.add_body(0, 0.0, y0, 0.0, 0.0, v0, 0.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.0, 0.0);

  const ticks = 60; // t = 1.0 s
  const dt = ws.dt[0];
  for (let i = 0; i < ticks; i++) {
    const mask = act.step(0.0);
    assert.equal(mask & ALL_STEP_GATES, ALL_STEP_GATES);
  }
  const t = ticks * dt;
  const h = dt / ws.substeps[0];
  const expectedVy = v0 + g * t;
  // Symplectic Euler discrete analytical sum: y = y0 + v0*t + 0.5*g*t*(t + h)
  const expectedY = y0 + v0 * t + 0.5 * g * t * (t + h);
  const continuousY = y0 + v0 * t + 0.5 * g * t * t;

  assert.ok(Math.abs(rb.vy[id] - expectedVy) < 1e-4, `vy=${rb.vy[id]} vs expected ${expectedVy}`);
  assert.ok(Math.abs(rb.py[id] - expectedY) < 1e-3, `py=${rb.py[id]} vs discrete expected ${expectedY}`);
  assert.ok(Math.abs(rb.py[id] - continuousY) < 0.025, `py=${rb.py[id]} vs continuous ${continuousY}`);
});

// 3. Sphere-sphere elastic bounce momentum & kinetic energy conservation
test("sphere-sphere elastic bounce conserves linear momentum & kinetic energy (equal & unequal masses)", () => {
  for (const [m1, m2, v1, v2] of [[2.0, 2.0, 4.0, -2.0], [1.0, 3.0, 6.0, -2.0]]) {
    const prog = createProgram();
    const act = prog.actions;
    const ws = prog.tables.WorldState;
    const rb = prog.tables.RigidBodies;

    act.init_world();
    ws.gravity_y[0] = 0.0;
    ws.linear_damping[0] = 1.0;
    ws.angular_damping[0] = 1.0;
    ws.substeps[0] = 2;

    const a = act.add_body(0, -1.0, 2.0, 0.0, v1, 0.0, 0.0, m1, 0.5, 0.5, 0.5, 0.5, 0.0, 1.0);
    const b = act.add_body(0, 1.0, 2.0, 0.0, v2, 0.0, 0.0, m2, 0.5, 0.5, 0.5, 0.5, 0.0, 1.0);

    const pInit = m1 * v1 + m2 * v2;
    const keInit = 0.5 * m1 * v1 * v1 + 0.5 * m2 * v2 * v2;

    for (let t = 0; t < 30; t++) {
      const mask = act.step(0.0);
      assert.equal(mask & ALL_STEP_GATES, ALL_STEP_GATES);
    }

    const v1Final = rb.vx[a];
    const v2Final = rb.vx[b];
    // Expected 1D elastic collision velocities
    const expV1 = ((m1 - m2) * v1 + 2 * m2 * v2) / (m1 + m2);
    const expV2 = ((m2 - m1) * v2 + 2 * m1 * v1) / (m1 + m2);
    const pFinal = m1 * v1Final + m2 * v2Final;
    const keFinal = 0.5 * m1 * v1Final * v1Final + 0.5 * m2 * v2Final * v2Final;

    assert.ok(v2Final > v1Final, `Expected spheres to separate after bounce: v1=${v1Final}, v2=${v2Final}`);
    assert.ok(Math.abs(pFinal - pInit) < 1e-4, `Momentum not conserved: ${pFinal} vs ${pInit}`);
    assert.ok(Math.abs(keFinal - keInit) < 1e-3, `Kinetic energy not conserved: ${keFinal} vs ${keInit}`);
    assert.ok(Math.abs(v1Final - expV1) < 1e-3, `v1=${v1Final} vs analytical ${expV1}`);
    assert.ok(Math.abs(v2Final - expV2) < 1e-3, `v2=${v2Final} vs analytical ${expV2}`);
  }
});

// 4. AABB stack settling on floor plane
test("AABB 4-box vertical stack settles cleanly on floor (y=0) with zero deep penetration", () => {
  const prog = createProgram();
  const act = prog.actions;
  const ws = prog.tables.WorldState;
  const rb = prog.tables.RigidBodies;

  act.init_world();
  ws.substeps[0] = 4;
  ws.solver_iters[0] = 8;
  act.add_plane(0.0, 1.0, 0.0, 0.0, 0.6, 0.0);

  const half = 0.5;
  const ids = [];
  for (let k = 0; k < 4; k++) {
    ids.push(
      act.add_body(2, 0.0, half + k * (2 * half + 0.02), 0.0, 0.0, 0.0, 0.0, 2.0, half, half, half, half, 0.6, 0.0)
    );
  }

  for (let t = 0; t < 240; t++) {
    const mask = act.step(0.0);
    assert.equal(mask & ALL_STEP_GATES, ALL_STEP_GATES, `Gate failed on tick ${t}: mask=${mask}, pen=${ws.max_penetration[0]}`);
  }

  assert.ok(ws.max_penetration[0] <= 0.015, `Worst penetration ${ws.max_penetration[0]} > 0.015`);
  for (let k = 0; k < 4; k++) {
    const expectedY = half + k * 2 * half;
    const y = rb.py[ids[k]];
    const vy = Math.abs(rb.vy[ids[k]]);
    assert.ok(Math.abs(y - expectedY) < 0.02, `Box ${k} y=${y} vs expected ${expectedY}`);
    assert.ok(vy < 0.05, `Box ${k} did not settle: |vy|=${vy}`);
  }
});

// 5. Cancellation-free velocity update & friction spin torque far from origin
test("rigid body cancellation-free velocity update & friction rolling spin at x=5000m", () => {
  const prog = createProgram();
  const act = prog.actions;
  const rb = prog.tables.RigidBodies;

  act.init_world();
  act.add_plane(0.0, 1.0, 0.0, 0.0, 0.8, 0.0);
  const id = act.add_body(0, 5000.0, 0.49, 0.0, 4.0, 0.0, 0.0, 1.0, 0.5, 0.5, 0.5, 0.5, 0.8, 0.0);

  for (let t = 0; t < 30; t++) {
    const mask = act.step(0.0);
    assert.equal(mask & ALL_STEP_GATES, ALL_STEP_GATES);
  }
  assert.ok(rb.wz[id] < -0.5, `Expected negative-Z rolling spin, got wz=${rb.wz[id]}`);
  assert.ok(rb.px[id] > 5001.0, `Expected forward travel past 5001m, got px=${rb.px[id]}`);
  assert.ok(rb.py[id] >= 0.495, `Sphere sank into floor: py=${rb.py[id]}`);
});

// 6. Cloth wind billowing + pin invariance
test("cloth billows under aerodynamic wind and pinned vertices (inv_mass==0) remain bit-exact invariant", () => {
  const wCalm = createProgram();
  const wWind = createProgram();

  for (const p of [wCalm, wWind]) {
    p.actions.init_world();
    p.actions.build_grid_cloth(8, 16, 0.35, -2.6, 6.8, 0.0, 0.12, 0.0005, 0.008);
  }
  wCalm.tables.WorldState.enable_wind[0] = 0;
  wWind.tables.WorldState.enable_wind[0] = 1;
  wWind.tables.WorldState.wind_x[0] = 2.0;
  wWind.tables.WorldState.wind_y[0] = 1.5;
  wWind.tables.WorldState.wind_z[0] = 8.5;

  // Snapshot initial pinned column (c == 0 -> indices r * 16)
  const pinnedInit = [];
  for (let r = 0; r < 8; r++) {
    const idx = r * 16;
    pinnedInit.push([
      wWind.tables.ClothParticles.px[idx],
      wWind.tables.ClothParticles.py[idx],
      wWind.tables.ClothParticles.pz[idx],
    ]);
  }

  for (let t = 0; t < 90; t++) {
    assert.equal(wCalm.actions.step(0.0) & ALL_STEP_GATES, ALL_STEP_GATES);
    assert.equal(wWind.actions.step(0.0) & ALL_STEP_GATES, ALL_STEP_GATES);
  }

  // Verify ALL 8 pinned vertices moved 0.0 m (bit-exact invariant)
  for (let r = 0; r < 8; r++) {
    const idx = r * 16;
    assert.equal(wWind.tables.ClothParticles.px[idx], pinnedInit[r][0], `Pinned px[${idx}] moved`);
    assert.equal(wWind.tables.ClothParticles.py[idx], pinnedInit[r][1], `Pinned py[${idx}] moved`);
    assert.equal(wWind.tables.ClothParticles.pz[idx], pinnedInit[r][2], `Pinned pz[${idx}] moved`);
    assert.equal(wWind.tables.ClothParticles.vx[idx], 0.0);
    assert.equal(wWind.tables.ClothParticles.vy[idx], 0.0);
    assert.equal(wWind.tables.ClothParticles.vz[idx], 0.0);
  }

  // Free trailing edge (c == 15) billows strongly in +Z compared to calm cloth
  let sumBillowZ = 0;
  for (let r = 0; r < 8; r++) {
    const idx = r * 16 + 15;
    sumBillowZ += wWind.tables.ClothParticles.pz[idx] - wCalm.tables.ClothParticles.pz[idx];
  }
  const avgBillowZ = sumBillowZ / 8;
  assert.ok(avgBillowZ > 1.0, `Expected > 1.0m wind billowing in +Z, got ${avgBillowZ.toFixed(3)}m`);
});

// 7. Spatial hash vs O(N^2) brute-force exact contact parity
test("spatial hash broadphase produces 100% exact pair parity with O(N^2) brute-force AABB overlap", () => {
  const prog = createProgram();
  const act = prog.actions;
  const rs = prog.tables.RigidScratch;
  const bp = prog.tables.BroadPairs;

  act.init_bench();
  // Step 40 ticks so 128 mixed bodies collide & cluster tightly across many grid cells
  for (let t = 0; t < 40; t++) act.step_bench_tick();

  // Run spatial hash twice in a row to prove O(1) epoch clear gives identical results
  const count1 = act.run_broadphase();
  const hashPairs1 = [];
  for (let i = 0; i < count1; i++) {
    const a = bp.body_a[i];
    const b = bp.body_b[i];
    assert.ok(a < b, `Non-canonical pair order: (${a}, ${b})`);
    hashPairs1.push(`${a}:${b}`);
  }
  const count2 = act.run_broadphase();
  assert.equal(count1, count2, "Repeated broadphase query changed pair count");
  const hashPairs2 = [];
  for (let i = 0; i < count2; i++) hashPairs2.push(`${bp.body_a[i]}:${bp.body_b[i]}`);
  assert.deepEqual(hashPairs1, hashPairs2, "Repeated broadphase query changed pairs");

  // Compute O(N^2) brute-force AABB overlap pairs from exact RigidScratch AABBs
  const n = prog.tables.WorldState.body_count[0];
  const brutePairs = [];
  for (let a = 0; a < n; a++) {
    for (let b = a + 1; b < n; b++) {
      const overlaps =
        rs.min_x[a] <= rs.max_x[b] && rs.max_x[a] >= rs.min_x[b] &&
        rs.min_y[a] <= rs.max_y[b] && rs.max_y[a] >= rs.min_y[b] &&
        rs.min_z[a] <= rs.max_z[b] && rs.max_z[a] >= rs.min_z[b];
      if (overlaps) brutePairs.push(`${a}:${b}`);
    }
  }

  assert.ok(brutePairs.length > 10, `Expected non-trivial overlaps in cluster, got ${brutePairs.length}`);
  assert.equal(new Set(hashPairs1).size, hashPairs1.length, "Duplicate pairs emitted by spatial hash");
  const sortedHash = [...hashPairs1].sort();
  const sortedBrute = [...brutePairs].sort();
  assert.deepEqual(sortedHash, sortedBrute, "Spatial hash pair set diverged from O(N^2) brute-force oracle");
});

// 8. Fail-closed verification gates negative fault-injection tests
test("fail-closed gates reject NaN, +Inf, deep unresolved penetration, and kinetic energy blowup", () => {
  const prog = createProgram();
  const act = prog.actions;
  const ws = prog.tables.WorldState;
  const rb = prog.tables.RigidBodies;
  const cl = prog.tables.ClothParticles;

  act.init_bench();
  assert.equal(act.step_bench_tick() & ALL_STEP_GATES, ALL_STEP_GATES);

  // Inject NaN into rigid body velocity -> GATE_FINITE & GATE_ENERGY_BOUND must trip
  rb.vx[3] = NaN;
  const nanMask = act.evaluate_step_gates();
  assert.equal(nanMask & GATE_FINITE, 0);
  assert.equal(nanMask & GATE_ENERGY_BOUND, 0);

  // Rollback to tick 0 and inject +Inf into cloth particle -> GATE_FINITE must trip
  assert.equal(act.rollback_to(0), 1);
  cl.py[10] = Infinity;
  const infMask = act.evaluate_step_gates();
  assert.equal(infMask & GATE_FINITE, 0);

  // Rollback and inject unresolved penetration > 0.015 m -> GATE_PENETRATION must trip
  assert.equal(act.rollback_to(0), 1);
  ws.max_penetration[0] = ws.max_penetration_eps[0] + 0.05;
  const penMask = act.evaluate_step_gates();
  assert.equal(penMask & GATE_PENETRATION, 0);

  // Rollback and inject runaway velocity -> GATE_ENERGY_BOUND must trip
  assert.equal(act.rollback_to(0), 1);
  rb.vx[0] = 5000.0;
  const keMask = act.evaluate_step_gates();
  assert.equal(keMask & GATE_ENERGY_BOUND, 0);
});

// 9. 16-tick misprediction rollback bit-exactness (SHA-256 + FNV-1a)
test("16-tick misprediction divergence -> rollback -> replay is bit-exact SHA-256 & FNV-1a", () => {
  const auth = createProgram();
  const client = createProgram();

  auth.actions.init_bench();
  client.actions.init_bench();

  for (let t = 0; t < 120; t++) {
    assert.equal(auth.actions.step_bench_tick() & ALL_STEP_GATES, ALL_STEP_GATES);
    assert.equal(client.actions.step_bench_tick() & ALL_STEP_GATES, ALL_STEP_GATES);
  }
  assert.equal(hashState(auth), hashState(client));

  // Diverge client for 16 ticks with misprediction impulses
  for (let t = 0; t < 16; t++) {
    auth.actions.step_bench_tick();
    client.actions.save_snapshot();
    client.actions.apply_misprediction_impulse((t * 5) % 128, 18.0, 9.0, -14.0);
    client.actions.step_no_snap(0.0);
  }
  auth.actions.compute_state_hash();
  client.actions.compute_state_hash();
  const shaAuth = hashState(auth);
  const shaMispred = hashState(client);
  assert.notEqual(shaAuth, shaMispred, "Client did not diverge under misprediction");

  // Rollback client 16 ticks to tick 120 and replay authoritative inputs
  assert.equal(client.actions.rollback_to(120), 1);
  assert.equal(client.tables.WorldState.tick[0], 120);
  for (let t = 0; t < 16; t++) {
    assert.equal(client.actions.step_bench_tick() & ALL_STEP_GATES, ALL_STEP_GATES);
  }
  client.actions.compute_state_hash();
  assert.equal(hashState(client), shaAuth, "Replayed SHA-256 mismatch");
  assert.equal(client.tables.WorldState.hash_lo[0], auth.tables.WorldState.hash_lo[0]);
  assert.equal(client.tables.WorldState.hash_hi[0], auth.tables.WorldState.hash_hi[0]);
  assert.equal(client.actions.verify_rollback_16(), 1);
});

console.log(`ALL ${passed} UNIT TESTS PASSED`);
