import { execFileSync } from "node:child_process";
import crypto from "node:crypto";
import { readFileSync } from "node:fs";
import { performance } from "node:perf_hooks";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = dirname(fileURLToPath(import.meta.url));
const HULL_BIN = process.env.HULL_BIN || "hull";
const DIST_DIR = join(ROOT, "dist/wasm");
const WASM_PATH = join(DIST_DIR, "program.wasm");
const PROG_JS_PATH = join(DIST_DIR, "program.js");
const TICKS = 600;
const ROLLBACK_DEPTH = 16;
const ALL_STEP_GATES = 0b111;

function percentile(sorted, p) {
  const idx = Math.min(sorted.length - 1, Math.floor(sorted.length * p));
  return sorted[idx];
}

function fail(msg) {
  console.error(`FAIL: ${msg}`);
  process.exit(1);
}

// Compute 256-bit SHA-256 directly over the deterministic canonical SoA regions in WebAssembly.Memory:
// WorldState + RigidBodies + ClothParticles.
function hashDeterministicMemory(prog, layout) {
  const buf = prog.memory.buffer;
  const h = crypto.createHash("sha256");
  for (const name of ["WorldState", "RigidBodies", "ClothParticles"]) {
    const t = layout.tables[name];
    h.update(new Uint8Array(buf, t.baseOffset, t.totalBytes));
  }
  return h.digest("hex");
}

function readFnvHex(prog) {
  const ws = prog.tables.WorldState;
  const hi = (ws.hash_hi[0] >>> 0).toString(16).padStart(8, "0");
  const lo = (ws.hash_lo[0] >>> 0).toString(16).padStart(8, "0");
  return hi + lo;
}

// 1. Compile pure .hull solver directly to WebAssembly 2.0
execFileSync(HULL_BIN, ["build", "src/solver.hull", "--target=wasm", "--out=dist/wasm"], {
  cwd: ROOT,
  encoding: "utf8",
});

// 2. Validate Wasm binary & verify size (< 40 KB) and zero JS Math imports
const wasmBytes = readFileSync(WASM_PATH);
if (!WebAssembly.validate(wasmBytes)) {
  fail("program.wasm failed WebAssembly.validate");
}
if (wasmBytes.byteLength >= 40 * 1024) {
  fail(`Wasm binary ${wasmBytes.byteLength} B exceeds 40 KB ceiling`);
}

const { WASM_MODULE, HULL_LAYOUT, createProgram } = await import(PROG_JS_PATH);
const imports = WebAssembly.Module.imports(WASM_MODULE);
if (imports.length !== 1 || imports[0].module !== "env" || imports[0].name !== "memory") {
  fail(`Expected only [env.memory] import (0 JS Math imports), got ${JSON.stringify(imports)}`);
}

// 3. Instantiate pure-.hull Wasm32 program
const prog = createProgram();
const act = prog.actions;
const ws = prog.tables.WorldState;

// Warmup V8 Wasm Tier-up before timing / GC measurement
act.init_bench();
for (let i = 0; i < 120; i++) act.step_bench_tick();

// 4. Measure Wasm32 0 B/frame heap churn across 0, 600, and 6000 frames
function runZeroAllocLoop(ticks) {
  let acc = ALL_STEP_GATES;
  for (let i = 0; i < ticks; i++) acc &= act.step_bench_tick();
  return acc;
}
function measureHeapDelta(ticks) {
  act.init_bench();
  if (typeof globalThis.gc === "function") {
    globalThis.gc();
    globalThis.gc();
  }
  const before = process.memoryUsage().heapUsed;
  const gateAcc = runZeroAllocLoop(ticks);
  const after = process.memoryUsage().heapUsed;
  return { delta: Math.max(0, after - before), gateAcc };
}
for (let w = 0; w < 5; w++) {
  act.init_bench();
  runZeroAllocLoop(200);
}
process.memoryUsage();
const wasmMemBefore = prog.memory.buffer.byteLength;
const probe0 = measureHeapDelta(0);
const probe600 = measureHeapDelta(TICKS);
const probe6000 = measureHeapDelta(TICKS * 10);
const wasmMemAfter = prog.memory.buffer.byteLength;

const baselineProbeBytes = probe0.delta;
const netHeapDeltaBytes = Math.max(0, probe600.delta - probe0.delta);
const netHeapDelta6000 = Math.max(0, probe6000.delta - probe0.delta);
const heapBytesPerFrame = netHeapDelta6000 / (TICKS * 10);
const churnGateAcc = probe600.gateAcc & probe6000.gateAcc;
const wasmMemGrowthBytes = wasmMemAfter - wasmMemBefore;

// 5. Timed 600-tick continuous run (128 rigid bodies + 128 cloth particles @ 60 Hz)
const frameTimes = new Float64Array(TICKS);
act.init_bench();
let wasmGatesOk = true;
let wasmWorstPen = 0;
let wasmMaxKe = 0;
let wasmContacts = 0;

for (let i = 0; i < TICKS; i++) {
  const t0 = performance.now();
  const mask = act.step_bench_tick();
  const dt = performance.now() - t0;
  frameTimes[i] = dt;
  if ((mask & ALL_STEP_GATES) !== ALL_STEP_GATES) wasmGatesOk = false;
  const pen = ws.max_penetration[0];
  if (pen > wasmWorstPen) wasmWorstPen = pen;
  const ke = ws.kinetic_energy[0];
  if (ke > wasmMaxKe) wasmMaxKe = ke;
  wasmContacts += ws.last_contact_count[0];
}
act.compute_state_hash();
const shaCont = hashDeterministicMemory(prog, HULL_LAYOUT);
const fnvCont = readFnvHex(prog);
const inPlaceRollbackOk = act.verify_rollback_16() === 1;

// 6. 16-tick misprediction divergence -> rollback to tick 584 -> authoritative replay
act.init_bench();
const divergeAt = TICKS - ROLLBACK_DEPTH;
for (let i = 0; i < divergeAt; i++) act.step_bench_tick();
for (let i = 0; i < ROLLBACK_DEPTH; i++) {
  act.save_snapshot();
  act.apply_misprediction_impulse((i * 7) % 128, 16.0, 8.0, -12.0);
  act.step_no_snap(0.0);
}
act.compute_state_hash();
const shaMispred = hashDeterministicMemory(prog, HULL_LAYOUT);
const fnvMispred = readFnvHex(prog);
if (shaMispred === shaCont || fnvMispred === fnvCont) {
  fail("Misprediction run unexpectedly matched authoritative state before rollback");
}
if (act.rollback_to(divergeAt) !== 1) {
  fail(`Rollback to tick ${divergeAt} failed`);
}
for (let i = 0; i < ROLLBACK_DEPTH; i++) act.step_bench_tick();
act.compute_state_hash();
const shaRollback = hashDeterministicMemory(prog, HULL_LAYOUT);
const fnvRollback = readFnvHex(prog);

// 7. Cross-run determinism across a completely independent Wasm32 instance
const prog2 = createProgram();
prog2.actions.init_bench();
for (let i = 0; i < TICKS; i++) prog2.actions.step_bench_tick();
prog2.actions.compute_state_hash();
const shaRun2 = hashDeterministicMemory(prog2, HULL_LAYOUT);
const fnvRun2 = readFnvHex(prog2);

// 8. Compute timing statistics
const sorted = Array.from(frameTimes).sort((a, b) => a - b);
let sumMs = 0;
for (let i = 0; i < TICKS; i++) sumMs += frameTimes[i];
const meanMs = sumMs / TICKS;
const p50Ms = percentile(sorted, 0.5);
const p95Ms = percentile(sorted, 0.95);
const p99Ms = percentile(sorted, 0.99);

// 9. Fail-closed verification assertions
const rollbackExact =
  shaCont === shaRollback &&
  shaCont === shaRun2 &&
  fnvCont === fnvRollback &&
  fnvCont === fnvRun2 &&
  inPlaceRollbackOk;

const snapBytes =
  HULL_LAYOUT.tables.WorldState.totalBytes +
  HULL_LAYOUT.tables.RigidBodies.totalBytes +
  HULL_LAYOUT.tables.ClothParticles.totalBytes;

console.log("=== hull-physics Pure-.hull WebAssembly 2.0 Deterministic Benchmark ===");
console.log(`Scenario        : ${ws.body_count[0]} 6-DOF rigid bodies (sphere/capsule/AABB) + ${ws.particle_count[0]} cloth particles @ 60 Hz (${TICKS} ticks)`);
console.log(`Wasm32 Binary   : ${wasmBytes.byteLength} B (${(wasmBytes.byteLength / 1024).toFixed(2)} KB) [budget < 40 KB, 0 JS Math imports, SoA=${HULL_LAYOUT.totalBytes} B, state=${snapBytes} B]`);
console.log(`Wasm32 Heap     : ${netHeapDeltaBytes} B net/600f, ${netHeapDelta6000} B net/6000f (${heapBytesPerFrame.toFixed(2)} B/frame; probe=${baselineProbeBytes} B, wasm_mem_growth=${wasmMemGrowthBytes} B) [--expose-gc=${typeof globalThis.gc === "function"}]`);
console.log(`Wasm32 60 Hz    : mean=${meanMs.toFixed(4)} ms | p50=${p50Ms.toFixed(4)} ms | p95=${p95Ms.toFixed(4)} ms | p99=${p99Ms.toFixed(4)} ms | worst_pen=${wasmWorstPen.toFixed(6)} m | max_KE=${wasmMaxKe.toFixed(2)} J | contacts=${wasmContacts}`);
console.log(`Gates (1-3)     : ${wasmGatesOk && churnGateAcc === ALL_STEP_GATES ? "PASS" : "FAIL"} (FINITE | PENETRATION <= 0.015m | ENERGY_BOUND)`);
console.log(`Gate 4 Rollback : ${rollbackExact ? "PASS (BIT-EXACT 256-BIT SHA-256 + FNV-1a)" : "FAIL"}`);
console.log(`  Instance #1   : ${shaCont} (FNV-1a: ${fnvCont})`);
console.log(`  Instance #2   : ${shaRun2} (FNV-1a: ${fnvRun2})`);
console.log(`  Rollback-16   : ${shaRollback} (FNV-1a: ${fnvRollback})`);
console.log(`  Mispred Pre-RB: ${shaMispred} (FNV-1a: ${fnvMispred}) [diverged as expected]`);

if (!wasmGatesOk || churnGateAcc !== ALL_STEP_GATES) {
  fail(`Fail-closed step gates did not pass (worst_pen=${wasmWorstPen.toFixed(6)}m, max_KE=${wasmMaxKe.toFixed(2)}J)`);
}
if (!rollbackExact) {
  fail("SHA-256 / FNV-1a mismatch between Instance #1, Instance #2, and 16-Tick Rollback");
}
if (heapBytesPerFrame > 0) {
  fail(`Expected 0 B/frame heap churn, observed ${heapBytesPerFrame.toFixed(2)} B/frame`);
}
if (wasmMemGrowthBytes !== 0) {
  fail(`Expected 0 B Wasm memory growth, observed ${wasmMemGrowthBytes} B`);
}
if (meanMs >= 2.0 || p95Ms >= 2.0) {
  fail(`Wasm32 60 Hz frame time exceeded 2.0 ms ceiling (mean=${meanMs.toFixed(4)} ms, p95=${p95Ms.toFixed(4)} ms)`);
}
console.log("ALL PURE-.HULL WASM32 BENCHMARK & DETERMINISM GATES: PASS");
