import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = dirname(fileURLToPath(import.meta.url));
const RAW_HULL_BIN = process.env.HULL_BIN || "hull";
const HULL_BIN = RAW_HULL_BIN.includes("/") || RAW_HULL_BIN.includes("\\") ? resolve(RAW_HULL_BIN) : RAW_HULL_BIN;
const PROG_JS_PATH = join(ROOT, "dist/wasm/program.js");

execFileSync(HULL_BIN, ["build", "src/nn.hull", "--target=wasm", "--out=dist/wasm"], {
  cwd: ROOT,
  encoding: "utf8",
});

// Verify emitted WGSL + fused_mlp_train.wgsl with offline hull check --wgsl --json
const wgslJson = execFileSync(
  HULL_BIN,
  ["check", "--wgsl", "--json", "dist/wasm/structs.wgsl", "dist/wasm/compute.wgsl", "src/fused_mlp_train.wgsl"],
  { cwd: ROOT, encoding: "utf8" },
);
const wgslReports = JSON.parse(wgslJson);
assert.equal(wgslReports.length, 3);
for (const rep of wgslReports) {
  assert.equal(rep.ok, true, `WGSL check failed for ${rep.path}: ${JSON.stringify(rep.diagnostics)}`);
}
const fusedRep = wgslReports[2];
assert.equal(fusedRep.enable_f16, true, "fused_mlp_train.wgsl must declare enable f16;");
assert(fusedRep.workgroup_bytes > 0 && fusedRep.workgroup_bytes <= 16384, `expected workgroup_bytes <= 16384, got ${fusedRep.workgroup_bytes}`);

const { createProgram } = await import(PROG_JS_PATH);

let passed = 0;
function test(name, fn) {
  fn();
  passed += 1;
  console.log(`PASS [${passed}]: ${name}`);
}

function approx(actual, expected, tol = 2e-3) {
  const err = Math.abs(actual - expected);
  assert(err <= tol && Number.isFinite(actual), `expected ${expected} +/- ${tol}, got ${actual} (err=${err})`);
}

test("@shared @diff activation gradients match central finite differences", () => {
  const prog = createProgram();
  const a = prog.actions;
  const h = 1e-3;
  for (const x of [-1.5, -0.4, 0.0, 0.6, 1.8]) {
    approx(a.eval_grad_gelu(x), (a.eval_gelu(x + h) - a.eval_gelu(x - h)) / (2 * h));
    approx(a.eval_grad_silu(x), (a.eval_silu(x + h) - a.eval_silu(x - h)) / (2 * h));
    approx(a.eval_grad_sigmoid(x), (a.eval_sigmoid(x + h) - a.eval_sigmoid(x - h)) / (2 * h));
    approx(a.eval_grad_softplus(x), (a.eval_softplus(x + h) - a.eval_softplus(x - h)) / (2 * h));
  }
  // Huber loss across both quadratic (|e| <= delta) and linear (|e| > delta) regions
  for (const [pred, target, delta] of [[0.4, 0.2, 0.5], [1.6, 0.2, 0.5], [-0.9, 0.3, 0.5]]) {
    const fd0 = (a.eval_huber(pred + h, target, delta) - a.eval_huber(pred - h, target, delta)) / (2 * h);
    const fd1 = (a.eval_huber(pred, target + h, delta) - a.eval_huber(pred, target - h, delta)) / (2 * h);
    approx(a.eval_grad_huber(pred, target, delta, 0), fd0);
    approx(a.eval_grad_huber(pred, target, delta, 1), fd1);
  }
  prog.dispose();
});

test("@diff + AdamW converges Rosenbrock from (-1.2, 1.0) to (1.0, 1.0)", () => {
  const prog = createProgram();
  const a = prog.actions;
  a.init_opt(2, 0.05, 0.9, 0.999, 1e-8, 0.0);
  prog.tables.OptState.w[0] = -1.2;
  prog.tables.OptState.w[1] = 1.0;

  let loss = Infinity;
  for (let i = 0; i < 600; i++) {
    loss = a.rosenbrock_step();
  }
  assert(loss < 1e-3, `Rosenbrock did not converge: loss=${loss}, x=${prog.tables.OptState.w[0]}, y=${prog.tables.OptState.w[1]}`);
  approx(prog.tables.OptState.w[0], 1.0, 0.03);
  approx(prog.tables.OptState.w[1], 1.0, 0.06);
  prog.dispose();
});

test("nn_qat_f16 matches IEEE-754 half-precision quantization", () => {
  const prog = createProgram();
  const a = prog.actions;
  assert.equal(a.eval_qat_f16(1.0), 1.0);
  assert.equal(a.eval_qat_f16(-0.5), -0.5);
  assert(Math.abs(a.eval_qat_f16(0.33333334) - 0.333251953125) < 1e-6);
  prog.dispose();
});

test("@compute cs_adamw_step matches CPU adamw_step bit-for-bit in Wasm", () => {
  const cpu = createProgram();
  const gpu = createProgram();
  for (const p of [cpu, gpu]) {
    p.actions.init_opt(8, 0.02, 0.9, 0.999, 1e-8, 0.01);
    p.tables.OptState.len = 8;
    p.tables.OptConfig.len = 1;
    for (let i = 0; i < 8; i++) {
      p.tables.OptState.w[i] = Math.fround((i - 3.5) * 0.25);
      p.tables.OptState.g[i] = Math.fround(Math.sin(i + 1) * 0.4);
    }
  }
  cpu.actions.adamw_step();
  gpu.tables.OptConfig.step[0] = 1;
  for (let i = 0; i < 8; i++) {
    gpu.actions.cs_adamw_step(i);
  }
  for (let i = 0; i < 8; i++) {
    assert.equal(gpu.tables.OptState.w[i], cpu.tables.OptState.w[i], `w[${i}] mismatch`);
    assert.equal(gpu.tables.OptState.m[i], cpu.tables.OptState.m[i], `m[${i}] mismatch`);
    assert.equal(gpu.tables.OptState.v[i], cpu.tables.OptState.v[i], `v[${i}] mismatch`);
  }
  cpu.dispose();
  gpu.dispose();
});

test("fused_mlp_train.wgsl fixed-point atomic gradient bound cannot wrap signed i32 across batch", () => {
  const wgsl = readFileSync(join(ROOT, "src/fused_mlp_train.wgsl"), "utf8");
  const wgMatch = wgsl.match(/const\s+WG:\s*u32\s*=\s*(\d+)u;/);
  const repMatch = wgsl.match(/for\s*\(\s*var\s+rep:\s*u32\s*=\s*0u;\s*rep\s*<\s*(\d+)u;/);
  const scaleMatch = wgsl.match(/const\s+GRAD_SCALE:\s*f32\s*=\s*([0-9.]+);/);
  const clampMatch = wgsl.match(/clamp\(val,\s*-([0-9.]+),\s*([0-9.]+)\)/);
  assert(wgMatch && repMatch && scaleMatch && clampMatch, "failed to parse atomic bound constants from fused_mlp_train.wgsl");
  assert.equal(clampMatch[1], clampMatch[2], "clamp bounds must be symmetric");
  const maxSamples = Number(wgMatch[1]) * Number(repMatch[1]);
  const clampAbs = Number(clampMatch[2]);
  const scale = Number(scaleMatch[1]);
  const worstCaseSum = maxSamples * Math.trunc(clampAbs * scale);
  assert(worstCaseSum > 0 && worstCaseSum < 0x7fffffff, `i32 atomic overflow: ${worstCaseSum}`);
});

console.log(`hull-nn: ${passed} tests passed (fused WGSL SRAM=${fusedRep.workgroup_bytes}B, f16=${fusedRep.enable_f16})`);
