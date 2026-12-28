import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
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

// Verify emitted WGSL + all 3 fused micro-MLP shaders (WG128 portable, WG128 subgroups, WG256 low-M)
const wgslJson = execFileSync(
  HULL_BIN,
  [
    "check",
    "--wgsl",
    "--json",
    "dist/wasm/structs.wgsl",
    "dist/wasm/compute.wgsl",
    "src/fused_mlp_train.wgsl",
    "src/fused_mlp_train_subgroups.wgsl",
    "src/fused_mlp_train_wg256.wgsl",
  ],
  { cwd: ROOT, encoding: "utf8" },
);
const wgslReports = JSON.parse(wgslJson);
assert.equal(wgslReports.length, 5);
for (const rep of wgslReports) {
  assert.equal(rep.ok, true, `WGSL check failed for ${rep.file}: ${JSON.stringify(rep.diagnostics)}`);
}

const [fusedRep, sgRep, wg256Rep] = [wgslReports[2], wgslReports[3], wgslReports[4]];
for (const [label, rep, expectSg] of [
  ["fused_mlp_train.wgsl", fusedRep, false],
  ["fused_mlp_train_subgroups.wgsl", sgRep, true],
  ["fused_mlp_train_wg256.wgsl", wg256Rep, false],
]) {
  assert.equal(rep.enable_f16, true, `${label} must declare enable f16;`);
  assert.equal(rep.enable_subgroups, expectSg, `${label} enable_subgroups mismatch`);
  assert.equal(rep.diagnostics.length, 0, `expected 0 diagnostics on ${label}, got ${JSON.stringify(rep.diagnostics)}`);
  assert(rep.workgroup_bytes > 0 && rep.workgroup_bytes <= 16384, `${label} SRAM ${rep.workgroup_bytes}B > 16384B`);
  assert(rep.compute_costs[0].peak_live_scalars <= 64, `${label} peak_live_scalars > 64`);
}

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
  for (const [pred, goal, delta] of [[0.4, 0.2, 0.5], [1.6, 0.2, 0.5], [-0.9, 0.3, 0.5]]) {
    const fd0 = (a.eval_huber(pred + h, goal, delta) - a.eval_huber(pred - h, goal, delta)) / (2 * h);
    const fd1 = (a.eval_huber(pred, goal + h, delta) - a.eval_huber(pred, goal - h, delta)) / (2 * h);
    approx(a.eval_grad_huber(pred, goal, delta, 0), fd0);
    approx(a.eval_grad_huber(pred, goal, delta, 1), fd1);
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

test("fused micro-MLP shaders use vec4<f16> dot, transposed W2, single-tanh GELU, and register f32 gradients", () => {
  for (const rel of ["src/fused_mlp_train.wgsl", "src/fused_mlp_train_subgroups.wgsl", "src/fused_mlp_train_wg256.wgsl"]) {
    const wgsl = readFileSync(join(ROOT, rel), "utf8");
    assert(!wgsl.includes("atomicAdd(&wg_g"), `${rel} must not use fixed-point atomicAdd gradients`);
    assert(!wgsl.includes("var<workgroup> wg_g"), `${rel} must keep f32 gradients in registers`);
    assert(wgsl.includes("var<workgroup> wg_w2t: array<vec4h, 256>;"), `${rel} must cache transposed W2 as vec4h`);
    assert(wgsl.includes("dot(wg_w2["), `${rel} must use vectorized dot() on wg_w2`);
    assert(wgsl.includes("dot(wg_dp2["), `${rel} must use vectorized dot() on wg_dp2 x wg_w2t`);
    assert(/var gw2(?:_0)?\s*=\s*vec4f\(0\.0\)/.test(wgsl), `${rel} must accumulate W2 gradients in f32 vec4f registers`);
    assert.equal(wgsl.split("tanh(").length - 1, 1, `${rel} must evaluate tanh() in exactly one shared helper`);
    assert(wgsl.includes("fn gelu_and_deriv("), `${rel} must use single-tanh gelu_and_deriv`);
    assert(wgsl.includes("@builtin(workgroup_id)"), `${rel} must support multi-workgroup parallel models`);
  }
});

// Optional Dawn WebGPU 1-step analytical gradient parity + persistent multi-step parity
function tryLoadDawn() {
  const require = createRequire(import.meta.url);
  const spec = process.env.HULL_DAWN_WEBGPU_PATH || "webgpu";
  try {
    return require(spec);
  } catch {
    return null;
  }
}

function lowerF16ToF32(src) {
  return src
    .replace(/^enable f16;\r?\n?/m, "")
    .replaceAll("vec4h", "vec4f")
    .replaceAll("f16(", "f32(");
}

const dawn = tryLoadDawn();
if (dawn) {
  const { create, globals } = dawn;
  Object.assign(globalThis, globals);
  const gpu = create([]);
  const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
  if (adapter) {
    const N = 1249;
    const M = 4;
    const hashU32 = (vIn) => {
      let v = vIn >>> 0;
      v = Math.imul(v ^ (v >>> 16), 0x7feb352d) >>> 0;
      v = Math.imul(v ^ (v >>> 15), 0x846ca68b) >>> 0;
      return (v ^ (v >>> 16)) >>> 0;
    };
    const randSigned = (seed) => (hashU32(seed) & 0x00ffffff) * (2.0 / 16777216.0) - 1.0;
    const gelu = (x) => 0.5 * x * (1.0 + Math.tanh(Math.max(-10, Math.min(10, 0.79788456 * (x + 0.044715 * x * x * x)))));
    const dgelu = (x) => {
      const c = Math.max(-10, Math.min(10, 0.79788456 * (x + 0.044715 * x * x * x)));
      const t = Math.tanh(c);
      return 0.5 * (1.0 + t) + 0.5 * x * (1.0 - t * t) * 0.79788456 * (1.0 + 0.134145 * x * x);
    };
    const targetFn = (x0, x1, x2, x3) => {
      const r = Math.sin(x0 * 2.4 + 0.3 * x1) * Math.cos(x1 * 1.9 - 0.4 * x2);
      const ridge = 1.0 - Math.abs(Math.sin(x2 * 1.7 + x3 * 1.3));
      return 0.55 * r + 0.45 * ridge * ridge;
    };
    const initW = new Float32Array(N * M);
    let s = 42;
    for (let m = 0; m < M; m++) {
      const off = m * N;
      const rnd = () => {
        s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
        return (s / 4294967296) * 2 - 1;
      };
      for (let i = 0; i < 128; i++) initW[off + i] = rnd() * 0.4;
      for (let i = 160; i < 1184; i++) initW[off + i] = rnd() * 0.18;
      for (let i = 1216; i < 1248; i++) initW[off + i] = rnd() * 0.18;
    }

    // Independent CPU reference gradient for all M models on step 1
    const refGrad = new Float32Array(N * M);
    const refLoss = new Float32Array(M);
    for (let wid = 0; wid < M; wid++) {
      const wOff = wid * N;
      const batchKey = hashU32(1 * M + wid);
      let lossSum = 0;
      for (let si = 0; si < 256; si++) {
        const sKey = hashU32((batchKey ^ si) >>> 0);
        const x = [randSigned(sKey), randSigned((sKey + 1) >>> 0), randSigned((sKey + 2) >>> 0), randSigned((sKey + 3) >>> 0)];
        const h1Pre = new Float64Array(32);
        const h1 = new Float64Array(32);
        for (let j = 0; j < 32; j++) {
          const r = wOff + j * 4;
          h1Pre[j] = initW[r] * x[0] + initW[r + 1] * x[1] + initW[r + 2] * x[2] + initW[r + 3] * x[3] + initW[wOff + 128 + j];
          h1[j] = gelu(h1Pre[j]);
        }
        const h2Pre = new Float64Array(32);
        const a2 = new Float64Array(32);
        let pred = initW[wOff + 1248];
        for (let j = 0; j < 32; j++) {
          let acc = initW[wOff + 1184 + j];
          const r = wOff + 160 + j * 32;
          for (let k = 0; k < 32; k++) acc += initW[r + k] * h1[k];
          h2Pre[j] = acc;
          a2[j] = gelu(acc) + h1[j];
          pred += initW[wOff + 1216 + j] * a2[j];
        }
        const err = pred - targetFn(x[0], x[1], x[2], x[3]);
        lossSum += 0.5 * err * err;
        refGrad[wOff + 1248] += err;
        const dp2 = new Float64Array(32);
        for (let j = 0; j < 32; j++) {
          refGrad[wOff + 1216 + j] += err * a2[j];
          dp2[j] = err * initW[wOff + 1216 + j] * dgelu(h2Pre[j]);
          refGrad[wOff + 1184 + j] += dp2[j];
          const r = wOff + 160 + j * 32;
          for (let k = 0; k < 32; k++) refGrad[r + k] += dp2[j] * h1[k];
        }
        for (let k = 0; k < 32; k++) {
          let dh1 = err * initW[wOff + 1216 + k];
          for (let j = 0; j < 32; j++) dh1 += dp2[j] * initW[wOff + 160 + j * 32 + k];
          const dp1 = dh1 * dgelu(h1Pre[k]);
          refGrad[wOff + 128 + k] += dp1;
          for (let c = 0; c < 4; c++) refGrad[wOff + k * 4 + c] += dp1 * x[c];
        }
      }
      refLoss[wid] = lossSum / 256;
      for (let p = 0; p < N; p++) refGrad[wOff + p] /= 256;
    }

    const hasF16 = adapter.features.has("shader-f16");
    const hasSg = adapter.features.has("subgroups");
    const maxWgStorage = adapter.limits?.maxComputeWorkgroupStorageSize ?? 16384;
    const variants = ["src/fused_mlp_train.wgsl"];
    if (hasF16 || maxWgStorage >= 28672) variants.push("src/fused_mlp_train_wg256.wgsl");
    if (hasSg) variants.push("src/fused_mlp_train_subgroups.wgsl");
    const reqF = [];
    if (hasF16) reqF.push("shader-f16");
    if (hasSg) reqF.push("subgroups");
    const requiredLimits = {};
    const needFallbackSram = variants.includes("src/fused_mlp_train_wg256.wgsl") ? 28672 : 20480;
    if (!hasF16 && maxWgStorage >= needFallbackSram) {
      requiredLimits.maxComputeWorkgroupStorageSize = needFallbackSram;
    }
    const canRunGpu = hasF16 || requiredLimits.maxComputeWorkgroupStorageSize >= 20480;
    if (canRunGpu) {
      const dev = await adapter.requestDevice({ requiredFeatures: reqF, requiredLimits });
      try {
        const createdBuffers = [];
        async function runShader(pipe, stepsPerDispatch, dispatches) {
          const cfgData = new ArrayBuffer(32);
          const cf = new Float32Array(cfgData);
          const cu = new Uint32Array(cfgData);
          cf[0] = 0.01; cf[1] = 0.9; cf[2] = 0.999; cf[3] = 1e-8; cf[4] = 1e-4;
          cu[5] = 0; cu[6] = M; cu[7] = stepsPerDispatch;
          const cfgBuf = dev.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
          dev.queue.writeBuffer(cfgBuf, 0, cfgData);
          const bytes = N * M * 4;
          const wBuf = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
          const mBuf = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
          const vBuf = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
          const metBuf = dev.createBuffer({ size: M * 8, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC });
          const wRead = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
          const mRead = dev.createBuffer({ size: bytes, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
          const metRead = dev.createBuffer({ size: M * 8, usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST });
          createdBuffers.push(cfgBuf, wBuf, mBuf, vBuf, metBuf, wRead, mRead, metRead);
          dev.queue.writeBuffer(wBuf, 0, initW);
          dev.queue.writeBuffer(mBuf, 0, new Float32Array(N * M));
          dev.queue.writeBuffer(vBuf, 0, new Float32Array(N * M));
          dev.queue.writeBuffer(metBuf, 0, new Float32Array(M * 2));

          const bg = dev.createBindGroup({
            layout: pipe.getBindGroupLayout(0),
            entries: [
              { binding: 0, resource: { buffer: cfgBuf } },
              { binding: 1, resource: { buffer: wBuf } },
              { binding: 2, resource: { buffer: mBuf } },
              { binding: 3, resource: { buffer: vBuf } },
              { binding: 4, resource: { buffer: metBuf } },
            ],
          });
          const enc = dev.createCommandEncoder();
          for (let d = 0; d < dispatches; d++) {
            const pass = enc.beginComputePass();
            pass.setPipeline(pipe);
            pass.setBindGroup(0, bg);
            pass.dispatchWorkgroups(M);
            pass.end();
          }
          enc.copyBufferToBuffer(wBuf, 0, wRead, 0, bytes);
          enc.copyBufferToBuffer(mBuf, 0, mRead, 0, bytes);
          enc.copyBufferToBuffer(metBuf, 0, metRead, 0, M * 8);
          dev.queue.submit([enc.finish()]);

          await wRead.mapAsync(GPUMapMode.READ);
          const wOut = new Float32Array(wRead.getMappedRange().slice(0));
          wRead.unmap();
          await mRead.mapAsync(GPUMapMode.READ);
          const mOut = new Float32Array(mRead.getMappedRange().slice(0));
          mRead.unmap();
          await metRead.mapAsync(GPUMapMode.READ);
          const metOut = new Float32Array(metRead.getMappedRange().slice(0));
          metRead.unmap();
          return { wOut, mOut, metOut };
        }

        for (const rel of variants) {
          const rawWgsl = readFileSync(join(ROOT, rel), "utf8");
          const wgsl = hasF16 ? rawWgsl : lowerF16ToF32(rawWgsl);
          dev.pushErrorScope("validation");
          const mod = dev.createShaderModule({ code: wgsl });
          const pipe = dev.createComputePipeline({ layout: "auto", compute: { module: mod, entryPoint: "train_step" } });
          const pipeErr = await dev.popErrorScope();
          assert.equal(pipeErr, null, `${rel} pipeline validation failed: ${pipeErr?.message}`);

          // 1-step analytical gradient parity
          const step1 = await runShader(pipe, 1, 1);
          let maxGradErr = 0;
          for (let i = 0; i < N * M; i++) {
            const gGpu = step1.mOut[i] / 0.1;
            assert(Number.isFinite(gGpu), `${rel} non-finite GPU gradient at idx=${i}: ${gGpu}`);
            const err = Math.abs(gGpu - refGrad[i]);
            if (err > maxGradErr) maxGradErr = err;
          }
          assert(Number.isFinite(maxGradErr) && maxGradErr < 1e-3, `${rel} GPU-vs-CPU gradient max error ${maxGradErr} exceeds 1e-3`);
          for (let wid = 0; wid < M; wid++) {
            assert.equal(step1.metOut[wid * 2 + 1], 1, `${rel} model ${wid} step mismatch`);
            approx(step1.metOut[wid * 2], refLoss[wid], 1e-3);
          }
          passed += 1;
          console.log(`PASS [${passed}]: Dawn GPU 1-step gradient parity (${rel}, ${M} models, maxErr=${maxGradErr.toExponential(2)})`);

          // Persistent multi-step parity: 1 dispatch x 16 steps == 16 dispatches x 1 step
          const seq16 = await runShader(pipe, 1, 16);
          const fused16 = await runShader(pipe, 16, 1);
          let maxMultiErr = 0;
          for (let i = 0; i < N * M; i++) {
            const err = Math.abs(fused16.wOut[i] - seq16.wOut[i]);
            assert(Number.isFinite(fused16.wOut[i]), `${rel} non-finite weight in multi-step`);
            if (err > maxMultiErr) maxMultiErr = err;
          }
          assert(maxMultiErr <= 1e-6, `${rel} multi-step (16x1 vs 1x16) weight divergence ${maxMultiErr}`);
          for (let wid = 0; wid < M; wid++) {
            assert.equal(fused16.metOut[wid * 2 + 1], 16, `${rel} multi-step count mismatch`);
            approx(fused16.metOut[wid * 2], seq16.metOut[wid * 2], 1e-6);
          }
          passed += 1;
          console.log(`PASS [${passed}]: Dawn GPU multi-step parity (${rel}, 1x16 vs 16x1, maxWeightDiff=${maxMultiErr.toExponential(2)})`);
        }
        for (const b of createdBuffers) b.destroy();
      } finally {
        dev.destroy();
      }
    }
  }
}

console.log(
  `hull-nn: ${passed} tests passed (wg128 SRAM=${fusedRep.workgroup_bytes}B reg=${fusedRep.compute_costs[0].peak_live_scalars}, subgroups SRAM=${sgRep.workgroup_bytes}B reg=${sgRep.compute_costs[0].peak_live_scalars}, wg256 SRAM=${wg256Rep.workgroup_bytes}B reg=${wg256Rep.compute_costs[0].peak_live_scalars})`,
);
