import { execFileSync } from "node:child_process";
import { existsSync, readFileSync, statSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { createComputeBatchRunner } from "../../js/hull-sdk/dist/index.js";

const ROOT = dirname(fileURLToPath(import.meta.url));
const RAW_HULL_BIN = process.env.HULL_BIN || "hull";
const HULL_BIN = RAW_HULL_BIN.includes("/") || RAW_HULL_BIN.includes("\\") ? resolve(RAW_HULL_BIN) : RAW_HULL_BIN;
const require = createRequire(import.meta.url);
const dawnSpec = process.env.HULL_DAWN_WEBGPU_PATH || "webgpu";
const { create, globals } = require(dawnSpec);
Object.assign(globalThis, globals);

function parseArgInt(flag, fallback) {
  const pref = `${flag}=`;
  const hit = process.argv.find((a) => a.startsWith(pref));
  if (!hit) return fallback;
  const n = Number.parseInt(hit.slice(pref.length), 10);
  return Number.isFinite(n) && n >= 1 ? n : fallback;
}

function parseArgStr(flag, fallback) {
  const pref = `${flag}=`;
  const hit = process.argv.find((a) => a.startsWith(pref));
  return hit ? hit.slice(pref.length) : fallback;
}

const numModels = parseArgInt("--models", 1);
const totalSteps = parseArgInt("--steps", 2000);
const stepsPerDispatch = parseArgInt("--steps-per-dispatch", 1);
const wgMode = parseArgStr("--wg", "auto"); // auto | 128 | 256
const forceNoSubgroups = process.argv.includes("--no-subgroups");
const forceNoF16 = process.argv.includes("--no-f16");

if (wgMode !== "auto" && wgMode !== "128" && wgMode !== "256") {
  throw new Error(`Invalid --wg=${wgMode}; expected auto, 128, or 256`);
}
if (totalSteps % stepsPerDispatch !== 0) {
  throw new Error(`--steps (${totalSteps}) must be divisible by --steps-per-dispatch (${stepsPerDispatch})`);
}
if (numModels > 160) {
  throw new Error(`--models (${numModels}) exceeds ModelState[200000] / 1249 = 160`);
}

const gpu = create([]);
const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
if (!adapter) throw new Error("No WebGPU adapter available");
const hasF16 = !forceNoF16 && adapter.features.has("shader-f16");
const maxWgStorage = adapter.limits?.maxComputeWorkgroupStorageSize ?? 16384;

// Empirical default heuristic (measured on Apple M4 Max 40-core GPU for 4->32->32->1):
// WG=256 (TILE_S=64) wins low-M latency (<= 40 models); WG=128 (TILE_S=32) wins high concurrency.
// Override explicitly per adapter with `--wg=128` or `--wg=256`.
let useWg256 = wgMode === "256" || (wgMode === "auto" && numModels <= 40);
if (useWg256 && !hasF16 && maxWgStorage < 28672 && wgMode === "auto") {
  useWg256 = false;
}
const hasSubgroups = !useWg256 && !forceNoSubgroups && adapter.features.has("subgroups");
const reqFeatures = [];
if (hasF16) reqFeatures.push("shader-f16");
if (hasSubgroups) reqFeatures.push("subgroups");

const requiredLimits = {};
if (!hasF16) {
  const needSram = useWg256 ? 28672 : 20480;
  if (maxWgStorage < needSram) {
    throw new Error(
      `Adapter lacks shader-f16 and maxComputeWorkgroupStorageSize (${maxWgStorage}B) < ${needSram}B needed for f32 fallback`,
    );
  }
  requiredLimits.maxComputeWorkgroupStorageSize = needSram;
}

const variant = useWg256
  ? { src: "src/fused_mlp_train_wg256.hull", out: "dist/fused_mlp_wg256" }
  : hasSubgroups
    ? { src: "src/fused_mlp_train_subgroups.hull", out: "dist/fused_mlp_subgroups" }
    : { src: "src/fused_mlp_train.hull", out: "dist/fused_mlp" };

const srcPath = join(ROOT, variant.src);
const wgslPath = join(ROOT, `${variant.out}/compute.wgsl`);
const progJsPath = join(ROOT, `${variant.out}/program.js`);
const forceRebuild = process.argv.includes("--rebuild");
const isStale = !existsSync(wgslPath) || !existsSync(progJsPath) || statSync(srcPath).mtimeMs > statSync(wgslPath).mtimeMs;
if (forceRebuild || isStale) {
  execFileSync(HULL_BIN, ["build", variant.src, "--target=wasm", `--out=${variant.out}`], {
    cwd: ROOT,
    encoding: "utf8",
  });
}

const device = await adapter.requestDevice({ requiredFeatures: reqFeatures, requiredLimits });
const { HULL_LAYOUT } = await import(progJsPath);
const cfgT = HULL_LAYOUT.tables.TrainCfg;
const stT = HULL_LAYOUT.tables.ModelState;
const metT = HULL_LAYOUT.tables.TrainMetrics;

const wgsl = readFileSync(wgslPath, "utf8");
const code = hasF16
  ? wgsl
  : wgsl
      .replace(/^enable f16;\r?\n?/m, "")
      .replaceAll("vec4<f16>", "vec4<f32>")
      .replaceAll("vec4h", "vec4f")
      .replaceAll("f16(", "f32(");

device.pushErrorScope("validation");
const module = device.createShaderModule({ code });
const info = await module.getCompilationInfo();
for (const m of info.messages) {
  if (m.type === "error") throw new Error(`WGSL error L${m.lineNum}: ${m.message}`);
}
const pipeline = await device.createComputePipelineAsync({
  layout: "auto",
  compute: { module, entryPoint: "train_step" },
});
const initErr = await device.popErrorScope();
if (initErr) throw new Error(`WebGPU pipeline validation failed: ${initErr.message}`);

const N_PARAMS = 1249;
function makeInitWeights(models, seed = 42) {
  let s = seed >>> 0;
  const rand = () => {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    return (s / 4294967296) * 2 - 1;
  };
  const w = new Float32Array(N_PARAMS * models);
  for (let m = 0; m < models; m++) {
    const off = m * N_PARAMS;
    for (let i = 0; i < 128; i++) w[off + i] = rand() * 0.4;
    for (let i = 160; i < 1184; i++) w[off + i] = rand() * 0.18;
    for (let i = 1216; i < 1248; i++) w[off + i] = rand() * 0.18;
  }
  return w;
}

const cfgBuf = device.createBuffer({ size: cfgT.byteLength, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
const cfgData = new ArrayBuffer(cfgT.byteLength);
const dv = new DataView(cfgData);
dv.setFloat32(cfgT.columns.lr.relOffset, 0.01, true);
dv.setFloat32(cfgT.columns.beta1.relOffset, 0.9, true);
dv.setFloat32(cfgT.columns.beta2.relOffset, 0.999, true);
dv.setFloat32(cfgT.columns.eps.relOffset, 1e-8, true);
dv.setFloat32(cfgT.columns.wd.relOffset, 1e-4, true);
dv.setUint32(cfgT.columns.step_offset.relOffset, 0, true);
dv.setUint32(cfgT.columns.num_models.relOffset, numModels, true);
dv.setUint32(cfgT.columns.steps_per_dispatch.relOffset, stepsPerDispatch, true);
device.queue.writeBuffer(cfgBuf, 0, cfgData);

const stBuf = device.createBuffer({ size: stT.byteLength, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
const metricsBuf = device.createBuffer({
  size: metT.byteLength,
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
});
const bindGroup = device.createBindGroup({
  layout: pipeline.getBindGroupLayout(0),
  entries: [
    { binding: 0, resource: { buffer: cfgBuf } },
    { binding: 1, resource: { buffer: stBuf } },
    { binding: 2, resource: { buffer: metricsBuf } },
  ],
});

const readoutOffset = metT.columns.loss.relOffset;
const stepSpanBytes = metT.columns.step.relOffset + numModels * 4 - readoutOffset;
const readoutFloats = stepSpanBytes / 4;
const stepIdxOff = (metT.columns.step.relOffset - readoutOffset) / 4;

const runner = createComputeBatchRunner({
  device,
  stages: [{ pipeline, bindGroups: [bindGroup], workgroups: [numModels] }],
  readout: { buffer: metricsBuf, byteOffset: readoutOffset, floatCount: readoutFloats },
  label: "hull-nn-fused-mlp",
});

function resetState() {
  device.queue.writeBuffer(stBuf, stT.columns.w.relOffset, makeInitWeights(numModels, 42));
  device.queue.writeBuffer(stBuf, stT.columns.m.relOffset, new Float32Array(N_PARAMS * numModels));
  device.queue.writeBuffer(stBuf, stT.columns.v.relOffset, new Float32Array(N_PARAMS * numModels));
  device.queue.writeBuffer(metricsBuf, metT.columns.loss.relOffset, new Float32Array(numModels));
  device.queue.writeBuffer(metricsBuf, metT.columns.step.relOffset, new Float32Array(numModels));
}

const totalDispatches = totalSteps / stepsPerDispatch;
const warmupDispatches = Math.max(1, Math.min(Math.floor(250 / stepsPerDispatch) || 1, totalDispatches));

device.pushErrorScope("validation");

resetState();
await runner.runBatch(warmupDispatches);

resetState();
const t0 = performance.now();
const metrics = await runner.runBatch(totalDispatches);
const elapsedMs = performance.now() - t0;

const runErr = await device.popErrorScope();
if (runErr) throw new Error(`WebGPU execution validation failed: ${runErr.message}`);
if (!metrics) throw new Error("Missing metrics readout");

let meanLoss = 0;
let maxLoss = 0;
for (let m = 0; m < numModels; m++) {
  const l = metrics[m];
  const st = metrics[stepIdxOff + m];
  if (!Number.isFinite(l) || l <= 0) {
    throw new Error(`Model ${m} produced invalid loss=${l}`);
  }
  if (st !== totalSteps) {
    throw new Error(`Model ${m} completed step=${st}, expected ${totalSteps}`);
  }
  meanLoss += l;
  if (l > maxLoss) maxLoss = l;
}
meanLoss /= numModels;

const totalModelSteps = totalSteps * numModels;
const totalSamples = totalModelSteps * 256;
console.log(
  JSON.stringify({
    engine: "hull-dawn-webgpu",
    source: variant.src,
    wgSize: useWg256 ? 256 : 128,
    hasF16,
    hasSubgroups,
    numModels,
    paramsPerModel: N_PARAMS,
    totalSteps,
    stepsPerDispatch,
    totalModelSteps,
    batchSize: 256,
    elapsedMs: Number(elapsedMs.toFixed(2)),
    usPerStep: Number(((elapsedMs * 1000) / totalSteps).toFixed(2)),
    usPerModelStep: Number(((elapsedMs * 1000) / totalModelSteps).toFixed(2)),
    mSamplesPerSec: Number(((totalSamples / (elapsedMs / 1000)) / 1e6).toFixed(1)),
    meanFinalLoss: Number(meanLoss.toFixed(6)),
    maxFinalLoss: Number(maxLoss.toFixed(6)),
    finalStep: totalSteps,
  }),
);

runner.dispose();
device.destroy();
