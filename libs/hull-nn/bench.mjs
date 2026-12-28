import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { createComputeBatchRunner } from "../../js/hull-sdk/dist/index.js";

const ROOT = dirname(fileURLToPath(import.meta.url));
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

const device = await adapter.requestDevice({ requiredFeatures: reqFeatures, requiredLimits });

const shaderFile = useWg256
  ? "src/fused_mlp_train_wg256.wgsl"
  : hasSubgroups
    ? "src/fused_mlp_train_subgroups.wgsl"
    : "src/fused_mlp_train.wgsl";
const wgsl = readFileSync(join(ROOT, shaderFile), "utf8");
const code = hasF16
  ? wgsl
  : wgsl
      .replace(/^enable f16;\r?\n?/m, "")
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

const cfgBuf = device.createBuffer({ size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
const cfgData = new ArrayBuffer(32);
const cfgF = new Float32Array(cfgData);
const cfgU = new Uint32Array(cfgData);
cfgF[0] = 0.01;
cfgF[1] = 0.9;
cfgF[2] = 0.999;
cfgF[3] = 1e-8;
cfgF[4] = 1e-4;
cfgU[5] = 0;
cfgU[6] = numModels;
cfgU[7] = stepsPerDispatch;
device.queue.writeBuffer(cfgBuf, 0, cfgData);

const bufBytes = N_PARAMS * numModels * 4;
const wBuf = device.createBuffer({ size: bufBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
const mBuf = device.createBuffer({ size: bufBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
const vBuf = device.createBuffer({ size: bufBytes, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
const metricsBuf = device.createBuffer({
  size: Math.max(16, numModels * 8),
  usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST | GPUBufferUsage.COPY_SRC,
});
const bindGroup = device.createBindGroup({
  layout: pipeline.getBindGroupLayout(0),
  entries: [
    { binding: 0, resource: { buffer: cfgBuf } },
    { binding: 1, resource: { buffer: wBuf } },
    { binding: 2, resource: { buffer: mBuf } },
    { binding: 3, resource: { buffer: vBuf } },
    { binding: 4, resource: { buffer: metricsBuf } },
  ],
});

const runner = createComputeBatchRunner({
  device,
  stages: [{ pipeline, bindGroups: [bindGroup], workgroups: [numModels] }],
  readout: { buffer: metricsBuf, byteOffset: 0, floatCount: numModels * 2 },
  label: "hull-nn-fused-mlp",
});

function resetState() {
  device.queue.writeBuffer(wBuf, 0, makeInitWeights(numModels, 42));
  device.queue.writeBuffer(mBuf, 0, new Float32Array(N_PARAMS * numModels));
  device.queue.writeBuffer(vBuf, 0, new Float32Array(N_PARAMS * numModels));
  device.queue.writeBuffer(metricsBuf, 0, new Float32Array(Math.max(4, numModels * 2)));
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
  const l = metrics[m * 2];
  const st = metrics[m * 2 + 1];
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
    shader: shaderFile,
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
