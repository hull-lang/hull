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

const numModels = parseArgInt("--models", 1);
const totalSteps = parseArgInt("--steps", 2000);
const forceNoSubgroups = process.argv.includes("--no-subgroups");

const gpu = create([]);
const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
if (!adapter) throw new Error("No WebGPU adapter available");
const hasF16 = adapter.features.has("shader-f16");
const hasSubgroups = !forceNoSubgroups && adapter.features.has("subgroups");
const reqFeatures = [];
if (hasF16) reqFeatures.push("shader-f16");
if (hasSubgroups) reqFeatures.push("subgroups");
const device = await adapter.requestDevice({ requiredFeatures: reqFeatures });

const shaderFile = hasSubgroups ? "src/fused_mlp_train_subgroups.wgsl" : "src/fused_mlp_train.wgsl";
const wgsl = readFileSync(join(ROOT, shaderFile), "utf8");
const code = hasF16
  ? wgsl
  : wgsl.replace("enable f16;", "").replaceAll("vec4h(", "vec4f(").replaceAll("f16(", "f32(").replaceAll("array<f16,", "array<f32,").replaceAll("array<vec4h,", "array<vec4f,");
const module = device.createShaderModule({ code });
const info = await module.getCompilationInfo();
for (const m of info.messages) {
  if (m.type === "error") throw new Error(`WGSL error L${m.lineNum}: ${m.message}`);
}
const pipeline = device.createComputePipeline({ layout: "auto", compute: { module, entryPoint: "train_step" } });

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

// Warmup 250 steps
resetState();
await runner.runBatch(250);

// Timed run in 1 batched submit
resetState();
const t0 = performance.now();
const metrics = await runner.runBatch(totalSteps);
const elapsedMs = performance.now() - t0;

let meanLoss = 0;
let maxLoss = 0;
for (let m = 0; m < numModels; m++) {
  const l = metrics?.[m * 2] ?? Number.NaN;
  meanLoss += l;
  if (l > maxLoss) maxLoss = l;
}
meanLoss /= numModels;

const totalModelSteps = totalSteps * numModels;
console.log(
  JSON.stringify({
    engine: "hull-dawn-webgpu",
    shader: shaderFile,
    hasF16,
    hasSubgroups,
    numModels,
    paramsPerModel: N_PARAMS,
    totalSteps,
    totalModelSteps,
    batchSize: 256,
    elapsedMs: Number(elapsedMs.toFixed(2)),
    usPerStep: Number(((elapsedMs * 1000) / totalSteps).toFixed(2)),
    usPerModelStep: Number(((elapsedMs * 1000) / totalModelSteps).toFixed(2)),
    meanFinalLoss: Number(meanLoss.toFixed(6)),
    maxFinalLoss: Number(maxLoss.toFixed(6)),
    finalStep: metrics?.[1] ?? 0,
  }),
);

runner.dispose();
device.destroy();
