// Pure-.hull GPU PBR-to-HNTC neural texture baker & decoder powered by `@hull-lang/sdk`
// (`createComputeBatchRunner` + `installGpuLeakGuard`, zero GPU leaks, zero external runtime deps).

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readdirSync, readFileSync, statSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { basename, dirname, extname, join, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath, pathToFileURL } from "node:url";
import {
  decodeNtcMaterial,
  decodePng,
  encodePng,
  evalPbrPsnr,
  extractGlbPbrMaterials,
  linearToSrgb,
  NTC_DEFAULT_RES,
  NTC_MLP_PARAMS,
  NTC_RELIGHT_LIGHTS,
  NTC_TOTAL_LATENTS,
  packNtcLatentsToWords,
  packPbrMapsToSlab,
  quantizeAndPackHntc,
  renderGgxPixel,
} from "./codec.mjs";

const ROOT = dirname(fileURLToPath(import.meta.url));
const MAX_BATCH_MATS = 5;
const MLP_STRIDE = 1740;
const WGS_PER_MAT = 16;
const TILES_PER_WG = 16;

let cachedSdk = null;
async function loadHullSdk() {
  if (cachedSdk) return cachedSdk;
  const localSdk = resolve(ROOT, "../../js/hull-sdk/dist/index.js");
  if (existsSync(localSdk)) {
    cachedSdk = await import(pathToFileURL(localSdk).href);
  } else {
    cachedSdk = await import("@hull-lang/sdk");
  }
  return cachedSdk;
}

export function resolveHullBin(explicitBin) {
  if (explicitBin) return explicitBin.includes("/") || explicitBin.includes("\\") ? resolve(explicitBin) : explicitBin;
  if (process.env.HULL_BIN) {
    return process.env.HULL_BIN.includes("/") || process.env.HULL_BIN.includes("\\")
      ? resolve(process.env.HULL_BIN)
      : process.env.HULL_BIN;
  }
  const repoBin = resolve(ROOT, "../../zig-out/bin/hull");
  if (existsSync(repoBin)) return repoBin;
  return "hull";
}

export function ensureCompiledShaders(hullBin = resolveHullBin()) {
  const trainSrcMtime = Math.max(
    statSync(join(ROOT, "src/ntc_train_math.hull")).mtimeMs,
    statSync(join(ROOT, "src/ntc_train.hull")).mtimeMs,
  );
  const evalSrcMtime = statSync(join(ROOT, "src/ntc_eval.hull")).mtimeMs;

  const trainDir = join(ROOT, "dist/ntc_train");
  const evalDir = join(ROOT, "dist/ntc_eval");
  const trainWgsl = join(trainDir, "compute.wgsl");
  const trainJs = join(trainDir, "program.js");
  const evalWgsl = join(evalDir, "compute.wgsl");
  const evalJs = join(evalDir, "program.js");

  const needTrain = !existsSync(trainWgsl) || !existsSync(trainJs) || trainSrcMtime > statSync(trainWgsl).mtimeMs;
  const needEval = !existsSync(evalWgsl) || !existsSync(evalJs) || evalSrcMtime > statSync(evalWgsl).mtimeMs;

  if (needTrain) {
    execFileSync(hullBin, ["build", "src/ntc_train.hull", "--target=wasm", "--format=esm", "--out=dist/ntc_train"], {
      cwd: ROOT,
      encoding: "utf8",
    });
  }
  if (needEval) {
    execFileSync(hullBin, ["build", "src/ntc_eval.hull", "--target=wasm", "--format=esm", "--out=dist/ntc_eval"], {
      cwd: ROOT,
      encoding: "utf8",
    });
  }
  const distPkg = join(ROOT, "dist/package.json");
  if (!existsSync(distPkg)) {
    mkdirSync(join(ROOT, "dist"), { recursive: true });
    writeFileSync(distPkg, '{"type":"module"}\n');
  }
  return { trainWgsl, trainJs, evalWgsl, evalJs };
}

export async function loadDawnWebGpu(explicitPath) {
  const spec = explicitPath || process.env.HULL_DAWN_WEBGPU_PATH;
  const require = createRequire(import.meta.url);
  if (spec) {
    const resolved = spec.includes("/") || spec.includes("\\") ? resolve(spec) : spec;
    try {
      const mod = require(resolved);
      return mod.default ?? mod;
    } catch {
      const mod = await import(pathToFileURL(resolved).href);
      return mod.default ?? mod;
    }
  }
  try {
    const mod = require("webgpu");
    return mod.default ?? mod;
  } catch {
    throw new Error(
      "WebGPU (Dawn) runtime not found. Install the `webgpu` npm package or set HULL_DAWN_WEBGPU_PATH=/path/to/webgpu/index.js",
    );
  }
}

let cachedDawnGpu = null;

async function openGpuDevice(dawnPath) {
  const { installGpuLeakGuard } = await loadHullSdk();
  if (!cachedDawnGpu) {
    const webgpu = await loadDawnWebGpu(dawnPath);
    const { create, globals } = webgpu;
    Object.assign(globalThis, globals);
    cachedDawnGpu = create([]);
  }
  const adapter = await cachedDawnGpu.requestAdapter({ powerPreference: "high-performance" });
  if (!adapter) throw new Error("No WebGPU adapter available");
  if (!adapter.features.has("shader-f16")) {
    throw new Error("WebGPU adapter lacks required `shader-f16` feature for SRAM-resident hull-ntc trainer/decoder");
  }
  const device = await adapter.requestDevice({ requiredFeatures: ["shader-f16"] });
  const guard = installGpuLeakGuard(device, { exposeGlobal: false });
  return { adapter, device, guard };
}

async function createComputePipe(device, code, entryPoint) {
  device.pushErrorScope("validation");
  let scopePopped = false;
  try {
    const module = device.createShaderModule({ label: `hull-ntc:${entryPoint}`, code });
    const info = await module.getCompilationInfo();
    for (const m of info.messages) {
      if (m.type === "error") throw new Error(`WGSL ${entryPoint} L${m.lineNum}: ${m.message}`);
    }
    const pipeline = await device.createComputePipelineAsync({
      layout: "auto",
      compute: { module, entryPoint },
    });
    const err = await device.popErrorScope();
    scopePopped = true;
    if (err) throw new Error(`WebGPU pipeline validation failed (${entryPoint}): ${err.message}`);
    return pipeline;
  } finally {
    if (!scopePopped) {
      await device.popErrorScope().catch(() => {});
    }
  }
}

function logitClamped(p) {
  const c = Math.max(0.01, Math.min(0.99, p));
  return Math.max(-4.0, Math.min(4.0, Math.log(c / (1 - c))));
}

function computeSlabChannelMeans(slab, res = NTC_DEFAULT_RES) {
  const count = res * res;
  const sums = new Float64Array(8);
  for (let i = 0; i < count; i++) {
    const o = i * 8;
    for (let c = 0; c < 8; c++) sums[c] += slab[o + c] ?? 0;
  }
  const means = new Float32Array(8);
  for (let c = 0; c < 8; c++) means[c] = sums[c] / Math.max(count, 1);
  return means;
}

/** He/Kaiming initialization for ReLU MLP with positive hidden biases and GT-mean output bias init. */
function makeInitMlp(seed, meanChannels) {
  let s = (seed >>> 0) || 1;
  const randn = () => {
    const nx = () => {
      s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
      return Math.max(s / 4294967296, 1e-7);
    };
    return Math.sqrt(-2 * Math.log(nx())) * Math.cos(2 * Math.PI * nx());
  };
  const w = new Float32Array(MLP_STRIDE);
  const s1 = Math.sqrt(2.0 / 12.0) * 0.7;
  const s2 = Math.sqrt(2.0 / 32.0) * 0.7;
  const s3 = Math.sqrt(1.0 / 32.0) * 0.5;
  for (let i = 0; i < 384; i++) w[i] = randn() * s1;
  for (let i = 384; i < 416; i++) w[i] = 0.1;
  for (let i = 416; i < 1440; i++) w[i] = randn() * s2;
  for (let i = 1440; i < 1472; i++) w[i] = 0.1;
  for (let i = 1472; i < 1728; i++) w[i] = randn() * s3;
  for (let c = 0; c < 8; c++) w[1728 + c] = logitClamped(meanChannels ? meanChannels[c] : 0.5);
  return w;
}

function makeInitLatents(seed) {
  let s = (seed >>> 0) || 1;
  const arr = new Float32Array(NTC_TOTAL_LATENTS);
  for (let i = 0; i < NTC_TOTAL_LATENTS; i++) {
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    const u1 = Math.max(s / 4294967296, 1e-7);
    s = (Math.imul(s, 1664525) + 1013904223) >>> 0;
    const u2 = s / 4294967296;
    const v = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2) * 0.2;
    arr[i] = Math.max(-0.8, Math.min(0.8, v));
  }
  return arr;
}

function loadMaybeFile(input) {
  if (typeof input === "string") {
    return decodePng(readFileSync(input));
  }
  return input;
}

function resolveItemSlab(item, res = NTC_DEFAULT_RES) {
  if (item.slab instanceof Float32Array) {
    if (item.slab.length !== res * res * 8) {
      throw new RangeError(`slab length=${item.slab.length} != expected ${res * res * 8}`);
    }
    return item.slab;
  }
  return packPbrMapsToSlab({
    albedo: loadMaybeFile(item.albedo),
    normal: loadMaybeFile(item.normal),
    ao: loadMaybeFile(item.ao),
    roughness: loadMaybeFile(item.roughness),
    metallic: loadMaybeFile(item.metallic),
    orm: loadMaybeFile(item.orm),
    res,
    albedoIsSrgb: item.albedoIsSrgb ?? true,
    factors: item.factors,
  });
}

function validateDecodeRes(res) {
  if (!Number.isInteger(res) || res < 1 || res > NTC_DEFAULT_RES) {
    throw new RangeError(`decodeHntcGpu requires integer res in [1, ${NTC_DEFAULT_RES}] (got ${String(res)})`);
  }
}

async function runEvalOnDevice(device, pipeEval, E, data, res = NTC_DEFAULT_RES) {
  validateDecodeRes(res);
  const latWords = packNtcLatentsToWords(data);
  const cfgData = new ArrayBuffer(E.NtcDecodeCfg.byteLength);
  const dv = new DataView(cfgData);
  const d0 = E.NtcDecodeCfg.columns.dims0.relOffset;
  const q0 = E.NtcDecodeCfg.columns.quant0.relOffset;
  dv.setFloat32(d0 + 0, res, true);
  dv.setFloat32(d0 + 4, res, true);
  dv.setFloat32(d0 + 8, data.mode === "int8" ? 1 : 0, true);
  dv.setFloat32(d0 + 12, 0, true);
  dv.setFloat32(q0 + 0, data.coarseScale, true);
  dv.setFloat32(q0 + 4, data.coarseMin, true);
  dv.setFloat32(q0 + 8, data.fineScale, true);
  dv.setFloat32(q0 + 12, data.fineMin, true);

  const mapBytes = res * res * 4;
  const slabBytes = res * res * 8 * 4;
  const { UNIFORM, STORAGE, COPY_DST, COPY_SRC, MAP_READ } = GPUBufferUsage;
  const ownedBuffers = [];
  const mkBuf = (desc) => {
    const b = device.createBuffer(desc);
    ownedBuffers.push(b);
    return b;
  };

  device.pushErrorScope("validation");
  let scopePopped = false;
  try {
    const cfgBuf = mkBuf({ size: E.NtcDecodeCfg.byteLength, usage: UNIFORM | COPY_DST });
    const wBuf = mkBuf({ size: E.NtcWeights.byteLength, usage: STORAGE | COPY_DST });
    const latBuf = mkBuf({ size: E.NtcLatents.byteLength, usage: STORAGE | COPY_DST });
    const mapsBuf = mkBuf({ size: E.NtcDecodedMaps.byteLength, usage: STORAGE | COPY_SRC });
    const slabBuf = mkBuf({ size: E.NtcDecodedSlab.byteLength, usage: STORAGE | COPY_SRC });
    const albRead = mkBuf({ size: mapBytes, usage: MAP_READ | COPY_DST });
    const nrmRead = mkBuf({ size: mapBytes, usage: MAP_READ | COPY_DST });
    const ormRead = mkBuf({ size: mapBytes, usage: MAP_READ | COPY_DST });
    const slabRead = mkBuf({ size: slabBytes, usage: MAP_READ | COPY_DST });

    device.queue.writeBuffer(cfgBuf, 0, cfgData);
    device.queue.writeBuffer(wBuf, E.NtcWeights.columns.w.relOffset, data.weightsF16);
    device.queue.writeBuffer(latBuf, E.NtcLatents.columns.words.relOffset, latWords);

    const bg = device.createBindGroup({
      layout: pipeEval.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: cfgBuf } },
        { binding: 1, resource: { buffer: wBuf } },
        { binding: 2, resource: { buffer: latBuf } },
        { binding: 3, resource: { buffer: mapsBuf } },
        { binding: 4, resource: { buffer: slabBuf } },
      ],
    });

    const t0 = performance.now();
    const enc = device.createCommandEncoder();
    const pass = enc.beginComputePass();
    pass.setPipeline(pipeEval);
    pass.setBindGroup(0, bg);
    pass.dispatchWorkgroups(Math.ceil(res / 8), Math.ceil(res / 8), 1);
    pass.end();
    enc.copyBufferToBuffer(mapsBuf, E.NtcDecodedMaps.columns.albedo_rgba.relOffset, albRead, 0, mapBytes);
    enc.copyBufferToBuffer(mapsBuf, E.NtcDecodedMaps.columns.normal_rgba.relOffset, nrmRead, 0, mapBytes);
    enc.copyBufferToBuffer(mapsBuf, E.NtcDecodedMaps.columns.orm_rgba.relOffset, ormRead, 0, mapBytes);
    enc.copyBufferToBuffer(slabBuf, E.NtcDecodedSlab.columns.v.relOffset, slabRead, 0, slabBytes);
    device.queue.submit([enc.finish()]);

    const valErr = await device.popErrorScope();
    scopePopped = true;
    if (valErr) throw new Error(`WebGPU eval execution validation failed: ${valErr.message}`);

    await Promise.all([
      albRead.mapAsync(GPUMapMode.READ),
      nrmRead.mapAsync(GPUMapMode.READ),
      ormRead.mapAsync(GPUMapMode.READ),
      slabRead.mapAsync(GPUMapMode.READ),
    ]);
    const albedoRgba = new Uint8Array(albRead.getMappedRange().slice(0));
    const normalRgba = new Uint8Array(nrmRead.getMappedRange().slice(0));
    const ormRgba = new Uint8Array(ormRead.getMappedRange().slice(0));
    const slab = new Float32Array(slabRead.getMappedRange().slice(0));
    albRead.unmap();
    nrmRead.unmap();
    ormRead.unmap();
    slabRead.unmap();
    return { slab, albedoRgba, normalRgba, ormRgba, elapsedMs: performance.now() - t0 };
  } finally {
    if (!scopePopped) {
      await device.popErrorScope().catch(() => {});
    }
    for (const b of ownedBuffers) b.destroy();
  }
}

async function runTrainBatchOnDevice(device, pipes, T, slabs, opts) {
  const { createComputeBatchRunner } = await loadHullSdk();
  const numMats = slabs.length;
  const res = opts.res ?? NTC_DEFAULT_RES;
  const steps = opts.steps ?? 1500;
  const mode = opts.mode ?? "int4";
  const qLevels = mode === "int8" ? 255.0 : 15.0;
  const lrMax = opts.lrMax ?? 0.018;
  const lrMin = opts.lrMin ?? 0.0008;
  const quantStart = opts.quantStart ?? Math.floor(steps / 5);
  const seedBase = opts.seed ?? 101;
  const stepsPerSubmit = Math.min(steps, opts.stepsPerSubmit ?? 150);

  const gtAll = new Float32Array(numMats * res * res * 8);
  const mlpInitAll = new Float32Array(numMats * MLP_STRIDE);
  const latInitAll = new Float32Array(numMats * NTC_TOTAL_LATENTS);
  for (let i = 0; i < numMats; i++) {
    gtAll.set(slabs[i], i * res * res * 8);
    const means = computeSlabChannelMeans(slabs[i], res);
    mlpInitAll.set(makeInitMlp(seedBase + i * 37, means), i * MLP_STRIDE);
    latInitAll.set(makeInitLatents(seedBase * 7 + i * 53), i * NTC_TOTAL_LATENTS);
  }

  const cfgBytes = new ArrayBuffer(T.NtcCfg.byteLength);
  const dv = new DataView(cfgBytes);
  const c = T.NtcCfg.columns;
  dv.setFloat32(c.lr_max.relOffset, lrMax, true);
  dv.setFloat32(c.lr_min.relOffset, lrMin, true);
  dv.setFloat32(c.beta1.relOffset, 0.9, true);
  dv.setFloat32(c.beta2.relOffset, 0.999, true);
  dv.setFloat32(c.eps.relOffset, 1e-8, true);
  dv.setFloat32(c.q_levels.relOffset, qLevels, true);
  dv.setUint32(c.total_steps.relOffset, steps, true);
  dv.setUint32(c.quant_start.relOffset, quantStart, true);
  dv.setUint32(c.wgs_per_mat.relOffset, WGS_PER_MAT, true);
  dv.setUint32(c.tiles_per_wg.relOffset, TILES_PER_WG, true);
  dv.setUint32(c.num_mats.relOffset, numMats, true);
  dv.setUint32(c.res.relOffset, res, true);

  const { UNIFORM, STORAGE, COPY_DST, COPY_SRC, MAP_READ } = GPUBufferUsage;
  const ownedBuffers = [];
  const mkBuf = (desc) => {
    const b = device.createBuffer(desc);
    ownedBuffers.push(b);
    return b;
  };
  const mkS = (size, extra = 0) => mkBuf({ size, usage: STORAGE | COPY_DST | extra });

  let runner = null;
  device.pushErrorScope("validation");
  let scopePopped = false;

  try {
    const cfgBuf = mkBuf({ size: T.NtcCfg.byteLength, usage: UNIFORM | COPY_DST });
    const gtBuf = mkS(T.GtTex.byteLength);
    const mlpBuf = mkS(T.MlpState.byteLength, COPY_SRC);
    const mlpPgBuf = mkS(T.MlpPgrad.byteLength);
    const latBuf = mkS(T.LatState.byteLength, COPY_SRC);
    const latGBuf = mkS(T.LatGrad.byteLength);
    const stBuf = mkS(T.NtcState.byteLength, COPY_SRC);
    const mlpRead = mkBuf({ size: numMats * MLP_STRIDE * 4, usage: MAP_READ | COPY_DST });
    const latRead = mkBuf({ size: numMats * NTC_TOTAL_LATENTS * 4, usage: MAP_READ | COPY_DST });

    device.queue.writeBuffer(cfgBuf, 0, cfgBytes);
    device.queue.writeBuffer(gtBuf, T.GtTex.columns.v.relOffset, gtAll);
    device.queue.writeBuffer(mlpBuf, T.MlpState.columns.w.relOffset, mlpInitAll);
    device.queue.writeBuffer(latBuf, T.LatState.columns.w.relOffset, latInitAll);

    const bgFwd = device.createBindGroup({
      layout: pipes.fwdBwd.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: cfgBuf } },
        { binding: 1, resource: { buffer: gtBuf } },
        { binding: 2, resource: { buffer: mlpBuf } },
        { binding: 3, resource: { buffer: mlpPgBuf } },
        { binding: 4, resource: { buffer: latBuf } },
        { binding: 5, resource: { buffer: latGBuf } },
        { binding: 6, resource: { buffer: stBuf } },
      ],
    });
    const bgLat = device.createBindGroup({
      layout: pipes.adamLat.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: cfgBuf } },
        { binding: 4, resource: { buffer: latBuf } },
        { binding: 5, resource: { buffer: latGBuf } },
        { binding: 6, resource: { buffer: stBuf } },
      ],
    });
    const bgMlp = device.createBindGroup({
      layout: pipes.adamMlp.getBindGroupLayout(0),
      entries: [
        { binding: 0, resource: { buffer: cfgBuf } },
        { binding: 2, resource: { buffer: mlpBuf } },
        { binding: 3, resource: { buffer: mlpPgBuf } },
        { binding: 6, resource: { buffer: stBuf } },
      ],
    });

    runner = createComputeBatchRunner({
      device,
      stages: [
        { pipeline: pipes.fwdBwd, bindGroups: [bgFwd], workgroups: [numMats * WGS_PER_MAT] },
        { pipeline: pipes.adamLat, bindGroups: [bgLat], workgroups: [(numMats * NTC_TOTAL_LATENTS) / 128] },
        { pipeline: pipes.adamMlp, bindGroups: [bgMlp], workgroups: [numMats] },
      ],
      readout: { buffer: stBuf, byteOffset: T.NtcState.columns.step.relOffset, floatCount: numMats },
      label: `hull-ntc-train-m${numMats}`,
    });

    await device.queue.onSubmittedWorkDone();
    const t0 = performance.now();
    const summary = await runner.runBatches(steps, stepsPerSubmit, opts.onProgress);
    const bakeMs = performance.now() - t0;

    const enc = device.createCommandEncoder();
    enc.copyBufferToBuffer(mlpBuf, T.MlpState.columns.w.relOffset, mlpRead, 0, numMats * MLP_STRIDE * 4);
    enc.copyBufferToBuffer(latBuf, T.LatState.columns.w.relOffset, latRead, 0, numMats * NTC_TOTAL_LATENTS * 4);
    device.queue.submit([enc.finish()]);

    const valErr = await device.popErrorScope();
    scopePopped = true;
    if (valErr) throw new Error(`WebGPU train execution validation failed: ${valErr.message}`);

    await Promise.all([mlpRead.mapAsync(GPUMapMode.READ), latRead.mapAsync(GPUMapMode.READ)]);
    const mlpAll = new Float32Array(mlpRead.getMappedRange().slice(0));
    const latAll = new Float32Array(latRead.getMappedRange().slice(0));
    mlpRead.unmap();
    latRead.unmap();

    return {
      bakeMs,
      mlpAll,
      latAll,
      completedSteps: summary.totalSteps,
      stoppedEarly: summary.stoppedEarly,
    };
  } finally {
    if (!scopePopped) {
      await device.popErrorScope().catch(() => {});
    }
    if (runner) runner.dispose();
    for (const b of ownedBuffers) b.destroy();
  }
}

/**
 * Bakes a batch of PBR material items on GPU in bounded-memory chunks of <= 5 materials.
 * Pass `retainMaps: false` and/or `onMaterialComplete` to stream large GLB batches with bounded host RAM.
 */
export async function bakeBatchToHntc(items, opts = {}) {
  if (!Array.isArray(items) || items.length === 0) {
    throw new RangeError("bakeBatchToHntc requires at least one material item");
  }
  const mode = opts.mode ?? "int4";
  const steps = opts.steps ?? 1500;
  const res = opts.res ?? NTC_DEFAULT_RES;
  const retainMaps = opts.retainMaps !== false;
  if (res !== NTC_DEFAULT_RES) {
    throw new RangeError(`hull-ntc GPU trainer currently requires res=${NTC_DEFAULT_RES} (got ${res})`);
  }
  if (mode !== "int4" && mode !== "int8") {
    throw new RangeError(`Invalid mode "${mode}" (expected "int4" or "int8")`);
  }
  if (!Number.isInteger(steps) || steps < 1) {
    throw new RangeError(`Invalid steps=${steps} (expected positive integer)`);
  }

  const hullBin = resolveHullBin(opts.hullBin);
  const { trainWgsl, trainJs, evalWgsl, evalJs } = ensureCompiledShaders(hullBin);
  const { HULL_LAYOUT: TRAIN_LAYOUT } = await import(pathToFileURL(trainJs).href);
  const { HULL_LAYOUT: EVAL_LAYOUT } = await import(pathToFileURL(evalJs).href);
  const T = TRAIN_LAYOUT.tables;
  const E = EVAL_LAYOUT.tables;

  const { adapter, device, guard } = await openGpuDevice(opts.dawnPath);
  const results = [];
  let totalBakeMs = 0;

  try {
    const trainCode = readFileSync(trainWgsl, "utf8");
    const evalCode = readFileSync(evalWgsl, "utf8");
    const pipes = {
      fwdBwd: await createComputePipe(device, trainCode, "ntc_fwd_bwd"),
      adamMlp: await createComputePipe(device, trainCode, "ntc_adam_mlp"),
      adamLat: await createComputePipe(device, trainCode, "ntc_adam_latents"),
    };
    const pipeEval = await createComputePipe(device, evalCode, "decode_ntc_material");

    for (let start = 0; start < items.length; start += MAX_BATCH_MATS) {
      const end = Math.min(items.length, start + MAX_BATCH_MATS);
      // Resolve slabs only for the active <=5 chunk to keep host memory bounded
      const chunkSlabs = [];
      for (let idx = start; idx < end; idx++) {
        chunkSlabs.push(resolveItemSlab(items[idx], res));
      }

      const { bakeMs, mlpAll, latAll, completedSteps, stoppedEarly } = await runTrainBatchOnDevice(
        device,
        pipes,
        T,
        chunkSlabs,
        { ...opts, mode, steps, res },
      );
      totalBakeMs += bakeMs;
      const perMatMs = bakeMs / chunkSlabs.length;

      for (let i = 0; i < chunkSlabs.length; i++) {
        const idx = start + i;
        const mlpSlice = mlpAll.subarray(i * MLP_STRIDE, i * MLP_STRIDE + NTC_MLP_PARAMS);
        const latSlice = latAll.subarray(i * NTC_TOTAL_LATENTS, (i + 1) * NTC_TOTAL_LATENTS);
        const { data, blob } = quantizeAndPackHntc(mlpSlice, latSlice, mode);

        const decoded = await runEvalOnDevice(device, pipeEval, E, data, res);
        const metrics = evalPbrPsnr(decoded.slab, chunkSlabs[i], res, res);
        const fullResult = {
          name: items[idx].name ?? `material_${idx}`,
          index: items[idx].index ?? idx,
          mode,
          steps: completedSteps,
          requestedSteps: steps,
          stoppedEarly,
          bakeMs: Number(perMatMs.toFixed(1)),
          decodeMs: Number(decoded.elapsedMs.toFixed(2)),
          blob,
          data,
          metrics,
          gtSlab: chunkSlabs[i],
          decodedSlab: decoded.slab,
          albedoRgba: decoded.albedoRgba,
          normalRgba: decoded.normalRgba,
          ormRgba: decoded.ormRgba,
        };

        if (typeof opts.onMaterialComplete === "function") {
          await opts.onMaterialComplete(fullResult);
        }

        if (retainMaps) {
          results.push(fullResult);
        } else {
          results.push({
            name: fullResult.name,
            index: fullResult.index,
            mode: fullResult.mode,
            steps: fullResult.steps,
            requestedSteps: fullResult.requestedSteps,
            stoppedEarly: fullResult.stoppedEarly,
            bakeMs: fullResult.bakeMs,
            decodeMs: fullResult.decodeMs,
            blob: fullResult.blob,
            metrics: fullResult.metrics,
          });
        }
        chunkSlabs[i] = null;
      }
    }

    await device.queue.onSubmittedWorkDone();
    const leaks = guard.getStats();
    guard.dispose();
    device.destroy();
    void adapter;
    if (leaks.liveBuffers !== 0 || leaks.liveTextures !== 0) {
      throw new Error(`GPU resource leak detected: ${JSON.stringify(leaks)}`);
    }
    return {
      materials: results,
      totalBakeMs: Number(totalBakeMs.toFixed(1)),
      gpuLeaks: leaks.liveBuffers + leaks.liveTextures,
    };
  } catch (err) {
    guard.dispose();
    device.destroy();
    void adapter;
    throw err;
  }
}

/** Bakes a single PBR material (maps or pre-packed slab) into a 52,688 B (INT4) or 101,840 B (INT8) HNTC v1 blob. */
export async function bakePbrToHntc(opts = {}) {
  const { materials, totalBakeMs, gpuLeaks } = await bakeBatchToHntc(
    [
      {
        name: opts.name ?? "material",
        albedo: opts.albedo,
        normal: opts.normal,
        ao: opts.ao,
        roughness: opts.roughness,
        metallic: opts.metallic,
        orm: opts.orm,
        slab: opts.slab,
        albedoIsSrgb: opts.albedoIsSrgb,
        factors: opts.factors,
      },
    ],
    opts,
  );
  return { ...materials[0], totalBakeMs, gpuLeaks };
}

/** Decodes an HNTC v1 blob on GPU using `src/ntc_eval.hull` (`0` GPU leaks). */
export async function decodeHntcGpu(blobBytes, opts = {}) {
  const res = opts.res ?? NTC_DEFAULT_RES;
  validateDecodeRes(res);
  const data = decodeNtcMaterial(blobBytes);
  const hullBin = resolveHullBin(opts.hullBin);
  const { evalWgsl, evalJs } = ensureCompiledShaders(hullBin);
  const { HULL_LAYOUT: EVAL_LAYOUT } = await import(pathToFileURL(evalJs).href);
  const E = EVAL_LAYOUT.tables;
  const { adapter, device, guard } = await openGpuDevice(opts.dawnPath);
  try {
    const evalCode = readFileSync(evalWgsl, "utf8");
    const pipeEval = await createComputePipe(device, evalCode, "decode_ntc_material");
    const out = await runEvalOnDevice(device, pipeEval, E, data, res);
    await device.queue.onSubmittedWorkDone();
    const leaks = guard.getStats();
    guard.dispose();
    device.destroy();
    void adapter;
    if (leaks.liveBuffers !== 0 || leaks.liveTextures !== 0) {
      throw new Error(`GPU resource leak detected in decodeHntcGpu: ${JSON.stringify(leaks)}`);
    }
    return { ...out, data, gpuLeaks: leaks.liveBuffers + leaks.liveTextures };
  } catch (err) {
    guard.dispose();
    device.destroy();
    void adapter;
    throw err;
  }
}

// ============================================================================
// PBR Directory Auto-Detection (AmbientCG, Poly Haven, Substance, Blender)
// ============================================================================

const MAP_PATTERNS = {
  albedo: [
    /(?:^|[_\-\s.])(albedo|base[_\-\s]?color|color|col|diffuse|diff|bc)(?:[_\-\s.]|$)/i,
    /(albedo|basecolor|color|diffuse)/i,
  ],
  normal: [
    /(?:^|[_\-\s.])(normal[_\-\s]?gl|nrm[_\-\s]?gl)(?:[_\-\s.]|$)/i,
    /(?:^|[_\-\s.])(normal|norm|nrm)(?:[_\-\s.]|$)/i,
    /(normal|nrm)/i,
  ],
  // Token-bounded ORM/ARM/MetallicRoughness only (avoids matching "orm" inside "Normal" and rejects RMA/MRAO channel swaps)
  orm: [
    /(?:^|[_\-\s.])(orm|arm|metallic[_\-\s]?roughness)(?:[_\-\s.]|$)/i,
  ],
  roughness: [
    /(?:^|[_\-\s.])(roughness|rough|rgh)(?:[_\-\s.]|$)/i,
    /(rough)/i,
  ],
  metallic: [
    /(?:^|[_\-\s.])(metallic|metalness|metal|met)(?:[_\-\s.]|$)/i,
    /(metal)/i,
  ],
  ao: [
    /(?:^|[_\-\s.])(ambient[_\-\s]?occlusion|occlusion|ao|occ)(?:[_\-\s.]|$)/i,
    /(occlusion)/i,
  ],
};

function isPackedOrmStem(stem) {
  return /(?:^|[_\-\s.])(orm|arm|metallic[_\-\s]?roughness)(?:[_\-\s.]|$)/i.test(stem);
}

function findBestMapFile(pngFiles, role) {
  const patterns = MAP_PATTERNS[role];
  for (const re of patterns) {
    const matches = pngFiles.filter((f) => {
      const stem = basename(f, extname(f));
      if (role === "normal" && /normal[_\-\s]?dx/i.test(stem) && pngFiles.some((g) => /normal[_\-\s]?gl/i.test(g))) {
        return false;
      }
      if ((role === "roughness" || role === "metallic") && isPackedOrmStem(stem)) {
        return false;
      }
      return re.test(stem);
    });
    if (matches.length > 0) {
      matches.sort((a, b) => a.length - b.length || a.localeCompare(b));
      return matches[0];
    }
  }
  return null;
}

/** Auto-detects standard PBR PNG texture maps in a directory with optional explicit overrides. */
export function detectPbrDirectoryMaps(dirPath, overrides = {}) {
  const absDir = resolve(dirPath);
  const entries = readdirSync(absDir, { withFileTypes: true });
  const pngFiles = entries
    .filter((e) => e.isFile() && extname(e.name).toLowerCase() === ".png")
    .map((e) => join(absDir, e.name));

  const detected = {
    albedo: overrides.albedo ? resolve(overrides.albedo) : findBestMapFile(pngFiles, "albedo"),
    normal: overrides.normal ? resolve(overrides.normal) : findBestMapFile(pngFiles, "normal"),
    orm: overrides.orm ? resolve(overrides.orm) : findBestMapFile(pngFiles, "orm"),
    roughness: overrides.roughness ? resolve(overrides.roughness) : findBestMapFile(pngFiles, "roughness"),
    metallic: overrides.metallic ? resolve(overrides.metallic) : findBestMapFile(pngFiles, "metallic"),
    ao: overrides.ao ? resolve(overrides.ao) : findBestMapFile(pngFiles, "ao"),
  };

  if (!detected.albedo && !detected.normal && !detected.orm && !detected.roughness && !detected.metallic && !detected.ao) {
    throw new Error(`No PBR PNG maps detected in "${absDir}" (found ${pngFiles.length} PNG files)`);
  }
  return detected;
}

/** Auto-detects PBR PNG maps in `dirPath` and bakes them into an HNTC v1 blob. */
export async function bakeDirectoryToHntc(dirPath, opts = {}) {
  const detectedMaps = detectPbrDirectoryMaps(dirPath, opts);
  const name = opts.name ?? basename(resolve(dirPath));
  const res = await bakePbrToHntc({
    ...opts,
    name,
    albedo: detectedMaps.albedo,
    normal: detectedMaps.normal,
    orm: detectedMaps.orm,
    roughness: detectedMaps.roughness,
    metallic: detectedMaps.metallic,
    ao: detectedMaps.ao,
  });
  return { ...res, detectedMaps };
}

/** Extracts all embedded PBR materials from a `.glb` file and bakes each to HNTC v1 in bounded-memory GPU batches. */
export async function bakeGlbToHntc(glbPath, opts = {}) {
  const glbBytes = readFileSync(resolve(glbPath));
  const extracted = extractGlbPbrMaterials(glbBytes);
  if (extracted.length === 0) {
    throw new Error(`GLB "${glbPath}" contains 0 materials`);
  }
  const items = extracted.map((m) => ({
    name: m.name,
    index: m.index,
    albedo: m.maps.albedo,
    normal: m.maps.normal,
    ao: m.maps.ao,
    roughness: m.maps.roughness,
    metallic: m.maps.metallic,
    orm: m.maps.orm,
    factors: m.factors,
  }));
  return bakeBatchToHntc(items, opts);
}

/** Renders a side-by-side 2x4 comparison PNG (GT top vs HNTC bottom: Albedo, Normal, ORM, GGX Relit). */
export function renderComparisonPreviewPng(gtSlab, decodedSlab, res = NTC_DEFAULT_RES) {
  const tile = 256;
  const pad = 12;
  const gap = 8;
  const cols = 4;
  const rows = gtSlab ? 2 : 1;
  const w = pad * 2 + cols * tile + (cols - 1) * gap;
  const h = pad * 2 + rows * tile + (rows - 1) * gap;
  const rgb = new Uint8Array(w * h * 3);
  rgb.fill(16);

  const ld = NTC_RELIGHT_LIGHTS[0];
  const slabs = gtSlab ? [gtSlab, decodedSlab] : [decodedSlab];

  for (let row = 0; row < slabs.length; row++) {
    const slab = slabs[row];
    const oy = pad + row * (tile + gap);
    for (let col = 0; col < 4; col++) {
      const ox = pad + col * (tile + gap);
      for (let y = 0; y < tile; y++) {
        const sy = Math.min(res - 1, Math.floor((y / tile) * res));
        for (let x = 0; x < tile; x++) {
          const sx = Math.min(res - 1, Math.floor((x / tile) * res));
          const o = (sy * res + sx) * 8;
          let r = 0, g = 0, b = 0;
          if (col === 0) {
            r = Math.round(linearToSrgb(slab[o]) * 255);
            g = Math.round(linearToSrgb(slab[o + 1]) * 255);
            b = Math.round(linearToSrgb(slab[o + 2]) * 255);
          } else if (col === 1) {
            const nx = slab[o + 3] * 2 - 1;
            const ny = slab[o + 4] * 2 - 1;
            const nz = Math.sqrt(Math.max(1 - nx * nx - ny * ny, 0.0001));
            r = Math.round(slab[o + 3] * 255);
            g = Math.round(slab[o + 4] * 255);
            b = Math.round((nz * 0.5 + 0.5) * 255);
          } else if (col === 2) {
            r = Math.round(slab[o + 5] * 255);
            g = Math.round(slab[o + 6] * 255);
            b = Math.round(slab[o + 7] * 255);
          } else {
            const [lr, lg, lb] = renderGgxPixel(
              slab[o], slab[o + 1], slab[o + 2], slab[o + 3],
              slab[o + 4], slab[o + 5], slab[o + 6], slab[o + 7],
              ld,
            );
            r = Math.round(linearToSrgb(lr) * 255);
            g = Math.round(linearToSrgb(lg) * 255);
            b = Math.round(linearToSrgb(lb) * 255);
          }
          const di = ((oy + y) * w + (ox + x)) * 3;
          rgb[di] = r;
          rgb[di + 1] = g;
          rgb[di + 2] = b;
        }
      }
    }
  }
  return encodePng(w, h, rgb, 3);
}
