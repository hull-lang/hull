// Headless WebGPU (Dawn/Metal/Vulkan) frame capture, HDR sub-frame accumulation, and temporal VQA strips.
// Video recording is implemented in `./capture_record.ts` and re-exported here for a single stable surface.

import { execFileSync } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, extname, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import {
  installGpuLeakGuard,
  stratifiedShutterOffset,
  type GpuDestroyableLike,
  type GpuLeakGuardDeviceLike,
  type GpuRenderPassDescriptorLike,
  type GpuResourceStats,
  type GpuUncapturedErrorEventLike,
} from "@hull-lang/sdk";
import { resolveHullBin } from "./compiler";
import { parseAtFrame, type DeliveryReport, type HeadlessParams } from "./capture_delivery";
import { accumulateAlignedSubframe, resolveAccumToRgba8, type HdrTonemapMode } from "./capture_hdr";
import {
  createGpuFrameAccumulator,
  GPU_TEXTURE_USAGE_TEXTURE_BINDING,
  supportsGpuFrameAccumulator,
  type GpuFrameAccumulator,
} from "./capture_gpu_accum";
import { hull } from "./plugin";
import { alignBytesPerRow, encodeRgbaPng, unpackAlignedRgbaRows } from "./png";
import { processWgslFile } from "./wgsl";

export {
  formatCaptureHelp,
  formatCaptureReport,
  formatRecordHelp,
  formatRecordReport,
  parseCaptureArgs,
  parseRecordArgs,
  type ParsedCaptureCli,
  type ParsedRecordCli,
} from "./capture_cli";
export { recordHeadlessVideo } from "./capture_record";
export type {
  AudioDeliveryMetrics,
  ContainerVerificationResult,
  DeliveryGateThresholds,
  DeliveryReport,
  FrameMadOutlier,
  HeadlessParams,
  HeadlessParamValue,
  VideoContinuityMetrics,
} from "./capture_delivery";
export type { HdrTonemapMode } from "./capture_hdr";

export const GPU_TEXTURE_USAGE_COPY_SRC = 0x01;
export const GPU_TEXTURE_USAGE_RENDER_ATTACHMENT = 0x10;
export const GPU_BUFFER_USAGE_MAP_READ = 0x0001;
export const GPU_BUFFER_USAGE_COPY_DST = 0x0008;
export const GPU_BUFFER_USAGE_UNIFORM = 0x0040;
export const GPU_MAP_MODE_READ = 0x0001;

export type HeadlessColorFormat = "rgba8unorm" | "rgba16float";
export type RecordCodec = "h264" | "hevc" | "prores";

export interface HeadlessTextureLike extends GpuDestroyableLike {
  createView(descriptor?: GPUTextureViewDescriptor): GPUTextureView;
}

export interface HeadlessReadbackBufferLike extends GpuDestroyableLike {
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
}

export interface HeadlessRenderPassColorAttachmentLike {
  readonly view: GPUTextureView;
  readonly resolveTarget?: GPUTextureView;
  readonly loadOp: GPULoadOp;
  readonly storeOp: GPUStoreOp;
  readonly clearValue?: GPUColor;
}

export interface HeadlessRenderPassDescriptorLike extends GpuRenderPassDescriptorLike {
  readonly colorAttachments: Iterable<HeadlessRenderPassColorAttachmentLike | null | undefined>;
}

export interface HeadlessCommandEncoderLike {
  beginRenderPass(descriptor: HeadlessRenderPassDescriptorLike): GPURenderPassEncoder;
  beginComputePass?(descriptor?: GPUComputePassDescriptor): GPUComputePassEncoder;
  copyBufferToBuffer?(
    source: HeadlessReadbackBufferLike,
    sourceOffset: number,
    destination: HeadlessReadbackBufferLike,
    destinationOffset: number,
    size: number,
  ): void;
  copyTextureToBuffer(
    source: { texture: HeadlessTextureLike; mipLevel?: number; origin?: GPUOrigin3D; aspect?: GPUTextureAspect },
    destination: { buffer: HeadlessReadbackBufferLike; offset?: number; bytesPerRow: number; rowsPerImage: number },
    copySize: { width: number; height: number; depthOrArrayLayers: number },
  ): void;
  finish(): GPUCommandBuffer;
}

export interface HeadlessQueueLike {
  submit(commandBuffers: Iterable<GPUCommandBuffer>): void;
  writeBuffer(
    buffer: HeadlessReadbackBufferLike,
    bufferOffset: number,
    data: ArrayBufferView | ArrayBuffer,
    dataOffset?: number,
    size?: number,
  ): void;
  writeTexture?(
    destination: GPUImageCopyTexture,
    data: BufferSource,
    dataLayout: GPUImageDataLayout,
    size: GPUExtent3DStrict,
  ): void;
}

export interface HeadlessBindGroupEntryLike {
  readonly binding: number;
  readonly resource: { readonly buffer: HeadlessReadbackBufferLike } | GPUBindingResource;
}

export interface HeadlessBindGroupDescriptorLike {
  readonly label?: string;
  readonly layout: GPUBindGroupLayout;
  readonly entries: Iterable<HeadlessBindGroupEntryLike>;
}

export interface HeadlessGpuErrorEventLike extends GpuUncapturedErrorEventLike {
  preventDefault(): void;
}

export interface HeadlessDeviceLike
  extends GpuLeakGuardDeviceLike<
    GPUTextureDescriptor,
    HeadlessTextureLike,
    GPUBufferDescriptor,
    HeadlessReadbackBufferLike,
    HeadlessBindGroupDescriptorLike,
    GPUBindGroup,
    GPUCommandEncoderDescriptor,
    HeadlessRenderPassDescriptorLike,
    GPURenderPassEncoder
  > {
  readonly queue: HeadlessQueueLike;
  readonly features?: ReadonlySet<string>;
  readonly limits?: {
    readonly maxStorageBufferBindingSize?: number;
    readonly maxBufferSize?: number;
    readonly maxComputeWorkgroupsPerDimension?: number;
  };
  createCommandEncoder(descriptor?: GPUCommandEncoderDescriptor): HeadlessCommandEncoderLike;
  createShaderModule(descriptor: GPUShaderModuleDescriptor): GPUShaderModule;
  createRenderPipeline(descriptor: GPURenderPipelineDescriptor): GPURenderPipeline;
  createRenderPipelineAsync?(descriptor: GPURenderPipelineDescriptor): Promise<GPURenderPipeline>;
  createComputePipeline?(descriptor: GPUComputePipelineDescriptor): GPUComputePipeline;
  createComputePipelineAsync?(descriptor: GPUComputePipelineDescriptor): Promise<GPUComputePipeline>;
  createSampler?(descriptor?: GPUSamplerDescriptor): GPUSampler;
  addEventListener?(type: "uncapturederror", listener: (event: HeadlessGpuErrorEventLike) => void): void;
  removeEventListener?(type: "uncapturederror", listener: (event: HeadlessGpuErrorEventLike) => void): void;
  destroy?(): void;
}

export interface HeadlessSubframeInfo {
  readonly subframeIndex: number;
  readonly subframeCount: number;
  /** Shutter offset in [0, shutter] fraction of one output frame interval. */
  readonly shutterOffset: number;
  /** Exact exposure timestamp in seconds: `(frameIndex + shutterOffset) / fps`. */
  readonly timeSec: number;
  readonly isCutFrame: boolean;
  /** True on subframe 0 of any cut frame (or initial frame) so temporal history resets cleanly. */
  readonly resetHistory: boolean;
}

export interface HeadlessStageContext {
  readonly device: HeadlessDeviceLike;
  readonly width: number;
  readonly height: number;
  readonly format: HeadlessColorFormat;
  readonly fps: number;
  readonly subframes: number;
  readonly shutter: number;
  readonly params: HeadlessParams;
}

export interface HeadlessSceneInstance {
  /** Optional fast seek / snapshot restore invoked for `--at` / `--range` starts (including frame 0). */
  seek?(frameIndex: number, timeSec: number): void | Promise<void>;
  /** Advances authoritative simulation once per output frame (never per render sub-sample). */
  step?(dt: number, frameIndex: number, info?: HeadlessSubframeInfo): void | Promise<void>;
  render(
    encoder: HeadlessCommandEncoderLike,
    colorView: GPUTextureView,
    width: number,
    height: number,
    frameIndex: number,
    info?: HeadlessSubframeInfo,
  ): void | Promise<void>;
  dispose?(): void | Promise<void>;
}

export type HeadlessSceneFactory = (
  ctx: HeadlessStageContext,
) => HeadlessSceneInstance | Promise<HeadlessSceneInstance>;

export interface CaptureOptions {
  readonly entry: string;
  readonly root?: string;
  readonly width?: number;
  readonly height?: number;
  readonly frames?: number;
  readonly at?: string | number;
  readonly range?: readonly [number, number];
  readonly warmupFrames?: number;
  readonly stepEvery?: number;
  readonly fps?: number;
  readonly subframes?: number;
  readonly shutter?: number;
  readonly hdr?: boolean;
  readonly tonemap?: HdrTonemapMode;
  readonly exposure?: number;
  readonly cuts?: readonly number[];
  readonly params?: HeadlessParams;
  readonly out?: string;
  readonly vqa?: boolean;
  readonly contactSheet?: string;
  readonly heatmap?: string;
  readonly expectMotion?: boolean;
  readonly minSsim?: number;
  readonly json?: boolean;
  readonly hullBin?: string;
  readonly device?: HeadlessDeviceLike;
  readonly sceneFactory?: HeadlessSceneFactory;
}

export interface CaptureFrameTiming {
  readonly minMs: number;
  readonly p50Ms: number;
  readonly p95Ms: number;
  readonly meanMs: number;
}

export interface CaptureReport {
  readonly ok: boolean;
  readonly entry: string;
  readonly width: number;
  readonly height: number;
  readonly fps: number;
  readonly frames: readonly string[];
  readonly contactSheet?: string;
  readonly heatmap?: string;
  readonly timing: CaptureFrameTiming;
  readonly gpuResources: GpuResourceStats;
  /** Unique uncaptured WebGPU errors. An invalid pass draws nothing, so any entry sets `ok` to false. */
  readonly gpuErrors: readonly string[];
  readonly vqa?: Record<string, unknown>;
}

export interface RecordOptions {
  readonly entry: string;
  readonly root?: string;
  readonly width?: number;
  readonly height?: number;
  readonly duration?: number;
  readonly frames?: number;
  readonly at?: string | number;
  readonly range?: readonly [number, number];
  readonly warmupFrames?: number;
  readonly fps?: number;
  readonly subframes?: number;
  readonly shutter?: number;
  readonly hdr?: boolean;
  readonly tonemap?: HdrTonemapMode;
  readonly exposure?: number;
  readonly tenBit?: boolean;
  readonly codec?: RecordCodec;
  readonly preset?: string;
  readonly crf?: number;
  readonly audio?: string;
  readonly cuts?: readonly number[];
  readonly params?: HeadlessParams;
  readonly verifyDelivery?: boolean;
  readonly maxDuplicates?: number;
  readonly maxMadOutliers?: number;
  readonly maxBlackFrames?: number;
  readonly maxTruePeakDb?: number;
  readonly out: string;
  readonly json?: boolean;
  readonly hullBin?: string;
  readonly ffmpegBin?: string;
  readonly ffprobeBin?: string;
  readonly device?: HeadlessDeviceLike;
  readonly sceneFactory?: HeadlessSceneFactory;
}

export interface RecordReport {
  readonly ok: boolean;
  readonly entry: string;
  readonly out: string;
  readonly width: number;
  readonly height: number;
  readonly fps: number;
  readonly framesRendered: number;
  readonly durationSec: number;
  readonly timing: CaptureFrameTiming;
  readonly gpuResources: GpuResourceStats;
  /** Unique uncaptured WebGPU errors. An invalid pass draws nothing, so any entry sets `ok` to false. */
  readonly gpuErrors: readonly string[];
  readonly delivery?: DeliveryReport;
}

export interface DawnAdapterLike {
  readonly features?: ReadonlySet<string>;
  requestDevice(descriptor?: {
    readonly requiredFeatures?: readonly string[];
  }): Promise<HeadlessDeviceLike>;
}

interface DawnGpuProvider {
  requestAdapter(): Promise<DawnAdapterLike | null>;
}

export interface LoadedSceneFactory {
  readonly factory: HeadlessSceneFactory;
  readonly disposeLoader?: () => Promise<void>;
}

export interface GpuErrorWatch {
  getErrors(): readonly string[];
  dispose(): void;
}

function isDawnProvider(value: unknown): value is DawnGpuProvider {
  return isRecord(value) && typeof value.requestAdapter === "function";
}

function isHeadlessSceneFactory(value: unknown): value is HeadlessSceneFactory {
  return typeof value === "function";
}

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function percentile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * p) - 1));
  return sorted[idx] ?? 0;
}

export function summarizeTimings(samples: readonly number[]): CaptureFrameTiming {
  if (samples.length === 0) {
    return { minMs: 0, p50Ms: 0, p95Ms: 0, meanMs: 0 };
  }
  const sorted = [...samples].sort((a, b) => a - b);
  let sum = 0;
  for (const s of sorted) sum += s;
  const round = (v: number): number => Math.round(v * 1000) / 1000;
  return {
    minMs: round(sorted[0] ?? 0),
    p50Ms: round(percentile(sorted, 0.5)),
    p95Ms: round(percentile(sorted, 0.95)),
    meanMs: round(sum / sorted.length),
  };
}

let dawnGpu: DawnGpuProvider | null = null;

function resolveDawnSpecifier(root: string): string {
  try {
    return pathToFileURL(createRequire(join(root, "package.json")).resolve("webgpu")).href;
  } catch {
    return "webgpu";
  }
}

async function loadDawnGpu(root: string): Promise<DawnGpuProvider> {
  let mod: unknown;
  try {
    mod = await import(resolveDawnSpecifier(root));
  } catch (err) {
    const detail = err instanceof Error ? err.message : String(err);
    throw new Error(
      `Headless GPU capture requires the optional 'webgpu' (Dawn) package. Install with: bun add -d webgpu (${detail})`,
    );
  }
  if (!isRecord(mod)) {
    throw new Error("Unexpected 'webgpu' module shape: expected object export");
  }
  const createFn = mod.create;
  if (typeof createFn !== "function") {
    throw new Error("The installed 'webgpu' module does not export create()");
  }
  if (isRecord(mod.globals)) {
    for (const [k, v] of Object.entries(mod.globals)) {
      if (!(k in globalThis)) {
        Reflect.set(globalThis, k, v);
      }
    }
  }
  const gpu: unknown = createFn([]);
  if (!isDawnProvider(gpu)) {
    throw new Error("The installed 'webgpu' module create() did not return a GPU provider");
  }
  return gpu;
}

const OPTIONAL_DAWN_FEATURES = ["timestamp-query", "shader-f16", "float32-filterable"] as const;

export async function requestDawnDevice(adapter: DawnAdapterLike): Promise<HeadlessDeviceLike> {
  const requested = OPTIONAL_DAWN_FEATURES.filter((f) => adapter.features?.has(f));
  if (requested.length > 0) {
    return adapter.requestDevice({ requiredFeatures: requested });
  }
  return adapter.requestDevice();
}

export async function acquireHeadlessDevice(root: string): Promise<{
  readonly device: HeadlessDeviceLike;
  readonly ownsDevice: boolean;
}> {
  dawnGpu ??= await loadDawnGpu(root);
  const adapter = await dawnGpu.requestAdapter();
  if (!adapter) {
    throw new Error("Headless WebGPU adapter unavailable on this machine");
  }
  const device = await requestDawnDevice(adapter);
  return { device, ownsDevice: true };
}

export function watchGpuErrors(device: HeadlessDeviceLike): GpuErrorWatch {
  const errors = new Set<string>();
  const onError = (event: HeadlessGpuErrorEventLike): void => {
    event.preventDefault();
    errors.add(event.error.message.trim());
  };
  device.addEventListener?.("uncapturederror", onError);
  return {
    getErrors: () => [...errors],
    dispose: () => device.removeEventListener?.("uncapturederror", onError),
  };
}

function createStandaloneWgslFactory(entryPath: string, root: string, hullBin?: string): HeadlessSceneFactory {
  const resolvedBin = resolveHullBin(root, hullBin);
  const processed = processWgslFile({ hullBin: resolvedBin, root, wgslFile: entryPath });
  const fragEntry = processed.entryPoints.find((e) => e.stage === "fragment");
  if (!fragEntry) {
    throw new Error(`WGSL file ${entryPath} has no @fragment entry point for headless capture`);
  }
  const vertEntry = processed.entryPoints.find((e) => e.stage === "vertex");
  const fullCode = vertEntry
    ? processed.code
    : `@vertex fn _hull_fs_vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
  let x = f32(i32(vi & 1u) * 4 - 1);
  let y = f32(i32(vi >> 1u) * 4 - 1);
  return vec4<f32>(x, y, 0.0, 1.0);
}
${processed.code}`;
  const uniformBinding = processed.bindings.find((b) => b.kind === "uniform");

  return (ctx) => {
    const module = ctx.device.createShaderModule({ code: fullCode });
    const pipeline = ctx.device.createRenderPipeline({
      layout: "auto",
      vertex: { module, entryPoint: vertEntry?.name ?? "_hull_fs_vs" },
      fragment: { module, entryPoint: fragEntry.name, targets: [{ format: ctx.format }] },
      primitive: { topology: "triangle-list" },
    });

    let uniformBuf: HeadlessReadbackBufferLike | null = null;
    let bindGroup: GPUBindGroup | null = null;
    const uniformData = new Float32Array(4);
    if (uniformBinding) {
      uniformBuf = ctx.device.createBuffer({
        size: 16,
        usage: GPU_BUFFER_USAGE_UNIFORM | GPU_BUFFER_USAGE_COPY_DST,
      });
      bindGroup = ctx.device.createBindGroup({
        layout: pipeline.getBindGroupLayout(uniformBinding.group),
        entries: [{ binding: uniformBinding.binding, resource: { buffer: uniformBuf } }],
      });
    }

    let elapsed = 0;
    return {
      seek(_frameIndex, timeSec) {
        elapsed = timeSec;
      },
      step(dt) {
        elapsed += dt;
      },
      render(encoder, colorView, width, height, frameIndex, info) {
        if (uniformBuf) {
          uniformData[0] = info ? info.timeSec : elapsed;
          uniformData[1] = width;
          uniformData[2] = height;
          uniformData[3] = frameIndex;
          ctx.device.queue.writeBuffer(uniformBuf, 0, uniformData);
        }
        const pass = encoder.beginRenderPass({
          colorAttachments: [
            { view: colorView, loadOp: "clear", storeOp: "store", clearValue: { r: 0, g: 0, b: 0, a: 1 } },
          ],
        });
        pass.setPipeline(pipeline);
        if (bindGroup && uniformBinding) pass.setBindGroup(uniformBinding.group, bindGroup);
        pass.draw(3);
        pass.end();
      },
      dispose() {
        uniformBuf?.destroy();
        uniformBuf = null;
      },
    };
  };
}

const VITE_HULL_IMPORT_RE =
  /(?:from\s+|import\s*\(\s*)["'][^"']*(?:\.hull\?(?:wasm|canvas|gpu|sim|structs|compute|render)|\.wgsl(?:\?raw)?)["']/;

function needsViteModuleLoader(entryPath: string): boolean {
  const ext = extname(entryPath).toLowerCase();
  if (ext === ".ts" || ext === ".tsx" || ext === ".mts" || ext === ".jsx") return true;
  try {
    return VITE_HULL_IMPORT_RE.test(readFileSync(entryPath, "utf8"));
  } catch {
    return false;
  }
}

export async function loadSceneFactory(
  entryPath: string,
  root: string,
  hullBin?: string,
): Promise<LoadedSceneFactory> {
  if (extname(entryPath).toLowerCase() === ".wgsl") {
    return { factory: createStandaloneWgslFactory(entryPath, root, hullBin) };
  }
  if (needsViteModuleLoader(entryPath)) {
    const { createServer } = await import("vite");
    const server = await createServer({
      root,
      configFile: false,
      plugins: [hull({ ...(hullBin !== undefined ? { hullBin } : {}), dts: false, minifyWgsl: false })],
      server: { middlewareMode: true, ws: false },
      appType: "custom",
      logLevel: "error",
    });
    let mod: unknown;
    try {
      mod = await server.ssrLoadModule(entryPath);
    } catch (err) {
      await server.close();
      throw err;
    }
    if (!isRecord(mod)) {
      await server.close();
      throw new Error(`Headless stage module ${entryPath} must export createScene, mountHeadless, or default`);
    }
    const fn = mod.createScene ?? mod.mountHeadless ?? mod.default;
    if (!isHeadlessSceneFactory(fn)) {
      await server.close();
      throw new Error(`Headless stage module ${entryPath} must export a function (createScene, mountHeadless, or default)`);
    }
    return { factory: fn, disposeLoader: () => server.close() };
  }
  const mod: unknown = await import(pathToFileURL(entryPath).href);
  if (!isRecord(mod)) {
    throw new Error(`Headless stage module ${entryPath} must export createScene, mountHeadless, or default`);
  }
  const fn = mod.createScene ?? mod.mountHeadless ?? mod.default;
  if (!isHeadlessSceneFactory(fn)) {
    throw new Error(`Headless stage module ${entryPath} must export a function (createScene, mountHeadless, or default)`);
  }
  return { factory: fn };
}

export function resolveStartAndCount(
  opts: {
    readonly at?: string | number;
    readonly range?: readonly [number, number];
    readonly warmupFrames?: number;
    readonly frames?: number;
    readonly duration?: number;
  },
  fps: number,
  defaultFrames: number,
  stepEvery = 1,
): { readonly startFrame: number; readonly count: number; readonly hasSeekTarget: boolean } {
  if (opts.at !== undefined && opts.range !== undefined) {
    throw new Error("Cannot combine --at and --range; specify one or the other");
  }
  if ((opts.at !== undefined || opts.range !== undefined) && (opts.warmupFrames ?? 0) > 0) {
    throw new Error("Cannot combine --warmup with --at or --range");
  }
  if (opts.range !== undefined) {
    const [start, end] = opts.range;
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start) {
      throw new Error(`Invalid range [${start}, ${end}) (expected 0 <= start < end)`);
    }
    return { startFrame: start, count: Math.ceil((end - start) / stepEvery), hasSeekTarget: true };
  }
  if (opts.at !== undefined) {
    const startFrame = typeof opts.at === "number" ? opts.at : parseAtFrame(opts.at, fps);
    if (!Number.isInteger(startFrame) || startFrame < 0) {
      throw new Error(`Invalid --at frame: ${opts.at}`);
    }
    const count =
      opts.frames ??
      (opts.duration !== undefined ? Math.max(1, Math.round(opts.duration * fps)) : defaultFrames);
    return { startFrame, count, hasSeekTarget: true };
  }
  const count =
    opts.frames ??
    (opts.duration !== undefined ? Math.max(1, Math.round(opts.duration * fps)) : defaultFrames);
  return { startFrame: 0, count, hasSeekTarget: false };
}

export async function seekSceneToStart(
  scene: HeadlessSceneInstance,
  startFrame: number,
  dt: number,
): Promise<void> {
  if (scene.seek) {
    await scene.seek(startFrame, startFrame * dt);
    return;
  }
  for (let f = 0; f < startFrame; f += 1) {
    if (scene.step) await scene.step(dt, f);
  }
}

export async function renderAccumulatedFrame(
  device: HeadlessDeviceLike,
  scene: HeadlessSceneInstance,
  colorTex: HeadlessTextureLike,
  colorView: GPUTextureView,
  readbackBuf: HeadlessReadbackBufferLike,
  accum: Float32Array,
  width: number,
  height: number,
  bytesPerRow: number,
  frameIndex: number,
  dt: number,
  subframes: number,
  shutter: number,
  isHdr: boolean,
  isCutFrame: boolean,
): Promise<void> {
  accum.fill(0);
  const size = bytesPerRow * height;
  for (let s = 0; s < subframes; s += 1) {
    const shutterOffset = stratifiedShutterOffset(frameIndex, s, subframes, shutter);
    const info: HeadlessSubframeInfo = {
      subframeIndex: s,
      subframeCount: subframes,
      shutterOffset,
      timeSec: (frameIndex + shutterOffset) * dt,
      isCutFrame,
      resetHistory: isCutFrame && s === 0,
    };
    const enc = device.createCommandEncoder();
    await scene.render(enc, colorView, width, height, frameIndex, info);
    enc.copyTextureToBuffer(
      { texture: colorTex },
      { buffer: readbackBuf, bytesPerRow, rowsPerImage: height },
      { width, height, depthOrArrayLayers: 1 },
    );
    device.queue.submit([enc.finish()]);
    await readbackBuf.mapAsync(GPU_MAP_MODE_READ, 0, size);
    try {
      const mapped = new Uint8Array(readbackBuf.getMappedRange(0, size));
      accumulateAlignedSubframe(accum, mapped, width, height, bytesPerRow, isHdr);
    } finally {
      readbackBuf.unmap();
    }
  }
}

/**
 * Renders all `subframes` of one output frame completely on GPU using `GpuFrameAccumulator`,
 * resolving linear HDR/SDR accumulation + AgX/sRGB into `dstReadback` with ONE GPU->CPU copy per output frame.
 */
export async function submitAccumulatedFrameGpu(
  device: HeadlessDeviceLike,
  scene: HeadlessSceneInstance,
  colorView: GPUTextureView,
  gpuAccum: GpuFrameAccumulator,
  dstReadback: HeadlessReadbackBufferLike,
  width: number,
  height: number,
  frameIndex: number,
  dt: number,
  subframes: number,
  shutter: number,
  isCutFrame: boolean,
): Promise<void> {
  for (let s = 0; s < subframes; s += 1) {
    const shutterOffset = stratifiedShutterOffset(frameIndex, s, subframes, shutter);
    const info: HeadlessSubframeInfo = {
      subframeIndex: s,
      subframeCount: subframes,
      shutterOffset,
      timeSec: (frameIndex + shutterOffset) * dt,
      isCutFrame,
      resetHistory: isCutFrame && s === 0,
    };
    const enc = device.createCommandEncoder();
    await scene.render(enc, colorView, width, height, frameIndex, info);
    gpuAccum.writeSubframeParams(s);
    gpuAccum.encodeAccumulate(enc);
    if (s === subframes - 1) {
      gpuAccum.encodeResolveTo(enc, dstReadback);
    }
    device.queue.submit([enc.finish()]);
  }
}

async function renderAndReadRaw(
  device: HeadlessDeviceLike,
  colorTex: HeadlessTextureLike,
  readbackBuf: HeadlessReadbackBufferLike,
  width: number,
  height: number,
  bytesPerRow: number,
  encoder: HeadlessCommandEncoderLike,
): Promise<Uint8Array> {
  const size = bytesPerRow * height;
  encoder.copyTextureToBuffer(
    { texture: colorTex },
    { buffer: readbackBuf, bytesPerRow, rowsPerImage: height },
    { width, height, depthOrArrayLayers: 1 },
  );
  device.queue.submit([encoder.finish()]);
  await readbackBuf.mapAsync(GPU_MAP_MODE_READ, 0, size);
  try {
    return new Uint8Array(readbackBuf.getMappedRange(0, size)).slice();
  } finally {
    readbackBuf.unmap();
  }
}

function runHullVqa(
  pngPaths: readonly string[],
  opts: {
    readonly root: string;
    readonly hullBin?: string;
    readonly contactSheet?: string;
    readonly heatmap?: string;
    readonly expectMotion?: boolean;
    readonly keyframes: boolean;
    readonly minSsim?: number;
  },
): Record<string, unknown> {
  const hullBin = resolveHullBin(opts.root, opts.hullBin);
  const args = ["vqa", "--json"];
  if (opts.expectMotion) args.push("--expect-motion");
  if (opts.keyframes) args.push("--keyframes");
  if (opts.minSsim !== undefined) args.push(`--min-ssim=${opts.minSsim}`);
  if (opts.contactSheet) args.push(`--contact-sheet=${opts.contactSheet}`);
  if (opts.heatmap) args.push(`--heatmap=${opts.heatmap}`);
  args.push(...pngPaths);

  let stdout = "";
  try {
    stdout = execFileSync(hullBin, args, { encoding: "utf8", maxBuffer: 16 * 1024 * 1024 });
  } catch (err) {
    if (isRecord(err) && typeof err.stdout === "string" && err.stdout.trim().startsWith("{")) {
      stdout = err.stdout;
    } else {
      throw err;
    }
  }
  const parsed: unknown = JSON.parse(stdout);
  if (!isRecord(parsed)) {
    throw new Error(`Unexpected hull vqa JSON output: ${stdout.slice(0, 200)}`);
  }
  return parsed;
}

function crossedCut(cuts: readonly number[], prevFrame: number, currFrame: number): boolean {
  for (let i = 0; i < cuts.length; i += 1) {
    const c = cuts[i] ?? -1;
    if (c > prevFrame && c <= currFrame) return true;
  }
  return false;
}

export async function captureHeadlessFrames(opts: CaptureOptions): Promise<CaptureReport> {
  const root = resolve(opts.root ?? process.cwd());
  const entryPath = resolve(root, opts.entry);
  const width = opts.width ?? 1280;
  const height = opts.height ?? 720;
  const warmupFrames = opts.warmupFrames ?? 0;
  const stepEvery = opts.stepEvery ?? 1;
  const fps = opts.fps ?? 60;
  const subframes = opts.subframes ?? 1;
  const shutter = opts.shutter ?? 0.5;
  const isHdr = opts.hdr === true;
  const format: HeadlessColorFormat = isHdr ? "rgba16float" : "rgba8unorm";
  const tonemap: HdrTonemapMode = opts.tonemap ?? "agx";
  const exposure = opts.exposure ?? 1.0;
  const params: HeadlessParams = opts.params ?? {};
  const cuts = opts.cuts ?? [];
  const dt = 1 / fps;

  if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
    throw new Error(`Invalid capture dimensions: ${width}x${height}`);
  }
  if (!Number.isInteger(stepEvery) || stepEvery <= 0) {
    throw new Error(`Invalid --step-every value: ${stepEvery}`);
  }
  if (!Number.isInteger(subframes) || subframes <= 0) {
    throw new Error(`Invalid --subframes value: ${subframes}`);
  }
  const { startFrame, count: frames, hasSeekTarget } = resolveStartAndCount(opts, fps, 1, stepEvery);
  if (!Number.isInteger(frames) || frames <= 0) {
    throw new Error(`Invalid capture frame count: ${frames}`);
  }

  const outSpec = resolve(root, opts.out ?? ".hull-qa/capture");
  const singlePngOut = frames === 1 && outSpec.toLowerCase().endsWith(".png");
  const outDir = singlePngOut ? dirname(outSpec) : outSpec;
  mkdirSync(outDir, { recursive: true });

  const bytesPerRow = alignBytesPerRow(width, isHdr ? 8 : 4);
  const readbackSize = bytesPerRow * height;
  const useAccum = isHdr || subframes > 1;

  const { device, ownsDevice } = opts.device
    ? { device: opts.device, ownsDevice: false }
    : await acquireHeadlessDevice(root);
  const useGpuAccum = useAccum && supportsGpuFrameAccumulator(device, width, height, "rgba8");
  const accum = useAccum && !useGpuAccum ? new Float32Array(width * height * 4) : null;
  const rgbaOut = useAccum && !useGpuAccum ? new Uint8Array(width * height * 4) : null;
  const guard = installGpuLeakGuard(device, { exposeGlobal: false });
  const errorWatch = watchGpuErrors(device);

  let colorTex: HeadlessTextureLike | null = null;
  let readbackBuf: HeadlessReadbackBufferLike | null = null;
  let gpuAccum: GpuFrameAccumulator | null = null;
  let scene: HeadlessSceneInstance | null = null;
  let disposeLoader: (() => Promise<void>) | undefined;
  const framePaths: string[] = [];
  const timingsMs: number[] = [];
  let gpuResources: GpuResourceStats;
  let gpuErrors: readonly string[];

  try {
    try {
      colorTex = device.createTexture({
        size: { width, height, depthOrArrayLayers: 1 },
        format,
        usage:
          GPU_TEXTURE_USAGE_RENDER_ATTACHMENT |
          GPU_TEXTURE_USAGE_COPY_SRC |
          (useGpuAccum ? GPU_TEXTURE_USAGE_TEXTURE_BINDING : 0),
      });
      const colorView = colorTex.createView();
      if (useGpuAccum) {
        gpuAccum = createGpuFrameAccumulator({
          device,
          colorView,
          width,
          height,
          subframes,
          isHdr,
          tonemap,
          exposure,
          outputFormat: "rgba8",
        });
      }
      const stagingSize = gpuAccum ? gpuAccum.outByteLength : readbackSize;
      readbackBuf = device.createBuffer({
        size: stagingSize,
        usage: GPU_BUFFER_USAGE_MAP_READ | GPU_BUFFER_USAGE_COPY_DST,
      });

      let factory: HeadlessSceneFactory;
      if (opts.sceneFactory) {
        factory = opts.sceneFactory;
      } else {
        const loaded = await loadSceneFactory(entryPath, root, opts.hullBin);
        factory = loaded.factory;
        disposeLoader = loaded.disposeLoader;
      }
      scene = await factory({ device, width, height, format, fps, subframes, shutter, params });

      let simFrame = startFrame;
      if (hasSeekTarget) {
        await seekSceneToStart(scene, startFrame, dt);
      } else {
        for (let w = 0; w < warmupFrames; w += 1) {
          if (scene.step) await scene.step(dt, simFrame);
          const enc = device.createCommandEncoder();
          await scene.render(enc, colorView, width, height, simFrame);
          device.queue.submit([enc.finish()]);
          simFrame += 1;
        }
      }

      let prevRenderedIdx = -1;
      for (let i = 0; i < frames; i += 1) {
        const stepsToRun = i === 0 ? (hasSeekTarget && scene.seek ? 0 : 1) : stepEvery;
        const t0 = performance.now();
        for (let s = 0; s < stepsToRun; s += 1) {
          if (scene.step) await scene.step(dt, simFrame);
          simFrame += 1;
        }
        const renderIdx = i === 0 && hasSeekTarget && scene.seek ? simFrame : simFrame - 1;
        if (i === 0 && hasSeekTarget && scene.seek) {
          simFrame += 1;
        }
        const isCutFrame = i === 0 || crossedCut(cuts, prevRenderedIdx, renderIdx);
        prevRenderedIdx = renderIdx;

        let rgba: Uint8Array;
        if (gpuAccum) {
          await submitAccumulatedFrameGpu(
            device,
            scene,
            colorView,
            gpuAccum,
            readbackBuf,
            width,
            height,
            renderIdx,
            dt,
            subframes,
            shutter,
            isCutFrame,
          );
          await readbackBuf.mapAsync(GPU_MAP_MODE_READ, 0, gpuAccum.outByteLength);
          try {
            rgba = new Uint8Array(readbackBuf.getMappedRange(0, gpuAccum.outByteLength)).slice();
          } finally {
            readbackBuf.unmap();
          }
        } else if (useAccum && accum && rgbaOut) {
          await renderAccumulatedFrame(
            device,
            scene,
            colorTex,
            colorView,
            readbackBuf,
            accum,
            width,
            height,
            bytesPerRow,
            renderIdx,
            dt,
            subframes,
            shutter,
            isHdr,
            isCutFrame,
          );
          resolveAccumToRgba8(accum, rgbaOut, subframes, isHdr, tonemap, exposure);
          rgba = rgbaOut;
        } else {
          const info: HeadlessSubframeInfo = {
            subframeIndex: 0,
            subframeCount: 1,
            shutterOffset: 0,
            timeSec: renderIdx * dt,
            isCutFrame,
            resetHistory: isCutFrame,
          };
          const enc = device.createCommandEncoder();
          await scene.render(enc, colorView, width, height, renderIdx, info);
          const raw = await renderAndReadRaw(device, colorTex, readbackBuf, width, height, bytesPerRow, enc);
          rgba = unpackAlignedRgbaRows(raw, width, height, bytesPerRow);
        }

        timingsMs.push(performance.now() - t0);
        const pngBytes = encodeRgbaPng(rgba, width, height);
        const outPath = singlePngOut
          ? outSpec
          : join(outDir, `frame_${String(hasSeekTarget ? renderIdx : i).padStart(3, "0")}.png`);
        writeFileSync(outPath, pngBytes);
        framePaths.push(outPath);
      }
    } finally {
      try {
        await scene?.dispose?.();
      } finally {
        gpuAccum?.dispose();
        readbackBuf?.destroy();
        colorTex?.destroy();
        if (disposeLoader) await disposeLoader();
      }
    }
    gpuResources = guard.getStats();
    gpuErrors = errorWatch.getErrors();
  } finally {
    guard.dispose();
    errorWatch.dispose();
    if (ownsDevice) {
      device.destroy?.();
    }
  }

  let vqa: Record<string, unknown> | undefined;
  let contactSheetPath: string | undefined;
  let heatmapPath: string | undefined;
  if (opts.vqa || opts.contactSheet || opts.heatmap) {
    contactSheetPath = opts.contactSheet
      ? resolve(root, opts.contactSheet)
      : frames > 1
        ? join(outDir, "contact-sheet.png")
        : undefined;
    heatmapPath = opts.heatmap ? resolve(root, opts.heatmap) : undefined;
    if (contactSheetPath) mkdirSync(dirname(contactSheetPath), { recursive: true });
    if (heatmapPath) mkdirSync(dirname(heatmapPath), { recursive: true });
    vqa = runHullVqa(framePaths, {
      root,
      ...(opts.hullBin !== undefined ? { hullBin: opts.hullBin } : {}),
      ...(contactSheetPath !== undefined ? { contactSheet: contactSheetPath } : {}),
      ...(heatmapPath !== undefined ? { heatmap: heatmapPath } : {}),
      expectMotion: opts.expectMotion ?? frames > 1,
      keyframes: stepEvery > 1,
      ...(opts.minSsim !== undefined ? { minSsim: opts.minSsim } : {}),
    });
  }

  const vqaPassed = vqa === undefined ? true : vqa.passed === true || vqa.ok === true;
  const leakFree =
    gpuResources.liveTextures === 0 &&
    gpuResources.liveBuffers === 0 &&
    gpuResources.msaaStoreViolations === 0;

  return {
    ok: vqaPassed && leakFree && gpuErrors.length === 0,
    entry: entryPath,
    width,
    height,
    fps,
    frames: framePaths,
    ...(contactSheetPath !== undefined ? { contactSheet: contactSheetPath } : {}),
    ...(heatmapPath !== undefined ? { heatmap: heatmapPath } : {}),
    timing: summarizeTimings(timingsMs),
    gpuResources,
    gpuErrors,
    ...(vqa !== undefined ? { vqa } : {}),
  };
}
