// Headless WebGPU (Dawn/Metal/Vulkan) frame capture, HDR sub-frame accumulation,
// temporal VQA strips, locked ffmpeg MP4/HEVC/ProRes recording, and inline delivery verification.

import { execFileSync, spawn } from "node:child_process";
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
import {
  analyzeAudioWavFile,
  evaluateDeliveryReport,
  FrameContinuityTracker,
  parseAtFrame,
  verifyEncodedContainer,
  type DeliveryGateThresholds,
  type DeliveryReport,
  type HeadlessParams,
} from "./capture_delivery";
import {
  accumulateAlignedSubframe,
  resolveAccumToRgb48Le,
  resolveAccumToRgba8,
  type HdrTonemapMode,
} from "./capture_hdr";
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

const GPU_TEXTURE_USAGE_COPY_SRC = 0x01;
const GPU_TEXTURE_USAGE_RENDER_ATTACHMENT = 0x10;
const GPU_BUFFER_USAGE_MAP_READ = 0x0001;
const GPU_BUFFER_USAGE_COPY_DST = 0x0008;
const GPU_BUFFER_USAGE_UNIFORM = 0x0040;
const GPU_MAP_MODE_READ = 0x0001;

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
  /** Optional fast seek / snapshot restore invoked for `--at` / `--range` starts. */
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

function isDawnProvider(value: unknown): value is DawnGpuProvider {
  return isRecord(value) && typeof value.requestAdapter === "function";
}

function isHeadlessSceneFactory(value: unknown): value is HeadlessSceneFactory {
  return typeof value === "function";
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function percentile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.ceil(sorted.length * p) - 1));
  return sorted[idx] ?? 0;
}

function summarizeTimings(samples: readonly number[]): CaptureFrameTiming {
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

// Dawn frees its native instance when the `GPU` wrapper is garbage-collected, and a live device then
// reads freed memory (SIGSEGV). This reference keeps the instance alive until the process exits.
let dawnGpu: DawnGpuProvider | null = null;

/** Finds `webgpu` in the project first: a linked or global `hull-vite` is outside the project's `node_modules`. */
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

async function acquireHeadlessDevice(root: string): Promise<{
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

interface GpuErrorWatch {
  getErrors(): readonly string[];
  dispose(): void;
}

function watchGpuErrors(device: HeadlessDeviceLike): GpuErrorWatch {
  const errors = new Set<string>();
  const onError = (event: HeadlessGpuErrorEventLike): void => {
    // The default action of Dawn prints the error to stdout, which makes `--json` output invalid.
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
  const processed = processWgslFile({
    hullBin: resolvedBin,
    root,
    wgslFile: entryPath,
  });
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
      fragment: {
        module,
        entryPoint: fragEntry.name,
        targets: [{ format: ctx.format }],
      },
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
        entries: [
          {
            binding: uniformBinding.binding,
            resource: { buffer: uniformBuf },
          },
        ],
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
            {
              view: colorView,
              loadOp: "clear",
              storeOp: "store",
              clearValue: { r: 0, g: 0, b: 0, a: 1 },
            },
          ],
        });
        pass.setPipeline(pipeline);
        if (bindGroup && uniformBinding) {
          pass.setBindGroup(uniformBinding.group, bindGroup);
        }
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

interface LoadedSceneFactory {
  readonly factory: HeadlessSceneFactory;
  readonly disposeLoader?: () => Promise<void>;
}

const VITE_HULL_IMPORT_RE =
  /(?:from\s+|import\s*\(\s*)["'][^"']*(?:\.hull\?(?:wasm|canvas|gpu|sim|structs|compute|render)|\.wgsl(?:\?raw)?)["']/;

function needsViteModuleLoader(entryPath: string): boolean {
  const ext = extname(entryPath).toLowerCase();
  if (ext === ".ts" || ext === ".tsx" || ext === ".mts" || ext === ".jsx") {
    return true;
  }
  try {
    const src = readFileSync(entryPath, "utf8");
    return VITE_HULL_IMPORT_RE.test(src);
  } catch {
    return false;
  }
}

async function loadSceneFactory(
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
      plugins: [
        hull({
          ...(hullBin !== undefined ? { hullBin } : {}),
          dts: false,
          minifyWgsl: false,
        }),
      ],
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
    return {
      factory: fn,
      disposeLoader: () => server.close(),
    };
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

function resolveStartAndCount(
  opts: {
    readonly at?: string | number;
    readonly range?: readonly [number, number];
    readonly frames?: number;
    readonly duration?: number;
  },
  fps: number,
  defaultFrames: number,
): { readonly startFrame: number; readonly count: number; readonly hasSeekTarget: boolean } {
  if (opts.at !== undefined && opts.range !== undefined) {
    throw new Error("Cannot combine --at and --range; specify one or the other");
  }
  if (opts.range !== undefined) {
    const [start, end] = opts.range;
    if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start) {
      throw new Error(`Invalid range [${start}, ${end}) (expected 0 <= start < end)`);
    }
    return { startFrame: start, count: end - start, hasSeekTarget: true };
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

async function seekSceneToStart(
  scene: HeadlessSceneInstance,
  startFrame: number,
  dt: number,
): Promise<void> {
  if (startFrame <= 0) return;
  if (scene.seek) {
    await scene.seek(startFrame, startFrame * dt);
    return;
  }
  for (let f = 0; f < startFrame; f += 1) {
    if (scene.step) await scene.step(dt, f);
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

async function renderAccumulatedFrame(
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
  const cutSet = new Set(opts.cuts ?? []);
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
  const { startFrame, count: frames, hasSeekTarget } = resolveStartAndCount(opts, fps, 1);
  if (!Number.isInteger(frames) || frames <= 0) {
    throw new Error(`Invalid capture frame count: ${frames}`);
  }

  const outSpec = resolve(root, opts.out ?? ".hull-qa/capture");
  const singlePngOut = frames === 1 && outSpec.toLowerCase().endsWith(".png");
  const outDir = singlePngOut ? dirname(outSpec) : outSpec;
  mkdirSync(outDir, { recursive: true });

  const { device, ownsDevice } = opts.device
    ? { device: opts.device, ownsDevice: false }
    : await acquireHeadlessDevice(root);
  const guard = installGpuLeakGuard(device, { exposeGlobal: false });
  const errorWatch = watchGpuErrors(device);
  const bytesPerRow = alignBytesPerRow(width, isHdr ? 8 : 4);
  const readbackSize = bytesPerRow * height;
  const useAccum = isHdr || subframes > 1;
  const accum = useAccum ? new Float32Array(width * height * 4) : null;
  const rgbaOut = useAccum ? new Uint8Array(width * height * 4) : null;

  let colorTex: HeadlessTextureLike | null = null;
  let readbackBuf: HeadlessReadbackBufferLike | null = null;
  let scene: HeadlessSceneInstance | null = null;
  let disposeLoader: (() => Promise<void>) | undefined;
  const framePaths: string[] = [];
  const timingsMs: number[] = [];

  try {
    colorTex = device.createTexture({
      size: { width, height, depthOrArrayLayers: 1 },
      format,
      usage: GPU_TEXTURE_USAGE_RENDER_ATTACHMENT | GPU_TEXTURE_USAGE_COPY_SRC,
    });
    const colorView = colorTex.createView();
    readbackBuf = device.createBuffer({
      size: readbackSize,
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
      const isCutFrame = i === 0 || cutSet.has(renderIdx);

      let rgba: Uint8Array;
      if (useAccum && accum && rgbaOut) {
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
      readbackBuf?.destroy();
      colorTex?.destroy();
      if (disposeLoader) await disposeLoader();
    }
  }

  const gpuResources = guard.getStats();
  guard.dispose();
  const gpuErrors = errorWatch.getErrors();
  errorWatch.dispose();
  if (ownsDevice) {
    device.destroy?.();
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

/**
 * Resolves when the stream no longer uses `chunk`. Callers unmap or reuse the memory after this, so
 * a `true` result from `write()` is not sufficient: the stream can still hold a small chunk.
 */
function writeChunk(stream: NodeJS.WritableStream, chunk: Uint8Array): Promise<void> {
  return new Promise((resolveWrite, rejectWrite) => {
    stream.write(chunk, (err) => (err ? rejectWrite(err) : resolveWrite()));
  });
}

const CLOSED_PIPE_CODES: readonly unknown[] = ["EPIPE", "ECONNRESET", "ERR_STREAM_DESTROYED"];

function isClosedPipeError(err: unknown): boolean {
  return isRecord(err) && CLOSED_PIPE_CODES.includes(err.code);
}

function buildFfmpegArgs(opts: {
  readonly width: number;
  readonly height: number;
  readonly fps: number;
  readonly crf: number;
  readonly codec: RecordCodec;
  readonly tenBit: boolean;
  readonly preset?: string;
  readonly audioPath?: string;
  readonly cuts: readonly number[];
  readonly startFrame: number;
  readonly totalFrames: number;
  readonly outPath: string;
}): string[] {
  const inputPixFmt = opts.tenBit ? "rgb48le" : "rgba";
  const args: string[] = [
    "-hide_banner",
    "-loglevel",
    "error",
    "-f",
    "rawvideo",
    "-pix_fmt",
    inputPixFmt,
    "-s",
    `${opts.width}x${opts.height}`,
    "-r",
    String(opts.fps),
    "-i",
    "pipe:0",
  ];

  if (opts.audioPath) {
    args.push("-i", opts.audioPath, "-map", "0:v:0", "-map", "1:a:0");
  }

  // Always convert explicitly to BT.709 limited range and tag container metadata so HD players match.
  args.push(
    "-vf",
    "scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
  );

  if (opts.codec === "prores") {
    args.push("-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le");
  } else if (opts.codec === "hevc") {
    args.push(
      "-c:v",
      "libx265",
      "-pix_fmt",
      opts.tenBit ? "yuv420p10le" : "yuv420p",
      "-crf",
      String(opts.crf),
      "-tag:v",
      "hvc1",
    );
    if (opts.preset) args.push("-preset", opts.preset);
  } else {
    args.push(
      "-c:v",
      "libx264",
      "-pix_fmt",
      opts.tenBit ? "yuv420p10le" : "yuv420p",
      "-crf",
      String(opts.crf),
    );
    if (opts.preset) args.push("-preset", opts.preset);
  }

  args.push(
    "-color_range",
    "tv",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
    "-colorspace",
    "bt709",
    "-r",
    String(opts.fps),
    "-fps_mode",
    "cfr",
  );

  const relativeCuts = opts.cuts
    .filter((f) => f > opts.startFrame && f < opts.startFrame + opts.totalFrames)
    .map((f) => ((f - opts.startFrame) / opts.fps).toFixed(6));
  if (relativeCuts.length > 0) {
    args.push("-force_key_frames", relativeCuts.join(","));
    if (opts.codec === "h264") {
      args.push("-x264-params", "scenecut=0:colorprim=bt709:transfer=bt709:colormatrix=bt709");
    }
  }

  if (opts.audioPath) {
    if (opts.codec === "prores") {
      args.push("-c:a", "pcm_s24le");
    } else {
      args.push("-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2");
    }
  }

  if (opts.codec !== "prores") {
    args.push("-movflags", "+faststart");
  }
  args.push("-y", opts.outPath);
  return args;
}

export async function recordHeadlessVideo(opts: RecordOptions): Promise<RecordReport> {
  const root = resolve(opts.root ?? process.cwd());
  const entryPath = resolve(root, opts.entry);
  const outPath = resolve(root, opts.out);
  const width = opts.width ?? 1920;
  const height = opts.height ?? 1080;
  const fps = opts.fps ?? 60;
  const crf = opts.crf ?? 18;
  const warmupFrames = opts.warmupFrames ?? 0;
  const subframes = opts.subframes ?? 1;
  const shutter = opts.shutter ?? 0.5;
  const isHdr = opts.hdr === true;
  const format: HeadlessColorFormat = isHdr ? "rgba16float" : "rgba8unorm";
  const tonemap: HdrTonemapMode = opts.tonemap ?? "agx";
  const exposure = opts.exposure ?? 1.0;
  const codec: RecordCodec = opts.codec ?? "h264";
  const tenBit = opts.tenBit === true || codec === "prores";
  const params: HeadlessParams = opts.params ?? {};
  const cuts = opts.cuts ?? [];
  const cutSet = new Set(cuts);
  const audioPath = opts.audio ? resolve(root, opts.audio) : undefined;
  const dt = 1 / fps;

  if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
    throw new Error(`Invalid record dimensions: ${width}x${height}`);
  }
  if (width % 2 !== 0 || height % 2 !== 0) {
    throw new Error(`Video dimensions must be even for yuv420p encoding (got ${width}x${height})`);
  }
  if (!Number.isInteger(subframes) || subframes <= 0) {
    throw new Error(`Invalid --subframes value: ${subframes}`);
  }
  const { startFrame, count: totalFrames, hasSeekTarget } = resolveStartAndCount(
    opts,
    fps,
    Math.max(1, Math.round((opts.duration ?? 5) * fps)),
  );
  if (!Number.isInteger(totalFrames) || totalFrames <= 0) {
    throw new Error(`Invalid record frame count: ${totalFrames}`);
  }

  mkdirSync(dirname(outPath), { recursive: true });
  const ffmpegBin = opts.ffmpegBin ?? "ffmpeg";
  const ffmpegArgs = buildFfmpegArgs({
    width,
    height,
    fps,
    crf,
    codec,
    tenBit,
    ...(opts.preset !== undefined ? { preset: opts.preset } : {}),
    ...(audioPath !== undefined ? { audioPath } : {}),
    cuts,
    startFrame,
    totalFrames,
    outPath,
  });

  const { device, ownsDevice } = opts.device
    ? { device: opts.device, ownsDevice: false }
    : await acquireHeadlessDevice(root);
  const guard = installGpuLeakGuard(device, { exposeGlobal: false });
  const errorWatch = watchGpuErrors(device);
  const bytesPerRow = alignBytesPerRow(width, isHdr ? 8 : 4);
  const readbackSize = bytesPerRow * height;
  const useAccum = isHdr || subframes > 1 || tenBit;
  const accum = useAccum ? new Float32Array(width * height * 4) : null;
  const pipeOut = useAccum ? new Uint8Array(width * height * (tenBit ? 6 : 4)) : null;
  const continuity = new FrameContinuityTracker(width, height, cuts);

  const child = spawn(ffmpegBin, ffmpegArgs, { stdio: ["pipe", "ignore", "pipe"] });
  let stderr = "";
  child.stderr.on("data", (d: Buffer) => {
    stderr += d.toString("utf8");
  });
  const exitPromise = new Promise<number>((resolveExit, rejectExit) => {
    child.once("error", (err) => {
      rejectExit(
        new Error(
          `Failed to start '${ffmpegBin}' for MP4 recording (${err.message}). Install ffmpeg or pass --ffmpeg=<path>.`,
        ),
      );
    });
    child.once("close", (code) => resolveExit(code ?? 1));
  });
  // The loop reads both failures later: `writeChunk` rejects, and the catch block awaits `exitPromise`.
  exitPromise.catch(() => {});
  child.stdin.on("error", () => {});
  const encoderExitError = (exitCode: number): Error =>
    new Error(`ffmpeg exited with code ${exitCode}: ${stderr.trim() || "no stderr"}`);

  let colorTex: HeadlessTextureLike | null = null;
  let readbackBufs: [HeadlessReadbackBufferLike | null, HeadlessReadbackBufferLike | null] = [null, null];
  let scene: HeadlessSceneInstance | null = null;
  let disposeLoader: (() => Promise<void>) | undefined;
  const timingsMs: number[] = [];
  const rowBytes = width * 4;
  const rowScratch = !useAccum && bytesPerRow !== rowBytes ? new Uint8Array(rowBytes * height) : null;

  const flushStaging = async (
    buf: HeadlessReadbackBufferLike,
    mapPromise: Promise<void>,
    absFrame: number,
  ): Promise<void> => {
    await mapPromise;
    try {
      const mapped = new Uint8Array(buf.getMappedRange(0, readbackSize));
      if (!rowScratch) {
        continuity.pushRgba8(mapped, absFrame);
        await writeChunk(child.stdin, mapped);
      } else {
        for (let y = 0; y < height; y += 1) {
          const srcOff = y * bytesPerRow;
          rowScratch.set(mapped.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
        }
        continuity.pushRgba8(rowScratch, absFrame);
        await writeChunk(child.stdin, rowScratch);
      }
    } finally {
      buf.unmap();
    }
  };

  try {
    colorTex = device.createTexture({
      size: { width, height, depthOrArrayLayers: 1 },
      format,
      usage: GPU_TEXTURE_USAGE_RENDER_ATTACHMENT | GPU_TEXTURE_USAGE_COPY_SRC,
    });
    const colorView = colorTex.createView();
    readbackBufs[0] = device.createBuffer({
      size: readbackSize,
      usage: GPU_BUFFER_USAGE_MAP_READ | GPU_BUFFER_USAGE_COPY_DST,
    });
    readbackBufs[1] = device.createBuffer({
      size: readbackSize,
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

    if (useAccum && accum && pipeOut && readbackBufs[0]) {
      const buf = readbackBufs[0];
      for (let i = 0; i < totalFrames; i += 1) {
        const t0 = performance.now();
        const isCutFrame = i === 0 || cutSet.has(simFrame);
        if (scene.step && !(i === 0 && hasSeekTarget && scene.seek)) {
          await scene.step(dt, simFrame);
        }
        await renderAccumulatedFrame(
          device,
          scene,
          colorTex,
          colorView,
          buf,
          accum,
          width,
          height,
          bytesPerRow,
          simFrame,
          dt,
          subframes,
          shutter,
          isHdr,
          isCutFrame,
        );
        if (tenBit) {
          resolveAccumToRgb48Le(accum, pipeOut, subframes, isHdr, tonemap, exposure);
          continuity.pushRgb48Le(pipeOut, simFrame);
        } else {
          resolveAccumToRgba8(accum, pipeOut, subframes, isHdr, tonemap, exposure);
          continuity.pushRgba8(pipeOut, simFrame);
        }
        await writeChunk(child.stdin, pipeOut);
        timingsMs.push(performance.now() - t0);
        simFrame += 1;
      }
    } else {
      let pending: { buf: HeadlessReadbackBufferLike; mapPromise: Promise<void>; startMs: number; absFrame: number } | null = null;
      for (let i = 0; i < totalFrames; i += 1) {
        const slot = i & 1;
        const buf = readbackBufs[slot];
        if (!buf) throw new Error("Staging buffer unexpectedly uninitialized");
        const t0 = performance.now();
        const isCutFrame = i === 0 || cutSet.has(simFrame);
        if (scene.step && !(i === 0 && hasSeekTarget && scene.seek)) {
          await scene.step(dt, simFrame);
        }
        const info: HeadlessSubframeInfo = {
          subframeIndex: 0,
          subframeCount: 1,
          shutterOffset: 0,
          timeSec: simFrame * dt,
          isCutFrame,
          resetHistory: isCutFrame,
        };
        const enc = device.createCommandEncoder();
        await scene.render(enc, colorView, width, height, simFrame, info);
        enc.copyTextureToBuffer(
          { texture: colorTex },
          { buffer: buf, bytesPerRow, rowsPerImage: height },
          { width, height, depthOrArrayLayers: 1 },
        );
        device.queue.submit([enc.finish()]);
        const mapPromise = buf.mapAsync(GPU_MAP_MODE_READ, 0, readbackSize);
        // If an earlier frame fails, `destroy()` rejects this promise before `flushStaging` awaits it.
        mapPromise.catch(() => {});

        if (pending) {
          await flushStaging(pending.buf, pending.mapPromise, pending.absFrame);
          timingsMs.push(performance.now() - pending.startMs);
          pending = null;
        }
        pending = { buf, mapPromise, startMs: t0, absFrame: simFrame };
        simFrame += 1;
      }
      if (pending) {
        await flushStaging(pending.buf, pending.mapPromise, pending.absFrame);
        timingsMs.push(performance.now() - pending.startMs);
        pending = null;
      }
    }

    child.stdin.end();
    const exitCode = await exitPromise;
    if (exitCode !== 0) {
      throw encoderExitError(exitCode);
    }
  } catch (err) {
    // A closed pipe is only a symptom. The exit code and stderr of ffmpeg have the cause.
    if (isClosedPipeError(err)) throw encoderExitError(await exitPromise);
    if (!child.killed) child.kill("SIGTERM");
    child.stdin.destroy();
    await exitPromise.catch(() => 1);
    throw err;
  } finally {
    try {
      await scene?.dispose?.();
    } finally {
      readbackBufs[0]?.destroy();
      readbackBufs[1]?.destroy();
      colorTex?.destroy();
      if (disposeLoader) await disposeLoader();
    }
  }

  const gpuResources = guard.getStats();
  guard.dispose();
  const gpuErrors = errorWatch.getErrors();
  errorWatch.dispose();
  if (ownsDevice) {
    device.destroy?.();
  }

  const durationSec = Math.round((totalFrames / fps) * 1000) / 1000;
  const videoMetrics = continuity.finish();
  const audioMetrics = audioPath ? analyzeAudioWavFile(audioPath, totalFrames / fps) : undefined;
  const containerResult = opts.verifyDelivery
    ? verifyEncodedContainer(outPath, {
        ...(opts.ffprobeBin !== undefined ? { ffprobeBin: opts.ffprobeBin } : {}),
        expectedWidth: width,
        expectedHeight: height,
        expectedFrames: totalFrames,
        expectedFps: fps,
        expectAudio: audioPath !== undefined,
        expect10Bit: tenBit,
        expectProRes: codec === "prores",
      })
    : undefined;

  const enforceDelivery =
    opts.verifyDelivery === true ||
    opts.maxDuplicates !== undefined ||
    opts.maxMadOutliers !== undefined ||
    opts.maxBlackFrames !== undefined ||
    opts.maxTruePeakDb !== undefined;
  const thresholds: DeliveryGateThresholds = {
    ...(opts.maxDuplicates !== undefined
      ? { maxDuplicates: opts.maxDuplicates }
      : opts.verifyDelivery
        ? { maxDuplicates: 0 }
        : {}),
    ...(opts.maxMadOutliers !== undefined
      ? { maxMadOutliers: opts.maxMadOutliers }
      : opts.verifyDelivery
        ? { maxMadOutliers: 0 }
        : {}),
    ...(opts.maxBlackFrames !== undefined ? { maxBlackFrames: opts.maxBlackFrames } : {}),
    ...(opts.maxTruePeakDb !== undefined ? { maxTruePeakDb: opts.maxTruePeakDb } : {}),
  };
  const delivery = evaluateDeliveryReport(videoMetrics, audioMetrics, containerResult, thresholds);

  const leakFree =
    gpuResources.liveTextures === 0 &&
    gpuResources.liveBuffers === 0 &&
    gpuResources.msaaStoreViolations === 0;
  const deliveryOk = enforceDelivery ? delivery.ok : true;

  return {
    ok: leakFree && gpuErrors.length === 0 && deliveryOk,
    entry: entryPath,
    out: outPath,
    width,
    height,
    fps,
    framesRendered: totalFrames,
    durationSec,
    timing: summarizeTimings(timingsMs),
    gpuResources,
    gpuErrors,
    delivery,
  };
}
