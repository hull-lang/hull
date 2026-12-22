// Headless WebGPU (Dawn/Metal/Vulkan) frame capture, temporal VQA strips, and MP4 recording.

import { execFileSync, spawn } from "node:child_process";
import { mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, extname, join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import {
  installGpuLeakGuard,
  type GpuDestroyableLike,
  type GpuLeakGuardDeviceLike,
  type GpuRenderPassDescriptorLike,
  type GpuResourceStats,
  type GpuUncapturedErrorEventLike,
} from "@hull-lang/sdk";
import { resolveHullBin } from "./compiler";
import { hull } from "./plugin";
import { alignBytesPerRow, encodeRgbaPng, unpackAlignedRgbaRows } from "./png";
import { processWgslFile } from "./wgsl";

const GPU_TEXTURE_USAGE_COPY_SRC = 0x01;
const GPU_TEXTURE_USAGE_RENDER_ATTACHMENT = 0x10;
const GPU_BUFFER_USAGE_MAP_READ = 0x0001;
const GPU_BUFFER_USAGE_COPY_DST = 0x0008;
const GPU_BUFFER_USAGE_UNIFORM = 0x0040;
const GPU_MAP_MODE_READ = 0x0001;

export interface HeadlessTextureLike extends GpuDestroyableLike {
  createView(): GPUTextureView;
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
  copyTextureToBuffer(
    source: { texture: HeadlessTextureLike },
    destination: { buffer: HeadlessReadbackBufferLike; bytesPerRow: number; rowsPerImage: number },
    copySize: { width: number; height: number; depthOrArrayLayers: number },
  ): void;
  finish(): GPUCommandBuffer;
}

export interface HeadlessQueueLike {
  submit(commandBuffers: Iterable<GPUCommandBuffer>): void;
  writeBuffer(buffer: HeadlessReadbackBufferLike, bufferOffset: number, data: ArrayBufferView): void;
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
  addEventListener?(type: "uncapturederror", listener: (event: HeadlessGpuErrorEventLike) => void): void;
  removeEventListener?(type: "uncapturederror", listener: (event: HeadlessGpuErrorEventLike) => void): void;
  destroy?(): void;
}

export interface HeadlessStageContext {
  readonly device: HeadlessDeviceLike;
  readonly width: number;
  readonly height: number;
  readonly format: "rgba8unorm";
  readonly fps: number;
}

export interface HeadlessSceneInstance {
  step?(dt: number, frameIndex: number): void | Promise<void>;
  render(
    encoder: HeadlessCommandEncoderLike,
    colorView: GPUTextureView,
    width: number,
    height: number,
    frameIndex: number,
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
  readonly warmupFrames?: number;
  readonly stepEvery?: number;
  readonly fps?: number;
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
  readonly warmupFrames?: number;
  readonly fps?: number;
  readonly crf?: number;
  readonly out: string;
  readonly json?: boolean;
  readonly hullBin?: string;
  readonly ffmpegBin?: string;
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

export async function requestDawnDevice(adapter: DawnAdapterLike): Promise<HeadlessDeviceLike> {
  if (adapter.features?.has("timestamp-query")) {
    return adapter.requestDevice({ requiredFeatures: ["timestamp-query"] });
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
      step(dt) {
        elapsed += dt;
      },
      render(encoder, colorView, width, height, frameIndex) {
        if (uniformBuf) {
          uniformData[0] = elapsed;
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

async function readbackFrameRgba(
  device: HeadlessDeviceLike,
  colorTex: HeadlessTextureLike,
  readbackBuf: HeadlessReadbackBufferLike,
  width: number,
  height: number,
  bytesPerRow: number,
  encoder: HeadlessCommandEncoderLike,
): Promise<Uint8Array> {
  encoder.copyTextureToBuffer(
    { texture: colorTex },
    { buffer: readbackBuf, bytesPerRow, rowsPerImage: height },
    { width, height, depthOrArrayLayers: 1 },
  );
  device.queue.submit([encoder.finish()]);
  await readbackBuf.mapAsync(GPU_MAP_MODE_READ, 0, bytesPerRow * height);
  try {
    const mapped = new Uint8Array(readbackBuf.getMappedRange(0, bytesPerRow * height));
    return unpackAlignedRgbaRows(mapped, width, height, bytesPerRow);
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

export async function captureHeadlessFrames(opts: CaptureOptions): Promise<CaptureReport> {
  const root = resolve(opts.root ?? process.cwd());
  const entryPath = resolve(root, opts.entry);
  const width = opts.width ?? 1280;
  const height = opts.height ?? 720;
  const frames = opts.frames ?? 1;
  const warmupFrames = opts.warmupFrames ?? 0;
  const stepEvery = opts.stepEvery ?? 1;
  const fps = opts.fps ?? 60;
  const dt = 1 / fps;

  if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
    throw new Error(`Invalid capture dimensions: ${width}x${height}`);
  }
  if (!Number.isInteger(frames) || frames <= 0) {
    throw new Error(`Invalid capture frame count: ${frames}`);
  }
  if (!Number.isInteger(stepEvery) || stepEvery <= 0) {
    throw new Error(`Invalid --step-every value: ${stepEvery}`);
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
  const bytesPerRow = alignBytesPerRow(width);
  const readbackSize = bytesPerRow * height;

  let colorTex: HeadlessTextureLike | null = null;
  let readbackBuf: HeadlessReadbackBufferLike | null = null;
  let scene: HeadlessSceneInstance | null = null;
  let disposeLoader: (() => Promise<void>) | undefined;
  const framePaths: string[] = [];
  const timingsMs: number[] = [];

  try {
    colorTex = device.createTexture({
      size: { width, height, depthOrArrayLayers: 1 },
      format: "rgba8unorm",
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
    scene = await factory({ device, width, height, format: "rgba8unorm", fps });

    let simFrame = 0;
    for (let w = 0; w < warmupFrames; w += 1) {
      if (scene.step) await scene.step(dt, simFrame);
      const enc = device.createCommandEncoder();
      await scene.render(enc, colorView, width, height, simFrame);
      device.queue.submit([enc.finish()]);
      simFrame += 1;
    }

    for (let i = 0; i < frames; i += 1) {
      const stepsToRun = i === 0 ? 1 : stepEvery;
      const t0 = performance.now();
      for (let s = 0; s < stepsToRun; s += 1) {
        if (scene.step) await scene.step(dt, simFrame);
        simFrame += 1;
      }
      const enc = device.createCommandEncoder();
      await scene.render(enc, colorView, width, height, simFrame - 1);
      const rgba = await readbackFrameRgba(device, colorTex, readbackBuf, width, height, bytesPerRow, enc);
      const elapsedMs = performance.now() - t0;
      timingsMs.push(elapsedMs);

      const pngBytes = encodeRgbaPng(rgba, width, height);
      const outPath = singlePngOut
        ? outSpec
        : join(outDir, `frame_${String(i).padStart(3, "0")}.png`);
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

export async function recordHeadlessVideo(opts: RecordOptions): Promise<RecordReport> {
  const root = resolve(opts.root ?? process.cwd());
  const entryPath = resolve(root, opts.entry);
  const outPath = resolve(root, opts.out);
  const width = opts.width ?? 1920;
  const height = opts.height ?? 1080;
  const fps = opts.fps ?? 60;
  const crf = opts.crf ?? 18;
  const warmupFrames = opts.warmupFrames ?? 0;
  const totalFrames = opts.frames ?? Math.max(1, Math.round((opts.duration ?? 5) * fps));
  const dt = 1 / fps;

  if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
    throw new Error(`Invalid record dimensions: ${width}x${height}`);
  }
  if (width % 2 !== 0 || height % 2 !== 0) {
    throw new Error(`Video dimensions must be even for yuv420p encoding (got ${width}x${height})`);
  }
  if (!Number.isInteger(totalFrames) || totalFrames <= 0) {
    throw new Error(`Invalid record frame count: ${totalFrames}`);
  }

  mkdirSync(dirname(outPath), { recursive: true });
  const ffmpegBin = opts.ffmpegBin ?? "ffmpeg";
  const ffmpegArgs = [
    "-hide_banner",
    "-loglevel",
    "error",
    "-f",
    "rawvideo",
    "-pix_fmt",
    "rgba",
    "-s",
    `${width}x${height}`,
    "-r",
    String(fps),
    "-i",
    "pipe:0",
    // By default, ffmpeg writes untagged BT.601, but players decode HD video as BT.709.
    "-vf",
    "scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
    "-c:v",
    "libx264",
    "-pix_fmt",
    "yuv420p",
    "-crf",
    String(crf),
    "-movflags",
    "+faststart",
    "-y",
    outPath,
  ];

  const { device, ownsDevice } = opts.device
    ? { device: opts.device, ownsDevice: false }
    : await acquireHeadlessDevice(root);
  const guard = installGpuLeakGuard(device, { exposeGlobal: false });
  const errorWatch = watchGpuErrors(device);
  const bytesPerRow = alignBytesPerRow(width);
  const readbackSize = bytesPerRow * height;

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
  const rowScratch = bytesPerRow === rowBytes ? null : new Uint8Array(rowBytes * height);

  const flushStaging = async (
    buf: HeadlessReadbackBufferLike,
    mapPromise: Promise<void>,
  ): Promise<void> => {
    await mapPromise;
    try {
      const mapped = new Uint8Array(buf.getMappedRange(0, readbackSize));
      if (!rowScratch) {
        await writeChunk(child.stdin, mapped);
      } else {
        for (let y = 0; y < height; y += 1) {
          const srcOff = y * bytesPerRow;
          rowScratch.set(mapped.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
        }
        await writeChunk(child.stdin, rowScratch);
      }
    } finally {
      buf.unmap();
    }
  };

  try {
    colorTex = device.createTexture({
      size: { width, height, depthOrArrayLayers: 1 },
      format: "rgba8unorm",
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
    scene = await factory({ device, width, height, format: "rgba8unorm", fps });

    let simFrame = 0;
    for (let w = 0; w < warmupFrames; w += 1) {
      if (scene.step) await scene.step(dt, simFrame);
      const enc = device.createCommandEncoder();
      await scene.render(enc, colorView, width, height, simFrame);
      device.queue.submit([enc.finish()]);
      simFrame += 1;
    }

    let pending: { buf: HeadlessReadbackBufferLike; mapPromise: Promise<void>; startMs: number } | null = null;
    for (let i = 0; i < totalFrames; i += 1) {
      const slot = i & 1;
      const buf = readbackBufs[slot];
      if (!buf) throw new Error("Staging buffer unexpectedly uninitialized");
      const t0 = performance.now();
      if (scene.step) await scene.step(dt, simFrame);
      const enc = device.createCommandEncoder();
      await scene.render(enc, colorView, width, height, simFrame);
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
        await flushStaging(pending.buf, pending.mapPromise);
        timingsMs.push(performance.now() - pending.startMs);
        pending = null;
      }
      pending = { buf, mapPromise, startMs: t0 };
      simFrame += 1;
    }
    if (pending) {
      await flushStaging(pending.buf, pending.mapPromise);
      timingsMs.push(performance.now() - pending.startMs);
      pending = null;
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

  const leakFree =
    gpuResources.liveTextures === 0 &&
    gpuResources.liveBuffers === 0 &&
    gpuResources.msaaStoreViolations === 0;

  return {
    ok: leakFree && gpuErrors.length === 0,
    entry: entryPath,
    out: outPath,
    width,
    height,
    fps,
    framesRendered: totalFrames,
    durationSec: Math.round((totalFrames / fps) * 1000) / 1000,
    timing: summarizeTimings(timingsMs),
    gpuResources,
    gpuErrors,
  };
}

function parsePositiveIntFlag(raw: string, flagName: string): number {
  const n = Number(raw);
  if (!Number.isInteger(n) || n <= 0) {
    throw new Error(`Invalid ${flagName} value: "${raw}" (expected positive integer)`);
  }
  return n;
}

function parseNonNegativeIntFlag(raw: string, flagName: string): number {
  const n = Number(raw);
  if (!Number.isInteger(n) || n < 0) {
    throw new Error(`Invalid ${flagName} value: "${raw}" (expected non-negative integer)`);
  }
  return n;
}

function parsePositiveFloatFlag(raw: string, flagName: string): number {
  const n = Number(raw);
  if (!Number.isFinite(n) || n <= 0) {
    throw new Error(`Invalid ${flagName} value: "${raw}" (expected positive number)`);
  }
  return n;
}

export interface ParsedCaptureCli extends CaptureOptions {
  readonly help: boolean;
}

export interface ParsedRecordCli extends RecordOptions {
  readonly help: boolean;
}

export function formatCaptureHelp(): string {
  return `hull-vite capture — Headless Dawn/Metal WebGPU frame & temporal VQA capture (zero Chrome)

Usage:
  hull-vite capture <stage.mjs|shader.wgsl> [options]

Options:
  --width=<px>              Frame width (default: 1280)
  --height=<px>             Frame height (default: 720)
  --frames=<n>              Number of frames to capture (default: 1)
  --warmup=<n>              Warmup frames before capture (default: 0)
  --step-every=<n>          Simulation ticks between captured frames (default: 1). More than 1
                            passes '--keyframes' to 'hull vqa': no default SSIM-spike or pop check
  --fps=<n>                 Fixed simulation framerate (default: 60)
  --out=<dir|file.png>      Output directory or single PNG path (default: .hull-qa/capture)
  --vqa                     Run 'hull vqa --json' on captured frames (and auto contact sheet)
  --contact-sheet=<file>    Write stitched temporal contact sheet PNG via 'hull vqa'
  --heatmap=<file>          Write diff heatmap PNG via 'hull vqa'
  --min-ssim=<f>            Minimum pair SSIM threshold passed to 'hull vqa'
  --no-expect-motion        Disable '--expect-motion' check on multi-frame VQA
  --json                    Print structured JSON report
`;
}

export function formatRecordHelp(): string {
  return `hull-vite record — Headless Dawn/Metal WebGPU MP4 recorder via ffmpeg pipe (zero Chrome)

Usage:
  hull-vite record <stage.mjs|shader.wgsl> --out=<video.mp4> [options]

Options:
  --out=<file.mp4>          Output MP4 path (default: out.mp4)
  --width=<px>              Even video width (default: 1920)
  --height=<px>             Even video height (default: 1080)
  --duration=<sec>          Duration in seconds (default: 5)
  --frames=<n>              Explicit frame count (overrides --duration)
  --warmup=<n>              Warmup frames before recording (default: 0)
  --fps=<n>                 Video & simulation framerate (default: 60)
  --crf=<n>                 x264 CRF quality (default: 18)
  --ffmpeg=<path>           Custom ffmpeg binary path
  --json                    Print structured JSON report
`;
}

export function parseCaptureArgs(args: readonly string[]): ParsedCaptureCli {
  if (args.length === 0 || args.includes("-h") || args.includes("--help")) {
    return { entry: "", help: true };
  }
  let entry = "";
  let width: number | undefined;
  let height: number | undefined;
  let frames: number | undefined;
  let warmupFrames: number | undefined;
  let stepEvery: number | undefined;
  let fps: number | undefined;
  let out: string | undefined;
  let vqa = false;
  let contactSheet: string | undefined;
  let heatmap: string | undefined;
  let expectMotion: boolean | undefined;
  let minSsim: number | undefined;
  let json = false;

  for (const arg of args) {
    if (arg.startsWith("--width=")) width = parsePositiveIntFlag(arg.slice(8), "--width");
    else if (arg.startsWith("--height=")) height = parsePositiveIntFlag(arg.slice(9), "--height");
    else if (arg.startsWith("--frames=")) frames = parsePositiveIntFlag(arg.slice(9), "--frames");
    else if (arg.startsWith("--warmup=")) warmupFrames = parseNonNegativeIntFlag(arg.slice(9), "--warmup");
    else if (arg.startsWith("--step-every=")) stepEvery = parsePositiveIntFlag(arg.slice(13), "--step-every");
    else if (arg.startsWith("--fps=")) fps = parsePositiveIntFlag(arg.slice(6), "--fps");
    else if (arg.startsWith("--out=")) out = arg.slice(6);
    else if (arg === "--vqa") vqa = true;
    else if (arg.startsWith("--contact-sheet=")) contactSheet = arg.slice(16);
    else if (arg.startsWith("--heatmap=")) heatmap = arg.slice(10);
    else if (arg.startsWith("--min-ssim=")) minSsim = parsePositiveFloatFlag(arg.slice(11), "--min-ssim");
    else if (arg === "--no-expect-motion") expectMotion = false;
    else if (arg === "--expect-motion") expectMotion = true;
    else if (arg === "--json") json = true;
    else if (arg.startsWith("-")) throw new Error(`Unknown capture flag: ${arg}`);
    else if (!entry) entry = arg;
    else throw new Error(`Unexpected extra capture argument: ${arg}`);
  }
  if (!entry) {
    throw new Error("Missing entry path. Usage: hull-vite capture <stage.mjs|shader.wgsl> [options]");
  }
  return {
    help: false,
    entry,
    ...(width !== undefined ? { width } : {}),
    ...(height !== undefined ? { height } : {}),
    ...(frames !== undefined ? { frames } : {}),
    ...(warmupFrames !== undefined ? { warmupFrames } : {}),
    ...(stepEvery !== undefined ? { stepEvery } : {}),
    ...(fps !== undefined ? { fps } : {}),
    ...(out !== undefined ? { out } : {}),
    ...(vqa ? { vqa } : {}),
    ...(contactSheet !== undefined ? { contactSheet } : {}),
    ...(heatmap !== undefined ? { heatmap } : {}),
    ...(expectMotion !== undefined ? { expectMotion } : {}),
    ...(minSsim !== undefined ? { minSsim } : {}),
    ...(json ? { json } : {}),
  };
}

export function parseRecordArgs(args: readonly string[]): ParsedRecordCli {
  if (args.length === 0 || args.includes("-h") || args.includes("--help")) {
    return { entry: "", out: "out.mp4", help: true };
  }
  let entry = "";
  let out = "out.mp4";
  let width: number | undefined;
  let height: number | undefined;
  let duration: number | undefined;
  let frames: number | undefined;
  let warmupFrames: number | undefined;
  let fps: number | undefined;
  let crf: number | undefined;
  let ffmpegBin: string | undefined;
  let json = false;

  for (const arg of args) {
    if (arg.startsWith("--out=")) out = arg.slice(6);
    else if (arg.startsWith("--width=")) width = parsePositiveIntFlag(arg.slice(8), "--width");
    else if (arg.startsWith("--height=")) height = parsePositiveIntFlag(arg.slice(9), "--height");
    else if (arg.startsWith("--duration=")) duration = parsePositiveFloatFlag(arg.slice(11), "--duration");
    else if (arg.startsWith("--frames=")) frames = parsePositiveIntFlag(arg.slice(9), "--frames");
    else if (arg.startsWith("--warmup=")) warmupFrames = parseNonNegativeIntFlag(arg.slice(9), "--warmup");
    else if (arg.startsWith("--fps=")) fps = parsePositiveIntFlag(arg.slice(6), "--fps");
    else if (arg.startsWith("--crf=")) crf = parseNonNegativeIntFlag(arg.slice(6), "--crf");
    else if (arg.startsWith("--ffmpeg=")) ffmpegBin = arg.slice(9);
    else if (arg === "--json") json = true;
    else if (arg.startsWith("-")) throw new Error(`Unknown record flag: ${arg}`);
    else if (!entry) entry = arg;
    else throw new Error(`Unexpected extra record argument: ${arg}`);
  }
  if (!entry) {
    throw new Error("Missing entry path. Usage: hull-vite record <stage.mjs|shader.wgsl> --out=out.mp4");
  }
  return {
    help: false,
    entry,
    out,
    ...(width !== undefined ? { width } : {}),
    ...(height !== undefined ? { height } : {}),
    ...(duration !== undefined ? { duration } : {}),
    ...(frames !== undefined ? { frames } : {}),
    ...(warmupFrames !== undefined ? { warmupFrames } : {}),
    ...(fps !== undefined ? { fps } : {}),
    ...(crf !== undefined ? { crf } : {}),
    ...(ffmpegBin !== undefined ? { ffmpegBin } : {}),
    ...(json ? { json } : {}),
  };
}

export function formatCaptureReport(report: CaptureReport): string {
  const lines = [
    `[hull-vite capture] ${report.ok ? "PASS" : "FAIL"} — ${report.frames.length} frame(s) @ ${report.width}x${report.height}`,
    `  timing: p50=${report.timing.p50Ms}ms p95=${report.timing.p95Ms}ms mean=${report.timing.meanMs}ms`,
    `  gpu leaks: liveTextures=${report.gpuResources.liveTextures} liveBuffers=${report.gpuResources.liveBuffers} msaaStoreViolations=${report.gpuResources.msaaStoreViolations}`,
  ];
  if (report.contactSheet) lines.push(`  contact-sheet: ${report.contactSheet}`);
  if (report.heatmap) lines.push(`  heatmap: ${report.heatmap}`);
  for (const e of report.gpuErrors) lines.push(`  gpu error: ${e}`);
  for (const f of report.frames) lines.push(`  frame: ${f}`);
  return lines.join("\n");
}

export function formatRecordReport(report: RecordReport): string {
  return [
    `[hull-vite record] ${report.ok ? "PASS" : "FAIL"} — ${report.framesRendered} frames (${report.durationSec}s @ ${report.fps}fps, ${report.width}x${report.height})`,
    `  out: ${report.out}`,
    `  timing: p50=${report.timing.p50Ms}ms p95=${report.timing.p95Ms}ms mean=${report.timing.meanMs}ms`,
    `  gpu leaks: liveTextures=${report.gpuResources.liveTextures} liveBuffers=${report.gpuResources.liveBuffers} msaaStoreViolations=${report.gpuResources.msaaStoreViolations}`,
    ...report.gpuErrors.map((e) => `  gpu error: ${e}`),
  ].join("\n");
}
