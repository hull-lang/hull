// Declarative multi-pass WebGPU helpers: parallel WGSL shader compilation,
// zero-copy Hull table buffers, HDR mip pyramids, TBDR-safe MSAA targets,
// and leak-free resize-managed GPU graphs.

import { allocateAll, runCleanups } from "./cleanup";
import type { GpuCanvasSize, GpuResizeOptions } from "./context";
import {
  installGpuLeakGuard,
  type GpuLeakGuardDeviceLike,
  type GpuLeakGuardHandle,
  type GpuLeakGuardOptions,
} from "./leak_guard";
import {
  createGpuPassTimer,
  type GpuPassTimerDeviceLike,
  type GpuPassTimerHandle,
  type GpuQuerySetLike,
  type GpuReadbackBufferLike,
} from "./timer";

// =============================================================================
// Shader Compilation
// =============================================================================

export interface ShaderCompilationMessageLike {
  readonly type: "error" | "warning" | "info";
  readonly message: string;
  readonly lineNum: number;
  readonly linePos: number;
}

export interface ShaderCompilationInfoLike {
  readonly messages: readonly ShaderCompilationMessageLike[];
}

export interface ShaderModuleLike {
  getCompilationInfo(): Promise<ShaderCompilationInfoLike>;
}

export interface ShaderCompilerDeviceLike<TModule extends ShaderModuleLike = GPUShaderModule> {
  createShaderModule(descriptor: { readonly label?: string; readonly code: string }): TModule;
}

export interface ShaderDiagnostic {
  readonly shader: string;
  readonly type: "error" | "warning" | "info";
  readonly lineNum: number;
  readonly linePos: number;
  readonly message: string;
}

export interface CompileShadersOptions {
  readonly signal?: AbortSignal;
  /** Throw an Error if any WGSL warning is emitted (default: false). */
  readonly failOnWarning?: boolean;
}

export type CompiledShaderMap<
  TSources extends Readonly<Record<string, string>>,
  TModule extends ShaderModuleLike = GPUShaderModule,
> = {
  readonly [K in keyof TSources]: TModule;
};

export interface CompiledShadersResult<
  TSources extends Readonly<Record<string, string>>,
  TModule extends ShaderModuleLike = GPUShaderModule,
> {
  readonly modules: CompiledShaderMap<TSources, TModule>;
  readonly warnings: readonly ShaderDiagnostic[];
}

function throwIfSignalAborted(signal: AbortSignal | undefined): void {
  if (!signal?.aborted) return;
  if (signal.reason !== undefined) throw signal.reason;
  throw new Error("GPU graph initialization aborted");
}

/**
 * Compiles all WGSL shader sources in parallel, checks `getCompilationInfo()`,
 * throws a formatted error on any compilation error (or warning when `failOnWarning` is true),
 * and returns the typed module map alongside collected warnings.
 */
export async function compileShaders<
  const TSources extends Readonly<Record<string, string>>,
  TModule extends ShaderModuleLike = GPUShaderModule,
>(
  device: ShaderCompilerDeviceLike<TModule>,
  sources: TSources,
  opts: CompileShadersOptions = {},
): Promise<CompiledShadersResult<TSources, TModule>> {
  throwIfSignalAborted(opts.signal);

  const entries: { readonly key: keyof TSources & string; readonly module: TModule }[] = [];
  const mutableModules: Partial<Record<keyof TSources, TModule>> = {};

  for (const key in sources) {
    if (!Object.prototype.hasOwnProperty.call(sources, key)) continue;
    const code = sources[key];
    if (typeof code !== "string") continue;
    const mod = device.createShaderModule({ label: key, code });
    mutableModules[key] = mod;
    entries.push({ key, module: mod });
  }

  const reports = await Promise.all(entries.map((entry) => entry.module.getCompilationInfo()));
  throwIfSignalAborted(opts.signal);

  const errors: ShaderDiagnostic[] = [];
  const warnings: ShaderDiagnostic[] = [];

  for (let i = 0; i < entries.length; i++) {
    const entry = entries[i];
    const report = reports[i];
    if (!entry || !report) continue;
    for (const msg of report.messages) {
      const diag: ShaderDiagnostic = {
        shader: entry.key,
        type: msg.type,
        lineNum: msg.lineNum,
        linePos: msg.linePos,
        message: msg.message,
      };
      if (msg.type === "error") {
        errors.push(diag);
      } else if (msg.type === "warning") {
        warnings.push(diag);
      }
    }
  }

  if (errors.length > 0 || (opts.failOnWarning && warnings.length > 0)) {
    const list = errors.length > 0 ? errors : warnings;
    const formatted = list
      .map((d) => `[${d.shader}:${d.lineNum}:${d.linePos}] ${d.type}: ${d.message}`)
      .join("\n");
    throw new Error(`WGSL shader compilation failed:\n${formatted}`);
  }

  return {
    modules: mutableModules as CompiledShaderMap<TSources, TModule>,
    warnings,
  };
}

// =============================================================================
// Zero-Copy Hull Table Buffers
// =============================================================================

export interface HullCpuTableColumnLayoutLike {
  readonly offset: number;
  readonly relOffset?: number;
  readonly bytes: number;
  readonly elemSize: number;
  readonly len: number;
  readonly elemType?: string;
}

export interface HullCpuTableLayoutLike {
  readonly baseOffset: number;
  readonly totalBytes: number;
  readonly capacity?: number;
  readonly gpuOnly?: false;
  readonly layout?: "soa" | "aosoa4";
  readonly columns?: Readonly<Record<string, HullCpuTableColumnLayoutLike>>;
}

/** A `gpu hull` table: a GPU buffer size with no bytes in Wasm memory. */
export interface HullGpuTableLayoutLike {
  readonly totalBytes: number;
  readonly byteLength: number;
  readonly capacity: number;
  readonly gpuOnly: true;
}

export type HullTableLayoutLike = HullCpuTableLayoutLike | HullGpuTableLayoutLike;

export interface HullLayoutLike<TName extends string = string> {
  readonly tables: Readonly<Record<TName, HullTableLayoutLike>>;
}

export interface HullMemoryProgramLike {
  readonly memory: { readonly buffer: ArrayBuffer };
}

export interface TableBufferLike {
  destroy(): void;
}

export interface TableBufferQueueLike<TBuffer extends TableBufferLike = GPUBuffer> {
  writeBuffer(
    buffer: TBuffer,
    bufferOffset: number,
    data: ArrayBuffer,
    dataOffset?: number,
    size?: number,
  ): void;
}

export interface TableBufferDeviceLike<TBuffer extends TableBufferLike = GPUBuffer> {
  readonly queue: TableBufferQueueLike<TBuffer>;
  createBuffer(descriptor: {
    readonly label?: string;
    readonly size: number;
    readonly usage: number;
  }): TBuffer;
}

export interface TableBuffersOptions {
  /** Buffer usage bitmask (default: `GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST`). */
  readonly usage?: number;
}

export interface UploadTableOptions {
  /**
   * Number of active contiguous rows to upload instead of full table capacity.
   * Requires `columns` metadata in the table layout; uploads the table header plus
   * `[0..activeRows)` of each column (4-byte aligned for WebGPU `writeBuffer`).
   */
  readonly activeRows?: number;
  /**
   * Simulation tick/revision counter. Skips redundant `queue.writeBuffer` calls when
   * unchanged across interpolated render frames for the same backing `ArrayBuffer`.
   */
  readonly revision?: number;
}

export interface TableBuffersHandle<
  TName extends string,
  TBuffer extends TableBufferLike = GPUBuffer,
> {
  readonly buffers: { readonly [K in TName]: TBuffer };
  /**
   * Zero-copy upload of a single Hull table directly from Wasm linear memory.
   * Throws for a `gpu hull` table, which has no Wasm memory.
   */
  uploadTable(prog: HullMemoryProgramLike, name: TName, opts?: UploadTableOptions): void;
  /** Zero-copy upload of all managed Hull tables from Wasm memory. Skips `gpu hull` tables. */
  uploadAll(prog: HullMemoryProgramLike, opts?: { readonly revision?: number }): void;
  /** Clears cached revision gates so subsequent `uploadTable`/`uploadAll` calls always upload. */
  resetRevisions(): void;
  /** Idempotently destroys every allocated GPU buffer. */
  destroy(): void;
}

export const BUFFER_COPY_DST = 0x0008;
export const BUFFER_STORAGE = 0x0080;

/**
 * Creates the buffer of one table. A `gpu hull` buffer starts with `_len = capacity` and zero columns,
 * because a 1D `@compute fn` returns early when its invocation id is not below `_len`.
 */
export function createHullTableBuffer<TBuffer extends TableBufferLike>(
  device: TableBufferDeviceLike<TBuffer>,
  table: HullTableLayoutLike,
  label: string,
  usage: number,
): TBuffer {
  if (!table.gpuOnly) {
    if (table.layout === "aosoa4") {
      throw new Error(
        `createTableBuffers: table '${label}' uses CPU-only @layout(aosoa4) and cannot be uploaded as a GPU storage buffer`,
      );
    }
    return device.createBuffer({ label, size: table.totalBytes, usage });
  }
  const buffer = device.createBuffer({ label, size: table.byteLength, usage: usage | BUFFER_COPY_DST });
  try {
    device.queue.writeBuffer(buffer, 0, new Uint32Array([table.capacity]).buffer);
  } catch (error) {
    buffer.destroy();
    throw error;
  }
  return buffer;
}

/**
 * Allocates `STORAGE | COPY_DST` GPU buffers sized from `HULL_LAYOUT.tables[name].totalBytes`
 * and provides zero-copy `uploadTable(prog, name)` directly from Wasm linear memory.
 * `gpu hull` tables get a buffer of `byteLength` bytes that never reads `prog.memory`.
 */
export function createTableBuffers<
  TLayout extends HullLayoutLike<string>,
  const TName extends keyof TLayout["tables"] & string,
  TBuffer extends TableBufferLike = GPUBuffer,
>(
  device: TableBufferDeviceLike<TBuffer>,
  layout: TLayout,
  tableNames: readonly TName[],
  opts: TableBuffersOptions = {},
): TableBuffersHandle<TName, TBuffer> {
  const usage = opts.usage ?? (BUFFER_STORAGE | BUFFER_COPY_DST);
  const mutableBuffers: Partial<Record<TName, TBuffer>> = {};
  const allBuffers: TBuffer[] = [];
  interface CpuColumnSlice {
    readonly relOffset: number;
    readonly bytes: number;
    readonly elemSize: number;
    readonly len: number;
  }

  interface CpuTableUploadEntry {
    readonly name: TName;
    readonly buffer: TBuffer;
    readonly baseOffset: number;
    readonly totalBytes: number;
    readonly capacity: number | undefined;
    readonly headerBytes: number;
    readonly columns: readonly CpuColumnSlice[];
  }

  const uploads: CpuTableUploadEntry[] = [];
  const uploadByName = new Map<TName, CpuTableUploadEntry>();

  allocateAll((own) => {
    for (const name of tableNames) {
      const table = layout.tables[name];
      if (!table) {
        throw new Error(`Unknown Hull table in layout: ${name}`);
      }
      const buffer = own(createHullTableBuffer(device, table, name, usage));
      mutableBuffers[name] = buffer;
      allBuffers.push(buffer);
      if (table.gpuOnly) continue;
      const columns: CpuColumnSlice[] = [];
      let minColRel = table.totalBytes;
      if (table.columns) {
        for (const colKey of Object.keys(table.columns)) {
          const col = table.columns[colKey];
          if (!col) continue;
          const relOffset = col.relOffset ?? col.offset - table.baseOffset;
          if (relOffset < 0 || relOffset > table.totalBytes) continue;
          if (relOffset < minColRel) minColRel = relOffset;
          columns.push({
            relOffset,
            bytes: col.bytes,
            elemSize: col.elemSize,
            len: col.len,
          });
        }
      }
      const headerBytes = columns.length > 0 ? Math.min(table.totalBytes, (minColRel + 3) & ~3) : table.totalBytes;
      const entry: CpuTableUploadEntry = {
        name,
        buffer,
        baseOffset: table.baseOffset,
        totalBytes: table.totalBytes,
        capacity: table.capacity,
        headerBytes,
        columns,
      };
      uploads.push(entry);
      uploadByName.set(name, entry);
    }
  });

  interface RevisionRecord {
    readonly revision: number;
    readonly activeRows: number;
    readonly buffer: ArrayBuffer;
  }

  const lastUploaded = new Map<TName, RevisionRecord>();
  let destroyed = false;

  const writeTableEntry = (
    entry: CpuTableUploadEntry,
    memBuf: ArrayBuffer,
    opts?: UploadTableOptions,
  ): void => {
    const requestedRows =
      opts?.activeRows !== undefined
        ? Math.max(0, Math.floor(opts.activeRows))
        : Number.POSITIVE_INFINITY;

    if (opts?.revision !== undefined) {
      const prev = lastUploaded.get(entry.name);
      if (
        prev !== undefined &&
        prev.revision === opts.revision &&
        prev.buffer === memBuf &&
        requestedRows <= prev.activeRows
      ) {
        return;
      }
    }

    const canPartialUpload =
      opts?.activeRows !== undefined &&
      entry.columns.length > 0 &&
      (entry.capacity === undefined || requestedRows < entry.capacity) &&
      (entry.totalBytes & 3) === 0 &&
      (entry.headerBytes & 3) === 0 &&
      entry.columns.every((c) => (c.relOffset & 3) === 0);

    if (!canPartialUpload) {
      device.queue.writeBuffer(entry.buffer, 0, memBuf, entry.baseOffset, entry.totalBytes);
    } else if (
      entry.columns.length === 1 &&
      entry.columns[0] !== undefined &&
      entry.columns[0].relOffset === entry.headerBytes
    ) {
      const col = entry.columns[0];
      const colRows = Math.min(requestedRows, col.len);
      const rawColBytes = Math.min(col.bytes, colRows * col.elemSize);
      const alignedColBytes = (rawColBytes + 3) & ~3;
      const maxSlice =
        Math.min(entry.totalBytes, Math.max(0, memBuf.byteLength - entry.baseOffset)) & ~3;
      const totalSlice = Math.min(maxSlice, entry.headerBytes + alignedColBytes);
      if (totalSlice > 0) {
        device.queue.writeBuffer(entry.buffer, 0, memBuf, entry.baseOffset, totalSlice);
      }
    } else {
      if (entry.headerBytes > 0) {
        device.queue.writeBuffer(entry.buffer, 0, memBuf, entry.baseOffset, entry.headerBytes);
      }
      for (let i = 0; i < entry.columns.length; i++) {
        const col = entry.columns[i];
        if (!col) continue;
        const colRows = Math.min(requestedRows, col.len);
        const rawColBytes = Math.min(col.bytes, colRows * col.elemSize);
        if (rawColBytes <= 0) continue;
        const alignedColBytes = (rawColBytes + 3) & ~3;
        const maxColBytes =
          Math.min(
            entry.totalBytes - col.relOffset,
            Math.max(0, memBuf.byteLength - (entry.baseOffset + col.relOffset)),
          ) & ~3;
        const colBytes = Math.min(alignedColBytes, maxColBytes);
        if (colBytes > 0) {
          device.queue.writeBuffer(
            entry.buffer,
            col.relOffset,
            memBuf,
            entry.baseOffset + col.relOffset,
            colBytes,
          );
        }
      }
    }

    if (opts?.revision !== undefined) {
      lastUploaded.set(entry.name, {
        revision: opts.revision,
        activeRows: canPartialUpload ? requestedRows : Number.POSITIVE_INFINITY,
        buffer: memBuf,
      });
    } else {
      lastUploaded.delete(entry.name);
    }
  };

  const uploadTable = (
    prog: HullMemoryProgramLike,
    name: TName,
    opts?: UploadTableOptions,
  ): void => {
    if (destroyed) return;
    const table = layout.tables[name];
    const buf = mutableBuffers[name];
    if (!table || !buf) {
      throw new Error(`Unmanaged Hull table: ${name}`);
    }
    if (table.gpuOnly) {
      throw new Error(`Hull table ${name} is \`gpu hull\`: it has no Wasm memory to upload`);
    }
    const entry = uploadByName.get(name);
    if (!entry) {
      throw new Error(`Unmanaged Hull table: ${name}`);
    }
    writeTableEntry(entry, prog.memory.buffer, opts);
  };

  const uploadAll = (
    prog: HullMemoryProgramLike,
    opts?: { readonly revision?: number },
  ): void => {
    if (destroyed) return;
    const memBuf = prog.memory.buffer;
    for (let i = 0; i < uploads.length; i++) {
      const entry = uploads[i];
      if (!entry) continue;
      writeTableEntry(entry, memBuf, opts);
    }
  };

  const resetRevisions = (): void => {
    lastUploaded.clear();
  };

  const destroy = (): void => {
    if (destroyed) return;
    destroyed = true;
    lastUploaded.clear();
    for (const buffer of allBuffers) buffer.destroy();
  };

  return {
    buffers: mutableBuffers as { readonly [K in TName]: TBuffer },
    uploadTable,
    uploadAll,
    resetRevisions,
    destroy,
  };
}

// =============================================================================
// HDR Mipmap Pyramid
// =============================================================================

export interface MipTextureLike<TView = unknown> {
  createView(descriptor?: GPUTextureViewDescriptor): TView;
  destroy(): void;
}

export interface TextureFactoryDeviceLike<
  TTexture extends MipTextureLike = GPUTexture,
> {
  createTexture(descriptor: {
    readonly label?: string;
    readonly size: [number, number];
    readonly format: GPUTextureFormat;
    readonly usage: number;
    readonly mipLevelCount?: number;
    readonly sampleCount?: number;
  }): TTexture;
}

export interface MipPyramidOptions {
  readonly width: number;
  readonly height: number;
  readonly format: GPUTextureFormat;
  /** Number of mip levels in the pyramid (clamped to `floor(log2(max(width, height))) + 1`). */
  readonly levels: number;
  readonly label?: string;
  /** Texture usage flags (default: `RENDER_ATTACHMENT | TEXTURE_BINDING`). */
  readonly usage?: number;
}

export interface MipLevelSize {
  readonly width: number;
  readonly height: number;
}

export interface MipPyramidHandle<
  TTexture extends MipTextureLike = GPUTexture,
  TView = ReturnType<TTexture["createView"]>,
> {
  readonly texture: TTexture;
  readonly fullView: TView;
  readonly views: readonly TView[];
  readonly sizes: readonly MipLevelSize[];
  readonly width: number;
  readonly height: number;
  readonly format: GPUTextureFormat;
  readonly levels: number;
  destroy(): void;
}

function defaultRenderBindingUsage(): number {
  if (typeof GPUTextureUsage !== "undefined") {
    return GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING;
  }
  return 0x10 | 0x04;
}

function defaultRenderAttachmentUsage(): number {
  if (typeof GPUTextureUsage !== "undefined") {
    return GPUTextureUsage.RENDER_ATTACHMENT;
  }
  return 0x10;
}

/**
 * Creates a mipmapped HDR texture with preallocated per-level views, a full-chain view,
 * precomputed per-level dimensions, and an idempotent `destroy()` for clean resize swaps.
 */
export function createMipPyramid<
  TTexture extends MipTextureLike = GPUTexture,
>(
  device: TextureFactoryDeviceLike<TTexture>,
  opts: MipPyramidOptions,
): MipPyramidHandle<TTexture, ReturnType<TTexture["createView"]>> {
  const width = Math.max(1, Math.floor(opts.width));
  const height = Math.max(1, Math.floor(opts.height));
  const maxLevels = Math.floor(Math.log2(Math.max(width, height))) + 1;
  const mipLevelCount = Math.min(maxLevels, Math.max(1, Math.floor(opts.levels)));
  const usage = opts.usage ?? defaultRenderBindingUsage();

  type TView = ReturnType<TTexture["createView"]>;
  const views: TView[] = [];
  const sizes: MipLevelSize[] = [];

  const { texture, fullView } = allocateAll((own) => {
    const texture = own(
      device.createTexture({
        label: opts.label ?? "hull-mip-pyramid",
        size: [width, height],
        format: opts.format,
        mipLevelCount,
        usage,
      }),
    );
    const fullView = texture.createView() as TView;
    for (let level = 0; level < mipLevelCount; level++) {
      views.push(texture.createView({ baseMipLevel: level, mipLevelCount: 1 }) as TView);
      sizes.push({
        width: Math.max(1, width >> level),
        height: Math.max(1, height >> level),
      });
    }
    return { texture, fullView };
  });

  let destroyed = false;
  const destroy = (): void => {
    if (destroyed) return;
    destroyed = true;
    texture.destroy();
  };

  return {
    texture,
    fullView,
    views,
    sizes,
    width,
    height,
    format: opts.format,
    levels: mipLevelCount,
    destroy,
  };
}

// =============================================================================
// TBDR-Safe MSAA Target (`storeOp: "discard"` enforced by construction)
// =============================================================================

export interface MsaaTargetOptions {
  readonly width: number;
  readonly height: number;
  readonly format: GPUTextureFormat;
  /** MSAA sample count (default: 4; must be >= 2). */
  readonly samples?: number;
  readonly label?: string;
  /** Usage for the single-sample resolve target (default: `RENDER_ATTACHMENT | TEXTURE_BINDING`). */
  readonly resolveUsage?: number;
}

export interface MsaaColorAttachment<TView = GPUTextureView> {
  readonly view: TView;
  readonly resolveTarget: TView;
  readonly loadOp: GPULoadOp;
  readonly storeOp: "discard";
  readonly clearValue: GPUColor;
}

export interface MsaaTargetHandle<
  TTexture extends MipTextureLike = GPUTexture,
  TView = ReturnType<TTexture["createView"]>,
> {
  readonly msaaTexture: TTexture;
  readonly resolveTexture: TTexture;
  readonly msaaView: TView;
  readonly resolveView: TView;
  readonly width: number;
  readonly height: number;
  readonly format: GPUTextureFormat;
  readonly samples: number;
  /**
   * Builds a `GPURenderPassColorAttachment` that ALWAYS enforces `storeOp: "discard"`,
   * making Apple Silicon TBDR MSAA tile spills impossible by construction.
   */
  colorAttachment(clearValue?: GPUColor, loadOp?: GPULoadOp): MsaaColorAttachment<TView>;
  destroy(): void;
}

const DEFAULT_CLEAR_COLOR: GPUColorDict = Object.freeze({ r: 0, g: 0, b: 0, a: 0 });

/**
 * Creates a matched MSAA + single-sample resolve texture pair whose `colorAttachment()`
 * helper unconditionally enforces `storeOp: "discard"`.
 */
export function createMsaaTarget<
  TTexture extends MipTextureLike = GPUTexture,
>(
  device: TextureFactoryDeviceLike<TTexture>,
  opts: MsaaTargetOptions,
): MsaaTargetHandle<TTexture, ReturnType<TTexture["createView"]>> {
  const samples = opts.samples ?? 4;
  if (samples < 2) {
    throw new RangeError(`createMsaaTarget requires samples >= 2 (received ${samples})`);
  }

  const width = Math.max(1, Math.floor(opts.width));
  const height = Math.max(1, Math.floor(opts.height));
  const label = opts.label ?? "hull-msaa";

  type TView = ReturnType<TTexture["createView"]>;
  const { msaaTexture, resolveTexture, msaaView, resolveView } = allocateAll((own) => {
    const msaaTexture = own(
      device.createTexture({
        label: `${label}-msaa`,
        size: [width, height],
        format: opts.format,
        sampleCount: samples,
        usage: defaultRenderAttachmentUsage(),
      }),
    );
    const resolveTexture = own(
      device.createTexture({
        label: `${label}-resolve`,
        size: [width, height],
        format: opts.format,
        sampleCount: 1,
        usage: opts.resolveUsage ?? defaultRenderBindingUsage(),
      }),
    );
    return {
      msaaTexture,
      resolveTexture,
      msaaView: msaaTexture.createView() as TView,
      resolveView: resolveTexture.createView() as TView,
    };
  });

  let destroyed = false;

  const colorAttachment = (
    clearValue: GPUColor = DEFAULT_CLEAR_COLOR,
    loadOp: GPULoadOp = "clear",
  ): MsaaColorAttachment<TView> => ({
    view: msaaView,
    resolveTarget: resolveView,
    loadOp,
    storeOp: "discard",
    clearValue,
  });

  const destroy = (): void => {
    if (destroyed) return;
    destroyed = true;
    msaaTexture.destroy();
    resolveTexture.destroy();
  };

  return {
    msaaTexture,
    resolveTexture,
    msaaView,
    resolveView,
    width,
    height,
    format: opts.format,
    samples,
    colorAttachment,
    destroy,
  };
}

// =============================================================================
// Declarative Multi-Pass GPU Graph
// =============================================================================

export interface DestroyableTarget {
  destroy(): void;
}

export interface MaybeDestroyable {
  destroy?: () => void;
}

export type GpuGraphDeviceLike<
  TModule extends ShaderModuleLike = ShaderModuleLike,
  TQuerySet extends GpuQuerySetLike = GpuQuerySetLike,
  TBuffer extends GpuReadbackBufferLike = GpuReadbackBufferLike,
> = ShaderCompilerDeviceLike<TModule> &
  GpuPassTimerDeviceLike<TQuerySet, TBuffer> &
  GpuLeakGuardDeviceLike<
    never,
    { destroy(): void },
    { readonly size: number; readonly usage: number; readonly label?: string },
    TBuffer,
    never,
    unknown,
    never,
    never,
    unknown
  >;

export interface GpuGraphContextLike<
  TModule extends ShaderModuleLike = ShaderModuleLike,
  TQuerySet extends GpuQuerySetLike = GpuQuerySetLike,
  TBuffer extends GpuReadbackBufferLike = GpuReadbackBufferLike,
> {
  readonly device: GpuGraphDeviceLike<TModule, TQuerySet, TBuffer>;
  readonly guard?: GpuLeakGuardHandle | undefined;
  resize(opts?: GpuResizeOptions): GpuCanvasSize;
}

export interface GpuGraphTargetContext<
  TCtx extends GpuGraphContextLike<TModule, TQuerySet, TBuffer>,
  TSources extends Readonly<Record<string, string>>,
  TPipelines,
  TModule extends ShaderModuleLike = GPUShaderModule,
  TQuerySet extends GpuQuerySetLike = GPUQuerySet,
  TBuffer extends GpuReadbackBufferLike = GPUBuffer,
> {
  readonly dpr: number;
  readonly ctx: TCtx;
  readonly modules: CompiledShaderMap<TSources, TModule>;
  readonly pipelines: TPipelines;
}

export interface GpuGraphSpec<
  TCtx extends GpuGraphContextLike<TModule, TQuerySet, TBuffer>,
  TSources extends Readonly<Record<string, string>>,
  TTargets extends DestroyableTarget,
  TPipelines = undefined,
  TModule extends ShaderModuleLike = GPUShaderModule,
  TQuerySet extends GpuQuerySetLike = GPUQuerySet,
  TBuffer extends GpuReadbackBufferLike = GPUBuffer,
> {
  readonly shaders: TSources;
  /** Optional pass labels to wire a double-buffered `createGpuPassTimer`. */
  readonly passes?: readonly string[];
  /** Fail shader compilation if WGSL emits warnings (default: false). */
  readonly failOnWarning?: boolean;
  /** Optional async factory for pipelines, static buffers, and samplers. */
  readonly createPipelines?: (
    modules: CompiledShaderMap<TSources, TModule>,
    ctx: TCtx,
  ) => TPipelines | Promise<TPipelines>;
  /** Resize-managed render target factory; old targets are destroyed before recreating. */
  readonly createTargets: (
    width: number,
    height: number,
    info: GpuGraphTargetContext<TCtx, TSources, TPipelines, TModule, TQuerySet, TBuffer>,
  ) => TTargets;
  /** Optional leak guard behavior when `ctx.guard` is not already installed. */
  readonly leakGuard?: boolean | GpuLeakGuardOptions;
  /** Optional AbortSignal to cancel async shader/pipeline compilation and dispose cleanly. */
  readonly signal?: AbortSignal;
  /** Optional extra cleanup hook executed during `dispose()`. */
  readonly onDispose?: () => void;
}

export interface GpuGraphHandle<
  TCtx extends GpuGraphContextLike<TModule, TQuerySet, TBuffer>,
  TSources extends Readonly<Record<string, string>>,
  TTargets extends DestroyableTarget,
  TPipelines = undefined,
  TModule extends ShaderModuleLike = GPUShaderModule,
  TQuerySet extends GpuQuerySetLike = GPUQuerySet,
  TBuffer extends GpuReadbackBufferLike = GPUBuffer,
> {
  readonly ctx: TCtx;
  readonly modules: CompiledShaderMap<TSources, TModule>;
  readonly warnings: readonly ShaderDiagnostic[];
  readonly pipelines: TPipelines;
  readonly targets: TTargets;
  readonly size: GpuCanvasSize;
  readonly timer: GpuPassTimerHandle<TQuerySet, TBuffer>;
  readonly guard: GpuLeakGuardHandle | undefined;
  readonly disposed: boolean;
  resize(opts?: GpuResizeOptions & { readonly force?: boolean }): GpuCanvasSize;
  dispose(): void;
}

function hasDestroyMethod(value: unknown): value is { destroy(): void } {
  return (
    typeof value === "object" &&
    value !== null &&
    "destroy" in value &&
    typeof value.destroy === "function"
  );
}

/**
 * Composes parallel WGSL shader compilation, pipeline setup, resize-managed target
 * lifecycle (`createTargets(w, h) -> { destroy(), ... }`), pass timer, leak guard baseline,
 * and guaranteed leak-free `dispose()` without abstracting away WGSL or WebGPU passes.
 */
export async function createGpuGraph<
  TModule extends ShaderModuleLike = GPUShaderModule,
  TQuerySet extends GpuQuerySetLike = GPUQuerySet,
  TBuffer extends GpuReadbackBufferLike = GPUBuffer,
  TCtx extends GpuGraphContextLike<TModule, TQuerySet, TBuffer> = GpuGraphContextLike<
    TModule,
    TQuerySet,
    TBuffer
  >,
  const TSources extends Readonly<Record<string, string>> = Readonly<Record<string, string>>,
  TTargets extends DestroyableTarget = DestroyableTarget,
  TPipelines = undefined,
>(
  ctx: TCtx & GpuGraphContextLike<TModule, TQuerySet, TBuffer>,
  spec: GpuGraphSpec<TCtx, TSources, TTargets, TPipelines, TModule, TQuerySet, TBuffer>,
): Promise<GpuGraphHandle<TCtx, TSources, TTargets, TPipelines, TModule, TQuerySet, TBuffer>> {
  const signal = spec.signal;
  throwIfSignalAborted(signal);

  const ownedGuard =
    ctx.guard === undefined && spec.leakGuard !== false
      ? installGpuLeakGuard(
          ctx.device,
          typeof spec.leakGuard === "object" ? spec.leakGuard : undefined,
        )
      : undefined;
  const guard = ctx.guard ?? ownedGuard;
  if (ownedGuard) signal?.addEventListener("abort", ownedGuard.dispose, { once: true });

  let timer: GpuPassTimerHandle<TQuerySet, TBuffer> | undefined;
  let pipelines: TPipelines | undefined;
  let targets: TTargets | undefined;

  const cleanupPartial = (): void => {
    runCleanups([
      () => targets?.destroy(),
      () => {
        if (hasDestroyMethod(pipelines)) pipelines.destroy();
      },
      () => timer?.dispose(),
      () => ownedGuard?.dispose(),
    ]);
  };

  try {
    const compiled = await compileShaders(ctx.device, spec.shaders, {
      ...(signal !== undefined ? { signal } : {}),
      ...(spec.failOnWarning !== undefined ? { failOnWarning: spec.failOnWarning } : {}),
    });

    throwIfSignalAborted(signal);

    if (spec.createPipelines) {
      pipelines = await spec.createPipelines(compiled.modules, ctx);
      throwIfSignalAborted(signal);
    }

    // A driver may finish compiling well after a route unmounts. Keep the
    // query set and staging buffers out of the asynchronous setup interval.
    timer = createGpuPassTimer(ctx.device, spec.passes ?? []);
    let size = ctx.resize();
    const resolvedPipelines = pipelines as TPipelines;
    targets = spec.createTargets(size.width, size.height, {
      dpr: size.dpr,
      ctx,
      modules: compiled.modules,
      pipelines: resolvedPipelines,
    });

    throwIfSignalAborted(signal);
    guard?.resetFrameBaseline();

    let disposed = false;
    let currentTargets = targets;
    let targetsLive = true;
    const activeTimer = timer;

    const resize = (opts?: GpuResizeOptions & { readonly force?: boolean }): GpuCanvasSize => {
      if (disposed) return size;
      const next = ctx.resize(opts);
      if (
        opts?.force ||
        !targetsLive ||
        next.width !== size.width ||
        next.height !== size.height
      ) {
        // If createTargets throws, the old targets are already gone: the next resize
        // must retry, and nothing may destroy them again.
        if (targetsLive) {
          targetsLive = false;
          currentTargets.destroy();
        }
        currentTargets = spec.createTargets(next.width, next.height, {
          dpr: next.dpr,
          ctx,
          modules: compiled.modules,
          pipelines: resolvedPipelines,
        });
        targetsLive = true;
      }
      size = next;
      return size;
    };

    const dispose = (): void => {
      if (disposed) return;
      disposed = true;
      signal?.removeEventListener("abort", dispose);
      runCleanups([
        () => {
          if (targetsLive) currentTargets.destroy();
        },
        () => {
          if (hasDestroyMethod(resolvedPipelines)) resolvedPipelines.destroy();
        },
        () => spec.onDispose?.(),
        () => activeTimer.dispose(),
        () => ownedGuard?.dispose(),
      ]);
    };

    signal?.addEventListener("abort", dispose, { once: true });

    return {
      ctx,
      modules: compiled.modules,
      warnings: compiled.warnings,
      pipelines: resolvedPipelines,
      get targets() {
        return currentTargets;
      },
      get size() {
        return size;
      },
      timer: activeTimer,
      guard,
      get disposed() {
        return disposed;
      },
      resize,
      dispose,
    };
  } catch (error) {
    cleanupPartial();
    throw error;
  } finally {
    if (ownedGuard) signal?.removeEventListener("abort", ownedGuard.dispose);
  }
}
