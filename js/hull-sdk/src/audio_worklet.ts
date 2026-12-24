// Zero-GC AudioWorklet host for Hull Wasm 2.0/SIMD128 DSP modules.
// Mounts a compiled .hull?wasm program inside AudioWorkletProcessor with pre-allocated
// typed views over HULL_LAYOUT offsets and scratch-buffered SAB seq-lock (or MessagePort) syncing.

import type {
  HullCpuTableLayoutLike,
  HullLayoutLike,
  HullMemoryProgramLike,
} from "./graph";

export interface AudioWorkletPortLike {
  onmessage: ((ev: MessageEvent) => void) | null;
  postMessage(message: unknown, transfer?: Transferable[]): void;
  close?(): void;
}

export interface AudioWorkletNodeLike {
  readonly port: AudioWorkletPortLike;
  connect(destination: unknown, output?: number, input?: number): unknown;
  disconnect(): void;
  addEventListener?(type: "processorerror", listener: (ev: Event) => void): void;
  removeEventListener?(type: "processorerror", listener: (ev: Event) => void): void;
}

export interface AudioWorkletLoaderLike {
  addModule(moduleURL: string): Promise<void>;
}

export interface AudioWorkletContextLike {
  readonly sampleRate: number;
  readonly audioWorklet: AudioWorkletLoaderLike;
}

export interface AudioWorkletIoColumns {
  readonly inLeft?: string;
  readonly inRight?: string;
  readonly outLeft: string;
  readonly outRight?: string;
}

export interface AudioWorkletNodeCreateOptions {
  readonly numberOfInputs: number;
  readonly numberOfOutputs: number;
  readonly outputChannelCount: number[];
  readonly channelCount?: number;
  readonly channelCountMode?: ChannelCountMode;
}

export type AudioWorkletWasmSource =
  | { readonly wasmBytes: Uint8Array; readonly wasmUrl?: undefined }
  | { readonly wasmUrl: string; readonly wasmBytes?: undefined };

export interface AudioWorkletHostBaseOptions<
  TNode extends AudioWorkletNodeLike = AudioWorkletNode,
> {
  readonly context: AudioWorkletContextLike;
  readonly layout: HullLayoutLike;
  readonly processAction: string;
  readonly ioTable: string;
  readonly ioColumns?: AudioWorkletIoColumns;
  readonly paramTable?: string;
  readonly inputChannels?: number;
  readonly outputChannels?: number;
  readonly processorName?: string;
  readonly preferSharedArrayBuffer?: boolean;
  readonly signal?: AbortSignal;
  readonly onError?: (error: Error) => void;
  readonly createNode?: (
    context: AudioWorkletContextLike,
    name: string,
    options: AudioWorkletNodeCreateOptions,
  ) => TNode;
}

export type AudioWorkletHostOptions<TNode extends AudioWorkletNodeLike = AudioWorkletNode> =
  AudioWorkletHostBaseOptions<TNode> & AudioWorkletWasmSource;

export interface ResolvedAudioWorkletLayout {
  readonly ioFrames: number;
  readonly minPages: number;
  readonly inLeftOffset: number;
  readonly inRightOffset: number;
  readonly outLeftOffset: number;
  readonly outRightOffset: number;
  readonly paramOffset: number;
  readonly paramBytes: number;
}

export interface AudioWorkletHostHandle<TNode extends AudioWorkletNodeLike = AudioWorkletNode> {
  readonly node: TNode;
  readonly processorName: string;
  readonly transport: "sab" | "port";
  readonly sampleRate: number;
  readonly layout: ResolvedAudioWorkletLayout;
  writeTableBytes(tableName: string, bytes: Uint8Array): void;
  syncTable(program: HullMemoryProgramLike, tableName: string): void;
  readTableBytes(tableName: string): Promise<Uint8Array>;
  dispose(): void;
}

const QUANTUM_FRAMES = 128;
const SAB_HEADER_BYTES = 16;
const DEFAULT_PROCESSOR_NAME = "hull-audio-worklet-processor";

// Cache `addModule` per AudioContext + processorName because Web Audio has no unregister API.
const registeredProcessors = new WeakMap<AudioWorkletContextLike, Map<string, Promise<void>>>();

function abortErrorFor(signal: AbortSignal | undefined): unknown {
  if (signal?.reason !== undefined) return signal.reason;
  return new Error("AudioWorklet host creation aborted");
}

function throwIfAborted(signal: AbortSignal | undefined): void {
  if (!signal?.aborted) return;
  throw abortErrorFor(signal);
}

function getCpuTable(layout: HullLayoutLike, name: string): HullCpuTableLayoutLike {
  const table = layout.tables[name];
  if (!table || table.gpuOnly === true) {
    throw new Error(`Hull AudioWorklet table "${name}" not found in CPU HULL_LAYOUT`);
  }
  return table;
}

function getAudioColumnOffset(
  table: HullCpuTableLayoutLike,
  tableName: string,
  colName: string,
): number {
  const col = table.columns?.[colName];
  if (!col) {
    throw new Error(`Hull AudioWorklet column "${tableName}.${colName}" not found in HULL_LAYOUT`);
  }
  if (col.elemType !== undefined && col.elemType !== "f32") {
    throw new Error(
      `Hull AudioWorklet column "${tableName}.${colName}" must have elemType "f32" (got "${col.elemType}")`,
    );
  }
  if (col.elemSize !== 4) {
    throw new Error(
      `Hull AudioWorklet column "${tableName}.${colName}" must have 4-byte f32 elements (got elemSize=${col.elemSize})`,
    );
  }
  if (col.bytes < QUANTUM_FRAMES * 4) {
    throw new Error(
      `Hull AudioWorklet column "${tableName}.${colName}" must hold at least ${QUANTUM_FRAMES} f32 samples`,
    );
  }
  return col.offset;
}

/** @internal */
export function resolveAudioWorkletLayout(
  layout: HullLayoutLike,
  ioTableName: string,
  ioColumns?: AudioWorkletIoColumns,
  paramTableName?: string,
): ResolvedAudioWorkletLayout {
  const ioTable = getCpuTable(layout, ioTableName);
  const explicit = ioColumns !== undefined;
  const cols = ioColumns ?? {
    inLeft: "in_l",
    inRight: "in_r",
    outLeft: "out_l",
    outRight: "out_r",
  };

  const resolveOptional = (name: string | undefined): number => {
    if (!name) return -1;
    if (explicit || ioTable.columns?.[name]) {
      return getAudioColumnOffset(ioTable, ioTableName, name);
    }
    return -1;
  };

  const outLeftOffset = getAudioColumnOffset(ioTable, ioTableName, cols.outLeft);
  const outRightOffset = resolveOptional(cols.outRight);
  const inLeftOffset = resolveOptional(cols.inLeft);
  const inRightOffset = resolveOptional(cols.inRight);

  let paramOffset = 0;
  let paramBytes = 0;
  if (paramTableName) {
    const paramTable = getCpuTable(layout, paramTableName);
    paramOffset = paramTable.baseOffset;
    paramBytes = paramTable.totalBytes;
  }

  let maxEnd = 65536;
  for (const tbl of Object.values(layout.tables)) {
    if (tbl.gpuOnly === true) continue;
    const end = tbl.baseOffset + tbl.totalBytes;
    if (end > maxEnd) maxEnd = end;
  }
  const layoutMinPages =
    "minPages" in layout && typeof layout.minPages === "number" && layout.minPages >= 1
      ? Math.ceil(layout.minPages)
      : 1;
  const minPages = Math.max(layoutMinPages, Math.ceil(maxEnd / 65536));

  return {
    ioFrames: QUANTUM_FRAMES,
    minPages,
    inLeftOffset,
    inRightOffset,
    outLeftOffset,
    outRightOffset,
    paramOffset,
    paramBytes,
  };
}

/** @internal */
export function buildAudioWorkletProcessorSource(processorName: string): string {
  const safeName = JSON.stringify(processorName);
  return `
class HullAudioProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this._ready = false;
    this._disposed = false;
    this._step = null;
    this._memU8 = null;
    this._inL = null;
    this._inR = null;
    this._outL = null;
    this._outR = null;
    this._sabHdr = null;
    this._sabData = null;
    this._sabScratch = null;
    this._lastSeq = 0;
    this._paramOffset = 0;
    this._paramBytes = 0;
    this.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!msg || typeof msg !== "object") return;
      if (msg.type === "dispose") {
        this._disposed = true;
        this._ready = false;
        return;
      }
      if (msg.type === "init") {
        this._init(msg);
        return;
      }
      if (msg.type === "write" && this._memU8 && msg.bytes) {
        const src = new Uint8Array(msg.bytes);
        const off = msg.offset >>> 0;
        if (off + src.byteLength > this._memU8.byteLength) {
          this.port.postMessage({ type: "error", message: "Write out of Wasm memory bounds" });
          return;
        }
        this._memU8.set(src, off);
        return;
      }
      if (msg.type === "read" && this._memU8) {
        this._syncParams();
        const off = msg.offset >>> 0;
        const len = msg.length >>> 0;
        if (off + len > this._memU8.byteLength) {
          this.port.postMessage({ type: "read-error", id: msg.id, message: "Read out of Wasm memory bounds" });
          return;
        }
        const copy = this._memU8.slice(off, off + len);
        this.port.postMessage({ type: "read-reply", id: msg.id, bytes: copy.buffer }, [copy.buffer]);
      }
    };
  }

  _syncParams() {
    if (!this._sabHdr || !this._sabData || !this._sabScratch || this._paramBytes <= 0) return;
    const seq1 = Atomics.load(this._sabHdr, 0);
    if ((seq1 & 1) !== 0 || seq1 === this._lastSeq) return;
    this._sabScratch.set(this._sabData);
    const seq2 = Atomics.load(this._sabHdr, 0);
    if (seq2 === seq1) {
      this._memU8.set(this._sabScratch, this._paramOffset);
      this._lastSeq = seq1;
    }
  }

  async _init(msg) {
    try {
      const mod = await WebAssembly.compile(msg.wasmBytes);
      const imports = WebAssembly.Module.imports(mod);
      const needsEnvMemory = imports.some((im) => im.module === "env" && im.name === "memory");
      const pages = Math.max(1, (msg.layout && msg.layout.minPages) | 0);
      let mem = needsEnvMemory ? new WebAssembly.Memory({ initial: pages }) : null;
      const instance = await WebAssembly.instantiate(
        mod,
        needsEnvMemory ? { env: { memory: mem } } : {},
      );
      const exp = instance.exports;
      if (!mem && exp.memory instanceof WebAssembly.Memory) {
        mem = exp.memory;
      }
      const step = exp[msg.processAction];
      if (!(mem instanceof WebAssembly.Memory) || typeof step !== "function") {
        throw new Error("Hull Wasm module missing memory or process action: " + msg.processAction);
      }
      const buf = mem.buffer;
      const l = msg.layout;
      const paramOffset = l.paramOffset >>> 0;
      const paramBytes = l.paramBytes >>> 0;
      if (paramBytes > 0 && paramOffset + paramBytes > buf.byteLength) {
        throw new RangeError(
          "Hull AudioWorklet param table (" + paramOffset + "+" + paramBytes + ") exceeds Wasm memory (" + buf.byteLength + ")",
        );
      }
      this._memU8 = new Uint8Array(buf);
      this._step = step;
      this._inL = l.inLeftOffset >= 0 ? new Float32Array(buf, l.inLeftOffset, l.ioFrames) : null;
      this._inR = l.inRightOffset >= 0 ? new Float32Array(buf, l.inRightOffset, l.ioFrames) : null;
      this._outL = new Float32Array(buf, l.outLeftOffset, l.ioFrames);
      this._outR = l.outRightOffset >= 0 ? new Float32Array(buf, l.outRightOffset, l.ioFrames) : null;
      this._paramOffset = paramOffset;
      this._paramBytes = paramBytes;
      if (msg.sab && paramBytes > 0) {
        this._sabHdr = new Int32Array(msg.sab, 0, 4);
        this._sabData = new Uint8Array(msg.sab, ${SAB_HEADER_BYTES}, paramBytes);
        this._sabScratch = new Uint8Array(paramBytes);
      }
      this._ready = true;
      this.port.postMessage({ type: "ready" });
    } catch (err) {
      this.port.postMessage({ type: "error", message: String(err) });
    }
  }

  process(inputs, outputs) {
    if (this._disposed) return false;
    if (!this._ready || !this._step) return true;
    this._syncParams();
    const inp = inputs[0];
    if (this._inL) {
      if (inp && inp[0] && inp[0].length === 128) {
        this._inL.set(inp[0]);
      } else {
        this._inL.fill(0);
      }
    }
    if (this._inR) {
      if (inp && inp[1] && inp[1].length === 128) {
        this._inR.set(inp[1]);
      } else if (inp && inp[0] && inp[0].length === 128) {
        this._inR.set(inp[0]);
      } else {
        this._inR.fill(0);
      }
    }
    this._step(sampleRate);
    const out = outputs[0];
    if (out && out[0] && out[0].length === 128) {
      out[0].set(this._outL);
    }
    if (out && out[1] && out[1].length === 128) {
      out[1].set(this._outR || this._outL);
    }
    return true;
  }
}
registerProcessor(${safeName}, HullAudioProcessor);
`;
}

function ensureProcessorRegistered(
  context: AudioWorkletContextLike,
  processorName: string,
): Promise<void> {
  let byName = registeredProcessors.get(context);
  if (!byName) {
    byName = new Map<string, Promise<void>>();
    registeredProcessors.set(context, byName);
  }
  const existing = byName.get(processorName);
  if (existing) return existing;

  const source = buildAudioWorkletProcessorSource(processorName);
  const blob = new Blob([source], { type: "application/javascript" });
  const moduleUrl = URL.createObjectURL(blob);

  const pending = context.audioWorklet
    .addModule(moduleUrl)
    .catch((err) => {
      byName?.delete(processorName);
      throw err;
    })
    .finally(() => {
      URL.revokeObjectURL(moduleUrl);
    });

  byName.set(processorName, pending);
  return pending;
}

async function resolveWasmBytes(
  options: AudioWorkletWasmSource,
  signal: AbortSignal | undefined,
): Promise<Uint8Array> {
  if (options.wasmUrl !== undefined) {
    const resp = await fetch(options.wasmUrl, signal ? { signal } : undefined);
    throwIfAborted(signal);
    if (!resp.ok) {
      throw new Error(`Failed to fetch Hull AudioWorklet Wasm from "${options.wasmUrl}" (${resp.status})`);
    }
    const bytes = new Uint8Array(await resp.arrayBuffer());
    throwIfAborted(signal);
    if (bytes.byteLength === 0) {
      throw new Error(`Fetched Hull AudioWorklet Wasm from "${options.wasmUrl}" is empty`);
    }
    return bytes;
  }
  const bytes = options.wasmBytes;
  if (bytes.byteLength === 0) {
    throw new Error(
      "Hull AudioWorklet wasmBytes is empty (under @hull-lang/vite, WASM_BYTES is stripped — pass `wasmUrl` instead)",
    );
  }
  return bytes;
}

function canUseSharedArrayBuffer(prefer: boolean, paramBytes: number): boolean {
  if (!prefer || paramBytes <= 0) return false;
  if (typeof SharedArrayBuffer === "undefined") return false;
  if (typeof crossOriginIsolated !== "undefined" && !crossOriginIsolated) return false;
  return true;
}

function isObjectRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null;
}

function defaultCreateWorkletNode(
  context: AudioWorkletContextLike,
  name: string,
  options: AudioWorkletNodeCreateOptions,
): AudioWorkletNode {
  if (typeof AudioWorkletNode === "undefined" || typeof BaseAudioContext === "undefined") {
    throw new Error("AudioWorkletNode is unavailable in this environment");
  }
  if (!(context instanceof BaseAudioContext)) {
    throw new Error("Expected a BaseAudioContext instance when createNode is omitted");
  }
  return new AudioWorkletNode(context, name, options);
}

/**
 * Mounts a compiled Hull Wasm DSP program inside a browser AudioWorkletProcessor
 * with zero per-quantum allocations, scratch-buffered SAB seq-lock syncing, and
 * HULL_LAYOUT-verified table offsets.
 */
export async function createAudioWorkletHost(
  options: AudioWorkletHostOptions<AudioWorkletNode> & { readonly createNode?: undefined },
): Promise<AudioWorkletHostHandle<AudioWorkletNode>>;
export async function createAudioWorkletHost<TNode extends AudioWorkletNodeLike>(
  options: AudioWorkletHostOptions<TNode> & {
    readonly createNode: NonNullable<AudioWorkletHostOptions<TNode>["createNode"]>;
  },
): Promise<AudioWorkletHostHandle<TNode>>;
export async function createAudioWorkletHost(
  options: AudioWorkletHostOptions<AudioWorkletNodeLike>,
): Promise<AudioWorkletHostHandle<AudioWorkletNodeLike>> {
  const {
    context,
    layout,
    processAction,
    ioTable,
    ioColumns,
    paramTable,
    outputChannels = 2,
    preferSharedArrayBuffer = true,
    signal,
    onError,
  } = options;

  throwIfAborted(signal);

  const resolved = resolveAudioWorkletLayout(layout, ioTable, ioColumns, paramTable);
  const inputChannels = options.inputChannels ?? (resolved.inRightOffset >= 0 ? 2 : 1);
  const processorName = options.processorName ?? DEFAULT_PROCESSOR_NAME;

  const [wasmBytes] = await Promise.all([
    resolveWasmBytes(options, signal),
    ensureProcessorRegistered(context, processorName),
  ]);
  throwIfAborted(signal);

  let disposed = false;
  let node: AudioWorkletNodeLike | null = null;
  let nextReadId = 1;
  const pendingReads = new Map<
    number,
    { resolve: (bytes: Uint8Array) => void; reject: (err: Error) => void }
  >();

  let resolveReady: (() => void) | null = null;
  let rejectReady: ((err: unknown) => void) | null = null;
  const readyPromise = new Promise<void>((resolve, reject) => {
    resolveReady = resolve;
    rejectReady = reject;
  });
  // Prevent unhandledrejection if setup throws before `await readyPromise` is reached.
  readyPromise.catch(() => {});

  const failPendingReads = (err: Error): void => {
    for (const [, pending] of pendingReads) {
      pending.reject(err);
    }
    pendingReads.clear();
  };

  const handleProcessorError = (ev: Event): void => {
    const msg =
      "message" in ev && typeof ev.message === "string" && ev.message.length > 0
        ? ev.message
        : "AudioWorklet processor error";
    const err = new Error(msg);
    rejectReady?.(err);
    resolveReady = null;
    rejectReady = null;
    failPendingReads(err);
    onError?.(err);
  };

  const dispose = (reason?: unknown): void => {
    if (disposed) return;
    disposed = true;
    rejectReady?.(reason ?? new Error("AudioWorklet host disposed before ready"));
    resolveReady = null;
    rejectReady = null;
    failPendingReads(new Error("AudioWorklet host disposed before read completed"));
    if (node) {
      node.removeEventListener?.("processorerror", handleProcessorError);
      try {
        node.port.postMessage({ type: "dispose" });
      } catch {
        // Port may already be closed
      }
      node.port.onmessage = null;
      node.port.close?.();
      node.disconnect();
      node = null;
    }
  };

  const onAbort = (): void => {
    dispose(abortErrorFor(signal));
  };
  signal?.addEventListener("abort", onAbort, { once: true });

  const useSab = canUseSharedArrayBuffer(preferSharedArrayBuffer, resolved.paramBytes);
  let sab: SharedArrayBuffer | null = null;
  let sabHdr: Int32Array | null = null;
  let sabData: Uint8Array | null = null;

  try {
    const createNode = options.createNode ?? defaultCreateWorkletNode;
    const nodeOpts: AudioWorkletNodeCreateOptions =
      inputChannels > 0
        ? {
            numberOfInputs: 1,
            numberOfOutputs: outputChannels > 0 ? 1 : 0,
            outputChannelCount: outputChannels > 0 ? [outputChannels] : [],
            channelCount: inputChannels,
            channelCountMode: "explicit",
          }
        : {
            numberOfInputs: 0,
            numberOfOutputs: outputChannels > 0 ? 1 : 0,
            outputChannelCount: outputChannels > 0 ? [outputChannels] : [],
          };
    node = createNode(context, processorName, nodeOpts);
    node.addEventListener?.("processorerror", handleProcessorError);

    if (useSab) {
      sab = new SharedArrayBuffer(SAB_HEADER_BYTES + resolved.paramBytes);
      sabHdr = new Int32Array(sab, 0, 4);
      sabData = new Uint8Array(sab, SAB_HEADER_BYTES, resolved.paramBytes);
    }

    node.port.onmessage = (ev) => {
      const msg = ev.data;
      if (!isObjectRecord(msg)) return;
      if (msg.type === "ready") {
        resolveReady?.();
        resolveReady = null;
        rejectReady = null;
        return;
      }
      if (msg.type === "error") {
        const err = new Error(typeof msg.message === "string" ? msg.message : "AudioWorklet error");
        rejectReady?.(err);
        resolveReady = null;
        rejectReady = null;
        onError?.(err);
        return;
      }
      if (
        msg.type === "read-reply" &&
        typeof msg.id === "number" &&
        msg.bytes instanceof ArrayBuffer
      ) {
        const pending = pendingReads.get(msg.id);
        if (pending) {
          pendingReads.delete(msg.id);
          pending.resolve(new Uint8Array(msg.bytes));
        }
        return;
      }
      if (msg.type === "read-error" && typeof msg.id === "number") {
        const pending = pendingReads.get(msg.id);
        if (pending) {
          pendingReads.delete(msg.id);
          pending.reject(
            new Error(typeof msg.message === "string" ? msg.message : "AudioWorklet read failed"),
          );
        }
      }
    };

    const wasmCopy = wasmBytes.slice();
    node.port.postMessage(
      {
        type: "init",
        wasmBytes: wasmCopy.buffer,
        processAction,
        layout: resolved,
        sab,
      },
      [wasmCopy.buffer],
    );

    await readyPromise;
  } catch (err) {
    signal?.removeEventListener("abort", onAbort);
    dispose(err);
    throw err;
  }

  const activeNode = node;
  if (!activeNode) {
    signal?.removeEventListener("abort", onAbort);
    throw abortErrorFor(signal);
  }

  const writeTableBytes = (tableName: string, bytes: Uint8Array) => {
    if (disposed || !node) return;
    const table = getCpuTable(layout, tableName);
    if (bytes.byteLength !== table.totalBytes) {
      throw new Error(
        `Table "${tableName}" byte length mismatch: expected ${table.totalBytes}, got ${bytes.byteLength}`,
      );
    }
    if (paramTable && tableName === paramTable && sabHdr && sabData) {
      Atomics.add(sabHdr, 0, 1);
      sabData.set(bytes);
      Atomics.add(sabHdr, 0, 1);
      return;
    }
    const copy = bytes.slice();
    node.port.postMessage({ type: "write", offset: table.baseOffset, bytes: copy.buffer }, [
      copy.buffer,
    ]);
  };

  const syncTable = (program: HullMemoryProgramLike, tableName: string) => {
    if (disposed || !node) return;
    const table = getCpuTable(layout, tableName);
    const slice = new Uint8Array(program.memory.buffer, table.baseOffset, table.totalBytes);
    writeTableBytes(tableName, slice);
  };

  const readTableBytes = (tableName: string): Promise<Uint8Array> => {
    if (disposed || !node) {
      return Promise.reject(new Error("AudioWorklet host is disposed"));
    }
    const table = getCpuTable(layout, tableName);
    const id = nextReadId++;
    return new Promise<Uint8Array>((resolve, reject) => {
      pendingReads.set(id, { resolve, reject });
      try {
        node?.port.postMessage({
          type: "read",
          id,
          offset: table.baseOffset,
          length: table.totalBytes,
        });
      } catch (err) {
        pendingReads.delete(id);
        reject(err instanceof Error ? err : new Error(String(err)));
      }
    });
  };

  return {
    node: activeNode,
    processorName,
    transport: useSab ? "sab" : "port",
    sampleRate: context.sampleRate,
    layout: resolved,
    writeTableBytes,
    syncTable,
    readTableBytes,
    dispose: () => {
      signal?.removeEventListener("abort", onAbort);
      dispose();
    },
  };
}
