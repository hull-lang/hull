import { describe, expect, test } from "bun:test";
import {
  buildAudioWorkletProcessorSource,
  resolveAudioWorkletLayout,
} from "../src/audio_worklet";
import {
  createAudioWorkletHost,
  type AudioWorkletContextLike,
  type AudioWorkletNodeCreateOptions,
  type AudioWorkletNodeLike,
  type AudioWorkletPortLike,
  type HullLayoutLike,
} from "../src/index";

const MOCK_LAYOUT: HullLayoutLike = {
  tables: {
    DspControl: {
      baseOffset: 0,
      totalBytes: 64,
      columns: {
        gain: { offset: 0, bytes: 4, elemSize: 4, len: 1, elemType: "f32" },
        tag: { offset: 4, bytes: 4, elemSize: 4, len: 1, elemType: "f32" },
      },
    },
    AudioBlock: {
      baseOffset: 64,
      totalBytes: 2080,
      columns: {
        in_l: { offset: 80, bytes: 512, elemSize: 4, len: 128, elemType: "f32" },
        in_r: { offset: 592, bytes: 512, elemSize: 4, len: 128, elemType: "f32" },
        out_l: { offset: 1104, bytes: 512, elemSize: 4, len: 128, elemType: "f32" },
        out_r: { offset: 1616, bytes: 512, elemSize: 4, len: 128, elemType: "f32" },
        flags: { offset: 2128, bytes: 512, elemSize: 4, len: 128, elemType: "u32" },
      },
    },
    CaptureRing: {
      baseOffset: 2144,
      totalBytes: 1024,
    },
    GpuOnly: {
      gpuOnly: true,
      totalBytes: 4096,
      byteLength: 4096,
      capacity: 1024,
    },
  },
};

function encodeUleb(n: number): number[] {
  const out: number[] = [];
  let v = n >>> 0;
  do {
    let byte = v & 0x7f;
    v >>>= 7;
    if (v !== 0) byte |= 0x80;
    out.push(byte);
  } while (v !== 0);
  return out;
}

function encodeSleb(n: number): number[] {
  const out: number[] = [];
  let v = n | 0;
  let more = true;
  while (more) {
    let byte = v & 0x7f;
    v >>= 7;
    const signBit = (byte & 0x40) !== 0;
    if ((v === 0 && !signBit) || (v === -1 && signBit)) {
      more = false;
    } else {
      byte |= 0x80;
    }
    out.push(byte);
  }
  return out;
}

function section(id: number, body: number[]): number[] {
  return [id, ...encodeUleb(body.length), ...body];
}

function encodeStr(s: string): number[] {
  const bytes = Array.from(new TextEncoder().encode(s));
  return [...encodeUleb(bytes.length), ...bytes];
}

/**
 * Builds a valid Wasm module that imports `env.memory` (or exports a 1-page memory when
 * `exportMemory` is true) and exports `process_quantum(sr: f32)` which computes:
 *   out_l[0] = in_l[0] * param[0]
 *   out_r[0] = param[1]
 */
function buildRealDspWasm(opts: { exportMemory?: boolean; initialPages?: number } = {}): Uint8Array {
  const pages = opts.initialPages ?? 1;
  const typeSec = section(1, [1, 0x60, 1, 0x7d, 0]);
  const importSec = opts.exportMemory
    ? []
    : section(2, [1, ...encodeStr("env"), ...encodeStr("memory"), 0x02, 0x00, ...encodeUleb(pages)]);
  const funcSec = section(3, [1, 0]);
  const memSec = opts.exportMemory ? section(5, [1, 0x00, ...encodeUleb(pages)]) : [];
  const exportEntries = opts.exportMemory
    ? [
        2,
        ...encodeStr("memory"),
        0x02,
        0,
        ...encodeStr("process_quantum"),
        0x00,
        0,
      ]
    : [1, ...encodeStr("process_quantum"), 0x00, 0];
  const exportSec = section(7, exportEntries);

  const body = [
    0, // 0 locals
    // out_l[0] (1104) = in_l[0] (80) * gain (0)
    0x41, ...encodeSleb(1104),
    0x41, ...encodeSleb(80),
    0x2a, 0x02, 0x00,
    0x41, ...encodeSleb(0),
    0x2a, 0x02, 0x00,
    0x94, // f32.mul
    0x38, 0x02, 0x00,
    // out_r[0] (1616) = tag (4)
    0x41, ...encodeSleb(1616),
    0x41, ...encodeSleb(4),
    0x2a, 0x02, 0x00,
    0x38, 0x02, 0x00,
    0x0b,
  ];
  const codeSec = section(10, [1, ...encodeUleb(body.length), ...body]);
  return new Uint8Array([
    0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00,
    ...typeSec,
    ...importSec,
    ...funcSec,
    ...memSec,
    ...exportSec,
    ...codeSec,
  ]);
}

interface CompiledProcessorInstance {
  port: {
    onmessage: ((ev: { data: unknown }) => void) | null;
    postMessage(data: unknown, transfer?: Transferable[]): void;
  };
  process(inputs: Float32Array[][], outputs: Float32Array[][]): boolean;
}

/**
 * Wires the real generated `HullAudioProcessor` source to an in-process bidirectional
 * MessagePort pair so tests exercise real Wasm execution, SAB seq-locks, and error paths.
 */
function createLiveProcessorHarness(sampleRate = 48000): {
  context: AudioWorkletContextLike;
  createNode: (
    ctx: AudioWorkletContextLike,
    name: string,
    opts: AudioWorkletNodeCreateOptions,
  ) => AudioWorkletNodeLike & {
    triggerProcessorError(message: string): void;
  };
  getProcessor(): CompiledProcessorInstance;
  getAddModuleCount(): number;
  getLastNodeOpts(): AudioWorkletNodeCreateOptions | null;
  getDisconnectCount(): number;
  getCloseCount(): number;
} {
  let addModuleCount = 0;
  let disconnectCount = 0;
  let closeCount = 0;
  let lastNodeOpts: AudioWorkletNodeCreateOptions | null = null;
  const registry = new Map<string, new () => CompiledProcessorInstance>();
  let activeProcessor: CompiledProcessorInstance | null = null;

  const context: AudioWorkletContextLike = {
    sampleRate,
    audioWorklet: {
      async addModule(moduleUrl: string) {
        addModuleCount++;
        const res = await fetch(moduleUrl);
        const src = await res.text();
        class FakeAudioWorkletProcessor {
          port = {
            onmessage: null as ((ev: { data: unknown }) => void) | null,
            postMessage: (_data: unknown, _transfer?: Transferable[]) => {},
          };
        }
        const factory = new Function(
          "AudioWorkletProcessor",
          "registerProcessor",
          "sampleRate",
          src,
        );
        factory(
          FakeAudioWorkletProcessor,
          (name: string, ctor: new () => CompiledProcessorInstance) => {
            registry.set(name, ctor);
          },
          sampleRate,
        );
      },
    },
  };

  const createNode = (
    _ctx: AudioWorkletContextLike,
    name: string,
    opts: AudioWorkletNodeCreateOptions,
  ) => {
    lastNodeOpts = opts;
    const Ctor = registry.get(name);
    if (!Ctor) throw new Error(`Processor "${name}" not registered`);
    const proc = new Ctor();
    activeProcessor = proc;

    const listeners = new Set<(ev: Event) => void>();
    const mainPort: AudioWorkletPortLike = {
      onmessage: null,
      postMessage(data: unknown) {
        queueMicrotask(() => {
          proc.port.onmessage?.({ data });
        });
      },
      close() {
        closeCount++;
      },
    };
    proc.port.postMessage = (data: unknown) => {
      queueMicrotask(() => {
        mainPort.onmessage?.(new MessageEvent("message", { data }));
      });
    };

    const node: AudioWorkletNodeLike & { triggerProcessorError(message: string): void } = {
      port: mainPort,
      connect: () => node,
      disconnect() {
        disconnectCount++;
      },
      addEventListener(_type, listener) {
        listeners.add(listener);
      },
      removeEventListener(_type, listener) {
        listeners.delete(listener);
      },
      triggerProcessorError(message: string) {
        const ev = new ErrorEvent("processorerror", { message });
        for (const listener of listeners) listener(ev);
      },
    };
    return node;
  };

  return {
    context,
    createNode,
    getProcessor: () => {
      if (!activeProcessor) throw new Error("No active processor");
      return activeProcessor;
    },
    getAddModuleCount: () => addModuleCount,
    getLastNodeOpts: () => lastNodeOpts,
    getDisconnectCount: () => disconnectCount,
    getCloseCount: () => closeCount,
  };
}

describe("createAudioWorkletHost", () => {
  test("validates layout offsets, rejects misspelled explicit ioColumns, non-f32 columns, and gpuOnly tables", () => {
    const resolved = resolveAudioWorkletLayout(MOCK_LAYOUT, "AudioBlock", undefined, "DspControl");
    expect(resolved.ioFrames).toBe(128);
    expect(resolved.inLeftOffset).toBe(80);
    expect(resolved.outLeftOffset).toBe(1104);
    expect(resolved.outRightOffset).toBe(1616);
    expect(resolved.paramOffset).toBe(0);
    expect(resolved.paramBytes).toBe(64);

    expect(() => resolveAudioWorkletLayout(MOCK_LAYOUT, "GpuOnly")).toThrow("not found");
    expect(() =>
      resolveAudioWorkletLayout(MOCK_LAYOUT, "DspControl", { outLeft: "gain" }),
    ).toThrow("at least 128 f32 samples");
    expect(() =>
      resolveAudioWorkletLayout(MOCK_LAYOUT, "AudioBlock", {
        outLeft: "out_l",
        outRight: "out_rr",
      }),
    ).toThrow('column "AudioBlock.out_rr" not found');
    expect(() =>
      resolveAudioWorkletLayout(MOCK_LAYOUT, "AudioBlock", {
        outLeft: "flags",
      }),
    ).toThrow('must have elemType "f32"');
  });

  test("runs real env.memory Wasm DSP, protects SAB seq-lock against torn writes, and supports SAB read-after-write", async () => {
    const harness = createLiveProcessorHarness(48000);
    const wasmBytes = buildRealDspWasm();

    const host = await createAudioWorkletHost({
      context: harness.context,
      wasmBytes,
      layout: MOCK_LAYOUT,
      processAction: "process_quantum",
      ioTable: "AudioBlock",
      paramTable: "DspControl",
      outputChannels: 2,
      preferSharedArrayBuffer: true,
      createNode: harness.createNode,
    });

    expect(host.transport).toBe("sab");
    // Default inputChannels infers 2 when in_r is present on the IO table.
    expect(harness.getLastNodeOpts()).toEqual({
      numberOfInputs: 1,
      numberOfOutputs: 1,
      outputChannelCount: [2],
      channelCount: 2,
      channelCountMode: "explicit",
    });

    // Write params (gain = 2.5, tag = 7.0) over SAB and immediately verify read-after-write before process()!
    const params = new Float32Array(16);
    params[0] = 2.5;
    params[1] = 7.0;
    host.writeTableBytes("DspControl", new Uint8Array(params.buffer));

    const snapBeforeProcess = await host.readTableBytes("DspControl");
    const snapF32 = new Float32Array(
      snapBeforeProcess.buffer,
      snapBeforeProcess.byteOffset,
      2,
    );
    expect(snapF32[0]).toBe(2.5);
    expect(snapF32[1]).toBe(7.0);

    // Run a real audio quantum: in_l[0] = 0.4 -> out_l[0] = 0.4 * 2.5 = 1.0, out_r[0] = 7.0
    const proc = harness.getProcessor();
    const inL = new Float32Array(128);
    inL[0] = 0.4;
    const outL = new Float32Array(128);
    const outR = new Float32Array(128);
    expect(proc.process([[inL]], [[outL, outR]])).toBe(true);
    expect(outL[0]).toBeCloseTo(1.0, 5);
    expect(outR[0]).toBeCloseTo(7.0, 5);

    // Simulate a true torn seq-lock interleave: seq1 is even, then writer mutates SAB
    // mid-copy and bumps seq before seq2 is read. Scratch buffer must prevent partial commit!
    const procSabHdr = Reflect.get(proc, "_sabHdr");
    const procSabData = Reflect.get(proc, "_sabData");
    const procSabScratch = Reflect.get(proc, "_sabScratch");
    expect(procSabHdr instanceof Int32Array).toBe(true);
    expect(procSabData instanceof Uint8Array).toBe(true);
    expect(procSabScratch instanceof Uint8Array).toBe(true);
    if (
      procSabHdr instanceof Int32Array &&
      procSabData instanceof Uint8Array &&
      procSabScratch instanceof Uint8Array
    ) {
      // Pre-load torn bytes (gain=9.0, tag=7.0) with an even seq that passes seq1,
      // then bump seq right during the copy so seq2 !== seq1.
      const tornPair = new Float32Array([9.0, 7.0]);
      procSabData.set(new Uint8Array(tornPair.buffer), 0);
      Atomics.add(procSabHdr, 0, 2); // even seq != _lastSeq

      const origSet = procSabScratch.set.bind(procSabScratch);
      let injected = false;
      procSabScratch.set = (array: ArrayLike<number>, offset?: number) => {
        origSet(array, offset);
        if (!injected) {
          injected = true;
          Atomics.add(procSabHdr, 0, 1); // writer started mid-read -> seq2 !== seq1
        }
      };
      try {
        outL.fill(0);
        outR.fill(0);
        proc.process([[inL]], [[outL, outR]]);
      } finally {
        procSabScratch.set = origSet;
      }
      expect(injected).toBe(true);
      // DSP must still see the clean previous pair (2.5, 7.0) — never the torn (9.0, 7.0)!
      expect(outL[0]).toBeCloseTo(1.0, 5);
      expect(outR[0]).toBeCloseTo(7.0, 5);

      // Finish write with matching pair (9.0, 9.0) and even seq
      const finished = new Float32Array([9.0, 9.0]);
      procSabData.set(new Uint8Array(finished.buffer), 0);
      Atomics.add(procSabHdr, 0, 1);

      proc.process([[inL]], [[outL, outR]]);
      expect(outL[0]).toBeCloseTo(3.6, 5); // 0.4 * 9.0
      expect(outR[0]).toBeCloseTo(9.0, 5);
    }

    host.dispose();
    host.dispose();
    expect(harness.getDisconnectCount()).toBe(1);
    expect(harness.getCloseCount()).toBe(1);
  });

  test("rejects abort during pending init with signal.reason and cleans up node", async () => {
    let disconnected = 0;
    let closed = 0;
    const ac = new AbortController();
    const customReason = new Error("CUSTOM_UNMOUNT");

    const context: AudioWorkletContextLike = {
      sampleRate: 48000,
      audioWorklet: {
        async addModule() {},
      },
    };
    const neverReadyPort: AudioWorkletPortLike = {
      onmessage: null,
      postMessage() {},
      close() {
        closed++;
      },
    };
    const mockNode: AudioWorkletNodeLike = {
      port: neverReadyPort,
      connect: () => mockNode,
      disconnect() {
        disconnected++;
      },
    };

    const hostPromise = createAudioWorkletHost({
      context,
      wasmBytes: buildRealDspWasm(),
      layout: MOCK_LAYOUT,
      processAction: "process_quantum",
      ioTable: "AudioBlock",
      paramTable: "DspControl",
      signal: ac.signal,
      createNode: () => mockNode,
    });

    setTimeout(() => ac.abort(customReason), 10);
    await expect(hostPromise).rejects.toBe(customReason);
    expect(disconnected).toBe(1);
    expect(closed).toBe(1);

    // Throwing in createNode before `await readyPromise` must not emit unhandledrejection
    const unhandled: unknown[] = [];
    const onUnhandled = (reason: unknown) => {
      unhandled.push(reason);
    };
    process.on("unhandledRejection", onUnhandled);
    try {
      await expect(
        createAudioWorkletHost({
          context,
          wasmBytes: buildRealDspWasm(),
          layout: MOCK_LAYOUT,
          processAction: "process_quantum",
          ioTable: "AudioBlock",
          createNode: () => {
            throw new Error("createNode boom");
          },
        }),
      ).rejects.toThrow("createNode boom");
      await new Promise((r) => setTimeout(r, 10));
      expect(unhandled).toEqual([]);
    } finally {
      process.off("unhandledRejection", onUnhandled);
    }
  });

  test("caches processor addModule per AudioContext, evicts on failure, and surfaces processorerror", async () => {
    const harness = createLiveProcessorHarness(48000);
    const wasmBytes = buildRealDspWasm();
    const errors: Error[] = [];

    const host1 = await createAudioWorkletHost({
      context: harness.context,
      wasmBytes,
      layout: MOCK_LAYOUT,
      processAction: "process_quantum",
      ioTable: "AudioBlock",
      paramTable: "DspControl",
      preferSharedArrayBuffer: false,
      onError: (e) => errors.push(e),
      createNode: harness.createNode,
    });
    expect(harness.getAddModuleCount()).toBe(1);

    // Trigger processorerror while a read is pending
    const pendingRead = host1.readTableBytes("CaptureRing");
    host1.node.triggerProcessorError("wasm trap: unreachable");
    await expect(pendingRead).rejects.toThrow("wasm trap: unreachable");
    expect(errors.length).toBe(1);
    expect(errors[0]?.message).toContain("wasm trap: unreachable");
    host1.dispose();

    // Second mount on same AudioContext must reuse cached registration (addModule stays 1!)
    const host2 = await createAudioWorkletHost({
      context: harness.context,
      wasmBytes,
      layout: MOCK_LAYOUT,
      processAction: "process_quantum",
      ioTable: "AudioBlock",
      createNode: harness.createNode,
    });
    expect(harness.getAddModuleCount()).toBe(1);
    host2.dispose();

    // Verify failed addModule is evicted so a retry succeeds
    let attempts = 0;
    const flakyCtx: AudioWorkletContextLike = {
      sampleRate: 48000,
      audioWorklet: {
        async addModule(url: string) {
          attempts++;
          if (attempts === 1) throw new Error("transient load failure");
          await harness.context.audioWorklet.addModule(url);
        },
      },
    };
    await expect(
      createAudioWorkletHost({
        context: flakyCtx,
        wasmBytes,
        layout: MOCK_LAYOUT,
        processAction: "process_quantum",
        ioTable: "AudioBlock",
        createNode: harness.createNode,
      }),
    ).rejects.toThrow("transient load failure");

    const host3 = await createAudioWorkletHost({
      context: flakyCtx,
      wasmBytes,
      layout: MOCK_LAYOUT,
      processAction: "process_quantum",
      ioTable: "AudioBlock",
      createNode: harness.createNode,
    });
    expect(attempts).toBe(2);
    host3.dispose();
  });

  test("rejects empty wasmBytes with wasmUrl hint, supports wasmUrl fetch, and rejects short exported memory", async () => {
    const harness = createLiveProcessorHarness(48000);

    await expect(
      createAudioWorkletHost({
        context: harness.context,
        wasmBytes: new Uint8Array(0),
        layout: MOCK_LAYOUT,
        processAction: "process_quantum",
        ioTable: "AudioBlock",
        createNode: harness.createNode,
      }),
    ).rejects.toThrow("wasmUrl");

    // Fetch via data URL for wasmUrl path
    const wasmBytes = buildRealDspWasm();
    const b64 = Buffer.from(wasmBytes).toString("base64");
    const hostFromUrl = await createAudioWorkletHost({
      context: harness.context,
      wasmUrl: `data:application/wasm;base64,${b64}`,
      layout: MOCK_LAYOUT,
      processAction: "process_quantum",
      ioTable: "AudioBlock",
      paramTable: "DspControl",
      createNode: harness.createNode,
    });
    expect(hostFromUrl.sampleRate).toBe(48000);
    hostFromUrl.dispose();

    // Exported 1-page memory (65536 B) with paramTable extending past 65536 B must fail _init cleanly
    const oversizedLayout: HullLayoutLike = {
      tables: {
        ...MOCK_LAYOUT.tables,
        HugeParams: {
          baseOffset: 65500,
          totalBytes: 128,
        },
      },
    };
    await expect(
      createAudioWorkletHost({
        context: harness.context,
        wasmBytes: buildRealDspWasm({ exportMemory: true, initialPages: 1 }),
        layout: oversizedLayout,
        processAction: "process_quantum",
        ioTable: "AudioBlock",
        paramTable: "HugeParams",
        createNode: harness.createNode,
      }),
    ).rejects.toThrow("exceeds Wasm memory");

    // Sanity check internal helper exports are still cleanly callable for tests
    expect(buildAudioWorkletProcessorSource("test-proc")).toContain("HullAudioProcessor");
  });
});
