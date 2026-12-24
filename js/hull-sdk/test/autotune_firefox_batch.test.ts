import { describe, expect, test } from "bun:test";
import {
  createTuneCache,
  searchOnlineFactored,
  tuneComputeKernel,
  type AutotuneCommandEncoderLike,
  type AutotuneGpuDeviceLike,
  type GpuTuneConfig,
  type HullGpuTuneSpace,
} from "../src/index";
import { createTimestampScratch, runTimedComputeBatch } from "../src/autotune_wgsl";

const WGSL = `
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
const _hull_items_ff: u32 = 1u;

@compute @workgroup_size(64)
fn step_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < arrayLength(&data)) { data[gid.x] = data[gid.x] * 1.0001 + 0.0001; }
}
@compute @workgroup_size(64)
fn step_main_items(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < arrayLength(&data)) { data[gid.x] = data[gid.x] * 1.0001 + 0.0001; }
}
@compute @workgroup_size(64)
fn step_main_vec4(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < arrayLength(&data)) { data[gid.x] = data[gid.x] * 1.0001 + 0.0001; }
}
`;

const SPACE_24: HullGpuTuneSpace = {
  entryPoint: "step_main",
  itemsEntryPoint: "step_main_items",
  vec4EntryPoint: "step_main_vec4",
  workgroups: [32, 64, 128, 256],
  items: [1, 2, 4],
  vecs: [1, 4],
  defaultWorkgroup: 64,
  defaultItems: 1,
  defaultVec: 1,
  wgMarker: "@workgroup_size(64)",
  itemsMarker: "const _hull_items_ff: u32 = 1u;",
  bitExact: true,
};

interface SimPipeline {
  readonly wg: number;
  readonly items: number;
  readonly vec: 1 | 4;
}

interface SimQuerySet {
  readonly stamps: BigUint64Array;
  destroy(): void;
}

interface SimBuffer {
  readonly bytes: Uint8Array;
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

function createFirefoxSimDevice(opts: {
  readonly mapAsyncLatencyMs: number;
  readonly workDoneLatencyMs: number;
  readonly compileMs?: number;
  readonly timestampQuantumNs?: bigint;
  readonly zeroTimestamps?: boolean;
  readonly rejectMapAsync?: boolean;
  readonly customPassNs?: (p: SimPipeline, dispatches: number, timedPassIndex: number) => bigint | null;
  readonly adapterInfo?: { readonly vendor: string; readonly architecture: string };
  readonly scoreMs: (p: SimPipeline) => number;
  readonly failValidation?: (p: SimPipeline) => boolean;
}) {
  let clockMs = 0;
  let gpuNs = 10_000_000n;
  let mapAsyncCalls = 0;
  let workDoneCalls = 0;
  let submitCalls = 0;
  let maxSinglePassDispatches = 0;
  let maxDispatchesPerSubmit = 0;
  const submitDispatches: number[] = [];
  const multiPassFirstPassWasUntimed: boolean[] = [];
  let liveQuerySets = 0;
  let liveBuffers = 0;
  let mappedBuffers = 0;
  const errorScopeStack: ({ readonly message: string } | null)[] = [];
  const quantumNs = opts.timestampQuantumNs ?? 1n;

  const quantize = (ns: bigint): bigint =>
    quantumNs > 1n ? (ns / quantumNs) * quantumNs : ns;

  interface RecPass {
    pipeline: SimPipeline | null;
    dispatches: number;
    readonly tsWrites?: {
      readonly querySet: SimQuerySet;
      readonly beginningOfPassWriteIndex: number;
      readonly endOfPassWriteIndex: number;
    };
  }
  interface RecCmd {
    readonly passes: readonly RecPass[];
    readonly resolves: readonly {
      readonly qs: SimQuerySet;
      readonly first: number;
      readonly count: number;
      readonly dst: SimBuffer;
      readonly dstOffset: number;
    }[];
    readonly copies: readonly {
      readonly src: SimBuffer;
      readonly srcOffset: number;
      readonly dst: SimBuffer;
      readonly dstOffset: number;
      readonly size: number;
    }[];
  }

  const device: AutotuneGpuDeviceLike<
    { readonly code: string },
    SimPipeline,
    { readonly id: number },
    SimQuerySet,
    SimBuffer,
    RecCmd
  > = {
    features: new Set(["timestamp-query"]),
    limits: {
      maxComputeInvocationsPerWorkgroup: 256,
      maxComputeWorkgroupSizeX: 256,
      maxComputeWorkgroupsPerDimension: 65535,
    },
    adapterInfo: opts.adapterInfo ?? { vendor: "Apple", architecture: "common-3" },
    createShaderModule: ({ code }) => ({ code }),
    async createComputePipelineAsync({ compute }) {
      await Promise.resolve();
      if (opts.compileMs && opts.compileMs > 0) clockMs += opts.compileMs;
      return {
        wg: Number(/@workgroup_size\((\d+)\)/.exec(compute.module.code)?.[1] ?? 64),
        items: Number(/=\s*(\d+)u;/.exec(compute.module.code)?.[1] ?? 1),
        vec: compute.entryPoint.endsWith("_vec4") ? 4 : 1,
      };
    },
    pushErrorScope() {
      errorScopeStack.push(null);
    },
    async popErrorScope() {
      const err = errorScopeStack.pop() ?? null;
      await Promise.resolve();
      return err;
    },
    createQuerySet({ count }) {
      liveQuerySets += 1;
      let destroyed = false;
      return {
        stamps: new BigUint64Array(count),
        destroy() {
          if (destroyed) return;
          destroyed = true;
          liveQuerySets -= 1;
        },
      };
    },
    createBuffer({ size }) {
      liveBuffers += 1;
      const backing = new ArrayBuffer(size);
      const bytes = new Uint8Array(backing);
      let isMapped = false;
      let destroyed = false;
      return {
        bytes,
        async mapAsync() {
          if (isMapped) throw new Error("GPUBuffer is already mapped");
          mapAsyncCalls += 1;
          await Promise.resolve();
          clockMs += opts.mapAsyncLatencyMs;
          if (opts.rejectMapAsync) throw new Error("simulated mapAsync rejection");
          isMapped = true;
          mappedBuffers += 1;
        },
        getMappedRange(offset = 0, len = size - offset) {
          if (!isMapped) throw new Error("GPUBuffer is not mapped");
          return backing.slice(offset, offset + len);
        },
        unmap() {
          if (isMapped) {
            isMapped = false;
            mappedBuffers -= 1;
          }
        },
        destroy() {
          if (destroyed) return;
          destroyed = true;
          if (isMapped) {
            isMapped = false;
            mappedBuffers -= 1;
          }
          liveBuffers -= 1;
        },
      };
    },
    createCommandEncoder(): AutotuneCommandEncoderLike<
      SimPipeline,
      { readonly id: number },
      SimQuerySet,
      SimBuffer,
      RecCmd
    > {
      const passes: RecPass[] = [];
      const resolves: {
        readonly qs: SimQuerySet;
        readonly first: number;
        readonly count: number;
        readonly dst: SimBuffer;
        readonly dstOffset: number;
      }[] = [];
      const copies: {
        readonly src: SimBuffer;
        readonly srcOffset: number;
        readonly dst: SimBuffer;
        readonly dstOffset: number;
        readonly size: number;
      }[] = [];
      return {
        beginComputePass(desc) {
          const rec: RecPass = {
            pipeline: null,
            dispatches: 0,
            ...(desc?.timestampWrites ? { tsWrites: desc.timestampWrites } : {}),
          };
          passes.push(rec);
          return {
            setPipeline(p) { rec.pipeline = p; },
            setBindGroup() {},
            dispatchWorkgroups() { rec.dispatches += 1; },
            end() {},
          };
        },
        resolveQuerySet(qs, first, count, dst, dstOffset) {
          resolves.push({ qs, first, count, dst, dstOffset });
        },
        copyBufferToBuffer(src, srcOffset, dst, dstOffset, size) {
          copies.push({ src, srcOffset, dst, dstOffset, size: size ?? src.bytes.byteLength });
        },
        finish() {
          return { passes, resolves, copies };
        },
      };
    },
    queue: {
      submit(cbs) {
        submitCalls += 1;
        let totalInSubmit = 0;
        for (const cb of cbs) {
          let batchFailed = false;
          let timedPassesInCb = 0;
          for (const p of cb.passes) {
            totalInSubmit += p.dispatches;
            if (p.dispatches > maxSinglePassDispatches) {
              maxSinglePassDispatches = p.dispatches;
            }
            if (p.tsWrites) timedPassesInCb += 1;
            if (p.pipeline && opts.failValidation?.(p.pipeline)) {
              const err = {
                message: `validation error on wg=${p.pipeline.wg} items=${p.pipeline.items} vec=${p.pipeline.vec}`,
              };
              if (errorScopeStack.length > 0) {
                errorScopeStack[errorScopeStack.length - 1] = err;
              }
              batchFailed = true;
            }
          }
          if (timedPassesInCb >= 2 && cb.passes.length > 0) {
            multiPassFirstPassWasUntimed.push(cb.passes[0]?.tsWrites === undefined);
          }
          if (batchFailed) continue;
          let timedIdx = 0;
          for (const p of cb.passes) {
            const singleMs = p.pipeline ? opts.scoreMs(p.pipeline) : 0.01;
            const durMs = singleMs * p.dispatches;
            const customNs =
              p.tsWrites && p.pipeline ? opts.customPassNs?.(p.pipeline, p.dispatches, timedIdx) ?? null : null;
            const durNs = customNs !== null ? customNs : BigInt(Math.round(durMs * 1_000_000));
            clockMs += durMs;
            if (p.tsWrites) {
              timedIdx += 1;
              if (opts.zeroTimestamps) {
                p.tsWrites.querySet.stamps[p.tsWrites.beginningOfPassWriteIndex] = 1_000n;
                p.tsWrites.querySet.stamps[p.tsWrites.endOfPassWriteIndex] = 1_000n;
              } else {
                p.tsWrites.querySet.stamps[p.tsWrites.beginningOfPassWriteIndex] = quantize(gpuNs);
                gpuNs += durNs;
                p.tsWrites.querySet.stamps[p.tsWrites.endOfPassWriteIndex] = quantize(gpuNs);
              }
            } else {
              gpuNs += durNs;
            }
          }
          for (const r of cb.resolves) {
            const view = new BigUint64Array(r.dst.bytes.buffer, r.dstOffset, r.count);
            for (let i = 0; i < r.count; i++) {
              view[i] = r.qs.stamps[r.first + i] ?? 0n;
            }
          }
          for (const c of cb.copies) {
            c.dst.bytes.set(c.src.bytes.subarray(c.srcOffset, c.srcOffset + c.size), c.dstOffset);
          }
        }
        submitDispatches.push(totalInSubmit);
        if (totalInSubmit > maxDispatchesPerSubmit) {
          maxDispatchesPerSubmit = totalInSubmit;
        }
      },
      async onSubmittedWorkDone() {
        workDoneCalls += 1;
        await Promise.resolve();
        clockMs += opts.workDoneLatencyMs;
      },
    },
  };

  return {
    device,
    now: () => clockMs,
    stats: () => ({
      mapAsyncCalls,
      workDoneCalls,
      submitCalls,
      maxSinglePassDispatches,
      maxDispatchesPerSubmit,
      submitDispatches,
      multiPassFirstPassWasUntimed,
      liveQuerySets,
      liveBuffers,
      mappedBuffers,
    }),
  };
}

describe("Firefox 162 batched GPU autotuning (100ms mapAsync quantum)", () => {
  test("completes 24-config fast kernel inside 650ms with <=6 mapAsync calls, 0 onSubmittedWorkDone calls, finds winner, and hits cache", async () => {
    for (const quantumNs of [1n, 100_000n]) {
      const winner: GpuTuneConfig = { workgroup: 32, items: 2, vec: 4 };
      const sim = createFirefoxSimDevice({
        mapAsyncLatencyMs: 100,
        workDoneLatencyMs: 100,
        compileMs: 0,
        timestampQuantumNs: quantumNs,
        adapterInfo: { vendor: "Apple", architecture: "common-3" },
        scoreMs: (p) => {
          // 10us/dispatch baseline; 3.5us/dispatch optimal at {32, 2, 4}
          if (p.wg === winner.workgroup && p.items === winner.items && p.vec === winner.vec) return 0.0035;
          if (p.wg === 64 && p.items === 2 && p.vec === 4) return 0.005;
          if (p.vec === 4) return 0.007;
          return 0.01;
        },
      });
      const cache = createTuneCache({ indexedDB: null, localStorage: null });

      const r1 = await tuneComputeKernel(sim.device, WGSL, SPACE_24, () => ({ id: 0 }), 65536, {
        cache,
        budgetMs: 650,
        minSampleMs: 1,
        now: sim.now,
      });

      expect(r1.cached).toBe(false);
      expect(r1.stats.aborted).toBe(false);
      expect(r1.stats.completed).toBe(true);
      expect(r1.stats.timingMode).toBe("timestamp-query");
      expect(r1.stats.elapsedMs).toBeLessThanOrEqual(650);
      expect(r1.config).toEqual(winner);
      expect(r1.stats.speedup).toBeGreaterThan(2.0);
      expect(sim.stats().mapAsyncCalls).toBeLessThanOrEqual(6);
      expect(sim.stats().workDoneCalls).toBe(0);
      expect(sim.stats().liveQuerySets).toBe(0);
      expect(sim.stats().liveBuffers).toBe(0);
      expect(sim.stats().mappedBuffers).toBe(0);

      const mapsBeforeHit = sim.stats().mapAsyncCalls;
      const r2 = await tuneComputeKernel(sim.device, WGSL, SPACE_24, () => ({ id: 0 }), 65536, {
        cache,
        budgetMs: 650,
        minSampleMs: 1,
        now: sim.now,
      });
      expect(r2.cached).toBe(true);
      expect(r2.stats.evaluations).toBe(0);
      expect(r2.config).toEqual(winner);
      expect(sim.stats().mapAsyncCalls).toBe(mapsBeforeHit);
    }
  });

  test("completes Firefox 162 tuning even inside the default 500ms budget", async () => {
    const sim = createFirefoxSimDevice({
      mapAsyncLatencyMs: 100,
      workDoneLatencyMs: 100,
      compileMs: 0,
      timestampQuantumNs: 100_000n,
      adapterInfo: { vendor: "Intel", architecture: "xe" },
      scoreMs: (p) => {
        if (p.wg === 64 && p.items === 2 && p.vec === 4) return 0.003;
        return 0.01;
      },
    });
    const cache = createTuneCache({ indexedDB: null, localStorage: null });
    const res = await tuneComputeKernel(sim.device, WGSL, SPACE_24, () => ({ id: 0 }), 65536, {
      cache,
      budgetMs: 500,
      now: sim.now,
    });
    expect(res.stats.completed).toBe(true);
    expect(res.stats.elapsedMs).toBeLessThanOrEqual(500);
    expect(res.config).toEqual({ workgroup: 64, items: 2, vec: 4 });
    expect(sim.stats().mapAsyncCalls).toBeLessThanOrEqual(4);
    expect(sim.stats().workDoneCalls).toBe(0);
    expect(sim.stats().liveQuerySets).toBe(0);
    expect(sim.stats().liveBuffers).toBe(0);
  });

  test("slow kernel (10ms/dispatch) calibrates safely without ever dispatching 256 passes", async () => {
    const sim = createFirefoxSimDevice({
      mapAsyncLatencyMs: 2,
      workDoneLatencyMs: 2,
      compileMs: 0,
      adapterInfo: { vendor: "Apple", architecture: "common-3" },
      scoreMs: (p) => (p.wg === 32 && p.items === 2 && p.vec === 4 ? 4.0 : 10.0),
    });
    const cache = createTuneCache({ indexedDB: null, localStorage: null });

    const res = await tuneComputeKernel(sim.device, WGSL, SPACE_24, () => ({ id: 0 }), 65536, {
      cache,
      budgetMs: 500,
      minSampleMs: 2,
      now: sim.now,
    });

    expect(res.stats.completed).toBe(true);
    expect(res.stats.aborted).toBe(false);
    expect(res.stats.timingMode).toBe("timestamp-query");
    expect(res.stats.elapsedMs).toBeLessThanOrEqual(500);
    expect(sim.stats().maxSinglePassDispatches).toBeLessThanOrEqual(4);
    expect(res.config).toEqual({ workgroup: 32, items: 2, vec: 4 });
    expect(sim.stats().workDoneCalls).toBe(0);
    expect(sim.stats().liveQuerySets).toBe(0);
    expect(sim.stats().liveBuffers).toBe(0);
  });

  test("isolates a single validation-failing candidate inside a multi-candidate batch with 0 leaks and still caches valid winner", async () => {
    const sim = createFirefoxSimDevice({
      mapAsyncLatencyMs: 5,
      workDoneLatencyMs: 5,
      compileMs: 0,
      adapterInfo: { vendor: "Apple", architecture: "common-3" },
      // Top Apple prior {32, 2, 4} fails validation; runner-up {64, 2, 4} is valid and fastest.
      failValidation: (p) => p.wg === 32 && p.items === 2 && p.vec === 4,
      scoreMs: (p) => {
        if (p.wg === 64 && p.items === 2 && p.vec === 4) return 0.08;
        return 0.4;
      },
    });
    const cache = createTuneCache({ indexedDB: null, localStorage: null });

    const res = await tuneComputeKernel(sim.device, WGSL, SPACE_24, () => ({ id: 0 }), 32768, {
      cache,
      budgetMs: 500,
      minSampleMs: 1,
      now: sim.now,
    });

    expect(res.stats.completed).toBe(true);
    expect(res.stats.timingMode).toBe("timestamp-query");
    expect(res.config).toEqual({ workgroup: 64, items: 2, vec: 4 });
    expect(sim.stats().liveQuerySets).toBe(0);
    expect(sim.stats().liveBuffers).toBe(0);
    expect(sim.stats().mappedBuffers).toBe(0);

    const hit = await tuneComputeKernel(sim.device, WGSL, SPACE_24, () => ({ id: 0 }), 32768, {
      cache,
      budgetMs: 500,
      minSampleMs: 1,
      now: sim.now,
    });
    expect(hit.cached).toBe(true);
    expect(hit.config).toEqual({ workgroup: 64, items: 2, vec: 4 });

    // Invalid default baseline still fails closed and cleans up all GPU scratch resources.
    const badBase = createFirefoxSimDevice({
      mapAsyncLatencyMs: 5,
      workDoneLatencyMs: 5,
      failValidation: (p) => p.wg === 64 && p.items === 1 && p.vec === 1,
      scoreMs: () => 0.2,
    });
    await expect(
      tuneComputeKernel(badBase.device, WGSL, SPACE_24, () => ({ id: 0 }), 4096, {
        cache: createTuneCache({ indexedDB: null, localStorage: null }),
        now: badBase.now,
      }),
    ).rejects.toThrow(/default kernel failed validation/);
    expect(badBase.stats().liveQuerySets).toBe(0);
    expect(badBase.stats().liveBuffers).toBe(0);
    expect(badBase.stats().mappedBuffers).toBe(0);
  });

  test("runTimedComputeBatch skips onSubmittedWorkDone when using timestamps and calls it only on non-timestamp path", async () => {
    const sim = createFirefoxSimDevice({
      mapAsyncLatencyMs: 100,
      workDoneLatencyMs: 100,
      scoreMs: () => 0.5,
    });
    const ts = createTimestampScratch(sim.device, true, 16);
    expect(ts).not.toBeNull();
    expect(ts?.maxSlots).toBe(16);

    const pipe = await sim.device.createComputePipelineAsync({
      layout: "auto",
      compute: { module: sim.device.createShaderModule({ code: WGSL }), entryPoint: "step_main" },
    });
    const rTs = await runTimedComputeBatch(
      sim.device,
      pipe,
      [{ id: 0 }],
      4,
      (pass) => pass.dispatchWorkgroups(64),
      ts,
      sim.now,
    );
    expect(rTs.failed).toBe(false);
    expect(rTs.usedTimestamp).toBe(true);
    expect(rTs.ms).toBeCloseTo(2.0, 4);
    expect(sim.stats().mapAsyncCalls).toBe(1);
    expect(sim.stats().workDoneCalls).toBe(0);

    const rNoTs = await runTimedComputeBatch(
      sim.device,
      pipe,
      [{ id: 0 }],
      4,
      (pass) => pass.dispatchWorkgroups(64),
      null,
      sim.now,
    );
    expect(rNoTs.failed).toBe(false);
    expect(rNoTs.usedTimestamp).toBe(false);
    expect(sim.stats().workDoneCalls).toBe(1);

    ts?.destroy();
    ts?.destroy(); // idempotent
    expect(sim.stats().liveQuerySets).toBe(0);
    expect(sim.stats().liveBuffers).toBe(0);
  });

  test("Firefox 100ms mapAsync isolates {32, 2, 4} validation failure in parallel and still completes inside 650ms with <=6 mapAsync calls", async () => {
    const sim = createFirefoxSimDevice({
      mapAsyncLatencyMs: 100,
      workDoneLatencyMs: 100,
      compileMs: 0,
      timestampQuantumNs: 100_000n,
      adapterInfo: { vendor: "Apple", architecture: "common-3" },
      failValidation: (p) => p.wg === 32 && p.items === 2 && p.vec === 4,
      scoreMs: (p) => (p.wg === 64 && p.items === 2 && p.vec === 4 ? 0.003 : 0.01),
    });
    const cache = createTuneCache({ indexedDB: null, localStorage: null });
    const res = await tuneComputeKernel(sim.device, WGSL, SPACE_24, () => ({ id: 0 }), 65536, {
      cache,
      budgetMs: 650,
      minSampleMs: 1,
      now: sim.now,
    });
    expect(res.stats.completed).toBe(true);
    expect(res.stats.aborted).toBe(false);
    expect(res.stats.timingMode).toBe("timestamp-query");
    expect(res.stats.elapsedMs).toBeLessThanOrEqual(650);
    expect(sim.stats().mapAsyncCalls).toBeLessThanOrEqual(6);
    expect(sim.stats().workDoneCalls).toBe(0);
    expect(res.config).toEqual({ workgroup: 64, items: 2, vec: 4 });
    expect(sim.stats().liveQuerySets).toBe(0);
    expect(sim.stats().liveBuffers).toBe(0);
    expect(sim.stats().mappedBuffers).toBe(0);
  });

  test("60ms and 200ms/dispatch slow kernels calibrate in <=2 total dispatches per submit and 60ms completes with winner", async () => {
    // 200ms/dispatch kernel: Step 1 uses 1 warmup + 1 timed = 2 dispatches (400ms), never stalling GPU.
    const sim200 = createFirefoxSimDevice({
      mapAsyncLatencyMs: 2,
      workDoneLatencyMs: 2,
      compileMs: 0,
      adapterInfo: { vendor: "Apple", architecture: "common-3" },
      scoreMs: () => 200.0,
    });
    const r200 = await tuneComputeKernel(sim200.device, WGSL, SPACE_24, () => ({ id: 0 }), 65536, {
      cache: createTuneCache({ indexedDB: null, localStorage: null }),
      budgetMs: 500,
      minSampleMs: 2,
      now: sim200.now,
    });
    expect(sim200.stats().maxDispatchesPerSubmit).toBeLessThanOrEqual(2);
    expect(r200.stats.elapsedMs).toBeLessThanOrEqual(500);
    expect(sim200.stats().liveQuerySets).toBe(0);
    expect(sim200.stats().liveBuffers).toBe(0);

    // 60ms/dispatch kernel: calibration submit has <=2 total dispatches, completes and finds {32, 2, 4} winner!
    const sim60 = createFirefoxSimDevice({
      mapAsyncLatencyMs: 2,
      workDoneLatencyMs: 2,
      compileMs: 0,
      adapterInfo: { vendor: "Apple", architecture: "common-3" },
      scoreMs: (p) => (p.wg === 32 && p.items === 2 && p.vec === 4 ? 25.0 : 60.0),
    });
    const r60 = await tuneComputeKernel(sim60.device, WGSL, SPACE_24, () => ({ id: 0 }), 65536, {
      cache: createTuneCache({ indexedDB: null, localStorage: null }),
      budgetMs: 500,
      minSampleMs: 2,
      now: sim60.now,
    });
    expect(sim60.stats().submitDispatches[0]).toBeLessThanOrEqual(2);
    expect(r60.stats.completed).toBe(true);
    expect(r60.stats.timingMode).toBe("timestamp-query");
    expect(r60.stats.elapsedMs).toBeLessThanOrEqual(500);
    expect(r60.config).toEqual({ workgroup: 32, items: 2, vec: 4 });
    expect(sim60.stats().liveQuerySets).toBe(0);
    expect(sim60.stats().liveBuffers).toBe(0);
  });

  test("Step-2 quantized boundary straddling probes bounded target*4 inside budget and always warms slot 0 in multi-pass batches", async () => {
    // Baseline ms1 = 0.25ms (> 0.2ms -> target = 5 at minSampleMs=1), simulate target=5 reading 0ns while target*4=20 reads positive!
    const sim = createFirefoxSimDevice({
      mapAsyncLatencyMs: 5,
      workDoneLatencyMs: 5,
      compileMs: 0,
      adapterInfo: { vendor: "Apple", architecture: "common-3" },
      scoreMs: (p) => (p.wg === 32 && p.items === 2 && p.vec === 4 ? 0.08 : 0.25),
      customPassNs: (p, dispatches) => {
        if (p.wg === 64 && p.items === 1 && p.vec === 1 && dispatches === 5) {
          return 0n;
        }
        return null;
      },
    });
    const res = await tuneComputeKernel(sim.device, WGSL, SPACE_24, () => ({ id: 0 }), 32768, {
      cache: createTuneCache({ indexedDB: null, localStorage: null }),
      budgetMs: 500,
      minSampleMs: 1,
      now: sim.now,
    });
    expect(res.stats.completed).toBe(true);
    expect(res.stats.timingMode).toBe("timestamp-query");
    expect(res.stats.elapsedMs).toBeLessThanOrEqual(500);
    expect(res.config).toEqual({ workgroup: 32, items: 2, vec: 4 });
    // Every multi-pass batch (including playoff where pipelines are already warmed) begins with an untimed warmup pass.
    expect(sim.stats().multiPassFirstPassWasUntimed.length).toBeGreaterThanOrEqual(2);
    expect(sim.stats().multiPassFirstPassWasUntimed.every(Boolean)).toBe(true);
    expect(sim.stats().liveQuerySets).toBe(0);
    expect(sim.stats().liveBuffers).toBe(0);
  });

  test("fast 0.05ms kernels stay compact (no 256 lock-in) and 20x-faster candidates batch zero-timestamp retries inside Firefox 650ms budget", async () => {
    // N1 check: 0.05ms kernel on 2ms latency finishes well under 250ms (not 460ms from 256 lock-in).
    const simFast = createFirefoxSimDevice({
      mapAsyncLatencyMs: 2,
      workDoneLatencyMs: 2,
      compileMs: 0,
      adapterInfo: { vendor: "Apple", architecture: "common-3" },
      scoreMs: (p) => (p.wg === 32 && p.items === 2 && p.vec === 4 ? 0.025 : 0.05),
    });
    const rFast = await tuneComputeKernel(simFast.device, WGSL, SPACE_24, () => ({ id: 0 }), 65536, {
      cache: createTuneCache({ indexedDB: null, localStorage: null }),
      budgetMs: 500,
      minSampleMs: 2,
      now: simFast.now,
    });
    expect(rFast.stats.completed).toBe(true);
    expect(rFast.stats.elapsedMs).toBeLessThan(260);
    expect(rFast.config).toEqual({ workgroup: 32, items: 2, vec: 4 });

    // N3 check: 20x faster candidate reads 0ns at baseline dispatch count on 100us quantum -> batched retry finds winner inside 650ms!
    const sim20x = createFirefoxSimDevice({
      mapAsyncLatencyMs: 100,
      workDoneLatencyMs: 100,
      compileMs: 0,
      timestampQuantumNs: 100_000n,
      adapterInfo: { vendor: "Apple", architecture: "common-3" },
      scoreMs: (p) => (p.wg === 32 && p.items === 2 && p.vec === 4 ? 0.015 : 0.3),
    });
    const r20x = await tuneComputeKernel(sim20x.device, WGSL, SPACE_24, () => ({ id: 0 }), 65536, {
      cache: createTuneCache({ indexedDB: null, localStorage: null }),
      budgetMs: 650,
      minSampleMs: 1,
      now: sim20x.now,
    });
    expect(r20x.stats.completed).toBe(true);
    expect(r20x.stats.elapsedMs).toBeLessThanOrEqual(650);
    expect(r20x.config).toEqual({ workgroup: 32, items: 2, vec: 4 });
    expect(sim20x.stats().liveQuerySets).toBe(0);
    expect(sim20x.stats().liveBuffers).toBe(0);
  });

  test("all-zero timestamps and mapAsync rejection fall back cleanly to work-done with 0 live GPU resources", async () => {
    for (const mode of ["zero", "reject"] as const) {
      const sim = createFirefoxSimDevice({
        mapAsyncLatencyMs: 2,
        workDoneLatencyMs: 2,
        compileMs: 0,
        zeroTimestamps: mode === "zero",
        rejectMapAsync: mode === "reject",
        adapterInfo: { vendor: "Apple", architecture: "common-3" },
        scoreMs: (p) => (p.wg === 32 && p.items === 2 && p.vec === 4 ? 0.12 : 0.45),
      });
      const res = await tuneComputeKernel(sim.device, WGSL, SPACE_24, () => ({ id: 0 }), 16384, {
        cache: createTuneCache({ indexedDB: null, localStorage: null }),
        budgetMs: 500,
        minSampleMs: 1,
        now: sim.now,
      });
      expect(res.stats.completed).toBe(true);
      expect(res.stats.timingMode).toBe("work-done");
      expect(res.config).toEqual({ workgroup: 32, items: 2, vec: 4 });
      expect(sim.stats().liveQuerySets).toBe(0);
      expect(sim.stats().liveBuffers).toBe(0);
      expect(sim.stats().mappedBuffers).toBe(0);
    }
  });

  test("splits >16 passes (playoffCount: 10) cleanly across sub-batches with 0 leaks", async () => {
    const sim = createFirefoxSimDevice({
      mapAsyncLatencyMs: 5,
      workDoneLatencyMs: 5,
      compileMs: 0,
      adapterInfo: { vendor: "Apple", architecture: "common-3" },
      scoreMs: (p) => (p.wg === 128 && p.items === 4 && p.vec === 4 ? 0.05 : 0.25),
    });
    const res = await tuneComputeKernel(sim.device, WGSL, SPACE_24, () => ({ id: 0 }), 32768, {
      cache: createTuneCache({ indexedDB: null, localStorage: null }),
      budgetMs: 500,
      minSampleMs: 1,
      playoffCount: 10,
      now: sim.now,
    });
    expect(res.stats.completed).toBe(true);
    expect(res.stats.timingMode).toBe("timestamp-query");
    expect(res.config).toEqual({ workgroup: 128, items: 4, vec: 4 });
    expect(sim.stats().liveQuerySets).toBe(0);
    expect(sim.stats().liveBuffers).toBe(0);
    expect(sim.stats().mappedBuffers).toBe(0);
  });

  test("searchOnlineFactored direct evaluateBatch succeeds and throws RangeError on mismatched result lengths", async () => {
    const axes = [
      { name: "wg", values: [32, 64, 128] },
      { name: "vec", values: [1, 4] },
    ];
    let clock = 0;
    const batchCalls: number[][] = [];
    const res = await searchOnlineFactored(
      axes,
      () => {
        throw new Error("sequential evaluate should not be called when evaluateBatch is provided");
      },
      {
        budgetMs: 400,
        minSampleMs: 1,
        now: () => clock,
        evaluateBatch: (configs, indices) => {
          batchCalls.push([...indices]);
          clock += 10;
          return configs.map(([wg, vec]) => (wg === 128 && vec === 4 ? 0.2 : 1.0));
        },
      },
    );
    expect(res.completed).toBe(true);
    expect(res.bestConfig).toEqual([128, 4]);
    expect(batchCalls.length).toBeGreaterThanOrEqual(2);
    // Final call is the interleaved playoff starting with baseline index 0 repeated across >=2 rounds.
    const playoffIndices = batchCalls[batchCalls.length - 1] ?? [];
    expect(playoffIndices[0]).toBe(0);
    expect(playoffIndices.filter((i) => i === 0).length).toBeGreaterThanOrEqual(2);

    // Mismatched length during exploration -> RangeError
    await expect(
      searchOnlineFactored(axes, () => 1, {
        budgetMs: 200,
        evaluateBatch: () => [1, 2, 3],
      }),
    ).rejects.toThrow(RangeError);

    // Mismatched length during playoff -> RangeError
    let callNum = 0;
    await expect(
      searchOnlineFactored(axes, () => 1, {
        budgetMs: 200,
        seedCount: 2,
        evaluateBatch: (_cfgs, indices) => {
          callNum += 1;
          // Baseline (call 1) and exploration batches return right length; playoff returns truncated array.
          if (indices.length >= 4 && indices[0] === 0 && indices.indexOf(0, 1) > 0) {
            return [1.0];
          }
          return indices.map((i) => (i === 0 ? 1.0 : 0.5 + callNum * 0.01));
        },
      }),
    ).rejects.toThrow(RangeError);
  });
});
