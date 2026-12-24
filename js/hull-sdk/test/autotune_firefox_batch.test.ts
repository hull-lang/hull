import { describe, expect, test } from "bun:test";
import {
  createTuneCache,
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
  let liveQuerySets = 0;
  let liveBuffers = 0;
  let mappedBuffers = 0;
  let lastValidationErr: { readonly message: string } | null = null;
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
      lastValidationErr = null;
    },
    async popErrorScope() {
      return lastValidationErr;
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
        for (const cb of cbs) {
          let batchFailed = false;
          for (const p of cb.passes) {
            if (p.dispatches > maxSinglePassDispatches) {
              maxSinglePassDispatches = p.dispatches;
            }
            if (p.pipeline && opts.failValidation?.(p.pipeline)) {
              lastValidationErr = {
                message: `validation error on wg=${p.pipeline.wg} items=${p.pipeline.items} vec=${p.pipeline.vec}`,
              };
              batchFailed = true;
            }
          }
          if (batchFailed) continue;
          for (const p of cb.passes) {
            const singleMs = p.pipeline ? opts.scoreMs(p.pipeline) : 0.01;
            const durMs = singleMs * p.dispatches;
            const durNs = BigInt(Math.round(durMs * 1_000_000));
            clockMs += durMs;
            if (p.tsWrites) {
              p.tsWrites.querySet.stamps[p.tsWrites.beginningOfPassWriteIndex] = quantize(gpuNs);
              gpuNs += durNs;
              p.tsWrites.querySet.stamps[p.tsWrites.endOfPassWriteIndex] = quantize(gpuNs);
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
});
