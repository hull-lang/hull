import { describe, expect, test } from "bun:test";
import {
  createTuneCache,
  getBuiltinCpuPriors,
  getBuiltinGpuPriors,
  searchOnlineFactored,
  selectPortableSeeds,
  tuneComputeKernel,
  tuneWasmProgram,
  type AutotuneGpuDeviceLike,
  type GpuTuneConfig,
  type HullCpuTuneSpace,
  type HullGpuTuneSpace,
  type PortableDeviceObservation,
} from "../src/index";

const FULL_GPU_SPACE: HullGpuTuneSpace = {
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
  itemsMarker: "const _hull_items_step: u32 = 1u;",
  bitExact: true,
};

const NAGA_WGSL = `
const _hull_items_step: u32 = 1u;
@compute @workgroup_size(64) fn step_main() {}
@compute @workgroup_size(64) fn step_main_items() {}
@compute @workgroup_size(64) fn step_main_vec4() {}
`;

describe("selectPortableSeeds (GPU Goldmines Min-Avg / Min-Max)", () => {
  test("distinguishes Min-Avg vs Min-Max on 4-GPU observations, prioritizes full coverage, and ignores invalid timings", () => {
    const cfgA: GpuTuneConfig = { workgroup: 128, items: 2, vec: 4 };
    const cfgB: GpuTuneConfig = { workgroup: 64, items: 2, vec: 4 };
    const cfgC: GpuTuneConfig = { workgroup: 32, items: 2, vec: 4 };
    const cfgSingleDeviceOnly: GpuTuneConfig = { workgroup: 256, items: 4, vec: 4 };

    // Key-order-reordered copy of cfgB to verify canonical JSON key deduplication
    const cfgBReordered = { vec: 4 as const, items: 2, workgroup: 64 };

    const observations: readonly PortableDeviceObservation<GpuTuneConfig>[] = [
      {
        device: "nvidia-rtx",
        timings: [
          { config: cfgA, ms: 1.0 }, // retained 1.00 (best)
          { config: cfgB, ms: 1.2 }, // retained 0.8333
          { config: cfgC, ms: 1.5 }, // retained 0.6667
          { config: cfgSingleDeviceOnly, ms: 1.0 }, // only on 1 device — must NOT win Min-Avg/Min-Max
          { config: cfgA, ms: Number.NaN },
          { config: cfgB, ms: 0 },
        ],
      },
      {
        device: "amd-rdna",
        timings: [
          { config: cfgA, ms: 1.02 }, // retained 0.9804
          { config: cfgBReordered, ms: 1.18 }, // retained 0.8475
          { config: cfgC, ms: 1.0 }, // retained 1.00 (best)
          { config: cfgC, ms: -5 },
        ],
      },
      {
        device: "intel-arc",
        timings: [
          { config: cfgA, ms: 1.04 }, // retained 0.9615
          { config: cfgB, ms: 1.22 }, // retained 0.8197
          { config: cfgC, ms: 1.0 }, // retained 1.00 (best)
          { config: cfgA, ms: Number.POSITIVE_INFINITY },
        ],
      },
      {
        device: "apple-m3",
        timings: [
          { config: cfgA, ms: 2.0 }, // retained 0.5000 (weak worst-case floor)
          { config: cfgB, ms: 1.16 }, // retained 0.8621 (strong worst-case floor)
          { config: cfgC, ms: 1.0 }, // retained 1.00 (best)
        ],
      },
    ];

    // cfgA: mean = 0.8605, worst = 0.5000; cfgB: mean = 0.8406, worst = 0.8197 (Min-Max);
    // cfgC: mean = 0.9167 (Min-Avg), worst = 0.6667.
    const sel = selectPortableSeeds(observations);
    expect(sel.minAvg).toEqual(cfgC);
    expect(sel.minMax).toEqual(cfgB);
    expect(sel.minAvgMeanRetained).toBeCloseTo((2 / 3 + 3) / 4, 4);
    expect(sel.minMaxWorstRetained).toBeCloseTo(1 / 1.22, 4);
    expect(sel.minMaxWorstRetained).toBeGreaterThan(0.8);
    expect(sel.deviceBest).toEqual([cfgC, cfgA]);
    expect(sel.orderedSeeds).toEqual([cfgC, cfgB, cfgA]);
  });

  test("is 100% invariant to input device and timing order, including exact metric ties", () => {
    const c1: GpuTuneConfig = { workgroup: 32, items: 2, vec: 4 };
    const c2: GpuTuneConfig = { workgroup: 64, items: 2, vec: 4 };
    const obsForward: readonly PortableDeviceObservation<GpuTuneConfig>[] = [
      { device: "z-gpu", timings: [{ config: c2, ms: 1.0 }, { config: c1, ms: 1.0 }] },
      { device: "a-gpu", timings: [{ config: c1, ms: 1.0 }, { config: c2, ms: 1.0 }] },
    ];
    const obsReversed: readonly PortableDeviceObservation<GpuTuneConfig>[] = [
      { device: "a-gpu", timings: [{ config: c2, ms: 1.0 }, { config: c1, ms: 1.0 }] },
      { device: "z-gpu", timings: [{ config: c1, ms: 1.0 }, { config: c2, ms: 1.0 }] },
    ];
    const r1 = selectPortableSeeds(obsForward);
    const r2 = selectPortableSeeds(obsReversed);
    expect(r1).toEqual(r2);
    expect(r1.minAvg).toEqual(c1);
    expect(r1.minMax).toEqual(c1);
    expect(r1.deviceBest).toEqual([c1]);
  });

  test("falls back to highest available coverage and handles empty/invalid inputs cleanly", () => {
    const empty = selectPortableSeeds<GpuTuneConfig>([
      { device: "bad", timings: [{ config: { workgroup: 64, items: 1, vec: 1 }, ms: 0 }] },
    ]);
    expect(empty.minAvg).toBeNull();
    expect(empty.minMax).toBeNull();
    expect(empty.orderedSeeds).toEqual([]);
    expect(empty.minAvgMeanRetained).toBe(0);
    expect(empty.minMaxWorstRetained).toBe(0);

    const partial = selectPortableSeeds(
      [
        { device: "d1", timings: [{ config: "fast-one", ms: 1 }, { config: "shared", ms: 1.2 }] },
        { device: "d2", timings: [{ config: "shared", ms: 1.0 }] },
        { device: "d3", timings: [{ config: "other", ms: 1.0 }] },
      ],
      { keyOf: (c) => c },
    );
    // "shared" covers 2/3 devices (highest coverage), beating 1-device configs
    expect(partial.minAvg).toBe("shared");
    expect(partial.minMax).toBe("shared");
    expect(partial.orderedSeeds[0]).toBe("shared");
  });
});

describe("getBuiltinGpuPriors & getBuiltinCpuPriors", () => {
  test("orders GPU priors by vendor family and filters strictly against space limits", () => {
    const apple = getBuiltinGpuPriors(FULL_GPU_SPACE, { vendor: "Apple", architecture: "common-3" });
    expect(apple.slice(0, 6)).toEqual([
      { workgroup: 32, items: 2, vec: 4 },
      { workgroup: 64, items: 2, vec: 4 },
      { workgroup: 64, items: 1, vec: 4 },
      { workgroup: 32, items: 4, vec: 4 },
      { workgroup: 64, items: 2, vec: 1 },
      { workgroup: 128, items: 2, vec: 4 },
    ]);

    const nvidia = getBuiltinGpuPriors(FULL_GPU_SPACE, { vendor: "NVIDIA", architecture: "ada" });
    expect(nvidia.slice(0, 6)).toEqual([
      { workgroup: 64, items: 2, vec: 4 },
      { workgroup: 128, items: 2, vec: 4 },
      { workgroup: 32, items: 2, vec: 4 },
      { workgroup: 128, items: 4, vec: 4 },
      { workgroup: 64, items: 1, vec: 4 },
      { workgroup: 256, items: 2, vec: 4 },
    ]);

    const amd = getBuiltinGpuPriors(FULL_GPU_SPACE, { vendor: "AMD", architecture: "rdna3" });
    expect(amd.slice(0, 5)).toEqual([
      { workgroup: 64, items: 2, vec: 4 },
      { workgroup: 128, items: 2, vec: 4 },
      { workgroup: 256, items: 2, vec: 4 },
      { workgroup: 64, items: 4, vec: 4 },
      { workgroup: 128, items: 1, vec: 4 },
    ]);

    const intel = getBuiltinGpuPriors(FULL_GPU_SPACE, { vendor: "Intel", architecture: "xe" });
    const unknown = getBuiltinGpuPriors(FULL_GPU_SPACE, null);
    expect(intel).toEqual(unknown);
    expect(intel.slice(0, 7)).toEqual([
      { workgroup: 64, items: 2, vec: 4 },
      { workgroup: 128, items: 2, vec: 4 },
      { workgroup: 32, items: 2, vec: 4 },
      { workgroup: 64, items: 1, vec: 4 },
      { workgroup: 64, items: 4, vec: 4 },
      { workgroup: 128, items: 1, vec: 1 },
      { workgroup: 32, items: 2, vec: 1 },
    ]);

    // Excludes default config even when default is a top prior
    const defaultIsPrior: HullGpuTuneSpace = {
      ...FULL_GPU_SPACE,
      defaultWorkgroup: 32,
      defaultItems: 2,
      defaultVec: 4,
    };
    const appleNoDefault = getBuiltinGpuPriors(defaultIsPrior, { vendor: "Apple" });
    expect(
      appleNoDefault.some((c) => c.workgroup === 32 && c.items === 2 && c.vec === 4),
    ).toBe(false);

    // Filters out vec=4 when vec4EntryPoint is omitted, and items>1 when itemsEntryPoint is omitted with defaultItems=1
    const restricted: HullGpuTuneSpace = {
      ...FULL_GPU_SPACE,
      vec4EntryPoint: undefined,
      itemsEntryPoint: undefined,
      defaultItems: 1,
    };
    const restrictedPriors = getBuiltinGpuPriors(restricted, { vendor: "Apple" });
    expect(restrictedPriors.length).toBeGreaterThan(0);
    for (const c of restrictedPriors) {
      expect(c.vec).toBe(1);
      expect(c.items).toBe(1);
    }

    // Allows items>1 without itemsEntryPoint when defaultItems>1
    const coarsenedDefault: HullGpuTuneSpace = {
      ...FULL_GPU_SPACE,
      itemsEntryPoint: undefined,
      items: [2, 4],
      defaultItems: 2,
    };
    const coarsenedPriors = getBuiltinGpuPriors(coarsenedDefault, { vendor: "NVIDIA" });
    expect(coarsenedPriors.some((c) => c.items === 2 && c.vec === 4)).toBe(true);
    expect(coarsenedPriors.every((c) => c.items === 2 || c.items === 4)).toBe(true);
  });

  test("returns portable L1d/SIMD CPU priors filtered to space and excluding default", () => {
    const fullCpuSpace: HullCpuTuneSpace = {
      fnName: "integrate",
      tiles: [64, 256, 512, 1024, 2048],
      unrolls: [1, 2, 4],
      defaultTile: 64,
      defaultUnroll: 1,
      tileSetter: "set_tile",
      unrollSetter: "set_unroll",
      bitExact: true,
    };
    expect(getBuiltinCpuPriors(fullCpuSpace)).toEqual([
      { tile: 256, unroll: 4 },
      { tile: 256, unroll: 2 },
      { tile: 1024, unroll: 4 },
      { tile: 2048, unroll: 4 },
      { tile: 512, unroll: 4 },
      { tile: 512, unroll: 2 },
      { tile: 1024, unroll: 2 },
    ]);

    const smallSpace: HullCpuTuneSpace = {
      ...fullCpuSpace,
      tiles: [256, 512],
      unrolls: [1, 4],
      defaultTile: 256,
      defaultUnroll: 4,
    };
    expect(getBuiltinCpuPriors(smallSpace)).toEqual([{ tile: 512, unroll: 4 }]);
  });
});

describe("slow-Naga Firefox chunked GPU compile + warm-start priors", () => {
  interface NagaPipeline {
    readonly wg: number;
    readonly items: number;
    readonly vec: 1 | 4;
  }

  function makeSlowNagaDevice(opts: {
    readonly compileMsPerPipeline: number;
    readonly adapterInfo: { readonly vendor: string; readonly architecture: string };
    readonly winner: GpuTuneConfig;
  }) {
    let clockMs = 0;
    let totalCompiled = 0;
    let activeInBatch = 0;
    let maxBatchSize = 0;
    const compiledOrder: GpuTuneConfig[] = [];

    const device: AutotuneGpuDeviceLike<
      { readonly code: string },
      NagaPipeline,
      { readonly id: number },
      { destroy(): void },
      { mapAsync(): Promise<void>; getMappedRange(): ArrayBuffer; unmap(): void; destroy(): void },
      { readonly dur: number }
    > = {
      limits: {
        maxComputeInvocationsPerWorkgroup: 256,
        maxComputeWorkgroupSizeX: 256,
        maxComputeWorkgroupsPerDimension: 65535,
      },
      adapterInfo: opts.adapterInfo,
      createShaderModule: ({ code }) => ({ code }),
      async createComputePipelineAsync({ compute }) {
        activeInBatch += 1;
        if (activeInBatch > maxBatchSize) maxBatchSize = activeInBatch;
        totalCompiled += 1;
        await Promise.resolve();
        // Simulate single-threaded Naga shader compiler advancing wall clock per pipeline
        clockMs += opts.compileMsPerPipeline;
        activeInBatch -= 1;
        const wg = Number(/@workgroup_size\((\d+)\)/.exec(compute.module.code)?.[1] ?? 64);
        const items = Number(/=\s*(\d+)u;/.exec(compute.module.code)?.[1] ?? 1);
        const vec: 1 | 4 = compute.entryPoint.endsWith("_vec4") ? 4 : 1;
        compiledOrder.push({ workgroup: wg, items, vec });
        return { wg, items, vec };
      },
      createCommandEncoder() {
        let pipe: NagaPipeline | null = null;
        let dispatches = 0;
        return {
          beginComputePass() {
            return {
              setPipeline(p) {
                pipe = p;
              },
              setBindGroup() {},
              dispatchWorkgroups() {
                dispatches += 1;
              },
              end() {},
            };
          },
          finish() {
            const isWinner =
              pipe !== null &&
              pipe.wg === opts.winner.workgroup &&
              pipe.items === opts.winner.items &&
              pipe.vec === opts.winner.vec;
            const perDispatch = isWinner ? 0.18 : 0.65;
            return { dur: perDispatch * dispatches };
          },
        };
      },
      queue: {
        submit(cbs) {
          for (const cb of cbs) clockMs += cb.dur;
        },
        async onSubmittedWorkDone() {},
      },
    };

    return {
      device,
      now: () => clockMs,
      stats: () => ({ totalCompiled, maxBatchSize, compiledOrder }),
    };
  }

  test("proves unchunked 12-seed prepareBatch stalls on 65ms Naga compile while chunked warm-start completes, wins, and caches inside 650ms", async () => {
    // 1. Control: WITHOUT chunking (no maxPrepareBatchSize), preparing 12 seeds at 65ms each blows 650ms before playoff!
    let unchunkedClock = 0;
    const unchunked = await searchOnlineFactored(
      [
        { name: "workgroup", values: FULL_GPU_SPACE.workgroups },
        { name: "items", values: FULL_GPU_SPACE.items },
        { name: "vec", values: FULL_GPU_SPACE.vecs },
      ],
      () => {
        unchunkedClock += 3;
        return 0.65;
      },
      {
        budgetMs: 650,
        minSampleMs: 1,
        baselineIndex: 6, // wg=64, items=1, vec=1
        now: () => unchunkedClock,
        prepareBatch: async (indices) => {
          unchunkedClock += indices.length * 65;
        },
      },
    );
    expect(unchunked.completed).toBe(false);
    expect(unchunked.elapsedMs).toBeGreaterThan(650);

    // 2. WITH chunked prepareBatch + warm-start priors on Intel/portable (winner {64, 2, 4}):
    const nagaPortable = makeSlowNagaDevice({
      compileMsPerPipeline: 65,
      adapterInfo: { vendor: "Intel", architecture: "xe" },
      winner: { workgroup: 64, items: 2, vec: 4 },
    });
    const cachePortable = createTuneCache({ indexedDB: null, localStorage: null });
    const r1 = await tuneComputeKernel(
      nagaPortable.device,
      NAGA_WGSL,
      FULL_GPU_SPACE,
      () => ({ id: 0 }),
      16384,
      { cache: cachePortable, budgetMs: 650, minSampleMs: 1, now: nagaPortable.now },
    );
    expect(r1.cached).toBe(false);
    expect(r1.stats.aborted).toBe(false);
    expect(r1.stats.completed).toBe(true);
    expect(r1.stats.elapsedMs).toBeLessThanOrEqual(650);
    expect(r1.stats.compileMs).toBeGreaterThanOrEqual(195);
    expect(r1.stats.compileMs).toBeLessThanOrEqual(r1.stats.elapsedMs);
    expect(nagaPortable.stats().maxBatchSize).toBeLessThanOrEqual(3);
    expect(r1.config).toEqual({ workgroup: 64, items: 2, vec: 4 });
    expect(r1.stats.speedup).toBeGreaterThan(2.5);

    // Second call hits cache and compiles only the winning cached pipeline (65ms)
    const compiledBeforeHit = nagaPortable.stats().totalCompiled;
    const r2 = await tuneComputeKernel(
      nagaPortable.device,
      NAGA_WGSL,
      FULL_GPU_SPACE,
      () => ({ id: 0 }),
      16384,
      { cache: cachePortable, budgetMs: 650, minSampleMs: 1, now: nagaPortable.now },
    );
    expect(r2.cached).toBe(true);
    expect(r2.stats.evaluations).toBe(0);
    expect(r2.stats.compileMs).toBe(65);
    expect(r2.config).toEqual({ workgroup: 64, items: 2, vec: 4 });
    expect(nagaPortable.stats().totalCompiled).toBe(compiledBeforeHit + 1);

    // 3. Apple vendor bias: {32, 2, 4} is evaluated first in chunk 1 and wins inside 650ms
    const nagaApple = makeSlowNagaDevice({
      compileMsPerPipeline: 65,
      adapterInfo: { vendor: "Apple", architecture: "common-3" },
      winner: { workgroup: 32, items: 2, vec: 4 },
    });
    const cacheApple = createTuneCache({ indexedDB: null, localStorage: null });
    const rApple = await tuneComputeKernel(
      nagaApple.device,
      NAGA_WGSL,
      FULL_GPU_SPACE,
      () => ({ id: 0 }),
      16384,
      { cache: cacheApple, budgetMs: 650, minSampleMs: 1, now: nagaApple.now },
    );
    expect(rApple.stats.completed).toBe(true);
    expect(rApple.stats.elapsedMs).toBeLessThanOrEqual(650);
    expect(rApple.config).toEqual({ workgroup: 32, items: 2, vec: 4 });
    // First non-baseline compiled config on Apple is {32, 2, 4}
    expect(nagaApple.stats().compiledOrder[1]).toEqual({ workgroup: 32, items: 2, vec: 4 });
  });

  test("recovers via warm-start priors in 0.62 polish gate when baseline compile consumes 38–62% of budget (200ms / 500ms)", async () => {
    const slowBaseline = makeSlowNagaDevice({
      compileMsPerPipeline: 200,
      adapterInfo: { vendor: "Apple", architecture: "common-3" },
      winner: { workgroup: 32, items: 2, vec: 4 },
    });
    const cache = createTuneCache({ indexedDB: null, localStorage: null });
    const res = await tuneComputeKernel(
      slowBaseline.device,
      NAGA_WGSL,
      FULL_GPU_SPACE,
      () => ({ id: 0 }),
      16384,
      { cache, budgetMs: 500, minSampleMs: 1, now: slowBaseline.now },
    );

    expect(res.stats.completed).toBe(true);
    expect(res.stats.aborted).toBe(false);
    expect(res.stats.elapsedMs).toBeLessThanOrEqual(500);
    // Warm-start #1 ({32, 2, 4}) is compiled right after baseline instead of an arbitrary axis neighbor
    expect(slowBaseline.stats().compiledOrder[1]).toEqual({ workgroup: 32, items: 2, vec: 4 });
    expect(res.config).toEqual({ workgroup: 32, items: 2, vec: 4 });

    const hit = await tuneComputeKernel(
      slowBaseline.device,
      NAGA_WGSL,
      FULL_GPU_SPACE,
      () => ({ id: 0 }),
      16384,
      { cache, budgetMs: 500, minSampleMs: 1, now: slowBaseline.now },
    );
    expect(hit.cached).toBe(true);
    expect(hit.config).toEqual({ workgroup: 32, items: 2, vec: 4 });
  });

  test("retains compile-cost estimate across timestamp-query fallback with slow compiles and leaks 0 resources", async () => {
    let clockMs = 0;
    let liveQs = 0;
    let liveBufs = 0;
    let maxBatchSize = 0;
    let activeInBatch = 0;

    const device: AutotuneGpuDeviceLike<
      { readonly code: string },
      NagaPipeline,
      { readonly id: number },
      { destroy(): void },
      { mapAsync(): Promise<void>; getMappedRange(): ArrayBuffer; unmap(): void; destroy(): void },
      { readonly dur: number }
    > = {
      features: new Set(["timestamp-query"]),
      limits: {
        maxComputeInvocationsPerWorkgroup: 256,
        maxComputeWorkgroupSizeX: 256,
        maxComputeWorkgroupsPerDimension: 65535,
      },
      adapterInfo: { vendor: "Intel", architecture: "xe" },
      createShaderModule: ({ code }) => ({ code }),
      async createComputePipelineAsync({ compute }) {
        activeInBatch += 1;
        if (activeInBatch > maxBatchSize) maxBatchSize = activeInBatch;
        await Promise.resolve();
        clockMs += 200;
        activeInBatch -= 1;
        return {
          wg: Number(/@workgroup_size\((\d+)\)/.exec(compute.module.code)?.[1] ?? 64),
          items: Number(/=\s*(\d+)u;/.exec(compute.module.code)?.[1] ?? 1),
          vec: compute.entryPoint.endsWith("_vec4") ? 4 : 1,
        };
      },
      createQuerySet() {
        liveQs += 1;
        return { destroy() { liveQs -= 1; } };
      },
      createBuffer() {
        liveBufs += 1;
        const backing = new ArrayBuffer(16);
        return {
          async mapAsync() {
            const u64 = new BigUint64Array(backing);
            u64[0] = 1000n;
            u64[1] = 1000n; // zero-delta triggers fallback to work-done
          },
          getMappedRange: () => backing,
          unmap() {},
          destroy() { liveBufs -= 1; },
        };
      },
      createCommandEncoder() {
        let pipe: NagaPipeline | null = null;
        let dispatches = 0;
        return {
          beginComputePass() {
            return {
              setPipeline(p) { pipe = p; },
              setBindGroup() {},
              dispatchWorkgroups() { dispatches += 1; },
              end() {},
            };
          },
          resolveQuerySet() {},
          copyBufferToBuffer() {},
          finish() {
            const isWin = pipe !== null && pipe.wg === 64 && pipe.items === 2 && pipe.vec === 4;
            return { dur: (isWin ? 0.16 : 0.65) * dispatches };
          },
        };
      },
      queue: {
        submit(cbs) { for (const cb of cbs) clockMs += cb.dur; },
        async onSubmittedWorkDone() {},
      },
    };

    const res = await tuneComputeKernel(device, NAGA_WGSL, FULL_GPU_SPACE, () => ({ id: 0 }), 16384, {
      cache: createTuneCache({ indexedDB: null, localStorage: null }),
      budgetMs: 650,
      minSampleMs: 1,
      now: () => clockMs,
    });
    expect(res.stats.timingMode).toBe("work-done");
    expect(res.stats.completed).toBe(true);
    expect(res.stats.elapsedMs).toBeLessThanOrEqual(650);
    expect(maxBatchSize).toBeLessThanOrEqual(3);
    expect(res.config).toEqual({ workgroup: 64, items: 2, vec: 4 });
    expect({ liveQs, liveBufs }).toEqual({ liveQs: 0, liveBufs: 0 });
  });

  test("scales chunk cap up to 12 when an 8-lane parallel compiler finishes multi-pipeline batches near baselineCompileMs", async () => {
    let clockMs = 0;
    const batchSizes: number[] = [];
    let pendingInWave = 0;
    let waveQueued = false;

    const parallelDevice: AutotuneGpuDeviceLike<
      { readonly code: string },
      NagaPipeline,
      { readonly id: number },
      { destroy(): void },
      { mapAsync(): Promise<void>; getMappedRange(): ArrayBuffer; unmap(): void; destroy(): void },
      { readonly dur: number }
    > = {
      limits: {
        maxComputeInvocationsPerWorkgroup: 256,
        maxComputeWorkgroupSizeX: 256,
        maxComputeWorkgroupsPerDimension: 65535,
      },
      adapterInfo: { vendor: "NVIDIA", architecture: "ada" },
      createShaderModule: ({ code }) => ({ code }),
      async createComputePipelineAsync({ compute }) {
        pendingInWave += 1;
        if (!waveQueued) {
          waveQueued = true;
          await Promise.resolve();
          const waveSize = pendingInWave;
          pendingInWave = 0;
          waveQueued = false;
          batchSizes.push(waveSize);
          // 8 parallel compiler lanes: 50ms per wave of up to 8 pipelines
          clockMs += Math.ceil(waveSize / 8) * 50;
        } else {
          await Promise.resolve();
        }
        return {
          wg: Number(/@workgroup_size\((\d+)\)/.exec(compute.module.code)?.[1] ?? 64),
          items: Number(/=\s*(\d+)u;/.exec(compute.module.code)?.[1] ?? 1),
          vec: compute.entryPoint.endsWith("_vec4") ? 4 : 1,
        };
      },
      createCommandEncoder() {
        let pipe: NagaPipeline | null = null;
        let dispatches = 0;
        return {
          beginComputePass() {
            return {
              setPipeline(p) { pipe = p; },
              setBindGroup() {},
              dispatchWorkgroups() { dispatches += 1; },
              end() {},
            };
          },
          finish() {
            const isWin = pipe !== null && pipe.wg === 128 && pipe.items === 4 && pipe.vec === 4;
            return { dur: (isWin ? 0.14 : 0.65) * dispatches };
          },
        };
      },
      queue: {
        submit(cbs) { for (const cb of cbs) clockMs += cb.dur; },
        async onSubmittedWorkDone() {},
      },
    };

    const res = await tuneComputeKernel(parallelDevice, NAGA_WGSL, FULL_GPU_SPACE, () => ({ id: 0 }), 16384, {
      cache: createTuneCache({ indexedDB: null, localStorage: null }),
      budgetMs: 650,
      minSampleMs: 1,
      now: () => clockMs,
    });
    expect(res.stats.completed).toBe(true);
    // Wave 0 = baseline (1), Wave 1 = conservative probe (<= 3), Wave 2+ scales up (>= 6, <= 12)
    expect(batchSizes[0]).toBe(1);
    expect(batchSizes[1]).toBeLessThanOrEqual(3);
    expect(Math.max(...batchSizes.slice(2))).toBeGreaterThanOrEqual(6);
    expect(Math.max(...batchSizes)).toBeLessThanOrEqual(12);
  });

  test("honors GPU custom warmStart and useBuiltinPriors: false", async () => {
    const dev = makeSlowNagaDevice({
      compileMsPerPipeline: 65,
      adapterInfo: { vendor: "Apple", architecture: "common-3" },
      winner: { workgroup: 256, items: 4, vec: 1 },
    });
    const res = await tuneComputeKernel(dev.device, NAGA_WGSL, FULL_GPU_SPACE, () => ({ id: 0 }), 16384, {
      cache: createTuneCache({ indexedDB: null, localStorage: null }),
      budgetMs: 650,
      minSampleMs: 1,
      now: dev.now,
      warmStart: [{ workgroup: 256, items: 4, vec: 1 }],
      useBuiltinPriors: false,
    });
    expect(res.stats.completed).toBe(true);
    expect(dev.stats().compiledOrder[1]).toEqual({ workgroup: 256, items: 4, vec: 1 });
    expect(res.config).toEqual({ workgroup: 256, items: 4, vec: 1 });
  });

  test("fails fast with RangeError on invalid static or dynamic maxPrepareBatchSize", async () => {
    const axes = [{ name: "x", values: [1, 2, 3, 4] }];
    for (const bad of [0, -1, 0.5, Number.NaN, Number.POSITIVE_INFINITY]) {
      await expect(
        searchOnlineFactored(axes, () => 1, { maxPrepareBatchSize: bad }),
      ).rejects.toThrow(RangeError);
    }
    for (const bad of [0, -2, 1.5, Number.NaN]) {
      await expect(
        searchOnlineFactored(axes, () => 1, { maxPrepareBatchSize: () => bad }),
      ).rejects.toThrow(RangeError);
    }
  });
});

describe("CPU warmStart ordering in tuneWasmProgram & searchOnlineFactored", () => {
  test("evaluates custom warmStart configs immediately after baseline before LHS seeds", async () => {
    const evalOrder: string[] = [];
    const memory = new WebAssembly.Memory({ initial: 1 });
    let curTile = 64;
    let curUnroll = 1;
    let clockMs = 0;

    const prog = {
      memory,
      setTuneConfig(_fn: string, tile: number, unroll: number) {
        curTile = tile;
        curUnroll = unroll;
      },
    };
    const space: HullCpuTuneSpace = {
      fnName: "advect",
      tiles: [64, 128, 256, 512, 1024, 2048],
      unrolls: [1, 2, 4],
      defaultTile: 64,
      defaultUnroll: 1,
      tileSetter: "set_tile",
      unrollSetter: "set_unroll",
      bitExact: true,
    };

    const res = await tuneWasmProgram(
      prog,
      [space],
      () => {
        const key = `${curTile}:${curUnroll}`;
        if (evalOrder[evalOrder.length - 1] !== key) evalOrder.push(key);
        clockMs += curTile === 128 && curUnroll === 2 ? 0.12 : 0.6;
      },
      {
        cache: createTuneCache({ indexedDB: null, localStorage: null }),
        buildHash: "cpu-warmstart-test",
        snapshotBytes: 128,
        budgetMs: 250,
        minSampleMs: 1,
        now: () => clockMs,
        warmStart: {
          advect: [
            { tile: 128, unroll: 2 },
            { tile: 512, unroll: 1 },
          ],
        },
        useBuiltinPriors: false,
      },
    );

    expect(res.kernels.advect?.completed).toBe(true);
    expect(res.kernels.advect?.tile).toBe(128);
    expect(res.kernels.advect?.unroll).toBe(2);
    // Baseline (64:1) first, followed immediately by custom warmStart order (128:2, 512:1)
    expect(evalOrder[0]).toBe("64:1");
    expect(evalOrder[1]).toBe("128:2");
    expect(evalOrder[2]).toBe("512:1");
  });
});
