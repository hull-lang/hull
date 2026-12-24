import { describe, expect, test } from "bun:test";
import {
  createTuneCache,
  tuneComputeKernel,
  tuneWasmProgram,
  type AutotuneGpuDeviceLike,
  type HullCpuTuneSpace,
  type HullGpuTuneSpace,
} from "../src/index";

const WGSL = `const _hull_items_t: u32 = 1u;
@compute @workgroup_size(64) fn main() {}
@compute @workgroup_size(64) fn main_vec4() {}`;

const GPU_SPACE_24: HullGpuTuneSpace = {
  entryPoint: "main",
  itemsEntryPoint: "main_items",
  vec4EntryPoint: "main_vec4",
  workgroups: [32, 64, 128, 256],
  items: [1, 2, 4],
  vecs: [1, 4],
  defaultWorkgroup: 64,
  defaultItems: 1,
  defaultVec: 1,
  wgMarker: "@workgroup_size(64)",
  itemsMarker: "const _hull_items_t: u32 = 1u;",
  bitExact: true,
};

function makeCoarseClock(quantumMs: number) {
  let realMs = 0;
  return {
    advance(ms: number) {
      realMs += ms;
    },
    now(): number {
      realMs += 0.02;
      return Math.floor(realMs / quantumMs) * quantumMs;
    },
  };
}

function makeTimestampFallbackDevice(mode: "zero-delta" | "map-reject", clock: { advance(ms: number): void; now(): number }) {
  let liveQs = 0;
  let liveBufs = 0;
  const device: AutotuneGpuDeviceLike<
    { readonly code: string },
    { readonly wg: number; readonly items: number; readonly vec: 1 | 4 },
    { readonly id: number },
    { destroy(): void },
    { mapAsync(): Promise<void>; getMappedRange(): ArrayBuffer; unmap(): void; destroy(): void },
    { readonly dur: number }
  > = {
    features: new Set(["timestamp-query"]),
    limits: { maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupsPerDimension: 65535 },
    createShaderModule: ({ code }) => ({ code }),
    async createComputePipelineAsync({ compute }) {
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
          if (mode === "map-reject") throw new Error("mapAsync failed");
          // zero-delta: end === begin === 1000n
          const u64 = new BigUint64Array(backing);
          u64[0] = 1000n;
          u64[1] = 1000n;
        },
        getMappedRange: () => backing,
        unmap() {},
        destroy() { liveBufs -= 1; },
      };
    },
    createCommandEncoder() {
      let pipe: { readonly wg: number; readonly items: number; readonly vec: 1 | 4 } | null = null;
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
          const singleMs = pipe && pipe.wg === 128 && pipe.vec === 4 ? 0.12 : 0.45;
          return { dur: singleMs * dispatches };
        },
      };
    },
    queue: {
      submit(cbs) {
        for (const cb of cbs) clock.advance(cb.dur);
      },
      async onSubmittedWorkDone() {},
    },
  };
  return { device, leaks: () => ({ liveQs, liveBufs }) };
}

describe("1 ms browser clocks, multi-kernel budgets, and GPU timestamp fallback", () => {
  test("tuneWasmProgram completes and caches on 1 ms Safari/Firefox clock with default 350ms budget", async () => {
    const clock = makeCoarseClock(1.0);
    const memory = new WebAssembly.Memory({ initial: 1 });
    let tile = 16;
    let unroll = 1;
    const prog = { memory, setTuneConfig(_fn: string, t: number, u: number) { tile = t; unroll = u; } };
    const space: HullCpuTuneSpace = {
      fnName: "sim", tiles: [16, 32, 64], unrolls: [1, 2, 4],
      defaultTile: 16, defaultUnroll: 1, tileSetter: "st", unrollSetter: "su", bitExact: true,
    };
    const cache = createTuneCache({ indexedDB: null, localStorage: null });

    const r1 = await tuneWasmProgram(
      prog,
      [space],
      () => { clock.advance(tile === 64 && unroll === 4 ? 0.15 : 0.55); },
      { cache, buildHash: "coarse-1ms", snapshotBytes: 256, now: clock.now },
    );
    expect(r1.aborted).toBe(false);
    expect(r1.kernels.sim?.completed).toBe(true);
    expect(r1.kernels.sim?.tile).toBe(64);
    expect(r1.kernels.sim?.unroll).toBe(4);

    const r2 = await tuneWasmProgram(prog, [space], () => {}, {
      cache, buildHash: "coarse-1ms", snapshotBytes: 256, now: clock.now,
    });
    expect(r2.kernels.sim?.cached).toBe(true);
    expect(r2.kernels.sim?.evaluations).toBe(0);
  });

  test("tuneWasmProgram completes and caches all 8 kernels inside default 350ms budget", async () => {
    const clock = makeCoarseClock(0.1);
    const memory = new WebAssembly.Memory({ initial: 1 });
    const cfg: Record<string, [number, number]> = {};
    const prog = { memory, setTuneConfig(fn: string, t: number, u: number) { cfg[fn] = [t, u]; } };
    const spaces: HullCpuTuneSpace[] = Array.from({ length: 8 }, (_, i) => ({
      fnName: `k${i}`, tiles: [16, 64], unrolls: [1, 4],
      defaultTile: 16, defaultUnroll: 1, tileSetter: "st", unrollSetter: "su", bitExact: true,
    }));
    const cache = createTuneCache({ indexedDB: null, localStorage: null });

    const r1 = await tuneWasmProgram(
      prog,
      spaces,
      (fn) => {
        const [t, u] = cfg[fn] ?? [16, 1];
        clock.advance(t === 64 && u === 4 ? 0.08 : 0.32);
      },
      { cache, buildHash: "eight-kernels", snapshotBytes: 256, now: clock.now },
    );
    for (const s of spaces) {
      expect(r1.kernels[s.fnName]?.completed).toBe(true);
      expect(r1.kernels[s.fnName]?.tile).toBe(64);
    }
    const r2 = await tuneWasmProgram(prog, spaces, () => {}, {
      cache, buildHash: "eight-kernels", snapshotBytes: 256, now: clock.now,
    });
    for (const s of spaces) {
      expect(r2.kernels[s.fnName]?.cached).toBe(true);
      expect(r2.kernels[s.fnName]?.evaluations).toBe(0);
    }
  });

  test("tuneComputeKernel completes on 1 ms clock, restarts cleanly on zero-delta / mapAsync timestamp failures, and rejects invalid defaultItems/defaultVec", async () => {
    for (const mode of ["zero-delta", "map-reject"] as const) {
      const clock = makeCoarseClock(1.0);
      const { device, leaks } = makeTimestampFallbackDevice(mode, clock);
      const cache = createTuneCache({ indexedDB: null, localStorage: null });

      const r1 = await tuneComputeKernel(device, WGSL, GPU_SPACE_24, () => ({ id: 0 }), 8192, {
        cache, now: clock.now,
      });
      expect(r1.stats.aborted).toBe(false);
      expect(r1.stats.completed).toBe(true);
      expect(r1.stats.timingMode).toBe("work-done");
      expect(r1.config.workgroup).toBe(128);
      expect(r1.config.vec).toBe(4);
      expect(leaks()).toEqual({ liveQs: 0, liveBufs: 0 });

      const r2 = await tuneComputeKernel(device, WGSL, GPU_SPACE_24, () => ({ id: 0 }), 8192, {
        cache, now: clock.now,
      });
      expect(r2.cached).toBe(true);
      expect(r2.stats.evaluations).toBe(0);
      expect(r2.config).toEqual(r1.config);
    }

    const clock = makeCoarseClock(0.1);
    const { device } = makeTimestampFallbackDevice("zero-delta", clock);
    await expect(
      tuneComputeKernel(device, WGSL, { ...GPU_SPACE_24, defaultItems: 99 }, () => ({ id: 0 }), 4096, { now: clock.now }),
    ).rejects.toThrow(/defaultItems/);
    await expect(
      tuneComputeKernel(device, WGSL, { ...GPU_SPACE_24, vec4EntryPoint: undefined, defaultVec: 4 }, () => ({ id: 0 }), 4096, { now: clock.now }),
    ).rejects.toThrow(/defaultVec/);
  });

  test("slow kernels (10ms CPU, 10ms GPU, 8x3ms CPU) reserve playoff time, complete, and cache; coarse-clock noise never beats default", async () => {
    // 1. 10ms/call CPU kernel (3x3 space, default 350ms budget)
    const c1 = makeCoarseClock(0.1);
    const mem1 = new WebAssembly.Memory({ initial: 1 });
    let t1 = 16;
    let u1 = 1;
    const p1 = { memory: mem1, setTuneConfig(_fn: string, t: number, u: number) { t1 = t; u1 = u; } };
    const s1: HullCpuTuneSpace = {
      fnName: "slow", tiles: [16, 32, 64], unrolls: [1, 2, 4],
      defaultTile: 16, defaultUnroll: 1, tileSetter: "st", unrollSetter: "su", bitExact: true,
    };
    const cache1 = createTuneCache({ indexedDB: null, localStorage: null });
    const rSlowCpu = await tuneWasmProgram(
      p1, [s1], () => { c1.advance(t1 === 64 && u1 === 4 ? 6.0 : 10.0); },
      { cache: cache1, buildHash: "slow-10ms", snapshotBytes: 256, now: c1.now },
    );
    expect(rSlowCpu.kernels.slow?.completed).toBe(true);
    expect(rSlowCpu.kernels.slow?.tile).toBe(64);
    const rSlowCpuHit = await tuneWasmProgram(p1, [s1], () => {}, { cache: cache1, buildHash: "slow-10ms", snapshotBytes: 256, now: c1.now });
    expect(rSlowCpuHit.kernels.slow?.cached).toBe(true);

    // 2. 10ms/dispatch 24-config GPU kernel on default 500ms budget
    const c2 = makeCoarseClock(0.1);
    const slowGpuDevice: AutotuneGpuDeviceLike<
      { readonly code: string },
      { readonly wg: number; readonly vec: 1 | 4 },
      { readonly id: number },
      { destroy(): void },
      { mapAsync(): Promise<void>; getMappedRange(): ArrayBuffer; unmap(): void; destroy(): void },
      { readonly dur: number }
    > = {
      limits: { maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupSizeX: 256, maxComputeWorkgroupsPerDimension: 65535 },
      createShaderModule: ({ code }) => ({ code }),
      async createComputePipelineAsync({ compute }) {
        return {
          wg: Number(/@workgroup_size\((\d+)\)/.exec(compute.module.code)?.[1] ?? 64),
          vec: compute.entryPoint.endsWith("_vec4") ? 4 : 1,
        };
      },
      createCommandEncoder() {
        let pipe: { readonly wg: number; readonly vec: 1 | 4 } | null = null;
        let d = 0;
        return {
          beginComputePass() {
            return { setPipeline(p) { pipe = p; }, setBindGroup() {}, dispatchWorkgroups() { d += 1; }, end() {} };
          },
          finish() { return { dur: (pipe && pipe.wg === 128 && pipe.vec === 4 ? 5.0 : 10.0) * d }; },
        };
      },
      queue: { submit(cbs) { for (const cb of cbs) c2.advance(cb.dur); }, async onSubmittedWorkDone() {} },
    };
    const cache2 = createTuneCache({ indexedDB: null, localStorage: null });
    const rSlowGpu = await tuneComputeKernel(slowGpuDevice, WGSL, GPU_SPACE_24, () => ({ id: 0 }), 8192, { cache: cache2, now: c2.now });
    expect(rSlowGpu.stats.completed).toBe(true);
    const rSlowGpuHit = await tuneComputeKernel(slowGpuDevice, WGSL, GPU_SPACE_24, () => ({ id: 0 }), 8192, { cache: cache2, now: c2.now });
    expect(rSlowGpuHit.cached).toBe(true);

    // 3. 8 CPU kernels at 3ms/call inside default 350ms budget
    const c3 = makeCoarseClock(0.1);
    const cfg3: Record<string, [number, number]> = {};
    const p3 = { memory: mem1, setTuneConfig(fn: string, t: number, u: number) { cfg3[fn] = [t, u]; } };
    const s3: HullCpuTuneSpace[] = Array.from({ length: 8 }, (_, i) => ({
      fnName: `m${i}`, tiles: [16, 64], unrolls: [1, 4],
      defaultTile: 16, defaultUnroll: 1, tileSetter: "st", unrollSetter: "su", bitExact: true,
    }));
    const cache3 = createTuneCache({ indexedDB: null, localStorage: null });
    const r8 = await tuneWasmProgram(
      p3, s3, (fn) => { const [t] = cfg3[fn] ?? [16, 1]; c3.advance(t === 64 ? 1.5 : 3.0); },
      { cache: cache3, buildHash: "8x3ms", snapshotBytes: 256, now: c3.now },
    );
    for (const s of s3) expect(r8.kernels[s.fnName]?.completed).toBe(true);

    // 4. 8 kernels on 1ms coarse clock: 2.5ms default vs 2.6ms candidate swept over clock phases -> never caches noise!
    for (let phase = 0; phase < 10; phase++) {
      let realMs = phase * 0.1;
      const phasedNow = (): number => {
        realMs += 0.02;
        return Math.floor(realMs);
      };
      const cfg4: Record<string, [number, number]> = {};
      const p4 = { memory: mem1, setTuneConfig(fn: string, t: number, u: number) { cfg4[fn] = [t, u]; } };
      const rNoise = await tuneWasmProgram(
        p4, s3, (fn) => { const [t] = cfg4[fn] ?? [16, 1]; realMs += t === 64 ? 2.6 : 2.5; },
        { cache: createTuneCache({ indexedDB: null, localStorage: null }), buildHash: `8x1ms-p${phase}`, snapshotBytes: 256, now: phasedNow },
      );
      for (const s of s3) {
        expect(rNoise.kernels[s.fnName]?.completed).toBe(true);
        expect(rNoise.kernels[s.fnName]?.tile).toBe(16);
      }
    }
  });
});
