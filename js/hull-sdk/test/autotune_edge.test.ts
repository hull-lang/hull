import { describe, expect, test } from "bun:test";
import {
  createTuneCache,
  detectTimerResolutionUs,
  searchOnlineFactored,
  tuneComputeKernel,
  tuneWasmProgram,
  type AutotuneGpuDeviceLike,
  type HullCpuTuneSpace,
  type HullGpuTuneSpace,
  type TuneCacheHandle,
} from "../src/index";

const WGSL_A = `const _hull_items_a: u32 = 1u; @compute @workgroup_size(64) fn main() {}`;
const WGSL_B = `const _hull_items_a: u32 = 1u; @compute @workgroup_size(64) fn main() { let x = 1u; }`;
const GPU_SPACE: HullGpuTuneSpace = {
  entryPoint: "main",
  itemsEntryPoint: "main_items",
  workgroups: [32, 64, 128],
  items: [1, 2],
  vecs: [1],
  defaultWorkgroup: 64,
  defaultItems: 1,
  defaultVec: 1,
  wgMarker: "@workgroup_size(64)",
  itemsMarker: "const _hull_items_a: u32 = 1u;",
  bitExact: true,
};

function makeFakeStorage(): Storage {
  const map = new Map<string, string>();
  return {
    get length() { return map.size; },
    clear() { map.clear(); },
    getItem(k) { return map.get(k) ?? null; },
    key(i) { return Array.from(map.keys())[i] ?? null; },
    removeItem(k) { map.delete(k); },
    setItem(k, v) { map.set(k, v); },
  };
}

describe("OnlineFactored correctness & regression guards", () => {
  test("prevents winner's curse: unconfirmed low-precision candidate cannot beat playoff baseline", async () => {
    const calls = new Map<number, number>();
    const res = await searchOnlineFactored(
      [{ name: "c", values: [0, 1, 2, 3, 4, 5, 6, 7] }],
      (_cfg, idx) => {
        const n = (calls.get(idx) ?? 0) + 1;
        calls.set(idx, n);
        if (idx === 0) return 1.0;
        // First read is optimistically noisy (0.8), true playoff cost is 1.5
        return n === 1 ? 0.8 : 1.5;
      },
      { playoffCount: 3, seedCount: 7, budgetMs: 500, minSampleMs: 1 },
    );
    expect(res.completed).toBe(true);
    expect(res.bestIndex).toBe(0);
    expect(res.speedup).toBe(1);
  });

  test("replays baseline first in playoff so cold JIT baseline never loses to slower warm candidate", async () => {
    const calls = new Map<number, number>();
    const res = await searchOnlineFactored(
      [{ name: "c", values: [0, 1, 2, 3] }],
      (_cfg, idx) => {
        const n = (calls.get(idx) ?? 0) + 1;
        calls.set(idx, n);
        if (idx === 0) return n === 1 ? 3.0 : 0.5; // Cold baseline 3.0 -> warm 0.5
        return 0.7;
      },
      { budgetMs: 500, minSampleMs: 1 },
    );
    expect(res.completed).toBe(true);
    expect(res.bestIndex).toBe(0);
    expect(res.baselineMs).toBeCloseTo(0.5, 4);
  });

  test("detectTimerResolutionUs catches coarse 16.7ms clock ticks without under-reporting", () => {
    let i = 0;
    const coarseNow = (): number => (i++ < 2 ? 0 : 16.7);
    expect(detectTimerResolutionUs(4, coarseNow)).toBeCloseTo(16700, 0);
  });

  test("budget exhaustion before playoff marks completed=false and avoids caching incomplete default", async () => {
    let clock = 0;
    const res = await searchOnlineFactored(
      [{ name: "c", values: [0, 1, 2, 3] }],
      () => {
        clock += 50;
        return 50;
      },
      { budgetMs: 10, minSampleMs: 1, now: () => clock },
    );
    expect(res.aborted).toBe(false);
    expect(res.completed).toBe(false);
    expect(res.bestIndex).toBe(0);
  });
});

describe("Wasm autotuner edge cases", () => {
  test("never rolls back live app writes during async cache.set, handles setTuneConfig + memory.grow + multi-kernel", async () => {
    const memory = new WebAssembly.Memory({ initial: 1, maximum: 2 });
    const view = new Uint8Array(memory.buffer, 0, 256);
    view.fill(7);
    const applied: Record<string, [number, number]> = { a: [16, 1], b: [16, 1] };
    const program = {
      memory,
      setTuneConfig(fnName: string, tile: number, unroll: number) {
        applied[fnName] = [tile, unroll];
      },
    };
    const spaces: HullCpuTuneSpace[] = [
      { fnName: "a", tiles: [16, 64], unrolls: [1, 4], defaultTile: 16, defaultUnroll: 1, tileSetter: "st", unrollSetter: "su", bitExact: true },
      { fnName: "b", tiles: [16, 64], unrolls: [1, 4], defaultTile: 16, defaultUnroll: 1, tileSetter: "st", unrollSetter: "su", bitExact: true },
    ];
    let grew = false;
    const baseCache = createTuneCache({ indexedDB: null, localStorage: null });
    const appWriteCache: TuneCacheHandle = {
      get backend() { return baseCache.backend; },
      get: (k) => baseCache.get(k),
      async set(k, v, ttl) {
        await Promise.resolve();
        // Simulate host stepping app state during async IndexedDB write
        new Uint8Array(memory.buffer, 0, 16).fill(99);
        await baseCache.set(k, v, ttl);
      },
      delete: (k) => baseCache.delete(k),
      clear: () => baseCache.clear(),
      invalidate: (f) => baseCache.invalidate(f),
      close: () => baseCache.close(),
    };

    let t = 0;
    const res = await tuneWasmProgram(
      program,
      spaces,
      (fn) => {
        if (!grew) {
          grew = true;
          memory.grow(1);
        }
        new Uint8Array(memory.buffer, 0, 16).fill(42);
        const [tile, unroll] = applied[fn] ?? [16, 1];
        t += tile === 64 && unroll === 4 ? 0.2 : 1.0;
      },
      { cache: appWriteCache, buildHash: "build-v1", snapshotBytes: 256, now: () => t, minSampleMs: 1 },
    );

    expect(res.kernels.a?.tile).toBe(64);
    expect(res.kernels.b?.tile).toBe(64);
    // Live app write (99) written during cache.set MUST survive!
    expect(new Uint8Array(memory.buffer, 0, 16)[0]).toBe(99);
    // Body-only buildHash edit invalidates cache cleanly
    const res2 = await tuneWasmProgram(
      program,
      spaces,
      (fn) => {
        const [tile, unroll] = applied[fn] ?? [16, 1];
        t += tile === 64 && unroll === 4 ? 0.2 : 1.0;
      },
      { cache: appWriteCache, buildHash: "build-v2", snapshotBytes: 256, now: () => t, minSampleMs: 1 },
    );
    expect(res2.kernels.a?.cached).toBe(false);
  });

  test("restores memory and default config when probe throws, rejects invalid defaults, accepts interface HullProgram", async () => {
    // Compiler-emitted interface has NO index signature — must typecheck directly!
    interface EmittedHullProgram {
      readonly memory: WebAssembly.Memory;
      readonly exports: Readonly<Record<string, unknown>>;
    }
    const checkInterfaceAssignability = (p: EmittedHullProgram, s: HullCpuTuneSpace) =>
      tuneWasmProgram(p, [s], () => {});
    expect(typeof checkInterfaceAssignability).toBe("function");

    const memory = new WebAssembly.Memory({ initial: 1 });
    new Uint8Array(memory.buffer, 0, 64).fill(11);
    let curTile = 16;
    let curUnroll = 1;
    const prog = {
      memory,
      setTuneConfig(_fn: string, t: number, u: number) { curTile = t; curUnroll = u; },
    };
    const badSpace: HullCpuTuneSpace = {
      fnName: "f", tiles: [32, 64], unrolls: [1, 2], defaultTile: 16, defaultUnroll: 1,
      tileSetter: "st", unrollSetter: "su", bitExact: true,
    };
    await expect(tuneWasmProgram(prog, [badSpace], () => {})).rejects.toThrow(/defaultTile/);

    const goodSpace: HullCpuTuneSpace = { ...badSpace, tiles: [16, 32], defaultTile: 16 };
    let probes = 0;
    await expect(
      tuneWasmProgram(
        prog,
        [goodSpace],
        () => {
          probes += 1;
          new Uint8Array(memory.buffer, 0, 64).fill(88);
          if (probes > 2) throw new Error("boom");
        },
        { snapshotBytes: 64, minSampleMs: 0.2 },
      ),
    ).rejects.toThrow("boom");
    expect(new Uint8Array(memory.buffer, 0, 64)[0]).toBe(11);
    expect(curTile).toBe(16);
    expect(curUnroll).toBe(1);
  });
});

describe("GPU autotuner resilience & cache isolation", () => {
  function makeResilientDevice(opts: {
    readonly failCompileWg?: number;
    readonly failValidationWg?: number;
    readonly maxWgPerDim?: number;
  }) {
    let clock = 0;
    let lastValidationErr: { readonly message: string } | null = null;
    const device: AutotuneGpuDeviceLike<
      { readonly code: string },
      { readonly wg: number; readonly items: number },
      { readonly id: number },
      { destroy(): void },
      { mapAsync(): Promise<void>; getMappedRange(): ArrayBuffer; unmap(): void; destroy(): void },
      { readonly dur: number; readonly err: { readonly message: string } | null }
    > = {
      limits: {
        maxComputeInvocationsPerWorkgroup: 256,
        maxComputeWorkgroupSizeX: 256,
        maxComputeWorkgroupsPerDimension: opts.maxWgPerDim ?? 65535,
      },
      createShaderModule: ({ code }) => ({ code }),
      async createComputePipelineAsync({ compute }) {
        const wg = Number(/@workgroup_size\((\d+)\)/.exec(compute.module.code)?.[1] ?? 64);
        const items = Number(/=\s*(\d+)u;/.exec(compute.module.code)?.[1] ?? 1);
        if (wg === opts.failCompileWg) throw new Error(`compile failed for wg=${wg}`);
        return { wg, items };
      },
      pushErrorScope() { lastValidationErr = null; },
      async popErrorScope() { return lastValidationErr; },
      createCommandEncoder() {
        let pipe: { readonly wg: number; readonly items: number } | null = null;
        let n = 0;
        return {
          beginComputePass() {
            return {
              setPipeline(p) { pipe = p; },
              setBindGroup() {},
              dispatchWorkgroups() { n += 1; },
              end() {},
            };
          },
          finish() {
            if (pipe && pipe.wg === opts.failValidationWg) {
              return { dur: 0.001, err: { message: "validation failed" } };
            }
            const ms = pipe?.wg === 128 ? 0.3 : 1.0;
            return { dur: ms * n, err: null };
          },
        };
      },
      queue: {
        submit(cbs) {
          for (const cb of cbs) {
            if (cb.err) lastValidationErr = cb.err;
            else clock += cb.dur;
          }
        },
        async onSubmittedWorkDone() {},
      },
    };
    return { device, now: () => clock };
  }

  test("skips oversized dispatches, failed candidate compiles, and validation-failed candidates; isolates WGSL cache keys", async () => {
    const cache = createTuneCache({ indexedDB: null, localStorage: null });
    // 3_000_000 elements: wg=32,items=1 needs 93,750 > 65,535 (infeasible), wg=64 needs 46,875 (valid)
    const { device, now } = makeResilientDevice({ failCompileWg: 32, failValidationWg: 128 });
    const rA = await tuneComputeKernel(device, WGSL_A, GPU_SPACE, () => ({ id: 0 }), 3_000_000, {
      cache, minSampleMs: 1, now,
    });
    // wg=128 was rejected by validation error scope despite 0.001ms wall time; default wg=64 must win!
    expect(rA.config.workgroup).toBe(64);

    // Different WGSL body with same entryPoint "main" must NOT hit cache from WGSL_A
    const { device: d2, now: now2 } = makeResilientDevice({});
    const rB = await tuneComputeKernel(d2, WGSL_B, GPU_SPACE, () => ({ id: 0 }), 3_000_000, {
      cache, minSampleMs: 1, now: now2,
    });
    expect(rB.cached).toBe(false);
    expect(rB.config.workgroup).toBe(128);

    // Default itself infeasible -> fail-closed RangeError
    const badDefault: HullGpuTuneSpace = { ...GPU_SPACE, defaultWorkgroup: 32 };
    await expect(
      tuneComputeKernel(d2, WGSL_A, badDefault, () => ({ id: 0 }), 3_000_000, { cache, now: now2 }),
    ).rejects.toThrow(/maxComputeWorkgroupsPerDimension/);

    // Cached config fails to compile -> deletes stale entry and retunes cleanly
    const { device: d3, now: now3 } = makeResilientDevice({ failCompileWg: 128 });
    const rRetuned = await tuneComputeKernel(d3, WGSL_B, GPU_SPACE, () => ({ id: 0 }), 3_000_000, {
      cache, minSampleMs: 1, now: now3,
    });
    expect(rRetuned.cached).toBe(false);
    expect(rRetuned.config.workgroup).toBe(64);

    // Invalid defaultWorkgroup (not in space) -> fail-closed RangeError
    await expect(
      tuneComputeKernel(d2, WGSL_A, { ...GPU_SPACE, defaultWorkgroup: 512 }, () => ({ id: 0 }), 4096, { cache, now: now2 }),
    ).rejects.toThrow(/defaultWorkgroup/);

    // Default validation error -> fail-closed throw (never resolves with baselineMs=0)
    const { device: dBadDefault, now: nowBad } = makeResilientDevice({ failValidationWg: 64 });
    await expect(
      tuneComputeKernel(dBadDefault, WGSL_A, GPU_SPACE, () => ({ id: 0 }), 4096, { cache: createTuneCache({ indexedDB: null, localStorage: null }), now: nowBad }),
    ).rejects.toThrow(/default kernel failed validation/);

    // Caller opts.dispatch callback exception propagates directly (not swallowed)
    await expect(
      tuneComputeKernel(d2, WGSL_A, GPU_SPACE, () => ({ id: 0 }), 4096, {
        cache: createTuneCache({ indexedDB: null, localStorage: null }),
        now: now2,
        dispatch() { throw new Error("caller-dispatch-boom"); },
      }),
    ).rejects.toThrow("caller-dispatch-boom");
  });
});

describe("localStorage corrupt-entry resilience & close()", () => {
  test("purges corrupt JSON entry without disabling localStorage for healthy keys", async () => {
    const ls = makeFakeStorage();
    ls.setItem("hull-autotune-v1:bad", "{corrupt-json");
    const cache = createTuneCache({ indexedDB: null, localStorage: ls });
    expect(cache.backend).toBe("localstorage");
    expect(await cache.get("bad")).toBeUndefined();
    expect(ls.getItem("hull-autotune-v1:bad")).toBeNull();
    expect(cache.backend).toBe("localstorage");
    await cache.set("good", { v: 1 });
    expect(await cache.get<{ v: number }>("good")).toEqual({ v: 1 });
    cache.close();
  });
});
