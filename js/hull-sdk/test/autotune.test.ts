import { describe, expect, test } from "bun:test";
import {
  buildTuneCacheKey,
  createTuneCache,
  detectEnvSignature,
  detectTimerResolutionUs,
  fitRidge,
  measureAdaptiveMs,
  searchOnlineFactored,
  tuneWasmProgram,
  type HullCpuTuneSpace,
  type TuneAxis,
} from "../src/index";

function uleb(v: number): number[] {
  const out: number[] = [];
  let x = v >>> 0;
  do {
    let b = x & 0x7f;
    x >>>= 7;
    if (x !== 0) b |= 0x80;
    out.push(b);
  } while (x !== 0);
  return out;
}

function sleb(v: number): number[] {
  const out: number[] = [];
  let x = v | 0;
  while (true) {
    let b = x & 0x7f;
    x >>= 7;
    const done = (x === 0 && (b & 0x40) === 0) || (x === -1 && (b & 0x40) !== 0);
    if (!done) b |= 0x80;
    out.push(b);
    if (done) return out;
  }
}

function section(id: number, body: readonly number[]): number[] {
  return [id, ...uleb(body.length), ...body];
}

function strBytes(s: string): number[] {
  const b = Array.from(new TextEncoder().encode(s));
  return [...uleb(b.length), ...b];
}

/** Builds a real Wasm module with memory, globals (tile, unroll), setters, getters, and stateful step(). */
function buildRealTunableWasm(): Uint8Array {
  const types = section(1, [3, 0x60, 1, 0x7f, 0, 0x60, 0, 0, 0x60, 0, 1, 0x7f]);
  const funcs = section(3, [5, 0, 0, 1, 2, 2]);
  const mem = section(5, [1, 0x00, 1]);
  const globals = section(6, [2, 0x7f, 1, 0x41, ...sleb(16), 0x0b, 0x7f, 1, 0x41, ...sleb(1), 0x0b]);
  const exportsSec = section(7, [
    6,
    ...strBytes("memory"), 0x02, 0,
    ...strBytes("set_tile"), 0x00, 0,
    ...strBytes("set_unroll"), 0x00, 1,
    ...strBytes("step"), 0x00, 2,
    ...strBytes("get_tile"), 0x00, 3,
    ...strBytes("get_unroll"), 0x00, 4,
  ]);
  const body = (locals: number[], ops: number[]): number[] => {
    const raw = [...locals, ...ops, 0x0b];
    return [...uleb(raw.length), ...raw];
  };
  const stepBody = body(
    [1, 2, 0x7f],
    [
      0x41, 0, 0x41, 0, 0x28, 2, 0, 0x23, 0, 0x6a, 0x23, 1, 0x6a, 0x41, 1, 0x6a, 0x36, 2, 0,
      0x41, 4, 0x41, 4, 0x28, 2, 0, 0x41, 0xda, 0xb4, 0xe9, 0xd2, 0x05, 0x73, 0x36, 2, 0,
      0x23, 0, 0x41, ...sleb(64), 0x46, 0x04, 0x7f, 0x41, ...sleb(40), 0x05, 0x41, ...sleb(400), 0x0b,
      0x23, 1, 0x41, ...sleb(4), 0x46, 0x04, 0x7f, 0x41, ...sleb(40), 0x05, 0x41, ...sleb(360), 0x0b,
      0x6a, 0x21, 1, 0x41, 0, 0x21, 0, 0x03, 0x40,
      0x41, 8, 0x41, 8, 0x28, 2, 0, 0x20, 0, 0x6a, 0x36, 2, 0,
      0x20, 0, 0x41, 1, 0x6a, 0x22, 0, 0x20, 1, 0x49, 0x0d, 0, 0x0b,
    ],
  );
  const code = section(10, [
    5,
    ...body([0], [0x20, 0, 0x24, 0]),
    ...body([0], [0x20, 0, 0x24, 1]),
    ...stepBody,
    ...body([0], [0x23, 0]),
    ...body([0], [0x23, 1]),
  ]);
  return new Uint8Array([0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00, ...types, ...funcs, ...mem, ...globals, ...exportsSec, ...code]);
}

function makeSeededRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4_294_967_296;
  };
}

describe("fitRidge & timer utilities", () => {
  test("solves exact ridge regression in primal (n > p) and dual (n < p) regimes", () => {
    const X = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1], [2, -1, 3]];
    const w = fitRidge(X, [2, -3, 0.5, -0.5, 8.5], 1e-8);
    expect(w[0]).toBeCloseTo(2, 4);
    expect(w[1]).toBeCloseTo(-3, 4);
    expect(w[2]).toBeCloseTo(0.5, 4);

    const w2 = fitRidge([[1, 1, 0, 0], [0, 0, 1, 1]], [2, 4], 1e-6);
    expect(w2[0]).toBeCloseTo(1, 4);
    expect(w2[1]).toBeCloseTo(1, 4);
    expect(w2[2]).toBeCloseTo(2, 4);
    expect(w2[3]).toBeCloseTo(2, 4);
  });

  test("handles singular, rank-deficient, zero-lambda, and non-finite inputs with zero NaN/Inf", () => {
    const wZero = fitRidge([[1, 1, 0], [2, 2, 0], [3, 3, 0]], [2, 4, 6], 0);
    for (const v of wZero) expect(Number.isFinite(v)).toBe(true);
    expect((wZero[0] ?? 0) + (wZero[1] ?? 0)).toBeCloseTo(2, 3);

    const wNonFinite = fitRidge([[1, NaN], [2, 3]], [1, Infinity], 0.1);
    for (const v of wNonFinite) expect(Number.isFinite(v)).toBe(true);
    expect(fitRidge([], []).length).toBe(0);
    expect(() => fitRidge([[1]], [1, 2])).toThrow();
  });

  test("detectTimerResolutionUs & measureAdaptiveMs adapt to 100us Spectre quantization", () => {
    let realMs = 0;
    const quantizedNow = (): number => {
      realMs += 0.01;
      return Math.floor(realMs * 10) / 10;
    };
    expect(detectTimerResolutionUs(4, quantizedNow)).toBeCloseTo(100, 1);

    let t = 0;
    const perCall = measureAdaptiveMs(() => { t += 0.025; }, 2.5, 1, () => Math.floor(t * 10) / 10);
    expect(perCall).toBeGreaterThan(0.02);
    expect(perCall).toBeLessThan(0.032);
  });
});

describe("searchOnlineFactored (1,024-config multi-hardware benchmark)", () => {
  test("achieves < 1.05x mean slowdown and >= 85% within 5% of optimal under 100us quantization inside 250ms", async () => {
    const axes: readonly TuneAxis[] = [
      { name: "wg", values: [32, 64, 128, 256] },
      { name: "items", values: [1, 2, 4, 8] },
      { name: "tile", values: [16, 32, 64, 128] },
      { name: "unroll", values: [1, 2, 4, 8] },
      { name: "vec", values: [1, 2, 4, 8] },
    ]; // 4^5 = 1,024 configs
    const profiles = 24;
    let totalSlowdown = 0;
    let within5Pct = 0;

    for (let p = 0; p < profiles; p++) {
      const rng = makeSeededRng(0x13579bdf + p * 7919);
      const main: number[][] = axes.map((a) => a.values.map(() => (rng() - 0.5) * 0.9));
      const pair01 = Array.from({ length: 16 }, () => (rng() - 0.5) * 0.45);
      const pair23 = Array.from({ length: 16 }, () => (rng() - 0.5) * 0.45);
      const trueMs = new Float64Array(1024);
      let optMs = Infinity;
      for (let idx = 0; idx < 1024; idx++) {
        const c4 = idx & 3;
        const c3 = (idx >> 2) & 3;
        const c2 = (idx >> 4) & 3;
        const c1 = (idx >> 6) & 3;
        const c0 = (idx >> 8) & 3;
        const logVal =
          (main[0]?.[c0] ?? 0) +
          (main[1]?.[c1] ?? 0) +
          (main[2]?.[c2] ?? 0) +
          (main[3]?.[c3] ?? 0) +
          (main[4]?.[c4] ?? 0) +
          (pair01[c0 * 4 + c1] ?? 0) +
          (pair23[c2 * 4 + c3] ?? 0);
        const ms = 0.25 * Math.exp(logVal);
        trueMs[idx] = ms;
        if (ms < optMs) optMs = ms;
      }

      const noiseRng = makeSeededRng(0x2468ace1 + p * 3571);
      let simClockMs = 0;
      const res = await searchOnlineFactored(
        axes,
        (_cfg, idx, sampleMs) => {
          const exact = trueMs[idx] ?? 1;
          const iters = Math.max(1, Math.ceil(sampleMs / exact));
          const spike = noiseRng() < 0.04 ? 4.5 : 1; // occasional >3x outlier spike
          const jitter = 1 + (noiseRng() - 0.5) * 0.04;
          const totalRaw = exact * iters * jitter * spike;
          // 100 us Spectre quantization on the measured batch
          const quantizedBatch = Math.max(0.1, Math.round(totalRaw * 10) / 10);
          simClockMs += quantizedBatch;
          return quantizedBatch / iters;
        },
        { budgetMs: 250, minSampleMs: 1.5, seed: 42 + p, now: () => simClockMs },
      );

      expect(res.aborted).toBe(false);
      expect(res.completed).toBe(true);
      expect(res.bestMs).toBeLessThanOrEqual(res.baselineMs);
      expect(res.elapsedMs).toBeLessThanOrEqual(260);
      const chosenTrue = trueMs[res.bestIndex] ?? Infinity;
      const slowdown = chosenTrue / optMs;
      totalSlowdown += slowdown;
      if (slowdown <= 1.05) within5Pct += 1;
    }

    const meanSlowdown = totalSlowdown / profiles;
    const hitRate = within5Pct / profiles;
    expect(meanSlowdown).toBeLessThan(1.05);
    expect(hitRate).toBeGreaterThanOrEqual(0.85);
  });

  test("aborts gracefully when shouldAbort triggers", async () => {
    let calls = 0;
    const res = await searchOnlineFactored([{ name: "x", values: [1, 2, 3, 4] }], () => { calls += 1; return 1.0; }, { shouldAbort: () => calls >= 1 });
    expect(res.aborted).toBe(true);
    expect(res.bestIndex).toBe(0);
    expect(calls).toBe(1);
  });
});

describe("createTuneCache & key helpers", () => {
  test("supports memory fallback, TTL expiry, delete, invalidate, and zero-PII env signatures", async () => {
    let fakeTime = 1_000_000;
    const cache = createTuneCache({
      indexedDB: null,
      localStorage: null,
      ttlMs: 5000,
      now: () => fakeTime,
    });
    expect(cache.backend).toBe("memory");

    const k1 = buildTuneCacheKey({ hullVersion: "0.9.0", layoutHash: "abc|123", kernelName: "wasm:step", envSignature: detectEnvSignature({ vendor: "Apple Inc.", architecture: "Metal-3", device: "SECRET-SERIAL" }) });
    const k2 = buildTuneCacheKey({ hullVersion: "0.9.0", layoutHash: "abc|123", kernelName: "gpu:sim", envSignature: detectEnvSignature(null) });
    expect(k1).not.toContain("SECRET-SERIAL");
    expect(k1).toContain("apple-inc");
    expect(k1).toContain("metal-3");

    await cache.set(k1, { tile: 64, unroll: 4 });
    await cache.set(k2, { workgroup: 128 });
    expect(await cache.get<{ tile: number; unroll: number }>(k1)).toEqual({ tile: 64, unroll: 4 });

    fakeTime += 5001;
    expect(await cache.get(k1)).toBeUndefined();

    await cache.set("prefix:a", 1);
    await cache.set("prefix:b", 2);
    await cache.set("other:c", 3);
    expect(await cache.invalidate("prefix:")).toBe(2);
    expect(await cache.get<number>("other:c")).toBe(3);
    await cache.clear();
    expect(await cache.get<number>("other:c")).toBeUndefined();
  });

  test("falls back safely when IndexedDB and localStorage throw SecurityError", async () => {
    const brokenIdb = {
      open(): IDBOpenDBRequest {
        throw new Error("SecurityError: private mode");
      },
    } as Pick<IDBFactory, "open">;
    const brokenLs = {
      length: 0,
      clear() { throw new Error("QuotaExceededError"); },
      getItem() { throw new Error("SecurityError"); },
      key() { return null; },
      removeItem() { throw new Error("SecurityError"); },
      setItem() { throw new Error("QuotaExceededError"); },
    } satisfies Storage;

    const cache = createTuneCache({
      indexedDB: brokenIdb as IDBFactory,
      localStorage: brokenLs,
    });
    await cache.set("k", { ok: true });
    expect(cache.backend).toBe("memory");
    expect(await cache.get<{ ok: boolean }>("k")).toEqual({ ok: true });
  });
});

describe("tuneWasmProgram (real Wasm binary)", () => {
  test("preserves memory bit-for-bit, selects faster config, hits cache, and respects abort", async () => {
    const mod = await WebAssembly.compile(buildRealTunableWasm());
    const inst = await WebAssembly.instantiate(mod);
    const exportsObj = inst.exports;
    const memory = exportsObj.memory as WebAssembly.Memory;
    const stepFn = exportsObj.step as () => void;
    const getTile = exportsObj.get_tile as () => number;
    const getUnroll = exportsObj.get_unroll as () => number;

    // Seed linear memory with known pattern to verify bit-exact zero corruption
    const view = new Uint8Array(memory.buffer, 0, 4096);
    for (let i = 0; i < view.length; i++) view[i] = (i * 37 + 13) & 0xff;
    const before = view.slice();

    const space: HullCpuTuneSpace = {
      fnName: "step", tiles: [16, 32, 64], unrolls: [1, 2, 4],
      defaultTile: 16, defaultUnroll: 1, tileSetter: "set_tile", unrollSetter: "set_unroll", bitExact: true,
    };
    const program = { memory, layout: { totalBytes: 4096, layoutHash: "real-wasm-v1" }, exports: exportsObj };
    const cache = createTuneCache({ indexedDB: null, localStorage: null });

    const first = await tuneWasmProgram(program, [space], () => stepFn(), {
      cache,
      budgetMs: 300,
      minSampleMs: 1.5,
    });
    expect(first.aborted).toBe(false);
    const kRes = first.kernels.step;
    expect(kRes?.cached).toBe(false);
    expect(kRes?.evaluations).toBeGreaterThan(0);
    expect(kRes?.tile).toBe(64);
    expect(kRes?.unroll).toBe(4);
    expect(getTile()).toBe(64);
    expect(getUnroll()).toBe(4);
    expect(Buffer.compare(Buffer.from(new Uint8Array(memory.buffer, 0, 4096)), Buffer.from(before))).toBe(0);

    (exportsObj.set_tile as (v: number) => void)(16);
    (exportsObj.set_unroll as (v: number) => void)(1);
    const second = await tuneWasmProgram(program, [space], () => stepFn(), { cache });
    expect(second.kernels.step?.cached).toBe(true);
    expect(second.kernels.step?.evaluations).toBe(0);
    expect(getTile()).toBe(64);
    expect(getUnroll()).toBe(4);

    const aborted = await tuneWasmProgram(program, [space], () => stepFn(), {
      cache: createTuneCache({ indexedDB: null, localStorage: null }),
      shouldAbort: () => true,
    });
    expect(aborted.aborted).toBe(true);
    expect(aborted.kernels.step?.tile).toBe(16);
    expect(aborted.kernels.step?.unroll).toBe(1);
    expect(getTile()).toBe(16);
    expect(getUnroll()).toBe(1);
    expect(Buffer.compare(Buffer.from(new Uint8Array(memory.buffer, 0, 4096)), Buffer.from(before))).toBe(0);
  });
});
