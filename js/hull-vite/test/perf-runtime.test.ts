import { afterEach, beforeEach, describe, expect, test } from "bun:test";
import { existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { formatCliHelp } from "../src/cli.ts";
import {
  computeFrameTimingStats,
  evaluatePerfGates,
  formatPerfHelp,
  formatPerfTable,
  pairedMedianComparison,
  parsePerfArgs,
  runPerfGate,
  type PerfGpuResourceCounters,
  type PerfSampleInput,
} from "../src/perf.ts";
import {
  createFixedStepLoop,
  createGpuPassTimer,
  installGpuLeakGuard,
} from "../src/runtime.ts";
import {
  buildWgslModuleDtsBody,
  buildWgslModuleJs,
  parseWgslCheckJson,
} from "../src/wgsl.ts";

// Compile-time check: real @webgpu/types GPUDevice & GPUCommandEncoder are directly assignable
// without any casts.
function _verifyRealWebGpuAssignability(device: GPUDevice, encoder: GPUCommandEncoder): void {
  const timer = createGpuPassTimer(device, ["shadow", "main"]);
  const rw: GPURenderPassTimestampWrites | undefined = timer.passWrites(0);
  const cw: GPUComputePassTimestampWrites | undefined = timer.passWrites(1);
  void rw;
  void cw;
  timer.resolve(encoder);
  device.queue.submit([encoder.finish()]);
  timer.poll();
  timer.dispose();

  const guard = installGpuLeakGuard(device);
  guard.resetFrameBaseline();
  guard.getDeltaSinceBaseline();
  guard.dispose();
}
void _verifyRealWebGpuAssignability;

describe("createGpuPassTimer", () => {
  test("zero-overhead no-op fallback when timestamp-query is unsupported", () => {
    let querySetsCreated = 0;
    let buffersCreated = 0;
    const mockDevice = {
      features: new Set<string>(),
      createQuerySet() {
        querySetsCreated += 1;
        return { destroy() {} };
      },
      createBuffer() {
        buffersCreated += 1;
        return {
          mapAsync: () => Promise.resolve(),
          getMappedRange: () => new ArrayBuffer(0),
          unmap() {},
          destroy() {},
        };
      },
    };

    const timer = createGpuPassTimer(mockDevice, ["shadow", "main"]);
    expect(timer.supported).toBe(false);
    expect(querySetsCreated).toBe(0);
    expect(buffersCreated).toBe(0);
    expect(timer.passWrites(0)).toBeUndefined();
    expect(timer.passWrites(1)).toBeUndefined();
    expect(timer.getPassUs()).toEqual({});

    timer.resolve({
      resolveQuerySet() {
        throw new Error("should not be called");
      },
      copyBufferToBuffer() {
        throw new Error("should not be called");
      },
    });
    expect(() => timer.poll()).toThrow(
      "createGpuPassTimer.poll() called before device.queue.submit() — call poll() AFTER queue.submit()",
    );
    timer.markSubmitted();
    timer.poll();
    timer.dispose();
  });

  test("double-buffered timestamp-query resolve, non-blocking poll, EMA smoothing, and idempotent dispose", async () => {
    interface MockQuerySet {
      readonly count: number;
      destroyed: number;
      destroy(): void;
    }
    interface MockBuffer {
      readonly label: string;
      readonly size: number;
      readonly usage: number;
      data: BigUint64Array;
      mapped: boolean;
      unmapCalls: number;
      destroyed: number;
      pendingResolve: (() => void) | null;
      mapAsync(mode: number): Promise<void>;
      getMappedRange(): ArrayBuffer;
      unmap(): void;
      destroy(): void;
    }

    const querySets: MockQuerySet[] = [];
    const buffers: MockBuffer[] = [];

    const mockDevice = {
      features: new Set<string>(["timestamp-query"]),
      createQuerySet(desc: { readonly type: "timestamp"; readonly count: number; readonly label?: string }): MockQuerySet {
        const qs: MockQuerySet = {
          count: desc.count,
          destroyed: 0,
          destroy() {
            qs.destroyed += 1;
          },
        };
        querySets.push(qs);
        return qs;
      },
      createBuffer(desc: { readonly size: number; readonly usage: number; readonly label?: string }): MockBuffer {
        const buf: MockBuffer = {
          label: desc.label ?? "",
          size: desc.size,
          usage: desc.usage,
          data: new BigUint64Array(desc.size / 8),
          mapped: false,
          unmapCalls: 0,
          destroyed: 0,
          pendingResolve: null,
          mapAsync(_mode: number) {
            if (buf.mapped) {
              return Promise.reject(new Error("buffer already mapped"));
            }
            buf.mapped = true;
            return new Promise<void>((res) => {
              buf.pendingResolve = res;
            });
          },
          getMappedRange() {
            const copy = new ArrayBuffer(buf.data.byteLength);
            new BigUint64Array(copy).set(buf.data);
            return copy;
          },
          unmap() {
            buf.mapped = false;
            buf.unmapCalls += 1;
          },
          destroy() {
            buf.destroyed += 1;
          },
        };
        buffers.push(buf);
        return buf;
      },
    };

    const timer = createGpuPassTimer(mockDevice, ["shadow", "main"]);
    expect(timer.supported).toBe(true);
    expect(querySets.length).toBe(1);
    expect(querySets[0]?.count).toBe(4);
    expect(buffers.length).toBe(3); // 1 resolve + 2 double-buffered readback

    // Preallocated zero-alloc timestampWrites objects
    const w0a = timer.passWrites(0);
    const w0b = timer.passWrites(0);
    const w1 = timer.passWrites(1);
    expect(w0a).toBe(w0b);
    expect(w0a?.beginningOfPassWriteIndex).toBe(0);
    expect(w0a?.endOfPassWriteIndex).toBe(1);
    expect(w1?.beginningOfPassWriteIndex).toBe(2);
    expect(w1?.endOfPassWriteIndex).toBe(3);
    expect(timer.passWrites(-1)).toBeUndefined();
    expect(timer.passWrites(2)).toBeUndefined();

    const copies: MockBuffer[] = [];
    const encoder = {
      resolveQuerySet() {},
      copyBufferToBuffer(
        _src: MockBuffer,
        _srcOff: number,
        dst: MockBuffer,
        _dstOff: number,
        _size?: number,
      ) {
        copies.push(dst);
      },
    };

    // Frame 1: resolves into read buffer 0, poll starts mapAsync (still in flight)
    const read0 = buffers[1];
    const read1 = buffers[2];
    expect(read0).toBeDefined();
    expect(read1).toBeDefined();
    if (!read0 || !read1) return;

    read0.data.set([1_000_000n, 1_450_000n, 2_000_000n, 2_250_000n]); // 450us, 250us
    timer.resolve(encoder);
    expect(copies.length).toBe(1);
    expect(copies[0]).toBe(read0);
    timer.markSubmitted();
    timer.poll();
    expect(read0.mapped).toBe(true);

    // Frame 2 while read0 is still mapping: resolves into read1 without stalling or throwing
    read1.data.set([3_000_000n, 3_950_000n, 4_000_000n, 4_750_000n]); // 950us, 750us
    timer.resolve(encoder);
    expect(copies.length).toBe(2);
    expect(copies[1]).toBe(read1);
    timer.markSubmitted();
    timer.poll();
    expect(read1.mapped).toBe(true);

    // Frame 3 while both buffers are mapping: skips copy cleanly
    timer.resolve(encoder);
    expect(copies.length).toBe(2);

    // Complete read0 async map
    read0.pendingResolve?.();
    await Promise.resolve();
    await Promise.resolve();

    expect(read0.mapped).toBe(false);
    expect(read0.unmapCalls).toBe(1);
    const snap1 = timer.getPassUs();
    expect(snap1.shadow).toBeCloseTo(450, 3);
    expect(snap1.main).toBeCloseTo(250, 3);
    expect(snap1.totalUs).toBeCloseTo(700, 3);

    // Complete read1 async map -> EMA smoothing (0.8 * old + 0.2 * new)
    read1.pendingResolve?.();
    await Promise.resolve();
    await Promise.resolve();

    expect(read1.mapped).toBe(false);
    const snap2 = timer.getPassUs();
    expect(snap2.shadow).toBeCloseTo(450 * 0.8 + 950 * 0.2, 3);
    expect(snap2.main).toBeCloseTo(250 * 0.8 + 750 * 0.2, 3);
    expect(snap2.totalUs).toBeCloseTo((450 * 0.8 + 950 * 0.2) + (250 * 0.8 + 750 * 0.2), 3);

    // Idempotent dispose destroys all GPU resources once
    timer.dispose();
    timer.dispose();
    expect(querySets[0]?.destroyed).toBe(1);
    expect(buffers[0]?.destroyed).toBe(1);
    expect(read0.destroyed).toBe(1);
    expect(read1.destroyed).toBe(1);
    expect(timer.passWrites(0)).toBeUndefined();
  });
});

describe("installGpuLeakGuard", () => {
  function makeMockDevice() {
    let rawTexCalls = 0;
    let rawBufCalls = 0;
    let rawBgCalls = 0;
    let rawRpCalls = 0;

    const device = {
      createTexture(_desc: { readonly label?: string }) {
        rawTexCalls += 1;
        return {
          destroyed: 0,
          destroy() {
            this.destroyed += 1;
          },
        };
      },
      createBuffer(_desc: { readonly size: number }) {
        rawBufCalls += 1;
        return {
          destroyed: 0,
          destroy() {
            this.destroyed += 1;
          },
        };
      },
      createBindGroup(_desc: { readonly label?: string }) {
        rawBgCalls += 1;
        return { id: rawBgCalls };
      },
      createCommandEncoder(_desc?: { readonly label?: string }) {
        return {
          beginRenderPass(_rpDesc: {
            readonly colorAttachments: readonly {
              readonly resolveTarget?: object | null;
              readonly storeOp?: string;
            }[];
          }) {
            rawRpCalls += 1;
            return { end() {} };
          },
        };
      },
    };
    return {
      device,
      getRawCounts: () => ({ rawTexCalls, rawBufCalls, rawBgCalls, rawRpCalls }),
    };
  }

  test("tracks texture/buffer leaks, idempotent destroy, bindGroup churn, MSAA storeOp violations, global hook, and clean dispose", () => {
    const { device } = makeMockDevice();
    const origTex = device.createTexture;
    const origBuf = device.createBuffer;
    const origBg = device.createBindGroup;
    const origEnc = device.createCommandEncoder;

    const guard = installGpuLeakGuard(device);
    expect(globalThis.__hullGpuLeakGuard).toBeDefined();

    // Warmup allocations
    const t1 = device.createTexture({ label: "albedo" });
    const t2 = device.createTexture({ label: "depth" });
    const b1 = device.createBuffer({ size: 256 });
    device.createBindGroup({ label: "scene" });
    t1.destroy();
    t1.destroy(); // double-destroy must not decrement twice!

    expect(guard.getStats()).toEqual({
      texturesCreated: 2,
      texturesDestroyed: 1,
      liveTextures: 1,
      buffersCreated: 1,
      buffersDestroyed: 0,
      liveBuffers: 1,
      bindGroupsCreated: 1,
      msaaStoreViolations: 0,
    });

    // Reset baseline after warmup
    guard.resetFrameBaseline();
    expect(guard.getDeltaSinceBaseline()).toEqual({
      texturesCreated: 0,
      texturesDestroyed: 0,
      liveTexturesDelta: 0,
      buffersCreated: 0,
      buffersDestroyed: 0,
      liveBuffersDelta: 0,
      bindGroupsCreated: 0,
      msaaStoreViolations: 0,
    });

    // Steady-state frame with 1 leaked texture, 1 buffer created+destroyed, 3 bindGroups, 1 MSAA store violation
    device.createTexture({ label: "leaked-rt" });
    const b2 = device.createBuffer({ size: 64 });
    b2.destroy();
    device.createBindGroup({ label: "frame-0" });
    device.createBindGroup({ label: "frame-1" });
    device.createBindGroup({ label: "frame-2" });

    const enc = device.createCommandEncoder();
    // Good MSAA pass (storeOp: "discard")
    enc.beginRenderPass({
      colorAttachments: [{ resolveTarget: {}, storeOp: "discard" }],
    });
    // Non-MSAA pass (no resolveTarget, storeOp: "store" is valid)
    enc.beginRenderPass({
      colorAttachments: [{ storeOp: "store" }],
    });
    // Bad MSAA pass (resolveTarget + storeOp: "store" -> TBDR tile flush!)
    enc.beginRenderPass({
      colorAttachments: [{ resolveTarget: {}, storeOp: "store" }],
    });

    expect(guard.getDeltaSinceBaseline()).toEqual({
      texturesCreated: 1,
      texturesDestroyed: 0,
      liveTexturesDelta: 1,
      buffersCreated: 1,
      buffersDestroyed: 1,
      liveBuffersDelta: 0,
      bindGroupsCreated: 3,
      msaaStoreViolations: 1,
    });
    expect(globalThis.__hullGpuLeakGuard?.getDeltaSinceBaseline().msaaStoreViolations).toBe(1);

    // Clean disposal restores exact original device methods and clears global
    t2.destroy();
    b1.destroy();
    guard.dispose();
    guard.dispose(); // idempotent

    expect(device.createTexture).toBe(origTex);
    expect(device.createBuffer).toBe(origBuf);
    expect(device.createBindGroup).toBe(origBg);
    expect(device.createCommandEncoder).toBe(origEnc);
    expect(globalThis.__hullGpuLeakGuard).toBeUndefined();

    // Post-dispose creations are not tracked
    const before = guard.getStats();
    device.createTexture({ label: "after-dispose" });
    expect(guard.getStats().texturesCreated).toBe(before.texturesCreated);
  });

  test("respects exposeGlobal: false", () => {
    const { device } = makeMockDevice();
    globalThis.__hullGpuLeakGuard = undefined;
    const guard = installGpuLeakGuard(device, { exposeGlobal: false });
    expect(globalThis.__hullGpuLeakGuard).toBeUndefined();
    guard.dispose();
  });
});

describe("createFixedStepLoop perf telemetry & driftRatio", () => {
  test("tracks zero-alloc rolling stats and detects both short-window and long-soak FPS drift leaks", () => {
    let steps = 0;
    const loop = createFixedStepLoop({
      hz: 60,
      step: () => {
        steps += 1;
      },
    });

    // Steady 120 Hz (8.33 ms/frame) for 60 frames
    let now = 100;
    loop.advance(now);
    for (let i = 0; i < 60; i++) {
      now += 8.33;
      loop.advance(now);
    }

    const steady = loop.getPerfStats();
    expect(steps).toBeGreaterThan(25);
    expect(steady.totalFrames).toBe(60);
    expect(steady.samples).toBe(60);
    expect(steady.p50Ms).toBeCloseTo(8.33, 1);
    expect(steady.p95Ms).toBeCloseTo(8.33, 1);
    expect(steady.driftRatio).toBeCloseTo(1, 2);

    // Reset and simulate a long soak leak (200 frames ramping from 4ms -> 10ms)
    loop.resetPerfStats();
    expect(loop.getPerfStats().totalFrames).toBe(0);

    for (let i = 0; i < 200; i++) {
      const dtMs = 4 + (i / 199) * 6;
      now += dtMs;
      loop.advance(now);
    }
    const leaked = loop.getPerfStats();
    expect(leaked.totalFrames).toBe(200);
    expect(leaked.samples).toBe(120);
    expect(leaked.earlyP50Ms).toBeGreaterThan(0);
    expect(leaked.p50Ms).toBeGreaterThan(leaked.earlyP50Ms);
    expect(leaked.driftRatio).toBeGreaterThan(1.2);
  });
});

describe("WGSL perf warnings & FRAG_COSTS reflection", () => {
  test("logs warning diagnostics via logger without failing build and exports FRAG_COSTS when present", () => {
    const warnings: string[] = [];
    const parsed = parseWgslCheckJson(
      {
        ok: true,
        entry_point_list: [{ name: "fs_ocean", stage: "fragment" }],
        binding_list: [{ name: "scene", group: 0, binding: 0, kind: "uniform" }],
        entry_point_bindings: [
          { entry_point: "fs_ocean", name: "scene", group: 0, binding: 0, kind: "uniform" },
        ],
        struct_list: [{ name: "Scene", size: 64, align: 16 }],
        tune_spaces: [],
        frag_costs: [
          { name: "fs_ocean", texture_samples: 18, loop_samples: 4, loop_mat_muls: 2 },
        ],
        diagnostics: [
          {
            code: "frag_tap_budget",
            severity: "warning",
            line: 42,
            col: 5,
            message: "fragment entry fs_ocean performs 18 texture samples (budget: 12)",
          },
          {
            code: "frag_loop_mat_mul",
            severity: "warning",
            line: 55,
            col: 9,
            message: "matrix multiplication inside fragment loop",
          },
        ],
      },
      "/app/src/ocean.wgsl",
      {
        exitStatus: 0,
        warn: (m) => warnings.push(m),
      },
    );

    expect(warnings.length).toBe(2);
    expect(warnings[0]).toContain("[hull-wgsl]");
    expect(warnings[0]).toContain("frag_tap_budget");
    expect(warnings[1]).toContain("frag_loop_mat_mul");
    expect(parsed.fragCosts.length).toBe(1);

    const processed = {
      code: "@fragment fn fs_ocean() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }",
      entryPoints: parsed.entryPoints,
      bindings: parsed.bindings,
      entryPointBindings: parsed.entryPointBindings,
      structs: parsed.structs,
      fragCosts: parsed.fragCosts,
      warnings: parsed.warnings,
      hullDeps: [],
    };

    const js = buildWgslModuleJs(processed);
    expect(js).toContain("export const FRAG_COSTS = Object.freeze(");
    expect(js).toContain('"fs_ocean":Object.freeze({"texture_samples":18,"loop_samples":4,"loop_mat_muls":2})');

    const dts = buildWgslModuleDtsBody(processed);
    expect(dts).toContain("export const FRAG_COSTS:");
    expect(dts).toContain('readonly "texture_samples": 18');
  });

  test("still throws on severity === err", () => {
    expect(() =>
      parseWgslCheckJson(
        {
          ok: false,
          diagnostics: [
            {
              code: "E_WGSL_RESERVED_WORD",
              severity: "err",
              line: 3,
              col: 1,
              message: "reserved word",
            },
          ],
        },
        "/app/src/bad.wgsl",
        { exitStatus: 1, warn: () => {} },
      ),
    ).toThrow("E_WGSL_RESERVED_WORD");
  });
});

describe("hull-vite perf CLI parser & fail-closed gate evaluator", () => {
  const zeroGpu: PerfGpuResourceCounters = {
    devicesCreated: 1,
    texturesCreated: 0,
    texturesDestroyed: 0,
    liveTexturesDelta: 0,
    buffersCreated: 0,
    buffersDestroyed: 0,
    liveBuffersDelta: 0,
    bindGroupsCreated: 0,
    msaaStoreViolations: 0,
  };

  function makeSample(overrides: Partial<PerfSampleInput> = {}): PerfSampleInput {
    return {
      deltasMs: Array.from({ length: 120 }, () => 6.2),
      gpuDelta: zeroGpu,
      heapBeforeBytes: 10_000_000,
      heapAfterBytes: 10_200_000,
      appPerf: null,
      consoleErrors: [],
      pageErrors: [],
      webgpuErrors: [],
      ...overrides,
    };
  }

  test("parsePerfArgs handles defaults, space/equals flags, and rejects bad options", () => {
    const def = parsePerfArgs([]);
    expect(def).toEqual({
      target: "dist/public",
      path: undefined,
      width: 1728,
      height: 1117,
      dpr: 2,
      budgetMs: 8.33,
      warmupSec: 1.5,
      soakSec: 5,
      maxDrift: 1.15,
      minDriftDeltaMs: 0.5,
      maxGpuLeak: 0,
      setupJs: undefined,
      json: false,
      help: false,
    });

    const custom = parsePerfArgs([
      "http://localhost:4173",
      "--width",
      "1920",
      "--height=1080",
      "--dpr",
      "1.5",
      "--budget-ms=16.67",
      "--warmup-sec=0.5",
      "--soak-sec",
      "10",
      "--max-drift=1.2",
      "--min-drift-ms=0",
      "--max-gpu-leak=2",
      "--setup-js",
      "window.__hullPerf?.()",
      "--json",
    ]);
    expect(custom.target).toBe("http://localhost:4173");
    expect(custom.width).toBe(1920);
    expect(custom.height).toBe(1080);
    expect(custom.dpr).toBe(1.5);
    expect(custom.budgetMs).toBe(16.67);
    expect(custom.warmupSec).toBe(0.5);
    expect(custom.soakSec).toBe(10);
    expect(custom.maxDrift).toBe(1.2);
    expect(custom.minDriftDeltaMs).toBe(0);
    expect(() => parsePerfArgs(["--min-drift-ms", "-1"])).toThrow("Invalid value");
    expect(custom.maxGpuLeak).toBe(2);
    expect(custom.setupJs).toBe("window.__hullPerf?.()");
    expect(custom.json).toBe(true);
    expect(parsePerfArgs(["dist/public", "--path", "/docs"]).path).toBe("/docs");
    expect(parsePerfArgs(["--path=/guide/?demo=1#scene"]).path).toBe("/guide/?demo=1#scene");
    for (const path of ["", "docs", "//example.org/", "/\\example.org", "https://example.org/"]) {
      expect(() => parsePerfArgs(["--path", path])).toThrow("Invalid --path");
    }

    expect(() => parsePerfArgs(["--bogus"])).toThrow("Unknown perf option");
    expect(() => parsePerfArgs(["--budget-ms", "-1"])).toThrow("Invalid value");
    expect(() => parsePerfArgs(["--width"])).toThrow("Missing value");
    expect(formatCliHelp()).toContain("hull-vite perf");
    expect(formatPerfHelp()).toContain("--budget-ms");
  });

  test("evaluatePerfGates passes clean 120 Hz soak and fails closed on every violation", () => {
    const thresholds = { budgetMs: 8.33, maxDrift: 1.15, maxGpuLeak: 0 };

    // 1. Clean pass
    const pass = evaluatePerfGates(makeSample(), thresholds);
    expect(pass.ok).toBe(true);
    expect(pass.failures).toEqual([]);
    expect(pass.timing.effFps).toBeGreaterThan(150);
    expect(pass.heapDeltaBytes).toBe(200_000);

    // 2. p95 > budgetMs
    const slow = evaluatePerfGates(
      makeSample({ deltasMs: Array.from({ length: 100 }, () => 11.4) }),
      thresholds,
    );
    expect(slow.ok).toBe(false);
    expect(slow.failures.some((f) => f.includes("Frame budget exceeded"))).toBe(true);

    // 3. FPS drift leak (early 4ms -> late 6ms = 1.5x > 1.15x, even while under 8.33ms budget!)
    const driftDeltas = [
      ...Array.from({ length: 60 }, () => 4.0),
      ...Array.from({ length: 60 }, () => 6.0),
    ];
    const drift = evaluatePerfGates(makeSample({ deltasMs: driftDeltas }), thresholds);
    expect(drift.ok).toBe(false);
    expect(drift.timing.driftRatio).toBeCloseTo(1.5, 2);
    expect(drift.failures.some((f) => f.includes("FPS drift leak"))).toBe(true);

    // 3b. Sub-millisecond DVFS/timer jitter on ultra-fast 550+ FPS shader (1.5ms -> 1.8ms, +0.3ms < 0.5ms floor)
    // must NOT false-fail on driftRatio, while a real +2.3ms leak (1.8ms -> 4.1ms) MUST fail closed.
    const tinyJitter = evaluatePerfGates(
      makeSample({
        deltasMs: [
          ...Array.from({ length: 60 }, () => 1.5),
          ...Array.from({ length: 60 }, () => 1.8),
        ],
      }),
      thresholds,
    );
    expect(tinyJitter.ok).toBe(true);
    expect(tinyJitter.timing.driftRatio).toBeCloseTo(1.2, 2);

    const strict = evaluatePerfGates(
      makeSample({ deltasMs: [0.6, 0.6, 0.7, 0.7] }),
      parsePerfArgs(["--min-drift-ms", "0"]),
    );
    expect(strict.ok).toBe(false);
    expect(strict.failures[0]).toContain("FPS drift leak");

    const fastLeak = evaluatePerfGates(
      makeSample({
        deltasMs: [
          ...Array.from({ length: 60 }, () => 1.8),
          ...Array.from({ length: 60 }, () => 4.1),
        ],
      }),
      thresholds,
    );
    expect(fastLeak.ok).toBe(false);
    expect(fastLeak.failures.some((f) => f.includes("FPS drift leak"))).toBe(true);

    // 4. GPU texture & buffer leak + bindGroup churn + MSAA store violation
    const gpuLeak = evaluatePerfGates(
      makeSample({
        gpuDelta: {
          ...zeroGpu,
          texturesCreated: 3,
          liveTexturesDelta: 2,
          buffersCreated: 4,
          liveBuffersDelta: 1,
          bindGroupsCreated: 360, // 3.0 / frame > 2
          msaaStoreViolations: 120,
        },
      }),
      thresholds,
    );
    expect(gpuLeak.ok).toBe(false);
    expect(gpuLeak.failures.some((f) => f.includes("GPU texture leak"))).toBe(true);
    expect(gpuLeak.failures.some((f) => f.includes("GPU buffer leak"))).toBe(true);
    expect(gpuLeak.failures.some((f) => f.includes("bindGroup churn"))).toBe(true);
    expect(gpuLeak.failures.some((f) => f.includes("MSAA TBDR storeOp violation"))).toBe(true);

    // 5. Console, page, and WebGPU validation errors
    const errs = evaluatePerfGates(
      makeSample({
        consoleErrors: ["Uncaught shader boom"],
        pageErrors: ["ReferenceError: x is not defined"],
        webgpuErrors: ["Validation error: buffer size mismatch"],
      }),
      thresholds,
    );
    expect(errs.ok).toBe(false);
    expect(errs.failures.length).toBe(3);

    // 6. Zero frames collected fails closed
    const noFrames = evaluatePerfGates(makeSample({ deltasMs: [] }), thresholds);
    expect(noFrames.ok).toBe(false);
    expect(computeFrameTimingStats([]).frames).toBe(0);

    // Format compact table output
    const table = formatPerfTable({
      ok: gpuLeak.ok,
      target: "dist/public",
      url: "http://127.0.0.1:12345/",
      viewport: { width: 1728, height: 1117, dpr: 2, physicalWidth: 3456, physicalHeight: 2234 },
      config: { budgetMs: 8.33, warmupSec: 1.5, soakSec: 5, maxDrift: 1.15, minDriftDeltaMs: 0.5, maxGpuLeak: 0 },
      timing: gpuLeak.timing,
      gpu: gpuLeak.gpu,
      heap: { beforeBytes: 10_000_000, afterBytes: 10_200_000, deltaBytes: 200_000 },
      appPerf: null,
      consoleErrors: [],
      pageErrors: [],
      webgpuErrors: [],
      failures: gpuLeak.failures,
    });
    expect(table).toContain("hull-vite perf [FAIL]");
    expect(table).toContain("3456x2234px");
    expect(table).toContain("min increase 0.5ms");
    expect(table).toContain("msaaStoreViolations=120");
  });

  test("computes and optionally gates Real-Time Factor (RTF) from simElapsedMs / appPerf telemetry", () => {
    const thresholds = { budgetMs: 8.33, maxDrift: 1.15, maxGpuLeak: 0 };

    // CLI parsing for --min-rtf
    expect(parsePerfArgs(["--min-rtf=0.95"]).minRtf).toBe(0.95);
    expect(parsePerfArgs(["--min-rtf", "1.0"]).minRtf).toBe(1.0);
    expect(() => parsePerfArgs(["--min-rtf", "0"])).toThrow("Invalid value");
    expect(() => parsePerfArgs(["--min-rtf", "-0.5"])).toThrow("Invalid value");
    expect(formatPerfHelp()).toContain("--min-rtf");

    // 100 frames * 8ms = 800ms wall time; 760ms sim time -> RTF = 0.95
    const deltas800ms = Array.from({ length: 100 }, () => 8.0);

    // Default (no minRtf): non-breaking when simElapsedMs is absent or RTF < 1
    const noSim = evaluatePerfGates(makeSample({ deltasMs: deltas800ms }), thresholds);
    expect(noSim.ok).toBe(true);
    expect(noSim.rtf).toBeNull();

    const fromAppPerf = evaluatePerfGates(
      makeSample({ deltasMs: deltas800ms, appPerf: { simElapsedMs: 760 } }),
      thresholds,
    );
    expect(fromAppPerf.ok).toBe(true);
    expect(fromAppPerf.rtf).toBeCloseTo(0.95, 5);

    const fromAppPerfSec = evaluatePerfGates(
      makeSample({ deltasMs: deltas800ms, appPerf: { simElapsedSec: 0.8 } }),
      { ...thresholds, minRtf: 0.99 },
    );
    expect(fromAppPerfSec.ok).toBe(true);
    expect(fromAppPerfSec.rtf).toBeCloseTo(1.0, 5);

    // Explicit simElapsedMs + wallElapsedMs gating
    const rtfFail = evaluatePerfGates(
      makeSample({ deltasMs: deltas800ms, simElapsedMs: 600, wallElapsedMs: 800 }),
      { ...thresholds, minRtf: 0.95 },
    );
    expect(rtfFail.ok).toBe(false);
    expect(rtfFail.rtf).toBeCloseTo(0.75, 5);
    expect(rtfFail.failures.some((f) => f.includes("Real-time factor below threshold"))).toBe(true);

    // Missing simElapsedMs with --min-rtf fails closed
    const missingSim = evaluatePerfGates(
      makeSample({ deltasMs: deltas800ms }),
      { ...thresholds, minRtf: 0.95 },
    );
    expect(missingSim.ok).toBe(false);
    expect(missingSim.failures.some((f) => f.includes("Real-time factor unavailable"))).toBe(true);

    // Table formatting includes RTF line when present
    const tableWithRtf = formatPerfTable({
      ok: true,
      target: "dist/public",
      url: "http://127.0.0.1:12345/",
      viewport: { width: 1728, height: 1117, dpr: 2, physicalWidth: 3456, physicalHeight: 2234 },
      config: {
        budgetMs: 8.33,
        warmupSec: 1.5,
        soakSec: 5,
        maxDrift: 1.15,
        minDriftDeltaMs: 0.5,
        maxGpuLeak: 0,
        minRtf: 0.95,
      },
      timing: fromAppPerf.timing,
      gpu: fromAppPerf.gpu,
      heap: { beforeBytes: null, afterBytes: null, deltaBytes: null },
      rtf: fromAppPerf.rtf,
      appPerf: { simElapsedMs: 760 },
      consoleErrors: [],
      pageErrors: [],
      webgpuErrors: [],
      failures: [],
    });
    expect(tableWithRtf).toContain("RTF      : 0.950x (min 0.950x)");
  });

  test("pairedMedianComparison detects faster, slower, and noisy/inconclusive counterbalanced A/B pairs", () => {
    // 1. Counterbalanced pairs with massive shared thermal drift (6ms <-> 12ms):
    //    candidate is consistently 0.5ms faster on every pair -> statistically faster!
    const baseThermal = [6.0, 12.0, 6.2, 11.8, 6.4, 12.2, 6.1, 11.9, 6.3, 12.1];
    const candFaster = baseThermal.map((v) => v - 0.5);
    const fastRes = pairedMedianComparison(baseThermal, candFaster);
    expect(fastRes.pairs).toBe(10);
    expect(fastRes.deltaMedianMs).toBeCloseTo(-0.5, 5);
    expect(fastRes.ciLowMs).toBeCloseTo(-0.5, 5);
    expect(fastRes.ciHighMs).toBeCloseTo(-0.5, 5);
    expect(fastRes.ratio).toBeLessThan(1);
    expect(fastRes.significant).toBe("faster");

    // 2. Significantly slower candidate
    const candSlower = baseThermal.map((v, i) => v + 0.8 + (i % 3) * 0.1);
    const slowRes = pairedMedianComparison(baseThermal, candSlower);
    expect(slowRes.pairs).toBe(10);
    expect(slowRes.deltaMedianMs).toBeGreaterThan(0.75);
    expect(slowRes.ciLowMs).toBeGreaterThan(0);
    expect(slowRes.ciHighMs).toBeGreaterThan(slowRes.ciLowMs);
    expect(slowRes.ratio).toBeGreaterThan(1);
    expect(slowRes.significant).toBe("slower");

    // 3. Noisy / alternating pairs -> 95% CI straddles 0 -> inconclusive
    const noisyBase = [8.0, 8.1, 7.9, 8.2, 8.0, 8.1, 7.8, 8.3, 8.0, 8.1, 7.9, 8.2];
    const noisyCand = [7.4, 8.7, 7.5, 8.6, 7.6, 8.5, 7.4, 8.8, 7.7, 8.4, 7.5, 8.6];
    const noisyRes = pairedMedianComparison(noisyBase, noisyCand);
    expect(noisyRes.pairs).toBe(12);
    expect(noisyRes.ciLowMs).toBeLessThan(0);
    expect(noisyRes.ciHighMs).toBeGreaterThan(0);
    expect(noisyRes.significant).toBe("inconclusive");

    // 4. Too few pairs (n = 5 < 6 minimum for exact two-sided 95% sign-test CI) -> inconclusive
    const tooSmall = pairedMedianComparison([10, 10, 10, 10, 10], [8, 8, 8, 8, 8]);
    expect(tooSmall.pairs).toBe(5);
    expect(tooSmall.deltaMedianMs).toBeCloseTo(-2, 5);
    expect(tooSmall.significant).toBe("inconclusive");

    // 5. Practical minEffectMs deadband suppresses sub-threshold improvements
    const deadband = pairedMedianComparison(baseThermal, candFaster, { minEffectMs: 0.6 });
    expect(deadband.significant).toBe("inconclusive");

    // 6. Empty / non-finite handling & invalid options
    expect(pairedMedianComparison([], []).significant).toBe("inconclusive");
    expect(pairedMedianComparison([Number.NaN, 10], [5, Number.POSITIVE_INFINITY]).pairs).toBe(0);
    expect(() => pairedMedianComparison([1], [1], { confidence: 1 })).toThrow(RangeError);
    expect(() => pairedMedianComparison([1], [1], { minEffectMs: -0.1 })).toThrow(RangeError);
  });
});

describe("runPerfGate browser cleanup (fake browser, never launches Chrome)", () => {
  const root = "/tmp/hull-vite-test-perf-cleanup";
  const tmpDir = join(root, "tmp");
  const pidFile = join(root, "pid");
  const saved = { CHROME_BIN: process.env.CHROME_BIN, TMPDIR: process.env.TMPDIR };

  beforeEach(() => {
    rmSync(root, { recursive: true, force: true });
    mkdirSync(tmpDir, { recursive: true });
    mkdirSync(join(root, "site"));
    writeFileSync(join(root, "site", "index.html"), "<!doctype html>");
    process.env.CHROME_BIN = join(root, "browser");
    process.env.TMPDIR = tmpDir;
  });

  afterEach(() => {
    if (existsSync(pidFile) && isAlive()) process.kill(Number(readFileSync(pidFile, "utf8")), "SIGKILL");
    for (const key of ["CHROME_BIN", "TMPDIR"] as const) {
      const value = saved[key];
      if (value === undefined) delete process.env[key];
      else process.env[key] = value;
    }
    rmSync(root, { recursive: true, force: true });
  });

  const isAlive = (): boolean => {
    try {
      process.kill(Number(readFileSync(pidFile, "utf8")), 0);
      return true;
    } catch {
      return false;
    }
  };
  const writeBrowser = (body: string, mode = 0o755): void => {
    writeFileSync(join(root, "browser"), `#!/bin/sh\necho $$ > ${pidFile}\n${body}\n`, { mode });
  };
  const run = () => runPerfGate(parsePerfArgs([join(root, "site")]));

  test("removes the profile dir when the browser exits early or cannot spawn", async () => {
    writeBrowser("exit 3");
    await expect(run()).rejects.toThrow("Chrome exited early (code 3)");
    expect(readdirSync(tmpDir)).toEqual([]);

    rmSync(join(root, "browser"));
    writeBrowser("exit 0", 0o644);
    await expect(run()).rejects.toThrow("EACCES");
    expect(readdirSync(tmpDir)).toEqual([]);
  });

  test("kills the browser and removes the profile dir when the DevTools endpoint fails", async () => {
    const server = Bun.serve({ port: 0, hostname: "127.0.0.1", fetch: () => new Response("not json") });
    writeBrowser(
      `echo "DevTools listening on ws://127.0.0.1:${server.port}/devtools/browser/x" >&2\nexec sleep 30`,
    );
    await expect(run()).rejects.toThrow();
    expect(isAlive()).toBe(false);
    expect(readdirSync(tmpDir)).toEqual([]);
    await server.stop(true);
  });

  test("drains browser stdout, survives a malformed URL, and rejects when the browser dies mid-load", async () => {
    let malformedStatus = 0;
    const server = Bun.serve({
      port: 0,
      hostname: "127.0.0.1",
      fetch(req, srv) {
        if (srv.upgrade(req)) return undefined;
        return Response.json([
          { type: "page", webSocketDebuggerUrl: `ws://127.0.0.1:${srv.port}/page` },
        ]);
      },
      websocket: {
        async message(ws, raw) {
          const msg = JSON.parse(String(raw));
          ws.send(JSON.stringify({ id: msg.id, result: {} }));
          if (msg.method !== "Page.navigate") return;
          malformedStatus = (await fetch(`${msg.params.url}%zz`)).status;
          ws.close();
        },
      },
    });
    writeBrowser(
      `head -c 1000000 /dev/zero\necho "DevTools listening on ws://127.0.0.1:${server.port}/devtools/browser/x" >&2\nexec sleep 30`,
    );
    await expect(run()).rejects.toThrow("CDP WebSocket closed");
    expect(malformedStatus).toBe(400);
    expect(isAlive()).toBe(false);
    expect(readdirSync(tmpDir)).toEqual([]);
    await server.stop(true);
  });
});
