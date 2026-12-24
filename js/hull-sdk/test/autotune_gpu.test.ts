import { describe, expect, test } from "bun:test";
import { existsSync } from "node:fs";
import { resolve } from "node:path";
import {
  createTuneCache,
  specializeComputeWgsl,
  tuneComputeKernel,
  type AutotuneCommandEncoderLike,
  type AutotuneGpuDeviceLike,
  type HullGpuTuneSpace,
} from "../src/index";

const SAMPLE_WGSL = `
@group(0) @binding(0) var<storage, read_write> data: array<f32>;
const _hull_items_step2: u32 = 1u;

@compute @workgroup_size(64)
fn step_main(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x < arrayLength(&data)) { data[gid.x] = data[gid.x] * 1.0001 + 0.0001; }
}
@compute @workgroup_size(64)
fn step_main_items(@builtin(global_invocation_id) gid: vec3<u32>) {
  let base = gid.x * _hull_items_step2;
  for (var k: u32 = 0u; k < _hull_items_step2; k = k + 1u) {
    let idx = base + k;
    if (idx < arrayLength(&data)) { data[idx] = data[idx] * 1.0001 + 0.0001; }
  }
}

@compute @workgroup_size(64)
fn step_main_vec4(@builtin(global_invocation_id) gid: vec3<u32>) {
  let base = gid.x * _hull_items_step2 * 4u;
  for (var k: u32 = 0u; k < _hull_items_step2 * 4u; k = k + 1u) {
    let idx = base + k;
    if (idx < arrayLength(&data)) {
      data[idx] = data[idx] * 1.0001 + 0.0001;
    }
  }
}
`;

const BASE_SPACE: HullGpuTuneSpace = {
  entryPoint: "step_main", itemsEntryPoint: "step_main_items", vec4EntryPoint: "step_main_vec4",
  workgroups: [32, 64, 128, 256], items: [1, 2, 4], vecs: [1, 4],
  defaultWorkgroup: 64, defaultItems: 1, defaultVec: 1,
  wgMarker: "@workgroup_size(64)", itemsMarker: "const _hull_items_step2: u32 = 1u;", bitExact: true,
};

interface MockPipeline {
  readonly code: string; readonly entryPoint: string; readonly wg: number; readonly items: number; readonly vec: 1 | 4;
}

function createMockGpuDevice(opts: {
  readonly supportTimestamp?: boolean;
  readonly scoreMs: (p: MockPipeline) => number;
}) {
  let activeCompiles = 0;
  let maxConcurrentCompiles = 0;
  let compiledCount = 0;
  let createdQuerySets = 0;
  let destroyedQuerySets = 0;
  let createdBuffers = 0;
  let destroyedBuffers = 0;
  let simClockMs = 0;
  let gpuClockNs = 1_000_000n;

  interface MockQuerySet {
    readonly stamps: BigUint64Array;
    destroy(): void;
  }
  interface MockBuffer {
    readonly bytes: Uint8Array;
    mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
    getMappedRange(offset?: number, size?: number): ArrayBuffer;
    unmap(): void;
    destroy(): void;
  }
  interface RecordedPass {
    pipeline: MockPipeline | null;
    dispatches: number;
    readonly tsWrites?: {
      readonly querySet: MockQuerySet;
      readonly beginningOfPassWriteIndex: number;
      readonly endOfPassWriteIndex: number;
    };
  }
  interface RecordedCmd {
    readonly passes: readonly RecordedPass[];
    readonly resolves: readonly {
      readonly qs: MockQuerySet;
      readonly first: number;
      readonly count: number;
      readonly dst: MockBuffer;
      readonly dstOffset: number;
    }[];
    readonly copies: readonly {
      readonly src: MockBuffer;
      readonly srcOffset: number;
      readonly dst: MockBuffer;
      readonly dstOffset: number;
      readonly size: number;
    }[];
  }

  const features = new Set<string>(opts.supportTimestamp ? ["timestamp-query"] : []);
  const device: AutotuneGpuDeviceLike<
    { readonly code: string },
    MockPipeline,
    { readonly id: string },
    MockQuerySet,
    MockBuffer,
    RecordedCmd
  > = {
    features,
    limits: { maxComputeInvocationsPerWorkgroup: 256, maxComputeWorkgroupsPerDimension: 65535 },
    adapterInfo: { vendor: "MockGPU", architecture: "SimArch" },
    createShaderModule: ({ code }) => ({ code }),
    async createComputePipelineAsync({ compute }) {
      activeCompiles += 1;
      compiledCount += 1;
      if (activeCompiles > maxConcurrentCompiles) maxConcurrentCompiles = activeCompiles;
      await Promise.resolve();
      activeCompiles -= 1;
      const wgMatch = /@workgroup_size\((\d+)\)/.exec(compute.module.code);
      const itMatch = /=\s*(\d+)u;/.exec(compute.module.code);
      return {
        code: compute.module.code,
        entryPoint: compute.entryPoint,
        wg: Number(wgMatch?.[1] ?? 64),
        items: Number(itMatch?.[1] ?? 1),
        vec: compute.entryPoint.endsWith("_vec4") ? 4 : 1,
      };
    },
    createQuerySet({ count }) {
      createdQuerySets += 1;
      return {
        stamps: new BigUint64Array(count),
        destroy() { destroyedQuerySets += 1; },
      };
    },
    createBuffer({ size }) {
      createdBuffers += 1;
      const backing = new ArrayBuffer(size);
      const bytes = new Uint8Array(backing);
      return {
        bytes,
        async mapAsync() {},
        getMappedRange(offset = 0, len = size - offset) {
          return backing.slice(offset, offset + len);
        },
        unmap() {},
        destroy() { destroyedBuffers += 1; },
      };
    },
    createCommandEncoder(): AutotuneCommandEncoderLike<
      MockPipeline,
      { readonly id: string },
      MockQuerySet,
      MockBuffer,
      RecordedCmd
    > {
      const passes: RecordedPass[] = [];
      const resolves: {
        readonly qs: MockQuerySet;
        readonly first: number;
        readonly count: number;
        readonly dst: MockBuffer;
        readonly dstOffset: number;
      }[] = [];
      const copies: {
        readonly src: MockBuffer;
        readonly srcOffset: number;
        readonly dst: MockBuffer;
        readonly dstOffset: number;
        readonly size: number;
      }[] = [];
      return {
        beginComputePass(desc) {
          const rec: RecordedPass = {
            pipeline: null,
            dispatches: 0,
            ...(desc?.timestampWrites ? { tsWrites: desc.timestampWrites } : {}),
          };
          passes.push(rec);
          return {
            setPipeline(p) {
              rec.pipeline = p;
            },
            setBindGroup() {},
            dispatchWorkgroups() {
              rec.dispatches += 1;
            },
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
        for (const cb of cbs) {
          for (const p of cb.passes) {
            const singleMs = p.pipeline ? opts.scoreMs(p.pipeline) : 1;
            const durationMs = singleMs * p.dispatches;
            const durNs = BigInt(Math.round(durationMs * 1_000_000));
            simClockMs += durationMs;
            if (p.tsWrites) {
              p.tsWrites.querySet.stamps[p.tsWrites.beginningOfPassWriteIndex] = gpuClockNs;
              gpuClockNs += durNs;
              p.tsWrites.querySet.stamps[p.tsWrites.endOfPassWriteIndex] = gpuClockNs;
            } else {
              gpuClockNs += durNs;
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
      async onSubmittedWorkDone() {},
    },
  };

  return {
    device,
    now: () => simClockMs,
    stats: () => ({
      maxConcurrentCompiles,
      compiledCount,
      liveQuerySets: createdQuerySets - destroyedQuerySets,
      liveBuffers: createdBuffers - destroyedBuffers,
    }),
  };
}

describe("specializeComputeWgsl", () => {
  test("specializes vec=1 and vec=4 cleanly without clobbering digits in identifier names", () => {
    const s1 = specializeComputeWgsl(SAMPLE_WGSL, BASE_SPACE, { workgroup: 128, items: 4, vec: 1 });
    expect(s1.entryPoint).toBe("step_main_items");
    expect(s1.workgroupSize).toBe(128);
    expect(s1.elementsPerInvocation).toBe(4);
    expect(s1.code).toContain("@workgroup_size(128)");
    expect(s1.code).toContain("const _hull_items_step2: u32 = 4u;");
    expect(s1.code).not.toContain("@workgroup_size(64)");

    const s4 = specializeComputeWgsl(SAMPLE_WGSL, BASE_SPACE, { workgroup: 256, items: 2, vec: 4 });
    expect(s4.entryPoint).toBe("step_main_vec4");
    expect(s4.workgroupSize).toBe(256);
    expect(s4.elementsPerInvocation).toBe(8);
  });

  test("fails closed on missing markers, missing vec4EntryPoint, or workgroup exceeding device limit", () => {
    expect(() =>
      specializeComputeWgsl("fn empty() {}", BASE_SPACE, { workgroup: 64, items: 1, vec: 1 }),
    ).toThrow(/wgMarker/);
    expect(() =>
      specializeComputeWgsl("@workgroup_size(64) fn f() {}", BASE_SPACE, { workgroup: 64, items: 1, vec: 1 }),
    ).toThrow(/itemsMarker/);
    expect(() =>
      specializeComputeWgsl(
        SAMPLE_WGSL,
        { ...BASE_SPACE, vec4EntryPoint: undefined },
        { workgroup: 64, items: 1, vec: 4 },
      ),
    ).toThrow(/vec4EntryPoint/);
    expect(() =>
      specializeComputeWgsl(SAMPLE_WGSL, BASE_SPACE, { workgroup: 512, items: 1, vec: 1 }, 256),
    ).toThrow(/maxComputeInvocationsPerWorkgroup/);
  });
});

describe("tuneComputeKernel (mock WebGPU + real Dawn WebGPU)", () => {
  test("compiles batches in parallel, finds optimal config, leaks 0 resources, and hits cache", async () => {
    const mock = createMockGpuDevice({
      supportTimestamp: true,
      scoreMs: (p) => {
        // Optimal at wg=128, items=4, vec=4 (0.15ms vs default 1.0ms)
        let ms = 1.0;
        if (p.wg === 128) ms *= 0.5;
        if (p.items === 4) ms *= 0.6;
        if (p.vec === 4) ms *= 0.5;
        return ms;
      },
    });
    const cache = createTuneCache({ indexedDB: null, localStorage: null });

    const res = await tuneComputeKernel(
      mock.device,
      SAMPLE_WGSL,
      BASE_SPACE,
      () => ({ id: "bg0" }),
      16384,
      { cache, budgetMs: 500, minSampleMs: 1, now: mock.now },
    );

    expect(res.cached).toBe(false);
    expect(res.stats.aborted).toBe(false);
    expect(res.stats.timingMode).toBe("timestamp-query");
    expect(res.config).toEqual({ workgroup: 128, items: 4, vec: 4 });
    expect(res.entryPoint).toBe("step_main_vec4");
    expect(res.elementsPerInvocation).toBe(16);
    expect(res.stats.speedup).toBeGreaterThan(4);
    expect(mock.stats().maxConcurrentCompiles).toBeGreaterThan(1);
    expect(mock.stats().liveQuerySets).toBe(0);
    expect(mock.stats().liveBuffers).toBe(0);

    const compiledBeforeHit = mock.stats().compiledCount;
    const hit = await tuneComputeKernel(
      mock.device,
      SAMPLE_WGSL,
      BASE_SPACE,
      () => ({ id: "bg0" }),
      16384,
      { cache, now: mock.now },
    );
    expect(hit.cached).toBe(true);
    expect(hit.stats.evaluations).toBe(0);
    expect(hit.config).toEqual({ workgroup: 128, items: 4, vec: 4 });
    expect(mock.stats().compiledCount).toBe(compiledBeforeHit + 1);
  });

  test("falls back to work-done timing without timestamp-query and never regresses default", async () => {
    const mock = createMockGpuDevice({
      supportTimestamp: false,
      scoreMs: (p) => (p.wg === 64 && p.items === 1 && p.vec === 1 ? 0.2 : 0.8),
    });
    const cache = createTuneCache({ indexedDB: null, localStorage: null });
    const res = await tuneComputeKernel(
      mock.device,
      SAMPLE_WGSL,
      BASE_SPACE,
      () => ({ id: "bg0" }),
      4096,
      { cache, budgetMs: 400, minSampleMs: 1, now: mock.now },
    );
    expect(res.stats.timingMode).toBe("work-done");
    expect(res.config).toEqual({ workgroup: 64, items: 1, vec: 1 });
    expect(res.stats.speedup).toBe(1);
  });

  const dawnPath =
    process.env.HULL_DAWN_WEBGPU_PATH ??
    resolve(import.meta.dir, "../../../../examples/cosmos/node_modules/webgpu/index.js");

  test("typechecks against native browser GPUDevice", () => {
      const _typecheckNativeDevice = (device: GPUDevice, buf: GPUBuffer) =>
        tuneComputeKernel(device, SAMPLE_WGSL, BASE_SPACE, (pipeline) =>
          device.createBindGroup({
            layout: pipeline.getBindGroupLayout(0),
            entries: [{ binding: 0, resource: { buffer: buf } }],
          }), 4096);
      expect(typeof _typecheckNativeDevice).toBe("function");
  });

  test.skipIf(!existsSync(dawnPath))(
    "verifies real Dawn WebGPU compute tuning from live source with 0 GPU leaks",
    async () => {
      const built = await Bun.build({
        entrypoints: [resolve(import.meta.dir, "../src/index.ts")],
        target: "browser",
        format: "esm",
      });
      expect(built.success).toBe(true);
      const bundleText = await built.outputs[0]?.text();
      expect(bundleText).toBeDefined();
      const sdkDataUrl = `data:text/javascript;base64,${Buffer.from(bundleText ?? "").toString("base64")}`;

      const script = `
        import { create, globals } from ${JSON.stringify(dawnPath)};
        import { createTuneCache, installGpuLeakGuard, tuneComputeKernel } from ${JSON.stringify(sdkDataUrl)};
        Object.assign(globalThis, globals);
        const gpu = create([]);
        const adapter = await gpu.requestAdapter({ powerPreference: "high-performance" });
        if (!adapter) process.exit(0);
        const reqFeatures = adapter.features.has("timestamp-query") ? ["timestamp-query"] : [];
        const device = await adapter.requestDevice({ requiredFeatures: reqFeatures });
        const guard = installGpuLeakGuard(device);
        const wgsl = ${JSON.stringify(SAMPLE_WGSL)};
        const space = ${JSON.stringify({ ...BASE_SPACE, workgroups: [32, 64, 128], items: [1, 2], vecs: [1, 4] })};
        const buf = device.createBuffer({ size: 4096 * 4, usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST });
        guard.resetFrameBaseline();
        const cache = createTuneCache({ indexedDB: null, localStorage: null });
        const bind = (p) => device.createBindGroup({ layout: p.getBindGroupLayout(0), entries: [{ binding: 0, resource: { buffer: buf } }] });
        const r1 = await tuneComputeKernel(device, wgsl, space, bind, 4096, { cache, budgetMs: 300, minSampleMs: 1 });
        const delta = guard.getDeltaSinceBaseline();
        const r2 = await tuneComputeKernel(device, wgsl, space, bind, 4096, { cache });
        console.log(JSON.stringify({ r1: { config: r1.config, cached: r1.cached }, delta, r2: { config: r2.config, cached: r2.cached, evals: r2.stats.evaluations } }));
        buf.destroy(); guard.dispose(); device.destroy();
        if (!gpu) throw new Error("unreachable");
      `;
      const proc = Bun.spawnSync(["node", "--input-type=module", "-e", script]);
      expect(proc.exitCode).toBe(0);
      const out = JSON.parse(proc.stdout.toString()) as {
        r1: { config: { workgroup: number }; cached: boolean };
        delta: { liveBuffersDelta: number; liveTexturesDelta: number; bindGroupsCreated: number };
        r2: { config: { workgroup: number }; cached: boolean; evals: number };
      };
      expect(out.r1.cached).toBe(false);
      expect(out.delta.liveBuffersDelta).toBe(0);
      expect(out.delta.liveTexturesDelta).toBe(0);
      expect(out.delta.bindGroupsCreated).toBeLessThanOrEqual(12);
      expect(out.r2.cached).toBe(true);
      expect(out.r2.evals).toBe(0);
      expect(out.r2.config).toEqual(out.r1.config);
    },
  );
});
