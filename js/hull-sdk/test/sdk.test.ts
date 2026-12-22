import { describe, expect, it } from "bun:test";
import * as React from "react";
import { createRoot, flush } from "solid-js";
import {
  BUFFER_INDIRECT,
  INDIRECT_DRAW_STRIDE_BYTES,
  applyPanelViewport,
  compileShaders,
  createFixedStepLoop,
  createGpuContext,
  createGpuGraph,
  createGpuPassTimer,
  createIndirectDrawBuffer,
  createMipPyramid,
  createMsaaTarget,
  createPingPongBuffers,
  createRenderBindGroup,
  createShaderBindGroup,
  createStatefulHmrBridge,
  createTableBuffers,
  createViewportHost,
  createVolumePair,
  dispatchChainedCompute,
  dispatchCoalescedCompute,
  drawIndexedIndirectBatch,
  installGpuLeakGuard,
  migrateHullSlab,
  type BindGroupDescriptorLike,
  type BufferResourceLike,
  type ComputeDispatchSpec,
  type ExternalTextureResourceLike,
  type GPUBufferBindingLike,
  type GpuCanvasContextLike,
  type GpuCanvasLike,
  type GpuContext,
  type GpuContextDeviceLike,
  type GpuDeviceLostInfoLike,
  type GpuErrorLike,
  type GpuPassTimestampWrites,
  type GpuProviderLike,
  type GpuRenderPassDescriptorLike,
  type GpuUncapturedErrorEventLike,
  type HullSlabLayoutLike,
  type IndirectDrawArgs,
  type SamplerResourceLike,
  type ShaderBindingKind,
  type ShaderBindingMap,
  type ShaderCompilationMessageLike,
  type ShaderGroupKeys,
  type ShaderGroupResources,
  type ShaderResourceForKind,
  type TextureViewResourceLike,
  type ViewportElementLike,
  type ViewportMediaQueryListLike,
  type ViewportRectLike,
  type ViewportRenderPassLike,
  type ViewportResizeObserverLike,
  type ViewportWindowLike,
  type VolumeDeviceLike,
} from "../src/index";
import { createHullStage } from "../src/solid";
import { useHullStage } from "../src/react";

// =============================================================================
// Typed Mock WebGPU Harness (zero `as any` / `as unknown` / `!`)
// =============================================================================

interface MockTextureView {
  readonly kind: "view";
  readonly descriptor?: GPUTextureViewDescriptor | undefined;
  readonly textureLabel?: string | undefined;
}

interface MockTexture {
  readonly label?: string | undefined;
  readonly descriptor: {
    readonly label?: string;
    readonly size: readonly [number, number];
    readonly format: GPUTextureFormat;
    readonly usage: number;
    readonly mipLevelCount?: number;
    readonly sampleCount?: number;
  };
  destroyed: number;
  createView(descriptor?: GPUTextureViewDescriptor): MockTextureView;
  destroy(): void;
}

interface MockBuffer {
  readonly label?: string | undefined;
  readonly size: number;
  readonly usage: number;
  destroyed: number;
  unmapped: number;
  readonly data: ArrayBuffer;
  mapAsync(mode: number, offset?: number, size?: number): Promise<void>;
  getMappedRange(offset?: number, size?: number): ArrayBuffer;
  unmap(): void;
  destroy(): void;
}

interface MockQuerySet {
  readonly count: number;
  destroyed: number;
  destroy(): void;
}

interface MockWriteBufferCall {
  readonly buffer: MockBuffer;
  readonly bufferOffset: number;
  readonly data: ArrayBuffer;
  readonly dataOffset: number | undefined;
  readonly size: number | undefined;
}

interface MockComputePassRecord {
  readonly descriptor: { readonly label?: string; readonly timestampWrites?: unknown } | undefined;
  readonly ops: string[];
}

interface MockShaderModule {
  readonly label?: string | undefined;
  readonly code: string;
  getCompilationInfo(): Promise<{ readonly messages: readonly ShaderCompilationMessageLike[] }>;
}

interface MockWebGpuHarness {
  readonly gpu: GpuProviderLike<
    MockGpuDevice,
    {
      readonly features: ReadonlySet<string>;
      requestDevice(descriptor?: GPUDeviceDescriptor): Promise<MockGpuDevice>;
    }
  >;
  readonly canvas: GpuCanvasLike<GpuCanvasContextLike<MockGpuDevice, MockTextureView>>;
  readonly device: MockGpuDevice;
  readonly configured: {
    device: MockGpuDevice;
    format: GPUTextureFormat;
    alphaMode?: GPUCanvasAlphaMode;
    viewFormats?: readonly GPUTextureFormat[];
  }[];
  readonly requestedPowerPreferences: (GPUPowerPreference | undefined)[];
  readonly requestedDeviceFeatures: (readonly string[])[];
  readonly createdTextures: MockTexture[];
  readonly createdBuffers: MockBuffer[];
  readonly writeBufferCalls: MockWriteBufferCall[];
  readonly unconfigureCalls: () => number;
  readonly swapchainViewDescriptors: (GPUTextureViewDescriptor | undefined)[];
  triggerLost(reason?: GPUDeviceLostReason, message?: string): void;
  triggerUncapturedError(message: string): void;
  setShaderMessages(label: string, messages: readonly ShaderCompilationMessageLike[]): void;
}

interface MockGpuDevice extends GpuContextDeviceLike<GpuDeviceLostInfoLike, GpuErrorLike> {
  readonly features: Set<string>;
  destroyed: number;
  readonly queue: {
    writeBuffer(
      buffer: MockBuffer,
      bufferOffset: number,
      data: ArrayBuffer,
      dataOffset?: number,
      size?: number,
    ): void;
    submit(commandBuffers: Iterable<unknown>): void;
  };
  createShaderModule(descriptor: { readonly label?: string; readonly code: string }): MockShaderModule;
  createQuerySet(descriptor: {
    readonly type: "timestamp";
    readonly count: number;
    readonly label?: string;
  }): MockQuerySet;
  createTexture(descriptor: {
    readonly label?: string;
    readonly size: readonly [number, number];
    readonly format: GPUTextureFormat;
    readonly usage: number;
    readonly mipLevelCount?: number;
    readonly sampleCount?: number;
  }): MockTexture;
  createBuffer(descriptor: {
    readonly label?: string;
    readonly size: number;
    readonly usage: number;
  }): MockBuffer;
  createBindGroup(descriptor: unknown): { readonly kind: "bindGroup" };
  createCommandEncoder(): {
    beginRenderPass(descriptor: GpuRenderPassDescriptorLike): { end(): void };
  };
}

function createMockWebGpu(opts: {
  adapterFeatures?: readonly string[];
  preferredFormat?: GPUTextureFormat;
  maxTextureDimension2D?: number;
  clientWidth?: number;
  clientHeight?: number;
  noAdapter?: boolean;
  noContext?: boolean;
  delayDeviceMs?: number;
} = {}): MockWebGpuHarness {
  const adapterFeatures = new Set<string>(
    opts.adapterFeatures ?? ["rg11b10ufloat-renderable", "timestamp-query"],
  );
  const preferredFormat = opts.preferredFormat ?? "bgra8unorm";
  const maxTextureDimension2D = opts.maxTextureDimension2D ?? 8192;

  const requestedPowerPreferences: (GPUPowerPreference | undefined)[] = [];
  const requestedDeviceFeatures: (readonly string[])[] = [];
  const configured: MockWebGpuHarness["configured"] = [];
  const createdTextures: MockTexture[] = [];
  const createdBuffers: MockBuffer[] = [];
  const writeBufferCalls: MockWriteBufferCall[] = [];
  const swapchainViewDescriptors: (GPUTextureViewDescriptor | undefined)[] = [];
  const shaderDiagnostics = new Map<string, readonly ShaderCompilationMessageLike[]>();
  const errorListeners = new Set<(event: GpuUncapturedErrorEventLike<GpuErrorLike>) => void>();

  let unconfigureCount = 0;
  let resolveLost: ((info: GpuDeviceLostInfoLike) => void) | undefined;
  const lostPromise = new Promise<GpuDeviceLostInfoLike>((resolve) => {
    resolveLost = resolve;
  });

  const deviceFeatures = new Set<string>();

  const device: MockGpuDevice = {
    features: deviceFeatures,
    limits: { maxTextureDimension2D },
    lost: lostPromise,
    destroyed: 0,
    queue: {
      writeBuffer(buffer, bufferOffset, data, dataOffset, size) {
        writeBufferCalls.push({ buffer, bufferOffset, data, dataOffset, size });
      },
      submit() {},
    },
    addEventListener(_type, listener) {
      errorListeners.add(listener);
    },
    removeEventListener(_type, listener) {
      errorListeners.delete(listener);
    },
    destroy() {
      this.destroyed += 1;
    },
    createShaderModule(descriptor) {
      return {
        label: descriptor.label,
        code: descriptor.code,
        async getCompilationInfo() {
          const messages = descriptor.label ? (shaderDiagnostics.get(descriptor.label) ?? []) : [];
          return { messages };
        },
      };
    },
    createQuerySet(descriptor) {
      return {
        count: descriptor.count,
        destroyed: 0,
        destroy() {
          this.destroyed += 1;
        },
      };
    },
    createTexture(descriptor) {
      const tex: MockTexture = {
        label: descriptor.label,
        descriptor,
        destroyed: 0,
        createView(viewDesc) {
          return { kind: "view", descriptor: viewDesc, textureLabel: descriptor.label };
        },
        destroy() {
          this.destroyed += 1;
        },
      };
      createdTextures.push(tex);
      return tex;
    },
    createBuffer(descriptor) {
      const buf: MockBuffer = {
        label: descriptor.label,
        size: descriptor.size,
        usage: descriptor.usage,
        destroyed: 0,
        unmapped: 0,
        data: new ArrayBuffer(Math.max(8, descriptor.size)),
        async mapAsync() {},
        getMappedRange() {
          return this.data;
        },
        unmap() {
          this.unmapped += 1;
        },
        destroy() {
          this.destroyed += 1;
        },
      };
      createdBuffers.push(buf);
      return buf;
    },
    createBindGroup() {
      return { kind: "bindGroup" };
    },
    createCommandEncoder() {
      return {
        beginRenderPass() {
          return { end() {} };
        },
      };
    },
  };

  const context: GpuCanvasContextLike<MockGpuDevice, MockTextureView> = {
    configure(desc) {
      configured.push(desc);
    },
    unconfigure() {
      unconfigureCount += 1;
    },
    getCurrentTexture() {
      return {
        createView(viewDesc) {
          swapchainViewDescriptors.push(viewDesc);
          return { kind: "view", descriptor: viewDesc, textureLabel: "swapchain" };
        },
      };
    },
  };

  const canvas: GpuCanvasLike<GpuCanvasContextLike<MockGpuDevice, MockTextureView>> = {
    width: 300,
    height: 150,
    clientWidth: opts.clientWidth ?? 1280,
    clientHeight: opts.clientHeight ?? 720,
    getContext(id) {
      return id === "webgpu" && !opts.noContext ? context : null;
    },
  };

  const gpu: MockWebGpuHarness["gpu"] = {
    getPreferredCanvasFormat: () => preferredFormat,
    async requestAdapter(reqOpts) {
      requestedPowerPreferences.push(reqOpts?.powerPreference);
      if (opts.noAdapter) return null;
      return {
        features: adapterFeatures,
        async requestDevice(desc) {
          const req = Array.from(desc?.requiredFeatures ?? []);
          requestedDeviceFeatures.push(req);
          for (const f of req) deviceFeatures.add(f);
          if (opts.delayDeviceMs && opts.delayDeviceMs > 0) {
            await new Promise((r) => setTimeout(r, opts.delayDeviceMs));
          }
          return device;
        },
      };
    },
  };

  return {
    gpu,
    canvas,
    device,
    configured,
    requestedPowerPreferences,
    requestedDeviceFeatures,
    createdTextures,
    createdBuffers,
    writeBufferCalls,
    unconfigureCalls: () => unconfigureCount,
    swapchainViewDescriptors,
    triggerLost(reason = "unknown", message = "device lost") {
      resolveLost?.({ reason, message });
    },
    triggerUncapturedError(message: string) {
      for (const listener of errorListeners) {
        listener({ error: { message } });
      }
    },
    setShaderMessages(label, messages) {
      shaderDiagnostics.set(label, messages);
    },
  };
}

// =============================================================================
// 1. createGpuContext
// =============================================================================

describe("createGpuContext", () => {
  it("negotiates features, sRGB/HDR formats, DPR-clamped resize, lost/error hooks, and idempotent dispose", async () => {
    const mock = createMockWebGpu({
      adapterFeatures: ["rg11b10ufloat-renderable", "timestamp-query", "float32-filterable"],
      preferredFormat: "bgra8unorm",
      maxTextureDimension2D: 4096,
      clientWidth: 2560,
      clientHeight: 1440,
    });

    const errors: string[] = [];
    const lostReasons: string[] = [];

    const ctx = await createGpuContext(mock.canvas, {
      gpu: mock.gpu,
      optionalFeatures: ["float32-filterable", "shader-f16"],
      onError: (err) => errors.push(err.message),
      onLost: (info) => lostReasons.push(info.reason),
    });

    expect(mock.requestedPowerPreferences).toEqual(["high-performance"]);
    expect(mock.requestedDeviceFeatures[0]?.slice().sort()).toEqual([
      "float32-filterable",
      "rg11b10ufloat-renderable",
      "timestamp-query",
    ]);
    expect(ctx.canvasFormat).toBe("bgra8unorm");
    expect(ctx.outputFormat).toBe("bgra8unorm-srgb");
    expect(ctx.hdrFormat).toBe("rg11b10ufloat");
    expect(ctx.guard).toBeDefined();
    expect(mock.configured[0]?.viewFormats).toEqual(["bgra8unorm-srgb"]);

    const view = ctx.getCurrentView();
    expect(view.descriptor).toEqual({ format: "bgra8unorm-srgb" });

    // DPR 2 on 2560px wide canvas exceeds maxTextureDimension2D (4096) -> clamps DPR to 4096 / 2560 = 1.6
    const size = ctx.resize({ dpr: 2 });
    expect(size.width).toBe(4096);
    expect(size.height).toBe(Math.round(1440 * (4096 / 2560)));
    expect(size.dpr).toBeCloseTo(1.6, 5);
    expect(mock.canvas.width).toBe(4096);

    mock.triggerUncapturedError("validation failure");
    expect(errors).toEqual(["validation failure"]);

    mock.triggerLost("destroyed", "lost");
    await Promise.resolve();
    expect(lostReasons).toEqual(["destroyed"]);

    ctx.dispose();
    ctx.dispose();
    expect(ctx.disposed).toBe(true);
    expect(mock.device.destroyed).toBe(1);
    expect(mock.unconfigureCalls()).toBe(1);

    // Events after dispose are ignored
    mock.triggerUncapturedError("ignored after dispose");
    expect(errors).toEqual(["validation failure"]);
  });

  it("falls back to rgba16float HDR and rgba8unorm-srgb when rg11b10ufloat-renderable is absent", async () => {
    const mock = createMockWebGpu({
      adapterFeatures: [],
      preferredFormat: "rgba8unorm",
    });

    const ctx = await createGpuContext(mock.canvas, {
      gpu: mock.gpu,
      leakGuard: false,
    });

    expect(ctx.canvasFormat).toBe("rgba8unorm");
    expect(ctx.outputFormat).toBe("rgba8unorm-srgb");
    expect(ctx.hdrFormat).toBe("rgba16float");
    expect(ctx.guard).toBeUndefined();
    ctx.dispose();
  });

  it("supports srgb: false and rejects when a requiredFeature is unavailable", async () => {
    const mock = createMockWebGpu({ adapterFeatures: [], preferredFormat: "bgra8unorm" });
    await expect(
      createGpuContext(mock.canvas, {
        gpu: mock.gpu,
        requiredFeatures: ["shader-f16"],
      }),
    ).rejects.toThrow("Required WebGPU feature unavailable: shader-f16");

    const ctx = await createGpuContext(mock.canvas, {
      gpu: mock.gpu,
      srgb: false,
      alphaMode: "premultiplied",
      leakGuard: false,
    });
    expect(ctx.outputFormat).toBe("bgra8unorm");
    expect(mock.configured[0]?.viewFormats).toBeUndefined();
    expect(ctx.getCurrentView().descriptor).toBeUndefined();
    ctx.dispose();
  });

  it("handles pre-aborted, mid-request aborted, and post-setup aborted AbortSignal cleanly", async () => {
    const preAbort = new AbortController();
    preAbort.abort(new Error("cancelled early"));
    const mock1 = createMockWebGpu();
    await expect(
      createGpuContext(mock1.canvas, { gpu: mock1.gpu, signal: preAbort.signal }),
    ).rejects.toThrow("cancelled early");
    expect(mock1.requestedPowerPreferences.length).toBe(0);

    const midAbort = new AbortController();
    const mock2 = createMockWebGpu({ delayDeviceMs: 15 });
    const pending = createGpuContext(mock2.canvas, { gpu: mock2.gpu, signal: midAbort.signal });
    setTimeout(() => midAbort.abort(new Error("aborted mid-init")), 5);
    await expect(pending).rejects.toThrow("aborted mid-init");
    expect(mock2.device.destroyed).toBe(1);

    const postAbort = new AbortController();
    const mock3 = createMockWebGpu();
    const ctx3 = await createGpuContext(mock3.canvas, { gpu: mock3.gpu, signal: postAbort.signal });
    expect(ctx3.disposed).toBe(false);
    postAbort.abort();
    expect(ctx3.disposed).toBe(true);
    expect(mock3.device.destroyed).toBe(1);
  });

  it("releases the device and guard when setup throws after requestDevice", async () => {
    const mock = createMockWebGpu();
    const createTexture = mock.device.createTexture;
    const context = mock.canvas.getContext("webgpu");
    if (!context) throw new Error("mock context missing");

    context.configure = () => {
      throw new Error("configure failed");
    };
    await expect(createGpuContext(mock.canvas, { gpu: mock.gpu })).rejects.toThrow("configure failed");
    expect(mock.device.destroyed).toBe(1);
    expect(mock.unconfigureCalls()).toBe(0);

    context.configure = () => {};
    mock.device.addEventListener = () => {
      throw new Error("listener failed");
    };
    await expect(createGpuContext(mock.canvas, { gpu: mock.gpu })).rejects.toThrow("listener failed");
    expect(mock.device.destroyed).toBe(2);
    expect(mock.unconfigureCalls()).toBe(1);
    expect(mock.device.createTexture).toBe(createTexture);
    expect(globalThis.__hullGpuLeakGuard).toBeUndefined();
  });
});

// =============================================================================
// 2. dispatchChainedCompute (native timestampWrites + explicit pass boundaries)
// =============================================================================

describe("dispatchChainedCompute", () => {
  it("opens and closes distinct compute passes with native timestampWrites and null-safe bind groups", () => {
    const passes: MockComputePassRecord[] = [];
    const encoder = {
      beginComputePass(descriptor?: { readonly label?: string; readonly timestampWrites?: unknown }) {
        const record: MockComputePassRecord = { descriptor, ops: [] };
        passes.push(record);
        return {
          setPipeline(pipeline: string) {
            record.ops.push(`pipeline:${pipeline}`);
          },
          setBindGroup(index: number, bindGroup: string | null) {
            record.ops.push(`bg:${index}:${bindGroup}`);
          },
          dispatchWorkgroups(x: number, y?: number, z?: number) {
            record.ops.push(`dispatch:${x},${y},${z}`);
          },
          end() {
            record.ops.push("end");
          },
        };
      },
    };

    const ts0: GpuPassTimestampWrites<{ destroy(): void }> = {
      querySet: { destroy() {} },
      beginningOfPassWriteIndex: 0,
      endOfPassWriteIndex: 1,
    };

    const specs: ComputeDispatchSpec<string, string, GpuPassTimestampWrites<{ destroy(): void }>>[] = [
      {
        label: "weave",
        pipeline: "form",
        bindGroups: ["bg0", null, "bg2"],
        workgroups: [64],
        timestampWrites: ts0,
      },
      {
        label: "advect",
        pipeline: "move",
        bindGroups: ["bgA"],
        workgroups: [32, 4, 2],
      },
    ];

    dispatchChainedCompute(encoder, specs);

    expect(passes.length).toBe(2);
    expect(passes[0]?.descriptor?.label).toBe("weave");
    expect(passes[0]?.descriptor?.timestampWrites).toBe(ts0);
    expect(passes[0]?.ops).toEqual(["pipeline:form", "bg:0:bg0", "bg:2:bg2", "dispatch:64,1,1", "end"]);

    expect(passes[1]?.descriptor?.label).toBe("advect");
    expect(passes[1]?.descriptor?.timestampWrites).toBeUndefined();
    expect(passes[1]?.ops).toEqual(["pipeline:move", "bg:0:bgA", "dispatch:32,4,2", "end"]);

    // Toggle timestampWrites off in place (zero-alloc profiling switch)
    if (specs[0]) specs[0].timestampWrites = undefined;
    dispatchChainedCompute(encoder, specs);
    expect(passes[2]?.descriptor?.timestampWrites).toBeUndefined();
  });

  it("allocates no descriptor per pass", () => {
    const received: unknown[] = [];
    const pass = { setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} };
    const encoder = {
      beginComputePass(descriptor?: unknown) {
        received.push(descriptor);
        return pass;
      },
    };
    const specs: ComputeDispatchSpec<string, string, string>[] = [
      { label: "sim", pipeline: "p", bindGroups: [], workgroups: [1], timestampWrites: "ts" },
    ];
    dispatchChainedCompute(encoder, specs);
    expect(received[0]).toBe(specs[0]);
  });

  it("forwards dynamicOffsets when present and omits third arg when absent", () => {
    const bindCalls: { readonly index: number; readonly bg: string | null; readonly offsets: readonly number[] | undefined; readonly argCount: number }[] = [];
    const encoder = {
      beginComputePass() {
        return {
          setPipeline() {},
          setBindGroup(index: number, bindGroup: string | null, dynamicOffsets?: readonly number[]) {
            bindCalls.push({
              index,
              bg: bindGroup,
              offsets: dynamicOffsets,
              argCount: arguments.length,
            });
          },
          dispatchWorkgroups() {},
          end() {},
        };
      },
    };

    const offsets0 = [256];
    const offsets2 = [0, 512];
    const specs: ComputeDispatchSpec<string, string, string>[] = [
      {
        label: "dyn",
        pipeline: "p0",
        bindGroups: ["bg0", "bg1", "bg2"],
        dynamicOffsets: [offsets0, undefined, offsets2],
        workgroups: [8],
      },
    ];

    dispatchChainedCompute(encoder, specs);

    expect(bindCalls).toEqual([
      { index: 0, bg: "bg0", offsets: offsets0, argCount: 3 },
      { index: 1, bg: "bg1", offsets: undefined, argCount: 2 },
      { index: 2, bg: "bg2", offsets: offsets2, argCount: 3 },
    ]);
  });
});

// =============================================================================
// 2b. dispatchCoalescedCompute (single-pass batching + dedup)
// =============================================================================

describe("dispatchCoalescedCompute", () => {
  function createRecordingEncoder() {
    const passes: MockComputePassRecord[] = [];
    const encoder = {
      beginComputePass(descriptor?: { readonly label?: string; readonly timestampWrites?: unknown }) {
        const record: MockComputePassRecord = { descriptor, ops: [] };
        passes.push(record);
        return {
          setPipeline(pipeline: string) {
            record.ops.push(`pipeline:${pipeline}`);
          },
          setBindGroup(index: number, bindGroup: string | null, dynamicOffsets?: readonly number[]) {
            if (dynamicOffsets !== undefined) {
              record.ops.push(`bg:${index}:${bindGroup}:[${dynamicOffsets.join(",")}]`);
            } else {
              record.ops.push(`bg:${index}:${bindGroup}`);
            }
          },
          dispatchWorkgroups(x: number, y?: number, z?: number) {
            record.ops.push(`dispatch:${x},${y},${z}`);
          },
          end() {
            record.ops.push("end");
          },
        };
      },
    };
    return { passes, encoder };
  }

  it("coalesces 34 dispatches into 1 beginComputePass with pipeline/bindGroup dedup and dynamic uniform offsets", () => {
    const { passes, encoder } = createRecordingEncoder();

    // Realistic 34-dispatch AVBD/XPBD step: 1 predict + 8 substeps * 4 color passes + 1 finalize
    const specs: ComputeDispatchSpec<string, string, string>[] = [];
    specs.push({
      label: "predict",
      pipeline: "pipe_predict",
      bindGroups: ["bg_sim", "bg_params"],
      workgroups: [16],
    });
    for (let substep = 0; substep < 8; substep++) {
      for (let color = 0; color < 4; color++) {
        specs.push({
          label: `solve_${substep}_${color}`,
          pipeline: "pipe_solve",
          bindGroups: ["bg_sim", "bg_color_ubo"],
          dynamicOffsets: [undefined, [color * 256]],
          workgroups: [8],
        });
      }
    }
    specs.push({
      label: "finalize",
      pipeline: "pipe_finalize",
      bindGroups: ["bg_sim", "bg_params"],
      workgroups: [16],
    });

    expect(specs.length).toBe(34);
    const outerDescriptor = { label: "avbd-step" };
    dispatchCoalescedCompute(encoder, specs, outerDescriptor);

    // Exactly ONE compute pass for all 34 dispatches
    expect(passes.length).toBe(1);
    expect(passes[0]?.descriptor).toBe(outerDescriptor);

    const ops = passes[0]?.ops ?? [];
    const dispatches = ops.filter((op) => op.startsWith("dispatch:"));
    const pipelineCalls = ops.filter((op) => op.startsWith("pipeline:"));
    const bg0Calls = ops.filter((op) => op.startsWith("bg:0:"));
    const bg1DynamicCalls = ops.filter((op) => op.startsWith("bg:1:bg_color_ubo:["));
    const bg1ParamsCalls = ops.filter((op) => op === "bg:1:bg_params");

    // Zero skipped dispatches
    expect(dispatches.length).toBe(34);
    // Pipeline deduplicated: pipe_predict -> pipe_solve (once for all 32!) -> pipe_finalize
    expect(pipelineCalls).toEqual(["pipeline:pipe_predict", "pipeline:pipe_solve", "pipeline:pipe_finalize"]);
    // Group 0 ("bg_sim") bound ONCE across all 34 dispatches!
    expect(bg0Calls).toEqual(["bg:0:bg_sim"]);
    // Group 1 dynamic uniform offsets ALWAYS rebound on every one of the 32 color dispatches
    expect(bg1DynamicCalls.length).toBe(32);
    expect(bg1DynamicCalls[0]).toBe("bg:1:bg_color_ubo:[0]");
    expect(bg1DynamicCalls[1]).toBe("bg:1:bg_color_ubo:[256]");
    expect(bg1DynamicCalls[2]).toBe("bg:1:bg_color_ubo:[512]");
    expect(bg1DynamicCalls[3]).toBe("bg:1:bg_color_ubo:[768]");
    // Group 1 static bind group re-bound on finalize after dynamic offset invalidated slot 1
    expect(bg1ParamsCalls.length).toBe(2);
    expect(ops[ops.length - 1]).toBe("end");
  });

  it("rebinds identical bind group when switching from dynamicOffsets back to static binding", () => {
    const { passes, encoder } = createRecordingEncoder();
    const specs: ComputeDispatchSpec<string, string, string>[] = [
      { pipeline: "p", bindGroups: ["bg0"], dynamicOffsets: [[256]], workgroups: [1] },
      { pipeline: "p", bindGroups: ["bg0"], workgroups: [1] },
      { pipeline: "p", bindGroups: ["bg0"], workgroups: [1] },
    ];

    dispatchCoalescedCompute(encoder, specs);

    expect(passes.length).toBe(1);
    expect(passes[0]?.ops).toEqual([
      "pipeline:p",
      "bg:0:bg0:[256]",
      "dispatch:1,1,1",
      "bg:0:bg0",
      "dispatch:1,1,1",
      "dispatch:1,1,1",
      "end",
    ]);
  });

  it("splits out timed specs cleanly when outer passDescriptor has no timestampWrites, keeps 1 pass when only outer passDescriptor is timed, and fails fast if both set timestampWrites", () => {
    const { passes, encoder } = createRecordingEncoder();
    const tsMid = "ts-mid";
    const outerLabel = { label: "coalesced" };

    const specs: ComputeDispatchSpec<string, string, string>[] = [
      { label: "a", pipeline: "p1", bindGroups: ["bg0", null], workgroups: [4] },
      { label: "b", pipeline: "p1", bindGroups: ["bg0"], workgroups: [4] },
      { label: "c-timed", pipeline: "p1", bindGroups: ["bg0"], workgroups: [8], timestampWrites: tsMid },
      { label: "d", pipeline: "p1", bindGroups: ["bg0"], workgroups: [2] },
      { label: "e", pipeline: "p1", bindGroups: ["bg0"], workgroups: [2] },
    ];

    dispatchCoalescedCompute(encoder, specs, outerLabel);

    // Pass 0: a + b coalesced; Pass 1: c-timed isolated with spec as descriptor; Pass 2: d + e coalesced
    expect(passes.length).toBe(3);
    expect(passes[0]?.descriptor).toBe(outerLabel);
    expect(passes[0]?.ops).toEqual([
      "pipeline:p1",
      "bg:0:bg0",
      "dispatch:4,1,1",
      "dispatch:4,1,1",
      "end",
    ]);
    expect(passes[1]?.descriptor).toBe(specs[2]);
    expect(passes[1]?.ops).toEqual([
      "pipeline:p1",
      "bg:0:bg0",
      "dispatch:8,1,1",
      "end",
    ]);
    expect(passes[2]?.descriptor).toBe(outerLabel);
    expect(passes[2]?.ops).toEqual([
      "pipeline:p1",
      "bg:0:bg0",
      "dispatch:2,1,1",
      "dispatch:2,1,1",
      "end",
    ]);

    // When only outer passDescriptor carries timestampWrites, keep all dispatches in 1 pass
    const untimedSpecs: ComputeDispatchSpec<string, string, string>[] = specs.map(
      ({ timestampWrites: _ts, ...rest }) => rest,
    );
    const { passes: timedPasses, encoder: timedEncoder } = createRecordingEncoder();
    const outerTimed = { label: "whole-sim", timestampWrites: "ts-outer" };
    dispatchCoalescedCompute(timedEncoder, untimedSpecs, outerTimed);
    expect(timedPasses.length).toBe(1);
    expect(timedPasses[0]?.descriptor).toBe(outerTimed);
    expect(timedPasses[0]?.ops.filter((op) => op.startsWith("dispatch:")).length).toBe(5);

    // Combining outer passDescriptor.timestampWrites with per-spec timestampWrites fails fast
    // before opening any pass so neither timestamp query is silently dropped or overwritten.
    const { passes: conflictPasses, encoder: conflictEncoder } = createRecordingEncoder();
    expect(() => dispatchCoalescedCompute(conflictEncoder, specs, outerTimed)).toThrow(
      "dispatchCoalescedCompute: cannot combine passDescriptor.timestampWrites with per-spec timestampWrites (pass index 2)",
    );
    expect(conflictPasses.length).toBe(0);
  });

  it("clears stale bind-group slots on null entries and shorter bindGroups arrays instead of inheriting them", () => {
    const { passes, encoder } = createRecordingEncoder();
    const specs: ComputeDispatchSpec<string, string, string>[] = [
      // Bind slots 0, 1, 2
      { pipeline: "p1", bindGroups: ["bg0", "bg1", "bg2"], workgroups: [1] },
      // Explicit null at slot 1 -> clears slot 1, keeps 0 and 2 deduped
      { pipeline: "p1", bindGroups: ["bg0", null, "bg2"], workgroups: [1] },
      // Repeated null at slot 1 -> does not emit redundant setBindGroup(1, null)
      { pipeline: "p1", bindGroups: ["bg0", null, "bg2"], workgroups: [1] },
      // Rebind slot 1 with original bg1 -> must rebind because slot 1 was cleared
      { pipeline: "p1", bindGroups: ["bg0", "bg1", "bg2"], workgroups: [1] },
      // Shorter bindGroups array (len 1) -> clears trailing slots 1 and 2
      { pipeline: "p1", bindGroups: ["bg0"], workgroups: [1] },
      // Repeated shorter array -> no redundant null unbinds
      { pipeline: "p1", bindGroups: ["bg0"], workgroups: [1] },
      // Dynamic offset binding at slot 1 followed by shorter array -> clears dynamic slot 1
      { pipeline: "p1", bindGroups: ["bg0", "bgDyn"], dynamicOffsets: [undefined, [256]], workgroups: [1] },
      { pipeline: "p1", bindGroups: ["bg0"], workgroups: [1] },
      // Dynamic offset binding at slot 1 followed by explicit null -> clears dynamic slot 1
      { pipeline: "p1", bindGroups: ["bg0", "bgDyn"], dynamicOffsets: [undefined, [512]], workgroups: [1] },
      { pipeline: "p1", bindGroups: ["bg0", null], workgroups: [1] },
      // Rebind slot 1 statically with bgDyn -> must bind since slot 1 was cleared
      { pipeline: "p1", bindGroups: ["bg0", "bgDyn"], workgroups: [1] },
    ];

    dispatchCoalescedCompute(encoder, specs);

    expect(passes.length).toBe(1);
    expect(passes[0]?.ops).toEqual([
      "pipeline:p1",
      "bg:0:bg0",
      "bg:1:bg1",
      "bg:2:bg2",
      "dispatch:1,1,1",
      "bg:1:null",
      "dispatch:1,1,1",
      "dispatch:1,1,1",
      "bg:1:bg1",
      "dispatch:1,1,1",
      "bg:1:null",
      "bg:2:null",
      "dispatch:1,1,1",
      "dispatch:1,1,1",
      "bg:1:bgDyn:[256]",
      "dispatch:1,1,1",
      "bg:1:null",
      "dispatch:1,1,1",
      "bg:1:bgDyn:[512]",
      "dispatch:1,1,1",
      "bg:1:null",
      "dispatch:1,1,1",
      "bg:1:bgDyn",
      "dispatch:1,1,1",
      "end",
    ]);
  });

  it("opens zero passes for an empty spec array", () => {
    const { passes, encoder } = createRecordingEncoder();
    dispatchCoalescedCompute(encoder, []);
    expect(passes.length).toBe(0);
  });
});

// =============================================================================
// 3. createGpuPassTimer
// =============================================================================

describe("createGpuPassTimer", () => {
  it("counts overlapping pass time once, independent of label order or gaps", async () => {
    const mock = createMockWebGpu();
    mock.device.features.add("timestamp-query");
    const timer = createGpuPassTimer(mock.device, ["bloom", "stroke", "compute", "nested"]);
    const encoder = {
      resolveQuerySet() {},
      copyBufferToBuffer(_src: MockBuffer, _offset: number, dst: MockBuffer) {
        new BigUint64Array(dst.data).set([
          400_000n, 910_000n, 200_000n, 800_000n, 10_000n, 110_000n, 330_000n, 420_000n,
        ]);
      },
    };
    timer.resolve(encoder);
    mock.device.queue.submit([]);
    timer.poll();
    await Promise.resolve();
    expect(timer.getPassUs()).toEqual({
      bloom: 510, stroke: 600, compute: 100, nested: 90, totalUs: 810,
    });
    timer.dispose();
  });

  it("returns zero-overhead no-op fallback when timestamp-query is unsupported", () => {
    const mock = createMockWebGpu({ adapterFeatures: [] });
    const timer = createGpuPassTimer(mock.device, ["weave", "draw"]);
    expect(timer.supported).toBe(false);
    expect(timer.passWrites(0)).toBeUndefined();
    expect(timer.getPassUs()).toEqual({});
    expect(mock.createdBuffers.length).toBe(0);
    timer.dispose();
  });

  it("double-buffers timestamp readbacks, computes EMA smoothed microseconds, and disposes cleanly", async () => {
    const mock = createMockWebGpu({ adapterFeatures: ["timestamp-query"] });
    mock.device.features.add("timestamp-query");

    const timer = createGpuPassTimer(mock.device, ["compute", "render"]);
    expect(timer.supported).toBe(true);

    const w0 = timer.passWrites(0);
    const w1 = timer.passWrites(1);
    expect(w0?.beginningOfPassWriteIndex).toBe(0);
    expect(w0?.endOfPassWriteIndex).toBe(1);
    expect(w1?.beginningOfPassWriteIndex).toBe(2);
    expect(w1?.endOfPassWriteIndex).toBe(3);
    expect(timer.passWrites(2)).toBeUndefined();

    // Populate simulated GPU timestamps on copyBufferToBuffer
    let sampleStep = 0;
    const copies: MockBuffer[] = [];
    const encoder = {
      resolveQuerySet() {},
      copyBufferToBuffer(_src: MockBuffer, _srcOff: number, dst: MockBuffer) {
        copies.push(dst);
        const view = new BigUint64Array(dst.data);
        if (sampleStep === 0) {
          // compute: 100 us (100_000 ns), render: 250 us (250_000 ns)
          view[0] = 1_000_000n;
          view[1] = 1_100_000n;
          view[2] = 1_200_000n;
          view[3] = 1_450_000n;
        } else {
          // compute: 200 us, render: 350 us -> EMA: 0.8*100 + 0.2*200 = 120, 0.8*250 + 0.2*350 = 270
          view[0] = 2_000_000n;
          view[1] = 2_200_000n;
          view[2] = 2_300_000n;
          view[3] = 2_650_000n;
        }
        sampleStep += 1;
      },
    };

    timer.resolve(encoder);
    mock.device.queue.submit([]);
    timer.poll();
    await Promise.resolve();

    expect(timer.getPassUs().compute).toBeCloseTo(100, 4);
    expect(timer.getPassUs().render).toBeCloseTo(250, 4);
    expect(timer.getPassUs().totalUs).toBeCloseTo(350, 4);

    // Second frame uses the alternate readback buffer (double-buffering)
    timer.resolve(encoder);
    expect(copies[0]).not.toBe(copies[1]);
    mock.device.queue.submit([]);
    timer.poll();
    await Promise.resolve();

    expect(timer.getPassUs().compute).toBeCloseTo(120, 4);
    expect(timer.getPassUs().render).toBeCloseTo(270, 4);
    expect(timer.getPassUs().totalUs).toBeCloseTo(390, 4);

    timer.dispose();
    timer.dispose();
    for (const buf of mock.createdBuffers) {
      expect(buf.destroyed).toBe(1);
    }
  });

  it("destroys the query set and earlier buffers when a later buffer throws", () => {
    const mock = createMockWebGpu();
    mock.device.features.add("timestamp-query");
    const querySets: MockQuerySet[] = [];
    const createQuerySet = mock.device.createQuerySet;
    mock.device.createQuerySet = (descriptor) => {
      const querySet = createQuerySet(descriptor);
      querySets.push(querySet);
      return querySet;
    };
    const createBuffer = mock.device.createBuffer;
    mock.device.createBuffer = (descriptor) => {
      if (mock.createdBuffers.length === 2) throw new Error("out of memory");
      return createBuffer(descriptor);
    };

    expect(() => createGpuPassTimer(mock.device, ["sim"])).toThrow("out of memory");
    expect(querySets.map((q) => q.destroyed)).toEqual([1]);
    expect(mock.createdBuffers.map((b) => b.destroyed)).toEqual([1, 1]);
  });

  it("throws fail-fast if poll() is called before device.queue.submit() both with and without timestamp-query", async () => {
    const expectedErr =
      "createGpuPassTimer.poll() called before device.queue.submit() — call poll() AFTER queue.submit()";

    // (a1) With timestamp-query enabled: poll() before submit() must throw and never call mapAsync
    const mockWithTs = createMockWebGpu({ adapterFeatures: ["timestamp-query"] });
    mockWithTs.device.features.add("timestamp-query");
    const origSubmitWithTs = mockWithTs.device.queue.submit;
    let mapAsyncCalls = 0;
    const origCreateBuf = mockWithTs.device.createBuffer;
    mockWithTs.device.createBuffer = (desc) => {
      const b = origCreateBuf(desc);
      const origMap = b.mapAsync;
      b.mapAsync = (mode, offset, size) => {
        mapAsyncCalls += 1;
        return origMap.call(b, mode, offset, size);
      };
      return b;
    };

    const timerWithTs = createGpuPassTimer(mockWithTs.device, ["sim"]);
    const encoder = {
      resolveQuerySet() {},
      copyBufferToBuffer(_src: MockBuffer, _offset: number, dst: MockBuffer) {
        new BigUint64Array(dst.data).set([100_000n, 250_000n]);
      },
    };
    // Calling poll() before any resolve() is a safe no-op
    expect(() => timerWithTs.poll()).not.toThrow();

    timerWithTs.resolve(encoder);
    expect(() => timerWithTs.poll()).toThrow(expectedErr);
    expect(mapAsyncCalls).toBe(0);

    // Submitting clears the unsubmitted state and lets poll() succeed cleanly
    mockWithTs.device.queue.submit([]);
    expect(() => timerWithTs.poll()).not.toThrow();
    await Promise.resolve();
    expect(mapAsyncCalls).toBe(1);
    expect(timerWithTs.getPassUs().sim).toBeCloseTo(150, 4);

    timerWithTs.dispose();
    expect(mockWithTs.device.queue.submit).toBe(origSubmitWithTs);
    for (const buf of mockWithTs.createdBuffers) {
      expect(buf.destroyed).toBe(1);
    }

    // (a2) Without timestamp-query enabled: poll() before submit() STILL throws immediately!
    const mockNoTs = createMockWebGpu({ adapterFeatures: [] });
    const origSubmitNoTs = mockNoTs.device.queue.submit;
    const timerNoTs = createGpuPassTimer(mockNoTs.device, ["sim", "draw"]);
    expect(timerNoTs.supported).toBe(false);
    expect(() => timerNoTs.poll()).not.toThrow();

    timerNoTs.resolve(encoder);
    expect(() => timerNoTs.poll()).toThrow(expectedErr);

    mockNoTs.device.queue.submit([]);
    expect(() => timerNoTs.poll()).not.toThrow();
    timerNoTs.dispose();
    expect(mockNoTs.device.queue.submit).toBe(origSubmitNoTs);

    // (a3) Explicit markSubmitted() works even on a device without queue.submit
    const noQueueDevice = {
      features: new Set<string>(),
      createQuerySet: mockNoTs.device.createQuerySet,
      createBuffer: mockNoTs.device.createBuffer,
    };
    const manualTimer = createGpuPassTimer(noQueueDevice, ["sim"]);
    manualTimer.resolve(encoder);
    expect(() => manualTimer.poll()).toThrow(expectedErr);
    manualTimer.markSubmitted();
    expect(() => manualTimer.poll()).not.toThrow();
    manualTimer.dispose();

    // (a4) Overlapping timers share one queue wrapper and restore only when the last disposes
    const mockShared = createMockWebGpu({ adapterFeatures: ["timestamp-query"] });
    mockShared.device.features.add("timestamp-query");
    const origSharedSubmit = mockShared.device.queue.submit;
    const t1 = createGpuPassTimer(mockShared.device, ["a"]);
    const wrappedOnce = mockShared.device.queue.submit;
    const t2 = createGpuPassTimer(mockShared.device, ["b"]);
    expect(mockShared.device.queue.submit).toBe(wrappedOnce);
    t1.dispose();
    expect(mockShared.device.queue.submit).toBe(wrappedOnce);
    t2.resolve(encoder);
    mockShared.device.queue.submit([]);
    expect(() => t2.poll()).not.toThrow();
    t2.dispose();
    expect(mockShared.device.queue.submit).toBe(origSharedSubmit);
  });
});

// =============================================================================
// 4. installGpuLeakGuard
// =============================================================================

describe("installGpuLeakGuard", () => {
  it("tracks textures, buffers, bindGroups, MSAA store violations, baseline deltas, and restores on dispose", () => {
    const mock = createMockWebGpu();
    const origCreateTexture = mock.device.createTexture;
    const origCreateBuffer = mock.device.createBuffer;

    const guard = installGpuLeakGuard(mock.device);
    expect(globalThis.__hullGpuLeakGuard).toBeDefined();

    const t1 = mock.device.createTexture({
      size: [64, 64],
      format: "rgba16float",
      usage: 0x10,
    });
    const b1 = mock.device.createBuffer({ size: 256, usage: 0x80 });
    mock.device.createBindGroup({});

    expect(guard.getStats()).toEqual({
      texturesCreated: 1,
      texturesDestroyed: 0,
      liveTextures: 1,
      buffersCreated: 1,
      buffersDestroyed: 0,
      liveBuffers: 1,
      bindGroupsCreated: 1,
      msaaStoreViolations: 0,
    });

    guard.resetFrameBaseline();

    // Double destroy only counts once
    t1.destroy();
    t1.destroy();
    b1.destroy();

    const enc = mock.device.createCommandEncoder();
    // Valid MSAA discard (0 violations)
    enc.beginRenderPass({
      colorAttachments: [{ resolveTarget: {}, storeOp: "discard" }],
    });
    // Bad MSAA store (1 violation!)
    enc.beginRenderPass({
      colorAttachments: [{ resolveTarget: {}, storeOp: "store" }],
    });
    // Non-MSAA store (0 violations)
    enc.beginRenderPass({
      colorAttachments: [{ storeOp: "store" }],
    });

    expect(guard.getDeltaSinceBaseline()).toEqual({
      texturesCreated: 0,
      texturesDestroyed: 1,
      liveTexturesDelta: -1,
      buffersCreated: 0,
      buffersDestroyed: 1,
      liveBuffersDelta: -1,
      bindGroupsCreated: 0,
      msaaStoreViolations: 1,
    });

    guard.dispose();
    guard.dispose();
    expect(mock.device.createTexture).toBe(origCreateTexture);
    expect(mock.device.createBuffer).toBe(origCreateBuffer);
    expect(globalThis.__hullGpuLeakGuard).toBeUndefined();
  });

  it("restores the device and keeps counting when overlapping guards are disposed out of order", () => {
    const mock = createMockWebGpu();
    const original = mock.device.createTexture;
    const texture = { size: [1, 1], format: "rgba8unorm", usage: 0x10 } as const;

    const first = installGpuLeakGuard(mock.device, { exposeGlobal: false });
    const early = mock.device.createTexture(texture);
    const second = installGpuLeakGuard(mock.device, { exposeGlobal: false });
    early.destroy();
    expect(first.getStats().texturesDestroyed).toBe(1);
    expect(second.getStats().texturesDestroyed).toBe(0);

    first.dispose();
    mock.device.createTexture(texture);
    expect(first.getStats().texturesCreated).toBe(1);
    expect(second.getStats().texturesCreated).toBe(1);

    second.dispose();
    expect(mock.device.createTexture).toBe(original);
  });
});

// =============================================================================
// 5. createFixedStepLoop
// =============================================================================

describe("createFixedStepLoop", () => {
  it("preserves wall-clock simulation invariance across 30 Hz, 60 Hz, and 120 Hz frame pacing", () => {
    const runAtFps = (displayFps: number): { steps: number; elapsed: number } => {
      let steps = 0;
      let lastElapsed = 0;
      const loop = createFixedStepLoop({
        hz: 60,
        step: () => {
          steps += 1;
        },
        render: (frame) => {
          lastElapsed = frame.elapsed;
        },
      });
      const frameMs = 1000 / displayFps;
      // Prime at t = 1000ms, then advance exactly 1000ms of wall-clock time
      loop.advance(1000);
      for (let i = 1; i <= displayFps; i++) {
        loop.advance(1000 + i * frameMs);
      }
      loop.dispose();
      return { steps, elapsed: lastElapsed };
    };

    const at30 = runAtFps(30);
    const at60 = runAtFps(60);
    const at120 = runAtFps(120);

    // 1 initial prime step + 60 steps over 1.0s (within 1 tick for float boundary)
    expect(Math.abs(at30.steps - at60.steps)).toBeLessThanOrEqual(1);
    expect(Math.abs(at120.steps - at60.steps)).toBeLessThanOrEqual(1);
    expect(at60.elapsed).toBeCloseTo(61 / 60, 2);
  });

  it("tracks rolling Float32Array(120) stats, detects perf driftRatio leaks, and clamps substeps", () => {
    const violations: { driftRatio: number; substepClamps: number; p95Ms: number }[] = [];
    const loop = createFixedStepLoop({
      hz: 60,
      maxSubsteps: 2,
      targetMs: 1000 / 120,
      step: () => {},
      onBudgetViolation: (st) => {
        violations.push({
          driftRatio: st.driftRatio,
          substepClamps: st.substepClamps,
          p95Ms: st.p95Ms,
        });
      },
    });

    // 120 steady 8 ms frames (within 8.333 ms 120 Hz budget)
    let now = 1000;
    loop.advance(now);
    for (let i = 0; i < 120; i++) {
      now += 8;
      loop.advance(now);
    }

    const steady = loop.getPerfStats();
    expect(steady.samples).toBe(120);
    expect(steady.totalFrames).toBe(120);
    expect(steady.p50Ms).toBeCloseTo(8, 2);
    expect(steady.earlyP50Ms).toBeCloseTo(8, 2);
    expect(steady.driftRatio).toBeCloseTo(1, 2);
    expect(steady.droppedFrames).toBe(0);
    expect(steady.targetMs).toBeCloseTo(1000 / 120, 4);
    expect(steady.wasmP50Ms).toBeGreaterThanOrEqual(0);

    // Now simulate a memory/GPU leak causing frame times to double (16 ms) for 120 frames
    for (let i = 0; i < 120; i++) {
      now += 16;
      loop.advance(now);
    }

    const leaked = loop.getPerfStats();
    expect(leaked.p50Ms).toBeCloseTo(16, 2);
    expect(leaked.earlyP50Ms).toBeCloseTo(8, 2);
    expect(leaked.driftRatio).toBeCloseTo(2, 2);
    expect(leaked.droppedFrames).toBe(120);
    expect(violations.length).toBeGreaterThanOrEqual(1);
    expect(violations.some((v) => v.driftRatio > 1.2)).toBe(true);

    // Trigger spiral-of-death substep clamp with a 90 ms hitch (> 2 * 16.67 ms)
    now += 90;
    const steps = loop.advance(now);
    expect(steps).toBe(2);
    expect(loop.getPerfStats().substepClamps).toBe(1);

    loop.resetPerfStats();
    const reset = loop.getPerfStats();
    expect(reset.samples).toBe(0);
    expect(reset.totalFrames).toBe(0);
    expect(reset.droppedFrames).toBe(0);
    expect(reset.substepClamps).toBe(0);
    expect(reset.driftRatio).toBe(1);

    loop.dispose();
    expect(loop.advance(now + 16)).toBe(0);
  });

  it("stops stepping and skips render when step disposes the loop", () => {
    let steps = 0;
    let renders = 0;
    const loop = createFixedStepLoop({
      hz: 60,
      step: () => {
        steps += 1;
        if (steps === 2) loop.dispose();
      },
      render: () => {
        renders += 1;
      },
    });
    loop.advance(1000);
    expect(loop.advance(1090)).toBe(1);
    expect(steps).toBe(2);
    expect(renders).toBe(1);
  });

  it("skips render when onBudgetViolation disposes the loop", () => {
    let renders = 0;
    const loop = createFixedStepLoop({
      hz: 60,
      step: () => {},
      render: () => {
        renders += 1;
      },
      onBudgetViolation: () => loop.dispose(),
    });
    let now = 1000;
    while (loop.advance(now) > 0) now += 40;
    expect(renders).toBe(60);
  });
});

// =============================================================================
// 6. graph.ts (compileShaders, createTableBuffers, createMipPyramid, createMsaaTarget, createGpuGraph)
// =============================================================================

describe("graph helpers & createGpuGraph", () => {
  it("compileShaders compiles in parallel, collects warnings, and throws formatted errors", async () => {
    const mock = createMockWebGpu();
    mock.setShaderMessages("light", [
      { type: "warning", lineNum: 12, linePos: 4, message: "unused binding" },
    ]);

    const ok = await compileShaders(mock.device, {
      weave: "@compute fn weave() {}",
      light: "@fragment fn light() {}",
    });
    expect(ok.modules.weave.label).toBe("weave");
    expect(ok.modules.light.label).toBe("light");
    expect(ok.warnings.length).toBe(1);
    expect(ok.warnings[0]?.shader).toBe("light");

    mock.setShaderMessages("weave", [
      { type: "error", lineNum: 3, linePos: 9, message: "undeclared identifier" },
    ]);
    await expect(
      compileShaders(mock.device, { weave: "broken", light: "@fragment fn light() {}" }),
    ).rejects.toThrow("[weave:3:9] error: undeclared identifier");
  });

  it("createTableBuffers sizes buffers from HULL_LAYOUT and uploads zero-copy from Wasm memory", () => {
    const mock = createMockWebGpu();
    const layout = {
      tables: {
        Scene: { baseOffset: 64, totalBytes: 128, capacity: 1 },
        Bodies: { baseOffset: 256, totalBytes: 4096, capacity: 64 },
      },
    } as const;

    const tables = createTableBuffers(mock.device, layout, ["Scene", "Bodies"] as const);
    expect(tables.buffers.Scene.size).toBe(128);
    expect(tables.buffers.Bodies.size).toBe(4096);

    const backing = new ArrayBuffer(8192);
    const prog = { memory: { buffer: backing } };

    tables.uploadTable(prog, "Scene");
    expect(mock.writeBufferCalls.length).toBe(1);
    expect(mock.writeBufferCalls[0]).toEqual({
      buffer: tables.buffers.Scene,
      bufferOffset: 0,
      data: backing,
      dataOffset: 64,
      size: 128,
    });

    tables.uploadAll(prog);
    expect(mock.writeBufferCalls.length).toBe(3);
    expect(mock.writeBufferCalls[2]).toEqual({
      buffer: tables.buffers.Bodies,
      bufferOffset: 0,
      data: backing,
      dataOffset: 256,
      size: 4096,
    });

    tables.destroy();
    tables.destroy();
    expect(tables.buffers.Scene.destroyed).toBe(1);
    expect(tables.buffers.Bodies.destroyed).toBe(1);
  });

  it("createTableBuffers gates redundant uploads via revision, supports activeRows partial SoA uploads, and resets via resetRevisions()", () => {
    const mock = createMockWebGpu();
    const layout = {
      tables: {
        // Multi-column SoA table (capacity 2048): 64B header + x (8192B) + y (8192B) = 16448B
        Particles: {
          baseOffset: 128,
          totalBytes: 64 + 8192 + 8192,
          capacity: 2048,
          columns: {
            x: { offset: 128 + 64, relOffset: 64, bytes: 8192, elemSize: 4, len: 2048 },
            y: { offset: 128 + 64 + 8192, relOffset: 64 + 8192, bytes: 8192, elemSize: 4, len: 2048 },
          },
        },
        // Single-column SoA table (capacity 256): 32B header + val (1024B) = 1056B (coalesces header + col)
        Flags: {
          baseOffset: 20_000,
          totalBytes: 32 + 1024,
          capacity: 256,
          columns: {
            flag: { offset: 20_032, relOffset: 32, bytes: 1024, elemSize: 1, len: 256 },
          },
        },
      },
    } as const;

    const tables = createTableBuffers(mock.device, layout, ["Particles", "Flags"] as const);
    const backingA = new ArrayBuffer(32_768);
    const backingB = new ArrayBuffer(32_768);
    const progA = { memory: { buffer: backingA } };
    const progB = { memory: { buffer: backingB } };

    // 1. Revision-gated activeRows upload on multi-column SoA table (10 active rows out of 2048)
    tables.uploadTable(progA, "Particles", { activeRows: 10, revision: 1 });
    expect(mock.writeBufferCalls.length).toBe(3); // header + x[0..10) + y[0..10)
    expect(mock.writeBufferCalls[0]).toEqual({
      buffer: tables.buffers.Particles,
      bufferOffset: 0,
      data: backingA,
      dataOffset: 128,
      size: 64,
    });
    expect(mock.writeBufferCalls[1]).toEqual({
      buffer: tables.buffers.Particles,
      bufferOffset: 64,
      data: backingA,
      dataOffset: 128 + 64,
      size: 40,
    });
    expect(mock.writeBufferCalls[2]).toEqual({
      buffer: tables.buffers.Particles,
      bufferOffset: 64 + 8192,
      data: backingA,
      dataOffset: 128 + 64 + 8192,
      size: 40,
    });

    // 2. Same revision & same/smaller activeRows across 120 Hz interpolated frames -> 0 writes!
    tables.uploadTable(progA, "Particles", { activeRows: 10, revision: 1 });
    tables.uploadTable(progA, "Particles", { activeRows: 8, revision: 1 });
    expect(mock.writeBufferCalls.length).toBe(3);

    // 3. Growing activeRows at same revision -> re-uploads
    tables.uploadTable(progA, "Particles", { activeRows: 15, revision: 1 });
    expect(mock.writeBufferCalls.length).toBe(6);
    expect(mock.writeBufferCalls[4]?.size).toBe(60);

    // 4. Advancing revision with activeRows: 0 -> uploads header only (0 column writes)
    tables.uploadTable(progA, "Particles", { activeRows: 0, revision: 2 });
    expect(mock.writeBufferCalls.length).toBe(7);
    expect(mock.writeBufferCalls[6]?.size).toBe(64);

    // 5. resetRevisions() forces upload even with identical revision
    tables.resetRevisions();
    tables.uploadTable(progA, "Particles", { activeRows: 0, revision: 2 });
    expect(mock.writeBufferCalls.length).toBe(8);

    // 6. New backing ArrayBuffer (memory grow / HMR) invalidates cached revision automatically
    tables.uploadTable(progB, "Particles", { activeRows: 0, revision: 2 });
    expect(mock.writeBufferCalls.length).toBe(9);
    expect(mock.writeBufferCalls[8]?.data).toBe(backingB);

    // 7. Single-column table coalesces header + 4-byte-aligned activeRows into 1 writeBuffer call
    //    5 bytes rounds up to 8 bytes -> 32 + 8 = 40 bytes total
    tables.uploadTable(progA, "Flags", { activeRows: 5, revision: 1 });
    expect(mock.writeBufferCalls.length).toBe(10);
    expect(mock.writeBufferCalls[9]).toEqual({
      buffer: tables.buffers.Flags,
      bufferOffset: 0,
      data: backingA,
      dataOffset: 20_000,
      size: 40,
    });

    // 8. Full-capacity activeRows uses single full-table writeBuffer
    tables.uploadTable(progA, "Particles", { activeRows: 2048, revision: 3 });
    expect(mock.writeBufferCalls.length).toBe(11);
    expect(mock.writeBufferCalls[10]?.size).toBe(64 + 8192 + 8192);

    // 9. uploadAll with revision skips unchanged tables on repeat calls
    tables.resetRevisions();
    const beforeAll = mock.writeBufferCalls.length;
    tables.uploadAll(progA, { revision: 10 });
    expect(mock.writeBufferCalls.length).toBe(beforeAll + 2);
    tables.uploadAll(progA, { revision: 10 });
    expect(mock.writeBufferCalls.length).toBe(beforeAll + 2);

    // 10. Zero-arg uploadTable clears revision gate and always uploads
    tables.uploadTable(progA, "Flags");
    expect(mock.writeBufferCalls.length).toBe(beforeAll + 3);
    tables.uploadTable(progA, "Flags", { revision: 10 });
    expect(mock.writeBufferCalls.length).toBe(beforeAll + 4);

    tables.destroy();
  });

  it("createTableBuffers allocates gpu hull tables from HULL_LAYOUT without Wasm memory", () => {
    const mock = createMockWebGpu();
    const layout = {
      tables: {
        Scene: { baseOffset: 64, totalBytes: 128, capacity: 1 },
        Volume: { baseOffset: 0, totalBytes: 65552, byteLength: 65552, capacity: 4096, gpuOnly: true },
      },
    } as const;
    const tables = createTableBuffers(mock.device, layout, ["Volume", "Scene"], { usage: 0x80 });
    expect(tables.buffers.Volume.size).toBe(65552);
    expect(tables.buffers.Volume.usage).toBe(0x88);
    expect(tables.buffers.Scene.usage).toBe(0x80);

    // The only write to the GPU-only buffer sets `_len`, which 1D kernels compare with their id.
    expect(mock.writeBufferCalls.length).toBe(1);
    const init = mock.writeBufferCalls[0];
    expect(init?.buffer).toBe(tables.buffers.Volume);
    expect(init?.bufferOffset).toBe(0);
    expect([...new Uint32Array(init?.data ?? new ArrayBuffer(0))]).toEqual([4096]);

    const prog = { memory: { buffer: new ArrayBuffer(256) } };
    tables.uploadAll(prog);
    expect(mock.writeBufferCalls.slice(1).map((c) => c.buffer)).toEqual([tables.buffers.Scene]);
    expect(() => tables.uploadTable(prog, "Volume")).toThrow("has no Wasm memory to upload");

    tables.destroy();
    tables.destroy();
    expect(mock.createdBuffers.map((b) => b.destroyed)).toEqual([1, 1]);
  });

  it("createTableBuffers destroys every buffer when the gpu hull length write throws", () => {
    const mock = createMockWebGpu();
    mock.device.queue.writeBuffer = () => {
      throw new Error("write failed");
    };
    const layout = {
      tables: {
        Scene: { baseOffset: 64, totalBytes: 128 },
        Volume: { totalBytes: 64, byteLength: 64, capacity: 4, gpuOnly: true },
      },
    } as const;
    expect(() => createTableBuffers(mock.device, layout, ["Scene", "Volume"])).toThrow("write failed");
    expect(mock.createdBuffers.map((b) => b.destroyed)).toEqual([1, 1]);
  });

  it("createPingPongBuffers alternates read and write, resets, and uploads to the read buffer", () => {
    const mock = createMockWebGpu();
    const pair = createPingPongBuffers(mock.device, { size: 64, label: "cells" });
    const [a, b] = pair.buffers;
    expect([a.label, b.label]).toEqual(["cells-a", "cells-b"]);
    expect([a.size, b.size]).toEqual([64, 64]);
    expect(a.usage).toBe(0x80 | 0x08 | 0x04);
    for (const [index, read, write] of [[0, a, b], [1, b, a], [0, a, b], [1, b, a]] as const) {
      expect(pair.index).toBe(index);
      expect(pair.read).toBe(read);
      expect(pair.write).toBe(write);
      pair.swap();
    }
    pair.swap();
    pair.reset();
    expect(pair.read).toBe(a);

    const backing = new Float32Array([0, 1, 2, 3]);
    pair.swap();
    pair.upload(backing.subarray(1, 3));
    pair.upload(backing.buffer);
    expect(mock.writeBufferCalls).toEqual([
      { buffer: b, bufferOffset: 0, data: backing.buffer, dataOffset: 4, size: 8 },
      { buffer: b, bufferOffset: 0, data: backing.buffer, dataOffset: undefined, size: undefined },
    ]);

    pair.dispose();
    pair.dispose();
    pair.upload(backing);
    expect(mock.createdBuffers.map((x) => x.destroyed)).toEqual([1, 1]);
    expect(mock.writeBufferCalls.length).toBe(2);
  });

  it("createPingPongBuffers sizes both buffers from a HULL_LAYOUT table", () => {
    const mock = createMockWebGpu();
    const layout = {
      tables: {
        Bodies: { baseOffset: 64, totalBytes: 512, capacity: 32 },
        Volume: { totalBytes: 96, byteLength: 96, capacity: 8, gpuOnly: true },
      },
    } as const;
    createPingPongBuffers(mock.device, { layout, table: "Bodies" });
    expect(mock.createdBuffers.map((b) => [b.label, b.size])).toEqual([["Bodies-a", 512], ["Bodies-b", 512]]);
    expect(mock.writeBufferCalls.length).toBe(0);

    const volume = createPingPongBuffers(mock.device, { layout, table: "Volume" });
    expect(volume.read.size).toBe(96);
    expect(mock.writeBufferCalls.map((c) => c.buffer)).toEqual([...volume.buffers]);
  });

  it("createPingPongBuffers leaks nothing when an allocation fails and rejects invalid sizes", () => {
    const mock = createMockWebGpu();
    const createBuffer = mock.device.createBuffer;
    mock.device.createBuffer = (descriptor) => {
      if (mock.createdBuffers.length === 1) throw new Error("second buffer failed");
      return createBuffer(descriptor);
    };
    expect(() => createPingPongBuffers(mock.device, { size: 16 })).toThrow("second buffer failed");
    expect(mock.createdBuffers.map((b) => b.destroyed)).toEqual([1]);
    for (const size of [0, -4, 6, 1.5, Number.NaN]) {
      expect(() => createPingPongBuffers(mock.device, { size })).toThrow(RangeError);
    }
    const layout: { tables: Record<string, { baseOffset: number; totalBytes: number }> } = { tables: {} };
    expect(() => createPingPongBuffers(mock.device, { layout, table: "Missing" })).toThrow(
      "Unknown Hull table in layout: Missing",
    );
    expect(mock.createdBuffers.length).toBe(1);
  });

  interface MockVolume {
    readonly label: string;
    readonly usage: number;
    readonly size: readonly number[];
    destroyed: number;
    createView(): { readonly of: string };
    destroy(): void;
  }

  function createVolumeDevice(failAt: { texture?: number; view?: number } = {}) {
    const textures: MockVolume[] = [];
    const writes: { readonly label: string; readonly z: number; readonly bytes: number; readonly rowBytes: number }[] = [];
    const device: VolumeDeviceLike<{ readonly of: string }, MockVolume> = {
      queue: {
        writeTexture(destination, data, dataLayout) {
          expect(data.every((byte) => byte === 0)).toBe(true);
          writes.push({
            label: destination.texture.label,
            z: destination.origin[2],
            bytes: data.byteLength,
            rowBytes: dataLayout.bytesPerRow,
          });
        },
      },
      createTexture(descriptor) {
        const ordinal = textures.length;
        if (ordinal === failAt.texture) throw new Error("texture failed");
        expect(descriptor.dimension).toBe("3d");
        const texture: MockVolume = {
          label: descriptor.label,
          usage: descriptor.usage,
          size: descriptor.size,
          destroyed: 0,
          createView() {
            if (ordinal === failAt.view) throw new Error("view failed");
            return { of: descriptor.label };
          },
          destroy() {
            this.destroyed += 1;
          },
        };
        textures.push(texture);
        return texture;
      },
    };
    return { device, textures, writes };
  }

  it("createVolumePair alternates textures and views, clears both volumes, and disposes one time", () => {
    const { device, textures, writes } = createVolumeDevice();
    const pair = createVolumePair(device, { size: [8, 4, 2], format: "rgba16float", label: "smoke" });
    expect(textures.map((t) => [t.label, t.size, t.usage])).toEqual([
      ["smoke-a", [8, 4, 2], 0x0f],
      ["smoke-b", [8, 4, 2], 0x0f],
    ]);
    const [a, b] = pair.textures;
    const [viewA, viewB] = pair.views;
    expect(pair.read).toBe(a);
    expect(pair.write).toBe(b);
    expect(pair.readView).toBe(viewA);
    expect(pair.writeView).toBe(viewB);
    pair.swap();
    expect(pair.index).toBe(1);
    expect(pair.read).toBe(b);
    expect(pair.write).toBe(a);
    expect(pair.readView).toBe(viewB);
    expect(pair.writeView).toBe(viewA);
    pair.swap();
    expect(pair.read).toBe(a);

    pair.clear();
    expect(writes).toEqual(
      ["smoke-a", "smoke-b"].flatMap((label) => [0, 1].map((z) => ({ label, z, bytes: 256, rowBytes: 64 }))),
    );
    pair.dispose();
    pair.dispose();
    pair.clear();
    expect(textures.map((t) => t.destroyed)).toEqual([1, 1]);
    expect(writes.length).toBe(4);
  });

  it("createVolumePair destroys partial textures when a texture or view fails", () => {
    for (const [failAt, message, destroyed] of [
      [{ texture: 1 }, "texture failed", [1]],
      [{ view: 0 }, "view failed", [1, 1]],
      [{ view: 1 }, "view failed", [1, 1]],
    ] as const) {
      const { device, textures } = createVolumeDevice(failAt);
      expect(() => createVolumePair(device, { size: [4, 4, 4], format: "r32float" })).toThrow(message);
      expect(textures.map((t) => t.destroyed)).toEqual([...destroyed]);
    }
    const { device, textures } = createVolumeDevice();
    for (const size of [[0, 4, 4], [4, 1.5, 4], [4, 4, -1]] as const) {
      expect(() => createVolumePair(device, { size, format: "r32float" })).toThrow(RangeError);
    }
    expect(textures.length).toBe(0);
  });

  it("pair helpers accept a native GPUDevice and infer native resource types", () => {
    const typed = (device: GPUDevice) => {
      const buffer: GPUBuffer = createPingPongBuffers(device, { size: 16 }).read;
      const volume = createVolumePair(device, { size: [4, 4, 4], format: "rgba16float" });
      const texture: GPUTexture = volume.read;
      const view: GPUTextureView = volume.readView;
      return { buffer, texture, view };
    };
    expect(typed).toBeFunction();
  });

  it("createMipPyramid clamps mip levels, creates per-level views/sizes, and destroys cleanly", () => {
    const mock = createMockWebGpu();
    const pyr = createMipPyramid(mock.device, {
      width: 16,
      height: 8,
      format: "rg11b10ufloat",
      levels: 10, // clamped to floor(log2(16)) + 1 = 5
      label: "bloom",
    });

    expect(pyr.levels).toBe(5);
    expect(pyr.views.length).toBe(5);
    expect(pyr.sizes).toEqual([
      { width: 16, height: 8 },
      { width: 8, height: 4 },
      { width: 4, height: 2 },
      { width: 2, height: 1 },
      { width: 1, height: 1 },
    ]);
    expect(pyr.views[2]?.descriptor).toEqual({ baseMipLevel: 2, mipLevelCount: 1 });

    pyr.destroy();
    pyr.destroy();
    expect(pyr.texture.destroyed).toBe(1);
  });

  it("createMsaaTarget enforces storeOp: 'discard' by construction and records 0 TBDR violations", () => {
    const mock = createMockWebGpu();
    const guard = installGpuLeakGuard(mock.device, { exposeGlobal: false });

    expect(() =>
      createMsaaTarget(mock.device, { width: 128, height: 128, format: "rgba16float", samples: 1 }),
    ).toThrow(RangeError);

    const msaa = createMsaaTarget(mock.device, {
      width: 640,
      height: 360,
      format: "rg11b10ufloat",
      samples: 4,
      label: "hdr",
    });

    const att = msaa.colorAttachment({ r: 0.1, g: 0.2, b: 0.3, a: 1 });
    expect(att.storeOp).toBe("discard");
    expect(att.view).toBe(msaa.msaaView);
    expect(att.resolveTarget).toBe(msaa.resolveView);

    const enc = mock.device.createCommandEncoder();
    enc.beginRenderPass({ colorAttachments: [att] });
    expect(guard.getStats().msaaStoreViolations).toBe(0);

    msaa.destroy();
    msaa.destroy();
    expect(msaa.msaaTexture.destroyed).toBe(1);
    expect(msaa.resolveTexture.destroyed).toBe(1);
    expect(guard.getStats().liveTextures).toBe(0);
    guard.dispose();
  });

  it("createGpuGraph composes shaders, pipelines, resize targets, timer, and zero-leak disposal", async () => {
    const mock = createMockWebGpu({ clientWidth: 800, clientHeight: 600 });
    const ctx = await createGpuContext(mock.canvas, {
      gpu: mock.gpu,
      leakGuard: { exposeGlobal: false },
    });

    let pipelineDestroyed = 0;
    let targetCreations = 0;

    const graph = await createGpuGraph(ctx, {
      shaders: {
        sim: "@compute fn main() {}",
        draw: "@fragment fn main() {}",
      },
      passes: ["sim", "draw"],
      createPipelines: () => ({
        tag: "pipelines",
        destroy() {
          pipelineDestroyed += 1;
        },
      }),
      createTargets: (width, height) => {
        targetCreations += 1;
        const pyramid = createMipPyramid(ctx.device, {
          width,
          height,
          format: ctx.hdrFormat,
          levels: 4,
        });
        const msaa = createMsaaTarget(ctx.device, {
          width,
          height,
          format: ctx.hdrFormat,
          samples: 4,
        });
        return {
          pyramid,
          msaa,
          destroy() {
            pyramid.destroy();
            msaa.destroy();
          },
        };
      },
    });

    expect(targetCreations).toBe(1);
    expect(graph.timer.supported).toBe(true);
    expect(graph.targets.pyramid.width).toBe(800);
    expect(graph.guard?.getDeltaSinceBaseline().liveTexturesDelta).toBe(0);

    // Resize to same dimensions -> no target churn
    graph.resize({ dpr: 1 });
    expect(targetCreations).toBe(1);

    // Resize to DPR 2 -> destroys old targets and creates new ones with zero net texture leak
    const nextSize = graph.resize({ dpr: 2 });
    expect(nextSize.width).toBe(1600);
    expect(targetCreations).toBe(2);
    expect(graph.guard?.getDeltaSinceBaseline().liveTexturesDelta).toBe(0);

    graph.dispose();
    graph.dispose();
    expect(graph.disposed).toBe(true);
    expect(pipelineDestroyed).toBe(1);
    expect(ctx.guard?.getStats().liveTextures).toBe(0);
    ctx.dispose();
  });

  it("createGpuGraph cleans up partial resources if createPipelines throws", async () => {
    const mock = createMockWebGpu();
    const ctx = await createGpuContext(mock.canvas, {
      gpu: mock.gpu,
      leakGuard: { exposeGlobal: false },
    });

    await expect(
      createGpuGraph(ctx, {
        shaders: { main: "@compute fn main() {}" },
        passes: ["main"],
        createPipelines: async () => {
          throw new Error("pipeline compile failed");
        },
        createTargets: () => ({ destroy() {} }),
      }),
    ).rejects.toThrow("pipeline compile failed");

    expect(ctx.guard?.getStats().liveBuffers).toBe(0);
    ctx.dispose();
  });

  it("holds no timer resources while a cancelled pipeline is still compiling", async () => {
    const mock = createMockWebGpu({ adapterFeatures: ["timestamp-query"] });
    const ctx = await createGpuContext(mock.canvas, { gpu: mock.gpu, leakGuard: false });
    const controller = new AbortController();
    const entered = Promise.withResolvers<void>();
    const resume = Promise.withResolvers<void>();
    const createBuffer = ctx.device.createBuffer;
    let destroyed = 0;
    const mounting = createGpuGraph(ctx, {
      signal: controller.signal,
      shaders: { main: "@compute fn main() {}" },
      passes: ["main"],
      async createPipelines() {
        entered.resolve();
        await resume.promise;
        return { destroy() { destroyed++; } };
      },
      createTargets() { throw new Error("unexpected targets"); },
    });
    await entered.promise;
    controller.abort(new Error("unmounted"));
    expect(mock.createdBuffers).toHaveLength(0);
    expect(ctx.device.createBuffer).toBe(createBuffer);
    resume.resolve();
    await expect(mounting).rejects.toThrow("unmounted");
    expect(destroyed).toBe(1);
    ctx.dispose();
  });

  it("destroys earlier resources when a later allocation step throws", () => {
    const mock = createMockWebGpu();
    const layout: { tables: Record<string, { baseOffset: number; totalBytes: number }> } = {
      tables: { Scene: { baseOffset: 0, totalBytes: 64 } },
    };
    expect(() => createTableBuffers(mock.device, layout, ["Scene", "Missing"])).toThrow(
      "Unknown Hull table in layout: Missing",
    );
    expect(mock.createdBuffers.map((b) => b.destroyed)).toEqual([1]);

    const createTexture = mock.device.createTexture;
    mock.device.createTexture = (descriptor) => {
      if (descriptor.sampleCount === 1) throw new Error("resolve failed");
      const texture = createTexture(descriptor);
      if (descriptor.mipLevelCount !== undefined) {
        texture.createView = () => {
          throw new Error("view failed");
        };
      }
      return texture;
    };
    const size = { width: 8, height: 8, format: "rgba16float" } as const;
    expect(() => createMsaaTarget(mock.device, size)).toThrow("resolve failed");
    expect(() => createMipPyramid(mock.device, { ...size, levels: 2 })).toThrow("view failed");
    expect(mock.createdTextures.map((t) => t.destroyed)).toEqual([1, 1]);
  });

  it("createGpuGraph.dispose releases the timer and its own guard when a cleanup throws", async () => {
    const mock = createMockWebGpu();
    const ctx = await createGpuContext(mock.canvas, { gpu: mock.gpu, leakGuard: false });
    const createBuffer = ctx.device.createBuffer;
    const graph = await createGpuGraph(ctx, {
      shaders: { main: "@compute fn main() {}" },
      passes: ["main"],
      createTargets: () => ({
        destroy() {
          throw new Error("target destroy failed");
        },
      }),
      onDispose() {
        throw new Error("onDispose failed");
      },
    });
    expect(() => graph.dispose()).toThrow("target destroy failed");
    expect(mock.createdBuffers.map((b) => b.destroyed)).toEqual([1, 1, 1]);
    expect(ctx.device.createBuffer).toBe(createBuffer);
    ctx.dispose();
  });

  it("createGpuGraph.resize retries after createTargets throws and never destroys targets twice", async () => {
    const mock = createMockWebGpu({ clientWidth: 100, clientHeight: 100 });
    const ctx = await createGpuContext(mock.canvas, { gpu: mock.gpu, leakGuard: false });
    const destroyed: number[] = [];
    let fail = false;
    const graph = await createGpuGraph(ctx, {
      shaders: {},
      createTargets: () => {
        if (fail) throw new Error("targets failed");
        const id = destroyed.push(0) - 1;
        return {
          destroy() {
            destroyed[id] = (destroyed[id] ?? 0) + 1;
          },
        };
      },
    });
    fail = true;
    expect(() => graph.resize({ dpr: 2 })).toThrow("targets failed");
    expect(() => graph.resize({ dpr: 2 })).toThrow("targets failed");
    expect(destroyed).toEqual([1]);
    fail = false;
    expect(graph.resize({ dpr: 2 }).width).toBe(200);
    expect(destroyed).toEqual([1, 0]);
    fail = true;
    expect(() => graph.resize({ dpr: 1 })).toThrow("targets failed");
    graph.dispose();
    expect(destroyed).toEqual([1, 1]);
    ctx.dispose();
  });
});

// =============================================================================
// 7. createViewportHost & applyPanelViewport
// =============================================================================

describe("createViewportHost", () => {
  function createMockEventTarget() {
    const listeners = new Map<string, Set<EventListener>>();
    return {
      listeners,
      addEventListener(type: string, listener: EventListenerOrEventListenerObject) {
        if (typeof listener !== "function") return;
        let set = listeners.get(type);
        if (!set) {
          set = new Set();
          listeners.set(type, set);
        }
        set.add(listener);
      },
      removeEventListener(type: string, listener: EventListenerOrEventListenerObject) {
        if (typeof listener !== "function") return;
        listeners.get(type)?.delete(listener);
      },
      dispatch(type: string, payload: Record<string, unknown> = {}) {
        const set = listeners.get(type);
        if (!set) return;
        const event = Object.assign(new Event(type), payload);
        for (const fn of Array.from(set)) {
          fn(event);
        }
      },
    };
  }

  it("tracks panel rects, clips scissor rects, computes 1-panel lookahead entering, and re-projects stationary pointers on scroll", () => {
    const winBus = createMockEventTarget();
    const mediaBus = createMockEventTarget();
    let reducedMatches = false;
    let scrollY = 0;

    const media: ViewportMediaQueryListLike = {
      get matches() {
        return reducedMatches;
      },
      addEventListener: mediaBus.addEventListener,
      removeEventListener: mediaBus.removeEventListener,
    };

    const win: ViewportWindowLike = {
      get scrollX() {
        return 0;
      },
      get scrollY() {
        return scrollY;
      },
      addEventListener: winBus.addEventListener,
      removeEventListener: winBus.removeEventListener,
      matchMedia: () => media,
    };

    const makePanelEl = (initial: ViewportRectLike) => {
      const bus = createMockEventTarget();
      let rect = initial;
      const el: ViewportElementLike & {
        setRect(r: ViewportRectLike): void;
        dispatch: typeof bus.dispatch;
        listenerCount(): number;
      } = {
        getBoundingClientRect: () => ({
          left: rect.left,
          top: rect.top - scrollY,
          width: rect.width,
          height: rect.height,
        }),
        addEventListener: bus.addEventListener,
        removeEventListener: bus.removeEventListener,
        setRect(r) {
          rect = r;
        },
        dispatch: bus.dispatch,
        listenerCount() {
          let total = 0;
          for (const s of bus.listeners.values()) total += s.size;
          return total;
        },
      };
      return el;
    };

    // Viewport canvas: 500x400 CSS @ DPR 2 -> 1000x800 physical
    const canvas = { width: 1000, height: 800 };
    const ctx = {
      canvas,
      resize: () => ({ width: canvas.width, height: canvas.height, dpr: 2 }),
    };

    // Three panels stacked vertically in CSS coords (each 200x200 CSS = 400x400 physical)
    // Panel A: y=50..250 (visible)
    // Panel B: y=500..700 (offscreen, 100px below fold -> within 1-panel lookahead of 200px!)
    // Panel C: y=1000..1200 (far offscreen -> NOT near)
    const elA = makePanelEl({ left: 100, top: 50, width: 200, height: 200 });
    const elB = makePanelEl({ left: 100, top: 500, width: 200, height: 200 });
    const elC = makePanelEl({ left: 100, top: 1000, width: 200, height: 200 });

    let roDisconnected = 0;
    let roCallback: (() => void) | undefined;
    class MockResizeObserver implements ViewportResizeObserverLike {
      constructor(cb: () => void) {
        roCallback = cb;
      }
      observe() {}
      disconnect() {
        roDisconnected += 1;
      }
    }

    const motionEvents: boolean[] = [];
    const measurements: string[][] = [];
    const host = createViewportHost(
      ctx,
      [
        { id: "a", element: elA },
        { id: "b", element: elB },
        { id: "c", element: elC },
      ] as const,
      {
        window: win,
        document: { body: null },
        ResizeObserver: MockResizeObserver,
        onMotionChange: (p) => motionEvents.push(p),
        onMeasure(snapshot, current) {
          const id: "a" | "b" | "c" | undefined = snapshot.visible[0]?.id;
          if (id) expect(current.getPanel(id)).toBe(snapshot.visible[0]);
          measurements.push(current.panels.filter((p) => p.entering).map((p) => p.id));
        },
      },
    );

    const a = host.getPanel("a");
    const b = host.getPanel("b");
    const c = host.getPanel("c");
    expect(measurements).toEqual([["a", "b"]]);
    expect(a?.visible).toBe(true);
    expect(a?.near).toBe(true);
    expect(a?.entering).toBe(true); // first measure frame
    expect(b?.visible).toBe(false);
    expect(b?.near).toBe(true); // within 1-panel lookahead
    expect(b?.entering).toBe(true);
    expect(c?.visible).toBe(false);
    expect(c?.near).toBe(false);
    expect(c?.entering).toBe(false);

    // Second update: entering flips to false (one-shot reset flag)
    const snap2 = host.update();
    expect(snap2.visible.map((p) => p.id)).toEqual(["a"]);
    expect(snap2.anyEntering).toBe(false);
    expect(a?.entering).toBe(false);
    expect(b?.entering).toBe(false);

    // Pointer enters center of panel A (CSS x=200, y=150 -> aimX=0, aimY=0)
    elA.dispatch("pointerenter", { isPrimary: true, clientX: 200, clientY: 150 });
    expect(a?.over).toBe(true);
    expect(a?.aimX).toBeCloseTo(0, 5);
    expect(a?.aimY).toBeCloseTo(0, 5);

    // Scroll down by 50 CSS px under a stationary pointer (clientY stays 150, doc Y is now 200 -> 75% down panel A -> aimY = +0.25)
    scrollY = 50;
    winBus.dispatch("scroll");
    expect(a?.aimY).toBeCloseTo(0.25, 5);

    // Scroll far enough that panel A is partially above top edge (scrollY = 150 -> A top = 50-150 = -100 CSS = -200 physical)
    // and panel C enters lookahead!
    scrollY = 150;
    const snap3 = host.update();
    expect(a?.viewportTop).toBe(-200);
    expect(a?.scissorX).toBe(200);
    expect(a?.scissorY).toBe(0);
    expect(a?.scissorWidth).toBe(400);
    expect(a?.scissorHeight).toBe(200); // clipped to bottom half of panel A

    // Verify applyToPass keeps unclipped viewport (-200) + clipped scissor (0, height 200)
    const passCalls: string[] = [];
    const pass: ViewportRenderPassLike = {
      setViewport(x, y, w, h) {
        passCalls.push(`vp:${x},${y},${w},${h}`);
      },
      setScissorRect(x, y, w, h) {
        passCalls.push(`sc:${x},${y},${w},${h}`);
      },
    };
    expect(a && host.applyToPass(pass, a)).toBe(true);
    expect(passCalls).toEqual(["vp:200,-200,400,400", "sc:200,0,400,200"]);

    // Verify scaled mip pass sets ONLY scaled scissor rect (no setViewport)
    passCalls.length = 0;
    expect(a && applyPanelViewport(pass, a, 1000, 800, 0.5, 0.5)).toBe(true);
    expect(passCalls).toEqual(["sc:100,0,200,100"]);

    // Scroll to y = 500 -> panel C (top 1000 CSS = 2000 phys, offset 1000 phys -> vTop 1000 < canvasH 800 + margin 400) enters lookahead!
    scrollY = 500;
    const snap4 = host.update();
    expect(c?.near).toBe(true);
    expect(c?.entering).toBe(true);
    expect(snap4.anyEntering).toBe(true);

    // ResizeObserver callback re-measures
    elA.setRect({ left: 100, top: 50, width: 250, height: 200 });
    roCallback?.();
    expect(a?.width).toBe(500);

    // prefers-reduced-motion pauses and clears pointer hover
    reducedMatches = true;
    mediaBus.dispatch("change");
    expect(host.reducedMotion).toBe(true);
    expect(host.paused).toBe(true);
    expect(a?.over).toBe(false);
    expect(motionEvents).toEqual([true]);

    // Paused hosts need the resize snapshot immediately, without a running loop.
    elB.setRect({ left: 100, top: 500, width: 210, height: 200 });
    roCallback?.();
    expect(measurements.at(-1)).toEqual(["b"]);
    expect(host.update().anyEntering).toBe(false);

    // Dispose disconnects observer and detaches every listener
    host.dispose();
    host.dispose();
    expect(host.disposed).toBe(true);
    expect(roDisconnected).toBe(1);
    expect(elA.listenerCount()).toBe(0);
    const specs = [{ id: "a", element: elA }];
    expect(() => createViewportHost(ctx, specs, {
      window: win, ResizeObserver: MockResizeObserver, onMeasure() { throw new Error("draw failed"); },
    })).toThrow("draw failed");
    expect(roDisconnected).toBe(2);
    expect(elA.listenerCount()).toBe(0);
    expect(() => createViewportHost(ctx, specs, {
      window: win, signal: AbortSignal.abort(new Error("gone")),
    })).toThrow("gone");
    expect(elA.listenerCount()).toBe(0);
    class ThrowingResizeObserver extends MockResizeObserver {
      override observe() { throw new Error("observe failed"); }
    }
    expect(() => createViewportHost(ctx, specs, {
      window: win, ResizeObserver: ThrowingResizeObserver,
    })).toThrow("observe failed");
    expect(roDisconnected).toBe(3);
    expect(elA.listenerCount()).toBe(0);
  });
});

// =============================================================================
// 8. createShaderBindGroup & createRenderBindGroup
// =============================================================================

describe("createShaderBindGroup & createRenderBindGroup", () => {
  interface MockBindGroupLayout {
    readonly groupIndex: number;
  }

  interface MockSampler {
    readonly __brand: "GPUSampler";
    readonly label: string;
  }

  interface MockBindingTextureView {
    readonly __brand: "GPUTextureView";
    readonly label: string;
  }

  interface MockExternalResource {
    readonly tag: "external";
  }

  type MockEntryResource =
    | GPUBufferBindingLike<MockBuffer>
    | MockBindingTextureView
    | MockSampler
    | MockExternalResource;

  interface MockRecordedBindGroup {
    readonly descriptor: BindGroupDescriptorLike<MockBindGroupLayout, MockEntryResource>;
  }

  function createMockBindingHarness() {
    const created: MockRecordedBindGroup[] = [];
    const requestedLayouts: number[] = [];

    const device = {
      createBindGroup(
        descriptor: BindGroupDescriptorLike<MockBindGroupLayout, MockEntryResource>,
      ): MockRecordedBindGroup {
        const record: MockRecordedBindGroup = { descriptor };
        created.push(record);
        return record;
      },
    };

    const pipeline = {
      getBindGroupLayout(index: number): MockBindGroupLayout {
        requestedLayouts.push(index);
        return { groupIndex: index };
      },
    };

    const makeBuffer = (label: string, size: number): MockBuffer => ({
      label,
      size,
      usage: 0x80,
      destroyed: 0,
      unmapped: 0,
      data: new ArrayBuffer(size),
      async mapAsync() {},
      getMappedRange() {
        return this.data;
      },
      unmap() {},
      destroy() {},
    });

    const makeView = (label: string): MockBindingTextureView => ({
      __brand: "GPUTextureView",
      label,
    });

    const makeSampler = (label: string): MockSampler => ({
      __brand: "GPUSampler",
      label,
    });

    return { device, pipeline, created, requestedLayouts, makeBuffer, makeView, makeSampler };
  }

  it("auto-wraps raw buffers, preserves explicit { buffer, offset, size }, sorts entries, and filters by group", () => {
    const harness = createMockBindingHarness();
    const bindings = {
      // Deliberately out of binding order and spanning group 0 + group 1
      bodies: { group: 0, binding: 2, kind: "storage" },
      scene: { group: 0, binding: 0, kind: "uniform" },
      albedo: { group: 0, binding: 1, kind: "texture" },
      bloomTex: { group: 1, binding: 1, kind: "storage_texture" },
      linear: { group: 1, binding: 0, kind: "sampler" },
      ext: { group: 1, binding: 2, kind: "other" },
    } as const satisfies ShaderBindingMap;

    const sceneBuf = harness.makeBuffer("scene", 64);
    const bodiesBuf = harness.makeBuffer("bodies", 1024);
    const albedoView = harness.makeView("albedo");
    const bloomView = harness.makeView("bloom");
    const linearSampler = harness.makeSampler("linear");
    const extResource: MockExternalResource = { tag: "external" };

    const bg0 = createShaderBindGroup(
      harness.device,
      harness.pipeline,
      bindings,
      0,
      {
        scene: sceneBuf,
        albedo: albedoView,
        bodies: { buffer: bodiesBuf, offset: 128, size: 512 },
      },
      { label: "pass-group-0" },
    );

    expect(harness.requestedLayouts).toEqual([0]);
    expect(bg0.descriptor.label).toBe("pass-group-0");
    expect(bg0.descriptor.layout).toEqual({ groupIndex: 0 });
    expect(bg0.descriptor.entries).toEqual([
      { binding: 0, resource: { buffer: sceneBuf } },
      { binding: 1, resource: albedoView },
      { binding: 2, resource: { buffer: bodiesBuf, offset: 128, size: 512 } },
    ]);

    const bg1 = createShaderBindGroup(harness.device, harness.pipeline, bindings, 1, {
      linear: linearSampler,
      bloomTex: bloomView,
      ext: extResource,
    });

    expect(harness.requestedLayouts).toEqual([0, 1]);
    expect("label" in bg1.descriptor).toBe(false);
    expect(bg1.descriptor.layout).toEqual({ groupIndex: 1 });
    expect(bg1.descriptor.entries).toEqual([
      { binding: 0, resource: linearSampler },
      { binding: 1, resource: bloomView },
      { binding: 2, resource: extResource },
    ]);
  });

  it("merges shared + disjoint vertex and fragment bindings in createRenderBindGroup and deduplicates identical slots", () => {
    const harness = createMockBindingHarness();
    const vertexBindings = {
      scene: { group: 0, binding: 0, kind: "uniform" },
      instances: { group: 0, binding: 1, kind: "storage" },
      vertOnlyGroup1: { group: 1, binding: 0, kind: "uniform" },
    } as const satisfies ShaderBindingMap;

    const fragmentBindings = {
      scene: { group: 0, binding: 0, kind: "uniform" },
      linear: { group: 0, binding: 3, kind: "sampler" },
      albedo: { group: 0, binding: 2, kind: "texture" },
    } as const satisfies ShaderBindingMap;

    const sceneBuf = harness.makeBuffer("scene", 64);
    const instancesBuf = harness.makeBuffer("instances", 2048);
    const albedoView = harness.makeView("albedo");
    const linearSampler = harness.makeSampler("linear");

    const bg0 = createRenderBindGroup(
      harness.device,
      harness.pipeline,
      vertexBindings,
      fragmentBindings,
      0,
      {
        scene: sceneBuf,
        instances: { buffer: instancesBuf, offset: 256 },
        albedo: albedoView,
        linear: linearSampler,
      },
      { label: "render-g0" },
    );

    expect(bg0.descriptor.label).toBe("render-g0");
    expect(bg0.descriptor.layout).toEqual({ groupIndex: 0 });
    expect(bg0.descriptor.entries).toEqual([
      { binding: 0, resource: { buffer: sceneBuf } },
      { binding: 1, resource: { buffer: instancesBuf, offset: 256 } },
      { binding: 2, resource: albedoView },
      { binding: 3, resource: linearSampler },
    ]);

    // Group 1 exists only in vertexBindings -> succeeds cleanly
    const vertUniformBuf = harness.makeBuffer("vert-g1", 32);
    const bg1 = createRenderBindGroup(
      harness.device,
      harness.pipeline,
      vertexBindings,
      fragmentBindings,
      1,
      { vertOnlyGroup1: vertUniformBuf },
    );
    expect(bg1.descriptor.entries).toEqual([{ binding: 0, resource: { buffer: vertUniformBuf } }]);
  });

  it("fails fast on conflicting slots, missing required resources, invalid buffer bindings, or empty groups", () => {
    const harness = createMockBindingHarness();
    const sceneBuf = harness.makeBuffer("scene", 64);
    const otherBuf = harness.makeBuffer("other", 64);

    // Conflicting name on same (group, binding)
    const vertA = {
      camera: { group: 0, binding: 0, kind: "uniform" },
    } as const satisfies ShaderBindingMap;
    const fragA = {
      scene: { group: 0, binding: 0, kind: "uniform" },
    } as const satisfies ShaderBindingMap;
    expect(() =>
      createRenderBindGroup(harness.device, harness.pipeline, vertA, fragA, 0, {
        camera: sceneBuf,
        scene: otherBuf,
      }),
    ).toThrow('Conflicting shader binding at @group(0) @binding(0): "camera" (uniform) vs "scene" (uniform)');

    // Conflicting kind on same (group, binding)
    const vertB = {
      data: { group: 0, binding: 0, kind: "uniform" },
    } as const satisfies ShaderBindingMap;
    const fragB = {
      data: { group: 0, binding: 0, kind: "storage" },
    } as const satisfies ShaderBindingMap;
    expect(() =>
      createRenderBindGroup(harness.device, harness.pipeline, vertB, fragB, 0, {
        data: sceneBuf,
      }),
    ).toThrow('Conflicting shader binding at @group(0) @binding(0): "data" (uniform) vs "data" (storage)');

    // Conflicting binding index for the same name in the same group
    const vertC = {
      scene: { group: 0, binding: 0, kind: "uniform" },
    } as const satisfies ShaderBindingMap;
    const fragC = {
      scene: { group: 0, binding: 1, kind: "uniform" },
    } as const satisfies ShaderBindingMap;
    expect(() =>
      createRenderBindGroup(harness.device, harness.pipeline, vertC, fragC, 0, {
        scene: sceneBuf,
      }),
    ).toThrow('Conflicting shader binding name "scene" in @group(0): @binding(0) (uniform) vs @binding(1) (uniform)');

    // Conflicting duplicate slot within a single binding map
    const dupSingle = {
      a: { group: 0, binding: 0, kind: "uniform" },
      b: { group: 0, binding: 0, kind: "storage" },
    } as const satisfies ShaderBindingMap;
    expect(() =>
      createShaderBindGroup(harness.device, harness.pipeline, dupSingle, 0, {
        a: sceneBuf,
        b: otherBuf,
      }),
    ).toThrow('Conflicting shader binding at @group(0) @binding(0): "a" (uniform) vs "b" (storage)');

    // Inline binding map without `as const` preserves literal group/kind inference
    const inlineBg = createShaderBindGroup(
      harness.device,
      harness.pipeline,
      { scene: { group: 0, binding: 0, kind: "uniform" } },
      0,
      { scene: sceneBuf },
    );
    expect(inlineBg.descriptor.entries).toEqual([{ binding: 0, resource: { buffer: sceneBuf } }]);

    // Empty group throws at runtime when called with dynamic ShaderBindingMap / number group
    const dynamicBindings: ShaderBindingMap = vertA;
    const dynamicFragBindings: ShaderBindingMap = fragA;
    const missingGroup2: number = 2;
    const missingGroup3: number = 3;
    expect(() =>
      createShaderBindGroup(harness.device, harness.pipeline, dynamicBindings, missingGroup2, {}),
    ).toThrow("No shader bindings found for bind group 2");
    expect(() =>
      createRenderBindGroup(
        harness.device,
        harness.pipeline,
        dynamicBindings,
        dynamicFragBindings,
        missingGroup3,
        {},
      ),
    ).toThrow("No shader bindings found for bind group 3");

    // Missing required resource at runtime (e.g. untyped JS caller or undefined property)
    const untypedDevice = {
      createBindGroup(descriptor: BindGroupDescriptorLike<MockBindGroupLayout, unknown>) {
        return { descriptor };
      },
    };
    const dynamicGroup: number = 0;
    expect(() =>
      createShaderBindGroup(untypedDevice, harness.pipeline, dynamicBindings, dynamicGroup, {}),
    ).toThrow('Missing resource for shader binding "camera" (@group(0) @binding(0), kind: uniform)');

    // Broken buffer binding object with undefined buffer
    expect(() =>
      createShaderBindGroup(untypedDevice, harness.pipeline, dynamicBindings, dynamicGroup, {
        camera: { buffer: undefined },
      }),
    ).toThrow('Invalid buffer binding for shader binding "camera" (@group(0) @binding(0)): missing buffer');
  });
});

// =============================================================================
// 9. Framework Lifecycle Hooks (@hull-lang/sdk/solid & @hull-lang/sdk/react)
// =============================================================================

describe("framework lifecycle hooks", () => {
  it("createHullStage mounts on Solid 2 onSettled, transitions loading -> live, aborts on retry/unmount, and handles fallback", async () => {
    const fakeCanvas = {} as HTMLCanvasElement;
    const events: string[] = [];

    let disposeRoot: (() => void) | undefined;
    let stage: ReturnType<typeof createHullStage> | undefined;
    let attempt = 0;

    createRoot((dispose) => {
      disposeRoot = dispose;
      stage = createHullStage(
        () => fakeCanvas,
        async (_canvas, { signal, fallback }) => {
          attempt += 1;
          const runId = attempt;
          events.push(`mount:${runId}`);
          signal.addEventListener("abort", () => events.push(`abort:${runId}`), { once: true });
          if (runId === 2) {
            fallback("no webgpu");
            return;
          }
          return () => events.push(`cleanup:${runId}`);
        },
      );
    });

    flush();
    await new Promise((r) => setTimeout(r, 10));

    expect(stage?.status()).toBe("live");
    expect(events).toEqual(["mount:1"]);

    // Retry aborts run 1, runs cleanup, then hits fallback on run 2
    stage?.retry();
    await new Promise((r) => setTimeout(r, 10));
    expect(stage?.status()).toBe("fallback");
    expect(events).toEqual(["mount:1", "abort:1", "cleanup:1", "mount:2", "abort:2"]);

    // Retry again succeeds on run 3, then root disposal aborts cleanly
    stage?.retry();
    await new Promise((r) => setTimeout(r, 10));
    expect(stage?.status()).toBe("live");
    disposeRoot?.();
    expect(events).toEqual([
      "mount:1",
      "abort:1",
      "cleanup:1",
      "mount:2",
      "abort:2",
      "mount:3",
      "abort:3",
      "cleanup:3",
    ]);
  });

  it("createHullStage catches thrown mount errors, reports via onError, and transitions to fallback", async () => {
    const fakeCanvas = {} as HTMLCanvasElement;
    const errors: unknown[] = [];
    let disposeRoot: (() => void) | undefined;
    let stage: ReturnType<typeof createHullStage> | undefined;

    createRoot((dispose) => {
      disposeRoot = dispose;
      stage = createHullStage(
        () => fakeCanvas,
        async () => {
          throw new Error("adapter lost");
        },
        { onError: (e) => errors.push(e) },
      );
    });

    flush();
    await new Promise((r) => setTimeout(r, 10));

    expect(stage?.status()).toBe("fallback");
    expect(errors.length).toBe(1);
    disposeRoot?.();
  });

  it("createHullStage never mounts when the root is disposed before the mount microtask", async () => {
    const fakeCanvas = {} as HTMLCanvasElement;
    let mounts = 0;
    createRoot((dispose) => {
      createHullStage(() => fakeCanvas, () => {
        mounts += 1;
      });
      flush();
      dispose();
    });
    await new Promise((r) => setTimeout(r, 10));
    expect(mounts).toBe(0);
  });

  it("useHullStage mounts once across a StrictMode setup/cleanup/setup cycle", async () => {
    // No React renderer is installed, so drive the hook through React's own dispatcher slot.
    const internals = Reflect.get(
      React,
      "__CLIENT_INTERNALS_DO_NOT_USE_OR_WARN_USERS_THEY_CANNOT_UPGRADE",
    );
    const effects: (() => (() => void) | undefined)[] = [];
    const previous = internals.H;
    internals.H = {
      useState: (initial: unknown) => [initial, () => {}],
      useRef: (current: unknown) => ({ current }),
      useCallback: (fn: unknown) => fn,
      useEffect: (effect: () => (() => void) | undefined) => effects.push(effect),
    };
    const canvasRef = { current: {} as HTMLCanvasElement };
    const signals: AbortSignal[] = [];
    try {
      useHullStage(canvasRef, (_canvas, { signal }) => {
        signals.push(signal);
      });
    } finally {
      internals.H = previous;
    }

    const effect = effects[0];
    effect?.()?.();
    const unmount = effect?.();
    await new Promise((r) => setTimeout(r, 10));
    expect(signals.map((s) => s.aborted)).toEqual([false]);
    unmount?.();
    expect(signals.map((s) => s.aborted)).toEqual([true]);
  });

  it("exports useHullStage from @hull-lang/sdk/react", () => {
    expect(typeof useHullStage).toBe("function");
  });

  it("typechecks end-to-end against real browser HTMLCanvasElement & WebGPU types", () => {
    // Compile-time verification only (never invoked in headless Bun)
    const verifyBrowserTypes = async (canvas: HTMLCanvasElement, panelEl: HTMLElement) => {
      const ctx = await createGpuContext(canvas) satisfies GpuContext;
      const withOptions = await createGpuContext(canvas, { minSize: 64 }) satisfies GpuContext;
      withOptions.dispose();
      const _device: GPUDevice = ctx.device;
      const _view: GPUTextureView = ctx.getCurrentView();
      const layout = { tables: { Scene: { baseOffset: 0, totalBytes: 64 } } } as const;
      const tables = createTableBuffers(_device, layout, ["Scene"] as const);
      const _sceneBuf: GPUBuffer = tables.buffers.Scene;
      const graph = await createGpuGraph(ctx, {
        shaders: { main: "@compute fn main() {}" },
        passes: ["main"],
        createTargets: (w, h) => {
          const pyr = createMipPyramid(_device, { width: w, height: h, format: ctx.hdrFormat, levels: 4 });
          const msaa = createMsaaTarget(_device, { width: w, height: h, format: ctx.hdrFormat });
          const _att: GPURenderPassColorAttachment = msaa.colorAttachment();
          void _att;
          return {
            pyr,
            msaa,
            destroy() {
              pyr.destroy();
              msaa.destroy();
            },
          };
        },
      });
      const computePipeline: GPUComputePipeline = _device.createComputePipeline({
        layout: "auto",
        compute: { module: graph.modules.main, entryPoint: "main" },
      });
      const renderPipeline: GPURenderPipeline = _device.createRenderPipeline({
        layout: "auto",
        vertex: { module: graph.modules.main, entryPoint: "vs" },
        fragment: { module: graph.modules.main, entryPoint: "fs", targets: [{ format: ctx.outputFormat }] },
      });
      const _sampler: GPUSampler = _device.createSampler();
      const _extTex: GPUExternalTexture = _device.importExternalTexture({
        source: document.createElement("video"),
      });
      const _bufBinding: GPUBufferBinding = { buffer: _sceneBuf, offset: 0, size: 64 };

      // Structural *Like resource compatibility with real WebGPU types
      const _bufLike: BufferResourceLike = _sceneBuf;
      const _viewLike: TextureViewResourceLike = _view;
      const _samplerLike: SamplerResourceLike = _sampler;
      const _extTexLike: ExternalTextureResourceLike = _extTex;
      const _kindCheck: ShaderBindingKind = "external_texture";
      void [_bufLike, _viewLike, _samplerLike, _extTexLike, _kindCheck];

      // Negative structural checks: real GPUBuffer/GPUSampler/GPUTextureView/GPUExternalTexture cannot cross-assign
      // @ts-expect-error GPUBuffer is not a TextureViewResourceLike
      const _badViewFromBuf: TextureViewResourceLike = _sceneBuf;
      // @ts-expect-error GPUSampler is not a TextureViewResourceLike
      const _badViewFromSampler: TextureViewResourceLike = _sampler;
      // @ts-expect-error GPUExternalTexture is not a TextureViewResourceLike
      const _badViewFromExt: TextureViewResourceLike = _extTex;
      // @ts-expect-error GPUBuffer is not a SamplerResourceLike
      const _badSamplerFromBuf: SamplerResourceLike = _sceneBuf;
      // @ts-expect-error GPUTextureView is not a SamplerResourceLike
      const _badSamplerFromView: SamplerResourceLike = _view;
      // @ts-expect-error GPUBufferBinding is not a TextureViewResourceLike
      const _badViewFromBufBinding: TextureViewResourceLike = _bufBinding;
      // @ts-expect-error GPUTextureView is not an ExternalTextureResourceLike
      const _badExtFromView: ExternalTextureResourceLike = _view;
      // @ts-expect-error GPUSampler is not an ExternalTextureResourceLike
      const _badExtFromSampler: ExternalTextureResourceLike = _sampler;
      // @ts-expect-error GPUBuffer is not an ExternalTextureResourceLike
      const _badExtFromBuf: ExternalTextureResourceLike = _sceneBuf;
      void [
        _badViewFromBuf,
        _badViewFromSampler,
        _badViewFromExt,
        _badSamplerFromBuf,
        _badSamplerFromView,
        _badViewFromBufBinding,
        _badExtFromView,
        _badExtFromSampler,
        _badExtFromBuf,
      ];

      const computeBindings = {
        scene: { group: 0, binding: 0, kind: "uniform" },
        bodies: { group: 0, binding: 1, kind: "storage" },
        hdrTex: { group: 0, binding: 2, kind: "texture" },
        linear: { group: 0, binding: 3, kind: "sampler" },
        video: { group: 0, binding: 4, kind: "external_texture" },
        outTex: { group: 1, binding: 0, kind: "storage_texture" },
      } as const satisfies ShaderBindingMap;

      const _g0Keys: ShaderGroupKeys<typeof computeBindings, 0> = "scene";
      const _g1Keys: ShaderGroupKeys<typeof computeBindings, 1> = "outTex";
      const _resUniform: ShaderResourceForKind<"uniform"> = _sceneBuf;
      const _resExt: ShaderResourceForKind<"external_texture"> = _extTex;
      const _resGroup1: ShaderGroupResources<typeof computeBindings, 1> = { outTex: _view };
      void [_g0Keys, _g1Keys, _resUniform, _resExt, _resGroup1];

      // Zero type arguments required at call sites with real WebGPU types
      const computeBg0: GPUBindGroup = createShaderBindGroup(
        _device,
        computePipeline,
        computeBindings,
        0,
        {
          scene: _sceneBuf,
          bodies: _bufBinding,
          hdrTex: _view,
          linear: _sampler,
          video: _extTex,
        },
        { label: "compute-g0" },
      );
      const computeBg1: GPUBindGroup = createShaderBindGroup(
        _device,
        computePipeline,
        computeBindings,
        1,
        { outTex: _view },
      );

      // Negative compile-time checks on nonexistent group numbers
      // @ts-expect-error Group 2 does not exist in computeBindings
      createShaderBindGroup(_device, computePipeline, computeBindings, 2, {});

      // Negative compile-time checks on real GPUDevice + computePipeline
      createShaderBindGroup(_device, computePipeline, computeBindings, 0, {
        scene: _sceneBuf,
        bodies: _bufBinding,
        // @ts-expect-error GPUBuffer cannot be bound to a texture slot
        hdrTex: _sceneBuf,
        // @ts-expect-error GPUBuffer cannot be bound to a sampler slot
        linear: _sceneBuf,
        // @ts-expect-error GPUTextureView cannot be bound to an external_texture slot
        video: _view,
      });
      createShaderBindGroup(_device, computePipeline, computeBindings, 0, {
        // @ts-expect-error GPUSampler cannot be bound to a uniform slot
        scene: _sampler,
        // @ts-expect-error GPUTextureView cannot be bound to a storage slot
        bodies: _view,
        // @ts-expect-error GPUSampler cannot be bound to a texture slot
        hdrTex: _sampler,
        // @ts-expect-error GPUTextureView cannot be bound to a sampler slot
        linear: _view,
        // @ts-expect-error GPUSampler cannot be bound to an external_texture slot
        video: _sampler,
      });
      // @ts-expect-error Missing required binding "linear" for group 0
      createShaderBindGroup(_device, computePipeline, computeBindings, 0, {
        scene: _sceneBuf,
        bodies: _sceneBuf,
        hdrTex: _view,
        video: _extTex,
      });
      createShaderBindGroup(_device, computePipeline, computeBindings, 0, {
        scene: _sceneBuf,
        bodies: _sceneBuf,
        hdrTex: _view,
        linear: _sampler,
        video: _extTex,
        // @ts-expect-error Group 1 key "outTex" is not allowed in group 0
        outTex: _view,
      });

      const vertBindings = {
        scene: { group: 0, binding: 0, kind: "uniform" },
        bodies: { group: 0, binding: 1, kind: "storage" },
      } as const satisfies ShaderBindingMap;
      const fragBindings = {
        scene: { group: 0, binding: 0, kind: "uniform" },
        albedo: { group: 0, binding: 2, kind: "texture" },
        linear: { group: 0, binding: 3, kind: "sampler" },
      } as const satisfies ShaderBindingMap;

      // @ts-expect-error Group 3 does not exist in vertBindings or fragBindings
      createRenderBindGroup(_device, renderPipeline, vertBindings, fragBindings, 3, {});

      const renderBg0: GPUBindGroup = createRenderBindGroup(
        _device,
        renderPipeline,
        vertBindings,
        fragBindings,
        0,
        {
          scene: _sceneBuf,
          bodies: { buffer: _sceneBuf, offset: 0, size: 64 },
          albedo: _view,
          linear: _sampler,
        },
        { label: "render-g0" },
      );

      // Negative compile-time check on createRenderBindGroup
      createRenderBindGroup(_device, renderPipeline, vertBindings, fragBindings, 0, {
        scene: _sceneBuf,
        bodies: _sceneBuf,
        // @ts-expect-error GPUBuffer cannot be bound to fragment texture slot
        albedo: _sceneBuf,
        // @ts-expect-error GPUTextureView cannot be bound to fragment sampler slot
        linear: _view,
      });
      void [computeBg1, renderBg0];

      const enc = _device.createCommandEncoder();
      const spec: ComputeDispatchSpec = {
        label: "main",
        pipeline: computePipeline,
        bindGroups: [computeBg0],
        dynamicOffsets: [[0]],
        workgroups: [1],
        timestampWrites: graph.timer.passWrites(0),
      };
      const untimedSpec: ComputeDispatchSpec = {
        label: "main",
        pipeline: computePipeline,
        bindGroups: [computeBg0],
        dynamicOffsets: [[0]],
        workgroups: [1],
      };
      dispatchChainedCompute(enc, [spec]);
      dispatchCoalescedCompute(enc, [spec], {
        label: "coalesced-main",
      });
      dispatchCoalescedCompute(enc, [untimedSpec], {
        label: "coalesced-timed",
        timestampWrites: graph.timer.passWrites(0),
      });
      const host = createViewportHost(ctx, [{ id: "hero", element: panelEl }] as const);
      const indirect = createIndirectDrawBuffer(_device, 16, { label: "mesh-draws" });
      indirect.writeDraw(_device.queue, 0, {
        indexCount: 36,
        instanceCount: 4,
        firstIndex: 0,
        baseVertex: -2,
        firstInstance: 1,
      });
      indirect.writeDraws(_device.queue, [{ indexCount: 12 }], 1);
      indirect.resetCounts(_device.queue, 2);
      const renderPass = enc.beginRenderPass({
        colorAttachments: [
          {
            view: _view,
            loadOp: "clear",
            storeOp: "store",
          },
        ],
      });
      drawIndexedIndirectBatch(renderPass, indirect, 2, 0);
      renderPass.end();
      indirect.dispose();
      void _view;
      void _sceneBuf;
      host.dispose();
      tables.destroy();
      graph.dispose();
      ctx.dispose();
    };
    expect(typeof verifyBrowserTypes).toBe("function");
  });
});

// =============================================================================
// Stateful HMR Slab Migration (`migrateHullSlab` + `createStatefulHmrBridge`)
// =============================================================================

describe("migrateHullSlab & createStatefulHmrBridge", () => {
  it("performs bit-exact raw memcpy when layoutHash and totalBytes match", () => {
    const layout: HullSlabLayoutLike = {
      totalBytes: 128,
      layoutHash: "a1b2c3d4",
      tables: {
        Bodies: {
          baseOffset: 64,
          lenOffset: 64,
          orderOffset: 72,
          gensOffset: 80,
          capacity: 4,
          totalBytes: 64,
          columns: {
            x: { offset: 96, bytes: 16, elemSize: 4, len: 4, lanes: 1, elemType: "f32" },
            y: { offset: 112, bytes: 16, elemSize: 4, len: 4, lanes: 1, elemType: "f32" },
          },
        },
      },
    };

    const oldBytes = new Uint8Array(256);
    for (let i = 0; i < 128; i++) oldBytes[i] = (i * 7 + 3) & 0xff;
    oldBytes[200] = 0xde; // beyond totalBytes — must not be copied

    const newBytes = new Uint8Array(256);
    const res = migrateHullSlab(layout, oldBytes, layout, newBytes);

    expect(res.mode).toBe("raw");
    expect(res.copiedColumns).toEqual(["Bodies.x", "Bodies.y"]);
    expect(res.skippedColumns).toEqual([]);
    expect(Array.from(newBytes.subarray(0, 128))).toEqual(Array.from(oldBytes.subarray(0, 128)));
    expect(newBytes[200]).toBe(0);
  });

  it("migrates matching tables (len, order, gens) and compatible columns across schema changes", () => {
    const oldLayout: HullSlabLayoutLike = {
      totalBytes: 256,
      layoutHash: "hash-v1",
      tables: {
        Bodies: {
          baseOffset: 64,
          lenOffset: 64,
          orderOffset: 72,
          gensOffset: 80,
          capacity: 4,
          totalBytes: 128,
          columns: {
            x: { offset: 96, bytes: 16, elemSize: 4, len: 4, lanes: 1, elemType: "f32" },
            kind: { offset: 112, bytes: 16, elemSize: 4, len: 4, lanes: 1, elemType: "i32" },
            mass: { offset: 128, bytes: 16, elemSize: 4, len: 4, lanes: 1, elemType: "f32" },
          },
        },
        GpuOnly: {
          capacity: 64,
          totalBytes: 256,
          gpuOnly: true,
          columns: {
            v: { offset: 16, bytes: 256, elemSize: 4, len: 64 },
          },
        },
      },
    };

    // New layout: Bodies shrinks capacity 4 -> 3, x moves offset, kind changes elemType i32 -> f32,
    // mass keeps f32, added column `vy`, added brand-new table `Lights`
    const newLayout: HullSlabLayoutLike = {
      totalBytes: 320,
      layoutHash: "hash-v2",
      tables: {
        Bodies: {
          baseOffset: 64,
          lenOffset: 64,
          orderOffset: 72,
          gensOffset: 78,
          capacity: 3,
          totalBytes: 128,
          columns: {
            x: { offset: 112, bytes: 12, elemSize: 4, len: 3, lanes: 1, elemType: "f32" },
            kind: { offset: 128, bytes: 12, elemSize: 4, len: 3, lanes: 1, elemType: "f32" },
            mass: { offset: 144, bytes: 12, elemSize: 4, len: 3, lanes: 1, elemType: "f32" },
            vy: { offset: 160, bytes: 12, elemSize: 4, len: 3, lanes: 1, elemType: "f32" },
          },
        },
        Lights: {
          baseOffset: 208,
          lenOffset: 208,
          orderOffset: 216,
          capacity: 2,
          totalBytes: 64,
          columns: {
            intensity: { offset: 224, bytes: 8, elemSize: 4, len: 2, lanes: 1, elemType: "f32" },
          },
        },
        GpuOnly: {
          capacity: 64,
          totalBytes: 256,
          gpuOnly: true,
          columns: {
            v: { offset: 16, bytes: 256, elemSize: 4, len: 64 },
          },
        },
      },
    };

    const oldBuf = new ArrayBuffer(256);
    const oldDv = new DataView(oldBuf);
    oldDv.setUint32(64, 4, true); // len = 4 (will clamp to new capacity 3)
    new Uint16Array(oldBuf, 72, 4).set([2, 0, 3, 1]); // order
    new Uint16Array(oldBuf, 80, 4).set([10, 20, 30, 40]); // gens
    new Float32Array(oldBuf, 96, 4).set([1.5, 2.5, 3.5, 4.5]); // x
    new Int32Array(oldBuf, 112, 4).set([7, 8, 9, 10]); // kind (i32)
    new Float32Array(oldBuf, 128, 4).set([10.0, 20.0, 30.0, 40.0]); // mass

    const newBuf = new ArrayBuffer(320);
    const res = migrateHullSlab(oldLayout, oldBuf, newLayout, newBuf);

    expect(res.mode).toBe("migrated");
    expect(res.copiedColumns).toEqual(["Bodies.x", "Bodies.mass"]);
    expect(res.skippedColumns).toEqual(["Bodies.kind", "Bodies.vy", "Lights.intensity"]);

    const newDv = new DataView(newBuf);
    expect(newDv.getUint32(64, true)).toBe(3); // clamped to new capacity 3
    expect(Array.from(new Uint16Array(newBuf, 72, 3))).toEqual([2, 0, 1]); // filters out-of-bounds slot 3
    expect(Array.from(new Uint16Array(newBuf, 78, 3))).toEqual([10, 20, 30]);
    expect(Array.from(new Float32Array(newBuf, 112, 3))).toEqual([1.5, 2.5, 3.5]);
    // Incompatible `kind` and new `vy` stay zero-initialized
    expect(Array.from(new Float32Array(newBuf, 128, 3))).toEqual([0, 0, 0]);
    expect(Array.from(new Float32Array(newBuf, 144, 3))).toEqual([10.0, 20.0, 30.0]);
    expect(Array.from(new Float32Array(newBuf, 160, 3))).toEqual([0, 0, 0]);
  });

  it("hot-swaps modules via createStatefulHmrBridge, preserves state, and disposes cleanly", async () => {
    const layoutV1: HullSlabLayoutLike = {
      totalBytes: 128,
      layoutHash: "v1",
      tables: {
        State: {
          baseOffset: 64,
          lenOffset: 64,
          capacity: 2,
          totalBytes: 64,
          columns: {
            score: { offset: 80, bytes: 8, elemSize: 4, len: 2, elemType: "i32" },
          },
        },
      },
    };
    const layoutV2: HullSlabLayoutLike = {
      totalBytes: 128,
      layoutHash: "v2",
      tables: {
        State: {
          baseOffset: 64,
          lenOffset: 64,
          capacity: 2,
          totalBytes: 64,
          columns: {
            score: { offset: 96, bytes: 8, elemSize: 4, len: 2, elemType: "i32" },
            combo: { offset: 104, bytes: 8, elemSize: 4, len: 2, elemType: "i32" },
          },
        },
      },
    };

    let disposedV1 = 0;
    let disposedV2 = 0;
    const memV1 = new ArrayBuffer(128);
    new DataView(memV1).setUint32(64, 2, true);
    new Int32Array(memV1, 80, 2).set([42, 99]);

    const memV2 = new ArrayBuffer(128);
    const migrations: string[] = [];

    const bridge = createStatefulHmrBridge({
      onMigrate: (res) => migrations.push(`${res.mode}:${res.copiedColumns.join(",")}`),
    });

    const first = await bridge.swap({
      HULL_LAYOUT: layoutV1,
      async createProgramStreaming() {
        return {
          memory: { buffer: memV1 },
          dispose() {
            disposedV1 += 1;
          },
        };
      },
    });
    expect(first.migration).toBeNull();
    expect(disposedV1).toBe(0);

    // Failed swap leaves the currently mounted program alive
    await expect(
      bridge.swap({
        HULL_LAYOUT: layoutV2,
        async createProgramStreaming() {
          throw new Error("compile error");
        },
      }),
    ).rejects.toThrow("compile error");
    expect(disposedV1).toBe(0);
    expect(bridge.current).toBe(first.program);

    // Successful swap migrates score to new offset and disposes v1
    const second = await bridge.swap({
      HULL_LAYOUT: layoutV2,
      async createProgramStreaming() {
        return {
          memory: { buffer: memV2 },
          dispose() {
            disposedV2 += 1;
          },
        };
      },
    });
    expect(second.migration).toEqual({
      mode: "migrated",
      copiedColumns: ["State.score"],
      skippedColumns: ["State.combo"],
    });
    expect(disposedV1).toBe(1);
    expect(migrations).toEqual(["migrated:State.score"]);
    expect(Array.from(new Int32Array(memV2, 96, 2))).toEqual([42, 99]);

    bridge.dispose();
    bridge.dispose();
    expect(disposedV2).toBe(1);
    expect(bridge.current).toBeNull();
  });
});

// =============================================================================
// Typed `drawIndexedIndirect` Buffer Helper
// =============================================================================

describe("createIndirectDrawBuffer & drawIndexedIndirectBatch", () => {
  it("packs 20-byte records with signed baseVertex, batches writes, resets instanceCount, encodes draws, and disposes idempotently", () => {
    const mock = createMockWebGpu();
    const handle = createIndirectDrawBuffer(mock.device, 4, { label: "scene-indirect" });

    expect(INDIRECT_DRAW_STRIDE_BYTES).toBe(20);
    expect(handle.maxDraws).toBe(4);
    expect(handle.byteLength).toBe(80);
    expect(mock.createdBuffers.length).toBe(1);
    expect(mock.createdBuffers[0]?.label).toBe("scene-indirect");
    expect(mock.createdBuffers[0]?.size).toBe(80);
    expect(mock.createdBuffers[0]?.usage).toBe(BUFFER_INDIRECT | 0x0080 | 0x0008);

    // Single writeDraw with negative signed baseVertex
    handle.writeDraw(mock.device.queue, 1, {
      indexCount: 36,
      instanceCount: 7,
      firstIndex: 12,
      baseVertex: -16,
      firstInstance: 3,
    });
    expect(mock.writeBufferCalls.length).toBe(1);
    const call0 = mock.writeBufferCalls[0];
    expect(call0?.buffer).toBe(handle.buffer);
    expect(call0?.bufferOffset).toBe(20);
    expect(call0?.dataOffset).toBe(20);
    expect(call0?.size).toBe(20);
    if (call0) {
      const slice = call0.data.slice(call0.dataOffset ?? 0, (call0.dataOffset ?? 0) + (call0.size ?? 0));
      const u32 = new Uint32Array(slice);
      const i32 = new Int32Array(slice);
      expect(u32[0]).toBe(36);
      expect(u32[1]).toBe(7);
      expect(u32[2]).toBe(12);
      expect(i32[3]).toBe(-16);
      expect(u32[4]).toBe(3);
    }

    // Batch writeDraws at firstDraw = 0
    const draws: readonly IndirectDrawArgs[] = [
      { indexCount: 6, instanceCount: 2 },
      { indexCount: 24, instanceCount: 5, firstIndex: 6, baseVertex: -4, firstInstance: 8 },
    ];
    handle.writeDraws(mock.device.queue, draws, 0);
    expect(mock.writeBufferCalls.length).toBe(2);
    const call1 = mock.writeBufferCalls[1];
    expect(call1?.bufferOffset).toBe(0);
    expect(call1?.size).toBe(40);
    if (call1) {
      const u32 = new Uint32Array(call1.data, 0, 10);
      const i32 = new Int32Array(call1.data, 0, 10);
      expect([u32[0], u32[1], u32[2], i32[3], u32[4]]).toEqual([6, 2, 0, 0, 0]);
      expect([u32[5], u32[6], u32[7], i32[8], u32[9]]).toEqual([24, 5, 6, -4, 8]);
    }

    // resetCounts zeroes instanceCount while preserving mesh geometry fields in a single writeBuffer
    handle.resetCounts(mock.device.queue, 2);
    expect(mock.writeBufferCalls.length).toBe(3);
    const call2 = mock.writeBufferCalls[2];
    expect(call2?.bufferOffset).toBe(0);
    expect(call2?.size).toBe(40);
    if (call2) {
      const u32 = new Uint32Array(call2.data, 0, 10);
      const i32 = new Int32Array(call2.data, 0, 10);
      expect([u32[0], u32[1], u32[2], i32[3], u32[4]]).toEqual([6, 0, 0, 0, 0]);
      expect([u32[5], u32[6], u32[7], i32[8], u32[9]]).toEqual([24, 0, 6, -4, 8]);
    }

    // drawIndexedIndirectBatch emits exact byte offsets
    const recorded: { readonly buf: unknown; readonly offset: number }[] = [];
    const pass = {
      drawIndexedIndirect(buf: MockBuffer, offset: number) {
        recorded.push({ buf, offset });
      },
    };
    drawIndexedIndirectBatch(pass, handle, 2, 1);
    expect(recorded).toEqual([
      { buf: handle.buffer, offset: 20 },
      { buf: handle.buffer, offset: 40 },
    ]);

    // Bounds validation fails fast
    expect(() => createIndirectDrawBuffer(mock.device, 0)).toThrow(RangeError);
    expect(() => handle.writeDraw(mock.device.queue, 4, { indexCount: 3 })).toThrow(RangeError);
    expect(() => handle.writeDraws(mock.device.queue, [{ indexCount: 3 }, { indexCount: 3 }], 3)).toThrow(RangeError);
    expect(() => handle.resetCounts(mock.device.queue, 5)).toThrow(RangeError);
    expect(() => drawIndexedIndirectBatch(pass, handle, 3, 2)).toThrow(RangeError);

    // Idempotent dispose destroys underlying buffer once and ignores post-dispose writes
    handle.dispose();
    handle.dispose();
    expect(handle.buffer.destroyed).toBe(1);
    handle.writeDraw(mock.device.queue, 0, { indexCount: 3 });
    handle.resetCounts(mock.device.queue, 1);
    expect(mock.writeBufferCalls.length).toBe(3);
  });

  it("migrateHullSlab preserves high_water/free_count on same-cap migration and rebuilds free stack on cap change", () => {
    const oldLayout: HullSlabLayoutLike = {
      totalBytes: 64,
      layoutHash: "aaaa1111aaaa1111",
      tables: {
        Ships: {
          baseOffset: 0,
          lenOffset: 0,
          orderOffset: 8,
          gensOffset: 16,
          policy: "reject",
          capacity: 4,
          totalBytes: 48,
          columns: {
            hp: { offset: 24, bytes: 16, elemSize: 4, len: 4, elemType: "f32" },
          },
        },
      },
    };
    const sameCapLayout: HullSlabLayoutLike = {
      ...oldLayout,
      layoutHash: "bbbb2222bbbb2222",
    };
    const biggerCapLayout: HullSlabLayoutLike = {
      totalBytes: 128,
      layoutHash: "cccc3333cccc3333",
      tables: {
        Ships: {
          baseOffset: 0,
          lenOffset: 0,
          orderOffset: 8,
          gensOffset: 24,
          policy: "reject",
          capacity: 8,
          totalBytes: 72,
          columns: {
            hp: { offset: 40, bytes: 32, elemSize: 4, len: 8, elemType: "f32" },
          },
        },
      },
    };

    // Simulate 3 inserts then deleting slot 1: len=2, high_water=3, free_count=1, order=[0, 2, ?, 1], gens=[1, 2, 1, 0]
    const src = new Uint8Array(64);
    const sv = new DataView(src.buffer);
    sv.setUint32(0, 2, true);
    sv.setUint16(4, 3, true); // high_water = 3
    sv.setUint16(6, 1, true); // free_count = 1
    sv.setUint16(8, 0, true);
    sv.setUint16(10, 2, true);
    sv.setUint16(14, 1, true); // free stack top at order[3] = slot 1
    sv.setUint16(16, 1, true); // slot 0 live (odd)
    sv.setUint16(18, 2, true); // slot 1 dead (even)
    sv.setUint16(20, 1, true); // slot 2 live (odd)
    sv.setFloat32(24, 99, true);
    sv.setFloat32(32, 77, true);

    // 1. Same-capacity layoutHash change preserves high_water=3, free_count=1, free stack slot 1
    const dstSame = new Uint8Array(64);
    const resSame = migrateHullSlab(oldLayout, src, sameCapLayout, dstSame);
    expect(resSame.mode).toBe("migrated");
    const dsv = new DataView(dstSame.buffer);
    expect(dsv.getUint32(0, true)).toBe(2);
    expect(dsv.getUint16(4, true)).toBe(3);
    expect(dsv.getUint16(6, true)).toBe(1);
    expect(dsv.getUint16(14, true)).toBe(1);

    // 2. Capacity growth rebuilds free stack at tail of new order[cap-1] = slot 1
    const dstBig = new Uint8Array(128);
    const resBig = migrateHullSlab(oldLayout, src, biggerCapLayout, dstBig);
    expect(resBig.mode).toBe("migrated");
    const dbv = new DataView(dstBig.buffer);
    expect(dbv.getUint32(0, true)).toBe(2);
    expect(dbv.getUint16(4, true)).toBe(3);
    expect(dbv.getUint16(6, true)).toBe(1);
    expect(dbv.getUint16(8, true)).toBe(0);
    expect(dbv.getUint16(10, true)).toBe(2);
    expect(dbv.getUint16(8 + 7 * 2, true)).toBe(1); // free stack at order[cap-1]
    expect(dbv.getFloat32(40, true)).toBe(99);
    expect(dbv.getFloat32(48, true)).toBe(77);
  });

  it("migrateHullSlab rejects reordered/renamed enums, rejects handleTarget mismatches, safely shrinks wrapped .ring tables, and accepts buildHash", () => {
    // (a) Enum variant order/name check + (b) Handle target check
    const oldLayout: HullSlabLayoutLike = {
      totalBytes: 128,
      layoutHash: "enum-handle-v1",
      buildHash: "build-aaa",
      enums: {
        ShipState: ["Idle", "Active", "Sinking"],
        Team: ["Blue", "Red"],
      },
      tables: {
        Units: {
          baseOffset: 0,
          lenOffset: 0,
          orderOffset: 8,
          gensOffset: 16,
          policy: "reject",
          capacity: 4,
          totalBytes: 128,
          columns: {
            state: { offset: 32, bytes: 4, elemSize: 1, len: 4, elemType: "u8", enumName: "ShipState" },
            team: { offset: 48, bytes: 4, elemSize: 1, len: 4, elemType: "u8", enumName: "Team" },
            target: { offset: 64, bytes: 16, elemSize: 4, len: 4, elemType: "u32", handleTarget: "Ships" },
            owner: { offset: 80, bytes: 16, elemSize: 4, len: 4, elemType: "u32", handleTarget: "Players" },
          },
        },
      },
    };

    const newLayout: HullSlabLayoutLike = {
      totalBytes: 128,
      layoutHash: "enum-handle-v2",
      buildHash: "build-bbb",
      enums: {
        // Reordered: Active <-> Sinking! Must NOT copy `state`
        ShipState: ["Idle", "Sinking", "Active"],
        // Identical: Team must copy cleanly
        Team: ["Blue", "Red"],
      },
      tables: {
        Units: {
          baseOffset: 0,
          lenOffset: 0,
          orderOffset: 8,
          gensOffset: 16,
          policy: "reject",
          capacity: 4,
          totalBytes: 128,
          columns: {
            state: { offset: 32, bytes: 4, elemSize: 1, len: 4, elemType: "u8", enumName: "ShipState" },
            team: { offset: 48, bytes: 4, elemSize: 1, len: 4, elemType: "u8", enumName: "Team" },
            // Changed handleTarget: Ships -> Bullets! Must NOT copy `target`
            target: { offset: 64, bytes: 16, elemSize: 4, len: 4, elemType: "u32", handleTarget: "Bullets" },
            // Identical handleTarget: Players must copy cleanly
            owner: { offset: 80, bytes: 16, elemSize: 4, len: 4, elemType: "u32", handleTarget: "Players" },
          },
        },
      },
    };

    const src = new Uint8Array(128);
    new DataView(src.buffer).setUint32(0, 2, true);
    src.set([1, 2, 0, 0], 32); // state
    src.set([1, 0, 1, 0], 48); // team
    new Uint32Array(src.buffer, 64, 4).set([0x0001_0000, 0x0003_0001, 0, 0]); // target
    new Uint32Array(src.buffer, 80, 4).set([0x0001_0002, 0x0001_0003, 0, 0]); // owner

    const dst = new Uint8Array(128);
    const res = migrateHullSlab(oldLayout, src, newLayout, dst);

    expect(res.mode).toBe("migrated");
    expect(res.copiedColumns).toEqual(["Units.team", "Units.owner"]);
    expect(res.skippedColumns).toEqual(["Units.state", "Units.target"]);
    // Skipped columns remain zeroed
    expect(Array.from(dst.subarray(32, 36))).toEqual([0, 0, 0, 0]);
    expect(Array.from(new Uint32Array(dst.buffer, 64, 4))).toEqual([0, 0, 0, 0]);
    // Compatible columns copied bit-exact
    expect(Array.from(dst.subarray(48, 52))).toEqual([1, 0, 1, 0]);
    expect(Array.from(new Uint32Array(dst.buffer, 80, 4))).toEqual([0x0001_0002, 0x0001_0003, 0, 0]);

    // (d) Same layoutHash + different buildHash still takes fast raw memcpy path
    const codeOnlyDst = new Uint8Array(128);
    const rawRes = migrateHullSlab(oldLayout, src, { ...oldLayout, buildHash: "build-ccc" }, codeOnlyDst);
    expect(rawRes.mode).toBe("raw");
    expect(Array.from(codeOnlyDst)).toEqual(Array.from(src));

    // (c) Wrapped `.ring` table shrink (capacity 8 -> 4)
    const oldRingLayout: HullSlabLayoutLike = {
      totalBytes: 128,
      layoutHash: "ring-v1",
      tables: {
        Trail: {
          baseOffset: 0,
          lenOffset: 0,
          orderOffset: 8,
          gensOffset: 24,
          policy: "ring",
          capacity: 8,
          totalBytes: 128,
          columns: {
            x: { offset: 48, bytes: 32, elemSize: 4, len: 8, elemType: "f32" },
          },
        },
      },
    };
    const newRingLayout: HullSlabLayoutLike = {
      totalBytes: 96,
      layoutHash: "ring-v2",
      tables: {
        Trail: {
          baseOffset: 0,
          lenOffset: 0,
          orderOffset: 8,
          gensOffset: 16,
          policy: "ring",
          capacity: 4,
          totalBytes: 96,
          columns: {
            x: { offset: 32, bytes: 16, elemSize: 4, len: 4, elemType: "f32" },
          },
        },
      },
    };

    // Wrapped ring of cap 8 with len=6: order = [5, 6, 7, 0, 2, 4], ring_cursor = 5.
    // Slot 1 has an orphaned live gen (odd=3) NOT in order; slots 0, 2 have live gens (odd=3, 5); slot 3 is dead (even=2).
    const ringSrc = new Uint8Array(128);
    const rsv = new DataView(ringSrc.buffer);
    rsv.setUint32(0, 6, true); // oldLen = 6
    rsv.setUint32(4, 5, true); // oldCursor = 5
    new Uint16Array(ringSrc.buffer, 8, 8).set([5, 6, 7, 0, 2, 4, 0, 0]);
    new Uint16Array(ringSrc.buffer, 24, 8).set([3, 3, 5, 2, 1, 1, 1, 1]);
    new Float32Array(ringSrc.buffer, 48, 8).set([10, 20, 30, 40, 50, 60, 70, 80]);

    const ringDst = new Uint8Array(96);
    const ringRes = migrateHullSlab(oldRingLayout, ringSrc, newRingLayout, ringDst);

    expect(ringRes.mode).toBe("migrated");
    expect(ringRes.copiedColumns).toEqual(["Trail.x"]);
    const rdv = new DataView(ringDst.buffer);
    // Only slots < 4 from [5, 6, 7, 0, 2, 4] are [0, 2] -> newLen = 2, zero OOB indices!
    expect(rdv.getUint32(0, true)).toBe(2);
    expect(rdv.getUint32(4, true)).toBe(1); // 5 % 4 = 1
    expect(Array.from(new Uint16Array(ringDst.buffer, 8, 4))).toEqual([0, 2, 0, 0]);
    // Gens: slots 0 and 2 stay odd (3, 5); orphaned live slot 1 bumped to even (4); dead slot 3 stays even (2)
    const dstGens = Array.from(new Uint16Array(ringDst.buffer, 16, 4));
    expect(dstGens[0]).toBe(3);
    expect((dstGens[1] ?? 1) & 1).toBe(0); // orphaned live gen cleared to dead (even)
    expect(dstGens[2]).toBe(5);
    expect(dstGens[3]).toBe(2);
    expect(Array.from(new Float32Array(ringDst.buffer, 32, 4))).toEqual([10, 20, 30, 40]);
  });

  it("migrateHullSlab resets allocator metadata cleanly across policy changes (reject <-> ring)", () => {
    const rejectLayout: HullSlabLayoutLike = {
      totalBytes: 64,
      layoutHash: "pol-reject-v1",
      tables: {
        Items: {
          baseOffset: 0,
          lenOffset: 0,
          orderOffset: 8,
          gensOffset: 16,
          policy: "reject",
          capacity: 4,
          totalBytes: 48,
          columns: {
            v: { offset: 24, bytes: 16, elemSize: 4, len: 4, elemType: "u32" },
          },
        },
      },
    };
    const ringLayout: HullSlabLayoutLike = {
      totalBytes: 64,
      layoutHash: "pol-ring-v2",
      tables: {
        Items: {
          baseOffset: 0,
          lenOffset: 0,
          orderOffset: 8,
          gensOffset: 16,
          policy: "ring",
          capacity: 4,
          totalBytes: 48,
          columns: {
            v: { offset: 24, bytes: 16, elemSize: 4, len: 4, elemType: "u32" },
          },
        },
      },
    };

    // reject table: len=2 (slots 0, 2 live), high_water=3, free_count=1 -> word at +4 is 65539, free stack at order[3]=1
    const rejectSrc = new Uint8Array(64);
    const rv = new DataView(rejectSrc.buffer);
    rv.setUint32(0, 2, true);
    rv.setUint16(4, 3, true);
    rv.setUint16(6, 1, true);
    new Uint16Array(rejectSrc.buffer, 8, 4).set([0, 2, 0, 1]);
    new Uint16Array(rejectSrc.buffer, 16, 4).set([1, 2, 1, 0]);
    new Uint32Array(rejectSrc.buffer, 24, 4).set([10, 0, 30, 0]);

    const ringDst = new Uint8Array(64);
    const toRing = migrateHullSlab(rejectLayout, rejectSrc, ringLayout, ringDst);
    expect(toRing.mode).toBe("migrated");
    const rdv = new DataView(ringDst.buffer);
    expect(rdv.getUint32(0, true)).toBe(2);
    expect(rdv.getUint32(4, true)).toBe(2); // newLen % 4 == 2, NOT 65539!
    expect(Array.from(new Uint16Array(ringDst.buffer, 8, 4))).toEqual([0, 2, 0, 0]);

    // Migrating ring -> reject rebuilds high_water=3, free_count=1, free stack slot 1 at order[3]
    const backDst = new Uint8Array(64);
    const toReject = migrateHullSlab(ringLayout, ringDst, rejectLayout, backDst);
    expect(toReject.mode).toBe("migrated");
    const bdv = new DataView(backDst.buffer);
    expect(bdv.getUint32(0, true)).toBe(2);
    expect(bdv.getUint16(4, true)).toBe(3);
    expect(bdv.getUint16(6, true)).toBe(1);
    expect(Array.from(new Uint16Array(backDst.buffer, 8, 4))).toEqual([0, 2, 0, 1]);
  });

  it("createGpuPassTimer leaks zero GPU resources when device.queue.submit is non-writable", () => {
    const mock = createMockWebGpu();
    mock.device.features.add("timestamp-query");
    const createdQuerySets: MockQuerySet[] = [];
    const origCreateQuerySet = mock.device.createQuerySet.bind(mock.device);
    mock.device.createQuerySet = (desc) => {
      const qs = origCreateQuerySet(desc);
      createdQuerySets.push(qs);
      return qs;
    };
    Object.defineProperty(mock.device.queue, "submit", {
      value: () => {},
      writable: false,
      configurable: true,
    });

    expect(() => createGpuPassTimer(mock.device, ["sim", "render"])).toThrow();
    const liveBuffers = mock.createdBuffers.filter((b) => b.destroyed === 0);
    const liveQuerySets = createdQuerySets.filter((q) => q.destroyed === 0);
    expect(liveBuffers.length).toBe(0);
    expect(liveQuerySets.length).toBe(0);
  });

  it("createTableBuffers keeps partial activeRows writeBuffer sizes 4-byte aligned for sub-4-byte columns", () => {
    const mock = createMockWebGpu();
    const layout = {
      tables: {
        // Single-column 3-byte u8 column after 24-byte header (totalBytes = 32, 16B-aligned)
        TinyFlags: {
          baseOffset: 64,
          totalBytes: 32,
          capacity: 8,
          columns: {
            flag: { offset: 64 + 24, relOffset: 24, bytes: 3, elemSize: 1, len: 3 },
          },
        },
        // Multi-column with 3-byte u8 column followed by 4-byte aligned column
        MixedFlags: {
          baseOffset: 128,
          totalBytes: 48,
          capacity: 8,
          columns: {
            flag: { offset: 128 + 24, relOffset: 24, bytes: 3, elemSize: 1, len: 3 },
            val: { offset: 128 + 28, relOffset: 28, bytes: 12, elemSize: 4, len: 3 },
          },
        },
      },
    } as const;

    const tables = createTableBuffers(mock.device, layout, ["TinyFlags", "MixedFlags"] as const);
    const prog = { memory: { buffer: new ArrayBuffer(256) } };

    tables.uploadTable(prog, "TinyFlags", { activeRows: 3, revision: 1 });
    tables.uploadTable(prog, "MixedFlags", { activeRows: 3, revision: 1 });

    expect(mock.writeBufferCalls.length).toBe(4); // 1 merged TinyFlags + (header + flag + val) for MixedFlags
    for (const call of mock.writeBufferCalls) {
      expect(call.size).toBeDefined();
      expect((call.size ?? 0) % 4).toBe(0);
    }
    expect(mock.writeBufferCalls[0]?.size).toBe(28); // 24 header + 4 aligned flag bytes (not 27!)
    expect(mock.writeBufferCalls[2]?.size).toBe(4); // 3 bytes rounded up to 4

    tables.destroy();
  });
});
