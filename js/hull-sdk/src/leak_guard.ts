// Non-destructive WebGPU resource leak & Apple Silicon TBDR MSAA store guard.

export interface GpuResourceStats {
  readonly texturesCreated: number;
  readonly texturesDestroyed: number;
  readonly liveTextures: number;
  readonly buffersCreated: number;
  readonly buffersDestroyed: number;
  readonly liveBuffers: number;
  readonly bindGroupsCreated: number;
  readonly msaaStoreViolations: number;
}

export interface GpuResourceDelta {
  readonly texturesCreated: number;
  readonly texturesDestroyed: number;
  readonly liveTexturesDelta: number;
  readonly buffersCreated: number;
  readonly buffersDestroyed: number;
  readonly liveBuffersDelta: number;
  readonly bindGroupsCreated: number;
  readonly msaaStoreViolations: number;
}

export interface GpuLeakGuardOptions {
  /** Expose stats helper on `globalThis.__hullGpuLeakGuard` (default: true). */
  readonly exposeGlobal?: boolean;
}

export interface HullGpuLeakGuardGlobal {
  getStats(): GpuResourceStats;
  resetFrameBaseline(): void;
  getDeltaSinceBaseline(): GpuResourceDelta;
}

export interface GpuLeakGuardHandle extends HullGpuLeakGuardGlobal {
  dispose(): void;
}

declare global {
  // eslint-disable-next-line no-var
  var __hullGpuLeakGuard: HullGpuLeakGuardGlobal | undefined;
}

export interface GpuDestroyableLike {
  destroy(): void;
}

export interface GpuRenderPassColorAttachmentLike {
  readonly resolveTarget?: unknown;
  readonly storeOp?: string;
}

export interface GpuRenderPassDescriptorLike {
  readonly colorAttachments: Iterable<GpuRenderPassColorAttachmentLike | null | undefined>;
}

export interface GpuLeakGuardCommandEncoderLike<
  TRenderPassDesc extends GpuRenderPassDescriptorLike = GPURenderPassDescriptor,
  TRenderPass = GPURenderPassEncoder,
> {
  beginRenderPass(descriptor: TRenderPassDesc): TRenderPass;
}

export interface GpuLeakGuardDeviceLike<
  TTexDesc = GPUTextureDescriptor,
  TTex extends GpuDestroyableLike = GPUTexture,
  TBufDesc = GPUBufferDescriptor,
  TBuf extends GpuDestroyableLike = GPUBuffer,
  TBgDesc = GPUBindGroupDescriptor,
  TBg = GPUBindGroup,
  TEncDesc = GPUCommandEncoderDescriptor,
  TRenderPassDesc extends GpuRenderPassDescriptorLike = GPURenderPassDescriptor,
  TRenderPass = GPURenderPassEncoder,
> {
  createTexture(descriptor: TTexDesc): TTex;
  createBuffer(descriptor: TBufDesc): TBuf;
  createBindGroup(descriptor: TBgDesc): TBg;
  createCommandEncoder(
    descriptor?: TEncDesc,
  ): GpuLeakGuardCommandEncoderLike<TRenderPassDesc, TRenderPass>;
}

interface GuardCounters {
  texturesCreated: number;
  texturesDestroyed: number;
  buffersCreated: number;
  buffersDestroyed: number;
  bindGroupsCreated: number;
  msaaStoreViolations: number;
}

interface DeviceInstrumentation {
  /** Live guards on this device. Replaced, never mutated, so created resources can hold it. */
  guards: readonly GuardCounters[];
  restore(): void;
}

// One wrapper set per device, shared by every guard on it. Stacking a wrapper per guard
// would grow the chain forever when overlapping guards are disposed out of LIFO order.
const instrumented = new WeakMap<object, DeviceInstrumentation>();

function instrumentDevice<
  TTexDesc,
  TTex extends GpuDestroyableLike,
  TBufDesc,
  TBuf extends GpuDestroyableLike,
  TBgDesc,
  TBg,
  TEncDesc,
  TRenderPassDesc extends GpuRenderPassDescriptorLike,
  TRenderPass,
>(
  device: GpuLeakGuardDeviceLike<
    TTexDesc,
    TTex,
    TBufDesc,
    TBuf,
    TBgDesc,
    TBg,
    TEncDesc,
    TRenderPassDesc,
    TRenderPass
  >,
): DeviceInstrumentation {
  const hadOwnTex = Object.prototype.hasOwnProperty.call(device, "createTexture");
  const hadOwnBuf = Object.prototype.hasOwnProperty.call(device, "createBuffer");
  const hadOwnBg = Object.prototype.hasOwnProperty.call(device, "createBindGroup");
  const hadOwnEnc = Object.prototype.hasOwnProperty.call(device, "createCommandEncoder");

  const origCreateTexture = device.createTexture;
  const origCreateBuffer = device.createBuffer;
  const origCreateBindGroup = device.createBindGroup;
  const origCreateCommandEncoder = device.createCommandEncoder;

  const restoreMethod = <
    K extends "createTexture" | "createBuffer" | "createBindGroup" | "createCommandEncoder",
  >(
    key: K,
    hadOwn: boolean,
    orig: GpuLeakGuardDeviceLike<
      TTexDesc,
      TTex,
      TBufDesc,
      TBuf,
      TBgDesc,
      TBg,
      TEncDesc,
      TRenderPassDesc,
      TRenderPass
    >[K],
  ): void => {
    if (hadOwn) {
      device[key] = orig;
    } else {
      Reflect.deleteProperty(device, key);
    }
  };

  const instrumentation: DeviceInstrumentation = {
    guards: [],
    restore() {
      restoreMethod("createTexture", hadOwnTex, origCreateTexture);
      restoreMethod("createBuffer", hadOwnBuf, origCreateBuffer);
      restoreMethod("createBindGroup", hadOwnBg, origCreateBindGroup);
      restoreMethod("createCommandEncoder", hadOwnEnc, origCreateCommandEncoder);
    },
  };
  instrumented.set(device, instrumentation);

  device.createTexture = function (descriptor: TTexDesc): TTex {
    const tex = origCreateTexture.call(device, descriptor);
    // Only guards that saw the creation count the destroy.
    const guards = instrumentation.guards;
    for (const guard of guards) guard.texturesCreated += 1;
    let texDestroyed = false;
    const origDestroy = tex.destroy;
    tex.destroy = function (): void {
      if (!texDestroyed) {
        texDestroyed = true;
        for (const guard of guards) guard.texturesDestroyed += 1;
      }
      return origDestroy.call(tex);
    };
    return tex;
  };

  device.createBuffer = function (descriptor: TBufDesc): TBuf {
    const buf = origCreateBuffer.call(device, descriptor);
    const guards = instrumentation.guards;
    for (const guard of guards) guard.buffersCreated += 1;
    let bufDestroyed = false;
    const origDestroy = buf.destroy;
    buf.destroy = function (): void {
      if (!bufDestroyed) {
        bufDestroyed = true;
        for (const guard of guards) guard.buffersDestroyed += 1;
      }
      return origDestroy.call(buf);
    };
    return buf;
  };

  device.createBindGroup = function (descriptor: TBgDesc): TBg {
    for (const guard of instrumentation.guards) guard.bindGroupsCreated += 1;
    return origCreateBindGroup.call(device, descriptor);
  };

  device.createCommandEncoder = function (
    descriptor?: TEncDesc,
  ): GpuLeakGuardCommandEncoderLike<TRenderPassDesc, TRenderPass> {
    const enc = origCreateCommandEncoder.call(device, descriptor);
    const origBeginRenderPass = enc.beginRenderPass;
    enc.beginRenderPass = function (rpDesc: TRenderPassDesc): TRenderPass {
      if (rpDesc && rpDesc.colorAttachments) {
        for (const att of rpDesc.colorAttachments) {
          if (att && att.resolveTarget != null && att.storeOp === "store") {
            for (const guard of instrumentation.guards) guard.msaaStoreViolations += 1;
          }
        }
      }
      return origBeginRenderPass.call(enc, rpDesc);
    };
    return enc;
  };

  return instrumentation;
}

/**
 * Instruments a WebGPU `GPUDevice` to track live textures/buffers, bind group churn,
 * and Apple Silicon TBDR MSAA `storeOp: "store"` violations (`resolveTarget != null`).
 * `dispose()` is idempotent; the last guard on a device restores its original methods.
 */
export function installGpuLeakGuard<
  TTexDesc = GPUTextureDescriptor,
  TTex extends GpuDestroyableLike = GPUTexture,
  TBufDesc = GPUBufferDescriptor,
  TBuf extends GpuDestroyableLike = GPUBuffer,
  TBgDesc = GPUBindGroupDescriptor,
  TBg = GPUBindGroup,
  TEncDesc = GPUCommandEncoderDescriptor,
  TRenderPassDesc extends GpuRenderPassDescriptorLike = GPURenderPassDescriptor,
  TRenderPass = GPURenderPassEncoder,
>(
  device: GpuLeakGuardDeviceLike<
    TTexDesc,
    TTex,
    TBufDesc,
    TBuf,
    TBgDesc,
    TBg,
    TEncDesc,
    TRenderPassDesc,
    TRenderPass
  >,
  opts: GpuLeakGuardOptions = {},
): GpuLeakGuardHandle {
  const counters: GuardCounters = {
    texturesCreated: 0,
    texturesDestroyed: 0,
    buffersCreated: 0,
    buffersDestroyed: 0,
    bindGroupsCreated: 0,
    msaaStoreViolations: 0,
  };
  let disposed = false;

  const instrumentation = instrumented.get(device) ?? instrumentDevice(device);
  instrumentation.guards = [...instrumentation.guards, counters];

  const getStats = (): GpuResourceStats => ({
    ...counters,
    liveTextures: counters.texturesCreated - counters.texturesDestroyed,
    liveBuffers: counters.buffersCreated - counters.buffersDestroyed,
  });

  let baseline: GpuResourceStats = getStats();

  const resetFrameBaseline = (): void => {
    baseline = getStats();
  };

  const getDeltaSinceBaseline = (): GpuResourceDelta => {
    const cur = getStats();
    return {
      texturesCreated: cur.texturesCreated - baseline.texturesCreated,
      texturesDestroyed: cur.texturesDestroyed - baseline.texturesDestroyed,
      liveTexturesDelta: cur.liveTextures - baseline.liveTextures,
      buffersCreated: cur.buffersCreated - baseline.buffersCreated,
      buffersDestroyed: cur.buffersDestroyed - baseline.buffersDestroyed,
      liveBuffersDelta: cur.liveBuffers - baseline.liveBuffers,
      bindGroupsCreated: cur.bindGroupsCreated - baseline.bindGroupsCreated,
      msaaStoreViolations: cur.msaaStoreViolations - baseline.msaaStoreViolations,
    };
  };

  const globalApi: HullGpuLeakGuardGlobal = {
    getStats,
    resetFrameBaseline,
    getDeltaSinceBaseline,
  };

  if (opts.exposeGlobal !== false) {
    globalThis.__hullGpuLeakGuard = globalApi;
  }

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    instrumentation.guards = instrumentation.guards.filter((guard) => guard !== counters);
    if (instrumentation.guards.length === 0) {
      instrumentation.restore();
      instrumented.delete(device);
    }
    if (opts.exposeGlobal !== false && globalThis.__hullGpuLeakGuard === globalApi) {
      globalThis.__hullGpuLeakGuard = undefined;
    }
  };

  return {
    getStats,
    resetFrameBaseline,
    getDeltaSinceBaseline,
    dispose,
  };
}
