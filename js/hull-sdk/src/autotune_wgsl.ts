// Portable WGSL compute specialization and timed WebGPU compute batch helpers.

import { allocateAll } from "./cleanup";
import { hashTuneContent } from "./autotune_cache";
import type {
  AutotuneCommandEncoderLike,
  AutotuneComputePassLike,
  AutotuneGpuDeviceLike,
  AutotuneQuerySetLike,
  AutotuneReadBufferLike,
  GpuTuneConfig,
  HullGpuTuneSpace,
  SpecializedComputeWgsl,
} from "./autotune_gpu_types";

export interface GpuTimestampScratch<
  TQuerySet extends AutotuneQuerySetLike,
  TBuffer extends AutotuneReadBufferLike,
> {
  readonly querySet: TQuerySet;
  readonly resolveBuf: TBuffer;
  readonly readBuf: TBuffer;
  readonly mapModeRead: number;
  readonly maxSlots: number;
  destroy(): void;
}

export interface TimedComputePassSpec<TPipeline, TBindGroup> {
  readonly pipeline: TPipeline;
  readonly bindGroups: readonly (TBindGroup | null | undefined)[];
  readonly dispatches: number;
  readonly warmupDispatches?: number;
  readonly dispatchOne: (pass: AutotuneComputePassLike<TPipeline, TBindGroup>) => void;
}

export const DEFAULT_MAX_WG_INVOCATIONS = 256;
export const DEFAULT_MAX_WG_PER_DIM = 65535;
const WG_MARKER_RE = /(@workgroup_size\s*\(\s*)\d+/;
const ITEMS_MARKER_RE = /(=\s*)\d+(u?)/;

/**
 * Specializes a Hull compute WGSL shader via exact marker substitution
 * (portable across Chrome/Dawn, Safari/WebKit, and Firefox/Naga without `override @workgroup_size`).
 */
export function specializeComputeWgsl(
  wgsl: string,
  space: HullGpuTuneSpace,
  cfg: GpuTuneConfig,
  maxComputeInvocationsPerWorkgroup = DEFAULT_MAX_WG_INVOCATIONS,
): SpecializedComputeWgsl {
  if (!Number.isInteger(cfg.workgroup) || cfg.workgroup <= 0) {
    throw new RangeError(`specializeComputeWgsl: invalid workgroup size ${cfg.workgroup}`);
  }
  if (cfg.workgroup > maxComputeInvocationsPerWorkgroup) {
    throw new RangeError(
      `specializeComputeWgsl: workgroup ${cfg.workgroup} exceeds maxComputeInvocationsPerWorkgroup (${maxComputeInvocationsPerWorkgroup})`,
    );
  }
  if (!Number.isInteger(cfg.items) || cfg.items <= 0) {
    throw new RangeError(`specializeComputeWgsl: invalid items count ${cfg.items}`);
  }
  if (cfg.vec !== 1 && cfg.vec !== 4) {
    throw new RangeError(`specializeComputeWgsl: invalid vec width ${String(cfg.vec)}`);
  }
  if (cfg.vec === 4 && (!space.vec4EntryPoint || space.vec4EntryPoint.length === 0)) {
    throw new Error(
      `specializeComputeWgsl: vec=4 requested for "${space.entryPoint}" but space.vec4EntryPoint is missing`,
    );
  }
  if (
    cfg.vec === 1 &&
    cfg.items > 1 &&
    space.defaultItems === 1 &&
    (!space.itemsEntryPoint || space.itemsEntryPoint.length === 0)
  ) {
    throw new Error(
      `specializeComputeWgsl: items=${cfg.items} requested for "${space.entryPoint}" (defaultItems=1) but space.itemsEntryPoint is missing`,
    );
  }
  if (!space.wgMarker || !wgsl.includes(space.wgMarker)) {
    throw new Error(`specializeComputeWgsl: missing wgMarker "${space.wgMarker}" in WGSL source`);
  }
  if (!space.itemsMarker || !wgsl.includes(space.itemsMarker)) {
    throw new Error(
      `specializeComputeWgsl: missing itemsMarker "${space.itemsMarker}" in WGSL source`,
    );
  }
  if (!WG_MARKER_RE.test(space.wgMarker)) {
    throw new Error(`specializeComputeWgsl: malformed wgMarker "${space.wgMarker}"`);
  }
  if (!ITEMS_MARKER_RE.test(space.itemsMarker)) {
    throw new Error(`specializeComputeWgsl: malformed itemsMarker "${space.itemsMarker}"`);
  }

  const nextWg = space.wgMarker.replace(WG_MARKER_RE, `$1${cfg.workgroup}`);
  const nextItems = space.itemsMarker.replace(ITEMS_MARKER_RE, `$1${cfg.items}$2`);
  const code = wgsl.replaceAll(space.wgMarker, nextWg).replaceAll(space.itemsMarker, nextItems);
  const entryPoint =
    cfg.vec === 4 && space.vec4EntryPoint
      ? space.vec4EntryPoint
      : cfg.items > 1 && space.itemsEntryPoint
        ? space.itemsEntryPoint
        : space.entryPoint;

  return { code, entryPoint, workgroupSize: cfg.workgroup, elementsPerInvocation: cfg.items * cfg.vec };
}

export function buildGpuFingerprint(
  wgsl: string,
  space: HullGpuTuneSpace,
  elementCount: number,
  layoutHash?: string | number,
): string {
  const spaceSig = [
    space.entryPoint,
    space.itemsEntryPoint ?? "",
    space.vec4EntryPoint ?? "",
    space.workgroups.join(","),
    space.items.join(","),
    space.vecs.join(","),
    space.wgMarker,
    space.itemsMarker,
    String(elementCount),
    layoutHash !== undefined ? String(layoutHash) : "",
  ].join("\0");
  return hashTuneContent(`${spaceSig}\0${wgsl}`);
}

export function isValidCachedGpuConfig(
  raw: unknown,
  workgroups: readonly number[],
  items: readonly number[],
  vecs: readonly (1 | 4)[],
): raw is GpuTuneConfig {
  if (typeof raw !== "object" || raw === null) return false;
  if (!("workgroup" in raw) || !("items" in raw) || !("vec" in raw)) return false;
  const { workgroup, items: it, vec } = raw;
  return (
    typeof workgroup === "number" &&
    typeof it === "number" &&
    (vec === 1 || vec === 4) &&
    workgroups.includes(workgroup) &&
    items.includes(it) &&
    vecs.includes(vec)
  );
}

export function createTimestampScratch<
  TShaderModule,
  TPipeline,
  TBindGroup,
  TQuerySet extends AutotuneQuerySetLike,
  TBuffer extends AutotuneReadBufferLike,
  TCommandBuffer,
  TPipelineLayout,
>(
  device: AutotuneGpuDeviceLike<TShaderModule, TPipeline, TBindGroup, TQuerySet, TBuffer, TCommandBuffer, TPipelineLayout>,
  enabled: boolean,
  maxSlots = 16,
): GpuTimestampScratch<TQuerySet, TBuffer> | null {
  if (!Number.isInteger(maxSlots) || maxSlots < 1) {
    throw new RangeError(`createTimestampScratch: invalid maxSlots ${maxSlots}`);
  }
  const createQuerySet = device.createQuerySet;
  const createBuffer = device.createBuffer;
  if (!enabled || !device.features?.has("timestamp-query") || !createQuerySet || !createBuffer) {
    return null;
  }
  const bu = typeof GPUBufferUsage !== "undefined" ? GPUBufferUsage : null;
  const mm = typeof GPUMapMode !== "undefined" ? GPUMapMode : null;
  const byteSize = maxSlots * 16;
  const { querySet, resolveBuf, readBuf } = allocateAll((own) => ({
    querySet: own(createQuerySet.call(device, { type: "timestamp", count: maxSlots * 2, label: "hull-autotune-qs" })),
    resolveBuf: own(
      createBuffer.call(device, {
        size: byteSize,
        usage: (bu ? bu.QUERY_RESOLVE : 0x0200) | (bu ? bu.COPY_SRC : 0x0004),
        label: "hull-autotune-resolve",
      }),
    ),
    readBuf: own(
      createBuffer.call(device, {
        size: byteSize,
        usage: (bu ? bu.COPY_DST : 0x0008) | (bu ? bu.MAP_READ : 0x0001),
        label: "hull-autotune-read",
      }),
    ),
  }));
  let destroyed = false;
  return {
    querySet,
    resolveBuf,
    readBuf,
    mapModeRead: mm ? mm.READ : 0x0001,
    maxSlots,
    destroy() {
      if (destroyed) return;
      destroyed = true;
      querySet.destroy();
      resolveBuf.destroy();
      readBuf.destroy();
    },
  };
}

function encodeComputePass<
  TPipeline,
  TBindGroup,
  TQuerySet extends AutotuneQuerySetLike,
  TBuffer extends AutotuneReadBufferLike,
  TCommandBuffer,
>(
  encoder: AutotuneCommandEncoderLike<TPipeline, TBindGroup, TQuerySet, TBuffer, TCommandBuffer>,
  label: string,
  pipeline: TPipeline,
  bindGroups: readonly (TBindGroup | null | undefined)[],
  dispatches: number,
  dispatchOne: (pass: AutotuneComputePassLike<TPipeline, TBindGroup>) => void,
  timestampWrites?: {
    readonly querySet: TQuerySet;
    readonly beginningOfPassWriteIndex: number;
    readonly endOfPassWriteIndex: number;
  },
): void {
  const pass = encoder.beginComputePass(timestampWrites ? { label, timestampWrites } : { label });
  pass.setPipeline(pipeline);
  for (let i = 0; i < bindGroups.length; i++) {
    const bg = bindGroups[i];
    if (bg !== undefined) pass.setBindGroup(i, bg);
  }
  for (let d = 0; d < dispatches; d++) dispatchOne(pass);
  pass.end();
}

export async function runTimedComputeBatch<
  TShaderModule,
  TPipeline,
  TBindGroup,
  TQuerySet extends AutotuneQuerySetLike,
  TBuffer extends AutotuneReadBufferLike,
  TCommandBuffer,
  TPipelineLayout,
>(
  device: AutotuneGpuDeviceLike<TShaderModule, TPipeline, TBindGroup, TQuerySet, TBuffer, TCommandBuffer, TPipelineLayout>,
  pipeline: TPipeline,
  bindGroups: readonly (TBindGroup | null | undefined)[],
  dispatches: number,
  dispatchOne: (pass: AutotuneComputePassLike<TPipeline, TBindGroup>) => void,
  ts: GpuTimestampScratch<TQuerySet, TBuffer> | null,
  now: () => number,
): Promise<{
  readonly ms: number;
  readonly usedTimestamp: boolean;
  readonly timestampUnavailable: boolean;
  readonly failed: boolean;
  readonly errorMessage?: string;
}> {
  const pushScope = device.pushErrorScope;
  const popScope = device.popErrorScope;
  const hasScope = pushScope !== undefined && popScope !== undefined;
  let scopePromise: Promise<{ readonly message: string } | null> | null = null;
  let useTs = false;
  let t0 = 0;

  if (hasScope) pushScope.call(device, "validation");
  try {
    const encoder = device.createCommandEncoder({ label: "hull-autotune-enc" });
    const resolveQuerySet = encoder.resolveQuerySet;
    const copyBufferToBuffer = encoder.copyBufferToBuffer;
    useTs = ts !== null && resolveQuerySet !== undefined && copyBufferToBuffer !== undefined;
    encodeComputePass(
      encoder,
      "hull-autotune-pass",
      pipeline,
      bindGroups,
      dispatches,
      dispatchOne,
      useTs && ts
        ? { querySet: ts.querySet, beginningOfPassWriteIndex: 0, endOfPassWriteIndex: 1 }
        : undefined,
    );
    if (useTs && ts && resolveQuerySet && copyBufferToBuffer) {
      resolveQuerySet.call(encoder, ts.querySet, 0, 2, ts.resolveBuf, 0);
      copyBufferToBuffer.call(encoder, ts.resolveBuf, 0, ts.readBuf, 0, 16);
    }
    t0 = now();
    device.queue.submit([encoder.finish()]);
  } catch (err) {
    if (hasScope) {
      popScope.call(device).catch(() => null);
    }
    throw err;
  }
  if (hasScope) scopePromise = popScope.call(device);

  if (useTs && ts) {
    // WebGPU mapAsync(READ) already waits for the preceding queue.submit() + copyBufferToBuffer.
    // Awaiting onSubmittedWorkDone() first doubles round-trip latency (200ms vs 100ms on Firefox).
    let mapFailed = false;
    const mapPromise = ts.readBuf.mapAsync(ts.mapModeRead, 0, 16).catch(() => {
      mapFailed = true;
    });
    const [, validationErr] = await Promise.all([
      mapPromise,
      scopePromise ?? Promise.resolve(null),
    ]);
    const wallMs = now() - t0;
    if (validationErr !== null) {
      if (!mapFailed) {
        try {
          ts.readBuf.unmap();
        } catch {
          // Ignore unmap failure after validation error.
        }
      }
      return {
        ms: Infinity,
        usedTimestamp: false,
        timestampUnavailable: false,
        failed: true,
        errorMessage: validationErr.message,
      };
    }
    if (mapFailed) {
      return { ms: wallMs, usedTimestamp: false, timestampUnavailable: true, failed: false };
    }
    try {
      const stamps = new BigUint64Array(ts.readBuf.getMappedRange(0, 16));
      const begin = stamps[0] ?? 0n;
      const end = stamps[1] ?? 0n;
      // Return 0 when quantized below 1 tick so caller scales dispatches up without mixing wall-clock ms.
      return {
        ms: end > begin ? Number(end - begin) * 1e-6 : 0,
        usedTimestamp: true,
        timestampUnavailable: false,
        failed: false,
      };
    } catch {
      return { ms: wallMs, usedTimestamp: false, timestampUnavailable: true, failed: false };
    } finally {
      try {
        ts.readBuf.unmap();
      } catch {
        // Already unmapped.
      }
    }
  }

  const [, validationErr] = await Promise.all([
    device.queue.onSubmittedWorkDone(),
    scopePromise ?? Promise.resolve(null),
  ]);
  const wallMs = now() - t0;
  if (validationErr !== null) {
    return {
      ms: Infinity,
      usedTimestamp: false,
      timestampUnavailable: false,
      failed: true,
      errorMessage: validationErr.message,
    };
  }
  return { ms: wallMs, usedTimestamp: false, timestampUnavailable: false, failed: false };
}

/**
 * Evaluates 1..`ts.maxSlots` compute passes inside ONE `GPUCommandEncoder`, ONE `queue.submit()`,
 * ONE `GPUQuerySet` resolve, and ONE `mapAsync` readback (amortizing browser IPC polling quanta).
 */
export async function runTimedComputeMultiBatch<
  TShaderModule,
  TPipeline,
  TBindGroup,
  TQuerySet extends AutotuneQuerySetLike,
  TBuffer extends AutotuneReadBufferLike,
  TCommandBuffer,
  TPipelineLayout,
>(
  device: AutotuneGpuDeviceLike<TShaderModule, TPipeline, TBindGroup, TQuerySet, TBuffer, TCommandBuffer, TPipelineLayout>,
  passes: readonly TimedComputePassSpec<TPipeline, TBindGroup>[],
  ts: GpuTimestampScratch<TQuerySet, TBuffer>,
  now: () => number,
): Promise<{
  readonly msList: readonly number[];
  readonly wallMs: number;
  readonly usedTimestamp: boolean;
  readonly timestampUnavailable: boolean;
  readonly failed: boolean;
  readonly errorMessage?: string;
}> {
  if (passes.length < 1 || passes.length > ts.maxSlots) {
    throw new RangeError(
      `runTimedComputeMultiBatch: expected 1..${ts.maxSlots} passes, got ${passes.length}`,
    );
  }
  const pushScope = device.pushErrorScope;
  const popScope = device.popErrorScope;
  const hasScope = pushScope !== undefined && popScope !== undefined;
  let scopeOpen = false;
  let scopePromise: Promise<{ readonly message: string } | null> | null = null;
  const queryCount = passes.length * 2;
  const byteLen = passes.length * 16;
  let t0 = 0;

  if (hasScope) {
    pushScope.call(device, "validation");
    scopeOpen = true;
  }
  try {
    const encoder = device.createCommandEncoder({ label: "hull-autotune-multi-enc" });
    const resolveQuerySet = encoder.resolveQuerySet;
    const copyBufferToBuffer = encoder.copyBufferToBuffer;
    if (resolveQuerySet === undefined || copyBufferToBuffer === undefined) {
      if (scopeOpen && popScope) {
        scopeOpen = false;
        await popScope.call(device);
      }
      return {
        msList: [],
        wallMs: 0,
        usedTimestamp: false,
        timestampUnavailable: true,
        failed: false,
      };
    }
    for (let k = 0; k < passes.length; k++) {
      const spec = passes[k];
      if (!spec) continue;
      const warmCount = spec.warmupDispatches ?? 0;
      if (warmCount > 0) {
        encodeComputePass(
          encoder,
          "hull-autotune-warm",
          spec.pipeline,
          spec.bindGroups,
          warmCount,
          spec.dispatchOne,
        );
      }
      encodeComputePass(
        encoder,
        "hull-autotune-pass",
        spec.pipeline,
        spec.bindGroups,
        spec.dispatches,
        spec.dispatchOne,
        {
          querySet: ts.querySet,
          beginningOfPassWriteIndex: k * 2,
          endOfPassWriteIndex: k * 2 + 1,
        },
      );
    }
    resolveQuerySet.call(encoder, ts.querySet, 0, queryCount, ts.resolveBuf, 0);
    copyBufferToBuffer.call(encoder, ts.resolveBuf, 0, ts.readBuf, 0, byteLen);
    t0 = now();
    device.queue.submit([encoder.finish()]);
  } catch (err) {
    if (scopeOpen && popScope) {
      scopeOpen = false;
      popScope.call(device).catch(() => null);
    }
    throw err;
  }
  if (scopeOpen && popScope) {
    scopeOpen = false;
    scopePromise = popScope.call(device);
  }

  let mapFailed = false;
  const mapPromise = ts.readBuf.mapAsync(ts.mapModeRead, 0, byteLen).catch(() => {
    mapFailed = true;
  });
  const [, validationErr] = await Promise.all([
    mapPromise,
    scopePromise ?? Promise.resolve(null),
  ]);
  const wallMs = now() - t0;
  if (validationErr !== null) {
    if (!mapFailed) {
      try {
        ts.readBuf.unmap();
      } catch {
        // Ignore unmap failure after validation error.
      }
    }
    return {
      msList: [],
      wallMs,
      usedTimestamp: false,
      timestampUnavailable: false,
      failed: true,
      errorMessage: validationErr.message,
    };
  }
  if (mapFailed) {
    return {
      msList: [],
      wallMs,
      usedTimestamp: false,
      timestampUnavailable: true,
      failed: false,
    };
  }
  try {
    const stamps = new BigUint64Array(ts.readBuf.getMappedRange(0, byteLen));
    const msList: number[] = new Array<number>(passes.length);
    for (let k = 0; k < passes.length; k++) {
      const begin = stamps[k * 2] ?? 0n;
      const end = stamps[k * 2 + 1] ?? 0n;
      msList[k] = end > begin ? Number(end - begin) * 1e-6 : 0;
    }
    return {
      msList,
      wallMs,
      usedTimestamp: true,
      timestampUnavailable: false,
      failed: false,
    };
  } catch {
    return {
      msList: [],
      wallMs,
      usedTimestamp: false,
      timestampUnavailable: true,
      failed: false,
    };
  } finally {
    try {
      ts.readBuf.unmap();
    } catch {
      // Already unmapped.
    }
  }
}
