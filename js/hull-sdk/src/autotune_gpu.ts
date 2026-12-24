// Client-runtime WebGPU compute kernel autotuner with parallel pipeline compilation and zero leaks.

import { buildTuneCacheKey, detectEnvSignature, getDefaultTuneCache } from "./autotune_cache";
import { defaultNow, detectTimerResolutionUs } from "./autotune_math";
import { getBuiltinGpuPriors } from "./autotune_priors";
import { searchOnlineFactored, type TuneAxis } from "./autotune_ridge";
import type {
  AutotuneComputePassLike,
  AutotuneGpuDeviceLike,
  AutotuneQuerySetLike,
  AutotuneReadBufferLike,
  GpuTuneConfig,
  HullGpuTuneSpace,
  SpecializedComputeWgsl,
  TuneComputeKernelOptions,
  TuneComputeKernelResult,
} from "./autotune_gpu_types";
import {
  DEFAULT_MAX_WG_INVOCATIONS,
  DEFAULT_MAX_WG_PER_DIM,
  buildGpuFingerprint,
  createTimestampScratch,
  isValidCachedGpuConfig,
  runTimedComputeBatch,
  runTimedComputeMultiBatch,
  specializeComputeWgsl,
  type TimedComputePassSpec,
} from "./autotune_wgsl";

function isDocumentHidden(): boolean {
  return typeof document !== "undefined" && document.hidden === true;
}

function isBindGroupArray<TBindGroup>(
  bg: TBindGroup | readonly (TBindGroup | null | undefined)[],
): bg is readonly (TBindGroup | null | undefined)[] {
  return Array.isArray(bg);
}

/**
 * Autotunes a WebGPU compute kernel over `(workgroup, items, vec)` using parallel async
 * pipeline compilation, `timestamp-query` or batched `onSubmittedWorkDone` timing,
 * OnlineFactored search, zero-leak scratch resource cleanup, and persistent caching.
 *
 * NOTE: GPU probes execute repeated compute dispatches (up to 256 per batch) against the
 * bind groups returned by `createBindGroup` without snapshotting or restoring GPU buffer
 * contents. Callers MUST supply scratch or idempotent buffers during tuning.
 */
export async function tuneComputeKernel<
  TShaderModule = GPUShaderModule,
  TPipeline = GPUComputePipeline,
  TBindGroup = GPUBindGroup,
  TQuerySet extends AutotuneQuerySetLike = GPUQuerySet,
  TBuffer extends AutotuneReadBufferLike = GPUBuffer,
  TCommandBuffer = GPUCommandBuffer,
  TPipelineLayout = GPUPipelineLayout,
>(
  device: AutotuneGpuDeviceLike<TShaderModule, TPipeline, TBindGroup, TQuerySet, TBuffer, TCommandBuffer, TPipelineLayout>,
  wgsl: string,
  space: HullGpuTuneSpace,
  createBindGroup: (
    pipeline: TPipeline,
    specialized: SpecializedComputeWgsl,
  ) => TBindGroup | readonly (TBindGroup | null | undefined)[],
  elementCount: number,
  opts?: TuneComputeKernelOptions<TPipeline, TBindGroup, TPipelineLayout>,
): Promise<TuneComputeKernelResult<TPipeline>> {
  if (!Number.isFinite(elementCount) || elementCount <= 0) {
    throw new RangeError(`tuneComputeKernel: invalid elementCount ${elementCount}`);
  }
  const now = opts?.now ?? defaultNow;
  const startMs = now();
  const maxWg = Math.min(
    device.limits?.maxComputeInvocationsPerWorkgroup ?? DEFAULT_MAX_WG_INVOCATIONS,
    device.limits?.maxComputeWorkgroupSizeX ?? DEFAULT_MAX_WG_INVOCATIONS,
  );
  const maxWgPerDim = device.limits?.maxComputeWorkgroupsPerDimension ?? DEFAULT_MAX_WG_PER_DIM;

  const validWorkgroups = space.workgroups.filter((w) => Number.isInteger(w) && w > 0 && w <= maxWg);
  const validItems = space.items.filter((i) => Number.isInteger(i) && i > 0);
  const validVecs = space.vecs.filter(
    (v): v is 1 | 4 => v === 1 || (v === 4 && Boolean(space.vec4EntryPoint)),
  );
  if (validWorkgroups.length === 0 || validItems.length === 0 || validVecs.length === 0) {
    throw new Error(`tuneComputeKernel: empty valid search space for "${space.entryPoint}"`);
  }
  if (space.defaultItems === 1 && validItems.some((i) => i > 1) && !space.itemsEntryPoint) {
    throw new Error(`tuneComputeKernel: "${space.entryPoint}" requires itemsEntryPoint for items>1 with defaultItems=1`);
  }
  if (!validWorkgroups.includes(space.defaultWorkgroup)) {
    throw new RangeError(`tuneComputeKernel: defaultWorkgroup (${space.defaultWorkgroup}) is invalid or exceeds limit (${maxWg})`);
  }
  if (!validItems.includes(space.defaultItems)) {
    throw new RangeError(`tuneComputeKernel: defaultItems (${space.defaultItems}) not in space.items`);
  }
  if (!validVecs.includes(space.defaultVec)) {
    throw new RangeError(`tuneComputeKernel: defaultVec (${space.defaultVec}) not in valid space.vecs`);
  }

  const defaultCfg: GpuTuneConfig = {
    workgroup: space.defaultWorkgroup,
    items: space.defaultItems,
    vec: space.defaultVec,
  };

  const isDispatchFeasible = (cfg: GpuTuneConfig): boolean =>
    opts?.dispatch !== undefined ||
    Math.max(1, Math.ceil(elementCount / (cfg.workgroup * cfg.items * cfg.vec))) <= maxWgPerDim;

  if (!isDispatchFeasible(defaultCfg)) {
    throw new RangeError(
      `tuneComputeKernel: default config dispatch count exceeds maxComputeWorkgroupsPerDimension (${maxWgPerDim})`,
    );
  }

  const adapterInfo = opts?.adapterInfo ?? device.adapterInfo;
  const cache = opts?.cache ?? getDefaultTuneCache();
  const cacheKey = buildTuneCacheKey({
    hullVersion: opts?.hullVersion ?? "v1",
    layoutHash: buildGpuFingerprint(wgsl, space, elementCount, opts?.layoutHash),
    kernelName: `gpu:${space.entryPoint}`,
    envSignature: opts?.envSignature ?? detectEnvSignature(adapterInfo),
  });

  let totalCompileMs = 0;
  let baselineCompileMs = 0;
  let activeCompiles = 0;
  let compileSpanStart = 0;

  const compileOne = async (
    cfg: GpuTuneConfig,
    isBaseline = false,
  ): Promise<{ readonly specialized: SpecializedComputeWgsl; readonly pipeline: TPipeline }> => {
    const t0 = now();
    if (activeCompiles === 0) compileSpanStart = t0;
    activeCompiles += 1;
    try {
      const specialized = specializeComputeWgsl(wgsl, space, cfg, maxWg);
      const module = device.createShaderModule({
        code: specialized.code,
        label: `hull-tune-${specialized.entryPoint}-wg${cfg.workgroup}-i${cfg.items}-v${cfg.vec}`,
      });
      const pipeline = await device.createComputePipelineAsync({
        label: `hull-tune-${specialized.entryPoint}`,
        layout: opts?.pipelineLayout ?? "auto",
        compute: { module, entryPoint: specialized.entryPoint },
      });
      if (isBaseline && baselineCompileMs === 0) {
        baselineCompileMs = Math.max(0, now() - t0);
      }
      return { specialized, pipeline };
    } finally {
      activeCompiles -= 1;
      if (activeCompiles === 0) {
        totalCompileMs += Math.max(0, now() - compileSpanStart);
      }
    }
  };

  const cachedRaw = await cache.get<unknown>(cacheKey);
  if (isValidCachedGpuConfig(cachedRaw, validWorkgroups, validItems, validVecs) && isDispatchFeasible(cachedRaw)) {
    try {
      const { specialized, pipeline } = await compileOne(cachedRaw);
      return {
        config: cachedRaw,
        pipeline,
        entryPoint: specialized.entryPoint,
        workgroupSize: specialized.workgroupSize,
        elementsPerInvocation: specialized.elementsPerInvocation,
        cached: true,
        stats: {
          baselineMs: 0,
          bestMs: 0,
          speedup: 1,
          evaluations: 0,
          elapsedMs: Math.max(0, now() - startMs),
          compileMs: totalCompileMs,
          aborted: false,
          completed: true,
          timingMode: "cached",
        },
      };
    } catch {
      await cache.delete(cacheKey);
    }
  }

  const shouldAbort = (): boolean => (opts?.shouldAbort?.() ?? false) || isDocumentHidden();
  const tsScratch = createTimestampScratch(device, opts?.useTimestampQuery !== false);
  const compiled = new Map<number, { readonly specialized: SpecializedComputeWgsl; readonly pipeline: TPipeline }>();
  const failedIndices = new Set<number>();
  const boundGroups = new Map<number, readonly (TBindGroup | null | undefined)[]>();
  let timingMode: "timestamp-query" | "work-done" = tsScratch ? "timestamp-query" : "work-done";

  class TimestampFallbackSignal extends Error {}

  try {
    const axes: readonly TuneAxis[] = [
      { name: "workgroup", values: validWorkgroups },
      { name: "items", values: validItems },
      { name: "vec", values: validVecs },
    ];
    const toCfg = (vals: readonly number[]): GpuTuneConfig => ({
      workgroup: vals[0] ?? defaultCfg.workgroup,
      items: vals[1] ?? defaultCfg.items,
      vec: vals[2] === 4 ? 4 : 1,
    });
    const baselineIndex =
      (validWorkgroups.indexOf(defaultCfg.workgroup) * validItems.length + validItems.indexOf(defaultCfg.items)) *
        validVecs.length +
      validVecs.indexOf(defaultCfg.vec);

    const warmCandidates: readonly GpuTuneConfig[] = [
      ...(opts?.warmStart ?? []),
      ...(opts?.useBuiltinPriors !== false ? getBuiltinGpuPriors(space, adapterInfo) : []),
    ];
    const warmStartIndices: number[] = [];
    const seenWarm = new Set<number>([baselineIndex]);
    for (const cfg of warmCandidates) {
      const wi = validWorkgroups.indexOf(cfg.workgroup);
      const ii = validItems.indexOf(cfg.items);
      const vi = validVecs.indexOf(cfg.vec);
      if (wi < 0 || ii < 0 || vi < 0) continue;
      if (!isDispatchFeasible(cfg)) continue;
      const idx = (wi * validItems.length + ii) * validVecs.length + vi;
      if (!seenWarm.has(idx)) {
        seenWarm.add(idx);
        warmStartIndices.push(idx);
      }
    }

    const totalBudgetMs = opts?.budgetMs ?? 500;
    let multiBatchWallMs = 0;
    let multiBatchCompiled = 0;
    const effectivePrepPerPipelineMs = (): number =>
      multiBatchCompiled > 0 ? multiBatchWallMs / multiBatchCompiled : baselineCompileMs;
    const requestedMinSampleMs = opts?.minSampleMs ?? 2;
    let cachedWorkDoneFloorMs: number | null = null;
    const getWorkDoneMinSampleMs = (budgetForRun: number): number => {
      if (cachedWorkDoneFloorMs === null) {
        cachedWorkDoneFloorMs = detectTimerResolutionUs(4, now) * 0.001;
      }
      const adaptiveFloor = Math.min(cachedWorkDoneFloorMs * 10, Math.max(0.5, budgetForRun * 0.04));
      return Math.max(requestedMinSampleMs, adaptiveFloor);
    };

    const runSearch = async (activeTs: typeof tsScratch) => {
      const budgetForRun = Math.max(1, totalBudgetMs - (now() - startMs));
      const minSampleMs =
        activeTs !== null
          ? Math.min(requestedMinSampleMs, Math.max(0.5, budgetForRun * 0.04))
          : getWorkDoneMinSampleMs(budgetForRun);
      const activeFloorMs = activeTs !== null ? 0.1 : (cachedWorkDoneFloorMs ?? 0.1);
      const minImprovementRatio = Math.min(0.5, (2 * activeFloorMs) / Math.max(0.1, minSampleMs * 2));
      let calibratedDispatches: number | null = null;
      let baselineDispatchMs = 0;
      const warmedPipelines = new Set<number>();

      const maxPrepareBatchSize = (): number => {
        const perPipelineMs = effectivePrepPerPipelineMs();
        const remainingExploreMs = Math.max(0, totalBudgetMs * 0.45 - (now() - startMs));
        if (perPipelineMs < 15) {
          if (activeTs !== null) {
            const cap = Math.min(12, activeTs.maxSlots);
            if (baselineDispatchMs > 0 && calibratedDispatches !== null) {
              const estCandGpuMs = baselineDispatchMs * (calibratedDispatches + 1);
              if (estCandGpuMs >= 5) {
                const gpuBudgetMs = Math.max(0, totalBudgetMs * 0.55 - (now() - startMs));
                const gpuAffordable = Math.floor(gpuBudgetMs / estCandGpuMs);
                return Math.max(1, Math.min(cap, gpuAffordable));
              }
            }
            return cap;
          }
          return baselineCompileMs <= 0 ? 4 : 8;
        }
        if (multiBatchCompiled > 0 && baselineCompileMs / Math.max(0.1, perPipelineMs) >= 1.6) {
          const parallelRatio = baselineCompileMs / Math.max(0.1, perPipelineMs);
          const scaledCap = Math.min(12, Math.max(8, Math.ceil(parallelRatio * 4)));
          const affordable = Math.floor(remainingExploreMs / Math.max(1, perPipelineMs));
          return Math.max(4, Math.min(scaledCap, affordable || 4));
        }
        const affordable = Math.floor(remainingExploreMs / Math.max(10, perPipelineMs));
        if (perPipelineMs >= 40) return Math.max(2, Math.min(3, affordable || 2));
        return Math.max(2, Math.min(4, affordable || 3));
      };

      const prepareCandidate = async (
        idx: number,
        cfg: GpuTuneConfig,
      ): Promise<{
        readonly pipeline: TPipeline;
        readonly bgs: readonly (TBindGroup | null | undefined)[];
        readonly dispatchOne: (pass: AutotuneComputePassLike<TPipeline, TBindGroup>) => void;
      } | null> => {
        if (failedIndices.has(idx) || !isDispatchFeasible(cfg)) return null;
        let entry = compiled.get(idx);
        if (!entry) {
          try {
            entry = await compileOne(cfg, idx === baselineIndex);
            compiled.set(idx, entry);
          } catch (err) {
            if (idx === baselineIndex) throw err;
            failedIndices.add(idx);
            return null;
          }
        }
        const { specialized, pipeline } = entry;
        let bgs = boundGroups.get(idx);
        if (!bgs) {
          const rawBgs = createBindGroup(pipeline, specialized);
          bgs = isBindGroupArray(rawBgs) ? rawBgs : [rawBgs];
          boundGroups.set(idx, bgs);
        }
        const dispatchOne = (pass: AutotuneComputePassLike<TPipeline, TBindGroup>): void => {
          if (opts?.dispatch) {
            opts.dispatch(pass, specialized, elementCount);
            return;
          }
          pass.dispatchWorkgroups(
            Math.max(1, Math.ceil(elementCount / (specialized.workgroupSize * specialized.elementsPerInvocation))),
          );
        };
        return { pipeline, bgs, dispatchOne };
      };

      const calibrateBaselineTs = async (
        sampleMs: number,
        ts: NonNullable<typeof activeTs>,
      ): Promise<number> => {
        const prepared = await prepareCandidate(baselineIndex, defaultCfg);
        if (!prepared) {
          throw new Error(`tuneComputeKernel: default kernel could not be prepared`);
        }
        const { pipeline, bgs, dispatchOne } = prepared;
        // Safe 2-dispatch Step 1 (1 warmup + 1 timed) so slow 60-200ms kernels never stall the GPU.
        const step1 = await runTimedComputeMultiBatch(
          device,
          [{ pipeline, bindGroups: bgs, dispatches: 1, warmupDispatches: 1, dispatchOne }],
          ts,
          now,
        );
        if (step1.failed) {
          throw new Error(
            `tuneComputeKernel: default kernel failed validation: ${step1.errorMessage ?? "unknown"}`,
          );
        }
        if (step1.timestampUnavailable) throw new TimestampFallbackSignal();
        warmedPipelines.add(baselineIndex);

        const ms1 = step1.msList[0] ?? 0;
        if (ms1 >= sampleMs * 0.85) {
          calibratedDispatches = 1;
          baselineDispatchMs = ms1;
          return ms1;
        }
        if (shouldAbort()) {
          return ms1;
        }
        if (ms1 > 0.2) {
          const target = Math.min(256, Math.max(2, Math.ceil((sampleMs / ms1) * 1.25)));
          const step2 = await runTimedComputeMultiBatch(
            device,
            [{ pipeline, bindGroups: bgs, dispatches: target, dispatchOne }],
            ts,
            now,
          );
          if (step2.failed) {
            throw new Error(
              `tuneComputeKernel: default kernel failed validation: ${step2.errorMessage ?? "unknown"}`,
            );
          }
          if (step2.timestampUnavailable) throw new TimestampFallbackSignal();
          const msT = step2.msList[0] ?? 0;
          if (msT > 0) {
            calibratedDispatches = target;
            baselineDispatchMs = msT / target;
            return baselineDispatchMs;
          }
          // Guard quantized boundary straddling with a bounded probe (target * 4, capped at 256)
          // instead of jumping straight to 256 dispatches on a >0.2ms kernel.
          if (target < 256 && !shouldAbort()) {
            const probe = Math.min(256, target * 4);
            const step3 = await runTimedComputeMultiBatch(
              device,
              [{ pipeline, bindGroups: bgs, dispatches: probe, dispatchOne }],
              ts,
              now,
            );
            if (step3.failed) {
              throw new Error(
                `tuneComputeKernel: default kernel failed validation: ${step3.errorMessage ?? "unknown"}`,
              );
            }
            if (step3.timestampUnavailable) throw new TimestampFallbackSignal();
            const msProbe = step3.msList[0] ?? 0;
            if (msProbe > 0) {
              baselineDispatchMs = msProbe / probe;
              calibratedDispatches = Math.min(
                256,
                Math.max(1, Math.ceil((sampleMs / baselineDispatchMs) * 1.25)),
              );
              return baselineDispatchMs;
            }
          }
          if (!shouldAbort()) throw new TimestampFallbackSignal();
          return 0;
        }
        // Fast/quantized kernel (ms1 <= 0.2ms): probe 32 and 256 dispatches in ONE command buffer (~<=58ms GPU).
        const step2 = await runTimedComputeMultiBatch(
          device,
          [
            { pipeline, bindGroups: bgs, dispatches: 32, dispatchOne },
            { pipeline, bindGroups: bgs, dispatches: 256, dispatchOne },
          ],
          ts,
          now,
        );
        if (step2.failed) {
          throw new Error(
            `tuneComputeKernel: default kernel failed validation: ${step2.errorMessage ?? "unknown"}`,
          );
        }
        if (step2.timestampUnavailable) throw new TimestampFallbackSignal();
        const ms32 = step2.msList[0] ?? 0;
        const ms256 = step2.msList[1] ?? 0;
        if (ms32 >= sampleMs * 0.85) {
          baselineDispatchMs = ms32 / 32;
          calibratedDispatches = Math.min(
            32,
            Math.max(1, Math.ceil((sampleMs / baselineDispatchMs) * 1.25)),
          );
          return baselineDispatchMs;
        }
        if (ms256 > 0) {
          baselineDispatchMs = ms256 / 256;
          calibratedDispatches = Math.min(
            256,
            Math.max(1, Math.ceil((sampleMs / baselineDispatchMs) * 1.25)),
          );
          return baselineDispatchMs;
        }
        if (!shouldAbort()) throw new TimestampFallbackSignal();
        return 0;
      };

      const targetDispatchesForSample = (sampleMs: number): number => {
        const baseD = calibratedDispatches ?? 1;
        if (baselineDispatchMs <= 0) {
          return Math.min(256, Math.max(1, Math.round(baseD * (sampleMs / minSampleMs))));
        }
        if (baselineDispatchMs * baseD >= sampleMs) {
          return baseD;
        }
        return Math.min(256, Math.max(baseD, Math.ceil(sampleMs / baselineDispatchMs)));
      };

      const measureCandidate = async (idx: number, cfg: GpuTuneConfig, sampleMs: number): Promise<number> => {
        if (activeTs !== null && idx === baselineIndex && calibratedDispatches === null) {
          return calibrateBaselineTs(sampleMs, activeTs);
        }
        const prepared = await prepareCandidate(idx, cfg);
        if (!prepared) return Infinity;
        const { pipeline, bgs, dispatchOne } = prepared;

        if (!warmedPipelines.has(idx)) {
          const warm = await runTimedComputeBatch(device, pipeline, bgs, 1, dispatchOne, activeTs, now);
          if (warm.failed) {
            if (idx === baselineIndex) throw new Error(`tuneComputeKernel: default kernel failed validation: ${warm.errorMessage ?? "unknown"}`);
            failedIndices.add(idx);
            return Infinity;
          }
          if (activeTs && warm.timestampUnavailable) throw new TimestampFallbackSignal();
          warmedPipelines.add(idx);
        }

        let dispatches = calibratedDispatches !== null ? targetDispatchesForSample(sampleMs) : 1;
        while (true) {
          const res = await runTimedComputeBatch(device, pipeline, bgs, dispatches, dispatchOne, activeTs, now);
          if (res.failed) {
            if (idx === baselineIndex) throw new Error(`tuneComputeKernel: default kernel failed validation: ${res.errorMessage ?? "unknown"}`);
            failedIndices.add(idx);
            return Infinity;
          }
          if (activeTs && res.timestampUnavailable) throw new TimestampFallbackSignal();
          if (res.ms >= sampleMs * 0.85 || dispatches >= 256 || shouldAbort()) {
            if (activeTs && res.ms <= 0 && !shouldAbort()) throw new TimestampFallbackSignal();
            const perDispatch = res.ms > 0 ? res.ms / dispatches : 0;
            if (idx === baselineIndex && calibratedDispatches === null && perDispatch > 0) {
              calibratedDispatches = dispatches;
              baselineDispatchMs = perDispatch;
            }
            return perDispatch;
          }
          const next =
            res.ms <= 0
              ? dispatches * 4
              : Math.max(
                  res.ms < sampleMs * 0.4 ? dispatches * 2 : dispatches + 1,
                  Math.ceil(dispatches * (sampleMs / res.ms) * 1.15),
                );
          dispatches = Math.min(256, next);
        }
      };

      const measureBatchTs = async (
        configs: readonly (readonly number[])[],
        indices: readonly number[],
        sampleMs: number,
        ts: NonNullable<typeof activeTs>,
      ): Promise<readonly number[]> => {
        if (indices.length === 1 && indices[0] === baselineIndex && calibratedDispatches === null) {
          return [await calibrateBaselineTs(sampleMs, ts)];
        }
        if (calibratedDispatches === null) {
          await calibrateBaselineTs(minSampleMs, ts);
        }
        const dispatches = targetDispatchesForSample(sampleMs);
        const results: number[] = new Array<number>(indices.length).fill(Infinity);
        interface PendingPass {
          readonly outPos: number;
          readonly idx: number;
          readonly cfg: GpuTuneConfig;
          readonly spec: TimedComputePassSpec<TPipeline, TBindGroup>;
        }
        const pending: PendingPass[] = [];
        const seenWarmInBatch = new Set<number>();

        for (let i = 0; i < indices.length; i++) {
          const idx = indices[i];
          if (idx === undefined) continue;
          const cfg = toCfg(configs[i] ?? []);
          const prepared = await prepareCandidate(idx, cfg);
          if (!prepared) continue;
          const needsWarm = !warmedPipelines.has(idx) && !seenWarmInBatch.has(idx);
          seenWarmInBatch.add(idx);
          pending.push({
            outPos: i,
            idx,
            cfg,
            spec: {
              pipeline: prepared.pipeline,
              bindGroups: prepared.bgs,
              dispatches,
              warmupDispatches: needsWarm ? 1 : 0,
              dispatchOne: prepared.dispatchOne,
            },
          });
        }

        const recordBatchOutcomes = async (
          items: readonly PendingPass[],
          msList: readonly number[],
        ): Promise<void> => {
          let anyPositive = false;
          for (let k = 0; k < items.length; k++) {
            const item = items[k];
            if (!item) continue;
            warmedPipelines.add(item.idx);
            const ms = msList[k] ?? 0;
            if (ms > 0) {
              anyPositive = true;
              results[item.outPos] = ms / dispatches;
            } else {
              results[item.outPos] = 0;
            }
          }
          if (!anyPositive && dispatches >= 256 && !shouldAbort()) {
            throw new TimestampFallbackSignal();
          }
          if (dispatches < 256 && !shouldAbort()) {
            const zeros = items.filter((item) => results[item.outPos] === 0);
            if (zeros.length > 0 && now() - startMs < totalBudgetMs) {
              const scaled = Math.min(256, dispatches * 16);
              const retry = await runTimedComputeMultiBatch(
                device,
                zeros.map((item, k) => ({
                  ...item.spec,
                  dispatches: scaled,
                  warmupDispatches: k === 0 ? 1 : 0,
                })),
                ts,
                now,
              );
              if (retry.failed || retry.timestampUnavailable) {
                throw new TimestampFallbackSignal();
              }
              for (let k = 0; k < zeros.length; k++) {
                const item = zeros[k];
                if (!item) continue;
                const retryMs = retry.msList[k] ?? 0;
                results[item.outPos] = retryMs > 0 ? retryMs / scaled : 0;
              }
            }
          }
        };

        const isolateValidationFailures = async (
          sub: readonly PendingPass[],
        ): Promise<readonly PendingPass[]> => {
          const pushScope = device.pushErrorScope;
          const popScope = device.popErrorScope;
          if (!pushScope || !popScope) {
            return [];
          }
          const uniqueItems: PendingPass[] = [];
          const seenIdx = new Set<number>();
          for (const item of sub) {
            if (seenIdx.has(item.idx)) continue;
            seenIdx.add(item.idx);
            uniqueItems.push(item);
          }
          // Submit 1-dispatch probes under independent validation scopes with zero mapAsync/workDone round-trips.
          const scopePromises: Promise<{ readonly message: string } | null>[] = [];
          for (const item of uniqueItems) {
            pushScope.call(device, "validation");
            try {
              const encoder = device.createCommandEncoder({ label: "hull-autotune-validate" });
              const pass = encoder.beginComputePass({ label: "hull-autotune-validate-pass" });
              pass.setPipeline(item.spec.pipeline);
              for (let b = 0; b < item.spec.bindGroups.length; b++) {
                const bg = item.spec.bindGroups[b];
                if (bg !== undefined) pass.setBindGroup(b, bg);
              }
              item.spec.dispatchOne(pass);
              pass.end();
              device.queue.submit([encoder.finish()]);
            } catch (err) {
              popScope.call(device).catch(() => null);
              throw err;
            }
            scopePromises.push(popScope.call(device));
          }
          const errs = await Promise.all(scopePromises);
          for (let i = 0; i < uniqueItems.length; i++) {
            const item = uniqueItems[i];
            const err = errs[i] ?? null;
            if (!item) continue;
            if (err !== null) {
              if (item.idx === baselineIndex) {
                throw new Error(`tuneComputeKernel: default kernel failed validation: ${err.message}`);
              }
              failedIndices.add(item.idx);
            } else {
              warmedPipelines.add(item.idx);
            }
          }
          return sub.filter((item) => !failedIndices.has(item.idx));
        };

        for (let offset = 0; offset < pending.length; offset += ts.maxSlots) {
          const sub = pending.slice(offset, offset + ts.maxSlots);
          // Always warm slot 0 so post-idle GPU wake penalty never biases the first pass (e.g. baseline in playoff).
          const subSpecs = sub.map((item, k) =>
            k === 0 && (item.spec.warmupDispatches ?? 0) === 0
              ? { ...item.spec, warmupDispatches: 1 }
              : item.spec,
          );
          const batchRes = await runTimedComputeMultiBatch(device, subSpecs, ts, now);
          if (batchRes.failed) {
            const survivors = await isolateValidationFailures(sub);
            if (survivors.length === 0 || shouldAbort() || now() - startMs >= totalBudgetMs) {
              continue;
            }
            const retrySpecs = survivors.map((item, k) => ({
              ...item.spec,
              warmupDispatches: k === 0 ? 1 : 0,
            }));
            const retryRes = await runTimedComputeMultiBatch(device, retrySpecs, ts, now);
            if (retryRes.failed) {
              for (const item of survivors) {
                if (item.idx === baselineIndex) {
                  throw new Error(
                    `tuneComputeKernel: default kernel failed validation: ${retryRes.errorMessage ?? "unknown"}`,
                  );
                }
                failedIndices.add(item.idx);
              }
              continue;
            }
            if (retryRes.timestampUnavailable) throw new TimestampFallbackSignal();
            await recordBatchOutcomes(survivors, retryRes.msList);
            continue;
          }
          if (batchRes.timestampUnavailable) throw new TimestampFallbackSignal();
          await recordBatchOutcomes(sub, batchRes.msList);
        }
        return results;
      };

      const knownPrepMs = effectivePrepPerPipelineMs();
      return searchOnlineFactored(
        axes,
        (vals, idx, sampleMs) => measureCandidate(idx, toCfg(vals), sampleMs),
        {
          budgetMs: budgetForRun,
          minSampleMs,
          minImprovementRatio,
          ...(activeTs !== null
            ? {
                evaluateBatch: (configs: readonly (readonly number[])[], indices: readonly number[], sampleMs: number) =>
                  measureBatchTs(configs, indices, sampleMs, activeTs),
              }
            : {}),
          ...(opts?.seedCount !== undefined ? { seedCount: opts.seedCount } : {}),
          ...(opts?.playoffCount !== undefined ? { playoffCount: opts.playoffCount } : {}),
          ...(opts?.seed !== undefined ? { seed: opts.seed } : {}),
          ...(warmStartIndices.length > 0 ? { warmStartIndices } : {}),
          ...(knownPrepMs > 0 ? { initialPrepPerItemMs: knownPrepMs } : {}),
          maxPrepareBatchSize,
          baselineIndex,
          shouldAbort,
          now,
          prepareBatch: async (indices, configs) => {
            const toBuild: { readonly idx: number; readonly cfg: GpuTuneConfig }[] = [];
            for (let i = 0; i < indices.length; i++) {
              const idx = indices[i];
              if (idx === undefined || compiled.has(idx) || failedIndices.has(idx)) continue;
              const cfg = toCfg(configs[i] ?? []);
              if (!isDispatchFeasible(cfg)) {
                failedIndices.add(idx);
                continue;
              }
              toBuild.push({ idx, cfg });
            }
            if (toBuild.length === 0) return 0;
            const batchStart = now();
            const settled = await Promise.allSettled(
              toBuild.map(async (item) => [item.idx, await compileOne(item.cfg, item.idx === baselineIndex)] as const),
            );
            const batchWall = Math.max(0, now() - batchStart);
            if (toBuild.length >= 2) {
              multiBatchWallMs += batchWall;
              multiBatchCompiled += toBuild.length;
            }
            for (let i = 0; i < settled.length; i++) {
              const outcome = settled[i];
              const item = toBuild[i];
              if (!outcome || !item) continue;
              if (outcome.status === "fulfilled") {
                compiled.set(outcome.value[0], outcome.value[1]);
              } else {
                if (item.idx === baselineIndex) throw outcome.reason;
                failedIndices.add(item.idx);
              }
            }
            return toBuild.length;
          },
        },
      );
    };

    let search;
    try {
      search = await runSearch(tsScratch);
    } catch (err) {
      if (tsScratch && err instanceof TimestampFallbackSignal) {
        timingMode = "work-done";
        search = await runSearch(null);
      } else {
        throw err;
      }
    }

    const improved = search.completed && !search.aborted && search.bestMs > 0 && search.bestMs < search.baselineMs;
    const chosenIdx = improved ? search.bestIndex : baselineIndex;
    const chosenCfg = improved ? toCfg(search.bestConfig) : defaultCfg;
    const chosenBuilt = compiled.get(chosenIdx) ?? (await compileOne(chosenCfg));

    if (search.completed && !search.aborted) await cache.set(cacheKey, chosenCfg);

    return {
      config: chosenCfg,
      pipeline: chosenBuilt.pipeline,
      entryPoint: chosenBuilt.specialized.entryPoint,
      workgroupSize: chosenBuilt.specialized.workgroupSize,
      elementsPerInvocation: chosenBuilt.specialized.elementsPerInvocation,
      cached: false,
      stats: {
        baselineMs: search.baselineMs,
        bestMs: improved ? search.bestMs : search.baselineMs,
        speedup: improved ? search.speedup : 1,
        evaluations: search.evaluations,
        elapsedMs: Math.max(0, now() - startMs),
        compileMs: totalCompileMs,
        aborted: search.aborted,
        completed: search.completed,
        timingMode,
      },
    };
  } finally {
    tsScratch?.destroy();
  }
}
