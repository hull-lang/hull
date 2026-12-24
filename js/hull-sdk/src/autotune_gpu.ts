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
  specializeComputeWgsl,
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
    const maxPrepareBatchSize = (): number => {
      if (baselineCompileMs <= 0) return 4;
      const perPipelineMs = effectivePrepPerPipelineMs();
      const remainingExploreMs = Math.max(0, totalBudgetMs * 0.45 - (now() - startMs));
      if (multiBatchCompiled > 0 && baselineCompileMs / Math.max(0.1, perPipelineMs) >= 1.6) {
        const parallelRatio = baselineCompileMs / Math.max(0.1, perPipelineMs);
        const scaledCap = Math.min(12, Math.max(8, Math.ceil(parallelRatio * 4)));
        const affordable = Math.floor(remainingExploreMs / Math.max(1, perPipelineMs));
        return Math.max(4, Math.min(scaledCap, affordable || 4));
      }
      const affordable = Math.floor(remainingExploreMs / Math.max(10, perPipelineMs));
      if (perPipelineMs >= 40) return Math.max(2, Math.min(3, affordable || 2));
      if (perPipelineMs >= 15) return Math.max(2, Math.min(4, affordable || 3));
      return 8;
    };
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
      const measureCandidate = async (idx: number, cfg: GpuTuneConfig, sampleMs: number): Promise<number> => {
        if (failedIndices.has(idx) || !isDispatchFeasible(cfg)) return Infinity;
        let entry = compiled.get(idx);
        if (!entry) {
          try {
            entry = await compileOne(cfg, idx === baselineIndex);
            compiled.set(idx, entry);
          } catch (err) {
            if (idx === baselineIndex) throw err;
            failedIndices.add(idx);
            return Infinity;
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

        const warm = await runTimedComputeBatch(device, pipeline, bgs, 1, dispatchOne, activeTs, now);
        if (warm.failed) {
          if (idx === baselineIndex) throw new Error(`tuneComputeKernel: default kernel failed validation: ${warm.errorMessage ?? "unknown"}`);
          failedIndices.add(idx);
          return Infinity;
        }
        if (activeTs && warm.timestampUnavailable) throw new TimestampFallbackSignal();

        let dispatches = 1;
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
            return res.ms > 0 ? res.ms / dispatches : 0;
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

      const knownPrepMs = effectivePrepPerPipelineMs();
      return searchOnlineFactored(
        axes,
        (vals, idx, sampleMs) => measureCandidate(idx, toCfg(vals), sampleMs),
        {
          budgetMs: budgetForRun,
          minSampleMs,
          minImprovementRatio,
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
