// OnlineFactored autotune search engine backed by closed-form Ridge regression.

import {
  buildFeaturePlan,
  decodeCoords,
  encodeFeatures,
  predictIndex,
  sampleBalancedLhs,
} from "./autotune_features";
import {
  createRng,
  defaultNow,
  fitRidge,
  robustMedian,
  yieldToMainThread,
} from "./autotune_math";

export { detectTimerResolutionUs, fitRidge, measureAdaptiveMs } from "./autotune_math";

export interface TuneAxis {
  readonly name: string;
  readonly values: readonly number[];
}

export interface FactoredSearchOptions {
  readonly budgetMs?: number;
  readonly seedCount?: number;
  readonly playoffCount?: number;
  readonly minSampleMs?: number;
  readonly minImprovementRatio?: number;
  readonly shouldAbort?: () => boolean;
  readonly seed?: number;
  readonly baselineIndex?: number;
  readonly yieldIntervalMs?: number;
  readonly prepareBatch?: (
    indices: readonly number[],
    configs: readonly (readonly number[])[],
  ) => number | void | Promise<number | void>;
  readonly evaluateBatch?: FactoredBatchEvaluator;
  readonly initialPrepPerItemMs?: number;
  readonly warmStartIndices?: readonly number[];
  readonly maxPrepareBatchSize?: number | (() => number);
  readonly now?: () => number;
}

export interface FactoredSearchResult {
  readonly bestIndex: number;
  readonly bestConfig: readonly number[];
  readonly bestMs: number;
  readonly baselineMs: number;
  readonly speedup: number;
  readonly evaluations: number;
  readonly elapsedMs: number;
  readonly aborted: boolean;
  readonly completed: boolean;
}

export type FactoredEvaluator = (
  config: readonly number[],
  index: number,
  sampleMs: number,
) => number | Promise<number>;

export type FactoredBatchEvaluator = (
  configs: readonly (readonly number[])[],
  indices: readonly number[],
  sampleMs: number,
) => readonly number[] | Promise<readonly number[]>;

const DEFAULT_SEED = 0x9e3779b9;

/**
 * OnlineFactored autotune search over 1..6 discrete axes:
 * balanced LHS seeds -> 2 rounds of Ridge ranking on `log(ms)` -> 1-hop coordinate polish ->
 * interleaved top-K high-precision playoff (up to `minSampleMs * 2.5`, dynamically sized to
 * remaining budget and observed per-evaluation wall cost) with baseline-first replay and `> 3x` outlier rejection.
 */
export async function searchOnlineFactored(
  axes: readonly TuneAxis[],
  evaluate: FactoredEvaluator,
  opts?: FactoredSearchOptions,
): Promise<FactoredSearchResult> {
  if (axes.length < 1 || axes.length > 6) {
    throw new RangeError(`searchOnlineFactored: expected 1..6 axes, got ${axes.length}`);
  }
  let totalConfigs = 1;
  let maxAxisLen = 0;
  let sumAxisLens = 0;
  for (const axis of axes) {
    if (axis.values.length < 1) {
      throw new RangeError(`searchOnlineFactored: axis "${axis.name}" has no values`);
    }
    totalConfigs *= axis.values.length;
    if (axis.values.length > maxAxisLen) maxAxisLen = axis.values.length;
    sumAxisLens += axis.values.length;
  }

  const plan = buildFeaturePlan(axes);
  const baselineIndex = opts?.baselineIndex ?? 0;
  if (!Number.isInteger(baselineIndex) || baselineIndex < 0 || baselineIndex >= totalConfigs) {
    throw new RangeError(`searchOnlineFactored: invalid baselineIndex ${baselineIndex}`);
  }
  if (
    typeof opts?.maxPrepareBatchSize === "number" &&
    (!Number.isInteger(opts.maxPrepareBatchSize) || opts.maxPrepareBatchSize < 1)
  ) {
    throw new RangeError(`searchOnlineFactored: invalid maxPrepareBatchSize ${opts.maxPrepareBatchSize}`);
  }

  const now = opts?.now ?? defaultNow;
  const startMs = now();
  const budgetMs = opts?.budgetMs ?? 350;
  const minSampleMs = Math.max(0.1, opts?.minSampleMs ?? 2);
  const minImprovementRatio = Math.max(0, Math.min(0.5, opts?.minImprovementRatio ?? 0));
  const playoffCount = Math.max(1, opts?.playoffCount ?? 4);
  const shouldAbort = opts?.shouldAbort ?? (() => false);
  const yieldIntervalMs = opts?.yieldIntervalMs ?? 0;
  const rng = createRng(opts?.seed ?? DEFAULT_SEED);
  const configOf = (idx: number): number[] =>
    decodeCoords(idx, plan).map((c, a) => axes[a]?.values[c] ?? 0);

  if (shouldAbort()) {
    return {
      bestIndex: baselineIndex, bestConfig: configOf(baselineIndex), bestMs: 0, baselineMs: 0,
      speedup: 1, evaluations: 0, elapsedMs: Math.max(0, now() - startMs), aborted: true, completed: false,
    };
  }

  const measured = new Map<number, number>();
  const evalWallByIdx = new Map<number, number>();
  const attempted = new Set<number>();
  const hasBatchEval = opts?.evaluateBatch !== undefined;
  let evaluations = 0;
  let totalEvalWallMs = 0;
  let evalBatches = 0;
  let totalBatchWallMs = 0;
  let multiBatchCount = 0;
  let multiBatchWallMs = 0;
  let multiBatchOverheadMs = 0;
  let totalPrepWallMs = 0;
  let totalPrepItems = 0;
  let aborted = false;
  let lastYieldMs = startMs;

  const initialPrepPerItemMs =
    opts?.initialPrepPerItemMs !== undefined &&
    Number.isFinite(opts.initialPrepPerItemMs) &&
    opts.initialPrepPerItemMs > 0
      ? opts.initialPrepPerItemMs
      : 0;
  const avgEvalWallMs = (): number => (evaluations > 0 ? totalEvalWallMs / evaluations : minSampleMs * 1.5);
  const avgBatchWallMs = (): number => {
    if (multiBatchCount > 0) return multiBatchWallMs / multiBatchCount;
    if (evalBatches > 0) {
      const baseWall = totalBatchWallMs / evalBatches;
      const baseGpu = Math.max(measured.get(baselineIndex) ?? 0, minSampleMs);
      // Baseline calibration may take 2 round-trips when IPC latency dominates GPU time.
      return baseWall > baseGpu * 4 ? baseWall * 0.55 : baseWall;
    }
    return minSampleMs * 1.5;
  };
  const estBatchOverheadMs = (): number => {
    if (multiBatchCount > 0) return multiBatchOverheadMs / multiBatchCount;
    const baseGpu = Math.max(measured.get(baselineIndex) ?? 0, minSampleMs);
    return Math.max(0, avgBatchWallMs() - baseGpu);
  };
  const estPrepPerItemMs = (): number =>
    totalPrepItems > 0 ? totalPrepWallMs / totalPrepItems : initialPrepPerItemMs;
  const minPlayoffReserveMs = (): number => {
    if (totalConfigs <= 1) return 0;
    if (hasBatchEval) {
      const baseGpu = Math.max(measured.get(baselineIndex) ?? 0, minSampleMs * 1.5);
      return Math.max(avgBatchWallMs() * 1.15, 4 * baseGpu);
    }
    return 4 * Math.max(avgEvalWallMs(), minSampleMs * 1.5);
  };

  const maybeYield = async (): Promise<void> => {
    if (yieldIntervalMs > 0 && now() - lastYieldMs >= yieldIntervalMs) {
      await yieldToMainThread();
      lastYieldMs = now();
    }
  };

  const canAffordExplore = (ratio: number): boolean => {
    if (evaluations === 0) return true;
    const elapsed = now() - startMs;
    if (elapsed >= budgetMs * ratio) return false;
    const estNext = hasBatchEval ? avgBatchWallMs() : avgEvalWallMs();
    if (measured.size >= 2 && budgetMs - elapsed - estNext < minPlayoffReserveMs()) return false;
    return true;
  };

  const evalBatch = async (indices: readonly number[], sampleMs: number, ratio: number): Promise<void> => {
    const pending = indices.filter((i) => !attempted.has(i));
    if (pending.length === 0 || aborted) return;
    const hasChunking = opts?.maxPrepareBatchSize !== undefined;
    const resolveChunkSize = (): number => {
      if (opts?.maxPrepareBatchSize === undefined) return pending.length;
      const raw =
        typeof opts.maxPrepareBatchSize === "function"
          ? opts.maxPrepareBatchSize()
          : opts.maxPrepareBatchSize;
      if (!Number.isInteger(raw) || raw < 1) {
        throw new RangeError(`searchOnlineFactored: invalid maxPrepareBatchSize ${raw}`);
      }
      return raw;
    };

    let offset = 0;
    while (offset < pending.length) {
      if (shouldAbort()) { aborted = true; return; }
      if (!canAffordExplore(ratio)) return;
      let chunkSize = Math.min(pending.length - offset, resolveChunkSize());
      if (hasChunking && opts?.prepareBatch && estPrepPerItemMs() > 0 && evaluations > 0) {
        const avail = budgetMs - (now() - startMs) - minPlayoffReserveMs();
        if (hasBatchEval) {
          const fit = Math.floor((avail - estBatchOverheadMs()) / Math.max(0.1, estPrepPerItemMs()));
          if (fit <= 0) return;
          chunkSize = Math.min(chunkSize, fit);
        } else {
          const perItem = estPrepPerItemMs() + avgEvalWallMs();
          const fit = Math.floor(avail / Math.max(0.1, perItem));
          if (fit <= 0) return;
          chunkSize = Math.min(chunkSize, fit);
        }
      }
      const chunk = pending.slice(offset, offset + chunkSize);
      offset += chunk.length;
      let prepWall = 0;
      if (opts?.prepareBatch) {
        const prepStart = now();
        const builtCount = await opts.prepareBatch(chunk, chunk.map(configOf));
        prepWall = Math.max(0, now() - prepStart);
        const compiledNow =
          typeof builtCount === "number" && Number.isFinite(builtCount) && builtCount >= 0
            ? Math.floor(builtCount)
            : chunk.length;
        if (compiledNow > 0) {
          totalPrepWallMs += prepWall;
          totalPrepItems += compiledNow;
        }
      }
      const batchEvaluator = opts?.evaluateBatch;
      if (batchEvaluator) {
        if (shouldAbort()) { aborted = true; return; }
        if (measured.size >= 2 && now() - startMs >= budgetMs) return;
        for (const idx of chunk) attempted.add(idx);
        const t0 = now();
        const msList = await batchEvaluator(chunk.map(configOf), chunk, sampleMs);
        if (msList.length !== chunk.length) {
          throw new RangeError(
            `searchOnlineFactored: evaluateBatch returned ${msList.length} results for ${chunk.length} configs`,
          );
        }
        const wall = Math.max(0, now() - t0);
        evaluations += chunk.length;
        totalEvalWallMs += wall;
        evalBatches += 1;
        totalBatchWallMs += wall;
        const perItemWall = chunk.length > 0 ? wall / chunk.length : 0;
        let batchGpuSum = 0;
        for (let i = 0; i < chunk.length; i++) {
          const idx = chunk[i];
          const ms = msList[i];
          if (idx === undefined) continue;
          if (perItemWall > 0) evalWallByIdx.set(idx, perItemWall);
          if (ms !== undefined && Number.isFinite(ms) && ms > 0) {
            measured.set(idx, ms);
            batchGpuSum += Math.max(ms, sampleMs);
          }
        }
        if (chunk.length >= 2) {
          multiBatchCount += 1;
          multiBatchWallMs += wall;
          multiBatchOverheadMs += Math.max(0, wall - batchGpuSum);
        }
        await maybeYield();
        continue;
      }
      const finishPreparedChunk = hasChunking && prepWall > 0;
      for (const idx of chunk) {
        if (shouldAbort()) { aborted = true; return; }
        if (finishPreparedChunk) {
          const elapsed = now() - startMs;
          if (elapsed >= budgetMs) return;
          if (measured.size >= 2 && budgetMs - elapsed - avgEvalWallMs() < minPlayoffReserveMs()) return;
        } else if (!canAffordExplore(ratio)) {
          return;
        }
        attempted.add(idx);
        const t0 = now();
        const ms = await evaluate(configOf(idx), idx, sampleMs);
        const wall = Math.max(0, now() - t0);
        evaluations += 1;
        totalEvalWallMs += wall;
        if (wall > 0) evalWallByIdx.set(idx, wall);
        if (Number.isFinite(ms) && ms > 0) measured.set(idx, ms);
        await maybeYield();
      }
    }
  };

  await evalBatch([baselineIndex], minSampleMs, 1.0);
  let baselineMs = measured.get(baselineIndex) ?? 0;

  if (!aborted && totalConfigs === 1) {
    return {
      bestIndex: baselineIndex, bestConfig: configOf(baselineIndex), bestMs: baselineMs, baselineMs,
      speedup: 1, evaluations, elapsedMs: Math.max(0, now() - startMs), aborted: false, completed: baselineMs > 0,
    };
  }

  const warmStarts: number[] = [];
  const warmSeen = new Set<number>([baselineIndex]);
  if (opts?.warmStartIndices) {
    for (const idx of opts.warmStartIndices) {
      if (Number.isInteger(idx) && idx >= 0 && idx < totalConfigs && !warmSeen.has(idx)) {
        warmSeen.add(idx);
        warmStarts.push(idx);
      }
    }
  }

  const defaultSeeds = Math.min(totalConfigs - 1, Math.max(maxAxisLen * 2, sumAxisLens + 2, 12));
  const seedCount = Math.min(totalConfigs - 1, Math.max(0, opts?.seedCount ?? defaultSeeds));
  if (!aborted && seedCount > 0) {
    const seedWarm = warmStarts.slice(0, seedCount);
    const seedExclude = new Set<number>([baselineIndex, ...seedWarm]);
    const lhsNeeded = Math.max(0, seedCount - seedWarm.length);
    const lhsSeeds =
      lhsNeeded > 0
        ? sampleBalancedLhs(plan.dims, plan.strides, lhsNeeded, totalConfigs, seedExclude, rng)
        : [];
    const seeds = seedWarm.length > 0 ? [...seedWarm, ...lhsSeeds] : lhsSeeds;
    if (seeds.length > 0) {
      await evalBatch(seeds, minSampleMs, 0.38);
    }
  }

  let lastWeights: Float64Array | null = null;
  const fitAndRank = (lambda: number, limit: number): number[] => {
    if (measured.size < 2) return [];
    const X: number[][] = [];
    const logs: number[] = [];
    let meanLog = 0;
    for (const [idx, ms] of measured) {
      X.push(encodeFeatures(decodeCoords(idx, plan), plan));
      const lv = Math.log(Math.max(ms, 1e-6));
      logs.push(lv);
      meanLog += lv;
    }
    meanLog /= logs.length;
    const weights = fitRidge(X, logs.map((v) => v - meanLog), lambda);
    lastWeights = weights;
    if (limit <= 0) return [];
    const scored: { idx: number; score: number }[] = [];
    for (let idx = 0; idx < totalConfigs; idx++) {
      if (!attempted.has(idx)) scored.push({ idx, score: predictIndex(idx, weights, plan) });
    }
    scored.sort((a, b) => a.score - b.score);
    return scored.slice(0, limit).map((s) => s.idx);
  };

  if (!aborted && attempted.size < totalConfigs) {
    await evalBatch(fitAndRank(0.5, Math.max(6, Math.ceil(Math.max(seedCount, 8) * 0.45))), minSampleMs, 0.5);
  }
  if (!aborted && attempted.size < totalConfigs) {
    await evalBatch(fitAndRank(0.35, Math.max(4, Math.ceil(Math.max(seedCount, 8) * 0.25))), minSampleMs, 0.56);
  }

  if (!aborted && attempted.size < totalConfigs && now() - startMs < budgetMs * 0.62) {
    const untriedWarm = warmStarts.filter((idx) => !attempted.has(idx));
    if (measured.size < 2 && untriedWarm.length > 0) {
      await evalBatch(untriedWarm, minSampleMs, 0.62);
    }
    if (!aborted && attempted.size < totalConfigs && now() - startMs < budgetMs * 0.62) {
      fitAndRank(0.25, 0);
      let center = baselineIndex;
      let centerVal = measured.get(baselineIndex) ?? Infinity;
      for (const [idx, ms] of measured) {
        if (ms < centerVal) {
          centerVal = ms;
          center = idx;
        }
      }
      const coords = decodeCoords(center, plan);
      const neighbors: number[] = [];
      for (let a = 0; a < plan.numAxes; a++) {
        const k = plan.dims[a] ?? 1;
        const cur = coords[a] ?? 0;
        const stride = plan.strides[a] ?? 1;
        for (let v = 0; v < k; v++) {
          const nIdx = center + (v - cur) * stride;
          if (v !== cur && !attempted.has(nIdx)) neighbors.push(nIdx);
        }
      }
      if (lastWeights) {
        const w = lastWeights;
        neighbors.sort((a, b) => predictIndex(a, w, plan) - predictIndex(b, w, plan));
      }
      await evalBatch(neighbors, minSampleMs, 0.62);
    }
  }

  const playoffTrials = new Map<number, number[]>();
  const playoffConfirmed = new Map<number, number>();
  let completed = false;

  if (!aborted && measured.size > 1) {
    const remainingPlayoffMs = Math.max(0, budgetMs - (now() - startMs));
    const maxOthers = Math.min(playoffCount, measured.size - 1);
    const targetPlayoffSampleMs = minSampleMs * 2.5;
    const sortedOthers = Array.from(measured.entries())
      .filter(([idx]) => idx !== baselineIndex)
      .sort((a, b) => a[1] - b[1])
      .slice(0, maxOthers)
      .map(([idx]) => idx);

    let chosenOthers = sortedOthers.length;
    let finalists = [baselineIndex, ...sortedOthers.slice(0, chosenOthers)];
    let completedRounds = 0;
    const batchEvaluator = opts?.evaluateBatch;

    if (batchEvaluator) {
      const overheadMs = estBatchOverheadMs();
      const estPassGpuMs = (id: number, sampleMs: number): number => {
        const perCall = measured.get(id) ?? 0;
        return perCall > 0 ? Math.max(perCall, sampleMs) : sampleMs;
      };
      const estOneRoundGpuMs = (countOthers: number, sampleMs: number): number => {
        let sum = estPassGpuMs(baselineIndex, sampleMs);
        for (let i = 0; i < countOthers; i++) {
          const id = sortedOthers[i];
          if (id !== undefined) sum += estPassGpuMs(id, sampleMs);
        }
        return sum;
      };

      let playoffSampleMs = targetPlayoffSampleMs;
      if (overheadMs + estOneRoundGpuMs(chosenOthers, playoffSampleMs) * 2 > remainingPlayoffMs * 0.92) {
        const gpuBudget = Math.max(0, remainingPlayoffMs * 0.92 - overheadMs);
        const perTrialCap = gpuBudget / Math.max(1, finalists.length * 2);
        playoffSampleMs = Math.max(minSampleMs, Math.min(targetPlayoffSampleMs, perTrialCap));
      }
      while (
        chosenOthers > 1 &&
        overheadMs + estOneRoundGpuMs(chosenOthers, playoffSampleMs) * 2 > remainingPlayoffMs * 0.92
      ) {
        chosenOthers -= 1;
      }
      finalists = [baselineIndex, ...sortedOthers.slice(0, chosenOthers)];
      const rounds =
        finalists.length * 3 <= 16 &&
        overheadMs + estOneRoundGpuMs(chosenOthers, playoffSampleMs) * 3 <= remainingPlayoffMs * 0.85
          ? 3
          : 2;

      if (shouldAbort()) {
        aborted = true;
      } else if (now() - startMs < budgetMs) {
        const interleavedIndices: number[] = [];
        const interleavedConfigs: number[][] = [];
        for (let r = 0; r < rounds; r++) {
          for (const idx of finalists) {
            interleavedIndices.push(idx);
            interleavedConfigs.push(configOf(idx));
          }
        }
        const results = await batchEvaluator(interleavedConfigs, interleavedIndices, playoffSampleMs);
        if (results.length !== interleavedIndices.length) {
          throw new RangeError(
            `searchOnlineFactored: evaluateBatch returned ${results.length} results for ${interleavedIndices.length} configs`,
          );
        }
        evaluations += interleavedIndices.length;
        if (shouldAbort()) {
          aborted = true;
        } else {
          for (let i = 0; i < interleavedIndices.length; i++) {
            const idx = interleavedIndices[i];
            const ms = results[i];
            if (idx !== undefined && ms !== undefined && Number.isFinite(ms) && ms > 0) {
              const list = playoffTrials.get(idx) ?? [];
              list.push(ms);
              playoffTrials.set(idx, list);
            }
          }
          completedRounds = rounds;
        }
        await maybeYield();
      }
    } else {
      const estEvalCost = (id: number, sampleMs: number): number => {
        const perCall = measured.get(id) ?? 0;
        const obs = evalWallByIdx.get(id) ?? avgEvalWallMs();
        const scaled =
          perCall > 0
            ? perCall >= sampleMs * 0.85
              ? perCall * 2
              : perCall * 2 + sampleMs * 1.25
            : sampleMs * 1.7;
        return Math.max(obs, scaled);
      };
      const estOneRoundCost = (countOthers: number, sampleMs: number): number => {
        let sum = estEvalCost(baselineIndex, sampleMs);
        for (let i = 0; i < countOthers; i++) {
          const id = sortedOthers[i];
          if (id !== undefined) sum += estEvalCost(id, sampleMs);
        }
        return sum;
      };

      while (chosenOthers > 1 && estOneRoundCost(chosenOthers, targetPlayoffSampleMs) * 2 > remainingPlayoffMs * 0.92) {
        chosenOthers -= 1;
      }
      finalists = [baselineIndex, ...sortedOthers.slice(0, chosenOthers)];
      let playoffSampleMs = targetPlayoffSampleMs;
      if (estOneRoundCost(chosenOthers, playoffSampleMs) * 2 > remainingPlayoffMs * 0.92) {
        const perTrialCap = (remainingPlayoffMs * 0.55) / (finalists.length * 2);
        playoffSampleMs = Math.max(minSampleMs * 0.75, Math.min(targetPlayoffSampleMs, perTrialCap));
        if (estOneRoundCost(chosenOthers, playoffSampleMs) * 2 > remainingPlayoffMs * 0.92) {
          playoffSampleMs = minSampleMs;
        }
      }
      const bonusRoundCost = estOneRoundCost(chosenOthers, playoffSampleMs);

      for (let round = 0; round < 3 && !aborted; round++) {
        if (round >= 2 && now() - startMs + bonusRoundCost > budgetMs) break;
        let roundFinished = true;
        for (const idx of finalists) {
          if (shouldAbort()) { aborted = true; roundFinished = false; break; }
          if ((round > 0 || idx !== baselineIndex) && now() - startMs >= budgetMs) {
            roundFinished = false;
            break;
          }
          const ms = await evaluate(configOf(idx), idx, playoffSampleMs);
          evaluations += 1;
          if (Number.isFinite(ms) && ms > 0) {
            const list = playoffTrials.get(idx) ?? [];
            list.push(ms);
            playoffTrials.set(idx, list);
          }
          await maybeYield();
        }
        if (roundFinished) completedRounds += 1;
        if (now() - startMs >= budgetMs) break;
      }
    }

    for (const [idx, trials] of playoffTrials) {
      if (trials.length >= 2) playoffConfirmed.set(idx, robustMedian(trials));
    }
    const basePlayoff = playoffConfirmed.get(baselineIndex);
    if (basePlayoff !== undefined && completedRounds >= 2) {
      baselineMs = basePlayoff;
      completed = !aborted && playoffConfirmed.size >= Math.min(2, finalists.length);
    }
  }

  let bestIndex = baselineIndex;
  let bestMs = baselineMs;
  if (!aborted && playoffConfirmed.has(baselineIndex)) {
    const winThreshold = baselineMs * (1 - minImprovementRatio);
    for (const [idx, ms] of playoffConfirmed) {
      if (idx !== baselineIndex && ms < winThreshold && ms < bestMs) {
        bestMs = ms;
        bestIndex = idx;
      }
    }
  }

  return {
    bestIndex,
    bestConfig: configOf(bestIndex),
    bestMs,
    baselineMs,
    speedup: bestMs > 0 && baselineMs > 0 ? baselineMs / bestMs : 1,
    evaluations,
    elapsedMs: Math.max(0, now() - startMs),
    aborted,
    completed,
  };
}
