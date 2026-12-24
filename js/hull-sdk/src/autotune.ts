// Client-runtime Wasm CPU autotuner and unified Hull autotune contracts.

import {
  buildTuneCacheKey,
  detectEnvSignature,
  getDefaultTuneCache,
  hashTuneContent,
  type TuneCacheHandle,
} from "./autotune_cache";
import { defaultNow, detectTimerResolutionUs, measureAdaptiveMs } from "./autotune_math";
import { getBuiltinCpuPriors } from "./autotune_priors";
import { searchOnlineFactored, type TuneAxis } from "./autotune_ridge";

export interface HullCpuTuneSpace {
  readonly fnName: string;
  readonly tiles: readonly number[];
  readonly unrolls: readonly number[];
  readonly defaultTile: number;
  readonly defaultUnroll: number;
  readonly tileSetter: string;
  readonly unrollSetter: string;
  readonly bitExact: true;
}

export interface CpuTuneConfig {
  readonly tile: number;
  readonly unroll: number;
}

export interface HullWasmLayoutHintLike {
  readonly totalBytes?: number;
  readonly buildHash?: string;
  readonly layoutHash?: string | number;
}

export interface HullTunableWasmProgramLike {
  readonly memory: { readonly buffer: ArrayBuffer };
  readonly buildHash?: string;
  readonly layout?: HullWasmLayoutHintLike;
  readonly setTuneConfig?: (fnName: string, tile: number, unroll: number) => void;
  readonly exports?: Readonly<Record<string, unknown>>;
}

export interface TuneWasmProgramOptions {
  readonly budgetMs?: number;
  readonly minSampleMs?: number;
  readonly seedCount?: number;
  readonly playoffCount?: number;
  readonly seed?: number;
  readonly shouldAbort?: () => boolean;
  readonly snapshotBytes?: number;
  readonly layout?: HullWasmLayoutHintLike;
  readonly buildHash?: string;
  readonly layoutHash?: string | number;
  readonly cache?: TuneCacheHandle;
  readonly hullVersion?: string;
  readonly envSignature?: string;
  readonly warmStart?: Readonly<Record<string, readonly CpuTuneConfig[]>>;
  readonly useBuiltinPriors?: boolean;
  readonly yieldIntervalMs?: number;
  readonly now?: () => number;
}

export interface TuneWasmKernelResult {
  readonly fnName: string;
  readonly tile: number;
  readonly unroll: number;
  readonly cached: boolean;
  readonly aborted: boolean;
  readonly completed: boolean;
  readonly baselineMs: number;
  readonly bestMs: number;
  readonly speedup: number;
  readonly evaluations: number;
  readonly elapsedMs: number;
}

export interface TuneWasmResult {
  readonly kernels: Readonly<Record<string, TuneWasmKernelResult>>;
  readonly totalElapsedMs: number;
  readonly aborted: boolean;
}

function isDocumentHidden(): boolean {
  return typeof document !== "undefined" && document.hidden === true;
}

function invokeSetter(program: HullTunableWasmProgramLike, setterName: string, value: number): boolean {
  const fn = program.exports?.[setterName];
  if (typeof fn === "function") {
    Reflect.apply(fn, program.exports, [value]);
    return true;
  }
  return false;
}

function applyCpuConfig(
  program: HullTunableWasmProgramLike,
  space: HullCpuTuneSpace,
  tile: number,
  unroll: number,
): void {
  if (typeof program.setTuneConfig === "function") {
    program.setTuneConfig(space.fnName, tile, unroll);
    return;
  }
  const okTile = invokeSetter(program, space.tileSetter, tile);
  const okUnroll = invokeSetter(program, space.unrollSetter, unroll);
  if (!okTile || !okUnroll) {
    throw new Error(
      `tuneWasmProgram: missing setters "${space.tileSetter}" / "${space.unrollSetter}" on program for "${space.fnName}"`,
    );
  }
}

function isValidCachedCpuConfig(raw: unknown, space: HullCpuTuneSpace): raw is CpuTuneConfig {
  if (typeof raw !== "object" || raw === null) return false;
  if (!("tile" in raw) || !("unroll" in raw)) return false;
  const { tile, unroll } = raw;
  return (
    typeof tile === "number" &&
    typeof unroll === "number" &&
    space.tiles.includes(tile) &&
    space.unrolls.includes(unroll)
  );
}

function isCpuTuneSpaceArray(
  input: readonly HullCpuTuneSpace[] | Readonly<Record<string, HullCpuTuneSpace>>,
): input is readonly HullCpuTuneSpace[] {
  return Array.isArray(input);
}

function validateCpuSpace(space: HullCpuTuneSpace): void {
  if (space.tiles.length === 0 || space.unrolls.length === 0) {
    throw new RangeError(`tuneWasmProgram: empty search space for "${space.fnName}"`);
  }
  if (!space.tiles.includes(space.defaultTile)) {
    throw new RangeError(`tuneWasmProgram: defaultTile (${space.defaultTile}) not in tiles for "${space.fnName}"`);
  }
  if (!space.unrolls.includes(space.defaultUnroll)) {
    throw new RangeError(`tuneWasmProgram: defaultUnroll (${space.defaultUnroll}) not in unrolls for "${space.fnName}"`);
  }
}

/**
 * Autotunes one or more Wasm CPU kernels in-place while synchronously snapshotting and restoring
 * linear memory `[0, totalBytes)` inside every probe call (zero state corruption even if the host
 * steps the app across async yields or cache I/O).
 *
 * Pass `opts.layout: HULL_LAYOUT` (or `opts.buildHash` + `opts.snapshotBytes`) so persistent
 * caching is keyed to the compiled module's `buildHash` and snapshots copy only `[0, totalBytes)`.
 */
export async function tuneWasmProgram(
  program: HullTunableWasmProgramLike,
  tuneSpaces: readonly HullCpuTuneSpace[] | Readonly<Record<string, HullCpuTuneSpace>>,
  probeInvoke: (fnName: string) => void,
  opts?: TuneWasmProgramOptions,
): Promise<TuneWasmResult> {
  const now = opts?.now ?? defaultNow;
  const startMs = now();
  const spaces = isCpuTuneSpaceArray(tuneSpaces) ? tuneSpaces : Object.values(tuneSpaces);
  for (const space of spaces) validateCpuSpace(space);

  const memBytes = program.memory.buffer.byteLength;
  const snapshotBytes =
    opts?.snapshotBytes ?? opts?.layout?.totalBytes ?? program.layout?.totalBytes ?? memBytes;
  if (!Number.isInteger(snapshotBytes) || snapshotBytes < 0 || snapshotBytes > memBytes) {
    throw new RangeError(
      `tuneWasmProgram: invalid snapshotBytes ${snapshotBytes} for memory byteLength ${memBytes}`,
    );
  }

  const identityHash =
    opts?.buildHash ??
    opts?.layout?.buildHash ??
    program.buildHash ??
    program.layout?.buildHash ??
    opts?.layoutHash ??
    opts?.layout?.layoutHash ??
    program.layout?.layoutHash;

  const cache = identityHash !== undefined ? (opts?.cache ?? getDefaultTuneCache()) : null;
  const hullVersion = opts?.hullVersion ?? "v1";
  const envSignature = opts?.envSignature ?? detectEnvSignature();
  const totalBudgetMs = opts?.budgetMs ?? 350;
  const shouldAbort = (): boolean => (opts?.shouldAbort?.() ?? false) || isDocumentHidden();

  const results: Record<string, TuneWasmKernelResult> = {};
  const uncachedSpaces: { readonly space: HullCpuTuneSpace; readonly cacheKey: string | null }[] = [];

  for (const space of spaces) {
    const spaceHash = hashTuneContent(`${space.fnName}|${space.tiles.join(",")}|${space.unrolls.join(",")}`);
    const cacheKey =
      identityHash !== undefined
        ? buildTuneCacheKey({
            hullVersion,
            layoutHash: `${String(identityHash)}:${spaceHash}`,
            kernelName: `wasm:${space.fnName}`,
            envSignature,
          })
        : null;
    if (cache && cacheKey) {
      const cachedRaw = await cache.get<unknown>(cacheKey);
      if (isValidCachedCpuConfig(cachedRaw, space)) {
        applyCpuConfig(program, space, cachedRaw.tile, cachedRaw.unroll);
        results[space.fnName] = {
          fnName: space.fnName, tile: cachedRaw.tile, unroll: cachedRaw.unroll,
          cached: true, aborted: false, completed: true, baselineMs: 0, bestMs: 0, speedup: 1, evaluations: 0, elapsedMs: 0,
        };
        continue;
      }
    }
    uncachedSpaces.push({ space, cacheKey });
  }

  if (uncachedSpaces.length === 0) {
    return { kernels: results, totalElapsedMs: Math.max(0, now() - startMs), aborted: false };
  }

  const snapshot = new Uint8Array(snapshotBytes);
  const timerFloorMs = detectTimerResolutionUs(4, now) * 0.001;
  const requestedMinSampleMs = opts?.minSampleMs ?? 2;
  const yieldIntervalMs = opts?.yieldIntervalMs ?? (opts?.now ? 0 : 12);
  const pendingWrites: { readonly key: string; readonly value: CpuTuneConfig }[] = [];
  let anyAborted = false;

  for (let i = 0; i < uncachedSpaces.length; i++) {
    const entry = uncachedSpaces[i];
    if (!entry) continue;
    const { space, cacheKey } = entry;
    const kStart = now();

    if (shouldAbort()) {
      anyAborted = true;
      applyCpuConfig(program, space, space.defaultTile, space.defaultUnroll);
      results[space.fnName] = {
        fnName: space.fnName, tile: space.defaultTile, unroll: space.defaultUnroll,
        cached: false, aborted: true, completed: false, baselineMs: 0, bestMs: 0, speedup: 1, evaluations: 0, elapsedMs: Math.max(0, now() - kStart),
      };
      continue;
    }

    const remainingSpaces = uncachedSpaces.length - i;
    const kernelBudgetMs = Math.max(0, totalBudgetMs - (now() - startMs)) / remainingSpaces;
    const budgetCapMs = Math.max(0.4, kernelBudgetMs * 0.045);
    const minSampleMs = Math.min(Math.max(requestedMinSampleMs, timerFloorMs * 10), budgetCapMs);
    const minImprovementRatio = Math.min(0.5, (2 * timerFloorMs) / Math.max(0.1, minSampleMs * 2));
    const baselineIndex =
      space.tiles.indexOf(space.defaultTile) * space.unrolls.length +
      space.unrolls.indexOf(space.defaultUnroll);
    const axes: readonly TuneAxis[] = [
      { name: "tile", values: space.tiles },
      { name: "unroll", values: space.unrolls },
    ];
    const customWarm = opts?.warmStart?.[space.fnName] ?? [];
    const builtinWarm = opts?.useBuiltinPriors !== false ? getBuiltinCpuPriors(space) : [];
    const warmStartIndices: number[] = [];
    const seenWarm = new Set<number>([baselineIndex]);
    for (const cfg of [...customWarm, ...builtinWarm]) {
      const ti = space.tiles.indexOf(cfg.tile);
      const ui = space.unrolls.indexOf(cfg.unroll);
      if (ti < 0 || ui < 0) continue;
      const idx = ti * space.unrolls.length + ui;
      if (!seenWarm.has(idx)) {
        seenWarm.add(idx);
        warmStartIndices.push(idx);
      }
    }

    const search = await searchOnlineFactored(
      axes,
      (cfg, _idx, sampleMs) => {
        const tile = cfg[0] ?? space.defaultTile;
        const unroll = cfg[1] ?? space.defaultUnroll;
        if (snapshotBytes > 0) {
          snapshot.set(new Uint8Array(program.memory.buffer, 0, snapshotBytes));
        }
        try {
          applyCpuConfig(program, space, tile, unroll);
          return measureAdaptiveMs(() => probeInvoke(space.fnName), sampleMs, 1, now);
        } finally {
          if (snapshotBytes > 0) {
            new Uint8Array(program.memory.buffer, 0, snapshotBytes).set(snapshot);
          }
          applyCpuConfig(program, space, space.defaultTile, space.defaultUnroll);
        }
      },
      {
        budgetMs: kernelBudgetMs,
        minSampleMs,
        minImprovementRatio,
        yieldIntervalMs,
        ...(opts?.seedCount !== undefined ? { seedCount: opts.seedCount } : {}),
        ...(opts?.playoffCount !== undefined ? { playoffCount: opts.playoffCount } : {}),
        ...(opts?.seed !== undefined ? { seed: opts.seed } : {}),
        ...(warmStartIndices.length > 0 ? { warmStartIndices } : {}),
        baselineIndex,
        shouldAbort,
        now,
      },
    );

    const improved =
      search.completed && !search.aborted && search.bestMs > 0 && search.bestMs < search.baselineMs;
    const chosenTile = improved ? (search.bestConfig[0] ?? space.defaultTile) : space.defaultTile;
    const chosenUnroll = improved ? (search.bestConfig[1] ?? space.defaultUnroll) : space.defaultUnroll;

    applyCpuConfig(program, space, chosenTile, chosenUnroll);
    if (search.aborted) {
      anyAborted = true;
    } else if (search.completed && cacheKey) {
      pendingWrites.push({ key: cacheKey, value: { tile: chosenTile, unroll: chosenUnroll } });
    }

    results[space.fnName] = {
      fnName: space.fnName,
      tile: chosenTile,
      unroll: chosenUnroll,
      cached: false,
      aborted: search.aborted,
      completed: search.completed,
      baselineMs: search.baselineMs,
      bestMs: improved ? search.bestMs : search.baselineMs,
      speedup: improved ? search.speedup : 1,
      evaluations: search.evaluations,
      elapsedMs: Math.max(0, now() - kStart),
    };
  }

  if (cache && pendingWrites.length > 0) {
    for (const item of pendingWrites) {
      await cache.set<CpuTuneConfig>(item.key, item.value);
    }
  }

  return { kernels: results, totalElapsedMs: Math.max(0, now() - startMs), aborted: anyAborted };
}
