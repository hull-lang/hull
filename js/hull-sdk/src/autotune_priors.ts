// Cross-vendor portable warm-start seed selection and built-in GPU/CPU autotune priors.

import type { CpuTuneConfig, HullCpuTuneSpace } from "./autotune";
import type { GpuAdapterInfoLike } from "./autotune_cache";
import type { GpuTuneConfig, HullGpuTuneSpace } from "./autotune_gpu_types";

export interface PortableSeedTiming<TConfig> {
  readonly config: TConfig;
  readonly ms: number;
}

export interface PortableDeviceObservation<TConfig> {
  readonly device: string;
  readonly timings: readonly PortableSeedTiming<TConfig>[];
}

export interface SelectPortableSeedsOptions<TConfig> {
  readonly keyOf?: (config: TConfig) => string;
}

export interface PortableSeedSelection<TConfig> {
  readonly minAvg: TConfig | null;
  readonly minMax: TConfig | null;
  readonly deviceBest: readonly TConfig[];
  readonly orderedSeeds: readonly TConfig[];
  readonly minAvgMeanRetained: number;
  readonly minMaxWorstRetained: number;
}

function canonicalizeValue(value: unknown): string {
  if (value === null || typeof value !== "object") {
    return JSON.stringify(value) ?? "undefined";
  }
  if (Array.isArray(value)) {
    return `[${value.map((item) => canonicalizeValue(item)).join(",")}]`;
  }
  const entries = Object.entries(value).sort(([a], [b]) => (a < b ? -1 : a > b ? 1 : 0));
  return `{${entries.map(([k, v]) => `${JSON.stringify(k)}:${canonicalizeValue(v)}`).join(",")}}`;
}

/**
 * Selects portable cross-device warm-start seeds using GPU Goldmines `Min-Avg` (maximize mean
 * retained performance `minMs / ms`) and `Min-Max` (maximize worst-case retained performance)
 * criteria, preferring configurations observed across the widest device coverage first.
 */
export function selectPortableSeeds<TConfig>(
  observations: readonly PortableDeviceObservation<TConfig>[],
  opts?: SelectPortableSeedsOptions<TConfig>,
): PortableSeedSelection<TConfig> {
  const keyOf = opts?.keyOf ?? canonicalizeValue;

  const perDevice = new Map<string, Map<string, { readonly config: TConfig; readonly ms: number }>>();
  const deviceOrder: string[] = [];

  for (const obs of observations) {
    let table = perDevice.get(obs.device);
    for (const timing of obs.timings) {
      if (!Number.isFinite(timing.ms) || timing.ms <= 0) continue;
      if (!table) {
        table = new Map();
        perDevice.set(obs.device, table);
        deviceOrder.push(obs.device);
      }
      const key = keyOf(timing.config);
      const prev = table.get(key);
      if (!prev || timing.ms < prev.ms) {
        table.set(key, { config: timing.config, ms: timing.ms });
      }
    }
  }

  if (deviceOrder.length === 0) {
    return {
      minAvg: null,
      minMax: null,
      deviceBest: [],
      orderedSeeds: [],
      minAvgMeanRetained: 0,
      minMaxWorstRetained: 0,
    };
  }

  deviceOrder.sort((a, b) => (a < b ? -1 : a > b ? 1 : 0));

  interface Aggregate {
    readonly key: string;
    readonly config: TConfig;
    coverage: number;
    sumRetained: number;
    worstRetained: number;
  }

  const aggregates = new Map<string, Aggregate>();
  const deviceBest: TConfig[] = [];
  const seenDeviceBest = new Set<string>();

  for (const devName of deviceOrder) {
    const table = perDevice.get(devName);
    if (!table || table.size === 0) continue;

    let minMs = Infinity;
    let bestKey: string | null = null;
    let bestEntry: { readonly config: TConfig; readonly ms: number } | null = null;
    for (const [key, entry] of table) {
      if (entry.ms < minMs || (entry.ms === minMs && (bestKey === null || key < bestKey))) {
        minMs = entry.ms;
        bestKey = key;
        bestEntry = entry;
      }
    }
    if (bestKey !== null && bestEntry !== null && !seenDeviceBest.has(bestKey)) {
      seenDeviceBest.add(bestKey);
      deviceBest.push(bestEntry.config);
    }

    for (const [key, entry] of table) {
      const retained = minMs / entry.ms;
      const agg = aggregates.get(key);
      if (!agg) {
        aggregates.set(key, {
          key,
          config: entry.config,
          coverage: 1,
          sumRetained: retained,
          worstRetained: retained,
        });
      } else {
        agg.coverage += 1;
        agg.sumRetained += retained;
        if (retained < agg.worstRetained) agg.worstRetained = retained;
      }
    }
  }

  let maxCoverage = 0;
  for (const agg of aggregates.values()) {
    if (agg.coverage > maxCoverage) maxCoverage = agg.coverage;
  }

  let bestAvg: Aggregate | null = null;
  let bestAvgMean = -1;
  let bestMax: Aggregate | null = null;
  let bestMaxWorst = -1;
  let bestMaxMean = -1;

  for (const agg of aggregates.values()) {
    if (agg.coverage !== maxCoverage) continue;
    const mean = agg.sumRetained / agg.coverage;

    if (
      bestAvg === null ||
      mean > bestAvgMean ||
      (mean === bestAvgMean &&
        (agg.worstRetained > bestAvg.worstRetained ||
          (agg.worstRetained === bestAvg.worstRetained && agg.key < bestAvg.key)))
    ) {
      bestAvg = agg;
      bestAvgMean = mean;
    }

    if (
      bestMax === null ||
      agg.worstRetained > bestMaxWorst ||
      (agg.worstRetained === bestMaxWorst &&
        (mean > bestMaxMean || (mean === bestMaxMean && agg.key < bestMax.key)))
    ) {
      bestMax = agg;
      bestMaxWorst = agg.worstRetained;
      bestMaxMean = mean;
    }
  }

  const orderedSeeds: TConfig[] = [];
  const seenSeeds = new Set<string>();
  const pushUnique = (cfg: TConfig | null): void => {
    if (cfg === null) return;
    const k = keyOf(cfg);
    if (seenSeeds.has(k)) return;
    seenSeeds.add(k);
    orderedSeeds.push(cfg);
  };

  pushUnique(bestAvg ? bestAvg.config : null);
  pushUnique(bestMax ? bestMax.config : null);
  for (const cfg of deviceBest) pushUnique(cfg);

  return {
    minAvg: bestAvg ? bestAvg.config : null,
    minMax: bestMax ? bestMax.config : null,
    deviceBest,
    orderedSeeds,
    minAvgMeanRetained: bestAvg ? bestAvgMean : 0,
    minMaxWorstRetained: bestMax ? bestMaxWorst : 0,
  };
}

type GpuVendorFamily = "apple" | "nvidia" | "amd" | "portable";

function classifyGpuVendor(adapterInfo?: GpuAdapterInfoLike | null): GpuVendorFamily {
  if (!adapterInfo) return "portable";
  const vendor = (adapterInfo.vendor ?? "").toLowerCase();
  const arch = (adapterInfo.architecture ?? "").toLowerCase();
  const combined = `${vendor} ${arch}`;
  if (combined.includes("apple") || combined.includes("metal") || /\bcommon-\d\b/.test(arch)) {
    return "apple";
  }
  if (
    combined.includes("nvidia") ||
    combined.includes("geforce") ||
    combined.includes("rtx") ||
    combined.includes("gtx") ||
    combined.includes("turing") ||
    combined.includes("ampere") ||
    combined.includes("ada") ||
    combined.includes("blackwell") ||
    combined.includes("hopper")
  ) {
    return "nvidia";
  }
  if (
    combined.includes("amd") ||
    combined.includes("radeon") ||
    combined.includes("rdna") ||
    combined.includes("gcn") ||
    combined.includes("cdna") ||
    /\bati\b/.test(combined)
  ) {
    return "amd";
  }
  return "portable";
}

// Cross-vendor architectural heuristics (SIMD/wavefront width, thread coarsening, vec4 coalescing)
// used to seed initial autotune chunks before online empirical timing takes over — not benchmark constants.
const GPU_PRIORS_APPLE: readonly GpuTuneConfig[] = [
  { workgroup: 32, items: 2, vec: 4 },
  { workgroup: 64, items: 2, vec: 4 },
  { workgroup: 64, items: 1, vec: 4 },
  { workgroup: 32, items: 4, vec: 4 },
  { workgroup: 64, items: 2, vec: 1 },
  { workgroup: 128, items: 2, vec: 4 },
  { workgroup: 32, items: 1, vec: 1 },
];

const GPU_PRIORS_NVIDIA: readonly GpuTuneConfig[] = [
  { workgroup: 64, items: 2, vec: 4 },
  { workgroup: 128, items: 2, vec: 4 },
  { workgroup: 32, items: 2, vec: 4 },
  { workgroup: 128, items: 4, vec: 4 },
  { workgroup: 64, items: 1, vec: 4 },
  { workgroup: 256, items: 2, vec: 4 },
  { workgroup: 128, items: 2, vec: 1 },
  { workgroup: 128, items: 1, vec: 1 },
  { workgroup: 64, items: 2, vec: 1 },
  { workgroup: 256, items: 1, vec: 1 },
];

const GPU_PRIORS_AMD: readonly GpuTuneConfig[] = [
  { workgroup: 64, items: 2, vec: 4 },
  { workgroup: 128, items: 2, vec: 4 },
  { workgroup: 256, items: 2, vec: 4 },
  { workgroup: 64, items: 4, vec: 4 },
  { workgroup: 128, items: 1, vec: 4 },
  { workgroup: 64, items: 2, vec: 1 },
  { workgroup: 128, items: 2, vec: 1 },
  { workgroup: 128, items: 1, vec: 1 },
  { workgroup: 256, items: 1, vec: 1 },
];

const GPU_PRIORS_PORTABLE: readonly GpuTuneConfig[] = [
  { workgroup: 64, items: 2, vec: 4 },
  { workgroup: 128, items: 2, vec: 4 },
  { workgroup: 32, items: 2, vec: 4 },
  { workgroup: 64, items: 1, vec: 4 },
  { workgroup: 64, items: 4, vec: 4 },
  { workgroup: 128, items: 1, vec: 1 },
  { workgroup: 32, items: 2, vec: 1 },
  { workgroup: 64, items: 2, vec: 1 },
  { workgroup: 32, items: 1, vec: 1 },
];

/**
 * Returns feasible, deduplicated, vendor-aware heuristic warm-start GPU compute configs matching
 * `space` (excluding the default config, which is always evaluated first as baseline).
 */
export function getBuiltinGpuPriors(
  space: HullGpuTuneSpace,
  adapterInfo?: GpuAdapterInfoLike | null,
): readonly GpuTuneConfig[] {
  const family = classifyGpuVendor(adapterInfo);
  const candidates =
    family === "apple"
      ? GPU_PRIORS_APPLE
      : family === "nvidia"
        ? GPU_PRIORS_NVIDIA
        : family === "amd"
          ? GPU_PRIORS_AMD
          : GPU_PRIORS_PORTABLE;

  const canVec4 = Boolean(space.vec4EntryPoint);
  const canMultiItem = space.defaultItems > 1 || Boolean(space.itemsEntryPoint);
  const out: GpuTuneConfig[] = [];
  const seen = new Set<string>([
    `${space.defaultWorkgroup}:${space.defaultItems}:${space.defaultVec}`,
  ]);

  for (const cfg of candidates) {
    if (!space.workgroups.includes(cfg.workgroup)) continue;
    if (!space.items.includes(cfg.items)) continue;
    if (!space.vecs.includes(cfg.vec)) continue;
    if (cfg.vec === 4 && !canVec4) continue;
    if (cfg.items > 1 && !canMultiItem) continue;
    const key = `${cfg.workgroup}:${cfg.items}:${cfg.vec}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(cfg);
  }
  return out;
}

// Cross-architecture L1d/SIMD heuristics (32–48 KB x86-64 vs 128 KB Apple Silicon L1d)
// used to seed initial autotune candidates before empirical timing — not benchmark constants.
const CPU_PRIORS_PORTABLE: readonly CpuTuneConfig[] = [
  { tile: 256, unroll: 4 },
  { tile: 256, unroll: 2 },
  { tile: 1024, unroll: 4 },
  { tile: 2048, unroll: 4 },
  { tile: 512, unroll: 4 },
  { tile: 512, unroll: 2 },
  { tile: 1024, unroll: 2 },
];

/**
 * Returns feasible, deduplicated portable L1d/SIMD heuristic warm-start CPU configs matching
 * `space` (covering 32–48 KB x86-64 and 128 KB Apple Silicon L1d caches, excluding default).
 */
export function getBuiltinCpuPriors(space: HullCpuTuneSpace): readonly CpuTuneConfig[] {
  const out: CpuTuneConfig[] = [];
  const seen = new Set<string>([`${space.defaultTile}:${space.defaultUnroll}`]);
  for (const cfg of CPU_PRIORS_PORTABLE) {
    if (!space.tiles.includes(cfg.tile)) continue;
    if (!space.unrolls.includes(cfg.unroll)) continue;
    const key = `${cfg.tile}:${cfg.unroll}`;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(cfg);
  }
  return out;
}
