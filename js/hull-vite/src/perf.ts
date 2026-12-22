import { spawn, type ChildProcess } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync } from "node:fs";
import { createServer, type Server } from "node:http";
import { tmpdir } from "node:os";
import { extname, join, resolve } from "node:path";

export interface PerfCliOptions {
  readonly target: string;
  readonly path?: string;
  readonly width: number;
  readonly height: number;
  readonly dpr: number;
  readonly budgetMs: number;
  readonly warmupSec: number;
  readonly soakSec: number;
  readonly maxDrift: number;
  readonly minDriftDeltaMs?: number;
  readonly maxGpuLeak: number;
  readonly minRtf?: number;
  readonly setupJs?: string;
  readonly json: boolean;
  readonly help: boolean;
}

export interface PerfFrameTimingStats {
  readonly frames: number;
  readonly avgMs: number;
  readonly p50Ms: number;
  readonly p95Ms: number;
  readonly p99Ms: number;
  readonly maxMs: number;
  readonly effFps: number;
  readonly earlyP50Ms: number;
  readonly lateP50Ms: number;
  readonly driftRatio: number;
}

export interface PerfGpuResourceCounters {
  readonly devicesCreated: number;
  readonly texturesCreated: number;
  readonly texturesDestroyed: number;
  readonly liveTexturesDelta: number;
  readonly buffersCreated: number;
  readonly buffersDestroyed: number;
  readonly liveBuffersDelta: number;
  readonly bindGroupsCreated: number;
  readonly msaaStoreViolations: number;
}

export interface PerfGpuResourceDelta extends PerfGpuResourceCounters {
  readonly bindGroupsPerFrame: number;
}

export interface PerfGateThresholds {
  readonly budgetMs: number;
  readonly maxDrift: number;
  readonly maxGpuLeak: number;
  readonly maxBindGroupsPerFrame?: number;
  readonly minDriftDeltaMs?: number;
  /** Optional minimum Real-Time Factor (`simElapsedMs / wallElapsedMs`, opt-in). */
  readonly minRtf?: number;
}

export interface PerfSampleInput {
  readonly deltasMs: readonly number[];
  readonly gpuDelta: PerfGpuResourceCounters;
  readonly heapBeforeBytes: number | null;
  readonly heapAfterBytes: number | null;
  readonly appPerf: unknown;
  /** Optional simulation elapsed time in ms over the soak window (overrides `appPerf.simElapsedMs`). */
  readonly simElapsedMs?: number | null;
  /** Optional wall-clock elapsed time in ms over the soak window (defaults to sum of `deltasMs`). */
  readonly wallElapsedMs?: number;
  readonly consoleErrors: readonly string[];
  readonly pageErrors: readonly string[];
  readonly webgpuErrors: readonly string[];
}

export interface PerfGateEvaluation {
  readonly ok: boolean;
  readonly failures: readonly string[];
  readonly timing: PerfFrameTimingStats;
  readonly gpu: PerfGpuResourceDelta;
  readonly heapDeltaBytes: number | null;
  /** Real-Time Factor (`simElapsedMs / wallElapsedMs`) when simulation elapsed telemetry is available. */
  readonly rtf: number | null;
}

export interface PerfRunReport {
  readonly ok: boolean;
  readonly target: string;
  readonly url: string;
  readonly viewport: {
    readonly width: number;
    readonly height: number;
    readonly dpr: number;
    readonly physicalWidth: number;
    readonly physicalHeight: number;
  };
  readonly config: {
    readonly budgetMs: number;
    readonly warmupSec: number;
    readonly soakSec: number;
    readonly maxDrift: number;
    readonly minDriftDeltaMs: number;
    readonly maxGpuLeak: number;
    readonly minRtf?: number;
  };
  readonly timing: PerfFrameTimingStats;
  readonly gpu: PerfGpuResourceDelta;
  readonly heap: {
    readonly beforeBytes: number | null;
    readonly afterBytes: number | null;
    readonly deltaBytes: number | null;
  };
  readonly rtf?: number | null;
  readonly appPerf: unknown;
  readonly consoleErrors: readonly string[];
  readonly pageErrors: readonly string[];
  readonly webgpuErrors: readonly string[];
  readonly failures: readonly string[];
}

export interface PairedMedianOptions {
  /** Confidence level in `(0, 1)` (default: `0.95`). */
  readonly confidence?: number;
  /** Minimum practical effect size in ms (default: `0`). */
  readonly minEffectMs?: number;
}

export type PairedComparisonVerdict = "faster" | "slower" | "inconclusive";

export interface PairedMedianComparisonResult {
  readonly pairs: number;
  readonly baselineMedianMs: number;
  readonly candidateMedianMs: number;
  readonly deltaMedianMs: number;
  readonly ciLowMs: number;
  readonly ciHighMs: number;
  readonly ratio: number;
  readonly significant: PairedComparisonVerdict;
}

const DEFAULT_MIN_DRIFT_MS = 0.5;
const DEFAULT_PERF_OPTIONS: PerfCliOptions = {
  target: "dist/public",
  width: 1728,
  height: 1117,
  dpr: 2,
  budgetMs: 8.33,
  warmupSec: 1.5,
  soakSec: 5,
  maxDrift: 1.15,
  maxGpuLeak: 0,
  json: false,
  help: false,
};

export function formatPerfHelp(): string {
  return `hull-vite perf — Fail-Closed Retina 120 Hz + Soak WebGPU Perf Gate

Usage:
  hull-vite perf [target] [options]

Arguments:
  target                  http(s):// URL or local dist directory (default: dist/public)

Options:
  --path <route>          Same-origin route to load before warmup (e.g. /docs)
  --width <px>            CSS viewport width in px (default: 1728 -> 3456px @2x)
  --height <px>           CSS viewport height in px (default: 1117 -> 2234px @2x)
  --dpr <n>               Device pixel ratio (default: 2)
  --budget-ms <ms>        Fail if p95 frame time exceeds budget (default: 8.33 = 120 Hz)
  --warmup-sec <s>        Warmup duration before baseline capture (default: 1.5)
  --soak-sec <s>          Measurement soak duration (default: 5)
  --max-drift <ratio>     Maximum lateP50 / earlyP50 (default: 1.15)
  --min-drift-ms <ms>     Minimum p50 increase for drift failure (default: 0.5, use 0 for strict ratios)
  --max-gpu-leak <n>      Max allowed net live GPU texture/buffer growth (default: 0)
  --min-rtf <ratio>       Optional min Real-Time Factor (simElapsedMs / wallElapsedMs)
  --setup-js <expr>       JS expression awaited after load, before warmup
  --json                  Emit machine-readable JSON report
  -h, --help              Show this help message

Fail-Closed Gates (exit 1 on any failure):
  1. p95 > budget-ms
  2. lateP50 / earlyP50 > max-drift and lateP50 - earlyP50 >= min-drift-ms
  3. liveTexturesDelta > max-gpu-leak || liveBuffersDelta > max-gpu-leak || bindGroups/frame > 2
  4. msaaStoreViolations > 0 (MSAA resolveTarget pass with storeOp: "store")
  5. consoleErrors > 0 || pageErrors > 0 || WebGPU validation errors > 0
  6. (opt-in) --min-rtf set and RTF < min-rtf (or simElapsedMs unavailable)
`;
}

function parseNumberFlag(name: string, raw: string, min: number, allowZero: boolean): number {
  const n = Number(raw);
  if (!Number.isFinite(n) || (allowZero ? n < min : n <= min)) {
    throw new Error(`Invalid value for ${name}: "${raw}"`);
  }
  return n;
}

export function parsePerfArgs(argv: readonly string[]): PerfCliOptions {
  let target = DEFAULT_PERF_OPTIONS.target;
  let path: string | undefined;
  let targetSet = false;
  let width = DEFAULT_PERF_OPTIONS.width;
  let height = DEFAULT_PERF_OPTIONS.height;
  let dpr = DEFAULT_PERF_OPTIONS.dpr;
  let budgetMs = DEFAULT_PERF_OPTIONS.budgetMs;
  let warmupSec = DEFAULT_PERF_OPTIONS.warmupSec;
  let soakSec = DEFAULT_PERF_OPTIONS.soakSec;
  let maxDrift = DEFAULT_PERF_OPTIONS.maxDrift;
  let minDriftDeltaMs = DEFAULT_MIN_DRIFT_MS;
  let maxGpuLeak = DEFAULT_PERF_OPTIONS.maxGpuLeak;
  let minRtf: number | undefined;
  let setupJs: string | undefined;
  let json = false;
  let help = false;

  const takeValue = (flag: string, inlineVal: string | undefined, idx: number): { val: string; nextIdx: number } => {
    if (inlineVal !== undefined) return { val: inlineVal, nextIdx: idx };
    const next = argv[idx + 1];
    if (next === undefined) {
      throw new Error(`Missing value for ${flag}`);
    }
    return { val: next, nextIdx: idx + 1 };
  };

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if (arg === undefined) continue;

    if (arg === "-h" || arg === "--help") {
      help = true;
      continue;
    }
    if (arg === "--json") {
      json = true;
      continue;
    }

    if (arg.startsWith("--")) {
      const eq = arg.indexOf("=");
      const flag = eq >= 0 ? arg.slice(0, eq) : arg;
      const inlineVal = eq >= 0 ? arg.slice(eq + 1) : undefined;

      switch (flag) {
        case "--path": {
          const r = takeValue(flag, inlineVal, i);
          path = r.val;
          perfUrl("http://localhost/", path);
          i = r.nextIdx;
          break;
        }
        case "--width": {
          const r = takeValue(flag, inlineVal, i);
          width = Math.round(parseNumberFlag(flag, r.val, 0, false));
          i = r.nextIdx;
          break;
        }
        case "--height": {
          const r = takeValue(flag, inlineVal, i);
          height = Math.round(parseNumberFlag(flag, r.val, 0, false));
          i = r.nextIdx;
          break;
        }
        case "--dpr": {
          const r = takeValue(flag, inlineVal, i);
          dpr = parseNumberFlag(flag, r.val, 0, false);
          i = r.nextIdx;
          break;
        }
        case "--budget-ms": {
          const r = takeValue(flag, inlineVal, i);
          budgetMs = parseNumberFlag(flag, r.val, 0, false);
          i = r.nextIdx;
          break;
        }
        case "--warmup-sec": {
          const r = takeValue(flag, inlineVal, i);
          warmupSec = parseNumberFlag(flag, r.val, 0, true);
          i = r.nextIdx;
          break;
        }
        case "--soak-sec": {
          const r = takeValue(flag, inlineVal, i);
          soakSec = parseNumberFlag(flag, r.val, 0, false);
          i = r.nextIdx;
          break;
        }
        case "--max-drift": {
          const r = takeValue(flag, inlineVal, i);
          maxDrift = parseNumberFlag(flag, r.val, 0, false);
          i = r.nextIdx;
          break;
        }
        case "--min-drift-ms": {
          const r = takeValue(flag, inlineVal, i);
          i = r.nextIdx;
          minDriftDeltaMs = parseNumberFlag(flag, r.val, 0, true);
          break;
        }
        case "--max-gpu-leak": {
          const r = takeValue(flag, inlineVal, i);
          maxGpuLeak = parseNumberFlag(flag, r.val, 0, true);
          i = r.nextIdx;
          break;
        }
        case "--min-rtf": {
          const r = takeValue(flag, inlineVal, i);
          minRtf = parseNumberFlag(flag, r.val, 0, false);
          i = r.nextIdx;
          break;
        }
        case "--setup-js": {
          const r = takeValue(flag, inlineVal, i);
          setupJs = r.val;
          i = r.nextIdx;
          break;
        }
        default:
          throw new Error(`Unknown perf option: ${flag}`);
      }
      continue;
    }

    if (arg.startsWith("-")) {
      throw new Error(`Unknown perf option: ${arg}`);
    }

    if (targetSet) {
      throw new Error(`Unexpected extra positional argument: ${arg}`);
    }
    target = arg;
    targetSet = true;
  }

  return {
    target,
    ...(path !== undefined ? { path } : {}),
    width,
    height,
    dpr,
    budgetMs,
    warmupSec,
    soakSec,
    maxDrift,
    minDriftDeltaMs,
    maxGpuLeak,
    ...(minRtf !== undefined ? { minRtf } : {}),
    ...(setupJs !== undefined ? { setupJs } : {}),
    json,
    help,
  };
}

function percentile(sorted: readonly number[], p: number): number {
  if (sorted.length === 0) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor(p * (sorted.length - 1))));
  return sorted[idx] ?? 0;
}

export function computeFrameTimingStats(deltasMs: readonly number[]): PerfFrameTimingStats {
  const valid: number[] = [];
  let sum = 0;
  let maxMs = 0;
  for (const d of deltasMs) {
    if (Number.isFinite(d) && d >= 0) {
      valid.push(d);
      sum += d;
      if (d > maxMs) maxMs = d;
    }
  }

  const frames = valid.length;
  if (frames === 0) {
    return {
      frames: 0,
      avgMs: 0,
      p50Ms: 0,
      p95Ms: 0,
      p99Ms: 0,
      maxMs: 0,
      effFps: 0,
      earlyP50Ms: 0,
      lateP50Ms: 0,
      driftRatio: 1,
    };
  }

  const sorted = valid.slice().sort((a, b) => a - b);
  const avgMs = sum / frames;
  const p50Ms = percentile(sorted, 0.5);
  const p95Ms = percentile(sorted, 0.95);
  const p99Ms = percentile(sorted, 0.99);
  const effFps = avgMs > 0 ? 1000 / avgMs : 0;

  let earlyP50Ms = p50Ms;
  let lateP50Ms = p50Ms;
  if (frames >= 4) {
    const mid = Math.floor(frames / 2);
    const earlySorted = valid.slice(0, mid).sort((a, b) => a - b);
    const lateSorted = valid.slice(mid).sort((a, b) => a - b);
    earlyP50Ms = percentile(earlySorted, 0.5);
    lateP50Ms = percentile(lateSorted, 0.5);
  }
  const driftRatio = earlyP50Ms > 0 ? lateP50Ms / earlyP50Ms : 1;

  return {
    frames,
    avgMs,
    p50Ms,
    p95Ms,
    p99Ms,
    maxMs,
    effFps,
    earlyP50Ms,
    lateP50Ms,
    driftRatio,
  };
}

function extractSimElapsedMs(sample: PerfSampleInput): number | null {
  if (typeof sample.simElapsedMs === "number" && Number.isFinite(sample.simElapsedMs)) {
    return sample.simElapsedMs;
  }
  if (isRecord(sample.appPerf)) {
    if (typeof sample.appPerf.simElapsedMs === "number" && Number.isFinite(sample.appPerf.simElapsedMs)) {
      return sample.appPerf.simElapsedMs;
    }
    if (
      typeof sample.appPerf.simElapsedSec === "number" &&
      Number.isFinite(sample.appPerf.simElapsedSec)
    ) {
      return sample.appPerf.simElapsedSec * 1000;
    }
  }
  return null;
}

function sumValidDeltasMs(deltasMs: readonly number[]): number {
  let sum = 0;
  for (const d of deltasMs) {
    if (Number.isFinite(d) && d >= 0) sum += d;
  }
  return sum;
}

function exactMedian(sorted: readonly number[]): number {
  const n = sorted.length;
  if (n === 0) return 0;
  const mid = Math.floor(n / 2);
  if (n % 2 === 1) return sorted[mid] ?? 0;
  return ((sorted[mid - 1] ?? 0) + (sorted[mid] ?? 0)) / 2;
}

/**
 * Exact two-sided non-parametric sign-test order-statistic bounds (`[loIdx, hiIdx]`, 0-based)
 * for a `(1 - alpha)` confidence interval of the median. Returns `null` when `n` is too small
 * for even `[min, max]` to achieve `>= (1 - alpha)` coverage.
 */
function signTestBounds(
  n: number,
  alpha: number,
): { readonly loIdx: number; readonly hiIdx: number } | null {
  if (n <= 0) return null;
  const halfAlpha = alpha / 2;
  let logP = -n * Math.LN2;
  let cdf = Math.exp(logP);
  if (cdf > halfAlpha) return null;
  let bestLo = 0;
  const maxJ = Math.floor((n - 1) / 2);
  for (let j = 1; j <= maxJ; j++) {
    logP += Math.log(n - j + 1) - Math.log(j);
    cdf += Math.exp(logP);
    if (cdf <= halfAlpha) {
      bestLo = j;
    } else {
      break;
    }
  }
  return { loIdx: bestLo, hiIdx: n - 1 - bestLo };
}

/**
 * Counterbalanced paired-difference median comparison with an exact non-parametric
 * sign-test confidence interval (default 95%).
 *
 * Computes `d[i] = candidateMs[i] - baselineMs[i]` for each finite pair so shared thermal
 * drift and scene variance cancel out, preventing naive pooled-frame false positives.
 */
export function pairedMedianComparison(
  baselineMs: readonly number[],
  candidateMs: readonly number[],
  opts: PairedMedianOptions = {},
): PairedMedianComparisonResult {
  const confidence = opts.confidence ?? 0.95;
  if (!Number.isFinite(confidence) || confidence <= 0 || confidence >= 1) {
    throw new RangeError(`pairedMedianComparison requires confidence in (0, 1), got ${confidence}`);
  }
  const minEffectMs = opts.minEffectMs ?? 0;
  if (!Number.isFinite(minEffectMs) || minEffectMs < 0) {
    throw new RangeError(`pairedMedianComparison requires non-negative minEffectMs, got ${minEffectMs}`);
  }

  const pairCap = Math.min(baselineMs.length, candidateMs.length);
  const validBase: number[] = [];
  const validCand: number[] = [];
  const deltas: number[] = [];

  for (let i = 0; i < pairCap; i++) {
    const b = baselineMs[i];
    const c = candidateMs[i];
    if (b === undefined || c === undefined || !Number.isFinite(b) || !Number.isFinite(c)) continue;
    validBase.push(b);
    validCand.push(c);
    deltas.push(c - b);
  }

  const pairs = deltas.length;
  if (pairs === 0) {
    return {
      pairs: 0,
      baselineMedianMs: 0,
      candidateMedianMs: 0,
      deltaMedianMs: 0,
      ciLowMs: 0,
      ciHighMs: 0,
      ratio: 1,
      significant: "inconclusive",
    };
  }

  const sortedBase = validBase.slice().sort((a, b) => a - b);
  const sortedCand = validCand.slice().sort((a, b) => a - b);
  const sortedDeltas = deltas.slice().sort((a, b) => a - b);

  const baselineMedianMs = exactMedian(sortedBase);
  const candidateMedianMs = exactMedian(sortedCand);
  const deltaMedianMs = exactMedian(sortedDeltas);
  const ratio = baselineMedianMs > 0 ? candidateMedianMs / baselineMedianMs : 1;

  const bounds = signTestBounds(pairs, 1 - confidence);
  if (bounds === null) {
    return {
      pairs,
      baselineMedianMs,
      candidateMedianMs,
      deltaMedianMs,
      ciLowMs: sortedDeltas[0] ?? 0,
      ciHighMs: sortedDeltas[pairs - 1] ?? 0,
      ratio,
      significant: "inconclusive",
    };
  }

  const ciLowMs = sortedDeltas[bounds.loIdx] ?? 0;
  const ciHighMs = sortedDeltas[bounds.hiIdx] ?? 0;

  let significant: PairedComparisonVerdict = "inconclusive";
  if (ciHighMs < -minEffectMs) {
    significant = "faster";
  } else if (ciLowMs > minEffectMs) {
    significant = "slower";
  }

  return {
    pairs,
    baselineMedianMs,
    candidateMedianMs,
    deltaMedianMs,
    ciLowMs,
    ciHighMs,
    ratio,
    significant,
  };
}

export function evaluatePerfGates(
  sample: PerfSampleInput,
  thresholds: PerfGateThresholds,
): PerfGateEvaluation {
  const timing = computeFrameTimingStats(sample.deltasMs);
  const bindGroupsPerFrame =
    timing.frames > 0
      ? sample.gpuDelta.bindGroupsCreated / timing.frames
      : sample.gpuDelta.bindGroupsCreated;
  const gpu: PerfGpuResourceDelta = {
    ...sample.gpuDelta,
    bindGroupsPerFrame,
  };
  const heapDeltaBytes =
    sample.heapBeforeBytes !== null && sample.heapAfterBytes !== null
      ? sample.heapAfterBytes - sample.heapBeforeBytes
      : null;

  const wallElapsedMs =
    typeof sample.wallElapsedMs === "number" &&
    Number.isFinite(sample.wallElapsedMs) &&
    sample.wallElapsedMs > 0
      ? sample.wallElapsedMs
      : sumValidDeltasMs(sample.deltasMs);
  const simElapsedMs = extractSimElapsedMs(sample);
  const rtf =
    simElapsedMs !== null && simElapsedMs >= 0 && wallElapsedMs > 0
      ? simElapsedMs / wallElapsedMs
      : null;

  const maxBgPerFrame = thresholds.maxBindGroupsPerFrame ?? 2;
  const minDriftDeltaMs = thresholds.minDriftDeltaMs ?? DEFAULT_MIN_DRIFT_MS;
  const failures: string[] = [];

  if (timing.frames < 2) {
    failures.push(`Insufficient frames collected during soak (${timing.frames})`);
  } else {
    if (timing.p95Ms > thresholds.budgetMs) {
      failures.push(
        `Frame budget exceeded: p95 ${timing.p95Ms.toFixed(2)}ms > ${thresholds.budgetMs.toFixed(2)}ms`,
      );
    }
    if (
      timing.driftRatio > thresholds.maxDrift &&
      timing.lateP50Ms - timing.earlyP50Ms >= minDriftDeltaMs
    ) {
      failures.push(
        `FPS drift leak: late/early p50 ratio ${timing.driftRatio.toFixed(3)}x > ${thresholds.maxDrift.toFixed(2)}x (${timing.earlyP50Ms.toFixed(2)}ms -> ${timing.lateP50Ms.toFixed(2)}ms)`,
      );
    }
  }

  if (thresholds.minRtf !== undefined) {
    if (rtf === null || simElapsedMs === null) {
      failures.push(
        `Real-time factor unavailable: --min-rtf (${thresholds.minRtf.toFixed(3)}x) requires simElapsedMs telemetry`,
      );
    } else if (rtf < thresholds.minRtf) {
      failures.push(
        `Real-time factor below threshold: RTF ${rtf.toFixed(3)}x < ${thresholds.minRtf.toFixed(3)}x (sim ${simElapsedMs.toFixed(1)}ms / wall ${wallElapsedMs.toFixed(1)}ms)`,
      );
    }
  }

  if (gpu.liveTexturesDelta > thresholds.maxGpuLeak) {
    failures.push(
      `GPU texture leak: liveTexturesDelta=${gpu.liveTexturesDelta} > max ${thresholds.maxGpuLeak}`,
    );
  }
  if (gpu.liveBuffersDelta > thresholds.maxGpuLeak) {
    failures.push(
      `GPU buffer leak: liveBuffersDelta=${gpu.liveBuffersDelta} > max ${thresholds.maxGpuLeak}`,
    );
  }
  if (gpu.bindGroupsPerFrame > maxBgPerFrame) {
    failures.push(
      `GPU bindGroup churn: ${gpu.bindGroupsPerFrame.toFixed(2)}/frame > max ${maxBgPerFrame}/frame (${gpu.bindGroupsCreated} over ${timing.frames} frames)`,
    );
  }
  if (gpu.msaaStoreViolations > 0) {
    failures.push(
      `MSAA TBDR storeOp violation: ${gpu.msaaStoreViolations} render pass(es) with resolveTarget used storeOp="store"`,
    );
  }

  if (sample.consoleErrors.length > 0) {
    failures.push(
      `Console errors (${sample.consoleErrors.length}): ${sample.consoleErrors[0] ?? ""}`,
    );
  }
  if (sample.pageErrors.length > 0) {
    failures.push(
      `Uncaught page errors (${sample.pageErrors.length}): ${sample.pageErrors[0] ?? ""}`,
    );
  }
  if (sample.webgpuErrors.length > 0) {
    failures.push(
      `WebGPU validation errors (${sample.webgpuErrors.length}): ${sample.webgpuErrors[0] ?? ""}`,
    );
  }

  return {
    ok: failures.length === 0,
    failures,
    timing,
    gpu,
    heapDeltaBytes,
    rtf,
  };
}

export function formatPerfTable(report: PerfRunReport): string {
  const lines: string[] = [];
  const verdict = report.ok ? "PASS" : "FAIL";
  const vp = report.viewport;
  const t = report.timing;
  const g = report.gpu;

  lines.push(`hull-vite perf [${verdict}] — ${report.url}`);
  lines.push(
    `  Viewport : ${vp.width}x${vp.height} @${vp.dpr}x (${vp.physicalWidth}x${vp.physicalHeight}px)`,
  );
  lines.push(
    `  Timing   : ${t.frames} frames | eff ${t.effFps.toFixed(1)} FPS | avg ${t.avgMs.toFixed(2)}ms | p50 ${t.p50Ms.toFixed(2)}ms | p95 ${t.p95Ms.toFixed(2)}ms (budget ${report.config.budgetMs.toFixed(2)}ms) | p99 ${t.p99Ms.toFixed(2)}ms | max ${t.maxMs.toFixed(2)}ms`,
  );
  lines.push(
    `  Soak     : early p50 ${t.earlyP50Ms.toFixed(2)}ms -> late p50 ${t.lateP50Ms.toFixed(2)}ms | drift ${t.driftRatio.toFixed(3)}x (max ${report.config.maxDrift.toFixed(2)}x, min increase ${report.config.minDriftDeltaMs}ms)`,
  );
  if (report.rtf !== undefined && report.rtf !== null) {
    const minSuffix =
      report.config.minRtf !== undefined ? ` (min ${report.config.minRtf.toFixed(3)}x)` : "";
    lines.push(`  RTF      : ${report.rtf.toFixed(3)}x${minSuffix}`);
  }
  lines.push(
    `  WebGPU   : devices=${g.devicesCreated} | liveTexDelta=${g.liveTexturesDelta} | liveBufDelta=${g.liveBuffersDelta} | bindGroups=${g.bindGroupsCreated} (${g.bindGroupsPerFrame.toFixed(2)}/f) | msaaStoreViolations=${g.msaaStoreViolations}`,
  );
  if (report.heap.deltaBytes !== null && report.heap.afterBytes !== null) {
    const deltaMb = report.heap.deltaBytes / (1024 * 1024);
    const afterMb = report.heap.afterBytes / (1024 * 1024);
    lines.push(
      `  JS Heap  : ${afterMb.toFixed(1)} MB (${deltaMb >= 0 ? "+" : ""}${deltaMb.toFixed(2)} MB soak delta)`,
    );
  }
  lines.push(
    `  Errors   : console=${report.consoleErrors.length} | page=${report.pageErrors.length} | webgpu=${report.webgpuErrors.length}`,
  );
  if (!report.ok) {
    lines.push("  Failures :");
    for (const f of report.failures) {
      lines.push(`    - ${f}`);
    }
  }
  return lines.join("\n");
}

// =============================================================================
// Static server (zero external deps, proper .wasm MIME)
// =============================================================================

const MIME_TYPES: Readonly<Record<string, string>> = {
  ".html": "text/html; charset=utf-8",
  ".js": "application/javascript; charset=utf-8",
  ".mjs": "application/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".wasm": "application/wasm",
  ".wgsl": "text/plain; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".jpeg": "image/jpeg",
  ".webp": "image/webp",
  ".ico": "image/x-icon",
  ".woff2": "font/woff2",
};

interface StaticServerHandle {
  readonly url: string;
  close(): Promise<void>;
}

async function startStaticServer(dirPath: string): Promise<StaticServerHandle> {
  const rootDir = resolve(dirPath);
  if (!existsSync(rootDir) || !statSync(rootDir).isDirectory()) {
    throw new Error(`Static target directory does not exist: ${rootDir}`);
  }

  const server: Server = createServer((req, res) => {
    const rawUrl = req.url ?? "/";
    let pathname: string;
    try {
      pathname = decodeURIComponent((rawUrl.split("?")[0] ?? "/").replace(/^\/+/, ""));
    } catch {
      // An uncaught throw here would kill the CLI and orphan Chrome.
      res.statusCode = 400;
      res.end("Bad Request");
      return;
    }
    let candidate = resolve(rootDir, pathname);

    // Block path traversal outside rootDir
    if (candidate !== rootDir && !candidate.startsWith(`${rootDir}/`)) {
      res.statusCode = 403;
      res.end("Forbidden");
      return;
    }

    if (existsSync(candidate) && statSync(candidate).isDirectory()) {
      candidate = join(candidate, "index.html");
    } else if (!existsSync(candidate) && extname(candidate) === "") {
      const fallback = join(rootDir, "index.html");
      if (existsSync(fallback)) candidate = fallback;
    }

    if (!existsSync(candidate) || !statSync(candidate).isFile()) {
      if (pathname === "favicon.ico") {
        res.statusCode = 204;
        res.end();
        return;
      }
      res.statusCode = 404;
      res.end("Not Found");
      return;
    }

    const body = readFileSync(candidate);
    const mime = MIME_TYPES[extname(candidate).toLowerCase()] ?? "application/octet-stream";
    res.statusCode = 200;
    res.setHeader("Content-Type", mime);
    res.setHeader("Content-Length", String(body.byteLength));
    res.setHeader("Cache-Control", "no-store");
    res.end(body);
  });

  await new Promise<void>((resolveListen, rejectListen) => {
    server.once("error", rejectListen);
    server.listen(0, "127.0.0.1", () => {
      server.off("error", rejectListen);
      resolveListen();
    });
  });

  const addr = server.address();
  if (!addr || typeof addr === "string") {
    server.close();
    throw new Error("Failed to bind ephemeral local HTTP server");
  }

  return {
    url: `http://127.0.0.1:${addr.port}/`,
    close: () =>
      new Promise<void>((done) => {
        server.close(() => done());
      }),
  };
}

// =============================================================================
// Headless Chrome + Native WebSocket CDP Client
// =============================================================================

const PRELOAD_WEBGPU_HOOK_SCRIPT = `(() => {
  const counters = {
    devicesCreated: 0,
    texturesCreated: 0,
    texturesDestroyed: 0,
    buffersCreated: 0,
    buffersDestroyed: 0,
    bindGroupsCreated: 0,
    msaaStoreViolations: 0,
  };
  const validationErrors = [];
  const instrumented = new WeakSet();
  const frameSubmittedQueues = new Set();

  // Emulate real double-buffered Metal/WebGPU swapchain backpressure (max 2 frames in flight)
  // under headless --disable-frame-rate-limit --run-all-compositor-stages-before-draw so the CPU
  // cannot outrun the GPU by hundreds of queued frames and trigger multi-second fence stalls.
  const MAX_GPU_FRAMES_IN_FLIGHT = 2;
  const inFlightFences = [];
  const origRAF = typeof globalThis.requestAnimationFrame === "function"
    ? globalThis.requestAnimationFrame.bind(globalThis)
    : null;
  const origCAF = typeof globalThis.cancelAnimationFrame === "function"
    ? globalThis.cancelAnimationFrame.bind(globalThis)
    : null;
  if (origRAF && origCAF) {
    let nextRafId = 1;
    const queued = new Map();
    let pumpScheduled = false;

    const schedulePump = () => {
      if (pumpScheduled || queued.size === 0) return;
      pumpScheduled = true;
      origRAF(runBatch);
    };

    const runBatch = () => {
      if (queued.size === 0) {
        pumpScheduled = false;
        return;
      }
      const batch = Array.from(queued.values());
      queued.clear();
      frameSubmittedQueues.clear();
      const ts = performance.now();
      for (const cb of batch) {
        try {
          cb(ts);
        } catch (err) {
          setTimeout(() => { throw err; }, 0);
        }
      }
      if (frameSubmittedQueues.size > 0) {
        const fences = [];
        for (const q of frameSubmittedQueues) {
          if (typeof q.onSubmittedWorkDone === "function") {
            fences.push(q.onSubmittedWorkDone().catch(() => {}));
          }
        }
        frameSubmittedQueues.clear();
        if (fences.length > 0) {
          const frameFence = fences.length === 1 ? fences[0] : Promise.all(fences);
          inFlightFences.push(frameFence);
          if (inFlightFences.length >= MAX_GPU_FRAMES_IN_FLIGHT) {
            const oldest = inFlightFences.shift();
            oldest.then(() => {
              pumpScheduled = false;
              schedulePump();
            });
            return;
          }
        }
      }
      pumpScheduled = false;
      schedulePump();
    };

    globalThis.requestAnimationFrame = (cb) => {
      const id = nextRafId++;
      queued.set(id, cb);
      schedulePump();
      return id;
    };
    globalThis.cancelAnimationFrame = (id) => {
      queued.delete(id);
    };
  }

  const snapshot = () => ({
    devicesCreated: counters.devicesCreated,
    texturesCreated: counters.texturesCreated,
    texturesDestroyed: counters.texturesDestroyed,
    liveTextures: counters.texturesCreated - counters.texturesDestroyed,
    buffersCreated: counters.buffersCreated,
    buffersDestroyed: counters.buffersDestroyed,
    liveBuffers: counters.buffersCreated - counters.buffersDestroyed,
    bindGroupsCreated: counters.bindGroupsCreated,
    msaaStoreViolations: counters.msaaStoreViolations,
  });

  let baseline = snapshot();

  function instrumentDevice(device) {
    if (!device || instrumented.has(device)) return device;
    instrumented.add(device);
    counters.devicesCreated += 1;

    if (typeof device.addEventListener === "function") {
      device.addEventListener("uncapturederror", (ev) => {
        const msg = ev && ev.error && ev.error.message ? String(ev.error.message) : String(ev && ev.error || "uncaptured WebGPU error");
        validationErrors.push(msg);
      });
    }

    const origCreateTexture = device.createTexture;
    if (typeof origCreateTexture === "function") {
      device.createTexture = function (desc) {
        const tex = origCreateTexture.call(this, desc);
        counters.texturesCreated += 1;
        let destroyed = false;
        const origDestroy = tex.destroy;
        if (typeof origDestroy === "function") {
          tex.destroy = function () {
            if (!destroyed) {
              destroyed = true;
              counters.texturesDestroyed += 1;
            }
            return origDestroy.call(this);
          };
        }
        return tex;
      };
    }

    const origCreateBuffer = device.createBuffer;
    if (typeof origCreateBuffer === "function") {
      device.createBuffer = function (desc) {
        const buf = origCreateBuffer.call(this, desc);
        counters.buffersCreated += 1;
        let destroyed = false;
        const origDestroy = buf.destroy;
        if (typeof origDestroy === "function") {
          buf.destroy = function () {
            if (!destroyed) {
              destroyed = true;
              counters.buffersDestroyed += 1;
            }
            return origDestroy.call(this);
          };
        }
        return buf;
      };
    }

    const origCreateBindGroup = device.createBindGroup;
    if (typeof origCreateBindGroup === "function") {
      device.createBindGroup = function (desc) {
        counters.bindGroupsCreated += 1;
        return origCreateBindGroup.call(this, desc);
      };
    }

    const origCreateCommandEncoder = device.createCommandEncoder;
    if (typeof origCreateCommandEncoder === "function") {
      device.createCommandEncoder = function (desc) {
        const enc = origCreateCommandEncoder.call(this, desc);
        const origBeginRenderPass = enc.beginRenderPass;
        if (typeof origBeginRenderPass === "function") {
          enc.beginRenderPass = function (rpDesc) {
            const atts = rpDesc && rpDesc.colorAttachments;
            if (atts) {
              for (const att of atts) {
                if (att && att.resolveTarget != null && att.storeOp === "store") {
                  counters.msaaStoreViolations += 1;
                }
              }
            }
            return origBeginRenderPass.call(this, rpDesc);
          };
        }
        return enc;
      };
    }

    if (device.queue && typeof device.queue.submit === "function") {
      const origSubmit = device.queue.submit;
      device.queue.submit = function (commandBuffers) {
        frameSubmittedQueues.add(this);
        return origSubmit.call(this, commandBuffers);
      };
    }

    return device;
  }

  if (typeof GPUAdapter !== "undefined" && GPUAdapter.prototype && typeof GPUAdapter.prototype.requestDevice === "function") {
    const origRequestDevice = GPUAdapter.prototype.requestDevice;
    GPUAdapter.prototype.requestDevice = function (...args) {
      return origRequestDevice.apply(this, args).then((dev) => instrumentDevice(dev));
    };
  }

  globalThis.__hullPerfGpuHook = {
    getStats: snapshot,
    resetBaseline() {
      baseline = snapshot();
      if (globalThis.__hullGpuLeakGuard && typeof globalThis.__hullGpuLeakGuard.resetFrameBaseline === "function") {
        globalThis.__hullGpuLeakGuard.resetFrameBaseline();
      }
    },
    getDelta() {
      const cur = snapshot();
      if (cur.devicesCreated === 0 && globalThis.__hullGpuLeakGuard && typeof globalThis.__hullGpuLeakGuard.getDeltaSinceBaseline === "function") {
        const d = globalThis.__hullGpuLeakGuard.getDeltaSinceBaseline();
        return {
          devicesCreated: 0,
          texturesCreated: d.texturesCreated,
          texturesDestroyed: d.texturesDestroyed,
          liveTexturesDelta: d.liveTexturesDelta,
          buffersCreated: d.buffersCreated,
          buffersDestroyed: d.buffersDestroyed,
          liveBuffersDelta: d.liveBuffersDelta,
          bindGroupsCreated: d.bindGroupsCreated,
          msaaStoreViolations: d.msaaStoreViolations,
        };
      }
      return {
        devicesCreated: cur.devicesCreated,
        texturesCreated: cur.texturesCreated - baseline.texturesCreated,
        texturesDestroyed: cur.texturesDestroyed - baseline.texturesDestroyed,
        liveTexturesDelta: cur.liveTextures - baseline.liveTextures,
        buffersCreated: cur.buffersCreated - baseline.buffersCreated,
        buffersDestroyed: cur.buffersDestroyed - baseline.buffersDestroyed,
        liveBuffersDelta: cur.liveBuffers - baseline.liveBuffers,
        bindGroupsCreated: cur.bindGroupsCreated - baseline.bindGroupsCreated,
        msaaStoreViolations: cur.msaaStoreViolations - baseline.msaaStoreViolations,
      };
    },
    validationErrors,
  };
})();`;

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null;
}

function resolveChromeBin(): string {
  const candidates = [
    process.env.CHROME_BIN,
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Google Chrome Canary.app/Contents/MacOS/Google Chrome Canary",
    "/usr/bin/google-chrome",
    "/usr/bin/chromium",
    "/usr/bin/chromium-browser",
  ];
  for (const bin of candidates) {
    if (bin && existsSync(bin)) return bin;
  }
  throw new Error(
    "Could not locate Chrome binary. Set CHROME_BIN or install Google Chrome.",
  );
}

interface PendingRequest {
  readonly resolve: (val: Record<string, unknown>) => void;
  readonly reject: (err: Error) => void;
}

class CdpClient {
  private readonly ws: WebSocket;
  private nextId = 1;
  private readonly pending = new Map<number, PendingRequest>();
  private readonly listeners = new Map<string, ((params: Record<string, unknown>) => void)[]>();
  /** Rejects when the socket closes, so no command or event wait outlives Chrome. */
  private readonly closed: Promise<never>;

  private constructor(ws: WebSocket) {
    this.ws = ws;
    this.closed = new Promise((_, reject) => {
      ws.addEventListener("close", () => reject(new Error("CDP WebSocket closed")));
    });
    this.closed.catch(() => {});
    ws.addEventListener("message", (ev) => {
      if (typeof ev.data !== "string") return;
      let msg: unknown;
      try {
        msg = JSON.parse(ev.data);
      } catch {
        return;
      }
      if (!isRecord(msg)) return;

      if (typeof msg.id === "number") {
        const req = this.pending.get(msg.id);
        if (!req) return;
        this.pending.delete(msg.id);
        if (isRecord(msg.error)) {
          const errMsg = typeof msg.error.message === "string" ? msg.error.message : "CDP error";
          req.reject(new Error(errMsg));
        } else {
          req.resolve(isRecord(msg.result) ? msg.result : {});
        }
        return;
      }

      if (typeof msg.method === "string") {
        const handlers = this.listeners.get(msg.method);
        if (handlers) {
          const params = isRecord(msg.params) ? msg.params : {};
          for (const h of handlers) h(params);
        }
      }
    });
  }

  static async connect(wsUrl: string): Promise<CdpClient> {
    const ws = new WebSocket(wsUrl);
    await new Promise<void>((resolveOpen, rejectOpen) => {
      const onOpen = () => {
        ws.removeEventListener("error", onErr);
        resolveOpen();
      };
      const onErr = () => {
        ws.removeEventListener("open", onOpen);
        rejectOpen(new Error(`Failed to connect CDP WebSocket: ${wsUrl}`));
      };
      ws.addEventListener("open", onOpen, { once: true });
      ws.addEventListener("error", onErr, { once: true });
    });
    return new CdpClient(ws);
  }

  on(method: string, handler: (params: Record<string, unknown>) => void): void {
    const list = this.listeners.get(method);
    if (list) {
      list.push(handler);
    } else {
      this.listeners.set(method, [handler]);
    }
  }

  once(method: string): Promise<Record<string, unknown>> {
    const event = new Promise<Record<string, unknown>>((resolveOnce) => {
      const wrapper = (params: Record<string, unknown>) => {
        const list = this.listeners.get(method);
        if (list) {
          const idx = list.indexOf(wrapper);
          if (idx >= 0) list.splice(idx, 1);
        }
        resolveOnce(params);
      };
      this.on(method, wrapper);
    });
    return Promise.race([event, this.closed]);
  }

  send(method: string, params?: Record<string, unknown>): Promise<Record<string, unknown>> {
    const id = this.nextId++;
    const reply = new Promise<Record<string, unknown>>((resolveReq, rejectReq) => {
      this.pending.set(id, { resolve: resolveReq, reject: rejectReq });
      this.ws.send(JSON.stringify({ id, method, params: params ?? {} }));
    });
    return Promise.race([reply, this.closed]);
  }

  close(): void {
    try {
      this.ws.close();
    } catch {
      // Ignore close errors
    }
  }
}

async function stopChrome(proc: ChildProcess, userDataDir: string): Promise<void> {
  // `pid` is undefined when spawn itself failed; that process never emits "exit".
  if (proc.pid !== undefined && proc.exitCode === null && proc.signalCode === null) {
    const exited = new Promise<void>((done) => proc.once("exit", () => done()));
    proc.kill("SIGTERM");
    const killTimer = setTimeout(() => proc.kill("SIGKILL"), 1500);
    await exited;
    clearTimeout(killTimer);
  }
  rmSync(userDataDir, { recursive: true, force: true });
}

async function launchChromeForCdp(opts: {
  readonly width: number;
  readonly height: number;
}): Promise<{
  readonly proc: ChildProcess;
  readonly userDataDir: string;
  readonly pageWsUrl: string;
}> {
  const chromeBin = resolveChromeBin();
  const userDataDir = mkdtempSync(join(tmpdir(), "hull-vite-perf-"));

  const proc = spawn(
    chromeBin,
    [
      "--headless=new",
      "--disable-gpu-vsync",
      "--disable-frame-rate-limit",
      "--run-all-compositor-stages-before-draw",
      "--enable-unsafe-webgpu",
      "--use-angle=metal",
      "--ignore-gpu-blocklist",
      `--window-size=${opts.width},${opts.height}`,
      "--remote-debugging-port=0",
      `--user-data-dir=${userDataDir}`,
      "--no-first-run",
      "--no-default-browser-check",
      "--disable-background-timer-throttling",
      "--disable-backgrounding-occluded-windows",
      "--disable-renderer-backgrounding",
      "--disable-extensions",
      "--disable-component-update",
      "about:blank",
    ],
    {
      // Nothing reads stdout; a pipe would block Chrome once full.
      stdio: ["ignore", "ignore", "pipe"],
    },
  );

  try {
    return { proc, userDataDir, pageWsUrl: await findPageWsUrl(proc) };
  } catch (error) {
    await stopChrome(proc, userDataDir);
    throw error;
  }
}

async function findPageWsUrl(proc: ChildProcess): Promise<string> {
  const browserWsUrl = await new Promise<string>((resolveUrl, rejectUrl) => {
    let stderrBuf = "";
    const timer = setTimeout(() => {
      rejectUrl(new Error(`Timed out waiting for Chrome DevTools URL. stderr:\n${stderrBuf}`));
    }, 15_000);

    const onData = (chunk: Buffer) => {
      stderrBuf += chunk.toString("utf8");
      const m = /DevTools listening on (ws:\/\/[^\s]+)/.exec(stderrBuf);
      if (m && m[1]) {
        clearTimeout(timer);
        proc.stderr?.off("data", onData);
        resolveUrl(m[1]);
      }
    };

    proc.stderr?.on("data", onData);
    proc.once("exit", (code) => {
      clearTimeout(timer);
      rejectUrl(new Error(`Chrome exited early (code ${code ?? "null"}). stderr:\n${stderrBuf}`));
    });
    proc.once("error", (err) => {
      clearTimeout(timer);
      rejectUrl(err);
    });
  });

  const parsedBrowserUrl = new URL(browserWsUrl);
  const debugOrigin = `http://${parsedBrowserUrl.host}`;

  for (let attempt = 0; attempt < 100; attempt++) {
    const res = await fetch(`${debugOrigin}/json/list`);
    if (res.ok) {
      const list: unknown = await res.json();
      if (Array.isArray(list)) {
        for (const entry of list) {
          if (
            isRecord(entry) &&
            entry.type === "page" &&
            typeof entry.webSocketDebuggerUrl === "string"
          ) {
            return entry.webSocketDebuggerUrl;
          }
        }
      }
    }
    await new Promise((r) => setTimeout(r, 20));
  }

  throw new Error("Could not find Chrome page target WebSocket URL");
}

function formatCdpException(params: Record<string, unknown>): string {
  const details = isRecord(params.exceptionDetails) ? params.exceptionDetails : null;
  if (!details) return "Uncaught page exception";
  const exc = isRecord(details.exception) ? details.exception : null;
  if (exc && typeof exc.description === "string") return exc.description;
  if (typeof details.text === "string") return details.text;
  return "Uncaught page exception";
}

function formatConsoleArgs(params: Record<string, unknown>): string {
  const args = Array.isArray(params.args) ? params.args : [];
  const parts: string[] = [];
  for (const a of args) {
    if (!isRecord(a)) continue;
    if (typeof a.value === "string" || typeof a.value === "number" || typeof a.value === "boolean") {
      parts.push(String(a.value));
    } else if (typeof a.description === "string") {
      parts.push(a.description);
    }
  }
  return parts.join(" ") || "console.error";
}

function parseGpuCounters(raw: unknown): PerfGpuResourceCounters {
  const num = (v: unknown): number => (typeof v === "number" && Number.isFinite(v) ? v : 0);
  if (!isRecord(raw)) {
    return {
      devicesCreated: 0,
      texturesCreated: 0,
      texturesDestroyed: 0,
      liveTexturesDelta: 0,
      buffersCreated: 0,
      buffersDestroyed: 0,
      liveBuffersDelta: 0,
      bindGroupsCreated: 0,
      msaaStoreViolations: 0,
    };
  }
  return {
    devicesCreated: num(raw.devicesCreated),
    texturesCreated: num(raw.texturesCreated),
    texturesDestroyed: num(raw.texturesDestroyed),
    liveTexturesDelta: num(raw.liveTexturesDelta),
    buffersCreated: num(raw.buffersCreated),
    buffersDestroyed: num(raw.buffersDestroyed),
    liveBuffersDelta: num(raw.liveBuffersDelta),
    bindGroupsCreated: num(raw.bindGroupsCreated),
    msaaStoreViolations: num(raw.msaaStoreViolations),
  };
}

async function evalJson(cdp: CdpClient, expression: string): Promise<unknown> {
  const res = await cdp.send("Runtime.evaluate", {
    expression,
    awaitPromise: true,
    returnByValue: true,
  });
  if (isRecord(res.exceptionDetails)) {
    throw new Error(`Page evaluation failed: ${formatCdpException(res)}`);
  }
  const remoteObj = isRecord(res.result) ? res.result : null;
  return remoteObj ? remoteObj.value : undefined;
}

function perfUrl(base: string, path?: string): string {
  if (path === undefined) return base;
  if (!path.startsWith("/") || path.startsWith("//") || path.includes("\\") ||
      new URL(path, base).origin !== new URL(base).origin) {
    throw new Error("Invalid --path: expected a same-origin route starting with /");
  }
  return new URL(path, base).href;
}

export async function runPerfGate(opts: PerfCliOptions): Promise<PerfRunReport> {
  const isHttpTarget = /^https?:\/\//i.test(opts.target);
  let staticServer: StaticServerHandle | null = null;
  let chrome: Awaited<ReturnType<typeof launchChromeForCdp>> | null = null;
  let cdp: CdpClient | null = null;

  try {
    const base = isHttpTarget
      ? opts.target
      : (staticServer = await startStaticServer(opts.target)).url;
    const url = perfUrl(base, opts.path);

    chrome = await launchChromeForCdp({ width: opts.width, height: opts.height });
    cdp = await CdpClient.connect(chrome.pageWsUrl);
    const consoleErrors: string[] = [];
    const pageErrors: string[] = [];

    cdp.on("Runtime.exceptionThrown", (params) => {
      pageErrors.push(formatCdpException(params));
    });
    cdp.on("Runtime.consoleAPICalled", (params) => {
      if (params.type === "error") {
        consoleErrors.push(formatConsoleArgs(params));
      }
    });
    cdp.on("Log.entryAdded", (params) => {
      const entry = isRecord(params.entry) ? params.entry : null;
      if (entry && entry.level === "error" && typeof entry.text === "string") {
        consoleErrors.push(entry.text);
      }
    });

    await Promise.all([
      cdp.send("Page.enable"),
      cdp.send("Runtime.enable"),
      cdp.send("Log.enable"),
      cdp.send("Emulation.setDeviceMetricsOverride", {
        width: opts.width,
        height: opts.height,
        deviceScaleFactor: opts.dpr,
        mobile: false,
      }),
      cdp.send("Page.addScriptToEvaluateOnNewDocument", {
        source: PRELOAD_WEBGPU_HOOK_SCRIPT,
      }),
    ]);

    await Promise.all([
      cdp.once("Page.loadEventFired"),
      cdp.send("Page.navigate", { url }),
    ]);

    if (opts.setupJs) {
      await evalJson(cdp, `(async () => { return await (${opts.setupJs}); })()`);
    }

    const warmupMs = Math.round(opts.warmupSec * 1000);
    const soakMs = Math.round(opts.soakSec * 1000);

    const rawResult = await evalJson(
      cdp,
      `(async () => {
        const waitMs = (ms) => new Promise((resolve) => {
          if (ms <= 0) { resolve(); return; }
          const end = performance.now() + ms;
          const step = (now) => {
            if (now >= end) { resolve(); return; }
            requestAnimationFrame(step);
          };
          requestAnimationFrame(step);
        });

        await waitMs(${warmupMs});

        const readHeap = () => {
          const mem = performance && performance.memory;
          return mem && typeof mem.usedJSHeapSize === "number" ? mem.usedJSHeapSize : null;
        };
        const readAppPerf = () => {
          try {
            if (typeof window !== "undefined" && window.__hullPerf !== undefined) {
              return typeof window.__hullPerf === "function"
                ? window.__hullPerf()
                : window.__hullPerf;
            }
          } catch (_) {
            return null;
          }
          return null;
        };
        const readSimElapsedMs = (perf) => {
          if (!perf || typeof perf !== "object") return null;
          if (typeof perf.simElapsedMs === "number" && Number.isFinite(perf.simElapsedMs)) {
            return perf.simElapsedMs;
          }
          if (typeof perf.simElapsedSec === "number" && Number.isFinite(perf.simElapsedSec)) {
            return perf.simElapsedSec * 1000;
          }
          return null;
        };
        let heapBeforeBytes = null;
        let simBeforeMs = null;
        let wallElapsedMs = 0;

        const deltasMs = [];
        await new Promise((resolve) => {
          let prev = 0;
          let start = 0;
          const step = (now) => {
            if (start === 0) {
              start = now;
              prev = now;
              if (globalThis.__hullPerfGpuHook) {
                globalThis.__hullPerfGpuHook.resetBaseline();
              }
              heapBeforeBytes = readHeap();
              simBeforeMs = readSimElapsedMs(readAppPerf());
              requestAnimationFrame(step);
              return;
            }
            const dt = now - prev;
            prev = now;
            if (dt >= 0) deltasMs.push(dt);
            if (now - start >= ${soakMs}) {
              wallElapsedMs = now - start;
              resolve();
              return;
            }
            requestAnimationFrame(step);
          };
          requestAnimationFrame(step);
        });

        const heapAfterBytes = readHeap();
        const gpuDelta = globalThis.__hullPerfGpuHook ? globalThis.__hullPerfGpuHook.getDelta() : null;
        const webgpuErrors = globalThis.__hullPerfGpuHook ? globalThis.__hullPerfGpuHook.validationErrors.slice() : [];
        const appPerf = readAppPerf();
        const simAfterMs = readSimElapsedMs(appPerf);
        const simElapsedMs =
          simBeforeMs !== null && simAfterMs !== null && simAfterMs >= simBeforeMs
            ? simAfterMs - simBeforeMs
            : simAfterMs;
        return { deltasMs, wallElapsedMs, simElapsedMs, gpuDelta, webgpuErrors, heapBeforeBytes, heapAfterBytes, appPerf };
      })()`,
    );

    const rec = isRecord(rawResult) ? rawResult : {};
    const deltasMs: number[] = [];
    if (Array.isArray(rec.deltasMs)) {
      for (const v of rec.deltasMs) {
        if (typeof v === "number") deltasMs.push(v);
      }
    }
    const webgpuErrors: string[] = [];
    if (Array.isArray(rec.webgpuErrors)) {
      for (const e of rec.webgpuErrors) {
        if (typeof e === "string") webgpuErrors.push(e);
      }
    }
    const heapBeforeBytes = typeof rec.heapBeforeBytes === "number" ? rec.heapBeforeBytes : null;
    const heapAfterBytes = typeof rec.heapAfterBytes === "number" ? rec.heapAfterBytes : null;
    const wallElapsedMs =
      typeof rec.wallElapsedMs === "number" && Number.isFinite(rec.wallElapsedMs) && rec.wallElapsedMs > 0
        ? rec.wallElapsedMs
        : undefined;
    const simElapsedMs =
      typeof rec.simElapsedMs === "number" && Number.isFinite(rec.simElapsedMs)
        ? rec.simElapsedMs
        : null;

    const minDriftDeltaMs = opts.minDriftDeltaMs ?? DEFAULT_MIN_DRIFT_MS;
    const evaluation = evaluatePerfGates(
      {
        deltasMs,
        gpuDelta: parseGpuCounters(rec.gpuDelta),
        heapBeforeBytes,
        heapAfterBytes,
        appPerf: rec.appPerf ?? null,
        simElapsedMs,
        ...(wallElapsedMs !== undefined ? { wallElapsedMs } : {}),
        consoleErrors,
        pageErrors,
        webgpuErrors,
      },
      {
        budgetMs: opts.budgetMs,
        maxDrift: opts.maxDrift,
        minDriftDeltaMs,
        maxGpuLeak: opts.maxGpuLeak,
        ...(opts.minRtf !== undefined ? { minRtf: opts.minRtf } : {}),
      },
    );

    return {
      ok: evaluation.ok,
      target: opts.target,
      url,
      viewport: {
        width: opts.width,
        height: opts.height,
        dpr: opts.dpr,
        physicalWidth: Math.round(opts.width * opts.dpr),
        physicalHeight: Math.round(opts.height * opts.dpr),
      },
      config: {
        budgetMs: opts.budgetMs,
        warmupSec: opts.warmupSec,
        soakSec: opts.soakSec,
        maxDrift: opts.maxDrift,
        minDriftDeltaMs,
        maxGpuLeak: opts.maxGpuLeak,
        ...(opts.minRtf !== undefined ? { minRtf: opts.minRtf } : {}),
      },
      timing: evaluation.timing,
      gpu: evaluation.gpu,
      heap: {
        beforeBytes: heapBeforeBytes,
        afterBytes: heapAfterBytes,
        deltaBytes: evaluation.heapDeltaBytes,
      },
      rtf: evaluation.rtf,
      appPerf: rec.appPerf ?? null,
      consoleErrors,
      pageErrors,
      webgpuErrors,
      failures: evaluation.failures,
    };
  } finally {
    cdp?.close();
    try {
      if (chrome) await stopChrome(chrome.proc, chrome.userDataDir);
    } finally {
      await staticServer?.close();
    }
  }
}
