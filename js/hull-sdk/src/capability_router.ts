// Capability-routed Desktop WebGPU vs Mobile Wasm SIMD + big.LITTLE pthread scheduler.

import {
  detectEnvSignature,
  type GpuAdapterInfoLike,
  type TuneCacheHandle,
} from "./autotune_cache";
import { detectIsMobile } from "./memory_sentinel";

export interface WasmThreadRecommendationOptions {
  readonly hardwareConcurrency?: number;
  readonly isMobile?: boolean;
  readonly crossOriginIsolated?: boolean;
  readonly maxThreads?: number;
}

export interface BackendProbeResult {
  readonly stepMs: number;
  readonly compileMs?: number;
}

export type ComputeBackendDecision =
  | {
      readonly backend: "webgpu";
      readonly reason: "faster" | "cached" | "wasm-unavailable";
      readonly gpuStepMs: number;
      readonly gpuCompileMs: number;
      readonly wasmStepMs: number | null;
      readonly wasmThreads: number;
      readonly cached: boolean;
      readonly wasmError?: unknown;
    }
  | {
      readonly backend: "wasm";
      readonly reason:
        | "faster"
        | "gpu-unavailable"
        | "gpu-compile-timeout"
        | "gpu-failed"
        | "cached";
      readonly gpuStepMs: number | null;
      readonly gpuCompileMs: number | null;
      readonly wasmStepMs: number;
      readonly wasmThreads: number;
      readonly cached: boolean;
      readonly gpuError?: unknown;
    };

export interface SelectComputeBackendOptions {
  readonly hasWebGpu: boolean;
  /**
   * Probes WebGPU pipeline compile + step latency. Call `markCompileDone()` once pipeline
   * creation finishes so the `maxGpuCompileMs` deadline stops before step sampling begins.
   */
  readonly probeGpu?: (
    signal: AbortSignal,
    markCompileDone: () => void,
  ) => Promise<BackendProbeResult> | BackendProbeResult;
  readonly probeWasm?: () => Promise<BackendProbeResult> | BackendProbeResult;
  readonly maxGpuCompileMs?: number;
  readonly gpuSpeedupMargin?: number;
  readonly cache?: TuneCacheHandle;
  readonly cacheKey?: string;
  readonly cacheTtlMs?: number;
  readonly adapterInfo?: GpuAdapterInfoLike | null;
  readonly envSignature?: string;
  readonly isMobile?: boolean;
  readonly hardwareConcurrency?: number;
  readonly crossOriginIsolated?: boolean;
  readonly maxThreads?: number;
}

interface CachedBackendPayload {
  readonly version: 2;
  readonly wasmThreads: number;
  readonly gpuStepMs: number;
  readonly gpuCompileMs: number;
  readonly wasmStepMs: number | null;
  readonly gpuProbed: boolean;
  readonly envSignature: string;
}

const DEFAULT_DESKTOP_MAX_GPU_COMPILE_MS = 1500;
const DEFAULT_MOBILE_MAX_GPU_COMPILE_MS = 1200;
const DEFAULT_GPU_SPEEDUP_MARGIN = 1.05;
const DEFAULT_MOBILE_MAX_THREADS = 6;
const DEFAULT_DESKTOP_MAX_THREADS = 16;

const inFlightSelections = new WeakMap<
  TuneCacheHandle,
  Map<string, Promise<ComputeBackendDecision>>
>();

function readCrossOriginIsolated(): boolean {
  if (typeof crossOriginIsolated !== "undefined") {
    return crossOriginIsolated;
  }
  return true;
}

function readHardwareConcurrency(): number {
  if (typeof navigator !== "undefined" && typeof navigator.hardwareConcurrency === "number") {
    return navigator.hardwareConcurrency;
  }
  return 4;
}

/**
 * Recommends a Wasm pthread worker count that avoids the mobile big.LITTLE
 * 2-3 thread barrier cliff while honoring SharedArrayBuffer isolation and caps.
 */
export function recommendedWasmThreads(opts?: WasmThreadRecommendationOptions): number {
  const isolated = opts?.crossOriginIsolated ?? readCrossOriginIsolated();
  if (!isolated) return 1;

  const rawCores = opts?.hardwareConcurrency ?? readHardwareConcurrency();
  const cores = Number.isFinite(rawCores) && rawCores >= 1 ? Math.floor(rawCores) : 1;
  const isMobile = opts?.isMobile ?? detectIsMobile();

  if (isMobile) {
    const explicitCap =
      opts?.maxThreads !== undefined && Number.isFinite(opts.maxThreads)
        ? Math.max(1, Math.floor(opts.maxThreads))
        : undefined;
    const cap = explicitCap ?? DEFAULT_MOBILE_MAX_THREADS;

    if (cores <= 4) return 1;
    if (cores === 5) return explicitCap !== undefined && explicitCap >= 4 ? 4 : 1;

    const candidate = Math.min(cap, Math.max(4, cores - 2));
    return candidate === 2 || candidate === 3 ? 1 : candidate;
  }

  const cap =
    opts?.maxThreads !== undefined && Number.isFinite(opts.maxThreads)
      ? Math.max(1, Math.floor(opts.maxThreads))
      : DEFAULT_DESKTOP_MAX_THREADS;
  return Math.min(cap, Math.max(1, cores - 1));
}

function isPositiveFinite(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v) && v > 0;
}

function isNonNegativeFinite(v: unknown): v is number {
  return typeof v === "number" && Number.isFinite(v) && v >= 0;
}

function hasAdapterIdentity(adapterInfo?: GpuAdapterInfoLike | null): boolean {
  if (!adapterInfo) return false;
  return (
    (adapterInfo.vendor ?? "").trim().length > 0 ||
    (adapterInfo.architecture ?? "").trim().length > 0 ||
    (adapterInfo.device ?? "").trim().length > 0 ||
    (adapterInfo.description ?? "").trim().length > 0
  );
}

function parseCachedPayload(raw: unknown): CachedBackendPayload | null {
  if (typeof raw !== "object" || raw === null) return null;
  if (!("version" in raw) || raw.version !== 2) return null;
  if (!("wasmThreads" in raw) || !isPositiveFinite(raw.wasmThreads)) return null;
  if (!("gpuProbed" in raw) || typeof raw.gpuProbed !== "boolean") return null;
  if (!("envSignature" in raw) || typeof raw.envSignature !== "string") return null;
  if (!("gpuStepMs" in raw) || !isPositiveFinite(raw.gpuStepMs)) return null;
  if (!("gpuCompileMs" in raw) || !isNonNegativeFinite(raw.gpuCompileMs)) return null;

  const wasmStepMs: unknown = "wasmStepMs" in raw ? raw.wasmStepMs : null;
  if (wasmStepMs !== null && !isPositiveFinite(wasmStepMs)) return null;

  return {
    version: 2,
    wasmThreads: Math.floor(raw.wasmThreads),
    gpuStepMs: raw.gpuStepMs,
    gpuCompileMs: raw.gpuCompileMs,
    wasmStepMs,
    gpuProbed: raw.gpuProbed,
    envSignature: raw.envSignature,
  };
}

type GpuProbeOutcome =
  | { readonly kind: "ok"; readonly stepMs: number; readonly compileMs: number }
  | { readonly kind: "timeout" }
  | { readonly kind: "error"; readonly error: unknown };

async function runGpuProbeWithCompileTimeout(
  probeGpu: (
    signal: AbortSignal,
    markCompileDone: () => void,
  ) => Promise<BackendProbeResult> | BackendProbeResult,
  timeoutMs: number,
): Promise<GpuProbeOutcome> {
  const controller = new AbortController();
  let timerId: ReturnType<typeof setTimeout> | null = null;
  let compileDone = false;

  const markCompileDone = (): void => {
    compileDone = true;
    if (timerId !== null) {
      clearTimeout(timerId);
      timerId = null;
    }
  };

  const gpuPromise = Promise.resolve().then(() => probeGpu(controller.signal, markCompileDone));
  gpuPromise.catch(() => {});

  const wrapped = gpuPromise.then(
    (res): GpuProbeOutcome => {
      const compileMs = res.compileMs ?? 0;
      if (isPositiveFinite(res.stepMs) && isNonNegativeFinite(compileMs)) {
        return { kind: "ok", stepMs: res.stepMs, compileMs };
      }
      return {
        kind: "error",
        error: new RangeError(
          `Invalid GPU probe metrics (stepMs=${res.stepMs}, compileMs=${compileMs})`,
        ),
      };
    },
    (error: unknown): GpuProbeOutcome => ({ kind: "error", error }),
  );

  const timeoutPromise = new Promise<GpuProbeOutcome>((resolve) => {
    if (compileDone) return;
    timerId = setTimeout(() => {
      timerId = null;
      if (compileDone) return;
      controller.abort();
      resolve({ kind: "timeout" });
    }, timeoutMs);
  });

  try {
    return await Promise.race([wrapped, timeoutPromise]);
  } finally {
    if (timerId !== null) {
      clearTimeout(timerId);
      timerId = null;
    }
  }
}

async function runSelectComputeBackend(
  opts: SelectComputeBackendOptions,
  wasmThreads: number,
  maxGpuCompileMs: number,
  gpuSpeedupMargin: number,
  envSignature: string,
  canUseGpuCache: boolean,
): Promise<ComputeBackendDecision> {
  const persistMeasurement = async (
    gpuStepMs: number,
    gpuCompileMs: number,
    wasmStepMs: number | null,
  ): Promise<void> => {
    if (!canUseGpuCache || !opts.cache || !opts.cacheKey) return;
    const payload: CachedBackendPayload = {
      version: 2,
      wasmThreads,
      gpuStepMs,
      gpuCompileMs,
      wasmStepMs,
      gpuProbed: true,
      envSignature,
    };
    await opts.cache.set(opts.cacheKey, payload, opts.cacheTtlMs);
  };

  // Validate cached measurements live against every deciding input.
  if (canUseGpuCache && opts.cache && opts.cacheKey) {
    const cachedRaw = await opts.cache.get<unknown>(opts.cacheKey);
    const cached = parseCachedPayload(cachedRaw);
    if (
      cached &&
      cached.envSignature === envSignature &&
      cached.wasmThreads === wasmThreads
    ) {
      if (!opts.hasWebGpu) {
        await opts.cache.delete(opts.cacheKey);
      } else if (
        !(opts.hasWebGpu && !cached.gpuProbed && opts.probeGpu !== undefined) &&
        !(opts.probeWasm !== undefined && cached.wasmStepMs === null)
      ) {
        if (!opts.probeWasm || cached.wasmStepMs === null) {
          // GPU-only caller (no probeWasm): never return backend:"wasm" or demote slow GPU-only cache hits.
          return {
            backend: "webgpu",
            reason: "cached",
            gpuStepMs: cached.gpuStepMs,
            gpuCompileMs: cached.gpuCompileMs,
            wasmStepMs: null,
            wasmThreads,
            cached: true,
          };
        }
        const pickWebGpu =
          cached.gpuCompileMs <= maxGpuCompileMs &&
          cached.gpuStepMs * gpuSpeedupMargin < cached.wasmStepMs;
        if (pickWebGpu) {
          return {
            backend: "webgpu",
            reason: "cached",
            gpuStepMs: cached.gpuStepMs,
            gpuCompileMs: cached.gpuCompileMs,
            wasmStepMs: cached.wasmStepMs,
            wasmThreads,
            cached: true,
          };
        }
        return {
          backend: "wasm",
          reason: "cached",
          gpuStepMs: cached.gpuStepMs,
          gpuCompileMs: cached.gpuCompileMs,
          wasmStepMs: cached.wasmStepMs,
          wasmThreads,
          cached: true,
        };
      }
    }
  }

  // Never cache unprobed / unavailable GPU fallbacks.
  if (!opts.hasWebGpu || !opts.probeGpu) {
    if (!opts.probeWasm) {
      throw new Error("selectComputeBackend: WebGPU is unavailable and no probeWasm was provided");
    }
    const wasmRes = await opts.probeWasm();
    if (!isPositiveFinite(wasmRes.stepMs)) {
      throw new RangeError(`selectComputeBackend: invalid Wasm stepMs (${wasmRes.stepMs})`);
    }
    return {
      backend: "wasm",
      reason: "gpu-unavailable",
      gpuStepMs: null,
      gpuCompileMs: null,
      wasmStepMs: wasmRes.stepMs,
      wasmThreads,
      cached: false,
    };
  }

  let wasmStepMs: number | null = null;
  let wasmErr: unknown = null;
  let hasWasmError = false;
  if (opts.probeWasm) {
    try {
      const wasmRes = await opts.probeWasm();
      if (isPositiveFinite(wasmRes.stepMs)) {
        wasmStepMs = wasmRes.stepMs;
      } else {
        hasWasmError = true;
        wasmErr = new RangeError(`Invalid Wasm stepMs (${wasmRes.stepMs})`);
      }
    } catch (err: unknown) {
      hasWasmError = true;
      wasmErr = err;
    }
  }

  // Always enforce the compile deadline timer so a hung probeGpu never hangs forever.
  const gpuOutcome = await runGpuProbeWithCompileTimeout(opts.probeGpu, maxGpuCompileMs);

  if (gpuOutcome.kind === "timeout") {
    if (wasmStepMs === null) {
      const timeoutErr = new Error(
        `selectComputeBackend: WebGPU compile timed out after ${maxGpuCompileMs}ms with no Wasm fallback`,
      );
      if (hasWasmError) {
        throw new AggregateError(
          [timeoutErr, wasmErr],
          "selectComputeBackend: WebGPU compile timed out and Wasm probe failed",
        );
      }
      throw timeoutErr;
    }
    // Incomplete timed-out probe is not persisted.
    return {
      backend: "wasm",
      reason: "gpu-compile-timeout",
      gpuStepMs: null,
      gpuCompileMs: maxGpuCompileMs,
      wasmStepMs,
      wasmThreads,
      cached: false,
    };
  }

  if (gpuOutcome.kind === "error") {
    if (wasmStepMs === null) {
      const errors: unknown[] = [gpuOutcome.error];
      if (hasWasmError) errors.push(wasmErr);
      throw new AggregateError(
        errors,
        "selectComputeBackend: both WebGPU and Wasm probes failed",
      );
    }
    // Temporary GPU failure is never persisted.
    return {
      backend: "wasm",
      reason: "gpu-failed",
      gpuStepMs: null,
      gpuCompileMs: null,
      wasmStepMs,
      wasmThreads,
      cached: false,
      gpuError: gpuOutcome.error,
    };
  }

  const { stepMs: gpuStepMs, compileMs: gpuCompileMs } = gpuOutcome;

  if (wasmStepMs === null) {
    // Only cache GPU-only result when Wasm was intentionally omitted (not when Wasm transiently threw).
    if (!hasWasmError) {
      await persistMeasurement(gpuStepMs, gpuCompileMs, null);
    }
    return {
      backend: "webgpu",
      reason: "wasm-unavailable",
      gpuStepMs,
      gpuCompileMs,
      wasmStepMs: null,
      wasmThreads,
      cached: false,
      ...(hasWasmError ? { wasmError: wasmErr } : {}),
    };
  }

  // Both GPU and Wasm succeeded with real measurements: persist measurements cleanly.
  await persistMeasurement(gpuStepMs, gpuCompileMs, wasmStepMs);

  if (gpuCompileMs > maxGpuCompileMs) {
    return {
      backend: "wasm",
      reason: "gpu-compile-timeout",
      gpuStepMs,
      gpuCompileMs,
      wasmStepMs,
      wasmThreads,
      cached: false,
    };
  }

  if (gpuStepMs * gpuSpeedupMargin < wasmStepMs) {
    return {
      backend: "webgpu",
      reason: "faster",
      gpuStepMs,
      gpuCompileMs,
      wasmStepMs,
      wasmThreads,
      cached: false,
    };
  }

  return {
    backend: "wasm",
    reason: "faster",
    gpuStepMs,
    gpuCompileMs,
    wasmStepMs,
    wasmThreads,
    cached: false,
  };
}

/**
 * Selects between WebGPU and Wasm SIMD execution based on live capability, shader compile
 * latency budget (with real timeout race + `AbortSignal` + `markCompileDone`), step-time
 * speedup margin, and optional persistent cache with concurrent in-flight deduplication.
 */
export async function selectComputeBackend(
  opts: SelectComputeBackendOptions,
): Promise<ComputeBackendDecision> {
  const isMobile = opts.isMobile ?? detectIsMobile();
  const maxGpuCompileMs =
    opts.maxGpuCompileMs ??
    (isMobile ? DEFAULT_MOBILE_MAX_GPU_COMPILE_MS : DEFAULT_DESKTOP_MAX_GPU_COMPILE_MS);
  if (!Number.isFinite(maxGpuCompileMs) || maxGpuCompileMs <= 0) {
    throw new RangeError(`maxGpuCompileMs must be finite and > 0 (got ${maxGpuCompileMs})`);
  }
  const gpuSpeedupMargin = opts.gpuSpeedupMargin ?? DEFAULT_GPU_SPEEDUP_MARGIN;
  if (!Number.isFinite(gpuSpeedupMargin) || gpuSpeedupMargin <= 0) {
    throw new RangeError(`gpuSpeedupMargin must be finite and > 0 (got ${gpuSpeedupMargin})`);
  }

  const threadOpts: {
    hardwareConcurrency?: number;
    isMobile: boolean;
    crossOriginIsolated?: boolean;
    maxThreads?: number;
  } = { isMobile };
  if (opts.hardwareConcurrency !== undefined) {
    threadOpts.hardwareConcurrency = opts.hardwareConcurrency;
  }
  if (opts.crossOriginIsolated !== undefined) {
    threadOpts.crossOriginIsolated = opts.crossOriginIsolated;
  }
  if (opts.maxThreads !== undefined) {
    threadOpts.maxThreads = opts.maxThreads;
  }
  const wasmThreads = recommendedWasmThreads(threadOpts);

  const explicitSig =
    opts.envSignature !== undefined && opts.envSignature.trim().length > 0
      ? opts.envSignature.trim()
      : undefined;
  const hasExplicitIdentity = explicitSig !== undefined || hasAdapterIdentity(opts.adapterInfo);
  const envSignature = explicitSig ?? detectEnvSignature(opts.adapterInfo);

  if (opts.cache && opts.cacheKey) {
    let byKey = inFlightSelections.get(opts.cache);
    if (!byKey) {
      byKey = new Map<string, Promise<ComputeBackendDecision>>();
      inFlightSelections.set(opts.cache, byKey);
    }
    const inFlightKey = [
      opts.cacheKey,
      envSignature,
      String(hasExplicitIdentity),
      String(opts.hasWebGpu),
      String(wasmThreads),
      String(maxGpuCompileMs),
      String(gpuSpeedupMargin),
      String(opts.probeGpu !== undefined),
      String(opts.probeWasm !== undefined),
    ].join("|");
    const existing = byKey.get(inFlightKey);
    if (existing) return existing;

    const promise = runSelectComputeBackend(
      opts,
      wasmThreads,
      maxGpuCompileMs,
      gpuSpeedupMargin,
      envSignature,
      hasExplicitIdentity,
    ).finally(() => {
      byKey.delete(inFlightKey);
    });
    byKey.set(inFlightKey, promise);
    return promise;
  }

  return runSelectComputeBackend(
    opts,
    wasmThreads,
    maxGpuCompileMs,
    gpuSpeedupMargin,
    envSignature,
    hasExplicitIdentity,
  );
}
