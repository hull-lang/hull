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
    };

export interface SelectComputeBackendOptions {
  readonly hasWebGpu: boolean;
  readonly probeGpu?: () => Promise<BackendProbeResult> | BackendProbeResult;
  readonly probeWasm?: () => Promise<BackendProbeResult> | BackendProbeResult;
  readonly maxGpuCompileMs?: number;
  readonly gpuSpeedupMargin?: number;
  readonly cache?: TuneCacheHandle;
  readonly cacheKey?: string;
  readonly cacheTtlMs?: number;
  readonly adapterInfo?: GpuAdapterInfoLike | null;
  readonly isMobile?: boolean;
  readonly hardwareConcurrency?: number;
  readonly crossOriginIsolated?: boolean;
  readonly maxThreads?: number;
}

interface CachedBackendPayload {
  readonly version: 1;
  readonly backend: "webgpu" | "wasm";
  readonly gpuStepMs: number | null;
  readonly gpuCompileMs: number | null;
  readonly wasmStepMs: number | null;
  readonly hadWebGpu: boolean;
  readonly envSignature: string;
}

const DEFAULT_DESKTOP_MAX_GPU_COMPILE_MS = 1500;
const DEFAULT_MOBILE_MAX_GPU_COMPILE_MS = 1200;
const DEFAULT_GPU_SPEEDUP_MARGIN = 1.05;
const DEFAULT_MOBILE_MAX_THREADS = 6;
const DEFAULT_DESKTOP_MAX_THREADS = 16;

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

function parseCachedPayload(raw: unknown): CachedBackendPayload | null {
  if (typeof raw !== "object" || raw === null) return null;
  if (!("version" in raw) || raw.version !== 1) return null;
  if (!("backend" in raw) || (raw.backend !== "webgpu" && raw.backend !== "wasm")) return null;
  if (!("hadWebGpu" in raw) || typeof raw.hadWebGpu !== "boolean") return null;
  if (!("envSignature" in raw) || typeof raw.envSignature !== "string") return null;

  const gpuStepMs: unknown = "gpuStepMs" in raw ? raw.gpuStepMs : null;
  const gpuCompileMs: unknown = "gpuCompileMs" in raw ? raw.gpuCompileMs : null;
  const wasmStepMs: unknown = "wasmStepMs" in raw ? raw.wasmStepMs : null;

  const validGpuStep = gpuStepMs === null || isPositiveFinite(gpuStepMs);
  const validGpuCompile = gpuCompileMs === null || isNonNegativeFinite(gpuCompileMs);
  const validWasmStep = wasmStepMs === null || isPositiveFinite(wasmStepMs);
  if (!validGpuStep || !validGpuCompile || !validWasmStep) return null;

  if (raw.backend === "webgpu") {
    if (!isPositiveFinite(gpuStepMs) || !isNonNegativeFinite(gpuCompileMs)) return null;
  } else if (!isPositiveFinite(wasmStepMs)) {
    return null;
  }

  return {
    version: 1,
    backend: raw.backend,
    gpuStepMs: isPositiveFinite(gpuStepMs) ? gpuStepMs : null,
    gpuCompileMs: isNonNegativeFinite(gpuCompileMs) ? gpuCompileMs : null,
    wasmStepMs: isPositiveFinite(wasmStepMs) ? wasmStepMs : null,
    hadWebGpu: raw.hadWebGpu,
    envSignature: raw.envSignature,
  };
}

function toCachedPayload(
  decision: ComputeBackendDecision,
  hadWebGpu: boolean,
  envSignature: string,
): CachedBackendPayload {
  return {
    version: 1,
    backend: decision.backend,
    gpuStepMs: decision.gpuStepMs,
    gpuCompileMs: decision.gpuCompileMs,
    wasmStepMs: decision.wasmStepMs,
    hadWebGpu,
    envSignature,
  };
}

/**
 * Selects between WebGPU and Wasm SIMD execution based on live capability, shader compile
 * latency budget, step-time speedup margin, and optional persistent cache.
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
  const envSignature = detectEnvSignature(opts.adapterInfo);

  const persistDecision = async (decision: ComputeBackendDecision): Promise<ComputeBackendDecision> => {
    if (opts.cache && opts.cacheKey) {
      await opts.cache.set(
        opts.cacheKey,
        toCachedPayload(decision, opts.hasWebGpu, envSignature),
        opts.cacheTtlMs,
      );
    }
    return decision;
  };

  if (opts.cache && opts.cacheKey) {
    const cachedRaw = await opts.cache.get<unknown>(opts.cacheKey);
    const cached = parseCachedPayload(cachedRaw);
    if (cached && cached.envSignature === envSignature) {
      if (cached.backend === "webgpu") {
        if (
          opts.hasWebGpu &&
          cached.gpuStepMs !== null &&
          cached.gpuCompileMs !== null &&
          cached.gpuCompileMs <= maxGpuCompileMs
        ) {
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
        await opts.cache.delete(opts.cacheKey);
      } else if (cached.wasmStepMs !== null) {
        const gpuNewlyAvailable = !cached.hadWebGpu && opts.hasWebGpu && opts.probeGpu !== undefined;
        if (!gpuNewlyAvailable) {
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
  }

  if (!opts.hasWebGpu || !opts.probeGpu) {
    if (!opts.probeWasm) {
      throw new Error("selectComputeBackend: WebGPU is unavailable and no probeWasm was provided");
    }
    const wasmRes = await opts.probeWasm();
    if (!isPositiveFinite(wasmRes.stepMs)) {
      throw new RangeError(`selectComputeBackend: invalid Wasm stepMs (${wasmRes.stepMs})`);
    }
    return persistDecision({
      backend: "wasm",
      reason: "gpu-unavailable",
      gpuStepMs: null,
      gpuCompileMs: null,
      wasmStepMs: wasmRes.stepMs,
      wasmThreads,
      cached: false,
    });
  }

  let wasmStepMs: number | null = null;
  let wasmErr: unknown = null;
  if (opts.probeWasm) {
    try {
      const wasmRes = await opts.probeWasm();
      if (isPositiveFinite(wasmRes.stepMs)) {
        wasmStepMs = wasmRes.stepMs;
      } else {
        wasmErr = new RangeError(`Invalid Wasm stepMs (${wasmRes.stepMs})`);
      }
    } catch (err: unknown) {
      wasmErr = err;
    }
  }

  let gpuStepMs: number | null = null;
  let gpuCompileMs: number | null = null;
  let gpuErr: unknown = null;
  try {
    const gpuRes = await opts.probeGpu();
    const compileMs = gpuRes.compileMs ?? 0;
    if (isPositiveFinite(gpuRes.stepMs) && isNonNegativeFinite(compileMs)) {
      gpuStepMs = gpuRes.stepMs;
      gpuCompileMs = compileMs;
    } else {
      gpuErr = new RangeError(
        `Invalid GPU probe metrics (stepMs=${gpuRes.stepMs}, compileMs=${compileMs})`,
      );
    }
  } catch (err: unknown) {
    gpuErr = err;
  }

  if (gpuStepMs === null || gpuCompileMs === null) {
    if (wasmStepMs === null) {
      if (gpuErr instanceof Error) throw gpuErr;
      if (wasmErr instanceof Error) throw wasmErr;
      throw new Error("selectComputeBackend: both WebGPU and Wasm probes failed");
    }
    return persistDecision({
      backend: "wasm",
      reason: "gpu-failed",
      gpuStepMs: null,
      gpuCompileMs: null,
      wasmStepMs,
      wasmThreads,
      cached: false,
    });
  }

  if (wasmStepMs === null) {
    return persistDecision({
      backend: "webgpu",
      reason: "wasm-unavailable",
      gpuStepMs,
      gpuCompileMs,
      wasmStepMs: null,
      wasmThreads,
      cached: false,
    });
  }

  if (gpuCompileMs > maxGpuCompileMs) {
    return persistDecision({
      backend: "wasm",
      reason: "gpu-compile-timeout",
      gpuStepMs,
      gpuCompileMs,
      wasmStepMs,
      wasmThreads,
      cached: false,
    });
  }

  if (gpuStepMs * gpuSpeedupMargin < wasmStepMs) {
    return persistDecision({
      backend: "webgpu",
      reason: "faster",
      gpuStepMs,
      gpuCompileMs,
      wasmStepMs,
      wasmThreads,
      cached: false,
    });
  }

  return persistDecision({
    backend: "wasm",
    reason: "faster",
    gpuStepMs,
    gpuCompileMs,
    wasmStepMs,
    wasmThreads,
    cached: false,
  });
}
