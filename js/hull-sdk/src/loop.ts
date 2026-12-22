// Fixed-timestep 120 Hz invariant simulation loop with zero-allocation rolling telemetry.

export interface FixedStepRenderFrame {
  /** Number of fixed simulation ticks executed this frame. */
  readonly stepsRan: number;
  /** Interpolation fraction in `[0, 1]` between the previous and next fixed tick. */
  readonly alpha: number;
  /** Fixed simulation timestep in seconds (`1 / hz`). */
  readonly dt: number;
  /** Total elapsed simulation time in seconds. */
  readonly elapsed: number;
}

export interface FixedStepPerfStats {
  readonly samples: number;
  readonly totalFrames: number;
  readonly p50Ms: number;
  readonly p95Ms: number;
  readonly p99Ms: number;
  readonly maxMs: number;
  readonly wasmP50Ms: number;
  readonly droppedFrames: number;
  readonly substepClamps: number;
  readonly earlyP50Ms: number;
  readonly driftRatio: number;
  readonly targetMs: number;
}

export interface FixedStepLoopOptions {
  /** Fixed simulation tick rate in Hz (default: 60). */
  readonly hz?: number;
  /** Maximum simulation substeps per visual frame to prevent spiral-of-death (default: 4). */
  readonly maxSubsteps?: number;
  /** Target FPS when window is unfocused (default: 0, disabled). Hidden tabs always pause (0 FPS). */
  readonly idleFps?: number;
  /** Frame budget in milliseconds (default: `1000 / 120`). Overrides `targetFps`. */
  readonly targetMs?: number;
  /** Convenience target FPS used when `targetMs` is omitted (default: 120). */
  readonly targetFps?: number;
  /** Deterministic fixed-dt simulation step callback. */
  readonly step: (dt: number) => void;
  /**
   * Render callback invoked after stepping; gate GPU uploads on `frame.stepsRan > 0`.
   * Note: the `frame` object is reused across calls to keep the hot loop allocation-free.
   */
  readonly render?: (frame: FixedStepRenderFrame) => void;
  /** Invoked (throttled to at most once per 60 frames) on p95 budget, drift > 1.2x, or substep clamp. */
  readonly onBudgetViolation?: (stats: FixedStepPerfStats) => void;
}

export interface FixedStepLoopHandle {
  readonly running: boolean;
  start(): void;
  stop(): void;
  dispose(): void;
  advance(nowMs: number): number;
  getPerfStats(): FixedStepPerfStats;
  resetPerfStats(): void;
}

const PERF_RING_CAP = 120;
const PERF_EARLY_START = 60;
const PERF_EARLY_LEN = 60;

/**
 * Creates a fixed-timestep loop invariant across 30/60/120 Hz displays with
 * zero-allocation `Float32Array(120)` rolling frame & Wasm step telemetry.
 */
export function createFixedStepLoop(opts: FixedStepLoopOptions): FixedStepLoopHandle {
  const hz = Math.max(1, opts.hz ?? 60);
  const fixedDt = 1 / hz;
  const maxSubsteps = Math.max(1, opts.maxSubsteps ?? 4);
  const idleIntervalMs = opts.idleFps && opts.idleFps > 0 ? 1000 / opts.idleFps : 0;
  const targetMs =
    opts.targetMs && opts.targetMs > 0
      ? opts.targetMs
      : opts.targetFps && opts.targetFps > 0
        ? 1000 / opts.targetFps
        : 1000 / 120;

  const stepFn = opts.step;
  const renderFn = opts.render;
  const onBudgetViolation = opts.onBudgetViolation;

  const hist = new Float32Array(PERF_RING_CAP);
  const wasmHist = new Float32Array(PERF_RING_CAP);
  const scratch = new Float32Array(PERF_RING_CAP);

  let head = 0;
  let count = 0;
  let totalFrames = 0;
  let droppedFrames = 0;
  let substepClamps = 0;
  let earlyP50Ms = 0;
  let lastWarnFrame = -60;
  let lastWarnClamps = 0;
  let wasHidden = false;

  let active = false;
  let disposed = false;
  let rafId = 0;
  let lastNow = 0;
  let lastRender = 0;
  let accum = 0;
  let elapsed = 0;
  let focused = typeof document === "undefined" ? true : document.hasFocus();

  // Reused frame payload to keep hot advance() calls zero-allocation.
  const framePayload = {
    stepsRan: 0,
    alpha: 0,
    dt: fixedDt,
    elapsed: 0,
  };

  const sortRange = (src: Float32Array, start: number, len: number): void => {
    for (let i = 0; i < len; i++) {
      scratch[i] = src[start + i] ?? 0;
    }
    scratch.subarray(0, len).sort();
  };

  const quantile = (len: number, p: number): number => {
    if (len <= 0) return 0;
    const idx = Math.min(len - 1, Math.max(0, Math.ceil(len * p) - 1));
    return scratch[idx] ?? 0;
  };

  const getPerfStats = (): FixedStepPerfStats => {
    const n = count;
    let p50Ms = 0;
    let p95Ms = 0;
    let p99Ms = 0;
    let maxMs = 0;
    let wasmP50Ms = 0;

    if (n > 0) {
      sortRange(hist, 0, n);
      p50Ms = quantile(n, 0.5);
      p95Ms = quantile(n, 0.95);
      p99Ms = quantile(n, 0.99);
      maxMs = scratch[n - 1] ?? 0;

      sortRange(wasmHist, 0, n);
      wasmP50Ms = quantile(n, 0.5);
    }

    const driftRatio = earlyP50Ms > 0 ? p50Ms / earlyP50Ms : 1;

    return {
      samples: n,
      totalFrames,
      p50Ms,
      p95Ms,
      p99Ms,
      maxMs,
      wasmP50Ms,
      droppedFrames,
      substepClamps,
      earlyP50Ms,
      driftRatio,
      targetMs,
    };
  };

  const resetPerfStats = (): void => {
    head = 0;
    count = 0;
    totalFrames = 0;
    droppedFrames = 0;
    substepClamps = 0;
    earlyP50Ms = 0;
    lastWarnFrame = -60;
    lastWarnClamps = 0;
    hist.fill(0);
    wasmHist.fill(0);
  };

  const onFocus = (): void => {
    focused = true;
    lastNow = performance.now();
  };

  const onBlur = (): void => {
    focused = false;
  };

  const onVisibility = (): void => {
    if (typeof document !== "undefined" && !document.hidden) {
      wasHidden = true;
      lastNow = performance.now();
      accum = 0;
    }
  };

  const advance = (nowMs: number): number => {
    if (disposed) return 0;

    const prevNow = lastNow;
    const deltaMs = prevNow > 0 ? nowMs - prevNow : -1;
    const rawDt = prevNow > 0 ? Math.min(Math.max(0, deltaMs * 0.001), 0.1) : fixedDt;
    lastNow = nowMs;
    accum += rawDt;

    let stepsRan = 0;
    const t0 = performance.now();
    while (!disposed && accum >= fixedDt && stepsRan < maxSubsteps) {
      stepFn(fixedDt);
      accum -= fixedDt;
      elapsed += fixedDt;
      stepsRan += 1;
    }
    const wasmMs = performance.now() - t0;
    if (disposed) return stepsRan;

    let clamped = false;
    if (stepsRan === maxSubsteps && accum > fixedDt) {
      accum = fixedDt;
      clamped = true;
      substepClamps += 1;
    }

    if (wasHidden) {
      wasHidden = false;
    } else if (prevNow > 0) {
      const rawDtMs = Math.max(0, deltaMs);
      hist[head] = rawDtMs;
      wasmHist[head] = wasmMs;
      head = (head + 1) % PERF_RING_CAP;
      if (count < PERF_RING_CAP) count += 1;
      totalFrames += 1;
      if (rawDtMs > targetMs) droppedFrames += 1;

      if (totalFrames === PERF_RING_CAP && earlyP50Ms === 0) {
        sortRange(hist, PERF_EARLY_START, PERF_EARLY_LEN);
        earlyP50Ms = quantile(PERF_EARLY_LEN, 0.5);
      }

      if (
        onBudgetViolation &&
        ((totalFrames >= 60 && totalFrames % 60 === 0) || clamped) &&
        totalFrames - lastWarnFrame >= 60
      ) {
        const st = getPerfStats();
        if (st.p95Ms > targetMs || st.driftRatio > 1.2 || substepClamps > lastWarnClamps) {
          lastWarnFrame = totalFrames;
          lastWarnClamps = substepClamps;
          onBudgetViolation(st);
        }
      }
    }

    if (renderFn && !disposed) {
      framePayload.stepsRan = stepsRan;
      framePayload.alpha = accum / fixedDt;
      framePayload.elapsed = elapsed;
      renderFn(framePayload);
    }

    return stepsRan;
  };

  const tick = (nowMs: number): void => {
    if (!active || disposed) return;
    rafId = requestAnimationFrame(tick);

    if (typeof document !== "undefined" && document.hidden) {
      wasHidden = true;
      lastNow = nowMs;
      return;
    }
    if (!focused && idleIntervalMs > 0 && nowMs - lastRender < idleIntervalMs) {
      return;
    }

    lastRender = nowMs;
    advance(nowMs);
  };

  const stop = (): void => {
    if (!active) return;
    active = false;
    if (rafId) {
      cancelAnimationFrame(rafId);
      rafId = 0;
    }
    if (typeof window !== "undefined") {
      window.removeEventListener("focus", onFocus);
      window.removeEventListener("blur", onBlur);
    }
    if (typeof document !== "undefined") {
      document.removeEventListener("visibilitychange", onVisibility);
    }
  };

  const start = (): void => {
    if (active || disposed) return;
    active = true;
    lastNow = performance.now();
    lastRender = 0;
    accum = 0;
    wasHidden = false;
    if (typeof window !== "undefined") {
      window.addEventListener("focus", onFocus);
      window.addEventListener("blur", onBlur);
    }
    if (typeof document !== "undefined") {
      document.addEventListener("visibilitychange", onVisibility);
    }
    rafId = requestAnimationFrame(tick);
  };

  const dispose = (): void => {
    if (disposed) return;
    disposed = true;
    stop();
  };

  return {
    get running() {
      return active;
    },
    start,
    stop,
    dispose,
    advance,
    getPerfStats,
    resetPerfStats,
  };
}
