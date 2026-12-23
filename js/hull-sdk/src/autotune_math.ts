// Regularized Gauss-Jordan ridge solver, LHS sampler, and adaptive timer utilities.

const MAX_ADAPTIVE_ITERS = 4_194_304;

export function defaultNow(): number {
  return typeof performance !== "undefined" ? performance.now() : Date.now();
}

export function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4_294_967_296;
  };
}

export function robustMedian(samples: readonly number[]): number {
  const valid = samples.filter((v) => Number.isFinite(v) && v > 0);
  if (valid.length === 0) return Infinity;
  let floor = Infinity;
  for (const v of valid) {
    if (v < floor) floor = v;
  }
  const filtered = valid.filter((v) => v <= floor * 3);
  const kept = (filtered.length > 0 ? filtered : valid).sort((a, b) => a - b);
  const mid = kept.length >> 1;
  return kept.length % 2 === 1
    ? (kept[mid] ?? floor)
    : ((kept[mid - 1] ?? floor) + (kept[mid] ?? floor)) * 0.5;
}

export function yieldToMainThread(): Promise<void> {
  if (typeof MessageChannel !== "undefined") {
    return new Promise((resolve) => {
      const ch = new MessageChannel();
      ch.port1.onmessage = () => {
        ch.port1.close();
        ch.port2.close();
        resolve();
      };
      ch.port2.postMessage(0);
    });
  }
  return new Promise((resolve) => setTimeout(resolve, 0));
}

function solveGaussJordan(mat: Float64Array, rhs: Float64Array, dim: number): Float64Array | null {
  const a = mat.slice();
  const b = rhs.slice();
  for (let col = 0; col < dim; col++) {
    let pivotRow = col;
    let maxAbs = Math.abs(a[col * dim + col] ?? 0);
    for (let r = col + 1; r < dim; r++) {
      const v = Math.abs(a[r * dim + col] ?? 0);
      if (v > maxAbs) {
        maxAbs = v;
        pivotRow = r;
      }
    }
    if (!Number.isFinite(maxAbs) || maxAbs < 1e-12) return null;
    if (pivotRow !== col) {
      const cOff = col * dim;
      const pOff = pivotRow * dim;
      for (let j = col; j < dim; j++) {
        const tmp = a[cOff + j] ?? 0;
        a[cOff + j] = a[pOff + j] ?? 0;
        a[pOff + j] = tmp;
      }
      const tb = b[col] ?? 0;
      b[col] = b[pivotRow] ?? 0;
      b[pivotRow] = tb;
    }
    const cOff = col * dim;
    const invPivot = 1 / (a[cOff + col] ?? 1);
    for (let j = col; j < dim; j++) a[cOff + j] = (a[cOff + j] ?? 0) * invPivot;
    b[col] = (b[col] ?? 0) * invPivot;

    for (let r = 0; r < dim; r++) {
      if (r === col) continue;
      const rOff = r * dim;
      const factor = a[rOff + col] ?? 0;
      if (factor === 0) continue;
      a[rOff + col] = 0;
      for (let j = col + 1; j < dim; j++) {
        a[rOff + j] = (a[rOff + j] ?? 0) - factor * (a[cOff + j] ?? 0);
      }
      b[r] = (b[r] ?? 0) - factor * (b[col] ?? 0);
    }
  }
  for (let i = 0; i < dim; i++) {
    if (!Number.isFinite(b[i] ?? NaN)) return null;
  }
  return b;
}

/**
 * Closed-form regularized Ridge solver `(X^T X + lambda * I) w = X^T y` using
 * partial-pivoting Gauss-Jordan elimination (and dual Woodbury form when `n < p`).
 * Handles singular / rank-deficient inputs cleanly without producing `NaN` or `Infinity`.
 */
export function fitRidge(
  X: readonly (readonly number[])[],
  y: readonly number[],
  lambda = 1e-3,
): Float64Array {
  if (X.length !== y.length) {
    throw new RangeError(`fitRidge: X.length (${X.length}) !== y.length (${y.length})`);
  }
  const nRaw = X.length;
  if (nRaw === 0) return new Float64Array(0);
  const p = X[0]?.length ?? 0;
  if (p === 0) return new Float64Array(0);

  const validRows: (readonly number[])[] = [];
  const validY: number[] = [];
  for (let i = 0; i < nRaw; i++) {
    const row = X[i];
    const yi = y[i];
    if (!row || row.length !== p) {
      throw new RangeError(`fitRidge: row ${i} length mismatch (expected ${p})`);
    }
    if (yi === undefined || !Number.isFinite(yi)) continue;
    let finite = true;
    for (let j = 0; j < p; j++) {
      if (!Number.isFinite(row[j] ?? NaN)) {
        finite = false;
        break;
      }
    }
    if (finite) {
      validRows.push(row);
      validY.push(yi);
    }
  }

  const n = validRows.length;
  if (n === 0) return new Float64Array(p);
  const reg = Number.isFinite(lambda) && lambda > 0 ? lambda : 0;

  if (n < p && reg > 0) {
    const kMat = new Float64Array(n * n);
    const yVec = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const ri = validRows[i];
      yVec[i] = validY[i] ?? 0;
      if (!ri) continue;
      for (let j = i; j < n; j++) {
        const rj = validRows[j];
        if (!rj) continue;
        let dot = 0;
        for (let k = 0; k < p; k++) dot += (ri[k] ?? 0) * (rj[k] ?? 0);
        const val = i === j ? dot + reg : dot;
        kMat[i * n + j] = val;
        kMat[j * n + i] = val;
      }
    }
    const alpha = solveGaussJordan(kMat, yVec, n);
    if (alpha) {
      const w = new Float64Array(p);
      for (let i = 0; i < n; i++) {
        const ai = alpha[i] ?? 0;
        const ri = validRows[i];
        if (!ri) continue;
        for (let j = 0; j < p; j++) w[j] = (w[j] ?? 0) + ai * (ri[j] ?? 0);
      }
      for (let j = 0; j < p; j++) {
        if (!Number.isFinite(w[j] ?? NaN)) w[j] = 0;
      }
      return w;
    }
  }

  const xtx = new Float64Array(p * p);
  const xty = new Float64Array(p);
  for (let i = 0; i < n; i++) {
    const ri = validRows[i];
    const yi = validY[i] ?? 0;
    if (!ri) continue;
    for (let j = 0; j < p; j++) {
      const xij = ri[j] ?? 0;
      xty[j] = (xty[j] ?? 0) + xij * yi;
      for (let k = j; k < p; k++) {
        const val = (xtx[j * p + k] ?? 0) + xij * (ri[k] ?? 0);
        xtx[j * p + k] = val;
        xtx[k * p + j] = val;
      }
    }
  }

  let maxDiag = 0;
  for (let j = 0; j < p; j++) {
    const d = (xtx[j * p + j] ?? 0) + reg;
    xtx[j * p + j] = d;
    if (d > maxDiag) maxDiag = d;
  }

  let sol = solveGaussJordan(xtx, xty, p);
  if (!sol) {
    const jitter = Math.max(1e-9, maxDiag * 1e-7);
    for (let j = 0; j < p; j++) xtx[j * p + j] = (xtx[j * p + j] ?? 0) + jitter;
    sol = solveGaussJordan(xtx, xty, p);
  }
  if (!sol) return new Float64Array(p);
  for (let j = 0; j < p; j++) {
    if (!Number.isFinite(sol[j] ?? NaN)) sol[j] = 0;
  }
  return sol;
}

/** Measures the runtime `performance.now()` quantization step in microseconds. */
export function detectTimerResolutionUs(
  sampleMs = 8,
  now: () => number = defaultNow,
): number {
  const limitMs = Math.max(0.5, sampleMs);
  const start = now();
  let prev = start;
  let minDeltaMs = Infinity;
  let ticks = 0;
  for (let spin = 0; spin < 2_000_000 && ticks < 32; spin++) {
    const cur = now();
    const dt = cur - prev;
    if (dt > 0) {
      if (dt < minDeltaMs) minDeltaMs = dt;
      ticks += 1;
    }
    prev = cur;
    if (cur - start >= limitMs) break;
  }
  return Number.isFinite(minDeltaMs) ? Math.max(0.1, minDeltaMs * 1000) : 100;
}

/** Measures `fn()` per-invocation duration in ms, scaling iterations to beat timer quantization. */
export function measureAdaptiveMs(
  fn: () => void,
  targetMs = 4,
  warmup = 1,
  now: () => number = defaultNow,
): number {
  for (let i = 0; i < warmup; i++) fn();
  const goalMs = Math.max(0.05, targetMs);
  let iters = 1;
  while (true) {
    const t0 = now();
    for (let i = 0; i < iters; i++) fn();
    const dt = now() - t0;
    if (dt >= goalMs * 0.85 || iters >= MAX_ADAPTIVE_ITERS) {
      return dt > 0 ? dt / iters : 0;
    }
    const next =
      dt <= 0
        ? iters * 4
        : Math.max(
            dt < goalMs * 0.4 ? iters * 2 : iters + 1,
            Math.ceil(iters * (goalMs / dt) * 1.15),
          );
    iters = Math.min(MAX_ADAPTIVE_ITERS, next);
  }
}
