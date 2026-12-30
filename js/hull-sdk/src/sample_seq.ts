// Zero-dependency deterministic low-discrepancy sample sequences for temporal supersampling,
// sub-pixel anti-aliasing, thin-lens depth of field, and progressive Monte Carlo rendering.

/** Deterministic 32-bit integer hash (Murmur3 finalizer, bit-exact across JS/Wasm/WGSL). */
export function hashSeed32(x: number): number {
  let h = x >>> 0;
  h ^= h >>> 16;
  h = Math.imul(h, 0x85ebca6b) >>> 0;
  h ^= h >>> 13;
  h = Math.imul(h, 0xc2b2ae35) >>> 0;
  h ^= h >>> 16;
  return h >>> 0;
}

/** Radical inverse (Halton sequence) in the given prime base for finite non-negative sample index. */
export function halton(index: number, base: number): number {
  if (!Number.isFinite(index) || index < 0) {
    throw new RangeError(`Invalid Halton index: ${index} (expected finite number >= 0)`);
  }
  if (!Number.isInteger(base) || base < 2) {
    throw new RangeError(`Invalid Halton base: ${base} (expected integer >= 2)`);
  }
  let i = Math.floor(index);
  let f = 1;
  let r = 0;
  while (i > 0) {
    f /= base;
    r += f * (i % base);
    i = Math.floor(i / base);
  }
  return r;
}

// Plastic constant g (real root of x^3 = x + 1) for Roberts R2 low-discrepancy 2D sequence.
const R2_A1 = 0.7548776662466927;
const R2_A2 = 0.5698402909980532;

/** Returns a deterministic Roberts R2 quasi-random 2D point in [0, 1)^2 for finite sample `index`. */
export function r2Sequence(index: number, seed = 0): readonly [number, number] {
  if (!Number.isFinite(index) || index < 0) {
    throw new RangeError(`Invalid R2 sample index: ${index} (expected finite number >= 0)`);
  }
  const n = Math.floor(index) + 1;
  const s1 = (hashSeed32(seed ^ 0x9e3779b9) >>> 8) / 16777216;
  const s2 = (hashSeed32(seed ^ 0x85ebca6b) >>> 8) / 16777216;
  const x = (s1 + n * R2_A1) % 1;
  const y = (s2 + n * R2_A2) % 1;
  return [x < 0 ? x + 1 : x, y < 0 ? y + 1 : y];
}

/** Shirley-Chiu concentric mapping from [0, 1]^2 to the unit disk for physical thin-lens DoF sampling. */
export function concentricDiskSample(u1: number, u2: number): readonly [number, number] {
  const c1 = Number.isFinite(u1) ? Math.max(0, Math.min(1, u1)) : 0.5;
  const c2 = Number.isFinite(u2) ? Math.max(0, Math.min(1, u2)) : 0.5;
  const sx = 2 * c1 - 1;
  const sy = 2 * c2 - 1;
  if (sx === 0 && sy === 0) return [0, 0];
  let r: number;
  let theta: number;
  if (Math.abs(sx) > Math.abs(sy)) {
    r = sx;
    theta = (Math.PI * 0.25) * (sy / sx);
  } else {
    r = sy;
    theta = Math.PI * 0.5 - (Math.PI * 0.25) * (sx / sy);
  }
  return [r * Math.cos(theta), r * Math.sin(theta)];
}

/**
 * Computes a deterministic stratified shutter offset in `[0, shutter]` for sub-frame `subframeIndex`
 * of `subframeCount` within output frame `frameIndex` (180-degree shutter -> `shutter = 0.5`).
 */
export function stratifiedShutterOffset(
  frameIndex: number,
  subframeIndex: number,
  subframeCount: number,
  shutter = 0.5,
  jitter = true,
): number {
  if (!Number.isFinite(frameIndex) || !Number.isFinite(subframeIndex) || !Number.isFinite(subframeCount)) {
    throw new RangeError("stratifiedShutterOffset requires finite frame/subframe indices");
  }
  if (!Number.isFinite(shutter)) {
    throw new RangeError(`Invalid shutter value: ${shutter}`);
  }
  const count = Math.max(1, Math.floor(subframeCount));
  const idx = Math.max(0, Math.min(count - 1, Math.floor(subframeIndex)));
  const s = Math.max(0, Math.min(1, shutter));
  if (count === 1 || s === 0) return 0;
  const u = jitter
    ? (hashSeed32(((frameIndex + 1) * 73856093) ^ ((idx + 1) * 19349663)) >>> 8) / 16777216
    : 0.5;
  return ((idx + u) / count) * s;
}
