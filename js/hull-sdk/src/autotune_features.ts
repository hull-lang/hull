// Discrete factored feature encoding and balanced Latin-Hypercube sampling for OnlineFactored.

import type { TuneAxis } from "./autotune_ridge";

const MAX_ONEHOT_PAIRWISE = 256;
const PAIRWISE_SCALE = 0.5;

export interface FeaturePlan {
  readonly numAxes: number;
  readonly dims: readonly number[];
  readonly strides: readonly number[];
  readonly mainOffsets: readonly number[];
  readonly useOneHotPairs: boolean;
  readonly pairOffsets: readonly number[];
  readonly featureCount: number;
}

export function buildFeaturePlan(axes: readonly TuneAxis[]): FeaturePlan {
  const numAxes = axes.length;
  const dims = axes.map((a) => a.values.length);
  const strides = new Array<number>(numAxes).fill(1);
  for (let a = numAxes - 2; a >= 0; a--) {
    strides[a] = (strides[a + 1] ?? 1) * (dims[a + 1] ?? 1);
  }
  const mainOffsets: number[] = [];
  let offset = 0;
  for (let a = 0; a < numAxes; a++) {
    mainOffsets.push(offset);
    offset += dims[a] ?? 0;
  }
  let rawPairs = 0;
  for (let a = 0; a < numAxes; a++) {
    for (let b = a + 1; b < numAxes; b++) rawPairs += (dims[a] ?? 0) * (dims[b] ?? 0);
  }
  const useOneHotPairs = rawPairs <= MAX_ONEHOT_PAIRWISE;
  const pairOffsets: number[] = [];
  for (let a = 0; a < numAxes; a++) {
    for (let b = a + 1; b < numAxes; b++) {
      pairOffsets.push(offset);
      offset += useOneHotPairs ? (dims[a] ?? 0) * (dims[b] ?? 0) : 1;
    }
  }
  return { numAxes, dims, strides, mainOffsets, useOneHotPairs, pairOffsets, featureCount: offset };
}

export function decodeCoords(index: number, plan: FeaturePlan): number[] {
  const coords = new Array<number>(plan.numAxes);
  let rem = index;
  for (let a = 0; a < plan.numAxes; a++) {
    const stride = plan.strides[a] ?? 1;
    coords[a] = Math.floor(rem / stride);
    rem %= stride;
  }
  return coords;
}

function visitFeatures(
  coords: readonly number[],
  plan: FeaturePlan,
  visit: (featIdx: number, val: number) => void,
): void {
  for (let a = 0; a < plan.numAxes; a++) visit((plan.mainOffsets[a] ?? 0) + (coords[a] ?? 0), 1);
  let pairIdx = 0;
  for (let a = 0; a < plan.numAxes; a++) {
    const ca = coords[a] ?? 0;
    const da = plan.dims[a] ?? 1;
    for (let b = a + 1; b < plan.numAxes; b++) {
      const cb = coords[b] ?? 0;
      const db = plan.dims[b] ?? 1;
      const base = plan.pairOffsets[pairIdx++] ?? 0;
      if (plan.useOneHotPairs) {
        visit(base + ca * db + cb, PAIRWISE_SCALE);
      } else {
        const na = da > 1 ? (2 * ca) / (da - 1) - 1 : 0;
        const nb = db > 1 ? (2 * cb) / (db - 1) - 1 : 0;
        visit(base, na * nb * PAIRWISE_SCALE);
      }
    }
  }
}

export function encodeFeatures(coords: readonly number[], plan: FeaturePlan): number[] {
  const vec = new Array<number>(plan.featureCount).fill(0);
  visitFeatures(coords, plan, (idx, val) => {
    vec[idx] = val;
  });
  return vec;
}

export function predictIndex(index: number, weights: Float64Array, plan: FeaturePlan): number {
  let score = 0;
  visitFeatures(decodeCoords(index, plan), plan, (idx, val) => {
    score += (weights[idx] ?? 0) * val;
  });
  return score;
}

export function sampleBalancedLhs(
  dims: readonly number[],
  strides: readonly number[],
  count: number,
  totalConfigs: number,
  exclude: ReadonlySet<number>,
  rng: () => number,
): number[] {
  const numAxes = dims.length;
  const schedules = dims.map((k) => {
    const col: number[] = [];
    while (col.length < count) {
      const perm = Array.from({ length: k }, (_, i) => i);
      for (let i = k - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        const tmp = perm[i] ?? 0;
        perm[i] = perm[j] ?? 0;
        perm[j] = tmp;
      }
      for (let i = 0; i < k && col.length < count; i++) col.push(perm[i] ?? 0);
    }
    return col;
  });
  const chosen: number[] = [];
  const seen = new Set<number>(exclude);
  for (let s = 0; s < count; s++) {
    let idx = 0;
    for (let a = 0; a < numAxes; a++) idx += (schedules[a]?.[s] ?? 0) * (strides[a] ?? 1);
    if (!seen.has(idx)) {
      seen.add(idx);
      chosen.push(idx);
    }
  }
  for (let tries = 0; chosen.length < count && seen.size < totalConfigs && tries < count * 8; tries++) {
    const idx = Math.floor(rng() * totalConfigs);
    if (!seen.has(idx)) {
      seen.add(idx);
      chosen.push(idx);
    }
  }
  return chosen;
}
