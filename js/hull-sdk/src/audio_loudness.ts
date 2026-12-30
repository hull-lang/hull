// Zero-dependency ITU-R BS.1770-4 / EBU R128 loudness meter, true-peak detector, and mastering normalizer.

export interface LoudnessMetrics {
  /** Gated integrated loudness in LUFS (returns -Infinity for digital silence). */
  readonly integratedLufs: number;
  /** Maximum 400 ms momentary loudness in LUFS (-Infinity for silence). */
  readonly maxMomentaryLufs: number;
  /** Maximum sample peak in dBFS (-Infinity for silence). */
  readonly samplePeakDb: number;
  /** 4x oversampled inter-sample true peak in dBTP (-Infinity for silence). */
  readonly truePeakDb: number;
  /** Count of finite samples exceeding |x| > 1.0. */
  readonly clippedSamples: number;
  /** Count of NaN or +/-Infinity samples. */
  readonly nonFiniteSamples: number;
  readonly durationSec: number;
  readonly frames: number;
  readonly channels: number;
  readonly sampleRate: number;
}

export interface LoudnessNormalizeOptions {
  /** Target integrated loudness in LUFS (default: -14.0). */
  readonly targetLufs?: number;
  /** True-peak ceiling in dBTP (default: -1.0). */
  readonly maxTruePeakDb?: number;
}

export interface LoudnessNormalizeResult {
  readonly samples: Float32Array;
  readonly gainDb: number;
  readonly before: LoudnessMetrics;
  readonly after: LoudnessMetrics;
}

interface BiquadCoeffs {
  readonly b0: number;
  readonly b1: number;
  readonly b2: number;
  readonly a1: number;
  readonly a2: number;
}

// ITU-R BS.1770-4 Table 1/2 exact coefficients at 48 kHz.
const K_STAGE1_48K: BiquadCoeffs = {
  b0: 1.53512485958697,
  b1: -2.69169618940638,
  b2: 1.19839281085285,
  a1: -1.69065929318241,
  a2: 0.73248077421585,
};

const K_STAGE2_48K: BiquadCoeffs = {
  b0: 1.0,
  b1: -2.0,
  b2: 1.0,
  a1: -1.99004745483398,
  a2: 0.99007225036621,
};

/** Computes BS.1770-4 K-weighting stage 1 (high-shelf) & stage 2 (RLB high-pass) biquads for sampleRate >= 4000 Hz. */
function computeKWeightingFilters(sampleRate: number): readonly [BiquadCoeffs, BiquadCoeffs] {
  if (sampleRate === 48000) {
    return [K_STAGE1_48K, K_STAGE2_48K];
  }
  const f0Shelf = 1681.974450955533;
  const gShelf = 3.999843853973347;
  const qShelf = 0.7071752369554196;
  const k1 = Math.tan((Math.PI * f0Shelf) / sampleRate);
  const vh = Math.pow(10, gShelf / 20);
  const vb = Math.pow(vh, 0.4996667741545416);
  const a01 = 1 + k1 / qShelf + k1 * k1;
  const stage1: BiquadCoeffs = {
    b0: (vh + (vb * k1) / qShelf + k1 * k1) / a01,
    b1: (2 * (k1 * k1 - vh)) / a01,
    b2: (vh - (vb * k1) / qShelf + k1 * k1) / a01,
    a1: (2 * (k1 * k1 - 1)) / a01,
    a2: (1 - k1 / qShelf + k1 * k1) / a01,
  };

  const f0Hp = 38.13547087602444;
  const qHp = 0.5003270373238773;
  const k2 = Math.tan((Math.PI * f0Hp) / sampleRate);
  const a02 = 1 + k2 / qHp + k2 * k2;
  const stage2: BiquadCoeffs = {
    b0: 1.0,
    b1: -2.0,
    b2: 1.0,
    a1: (2 * (k2 * k2 - 1)) / a02,
    a2: (1 - k2 / qHp + k2 * k2) / a02,
  };
  return [stage1, stage2];
}

// 4x oversampling 12-tap Blackman-windowed sinc polyphase FIR (exact unity DC gain per phase).
function buildSincPhase12(frac: number): Float64Array {
  const taps = 12;
  const coeffs = new Float64Array(taps);
  let sum = 0;
  for (let k = 0; k < taps; k += 1) {
    const x = k - 5 - frac;
    const sinc = Math.abs(x) < 1e-12 ? 1.0 : Math.sin(Math.PI * x) / (Math.PI * x);
    const u = (k + 0.5) / taps;
    const win = 0.42 - 0.5 * Math.cos(2 * Math.PI * u) + 0.08 * Math.cos(4 * Math.PI * u);
    const w = sinc * win;
    coeffs[k] = w;
    sum += w;
  }
  for (let k = 0; k < taps; k += 1) {
    coeffs[k] = (coeffs[k] ?? 0) / sum;
  }
  return coeffs;
}

const TP_PHASE1 = buildSincPhase12(0.25);
const TP_PHASE2 = buildSincPhase12(0.5);
const TP_PHASE3 = buildSincPhase12(0.75);

function evalPolyphase12(ring: Float64Array, head: number, coeffs: Float64Array): number {
  let acc = 0;
  for (let k = 0; k < 12; k += 1) {
    acc += (ring[(head - k + 12) % 12] ?? 0) * (coeffs[k] ?? 0);
  }
  return acc;
}

function linearToDb(v: number): number {
  return v > 0 ? 20 * Math.log10(v) : Number.NEGATIVE_INFINITY;
}

const SURROUND_GAIN = 1.4125375446227544; // +1.5 dB per ITU-R BS.1770-4

/**
 * Standard ITU-R BS.1770-4 channel weights:
 * - 1..4 ch: 1.0 (mono/stereo/LCR/quad)
 * - 5 ch (5.0: L, R, C, Ls, Rs): ch 3,4 = +1.5 dB
 * - 6 ch (5.1: L, R, C, LFE, Ls, Rs): ch 3 = 0 (LFE), ch 4,5 = +1.5 dB
 */
function channelWeight(ch: number, channels: number): number {
  if (channels === 5) {
    return ch === 3 || ch === 4 ? SURROUND_GAIN : 1.0;
  }
  if (channels === 6) {
    if (ch === 3) return 0.0;
    if (ch === 4 || ch === 5) return SURROUND_GAIN;
    return 1.0;
  }
  return 1.0;
}

/** Measures ITU-R BS.1770-4 integrated loudness, momentary max, sample peak, 4x true peak, and clipping. */
export function measureLoudnessBs1770(
  samples: Float32Array,
  channels: number,
  sampleRate: number,
): LoudnessMetrics {
  if (!Number.isInteger(channels) || channels <= 0 || channels > 6) {
    throw new RangeError(`Invalid channels: ${channels} (supported BS.1770-4 layouts: 1..6 channels)`);
  }
  if (!Number.isInteger(sampleRate) || sampleRate < 4000) {
    throw new RangeError(`Invalid sampleRate: ${sampleRate} (must be integer >= 4000 Hz for BS.1770-4 K-weighting)`);
  }
  if (samples.length % channels !== 0) {
    throw new RangeError(`Sample length (${samples.length}) not divisible by channels (${channels})`);
  }

  const frames = samples.length / channels;
  const durationSec = frames / sampleRate;
  if (frames === 0) {
    return {
      integratedLufs: Number.NEGATIVE_INFINITY,
      maxMomentaryLufs: Number.NEGATIVE_INFINITY,
      samplePeakDb: Number.NEGATIVE_INFINITY,
      truePeakDb: Number.NEGATIVE_INFINITY,
      clippedSamples: 0,
      nonFiniteSamples: 0,
      durationSec: 0,
      frames: 0,
      channels,
      sampleRate,
    };
  }

  const [s1, s2] = computeKWeightingFilters(sampleRate);
  const blockFrames = Math.max(1, Math.round(sampleRate * 0.4));
  const hopFrames = Math.max(1, Math.round(sampleRate * 0.1));

  const frameEnergy = new Float64Array(frames);
  let samplePeak = 0;
  let truePeak = 0;
  let clippedSamples = 0;
  let nonFiniteSamples = 0;

  for (let ch = 0; ch < channels; ch += 1) {
    const g = channelWeight(ch, channels);
    let x11 = 0, x12 = 0, y11 = 0, y12 = 0;
    let x21 = 0, x22 = 0, y21 = 0, y22 = 0;
    const tpRing = new Float64Array(12);
    let tpHead = 11;

    for (let f = 0; f < frames; f += 1) {
      const raw = samples[f * channels + ch] ?? 0;
      let v = raw;
      if (!Number.isFinite(raw)) {
        nonFiniteSamples += 1;
        v = 0;
      } else {
        const av = Math.abs(raw);
        if (av > 1.0) clippedSamples += 1;
        if (av > samplePeak) samplePeak = av;
        if (av > truePeak) truePeak = av;
      }

      // 4x polyphase FIR inter-sample true peak with zero-extended leading boundary
      tpHead = (tpHead + 1) % 12;
      tpRing[tpHead] = v;
      const i1 = Math.abs(evalPolyphase12(tpRing, tpHead, TP_PHASE1));
      const i2 = Math.abs(evalPolyphase12(tpRing, tpHead, TP_PHASE2));
      const i3 = Math.abs(evalPolyphase12(tpRing, tpHead, TP_PHASE3));
      if (i1 > truePeak) truePeak = i1;
      if (i2 > truePeak) truePeak = i2;
      if (i3 > truePeak) truePeak = i3;

      // Stage 1 high-shelf
      const y1 = s1.b0 * v + s1.b1 * x11 + s1.b2 * x12 - s1.a1 * y11 - s1.a2 * y12;
      x12 = x11; x11 = v; y12 = y11; y11 = y1;
      // Stage 2 RLB high-pass
      const y2 = s2.b0 * y1 + s2.b1 * x21 + s2.b2 * x22 - s2.a1 * y21 - s2.a2 * y22;
      x22 = x21; x21 = y1; y22 = y21; y21 = y2;

      if (g > 0) {
        frameEnergy[f] = (frameEnergy[f] ?? 0) + g * y2 * y2;
      }
    }

    // Flush trailing 11-sample FIR delay line with zero extension so end-of-clip transients are measured symmetrically.
    for (let pad = 0; pad < 11; pad += 1) {
      tpHead = (tpHead + 1) % 12;
      tpRing[tpHead] = 0;
      const i1 = Math.abs(evalPolyphase12(tpRing, tpHead, TP_PHASE1));
      const i2 = Math.abs(evalPolyphase12(tpRing, tpHead, TP_PHASE2));
      const i3 = Math.abs(evalPolyphase12(tpRing, tpHead, TP_PHASE3));
      if (i1 > truePeak) truePeak = i1;
      if (i2 > truePeak) truePeak = i2;
      if (i3 > truePeak) truePeak = i3;
    }
  }

  const prefix = new Float64Array(frames + 1);
  for (let f = 0; f < frames; f += 1) {
    prefix[f + 1] = (prefix[f] ?? 0) + (frameEnergy[f] ?? 0);
  }

  const blockMeans: number[] = [];
  if (frames < blockFrames) {
    const mean = (prefix[frames] ?? 0) / frames;
    if (mean > 0) blockMeans.push(mean);
  } else {
    for (let start = 0; start + blockFrames <= frames; start += hopFrames) {
      const mean = ((prefix[start + blockFrames] ?? 0) - (prefix[start] ?? 0)) / blockFrames;
      blockMeans.push(mean);
    }
  }

  let maxBlock = 0;
  const absThreshEnergy = Math.pow(10, (-70 + 0.691) / 10);
  let absSum = 0;
  let absCount = 0;
  for (let i = 0; i < blockMeans.length; i += 1) {
    const m = blockMeans[i] ?? 0;
    if (m > maxBlock) maxBlock = m;
    if (m > absThreshEnergy) {
      absSum += m;
      absCount += 1;
    }
  }

  const maxMomentaryLufs = maxBlock > 0 ? -0.691 + 10 * Math.log10(maxBlock) : Number.NEGATIVE_INFINITY;
  let integratedLufs = Number.NEGATIVE_INFINITY;
  if (absCount > 0) {
    const ungatedLufs = -0.691 + 10 * Math.log10(absSum / absCount);
    const relThreshEnergy = Math.pow(10, (ungatedLufs - 10 + 0.691) / 10);
    let relSum = 0;
    let relCount = 0;
    for (let i = 0; i < blockMeans.length; i += 1) {
      const m = blockMeans[i] ?? 0;
      if (m > absThreshEnergy && m > relThreshEnergy) {
        relSum += m;
        relCount += 1;
      }
    }
    if (relCount > 0) {
      integratedLufs = -0.691 + 10 * Math.log10(relSum / relCount);
    }
  }

  return {
    integratedLufs,
    maxMomentaryLufs,
    samplePeakDb: linearToDb(samplePeak),
    truePeakDb: linearToDb(truePeak),
    clippedSamples,
    nonFiniteSamples,
    durationSec,
    frames,
    channels,
    sampleRate,
  };
}

/** Normalizes interleaved audio to a target LUFS with a smooth true-peak ceiling limiter (never mutates input). */
export function normalizeAudioLoudness(
  samples: Float32Array,
  channels: number,
  sampleRate: number,
  opts: LoudnessNormalizeOptions = {},
): LoudnessNormalizeResult {
  const targetLufs = opts.targetLufs ?? -14.0;
  const maxTruePeakDb = opts.maxTruePeakDb ?? -1.0;
  if (!Number.isFinite(targetLufs)) {
    throw new RangeError(`Invalid targetLufs: ${targetLufs}`);
  }
  if (!Number.isFinite(maxTruePeakDb)) {
    throw new RangeError(`Invalid maxTruePeakDb: ${maxTruePeakDb}`);
  }

  const before = measureLoudnessBs1770(samples, channels, sampleRate);
  const out = new Float32Array(samples.length);
  const desiredGainDb = Number.isFinite(before.integratedLufs) ? targetLufs - before.integratedLufs : 0;
  const gainLin = Math.pow(10, desiredGainDb / 20);
  const ceilingLin = Math.pow(10, maxTruePeakDb / 20);
  const knee = ceilingLin * 0.85;
  const headroom = Math.max(1e-6, ceilingLin - knee);

  // Always sanitize non-finite values and enforce peak protection even when gated loudness is undefined.
  for (let i = 0; i < samples.length; i += 1) {
    const raw = samples[i] ?? 0;
    const x = (Number.isFinite(raw) ? raw : 0) * gainLin;
    const ax = Math.abs(x);
    if (ax <= knee) {
      out[i] = x;
    } else {
      const over = (ax - knee) / headroom;
      const limited = knee + headroom * Math.tanh(over);
      out[i] = x < 0 ? -limited : limited;
    }
  }

  let after = measureLoudnessBs1770(out, channels, sampleRate);
  let appliedGainDb = desiredGainDb;
  if (Number.isFinite(after.truePeakDb) && after.truePeakDb > maxTruePeakDb) {
    const trimDb = maxTruePeakDb - after.truePeakDb - 0.02;
    const trimLin = Math.pow(10, trimDb / 20);
    for (let i = 0; i < out.length; i += 1) {
      out[i] = (out[i] ?? 0) * trimLin;
    }
    appliedGainDb += trimDb;
    after = measureLoudnessBs1770(out, channels, sampleRate);
  }

  return { samples: out, gainDb: appliedGainDb, before, after };
}
