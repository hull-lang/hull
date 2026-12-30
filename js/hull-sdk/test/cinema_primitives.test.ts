import { describe, expect, it } from "bun:test";
import {
  agxTonemapLinear,
  agxTonemapSrgb,
  concentricDiskSample,
  decodeWav,
  encodeWavFloat32,
  encodeWavPcm16,
  encodeWavPcm24,
  float16ToFloat32,
  halton,
  hashSeed32,
  linearToSrgb,
  measureLoudnessBs1770,
  normalizeAudioLoudness,
  r2Sequence,
  srgbToLinear,
  stratifiedShutterOffset,
} from "../src/index";

describe("WAV PCM/Float32 codec", () => {
  it("round-trips PCM16, PCM24, and IEEE float32 stereo WAV buffers deterministically", () => {
    const src = new Float32Array([0, 0.25, -0.5, 0.75, -0.999, 0.999, 0.123456, -0.654321]);
    const w16 = encodeWavPcm16(src, { sampleRate: 48000, channels: 2 });
    const d16 = decodeWav(w16);
    expect(d16.format).toBe("pcm16");
    expect(d16.bitDepth).toBe(16);
    expect(d16.sampleRate).toBe(48000);
    expect(d16.channels).toBe(2);
    expect(d16.frames).toBe(4);
    for (let i = 0; i < src.length; i += 1) {
      expect(Math.abs((d16.samples[i] ?? 0) - (src[i] ?? 0))).toBeLessThan(1e-4);
    }

    const w24 = encodeWavPcm24(src, { sampleRate: 48000, channels: 2 });
    const d24 = decodeWav(w24);
    expect(d24.format).toBe("pcm24");
    expect(d24.bitDepth).toBe(24);
    for (let i = 0; i < src.length; i += 1) {
      expect(Math.abs((d24.samples[i] ?? 0) - (src[i] ?? 0))).toBeLessThan(1e-6);
    }

    const w32 = encodeWavFloat32(src, { sampleRate: 48000, channels: 2 });
    const d32 = decodeWav(w32);
    expect(d32.format).toBe("float32");
    expect(d32.bitDepth).toBe(32);
    expect(Array.from(d32.samples)).toEqual(Array.from(src));
  });

  it("skips unknown RIFF chunks before data and fails closed on corrupt WAV headers", () => {
    const base = encodeWavPcm16(new Float32Array([0.5, -0.5]), { sampleRate: 48000, channels: 1 });
    // Insert an 8-byte JUNK chunk (16 bytes total) between fmt (offset 36) and data.
    const withJunk = new Uint8Array(base.byteLength + 16);
    withJunk.set(base.subarray(0, 36), 0);
    withJunk.set([0x4a, 0x55, 0x4e, 0x4b, 8, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8], 36);
    withJunk.set(base.subarray(36), 52);
    new DataView(withJunk.buffer).setUint32(4, withJunk.byteLength - 8, true);

    const decoded = decodeWav(withJunk);
    expect(decoded.frames).toBe(2);
    expect(Math.abs((decoded.samples[0] ?? 0) - 0.5)).toBeLessThan(1e-4);

    expect(() => decodeWav(new Uint8Array(10))).toThrow();
    expect(() => encodeWavPcm16(new Float32Array([0.1, 0.2, 0.3]), { sampleRate: 48000, channels: 2 })).toThrow();
  });
});

describe("ITU-R BS.1770-4 loudness & true-peak mastering", () => {
  it("matches BS.1770-4 997 Hz calibration reference and detects inter-sample true peaks", () => {
    const sr = 48000;
    const frames = sr * 2;
    const stereo = new Float32Array(frames * 2);
    // 997 Hz full-scale (0 dBFS) sine on both L and R -> ~0.00 LUFS per ITU-R BS.1770-4
    for (let i = 0; i < frames; i += 1) {
      const s = Math.sin((2 * Math.PI * 997 * i) / sr);
      stereo[i * 2] = s;
      stereo[i * 2 + 1] = s;
    }
    const m = measureLoudnessBs1770(stereo, 2, sr);
    expect(Math.abs(m.integratedLufs - 0.0)).toBeLessThan(0.15);
    expect(Math.abs(m.samplePeakDb - 0.0)).toBeLessThan(0.05);
    expect(m.clippedSamples).toBe(0);
    expect(m.nonFiniteSamples).toBe(0);

    // 44.1 kHz analytic filter derivation agrees within 0.15 LU
    const sr44 = 44100;
    const stereo44 = new Float32Array(sr44 * 2 * 2);
    for (let i = 0; i < sr44 * 2; i += 1) {
      const s = Math.sin((2 * Math.PI * 997 * i) / sr44);
      stereo44[i * 2] = s;
      stereo44[i * 2 + 1] = s;
    }
    const m44 = measureLoudnessBs1770(stereo44, 2, sr44);
    expect(Math.abs(m44.integratedLufs - 0.0)).toBeLessThan(0.15);

    // fs/4 sine sampled at pi/4 phases: sample peak is 0.7071 (-3.01 dBFS), inter-sample peak is > 0.90!
    const isp = new Float32Array(sr);
    for (let i = 0; i < sr; i += 1) {
      isp[i] = Math.sin(Math.PI * 0.25 + i * Math.PI * 0.5);
    }
    const mIsp = measureLoudnessBs1770(isp, 1, sr);
    expect(mIsp.truePeakDb).toBeGreaterThan(mIsp.samplePeakDb + 2.0);
  });

  it("normalizes quiet stereo audio to target LUFS while enforcing the true-peak ceiling", () => {
    const sr = 48000;
    const frames = sr * 2;
    const stereo = new Float32Array(frames * 2);
    for (let i = 0; i < frames; i += 1) {
      // Quiet base tone + sharp transient spike that would clip without true-peak limiting
      const base = 0.05 * Math.sin((2 * Math.PI * 440 * i) / sr);
      const spike = i === 24000 ? 0.45 : 0;
      stereo[i * 2] = base + spike;
      stereo[i * 2 + 1] = base - spike * 0.5;
    }
    const norm = normalizeAudioLoudness(stereo, 2, sr, { targetLufs: -14.0, maxTruePeakDb: -1.0 });
    expect(norm.after.truePeakDb).toBeLessThanOrEqual(-0.98);
    expect(norm.after.clippedSamples).toBe(0);
    expect(Math.abs(norm.after.integratedLufs - -14.0)).toBeLessThan(0.5);
  });
});

describe("Low-discrepancy sample sequences & HDR AgX color", () => {
  it("generates bounded deterministic Halton, R2, concentric disk, and stratified shutter samples", () => {
    expect(hashSeed32(42)).toBe(hashSeed32(42));
    expect(halton(1, 2)).toBe(0.5);
    expect(halton(2, 2)).toBe(0.25);
    expect(halton(3, 2)).toBe(0.75);

    for (let i = 0; i < 64; i += 1) {
      const [u, v] = r2Sequence(i, 7);
      expect(u).toBeGreaterThanOrEqual(0);
      expect(u).toBeLessThan(1);
      expect(v).toBeGreaterThanOrEqual(0);
      expect(v).toBeLessThan(1);
      const [dx, dy] = concentricDiskSample(u, v);
      expect(Math.hypot(dx, dy)).toBeLessThanOrEqual(1.000001);
    }

    const n = 8;
    const shutter = 0.5;
    for (let s = 0; s < n; s += 1) {
      const off = stratifiedShutterOffset(12, s, n, shutter, true);
      expect(off).toBeGreaterThanOrEqual((s / n) * shutter);
      expect(off).toBeLessThanOrEqual(((s + 1) / n) * shutter);
    }
  });

  it("decodes IEEE-754 float16 accurately and preserves neutral gray & highlight desaturation under AgX", () => {
    expect(float16ToFloat32(0x0000)).toBe(0);
    expect(float16ToFloat32(0x3c00)).toBe(1);
    expect(float16ToFloat32(0xc000)).toBe(-2);
    expect(float16ToFloat32(0x7bff)).toBe(65504);
    expect(float16ToFloat32(0x7c00)).toBe(Number.POSITIVE_INFINITY);
    expect(Number.isNaN(float16ToFloat32(0x7e00))).toBe(true);

    for (const v of [0, 0.01, 0.18, 0.5, 1.0]) {
      expect(Math.abs(srgbToLinear(linearToSrgb(v)) - v)).toBeLessThan(1e-6);
    }

    // Neutral gray MUST remain neutral (no channel tint from transposed matrix)
    let prevLuma = -1;
    for (const g of [0.02, 0.18, 1.0, 4.0, 16.0]) {
      const [r, gr, b] = agxTonemapLinear(g, g, g, 1.0);
      expect(Math.abs(r - gr)).toBeLessThan(0.005);
      expect(Math.abs(gr - b)).toBeLessThan(0.005);
      expect(r).toBeGreaterThan(prevLuma);
      prevLuma = r;
    }

    // High-intensity pure red desaturates smoothly toward bright warm highlight (g and b rise above 0)
    const [sr, sg, sb] = agxTonemapSrgb(64.0, 0.0, 0.0, 1.0);
    expect(sr).toBeGreaterThan(0.9);
    expect(sg).toBeGreaterThan(0.35);
    expect(sb).toBeGreaterThan(0.3);
  });
});
