// Inline pre-encode video continuity metrics, audio WAV/BS.1770-4 verification,
// MP4/MOV container inspection (moov-before-mdat + ffprobe BT.709/CFR/count_frames), and CLI parsers.

import { execFileSync } from "node:child_process";
import { closeSync, openSync, readFileSync, readSync, statSync } from "node:fs";
import { decodeWav, measureLoudnessBs1770, type LoudnessMetrics } from "@hull-lang/sdk";
import type { RecordCodec } from "./capture";

export type HeadlessParamValue = string | number | boolean;
export type HeadlessParams = Readonly<Record<string, HeadlessParamValue>>;

export interface FrameMadOutlier {
  readonly frameIndex: number;
  readonly prevMad: number;
  readonly mad: number;
  readonly nextMad: number;
}

export interface VideoContinuityMetrics {
  readonly framesAnalyzed: number;
  readonly duplicateFrames: readonly number[];
  readonly blackFrames: readonly number[];
  readonly madOutliers: readonly FrameMadOutlier[];
  readonly minMad: number;
  readonly medianMad: number;
  readonly maxMad: number;
}

export interface AudioDeliveryMetrics extends LoudnessMetrics {
  readonly path: string;
  readonly bitDepth: 16 | 24 | 32;
  readonly format: "pcm16" | "pcm24" | "float32";
  readonly durationDeltaSec: number;
}

export interface ContainerVerificationResult {
  readonly ok: boolean;
  readonly moovBeforeMdat: boolean;
  readonly width: number;
  readonly height: number;
  readonly frames: number;
  readonly codec: string;
  readonly pixFmt: string;
  readonly colorSpace: string;
  readonly colorTransfer: string;
  readonly colorPrimaries: string;
  readonly colorRange: string;
  readonly avgFrameRate: string;
  readonly rFrameRate: string;
  readonly hasAudio: boolean;
  readonly failures: readonly string[];
}

export interface DeliveryGateThresholds {
  readonly maxDuplicates?: number;
  readonly maxMadOutliers?: number;
  readonly maxBlackFrames?: number;
  readonly maxTruePeakDb?: number;
  readonly maxAudioDurationDeltaSec?: number;
}

export interface DeliveryReport {
  readonly ok: boolean;
  readonly enforced: boolean;
  readonly video: VideoContinuityMetrics;
  readonly audio?: AudioDeliveryMetrics;
  readonly container?: ContainerVerificationResult;
  readonly failures: readonly string[];
}

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null;
}

/** Parses one `key=value` runtime parameter override into a typed boolean/number/string value. */
export function parseSetOverride(raw: string): readonly [string, HeadlessParamValue] {
  const trimmed = raw.trim();
  if (!trimmed || trimmed.startsWith("-")) {
    throw new Error(`Invalid --set override "${raw}" (expected key=value, not a flag)`);
  }
  const eq = trimmed.indexOf("=");
  if (eq <= 0) {
    throw new Error(`Invalid --set override "${raw}" (expected key=value)`);
  }
  const key = trimmed.slice(0, eq).trim();
  const valStr = trimmed.slice(eq + 1).trim();
  if (!key || key.startsWith("-")) {
    throw new Error(`Invalid --set override "${raw}": invalid key "${key}"`);
  }
  if (valStr === "true") return [key, true];
  if (valStr === "false") return [key, false];
  if (valStr !== "" && /^-?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(valStr)) {
    const n = Number(valStr);
    if (Number.isFinite(n)) return [key, n];
  }
  return [key, valStr];
}

/** Parses `--at=<frame|fN|Ns>` into a non-negative integer frame index. */
export function parseAtFrame(raw: string, fps: number): number {
  const trimmed = raw.trim();
  if (!trimmed) throw new Error("Empty --at value");
  if (trimmed.endsWith("s") || trimmed.endsWith("S")) {
    const numStr = trimmed.slice(0, -1).trim();
    if (!numStr) {
      throw new Error(`Invalid --at time value: "${raw}" (expected non-negative seconds like 2.5s)`);
    }
    const sec = Number(numStr);
    if (!Number.isFinite(sec) || sec < 0) {
      throw new Error(`Invalid --at time value: "${raw}" (expected non-negative seconds like 2.5s)`);
    }
    return Math.round(sec * fps);
  }
  const clean = (trimmed.startsWith("f") || trimmed.startsWith("F") ? trimmed.slice(1) : trimmed).trim();
  if (!clean) {
    throw new Error(`Invalid --at frame value: "${raw}" (expected non-negative integer, fN, or Ns)`);
  }
  const n = Number(clean);
  if (!Number.isInteger(n) || n < 0) {
    throw new Error(`Invalid --at frame value: "${raw}" (expected non-negative integer, fN, or Ns)`);
  }
  return n;
}

/** Parses `--range=<start:end>` (half-open `[start, end)`) into integer bounds. */
export function parseFrameRange(raw: string): readonly [number, number] {
  const sep = raw.includes("..") ? ".." : ":";
  const parts = raw.split(sep);
  if (parts.length !== 2) {
    throw new Error(`Invalid --range value: "${raw}" (expected start:end or start..end)`);
  }
  const sStr = (parts[0] ?? "").trim();
  const eStr = (parts[1] ?? "").trim();
  if (!sStr || !eStr) {
    throw new Error(`Invalid --range value: "${raw}" (both start and end are required)`);
  }
  const start = Number(sStr);
  const end = Number(eStr);
  if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start) {
    throw new Error(`Invalid --range bounds: "${raw}" (expected 0 <= start < end)`);
  }
  return [start, end];
}

/** Parses `--cuts=<f1,f2,...>` into sorted unique non-negative frame indices. */
export function parseCutFrames(raw: string): readonly number[] {
  const trimmedAll = raw.trim();
  if (!trimmedAll) {
    throw new Error("Empty --cuts value (expected comma-separated non-negative frame indices)");
  }
  const set = new Set<number>();
  for (const part of trimmedAll.split(",")) {
    const trimmed = part.trim();
    if (!trimmed) {
      throw new Error(`Invalid --cuts list "${raw}": empty entry`);
    }
    const n = Number(trimmed);
    if (!Number.isInteger(n) || n < 0) {
      throw new Error(`Invalid --cuts frame index: "${trimmed}" (expected non-negative integer)`);
    }
    set.add(n);
  }
  return [...set].sort((a, b) => a - b);
}

/**
 * Streaming per-frame continuity & duplicate tracker (zero re-decode).
 * Uses full-precision RGB comparison for duplicate detection (never collapses chroma or 10-bit ramps)
 * and BT.709 luma MAD (0..255 scale) for cut-aware temporal smoothness analysis.
 */
export class FrameContinuityTracker {
  private readonly pixelCount: number;
  private readonly cuts: ReadonlySet<number>;
  private readonly blackLumaThreshold: number;
  private readonly blackRatioThreshold: number;
  private prevLuma8: Uint8Array | null = null;
  private prevLuma16: Uint16Array | null = null;
  private prevRgb8: Uint8Array | null = null;
  private prevRgb48: Uint8Array | null = null;
  private readonly mads: number[] = [];
  private readonly frameIndices: number[] = [];
  private readonly duplicates: number[] = [];
  private readonly blacks: number[] = [];

  constructor(
    width: number,
    height: number,
    cutFrames: readonly number[] = [],
    blackLumaThreshold = 25,
    blackRatioThreshold = 0.98,
  ) {
    this.pixelCount = width * height;
    this.cuts = new Set(cutFrames);
    this.blackLumaThreshold = blackLumaThreshold;
    this.blackRatioThreshold = blackRatioThreshold;
  }

  /** Consumes one tightly-packed RGBA8 frame (`width * height * 4` bytes). */
  pushRgba8(rgba: Uint8Array, absoluteFrameIndex: number): void {
    const n = this.pixelCount;
    const luma = new Uint8Array(n);
    const rgb = new Uint8Array(n * 3);
    let darkCount = 0;
    let absDiffSum = 0;
    let identicalRgb = this.prevRgb8 !== null;
    const prevLuma = this.prevLuma8;
    const prevRgb = this.prevRgb8;

    for (let i = 0; i < n; i += 1) {
      const srcOff = i * 4;
      const rgbOff = i * 3;
      const r = rgba[srcOff] ?? 0;
      const g = rgba[srcOff + 1] ?? 0;
      const b = rgba[srcOff + 2] ?? 0;
      rgb[rgbOff] = r;
      rgb[rgbOff + 1] = g;
      rgb[rgbOff + 2] = b;
      if (
        identicalRgb &&
        prevRgb &&
        (r !== prevRgb[rgbOff] || g !== prevRgb[rgbOff + 1] || b !== prevRgb[rgbOff + 2])
      ) {
        identicalRgb = false;
      }
      const y = (54 * r + 183 * g + 19 * b + 128) >> 8;
      luma[i] = y;
      if (y <= this.blackLumaThreshold) darkCount += 1;
      if (prevLuma) {
        const d = y - (prevLuma[i] ?? 0);
        absDiffSum += d < 0 ? -d : d;
      }
    }

    if (darkCount / Math.max(1, n) >= this.blackRatioThreshold) {
      this.blacks.push(absoluteFrameIndex);
    }
    if (prevLuma) {
      this.mads.push(absDiffSum / Math.max(1, n));
      if (identicalRgb) {
        this.duplicates.push(absoluteFrameIndex);
      }
    }
    this.frameIndices.push(absoluteFrameIndex);
    this.prevLuma8 = luma;
    this.prevRgb8 = rgb;
  }

  /** Consumes one tightly-packed 16-bit RGB48LE frame (`width * height * 6` bytes) at full 16-bit precision. */
  pushRgb48Le(rgb48: Uint8Array, absoluteFrameIndex: number): void {
    const n = this.pixelCount;
    const luma16 = new Uint16Array(n);
    const dv = new DataView(rgb48.buffer, rgb48.byteOffset, rgb48.byteLength);
    const blackThresh16 = this.blackLumaThreshold * 257;
    let darkCount = 0;
    let absDiffSum16 = 0;
    let identicalRgb = this.prevRgb48 !== null;
    const prevLuma = this.prevLuma16;
    const prevRgb = this.prevRgb48;

    for (let i = 0; i < n; i += 1) {
      const off = i * 6;
      const r16 = dv.getUint16(off, true);
      const g16 = dv.getUint16(off + 2, true);
      const b16 = dv.getUint16(off + 4, true);
      if (identicalRgb && prevRgb) {
        if (
          rgb48[off] !== prevRgb[off] ||
          rgb48[off + 1] !== prevRgb[off + 1] ||
          rgb48[off + 2] !== prevRgb[off + 2] ||
          rgb48[off + 3] !== prevRgb[off + 3] ||
          rgb48[off + 4] !== prevRgb[off + 4] ||
          rgb48[off + 5] !== prevRgb[off + 5]
        ) {
          identicalRgb = false;
        }
      }
      const y16 = Math.round(0.2126 * r16 + 0.7152 * g16 + 0.0722 * b16);
      luma16[i] = y16;
      if (y16 <= blackThresh16) darkCount += 1;
      if (prevLuma) {
        const d = y16 - (prevLuma[i] ?? 0);
        absDiffSum16 += d < 0 ? -d : d;
      }
    }

    if (darkCount / Math.max(1, n) >= this.blackRatioThreshold) {
      this.blacks.push(absoluteFrameIndex);
    }
    if (prevLuma) {
      this.mads.push(absDiffSum16 / (Math.max(1, n) * 257));
      if (identicalRgb) {
        this.duplicates.push(absoluteFrameIndex);
      }
    }
    this.frameIndices.push(absoluteFrameIndex);
    this.prevLuma16 = luma16;
    const copy = new Uint8Array(n * 6);
    copy.set(rgb48.subarray(0, n * 6));
    this.prevRgb48 = copy;
  }

  finish(): VideoContinuityMetrics {
    const mads = this.mads;
    const outliers: FrameMadOutlier[] = [];
    const round = (v: number): number => Math.round(v * 10000) / 10000;

    for (let i = 1; i < mads.length - 1; i += 1) {
      const frameIdx = this.frameIndices[i + 1] ?? i + 1;
      const nearCut =
        this.cuts.has(frameIdx) ||
        this.cuts.has(frameIdx - 1) ||
        this.cuts.has(frameIdx + 1);
      if (nearCut) continue;
      const l = mads[i - 1] ?? 0;
      const m = mads[i] ?? 0;
      const r = mads[i + 1] ?? 0;
      const hi = Math.max(l, r);
      const lo = Math.min(l, r);
      if ((m > 1.45 * hi && m > hi + 0.15) || (m < 0.65 * lo && m + 0.15 < lo)) {
        outliers.push({
          frameIndex: frameIdx,
          prevMad: round(l),
          mad: round(m),
          nextMad: round(r),
        });
      }
    }

    let minMad = 0;
    let medianMad = 0;
    let maxMad = 0;
    if (mads.length > 0) {
      const sorted = [...mads].sort((a, b) => a - b);
      minMad = round(sorted[0] ?? 0);
      medianMad = round(sorted[Math.floor(sorted.length / 2)] ?? 0);
      maxMad = round(sorted[sorted.length - 1] ?? 0);
    }

    return {
      framesAnalyzed: this.frameIndices.length,
      duplicateFrames: this.duplicates,
      blackFrames: this.blacks,
      madOutliers: outliers,
      minMad,
      medianMad,
      maxMad,
    };
  }
}

/** Reads a WAV file and computes ITU-R BS.1770-4 loudness, true peak, clipping, and A/V duration delta. */
export function analyzeAudioWavFile(
  wavPath: string,
  videoDurationSec: number,
): AudioDeliveryMetrics {
  const bytes = new Uint8Array(readFileSync(wavPath));
  const decoded = decodeWav(bytes);
  const loudness = measureLoudnessBs1770(decoded.samples, decoded.channels, decoded.sampleRate);
  return {
    ...loudness,
    path: wavPath,
    bitDepth: decoded.bitDepth,
    format: decoded.format,
    durationDeltaSec: Math.round(Math.abs(decoded.durationSec - videoDurationSec) * 10000) / 10000,
  };
}

/** Checks top-level ISO BMFF atoms in an MP4/MOV file to confirm intact bounds and `moov` before `mdat`. */
export function checkMp4Faststart(filePath: string): { readonly moovBeforeMdat: boolean; readonly intactAtoms: boolean } {
  const fileSize = statSync(filePath).size;
  const fd = openSync(filePath, "r");
  const hdr = Buffer.alloc(16);
  let pos = 0;
  let moovPos = -1;
  let mdatPos = -1;
  let intactAtoms = fileSize >= 8;
  try {
    while (pos < fileSize) {
      if (pos + 8 > fileSize) {
        intactAtoms = false;
        break;
      }
      const bytesRead = readSync(fd, hdr, 0, Math.min(16, fileSize - pos), pos);
      if (bytesRead < 8) {
        intactAtoms = false;
        break;
      }
      let size = hdr.readUInt32BE(0);
      const tag = hdr.toString("ascii", 4, 8);
      let minHeader = 8;
      if (size === 1) {
        if (bytesRead < 16) {
          intactAtoms = false;
          break;
        }
        minHeader = 16;
        size = hdr.readUInt32BE(8) * 4294967296 + hdr.readUInt32BE(12);
      } else if (size === 0) {
        size = fileSize - pos;
      }
      if (size < minHeader || pos + size > fileSize) {
        intactAtoms = false;
        break;
      }
      if (tag === "moov" && moovPos < 0) moovPos = pos;
      if (tag === "mdat" && mdatPos < 0) mdatPos = pos;
      pos += size;
    }
  } finally {
    closeSync(fd);
  }
  return {
    moovBeforeMdat: moovPos >= 0 && mdatPos >= 0 && moovPos < mdatPos,
    intactAtoms: intactAtoms && pos === fileSize,
  };
}

/** Verifies encoded MP4/MOV stream integrity via ffprobe (-count_frames) + ISO BMFF atom inspection. */
export function verifyEncodedContainer(
  filePath: string,
  opts: {
    readonly ffprobeBin?: string;
    readonly expectedWidth: number;
    readonly expectedHeight: number;
    readonly expectedFrames: number;
    readonly expectedFps: number;
    readonly expectedCodec?: RecordCodec;
    readonly expectAudio: boolean;
    readonly expect10Bit: boolean;
    readonly expectProRes?: boolean;
  },
): ContainerVerificationResult {
  const ffprobeBin = opts.ffprobeBin ?? "ffprobe";
  const raw = execFileSync(
    ffprobeBin,
    ["-v", "error", "-count_frames", "-of", "json", "-show_streams", "-show_format", filePath],
    { encoding: "utf8", maxBuffer: 8 * 1024 * 1024 },
  );
  const parsed: unknown = JSON.parse(raw);
  if (!isRecord(parsed) || !Array.isArray(parsed.streams)) {
    throw new Error(`Unexpected ffprobe output for ${filePath}`);
  }
  const streams = parsed.streams.filter(isRecord);
  const video = streams.find((s) => s.codec_type === "video");
  const audio = streams.find((s) => s.codec_type === "audio");
  const failures: string[] = [];
  const { moovBeforeMdat, intactAtoms } = checkMp4Faststart(filePath);
  if (!intactAtoms) {
    failures.push("container atoms truncated or malformed");
  }
  if (!moovBeforeMdat) {
    failures.push("container missing +faststart (moov atom not before mdat)");
  }
  if (!video) {
    return {
      ok: false,
      moovBeforeMdat,
      width: 0,
      height: 0,
      frames: 0,
      codec: "",
      pixFmt: "",
      colorSpace: "",
      colorTransfer: "",
      colorPrimaries: "",
      colorRange: "",
      avgFrameRate: "",
      rFrameRate: "",
      hasAudio: Boolean(audio),
      failures: [...failures, "missing video stream"],
    };
  }

  const width = Number(video.width ?? 0);
  const height = Number(video.height ?? 0);
  const readFrames = Number(video.nb_read_frames ?? Number.NaN);
  const declaredFrames = Number(video.nb_frames ?? Number.NaN);
  const frames = Number.isInteger(readFrames) ? readFrames : Number.isInteger(declaredFrames) ? declaredFrames : 0;
  const codec = String(video.codec_name ?? "");
  const pixFmt = String(video.pix_fmt ?? "");
  const colorSpace = String(video.color_space ?? "");
  const colorTransfer = String(video.color_transfer ?? "");
  const colorPrimaries = String(video.color_primaries ?? "");
  const colorRange = String(video.color_range ?? "");
  const avgFrameRate = String(video.avg_frame_rate ?? "");
  const rFrameRate = String(video.r_frame_rate ?? "");

  if (width !== opts.expectedWidth || height !== opts.expectedHeight) {
    failures.push(`dimension mismatch: got ${width}x${height}, expected ${opts.expectedWidth}x${opts.expectedHeight}`);
  }
  if (!Number.isInteger(readFrames) || readFrames !== opts.expectedFrames) {
    failures.push(`readable frame count mismatch: got ${video.nb_read_frames ?? "none"}, expected ${opts.expectedFrames}`);
  }
  const expectedCodec = opts.expectedCodec ?? (opts.expectProRes ? "prores" : "h264");
  if (codec !== expectedCodec) {
    failures.push(`codec mismatch: got "${codec}", expected "${expectedCodec}"`);
  }
  const expectedPixFmt =
    expectedCodec === "prores"
      ? "yuv422p10le"
      : opts.expect10Bit
        ? "yuv420p10le"
        : "yuv420p";
  if (pixFmt !== expectedPixFmt) {
    failures.push(`pix_fmt mismatch: got "${pixFmt}", expected "${expectedPixFmt}"`);
  }
  if (colorSpace !== "bt709" || colorTransfer !== "bt709" || colorPrimaries !== "bt709") {
    failures.push(`color tags not bt709 (got space=${colorSpace}, trc=${colorTransfer}, prim=${colorPrimaries})`);
  }
  if (expectedCodec !== "prores" && colorRange !== "tv") {
    failures.push(`expected limited/tv color range (got "${colorRange}")`);
  }
  const expectedRate = `${opts.expectedFps}/1`;
  if (avgFrameRate !== expectedRate || rFrameRate !== expectedRate) {
    failures.push(`non-CFR framerate: avg=${avgFrameRate}, r=${rFrameRate}, expected ${expectedRate}`);
  }
  if (opts.expectAudio && !audio) {
    failures.push("expected muxed audio stream but none found");
  }

  return {
    ok: failures.length === 0,
    moovBeforeMdat,
    width,
    height,
    frames,
    codec,
    pixFmt,
    colorSpace,
    colorTransfer,
    colorPrimaries,
    colorRange,
    avgFrameRate,
    rFrameRate,
    hasAudio: Boolean(audio),
    failures,
  };
}

/** Evaluates inline video continuity, audio loudness/clipping, and optional container gates. */
export function evaluateDeliveryReport(
  video: VideoContinuityMetrics,
  audio: AudioDeliveryMetrics | undefined,
  container: ContainerVerificationResult | undefined,
  thresholds: DeliveryGateThresholds = {},
  enforced = false,
): DeliveryReport {
  const failures: string[] = [];
  if (thresholds.maxDuplicates !== undefined && video.duplicateFrames.length > thresholds.maxDuplicates) {
    failures.push(
      `duplicate frames ${video.duplicateFrames.length} > max ${thresholds.maxDuplicates} (first at frame ${video.duplicateFrames[0]})`,
    );
  }
  if (thresholds.maxMadOutliers !== undefined && video.madOutliers.length > thresholds.maxMadOutliers) {
    const first = video.madOutliers[0];
    failures.push(
      `MAD outliers ${video.madOutliers.length} > max ${thresholds.maxMadOutliers}${first ? ` (first at frame ${first.frameIndex}: ${first.mad})` : ""}`,
    );
  }
  if (thresholds.maxBlackFrames !== undefined && video.blackFrames.length > thresholds.maxBlackFrames) {
    failures.push(
      `black frames ${video.blackFrames.length} > max ${thresholds.maxBlackFrames} (first at frame ${video.blackFrames[0]})`,
    );
  }
  if (audio) {
    if (audio.nonFiniteSamples > 0) {
      failures.push(`audio contains ${audio.nonFiniteSamples} non-finite sample(s)`);
    }
    if (audio.clippedSamples > 0) {
      failures.push(`audio contains ${audio.clippedSamples} clipped sample(s) (> 0 dBFS)`);
    }
    const maxTp = thresholds.maxTruePeakDb ?? -0.1;
    if (Number.isFinite(audio.truePeakDb) && audio.truePeakDb > maxTp) {
      failures.push(`audio true peak ${audio.truePeakDb.toFixed(2)} dBTP > ceiling ${maxTp} dBTP`);
    }
    const maxDelta = thresholds.maxAudioDurationDeltaSec ?? 0.25;
    if (audio.durationDeltaSec > maxDelta) {
      failures.push(`audio/video duration delta ${audio.durationDeltaSec}s > ${maxDelta}s`);
    }
  }
  if (container && !container.ok) {
    for (const f of container.failures) failures.push(`container: ${f}`);
  }
  return {
    ok: failures.length === 0,
    enforced,
    video,
    ...(audio !== undefined ? { audio } : {}),
    ...(container !== undefined ? { container } : {}),
    failures,
  };
}
