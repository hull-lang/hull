// Inline pre-encode video continuity metrics, audio WAV/BS.1770-4 verification,
// MP4 container inspection (moov-before-mdat + ffprobe BT.709/CFR), and CLI parameter parsers.

import { execFileSync } from "node:child_process";
import { openSync, readFileSync, readSync, statSync, closeSync } from "node:fs";
import { decodeWav, measureLoudnessBs1770, type LoudnessMetrics } from "@hull-lang/sdk";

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
  const eq = raw.indexOf("=");
  if (eq <= 0) {
    throw new Error(`Invalid --set override "${raw}" (expected key=value)`);
  }
  const key = raw.slice(0, eq).trim();
  const valStr = raw.slice(eq + 1).trim();
  if (!key) {
    throw new Error(`Invalid --set override "${raw}": empty key`);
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
    const sec = Number(trimmed.slice(0, -1));
    if (!Number.isFinite(sec) || sec < 0) {
      throw new Error(`Invalid --at time value: "${raw}" (expected non-negative seconds like 2.5s)`);
    }
    return Math.round(sec * fps);
  }
  const clean = trimmed.startsWith("f") || trimmed.startsWith("F") ? trimmed.slice(1) : trimmed;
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
  const start = Number(parts[0]?.trim());
  const end = Number(parts[1]?.trim());
  if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start) {
    throw new Error(`Invalid --range bounds: "${raw}" (expected 0 <= start < end)`);
  }
  return [start, end];
}

/** Parses `--cuts=<f1,f2,...>` into sorted unique non-negative frame indices. */
export function parseCutFrames(raw: string): readonly number[] {
  if (!raw.trim()) return [];
  const set = new Set<number>();
  for (const part of raw.split(",")) {
    const trimmed = part.trim();
    if (!trimmed) continue;
    const n = Number(trimmed);
    if (!Number.isInteger(n) || n < 0) {
      throw new Error(`Invalid --cuts frame index: "${trimmed}" (expected non-negative integer)`);
    }
    set.add(n);
  }
  return [...set].sort((a, b) => a - b);
}

/**
 * Streaming per-frame luma continuity tracker (zero re-decode).
 * Computes exact per-frame luma MAD (0..255 scale), duplicate frames, black frames,
 * and cut-aware single-frame MAD jolt outliers.
 */
export class FrameContinuityTracker {
  private readonly pixelCount: number;
  private readonly cuts: ReadonlySet<number>;
  private readonly blackLumaThreshold: number;
  private readonly blackRatioThreshold: number;
  private prevLuma: Uint8Array | null = null;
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
    let darkCount = 0;
    let absDiffSum = 0;
    const prev = this.prevLuma;

    for (let i = 0; i < n; i += 1) {
      const off = i * 4;
      const r = rgba[off] ?? 0;
      const g = rgba[off + 1] ?? 0;
      const b = rgba[off + 2] ?? 0;
      // BT.709 integer luma approximation in [0, 255]
      const y = (54 * r + 183 * g + 19 * b + 128) >> 8;
      luma[i] = y;
      if (y <= this.blackLumaThreshold) darkCount += 1;
      if (prev) {
        const d = y - (prev[i] ?? 0);
        absDiffSum += d < 0 ? -d : d;
      }
    }

    if (darkCount / Math.max(1, n) >= this.blackRatioThreshold) {
      this.blacks.push(absoluteFrameIndex);
    }

    if (prev) {
      const mad = absDiffSum / Math.max(1, n);
      this.mads.push(mad);
      if (mad === 0) {
        this.duplicates.push(absoluteFrameIndex);
      }
    }
    this.frameIndices.push(absoluteFrameIndex);
    this.prevLuma = luma;
  }

  /** Consumes one tightly-packed 16-bit RGB48LE frame (`width * height * 6` bytes) for 10-bit/HDR recording. */
  pushRgb48Le(rgb48: Uint8Array, absoluteFrameIndex: number): void {
    const n = this.pixelCount;
    const luma = new Uint8Array(n);
    let darkCount = 0;
    let absDiffSum = 0;
    const prev = this.prevLuma;

    for (let i = 0; i < n; i += 1) {
      const off = i * 6;
      // High byte of each 16-bit LE channel gives exact 8-bit equivalent without extra allocation.
      const r = rgb48[off + 1] ?? 0;
      const g = rgb48[off + 3] ?? 0;
      const b = rgb48[off + 5] ?? 0;
      const y = (54 * r + 183 * g + 19 * b + 128) >> 8;
      luma[i] = y;
      if (y <= this.blackLumaThreshold) darkCount += 1;
      if (prev) {
        const d = y - (prev[i] ?? 0);
        absDiffSum += d < 0 ? -d : d;
      }
    }

    if (darkCount / Math.max(1, n) >= this.blackRatioThreshold) {
      this.blacks.push(absoluteFrameIndex);
    }
    if (prev) {
      const mad = absDiffSum / Math.max(1, n);
      this.mads.push(mad);
      if (mad === 0) {
        this.duplicates.push(absoluteFrameIndex);
      }
    }
    this.frameIndices.push(absoluteFrameIndex);
    this.prevLuma = luma;
  }

  finish(): VideoContinuityMetrics {
    const mads = this.mads;
    const outliers: FrameMadOutlier[] = [];
    const round = (v: number): number => Math.round(v * 10000) / 10000;

    // Pair i corresponds to transition into frameIndices[i + 1].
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

/** Checks top-level ISO BMFF atoms in an MP4/MOV file to confirm `moov` appears before `mdat` (+faststart). */
export function checkMp4Faststart(filePath: string): boolean {
  const fileSize = statSync(filePath).size;
  const fd = openSync(filePath, "r");
  const hdr = Buffer.alloc(16);
  let pos = 0;
  let moovPos = -1;
  let mdatPos = -1;
  try {
    while (pos + 8 <= fileSize) {
      const bytesRead = readSync(fd, hdr, 0, Math.min(16, fileSize - pos), pos);
      if (bytesRead < 8) break;
      let size = hdr.readUInt32BE(0);
      const tag = hdr.toString("ascii", 4, 8);
      if (size === 1) {
        if (bytesRead < 16) break;
        const hi = hdr.readUInt32BE(8);
        const lo = hdr.readUInt32BE(12);
        size = hi * 4294967296 + lo;
      } else if (size === 0) {
        size = fileSize - pos;
      }
      if (size < 8) break;
      if (tag === "moov" && moovPos < 0) moovPos = pos;
      if (tag === "mdat" && mdatPos < 0) mdatPos = pos;
      if (moovPos >= 0 && mdatPos >= 0) break;
      pos += size;
    }
  } finally {
    closeSync(fd);
  }
  return moovPos >= 0 && mdatPos >= 0 && moovPos < mdatPos;
}

/** Verifies encoded MP4/MOV stream metadata via ffprobe + binary moov-before-mdat atom check. */
export function verifyEncodedContainer(
  filePath: string,
  opts: {
    readonly ffprobeBin?: string;
    readonly expectedWidth: number;
    readonly expectedHeight: number;
    readonly expectedFrames: number;
    readonly expectedFps: number;
    readonly expectAudio: boolean;
    readonly expect10Bit: boolean;
    readonly expectProRes?: boolean;
  },
): ContainerVerificationResult {
  const ffprobeBin = opts.ffprobeBin ?? "ffprobe";
  const raw = execFileSync(
    ffprobeBin,
    ["-v", "error", "-of", "json", "-show_streams", "-show_format", filePath],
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
  const moovBeforeMdat = checkMp4Faststart(filePath);
  if (!opts.expectProRes && !moovBeforeMdat) {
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
  const frames = Number(video.nb_frames ?? 0);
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
  if (frames > 0 && frames !== opts.expectedFrames) {
    failures.push(`frame count mismatch: got ${frames}, expected ${opts.expectedFrames}`);
  }
  if (colorSpace !== "bt709" || colorTransfer !== "bt709" || colorPrimaries !== "bt709") {
    failures.push(`color tags not bt709 (got space=${colorSpace}, trc=${colorTransfer}, prim=${colorPrimaries})`);
  }
  if (!opts.expectProRes && colorRange !== "tv") {
    failures.push(`expected limited/tv color range (got "${colorRange}")`);
  }
  if (!opts.expectProRes) {
    const expectedPixFmt = opts.expect10Bit ? "yuv420p10le" : "yuv420p";
    if (pixFmt !== expectedPixFmt) {
      failures.push(`pix_fmt mismatch: got "${pixFmt}", expected "${expectedPixFmt}"`);
    }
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
    video,
    ...(audio !== undefined ? { audio } : {}),
    ...(container !== undefined ? { container } : {}),
    failures,
  };
}
