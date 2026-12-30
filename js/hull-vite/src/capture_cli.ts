// CLI argument parsing and human-readable report formatting for `hull-vite capture` and `hull-vite record`.

import {
  parseCutFrames,
  parseFrameRange,
  parseSetOverride,
  type HeadlessParamValue,
} from "./capture_delivery";
import type { HdrTonemapMode } from "./capture_hdr";
import type {
  CaptureOptions,
  CaptureReport,
  RecordCodec,
  RecordOptions,
  RecordReport,
} from "./capture";

export interface ParsedCaptureCli extends CaptureOptions {
  readonly help: boolean;
}

export interface ParsedRecordCli extends RecordOptions {
  readonly help: boolean;
}

function requireNonEmpty(raw: string, flagName: string): string {
  const trimmed = raw.trim();
  if (!trimmed) {
    throw new Error(`Missing value for ${flagName}`);
  }
  return trimmed;
}

function parsePositiveIntFlag(raw: string, flagName: string): number {
  const clean = requireNonEmpty(raw, flagName);
  const n = Number(clean);
  if (!Number.isInteger(n) || n <= 0) {
    throw new Error(`Invalid ${flagName} value: "${raw}" (expected positive integer)`);
  }
  return n;
}

function parseNonNegativeIntFlag(raw: string, flagName: string): number {
  const clean = requireNonEmpty(raw, flagName);
  const n = Number(clean);
  if (!Number.isInteger(n) || n < 0) {
    throw new Error(`Invalid ${flagName} value: "${raw}" (expected non-negative integer)`);
  }
  return n;
}

function parsePositiveFloatFlag(raw: string, flagName: string): number {
  const clean = requireNonEmpty(raw, flagName);
  const n = Number(clean);
  if (!Number.isFinite(n) || n <= 0) {
    throw new Error(`Invalid ${flagName} value: "${raw}" (expected positive number)`);
  }
  return n;
}

function parseFiniteFloatFlag(raw: string, flagName: string): number {
  const clean = requireNonEmpty(raw, flagName);
  const n = Number(clean);
  if (!Number.isFinite(n)) {
    throw new Error(`Invalid ${flagName} value: "${raw}" (expected finite number)`);
  }
  return n;
}

function parseUnitFloatFlag(raw: string, flagName: string): number {
  const clean = requireNonEmpty(raw, flagName);
  const n = Number(clean);
  if (!Number.isFinite(n) || n < 0 || n > 1) {
    throw new Error(`Invalid ${flagName} value: "${raw}" (expected number in [0, 1])`);
  }
  return n;
}

function parseTonemapFlag(raw: string): HdrTonemapMode {
  if (raw === "agx" || raw === "srgb" || raw === "none") return raw;
  throw new Error(`Invalid --tonemap value: "${raw}" (expected agx, srgb, or none)`);
}

function parseCodecFlag(raw: string): RecordCodec {
  if (raw === "h264" || raw === "hevc" || raw === "prores") return raw;
  throw new Error(`Invalid --codec value: "${raw}" (expected h264, hevc, or prores)`);
}

export function formatCaptureHelp(): string {
  return `hull-vite capture — Headless Dawn/Metal WebGPU frame & temporal VQA capture (zero Chrome)

Usage:
  hull-vite capture <stage.mjs|stage.ts|shader.wgsl> [options]

Options:
  --width=<px>              Frame width (default: 1280)
  --height=<px>             Frame height (default: 720)
  --frames=<n>              Number of frames to capture (default: 1)
  --at=<frame|fN|Ns>        Seek directly to frame or timestamp before capturing (e.g. f57, 2.5s)
  --range=<start:end>       Capture half-open frame range [start, end)
  --warmup=<n>              Warmup frames before capture (default: 0; mutually exclusive with --at/--range)
  --step-every=<n>          Simulation ticks between captured frames (default: 1)
  --fps=<n>                 Fixed simulation framerate (default: 60)
  --subframes=<n>           Temporal sub-frames accumulated per output frame (default: 1)
  --shutter=<0..1>          Shutter angle fraction for sub-frame offsets (default: 0.5 = 180 deg)
  --hdr                     Render to rgba16float scene-linear target and resolve via --tonemap
  --tonemap=agx|srgb|none   HDR display transform when --hdr is enabled (default: agx)
  --exposure=<f>            Linear exposure multiplier before tonemap (default: 1.0)
  --cuts=<f1,f2,...>        Comma-separated cut frame indices (signals history reset)
  --set <k=v>               Repeatable runtime parameter override passed to ctx.params
  --out=<dir|file.png>      Output directory or single PNG path (default: .hull-qa/capture)
  --vqa                     Run 'hull vqa --json' on captured frames (and auto contact sheet)
  --contact-sheet=<file>    Write stitched temporal contact sheet PNG via 'hull vqa'
  --heatmap=<file>          Write diff heatmap PNG via 'hull vqa'
  --min-ssim=<f>            Minimum pair SSIM threshold passed to 'hull vqa'
  --no-expect-motion        Disable '--expect-motion' check on multi-frame VQA
  --json                    Print structured JSON report
`;
}

export function formatRecordHelp(): string {
  return `hull-vite record — Headless Dawn/Metal WebGPU video recorder via locked ffmpeg pipe (zero Chrome)

Usage:
  hull-vite record <stage.mjs|stage.ts|shader.wgsl> --out=<video.mp4|video.mov> [options]

Options:
  --out=<file>              Output video path (default: out.mp4, or out.mov for --codec=prores)
  --width=<px>              Even video width (default: 1920)
  --height=<px>             Even video height (default: 1080)
  --duration=<sec>          Duration in seconds (default: 5)
  --frames=<n>              Explicit frame count (overrides --duration)
  --at=<frame|fN|Ns>        Start recording at frame or timestamp
  --range=<start:end>       Record half-open frame range [start, end)
  --warmup=<n>              Warmup frames before recording (default: 0; mutually exclusive with --at/--range)
  --fps=<n>                 Video & simulation framerate (default: 60)
  --subframes=<n>           Temporal sub-frames accumulated per output frame (default: 1)
  --shutter=<0..1>          Shutter angle fraction for sub-frame offsets (default: 0.5 = 180 deg)
  --hdr                     Render to rgba16float linear target and resolve via --tonemap
  --tonemap=agx|srgb|none   HDR display transform when --hdr is enabled (default: agx)
  --exposure=<f>            Linear exposure multiplier before tonemap (default: 1.0)
  --10bit                   Pipe 16-bit RGB48LE into 10-bit BT.709 (yuv420p10le) encoding
  --codec=h264|hevc|prores  Output video codec (default: h264; prores requires .mov)
  --preset=<name>           x264/x265 encoder preset (e.g. medium, slow)
  --crf=<n>                 Encoder CRF quality (default: 18)
  --audio=<file.wav>        Mux WAV audio track with BS.1770-4 loudness & clipping analysis
  --cuts=<f1,f2,...>        Comma-separated cut frame indices (forces exact IDR keyframes + cut-aware MAD)
  --set <k=v>               Repeatable runtime parameter override passed to ctx.params
  --verify-delivery         Fail closed on container (BT.709/CFR/+faststart/frame-count), duplicates, MAD spikes, or audio issues
  --max-duplicates=<n>      Maximum allowed duplicate frames (default: 0 with --verify-delivery)
  --max-mad-outliers=<n>    Maximum allowed non-cut MAD jolt spikes (default: 0 with --verify-delivery)
  --max-black-frames=<n>    Maximum allowed unintended black frames
  --max-true-peak=<db>      Maximum allowed audio true peak in dBTP (default: -0.1)
  --ffmpeg=<path>           Custom ffmpeg binary path
  --ffprobe=<path>          Custom ffprobe binary path
  --json                    Print structured JSON report
`;
}

export function parseCaptureArgs(args: readonly string[]): ParsedCaptureCli {
  if (args.length === 0 || args.includes("-h") || args.includes("--help")) {
    return { entry: "", help: true };
  }
  let entry = "";
  let width: number | undefined;
  let height: number | undefined;
  let frames: number | undefined;
  let at: string | undefined;
  let range: readonly [number, number] | undefined;
  let warmupFrames: number | undefined;
  let stepEvery: number | undefined;
  let fps: number | undefined;
  let subframes: number | undefined;
  let shutter: number | undefined;
  let hdr = false;
  let tonemap: HdrTonemapMode | undefined;
  let exposure: number | undefined;
  let cuts: readonly number[] | undefined;
  let out: string | undefined;
  let vqa = false;
  let contactSheet: string | undefined;
  let heatmap: string | undefined;
  let expectMotion: boolean | undefined;
  let minSsim: number | undefined;
  let json = false;
  const params: Record<string, HeadlessParamValue> = {};
  let hasParams = false;

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i] ?? "";
    if (arg.startsWith("--width=")) width = parsePositiveIntFlag(arg.slice(8), "--width");
    else if (arg.startsWith("--height=")) height = parsePositiveIntFlag(arg.slice(9), "--height");
    else if (arg.startsWith("--frames=")) frames = parsePositiveIntFlag(arg.slice(9), "--frames");
    else if (arg.startsWith("--at=")) at = requireNonEmpty(arg.slice(5), "--at");
    else if (arg.startsWith("--range=")) range = parseFrameRange(arg.slice(8));
    else if (arg.startsWith("--warmup=")) warmupFrames = parseNonNegativeIntFlag(arg.slice(9), "--warmup");
    else if (arg.startsWith("--step-every=")) stepEvery = parsePositiveIntFlag(arg.slice(13), "--step-every");
    else if (arg.startsWith("--fps=")) fps = parsePositiveIntFlag(arg.slice(6), "--fps");
    else if (arg.startsWith("--subframes=")) subframes = parsePositiveIntFlag(arg.slice(12), "--subframes");
    else if (arg.startsWith("--shutter=")) shutter = parseUnitFloatFlag(arg.slice(10), "--shutter");
    else if (arg === "--hdr") hdr = true;
    else if (arg.startsWith("--tonemap=")) tonemap = parseTonemapFlag(arg.slice(10));
    else if (arg.startsWith("--exposure=")) exposure = parsePositiveFloatFlag(arg.slice(11), "--exposure");
    else if (arg.startsWith("--cuts=")) cuts = parseCutFrames(arg.slice(7));
    else if (arg.startsWith("--set=")) {
      const [k, v] = parseSetOverride(arg.slice(6));
      params[k] = v;
      hasParams = true;
    } else if (arg === "--set") {
      const next = args[i + 1];
      if (!next || next.startsWith("-")) throw new Error("Missing key=value after --set");
      const [k, v] = parseSetOverride(next);
      params[k] = v;
      hasParams = true;
      i += 1;
    } else if (arg.startsWith("--out=")) out = requireNonEmpty(arg.slice(6), "--out");
    else if (arg === "--vqa") vqa = true;
    else if (arg.startsWith("--contact-sheet=")) contactSheet = requireNonEmpty(arg.slice(16), "--contact-sheet");
    else if (arg.startsWith("--heatmap=")) heatmap = requireNonEmpty(arg.slice(10), "--heatmap");
    else if (arg.startsWith("--min-ssim=")) minSsim = parsePositiveFloatFlag(arg.slice(11), "--min-ssim");
    else if (arg === "--no-expect-motion") expectMotion = false;
    else if (arg === "--expect-motion") expectMotion = true;
    else if (arg === "--json") json = true;
    else if (arg.startsWith("-")) throw new Error(`Unknown capture flag: ${arg}`);
    else if (!entry) entry = arg;
    else throw new Error(`Unexpected extra capture argument: ${arg}`);
  }
  if (!entry) {
    throw new Error("Missing entry path. Usage: hull-vite capture <stage.mjs|shader.wgsl> [options]");
  }
  return {
    help: false,
    entry,
    ...(width !== undefined ? { width } : {}),
    ...(height !== undefined ? { height } : {}),
    ...(frames !== undefined ? { frames } : {}),
    ...(at !== undefined ? { at } : {}),
    ...(range !== undefined ? { range } : {}),
    ...(warmupFrames !== undefined ? { warmupFrames } : {}),
    ...(stepEvery !== undefined ? { stepEvery } : {}),
    ...(fps !== undefined ? { fps } : {}),
    ...(subframes !== undefined ? { subframes } : {}),
    ...(shutter !== undefined ? { shutter } : {}),
    ...(hdr ? { hdr: true } : {}),
    ...(tonemap !== undefined ? { tonemap } : {}),
    ...(exposure !== undefined ? { exposure } : {}),
    ...(cuts !== undefined ? { cuts } : {}),
    ...(hasParams ? { params } : {}),
    ...(out !== undefined ? { out } : {}),
    ...(vqa ? { vqa } : {}),
    ...(contactSheet !== undefined ? { contactSheet } : {}),
    ...(heatmap !== undefined ? { heatmap } : {}),
    ...(expectMotion !== undefined ? { expectMotion } : {}),
    ...(minSsim !== undefined ? { minSsim } : {}),
    ...(json ? { json } : {}),
  };
}

export function parseRecordArgs(args: readonly string[]): ParsedRecordCli {
  if (args.length === 0 || args.includes("-h") || args.includes("--help")) {
    return { entry: "", out: "out.mp4", help: true };
  }
  let entry = "";
  let explicitOut: string | undefined;
  let width: number | undefined;
  let height: number | undefined;
  let duration: number | undefined;
  let frames: number | undefined;
  let at: string | undefined;
  let range: readonly [number, number] | undefined;
  let warmupFrames: number | undefined;
  let fps: number | undefined;
  let subframes: number | undefined;
  let shutter: number | undefined;
  let hdr = false;
  let tonemap: HdrTonemapMode | undefined;
  let exposure: number | undefined;
  let tenBit = false;
  let codec: RecordCodec | undefined;
  let preset: string | undefined;
  let crf: number | undefined;
  let audio: string | undefined;
  let cuts: readonly number[] | undefined;
  let verifyDelivery = false;
  let maxDuplicates: number | undefined;
  let maxMadOutliers: number | undefined;
  let maxBlackFrames: number | undefined;
  let maxTruePeakDb: number | undefined;
  let ffmpegBin: string | undefined;
  let ffprobeBin: string | undefined;
  let json = false;
  const params: Record<string, HeadlessParamValue> = {};
  let hasParams = false;

  for (let i = 0; i < args.length; i += 1) {
    const arg = args[i] ?? "";
    if (arg.startsWith("--out=")) explicitOut = requireNonEmpty(arg.slice(6), "--out");
    else if (arg.startsWith("--width=")) width = parsePositiveIntFlag(arg.slice(8), "--width");
    else if (arg.startsWith("--height=")) height = parsePositiveIntFlag(arg.slice(9), "--height");
    else if (arg.startsWith("--duration=")) duration = parsePositiveFloatFlag(arg.slice(11), "--duration");
    else if (arg.startsWith("--frames=")) frames = parsePositiveIntFlag(arg.slice(9), "--frames");
    else if (arg.startsWith("--at=")) at = requireNonEmpty(arg.slice(5), "--at");
    else if (arg.startsWith("--range=")) range = parseFrameRange(arg.slice(8));
    else if (arg.startsWith("--warmup=")) warmupFrames = parseNonNegativeIntFlag(arg.slice(9), "--warmup");
    else if (arg.startsWith("--fps=")) fps = parsePositiveIntFlag(arg.slice(6), "--fps");
    else if (arg.startsWith("--subframes=")) subframes = parsePositiveIntFlag(arg.slice(12), "--subframes");
    else if (arg.startsWith("--shutter=")) shutter = parseUnitFloatFlag(arg.slice(10), "--shutter");
    else if (arg === "--hdr") hdr = true;
    else if (arg.startsWith("--tonemap=")) tonemap = parseTonemapFlag(arg.slice(10));
    else if (arg.startsWith("--exposure=")) exposure = parsePositiveFloatFlag(arg.slice(11), "--exposure");
    else if (arg === "--10bit") tenBit = true;
    else if (arg.startsWith("--codec=")) codec = parseCodecFlag(arg.slice(8));
    else if (arg.startsWith("--preset=")) preset = requireNonEmpty(arg.slice(9), "--preset");
    else if (arg.startsWith("--crf=")) crf = parseNonNegativeIntFlag(arg.slice(6), "--crf");
    else if (arg.startsWith("--audio=")) audio = requireNonEmpty(arg.slice(8), "--audio");
    else if (arg.startsWith("--cuts=")) cuts = parseCutFrames(arg.slice(7));
    else if (arg.startsWith("--set=")) {
      const [k, v] = parseSetOverride(arg.slice(6));
      params[k] = v;
      hasParams = true;
    } else if (arg === "--set") {
      const next = args[i + 1];
      if (!next || next.startsWith("-")) throw new Error("Missing key=value after --set");
      const [k, v] = parseSetOverride(next);
      params[k] = v;
      hasParams = true;
      i += 1;
    } else if (arg === "--verify-delivery") verifyDelivery = true;
    else if (arg.startsWith("--max-duplicates=")) maxDuplicates = parseNonNegativeIntFlag(arg.slice(17), "--max-duplicates");
    else if (arg.startsWith("--max-mad-outliers=")) maxMadOutliers = parseNonNegativeIntFlag(arg.slice(19), "--max-mad-outliers");
    else if (arg.startsWith("--max-black-frames=")) maxBlackFrames = parseNonNegativeIntFlag(arg.slice(19), "--max-black-frames");
    else if (arg.startsWith("--max-true-peak=")) maxTruePeakDb = parseFiniteFloatFlag(arg.slice(16), "--max-true-peak");
    else if (arg.startsWith("--ffmpeg=")) ffmpegBin = requireNonEmpty(arg.slice(9), "--ffmpeg");
    else if (arg.startsWith("--ffprobe=")) ffprobeBin = requireNonEmpty(arg.slice(10), "--ffprobe");
    else if (arg === "--json") json = true;
    else if (arg.startsWith("-")) throw new Error(`Unknown record flag: ${arg}`);
    else if (!entry) entry = arg;
    else throw new Error(`Unexpected extra record argument: ${arg}`);
  }
  if (!entry) {
    throw new Error("Missing entry path. Usage: hull-vite record <stage.mjs|shader.wgsl> --out=out.mp4");
  }
  const out = explicitOut ?? (codec === "prores" ? "out.mov" : "out.mp4");
  return {
    help: false,
    entry,
    out,
    ...(width !== undefined ? { width } : {}),
    ...(height !== undefined ? { height } : {}),
    ...(duration !== undefined ? { duration } : {}),
    ...(frames !== undefined ? { frames } : {}),
    ...(at !== undefined ? { at } : {}),
    ...(range !== undefined ? { range } : {}),
    ...(warmupFrames !== undefined ? { warmupFrames } : {}),
    ...(fps !== undefined ? { fps } : {}),
    ...(subframes !== undefined ? { subframes } : {}),
    ...(shutter !== undefined ? { shutter } : {}),
    ...(hdr ? { hdr: true } : {}),
    ...(tonemap !== undefined ? { tonemap } : {}),
    ...(exposure !== undefined ? { exposure } : {}),
    ...(tenBit ? { tenBit: true } : {}),
    ...(codec !== undefined ? { codec } : {}),
    ...(preset !== undefined ? { preset } : {}),
    ...(crf !== undefined ? { crf } : {}),
    ...(audio !== undefined ? { audio } : {}),
    ...(cuts !== undefined ? { cuts } : {}),
    ...(hasParams ? { params } : {}),
    ...(verifyDelivery ? { verifyDelivery: true } : {}),
    ...(maxDuplicates !== undefined ? { maxDuplicates } : {}),
    ...(maxMadOutliers !== undefined ? { maxMadOutliers } : {}),
    ...(maxBlackFrames !== undefined ? { maxBlackFrames } : {}),
    ...(maxTruePeakDb !== undefined ? { maxTruePeakDb } : {}),
    ...(ffmpegBin !== undefined ? { ffmpegBin } : {}),
    ...(ffprobeBin !== undefined ? { ffprobeBin } : {}),
    ...(json ? { json } : {}),
  };
}

export function formatCaptureReport(report: CaptureReport): string {
  const lines = [
    `[hull-vite capture] ${report.ok ? "PASS" : "FAIL"} — ${report.frames.length} frame(s) @ ${report.width}x${report.height}`,
    `  timing: p50=${report.timing.p50Ms}ms p95=${report.timing.p95Ms}ms mean=${report.timing.meanMs}ms`,
    `  gpu leaks: liveTextures=${report.gpuResources.liveTextures} liveBuffers=${report.gpuResources.liveBuffers} msaaStoreViolations=${report.gpuResources.msaaStoreViolations}`,
  ];
  if (report.contactSheet) lines.push(`  contact-sheet: ${report.contactSheet}`);
  if (report.heatmap) lines.push(`  heatmap: ${report.heatmap}`);
  for (const e of report.gpuErrors) lines.push(`  gpu error: ${e}`);
  for (const f of report.frames) lines.push(`  frame: ${f}`);
  return lines.join("\n");
}

export function formatRecordReport(report: RecordReport): string {
  const lines = [
    `[hull-vite record] ${report.ok ? "PASS" : "FAIL"} — ${report.framesRendered} frames (${report.durationSec}s @ ${report.fps}fps, ${report.width}x${report.height})`,
    `  out: ${report.out}`,
    `  timing: p50=${report.timing.p50Ms}ms p95=${report.timing.p95Ms}ms mean=${report.timing.meanMs}ms`,
    `  gpu leaks: liveTextures=${report.gpuResources.liveTextures} liveBuffers=${report.gpuResources.liveBuffers} msaaStoreViolations=${report.gpuResources.msaaStoreViolations}`,
  ];
  if (report.delivery) {
    const v = report.delivery.video;
    lines.push(
      `  continuity: duplicates=${v.duplicateFrames.length} madOutliers=${v.madOutliers.length} blackFrames=${v.blackFrames.length} mad=[${v.minMad}, ${v.medianMad}, ${v.maxMad}]`,
    );
    if (report.delivery.audio) {
      const a = report.delivery.audio;
      lines.push(
        `  audio: ${a.integratedLufs.toFixed(2)} LUFS, truePeak=${a.truePeakDb.toFixed(2)} dBTP, clipped=${a.clippedSamples}, avDelta=${a.durationDeltaSec}s`,
      );
    }
    const label = report.delivery.enforced ? "delivery failure" : "delivery note";
    for (const f of report.delivery.failures) lines.push(`  ${label}: ${f}`);
  }
  for (const e of report.gpuErrors) lines.push(`  gpu error: ${e}`);
  return lines.join("\n");
}
