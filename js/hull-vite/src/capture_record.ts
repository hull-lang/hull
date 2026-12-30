// Headless Dawn/Metal WebGPU video recorder piped into a single locked ffmpeg encode/mux command
// with inline frame continuity, WAV BS.1770-4 loudness analysis, and container delivery verification.

import { spawn } from "node:child_process";
import { mkdirSync } from "node:fs";
import { dirname, extname, resolve } from "node:path";
import { installGpuLeakGuard, type GpuResourceStats } from "@hull-lang/sdk";
import {
  acquireHeadlessDevice,
  GPU_BUFFER_USAGE_COPY_DST,
  GPU_BUFFER_USAGE_MAP_READ,
  GPU_MAP_MODE_READ,
  GPU_TEXTURE_USAGE_COPY_SRC,
  GPU_TEXTURE_USAGE_RENDER_ATTACHMENT,
  isRecord,
  loadSceneFactory,
  renderAccumulatedFrame,
  resolveStartAndCount,
  seekSceneToStart,
  submitAccumulatedFrameGpu,
  summarizeTimings,
  watchGpuErrors,
  type HeadlessColorFormat,
  type HeadlessReadbackBufferLike,
  type HeadlessSceneFactory,
  type HeadlessSceneInstance,
  type HeadlessSubframeInfo,
  type HeadlessTextureLike,
  type RecordCodec,
  type RecordOptions,
  type RecordReport,
} from "./capture";
import {
  analyzeAudioWavFile,
  evaluateDeliveryReport,
  FrameContinuityTracker,
  verifyEncodedContainer,
  type DeliveryGateThresholds,
  type HeadlessParams,
} from "./capture_delivery";
import { resolveAccumToRgb48Le, resolveAccumToRgba8, type HdrTonemapMode } from "./capture_hdr";
import {
  createGpuFrameAccumulator,
  GPU_TEXTURE_USAGE_TEXTURE_BINDING,
  supportsGpuFrameAccumulator,
  type GpuFrameAccumulator,
} from "./capture_gpu_accum";
import { alignBytesPerRow } from "./png";

function writeChunk(stream: NodeJS.WritableStream, chunk: Uint8Array): Promise<void> {
  return new Promise((resolveWrite, rejectWrite) => {
    stream.write(chunk, (err) => (err ? rejectWrite(err) : resolveWrite()));
  });
}

const CLOSED_PIPE_CODES: readonly unknown[] = ["EPIPE", "ECONNRESET", "ERR_STREAM_DESTROYED"];

function isClosedPipeError(err: unknown): boolean {
  return isRecord(err) && CLOSED_PIPE_CODES.includes(err.code);
}

function buildFfmpegArgs(opts: {
  readonly width: number;
  readonly height: number;
  readonly fps: number;
  readonly crf: number;
  readonly codec: RecordCodec;
  readonly tenBit: boolean;
  readonly preset?: string;
  readonly audioPath?: string;
  readonly cuts: readonly number[];
  readonly firstRecordedFrame: number;
  readonly totalFrames: number;
  readonly outPath: string;
}): string[] {
  const inputPixFmt = opts.tenBit ? "rgb48le" : "rgba";
  const args: string[] = [
    "-hide_banner",
    "-loglevel",
    "error",
    "-f",
    "rawvideo",
    "-pix_fmt",
    inputPixFmt,
    "-s",
    `${opts.width}x${opts.height}`,
    "-r",
    String(opts.fps),
    "-i",
    "pipe:0",
  ];

  if (opts.audioPath) {
    args.push("-i", opts.audioPath, "-map", "0:v:0", "-map", "1:a:0");
  }

  // Always convert explicitly to BT.709 limited range and tag container metadata so HD players match.
  args.push(
    "-vf",
    "scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
  );

  if (opts.codec === "prores") {
    args.push("-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le");
  } else if (opts.codec === "hevc") {
    args.push(
      "-c:v",
      "libx265",
      "-pix_fmt",
      opts.tenBit ? "yuv420p10le" : "yuv420p",
      "-crf",
      String(opts.crf),
      "-tag:v",
      "hvc1",
    );
    if (opts.preset) args.push("-preset", opts.preset);
  } else {
    args.push(
      "-c:v",
      "libx264",
      "-pix_fmt",
      opts.tenBit ? "yuv420p10le" : "yuv420p",
      "-crf",
      String(opts.crf),
    );
    if (opts.preset) args.push("-preset", opts.preset);
  }

  args.push(
    "-color_range",
    "tv",
    "-color_primaries",
    "bt709",
    "-color_trc",
    "bt709",
    "-colorspace",
    "bt709",
    "-r",
    String(opts.fps),
    "-fps_mode",
    "cfr",
  );

  // Deduplicate & sort exact integer relative cut frame indices so repeating-decimal fps (e.g. 10/24) never drifts.
  const relCutSet = new Set<number>();
  for (const f of opts.cuts) {
    const rel = f - opts.firstRecordedFrame;
    if (Number.isInteger(rel) && rel > 0 && rel < opts.totalFrames) {
      relCutSet.add(rel);
    }
  }
  const relCuts = [...relCutSet].sort((a, b) => a - b);
  if (relCuts.length > 0) {
    const expr = `expr:${relCuts.map((n) => `eq(n,${n})`).join("+")}`;
    args.push("-force_key_frames", expr);
    if (opts.codec === "h264") {
      args.push("-x264-params", "scenecut=0:colorprim=bt709:transfer=bt709:colormatrix=bt709");
    } else if (opts.codec === "hevc") {
      args.push("-forced-idr", "1", "-x265-params", "scenecut=0:open-gop=0");
    }
  }

  if (opts.audioPath) {
    if (opts.codec === "prores") {
      args.push("-c:a", "pcm_s24le");
    } else {
      args.push("-c:a", "aac", "-b:a", "256k", "-ar", "48000", "-ac", "2");
    }
  }

  args.push("-movflags", "+faststart", "-y", opts.outPath);
  return args;
}

export async function recordHeadlessVideo(opts: RecordOptions): Promise<RecordReport> {
  const root = resolve(opts.root ?? process.cwd());
  const entryPath = resolve(root, opts.entry);
  const outPath = resolve(root, opts.out);
  const width = opts.width ?? 1920;
  const height = opts.height ?? 1080;
  const fps = opts.fps ?? 60;
  const crf = opts.crf ?? 18;
  const warmupFrames = opts.warmupFrames ?? 0;
  const subframes = opts.subframes ?? 1;
  const shutter = opts.shutter ?? 0.5;
  const isHdr = opts.hdr === true;
  const format: HeadlessColorFormat = isHdr ? "rgba16float" : "rgba8unorm";
  const tonemap: HdrTonemapMode = opts.tonemap ?? "agx";
  const exposure = opts.exposure ?? 1.0;
  const codec: RecordCodec = opts.codec ?? "h264";
  const tenBit = opts.tenBit === true || codec === "prores";
  const params: HeadlessParams = opts.params ?? {};
  const cuts = opts.cuts ?? [];
  const cutSet = new Set(cuts);
  const audioPath = opts.audio !== undefined && opts.audio.trim() !== "" ? resolve(root, opts.audio) : undefined;
  const dt = 1 / fps;

  if (!Number.isInteger(width) || width <= 0 || !Number.isInteger(height) || height <= 0) {
    throw new Error(`Invalid record dimensions: ${width}x${height}`);
  }
  if (width % 2 !== 0 || height % 2 !== 0) {
    throw new Error(`Video dimensions must be even for yuv420p encoding (got ${width}x${height})`);
  }
  if (!Number.isInteger(subframes) || subframes <= 0) {
    throw new Error(`Invalid --subframes value: ${subframes}`);
  }
  if (codec === "prores" && extname(outPath).toLowerCase() === ".mp4") {
    throw new Error(`Codec "prores" requires a QuickTime container (.mov), not "${outPath}"`);
  }
  const { startFrame, count: totalFrames, hasSeekTarget } = resolveStartAndCount(
    opts,
    fps,
    Math.max(1, Math.round((opts.duration ?? 5) * fps)),
  );
  if (!Number.isInteger(totalFrames) || totalFrames <= 0) {
    throw new Error(`Invalid record frame count: ${totalFrames}`);
  }
  const firstRecordedFrame = hasSeekTarget ? startFrame : warmupFrames;

  mkdirSync(dirname(outPath), { recursive: true });
  const ffmpegBin = opts.ffmpegBin ?? "ffmpeg";
  const ffmpegArgs = buildFfmpegArgs({
    width,
    height,
    fps,
    crf,
    codec,
    tenBit,
    ...(opts.preset !== undefined ? { preset: opts.preset } : {}),
    ...(audioPath !== undefined ? { audioPath } : {}),
    cuts,
    firstRecordedFrame,
    totalFrames,
    outPath,
  });

  const bytesPerRow = alignBytesPerRow(width, isHdr ? 8 : 4);
  const readbackSize = bytesPerRow * height;
  const useAccum = isHdr || subframes > 1 || tenBit;
  const continuity = new FrameContinuityTracker(width, height, cuts);

  const { device, ownsDevice } = opts.device
    ? { device: opts.device, ownsDevice: false }
    : await acquireHeadlessDevice(root);
  const useGpuAccum = useAccum && supportsGpuFrameAccumulator(device, width, height, tenBit ? "rgb48le" : "rgba8");
  const accum = useAccum && !useGpuAccum ? new Float32Array(width * height * 4) : null;
  const pipeOut = useAccum && !useGpuAccum ? new Uint8Array(width * height * (tenBit ? 6 : 4)) : null;
  const guard = installGpuLeakGuard(device, { exposeGlobal: false });
  const errorWatch = watchGpuErrors(device);

  const timingsMs: number[] = [];
  let gpuResources: GpuResourceStats;
  let gpuErrors: readonly string[];

  try {
    const child = spawn(ffmpegBin, ffmpegArgs, { stdio: ["pipe", "ignore", "pipe"] });
    let stderr = "";
    child.stderr.on("data", (d: Buffer) => {
      stderr += d.toString("utf8");
    });
    const exitPromise = new Promise<number>((resolveExit, rejectExit) => {
      child.once("error", (err) => {
        rejectExit(
          new Error(
            `Failed to start '${ffmpegBin}' for video recording (${err.message}). Install ffmpeg or pass --ffmpeg=<path>.`,
          ),
        );
      });
      child.once("close", (code) => resolveExit(code ?? 1));
    });
    exitPromise.catch(() => {});
    child.stdin.on("error", () => {});
    const encoderExitError = (exitCode: number): Error =>
      new Error(`ffmpeg exited with code ${exitCode}: ${stderr.trim() || "no stderr"}`);

    let colorTex: HeadlessTextureLike | null = null;
    let readbackBufs: [HeadlessReadbackBufferLike | null, HeadlessReadbackBufferLike | null] = [null, null];
    let gpuAccum: GpuFrameAccumulator | null = null;
    let scene: HeadlessSceneInstance | null = null;
    let disposeLoader: (() => Promise<void>) | undefined;
    const rowBytes = width * 4;
    const rowScratch = !useAccum && bytesPerRow !== rowBytes ? new Uint8Array(rowBytes * height) : null;

    const flushStaging = async (
      buf: HeadlessReadbackBufferLike,
      mapPromise: Promise<void>,
      absFrame: number,
      byteLen: number,
    ): Promise<void> => {
      await mapPromise;
      try {
        const mapped = new Uint8Array(buf.getMappedRange(0, byteLen));
        if (useGpuAccum) {
          if (tenBit) {
            continuity.pushRgb48Le(mapped, absFrame);
          } else {
            continuity.pushRgba8(mapped, absFrame);
          }
          await writeChunk(child.stdin, mapped);
        } else if (!rowScratch) {
          continuity.pushRgba8(mapped, absFrame);
          await writeChunk(child.stdin, mapped);
        } else {
          for (let y = 0; y < height; y += 1) {
            const srcOff = y * bytesPerRow;
            rowScratch.set(mapped.subarray(srcOff, srcOff + rowBytes), y * rowBytes);
          }
          continuity.pushRgba8(rowScratch, absFrame);
          await writeChunk(child.stdin, rowScratch);
        }
      } finally {
        buf.unmap();
      }
    };

    try {
      colorTex = device.createTexture({
        size: { width, height, depthOrArrayLayers: 1 },
        format,
        usage:
          GPU_TEXTURE_USAGE_RENDER_ATTACHMENT |
          GPU_TEXTURE_USAGE_COPY_SRC |
          (useGpuAccum ? GPU_TEXTURE_USAGE_TEXTURE_BINDING : 0),
      });
      const colorView = colorTex.createView();
      if (useGpuAccum) {
        gpuAccum = createGpuFrameAccumulator({
          device,
          colorView,
          width,
          height,
          subframes,
          isHdr,
          tonemap,
          exposure,
          outputFormat: tenBit ? "rgb48le" : "rgba8",
        });
      }
      const stagingSize = gpuAccum ? gpuAccum.outByteLength : readbackSize;
      readbackBufs[0] = device.createBuffer({
        size: stagingSize,
        usage: GPU_BUFFER_USAGE_MAP_READ | GPU_BUFFER_USAGE_COPY_DST,
      });
      readbackBufs[1] = device.createBuffer({
        size: stagingSize,
        usage: GPU_BUFFER_USAGE_MAP_READ | GPU_BUFFER_USAGE_COPY_DST,
      });

      let factory: HeadlessSceneFactory;
      if (opts.sceneFactory) {
        factory = opts.sceneFactory;
      } else {
        const loaded = await loadSceneFactory(entryPath, root, opts.hullBin);
        factory = loaded.factory;
        disposeLoader = loaded.disposeLoader;
      }
      scene = await factory({ device, width, height, format, fps, subframes, shutter, params });

      let simFrame = startFrame;
      if (hasSeekTarget) {
        await seekSceneToStart(scene, startFrame, dt);
      } else {
        for (let w = 0; w < warmupFrames; w += 1) {
          if (scene.step) await scene.step(dt, simFrame);
          const enc = device.createCommandEncoder();
          await scene.render(enc, colorView, width, height, simFrame);
          device.queue.submit([enc.finish()]);
          simFrame += 1;
        }
      }

      if (gpuAccum) {
        let pending: { buf: HeadlessReadbackBufferLike; mapPromise: Promise<void>; startMs: number; absFrame: number } | null = null;
        for (let i = 0; i < totalFrames; i += 1) {
          const slot = i & 1;
          const buf = readbackBufs[slot];
          if (!buf) throw new Error("Staging buffer unexpectedly uninitialized");
          const t0 = performance.now();
          const isCutFrame = i === 0 || cutSet.has(simFrame);
          if (scene.step && !(i === 0 && hasSeekTarget && scene.seek)) {
            await scene.step(dt, simFrame);
          }
          await submitAccumulatedFrameGpu(
            device,
            scene,
            colorView,
            gpuAccum,
            buf,
            width,
            height,
            simFrame,
            dt,
            subframes,
            shutter,
            isCutFrame,
          );
          const mapPromise = buf.mapAsync(GPU_MAP_MODE_READ, 0, gpuAccum.outByteLength);
          mapPromise.catch(() => {});

          if (pending) {
            await flushStaging(pending.buf, pending.mapPromise, pending.absFrame, gpuAccum.outByteLength);
            timingsMs.push(performance.now() - pending.startMs);
            pending = null;
          }
          pending = { buf, mapPromise, startMs: t0, absFrame: simFrame };
          simFrame += 1;
        }
        if (pending) {
          await flushStaging(pending.buf, pending.mapPromise, pending.absFrame, gpuAccum.outByteLength);
          timingsMs.push(performance.now() - pending.startMs);
          pending = null;
        }
      } else if (useAccum && accum && pipeOut && readbackBufs[0]) {
        const buf = readbackBufs[0];
        for (let i = 0; i < totalFrames; i += 1) {
          const t0 = performance.now();
          const isCutFrame = i === 0 || cutSet.has(simFrame);
          if (scene.step && !(i === 0 && hasSeekTarget && scene.seek)) {
            await scene.step(dt, simFrame);
          }
          await renderAccumulatedFrame(
            device,
            scene,
            colorTex,
            colorView,
            buf,
            accum,
            width,
            height,
            bytesPerRow,
            simFrame,
            dt,
            subframes,
            shutter,
            isHdr,
            isCutFrame,
          );
          if (tenBit) {
            resolveAccumToRgb48Le(accum, pipeOut, subframes, isHdr, tonemap, exposure);
            continuity.pushRgb48Le(pipeOut, simFrame);
          } else {
            resolveAccumToRgba8(accum, pipeOut, subframes, isHdr, tonemap, exposure);
            continuity.pushRgba8(pipeOut, simFrame);
          }
          await writeChunk(child.stdin, pipeOut);
          timingsMs.push(performance.now() - t0);
          simFrame += 1;
        }
      } else {
        let pending: { buf: HeadlessReadbackBufferLike; mapPromise: Promise<void>; startMs: number; absFrame: number } | null = null;
        for (let i = 0; i < totalFrames; i += 1) {
          const slot = i & 1;
          const buf = readbackBufs[slot];
          if (!buf) throw new Error("Staging buffer unexpectedly uninitialized");
          const t0 = performance.now();
          const isCutFrame = i === 0 || cutSet.has(simFrame);
          if (scene.step && !(i === 0 && hasSeekTarget && scene.seek)) {
            await scene.step(dt, simFrame);
          }
          const info: HeadlessSubframeInfo = {
            subframeIndex: 0,
            subframeCount: 1,
            shutterOffset: 0,
            timeSec: simFrame * dt,
            isCutFrame,
            resetHistory: isCutFrame,
          };
          const enc = device.createCommandEncoder();
          await scene.render(enc, colorView, width, height, simFrame, info);
          enc.copyTextureToBuffer(
            { texture: colorTex },
            { buffer: buf, bytesPerRow, rowsPerImage: height },
            { width, height, depthOrArrayLayers: 1 },
          );
          device.queue.submit([enc.finish()]);
          const mapPromise = buf.mapAsync(GPU_MAP_MODE_READ, 0, readbackSize);
          mapPromise.catch(() => {});

          if (pending) {
            await flushStaging(pending.buf, pending.mapPromise, pending.absFrame, readbackSize);
            timingsMs.push(performance.now() - pending.startMs);
            pending = null;
          }
          pending = { buf, mapPromise, startMs: t0, absFrame: simFrame };
          simFrame += 1;
        }
        if (pending) {
          await flushStaging(pending.buf, pending.mapPromise, pending.absFrame, readbackSize);
          timingsMs.push(performance.now() - pending.startMs);
          pending = null;
        }
      }

      child.stdin.end();
      const exitCode = await exitPromise;
      if (exitCode !== 0) {
        throw encoderExitError(exitCode);
      }
    } catch (err) {
      if (isClosedPipeError(err)) throw encoderExitError(await exitPromise);
      if (!child.killed) child.kill("SIGTERM");
      child.stdin.destroy();
      await exitPromise.catch(() => 1);
      throw err;
    } finally {
      try {
        await scene?.dispose?.();
      } finally {
        gpuAccum?.dispose();
        readbackBufs[0]?.destroy();
        readbackBufs[1]?.destroy();
        colorTex?.destroy();
        if (disposeLoader) await disposeLoader();
      }
    }

    gpuResources = guard.getStats();
    gpuErrors = errorWatch.getErrors();
  } finally {
    guard.dispose();
    errorWatch.dispose();
    if (ownsDevice) {
      device.destroy?.();
    }
  }

  const durationSec = Math.round((totalFrames / fps) * 1000) / 1000;
  const videoMetrics = continuity.finish();
  const audioMetrics = audioPath ? analyzeAudioWavFile(audioPath, totalFrames / fps) : undefined;
  const containerResult = opts.verifyDelivery
    ? verifyEncodedContainer(outPath, {
        ...(opts.ffprobeBin !== undefined ? { ffprobeBin: opts.ffprobeBin } : {}),
        expectedWidth: width,
        expectedHeight: height,
        expectedFrames: totalFrames,
        expectedFps: fps,
        expectedCodec: codec,
        expectAudio: audioPath !== undefined,
        expect10Bit: tenBit,
        expectProRes: codec === "prores",
      })
    : undefined;

  const enforceDelivery =
    opts.verifyDelivery === true ||
    opts.maxDuplicates !== undefined ||
    opts.maxMadOutliers !== undefined ||
    opts.maxBlackFrames !== undefined ||
    opts.maxTruePeakDb !== undefined;
  const thresholds: DeliveryGateThresholds = {
    ...(opts.maxDuplicates !== undefined
      ? { maxDuplicates: opts.maxDuplicates }
      : opts.verifyDelivery
        ? { maxDuplicates: 0 }
        : {}),
    ...(opts.maxMadOutliers !== undefined
      ? { maxMadOutliers: opts.maxMadOutliers }
      : opts.verifyDelivery
        ? { maxMadOutliers: 0 }
        : {}),
    ...(opts.maxBlackFrames !== undefined ? { maxBlackFrames: opts.maxBlackFrames } : {}),
    ...(opts.maxTruePeakDb !== undefined ? { maxTruePeakDb: opts.maxTruePeakDb } : {}),
  };
  const delivery = evaluateDeliveryReport(videoMetrics, audioMetrics, containerResult, thresholds, enforceDelivery);

  const leakFree =
    gpuResources.liveTextures === 0 &&
    gpuResources.liveBuffers === 0 &&
    gpuResources.msaaStoreViolations === 0;
  const deliveryOk = enforceDelivery ? delivery.ok : true;

  return {
    ok: leakFree && gpuErrors.length === 0 && deliveryOk,
    entry: entryPath,
    out: outPath,
    width,
    height,
    fps,
    framesRendered: totalFrames,
    durationSec,
    timing: summarizeTimings(timingsMs),
    gpuResources,
    gpuErrors,
    delivery,
  };
}
