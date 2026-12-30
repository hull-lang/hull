import { describe, expect, it } from "bun:test";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync, statSync, truncateSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { inflateSync } from "node:zlib";
import { agxTonemapSrgb } from "@hull-lang/sdk";
import {
  computeResolveDispatch2D,
  createGpuFrameAccumulator,
  GPU_FRAME_ACCUM_WGSL,
  supportsGpuFrameAccumulator,
} from "../src/capture_gpu_accum";
import {
  alignBytesPerRow,
  captureHeadlessFrames,
  encodeWavPcm24,
  FrameContinuityTracker,
  linearToSrgb,
  parseAtFrame,
  parseCaptureArgs,
  parseCutFrames,
  parseFrameRange,
  parseRecordArgs,
  parseSetOverride,
  recordHeadlessVideo,
  requestDawnDevice,
  verifyEncodedContainer,
  type DawnAdapterLike,
  type HeadlessCommandEncoderLike,
  type HeadlessDeviceLike,
  type HeadlessReadbackBufferLike,
  type HeadlessTextureLike,
} from "../src/index";

function float32ToFloat16Bits(v: number): number {
  if (v === 0) return 0;
  const sign = v < 0 ? 1 : 0;
  const av = Math.abs(v);
  const exp = Math.floor(Math.log2(av));
  const e = exp + 15;
  if (e <= 0) return sign << 15;
  if (e >= 31) return (sign << 15) | 0x7c00;
  const mant = Math.round((av / Math.pow(2, exp) - 1) * 1024);
  return (sign << 15) | (e << 10) | (mant & 0x3ff);
}

function createCinemaMockDevice(
  paintFrame: (
    dst: Uint8Array,
    width: number,
    height: number,
    bytesPerRow: number,
    isHdr: boolean,
    drawIndex: number,
  ) => void,
): { readonly device: HeadlessDeviceLike; readonly counts: { tex: number; buf: number } } {
  const backings = new Map<HeadlessReadbackBufferLike, Uint8Array>();
  const formats = new Map<HeadlessTextureLike, string>();
  const counts = { tex: 0, buf: 0 };
  let drawIndex = 0;

  const device: HeadlessDeviceLike = {
    queue: { submit() {}, writeBuffer() {} },
    createTexture(desc): HeadlessTextureLike {
      counts.tex += 1;
      let destroyed = false;
      const tex: HeadlessTextureLike = {
        createView() {
          return {} as GPUTextureView;
        },
        destroy() {
          if (!destroyed) {
            destroyed = true;
            counts.tex -= 1;
          }
        },
      };
      formats.set(tex, desc.format);
      return tex;
    },
    createBuffer(desc): HeadlessReadbackBufferLike {
      counts.buf += 1;
      let destroyed = false;
      const backing = new Uint8Array(desc.size);
      const buf: HeadlessReadbackBufferLike = {
        async mapAsync() {},
        getMappedRange(offset = 0, size = backing.byteLength - offset) {
          return backing.buffer.slice(offset, offset + size);
        },
        unmap() {},
        destroy() {
          if (!destroyed) {
            destroyed = true;
            counts.buf -= 1;
          }
        },
      };
      backings.set(buf, backing);
      return buf;
    },
    createBindGroup() {
      return {} as GPUBindGroup;
    },
    createShaderModule() {
      return {} as GPUShaderModule;
    },
    createRenderPipeline() {
      return { getBindGroupLayout: () => ({} as GPUBindGroupLayout) } as GPURenderPipeline;
    },
    createCommandEncoder(): HeadlessCommandEncoderLike {
      return {
        beginRenderPass() {
          return { setPipeline() {}, setBindGroup() {}, draw() {}, end() {} } as GPURenderPassEncoder;
        },
        copyTextureToBuffer(src, dst, copySize) {
          const data = backings.get(dst.buffer);
          if (!data) throw new Error("unknown buffer");
          const isHdr = formats.get(src.texture) === "rgba16float";
          paintFrame(data, copySize.width, copySize.height, dst.bytesPerRow, isHdr, drawIndex);
          drawIndex += 1;
        },
        finish() {
          return {} as GPUCommandBuffer;
        },
      };
    },
  };
  return { device, counts };
}

function decodePngFirstPixel(png: Uint8Array): readonly [number, number, number, number] {
  const dv = new DataView(png.buffer, png.byteOffset, png.byteLength);
  const idatLen = dv.getUint32(33, false);
  const raw = inflateSync(png.subarray(41, 41 + idatLen));
  return [raw[1] ?? 0, raw[2] ?? 0, raw[3] ?? 0, raw[4] ?? 0];
}

describe("cinema capture & record primitives (--at, --range, --set, --hdr, --subframes, --audio, delivery)", () => {
  it("parses --at, --range, --cuts, --set, --hdr, --10bit, --audio, and --verify-delivery flags", () => {
    expect(parseAtFrame("f57", 24)).toBe(57);
    expect(parseAtFrame("2.5s", 24)).toBe(60);
    expect(parseFrameRange("10:22")).toEqual([10, 22]);
    expect(parseFrameRange("4..8")).toEqual([4, 8]);
    expect(parseCutFrames("24, 12, 24, 0")).toEqual([0, 12, 24]);
    expect(parseSetOverride("exposure=1.25")).toEqual(["exposure", 1.25]);
    expect(parseSetOverride("bloom=true")).toEqual(["bloom", true]);
    expect(parseSetOverride("look=warm_brass")).toEqual(["look", "warm_brass"]);

    const cap = parseCaptureArgs([
      "stage.ts",
      "--at=f57",
      "--subframes=8",
      "--shutter=0.5",
      "--hdr",
      "--tonemap=agx",
      "--exposure=1.4",
      "--set",
      "glaze=0.4",
      "--set=draft=false",
      "--cuts=0,57",
    ]);
    expect(cap.at).toBe("f57");
    expect(cap.subframes).toBe(8);
    expect(cap.shutter).toBe(0.5);
    expect(cap.hdr).toBe(true);
    expect(cap.tonemap).toBe("agx");
    expect(cap.exposure).toBe(1.4);
    expect(cap.params).toEqual({ glaze: 0.4, draft: false });
    expect(cap.cuts).toEqual([0, 57]);

    const rec = parseRecordArgs([
      "stage.ts",
      "--out=master.mp4",
      "--range=24:48",
      "--fps=24",
      "--10bit",
      "--codec=hevc",
      "--audio=score.wav",
      "--cuts=36",
      "--verify-delivery",
      "--max-duplicates=0",
      "--max-mad-outliers=0",
    ]);
    expect(rec.range).toEqual([24, 48]);
    expect(rec.tenBit).toBe(true);
    expect(rec.codec).toBe("hevc");
    expect(rec.audio).toBe("score.wav");
    expect(rec.verifyDelivery).toBe(true);

    expect(() => parseCaptureArgs(["stage.ts", "--shutter=1.5"])).toThrow();
    expect(() => parseSetOverride("badflag")).toThrow();
    expect(() => parseAtFrame("f", 24)).toThrow();
    expect(() => parseAtFrame("s", 24)).toThrow();
    expect(() => parseFrameRange(":5")).toThrow();
    expect(() => parseRecordArgs(["stage.ts", "--audio="])).toThrow();
    expect(() => parseRecordArgs(["stage.ts", "--shutter="])).toThrow();
    expect(() => parseRecordArgs(["stage.ts", "--set", "--fps=24"])).toThrow();
    expect(parseRecordArgs(["stage.ts", "--codec=prores"]).out).toBe("out.mov");
    expect(parseRecordArgs(["stage.ts", "--max-true-peak=-1.0"]).maxTruePeakDb).toBe(-1.0);
  });

  it("supports --at seek, --set params, and linear HDR sub-frame accumulation without stepping physics per sample", async () => {
    const dir = mkdtempSync(join(tmpdir(), "hull-cinema-hdr-"));
    try {
      const { device, counts } = createCinemaMockDevice((dst, w, h, bpr, isHdr, drawIdx) => {
        expect(isHdr).toBe(true);
        // Subframe 0 outputs linear 0.0, subframe 1 outputs linear 1.0 -> linear average = 0.5 -> sRGB ~188
        const lin = drawIdx % 2 === 0 ? 0.0 : 1.0;
        const hbits = float32ToFloat16Bits(lin);
        const aBits = float32ToFloat16Bits(1.0);
        const dv = new DataView(dst.buffer, dst.byteOffset, dst.byteLength);
        for (let y = 0; y < h; y += 1) {
          for (let x = 0; x < w; x += 1) {
            const off = y * bpr + x * 8;
            dv.setUint16(off, hbits, true);
            dv.setUint16(off + 2, hbits, true);
            dv.setUint16(off + 4, hbits, true);
            dv.setUint16(off + 6, aBits, true);
          }
        }
      });

      let seekedTo = -1;
      let stepCalls = 0;
      let renderSubframes = 0;
      let receivedParams: Record<string, unknown> = {};
      const outPng = join(dir, "still.png");

      const report = await captureHeadlessFrames({
        entry: "virtual.ts",
        root: dir,
        width: 16,
        height: 16,
        fps: 24,
        at: "f57",
        subframes: 2,
        shutter: 0.5,
        hdr: true,
        tonemap: "srgb",
        params: { glaze: 0.4, mode: "macro" },
        out: outPng,
        device,
        sceneFactory(ctx) {
          receivedParams = { ...ctx.params };
          expect(ctx.format).toBe("rgba16float");
          return {
            seek(frameIdx) {
              seekedTo = frameIdx;
            },
            step() {
              stepCalls += 1;
            },
            render(_enc, _view, _w, _h, frameIdx, info) {
              expect(frameIdx).toBe(57);
              expect(info?.subframeCount).toBe(2);
              renderSubframes += 1;
            },
          };
        },
      });

      expect(report.ok).toBe(true);
      expect(seekedTo).toBe(57);
      expect(stepCalls).toBe(0);
      expect(renderSubframes).toBe(2);
      expect(receivedParams).toEqual({ glaze: 0.4, mode: "macro" });
      expect(counts.tex).toBe(0);
      expect(counts.buf).toBe(0);

      const [r, g, b, a] = decodePngFirstPixel(new Uint8Array(readFileSync(outPng)));
      const expectedSrgb = Math.round(linearToSrgb(0.5) * 255); // ~188 (vs gamma average 128)
      expect(Math.abs(r - expectedSrgb)).toBeLessThanOrEqual(1);
      expect(g).toBe(r);
      expect(b).toBe(r);
      expect(a).toBe(255);
      expect(alignBytesPerRow(16, 8)).toBe(256);

      // Multi-frame --range with seek() must render exact consecutive frame indices [10, 11, 12]
      const renderedFrames: number[] = [];
      const steppedFrames: number[] = [];
      const rangeDev = createCinemaMockDevice((dst, w, h, bpr) => {
        dst.fill(180, 0, bpr * h);
      });
      const rangeReport = await captureHeadlessFrames({
        entry: "virtual.ts",
        root: dir,
        width: 16,
        height: 16,
        fps: 24,
        range: [10, 13],
        out: join(dir, "range-frames"),
        device: rangeDev.device,
        sceneFactory: () => ({
          seek() {},
          step(_dt, f) {
            steppedFrames.push(f);
          },
          render(_enc, _view, _w, _h, f) {
            renderedFrames.push(f);
          },
        }),
      });
      expect(rangeReport.ok).toBe(true);
      expect(renderedFrames).toEqual([10, 11, 12]);
      expect(steppedFrames).toEqual([11, 12]);

      // --at=0 MUST still invoke seek(0, 0) and --range=10:15 --step-every=2 MUST stay inside [10, 15) + reset on cut 11
      const atZeroEvents: string[] = [];
      await captureHeadlessFrames({
        entry: "virtual.ts",
        root: dir,
        width: 16,
        height: 16,
        fps: 24,
        at: 0,
        out: join(dir, "at0.png"),
        device: rangeDev.device,
        sceneFactory: () => ({
          seek(f) {
            atZeroEvents.push(`seek:${f}`);
          },
          step(_dt, f) {
            atZeroEvents.push(`step:${f}`);
          },
          render(_enc, _view, _w, _h, f) {
            atZeroEvents.push(`render:${f}`);
          },
        }),
      });
      expect(atZeroEvents).toEqual(["seek:0", "render:0"]);

      const sparseFrames: number[] = [];
      const sparseResets: boolean[] = [];
      await captureHeadlessFrames({
        entry: "virtual.ts",
        root: dir,
        width: 16,
        height: 16,
        fps: 24,
        range: [10, 15],
        stepEvery: 2,
        cuts: [11],
        out: join(dir, "sparse"),
        device: rangeDev.device,
        sceneFactory: () => ({
          seek() {},
          step() {},
          render(_enc, _view, _w, _h, f, info) {
            sparseFrames.push(f);
            sparseResets.push(Boolean(info?.resetHistory));
          },
        }),
      });
      expect(sparseFrames).toEqual([10, 12, 14]);
      expect(sparseResets).toEqual([true, true, false]);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("requests shader-f16 and float32-filterable when Dawn adapter advertises them", async () => {
    const { device } = createCinemaMockDevice(() => {});
    let requested: readonly string[] | undefined;
    const adapter: DawnAdapterLike = {
      features: new Set(["timestamp-query", "shader-f16", "float32-filterable"]),
      async requestDevice(desc) {
        requested = desc?.requiredFeatures;
        return device;
      },
    };
    await requestDawnDevice(adapter);
    expect(requested).toEqual(["timestamp-query", "shader-f16", "float32-filterable"]);
  });

  it("records a 10-bit BT.709 MP4 with muxed 24-bit WAV audio and passes live ffprobe + delivery gates (with negative controls)", async () => {
    const dir = mkdtempSync(join(tmpdir(), "hull-cinema-record-"));
    try {
      // Synthesize a clean 1.0s stereo 48 kHz 24-bit WAV tone at ~-16 LUFS
      const sr = 48000;
      const samples = new Float32Array(sr * 2);
      for (let i = 0; i < sr; i += 1) {
        const s = 0.16 * Math.sin((2 * Math.PI * 440 * i) / sr);
        samples[i * 2] = s;
        samples[i * 2 + 1] = s;
      }
      const wavPath = join(dir, "score.wav");
      writeFileSync(wavPath, encodeWavPcm24(samples, { sampleRate: sr, channels: 2 }));

      // 24 frames @ 24 fps = 1.0s with an intentional cut at frame 12
      const makeDevice = (injectDuplicateAt: number | null) =>
        createCinemaMockDevice((dst, w, h, bpr, _isHdr, drawIdx) => {
          const eff = injectDuplicateAt !== null && drawIdx === injectDuplicateAt ? drawIdx - 1 : drawIdx;
          const phase = eff >= 12 ? 120 + (eff - 12) * 8 : eff * 8;
          for (let y = 0; y < h; y += 1) {
            for (let x = 0; x < w; x += 1) {
              const off = y * bpr + x * 4;
              dst[off] = (30 + phase + x) & 0xff;
              dst[off + 1] = (40 + phase + y) & 0xff;
              dst[off + 2] = (70 + phase) & 0xff;
              dst[off + 3] = 255;
            }
          }
        });

      const outMp4 = join(dir, "master.mp4");
      const { device, counts } = makeDevice(null);
      const report = await recordHeadlessVideo({
        entry: "virtual.ts",
        root: dir,
        width: 64,
        height: 48,
        frames: 24,
        fps: 24,
        tenBit: true,
        codec: "h264",
        audio: wavPath,
        cuts: [12],
        verifyDelivery: true,
        out: outMp4,
        device,
        sceneFactory: () => ({ step() {}, render() {} }),
      });

      expect(report.ok).toBe(true);
      expect(existsSync(outMp4)).toBe(true);
      expect(counts.tex).toBe(0);
      expect(counts.buf).toBe(0);
      expect(report.delivery?.ok).toBe(true);
      expect(report.delivery?.video.duplicateFrames).toEqual([]);
      expect(report.delivery?.video.madOutliers).toEqual([]);
      expect(report.delivery?.audio?.clippedSamples).toBe(0);
      expect(report.delivery?.audio?.durationDeltaSec).toBeLessThan(0.01);
      expect(report.delivery?.container?.ok).toBe(true);
      expect(report.delivery?.container?.moovBeforeMdat).toBe(true);
      expect(report.delivery?.container?.pixFmt).toBe("yuv420p10le");
      expect(report.delivery?.container?.colorSpace).toBe("bt709");
      expect(report.delivery?.container?.hasAudio).toBe(true);

      // Negative control: inject a duplicate frame -> verifyDelivery MUST fail closed!
      const badOut = join(dir, "bad.mp4");
      const bad = makeDevice(7);
      const badReport = await recordHeadlessVideo({
        entry: "virtual.ts",
        root: dir,
        width: 64,
        height: 48,
        frames: 24,
        fps: 24,
        cuts: [12],
        verifyDelivery: true,
        out: badOut,
        device: bad.device,
        sceneFactory: () => ({ step() {}, render() {} }),
      });
      expect(badReport.ok).toBe(false);
      expect(badReport.delivery?.ok).toBe(false);
      expect(badReport.delivery?.video.duplicateFrames).toEqual([7]);

      // Exact repeating-decimal cut keyframe test (10/24 = 0.416666...) must land on exact frame 10
      const cutOut = join(dir, "cuts24.mp4");
      const cutDev = makeDevice(null);
      await recordHeadlessVideo({
        entry: "virtual.ts",
        root: dir,
        width: 64,
        height: 48,
        frames: 24,
        fps: 24,
        cuts: [10, 20],
        verifyDelivery: true,
        out: cutOut,
        device: cutDev.device,
        sceneFactory: () => ({ step() {}, render() {} }),
      });
      const kfOut = execFileSync(
        "ffprobe",
        ["-v", "error", "-select_streams", "v:0", "-show_entries", "frame=key_frame", "-of", "csv=p=0", cutOut],
        { encoding: "utf8" },
      );
      const keyIndices = kfOut
        .trim()
        .split("\n")
        .map((l, idx) => (l.split(",")[0]?.trim() === "1" ? idx : -1))
        .filter((idx) => idx >= 0);
      expect(keyIndices).toEqual([0, 10, 20]);

      // Truncated MP4 MUST fail verifyEncodedContainer via -count_frames / atom bounds
      truncateSync(cutOut, statSync(cutOut).size - 80);
      const truncCheck = verifyEncodedContainer(cutOut, {
        expectedWidth: 64,
        expectedHeight: 48,
        expectedFrames: 24,
        expectedFps: 24,
        expectedCodec: "h264",
        expectAudio: false,
        expect10Bit: false,
      });
      expect(truncCheck.ok).toBe(false);

      // Full-precision duplicate detector: 10-bit +64 step and chroma-only swap are NOT duplicates
      const tracker16 = new FrameContinuityTracker(2, 2);
      for (const v of [32768, 32832, 32896]) {
        const buf = new Uint8Array(2 * 2 * 6);
        const dv = new DataView(buf.buffer);
        for (let p = 0; p < 4; p += 1) {
          dv.setUint16(p * 6, v, true);
          dv.setUint16(p * 6 + 2, v, true);
          dv.setUint16(p * 6 + 4, v, true);
        }
        tracker16.pushRgb48Le(buf, v);
      }
      expect(tracker16.finish().duplicateFrames).toEqual([]);

      const tracker8 = new FrameContinuityTracker(1, 1);
      tracker8.pushRgba8(new Uint8Array([255, 0, 0, 255]), 0);
      tracker8.pushRgba8(new Uint8Array([0, 75, 0, 255]), 1);
      expect(tracker8.finish().duplicateFrames).toEqual([]);

      // ProRes rejects .mp4 before spawn and passes .mov with +faststart
      await expect(
        recordHeadlessVideo({
          entry: "virtual.ts",
          root: dir,
          width: 64,
          height: 48,
          frames: 4,
          fps: 24,
          codec: "prores",
          out: join(dir, "bad.mp4"),
          device: makeDevice(null).device,
          sceneFactory: () => ({ step() {}, render() {} }),
        }),
      ).rejects.toThrow("QuickTime container (.mov)");

      // Thrown seek cleans up leak-guard instrumentation and error listeners
      let listeners = 0;
      const errMock = makeDevice(null);
      const instrumentedDev: HeadlessDeviceLike = {
        ...errMock.device,
        addEventListener: () => { listeners += 1; },
        removeEventListener: () => { listeners -= 1; },
      };
      const origCreateBuffer = instrumentedDev.createBuffer;
      await expect(
        recordHeadlessVideo({
          entry: "virtual.ts",
          root: dir,
          width: 64,
          height: 48,
          frames: 2,
          at: 2,
          out: join(dir, "fail.mp4"),
          device: instrumentedDev,
          sceneFactory: () => ({
            seek() { throw new Error("seek boom"); },
            render() {},
          }),
        }),
      ).rejects.toThrow("seek boom");
      expect(listeners).toBe(0);
      expect(instrumentedDev.createBuffer).toBe(origCreateBuffer);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 20_000);

  it("enforces 2D 4K dispatch bounds, storage buffer limits, incomplete-device fallback, WGSL checks, and fault rollback", () => {
    // 1. 2D dispatch stays strictly <= 65535 per dimension at 4K UHD, DCI 4K, and 8K for both rgba8 & rgb48le
    for (const [w, h] of [[2048, 2048], [3840, 2160], [4096, 2160], [7680, 4320]] as const) {
      const [rx, ry] = computeResolveDispatch2D(w, h, "rgba8");
      expect(rx).toBeLessThanOrEqual(65535);
      expect(ry).toBeLessThanOrEqual(65535);
      expect(rx * 8).toBeGreaterThanOrEqual(w);
      expect(ry * 8).toBeGreaterThanOrEqual(h);
      const [px, py] = computeResolveDispatch2D(w, h, "rgb48le");
      expect(px).toBeLessThanOrEqual(65535);
      expect(py).toBeLessThanOrEqual(65535);
      expect(px * py * 64).toBeGreaterThanOrEqual((w * h) / 2);
    }

    // 2. Storage buffer binding limit check: DCI 4K (141.5 MB) rejected at 128 MiB default, accepted at 256 MiB
    const base = createCinemaMockDevice(() => {}).device;
    const makeComputeDev = (maxStorage: number, hasComputePass: boolean, hasCopyBuf: boolean): HeadlessDeviceLike => ({
      ...base,
      limits: { maxStorageBufferBindingSize: maxStorage, maxBufferSize: Math.max(maxStorage, 268_435_456) },
      createComputePipeline() { throw new Error("not called"); },
      createCommandEncoder() {
        const enc = base.createCommandEncoder();
        return {
          ...enc,
          ...(hasComputePass ? { beginComputePass() { throw new Error("not called"); } } : {}),
          ...(hasCopyBuf ? { copyBufferToBuffer() {} } : {}),
        };
      },
    });
    expect(supportsGpuFrameAccumulator(makeComputeDev(134_217_728, true, true), 3840, 2160, "rgba8")).toBe(true);
    expect(supportsGpuFrameAccumulator(makeComputeDev(134_217_728, true, true), 4096, 2160, "rgb48le")).toBe(false);
    expect(supportsGpuFrameAccumulator(makeComputeDev(268_435_456, true, true), 4096, 2160, "rgb48le")).toBe(true);
    // Partial mock devices missing beginComputePass or copyBufferToBuffer fall back cleanly to CPU
    expect(supportsGpuFrameAccumulator(makeComputeDev(134_217_728, false, true), 64, 64, "rgba8")).toBe(false);
    expect(supportsGpuFrameAccumulator(makeComputeDev(134_217_728, true, false), 64, 64, "rgba8")).toBe(false);

    // 3. Offline WGSL verification
    const hullBin = resolve(import.meta.dir, "../../../zig-out/bin/hull");
    if (existsSync(hullBin)) {
      const dir = mkdtempSync(join(tmpdir(), "hull-vite-gpu-accum-wgsl-"));
      try {
        const wgslPath = join(dir, "gpu_accum.wgsl");
        writeFileSync(wgslPath, GPU_FRAME_ACCUM_WGSL, "utf8");
        const out = execFileSync(hullBin, ["check", "--wgsl", "--json", wgslPath], { encoding: "utf8" });
        const parsed: unknown = JSON.parse(out);
        expect(typeof parsed === "object" && parsed !== null && "ok" in parsed && parsed.ok === true).toBe(true);
        if (typeof parsed === "object" && parsed !== null && "diagnostics" in parsed && Array.isArray(parsed.diagnostics)) {
          expect(parsed.diagnostics).toEqual([]);
        }
      } finally {
        rmSync(dir, { recursive: true, force: true });
      }
    }

    // 4. Transactional rollback: fail on 3rd createBuffer -> first 2 buffers MUST be destroyed!
    let liveBufs = 0;
    let createCount = 0;
    const dummyTex = base.createTexture({ size: { width: 16, height: 16 }, format: "rgba16float", usage: 0x15 });
    const dummyView = dummyTex.createView();
    const faultDev: HeadlessDeviceLike = {
      ...base,
      createBuffer() {
        createCount += 1;
        if (createCount === 3) throw new Error("OOM on outBuf");
        liveBufs += 1;
        return {
          destroy() { liveBufs -= 1; },
          async mapAsync() {},
          getMappedRange() { return new ArrayBuffer(0); },
          unmap() {},
        };
      },
      createComputePipeline() {
        throw new Error("should not reach pipeline");
      },
    };
    try {
      expect(() =>
        createGpuFrameAccumulator({
          device: faultDev,
          colorView: dummyView,
          width: 16,
          height: 16,
          subframes: 4,
          isHdr: true,
          tonemap: "agx",
          exposure: 1.0,
          outputFormat: "rgb48le",
        }),
      ).toThrow("OOM on outBuf");
      expect(liveBufs).toBe(0);
    } finally {
      dummyTex.destroy();
    }
  });

  it("matches CPU HDR->AgX and 10-bit RGB48LE encode on real Dawn/Metal GPU when webgpu is installed", async () => {
    const req = createRequire(import.meta.url);
    let dawnPath: string | null = process.env["HULL_DAWN_WEBGPU_PATH"] ?? null;
    if (!dawnPath) {
      try {
        dawnPath = req.resolve("webgpu");
      } catch {
        dawnPath = null;
      }
    }
    if (!dawnPath || !existsSync(dawnPath)) return;

    const isHeadlessDev = (v: unknown): v is HeadlessDeviceLike =>
      typeof v === "object" &&
      v !== null &&
      "createBuffer" in v &&
      "createTexture" in v &&
      "createCommandEncoder" in v &&
      "queue" in v;

    const dawnMod: unknown = await import(pathToFileURL(dawnPath).href);
    if (typeof dawnMod !== "object" || dawnMod === null || !("create" in dawnMod) || typeof dawnMod.create !== "function") return;
    const gpuObj: unknown = dawnMod.create([]);
    if (typeof gpuObj !== "object" || gpuObj === null || !("requestAdapter" in gpuObj) || typeof gpuObj.requestAdapter !== "function") return;
    const adapter: unknown = await gpuObj.requestAdapter();
    if (typeof adapter !== "object" || adapter === null || !("requestDevice" in adapter) || typeof adapter.requestDevice !== "function") return;
    const rawDev: unknown = await adapter.requestDevice({});
    if (!isHeadlessDev(rawDev)) return;
    const device = rawDev;

    const dir = mkdtempSync(join(tmpdir(), "hull-vite-gpu-accum-dawn-"));
    try {
      const outPng = join(dir, "hdr-agx.png");
      // Clear 4 subframes to linear (2.0, 0.4, 0.1) & (0.2, 0.8, 0.5) alternating -> mean (1.1, 0.6, 0.3)
      const capReport = await captureHeadlessFrames({
        entry: "virtual.ts",
        root: dir,
        width: 16,
        height: 16,
        fps: 24,
        frames: 1,
        subframes: 4,
        shutter: 0.5,
        hdr: true,
        tonemap: "agx",
        exposure: 1.25,
        out: outPng,
        device,
        sceneFactory: () => ({
          render(enc, view, _w, _h, _f, info) {
            const odd = ((info?.subframeIndex ?? 0) & 1) === 1;
            const pass = enc.beginRenderPass({
              colorAttachments: [{
                view,
                loadOp: "clear",
                storeOp: "store",
                clearValue: odd ? { r: 0.2, g: 0.8, b: 0.5, a: 1 } : { r: 2.0, g: 0.4, b: 0.1, a: 1 },
              }],
            });
            pass.end();
          },
        }),
      });
      expect(capReport.ok).toBe(true);
      expect(capReport.gpuErrors).toEqual([]);
      expect(capReport.gpuResources).toMatchObject({ liveBuffers: 0, liveTextures: 0, msaaStoreViolations: 0 });

      const [r, g, b, a] = decodePngFirstPixel(new Uint8Array(readFileSync(outPng)));
      const [er, eg, eb] = agxTonemapSrgb(1.1, 0.6, 0.3, 1.25);
      expect(Math.abs(r - Math.round(er * 255))).toBeLessThanOrEqual(1);
      expect(Math.abs(g - Math.round(eg * 255))).toBeLessThanOrEqual(1);
      expect(Math.abs(b - Math.round(eb * 255))).toBeLessThanOrEqual(1);
      expect(a).toBe(255);

      // End-to-end 10-bit HEVC recording via GPU RGB48LE accumulator + double-buffered staging + --verify-delivery
      const outMp4 = join(dir, "gpu-accum-10bit.mp4");
      const recReport = await recordHeadlessVideo({
        entry: "virtual.ts",
        root: dir,
        width: 32,
        height: 32,
        fps: 24,
        frames: 6,
        subframes: 4,
        shutter: 0.5,
        hdr: true,
        tonemap: "agx",
        tenBit: true,
        codec: "hevc",
        verifyDelivery: true,
        out: outMp4,
        device,
        sceneFactory: () => ({
          step() {},
          render(enc, view, _w, _h, frameIdx, info) {
            const v = 0.2 + frameIdx * 0.25 + (info?.subframeIndex ?? 0) * 0.05;
            const pass = enc.beginRenderPass({
              colorAttachments: [{
                view,
                loadOp: "clear",
                storeOp: "store",
                clearValue: { r: v, g: v * 0.6, b: v * 0.3, a: 1 },
              }],
            });
            pass.end();
          },
        }),
      });
      expect(recReport.ok).toBe(true);
      expect(recReport.gpuErrors).toEqual([]);
      expect(recReport.gpuResources).toMatchObject({ liveBuffers: 0, liveTextures: 0, msaaStoreViolations: 0 });
      expect(recReport.delivery?.ok).toBe(true);
      expect(recReport.delivery?.container?.pixFmt).toBe("yuv420p10le");
      expect(recReport.delivery?.container?.frames).toBe(6);
      expect(recReport.delivery?.container?.moovBeforeMdat).toBe(true);
    } finally {
      rmSync(dir, { recursive: true, force: true });
      device.destroy?.();
    }
    void gpuObj;
  }, 30_000);
});
