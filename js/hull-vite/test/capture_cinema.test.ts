import { describe, expect, it } from "bun:test";
import { existsSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { inflateSync } from "node:zlib";
import {
  alignBytesPerRow,
  captureHeadlessFrames,
  encodeWavPcm24,
  linearToSrgb,
  parseAtFrame,
  parseCaptureArgs,
  parseCutFrames,
  parseFrameRange,
  parseRecordArgs,
  parseSetOverride,
  recordHeadlessVideo,
  requestDawnDevice,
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
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 20_000);
});
