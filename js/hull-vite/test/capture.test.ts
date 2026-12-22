import { describe, expect, it } from "bun:test";
import { chmodSync, existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { inflateSync } from "node:zlib";
import {
  alignBytesPerRow,
  captureHeadlessFrames,
  formatCaptureHelp,
  formatCaptureReport,
  formatRecordHelp,
  formatRecordReport,
  formatSmokeHelp,
  formatSmokeReport,
  minifyWgsl,
  parseCaptureArgs,
  parseRecordArgs,
  parseSmokeArgs,
  recordHeadlessVideo,
  requestDawnDevice,
  runDevSmokeCheck,
  unpackAlignedRgbaRows,
  type DawnAdapterLike,
  type HeadlessCommandEncoderLike,
  type HeadlessDeviceLike,
  type HeadlessGpuErrorEventLike,
  type HeadlessReadbackBufferLike,
  type HeadlessTextureLike,
} from "../src/index";
import { runCli } from "../src/cli";
import { encodeRgbaPng } from "../src/png";

const REPO_ROOT = resolve(import.meta.dir, "..", "..", "..");
const LOCAL_HULL_BIN = join(REPO_ROOT, "zig-out", "bin", "hull");

interface FakeDeviceState {
  texturesCreated: number;
  texturesDestroyed: number;
  buffersCreated: number;
  buffersDestroyed: number;
  bindGroupsCreated: number;
  pipelinesCreated: number;
  currentFrame: number;
  width: number;
  height: number;
}

function createFakeHeadlessDevice(width: number, height: number): {
  readonly device: HeadlessDeviceLike;
  readonly state: FakeDeviceState;
} {
  const state: FakeDeviceState = {
    texturesCreated: 0,
    texturesDestroyed: 0,
    buffersCreated: 0,
    buffersDestroyed: 0,
    bindGroupsCreated: 0,
    pipelinesCreated: 0,
    currentFrame: 0,
    width,
    height,
  };

  const backings = new Map<HeadlessReadbackBufferLike, Uint8Array>();

  const device: HeadlessDeviceLike = {
    queue: {
      submit() {
        // Commands applied synchronously during copyTextureToBuffer in this mock.
      },
      writeBuffer() {
        // Uniform write accepted.
      },
    },
    createTexture(): HeadlessTextureLike {
      state.texturesCreated += 1;
      let destroyed = false;
      return {
        createView() {
          return {} as GPUTextureView;
        },
        destroy() {
          if (!destroyed) {
            destroyed = true;
            state.texturesDestroyed += 1;
          }
        },
      };
    },
    createBuffer(desc): HeadlessReadbackBufferLike {
      state.buffersCreated += 1;
      let destroyed = false;
      const backing = new Uint8Array(desc.size);
      let mapped: ArrayBuffer | null = null;
      const handle: HeadlessReadbackBufferLike = {
        async mapAsync() {
          // Immediately ready in mock.
        },
        getMappedRange(offset = 0, size = backing.byteLength - offset) {
          mapped = backing.buffer.slice(offset, offset + size);
          return mapped;
        },
        unmap() {
          // Dawn detaches the range. Zeros make a read after unmap visible.
          if (mapped) new Uint8Array(mapped).fill(0);
          mapped = null;
        },
        destroy() {
          if (!destroyed) {
            destroyed = true;
            state.buffersDestroyed += 1;
          }
        },
      };
      backings.set(handle, backing);
      return handle;
    },
    createBindGroup() {
      state.bindGroupsCreated += 1;
      return {} as GPUBindGroup;
    },
    createShaderModule() {
      return {} as GPUShaderModule;
    },
    createRenderPipeline() {
      state.pipelinesCreated += 1;
      return {
        getBindGroupLayout() {
          return {} as GPUBindGroupLayout;
        },
      } as GPURenderPipeline;
    },
    createCommandEncoder(): HeadlessCommandEncoderLike {
      return {
        beginRenderPass() {
          return {
            setPipeline() {},
            setBindGroup() {},
            draw() {},
            end() {},
          } as GPURenderPassEncoder;
        },
        copyTextureToBuffer(_src, dst, copySize) {
          const data = backings.get(dst.buffer);
          if (!data) throw new Error("copyTextureToBuffer: unknown destination buffer");
          const bpr = dst.bytesPerRow;
          const f = state.currentFrame;
          // Paint a smooth anti-aliased moving orb on a dark gradient so hull vqa sees realistic motion.
          const cx = 24 + f * 2;
          const cy = 28 + f;
          for (let y = 0; y < copySize.height; y += 1) {
            for (let x = 0; x < copySize.width; x += 1) {
              const off = y * bpr + x * 4;
              const dx = x - cx;
              const dy = y - cy;
              const dist = Math.hypot(dx, dy);
              const glow = Math.max(0, 1 - dist / 14);
              const s = glow * glow * (3 - 2 * glow);
              data[off] = Math.round(18 + (x * 90) / copySize.width + s * 165);
              data[off + 1] = Math.round(24 + (y * 80) / copySize.height + s * 140);
              data[off + 2] = Math.round(48 + s * 180);
              data[off + 3] = 255;
            }
          }
          state.currentFrame += 1;
        },
        finish() {
          return {} as GPUCommandBuffer;
        },
      };
    },
  };

  return { device, state };
}

describe("headless GPU capture, PNG encoder, and video recorder", () => {
  it("encodes valid RGBA8 PNGs and strips 256-byte row alignment padding", () => {
    expect(alignBytesPerRow(64)).toBe(256);
    expect(alignBytesPerRow(65)).toBe(512);
    expect(alignBytesPerRow(1280)).toBe(5120);

    const w = 13;
    const h = 7;
    const bpr = alignBytesPerRow(w);
    const padded = new Uint8Array(bpr * h);
    padded.fill(0xaa);
    for (let y = 0; y < h; y += 1) {
      for (let x = 0; x < w; x += 1) {
        const off = y * bpr + x * 4;
        padded[off] = (x * 19) & 0xff;
        padded[off + 1] = (y * 31) & 0xff;
        padded[off + 2] = ((x + y) * 11) & 0xff;
        padded[off + 3] = 255;
      }
    }

    const packed = unpackAlignedRgbaRows(padded, w, h, bpr);
    expect(packed.byteLength).toBe(w * h * 4);
    expect(packed[0]).toBe(0);
    expect(packed[3]).toBe(255);

    const png = encodeRgbaPng(packed, w, h);
    // PNG signature
    expect(Array.from(png.subarray(0, 8))).toEqual([137, 80, 78, 71, 13, 10, 26, 10]);
    const dv = new DataView(png.buffer, png.byteOffset, png.byteLength);
    // IHDR length = 13, type = IHDR, dims = 13x7
    expect(dv.getUint32(8, false)).toBe(13);
    expect(Buffer.from(png.subarray(12, 16)).toString("ascii")).toBe("IHDR");
    expect(dv.getUint32(16, false)).toBe(w);
    expect(dv.getUint32(20, false)).toBe(h);
    // Extract IDAT and verify deflate round-trips back to exact scanlines
    const idatLen = dv.getUint32(33, false);
    expect(Buffer.from(png.subarray(37, 41)).toString("ascii")).toBe("IDAT");
    const inflated = inflateSync(png.subarray(41, 41 + idatLen));
    expect(inflated.byteLength).toBe((w * 4 + 1) * h);
    expect(inflated[0]).toBe(0);
    expect(inflated[1]).toBe(packed[0]);
    expect(inflated[4]).toBe(packed[3]);
  });

  it("parses capture and record CLI args and rejects invalid flags", () => {
    expect(parseCaptureArgs(["--help"]).help).toBe(true);
    expect(formatCaptureHelp()).toContain("hull-vite capture");
    expect(parseRecordArgs(["--help"]).help).toBe(true);
    expect(formatRecordHelp()).toContain("hull-vite record");

    const cap = parseCaptureArgs([
      "scene/stage.mjs",
      "--width=640",
      "--height=360",
      "--frames=4",
      "--warmup=2",
      "--step-every=10",
      "--fps=120",
      "--out=qa/frames",
      "--vqa",
      "--json",
    ]);
    expect(cap.entry).toBe("scene/stage.mjs");
    expect(cap.width).toBe(640);
    expect(cap.height).toBe(360);
    expect(cap.frames).toBe(4);
    expect(cap.warmupFrames).toBe(2);
    expect(cap.stepEvery).toBe(10);
    expect(cap.fps).toBe(120);
    expect(cap.vqa).toBe(true);
    expect(cap.json).toBe(true);

    const rec = parseRecordArgs([
      "scene/stage.mjs",
      "--out=out.mp4",
      "--width=1280",
      "--height=720",
      "--duration=3.5",
      "--fps=60",
      "--crf=20",
    ]);
    expect(rec.entry).toBe("scene/stage.mjs");
    expect(rec.out).toBe("out.mp4");
    expect(rec.duration).toBe(3.5);
    expect(rec.crf).toBe(20);

    expect(() => parseCaptureArgs(["--frames=0", "a.mjs"])).toThrow();
    expect(() => parseCaptureArgs(["--bogus", "a.mjs"])).toThrow();
    expect(() => parseRecordArgs(["--out=a.mp4"])).toThrow();
  });

  it("captures multi-frame PNGs, runs live hull vqa contact sheet, and enforces 0 GPU leaks", async () => {
    const dir = mkdtempSync(join(tmpdir(), "hull-capture-test-"));
    try {
      const { device, state } = createFakeHeadlessDevice(64, 64);
      let steps = 0;
      let disposed = false;

      const report = await captureHeadlessFrames({
        entry: "virtual-stage.mjs",
        root: dir,
        width: 64,
        height: 64,
        frames: 3,
        warmupFrames: 1,
        stepEvery: 2,
        fps: 60,
        out: join(dir, "frames"),
        vqa: true,
        expectMotion: true,
        hullBin: LOCAL_HULL_BIN,
        device,
        sceneFactory() {
          return {
            step() {
              steps += 1;
            },
            render() {},
            dispose() {
              disposed = true;
            },
          };
        },
      });

      expect(report.ok).toBe(true);
      expect(report.frames.length).toBe(3);
      for (const f of report.frames) {
        expect(existsSync(f)).toBe(true);
      }
      expect(report.contactSheet).toBeDefined();
      expect(report.contactSheet && existsSync(report.contactSheet)).toBe(true);
      expect(report.vqa).toBeDefined();
      // 1 warmup + 1 (frame 0) + 2 (frame 1) + 2 (frame 2) = 6 steps
      expect(steps).toBe(6);
      expect(disposed).toBe(true);
      expect(report.gpuResources.liveTextures).toBe(0);
      expect(report.gpuResources.liveBuffers).toBe(0);
      expect(state.texturesCreated).toBe(state.texturesDestroyed);
      expect(state.buffersCreated).toBe(state.buffersDestroyed);
      expect(formatCaptureReport(report)).toContain("[hull-vite capture] PASS");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("cleans up all GPU resources when scene.render throws mid-capture", async () => {
    const dir = mkdtempSync(join(tmpdir(), "hull-capture-err-"));
    try {
      const { device, state } = createFakeHeadlessDevice(32, 32);
      let sceneDisposed = false;

      await expect(
        captureHeadlessFrames({
          entry: "boom.mjs",
          root: dir,
          width: 32,
          height: 32,
          frames: 2,
          out: join(dir, "out"),
          device,
          sceneFactory() {
            return {
              render(_enc, _view, _w, _h, idx) {
                if (idx === 1) throw new Error("render boom");
              },
              dispose() {
                sceneDisposed = true;
              },
            };
          },
        }),
      ).rejects.toThrow("render boom");

      expect(sceneDisposed).toBe(true);
      expect(state.texturesCreated).toBe(state.texturesDestroyed);
      expect(state.buffersCreated).toBe(state.buffersDestroyed);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("captures a standalone .wgsl shader after running offline hull check --wgsl", async () => {
    const dir = mkdtempSync(join(tmpdir(), "hull-capture-wgsl-"));
    try {
      const wgslPath = join(dir, "gradient.wgsl");
      writeFileSync(
        wgslPath,
        `struct Uniforms {
  time: f32,
  width: f32,
  height: f32,
  frame: f32,
}
@group(0) @binding(0) var<uniform> u: Uniforms;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let uv = pos.xy / vec2<f32>(max(u.width, 1.0), max(u.height, 1.0));
  return vec4<f32>(uv.x, uv.y, 0.5 + 0.5 * sin(u.time), 1.0);
}
`,
        "utf8",
      );

      const { device, state } = createFakeHeadlessDevice(64, 48);
      const outPng = join(dir, "shot.png");
      const report = await captureHeadlessFrames({
        entry: wgslPath,
        root: dir,
        width: 64,
        height: 48,
        frames: 1,
        out: outPng,
        hullBin: LOCAL_HULL_BIN,
        device,
      });

      expect(report.ok).toBe(true);
      expect(report.frames).toEqual([outPng]);
      expect(existsSync(outPng)).toBe(true);
      expect(state.pipelinesCreated).toBe(1);
      expect(state.bindGroupsCreated).toBe(1);
      expect(state.texturesCreated).toBe(state.texturesDestroyed);
      expect(state.buffersCreated).toBe(state.buffersDestroyed);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("pipes exact raw RGBA8 frames to ffmpeg in recordHeadlessVideo and destroys all GPU resources", async () => {
    const dir = mkdtempSync(join(tmpdir(), "hull-record-test-"));
    try {
      const fakeFfmpeg = join(dir, "fake-ffmpeg.mjs");
      const outFile = join(dir, "demo.mp4");
      writeFileSync(
        fakeFfmpeg,
        `#!/usr/bin/env node
import { writeFileSync } from "node:fs";
const outPath = process.argv[process.argv.length - 1];
const chunks = [];
process.stdin.on("data", (c) => chunks.push(c));
process.stdin.on("end", () => {
  const total = Buffer.concat(chunks);
  writeFileSync(outPath, JSON.stringify({ bytes: total.byteLength, argv: process.argv.slice(2) }));
});
`,
        "utf8",
      );
      chmodSync(fakeFfmpeg, 0o755);

      const { device, state } = createFakeHeadlessDevice(32, 24);
      const report = await recordHeadlessVideo({
        entry: "virtual-stage.mjs",
        root: dir,
        width: 32,
        height: 24,
        frames: 5,
        fps: 30,
        out: outFile,
        ffmpegBin: fakeFfmpeg,
        device,
        sceneFactory() {
          return {
            step() {},
            render() {},
          };
        },
      });

      expect(report.ok).toBe(true);
      expect(report.framesRendered).toBe(5);
      expect(report.gpuResources.liveTextures).toBe(0);
      expect(report.gpuResources.liveBuffers).toBe(0);
      expect(state.texturesCreated).toBe(state.texturesDestroyed);
      expect(state.buffersCreated).toBe(state.buffersDestroyed);
      expect(formatRecordReport(report)).toContain("[hull-vite record] PASS");

      const recorded = JSON.parse(readFileSync(outFile, "utf8")) as { bytes: number; argv: string[] };
      expect(recorded.bytes).toBe(5 * 32 * 24 * 4);
      expect(recorded.argv).toContain("rawvideo");
      expect(recorded.argv).toContain("32x24");
      // Untagged BT.601 output shows wrong colors in players that decode HD video as BT.709.
      expect(recorded.argv[recorded.argv.indexOf("-vf") + 1]).toBe(
        "scale=out_color_matrix=bt709:out_range=tv,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709",
      );
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("fails closed on frozen frames when --vqa --expect-motion is enabled", async () => {
    const dir = mkdtempSync(join(tmpdir(), "hull-capture-frozen-"));
    try {
      const { device, state } = createFakeHeadlessDevice(64, 64);
      const report = await captureHeadlessFrames({
        entry: "frozen.mjs",
        root: dir,
        width: 64,
        height: 64,
        frames: 2,
        out: join(dir, "frames"),
        vqa: true,
        expectMotion: true,
        hullBin: LOCAL_HULL_BIN,
        device,
        sceneFactory() {
          return {
            render() {
              // Reset frame counter so both captured frames are identical -> frozen.
              state.currentFrame = 0;
            },
          };
        },
      });

      expect(report.ok).toBe(false);
      expect(report.vqa?.ok).toBe(false);
      expect(report.gpuResources.liveTextures).toBe(0);
      expect(report.gpuResources.liveBuffers).toBe(0);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("reports uncaptured WebGPU errors and sets ok to false", async () => {
    const dir = mkdtempSync(join(tmpdir(), "hull-capture-gpu-error-"));
    try {
      const { device } = createFakeHeadlessDevice(32, 32);
      const listeners = new Set<(event: HeadlessGpuErrorEventLike) => void>();
      let prevented = 0;
      const report = await captureHeadlessFrames({
        entry: "invalid.mjs",
        root: dir,
        width: 32,
        height: 32,
        frames: 2,
        out: join(dir, "out"),
        device: {
          ...device,
          addEventListener: (_type, listener) => listeners.add(listener),
          removeEventListener: (_type, listener) => listeners.delete(listener),
        },
        sceneFactory: () => ({
          render() {
            for (const listener of listeners) {
              listener({ error: { message: "Invalid ShaderModule" }, preventDefault: () => (prevented += 1) });
            }
          },
        }),
      });

      expect(report.gpuErrors).toEqual(["Invalid ShaderModule"]);
      expect(report.ok).toBe(false);
      expect(formatCaptureReport(report)).toContain("Invalid ShaderModule");
      expect(prevented).toBe(2);
      expect(listeners.size).toBe(0);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("does not release mapped memory while the encoder pipe still holds the frame", async () => {
    const dir = mkdtempSync(join(tmpdir(), "hull-record-unmap-"));
    try {
      const slowFfmpeg = join(dir, "slow-ffmpeg.mjs");
      const outFile = join(dir, "raw.bin");
      writeFileSync(
        slowFfmpeg,
        `#!/usr/bin/env node
import { writeFileSync } from "node:fs";
const chunks = [];
setTimeout(() => process.stdin.on("data", (c) => chunks.push(c)), 150);
process.stdin.on("end", () => writeFileSync(process.argv[process.argv.length - 1], Buffer.concat(chunks)));
`,
        "utf8",
      );
      chmodSync(slowFfmpeg, 0o755);

      const { device } = createFakeHeadlessDevice(64, 32);
      const frames = 40;
      await recordHeadlessVideo({
        entry: "virtual-stage.mjs",
        root: dir,
        width: 64,
        height: 32,
        frames,
        out: outFile,
        ffmpegBin: slowFfmpeg,
        device,
        sceneFactory: () => ({ render() {} }),
      });

      const raw = readFileSync(outFile);
      expect(raw.byteLength).toBe(frames * 64 * 32 * 4);
      let transparent = 0;
      for (let i = 3; i < raw.byteLength; i += 4) if (raw[i] !== 255) transparent += 1;
      expect(transparent).toBe(0);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("reports the exit code and stderr of a failed encoder, not the closed pipe", async () => {
    const dir = mkdtempSync(join(tmpdir(), "hull-record-exit-"));
    try {
      const badFfmpeg = join(dir, "bad-ffmpeg.sh");
      writeFileSync(badFfmpeg, "#!/bin/sh\necho 'encoder exploded' >&2\nexit 3\n", "utf8");
      chmodSync(badFfmpeg, 0o755);
      const { device, state } = createFakeHeadlessDevice(256, 256);
      await expect(
        recordHeadlessVideo({
          entry: "virtual-stage.mjs",
          root: dir,
          width: 256,
          height: 256,
          frames: 60,
          out: join(dir, "out.mp4"),
          ffmpegBin: badFfmpeg,
          device,
          sceneFactory: () => ({ render() {} }),
        }),
      ).rejects.toThrow("ffmpeg exited with code 3: encoder exploded");
      expect(state.buffersCreated).toBe(state.buffersDestroyed);
      expect(state.texturesCreated).toBe(state.texturesDestroyed);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("loads webgpu from the project, not from the location of hull-vite", async () => {
    const dir = mkdtempSync(join(tmpdir(), "hull-capture-dawn-"));
    try {
      const pkgDir = join(dir, "node_modules", "webgpu");
      mkdirSync(pkgDir, { recursive: true });
      writeFileSync(join(pkgDir, "package.json"), '{"name":"webgpu","type":"module","main":"index.js"}', "utf8");
      writeFileSync(
        join(pkgDir, "index.js"),
        'export function create() { throw new Error("project copy of webgpu"); }\n',
        "utf8",
      );
      await expect(
        captureHeadlessFrames({ entry: "stage.mjs", root: dir, out: join(dir, "out") }),
      ).rejects.toThrow("project copy of webgpu");
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("accepts scene changes between sparse keyframes but not between adjacent frames", async () => {
    const dir = mkdtempSync(join(tmpdir(), "hull-capture-keyframes-"));
    try {
      const run = (stepEvery: number) => {
        const { device, state } = createFakeHeadlessDevice(64, 64);
        return captureHeadlessFrames({
          entry: "cuts.mjs",
          root: dir,
          width: 64,
          height: 64,
          frames: 3,
          stepEvery,
          out: join(dir, `frames-${stepEvery}`),
          vqa: true,
          hullBin: LOCAL_HULL_BIN,
          device,
          sceneFactory: () => ({
            render(_enc, _view, _w, _h, frameIndex) {
              state.currentFrame = frameIndex === 0 ? 0 : 14;
              if (frameIndex > stepEvery) state.currentFrame = -8;
            },
          }),
        });
      };
      expect((await run(1)).ok).toBe(false);
      expect((await run(30)).ok).toBe(true);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("minifies WGSL safely (nested comments + delimiters) while preserving valid WGSL", () => {
    const src = `
// Header comment explaining the shader
/* Outer /* nested WGSL comment */ still comment */
struct Params {
  time: f32, // elapsed seconds
  aspect: f32,
}

@group(0) @binding(0) var<uniform> params: Params;

@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  let x = pos.x - -1.0;
  let mask = 1u << 2u;
  return vec4<f32>(x * 0.0 + f32(mask) * 0.1, params.time, params.aspect, 1.0);
}
`;
    const min = minifyWgsl(src);
    expect(min.length).toBeLessThan(src.length * 0.72);
    expect(min).not.toContain("//");
    expect(min).not.toContain("/*");
    expect(min).toContain("vec4<f32>");
    expect(min).toContain("->");
    expect(min).toContain("- -1.0");
    expect(min).toContain("<<");

    const dir = mkdtempSync(join(tmpdir(), "hull-wgsl-min-"));
    try {
      const p = join(dir, "min.wgsl");
      writeFileSync(p, min, "utf8");
      const out = Bun.spawnSync([LOCAL_HULL_BIN, "check", "--wgsl", "--json", p]);
      expect(out.exitCode).toBe(0);
      const parsed = JSON.parse(out.stdout.toString()) as { ok: boolean };
      expect(parsed.ok).toBe(true);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });

  it("resolves .hull?wasm, .hull?compute, and .wgsl directly inside a TypeScript capture stage via Vite", async () => {
    const dir = mkdtempSync(join(tmpdir(), "hull-capture-vite-"));
    try {
      writeFileSync(
        join(dir, "sim.hull"),
        `@budget(hull_kb: 16, tables: 2)

hull Params[1] {
  dt: f32
}

gpu hull Dots[64] {
  px: [64]f32
}

pub action init_params() effects pure {
  Params.len = 1
  Params.dt = 0.016
}

pub @compute(64) fn step_dots(gid: u32, d: mut Dots, p: Params) {
  d.px[gid] = d.px[gid] + p.dt
}
`,
        "utf8",
      );
      writeFileSync(
        join(dir, "render.wgsl"),
        `// @hull-structs "./sim.hull"
@group(0) @binding(0) var<storage, read> dots: DotsSlab;
@fragment
fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
  return vec4<f32>(dots.px[0] + pos.x * 0.0, 0.2, 0.4, 1.0);
}
`,
        "utf8",
      );
      const stageTs = join(dir, "stage.ts");
      writeFileSync(
        stageTs,
        `import computeWgsl, { ENTRY_BINDINGS as CS_BINDINGS, GPU_TABLES } from "./sim.hull?compute";
import { createProgramStreaming, HULL_LAYOUT } from "./sim.hull?wasm";
import renderWgsl, { ENTRY_BINDINGS as RS_BINDINGS } from "./render.wgsl";

export async function createScene(ctx: { device: { createShaderModule(d: { code: string }): unknown } }) {
  const prog = await createProgramStreaming();
  prog.actions.init_params();
  if (!computeWgsl.includes("step_dots") || !CS_BINDINGS.step_dots) {
    throw new Error("missing ?compute reflection");
  }
  if (!renderWgsl.includes("DotsSlab") || !RS_BINDINGS.fs_main) {
    throw new Error("missing .wgsl @hull-structs expansion");
  }
  if (!HULL_LAYOUT.tables.Dots.gpuOnly || !GPU_TABLES.Dots) {
    throw new Error("missing gpu hull metadata");
  }
  ctx.device.createShaderModule({ code: computeWgsl });
  ctx.device.createShaderModule({ code: renderWgsl });
  return {
    step() {},
    render() {},
    dispose() {
      prog.dispose();
    },
  };
}
`,
        "utf8",
      );

      const { device, state } = createFakeHeadlessDevice(32, 32);
      const outPng = join(dir, "vite-shot.png");
      const report = await captureHeadlessFrames({
        entry: stageTs,
        root: dir,
        width: 32,
        height: 32,
        frames: 1,
        out: outPng,
        hullBin: LOCAL_HULL_BIN,
        device,
      });

      expect(report.ok).toBe(true);
      expect(existsSync(outPng)).toBe(true);
      expect(report.gpuResources.liveTextures).toBe(0);
      expect(report.gpuResources.liveBuffers).toBe(0);
      expect(state.texturesCreated).toBe(state.texturesDestroyed);
      expect(state.buffersCreated).toBe(state.buffersDestroyed);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 20_000);

  it("requests timestamp-query in requestDawnDevice when adapter supports it and omits it when absent", async () => {
    const { device } = createFakeHeadlessDevice(16, 16);
    const calls: (readonly string[] | undefined)[] = [];

    const adapterWithTs: DawnAdapterLike = {
      features: new Set(["timestamp-query", "rg11b10ufloat-renderable"]),
      async requestDevice(desc) {
        calls.push(desc?.requiredFeatures);
        return device;
      },
    };
    const dev1 = await requestDawnDevice(adapterWithTs);
    expect(dev1).toBe(device);
    expect(calls[0]).toEqual(["timestamp-query"]);

    const adapterWithoutTs: DawnAdapterLike = {
      features: new Set(["rg11b10ufloat-renderable"]),
      async requestDevice(desc) {
        calls.push(desc?.requiredFeatures);
        return device;
      },
    };
    const dev2 = await requestDawnDevice(adapterWithoutTs);
    expect(dev2).toBe(device);
    expect(calls[1]).toBeUndefined();

    const adapterNoFeatures: DawnAdapterLike = {
      async requestDevice(desc) {
        calls.push(desc?.requiredFeatures);
        return device;
      },
    };
    await requestDawnDevice(adapterNoFeatures);
    expect(calls[2]).toBeUndefined();
  });

  it("runDevSmokeCheck boots Vite on an ephemeral port, verifies HTTP 200 for / and entries, fails on broken modules, and wires hull-vite smoke CLI", async () => {
    expect(parseSmokeArgs(["--help"]).help).toBe(true);
    expect(formatSmokeHelp()).toContain("hull-vite smoke");
    const parsed = parseSmokeArgs([
      "/tmp/demo",
      "--entry=/src/main.ts",
      "--entry",
      "/src/sim.hull?wasm",
      "--timeout=5000",
      "--no-config",
      "--json",
    ]);
    expect(parsed.root).toBe("/tmp/demo");
    expect(parsed.entryPaths).toEqual(["/src/main.ts", "/src/sim.hull?wasm"]);
    expect(parsed.timeoutMs).toBe(5000);
    expect(parsed.configFile).toBe(false);
    expect(parsed.json).toBe(true);

    const dir = mkdtempSync(join(tmpdir(), "hull-smoke-test-"));
    try {
      mkdirSync(join(dir, "src"), { recursive: true });
      writeFileSync(
        join(dir, "index.html"),
        `<!doctype html>
<html>
  <head><meta charset="utf-8" /><title>Smoke</title></head>
  <body><script type="module" src="/src/main.ts"></script></body>
</html>
`,
        "utf8",
      );
      writeFileSync(
        join(dir, "src", "sim.hull"),
        `hull State[1] {
  tick: i32
}
pub action step() effects pure {
  State.tick += 1
}
`,
        "utf8",
      );
      writeFileSync(
        join(dir, "src", "main.ts"),
        `import { HULL_LAYOUT } from "./sim.hull?wasm";
export const totalBytes = HULL_LAYOUT.totalBytes;
`,
        "utf8",
      );

      // Passing smoke check across /, /src/main.ts, and /src/sim.hull?wasm
      const okReport = await runDevSmokeCheck({
        root: dir,
        entryPaths: ["/src/main.ts", "/src/sim.hull?wasm"],
        timeoutMs: 10_000,
        hullBin: LOCAL_HULL_BIN,
      });
      expect(okReport.ok).toBe(true);
      expect(okReport.errors).toEqual([]);
      expect(okReport.results.map((r) => [r.path, r.status, r.ok])).toEqual([
        ["/", 200, true],
        ["/src/main.ts", 200, true],
        ["/src/sim.hull?wasm", 200, true],
      ]);
      expect(formatSmokeReport(okReport)).toContain("[hull-vite smoke] PASS");

      // Failing smoke check when ?render is requested on a .hull without @vertex/@fragment
      const failReport = await runDevSmokeCheck({
        root: dir,
        entryPaths: ["/src/sim.hull?render"],
        timeoutMs: 10_000,
        hullBin: LOCAL_HULL_BIN,
      });
      expect(failReport.ok).toBe(false);
      expect(failReport.errors.length).toBeGreaterThan(0);
      expect(failReport.results.find((r) => r.path === "/src/sim.hull?render")?.ok).toBe(false);
      expect(formatSmokeReport(failReport)).toContain("[hull-vite smoke] FAIL");

      // CLI wiring check (`hull-vite smoke`)
      const prevBin = process.env.HULL_BIN;
      process.env.HULL_BIN = LOCAL_HULL_BIN;
      try {
        const exitCode = await runCli(["smoke", dir, "--entry=/src/main.ts", "--json"]);
        expect(exitCode).toBe(0);
      } finally {
        if (prevBin === undefined) {
          delete process.env.HULL_BIN;
        } else {
          process.env.HULL_BIN = prevBin;
        }
      }
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  }, 20_000);
});
