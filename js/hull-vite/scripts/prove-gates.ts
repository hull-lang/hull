import { spawnSync } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createServer, type Server } from "node:http";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";
import { deflateSync } from "node:zlib";
import { resolveHullBin } from "../src/compiler.ts";
import { generateHullTypes } from "../src/dts.ts";
import { runPerfGate, type PerfRunReport } from "../src/perf.ts";

const __dirname = dirname(fileURLToPath(import.meta.url));
const PLUGIN_ROOT = resolve(__dirname, "..");

function isRecord(v: unknown): v is Record<string, unknown> {
  return typeof v === "object" && v !== null;
}

// =============================================================================
// Minimal Zero-Dep RGBA8 PNG Encoder (for deterministic VQA fixtures)
// =============================================================================

const CRC_TABLE = (() => {
  const tbl = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = (c & 1) !== 0 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    tbl[n] = c >>> 0;
  }
  return tbl;
})();

function crc32(buf: Uint8Array): number {
  let c = 0xffffffff;
  for (let i = 0; i < buf.length; i++) {
    c = (CRC_TABLE[(c ^ (buf[i] ?? 0)) & 0xff] ?? 0) ^ (c >>> 8);
  }
  return (c ^ 0xffffffff) >>> 0;
}

function pngChunk(type: string, data: Uint8Array): Buffer {
  const out = Buffer.allocUnsafe(12 + data.length);
  out.writeUInt32BE(data.length, 0);
  out.write(type, 4, 4, "ascii");
  out.set(data, 8);
  const crc = crc32(out.subarray(4, 8 + data.length));
  out.writeUInt32BE(crc, 8 + data.length);
  return out;
}

function encodePngRgba(width: number, height: number, rgba: Uint8Array): Buffer {
  const stride = width * 4;
  const raw = Buffer.allocUnsafe(height * (1 + stride));
  for (let y = 0; y < height; y++) {
    const dstOff = y * (1 + stride);
    raw[dstOff] = 0; // filter: None
    raw.set(rgba.subarray(y * stride, (y + 1) * stride), dstOff + 1);
  }
  const ihdr = Buffer.allocUnsafe(13);
  ihdr.writeUInt32BE(width, 0);
  ihdr.writeUInt32BE(height, 4);
  ihdr[8] = 8; // bit depth
  ihdr[9] = 6; // color type RGBA
  ihdr[10] = 0;
  ihdr[11] = 0;
  ihdr[12] = 0;

  const sig = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
  const compressed = deflateSync(raw, { level: 1 });
  return Buffer.concat([
    sig,
    pngChunk("IHDR", ihdr),
    pngChunk("IDAT", compressed),
    pngChunk("IEND", new Uint8Array(0)),
  ]);
}

function makeOrganicBackdrop(width: number, height: number): Uint8Array {
  const rgba = new Uint8Array(width * height * 4);
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      // Smooth non-periodic gradient + non-repeating low-frequency wave (passes tiling & variance)
      const u = x / Math.max(1, width - 1);
      const v = y / Math.max(1, height - 1);
      const wave = Math.sin(u * 4.3 + v * 2.1) * 18 + Math.cos(u * 2.7 - v * 5.1) * 14;
      const r = Math.max(0, Math.min(255, Math.round(28 + u * 45 + wave * 0.6)));
      const g = Math.max(0, Math.min(255, Math.round(52 + v * 65 + wave * 0.5)));
      const b = Math.max(0, Math.min(255, Math.round(98 + (u + v) * 40 - wave * 0.4)));
      const off = (y * width + x) * 4;
      rgba[off] = r;
      rgba[off + 1] = g;
      rgba[off + 2] = b;
      rgba[off + 3] = 255;
    }
  }
  return rgba;
}

function fillRect(
  rgba: Uint8Array,
  width: number,
  height: number,
  rx: number,
  ry: number,
  rw: number,
  rh: number,
  color: readonly [number, number, number, number],
): void {
  const xEnd = Math.min(width, rx + rw);
  const yEnd = Math.min(height, ry + rh);
  for (let y = Math.max(0, ry); y < yEnd; y++) {
    for (let x = Math.max(0, rx); x < xEnd; x++) {
      const off = (y * width + x) * 4;
      rgba[off] = color[0];
      rgba[off + 1] = color[1];
      rgba[off + 2] = color[2];
      rgba[off + 3] = color[3];
    }
  }
}

// =============================================================================
// Part A: Ephemeral Local WebGPU Fault-Injection Fixture Server
// =============================================================================

type WebGpuFixtureMode =
  | "clean"
  | "texture-leak"
  | "buffer-leak"
  | "bindgroup-churn"
  | "msaa-store"
  | "fps-drift"
  | "fillrate-blowout"
  | "webgpu-error";

function renderWebGpuFixtureHtml(mode: WebGpuFixtureMode): string {
  const heavyFragment = mode === "fillrate-blowout";
  const storeOp = mode === "msaa-store" ? "store" : "discard";
  const fragBody = heavyFragment
    ? `
      var acc = vec3<f32>(uv.x, uv.y, u.params.x * 0.01);
      let iters = u32(u.params.y);
      for (var i = 0u; i < iters; i = i + 1u) {
        let fi = f32(i) * 0.013;
        acc = vec3<f32>(
          sin(acc.x * 3.1 + acc.y * 1.7 + fi) * 0.5 + 0.5,
          cos(acc.y * 2.9 - acc.z * 2.3 + fi) * 0.5 + 0.5,
          sqrt(abs(acc.z * acc.x + 0.125 + sin(fi)))
        );
      }
      return vec4<f32>(acc, 1.0);
    `
    : `
      let t = u.params.x;
      return vec4<f32>(0.15 + 0.1 * sin(t + uv.x * 3.0), 0.35 + 0.1 * cos(t + uv.y * 3.0), 0.65, 1.0);
    `;

  return `<!doctype html>
<html>
<head>
<meta charset="utf-8" />
<style>
  html, body { margin: 0; padding: 0; width: 100%; height: 100%; overflow: hidden; background: #000; }
  canvas { display: block; width: 100vw; height: 100vh; }
</style>
</head>
<body>
<canvas id="c"></canvas>
<script type="module">
const MODE = ${JSON.stringify(mode)};
const STORE_OP = ${JSON.stringify(storeOp)};
const WGSL = ${JSON.stringify(`
struct Uniforms {
  params: vec4<f32>,
};
@group(0) @binding(0) var<uniform> u: Uniforms;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
  var positions = array<vec2<f32>, 3>(
    vec2<f32>(-1.0, -1.0),
    vec2<f32>( 3.0, -1.0),
    vec2<f32>(-1.0,  3.0)
  );
  let p = positions[vid];
  var out: VsOut;
  out.pos = vec4<f32>(p, 0.0, 1.0);
  out.uv = p * 0.5 + vec2<f32>(0.5, 0.5);
  return out;
}

@fragment
fn fs_main(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
${fragBody}
}
`)};

const canvas = document.getElementById("c");
const dpr = window.devicePixelRatio || 1;
const pw = Math.max(1, Math.round(window.innerWidth * dpr));
const ph = Math.max(1, Math.round(window.innerHeight * dpr));
canvas.width = pw;
canvas.height = ph;

const adapter = await navigator.gpu.requestAdapter();
if (!adapter) throw new Error("WebGPU adapter unavailable");
const device = await adapter.requestDevice();
const ctx = canvas.getContext("webgpu");
if (!ctx) throw new Error("WebGPU canvas context unavailable");
const format = navigator.gpu.getPreferredCanvasFormat();
ctx.configure({ device, format, alphaMode: "opaque" });

const msaaTex = device.createTexture({
  size: [pw, ph, 1],
  sampleCount: 4,
  format,
  usage: GPUTextureUsage.RENDER_ATTACHMENT,
});
const msaaView = msaaTex.createView();

const uniformBuf = device.createBuffer({
  size: 16,
  usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
});

const module = device.createShaderModule({ code: WGSL });
const pipeline = device.createRenderPipeline({
  layout: "auto",
  vertex: { module, entryPoint: "vs_main" },
  fragment: { module, entryPoint: "fs_main", targets: [{ format }] },
  primitive: { topology: "triangle-list" },
  multisample: { count: 4 },
});
const bgl = pipeline.getBindGroupLayout(0);
const staticBg = device.createBindGroup({
  layout: bgl,
  entries: [{ binding: 0, resource: { buffer: uniformBuf } }],
});

const uData = new Float32Array(4);
const leakedTextures = [];
const leakedBuffers = [];
const startMs = performance.now();
let frameCount = 0;
let triggeredValErr = false;

// Ensure setupJs can await deterministic WebGPU init before warmup begins
window.__fixtureReady = true;

function busyWaitMs(ms) {
  if (ms <= 0) return;
  const end = performance.now() + ms;
  let sink = 0;
  while (performance.now() < end) {
    sink += 1;
  }
  if (sink < 0) console.log(sink);
}

function frame(now) {
  frameCount += 1;
  const elapsedSec = (now - startMs) * 0.001;
  uData[0] = elapsedSec;
  uData[1] = MODE === "fillrate-blowout" ? 480 : 1;
  device.queue.writeBuffer(uniformBuf, 0, uData);

  if (MODE === "texture-leak") {
    const t = device.createTexture({
      size: [32, 32, 1],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING,
    });
    leakedTextures.push(t);
  } else if (MODE === "buffer-leak") {
    const b = device.createBuffer({
      size: 256,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    leakedBuffers.push(b);
  }

  let activeBg = staticBg;
  if (MODE === "bindgroup-churn") {
    for (let k = 0; k < 4; k++) {
      activeBg = device.createBindGroup({
        layout: bgl,
        entries: [{ binding: 0, resource: { buffer: uniformBuf } }],
      });
    }
  }

  if (MODE === "fps-drift") {
    // Stay ~2.0 ms during warmup + early soak, then ramp monotonically up to ~6.5 ms
    // so late p50 / early p50 > 2.0x while staying clearly observable.
    const soakProgress = Math.max(0, Math.min(1, (elapsedSec - 1.5) / 1.5));
    const targetBusyMs = 1.6 + soakProgress * 4.8;
    busyWaitMs(targetBusyMs);
  }

  const encoder = device.createCommandEncoder();
  const drawCalls = MODE === "fillrate-blowout" ? 6 : 1;
  const pass = encoder.beginRenderPass({
    colorAttachments: [
      {
        view: msaaView,
        resolveTarget: ctx.getCurrentTexture().createView(),
        clearValue: { r: 0.04, g: 0.08, b: 0.14, a: 1.0 },
        loadOp: "clear",
        storeOp: STORE_OP,
      },
    ],
  });
  pass.setPipeline(pipeline);
  pass.setBindGroup(0, activeBg);
  for (let d = 0; d < drawCalls; d++) {
    pass.draw(3);
  }
  pass.end();

  if (MODE === "webgpu-error" && !triggeredValErr && elapsedSec > 0.2) {
    triggeredValErr = true;
    // Intentional WebGPU validation error: uniformBuf lacks COPY_SRC and size 1024 > 16
    encoder.copyBufferToBuffer(uniformBuf, 0, uniformBuf, 0, 1024);
  }

  device.queue.submit([encoder.finish()]);
  requestAnimationFrame(frame);
}

requestAnimationFrame(frame);
</script>
</body>
</html>`;
}

async function startFixtureServer(): Promise<{
  readonly origin: string;
  close(): Promise<void>;
}> {
  const validModes = new Map<string, WebGpuFixtureMode>([
    ["clean", "clean"],
    ["texture-leak", "texture-leak"],
    ["buffer-leak", "buffer-leak"],
    ["bindgroup-churn", "bindgroup-churn"],
    ["msaa-store", "msaa-store"],
    ["fps-drift", "fps-drift"],
    ["fillrate-blowout", "fillrate-blowout"],
    ["webgpu-error", "webgpu-error"],
  ]);

  const server: Server = createServer((req, res) => {
    const pathname = (req.url ?? "/").split("?")[0] ?? "/";
    if (pathname === "/favicon.ico") {
      res.statusCode = 204;
      res.end();
      return;
    }
    const mode = validModes.get(pathname.replace(/^\/+/, ""));
    if (!mode) {
      res.statusCode = 404;
      res.end("Not found");
      return;
    }
    const html = renderWebGpuFixtureHtml(mode);
    const body = Buffer.from(html, "utf8");
    res.statusCode = 200;
    res.setHeader("Content-Type", "text/html; charset=utf-8");
    res.setHeader("Content-Length", String(body.byteLength));
    res.setHeader("Cache-Control", "no-store");
    res.end(body);
  });

  await new Promise<void>((resolveListen, rejectListen) => {
    server.once("error", rejectListen);
    server.listen(0, "127.0.0.1", () => {
      server.off("error", rejectListen);
      resolveListen();
    });
  });

  const addr = server.address();
  if (!addr || typeof addr === "string") {
    server.close();
    throw new Error("Failed to bind fixture HTTP server");
  }

  return {
    origin: `http://127.0.0.1:${addr.port}`,
    close: () =>
      new Promise<void>((done) => {
        server.close(() => done());
      }),
  };
}

// =============================================================================
// Result Tracking
// =============================================================================

interface ProofRow {
  readonly layer: "A:PerfGate" | "B:WGSL" | "C:Check" | "C:VQA";
  readonly name: string;
  readonly expected: "PASS" | "FAIL";
  readonly actual: "PASS" | "FAIL";
  readonly matched: boolean;
  readonly wallMs: number;
  readonly detail: string;
}

function runHullCli(
  hullBin: string,
  args: readonly string[],
  cwd: string,
): {
  readonly status: number;
  readonly stdout: string;
  readonly stderr: string;
  readonly wallMs: number;
  readonly json: unknown;
} {
  const t0 = performance.now();
  const proc = spawnSync(hullBin, args, {
    cwd,
    encoding: "utf8",
  });
  const wallMs = performance.now() - t0;
  const stdout = (proc.stdout ?? "").trim();
  const stderr = (proc.stderr ?? "").trim();
  let json: unknown = null;
  if (stdout.length > 0) {
    try {
      json = JSON.parse(stdout);
    } catch {
      json = null;
    }
  }
  return { status: proc.status ?? -1, stdout, stderr, wallMs, json };
}

function extractDiagCodes(json: unknown): string[] {
  if (!isRecord(json) || !Array.isArray(json.diagnostics)) return [];
  const codes: string[] = [];
  for (const item of json.diagnostics) {
    if (isRecord(item) && typeof item.code === "string") {
      codes.push(item.code);
    }
  }
  return codes;
}

function extractElapsedUs(json: unknown): number | null {
  if (isRecord(json) && typeof json.elapsed_us === "number") return json.elapsed_us;
  return null;
}

// =============================================================================
// Main Suite
// =============================================================================

async function main(): Promise<void> {
  const suiteStart = performance.now();
  const hullBin = resolveHullBin(PLUGIN_ROOT);
  const rows: ProofRow[] = [];

  console.log(`=== Hull Proofing-Tools Fault-Injection & Benchmark Suite ===`);
  console.log(`hull binary: ${hullBin}\n`);

  // ---------------------------------------------------------------------------
  // PART A: Live Headless Chrome WebGPU Fault-Injection Suite
  // ---------------------------------------------------------------------------
  console.log(`--- Part A: Live Headless Chrome WebGPU Perf Gate (3456x2234 @2x, 120 Hz) ---`);
  const fixtureServer = await startFixtureServer();
  const partAStart = performance.now();
  try {
    interface PerfCase {
      readonly mode: WebGpuFixtureMode;
      readonly label: string;
      readonly expected: "PASS" | "FAIL";
      readonly assertSpecific: (r: PerfRunReport) => { readonly ok: boolean; readonly summary: string };
    }

    const cases: readonly PerfCase[] = [
      {
        mode: "clean",
        label: "Clean 4x MSAA discard control",
        expected: "PASS",
        assertSpecific: (r) => {
          const ok =
            r.ok &&
            r.gpu.devicesCreated >= 1 &&
            r.timing.p95Ms < 8.33 &&
            (r.timing.driftRatio <= 1.15 ||
              r.timing.lateP50Ms - r.timing.earlyP50Ms < r.config.minDriftDeltaMs) &&
            r.gpu.liveTexturesDelta === 0 &&
            r.gpu.liveBuffersDelta === 0 &&
            r.gpu.bindGroupsPerFrame <= 2 &&
            r.gpu.msaaStoreViolations === 0 &&
            r.consoleErrors.length === 0 &&
            r.pageErrors.length === 0 &&
            r.webgpuErrors.length === 0;
          return {
            ok,
            summary: `frames=${r.timing.frames} p50=${r.timing.p50Ms.toFixed(2)}ms p95=${r.timing.p95Ms.toFixed(2)}ms drift=${r.timing.driftRatio.toFixed(3)}x dev=${r.gpu.devicesCreated} dTex=${r.gpu.liveTexturesDelta} dBuf=${r.gpu.liveBuffersDelta} bg/f=${r.gpu.bindGroupsPerFrame.toFixed(2)} msaa=${r.gpu.msaaStoreViolations} err=${r.consoleErrors.length + r.pageErrors.length + r.webgpuErrors.length}${r.failures.length > 0 ? ` FAILURES=[${r.failures.join("; ")}]` : ""}`,
          };
        },
      },
      {
        mode: "texture-leak",
        label: "Fault 1: GPU Texture Leak",
        expected: "FAIL",
        assertSpecific: (r) => ({
          ok: !r.ok && r.gpu.liveTexturesDelta > 0 && r.failures.some((f) => f.includes("GPU texture leak")),
          summary: `liveTexDelta=${r.gpu.liveTexturesDelta} created=${r.gpu.texturesCreated} frames=${r.timing.frames}`,
        }),
      },
      {
        mode: "buffer-leak",
        label: "Fault 2: GPU Buffer Leak",
        expected: "FAIL",
        assertSpecific: (r) => ({
          ok: !r.ok && r.gpu.liveBuffersDelta > 0 && r.failures.some((f) => f.includes("GPU buffer leak")),
          summary: `liveBufDelta=${r.gpu.liveBuffersDelta} created=${r.gpu.buffersCreated} frames=${r.timing.frames}`,
        }),
      },
      {
        mode: "bindgroup-churn",
        label: "Fault 3: BindGroup Churn (4/frame)",
        expected: "FAIL",
        assertSpecific: (r) => ({
          ok: !r.ok && r.gpu.bindGroupsPerFrame > 2 && r.failures.some((f) => f.includes("bindGroup churn")),
          summary: `bg/f=${r.gpu.bindGroupsPerFrame.toFixed(2)} total=${r.gpu.bindGroupsCreated} frames=${r.timing.frames}`,
        }),
      },
      {
        mode: "msaa-store",
        label: "Fault 4: MSAA storeOp='store'",
        expected: "FAIL",
        assertSpecific: (r) => ({
          ok: !r.ok && r.gpu.msaaStoreViolations > 0 && r.failures.some((f) => f.includes("MSAA TBDR storeOp violation")),
          summary: `msaaStoreViolations=${r.gpu.msaaStoreViolations} frames=${r.timing.frames}`,
        }),
      },
      {
        mode: "fps-drift",
        label: "Fault 5: Monotonic FPS Drift Leak",
        expected: "FAIL",
        assertSpecific: (r) => ({
          ok: !r.ok && r.timing.driftRatio > 1.15 && r.failures.some((f) => f.includes("FPS drift leak")),
          summary: `earlyP50=${r.timing.earlyP50Ms.toFixed(2)}ms lateP50=${r.timing.lateP50Ms.toFixed(2)}ms drift=${r.timing.driftRatio.toFixed(3)}x p95=${r.timing.p95Ms.toFixed(2)}ms`,
        }),
      },
      {
        mode: "fillrate-blowout",
        label: "Fault 6: 120Hz Retina Fill-Rate Blowout",
        expected: "FAIL",
        assertSpecific: (r) => ({
          ok: !r.ok && r.timing.p95Ms > 8.33 && r.failures.some((f) => f.includes("Frame budget exceeded")),
          summary: `p50=${r.timing.p50Ms.toFixed(2)}ms p95=${r.timing.p95Ms.toFixed(2)}ms max=${r.timing.maxMs.toFixed(2)}ms frames=${r.timing.frames}`,
        }),
      },
      {
        mode: "webgpu-error",
        label: "Fault 7: WebGPU Validation Error",
        expected: "FAIL",
        assertSpecific: (r) => {
          const errTotal = r.consoleErrors.length + r.pageErrors.length + r.webgpuErrors.length;
          return {
            ok: !r.ok && errTotal > 0 && r.webgpuErrors.length > 0,
            summary: `webgpuErr=${r.webgpuErrors.length} consoleErr=${r.consoleErrors.length} pageErr=${r.pageErrors.length}`,
          };
        },
      },
    ];

    for (const c of cases) {
      const t0 = performance.now();
      const report = await runPerfGate({
        target: `${fixtureServer.origin}/${c.mode}`,
        width: 1728,
        height: 1117,
        dpr: 2,
        budgetMs: 8.33,
        warmupSec: 1.0,
        soakSec: 2.2,
        maxDrift: 1.15,
        maxGpuLeak: 0,
        setupJs: `new Promise((res, rej) => {
          const deadline = performance.now() + 8000;
          const poll = () => {
            if (window.__fixtureReady) { res(true); return; }
            if (performance.now() > deadline) { rej(new Error("fixture WebGPU init timeout")); return; }
            setTimeout(poll, 15);
          };
          poll();
        })`,
        json: true,
        help: false,
      });
      const wallMs = performance.now() - t0;
      const spec = c.assertSpecific(report);
      const actual: "PASS" | "FAIL" = report.ok ? "PASS" : "FAIL";
      rows.push({
        layer: "A:PerfGate",
        name: c.label,
        expected: c.expected,
        actual,
        matched: spec.ok,
        wallMs,
        detail: spec.summary,
      });
      console.log(
        `  [${spec.ok ? "OK" : "MISMATCH"}] ${c.label} (expect=${c.expected} actual=${actual}, ${(wallMs / 1000).toFixed(2)}s) -> ${spec.summary}`,
      );
    }
  } finally {
    await fixtureServer.close();
  }
  const partAMs = performance.now() - partAStart;
  console.log(`  Part A total wall time: ${(partAMs / 1000).toFixed(2)}s\n`);

  // ---------------------------------------------------------------------------
  // PART B: Real CLI `hull check --wgsl --json` Static Fault & Latency Benchmark
  // ---------------------------------------------------------------------------
  console.log(`--- Part B: hull check --wgsl --json (8 WGSL Fixtures) ---`);
  const tmpRoot = mkdtempSync(join(tmpdir(), "hull-prove-gates-"));
  try {
    interface WgslCase {
      readonly file: string;
      readonly label: string;
      readonly expected: "PASS" | "FAIL";
      readonly src: string;
      readonly expectedCode: string | null;
      readonly expectedSeverity: "error" | "warning" | null;
    }

    const wgslCases: readonly WgslCase[] = [
      {
        file: "clean.wgsl",
        label: "Clean WGSL shader",
        expected: "PASS",
        expectedCode: null,
        expectedSeverity: null,
        src: `
struct Params {
  @align(16) tint: vec4<f32>,
};
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var tex: texture_2d<f32>;
@group(0) @binding(2) var samp: sampler;

@fragment
fn fs_clean(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
  return textureSample(tex, samp, uv) * params.tint;
}
`,
      },
      {
        file: "fault_reserved_meta.wgsl",
        label: "Fault 1: W3C §15.3 reserved word 'meta'",
        expected: "FAIL",
        expectedCode: "E_WGSL_RESERVED_WORD",
        expectedSeverity: "error",
        src: `
@fragment
fn fs_reserved(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
  let meta: f32 = uv.x;
  return vec4<f32>(meta, 0.0, 0.0, 1.0);
}
`,
      },
      {
        file: "fault_storage_limit.wgsl",
        label: "Fault 2: >8 storage buffers per stage",
        expected: "FAIL",
        expectedCode: "E_WGSL_STORAGE_BUFFER_LIMIT",
        expectedSeverity: "error",
        src: `
@group(0) @binding(0) var<storage, read> b0: array<f32>;
@group(0) @binding(1) var<storage, read> b1: array<f32>;
@group(0) @binding(2) var<storage, read> b2: array<f32>;
@group(0) @binding(3) var<storage, read> b3: array<f32>;
@group(0) @binding(4) var<storage, read> b4: array<f32>;
@group(0) @binding(5) var<storage, read> b5: array<f32>;
@group(0) @binding(6) var<storage, read> b6: array<f32>;
@group(0) @binding(7) var<storage, read> b7: array<f32>;
@group(0) @binding(8) var<storage, read> b8: array<f32>;

@compute @workgroup_size(64)
fn cs_many(@builtin(global_invocation_id) gid: vec3<u32>) {
  let i = gid.x;
  let s = b0[i] + b1[i] + b2[i] + b3[i] + b4[i] + b5[i] + b6[i] + b7[i] + b8[i];
  _ = s;
}
`,
      },
      {
        file: "fault_rw_rgba16f.wgsl",
        label: "Fault 3: rgba16float read_write texture",
        expected: "FAIL",
        expectedCode: "E_WGSL_UNSUPPORTED_STORAGE_TEXTURE_ACCESS",
        expectedSeverity: "error",
        src: `
@group(0) @binding(0) var img: texture_storage_2d<rgba16float, read_write>;

@compute @workgroup_size(8, 8)
fn cs_rw(@builtin(global_invocation_id) gid: vec3<u32>) {
  textureStore(img, vec2<i32>(gid.xy), vec4<f32>(1.0));
}
`,
      },
      {
        file: "fault_deriv_uniformity.wgsl",
        label: "Fault 4: derivative_uniformity violation",
        expected: "FAIL",
        expectedCode: "E_WGSL_DERIVATIVE_UNIFORMITY",
        expectedSeverity: "error",
        src: `
@fragment
fn fs_deriv(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
  if (uv.x > 0.5) {
    let dx = dpdx(uv.x);
    return vec4<f32>(dx, 0.0, 0.0, 1.0);
  }
  return vec4<f32>(0.0, 0.0, 0.0, 1.0);
}
`,
      },
      {
        file: "fault_tap_budget.wgsl",
        label: "Fault 5: >16 unconditional frag taps",
        expected: "FAIL",
        expectedCode: "W_WGSL_FRAG_TAP_BUDGET",
        expectedSeverity: "warning",
        src: `
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

@fragment
fn fs_taps(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
  var c = vec4<f32>(0.0);
${Array.from({ length: 18 }, (_, i) => `  c += textureSampleLevel(tex, samp, uv + vec2<f32>(${(i * 0.01).toFixed(2)}, 0.0), 0.0);`).join("\n")}
  return c;
}
`,
      },
      {
        file: "fault_loop_mat_mul.wgsl",
        label: "Fault 6: mat4*vec4 inside fragment loop",
        expected: "FAIL",
        expectedCode: "W_WGSL_FRAG_LOOP_MAT_MUL",
        expectedSeverity: "warning",
        src: `
struct Cam {
  @align(16) viewProj: mat4x4<f32>,
};
@group(0) @binding(0) var<uniform> cam: Cam;

@fragment
fn fs_matloop(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
  var p = vec4<f32>(uv, 0.0, 1.0);
  for (var i = 0; i < 4; i = i + 1) {
    p = cam.viewProj * p;
  }
  return p;
}
`,
      },
      {
        file: "fault_loop_sample.wgsl",
        label: "Fault 7: implicit textureSample in frag loop",
        expected: "FAIL",
        expectedCode: "W_WGSL_FRAG_LOOP_SAMPLE",
        expectedSeverity: "warning",
        src: `
diagnostic(off, derivative_uniformity);
@group(0) @binding(0) var tex: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

@fragment
fn fs_loopsamp(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
  var c = vec4<f32>(0.0);
  for (var i = 0; i < 4; i = i + 1) {
    c += textureSample(tex, samp, uv);
  }
  return c;
}
`,
      },
    ];

    for (const wc of wgslCases) {
      const fpath = join(tmpRoot, wc.file);
      writeFileSync(fpath, wc.src, "utf8");
      const res = runHullCli(hullBin, ["check", "--wgsl", "--json", fpath], tmpRoot);
      const codes = extractDiagCodes(res.json);
      const elapsedUs = extractElapsedUs(res.json);
      const jsonOk = isRecord(res.json) && res.json.ok === true;

      let matched = false;
      let actual: "PASS" | "FAIL" = "PASS";
      if (wc.expectedCode === null) {
        actual = jsonOk && res.status === 0 && codes.length === 0 ? "PASS" : "FAIL";
        matched = actual === "PASS";
      } else if (wc.expectedSeverity === "error") {
        actual = !jsonOk && res.status === 1 && codes.includes(wc.expectedCode) ? "FAIL" : "PASS";
        matched = actual === "FAIL";
      } else {
        // Warning diagnostic: emitted in diagnostics[], ok stays true
        const hasWarn = codes.includes(wc.expectedCode);
        actual = hasWarn ? "FAIL" : "PASS";
        matched = hasWarn && jsonOk && res.status === 0;
      }

      const detail = `codes=[${codes.join(",")}] exit=${res.status} cli=${res.wallMs.toFixed(2)}ms internal=${elapsedUs ?? "?"}us`;
      rows.push({
        layer: "B:WGSL",
        name: wc.label,
        expected: wc.expected,
        actual,
        matched,
        wallMs: res.wallMs,
        detail,
      });
      console.log(`  [${matched ? "OK" : "MISMATCH"}] ${wc.label} -> ${detail}`);
    }
    console.log("");

    // -------------------------------------------------------------------------
    // PART C1: Real CLI `hull check --json` (Verifier + Prover)
    // -------------------------------------------------------------------------
    console.log(`--- Part C1: hull check --json (Verifier + Prover) ---`);
    const cleanHullPath = join(tmpRoot, "clean.hull");
    writeFileSync(
      cleanHullPath,
      `@budget(hull_bytes: 1024)
hull Buf[16, ring] {
  vals: [16]u32
}

action safe_write(b: mut Buf, idx: u32)
  effects pure
{
  let slot = idx & 15
  b.vals[slot] = 42
}
`,
      "utf8",
    );

    const budgetHullPath = join(tmpRoot, "fault_budget.hull");
    writeFileSync(
      budgetHullPath,
      `@budget(hull_bytes: 16)
hull BigBuf[64, ring] {
  vals: [64]u32
}

action touch(b: mut BigBuf)
  effects pure
{
  b.vals[0] = 1
}
`,
      "utf8",
    );

    const proverHullPath = join(tmpRoot, "fault_prover.hull");
    writeFileSync(
      proverHullPath,
      `hull Buf[16, ring] {
  vals: [16]u32
}

action bad_write(b: mut Buf, idx: u32, d: u32)
  effects pure
{
  b.vals[idx] = 100 / d
}
`,
      "utf8",
    );

    const hullChecks: readonly {
      readonly label: string;
      readonly path: string;
      readonly expected: "PASS" | "FAIL";
      readonly requiredCodes: readonly string[];
    }[] = [
      { label: "Clean .hull (budget + safe prover)", path: cleanHullPath, expected: "PASS", requiredCodes: [] },
      {
        label: "Fault: @budget hull_bytes exceeded",
        path: budgetHullPath,
        expected: "FAIL",
        requiredCodes: ["E_BUDGET_HULL_EXCEEDED"],
      },
      {
        label: "Fault: Prover OOB + div-by-zero",
        path: proverHullPath,
        expected: "FAIL",
        requiredCodes: ["E_PROVER_OOB", "E_PROVER_DIV_ZERO"],
      },
    ];

    for (const sc of hullChecks) {
      const res = runHullCli(hullBin, ["check", "--json", sc.path], tmpRoot);
      const codes = extractDiagCodes(res.json);
      const elapsedUs = extractElapsedUs(res.json);
      const jsonOk = isRecord(res.json) && res.json.ok === true;
      const actual: "PASS" | "FAIL" = jsonOk && res.status === 0 ? "PASS" : "FAIL";
      const matched =
        sc.expected === "PASS"
          ? actual === "PASS" && codes.length === 0
          : actual === "FAIL" && sc.requiredCodes.every((rc) => codes.includes(rc));
      const detail = `codes=[${codes.join(",")}] exit=${res.status} cli=${res.wallMs.toFixed(2)}ms internal=${elapsedUs ?? "?"}us`;
      rows.push({
        layer: "C:Check",
        name: sc.label,
        expected: sc.expected,
        actual,
        matched,
        wallMs: res.wallMs,
        detail,
      });
      console.log(`  [${matched ? "OK" : "MISMATCH"}] ${sc.label} -> ${detail}`);
    }
    console.log("");

    // -------------------------------------------------------------------------
    // PART C2: Real CLI `hull vqa --json` Fault & Latency Benchmark
    // -------------------------------------------------------------------------
    console.log(`--- Part C2: hull vqa --json (Visual Quality Oracles) ---`);
    const vqaW = 192;
    const vqaH = 128;

    // 1. Clean 3-frame animated sequence with non-periodic organic backdrop + moving SoA entity
    const cleanFrames: string[] = [];
    for (let fi = 0; fi < 3; fi++) {
      const buf = makeOrganicBackdrop(vqaW, vqaH);
      fillRect(buf, vqaW, vqaH, 16, 16, 36, 20, [242, 238, 224, 255]);
      fillRect(buf, vqaW, vqaH, 70 + fi * 10, 60, 24, 20, [235, 76, 44, 255]);
      const fp = join(tmpRoot, `vqa_clean_${fi}.png`);
      writeFileSync(fp, encodePngRgba(vqaW, vqaH, buf));
      cleanFrames.push(fp);
    }
    const soaCleanPath = join(tmpRoot, "soa_clean.json");
    writeFileSync(
      soaCleanPath,
      JSON.stringify([
        { id: 1, x: 16, y: 16, w: 36, h: 20, bg: [35, 65, 110, 255], tol: 24, min_pct: 80.0 },
        { id: 2, frame: 0, x: 70, y: 60, w: 24, h: 20, bg: [50, 90, 130, 255], tol: 24, min_pct: 60.0 },
        { id: 2, frame: 2, x: 90, y: 60, w: 24, h: 20, bg: [50, 90, 130, 255], tol: 24, min_pct: 60.0 },
      ]),
      "utf8",
    );

    // 2. All-black frame
    const blackBuf = new Uint8Array(vqaW * vqaH * 4);
    for (let i = 0; i < vqaW * vqaH; i++) blackBuf[i * 4 + 3] = 255;
    const blackPath = join(tmpRoot, "vqa_black.png");
    writeFileSync(blackPath, encodePngRgba(vqaW, vqaH, blackBuf));

    // 3. Flat-color frame
    const flatBuf = new Uint8Array(vqaW * vqaH * 4);
    fillRect(flatBuf, vqaW, vqaH, 0, 0, vqaW, vqaH, [88, 112, 136, 255]);
    const flatPath = join(tmpRoot, "vqa_flat.png");
    writeFileSync(flatPath, encodePngRgba(vqaW, vqaH, flatBuf));

    // 4. Tiling periodicity pattern (32x32 repeating motif)
    const tileBuf = new Uint8Array(vqaW * vqaH * 4);
    for (let y = 0; y < vqaH; y++) {
      for (let x = 0; x < vqaW; x++) {
        const tx = x % 32;
        const ty = y % 32;
        const v = (tx < 16) !== (ty < 16) ? 215 : 40;
        const off = (y * vqaW + x) * 4;
        tileBuf[off] = v;
        tileBuf[off + 1] = v;
        tileBuf[off + 2] = v;
        tileBuf[off + 3] = 255;
      }
    }
    const tilePath = join(tmpRoot, "vqa_tile.png");
    writeFileSync(tilePath, encodePngRgba(vqaW, vqaH, tileBuf));

    // 5. Temporal flicker sequence (bright -> dark -> bright strobe on central region)
    const flickPaths: string[] = [];
    for (let fi = 0; fi < 3; fi++) {
      const buf = makeOrganicBackdrop(vqaW, vqaH);
      const col: readonly [number, number, number, number] =
        fi === 1 ? [15, 20, 25, 255] : [245, 240, 220, 255];
      fillRect(buf, vqaW, vqaH, 32, 24, 128, 80, col);
      const fp = join(tmpRoot, `vqa_flick_${fi}.png`);
      writeFileSync(fp, encodePngRgba(vqaW, vqaH, buf));
      flickPaths.push(fp);
    }

    // 6. Missing SoA entity spec (points at empty backdrop at x=120, y=80)
    const soaMissingPath = join(tmpRoot, "soa_missing.json");
    const clean0Buf = makeOrganicBackdrop(vqaW, vqaH);
    const sampleOff = (90 * vqaW + 130) * 4;
    const bgSample = [
      clean0Buf[sampleOff] ?? 40,
      clean0Buf[sampleOff + 1] ?? 80,
      clean0Buf[sampleOff + 2] ?? 120,
      255,
    ];
    writeFileSync(
      soaMissingPath,
      JSON.stringify([
        { id: 1, x: 16, y: 16, w: 36, h: 20, bg: [35, 65, 110, 255], tol: 24, min_pct: 80.0 },
        { id: 99, x: 120, y: 80, w: 24, h: 20, bg: bgSample, tol: 28, min_pct: 5.0 },
      ]),
      "utf8",
    );

    const vqaCases: readonly {
      readonly label: string;
      readonly args: readonly string[];
      readonly expected: "PASS" | "FAIL";
      readonly verify: (j: unknown) => { readonly ok: boolean; readonly info: string };
    }[] = [
      {
        label: "Clean animated PNG + SoA + tiling + flicker",
        args: [
          "vqa",
          "--json",
          "--expect-motion",
          "--min-ssim=0.80",
          "--max-tiling=0.6",
          "--max-flicker=1.0",
          `--soa=${soaCleanPath}`,
          ...cleanFrames,
        ],
        expected: "PASS",
        verify: (j) => {
          const ok = isRecord(j) && j.ok === true;
          const fails = isRecord(j) && Array.isArray(j.failures) ? j.failures.length : -1;
          return { ok, info: `ok=${String(ok)} failures=${fails}` };
        },
      },
      {
        label: "Fault 1: All-black framebuffer",
        args: ["vqa", "--json", blackPath],
        expected: "FAIL",
        verify: (j) => {
          const h0 = isRecord(j) && Array.isArray(j.health) && isRecord(j.health[0]) ? j.health[0] : null;
          const isBlack = h0?.is_all_black === true;
          return { ok: isRecord(j) && j.ok === false && isBlack, info: `is_all_black=${String(isBlack)}` };
        },
      },
      {
        label: "Fault 2: Flat-color framebuffer",
        args: ["vqa", "--json", flatPath],
        expected: "FAIL",
        verify: (j) => {
          const h0 = isRecord(j) && Array.isArray(j.health) && isRecord(j.health[0]) ? j.health[0] : null;
          const isFlat = h0?.is_flat_color === true;
          return { ok: isRecord(j) && j.ok === false && isFlat, info: `is_flat_color=${String(isFlat)}` };
        },
      },
      {
        label: "Fault 3: Tiling periodicity pattern",
        args: ["vqa", "--json", "--max-tiling=0.6", tilePath],
        expected: "FAIL",
        verify: (j) => {
          const t0 = isRecord(j) && Array.isArray(j.tiling) && isRecord(j.tiling[0]) ? j.tiling[0] : null;
          const corr = typeof t0?.max_corr === "number" ? t0.max_corr : 0;
          const failed = t0?.passed === false;
          return { ok: isRecord(j) && j.ok === false && failed, info: `max_corr=${corr.toFixed(3)} passed=${String(t0?.passed)}` };
        },
      },
      {
        label: "Fault 4: Temporal flicker sequence",
        args: ["vqa", "--json", "--min-ssim=0.0", "--max-flicker=1.0", ...flickPaths],
        expected: "FAIL",
        verify: (j) => {
          const f0 = isRecord(j) && Array.isArray(j.flicker) && isRecord(j.flicker[0]) ? j.flicker[0] : null;
          const pct = typeof f0?.flicker_pct === "number" ? f0.flicker_pct : 0;
          const failed = f0?.flicker_failed === true;
          return { ok: isRecord(j) && j.ok === false && failed, info: `flicker_pct=${pct.toFixed(2)}% failed=${String(failed)}` };
        },
      },
      {
        label: "Fault 5: Missing SoA entity projection",
        args: ["vqa", "--json", `--soa=${soaMissingPath}`, cleanFrames[0] ?? ""],
        expected: "FAIL",
        verify: (j) => {
          const soaList = isRecord(j) && Array.isArray(j.soa) ? j.soa : [];
          const hasMissing = soaList.some((s) => isRecord(s) && s.entity_id === 99 && s.passed === false);
          return { ok: isRecord(j) && j.ok === false && hasMissing, info: `missing_entity_99_caught=${String(hasMissing)}` };
        },
      },
    ];

    for (const vc of vqaCases) {
      const res = runHullCli(hullBin, vc.args, tmpRoot);
      const elapsedUs = extractElapsedUs(res.json);
      const v = vc.verify(res.json);
      const actual: "PASS" | "FAIL" = res.status === 0 ? "PASS" : "FAIL";
      const matched = v.ok && actual === vc.expected && elapsedUs !== null;
      const detail = `${v.info} exit=${res.status} cli=${res.wallMs.toFixed(2)}ms internal=${elapsedUs ?? "?"}us`;
      rows.push({
        layer: "C:VQA",
        name: vc.label,
        expected: vc.expected,
        actual,
        matched,
        wallMs: res.wallMs,
        detail,
      });
      console.log(`  [${matched ? "OK" : "MISMATCH"}] ${vc.label} -> ${detail}`);
    }

    // Benchmark `hull-vite types` cold vs warm WGSL+Hull cache
    const projRoot = join(tmpRoot, "types-bench");
    mkdirSync(join(projRoot, "src"), { recursive: true });
    writeFileSync(
      join(projRoot, "src", "sim.hull"),
      `hull Particles[32, ring] {\n  mass: [32]f32\n}\naction step(p: mut Particles) effects pure {\n  p.mass[0] = 1.0\n}\n`,
      "utf8",
    );
    for (let i = 0; i < 6; i++) {
      writeFileSync(
        join(projRoot, "src", `pass_${i}.wgsl`),
        `struct U${i} { @align(16) v: vec4<f32>, };\n@group(0) @binding(0) var<uniform> u${i}: U${i};\n@fragment fn fs_${i}(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { return u${i}.v; }\n`,
        "utf8",
      );
    }
    writeFileSync(
      join(projRoot, "src", "app.ts"),
      `import { createProgramStreaming } from "./sim.hull?wasm";\n${Array.from({ length: 6 }, (_, i) => `import pass${i} from "./pass_${i}.wgsl";`).join("\n")}\nvoid createProgramStreaming;\n${Array.from({ length: 6 }, (_, i) => `void pass${i};`).join("\n")}\n`,
      "utf8",
    );
    const tCold = performance.now();
    const coldRes = generateHullTypes({ root: projRoot, hullBin });
    const coldMs = performance.now() - tCold;
    const tWarm = performance.now();
    const warmRes = generateHullTypes({ root: projRoot, hullBin });
    const warmMs = performance.now() - tWarm;
    if (coldRes.count !== 7 || warmRes.count !== 7) {
      throw new Error(`Expected 7 modules discovered in types benchmark, got cold=${coldRes.count} warm=${warmRes.count}`);
    }
    console.log(
      `\n--- Tool Cache Benchmark: hull-vite types (${coldRes.count} modules: 1 .hull + 6 .wgsl) ---`,
    );
    console.log(
      `  cold=${coldMs.toFixed(2)}ms -> warm=${warmMs.toFixed(2)}ms (${(coldMs / Math.max(warmMs, 0.01)).toFixed(1)}x speedup, count=${warmRes.count})`,
    );
  } finally {
    rmSync(tmpRoot, { recursive: true, force: true });
  }

  // ---------------------------------------------------------------------------
  // Summary
  // ---------------------------------------------------------------------------
  const totalMs = performance.now() - suiteStart;
  const mismatched = rows.filter((r) => !r.matched);
  console.log(`\n=== Summary (${rows.length - mismatched.length}/${rows.length} matched, total ${(totalMs / 1000).toFixed(2)}s) ===`);
  if (mismatched.length > 0) {
    console.error("MISMATCHED CASES:");
    for (const m of mismatched) {
      console.error(`  - [${m.layer}] ${m.name}: expect=${m.expected} actual=${m.actual} (${m.detail})`);
    }
    process.exit(1);
  }
}

await main();
