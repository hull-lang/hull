//! Runtime/GPU performance regression tests for `hull-emit-gpu`:
//! 1. Zero-copy contiguous SoA `t.buf` upload in `ShaderPass` & `ComputePass` (no duplicate staging buffer)
//! 2. Cached theme tokens in `gpu_tooltip_js.zig` (`0` `getComputedStyle` calls during `pointermove`)
//! 3. Zero idle rAF busy-loop & `0` GPU work on hidden canvases (`offsetParent === null` / `0x0` rect)
//! Pure Layer 1 test suite using `std.testing.allocator` (zero memory leaks).

const std = @import("std");
const syntax = @import("hull_syntax");
const gpu = @import("root.zig");
const tutil = @import("tests.zig");

fn compileSrc(gpa: std.mem.Allocator, src: []const u8) !gpu.GpuBundle {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    return gpu.emitGpuSceneBundle(gpa, src, &unit);
}

test "perf 1: contiguous SoA t.buf uploads zero-copy in both ComputePass and ShaderPass" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Sim {
        \\  bg: #08111f, primary: #38bdf8, accent: #34d399, border: #1e293b
        \\  dark { bg: #030712, primary: #0ea5e9, accent: #10b981, border: #0f172a }
        \\}
        \\hull ComputeParticles[256] { x: [256]f32, y: [256]f32, vx: [256]f32, vy: [256]f32 }
        \\hull RenderPts[256] { x: [256]f32, y: [256]f32 }
        \\view Swarm(p: ComputeParticles, r: RenderPts) uses Sim {
        \\  @canvas Canvas(label: "Zero-Copy Sim", role: Img, width: 800px, height: 600px, bg: Sim.bg) {
        \\    @canvas ComputePass(source: ComputeParticles, workgroup: 64, mode: "integrate")
        \\    ShaderPass(source: ComputeParticles, extra: RenderPts, mode: "procedural")
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\// Exact compiled Slab SoA slab layout: 32-byte meta header followed by contiguous f32 columns in canonical alphabetical order (`vx, vy, x, y`)
        \\const cap = 256;
        \\const pBuf = new ArrayBuffer(32 + 4 * cap * 4 + cap * 4);
        \\const ComputeParticles = {
        \\  cap, count: cap, state_rev: 1, buf: pBuf, meta: new Uint32Array(pBuf, 0, 8),
        \\  vx: new Float32Array(pBuf, 32, cap),
        \\  vy: new Float32Array(pBuf, 32 + cap * 4, cap),
        \\  x: new Float32Array(pBuf, 32 + cap * 8, cap),
        \\  y: new Float32Array(pBuf, 32 + cap * 12, cap),
        \\};
        \\ComputeParticles.x[0] = 11.5; ComputeParticles.vy[cap - 1] = -3.25;
        \\const rBuf = new ArrayBuffer(32 + 2 * cap * 4);
        \\const RenderPts = {
        \\  cap, count: cap, state_rev: 1, buf: rBuf, meta: new Uint32Array(rBuf, 0, 8),
        \\  x: new Float32Array(rBuf, 32, cap),
        \\  y: new Float32Array(rBuf, 32 + cap * 4, cap),
        \\};
        \\RenderPts.x[0] = 7.0; RenderPts.y[0] = 9.0;
        \\globalThis.__hull = { tables: { ComputeParticles, RenderPts } };
        \\globalThis.window = { addEventListener() {} };
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
        \\const storageWrites = [];
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm", requestAdapter: async () => ({ requestDevice: async () => ({
        \\    createShaderModule: (d) => d, createBindGroupLayout: (d) => d, createPipelineLayout: (d) => d, createBuffer: (d) => ({ ...d }),
        \\    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
        \\    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
        \\    createBindGroup: (d) => d,
        \\    queue: {
        \\      writeBuffer: (buf, bo, data, dOff, len) => { if (buf.usage & 128) storageWrites.push({ data, dOff, len }); },
        \\      submit: () => {},
        \\    },
        \\    createCommandEncoder: () => ({
        \\      beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
        \\      beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, draw() {}, end() {} }),
        \\      finish: () => ({}),
        \\    }),
        \\  }) }) } },
        \\});
        \\const cv = { clientWidth: 800, clientHeight: 600, width: 800, height: 600, getContext: (k) => k === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null, addEventListener() {} };
        \\await initGpuRuntime({ wgsl: "/* wgsl */", canvases: { 0: { canvas: cv } } });
        \\// Both ComputeParticles (ComputePass pkCp) and RenderPts (ShaderPass upSpT) uploaded directly from t.buf!
        \\const pWrite = storageWrites.find((w) => w.data === pBuf);
        \\const rWrite = storageWrites.find((w) => w.data === rBuf);
        \\assert.ok(pWrite, "ComputeParticles must upload zero-copy directly from t.buf");
        \\assert.equal(pWrite.dOff, 32, "byteOffset starts at column 0 (past 32B meta header)");
        \\assert.equal(pWrite.len, 4 * cap * 4, "exact 4*cap*4 contiguous SoA byte length");
        \\assert.ok(rWrite, "RenderPts must upload zero-copy directly from t.buf");
        \\assert.equal(rWrite.dOff, 32);
        \\assert.equal(rWrite.len, 2 * cap * 4);
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}

test "perf 2: Layer 1 pointer hit-test makes 0 getComputedStyle calls and injects 0 DOM nodes across pointermove & theme swap" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  bg: #f8fafc, surface: #ffffff, fg: #0f172a, border: #cbd5e1, primary: #2563eb, accent: #0ea5e9
        \\  dark { bg: #090d16, surface: #111827, fg: #f8fafc, border: #1e293b, primary: #3b82f6, accent: #38bdf8 }
        \\}
        \\hull Samples[64, ring] { values: [64]f32 }
        \\view Chart(s: Samples) uses Ui {
        \\  @canvas Canvas(label: "CPU", role: Img, width: 640px, height: 240px, bg: Ui.surface) {
        \\    Path(data: s.values, reduce: minmax(32), stroke: Ui.primary, hover: Ui.accent)
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\let created = 0, gcsCalls = 0, hitCount = 0;
        \\const mkEl = (tag) => {
        \\  const attrs = {}, ls = {}, el = {
        \\    tagName: tag.toUpperCase(), style: {}, children: [], parentNode: null,
        \\    clientWidth: 640, clientHeight: 240, width: 640, height: 240,
        \\    setAttribute: (k, v) => { attrs[k] = String(v); }, getAttribute: (k) => (k in attrs ? attrs[k] : null),
        \\    addEventListener: (t, f) => (ls[t] ||= []).push(f),
        \\    dispatch: (t, e = {}) => (ls[t] || []).forEach((f) => f({ preventDefault() {}, ...e })),
        \\    getContext: () => null, getBoundingClientRect: () => ({ left: 0, top: 0, width: 640, height: 240 }),
        \\    appendChild(c) { c.parentNode = el; el.children.push(c); return c; },
        \\  };
        \\  return el;
        \\};
        \\const root = mkEl("main"), docEl = { dataset: { theme: "light" } };
        \\const cv = mkEl("canvas"); cv.setAttribute("data-hull-gpu", "0"); root.appendChild(cv);
        \\globalThis.getComputedStyle = () => { gcsCalls++; return { getPropertyValue: () => "" }; };
        \\globalThis.document = {
        \\  documentElement: docEl, createElement: (t) => { created++; return mkEl(t); },
        \\  addEventListener() {}, getElementById: () => null, querySelector: () => cv,
        \\};
        \\const Samples = { cap: 64, policy: 1, count: 16, head: 16, state_rev: 1, values: Float32Array.from({ length: 64 }, (_, i) => 10 + i * 2) };
        \\globalThis.__hull = { tables: { Samples } };
        \\const mgr = await initGpuRuntime({ wgsl: "" });
        \\mgr.byId(0).onHover((h) => { if (h) hitCount++; });
        \\for (let x = 20; x < 620; x += 12) cv.dispatch("pointermove", { clientX: x, clientY: 100, pointerType: "mouse" });
        \\mgr.setTheme("dark");
        \\for (let x = 20; x < 300; x += 14) cv.dispatch("pointermove", { clientX: x, clientY: 100, pointerType: "mouse" });
        \\assert.equal(gcsCalls, 0, "0 getComputedStyle calls at init, pointermove, and theme swap");
        \\assert.equal(created, 0, "0 DOM elements created by Layer 1 hit-test");
        \\assert.equal(hitCount, 70, "all 70 pointermove events produced exact hit callbacks");
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}

test "perf 3: hidden canvases (offsetParent===null / 0x0 rect) do 0 GPU work and 0 idle rAF ticks" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  bg: #ffffff, primary: #2563eb, accent: #10b981, border: #cbd5e1
        \\  dark { bg: #09090b, primary: #3b82f6, accent: #34d399, border: #27272a }
        \\}
        \\hull Samples[64, ring] { values: [64]f32 }
        \\hull Bars[16] { x: [16]f32, y: [16]f32, w: [16]f32, h: [16]f32 }
        \\view Multi(s: Samples, b: Bars) uses Ui {
        \\  @dom Stack {
        \\    @canvas Canvas(label: "Wave", role: Img, bg: Ui.bg) { Path(data: s.values, reduce: minmax(32), stroke: Ui.primary) }
        \\    @canvas Canvas(label: "Bars", role: Img, bg: Ui.bg) { Rect(x: b.x, y: b.y, w: b.w, h: b.h, fill: Ui.primary) }
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\const Samples = { cap: 64, policy: 1, count: 16, head: 16, state_rev: 1, values: new Float32Array(64).fill(5) };
        \\const Bars = { cap: 16, count: 4, state_rev: 1, x: new Float32Array([0, 20, 40, 60]), y: new Float32Array([0, 0, 0, 0]), w: new Float32Array([10, 10, 10, 10]), h: new Float32Array([40, 50, 60, 70]) };
        \\globalThis.__hull = { tables: { Samples, Bars } };
        \\const rafs = [], listeners = {};
        \\globalThis.window = { addEventListener: (t, f) => (listeners[t] ||= []).push(f), dispatchEvent: (e) => (listeners[e.type] || []).forEach((f) => f(e)) };
        \\globalThis.requestAnimationFrame = (fn) => { rafs.push(fn); return rafs.length; };
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\let submits = 0, encoders = 0, writes = 0;
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm", requestAdapter: async () => ({ requestDevice: async () => ({
        \\    createShaderModule: (d) => d, createBuffer: (d) => ({ ...d }),
        \\    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
        \\    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
        \\    createBindGroup: (d) => d,
        \\    queue: { writeBuffer: () => { writes++; }, submit: () => { submits++; } },
        \\    createCommandEncoder: () => { encoders++; return { beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }), beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, draw() {}, end() {} }), finish: () => ({}) }; },
        \\  }) }) } },
        \\});
        \\// Both canvases hidden (inactive route: offsetParent === null, 0x0 client rect)
        \\const mkHidden = () => ({
        \\  offsetParent: null, clientWidth: 0, clientHeight: 0, width: 320, height: 180,
        \\  getBoundingClientRect: () => ({ left: 0, top: 0, width: 0, height: 0 }),
        \\  getContext: (k) => k === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null,
        \\  addEventListener() {},
        \\});
        \\const cv0 = mkHidden(), cv1 = mkHidden();
        \\const mgr = await initGpuRuntime({ wgsl: "/* wgsl */", watchTables: true, canvases: { 0: { canvas: cv0 }, 1: { canvas: cv1 } } });
        \\assert.equal(encoders, 0, "0 command encoders at boot on hidden route");
        \\assert.equal(submits, 0, "0 queue.submit calls at boot on hidden route");
        \\assert.equal(rafs.length, 0, "0 idle rAF ticks scheduled when 0 canvases are visible");
        \\// Table mutations + hull:commit + theme swap while hidden do 0 GPU work
        \\writes = 0;
        \\Samples.state_rev = 2; Bars.state_rev = 2;
        \\window.dispatchEvent({ type: "hull:commit" });
        \\mgr.setTheme("dark");
        \\while (rafs.length) rafs.shift()();
        \\assert.equal(encoders, 0, "still 0 command encoders while hidden");
        \\assert.equal(submits, 0, "still 0 GPU submits while hidden");
        \\assert.equal(writes, 0, "0 queue.writeBuffer uploads while hidden");
        \\assert.equal(rafs.length, 0, "rAF loop stays asleep while hidden");
        \\// Navigate to route showing canvas 0 (canvas 1 remains hidden)
        \\cv0.offsetParent = {}; cv0.clientWidth = 400; cv0.clientHeight = 200;
        \\cv0.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 200 });
        \\mgr.syncTables();
        \\assert.equal(mgr.byId(0).getStats().frames, 1, "visible canvas 0 catches up and renders");
        \\assert.equal(mgr.byId(0).getStats().dark, true, "visible canvas 0 picked up dark theme");
        \\assert.equal(mgr.byId(1).getStats().frames, 0, "hidden canvas 1 still did 0 frames");
        \\assert.equal(rafs.length, 1, "watchTables rAF wakes while a canvas is visible");
        \\// Navigate away (hide canvas 0 again): next rAF tick shuts loop back down to 0 Hz
        \\cv0.offsetParent = null; cv0.clientWidth = 0; cv0.clientHeight = 0;
        \\cv0.getBoundingClientRect = () => ({ left: 0, top: 0, width: 0, height: 0 });
        \\const prevSubmits = submits;
        \\rafs.shift()();
        \\assert.equal(submits, prevSubmits, "0 GPU submits after canvas hidden");
        \\assert.equal(rafs.length, 0, "rAF loop shuts down cleanly when all canvases become hidden");
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}
