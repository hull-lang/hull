//! Release proofs for the paths that `tests_host_lifecycle.zig` does not reach: a throw in the
//! first draw, a second canvas that cannot start, a dispose during device-loss recovery,
//! a second `setPlaying(true)`, and VideoFrames pushed after dispose.

const std = @import("std");
const syntax = @import("hull_syntax");
const gpu = @import("root.zig");
const tutil = @import("tests.zig");

const SOURCE =
    \\theme Ui { bg: #0b0f19, accent: #22d3ee, border: #1e293b }
    \\hull Feeds[4] { glow: [4]u8, dim: [4]u8 }
    \\view Wall(f: Feeds) uses Ui {
    \\  @dom Stack(dir: Col, label: "Walls") {
    \\    @canvas Canvas(label: "Left", role: Img, bg: Ui.bg) { MediaQuad(table: Feeds, border: Ui.border) }
    \\    @canvas Canvas(label: "Right", role: Img, bg: Ui.bg) { MediaQuad(table: Feeds, border: Ui.border) }
    \\  }
    \\}
;

const PRELUDE =
    \\
    \\import assert from "node:assert/strict";
    \\let nextRaf = 1, liveBuffers = 0, openFrames = 0, lose = null, adapterGate = null;
    \\const rafs = new Map(), listeners = new Set();
    \\globalThis.addEventListener = (t, f) => listeners.add(f);
    \\globalThis.removeEventListener = (t, f) => listeners.delete(f);
    \\globalThis.requestAnimationFrame = (cb) => { rafs.set(nextRaf, cb); return nextRaf++; };
    \\globalThis.cancelAnimationFrame = (id) => { rafs.delete(id); };
    \\const makeDevice = () => ({
    \\  lost: new Promise((r) => { lose = () => r({ reason: "unknown" }); }),
    \\  addEventListener() {},
    \\  createShaderModule: (d) => d, createBindGroupLayout: (d) => d, createPipelineLayout: (d) => d,
    \\  createRenderPipeline: (d) => d, createSampler: (d) => d, createBindGroup: (d) => d,
    \\  createBuffer: () => { liveBuffers++; let live = 1; return { destroy() { liveBuffers -= live; live = 0; } }; },
    \\  importExternalTexture: () => ({}),
    \\  queue: { writeBuffer() {}, submit() {} },
    \\  createCommandEncoder: () => ({
    \\    beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, draw() {}, end() {} }), finish: () => ({}),
    \\  }),
    \\});
    \\Object.defineProperty(globalThis, "navigator", { configurable: true, value: { gpu: {
    \\  getPreferredCanvasFormat: () => "bgra8unorm",
    \\  requestAdapter: async () => { await adapterGate; return { requestDevice: async () => makeDevice() }; },
    \\} } });
    \\const mkCanvas = () => {
    \\  const kinds = [];
    \\  return {
    \\    kinds, offsetParent: {}, clientWidth: 640, clientHeight: 360, width: 640, height: 360,
    \\    getBoundingClientRect: () => ({ left: 0, top: 0, width: 640, height: 360 }),
    \\    addEventListener() {}, removeEventListener() {},
    \\    getContext: (k) => {
    \\      kinds.push(k);
    \\      return k === "webgpu" ? { configure() {}, unconfigure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null;
    \\    },
    \\  };
    \\};
    \\const mkFrame = () => {
    \\  openFrames++;
    \\  let live = 1;
    \\  return { displayWidth: 320, displayHeight: 180, close() { openFrames -= live; live = 0; } };
    \\};
    \\const boom = () => { throw new Error("decoder failed"); };
    \\
;

fn run(harness: []const u8) !void {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, SOURCE);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var bundle = try gpu.emitGpuSceneBundle(gpa, SOURCE, &unit);
    defer bundle.deinit(gpa);
    const module = try std.mem.concat(gpa, u8, &.{ bundle.js, PRELUDE, harness });
    defer gpa.free(module);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, module);
}

test "a throw in the first draw releases the canvas buffers and listeners" {
    try run(
        \\await assert.rejects(initGpuCanvas(SCENES[0], { canvas: mkCanvas(), wgsl: "x", frameSource: boom }), /decoder failed/);
        \\assert.equal(liveBuffers, 0);
        \\assert.equal(listeners.size, 0);
        \\assert.equal(rafs.size, 0);
    );
}

test "a canvas that cannot start disposes the canvases that started before it" {
    try run(
        \\const canvases = { 0: { canvas: mkCanvas(), external: true }, 1: { canvas: mkCanvas(), frameSource: boom } };
        \\await assert.rejects(initGpuRuntime({ wgsl: "x", canvases }), /decoder failed/);
        \\assert.equal(liveBuffers, 0);
        \\assert.equal(listeners.size, 0);
        \\assert.equal(rafs.size, 0);
    );
}

test "dispose during device-loss recovery makes no fallback context" {
    try run(
        \\const cv = mkCanvas();
        \\const h = await mountHullGpu(cv, { wgsl: "x", external: true });
        \\assert.equal(h.backend, "webgpu");
        \\let open;
        \\adapterGate = new Promise((r) => { open = r; });
        \\lose();
        \\await new Promise((r) => setTimeout(r, 0));
        \\h.dispose();
        \\open();
        \\await new Promise((r) => setTimeout(r, 0));
        \\assert.deepEqual(cv.kinds, ["webgpu"]);
        \\assert.equal(liveBuffers, 0);
    );
}

test "setPlaying(true) two times keeps one rAF loop" {
    try run(
        \\const h = await mountHullGpu(mkCanvas(), { wgsl: "x", external: true, autoPlay: true });
        \\h.setPlaying(true);
        \\h.setPlaying(true);
        \\assert.equal(rafs.size, 1);
        \\h.dispose();
        \\assert.equal(rafs.size, 0);
    );
}

test "VideoFrames pushed after dispose are closed" {
    try run(
        \\const h = await mountHullGpu(mkCanvas(), { wgsl: "x", external: true, autoPlay: false });
        \\h.dispose();
        \\h.pushExternalFrame(0, mkFrame());
        \\h.pushExternalFrames([mkFrame(), mkFrame()]);
        \\h.renderExternalFrames([mkFrame()]);
        \\assert.equal(openFrames, 0);
    );
}
