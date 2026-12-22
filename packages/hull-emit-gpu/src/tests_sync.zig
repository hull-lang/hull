//! Comprehensive tests for multi-mark direct SoA-to-GPU binding (`Path`, `Segment`, `Circle`, `Arc`),
//! rAF `state_rev` polling, and `external=1` `MediaQuad` rAF-batched theme swap.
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

test "direct SoA binding: Path (ring subarray), Segment, Circle, Arc + rAF state_rev polling" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  bg: #fafafa
        \\  primary: #2563eb
        \\  accent: #10b981
        \\  border: #cbd5e1
        \\  dark {
        \\    bg: #09090b
        \\    primary: #3b82f6
        \\    accent: #34d399
        \\    border: #27272a
        \\  }
        \\}
        \\hull Samples[64, ring] { values: [64]f32 }
        \\hull Lines[32] { x0: [32]f32, y0: [32]f32, x1: [32]f32, y1: [32]f32 }
        \\hull Pts[32] { x: [32]f32, y: [32]f32, r: [32]f32 }
        \\hull Slices[16] { a0: [16]f32, a1: [16]f32 }
        \\view MultiSoa(samples: Samples, lines: Lines, pts: Pts, slices: Slices) uses Ui {
        \\  @dom Stack(dir: Col) {
        \\    @canvas Canvas(label: "Wave", role: Img, bg: Ui.bg) {
        \\      Path(data: samples.values, reduce: minmax(32), stroke: Ui.primary)
        \\    }
        \\    @canvas Canvas(label: "Geo", role: Img, bg: Ui.bg) {
        \\      Segment(x0: lines.x0, y0: lines.y0, x1: lines.x1, y1: lines.y1, stroke: Ui.border)
        \\      Circle(x: pts.x, y: pts.y, r: pts.r, fill: Ui.primary)
        \\    }
        \\    @canvas Canvas(label: "Donut", role: Img, bg: Ui.bg) {
        \\      Arc(cx: 100, cy: 100, r_inner: 30, r_outer: 70, start: slices.a0, end: slices.a1, fill: Ui.accent)
        \\    }
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 3), bundle.canvas_count);
    for (&[_][]const u8{
        "table:\"Samples\"", "dataCol:\"values\"",
        "table:\"Lines\"",   "x0Col:\"x0\"", "y0Col:\"y0\"", "x1Col:\"x1\"", "y1Col:\"y1\"",
        "table:\"Pts\"",     "xCol:\"x\"",   "yCol:\"y\"",   "rCol:\"r\"",
        "table:\"Slices\"",  "a0Col:\"a0\"", "a1Col:\"a1\"",
    }) |tok| {
        try std.testing.expect(std.mem.indexOf(u8, bundle.js, tok) != null);
    }
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\const Samples = { cap: 64, policy: 1, count: 60, head: 60, state_rev: 1, meta: new Uint32Array([60, 1, 0, 0, 60, 63, 0, 0]), values: new Float32Array(64) };
        \\for (let i = 0; i < 60; i++) Samples.values[i] = i * 2;
        \\const Lines = { cap: 32, count: 3, state_rev: 1, x0: new Float32Array([0, 10, 20]), y0: new Float32Array([5, 15, 25]), x1: new Float32Array([100, 110, 120]), y1: new Float32Array([5, 15, 25]) };
        \\const Pts = { cap: 32, count: 5, state_rev: 1, x: new Float32Array([10, 20, 30, 40, 50]), y: new Float32Array([15, 25, 35, 45, 55]), r: new Float32Array([4, 5, 6, 7, 8]) };
        \\const Slices = { cap: 16, count: 2, state_rev: 1, a0: new Float32Array([0, 3.14]), a1: new Float32Array([3.14, 6.28]) };
        \\globalThis.__hull = { tables: { Samples, Lines, Pts, Slices } };
        \\const rafs = [];
        \\globalThis.requestAnimationFrame = (fn) => { rafs.push(fn); return rafs.length; };
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\const draws = [], pathWrites = [];
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm", requestAdapter: async () => ({ requestDevice: async () => ({
        \\    createShaderModule: (d) => d, createBuffer: (d) => ({ ...d }),
        \\    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
        \\    createRenderPipeline: (d) => ({ ep: d.vertex.entryPoint, getBindGroupLayout: () => ({}) }),
        \\    createBindGroup: (d) => d,
        \\    queue: {
        \\      writeBuffer: (buf, bo, data, dOff, len) => { if (data === Samples.values.buffer) pathWrites.push({ bo, dOff, len }); },
        \\      submit: () => {},
        \\    },
        \\    createCommandEncoder: () => {
        \\      let cur = "";
        \\      return {
        \\        beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
        \\        beginRenderPass: () => ({ setPipeline(p) { cur = p.ep; }, setBindGroup() {}, draw(v, inst) { draws.push([cur, inst]); }, end() {} }),
        \\        finish: () => ({}),
        \\      };
        \\    },
        \\  }) }) } },
        \\});
        \\const mkCv = () => ({ clientWidth: 320, clientHeight: 160, width: 320, height: 160, getContext: (k) => k === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null, addEventListener() {}, getBoundingClientRect: () => ({ left: 0, top: 0 }) });
        \\const mgr = await initGpuRuntime({ wgsl: "/* wgsl */", watchTables: true, canvases: { 0: { canvas: mkCv() }, 1: { canvas: mkCv() }, 2: { canvas: mkCv() } } });
        \\// Verify all 4 marks drew directly from SoA tables with ZERO imperative setter calls!
        \\assert.ok(draws.some(([ep, n]) => ep === "vs_path" && n === 31), "Path drew 31 bucket segments");
        \\assert.ok(draws.some(([ep, n]) => ep === "vs_segment" && n === 3), "Segment drew 3 instances");
        \\assert.ok(draws.some(([ep, n]) => ep === "vs_circle" && n === 5), "Circle drew 5 instances");
        \\assert.ok(draws.some(([ep, n]) => ep === "vs_arc" && n === 2), "Arc drew 2 instances");
        \\assert.equal(mgr.byId(0).getStats().count, 60);
        \\// Ring wrap-around dirty-slice subarray upload + rAF state_rev polling (NO hull:commit!)
        \\draws.length = 0; pathWrites.length = 0;
        \\for (let i = 0; i < 8; i++) Samples.values[(60 + i) & 63] = 200 + i;
        \\Samples.head = 68; Samples.count = 64; Samples.state_rev = 2;
        \\Pts.count = 6; Pts.state_rev = 2;
        \\assert.ok(rafs.length >= 1, "watchTables rAF tick must be scheduled");
        \\rafs.shift()();
        \\assert.equal(pathWrites.length, 2, "ring wrap 60..68 must emit 2 dirty subarray slices");
        \\assert.deepEqual(pathWrites[0], { bo: 60 * 4, dOff: 60 * 4, len: 4 * 4 });
        \\assert.deepEqual(pathWrites[1], { bo: 0, dOff: 0, len: 4 * 4 });
        \\assert.ok(draws.some(([ep, n]) => ep === "vs_circle" && n === 6), "rAF state_rev poll auto-redrew 6 circles");
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}

test "rAF-batched theme swap skips procedural OffscreenCanvas repaint on external=1 MediaQuad" {
    const gpa = std.testing.allocator;
    const src =
        \\theme T {
        \\  bg: #ffffff
        \\  border: #e4e4e7
        \\  primary: #2563eb
        \\  accent: #10b981
        \\  dark {
        \\    bg: #09090b
        \\    border: #27272a
        \\    primary: #3b82f6
        \\    accent: #34d399
        \\  }
        \\}
        \\hull Bars[16] { x: [16]f32, y: [16]f32, w: [16]f32, h: [16]f32 }
        \\hull Feeds[9, reject] { fps: [9]u16 }
        \\view Mixed(bars: Bars, feeds: Feeds) uses T {
        \\  @dom Stack(dir: Col) {
        \\    @canvas Canvas(label: "Bars", role: Img, bg: T.bg) { Rect(x: bars.x, y: bars.y, w: bars.w, h: bars.h, fill: T.primary) }
        \\    @canvas Canvas(label: "Feeds", role: Region, bg: T.bg) { MediaQuad(table: Feeds, border: T.border, glow_color: T.accent) }
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\const Bars = { cap: 16, count: 2, state_rev: 1, x: new Float32Array([0, 20]), y: new Float32Array([0, 0]), w: new Float32Array([10, 10]), h: new Float32Array([50, 60]) };
        \\globalThis.__hull = { tables: { Bars } };
        \\let procCreated = 0;
        \\globalThis.OffscreenCanvas = class { constructor(w, h) { procCreated++; this.width = w; this.height = h; } getContext() { return null; } };
        \\const rafs = [];
        \\globalThis.requestAnimationFrame = (fn) => { rafs.push(fn); return rafs.length; };
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2 };
        \\let passes = 0;
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm", requestAdapter: async () => ({ requestDevice: async () => ({
        \\    limits: { minUniformBufferOffsetAlignment: 256 },
        \\    createShaderModule: (d) => d, createBindGroupLayout: (d) => d, createPipelineLayout: (d) => d,
        \\    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }), createSampler: (d) => d,
        \\    createBuffer: (d) => ({ ...d }), createBindGroup: (d) => d,
        \\    queue: { writeBuffer() {}, submit() {} },
        \\    createCommandEncoder: () => ({ beginRenderPass: () => { passes++; return { setPipeline() {}, setBindGroup() {}, draw() {}, end() {} }; }, finish: () => ({}) }),
        \\  }) }) } },
        \\});
        \\const mkCv = () => ({ clientWidth: 400, clientHeight: 200, width: 400, height: 200, getContext: (k) => k === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null, addEventListener() {} });
        \\const mgr = await initGpuRuntime({ wgsl: "/* wgsl */", canvases: { 0: { canvas: mkCv() }, 1: { canvas: mkCv(), tileCount: 4, external: true, autoPlay: false } } });
        \\passes = 0; rafs.length = 0;
        \\mgr.setTheme(true); mgr.setTheme(false); mgr.setTheme(true);
        \\assert.equal(rafs.length, 1, "3 toggles coalesce to 1 rAF");
        \\assert.equal(passes, 0, "no sync redraw before rAF");
        \\rafs.shift()();
        \\assert.equal(passes, 1, "only non-external canvas repaints on theme swap");
        \\assert.equal(procCreated, 0, "external=1 MediaQuad must skip procedural OffscreenCanvas repaint");
        \\assert.equal(mgr.byId(1).getStats().dark, true);
        \\assert.equal(mgr.byId(1).getStats().procCanvases, 0);
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}
