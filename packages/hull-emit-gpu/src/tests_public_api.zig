//! Public Chart API & Automatic `ResizeObserver` tests for `hull-emit-gpu`:
//! 1. `window.__hullGpu.byId(id)` resolves by DOM `id` / `data-chart-id` (numeric fallback ONLY for `typeof id === 'number'`)
//! 2. `api.setTheme(isDark)` & `api.setPalette({ bg, border, primary, accent, series })` without minified field patching
//! 3. Shared automatic `ResizeObserver` re-syncs backing resolution & redraws on box change / route reveal (0 work when hidden)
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

test "public API 1: __hullGpu.byId resolves by DOM id / data-chart-id with number-only index fallback" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  bg: #ffffff, primary: #2563eb, accent: #0ea5e9, border: #cbd5e1
        \\  dark { bg: #090d16, primary: #3b82f6, accent: #38bdf8, border: #1e293b }
        \\}
        \\hull Samples[64, ring] { values: [64]f32 }
        \\hull Bars[16] { x: [16]f32, y: [16]f32, w: [16]f32, h: [16]f32 }
        \\view Dash(s: Samples, b: Bars) uses Ui {
        \\  @dom Stack {
        \\    @canvas Canvas(label: "Frame Pacing", role: Img, bg: Ui.bg) { Path(data: s.values, reduce: minmax(32), stroke: Ui.primary) }
        \\    @canvas Canvas(label: "Bench Bars", role: Img, bg: Ui.bg) { Rect(x: b.x, y: b.y, w: b.w, h: b.h, fill: Ui.primary) }
        \\    @canvas Canvas(label: "Unnamed", role: Img, bg: Ui.bg) { Path(data: s.values, reduce: minmax(32), stroke: Ui.accent) }
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\const mkCv = (id, chartId) => {
        \\  const attrs = chartId ? { "data-chart-id": chartId } : {};
        \\  return {
        \\    id: id || "", clientWidth: 400, clientHeight: 200, width: 400, height: 200,
        \\    getAttribute: (k) => (k in attrs ? attrs[k] : null),
        \\    getContext: () => null, addEventListener() {},
        \\  };
        \\};
        \\const cv0 = mkCv("frame-pacing", null);
        \\const cv1 = mkCv("", "bench-bars");
        \\const cv2 = mkCv("", null);
        \\globalThis.window = { addEventListener() {} };
        \\const mgr = await initGpuRuntime({ wgsl: "", canvases: { 0: { canvas: cv0 }, 1: { canvas: cv1 }, 2: { canvas: cv2 } } });
        \\assert.strictEqual(window.__hullGpu, mgr);
        \\assert.strictEqual(window.__hullGpu.byId("frame-pacing"), mgr.canvases[0], "resolves by DOM canvas.id");
        \\assert.strictEqual(window.__hullGpu.byId("bench-bars"), mgr.canvases[1], "resolves by data-chart-id attribute");
        \\assert.strictEqual(window.__hullGpu.byId(0), mgr.canvases[0], "numeric fallback when typeof id === 'number'");
        \\assert.strictEqual(window.__hullGpu.byId(2), mgr.canvases[2], "numeric fallback for unnamed canvas");
        \\assert.strictEqual(window.__hullGpu.byId("0"), null, "string '0' must NOT fall back to numeric index");
        \\assert.strictEqual(window.__hullGpu.byId(""), null, "empty string must NOT match canvas with id=''");
        \\assert.strictEqual(window.__hullGpu.byId("does-not-exist"), null);
        \\assert.strictEqual(window.__hullGpu.byId(99), null);
        \\assert.strictEqual(window.__hullGpu.byId(null), null);
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}

test "public API 2: api.setTheme(isDark) and api.setPalette({ bg, border, primary, accent, series })" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  bg: #ffffff, primary: #2563eb, accent: #0ea5e9, border: #cbd5e1
        \\  dark { bg: #090d16, primary: #3b82f6, accent: #38bdf8, border: #1e293b }
        \\}
        \\hull Samples[64, ring] { values: [64]f32 }
        \\view Wave(s: Samples) uses Ui {
        \\  @canvas Canvas(label: "Wave", role: Img, width: 640px, height: 240px, bg: Ui.bg) {
        \\    Path(data: s.values, reduce: minmax(32), stroke: Ui.primary, fill_from: Ui.primary, fill_to: Ui.bg, hover: Ui.accent)
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\const fills = [], strokes = [], stops = [];
        \\const mkCtx2d = () => ({
        \\  fillStyle: "", strokeStyle: "", lineWidth: 1, lineJoin: "", lineCap: "", globalAlpha: 1,
        \\  setTransform() {}, clearRect() {}, save() {}, restore() {}, beginPath() {}, moveTo() {}, lineTo() {}, closePath() {},
        \\  createLinearGradient: () => ({ addColorStop: (o, c) => stops.push([o, c]) }),
        \\  fillRect() { fills.push(this.fillStyle); },
        \\  fill() {},
        \\  stroke() { strokes.push(this.strokeStyle); },
        \\});
        \\const cv = {
        \\  id: "frame-pacing", offsetParent: {}, clientWidth: 640, clientHeight: 240, width: 640, height: 240,
        \\  getBoundingClientRect: () => ({ left: 0, top: 0, width: cv.clientWidth, height: cv.clientHeight }),
        \\  getContext: (k) => (k === "2d" ? mkCtx2d() : null),
        \\  addEventListener() {},
        \\};
        \\globalThis.window = { addEventListener() {} };
        \\const mgr = await initGpuRuntime({ wgsl: "", canvases: { 0: { canvas: cv } } });
        \\const api = window.__hullGpu.byId("frame-pacing");
        \\assert.ok(api);
        \\api.setSeries(Float32Array.from({ length: 32 }, (_, i) => 10 + i));
        \\// 1. Visible setTheme(true) updates dark flag & redraws with dark theme immediately
        \\fills.length = 0; strokes.length = 0;
        \\const fBefore = api.getStats().frames;
        \\api.setTheme(true);
        \\assert.equal(api.getStats().dark, true);
        \\assert.equal(api.getStats().frames, fBefore + 1, "visible setTheme triggers redraw");
        \\assert.equal(fills.at(-1), "#090d16", "dark background applied");
        \\assert.equal(strokes.at(-1), "#3b82f6", "dark stroke applied");
        \\// 2. Public setPalette applies semantic hex overrides without touching minified fields
        \\fills.length = 0; strokes.length = 0; stops.length = 0;
        \\api.setPalette({ bg: "#111726", border: "#263248", primary: "#4f46e5", accent: "#38bdf8", series: ["#4f46e5", "#0ea5e9"] });
        \\assert.equal(fills.at(-1), "#111726", "setPalette bg hex applied to Canvas2D");
        \\assert.equal(strokes.at(-1), "#4f46e5", "setPalette primary hex applied to Path stroke");
        \\assert.ok(stops.some(([, c]) => c === "#4f46e5"), "setPalette primary applied to Path gradient fill");
        \\assert.ok(stops.some(([, c]) => c === "#111726"), "setPalette bg applied to Path gradient end");
        \\// 3. Hidden setTheme(false) & setPalette do 0 redraws, set pending dirty flag, and catch up on reveal
        \\cv.offsetParent = null; cv.clientWidth = 0; cv.clientHeight = 0;
        \\const fHidden = api.getStats().frames;
        \\api.setTheme(false);
        \\api.setPalette({ primary: "#10b981" });
        \\assert.equal(api.getStats().dark, false);
        \\assert.equal(api.getStats().frames, fHidden, "0 redraws while canvas is hidden");
        \\// Reveal canvas and sync -> catches up pending theme + palette override
        \\cv.offsetParent = {}; cv.clientWidth = 640; cv.clientHeight = 240;
        \\strokes.length = 0;
        \\mgr.syncTables();
        \\assert.equal(api.getStats().frames, fHidden + 1, "pending theme+palette caught up on reveal");
        \\assert.equal(strokes.at(-1), "#10b981", "pending palette override rendered on reveal");
        \\// 4. WebGPU linear RGBA verification for setPalette({ bg, primary, accent, border })
        \\const gpuClears = [], gpuUniforms = [];
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm", requestAdapter: async () => ({ requestDevice: async () => ({
        \\    createShaderModule: (d) => d, createBuffer: (d) => ({ ...d }),
        \\    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
        \\    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
        \\    createBindGroup: (d) => d,
        \\    queue: {
        \\      writeBuffer: (buf, bo, data, dOff, len) => { if (len === 160) gpuUniforms.push(new Float32Array(data.slice(dOff, dOff + len))); },
        \\      submit: () => {},
        \\    },
        \\    createCommandEncoder: () => ({
        \\      beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
        \\      beginRenderPass: (d) => { gpuClears.push(d.colorAttachments[0].clearValue); return { setPipeline() {}, setBindGroup() {}, draw() {}, end() {} }; },
        \\      finish: () => ({}),
        \\    }),
        \\  }) }) } },
        \\});
        \\const gpuCv = {
        \\  id: "gpu-wave", offsetParent: {}, clientWidth: 640, clientHeight: 240, width: 640, height: 240,
        \\  getBoundingClientRect: () => ({ left: 0, top: 0, width: 640, height: 240 }),
        \\  getContext: (k) => k === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null,
        \\  addEventListener() {},
        \\};
        \\await initGpuRuntime({ wgsl: "/* wgsl */", canvases: { 0: { canvas: gpuCv } } });
        \\const gApi = window.__hullGpu.byId("gpu-wave");
        \\assert.equal(gApi.backend, "webgpu");
        \\gApi.setPalette({ bg: "#000000", primary: "#4f46e5", accent: "#ffffff", border: "#123456" });
        \\// #000000 -> [0,0,0,1]; #4f46e5 linear R ≈ 0.0782, G ≈ 0.0612, B ≈ 0.7835 (uF[16..19])
        \\assert.deepEqual(gpuClears.at(-1), [0, 0, 0, 1], "WebGPU clearValue updated to linear #000000");
        \\const u = gpuUniforms.at(-1);
        \\assert.ok(Math.abs(u[16] - 0.0782) < 0.002 && Math.abs(u[18] - 0.7835) < 0.002, "WebGPU Path stroke linear RGBA updated from #4f46e5");
        \\assert.ok(Math.abs(u[28] - 1.0) < 0.001 && Math.abs(u[30] - 1.0) < 0.001, "WebGPU accent linear RGBA updated from #ffffff");
        \\assert.ok(Math.abs(u[32] - 0.00605) < 0.001 && Math.abs(u[34] - 0.09306) < 0.001, "WebGPU border linear RGBA updated from #123456");
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}

test "public API 3: shared ResizeObserver auto-resyncs resolution and redraws on box change and route reveal" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  bg: #ffffff, primary: #2563eb, accent: #10b981, border: #cbd5e1
        \\  dark { bg: #09090b, primary: #3b82f6, accent: #34d399, border: #27272a }
        \\}
        \\hull Samples[64, ring] { values: [64]f32 }
        \\hull Bars[16] { x: [16]f32, y: [16]f32, w: [16]f32, h: [16]f32 }
        \\view Layout(s: Samples, b: Bars) uses Ui {
        \\  @dom Stack {
        \\    @canvas Canvas(label: "Main", role: Img, bg: Ui.bg) { Path(data: s.values, reduce: minmax(32), stroke: Ui.primary) }
        \\    @canvas Canvas(label: "HiddenRoute", role: Img, bg: Ui.bg) { Rect(x: b.x, y: b.y, w: b.w, h: b.h, fill: Ui.primary) }
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\const roInstances = [];
        \\globalThis.ResizeObserver = class {
        \\  constructor(cb) { this.cb = cb; this.observed = []; roInstances.push(this); }
        \\  observe(el) { this.observed.push(el); }
        \\  disconnect() {}
        \\};
        \\globalThis.devicePixelRatio = 2;
        \\globalThis.window = { addEventListener() {} };
        \\const cv0 = {
        \\  id: "main-chart", offsetParent: {}, clientWidth: 640, clientHeight: 240, width: 640, height: 240,
        \\  getBoundingClientRect: () => ({ left: 0, top: 0, width: cv0.clientWidth, height: cv0.clientHeight }),
        \\  getContext: () => null, addEventListener() {},
        \\};
        \\const cv1 = {
        \\  id: "route-chart", offsetParent: null, clientWidth: 0, clientHeight: 0, width: 320, height: 180,
        \\  getBoundingClientRect: () => ({ left: 0, top: 0, width: cv1.clientWidth, height: cv1.clientHeight }),
        \\  getContext: () => null, addEventListener() {},
        \\};
        \\const mgr = await initGpuRuntime({ wgsl: "", canvases: { 0: { canvas: cv0 }, 1: { canvas: cv1 } } });
        \\assert.equal(roInstances.length, 1, "exactly ONE shared ResizeObserver attached");
        \\assert.deepEqual(roInstances[0].observed, [cv0, cv1], "observes every managed canvas");
        \\const a0 = window.__hullGpu.byId("main-chart");
        \\const a1 = window.__hullGpu.byId("route-chart");
        \\assert.equal(a0.getStats().frames, 1);
        \\assert.equal(cv0.width, 1280); assert.equal(cv0.height, 480);
        \\assert.equal(a1.getStats().frames, 0, "hidden canvas starts with 0 frames");
        \\// Unchanged initial ResizeObserver fire must NOT trigger a redundant redraw
        \\roInstances[0].cb([{ target: cv0, contentRect: { width: 640, height: 240 } }]);
        \\assert.equal(a0.getStats().frames, 1, "no wasted redraw when size is unchanged");
        \\// Sidebar collapse expands main canvas from 640x240 -> 860x240
        \\cv0.clientWidth = 860;
        \\roInstances[0].cb([{ target: cv0, contentRect: { width: 860, height: 240 } }]);
        \\assert.equal(a0.getStats().frames, 2, "ResizeObserver auto-redraws on box width change");
        \\assert.equal(a0.getStats().width, 860);
        \\assert.equal(cv0.width, 1720, "backing resolution resynced at DPR=2");
        \\// Hidden canvas receiving 0x0 resize does 0 work
        \\roInstances[0].cb([{ target: cv1, contentRect: { width: 0, height: 0 } }]);
        \\assert.equal(a1.getStats().frames, 0, "0x0 ResizeObserver callback does 0 work");
        \\// Route reveal: hidden canvas becomes visible at 720x260
        \\cv1.offsetParent = {}; cv1.clientWidth = 720; cv1.clientHeight = 260;
        \\roInstances[0].cb([{ target: cv1, contentRect: { width: 720, height: 260 } }]);
        \\assert.equal(a1.getStats().frames, 1, "route reveal via ResizeObserver triggers catch-up redraw");
        \\assert.equal(cv1.width, 1440); assert.equal(cv1.height, 520);
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}

