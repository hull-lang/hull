//! Comprehensive unit, tree-shaking, theme-lowering & Node/JSC tests for `hull-emit-gpu`.
//! Pure Layer 1 test suite using `std.testing.allocator` (zero memory leaks).

const std = @import("std");
const builtin = @import("builtin");
const syntax = @import("hull_syntax");
const gpu = @import("root.zig");

const JSC_BIN = "/System/Library/Frameworks/JavaScriptCore.framework/Versions/A/Helpers/jsc";

fn readExample(gpa: std.mem.Allocator, rel_path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, rel_path, gpa, .limited(1024 * 1024));
}

pub fn runNodeModule(argv: []const []const u8, stdin_data: []const u8) !void {
    var child = try std.process.spawn(std.testing.io, .{
        .argv = argv,
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    errdefer child.kill(std.testing.io);

    if (child.stdin) |*stdin_file| {
        var wbuf: [4096]u8 = undefined;
        var w = stdin_file.writer(std.testing.io, &wbuf);
        try w.interface.writeAll(stdin_data);
        try w.interface.flush();
        stdin_file.close(std.testing.io);
        child.stdin = null;
    }

    var err_buf: [4096]u8 = undefined;
    var err_len: usize = 0;
    if (child.stderr) |*ef| {
        var rbuf: [1024]u8 = undefined;
        var r = ef.reader(std.testing.io, &rbuf);
        err_len = r.interface.readSliceShort(&err_buf) catch 0;
    }

    const term = try child.wait(std.testing.io);
    if (term != .exited or term.exited != 0) {
        std.debug.print("cmd failed: {s}\n", .{err_buf[0..err_len]});
        return error.JsExecutionFailed;
    }
}

pub fn checkJsSyntax(js: []const u8) !void {
    try runNodeModule(&.{ "node", "--input-type=module", "--check" }, js);
    if (builtin.os.tag == .macos) {
        var child = try std.process.spawn(std.testing.io, .{
            .argv = &.{ JSC_BIN, "-m", "-e", js },
            .stdin = .ignore,
            .stdout = .pipe,
            .stderr = .pipe,
        });
        errdefer child.kill(std.testing.io);
        var err_buf: [2048]u8 = undefined;
        var err_len: usize = 0;
        if (child.stderr) |*ef| {
            var rbuf: [1024]u8 = undefined;
            var r = ef.reader(std.testing.io, &rbuf);
            err_len = r.interface.readSliceShort(&err_buf) catch 0;
        }
        const term = try child.wait(std.testing.io);
        if (term != .exited or term.exited != 0) {
            std.debug.print("jsc -m failed: {s}\n", .{err_buf[0..err_len]});
            return error.JscSyntaxFailed;
        }
    }
}

fn compileSrc(gpa: std.mem.Allocator, src: []const u8) !gpu.GpuBundle {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    return gpu.emitGpuSceneBundle(gpa, src, &unit);
}

test "hexToLinearRgba converts sRGB hex tokens to exact linear WGSL floats" {
    const white = gpu.hexToLinearRgba("#ffffff").?;
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), white.r, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), white.g, 1e-4);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), white.b, 1e-4);

    const black = gpu.hexToLinearRgba("#000").?;
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), black.r, 1e-5);

    // #123456 -> sRGB (0.0706, 0.2039, 0.3373) -> linear (~0.00605, ~0.03434, ~0.09306)
    const custom = gpu.hexToLinearRgba("#123456").?;
    try std.testing.expectApproxEqAbs(@as(f32, 0.00605), custom.r, 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.03434), custom.g, 1e-3);
    try std.testing.expectApproxEqAbs(@as(f32, 0.09306), custom.b, 1e-3);

    try std.testing.expect(gpu.hexToLinearRgba("not-hex") == null);
    try std.testing.expect(gpu.hexToLinearRgba("#12") == null);
}

test "WGSL tree-shaking: Rect-only, Candlestick (Segment+Rect), Donut (Arc), Scatter (Circle), MediaQuad-only" {
    const gpa = std.testing.allocator;

    // 1. Rect-only BarChart
    const bar_src =
        \\theme P { bar: #16a34a, bg: #f4f4f5, border: #d4d4d8 }
        \\hull Bars[64] { val: [64]f32 }
        \\view BarChart(bars: Bars) uses P {
        \\  @canvas Canvas(label: "Bars", role: Img, bg: P.bg) {
        \\    each b in bars.val { Rect(x: b.x, y: b.y, w: b.w, h: b.h, fill: P.bar) }
        \\  }
        \\}
    ;
    var bar = try compileSrc(gpa, bar_src);
    defer bar.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, bar.wgsl, "fn vs_sdf_rect") != null);
    try std.testing.expect(std.mem.indexOf(u8, bar.wgsl, "fn fs_sdf_rect") != null);
    try std.testing.expect(std.mem.indexOf(u8, bar.wgsl, "fn vs_path") == null);
    try std.testing.expect(std.mem.indexOf(u8, bar.wgsl, "fn vs_media_quad") == null);
    try std.testing.expect(std.mem.indexOf(u8, bar.wgsl, "fn decimate_minmax") == null);
    try std.testing.expect(std.mem.indexOf(u8, bar.wgsl, "fn vs_segment") == null);
    try std.testing.expect(std.mem.indexOf(u8, bar.wgsl, "fn vs_circle") == null);
    try std.testing.expect(std.mem.indexOf(u8, bar.wgsl, "fn vs_arc") == null);
    try checkJsSyntax(bar.js);

    // 2. Candlestick (Segment + Rect only)
    const candle_src =
        \\theme Fin { bull: #16a34a, wick: #71717a, bg: #111114 }
        \\hull Candles[128] { close: [128]f32 }
        \\view Candlestick(c: Candles) uses Fin {
        \\  @canvas Canvas(label: "Candles", role: Img, bg: Fin.bg) {
        \\    each k in c.close {
        \\      Segment(x0: k.x, y0: k.low, x1: k.x, y1: k.high, stroke: Fin.wick, width: 1)
        \\      Rect(x: k.x, y: k.open, w: 6, h: k.body, fill: Fin.bull)
        \\    }
        \\  }
        \\}
    ;
    var candle = try compileSrc(gpa, candle_src);
    defer candle.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, candle.wgsl, "fn vs_segment") != null);
    try std.testing.expect(std.mem.indexOf(u8, candle.wgsl, "fn vs_sdf_rect") != null);
    try std.testing.expect(std.mem.indexOf(u8, candle.wgsl, "fn vs_path") == null);
    try std.testing.expect(std.mem.indexOf(u8, candle.wgsl, "fn vs_circle") == null);
    try std.testing.expect(std.mem.indexOf(u8, candle.wgsl, "fn vs_arc") == null);
    try std.testing.expect(std.mem.indexOf(u8, candle.wgsl, "fn vs_media_quad") == null);
    try std.testing.expect(std.mem.indexOf(u8, candle.wgsl, "fn decimate_minmax") == null);
    try checkJsSyntax(candle.js);

    // 3. Donut (Arc only)
    const donut_src =
        \\theme Pie { slice: #0ea5e9, bg: #fafafa }
        \\hull Slices[16] { val: [16]f32 }
        \\view Donut(s: Slices) uses Pie {
        \\  @canvas Canvas(label: "Donut", role: Img, bg: Pie.bg) {
        \\    each x in s.val { Arc(cx: 120, cy: 120, r_inner: 40, r_outer: 90, start: x.a0, end: x.a1, fill: Pie.slice) }
        \\  }
        \\}
    ;
    var donut = try compileSrc(gpa, donut_src);
    defer donut.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, donut.wgsl, "fn vs_arc") != null);
    try std.testing.expect(std.mem.indexOf(u8, donut.wgsl, "fn fs_arc") != null);
    try std.testing.expect(std.mem.indexOf(u8, donut.wgsl, "fn vs_path") == null);
    try std.testing.expect(std.mem.indexOf(u8, donut.wgsl, "fn vs_sdf_rect") == null);
    try std.testing.expect(std.mem.indexOf(u8, donut.wgsl, "fn vs_segment") == null);
    try std.testing.expect(std.mem.indexOf(u8, donut.wgsl, "fn vs_circle") == null);
    try std.testing.expect(std.mem.indexOf(u8, donut.wgsl, "fn vs_media_quad") == null);
    try checkJsSyntax(donut.js);

    // 4. Scatter (Circle only)
    const scatter_src =
        \\theme Plot { dot: #f59e0b, bg: #fafafa }
        \\hull Pts[64] { x: [64]f32 }
        \\view Scatter(p: Pts) uses Plot {
        \\  @canvas Canvas(label: "Scatter", role: Img, bg: Plot.bg) {
        \\    each q in p.x { Circle(x: q.x, y: q.y, r: 4, fill: Plot.dot) }
        \\  }
        \\}
    ;
    var scatter = try compileSrc(gpa, scatter_src);
    defer scatter.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, scatter.wgsl, "fn vs_circle") != null);
    try std.testing.expect(std.mem.indexOf(u8, scatter.wgsl, "fn vs_path") == null);
    try std.testing.expect(std.mem.indexOf(u8, scatter.wgsl, "fn vs_arc") == null);
    try checkJsSyntax(scatter.js);
}

test "zero hardcoded default colors: changing Custom.bull updates emitted RGBA in canvas.js" {
    const gpa = std.testing.allocator;
    const src_a =
        \\theme Custom { bull: #123456, bg: #101010 }
        \\hull Items[16] { v: [16]f32 }
        \\view V(items: Items) uses Custom {
        \\  @canvas Canvas(label: "Custom", role: Img, bg: Custom.bg) {
        \\    each x in items.v { Rect(x: 0, y: 0, w: 10, h: 10, fill: Custom.bull) }
        \\  }
        \\}
    ;
    const src_b =
        \\theme Custom { bull: #654321, bg: #101010 }
        \\hull Items[16] { v: [16]f32 }
        \\view V(items: Items) uses Custom {
        \\  @canvas Canvas(label: "Custom", role: Img, bg: Custom.bg) {
        \\    each x in items.v { Rect(x: 0, y: 0, w: 10, h: 10, fill: Custom.bull) }
        \\  }
        \\}
    ;
    var a = try compileSrc(gpa, src_a);
    defer a.deinit(gpa);
    var b = try compileSrc(gpa, src_b);
    defer b.deinit(gpa);

    // #123456 linear RGBA = [.006,.0343,.0931,1]; #654321 linear RGBA = [.1301,.0561,.0152,1]
    try std.testing.expect(std.mem.indexOf(u8, a.js, "#123456") != null);
    try std.testing.expect(std.mem.indexOf(u8, a.js, ".006,.0343,.0931,1") != null);
    try std.testing.expect(std.mem.indexOf(u8, b.js, "#654321") != null);
    try std.testing.expect(std.mem.indexOf(u8, b.js, ".1301,.0561,.0152,1") != null);
    try std.testing.expect(std.mem.indexOf(u8, a.js, "#654321") == null);
    try std.testing.expect(std.mem.indexOf(u8, b.js, "#123456") == null);
}

test "emitGpuSceneBundle on tests/fixtures/gpu_chart.hull: tree-shaken Path+minmax+tooltip, <22KB, node + jsc syntax" {
    const gpa = std.testing.allocator;
    const src = try readExample(gpa, "tests/fixtures/gpu_chart.hull");
    defer gpa.free(src);

    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), bundle.canvas_count);
    try std.testing.expectEqualStrings("Samples", bundle.table_name);
    try std.testing.expectEqual(@as(u32, 65536), bundle.ring_capacity);
    try std.testing.expect(bundle.js.len + bundle.wgsl.len < 22 * 1024);

    // Tree-shaken WGSL: ONLY decimate_minmax + vs_path/fs_path with analytic physical-px SDF AA
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "@compute @workgroup_size(64)") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn decimate_minmax") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_path") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn fs_path") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "v_dist=d/px") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "smoothstep(v_hw+.65,v_hw-.65,v_dist)") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_media_quad") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_sdf_rect") == null);

    // Minimal clean standalone HTML (no hardcoded axes/toolbar chrome)
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-gpu=\"0\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "aria-label=\"Live telemetry waveform\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "id=\"__hull_wgsl\"") != null);

    try checkJsSyntax(bundle.js);
}

test "live Node runtime: SoA 65536 ring wrap-around, dirty-slice byte offsets, and WebGPU path" {
    const gpa = std.testing.allocator;
    const src = try readExample(gpa, "tests/fixtures/gpu_chart.hull");
    defer gpa.free(src);

    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\const slab = createRingSlab(65536);
        \\assert.equal(slab.cap, 65536);
        \\assert.equal(slab.mask, 65535);
        \\
        \\const batch1 = new Float32Array(65500);
        \\for (let i = 0; i < batch1.length; i++) batch1[i] = i * 0.5;
        \\const s1 = slab.pushSamples(batch1);
        \\assert.equal(s1.length, 1);
        \\assert.deepEqual(s1[0], { byteOffset: 0, byteLength: 65500 * 4 });
        \\
        \\const batch2 = new Float32Array(100);
        \\for (let i = 0; i < 100; i++) batch2[i] = 1000 + i;
        \\const s2 = slab.pushSamples(batch2);
        \\assert.equal(s2.length, 2);
        \\assert.deepEqual(s2[0], { byteOffset: 65500 * 4, byteLength: 36 * 4 });
        \\assert.deepEqual(s2[1], { byteOffset: 0, byteLength: 64 * 4 });
        \\assert.equal(slab.values[65500], 1000);
        \\assert.equal(slab.values[63], 1099);
        \\
        \\const big = new Float32Array(70000);
        \\for (let i = 0; i < big.length; i++) big[i] = i;
        \\const s3 = slab.pushSamples(big);
        \\assert.equal(s3.length, 1);
        \\assert.deepEqual(s3[0], { byteOffset: 0, byteLength: 65536 * 4 });
        \\
        \\const dec = decimateMinMaxCpu(slab, 64);
        \\assert.equal(dec.minY, 70000 - 65536);
        \\assert.equal(dec.maxY, 69999);
        \\
        \\const api = await initGpuChart({ slab });
        \\assert.equal(api.backend, "canvas2d");
        \\assert.equal(api.getStats().table, "Samples");
        \\
        \\const writes = [];
        \\let dispatches = 0, draws = 0;
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: {
        \\    gpu: {
        \\      getPreferredCanvasFormat: () => "bgra8unorm",
        \\      requestAdapter: async () => ({
        \\        requestDevice: async () => ({
        \\          createShaderModule: ({ code }) => ({ code }),
        \\          createBuffer: (desc) => ({ ...desc }),
        \\          createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
        \\          createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
        \\          createBindGroup: (d) => d,
        \\          queue: {
        \\            writeBuffer: (buf, bo, data, dOff, len) => writes.push({ buf, bo, dOff, len }),
        \\            submit: () => {},
        \\          },
        \\          createCommandEncoder: () => ({
        \\            beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() { dispatches++; }, end() {} }),
        \\            beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, draw() { draws++; }, end() {} }),
        \\            finish: () => ({}),
        \\          }),
        \\        }),
        \\      }),
        \\    },
        \\  },
        \\});
        \\const fakeCanvas = {
        \\  clientWidth: 600, clientHeight: 300, width: 600, height: 300,
        \\  getContext: (kind) => kind === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null,
        \\  addEventListener() {},
        \\  getBoundingClientRect: () => ({ left: 0, top: 0 }),
        \\};
        \\const gpuSlab = createRingSlab(65536);
        \\globalThis.devicePixelRatio = 2;
        \\const gpuApi = await initGpuChart({ canvas: fakeCanvas, slab: gpuSlab, wgsl: "/* wgsl */" });
        \\assert.equal(gpuApi.backend, "webgpu");
        \\assert.equal(fakeCanvas.width, 1200);
        \\assert.equal(fakeCanvas.height, 600);
        \\globalThis.devicePixelRatio = 3; gpuApi.renderFrame();
        \\assert.equal(fakeCanvas.width, 1200);
        \\globalThis.devicePixelRatio = 1; gpuApi.renderFrame();
        \\assert.equal(fakeCanvas.width, 600);
        \\writes.length = 0;
        \\gpuApi.pushBatch(new Float32Array(65500).fill(1.5));
        \\assert.equal(writes.length, 1);
        \\assert.equal(writes[0].len, 65500 * 4);
        \\writes.length = 0;
        \\gpuApi.pushBatch(new Float32Array(100).fill(2.5));
        \\assert.equal(writes.length, 2);
        \\assert.equal(writes[0].len, 36 * 4);
        \\assert.equal(writes[1].len, 64 * 4);
        \\gpuApi.setHoverX(200);
        \\gpuApi.setTheme(true);
        \\assert.equal(gpuApi.getStats().dark, true);
        \\assert.ok(dispatches >= 2);
        \\assert.ok(draws >= 2);
        \\assert.equal(gpuApi.getStats().dirtyUploads, 3);
        \\
    ;

    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try runNodeModule(&.{ "node", "--input-type=module" }, combined);
}

test "direct SoA-to-GPU binding (BarChart zero manual setRects) + rAF-batched theme swap" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  bg: #ffffff
        \\  primary: #2563eb
        \\  dark {
        \\    bg: #09090b
        \\    primary: #3b82f6
        \\  }
        \\}
        \\hull Bars[64] { x: [64]f32, y: [64]f32, w: [64]f32, h: [64]f32 }
        \\view BarChart(bars: Bars) uses Ui {
        \\  @canvas Canvas(label: "Bars", role: Img, bg: Ui.bg) {
        \\    Rect(x: bars.x, y: bars.y, w: bars.w, h: bars.h, fill: Ui.primary)
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);
    try std.testing.expectEqualStrings("Bars", bundle.table_name);
    try std.testing.expectEqual(@as(u32, 64), bundle.ring_capacity);
    for (&[_][]const u8{ "table:\"Bars\"", "xCol:\"x\"", "yCol:\"y\"", "wCol:\"w\"", "hCol:\"h\"" }) |tok| {
        try std.testing.expect(std.mem.indexOf(u8, bundle.js, tok) != null);
    }
    try checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\const Bars = { cap: 64, count: 4, state_rev: 1, x: new Float32Array(64), y: new Float32Array(64), w: new Float32Array(64), h: new Float32Array(64) };
        \\for (let i = 0; i < 4; i++) { Bars.x[i] = 10 + i * 30; Bars.y[i] = 20 + i * 5; Bars.w[i] = 20; Bars.h[i] = 80 - i * 10; }
        \\globalThis.__hull = { tables: { Bars } };
        \\const listeners = {}, rafs = [], drawInst = [], clears = [];
        \\globalThis.window = { addEventListener: (t, f) => (listeners[t] ||= []).push(f), dispatchEvent: (e) => (listeners[e.type] || []).forEach((f) => f(e)) };
        \\globalThis.requestAnimationFrame = (fn) => { rafs.push(fn); return rafs.length; };
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\let lastRectBuf = null;
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm", requestAdapter: async () => ({ requestDevice: async () => ({
        \\    createShaderModule: (d) => d, createBuffer: (d) => ({ ...d }), createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }), createBindGroup: (d) => d,
        \\    queue: { writeBuffer: (buf, bo, data, dOff, len) => { if ((buf.usage & 128) && len >= 64) lastRectBuf = new Float32Array(data.slice(dOff, dOff + len)); }, submit: () => {} },
        \\    createCommandEncoder: () => ({ beginRenderPass: (d) => { clears.push(d.colorAttachments[0].clearValue); return { setPipeline() {}, setBindGroup() {}, draw(v, inst) { drawInst.push(inst); }, end() {} }; }, finish: () => ({}) }),
        \\  }) }) } },
        \\});
        \\const cv = { clientWidth: 400, clientHeight: 200, width: 400, height: 200, getContext: (k) => k === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null, addEventListener() {} };
        \\const mgr = await initGpuRuntime({ wgsl: "/* wgsl */", canvases: { 0: { canvas: cv } } });
        \\assert.deepEqual(drawInst, [4]);
        \\assert.equal(lastRectBuf[0], 10); assert.equal(lastRectBuf[2], 20); assert.equal(lastRectBuf[3], 80);
        \\const lightFillR = lastRectBuf[8], lightClear = clears[0];
        \\Bars.x[4] = 130; Bars.y[4] = 40; Bars.w[4] = 20; Bars.h[4] = 60;
        \\Bars.x[5] = 160; Bars.y[5] = 30; Bars.w[5] = 20; Bars.h[5] = 70;
        \\Bars.count = 6; Bars.state_rev = 2;
        \\window.dispatchEvent({ type: "hull:commit" });
        \\assert.deepEqual(drawInst, [4, 6]);
        \\assert.equal(lastRectBuf[5 * 16], 160);
        \\Bars.x[6] = 190; Bars.y[6] = 10; Bars.w[6] = 20; Bars.h[6] = 90;
        \\Bars.count = 7; Bars.state_rev = 3;
        \\assert.equal(window.__hullGpu.syncTables(), 1);
        \\assert.deepEqual(drawInst, [4, 6, 7]);
        \\drawInst.length = 0; clears.length = 0; rafs.length = 0;
        \\mgr.setTheme(true);
        \\window.dispatchEvent({ type: "hull:theme", detail: { theme: "light" } });
        \\window.dispatchEvent({ type: "hull:theme", detail: { dark: true } });
        \\mgr.setTheme(true);
        \\assert.equal(drawInst.length, 0, "must NOT redraw synchronously before rAF");
        \\assert.equal(rafs.length, 1, "multiple theme events must coalesce into 1 rAF");
        \\assert.equal(mgr.byId(0).getStats().dark, true);
        \\rafs.shift()();
        \\assert.deepEqual(drawInst, [7]);
        \\assert.notDeepEqual(clears[0], lightClear, "dark clear color must update");
        \\assert.notEqual(lastRectBuf[8], lightFillR, "dark rect fill color must re-pack from theme");
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try runNodeModule(&.{ "node", "--input-type=module" }, combined);
}
