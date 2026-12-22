//! Multi-canvas shared-device, MediaQuad, live theme swap & cross-browser hardening tests.
//! Pure Layer 1 test suite using `std.testing.allocator` (zero memory leaks).

const std = @import("std");
const syntax = @import("hull_syntax");
const gpu = @import("root.zig");
const tutil = @import("tests.zig");

fn readExample(gpa: std.mem.Allocator, rel_path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, rel_path, gpa, .limited(1024 * 1024));
}

fn compileSrc(gpa: std.mem.Allocator, src: []const u8) !gpu.GpuBundle {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    return gpu.emitGpuSceneBundle(gpa, src, &unit);
}

test "emitGpuSceneBundle on tests/fixtures/gpu_media_wall.hull: MediaQuad-only WGSL, <16KB, node + jsc" {
    const gpa = std.testing.allocator;
    const src = try readExample(gpa, "tests/fixtures/gpu_media_wall.hull");
    defer gpa.free(src);

    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), bundle.canvas_count);
    try std.testing.expectEqualStrings("Streams", bundle.table_name);
    try std.testing.expectEqual(@as(u32, 25), bundle.ring_capacity);
    try std.testing.expect(bundle.js.len + bundle.wgsl.len < 16 * 1024);

    // Tree-shaken WGSL: MediaQuad ONLY, zero chart marks, zero hardcoded RGB
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "@group(0) @binding(1) var mediaTex: texture_external;") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "textureSampleBaseClampToEdge(mediaTex,mediaSamp") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_media_quad") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn fs_media_quad") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "border_color:vec4f") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "glow_color:vec4f") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn sdRoundedBox") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_path") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_sdf_rect") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn decimate_minmax") == null);

    // WebGL2 GLSL ES 3.00 SDF fallback with uniform theme colors (zero hardcoded emerald)
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "#version 300 es") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "dv.lost") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "uGc.rgb") != null);

    // Clean standalone HTML shell
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-gpu=\"0\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "role=\"region\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "aria-label=\"Live media wall\"") != null);

    try tutil.checkJsSyntax(bundle.js);
}

test "multi-canvas dashboard: 3 canvases (Path + Rect/Segment + MediaQuad) share 1 GPUDevice, live theme swap, 1:1 VideoFrame.close()" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Dash {
        \\  bg: #f8fafc
        \\  border: #cbd5e1
        \\  primary: #0ea5e9
        \\  accent: #10b981
        \\  bull: #16a34a
        \\  surface: #ffffff
        \\  radius_md: 8px
        \\  dark {
        \\    bg: #0f172a
        \\    border: #334155
        \\    primary: #38bdf8
        \\    accent: #34d399
        \\    bull: #22c55e
        \\    surface: #1e293b
        \\  }
        \\}
        \\hull Samples[256, ring] { values: [256]f32 }
        \\hull Candles[64] { close: [64]f32 }
        \\hull Streams[9, reject] { fps: [9]u16 }
        \\view OpsDash(samples: Samples, candles: Candles, streams: Streams) uses Dash {
        \\  @dom Stack(dir: Col, label: "Ops") {
        \\    @canvas Canvas(label: "Latency", role: Img, bg: Dash.surface, radius: Dash.radius_md) {
        \\      Path(data: samples.values, reduce: minmax(64), stroke: Dash.primary, fill_from: Dash.primary, fill_to: Dash.surface, hover: Dash.accent)
        \\    }
        \\    @canvas Canvas(label: "Candles", role: Img, bg: Dash.surface) {
        \\      each c in candles.close {
        \\        Segment(x0: c.x, y0: c.low, x1: c.x, y1: c.high, stroke: Dash.border, width: 1)
        \\        Rect(x: c.x, y: c.open, w: 6, h: c.body, fill: Dash.bull, hover_fill: Dash.accent)
        \\      }
        \\    }
        \\    @canvas Canvas(label: "Streams", role: Region, bg: Dash.bg, radius: Dash.radius_md) {
        \\      MediaQuad(table: Streams, radius: Dash.radius_md, border: Dash.border, glow_color: Dash.accent, fit: cover)
        \\    }
        \\  }
        \\}
    ;

    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 3), bundle.canvas_count);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn decimate_minmax") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_path") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_sdf_rect") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_segment") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_media_quad") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_circle") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_arc") == null);
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\let deviceCalls = 0, shaderModules = 0, extImports = 0, closedFrames = 0, clearColors = [];
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2 };
        \\globalThis.OffscreenCanvas = class { constructor(w, h) { this.width = w; this.height = h; } getContext() { return null; } };
        \\globalThis.VideoFrame = class {
        \\  constructor(src, opts) { this.src = src; this.timestamp = opts.timestamp; this.isClosed = false; }
        \\  close() { if (this.isClosed) throw new Error("double close"); this.isClosed = true; closedFrames++; }
        \\};
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: {
        \\    gpu: {
        \\      getPreferredCanvasFormat: () => "bgra8unorm",
        \\      requestAdapter: async () => ({
        \\        requestDevice: async () => {
        \\          deviceCalls++;
        \\          return {
        \\            limits: { minUniformBufferOffsetAlignment: 256 },
        \\            createShaderModule: ({ code }) => { shaderModules++; return { code }; },
        \\            createBindGroupLayout: (d) => d,
        \\            createPipelineLayout: (d) => d,
        \\            createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
        \\            createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
        \\            createSampler: (d) => d,
        \\            createBuffer: (d) => ({ ...d }),
        \\            createBindGroup: (d) => d,
        \\            importExternalTexture: ({ source }) => {
        \\              assert.equal(source.isClosed, false);
        \\              extImports++;
        \\              return { source };
        \\            },
        \\            queue: { writeBuffer() {}, submit() {} },
        \\            createCommandEncoder: () => ({
        \\              beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
        \\              beginRenderPass: (desc) => {
        \\                clearColors.push(desc.colorAttachments[0].clearValue);
        \\                return { setPipeline() {}, setBindGroup() {}, draw() {}, end() {} };
        \\              },
        \\              finish: () => ({}),
        \\            }),
        \\          };
        \\        },
        \\      }),
        \\    },
        \\  },
        \\});
        \\const mkCv = (w, h) => ({
        \\  clientWidth: w, clientHeight: h, width: w, height: h,
        \\  getContext: (k) => k === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null,
        \\  addEventListener() {},
        \\  getBoundingClientRect: () => ({ left: 0, top: 0 }),
        \\});
        \\globalThis.window = { addEventListener() {} };
        \\const mgr = await initGpuRuntime({
        \\  wgsl: "/* combined */",
        \\  autoPlay: false,
        \\  canvases: {
        \\    0: { canvas: mkCv(600, 240) },
        \\    1: { canvas: mkCv(600, 240) },
        \\    2: { canvas: mkCv(800, 450), tileCount: 9 },
        \\  },
        \\});
        \\assert.equal(mgr.canvases.length, 3);
        \\assert.equal(deviceCalls, 1, "all 3 canvases MUST share ONE GPUDevice");
        \\assert.equal(shaderModules, 1, "all 3 canvases MUST share ONE shader module");
        \\assert.equal(mgr.byId(0).backend, "webgpu");
        \\assert.equal(mgr.byId(1).backend, "webgpu");
        \\assert.equal(mgr.byId(2).backend, "webgpu");
        \\assert.equal(globalThis.window.__hullGpu, mgr);
        \\assert.equal(globalThis.window.__hullChart, mgr.byId(0));
        \\assert.equal(globalThis.window.__hullMedia, mgr.byId(2));
        \\
        \\// Feed data into all 3 canvases
        \\mgr.byId(0).pushBatch(new Float32Array([10, 20, 15, 30, 25]));
        \\mgr.byId(0).renderFrame();
        \\mgr.byId(1).setSegments([{ x0: 20, y0: 10, x1: 20, y1: 120 }]);
        \\mgr.byId(1).setRects([{ x: 16, y: 40, w: 8, h: 50 }]);
        \\mgr.byId(2).stepFrame(1);
        \\
        \\const lightClear = clearColors[0];
        \\clearColors.length = 0;
        \\mgr.setTheme(true);
        \\assert.equal(shaderModules, 1, "live theme swap must NOT recompile shaders");
        \\assert.equal(mgr.byId(0).getStats().dark, true);
        \\assert.equal(mgr.byId(1).getStats().dark, true);
        \\assert.equal(mgr.byId(2).getStats().dark, true);
        \\assert.notDeepEqual(clearColors[0], lightClear, "dark theme must update GPU clear color");
        \\
        \\// Verify 1:1 VideoFrame.close() & zero GPU errors across all 3 canvases
        \\const mStats = mgr.byId(2).getStats();
        \\assert.ok(extImports >= 27);
        \\assert.equal(closedFrames, extImports);
        \\assert.equal(mStats.closedFrames, mStats.extTexImports);
        \\for (const st of mgr.getStats()) assert.equal(st.gpuErrors, 0);
        \\
    ;

    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}

test "cross-browser hardening: WebGPU-without-VideoFrame guard, WebGL2 SDF fallback, HTMLVideoElement ingest, device.lost recovery" {
    const gpa = std.testing.allocator;
    const src = try readExample(gpa, "tests/fixtures/gpu_media_wall.hull");
    defer gpa.free(src);

    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\// 1. WebGPU present WITHOUT VideoFrame -> must NOT import OffscreenCanvas, degrades to WebGL2 SDF!
        \\let badImport = 0, glTexUploads = 0, glDraws = 0, glUniforms = 0;
        \\delete globalThis.VideoFrame;
        \\globalThis.OffscreenCanvas = class { constructor(w, h) { this.width = w; this.height = h; } getContext() { return null; } };
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm", requestAdapter: async () => ({ requestDevice: async () => ({ importExternalTexture() { badImport++; throw new TypeError("OffscreenCanvas forbidden"); } }) }) } },
        \\});
        \\const makeGl = () => ({
        \\  VERTEX_SHADER: 1, FRAGMENT_SHADER: 2, COMPILE_STATUS: 3, LINK_STATUS: 4, TEXTURE_2D: 5,
        \\  TEXTURE_MIN_FILTER: 6, TEXTURE_MAG_FILTER: 7, TEXTURE_WRAP_S: 8, TEXTURE_WRAP_T: 9,
        \\  LINEAR: 10, CLAMP_TO_EDGE: 11, BLEND: 12, ONE: 13, ONE_MINUS_SRC_ALPHA: 14,
        \\  COLOR_BUFFER_BIT: 15, RGBA: 16, UNSIGNED_BYTE: 17, TRIANGLE_STRIP: 18,
        \\  createShader: () => ({}), shaderSource() {}, compileShader() {}, getShaderParameter: () => true,
        \\  createProgram: () => ({}), attachShader() {}, linkProgram() {}, getProgramParameter: () => true,
        \\  createTexture: () => ({}), bindTexture() {}, texParameteri() {}, enable() {}, blendFunc() {},
        \\  getUniformLocation: (p, n) => ({ n }), viewport() {}, clearColor() {}, clear() {}, useProgram() {},
        \\  texImage2D: () => { glTexUploads++; }, uniform4f: () => { glUniforms++; }, drawArrays: () => { glDraws++; },
        \\});
        \\const glCanvas = {
        \\  clientWidth: 800, clientHeight: 450, width: 800, height: 450,
        \\  getContext: (k) => k === "webgl2" ? makeGl() : null,
        \\  addEventListener() {},
        \\};
        \\const glApi = await initGpuMedia({ canvas: glCanvas, wgsl: "/* wgsl */", tileCount: 9, autoPlay: false });
        \\assert.equal(glApi.backend, "webgl2");
        \\assert.equal(badImport, 0);
        \\assert.equal(glTexUploads, 9);
        \\assert.equal(glDraws, 9);
        \\assert.ok(glUniforms >= 30);
        \\
        \\// 2. HTMLVideoElement source + device.lost auto-recovery to WebGL2 when adapter becomes unavailable
        \\let triggerLost = null, extImports = 0, allowAdapter = true;
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, COPY_DST: 8 };
        \\globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2 };
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: {
        \\    gpu: {
        \\      getPreferredCanvasFormat: () => "bgra8unorm",
        \\      requestAdapter: async () => allowAdapter ? ({
        \\        requestDevice: async () => ({
        \\          limits: { minUniformBufferOffsetAlignment: 256 },
        \\          lost: new Promise((res) => { triggerLost = res; }),
        \\          createShaderModule: (d) => d, createBindGroupLayout: (d) => d, createPipelineLayout: (d) => d,
        \\          createRenderPipeline: (d) => d, createSampler: (d) => d, createBuffer: (d) => d, createBindGroup: (d) => d,
        \\          importExternalTexture: ({ source }) => { assert.equal(source.videoWidth, 1280); extImports++; return {}; },
        \\          queue: { writeBuffer() {}, submit() {} },
        \\          createCommandEncoder: () => ({ beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, draw() {}, end() {} }), finish: () => ({}) }),
        \\        }),
        \\      }) : null,
        \\    },
        \\  },
        \\});
        \\const dualCanvas = {
        \\  clientWidth: 800, clientHeight: 450, width: 800, height: 450,
        \\  getContext: (k) => k === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : k === "webgl2" ? makeGl() : null,
        \\  addEventListener() {},
        \\};
        \\const vidApi = await initGpuMedia({ canvas: dualCanvas, wgsl: "/* wgsl */", tileCount: 4, external: true, autoPlay: false });
        \\assert.equal(vidApi.backend, "webgpu");
        \\const fakeVideos = Array.from({ length: 4 }, () => ({ videoWidth: 1280, videoHeight: 720 }));
        \\vidApi.renderExternalFrames(fakeVideos, 0);
        \\assert.equal(extImports, 4);
        \\assert.equal(vidApi.getStats().closedFrames, 0);
        \\assert.equal(vidApi.getStats().procCanvases, 0);
        \\allowAdapter = false;
        \\triggerLost({ reason: "unknown", message: "tdr" });
        \\await new Promise((r) => setTimeout(r, 15));
        \\assert.equal(vidApi.backend, "webgl2");
        \\assert.equal(vidApi.getStats().recoveries, 1);
        \\
    ;

    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}
