//! Comprehensive tests for composable `@canvas` `ShaderPass`, `Camera2D` uniforms,
//! zero-copy SoA `@storage` buffer bindings, mixed `ShaderPass + Path + Circle` canvases,
//! graceful WebGL2/Canvas2D fallback, and strict tree-shaking.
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

test "pure ShaderPass + Camera2D + 2 SoA storage buffers (Entities[256], Trails[4096, ring])" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Sea {
        \\  bg: #0c1929
        \\  primary: #38bdf8
        \\  accent: #34d399
        \\  border: #1e3a5f
        \\  dark { bg: #060d17, primary: #0ea5e9, accent: #10b981, border: #0f2942 }
        \\}
        \\hull Entities[256] { x: [256]f32, y: [256]f32, heading: [256]f32 }
        \\hull Trails[4096, ring] { pts: [4096]f32 }
        \\view Arena(entities: Entities, trails: Trails) uses Sea {
        \\  @canvas Canvas(label: "Procedural Arena", role: Img, width: 960px, height: 600px, bg: Sea.bg) {
        \\    ShaderPass(
        \\      mode: "procedural",
        \\      camera: Camera2D,
        \\      source: entities,
        \\      trail: trails,
        \\      wgsl: "let e0 = source[0u]; let t0 = trail[0u]; return vec4<f32>(fract(e0 + cam.cam_x), fract(t0 + cam.cam_zoom), cam.theme_dark, 1.0);"
        \\    )
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), bundle.canvas_count);
    try std.testing.expectEqual(@as(usize, 1), bundle.shader_pass_count);
    try std.testing.expectEqualStrings("Entities", bundle.table_name);
    try std.testing.expectEqual(@as(u32, 256), bundle.ring_capacity);

    // WGSL contract: Camera2D uniform at @binding(0) + 2 read-only storage buffers + entry points
    for (&[_][]const u8{
        "struct Camera2D{cam_x:f32,cam_y:f32,cam_zoom:f32,cam_rot:f32,time_s:f32,viewport_w:f32,viewport_h:f32,theme_dark:f32};",
        "@group(0) @binding(0) var<uniform> cam: Camera2D;",
        "@group(0) @binding(1) var<storage,read> source: array<f32>;",
        "@group(0) @binding(2) var<storage,read> trail: array<f32>;",
        "@vertex fn vs_sp_0(",
        "@fragment fn fs_sp_0(in:SpOut)->@location(0) vec4<f32>",
        "let e0 = source[0u]; let t0 = trail[0u];",
    }) |tok| {
        try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, tok) != null);
    }
    // Unused built-in marks tree-shaken out
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_path") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_sdf_rect") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_media_quad") == null);

    // JS syntax check (Node + JSC)
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\const Entities = { cap: 256, count: 12, state_rev: 1, x: new Float32Array(256), y: new Float32Array(256), heading: new Float32Array(256) };
        \\Entities.x[0] = 42.5; Entities.y[0] = -18.25; Entities.heading[0] = 1.5;
        \\const Trails = { cap: 4096, policy: 1, count: 64, head: 64, state_rev: 1, pts: new Float32Array(4096) };
        \\Trails.pts[0] = 99.0;
        \\globalThis.__hull = { tables: { Entities, Trails } };
        \\const listeners = {}, rafs = [], draws = [], bindGroups = [];
        \\let deviceCalls = 0, lastCam = null, trailDirectWrites = 0, entityWrites = 0;
        \\globalThis.window = { addEventListener: (t, f) => (listeners[t] ||= []).push(f), dispatchEvent: (e) => (listeners[e.type] || []).forEach((f) => f(e)) };
        \\globalThis.requestAnimationFrame = (fn) => { rafs.push(fn); return rafs.length; };
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2 };
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm", requestAdapter: async () => ({ requestDevice: async () => {
        \\    deviceCalls++;
        \\    return {
        \\      createShaderModule: (d) => d,
        \\      createBindGroupLayout: (d) => d,
        \\      createPipelineLayout: (d) => d,
        \\      createBuffer: (d) => ({ ...d }),
        \\      createRenderPipeline: (d) => ({ vs: d.vertex.entryPoint, fs: d.fragment.entryPoint, getBindGroupLayout: () => ({}) }),
        \\      createBindGroup: (d) => { bindGroups.push(d); return d; },
        \\      queue: {
        \\        writeBuffer: (buf, bo, data, dOff, len) => {
        \\          if ((buf.usage & 64) && len === 32) lastCam = Array.from(new Float32Array(data.slice(dOff, dOff + 32)));
        \\          if (data === Trails.pts.buffer && len === 4096 * 4) trailDirectWrites++;
        \\          if ((buf.usage & 128) && len === 256 * 3 * 4) entityWrites++;
        \\        },
        \\        submit: () => {},
        \\      },
        \\      createCommandEncoder: () => {
        \\        let cur = "";
        \\        return {
        \\          beginRenderPass: () => ({ setPipeline(p) { cur = p.vs; }, setBindGroup() {}, draw(v, i) { draws.push([cur, v, i]); }, end() {} }),
        \\          finish: () => ({}),
        \\        };
        \\      },
        \\    };
        \\  } }) } },
        \\});
        \\const cv = { clientWidth: 960, clientHeight: 600, width: 960, height: 600, getContext: (k) => k === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null, addEventListener() {} };
        \\const mgr = await initGpuRuntime({ wgsl: "/* wgsl */", watchTables: true, canvases: { 0: { canvas: cv } } });
        \\assert.equal(deviceCalls, 1, "shared GPUDevice");
        \\assert.equal(mgr.byId(0).backend, "webgpu");
        \\assert.ok(draws.some(([ep, v, i]) => ep === "vs_sp_0" && v === 4 && i === 1));
        \\const lastBg = bindGroups[bindGroups.length - 1];
        \\assert.deepEqual(lastBg.entries.map(e => e.binding), [0, 1, 2], "Camera2D@0 + Entities@1 + Trails@2");
        \\assert.equal(trailDirectWrites, 1, "Trails single-column zero-copy writeBuffer");
        \\assert.equal(entityWrites, 1, "Entities SoA storage buffer writeBuffer");
        \\// Camera2D runtime API on window.__hullGpu
        \\window.__hullGpu.setCamera(120, -45, 2.5, 0.75);
        \\assert.deepEqual(mgr.byId(0).getCamera(), { x: 120, y: -45, zoom: 2.5, rot: 0.75 });
        \\assert.equal(lastCam[0], 120);
        \\assert.equal(lastCam[1], -45);
        \\assert.equal(lastCam[2], 2.5);
        \\assert.equal(lastCam[3], 0.75);
        \\assert.equal(lastCam[5], 960);
        \\assert.equal(lastCam[6], 600);
        \\// Mutate SoA tables and fire hull:commit
        \\Entities.x[0] = 88.0; Entities.state_rev = 2;
        \\Trails.pts[64] = 123.0; Trails.head = 65; Trails.count = 65; Trails.state_rev = 2;
        \\window.dispatchEvent({ type: "hull:commit" });
        \\assert.equal(trailDirectWrites, 2, "hull:commit syncs Trails storage buffer");
        \\assert.equal(entityWrites, 2, "hull:commit syncs Entities storage buffer");
        \\// rAF polling catches state_rev change without hull:commit
        \\Trails.state_rev = 3;
        \\rafs.shift()();
        \\assert.equal(trailDirectWrites, 3, "rAF poll syncs Trails storage buffer");
        \\// Graceful Canvas2D fallback when WebGPU/WebGL2 unavailable
        \\resetGpuDevice();
        \\Object.defineProperty(globalThis, "navigator", { configurable: true, value: {} });
        \\let c2Ops = 0;
        \\const c2Cv = { clientWidth: 400, clientHeight: 200, width: 400, height: 200, addEventListener() {}, getContext: (k) => k === "2d" ? {
        \\  setTransform() {}, clearRect() {}, fillRect() {}, save() {}, restore() {}, translate() {}, rotate() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() { c2Ops++; },
        \\} : null };
        \\const fbApi = await initGpuCanvas(SCENES[0], { canvas: c2Cv });
        \\assert.equal(fbApi.backend, "canvas2d");
        \\assert.ok(c2Ops >= 1, "Canvas2D fallback renders Camera2D grid");
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}

test "mixed canvas: ShaderPass + built-in Path + Circle marks in ONE unified GPUDevice" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Nav {
        \\  bg: #0b1220
        \\  primary: #38bdf8
        \\  accent: #fbbf24
        \\  border: #1e293b
        \\  dark { bg: #04070d, primary: #0284c7, accent: #f59e0b, border: #0f172a }
        \\}
        \\hull Field[128] { v: [128]f32 }
        \\hull Telemetry[64, ring] { values: [64]f32 }
        \\hull Markers[32] { x: [32]f32, y: [32]f32, r: [32]f32 }
        \\view Tactical(field: Field, tel: Telemetry, markers: Markers) uses Nav {
        \\  @canvas Canvas(label: "Tactical", role: Img, width: 800px, height: 480px, bg: Nav.bg) {
        \\    ShaderPass(mode: "procedural", camera: Camera2D, field: field)
        \\    Path(data: tel.values, reduce: minmax(32), stroke: Nav.primary)
        \\    Circle(x: markers.x, y: markers.y, r: markers.r, fill: Nav.accent)
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), bundle.canvas_count);
    try std.testing.expectEqual(@as(usize, 1), bundle.shader_pass_count);
    for (&[_][]const u8{
        "struct Camera2D",
        "@group(0) @binding(1) var<storage,read> field: array<f32>;",
        "fn vs_sp_0",
        "fn decimate_minmax",
        "fn vs_path",
        "fn vs_circle",
    }) |tok| {
        try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, tok) != null);
    }
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_sdf_rect") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, "fn vs_arc") == null);
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\const Field = { cap: 128, count: 128, state_rev: 1, v: new Float32Array(128).fill(0.5) };
        \\const Telemetry = { cap: 64, policy: 1, count: 40, head: 40, state_rev: 1, meta: new Uint32Array([40, 1, 0, 0, 40, 63, 0, 0]), values: new Float32Array(64) };
        \\for (let i = 0; i < 40; i++) Telemetry.values[i] = Math.sin(i * 0.2);
        \\const Markers = { cap: 32, count: 4, state_rev: 1, x: new Float32Array([10, 20, 30, 40]), y: new Float32Array([15, 25, 35, 45]), r: new Float32Array([5, 6, 7, 8]) };
        \\globalThis.__hull = { tables: { Field, Telemetry, Markers } };
        \\globalThis.window = { addEventListener() {} };
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2 };
        \\let deviceCalls = 0, shaderModules = 0;
        \\const passOrder = [];
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm", requestAdapter: async () => ({ requestDevice: async () => {
        \\    deviceCalls++;
        \\    return {
        \\      createShaderModule: (d) => { shaderModules++; return d; },
        \\      createBindGroupLayout: (d) => d,
        \\      createPipelineLayout: (d) => d,
        \\      createBuffer: (d) => ({ ...d }),
        \\      createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
        \\      createRenderPipeline: (d) => ({ ep: d.vertex.entryPoint, getBindGroupLayout: () => ({}) }),
        \\      createBindGroup: (d) => d,
        \\      queue: { writeBuffer() {}, submit() {} },
        \\      createCommandEncoder: () => {
        \\        let cur = "";
        \\        return {
        \\          beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
        \\          beginRenderPass: () => ({ setPipeline(p) { cur = p.ep; }, setBindGroup() {}, draw(v, i) { passOrder.push([cur, i]); }, end() {} }),
        \\          finish: () => ({}),
        \\        };
        \\      },
        \\    };
        \\  } }) } },
        \\});
        \\const cv = { clientWidth: 800, clientHeight: 480, width: 800, height: 480, getContext: (k) => k === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null, addEventListener() {}, getBoundingClientRect: () => ({ left: 0, top: 0 }) };
        \\const mgr = await initGpuRuntime({ wgsl: "/* wgsl */", canvases: { 0: { canvas: cv } } });
        \\assert.equal(deviceCalls, 1, "1 unified GPUDevice");
        \\assert.equal(shaderModules, 1, "1 unified GPUShaderModule");
        \\assert.deepEqual(passOrder, [["vs_sp_0", 1], ["vs_path", 31], ["vs_circle", 4]], "ShaderPass -> Path -> Circle in 1 pass");
        \\window.__hullGpu.setCamera(50, 25, 1.5, 0.2);
        \\assert.deepEqual(mgr.byId(0).getCamera(), { x: 50, y: 25, zoom: 1.5, rot: Math.fround(0.2) });
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}

test "tree-shaking proof: standard chart without ShaderPass emits ZERO Camera2D / setCamera bytes" {
    const gpa = std.testing.allocator;
    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/gpu_chart.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(src);

    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 0), bundle.shader_pass_count);
    try std.testing.expect(bundle.js.len + bundle.wgsl.len < 22 * 1024);
    for (&[_][]const u8{ "Camera2D", "setCamera", "worldToClip", "vs_sp_", "fs_sp_", "gSP", "camU" }) |tok| {
        try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, tok) == null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.js, tok) == null);
    }
}
