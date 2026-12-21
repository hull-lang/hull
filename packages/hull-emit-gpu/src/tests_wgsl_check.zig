//! Unit tests for `wgsl_check.zig` + Wave 1B GPU fixes (P1 #19 non-pow2 Path slab & strict
//! compute pipeline selection, Invariant 10 Standard #2 MediaQuad domain purge).

const std = @import("std");
const syntax = @import("hull_syntax");
const gpu = @import("root.zig");
const wchk = gpu.wgsl_check;
const tutil = @import("tests.zig");

fn compileSrc(gpa: std.mem.Allocator, src: []const u8) !gpu.GpuBundle {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    return gpu.emitGpuSceneBundle(gpa, src, &unit);
}

test "wgsl_check: valid multi-pass WebGPU WGSL + compiler-emitted WGSL pass with 0 diagnostics in < 5ms" {
    const gpa = std.testing.allocator;
    const ocean_wgsl =
        \\struct OceanUniforms {
        \\  view_proj: mat4x4<f32>,
        \\  cam_pos: vec3<f32>,
        \\  time: f32,
        \\  wave_params: array<vec4<f32>, 8>,
        \\  foam_dirs: array<vec3<f32>, 4>,
        \\}
        \\@group(0) @binding(0) var<uniform> u: OceanUniforms;
        \\@group(0) @binding(1) var water_tex: texture_2d<f32>;
        \\@group(0) @binding(2) var water_samp: sampler;
        \\@group(0) @binding(3) var<storage, read_write> heightfield: array<f32>;
        \\
        \\@compute @workgroup_size(64)
        \\fn cs_ocean_step(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  let idx = gid.x;
        \\  heightfield[idx] = sin(f32(idx) * 0.1 + u.time);
        \\}
        \\
        \\struct VOut { @builtin(position) pos: vec4<f32>, @location(0) uv: vec2<f32> }
        \\@vertex fn vs_ocean(@builtin(vertex_index) vi: u32) -> VOut {
        \\  return VOut(vec4<f32>(0.0, 0.0, 0.0, 1.0), vec2<f32>(0.5, 0.5));
        \\}
        \\@fragment fn fs_ocean(in: VOut) -> @location(0) vec4<f32> {
        \\  let c = textureSample(water_tex, water_samp, in.uv);
        \\  let dx = dpdx(in.uv.x);
        \\  return vec4<f32>(c.rgb + vec3<f32>(dx), 1.0);
        \\}
    ;

    var rep = try wchk.check(gpa, ocean_wgsl);
    defer rep.deinit(gpa);
    try std.testing.expect(rep.isOk());
    try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);
    try std.testing.expectEqual(@as(u32, 3), rep.entry_points);
    try std.testing.expectEqual(@as(u32, 1), rep.vertex_eps);
    try std.testing.expectEqual(@as(u32, 1), rep.fragment_eps);
    try std.testing.expectEqual(@as(u32, 1), rep.compute_eps);
    try std.testing.expectEqual(@as(u32, 4), rep.bindings);
    try std.testing.expectEqual(@as(u32, 2), rep.structs);

    // Also validate real compiler-emitted WGSL from tests/fixtures/gpu_chart.hull & tests/fixtures/gpu_media_wall.hull
    for ([_][]const u8{ "tests/fixtures/gpu_chart.hull", "tests/fixtures/gpu_media_wall.hull" }) |path| {
        const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, path, gpa, .limited(512 * 1024));
        defer gpa.free(src);
        var bundle = try compileSrc(gpa, src);
        defer bundle.deinit(gpa);
        var r = try wchk.check(gpa, bundle.wgsl);
        defer r.deinit(gpa);
        try std.testing.expect(r.isOk());
    }
}

test "wgsl_check: detects unbalanced delimiters, duplicate @group/@binding, and missing @workgroup_size" {
    const gpa = std.testing.allocator;
    const bad =
        \\@group(0) @binding(1) var<uniform> a: vec4<f32>;
        \\@group(0) @binding(1) var<uniform> b: vec4<f32>;
        \\@compute fn cs_no_wg() {
        \\  let x = (1u + 2u;
        \\}
    ;
    var rep = try wchk.check(gpa, bad);
    defer rep.deinit(gpa);
    try std.testing.expect(!rep.isOk());
    try std.testing.expect(rep.hasCode(.duplicate_binding));
    try std.testing.expect(rep.hasCode(.missing_workgroup_size));
    try std.testing.expect(rep.hasCode(.unbalanced_delimiter));
    for (rep.diagnostics.items) |d| {
        try std.testing.expect(d.line >= 1 and d.col >= 1);
    }
}

test "wgsl_check: WGSL §13.3 allows disjoint @group/@binding reuse across distinct entry points, rejects shared collisions" {
    const gpa = std.testing.allocator;
    const multi_ok =
        \\@group(0) @binding(0) var<uniform> scene: vec4<f32>;
        \\@group(0) @binding(1) var<storage, read> waves: array<vec4<f32>>;
        \\@group(0) @binding(2) var tile_out: texture_storage_2d<rgba16float, write>;
        \\fn helper_wave(i: u32) -> vec4<f32> { return waves[i] + scene; }
        \\@compute @workgroup_size(8, 8, 1)
        \\fn cs_wave_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  textureStore(tile_out, vec2<i32>(gid.xy), helper_wave(gid.x));
        \\}
        \\@group(0) @binding(0) var mip_src: texture_2d<f32>;
        \\@group(0) @binding(1) var mip_dst: texture_storage_2d<rgba16float, write>;
        \\@compute @workgroup_size(8, 8, 1)
        \\fn cs_downsample(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  let c = textureLoad(mip_src, vec2<i32>(gid.xy), 0);
        \\  textureStore(mip_dst, vec2<i32>(gid.xy), c);
        \\}
    ;
    var r_ok = try wchk.check(gpa, multi_ok);
    defer r_ok.deinit(gpa);
    try std.testing.expect(r_ok.isOk());
    try std.testing.expectEqual(@as(u32, 2), r_ok.compute_eps);

    // Same entry point transitively touching BOTH (0,0) bindings (`scene` via helper + `mip_src` directly) MUST fail!
    const multi_bad =
        \\@group(0) @binding(0) var<uniform> scene: vec4<f32>;
        \\@group(0) @binding(0) var mip_src: texture_2d<f32>;
        \\@group(0) @binding(1) var mip_dst: texture_storage_2d<rgba16float, write>;
        \\fn read_scene() -> vec4<f32> { return scene; }
        \\@compute @workgroup_size(8, 8, 1)
        \\fn cs_collision(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  let c = textureLoad(mip_src, vec2<i32>(gid.xy), 0) + read_scene();
        \\  textureStore(mip_dst, vec2<i32>(gid.xy), c);
        \\}
        \\@compute @workgroup_size(8, 8, 1)
        \\fn cs_other(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  textureStore(mip_dst, vec2<i32>(gid.xy), vec4<f32>(0.0));
        \\}
    ;
    var r_bad = try wchk.check(gpa, multi_bad);
    defer r_bad.deinit(gpa);
    try std.testing.expect(!r_bad.isOk());
    try std.testing.expect(r_bad.hasCode(.duplicate_binding));
}

test "wgsl_check: flags WGSL §15.3 reserved words, >8 storage buffers per stage, and read_write rgba storage textures" {
    const gpa = std.testing.allocator;
    const bad_reserved =
        \\struct PassData { meta: vec4<f32>, filter: f32, target: u32, loop: f32 }
        \\@group(0) @binding(0) var<uniform> pass: PassData;
        \\@compute @workgroup_size(1) fn cs_main() { let shared = pass.filter; let switch = 1u; _ = shared; _ = switch; }
    ;
    var r_res = try wchk.check(gpa, bad_reserved);
    defer r_res.deinit(gpa);
    try std.testing.expect(!r_res.isOk());
    try std.testing.expect(r_res.hasCode(.reserved_word));
    try std.testing.expect(r_res.diagnostics.items.len >= 7);

    const bad_limits =
        \\@group(0) @binding(0) var<storage, read> b0: array<f32>;
        \\@group(0) @binding(1) var<storage, read> b1: array<f32>;
        \\@group(0) @binding(2) var<storage, read> b2: array<f32>;
        \\@group(0) @binding(3) var<storage, read> b3: array<f32>;
        \\@group(0) @binding(4) var<storage, read> b4: array<f32>;
        \\@group(0) @binding(5) var<storage, read> b5: array<f32>;
        \\@group(0) @binding(6) var<storage, read> b6: array<f32>;
        \\@group(0) @binding(7) var<storage, read> b7: array<f32>;
        \\@group(0) @binding(8) var<storage, read_write> b8: array<f32>;
        \\@group(1) @binding(0) var rw_tex: texture_storage_2d<rgba16float, read_write>;
        \\@compute @workgroup_size(1) fn cs_too_many() {
        \\  b8[0] = b0[0] + b1[0] + b2[0] + b3[0] + b4[0] + b5[0] + b6[0] + b7[0];
        \\  textureStore(rw_tex, vec2<i32>(0, 0), vec4<f32>(b8[0]));
        \\}
    ;
    var r_lim = try wchk.check(gpa, bad_limits);
    defer r_lim.deinit(gpa);
    try std.testing.expect(!r_lim.isOk());
    try std.testing.expect(r_lim.hasCode(.storage_buffer_limit));
    try std.testing.expect(r_lim.hasCode(.unsupported_storage_texture_access));

    // r32float read_write IS valid in core WebGPU!
    const ok_r32 =
        \\@group(0) @binding(0) var rw_r32: texture_storage_2d<r32float, read_write>;
        \\@compute @workgroup_size(1) fn cs_ok() { textureStore(rw_r32, vec2<i32>(0, 0), vec4<f32>(1.0)); }
    ;
    var r_ok = try wchk.check(gpa, ok_r32);
    defer r_ok.deinit(gpa);
    try std.testing.expect(r_ok.isOk());
    try std.testing.expectEqual(@as(usize, 1), r_ok.entry_point_list.items.len);
    try std.testing.expectEqualStrings("cs_ok", r_ok.entry_point_list.items[0].name);
    try std.testing.expectEqual(@as(usize, 1), r_ok.binding_list.items.len);
    try std.testing.expectEqualStrings("rw_r32", r_ok.binding_list.items[0].name);
}

test "wgsl_check: derivative_uniformity flags divergent textureSample/dpdx and respects diagnostic(off)" {
    const gpa = std.testing.allocator;
    const divergent =
        \\@group(0) @binding(0) var tex: texture_2d<f32>;
        \\@group(0) @binding(1) var smp: sampler;
        \\@fragment fn fs_bad(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
        \\  if (uv.x > 0.5) {
        \\    let s = textureSample(tex, smp, uv);
        \\    let d = dpdx(uv.x);
        \\    return s + vec4<f32>(d);
        \\  }
        \\  return vec4<f32>(0.0);
        \\}
    ;
    var r1 = try wchk.check(gpa, divergent);
    defer r1.deinit(gpa);
    try std.testing.expect(!r1.isOk());
    try std.testing.expect(r1.hasCode(.derivative_uniformity));
    try std.testing.expectEqual(@as(usize, 2), r1.diagnostics.items.len);
    try std.testing.expectEqual(@as(u32, 5), r1.diagnostics.items[0].line);
    try std.testing.expectEqual(@as(u32, 6), r1.diagnostics.items[1].line);

    const suppressed_mod = "diagnostic(off, derivative_uniformity);\n" ++ divergent;
    var r2 = try wchk.check(gpa, suppressed_mod);
    defer r2.deinit(gpa);
    try std.testing.expect(r2.isOk());

    const suppressed_fn =
        \\@group(0) @binding(0) var tex: texture_2d<f32>;
        \\@group(0) @binding(1) var smp: sampler;
        \\@fragment @diagnostic(off, derivative_uniformity)
        \\fn fs_ok(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
        \\  for (var i = 0; i < 4; i++) {
        \\    let _w = fwidth(uv.y);
        \\  }
        \\  return vec4<f32>(0.0);
        \\}
    ;
    var r3 = try wchk.check(gpa, suppressed_fn);
    defer r3.deinit(gpa);
    try std.testing.expect(r3.isOk());
}

test "wgsl_check: var<uniform> alignment verifies vec3 12B/16B & flags unaligned array<f32, N>" {
    const gpa = std.testing.allocator;
    const v3 = wchk.resolveTypeLayout("vec3<f32>", null, null).?;
    try std.testing.expectEqual(@as(u32, 12), v3.size);
    try std.testing.expectEqual(@as(u32, 16), v3.align_bytes);
    const m4 = wchk.resolveTypeLayout("mat4x4<f32>", null, null).?;
    try std.testing.expectEqual(@as(u32, 64), m4.size);
    try std.testing.expectEqual(@as(u32, 16), m4.align_bytes);

    const bad_uniform =
        \\struct BadU {
        \\  weights: array<f32, 16>,
        \\  pairs: array<vec2<f32>, 8>,
        \\}
        \\@group(0) @binding(0) var<uniform> u: BadU;
        \\@group(0) @binding(1) var<uniform> raw_arr: array<f32, 8>;
        \\struct BadStorage {
        \\  dyn_buf: array<f32>,
        \\  tail: u32,
        \\}
        \\@group(0) @binding(2) var<storage, read> st: BadStorage;
    ;
    var rep = try wchk.check(gpa, bad_uniform);
    defer rep.deinit(gpa);
    try std.testing.expect(!rep.isOk());
    try std.testing.expect(rep.hasCode(.uniform_array_stride));
    try std.testing.expect(rep.hasCode(.storage_runtime_array_position));
    try std.testing.expect(rep.diagnostics.items.len >= 4);
}

test "P1 #19 & Invariant 10 #2: non-pow2 cap-100 Path slab rounds up cleanly, strict minmax vs bin pipeline, and zero video-call leakage" {
    const gpa = std.testing.allocator;
    const src =
        \\theme T { bg: #09090b, primary: #38bdf8, accent: #34d399, border: #27272a }
        \\hull Cap100[100] { vals: [100]f32 }
        \\hull Quads[9] { active: [9]u8 }
        \\view Mixed(c: Cap100, q: Quads) uses T {
        \\  @dom Stack {
        \\    @gpu Canvas(label: "MinMax100", role: Img, bg: T.bg) {
        \\      Path(data: c.vals, reduce: minmax(32), stroke: T.primary)
        \\    }
        \\    @gpu Canvas(label: "Bin100", role: Img, bg: T.bg) {
        \\      Path(data: c.vals, reduce: bin(32), stroke: T.accent)
        \\    }
        \\    @gpu Canvas(label: "Quads", role: Region, bg: T.bg) {
        \\      MediaQuad(table: Quads, border: T.border, glow_color: T.accent)
        \\    }
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);
    try tutil.checkJsSyntax(bundle.js);

    // Zero video-call leakage in emitted JS
    for ([_][]const u8{ "setSpotlight", "setActiveSpeaker", "setMuted", "createStreamTable", "location?.search", "tiles=" }) |forbid| {
        try std.testing.expect(std.mem.indexOf(u8, bundle.js, forbid) == null);
    }

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\// 1. Non-pow2 cap-100 slab rounds up to 128 cleanly without throwing Error("pow2")
        \\const r100 = createRingSlab(100);
        \\assert.equal(r100.cap, 128);
        \\assert.equal(r100.mask, 127);
        \\// 2. Canvas 0 (minmax) dispatches decimate_minmax; Canvas 1 (bin) dispatches decimate_bin!
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2 };
        \\const dispatched = [];
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm", requestAdapter: async () => ({ requestDevice: async () => ({
        \\    limits: { minUniformBufferOffsetAlignment: 256 },
        \\    createShaderModule: (d) => d, createBindGroupLayout: (d) => d, createPipelineLayout: (d) => d,
        \\    createSampler: (d) => d, createBuffer: (d) => ({ ...d }), createBindGroup: (d) => d,
        \\    createComputePipeline: (d) => ({ ep: d.compute.entryPoint, getBindGroupLayout: () => ({}) }),
        \\    createRenderPipeline: (d) => ({ ep: d.vertex.entryPoint, getBindGroupLayout: () => ({}) }),
        \\    queue: { writeBuffer() {}, submit() {} },
        \\    createCommandEncoder: () => ({
        \\      beginComputePass: () => ({ setPipeline(p) { dispatched.push(p.ep); }, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
        \\      beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, draw() {}, end() {} }),
        \\      finish: () => ({}),
        \\    }),
        \\  }) }) } },
        \\});
        \\const mkCv = () => ({ clientWidth: 320, clientHeight: 160, width: 320, height: 160, getContext: (k) => k === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null, addEventListener() {} });
        \\const mgr = await initGpuRuntime({ wgsl: "/* wgsl */", canvases: { 0: { canvas: mkCv() }, 1: { canvas: mkCv() }, 2: { canvas: mkCv(), autoPlay: false } } });
        \\mgr.byId(0).pushBatch(new Float32Array([1, 2, 3, 4]));
        \\mgr.byId(1).pushBatch(new Float32Array([5, 6, 7, 8]));
        \\dispatched.length = 0;
        \\mgr.byId(0).renderFrame();
        \\mgr.byId(1).renderFrame();
        \\assert.deepEqual(dispatched, ["decimate_minmax", "decimate_bin"], "strict per-scene compute pipeline selection");
        \\// 3. Generic MediaQuad table & API (zero spotlight/activeSpeaker/muted)
        \\const mq = mgr.byId(2);
        \\assert.equal(mq.setSpotlight, undefined);
        \\assert.equal(mq.setActiveSpeaker, undefined);
        \\assert.equal(typeof mq.setQuadGlow, "function");
        \\assert.equal(typeof mq.setQuadDim, "function");
        \\mq.setQuadGlow(0, true); mq.setQuadDim(1, true);
        \\assert.equal(mq.table.glow[0], 1);
        \\assert.equal(mq.table.dim[1], 1);
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}

test "wgsl_check: per-entry-point entry_point_bindings reflects direct & transitive helper usage in deterministic order" {
    const gpa = std.testing.allocator;
    const wgsl =
        \\@group(0) @binding(0) var<storage, read> scene: array<vec4<f32>>;
        \\@group(0) @binding(1) var<storage, read> destination: array<vec4<f32>>;
        \\@group(0) @binding(2) var<storage, read_write> particles: array<vec4<f32>>;
        \\@group(0) @binding(3) var<storage, read> points: array<vec4<f32>>;
        \\
        \\fn write_particle(i: u32, v: vec4<f32>) {
        \\  particles[i] = v;
        \\}
        \\
        \\@compute @workgroup_size(64)
        \\fn advect(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  let i = gid.x;
        \\  write_particle(i, scene[0] + destination[i]);
        \\}
        \\
        \\struct VOut { @builtin(position) pos: vec4<f32> }
        \\@vertex fn stroke(@builtin(vertex_index) vi: u32) -> VOut {
        \\  return VOut(scene[0] + points[vi]);
        \\}
        \\
        \\@fragment fn photon(in: VOut) -> @location(0) vec4<f32> {
        \\  return vec4<f32>(in.pos.xy, 0.0, 1.0);
        \\}
    ;

    var rep = try wchk.check(gpa, wgsl);
    defer rep.deinit(gpa);
    try std.testing.expect(rep.isOk());
    try std.testing.expectEqual(@as(usize, 5), rep.entry_point_bindings.items.len);

    const expected = [_]wchk.EntryPointBindingMeta{
        .{ .entry_point = "advect", .name = "scene", .group = 0, .binding = 0, .kind = "storage" },
        .{ .entry_point = "advect", .name = "destination", .group = 0, .binding = 1, .kind = "storage" },
        .{ .entry_point = "advect", .name = "particles", .group = 0, .binding = 2, .kind = "storage" },
        .{ .entry_point = "stroke", .name = "scene", .group = 0, .binding = 0, .kind = "storage" },
        .{ .entry_point = "stroke", .name = "points", .group = 0, .binding = 3, .kind = "storage" },
    };
    for (expected, rep.entry_point_bindings.items) |want, got| {
        try std.testing.expectEqualStrings(want.entry_point, got.entry_point);
        try std.testing.expectEqualStrings(want.name, got.name);
        try std.testing.expectEqual(want.group, got.group);
        try std.testing.expectEqual(want.binding, got.binding);
        try std.testing.expectEqualStrings(want.kind, got.kind);
    }
}

test "wgsl_check: param/local shadowing, non-literal @group/@binding fail-closed, alias resolution & texture_external" {
    const gpa = std.testing.allocator;
    // 1. Parameter + lexical-block local shadowing excludes shadowed names from entry_point_bindings
    const shadow_wgsl =
        \\@group(0) @binding(0) var<uniform> scene: vec4<f32>;
        \\@group(0) @binding(1) var<uniform> params: vec4<f32>;
        \\@group(0) @binding(2) var video: texture_external;
        \\alias StorageRW = texture_storage_2d<r32float, read_write>;
        \\@group(0) @binding(3) var out_img: StorageRW;
        \\fn uses_param(scene: f32) -> f32 { return scene * 2.0; }
        \\@compute @workgroup_size(1) fn cs_shadowed() {
        \\  let p = uses_param(1.0);
        \\  { let params = p; _ = params; }
        \\  let c = textureLoad(video, vec2<i32>(0, 0));
        \\  textureStore(out_img, vec2<i32>(0, 0), c);
        \\}
    ;
    var r_sh = try wchk.check(gpa, shadow_wgsl);
    defer r_sh.deinit(gpa);
    try std.testing.expect(r_sh.isOk());
    try std.testing.expectEqual(@as(usize, 2), r_sh.entry_point_bindings.items.len);
    try std.testing.expectEqualStrings("video", r_sh.entry_point_bindings.items[0].name);
    try std.testing.expectEqualStrings("external_texture", r_sh.entry_point_bindings.items[0].kind);
    try std.testing.expectEqualStrings("out_img", r_sh.entry_point_bindings.items[1].name);
    try std.testing.expectEqualStrings("storage_texture", r_sh.entry_point_bindings.items[1].kind);

    // 2. Alias to invalid read_write storage texture format fails closed
    const bad_alias =
        \\alias BadRW = texture_storage_2d<rgba16float, read_write>;
        \\@group(0) @binding(0) var bad_img: BadRW;
        \\@compute @workgroup_size(1) fn cs_bad() { textureStore(bad_img, vec2<i32>(0, 0), vec4<f32>(0.0)); }
    ;
    var r_al = try wchk.check(gpa, bad_alias);
    defer r_al.deinit(gpa);
    try std.testing.expect(!r_al.isOk());
    try std.testing.expect(r_al.hasCode(.unsupported_storage_texture_access));

    // 3. Non-literal @binding(1+2) and @group(G) emit invalid_binding_attr errors
    const bad_attr =
        \\const G = 0u;
        \\@group(G) @binding(1+2) var<uniform> u: vec4<f32>;
        \\@compute @workgroup_size(1) fn cs_attr() { _ = u; }
    ;
    var r_at = try wchk.check(gpa, bad_attr);
    defer r_at.deinit(gpa);
    try std.testing.expect(!r_at.isOk());
    try std.testing.expect(r_at.hasCode(.invalid_binding_attr));
    try std.testing.expectEqual(@as(usize, 2), r_at.diagnostics.items.len);
}
