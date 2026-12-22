//! End-to-end tests for:
//! 1. First-class `.hull -> WGSL` 3D render shaders (`uniform hull`, `@varying struct`,
//!    `@vertex fn`, `@fragment fn`, `fwidth`/`dpdx`/`dpdy`, `discard`, `bitcast_u32`/`bitcast_f32`).
//! 2. `@ephemeral hull`, compiler-generated `hull_slab_hash()` & `hull_reset_authoritative()`,
//!    and `buildHash` in `HULL_LAYOUT` (`program.js` + `program.d.ts`).

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const vm = @import("hull_wasm_vm");
const root = @import("root.zig");
const harness = @import("tests_compute_fn.zig");

fn extractHexField(js: []const u8, needle: []const u8) ![]const u8 {
    const start = (std.mem.indexOf(u8, js, needle) orelse return error.MissingField) + needle.len;
    const end = std.mem.indexOfScalarPos(u8, js, start, '"') orelse return error.MissingField;
    return js[start..end];
}

test "3D render shaders: uniform hull, @varying struct, @vertex/@fragment, derivatives, discard, bitcast" {
    const gpa = std.testing.allocator;
    const src =
        \\uniform hull FrameUniforms[1] {
        \\  view_proj: Mat4
        \\  cam_pos: Vec3
        \\  light_dir: Vec3
        \\  time: f32
        \\}
        \\
        \\hull Transforms[64] {
        \\  model: [64]Mat4
        \\  color: [64]Vec4
        \\}
        \\
        \\@shared fn fresnel(ndv: f32) -> f32 {
        \\  let k = clamp(1.0 - ndv, 0.0, 1.0)
        \\  return pow(k, 5.0)
        \\}
        \\
        \\@varying struct VsOut {
        \\  @builtin(position) clip_pos: Vec4
        \\  @location(0) wp: Vec3
        \\  @location(1) normal: Vec3
        \\  @location(2) color: Vec4
        \\}
        \\
        \\@vertex fn vs_main(
        \\  @builtin(vertex_index) vi: u32,
        \\  @builtin(instance_index) ii: u32,
        \\  u: FrameUniforms,
        \\  t: Transforms,
        \\) -> VsOut {
        \\  let lp = Vec3(f32(vi & 1u), f32((vi >> 1u) & 1u), 0.0)
        \\  let m = t.model[ii]
        \\  let wp4 = m * Vec4(lp, 1.0)
        \\  let cp = u.view_proj * wp4
        \\  let n = normalize((m * Vec4(0.0, 0.0, 1.0, 0.0)).xyz)
        \\  return VsOut(cp, wp4.xyz, n, t.color[ii])
        \\}
        \\
        \\@fragment fn fs_main(
        \\  fin: VsOut,
        \\  @builtin(front_facing) is_front: bool,
        \\  u: FrameUniforms,
        \\) -> Vec4 {
        \\  let n = normalize(if is_front { fin.normal } else { -fin.normal })
        \\  let v = normalize(u.cam_pos - fin.wp)
        \\  let l = normalize(u.light_dir)
        \\  let r = reflect(-l, n)
        \\  let t_cross = cross(n, l)
        \\  let ndl = max(dot(n, l), 0.0)
        \\  let fw = fwidth(fin.wp.x) + abs(dpdx(fin.wp.y)) + abs(dpdy(fin.wp.z))
        \\  let d = distance(u.cam_pos, fin.wp) + length(t_cross)
        \\  let fog = smoothstep(10.0, 80.0, d)
        \\  let bits = bitcast_u32(fw + u.time)
        \\  let back = bitcast_f32(bits)
        \\  let spec = saturate(dot(r, v)) * step(0.0, ndl) * fresnel(max(dot(n, v), 0.0))
        \\  if fin.color.a < 0.01 {
        \\    discard
        \\  }
        \\  let lit = mix(fin.color.rgb * (0.2 + 0.8 * ndl) + Vec3(spec), Vec3(0.05), fog)
        \\  return Vec4(lit + Vec3(select(0.0, back * 0.0, bits != 0u)), fin.color.a)
        \\}
    ;

    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);

    const rw = prog.render_wgsl orelse return error.MissingRenderWgsl;
    const expected = [_][]const u8{
        "struct FrameUniformsUniform {",
        "@align(16) view_proj: mat4x4<f32>,",
        "@align(16) @size(16) cam_pos: vec3<f32>,",
        "struct VsOut {",
        "@builtin(position) clip_pos: vec4<f32>,",
        "@location(0) wp: vec3<f32>,",
        "fn fresnel(ndv: f32) -> f32 {",
        "@group(0) @binding(0) var<uniform> _tbl_FrameUniforms: FrameUniformsUniform;",
        "@group(0) @binding(1) var<storage, read> _tbl_Transforms: TransformsSlab;",
        "@vertex\nfn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32) -> VsOut {",
        "return VsOut(cp, wp4.xyz, n, _tbl_Transforms.color[ii]);",
        "@fragment\nfn fs_main(fin: VsOut, @builtin(front_facing) is_front: bool) -> @location(0) vec4<f32> {",
        "fwidth(fin.wp.x)",
        "dpdx(fin.wp.y)",
        "dpdy(fin.wp.z)",
        "bitcast<u32>(fw + _tbl_FrameUniforms.time)",
        "bitcast<f32>(bits)",
        "discard;",
    };
    for (expected) |needle| {
        if (std.mem.indexOf(u8, rw, needle) == null) {
            std.debug.print("MISSING `{s}` in render.wgsl:\n{s}\n", .{ needle, rw });
            return error.MissingExpectedWgsl;
        }
    }
    try std.testing.expect(std.mem.indexOf(u8, prog.dts, "readonly uniform: true;") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog.dts, "FrameUniformsTableView") == null);

    try harness.runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\assert.equal(HULL_LAYOUT.tables.FrameUniforms.gpuOnly, true);
        \\assert.equal(HULL_LAYOUT.tables.FrameUniforms.uniform, true);
        \\assert.equal(HULL_LAYOUT.tables.FrameUniforms.totalBytes, 112);
        \\assert.equal(HULL_LAYOUT.tables.FrameUniforms.columns.cam_pos.relOffset, 0);
        \\assert.equal(HULL_LAYOUT.tables.FrameUniforms.columns.light_dir.relOffset, 16);
        \\assert.equal(HULL_LAYOUT.tables.FrameUniforms.columns.view_proj.relOffset, 32);
        \\assert.equal(HULL_LAYOUT.tables.FrameUniforms.columns.time.relOffset, 96);
        \\const p = createProgram();
        \\assert.equal(p.tables.FrameUniforms, undefined);
        \\assert.ok(p.tables.Transforms !== undefined);
    );
}

test "mutable @varying struct construction & render_wgsl tree-shaking when absent" {
    const gpa = std.testing.allocator;
    const src =
        \\@varying struct Out { @builtin(position) pos: Vec4, @location(0) uv: Vec2 }
        \\@vertex fn vs(@builtin(vertex_index) vi: u32) -> Out {
        \\  let mut o: Out
        \\  o.pos = Vec4(0.0, 0.0, 0.0, 1.0)
        \\  o.uv = Vec2(f32(vi), 0.0)
        \\  return o
        \\}
    ;
    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);
    const rw = prog.render_wgsl orelse return error.MissingRenderWgsl;
    try std.testing.expect(std.mem.indexOf(u8, rw, "var o: Out = Out();") != null);
    try std.testing.expect(std.mem.indexOf(u8, rw, "o.pos = vec4<f32>(0.0, 0.0, 0.0, 1.0);") != null);

    var no_render = try harness.compileSrc(gpa, "hull C[4] { x: [4]f32 }\npub action bump() { C.x[0] += 1.0 }\n");
    defer no_render.deinit(gpa);
    try std.testing.expectEqual(@as(?[]u8, null), no_render.render_wgsl);
}

test "@ephemeral hull, hull_slab_hash(), hull_reset_authoritative(), and buildHash parity" {
    const gpa = std.testing.allocator;
    const src_a =
        \\hull Units[8] {
        \\  hp: [8]f32
        \\  team: [8]u8
        \\}
        \\@ephemeral hull Particles[8] {
        \\  alpha: [8]f32
        \\}
        \\gpu hull GpuScratch[8] {
        \\  val: [8]f32
        \\}
        \\uniform hull FrameU[1] {
        \\  time: f32
        \\}
        \\pub action spawn_unit(hp: f32, team: u8) -> Handle(Units) {
        \\  let h = insert(Units)
        \\  Units.hp[h] = hp
        \\  Units.team[h] = team
        \\  return h
        \\}
        \\pub action kill_unit(h: Handle(Units)) -> bool {
        \\  return delete(Units, h)
        \\}
        \\pub action touch_fx(v: f32) {
        \\  Particles.len = 3
        \\  Particles.alpha[0] = v
        \\  Particles.alpha[7] = v * 2.0
        \\}
    ;
    const src_b =
        \\hull Units[8] {
        \\  hp: [8]f32
        \\  team: [8]u8
        \\}
        \\@ephemeral hull Particles[8] {
        \\  alpha: [8]f32
        \\}
        \\gpu hull GpuScratch[8] {
        \\  val: [8]f32
        \\}
        \\uniform hull FrameU[1] {
        \\  time: f32
        \\}
        \\pub action spawn_unit(hp: f32, team: u8) -> Handle(Units) {
        \\  let h = insert(Units)
        \\  Units.hp[h] = hp + 1.0
        \\  Units.team[h] = team
        \\  return h
        \\}
        \\pub action kill_unit(h: Handle(Units)) -> bool {
        \\  return delete(Units, h)
        \\}
        \\pub action touch_fx(v: f32) {
        \\  Particles.len = 3
        \\  Particles.alpha[0] = v
        \\  Particles.alpha[7] = v * 2.0
        \\}
    ;

    var pa = try harness.compileSrc(gpa, src_a);
    defer pa.deinit(gpa);
    var pb = try harness.compileSrc(gpa, src_b);
    defer pb.deinit(gpa);

    // layoutHash stays identical across body-only edit; buildHash changes!
    const la = try extractHexField(pa.bridge_js, "layoutHash: \"");
    const lb = try extractHexField(pb.bridge_js, "layoutHash: \"");
    const ba = try extractHexField(pa.bridge_js, "buildHash: \"");
    const bb = try extractHexField(pb.bridge_js, "buildHash: \"");
    try std.testing.expectEqualStrings(la, lb);
    try std.testing.expect(!std.mem.eql(u8, ba, bb));
    try std.testing.expect(std.mem.indexOf(u8, pa.dts, "readonly buildHash: string;") != null);
    try std.testing.expect(std.mem.indexOf(u8, pa.dts, "readonly ephemeral: true;") != null);
    try std.testing.expect(std.mem.indexOf(u8, pa.dts, "readonly hull_slab_hash: () => number;") != null);
    try std.testing.expect(std.mem.indexOf(u8, pa.dts, "readonly hull_reset_authoritative: () => void;") != null);

    // Verify in hull-wasm-vm AND Node V8
    var mod = try vm.Module.parse(gpa, pa.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    const vm_h0: u32 = @bitCast((try inst.call("hull_slab_hash", &.{})).?.i32);
    _ = try inst.call("touch_fx", &.{.{ .f32 = 0.75 }});
    const vm_h1: u32 = @bitCast((try inst.call("hull_slab_hash", &.{})).?.i32);
    try std.testing.expectEqual(vm_h0, vm_h1); // @ephemeral mutation does not change hash!

    const h_unit = (try inst.call("spawn_unit", &.{ .{ .f32 = 42.5 }, .{ .i32 = 3 } })).?.i32;
    const vm_h2: u32 = @bitCast((try inst.call("hull_slab_hash", &.{})).?.i32);
    try std.testing.expect(vm_h2 != vm_h0);

    _ = try inst.call("kill_unit", &.{.{ .i32 = h_unit }});
    const vm_h3: u32 = @bitCast((try inst.call("hull_slab_hash", &.{})).?.i32);
    try std.testing.expect(vm_h3 != vm_h2);

    _ = try inst.call("hull_reset_authoritative", &.{});
    const vm_h4: u32 = @bitCast((try inst.call("hull_slab_hash", &.{})).?.i32);
    try std.testing.expectEqual(vm_h0, vm_h4);

    var js_buf: [1024]u8 = undefined;
    const node_js = try std.fmt.bufPrint(&js_buf,
        \\assert.match(HULL_LAYOUT.buildHash, /^[0-9a-f]{{16}}$/);
        \\assert.equal(HULL_LAYOUT.tables.Particles.ephemeral, true);
        \\assert.equal(HULL_LAYOUT.tables.Units.ephemeral, undefined);
        \\const p = createProgram();
        \\const h0 = p.actions.hull_slab_hash();
        \\assert.equal(h0, {d});
        \\p.actions.touch_fx(0.75);
        \\assert.equal(p.actions.hull_slab_hash(), h0, "@ephemeral write must not change slab hash");
        \\const h = p.actions.spawn_unit(42.5, 3);
        \\assert.equal(p.actions.hull_slab_hash(), {d});
        \\p.actions.kill_unit(h);
        \\assert.equal(p.actions.hull_slab_hash(), {d});
        \\p.actions.hull_reset_authoritative();
        \\assert.equal(p.actions.hull_slab_hash(), h0, "reset must restore initial authoritative hash");
        \\assert.equal(p.tables.Units.len, 0);
        \\assert.equal(p.tables.Units.hp[0], 0);
        \\assert.equal(p.tables.Particles.len, 3, "@ephemeral table must survive reset_authoritative");
        \\assert.equal(p.tables.Particles.alpha[0], 0.75);
        \\assert.equal(p.tables.Particles.alpha[7], 1.5);
    , .{ vm_h0, vm_h2, vm_h3 });
    try harness.runNodeTest(gpa, pa.bridge_js, node_js);
}
