//! End-to-end CLI tests for `--target=rust` and `hull check --wgsl --rust-out=...`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const emit_gpu = @import("hull_emit_gpu");
const cmd_build = @import("cmd_build.zig");
const cmd_fmt_check = @import("cmd_fmt_check.zig");

test "CLI end-to-end: hull build --target=rust and hull check --wgsl --rust-out" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const dir = ".hull/test-rust-cli";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const hull_src =
        \\hull Particles[16] {
        \\  pos: [16]Vec3
        \\  bounds: [16]Aabb
        \\  mass: [16]f32
        \\}
        \\
        \\pub @shared fn falloff(d: f32) -> f32 {
        \\  return exp(- 0.25 * d * d)
        \\}
        \\
    ;
    const hull_path = dir ++ "/particles.hull";
    try sys.writeFile(io, hull_path, hull_src);

    // 1. `hull build particles.hull --target=rust --out=...`
    const out_dir = dir ++ "/out";
    var aw_bld: Io.Writer.Allocating = .init(gpa);
    defer aw_bld.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{
        hull_path, "--target=rust", "--out=" ++ out_dir,
    }, &aw_bld.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bld.written(), "[rust]") != null);

    const layout_rs = try sys.readFileAlloc(io, gpa, out_dir ++ "/hull_layout.rs");
    defer gpa.free(layout_rs);
    try std.testing.expect(std.mem.indexOf(u8, layout_rs, "pub struct SlabAabb {") != null);
    try std.testing.expect(std.mem.indexOf(u8, layout_rs, "pub struct ParticlesSlab {") != null);
    try std.testing.expect(std.mem.indexOf(u8, layout_rs, "pub fn falloff(d: f32) -> f32 {") != null);
    try std.testing.expect(std.mem.indexOf(u8, layout_rs, "core::mem::offset_of!(ParticlesSlab, pos)") != null);

    const structs_wgsl = try sys.readFileAlloc(io, gpa, out_dir ++ "/structs.wgsl");
    defer gpa.free(structs_wgsl);
    var wrep = try emit_gpu.wgsl_check.check(gpa, structs_wgsl);
    defer wrep.deinit(gpa);
    try std.testing.expect(wrep.isOk());
    try std.testing.expectEqual(@as(usize, 0), wrep.diagnostics.items.len);

    // 2. `hull check --wgsl --rust-out=...` on valid WGSL emits bindings.rs
    const wgsl_src = try std.fmt.allocPrint(gpa,
        \\{s}
        \\@group(0) @binding(0) var<storage, read_write> particles: ParticlesSlab;
        \\@group(0) @binding(1) var<uniform> dt: vec4<f32>;
        \\
        \\@compute @workgroup_size(64)
        \\fn cs_update(@builtin(global_invocation_id) gid: vec3<u32>) {{
        \\  let i = gid.x;
        \\  if (i >= particles._len) {{ return; }}
        \\  particles.mass[i] = falloff(dt.x);
        \\}}
        \\
    , .{structs_wgsl});
    defer gpa.free(wgsl_src);

    const wgsl_path = dir ++ "/update.wgsl";
    const rust_bindings_path = dir ++ "/gen/bindings.rs";
    try sys.writeFile(io, wgsl_path, wgsl_src);

    var aw_wgsl: Io.Writer.Allocating = .init(gpa);
    defer aw_wgsl.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{
        "--wgsl", "--rust-out=" ++ rust_bindings_path, wgsl_path,
    }, &aw_wgsl.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_wgsl.written(), "wgsl valid") != null);

    const bindings_rs = try sys.readFileAlloc(io, gpa, rust_bindings_path);
    defer gpa.free(bindings_rs);
    try std.testing.expect(std.mem.indexOf(u8, bindings_rs, "pub mod cs_update {") != null);
    try std.testing.expect(std.mem.indexOf(u8, bindings_rs, "pub const PARTICLES: BindingSlot = BindingSlot { group: 0, binding: 0, kind: BindingKind::Storage };") != null);
    try std.testing.expect(std.mem.indexOf(u8, bindings_rs, "pub const DT: BindingSlot = BindingSlot { group: 0, binding: 1, kind: BindingKind::Uniform };") != null);

    // 3. Invalid WGSL must delete any pre-existing stale `--rust-out` file
    const bad_wgsl_path = dir ++ "/bad.wgsl";
    const bad_out_path = dir ++ "/gen/bad_bindings.rs";
    try sys.writeFile(io, bad_out_path, "// stale bindings\n");
    try sys.writeFile(io, bad_wgsl_path, "@compute fn missing_wg() {}\n");
    var aw_bad: Io.Writer.Allocating = .init(gpa);
    defer aw_bad.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runCheck(io, gpa, &.{
        "--wgsl", "--rust-out=" ++ bad_out_path, bad_wgsl_path,
    }, &aw_bad.writer, null));
    try std.testing.expectError(error.FileNotFound, sys.openFileRead(io, bad_out_path));

    // 4. WGSL SCREAMING_SNAKE collision fails closed with E_WGSL_RUST_NAME_COLLISION and deletes stale output
    const col_wgsl_path = dir ++ "/collide.wgsl";
    const col_out_path = dir ++ "/gen/col_bindings.rs";
    try sys.writeFile(io, col_out_path, "// stale collision bindings\n");
    try sys.writeFile(io, col_wgsl_path,
        \\@group(0) @binding(0) var<storage, read_write> fooBar: array<f32>;
        \\@group(0) @binding(1) var<storage, read_write> foo_bar: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn cs_col(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  fooBar[gid.x] = foo_bar[gid.x];
        \\}
        \\
    );
    var aw_col: Io.Writer.Allocating = .init(gpa);
    defer aw_col.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runCheck(io, gpa, &.{
        "--wgsl", "--rust-out=" ++ col_out_path, col_wgsl_path,
    }, &aw_col.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_col.written(), "E_WGSL_RUST_NAME_COLLISION") != null);
    try std.testing.expectError(error.FileNotFound, sys.openFileRead(io, col_out_path));

    // 5. Unsupported `@shared fn` syntax fails closed with E_RUST_UNSUPPORTED_SYNTAX and non-zero exit
    const unsup_hull_path = dir ++ "/unsup.hull";
    try sys.writeFile(io, unsup_hull_path,
        \\pub @shared fn bad_shared(x: f32) -> f32 {
        \\  return "bad"
        \\}
        \\
    );
    var aw_unsup: Io.Writer.Allocating = .init(gpa);
    defer aw_unsup.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{
        unsup_hull_path, "--target=rust", "--out=" ++ dir ++ "/out_unsup",
    }, &aw_unsup.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_unsup.written(), "E_RUST_UNSUPPORTED_SYNTAX") != null);
}
