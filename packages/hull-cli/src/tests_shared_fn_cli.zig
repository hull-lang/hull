//! End-to-end CLI tests for `@shared fn`:
//! - `hull fmt --check` + `hull check` + `hull build --target=wasm`
//! - `hull check --wgsl` (and direct `hull_emit_gpu.wgsl_check.check`) on emitted `structs.wgsl`
//!   AND on a complete compute shader injecting `structs.wgsl` -> 0 errors AND 0 warnings!

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const emit_gpu = @import("hull_emit_gpu");
const cmd_build = @import("cmd_build.zig");
const cmd_fmt_check = @import("cmd_fmt_check.zig");
const cmd_wgsl = @import("cmd_wgsl.zig");

test "@shared fn end-to-end: hull build --target=wasm emits structs.wgsl passing hull check --wgsl with 0 errors and 0 warnings" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const dir = ".hull/test-shared-fn-cli";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const src =
        \\hull WaveGrid[64] {
        \\  pos: [64]Vec3
        \\  height: [64]f32
        \\}
        \\
        \\@shared fn ramp(x: f32, a: f32, b: f32) -> f32 {
        \\  return clamp((x - a) / (b - a), 0.0, 1.0)
        \\}
        \\
        \\@shared
        \\fn sheer(u: f32) -> f32 {
        \\  let t = ramp(u, 0.0, 1.0)
        \\  let mut w: f32 = t * t
        \\  if t > 0.25 and t < 0.75 or not (t <= 0.0) {
        \\    w += smoothstep(0.0, 1.0, t) * 0.5
        \\  } else {
        \\    w = 0.0
        \\  }
        \\  return w
        \\}
        \\
        \\@shared
        \\fn sd_sphere(p: Vec3, r: f32) -> f32 {
        \\  let q = Vec3(p.x, p.y - 0.5, p.z)
        \\  return length(q) - r
        \\}
        \\
        \\@shared
        \\fn wave_mode(x: f32, z: f32, t: f32) -> f32 {
        \\  let mut acc: f32 = 0.0
        \\  for i in 0..4 {
        \\    let k = f32(i + 1)
        \\    acc += sin(x * k * 0.5 + t) * cos(z * k * 0.1) / k
        \\  }
        \\  let env = sheer(ramp(sqrt(x * x + z * z), 0.0, 4.0))
        \\  return mix(acc, acc * 0.5, env)
        \\}
        \\
        \\pub action eval_waves(g: mut WaveGrid, t: f32)
        \\  effects pure
        \\{
        \\  for i in 0..8 {
        \\    g.height[i] = wave_mode(g.pos[i].x, g.pos[i].z, t)
        \\  }
        \\  g.len = 8
        \\}
        \\
    ;
    const fpath = dir ++ "/sim.hull";
    try sys.writeFile(io, fpath, src);

    // 1. `hull fmt --write` normalizes `@shared fn` -> `@shared\nfn`, then `hull fmt --check` passes
    var aw_fmt_w: Io.Writer.Allocating = .init(gpa);
    defer aw_fmt_w.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runFmt(io, gpa, &.{ "--write", fpath }, &aw_fmt_w.writer, null));
    const formatted = try sys.readFileAlloc(io, gpa, fpath);
    defer gpa.free(formatted);
    try std.testing.expect(std.mem.indexOf(u8, formatted, "@shared\nfn ramp(x: f32, a: f32, b: f32) -> f32 {") != null);

    var aw_fmt: Io.Writer.Allocating = .init(gpa);
    defer aw_fmt.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runFmt(io, gpa, &.{ "--check", fpath }, &aw_fmt.writer, null));

    // 2. `hull check` passes cleanly (Pass 18 shared_fn_check = 0 errors)
    var aw_chk: Io.Writer.Allocating = .init(gpa);
    defer aw_chk.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{fpath}, &aw_chk.writer, null));

    // 3. `hull build --target=wasm` emits program.wasm + structs.wgsl
    const out_dir = dir ++ "/out";
    var aw_bld: Io.Writer.Allocating = .init(gpa);
    defer aw_bld.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--out=" ++ out_dir }, &aw_bld.writer, null));

    const structs_path = out_dir ++ "/structs.wgsl";
    const structs_wgsl = try sys.readFileAlloc(io, gpa, structs_path);
    defer gpa.free(structs_wgsl);

    // 4. Direct `wgsl_check.check` on `structs.wgsl`: 0 errors AND 0 warnings
    var rep1 = try emit_gpu.wgsl_check.check(gpa, structs_wgsl);
    defer rep1.deinit(gpa);
    try std.testing.expect(rep1.isOk());
    try std.testing.expectEqual(@as(usize, 0), rep1.diagnostics.items.len);

    // 5. Combined compute shader calling all @shared fns passes `hull check --wgsl` with 0 errors and 0 warnings
    const shader = try std.fmt.allocPrint(gpa,
        \\{s}
        \\@group(0) @binding(0) var<storage, read_write> grid: WaveGridSlab;
        \\
        \\@compute @workgroup_size(64)
        \\fn cs_main(@builtin(global_invocation_id) gid: vec3<u32>) {{
        \\  let idx = gid.x;
        \\  if (idx >= grid._len) {{ return; }}
        \\  let p = grid.pos[idx];
        \\  let d = sd_sphere(p, 1.0);
        \\  grid.height[idx] = wave_mode(p.x, p.z, 0.5) + d * 0.1;
        \\}}
        \\
    , .{structs_wgsl});
    defer gpa.free(shader);
    const shader_path = dir ++ "/sim.wgsl";
    try sys.writeFile(io, shader_path, shader);

    var rep2 = try emit_gpu.wgsl_check.check(gpa, shader);
    defer rep2.deinit(gpa);
    try std.testing.expect(rep2.isOk());
    try std.testing.expectEqual(@as(usize, 0), rep2.diagnostics.items.len);
    try std.testing.expectEqual(@as(u32, 1), rep2.compute_eps);

    var aw_wgsl: Io.Writer.Allocating = .init(gpa);
    defer aw_wgsl.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", shader_path }, &aw_wgsl.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_wgsl.written(), "wgsl valid") != null);
}
