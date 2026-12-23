//! CLI integration tests for `hull build` (web hardening, render.wgsl, and `--target=wasm` pruning flags).

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const emit_gpu = @import("hull_emit_gpu");
const cmd_build = @import("cmd_build.zig");
const cmd_fmt_check = @import("cmd_fmt_check.zig");

test "build --target=wasm writes wgsl_check-clean render.wgsl and deletes stale render.wgsl when absent" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const dir = ".hull/test-render-wgsl-cli";
    const out_dir = dir ++ "/dist";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const src =
        \\uniform hull FrameU[1] {
        \\  view_proj: Mat4
        \\  cam_pos: Vec3
        \\  time: f32
        \\}
        \\hull Transforms[32] {
        \\  model: [32]Mat4
        \\  color: [32]Vec4
        \\}
        \\@varying struct VsOut {
        \\  @builtin(position) clip_pos: Vec4
        \\  @location(0) wp: Vec3
        \\  @location(1) color: Vec4
        \\}
        \\@vertex fn vs_main(@builtin(vertex_index) vi: u32, @builtin(instance_index) ii: u32, u: FrameU, t: Transforms) -> VsOut {
        \\  let lp = Vec4(f32(vi & 1u), f32((vi >> 1u) & 1u), 0.0, 1.0)
        \\  let wp = t.model[ii] * lp
        \\  return VsOut(u.view_proj * wp, wp.xyz, t.color[ii])
        \\}
        \\@fragment fn fs_main(fin: VsOut, @builtin(front_facing) front: bool, u: FrameU) -> Vec4 {
        \\  let fw = fwidth(fin.wp.x) + abs(dpdx(fin.wp.y)) + abs(dpdy(fin.wp.z))
        \\  let bits = bitcast_u32(fw + u.time)
        \\  let back = bitcast_f32(bits)
        \\  if fin.color.a < 0.01 {
        \\    discard
        \\  }
        \\  let k = if front { 1.0 } else { 0.5 }
        \\  return Vec4(fin.color.rgb * k + Vec3(back * 0.0), fin.color.a)
        \\}
    ;
    const fpath = dir ++ "/scene.hull";
    try sys.writeFile(io, fpath, src);

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--out=" ++ out_dir }, &aw.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "render.wgsl=") != null);

    const rw = try sys.readFileAlloc(io, gpa, out_dir ++ "/render.wgsl");
    defer gpa.free(rw);
    var rep = try emit_gpu.wgsl_check.check(gpa, rw);
    defer rep.deinit(gpa);
    for (rep.diagnostics.items) |d| std.debug.print("wgsl_check diag: {s}: {s}\n", .{ @tagName(d.code), d.message });
    try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);
    try std.testing.expectEqual(@as(u32, 1), rep.vertex_eps);
    try std.testing.expectEqual(@as(u32, 1), rep.fragment_eps);
    try std.testing.expectEqual(@as(u32, 2), rep.bindings);

    // Rebuilding without @vertex/@fragment deletes stale render.wgsl cleanly.
    try sys.writeFile(io, fpath, "hull C[4] { x: [4]f32 }\npub action bump() { C.x[0] += 1.0 }\n");
    var aw2: Io.Writer.Allocating = .init(gpa);
    defer aw2.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--out=" ++ out_dir }, &aw2.writer, null));
    try std.testing.expectError(error.FileNotFound, sys.openFileRead(io, out_dir ++ "/render.wgsl"));
}

test "build --target=wasm --keep --no-simd --strip-columns shrinks artifacts and rejects invalid CLI usage" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const dir = ".hull/test-wasm-keep-cli";
    const full_dir = dir ++ "/full";
    const slim_dir = dir ++ "/slim";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const src =
        \\hull State[16] { x: [16]f32, y: [16]f32 }
        \\pub action step() { State.x[0] += 1.0 }
        \\pub action unused_trig() { State.y[0] = sin(State.x[0]) + cos(State.x[0]) + exp(State.x[0]) }
        \\
    ;
    const fpath = dir ++ "/sim.hull";
    try sys.writeFile(io, fpath, src);

    var aw_full: Io.Writer.Allocating = .init(gpa);
    defer aw_full.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--out=" ++ full_dir }, &aw_full.writer, null));

    var aw_slim: Io.Writer.Allocating = .init(gpa);
    defer aw_slim.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--keep=step", "--no-simd", "--strip-columns", "--out=" ++ slim_dir }, &aw_slim.writer, null));

    const full_wasm = try sys.readFileAlloc(io, gpa, full_dir ++ "/program.wasm");
    defer gpa.free(full_wasm);
    const slim_wasm = try sys.readFileAlloc(io, gpa, slim_dir ++ "/program.wasm");
    defer gpa.free(slim_wasm);
    try std.testing.expect(slim_wasm.len < full_wasm.len);

    const slim_js = try sys.readFileAlloc(io, gpa, slim_dir ++ "/program.js");
    defer gpa.free(slim_js);
    try std.testing.expect(std.mem.indexOf(u8, slim_js, "_simdB64") == null);
    try std.testing.expect(std.mem.indexOf(u8, slim_js, "unused_trig") == null);

    // Reject wasm-only flags on non-wasm targets, empty --keep=, empty comma item, and unknown export names.
    var aw_bad1: Io.Writer.Allocating = .init(gpa);
    defer aw_bad1.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=web", "--keep=step" }, &aw_bad1.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad1.written(), "E_CLI_ARGS") != null);

    var aw_bad2: Io.Writer.Allocating = .init(gpa);
    defer aw_bad2.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--keep=" }, &aw_bad2.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad2.written(), "E_CLI_ARGS") != null);

    var aw_bad3: Io.Writer.Allocating = .init(gpa);
    defer aw_bad3.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--keep=step,,", "--out=" ++ slim_dir }, &aw_bad3.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad3.written(), "E_CLI_ARGS") != null);

    var aw_bad4: Io.Writer.Allocating = .init(gpa);
    defer aw_bad4.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--keep=missing_fn", "--out=" ++ slim_dir }, &aw_bad4.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad4.written(), "E_CLI_ARGS") != null);

    // Reject duplicate --keep= flags instead of silently dropping the first.
    var aw_bad5: Io.Writer.Allocating = .init(gpa);
    defer aw_bad5.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--keep=step", "--keep=unused_trig", "--out=" ++ slim_dir }, &aw_bad5.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad5.written(), "duplicate") != null);

    // Reject --keep= on table-only modules with no functions.
    const tbl_only = dir ++ "/table_only.hull";
    try sys.writeFile(io, tbl_only, "hull Only[4] { x: [4]f32 }\n");
    var aw_bad6: Io.Writer.Allocating = .init(gpa);
    defer aw_bad6.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ tbl_only, "--target=wasm", "--keep=nope", "--out=" ++ slim_dir }, &aw_bad6.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad6.written(), "E_CLI_ARGS") != null);
    var aw_bad7: Io.Writer.Allocating = .init(gpa);
    defer aw_bad7.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ tbl_only, "--target=wasm", "--keep=,,", "--out=" ++ slim_dir }, &aw_bad7.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad7.written(), "E_CLI_ARGS") != null);
}

test "Finding #40: manifest-owned chunk cleanup, atomic budget preflight, and strict CLI flags" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-build-hardening" };
    const out_dir = dir ++ "/dist";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, out_dir);

    const src =
        \\hull AppState[64] { active: u8 }
        \\view HomeView(s: AppState) {
        \\  @dom Stack(role: Main, label: "Home") { Heading(label: "Home") }
        \\}
        \\route "/" { view: HomeView, chunk: "home", budget: 8KB }
        \\
    ;
    const fpath = dir ++ "/app.hull";
    try sys.writeFile(io, fpath, src);

    try sys.writeFile(io, out_dir ++ "/manifest.json", "{\"routes\":[{\"chunk\":\"route-stale.deadbeef.js\"}]}\n");
    try sys.writeFile(io, out_dir ++ "/route-stale.deadbeef.js", "// stale manifest chunk\n");
    try sys.writeFile(io, out_dir ++ "/route-notes.js", "// user file MUST NOT be deleted\n");

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ fpath, "--out=" ++ out_dir }, &aw.writer, null));
    try std.testing.expectError(error.FileNotFound, sys.openFileRead(io, out_dir ++ "/route-stale.deadbeef.js"));
    const user_notes = try sys.readFileAlloc(io, gpa, out_dir ++ "/route-notes.js");
    defer gpa.free(user_notes);
    try std.testing.expectEqualStrings("// user file MUST NOT be deleted\n", user_notes);

    const over_dir = dir ++ "/over_dist";
    try sys.ensureDir(io, over_dir);
    try sys.writeFile(io, over_dir ++ "/index.html", "<!-- keep existing -->");
    const over_src =
        \\budget { cold_bytes: 32B }
        \\hull S[64] { active: u8 }
        \\view V(s: S) { @dom Stack(role: Main, label: "Over") { Heading(label: "Over") } }
        \\route "/" { view: V, chunk: "tiny", budget: 16B }
        \\
    ;
    try sys.writeFile(io, dir ++ "/over.hull", over_src);
    var aw_over: Io.Writer.Allocating = .init(gpa);
    defer aw_over.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ dir ++ "/over.hull", "--out=" ++ over_dir }, &aw_over.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_over.written(), "E_ROUTE_BUDGET") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_over.written(), "E_BUDGET_COLD_EXCEEDED") != null);
    const kept_html = try sys.readFileAlloc(io, gpa, over_dir ++ "/index.html");
    defer gpa.free(kept_html);
    try std.testing.expectEqualStrings("<!-- keep existing -->", kept_html);

    var aw_bad1: Io.Writer.Allocating = .init(gpa);
    defer aw_bad1.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ fpath, "--json" }, &aw_bad1.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad1.written(), "E_CLI_ARGS") != null);

    var aw_bad2: Io.Writer.Allocating = .init(gpa);
    defer aw_bad2.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ fpath, "--out=" }, &aw_bad2.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad2.written(), "E_CLI_ARGS") != null);
}

test "CLI end-to-end: @gpu_fn + unused Runners.active stripping pass fmt, check, build --target=wasm, and check --wgsl --json" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const dir = ".hull/test-gpu-fn-cli";
    const out_dir = dir ++ "/dist";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const src =
        \\hull Runners[64] {
        \\  active: [64]u8
        \\  hp: [64]f32
        \\}
        \\
        \\gpu hull Occ[1024] {
        \\  mat: [1024]u32
        \\}
        \\
        \\uniform hull FrameU[1] {
        \\  dir: Vec4
        \\  time: f32
        \\}
        \\
        \\@shared
        \\fn clamp01(x: f32) -> f32 {
        \\  return clamp(x, 0.0, 1.0)
        \\}
        \\
        \\@gpu_fn
        \\fn march(p: Vec2, dir: Vec2, occ: Occ) -> Vec3 {
        \\  let idx = u32(max(p.x + dir.x, 0.0)) & u32(1023)
        \\  let m = occ.mat[idx]
        \\  return Vec3(clamp01(f32(m)), dir.y, 1.0)
        \\}
        \\
        \\@varying struct VsOut {
        \\  @builtin(position) clip_pos: Vec4
        \\  @location(0) wp: Vec4
        \\}
        \\
        \\@vertex fn vs_main(@builtin(vertex_index) vi: u32, u: FrameU) -> VsOut {
        \\  return VsOut(Vec4(f32(vi), 0.0, 0.0, 1.0), Vec4(f32(vi), u.time, 0.0, 1.0))
        \\}
        \\
        \\@fragment fn fs_main(fin: VsOut, u: FrameU, occ: Occ) -> Vec4 {
        \\  return Vec4(march(fin.wp.xy, u.dir.xy, occ), 1.0)
        \\}
        \\
        \\@compute(64) fn scan_occ(i: u32, occ: Occ) {
        \\  let _v = march(Vec2(f32(i), 0.0), Vec2(1.0, 0.0), occ)
        \\}
        \\
        \\pub action tick(r: mut Runners) {
        \\  r.active[0] = 1
        \\  r.hp[0] = 100.0
        \\}
        \\
    ;
    const fpath = dir ++ "/echorun.hull";
    try sys.writeFile(io, fpath, src);

    // 1. hull fmt --check passes idempotently
    var aw_fmt: Io.Writer.Allocating = .init(gpa);
    defer aw_fmt.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runFmt(io, gpa, &.{ "--check", fpath }, &aw_fmt.writer, null));

    // 2. hull check passes cleanly (Runners.active is unused by shaders!)
    var aw_chk: Io.Writer.Allocating = .init(gpa);
    defer aw_chk.deinit();
    const chk_rc = try cmd_fmt_check.runCheck(io, gpa, &.{ fpath }, &aw_chk.writer, null);
    if (chk_rc != 0) std.debug.print("hull check failed:\n{s}\n", .{aw_chk.written()});
    try std.testing.expectEqual(@as(u8, 0), chk_rc);

    // 3. hull build --target=wasm emits render.wgsl & compute.wgsl
    var aw_bld: Io.Writer.Allocating = .init(gpa);
    defer aw_bld.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--out=" ++ out_dir }, &aw_bld.writer, null));

    const rw = try sys.readFileAlloc(io, gpa, out_dir ++ "/render.wgsl");
    defer gpa.free(rw);
    try std.testing.expect(std.mem.indexOf(u8, rw, "RunnersSlab") == null);
    try std.testing.expect(std.mem.indexOf(u8, rw, "fn march(p: vec2<f32>, dir: vec2<f32>) -> vec3<f32>") != null);

    // 4. hull check --wgsl --json passes on BOTH render.wgsl and compute.wgsl with exact entry_point_bindings!
    var aw_wgsl_r: Io.Writer.Allocating = .init(gpa);
    defer aw_wgsl_r.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--wgsl", "--json", out_dir ++ "/render.wgsl" }, &aw_wgsl_r.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_wgsl_r.written(), "\"entry_point\":\"fs_main\",\"name\":\"_tbl_Occ\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_wgsl_r.written(), "\"entry_point\":\"fs_main\",\"name\":\"_tbl_FrameU\"") != null);

    var aw_wgsl_c: Io.Writer.Allocating = .init(gpa);
    defer aw_wgsl_c.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--wgsl", "--json", out_dir ++ "/compute.wgsl" }, &aw_wgsl_c.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_wgsl_c.written(), "\"entry_point\":\"scan_occ\",\"name\":\"_tbl_Occ\"") != null);

    // structs.wgsl is also wgsl_check-clean (Runners.active omitted with explanatory comment!)
    var aw_wgsl_s: Io.Writer.Allocating = .init(gpa);
    defer aw_wgsl_s.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--wgsl", "--json", out_dir ++ "/structs.wgsl" }, &aw_wgsl_s.writer, null));

    // 5. Negative CLI check: shader-referenced table with `active` column fails closed at hull check!
    const bad_path = dir ++ "/bad_reserved.hull";
    try sys.writeFile(io, bad_path,
        \\hull Runners[16] {
        \\  active: [16]u32
        \\}
        \\@fragment fn fs_bad(r: Runners) -> Vec4 {
        \\  return Vec4(f32(r.active[0]))
        \\}
        \\
    );
    var aw_bad: Io.Writer.Allocating = .init(gpa);
    defer aw_bad.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runCheck(io, gpa, &.{ bad_path }, &aw_bad.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad.written(), "E_WGSL_RESERVED_COLUMN") != null);
}
