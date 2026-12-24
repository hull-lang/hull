//! End-to-end CLI tests for `@compute(x, y, z)`, `atomic_add`, and `gpu hull`:
//! `fmt`, `check`, `build` for each target, `check --wgsl` on emitted files, and `run`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const emit_gpu = @import("hull_emit_gpu");
const cmd_build = @import("cmd_build.zig");
const cmd_fmt_check = @import("cmd_fmt_check.zig");
const cmd_run = @import("cmd_run.zig");
const cmd_wgsl = @import("cmd_wgsl.zig");

const DIR = ".hull/test-compute-grid-cli";

const SRC =
    \\@budget(hull_kb: 1)
    \\
    \\gpu hull Volume[4096] {
    \\  density: [4096]f32
    \\  hits: [4096]u32
    \\}
    \\
    \\hull Hist[64] {
    \\  bins: [64]u32
    \\}
    \\
    \\@compute(4, 4, 4)
    \\fn splat(x: u32, y: u32, z: u32, v: mut Volume) {
    \\  let c = x + y * 16 + z * 256
    \\  if c < 4096 {
    \\    v.density[c] = rand_f32(c)
    \\    atomic_add(v.hits[c], 1)
    \\  }
    \\}
    \\
    \\@compute(8, 8)
    \\fn count(x: u32, y: u32, h: mut Hist) {
    \\  atomic_add(h.bins[hash_u32(x + y * 8) & 63], 1)
    \\}
    \\
    \\action total() -> u32 {
    \\  let mut sum = u32(0)
    \\  for i in 0..64 {
    \\    sum = wrapping_add(sum, Hist.bins[i])
    \\  }
    \\  return sum
    \\}
    \\
;

const Cmd = enum { build, check, fmt, run, wgsl };

fn expectCmd(comptime cmd: Cmd, args: []const []const u8, want_code: u8, want_text: []const u8) !void {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const code = switch (cmd) {
        .build => try cmd_build.runBuild(io, gpa, args, &aw.writer, null),
        .check => try cmd_fmt_check.runCheck(io, gpa, args, &aw.writer, null),
        .fmt => try cmd_fmt_check.runFmt(io, gpa, args, &aw.writer, null),
        .run => try cmd_run.runWasm(io, gpa, args, &aw.writer, null),
        .wgsl => try cmd_wgsl.runWgslCheck(io, gpa, args, &aw.writer, null),
    };
    if (code != want_code or std.mem.indexOf(u8, aw.written(), want_text) == null) {
        std.debug.print("{s}: exit {d}, want {d} with `{s}`:\n{s}\n", .{ @tagName(cmd), code, want_code, want_text, aw.written() });
        return error.UnexpectedCliResult;
    }
}

test "3D kernels, atomics, and gpu hull tables pass fmt, check, build, check --wgsl, and run" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    sys.deleteTreeBestEffort(io, DIR);
    defer sys.deleteTreeBestEffort(io, DIR);
    try sys.ensureDir(io, DIR);
    const path = DIR ++ "/grid.hull";
    try sys.writeFile(io, path, SRC);

    try expectCmd(.fmt, &.{ "--check", path }, 0, "");
    // The 40 KB `gpu hull` table does not count toward the 1 KB CPU budget.
    try expectCmd(.check, &.{path}, 0, "ok ");
    try expectCmd(.build, &.{ path, "--target=wasm", "--out=" ++ DIR ++ "/wasm" }, 0, "compute.wgsl=");
    try expectCmd(.build, &.{ path, "--target=rust", "--out=" ++ DIR ++ "/rust" }, 0, "compute.wgsl=");
    try expectCmd(.build, &.{ path, "--target=native", "--out=" ++ DIR ++ "/native" }, 1, "error[E_NATIVE_UNSUPPORTED_STAGE] ");
    try expectCmd(.wgsl, &.{ "--wgsl", DIR ++ "/wasm" }, 0, "entry_points=2");
    try expectCmd(.run, &.{ path, "--call=count(1,2)*3", "--call=count(5,7)*4", "--call=total" }, 0, "total -> 7");

    const wgsl = try sys.readFileAlloc(io, gpa, DIR ++ "/wasm/compute.wgsl");
    defer gpa.free(wgsl);
    var rep = try emit_gpu.wgsl_check.check(gpa, wgsl);
    defer rep.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);
    try std.testing.expectEqual(@as(u32, 2), rep.compute_eps);
}

test "targets that keep tables in CPU memory reject gpu hull" {
    const io = std.testing.io;
    const dir = DIR ++ "-reject";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const path = dir ++ "/grid.hull";
    try sys.writeFile(io, path, SRC);
    inline for (.{ "arm64", "canvas", "canvas-media", "sim", "web", "x64" }) |target| {
        try expectCmd(.build, &.{ path, "--target=" ++ target, "--out=" ++ dir ++ "/out" }, 1, "error[E_GPU_ONLY_TABLE] " ++ path ++ ":3:10:");
    }

    const uni_path = dir ++ "/uniform.hull";
    try sys.writeFile(io, uni_path, "uniform hull Globals[1] {\n  t: f32\n}\n");
    try expectCmd(.build, &.{ uni_path, "--target=web", "--out=" ++ dir ++ "/out" }, 1, "this target cannot build a `uniform hull` table");
    try expectCmd(.build, &.{ uni_path, "--target=web", "--out=" ++ dir ++ "/out" }, 1, "--target=native");

    const cpu_path = dir ++ "/cpu.hull";
    try sys.writeFile(io, cpu_path, "gpu hull Volume[8] {\n  d: [8]f32\n}\n\naction poke() {\n  Volume.d[0] = 1.0\n}\n");
    try expectCmd(.check, &.{cpu_path}, 1, "error[E_GPU_ONLY_TABLE] " ++ cpu_path ++ ":6:3:");
    try expectCmd(.build, &.{ cpu_path, "--target=wasm", "--out=" ++ dir ++ "/out" }, 1, "error[E_GPU_ONLY_TABLE] ");
}
