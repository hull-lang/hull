//! End-to-end CLI tests for `@layout(aosoa4)`:
//! 1. `.config.hull` `capacities` override breaking `Cap % 4 == 0` fails closed with `E_LAYOUT_INVALID`.
//! 2. Valid `Cap % 4 == 0` capacity override succeeds across `check`, `build --target=wasm`, and `run`.
//! 3. Unsupported targets (`rust`, `sim`, `native`, `web`) fail closed with `E_LAYOUT_INVALID`.
//! 4. `hull run --tune --json` verifies bit-exact parity across all `(tile, unroll)` configs on AoSoA-4.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const cmd_fmt_check = @import("cmd_fmt_check.zig");
const cmd_build = @import("cmd_build.zig");
const cmd_run = @import("cmd_run.zig");

test "CLI: .config.hull capacities override breaking Cap % 4 == 0 fails closed with E_LAYOUT_INVALID" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-aosoa-cap" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const fpath = dir ++ "/sim.hull";
    try sys.writeFile(io, fpath,
        \\@layout(aosoa4)
        \\hull Bodies[16] {
        \\  x: [16]f32
        \\  vx: [16]f32
        \\}
        \\
        \\@tune(tile: [16, 0], unroll: [1, 2, 4])
        \\pub action step(n: u32, dt: f32) {
        \\  for i in 0..n {
        \\    Bodies.x[i] += Bodies.vx[i] * dt
        \\  }
        \\}
        \\
        \\pub fn get_cap() -> i32 {
        \\  return i32(Bodies.cap)
        \\}
        \\
    );

    // Invalid override (10 % 4 != 0) must fail closed with E_LAYOUT_INVALID across check, build, and run!
    try sys.writeFile(io, dir ++ "/.config.hull", "config {\n  capacities {\n    Bodies: 10\n  }\n}\n");

    var aw_chk: Io.Writer.Allocating = .init(gpa);
    defer aw_chk.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", fpath }, &aw_chk.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_chk.written(), "E_LAYOUT_INVALID") != null);

    var aw_bld: Io.Writer.Allocating = .init(gpa);
    defer aw_bld.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ "--target=wasm", "--out=" ++ dir ++ "/dist_bad", fpath }, &aw_bld.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bld.written(), "E_LAYOUT_INVALID") != null);

    var aw_run: Io.Writer.Allocating = .init(gpa);
    defer aw_run.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_run.runWasm(io, gpa, &.{ fpath, "--call=get_cap", "--json" }, &aw_run.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_run.written(), "E_LAYOUT_INVALID") != null);

    // Valid multiple-of-4 override (64) succeeds and updates capacity!
    try sys.writeFile(io, dir ++ "/.config.hull", "config {\n  capacities {\n    Bodies: 64\n  }\n}\n");

    var aw_ok: Io.Writer.Allocating = .init(gpa);
    defer aw_ok.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_run.runWasm(io, gpa, &.{ fpath, "--call=get_cap", "--json" }, &aw_ok.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_ok.written(), "\"result\":64") != null);

    // `hull run --tune --json` succeeds with bit_exact_verified:true on AoSoA-4!
    var aw_tune: Io.Writer.Allocating = .init(gpa);
    defer aw_tune.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_run.runWasm(io, gpa, &.{ fpath, "--tune", "--call=step(64,0.016)", "--json" }, &aw_tune.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_tune.written(), "\"bit_exact_verified\":true") != null);
}

test "CLI: unsupported targets reject @layout(aosoa4) with E_LAYOUT_INVALID while --target=wasm succeeds" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-aosoa-targets" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const fpath = dir ++ "/hot.hull";
    try sys.writeFile(io, fpath,
        \\@layout(aosoa4)
        \\hull Hot[32] {
        \\  x: [32]f32
        \\  vx: [32]f32
        \\}
        \\
        \\pub action step(n: u32, dt: f32) {
        \\  for i in 0..n {
        \\    Hot.x[i] += Hot.vx[i] * dt
        \\  }
        \\}
        \\
    );

    for ([_][]const u8{ "--target=rust", "--target=sim", "--target=native", "--target=web" }) |tgt| {
        var aw: Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ tgt, "--out=" ++ dir ++ "/out", fpath }, &aw.writer, null));
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "E_LAYOUT_INVALID") != null);
    }

    var aw_wasm: Io.Writer.Allocating = .init(gpa);
    defer aw_wasm.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ "--target=wasm", "--out=" ++ dir ++ "/out_wasm", fpath }, &aw_wasm.writer, null));
}
