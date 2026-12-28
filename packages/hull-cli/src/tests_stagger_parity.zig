//! End-to-end L1d anti-aliasing column stagger (+384B) parity tests across
//! `.config.hull` `capacities`, `hull-ir`, `hull-verify`, `HULL_LAYOUT`, and `structs.wgsl`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const verify_mod = @import("hull_verify");
const emit_wasm = @import("hull_emit_wasm");
const cmd_build = @import("cmd_build.zig");
const cmd_fmt_check = @import("cmd_fmt_check.zig");

test "capacities override to 2048 triggers +384B L1d stagger across IR, HULL_LAYOUT, and structs.wgsl" {
    const io, const gpa, const root = .{ std.testing.io, std.testing.allocator, ".hull/test-cap-stagger" };
    sys.deleteTreeBestEffort(io, root);
    defer sys.deleteTreeBestEffort(io, root);
    try sys.ensureDir(io, root);

    try sys.writeFile(io, root ++ "/sim.hull",
        \\hull Particles[64] {
        \\  x: [64]f32
        \\  y: [64]f32
        \\  vx: [64]f32
        \\  vy: [64]f32
        \\}
        \\gpu hull GpuBuf[64] {
        \\  x: [64]f32
        \\  y: [64]f32
        \\  vx: [64]f32
        \\  vy: [64]f32
        \\}
        \\pub action step(dt: f32) {
        \\  for i in 0..Particles.len {
        \\    Particles.x[i] += Particles.vx[i] * dt
        \\    Particles.y[i] += Particles.vy[i] * dt
        \\  }
        \\}
    );
    try sys.writeFile(io, root ++ "/.config.hull", "config { capacities { Particles: 2048, GpuBuf: 2048 } }\n");

    const out_dir = root ++ "/dist";
    var aw_bld: Io.Writer.Allocating = .init(gpa);
    defer aw_bld.deinit();
    const rc = try cmd_build.runBuild(io, gpa, &.{ root ++ "/sim.hull", "--target=wasm", "--out=" ++ out_dir }, &aw_bld.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc);

    const wgsl = try sys.readFileAlloc(io, gpa, out_dir ++ "/structs.wgsl");
    defer gpa.free(wgsl);
    // Particles (CPU, 4x 8192B cols) gets 3x `_pad*: array<u32, 96>` (+384B stagger).
    // GpuBuf (`gpu hull`) stays unstaggered (0x 384B pads).
    var pad96_count: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, wgsl, pos, "array<u32, 96>, // relOffset:")) |idx| {
        pad96_count += 1;
        pos = idx + 1;
    }
    try std.testing.expectEqual(@as(usize, 3), pad96_count);

    // Verify `HULL_LAYOUT` in program.js matches exact staggered offsets for Particles and unstaggered for GpuBuf.
    const prog_js = try sys.readFileAlloc(io, gpa, out_dir ++ "/program.js");
    defer gpa.free(prog_js);
    // Particles[2048]: header = 8 + 4*2048 = 8200. Sorted cols: vx (8200), vy (8200+8192+384=16776), x (25352), y (33928).
    try std.testing.expect(std.mem.indexOf(u8, prog_js, "vx: Object.freeze({ offset: 8264, relOffset: 8200,") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog_js, "vy: Object.freeze({ offset: 16840, relOffset: 16776,") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog_js, "x: Object.freeze({ offset: 25416, relOffset: 25352,") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog_js, "y: Object.freeze({ offset: 33992, relOffset: 33928,") != null);
    // GpuBuf[2048] (`gpu hull`): compact 8B header, no stagger -> vx (8), vy (8200), x (16392), y (24584).
    try std.testing.expect(std.mem.indexOf(u8, prog_js, "vx: Object.freeze({ offset: 8, relOffset: 8,") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog_js, "vy: Object.freeze({ offset: 8200, relOffset: 8200,") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog_js, "x: Object.freeze({ offset: 16392, relOffset: 16392,") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog_js, "y: Object.freeze({ offset: 24584, relOffset: 24584,") != null);

    // Verify `hull check --json` hull_bytes includes Particles stagger (42124) and excludes GpuBuf.
    var aw_chk: Io.Writer.Allocating = .init(gpa);
    defer aw_chk.deinit();
    const rc_chk = try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", root ++ "/sim.hull" }, &aw_chk.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_chk);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw_chk.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(i64, 33928 + 8192 + 4), parsed.value.object.get("hull_bytes").?.integer);
}

test "verifier vs Wasm SlabLayout stagger parity on shorthand Short[2048] and optional-array [512]?f32" {
    const gpa = std.testing.allocator;
    const parity_src =
        \\hull Short[2048] { x: f32, y: f32, vx: f32, vy: f32 }
        \\hull OptArr[512] { a: [512]?f32, b: [512]?f32, c: [512]?f32, d: [512]?f32 }
        \\hull OptVec2[256] { a: [256]?Vec2, b: [256]?Vec2, c: [256]?Vec2, d: [256]?Vec2 }
        \\pub action tick(dt: f32) {
        \\  Short.x[0] += Short.vx[0] * dt
        \\  Short.y[0] += Short.vy[0] * dt
        \\}
    ;
    var u = try syntax.parseUnit(gpa, parity_src);
    defer u.deinit(gpa);
    var vrep = try verify_mod.verify(gpa, parity_src, &u);
    defer vrep.deinit(gpa);
    var ir = try ir_mod.lower(gpa, parity_src, &u);
    defer ir.deinit(gpa);
    var funcs = try emit_wasm.wasm_prog_ir.collectFunctions(gpa, parity_src, &u, &ir);
    defer {
        for (funcs.items) |*f| f.deinit(gpa);
        funcs.deinit(gpa);
    }
    var wlay = try emit_wasm.wasm_prog_ir.buildSlabLayout(gpa, parity_src, &u, &ir, funcs.items);
    defer wlay.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 3), vrep.slabs.items.len);
    for (vrep.slabs.items, wlay.tables.items) |vs, wt| {
        for (vs.fields.items, wt.columns.items) |vf, wc| {
            try std.testing.expectEqual(@as(u32, @intCast(vf.offset)), wc.rel_offset);
            try std.testing.expectEqual(@as(u32, @intCast(vf.byte_size)), wc.byte_size);
        }
        // Every table has 4 qualifying columns -> exact +384B gap between each consecutive pair.
        for (wt.columns.items[1..], wt.columns.items[0 .. wt.columns.items.len - 1]) |cur, prev| {
            try std.testing.expectEqual(prev.rel_offset + prev.byte_size + ir_mod.schema.COLUMN_STAGGER_BYTES, cur.rel_offset);
        }
    }
}
