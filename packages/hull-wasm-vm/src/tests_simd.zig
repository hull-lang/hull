//! Known-answer tests for the SIMD128 opcodes that the auto-vectorizer emits.
//! Expected lanes are literal bit patterns from the Wasm specification rules.

const std = @import("std");
const vm = @import("root.zig");
const makeSingleFuncWasm = @import("tests_wasm_vm.zig").makeSingleFuncWasm;

const gpa = std.testing.allocator;
const Lanes = [4]u32;

const nan = 0x7FC0_0000;
const snan = 0x7FA0_0001;
const inf = 0x7F80_0000;
const neg_inf = 0xFF80_0000;
const neg_zero = 0x8000_0000;
const int_min = 0x8000_0000;

fn f(v: f32) u32 {
    return @bitCast(v);
}

/// Runs `v128.store(32, op(v128.load(0), v128.load(16)))`; `count` replaces the second operand.
fn run(op: vm.SimdOp, a: Lanes, b: ?Lanes, count: ?i32) !Lanes {
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(gpa);
    try body.appendSlice(gpa, &.{ 0x41, 32, 0x41, 0, 0xFD, 0x00, 0, 0 });
    if (b != null) try body.appendSlice(gpa, &.{ 0x41, 16, 0xFD, 0x00, 0, 0 });
    if (count != null) try body.appendSlice(gpa, &.{ 0x20, 0 });
    const code = @intFromEnum(op);
    try body.append(gpa, 0xFD);
    if (code < 0x80) try body.append(gpa, code) else try body.appendSlice(gpa, &.{ code, 0x01 });
    try body.appendSlice(gpa, &.{ 0xFD, 0x0B, 0, 0 });

    const bytes = try makeSingleFuncWasm(&.{0x7F}, &.{}, &.{}, body.items, 1);
    defer gpa.free(bytes);
    var mod = try vm.Module.parse(gpa, bytes);
    defer mod.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), try mod.countSimd("f", op));
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();
    const mem = inst.memorySlice();
    for (0..4) |k| {
        std.mem.writeInt(u32, mem[k * 4 ..][0..4], a[k], .little);
        std.mem.writeInt(u32, mem[16 + k * 4 ..][0..4], if (b) |v| v[k] else 0, .little);
    }
    _ = try inst.call("f", &.{.{ .i32 = count orelse 0 }});
    var out: Lanes = undefined;
    for (&out, 0..) |*lane, k| lane.* = std.mem.readInt(u32, mem[32 + k * 4 ..][0..4], .little);
    return out;
}

test "i32x4 arithmetic wraps, and min/max honor the sign" {
    const a: Lanes = .{ 0xFFFF_FFFF, 0x7FFF_FFFF, int_min, 5 };
    const b: Lanes = .{ 1, 1, 0xFFFF_FFFF, 0xFFFF_FFFE };
    const Row = struct { vm.SimdOp, Lanes };
    for ([_]Row{
        .{ .i32x4_add, .{ 0, int_min, 0x7FFF_FFFF, 3 } },
        .{ .i32x4_sub, .{ 0xFFFF_FFFE, 0x7FFF_FFFE, 0x8000_0001, 7 } },
        .{ .i32x4_mul, .{ 0xFFFF_FFFF, 0x7FFF_FFFF, int_min, 0xFFFF_FFF6 } },
        .{ .i32x4_min_s, .{ 0xFFFF_FFFF, 1, int_min, 0xFFFF_FFFE } },
        .{ .i32x4_max_s, .{ 1, 0x7FFF_FFFF, 0xFFFF_FFFF, 5 } },
        .{ .i32x4_min_u, .{ 1, 1, int_min, 5 } },
        .{ .i32x4_max_u, .{ 0xFFFF_FFFF, 0x7FFF_FFFF, 0xFFFF_FFFF, 0xFFFF_FFFE } },
    }) |row| try std.testing.expectEqual(row[1], try run(row[0], a, b, null));
    try std.testing.expectEqual(Lanes{ 1, 0x7FFF_FFFF, int_min, 5 }, try run(.i32x4_abs, a, null, null));
    try std.testing.expectEqual(Lanes{ 1, 0x8000_0001, int_min, 0xFFFF_FFFB }, try run(.i32x4_neg, a, null, null));
}

test "i32x4 shifts take the count modulo 32" {
    const a: Lanes = .{ 0x8000_0001, 0xFFFF_FFF0, 0x7FFF_FFFF, 1 };
    for ([_]i32{ 1, 33, -31 }) |count| {
        try std.testing.expectEqual(Lanes{ 2, 0xFFFF_FFE0, 0xFFFF_FFFE, 2 }, try run(.i32x4_shl, a, null, count));
        try std.testing.expectEqual(Lanes{ 0xC000_0000, 0xFFFF_FFF8, 0x3FFF_FFFF, 0 }, try run(.i32x4_shr_s, a, null, count));
        try std.testing.expectEqual(Lanes{ 0x4000_0000, 0x7FFF_FFF8, 0x3FFF_FFFF, 0 }, try run(.i32x4_shr_u, a, null, count));
    }
    try std.testing.expectEqual(a, try run(.i32x4_shl, a, null, 32));
}

test "f32x4 rounding keeps -0.0, ties to even, and quiets NaN" {
    const a: Lanes = .{ f(-0.5), f(2.5), f(-1.5), neg_zero };
    const Row = struct { vm.SimdOp, Lanes };
    for ([_]Row{
        .{ .f32x4_ceil, .{ neg_zero, f(3), f(-1), neg_zero } },
        .{ .f32x4_floor, .{ f(-1), f(2), f(-2), neg_zero } },
        .{ .f32x4_trunc, .{ neg_zero, f(2), f(-1), neg_zero } },
        .{ .f32x4_nearest, .{ neg_zero, f(2), f(-2), neg_zero } },
    }) |row| {
        try std.testing.expectEqual(row[1], try run(row[0], a, null, null));
        const special: Lanes = .{ inf, neg_inf, snan, f(16777215) };
        try std.testing.expectEqual(Lanes{ inf, neg_inf, 0x7FE0_0001, f(16777215) }, try run(row[0], special, null, null));
    }
    // Largest value below 0.5, first odd integer above 2^23, and a denormal
    const edge: Lanes = .{ 0x3EFF_FFFF, 0x4B00_0001, 0xCAFF_FFFF, 1 };
    try std.testing.expectEqual(Lanes{ 0, 0x4B00_0001, 0xCB00_0000, 0 }, try run(.f32x4_nearest, edge, null, null));
}

test "f32x4 abs, neg, sqrt, div, and i32x4 conversions" {
    // abs and neg change only the sign bit, also for a signaling NaN
    const a: Lanes = .{ neg_zero, f(-4), snan, neg_inf };
    try std.testing.expectEqual(Lanes{ 0, f(4), snan, inf }, try run(.f32x4_abs, a, null, null));
    try std.testing.expectEqual(Lanes{ 0, f(4), snan | int_min, inf }, try run(.f32x4_neg, a, null, null));

    const roots = try run(.f32x4_sqrt, .{ neg_zero, f(2), f(-1), inf }, null, null);
    try std.testing.expectEqual(neg_zero, roots[0]);
    try std.testing.expectEqual(@as(u32, 0x3FB5_04F3), roots[1]);
    try std.testing.expect(std.math.isNan(@as(f32, @bitCast(roots[2]))));
    try std.testing.expectEqual(inf, roots[3]);

    const quot = try run(.f32x4_div, .{ f(1), f(-1), 0, f(1) }, .{ f(3), 0, 0, neg_inf }, null);
    try std.testing.expectEqual(@as(u32, 0x3EAA_AAAB), quot[0]);
    try std.testing.expectEqual(neg_inf, quot[1]);
    try std.testing.expect(std.math.isNan(@as(f32, @bitCast(quot[2]))));
    try std.testing.expectEqual(neg_zero, quot[3]);

    const ints: Lanes = .{ 0xFFFF_FFFF, int_min, 16777217, 0 };
    try std.testing.expectEqual(Lanes{ f(-1), f(-2147483648), f(16777216), 0 }, try run(.f32x4_convert_i32x4_s, ints, null, null));
    try std.testing.expectEqual(Lanes{ f(4294967296), f(2147483648), f(16777216), 0 }, try run(.f32x4_convert_i32x4_u, ints, null, null));
}

test "scalar f32.nearest and f64.nearest quiet a signaling NaN" {
    const b32 = try makeSingleFuncWasm(&.{0x7F}, &.{0x7F}, &.{}, &.{ 0x20, 0, 0xBE, 0x90, 0xBC }, null);
    defer gpa.free(b32);
    const b64 = try makeSingleFuncWasm(&.{0x7E}, &.{0x7E}, &.{}, &.{ 0x20, 0, 0xBF, 0x9E, 0xBD }, null);
    defer gpa.free(b64);
    var m32 = try vm.Module.parse(gpa, b32);
    defer m32.deinit(gpa);
    var m64 = try vm.Module.parse(gpa, b64);
    defer m64.deinit(gpa);
    var inst32 = try vm.Instance.init(gpa, &m32);
    defer inst32.deinit();
    var inst64 = try vm.Instance.init(gpa, &m64);
    defer inst64.deinit();
    for ([_][2]u32{ .{ snan, 0x7FE0_0001 }, .{ neg_inf, neg_inf }, .{ inf, inf }, .{ neg_zero, neg_zero }, .{ nan, nan } }) |c| {
        const got = (try inst32.call("f", &.{.{ .i32 = @bitCast(c[0]) }})).?.i32;
        try std.testing.expectEqual(c[1], @as(u32, @bitCast(got)));
    }
    const got = (try inst64.call("f", &.{.{ .i64 = 0x7FF4_0000_0000_0001 }})).?.i64;
    try std.testing.expectEqual(@as(i64, 0x7FFC_0000_0000_0001), got);
}

fn run3(op: vm.SimdOp, a: Lanes, b: Lanes, c: Lanes) !Lanes {
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(gpa);
    try body.appendSlice(gpa, &.{
        0x41, 48,
        0x41, 0,  0xFD, 0x00, 0, 0,
        0x41, 16, 0xFD, 0x00, 0, 0,
        0x41, 32, 0xFD, 0x00, 0, 0,
    });
    const code = @intFromEnum(op);
    try body.append(gpa, 0xFD);
    if (code < 0x80) try body.append(gpa, code) else try body.appendSlice(gpa, &.{ code, 0x01 });
    try body.appendSlice(gpa, &.{ 0xFD, 0x0B, 0, 0 });

    const bytes = try makeSingleFuncWasm(&.{}, &.{}, &.{}, body.items, 1);
    defer gpa.free(bytes);
    var mod = try vm.Module.parse(gpa, bytes);
    defer mod.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), try mod.countSimd("f", op));
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();
    const mem = inst.memorySlice();
    for (0..4) |k| {
        std.mem.writeInt(u32, mem[k * 4 ..][0..4], a[k], .little);
        std.mem.writeInt(u32, mem[16 + k * 4 ..][0..4], b[k], .little);
        std.mem.writeInt(u32, mem[32 + k * 4 ..][0..4], c[k], .little);
    }
    _ = try inst.call("f", &.{});
    var out: Lanes = undefined;
    for (&out, 0..) |*lane, k| lane.* = std.mem.readInt(u32, mem[48 + k * 4 ..][0..4], .little);
    return out;
}

test "f32x4 comparisons honor IEEE-754 signed zero, infinities, and NaN" {
    const all: u32 = 0xFFFF_FFFF;
    const a: Lanes = .{ neg_zero, f(-2.5), f(3.0), nan };
    const b: Lanes = .{ 0, f(1.0), f(3.0), f(3.0) };
    const Row = struct { vm.SimdOp, Lanes };
    for ([_]Row{
        .{ .f32x4_eq, .{ all, 0, all, 0 } },
        .{ .f32x4_ne, .{ 0, all, 0, all } },
        .{ .f32x4_lt, .{ 0, all, 0, 0 } },
        .{ .f32x4_gt, .{ 0, 0, 0, 0 } },
        .{ .f32x4_le, .{ all, all, all, 0 } },
        .{ .f32x4_ge, .{ all, 0, all, 0 } },
    }) |row| try std.testing.expectEqual(row[1], try run(row[0], a, b, null));

    const special_a: Lanes = .{ inf, neg_inf, snan, nan };
    const special_b: Lanes = .{ f(1e30), f(-1e30), snan, nan };
    try std.testing.expectEqual(Lanes{ 0, 0, 0, 0 }, try run(.f32x4_eq, special_a, special_b, null));
    try std.testing.expectEqual(Lanes{ all, all, all, all }, try run(.f32x4_ne, special_a, special_b, null));
    try std.testing.expectEqual(Lanes{ 0, all, 0, 0 }, try run(.f32x4_lt, special_a, special_b, null));
    try std.testing.expectEqual(Lanes{ all, 0, 0, 0 }, try run(.f32x4_gt, special_a, special_b, null));
    try std.testing.expectEqual(Lanes{ 0, all, 0, 0 }, try run(.f32x4_le, special_a, special_b, null));
    try std.testing.expectEqual(Lanes{ all, 0, 0, 0 }, try run(.f32x4_ge, special_a, special_b, null));
}

test "v128.bitselect selects bits from v1 where mask=1 and v2 where mask=0" {
    const v1: Lanes = .{ 0xAAAA_AAAA, 0x1234_5678, 0xFFFF_0000, 0x8000_0000 };
    const v2: Lanes = .{ 0x5555_5555, 0x8765_4321, 0x0000_FFFF, 0x3F80_0000 };
    const mask: Lanes = .{ 0xFFFF_FFFF, 0x0000_0000, 0xF0F0_0F0F, 0x8000_0000 };
    try std.testing.expectEqual(
        Lanes{ 0xAAAA_AAAA, 0x8765_4321, 0xF0F0_F0F0, 0xBF80_0000 },
        try run3(.v128_bitselect, v1, v2, mask),
    );
}
