//! Unit tests for compile-time reverse-mode AD (`diff_tape.zig` + `diff_synth.zig`).

const std = @import("std");
const syntax = @import("hull_syntax");
const diff_synth = @import("diff_synth.zig");

test "expandDiffSource no-ops cleanly with zero allocs when @diff absent" {
    const gpa = std.testing.allocator;
    const src = "pub @shared fn sq(x: f32) -> f32 {\n  return x * x\n}\n";
    const res = try diff_synth.expandDiffSource(gpa, src, null);
    try std.testing.expectEqual(@as(?[]u8, null), res.source);
    try std.testing.expectEqual(@as(u32, 0), res.count);
}

test "expandDiffSource synthesizes 1..4 param f32/Vec2/Vec3/Vec4 gradients and parses cleanly" {
    const gpa = std.testing.allocator;
    const src =
        \\pub @shared @diff fn f1(x: f32) -> f32 {
        \\  return tanh(x * 0.5)
        \\}
        \\pub @shared @diff fn f2(x: f32, y: f32, seed: u32) -> f32 {
        \\  let a = sin(x) + cos(y)
        \\  return a * a * 0.5
        \\}
        \\@shared @diff fn f3(x: f32, y: f32, z: f32) -> f32 {
        \\  return sqrt(x * x + y * y + z * z + 0.0001)
        \\}
        \\pub @shared @diff fn f4(a: f32, b: f32, c: f32, d: f32) -> f32 {
        \\  return mix(a, b, clamp(c, 0.0, 1.0)) + select(0.0, d * d, d > 0.0)
        \\}
        \\
    ;
    var err: diff_synth.DiffError = .{};
    const res = try diff_synth.expandDiffSource(gpa, src, &err);
    defer if (res.source) |s| gpa.free(s);
    try std.testing.expectEqual(@as(u32, 4), res.count);
    const out = res.source.?;

    try std.testing.expect(std.mem.indexOf(u8, out, "pub @shared fn grad_f1(x: f32) -> f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "pub @shared fn grad_f2(x: f32, y: f32, seed: u32, wrt: u32) -> f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "pub @shared fn grad_vec_f2(x: f32, y: f32, seed: u32) -> Vec2") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "@shared fn grad_f3(x: f32, y: f32, z: f32, wrt: u32) -> f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "@shared fn grad_vec_f3(x: f32, y: f32, z: f32) -> Vec3") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "pub @shared fn grad_f4(a: f32, b: f32, c: f32, d: f32, wrt: u32) -> f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "pub @shared fn grad_vec_f4(a: f32, b: f32, c: f32, d: f32) -> Vec4") != null);

    // Synthesized source must parse with zero syntax diagnostics (4 orig + 4 grad + 3 grad_vec = 11)
    var unit = try syntax.parseUnit(gpa, out);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 11), unit.parse.decls.len);
}

test "expandDiffSource supports 5+ f32 params via wrt: u32 selector" {
    const gpa = std.testing.allocator;
    const src =
        \\pub @shared @diff fn mlp5(x0: f32, x1: f32, x2: f32, x3: f32, x4: f32) -> f32 {
        \\  return x0 * x1 + x2 * x3 + exp(x4)
        \\}
        \\
    ;
    const res = try diff_synth.expandDiffSource(gpa, src, null);
    defer if (res.source) |s| gpa.free(s);
    try std.testing.expectEqual(@as(u32, 1), res.count);
    const out = res.source.?;
    try std.testing.expect(std.mem.indexOf(u8, out, "pub @shared fn grad_mlp5(x0: f32, x1: f32, x2: f32, x3: f32, x4: f32, wrt: u32) -> f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "wrt == 4") != null);

    var unit = try syntax.parseUnit(gpa, out);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
}

test "expandDiffSource fails closed on non-f32 return, let mut, zero f32 params, and collision" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { src: []const u8, code: []const u8 }{
        .{ .src = "@shared @diff fn bad_ret(x: f32) -> Vec2 {\n  return Vec2(x, x)\n}\n", .code = "E_DIFF_UNSUPPORTED_RET" },
        .{ .src = "@shared @diff fn bad_mut(x: f32) -> f32 {\n  let mut a = x\n  return a\n}\n", .code = "E_DIFF_UNSUPPORTED_CONSTRUCT" },
        .{ .src = "@shared @diff fn bad_noparam(n: u32) -> f32 {\n  return 1.0\n}\n", .code = "E_DIFF_NO_F32_PARAM" },
        .{ .src = "@shared @diff fn foo(x: f32) -> f32 {\n  return x * x\n}\n@shared fn grad_foo(x: f32) -> f32 {\n  return 2.0 * x\n}\n", .code = "E_DIFF_NAME_COLLISION" },
        .{ .src = "@shared @diff fn bad_call(x: f32) -> f32 {\n  return mystery(x)\n}\n", .code = "E_DIFF_UNSUPPORTED_CALL" },
    };
    for (cases) |tc| {
        var err: diff_synth.DiffError = .{};
        try std.testing.expectError(error.DiffCompileFailed, diff_synth.expandDiffSource(gpa, tc.src, &err));
        try std.testing.expectEqualStrings(tc.code, err.code);
    }
}
