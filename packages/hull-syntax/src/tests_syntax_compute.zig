//! Unit tests for `@compute`, `@compute(N)`, and `@compute(workgroup: N)` syntax parsing.

const std = @import("std");
const root = @import("root.zig");
const ast = root.ast;

test "parses @compute, @compute(N), @compute(workgroup: N) with pub and multiline forms" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Bodies[64] { x: [64]f32 }
        \\@compute fn k0(i: u32, b: mut Bodies) { b.x[i] += 1.0 }
        \\@compute(32) fn k1(i: u32, b: mut Bodies) { b.x[i] += 1.0 }
        \\@compute(workgroup: 128)
        \\fn k2(i: u32, b: mut Bodies) { b.x[i] += 1.0 }
        \\pub @compute(256) fn k3(i: u32, b: mut Bodies) { b.x[i] += 1.0 }
        \\@compute(1) pub fn k4(i: u32, b: mut Bodies) { b.x[i] += 1.0 }
    ;
    var unit = try root.parseUnit(gpa, src);
    defer unit.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 6), unit.parse.decls.len);

    const is_comp = unit.parse.decls.items(.is_compute);
    const wg = unit.parse.decls.items(.workgroup_size);
    const pubs = unit.parse.decls.items(.is_pub);

    try std.testing.expect(!is_comp[0]);
    try std.testing.expect(is_comp[1]);
    try std.testing.expectEqual(@as(u32, 64), wg[1]);
    try std.testing.expect(is_comp[2]);
    try std.testing.expectEqual(@as(u32, 32), wg[2]);
    try std.testing.expect(is_comp[3]);
    try std.testing.expectEqual(@as(u32, 128), wg[3]);
    try std.testing.expect(is_comp[4]);
    try std.testing.expect(pubs[4]);
    try std.testing.expectEqual(@as(u32, 256), wg[4]);
    try std.testing.expect(is_comp[5]);
    try std.testing.expect(pubs[5]);
    try std.testing.expectEqual(@as(u32, 1), wg[5]);
}

test "negative oracle: invalid @compute workgroup sizes and invalid targets emit E_SYNTAX_COMPUTE" {
    const gpa = std.testing.allocator;
    const cases = [_][]const u8{
        "@compute(0) fn bad(i: u32) {}",
        "@compute(257) fn bad(i: u32) {}",
        "@compute(workgroup: 0) fn bad(i: u32) {}",
        "@compute(workgroup: 512) fn bad(i: u32) {}",
        "@compute(other: 64) fn bad(i: u32) {}",
        "@compute() fn bad(i: u32) {}",
        "@compute hull Foo { x: f32 }",
        "@compute @shared fn bad(x: f32) -> f32 { return x }",
        "@compute",
    };
    for (cases) |c| {
        var unit = try root.parseUnit(gpa, c);
        defer unit.deinit(gpa);
        try std.testing.expect(unit.parse.diagnostics.items.len > 0);
        try std.testing.expectEqualStrings("E_SYNTAX_COMPUTE", unit.parse.diagnostics.items[0].code);
    }
}
