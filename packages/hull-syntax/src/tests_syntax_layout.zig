//! Unit tests for `@layout(soa)` and `@layout(aosoa4)` attribute parsing and diagnostics.

const std = @import("std");
const syntax = @import("root.zig");
const ast = syntax.ast;

test "parses @layout(aosoa4) and @layout(soa) on hull declarations with modifiers" {
    const gpa = std.testing.allocator;
    const src =
        \\@layout(aosoa4)
        \\hull Particles[1024] {
        \\  x: [1024]f32
        \\  y: [1024]f32
        \\}
        \\@layout(soa) hull DefaultTable[16] {
        \\  x: [16]f32
        \\}
        \\pub @layout(aosoa4) @ephemeral hull Scratch[64] {
        \\  a: [64]f32
        \\}
        \\@ephemeral @layout(aosoa4) pub hull Scratch2[32] {
        \\  b: [32]i32
        \\}
        \\hull Plain[16] {
        \\  x: [16]f32
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 5), unit.parse.decls.len);
    const layouts = unit.parse.decls.items(.layout_kind);
    try std.testing.expectEqual(ast.LayoutKind.aosoa4, layouts[0]);
    try std.testing.expectEqual(ast.LayoutKind.soa, layouts[1]);
    try std.testing.expectEqual(ast.LayoutKind.aosoa4, layouts[2]);
    try std.testing.expect(unit.parse.decls.items(.is_pub)[2]);
    try std.testing.expect(unit.parse.decls.items(.is_ephemeral)[2]);
    try std.testing.expectEqual(ast.LayoutKind.aosoa4, layouts[3]);
    try std.testing.expect(unit.parse.decls.items(.is_pub)[3]);
    try std.testing.expect(unit.parse.decls.items(.is_ephemeral)[3]);
    try std.testing.expectEqual(ast.LayoutKind.soa, layouts[4]);
}

test "negative oracles: E_LAYOUT_SYNTAX on unknown name, missing args, duplicate, dangling, and non-hull" {
    const gpa = std.testing.allocator;
    const bad_cases = [_][]const u8{
        "@layout(aos) hull T[16] { x: [16]f32 }",
        "@layout() hull T[16] { x: [16]f32 }",
        "@layout hull T[16] { x: [16]f32 }",
        "@layout(123) hull T[16] { x: [16]f32 }",
        "@layout(aosoa4, extra) hull T[16] { x: [16]f32 }",
        "@layout(aosoa4 hull T[16] { x: [16]f32 }",
        "@layout(soa) @layout(aosoa4) hull T[16] { x: [16]f32 }",
        "@layout(aosoa4) action step() { let x = 1 }",
        "@layout(aosoa4) fn helper() -> i32 { return 1 }",
        "@layout(aosoa4) enum Mode { A, B }",
        "@layout(aosoa4)",
    };
    for (bad_cases) |src| {
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        try std.testing.expect(unit.parse.diagnostics.items.len > 0);
        try std.testing.expectEqualStrings("E_LAYOUT_SYNTAX", unit.parse.diagnostics.items[0].code);
        try std.testing.expect(unit.parse.diagnostics.items[0].tip.len > 0);
    }
}
