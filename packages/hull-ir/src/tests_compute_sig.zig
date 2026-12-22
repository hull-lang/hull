//! Tests for `compute_sig.zig`: guard-table selection, write detection, and atomic columns.

const std = @import("std");
const syntax = @import("hull_syntax");
const compute_sig = @import("compute_sig.zig");

const TestTable = struct { name: []const u8 };
const test_tables = [_]TestTable{ .{ .name = "Params" }, .{ .name = "Bodies" }, .{ .name = "Grid" } };

fn expectPrimary(expected: ?[]const u8, src: []const u8) !void {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    const tables: []const TestTable = &test_tables;
    const got = compute_sig.primaryTable(tables, src, &unit, 0);
    if (expected) |name| {
        try std.testing.expectEqualStrings(name, tables[got orelse return error.NoPrimaryTable].name);
    } else {
        try std.testing.expectEqual(@as(?usize, null), got);
    }
}

test "primaryTable prefers the first written table across parameters and direct references" {
    try expectPrimary("Bodies", "@compute fn k(i: u32, p: Params, b: mut Bodies) { b.x[i] = p.dt }");
    try expectPrimary("Params", "@compute fn k(i: u32, p: Params, b: Bodies) { let _v = b.x[i] * p.dt }");
    try expectPrimary("Bodies", "@compute fn k(i: u32) { Bodies.x[i] = Params.dt }");
    try expectPrimary("Bodies", "@compute fn k(i: u32) { let d = Params.dt\n Bodies.x[i] = d }");
    try expectPrimary("Bodies", "@compute fn k(i: u32, p: Params) { Bodies.x[i] = p.dt }");
    try expectPrimary("Params", "@compute fn k(i: u32) { let _v = Params.dt + Bodies.x[i] }");
    try expectPrimary(null, "@compute fn k(i: u32) { let _v = i }");
}

test "directRefs reports every compound assignment as a write and skips parameter aliases" {
    const gpa = std.testing.allocator;
    const tables: []const TestTable = &test_tables;
    const ops = [_][]const u8{ "=", "+=", "-=", "*=", "/=", "^=", "|=", "&=", "<<=", ">>=" };
    for (ops) |op| {
        const src = try std.fmt.allocPrint(gpa, "@compute fn k(i: u32) {{ Bodies.pos[Grid.id[i]].x {s} 2 }}", .{op});
        defer gpa.free(src);
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        var it = compute_sig.directRefs(tables, src, &unit, 0);
        const bodies = it.next() orelse return error.MissingRef;
        try std.testing.expectEqualStrings("Bodies", tables[bodies.table_idx].name);
        try std.testing.expect(bodies.is_write);
        const grid = it.next() orelse return error.MissingRef;
        try std.testing.expectEqualStrings("Grid", tables[grid.table_idx].name);
        try std.testing.expect(!grid.is_write);
        try std.testing.expectEqual(@as(?compute_sig.DirectRef, null), it.next());
    }

    const aliased = "@compute fn k(i: u32, Grid: mut Bodies) { Grid.x[i] = 1.0 }";
    var unit = try syntax.parseUnit(gpa, aliased);
    defer unit.deinit(gpa);
    var it = compute_sig.directRefs(tables, aliased, &unit, 0);
    try std.testing.expectEqual(@as(?compute_sig.DirectRef, null), it.next());
}

test "guardTable covers 1D kernels only" {
    const gpa = std.testing.allocator;
    const tables: []const TestTable = &test_tables;
    const cases = [_]struct { src: []const u8, total: usize, guard: ?usize }{
        .{ .src = "@compute fn k(i: u32, b: mut Bodies) {}", .total = 1, .guard = 1 },
        .{ .src = "@compute(8, 8) fn k(x: u32, y: u32, b: mut Bodies) {}", .total = 2, .guard = null },
        .{ .src = "@compute(4, 4, 4) fn k(x: u32, y: u32, z: u32, b: mut Bodies) {}", .total = 3, .guard = null },
        .{ .src = "@compute fn k(a: u32, b: u32, c: u32, d: u32) {}", .total = 4, .guard = null },
    };
    for (cases) |c| {
        var unit = try syntax.parseUnit(gpa, c.src);
        defer unit.deinit(gpa);
        const gids = compute_sig.gidParams(c.src, &unit, 0);
        try std.testing.expectEqual(c.total, gids.total);
        try std.testing.expectEqual(@min(c.total, 3), gids.slice().len);
        try std.testing.expectEqual(c.guard, compute_sig.guardTable(tables, c.src, &unit, 0));
    }
}

test "atomic_add targets are writes and mark their column through a parameter alias" {
    const gpa = std.testing.allocator;
    const src =
        \\@compute fn k(i: u32, b: mut Bodies) {
        \\  let old = atomic_add(b.hits[i], Params.step[i])
        \\  atomic_add(Grid.count[0], 1)
        \\}
        \\action cpu(p: mut Params) { p.step[0] = 1 }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expect(compute_sig.isAtomicColumn(src, &unit, "Bodies", "hits"));
    try std.testing.expect(compute_sig.isAtomicColumn(src, &unit, "Grid", "count"));
    try std.testing.expect(!compute_sig.isAtomicColumn(src, &unit, "Params", "step"));
    try std.testing.expect(!compute_sig.isAtomicColumn(src, &unit, "Bodies", "count"));

    const tables: []const TestTable = &test_tables;
    var it = compute_sig.directRefs(tables, src, &unit, 0);
    try std.testing.expect(!it.next().?.is_write);
    try std.testing.expect(it.next().?.is_write);
}
