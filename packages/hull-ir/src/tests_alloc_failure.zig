//! Fails each allocation of `lower` and `view_plan.plan` in turn. Each failure
//! must return OutOfMemory and free all that was allocated before it.

const std = @import("std");
const syntax = @import("hull_syntax");
const root = @import("root.zig");

const SOURCE =
    \\hull Items[8, ring] { id: u32, val: f32 }
    \\wire Api { get fetch "/items" (limit: u16) -> [8]Items @idempotent }
    \\query AllItems(org: u32) from Api.fetch -> Items { key_by: id, @stale(15s) }
    \\action bump(m: mut Items, a: u16) effects pure { m.id[a] = m.id[a] + 1 }
    \\view Shell(m: Items) { @dom Stack(role: Main) { Outlet() } }
    \\view Home(m: Items) { @dom Stack(dir: Col) { Text(label: "Home") } }
    \\route "/" { view: Home }
;

fn lowerOnce(gpa: std.mem.Allocator, unit: *const syntax.ParsedUnit) !void {
    var ir = try root.lower(gpa, SOURCE, unit);
    ir.deinit(gpa);
}

fn planOnce(gpa: std.mem.Allocator, ir: *const root.IrModule) !void {
    var plan = try root.view_plan.plan(gpa, &ir.views, ir.routes.items);
    plan.deinit(gpa);
}

test "lower and view_plan free tables, wires, queries, actions and shell entries on each allocation failure" {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, SOURCE);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    try std.testing.checkAllAllocationFailures(gpa, lowerOnce, .{&unit});

    var ir = try root.lower(gpa, SOURCE, &unit);
    defer ir.deinit(gpa);
    try std.testing.checkAllAllocationFailures(gpa, planOnce, .{&ir});
}
