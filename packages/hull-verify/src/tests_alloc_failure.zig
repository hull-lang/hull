//! Fails each allocation of `verify` in turn. Each failure must return
//! OutOfMemory and free all that was allocated before it, one time only.

const std = @import("std");
const syntax = @import("hull_syntax");
const root = @import("root.zig");

const SOURCE =
    \\theme Ink { bg: #101418, fg: #f4f6f8 }
    \\view Home() uses Ink { @dom Stack(role: Main, bg: Ink.bg) { Text(value: "Hi") } }
    \\route "/" { view: Home }
    \\route "/" { view: Home }
;

fn verifyOnce(gpa: std.mem.Allocator, unit: *const syntax.ParsedUnit) !void {
    var rep = try root.verify(gpa, SOURCE, unit);
    rep.deinit(gpa);
}

test "verify frees theme tokens and route paths one time on each allocation failure" {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, SOURCE);
    defer unit.deinit(gpa);
    try std.testing.checkAllAllocationFailures(gpa, verifyOnce, .{&unit});
}
