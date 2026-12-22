//! Fails each allocation of the inline-test simulator in turn. Each failure must
//! free all that was allocated before it.

const std = @import("std");
const syntax = @import("hull_syntax");
const root = @import("root.zig");

const SOURCE =
    \\hull Alerts[8, ring] { code: [8]u16, severity: [8]u8 }
    \\test "ring" { let alerts = Alerts {}, let first = insert(alerts), assert alive(alerts, first) }
;

test "runInlineTests frees a new slab when the slab list cannot grow" {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, SOURCE);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), (try root.runInlineTests(gpa, SOURCE, &unit)).passed);

    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_index });
        _ = root.runInlineTests(failing.allocator(), SOURCE, &unit) catch {};
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) break;
    }
}
