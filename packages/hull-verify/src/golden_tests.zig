//! Golden example, custom option, and fuzz tests for `hull-verify`.

const std = @import("std");
const syntax = @import("hull_syntax");
const root = @import("root.zig");
const spec_check = root.spec_check;

fn verifyGoldenFile(gpa: std.mem.Allocator, rel_path: []const u8) !root.VerifyReport {
    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, rel_path, gpa, .limited(1024 * 1024));
    defer gpa.free(src);

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var report = try root.verify(gpa, src, &unit);
    errdefer report.deinit(gpa);
    if (report.diagnostics.items.len != 0) {
        for (report.diagnostics.items) |d| {
            std.debug.print("unexpected diag in {s}: [{s}] L{d}:{d} {s} ({s})\n", .{
                rel_path,
                d.code,
                d.line,
                d.col,
                d.message,
                d.counterexample,
            });
        }
    }
    try std.testing.expectEqual(@as(usize, 0), report.diagnostics.items.len);
    return report;
}

test "golden example: counter.hull verifies with 0 errors" {
    const gpa = std.testing.allocator;
    var report = try verifyGoldenFile(gpa, "tests/fixtures/counter.hull");
    defer report.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), report.slabs.items.len);
    try std.testing.expect(report.total_hull_bytes > 0);
    try std.testing.expect(report.total_hull_bytes <= 64);
}

test "golden example: task_board.hull verifies with 0 errors" {
    const gpa = std.testing.allocator;
    var report = try verifyGoldenFile(gpa, "tests/fixtures/task_board.hull");
    defer report.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), report.slabs.items.len);
    try std.testing.expectEqual(@as(u32, 1024), report.slabs.items[0].capacity);
    try std.testing.expect(report.total_hull_bytes <= 96 * 1024);
}

test "golden example: platform_dom.hull verifies with 0 errors" {
    const gpa = std.testing.allocator;
    var report = try verifyGoldenFile(gpa, "tests/fixtures/platform_dom.hull");
    defer report.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 0), report.slabs.items.len);
    try std.testing.expectEqual(@as(u64, 0), report.total_hull_bytes);
}

test "golden example: styled_controls.hull verifies with 0 errors including WCAG AA contrast" {
    const gpa = std.testing.allocator;
    var report = try verifyGoldenFile(gpa, "tests/fixtures/styled_controls.hull");
    defer report.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), report.slabs.items.len);
    try std.testing.expect(report.total_hull_bytes <= 128);
}

test "golden example: telemetry_ring.hull verifies with 0 errors" {
    const gpa = std.testing.allocator;
    var report = try verifyGoldenFile(gpa, "tests/fixtures/telemetry_ring.hull");
    defer report.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 2), report.slabs.items.len);
    try std.testing.expectEqual(@as(u64, 4), report.slabs.items[0].header.policy_bytes); // ring write_head
    try std.testing.expectEqual(@as(u64, 4 * 256 + 4), report.slabs.items[1].header.policy_bytes); // lru
    try std.testing.expect(report.total_hull_bytes <= 5 * 1024 * 1024);
}

test "verifyWithOptions: custom target matrix & response headers catch platform_dom gaps" {
    const gpa = std.testing.allocator;
    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/platform_dom.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(src);

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);

    const old_safari = [_]spec_check.TargetEnv{
        .{ .browser = .safari, .version = 14 },
    };
    const partial_headers = [_]spec_check.HeaderPair{
        .{ .name = "Cross-Origin-Opener-Policy", .value = "same-origin" },
    };

    var report = try root.verifyWithOptions(gpa, src, &unit, .{
        .spec = .{
            .targets = &old_safari,
            .response_headers = &partial_headers,
        },
    });
    defer report.deinit(gpa);

    try std.testing.expect(report.hasCode("E_PLATFORM_UNSUPPORTED"));
    try std.testing.expect(report.hasCode("E_HEADER_PRECONDITION"));
}

test "hull-verify fuzz: verifier never panics or leaks on arbitrary bytes" {
    try std.testing.fuzz({}, fuzzVerify, .{});
}

fn fuzzVerify(_: void, smith: *std.testing.Smith) !void {
    const gpa = std.testing.allocator;
    var buf: [256]u8 = undefined;
    const len = smith.valueRangeAtMost(u16, 0, buf.len);
    const slice = buf[0..len];
    smith.bytes(slice);

    var unit = try syntax.parseUnit(gpa, slice);
    defer unit.deinit(gpa);

    var report = try root.verify(gpa, slice, &unit);
    defer report.deinit(gpa);
}
