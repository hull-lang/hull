//! Unit tests for strict `.config.hull` parsing (`config_loader.zig`, Finding #39).

const std = @import("std");
const sys = @import("hull_sys");
const verify_mod = @import("hull_verify");
const cl = @import("config_loader.zig");

test "parseConfig resolves relative packages and typed sections" {
    const gpa = std.testing.allocator;
    const src =
        \\// workspace config
        \\config {
        \\  packages { "hull-3d": "../hull-3d", "hull-charts": "../hull-charts" }
        \\  a11y { contrast: "aa", min_font_px: 12, min_tap_px: 24, focus_ring: "error" }
        \\  motion { gpu_only: true, max_duration_ms: 250 }
        \\  budget { cold_bytes: 48KB, hull_bytes: 2MB, max_dom_nodes: 256, max_dirty_ops: 16 }
        \\  strict: true
        \\}
    ;
    var cfg = try cl.parseConfig(gpa, src, "/ws/slab-lang");
    defer cfg.deinit(gpa);
    try std.testing.expectEqualStrings("/ws/hull-3d", cfg.packages.get("hull-3d").?);
    try std.testing.expectEqualStrings("/ws/hull-charts", cfg.packages.get("hull-charts").?);
    try std.testing.expectEqualStrings("aa", cfg.a11y.contrast.?);
    try std.testing.expectEqualStrings("error", cfg.a11y.focus_ring.?);
    try std.testing.expect(cfg.a11y.min_font_px == 12 and cfg.a11y.min_tap_px == 24 and cfg.strict);
    try std.testing.expect(cfg.motion.gpu_only and cfg.motion.max_duration_ms == 250);
    try std.testing.expect(cfg.budget.cold_bytes == 48 * 1024 and cfg.budget.hull_bytes == 2 * 1024 * 1024 and cfg.budget.max_dom_nodes == 256 and cfg.budget.max_dirty_ops == 16);
}

test "parseConfig strictly rejects unknown keys, bad suffixes, negatives, overflow, and unterminated strings (Finding #39)" {
    const gpa = std.testing.allocator;
    const bad_cases = [_][]const u8{
        "config { unknown_key: true }",
        "config { unknown_sec { a: 1 } }",
        "config { strict_lint: maybe }",
        "config { budget { cold_bytes: 1b } }",
        "config { budget { hull_bytes: nope } }",
        "config { budget { hull_bytes: -16 } }",
        "config { budget { hull_kb: 99999999999999999999999 } }",
        "config { budget { tables: 999999999999 } }",
        "config { budget { bad_budget_key: 10 } }",
        "config { a11y { contrast: \"super_aaa\" } }",
        "config { a11y { min_font_px: -12 } }",
        "config { packages { \"ui\": \"../ui\n } }",
        "config { strict: true",
    };
    for (bad_cases) |src| {
        var err_info: cl.ConfigErrorInfo = .{};
        defer err_info.deinit(gpa);
        try std.testing.expectError(error.InvalidConfig, cl.parseConfigWithError(gpa, src, "/ws", ".config.hull", &err_info));
        try std.testing.expect(err_info.message != null and err_info.message.?.len > 0);
        try std.testing.expect(err_info.line >= 1);
    }
}

test "loadNearestConfig walks upward from nested entry file and maps toVerifyOptions" {
    const io, const gpa, const root = .{ std.testing.io, std.testing.allocator, ".hull/test-cfg-walk" };
    sys.deleteTreeBestEffort(io, root);
    defer sys.deleteTreeBestEffort(io, root);
    try sys.ensureDir(io, root ++ "/app/src/pages");
    try sys.ensureDir(io, root ++ "/pkg-ui");
    try sys.writeFile(io, root ++ "/app/.config.hull", "config {\n  packages { \"pkg-ui\": \"../pkg-ui\" }\n  a11y { contrast: \"aaa\", min_font_px: 14, min_tap_px: 32, focus_ring: \"off\", heading_order: false }\n  motion { gpu_only: false }\n  budget { hull_kb: 16, hull_bytes: 4_096, cold_bytes: 12KB, tables: 4, gpu_canvases: 2, view_nodes: 64, machines: 3 }\n  strict: true\n  strict_lint: false\n}\n");
    try sys.writeFile(io, root ++ "/app/src/pages/home.hull", "hull Home { x: i32 }\n");
    var cfg = try cl.loadNearestConfig(io, gpa, root ++ "/app/src/pages/home.hull");
    defer cfg.deinit(gpa);
    const expected = try sys.realPathAlloc(io, gpa, root ++ "/pkg-ui");
    defer gpa.free(expected);
    try std.testing.expectEqualStrings(expected, cfg.packages.get("pkg-ui").?);
    const opts = cfg.toVerifyOptions();
    try std.testing.expect(cfg.strict and !cfg.strict_lint and !opts.strict_lint and !opts.gpu_only_motion);
    try std.testing.expectEqual(verify_mod.a11y_check.ContrastLevel.aaa, opts.a11y.contrast);
    try std.testing.expectEqual(@as(?u64, 4096), opts.budget.hull_bytes);
    try std.testing.expectEqual(@as(?u64, 12 * 1024), opts.budget.cold_bytes);
    try std.testing.expectEqual(@as(?u32, 4), opts.budget.tables);
}
