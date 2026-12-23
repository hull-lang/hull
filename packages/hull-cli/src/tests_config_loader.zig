//! Unit tests for strict `.config.hull` parsing (`config_loader.zig`, Finding #39).

const std = @import("std");
const sys = @import("hull_sys");
const verify_mod = @import("hull_verify");
const cl = @import("config_loader.zig");
const ml = @import("module_loader.zig");
const cmd_wgsl = @import("cmd_wgsl.zig");

test "parseConfig resolves relative packages and typed sections" {
    const gpa = std.testing.allocator;
    const src =
        \\// workspace config
        \\config {
        \\  packages { "hull-3d": "../hull-3d", "hull-charts": "../hull-charts" }
        \\  a11y { contrast: "aa", min_font_px: 12, min_tap_px: 24, focus_ring: "error" }
        \\  motion { gpu_only: true, max_duration_ms: 250 }
        \\  budget { cold_bytes: 48KB, hull_bytes: 2MB, max_dom_nodes: 256, max_dirty_ops: 16 }
        \\  lint { max_file_lines: 350 }
        \\  tune { enabled: false, budget_ms: 1200 }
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
    try std.testing.expectEqual(@as(u32, 350), cfg.lint.max_file_lines);
    try std.testing.expectEqual(@as(u32, 350), cfg.toVerifyOptions().max_file_lines);
    try std.testing.expect(!cfg.tune.enabled);
    try std.testing.expectEqual(@as(u32, 1200), cfg.tune.budget_ms);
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
        "config { lint { max_file_lines: -1 } }",
        "config { lint { max_file_lines: nope } }",
        "config { lint { max_file_lines: 999999999999 } }",
        "config { lint { bogus: 100 } }",
        "config { tune { enabled: maybe } }",
        "config { tune { budget_ms: 0 } }",
        "config { tune { budget_ms: 30001 } }",
        "config { tune { budget_ms: -5 } }",
        "config { tune { bogus: 100 } }",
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

test "parseConfig supports [layers] and layers {} definitions with allow, deny_libs, data_only and rejects bad layer configs" {
    const gpa = std.testing.allocator;
    const src =
        \\config {
        \\  layers {
        \\    layer core { dir: "core", allow: ["core"], deny_libs: ["libs/hull-3d", "libs/hull-physics"] }
        \\    layer parts { dir: "parts", allow: ["core", "parts"] }
        \\    layer content { dir: "games/*/content", allow: ["core", "parts"], data_only: true }
        \\    layer games { dir: "games/*", allow: ["core", "parts", "self"], deny_libs: ["libs/hull-3d", "libs/hull-physics"] }
        \\  }
        \\}
    ;
    var cfg = try cl.parseConfig(gpa, src, "/ws/studio");
    defer cfg.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 4), cfg.layers.items.len);
    try std.testing.expectEqualStrings("core", cfg.layers.items[0].name);
    try std.testing.expectEqualStrings("core", cfg.layers.items[0].dir);
    try std.testing.expectEqual(@as(usize, 1), cfg.layers.items[0].allow.len);
    try std.testing.expectEqual(@as(usize, 2), cfg.layers.items[0].deny_libs.len);
    try std.testing.expectEqualStrings("libs/hull-3d", cfg.layers.items[0].deny_libs[0]);
    try std.testing.expect(!cfg.layers.items[0].data_only);

    try std.testing.expectEqualStrings("content", cfg.layers.items[2].name);
    try std.testing.expectEqualStrings("games/*/content", cfg.layers.items[2].dir);
    try std.testing.expect(cfg.layers.items[2].data_only);

    try std.testing.expectEqualStrings("games", cfg.layers.items[3].name);
    try std.testing.expectEqualStrings("self", cfg.layers.items[3].allow[2]);

    // Also accept `[layers]` header + top-level `layer ...` syntax (unwrapped)
    const bracket_src =
        \\[layers]
        \\layer core { dir: "core", allow: ["core"] }
        \\layer parts { dir: "parts", allow: ["core", "parts"] }
    ;
    var cfg2 = try cl.parseConfig(gpa, bracket_src, "/ws/studio");
    defer cfg2.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), cfg2.layers.items.len);
    try std.testing.expectEqualStrings("parts", cfg2.layers.items[1].name);

    // Invalid layer definitions must fail closed with error.InvalidConfig
    const bad_layers = [_][]const u8{
        "config { layers { layer core { allow: [\"core\"] } } }", // missing dir
        "config { layers { layer core { dir: \"core\", bogus: true } } }", // unknown key
        "config { layers { layer core { dir: \"core\", data_only: maybe } } }", // bad bool
        "config { layers { layer core { dir: \"core\", allow: \"core\" } } }", // non-array
        "config { layers { layer core { dir: \"core\", allow: [\"core\" } } }", // unclosed [
        "config { layers { layer core { dir: \"core\" }\n layer core { dir: \"core2\" } } }", // duplicate
        "[unknown]\nlayer core { dir: \"core\" }",
        "config { packages { \"self\": \"../ext\" } }", // reserved package name
        "config { layers { layer self { dir: \"self\" } } }", // reserved layer name
        "config { packages { \"core\": \"../ext\" } layers { layer core { dir: \"core\" } } }", // namespace collision
    };
    for (bad_layers) |bad| {
        var ei: cl.ConfigErrorInfo = .{};
        defer ei.deinit(gpa);
        try std.testing.expectError(error.InvalidConfig, cl.parseConfigWithError(gpa, bad, "/ws", ".config.hull", &ei));
        try std.testing.expect(ei.message != null and ei.message.?.len > 0);
    }
}

test "scoped packages and fail-closed deny_libs (subpath, alias, nested package) in layers and WGSL" {
    const io, const gpa, const root = .{ std.testing.io, std.testing.allocator, ".hull/test-layers-deny-hardened" };
    sys.deleteTreeBestEffort(io, root);
    defer sys.deleteTreeBestEffort(io, root);
    try sys.ensureDir(io, root ++ "/ext-engine/core");
    try sys.ensureDir(io, root ++ "/ext-engine/gpu");
    try sys.ensureDir(io, root ++ "/game/sim");

    try sys.writeFile(io, root ++ "/ext-engine/core/slab.hull", "hull CoreSlab { tick: u32 }\n");
    try sys.writeFile(io, root ++ "/ext-engine/gpu/pass.hull", "hull GpuPass { n: u32 }\n");
    try sys.writeFile(io, root ++ "/game/.config.hull",
        \\config {
        \\  packages {
        \\    "a-alias": "../ext-engine"
        \\    "@acme/engine": "../ext-engine"
        \\    "nested-gpu": "../ext-engine/gpu"
        \\  }
        \\  layers {
        \\    layer sim {
        \\      dir: "sim",
        \\      allow: ["@acme/engine", "a-alias", "nested-gpu", "self"],
        \\      deny_libs: ["@acme/engine/gpu"]
        \\    }
        \\  }
        \\}
    );

    // 1. Positive: scoped package allowed subpath works in .hull and WGSL @hull-structs.
    try sys.writeFile(io, root ++ "/game/sim/ok.hull", "use \"@acme/engine/core/slab\"\nhull Ok { x: u32 }\n");
    var ok_l = try ml.loadLinkedSource(io, gpa, root ++ "/game/sim/ok.hull", null);
    defer ok_l.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), ok_l.module_count);

    try sys.writeFile(io, root ++ "/game/sim/ok.wgsl", "// @hull-structs \"@acme/engine/core/slab.hull\"\n@compute @workgroup_size(1) fn main() {}\n");
    var aw_ok: std.Io.Writer.Allocating = .init(gpa);
    defer aw_ok.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", root ++ "/game/sim/ok.wgsl" }, &aw_ok.writer, null));

    // 2. Negative: package subpath deny blocks direct scoped subpath, alias subpath, AND nested package!
    const denied_imports = [_][]const u8{
        "use \"@acme/engine/gpu/pass\"\nhull D1 { x: u32 }\n",
        "use \"a-alias/gpu/pass\"\nhull D2 { x: u32 }\n",
        "use \"nested-gpu/pass\"\nhull D3 { x: u32 }\n",
    };
    for (denied_imports, 0..) |src, idx| {
        const p = try std.fmt.allocPrint(gpa, "{s}/game/sim/deny_{d}.hull", .{ root, idx });
        defer gpa.free(p);
        try sys.writeFile(io, p, src);
        var ei: ml.LoadErrorInfo = .{};
        defer ei.deinit(gpa);
        try std.testing.expectError(error.LayerDenyLibViolation, ml.loadLinkedSource(io, gpa, p, &ei));
        try std.testing.expectEqualStrings("E_LAYER_DENY_LIB", ei.code.?);
    }

    // 3. Negative: denying whole package via second alias blocks imports through first alias too.
    try sys.writeFile(io, root ++ "/game/.config.hull",
        \\config {
        \\  packages {
        \\    "a-alias": "../ext-engine"
        \\    "@acme/engine": "../ext-engine"
        \\  }
        \\  layers {
        \\    layer sim { dir: "sim", allow: ["a-alias", "self"], deny_libs: ["@acme/engine"] }
        \\  }
        \\}
    );
    try sys.writeFile(io, root ++ "/game/sim/deny_alias.hull", "use \"a-alias/core/slab\"\nhull D4 { x: u32 }\n");
    var ei_al: ml.LoadErrorInfo = .{};
    defer ei_al.deinit(gpa);
    try std.testing.expectError(error.LayerDenyLibViolation, ml.loadLinkedSource(io, gpa, root ++ "/game/sim/deny_alias.hull", &ei_al));
    try std.testing.expectEqualStrings("E_LAYER_DENY_LIB", ei_al.code.?);
}
