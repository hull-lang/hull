//! Pass 17g: Per-module maintainability file-size warning (`W_FILE_TOO_LARGE`).
//! Default-on (`max_file_lines = 500`, `0` disables) warning that counts lines per
//! individual `.hull` module (splitting linked bundles on line-start `// @module `
//! markers rather than summing across `use` imports) and skips `node_modules/`.
//! Pure Layer 1 module: imports ONLY `std`, `hull_syntax`, and `layout.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");

const lexer = syntax.lexer;
const DiagSink = layout.DiagSink;

pub const DEFAULT_MAX_FILE_LINES: u32 = 500;
const MODULE_PREFIX = "// @module ";
const DIFF_GEN_PREFIX = "// @hull-diff-generated";

pub fn countSourceLines(slice: []const u8) u32 {
    if (slice.len == 0) return 0;
    var lines: u32 = 0;
    for (slice) |c| {
        if (c == '\n') lines += 1;
    }
    if (slice[slice.len - 1] != '\n') lines += 1;
    return lines;
}

pub fn check(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    max_file_lines: u32,
    entry_is_external: bool,
    external_module_lines: []const u32,
    sink: DiagSink,
) !void {
    if (max_file_lines == 0 or source.len == 0) return;

    const tags = unit.tokens.items(.tag);
    const starts = unit.tokens.items(.start);

    var found_marker = false;
    var cur_path: ?[]const u8 = null;
    var cur_body_start: usize = 0;

    var effective_end: usize = source.len;
    for (tags, 0..) |tag, i| {
        if (tag != .comment) continue;
        const pos: usize = starts[i];
        if (pos > 0 and source[pos - 1] != '\n') continue;
        const tok_end = lexer.tokenEnd(source, .comment, starts[i]);
        const comment = source[pos..tok_end];
        if (std.mem.startsWith(u8, comment, DIFF_GEN_PREFIX)) {
            effective_end = pos;
            break;
        }
        if (!std.mem.startsWith(u8, comment, MODULE_PREFIX)) continue;

        if (!found_marker) {
            if (pos > 0) try checkModuleSlice(gpa, source, 0, pos, null, max_file_lines, entry_is_external, external_module_lines, sink);
            found_marker = true;
        } else {
            try checkModuleSlice(gpa, source, cur_body_start, pos, cur_path, max_file_lines, false, external_module_lines, sink);
        }

        cur_path = std.mem.trim(u8, comment[MODULE_PREFIX.len..], " \t\r");
        cur_body_start = if (tok_end < source.len and source[tok_end] == '\n') tok_end + 1 else tok_end;
    }

    if (!found_marker) {
        try checkModuleSlice(gpa, source, 0, effective_end, null, max_file_lines, entry_is_external, external_module_lines, sink);
    } else {
        try checkModuleSlice(gpa, source, cur_body_start, effective_end, cur_path, max_file_lines, false, external_module_lines, sink);
    }
}

fn checkModuleSlice(
    gpa: std.mem.Allocator,
    source: []const u8,
    body_start: usize,
    body_end: usize,
    mod_path: ?[]const u8,
    max_file_lines: u32,
    entry_is_external: bool,
    external_module_lines: []const u32,
    sink: DiagSink,
) !void {
    if (body_start >= body_end) return;
    if (entry_is_external) return;
    if (mod_path) |p| if (isExternalDepPath(p)) return;
    if (external_module_lines.len > 0) {
        const start_line = lexer.lineCol(source, @intCast(body_start)).line;
        for (external_module_lines) |ext_line| {
            if (ext_line == start_line) return;
        }
    }

    const lines = countSourceLines(source[body_start..body_end]);
    if (lines <= max_file_lines) return;

    const bs: u32 = @intCast(body_start);
    const be: u32 = @intCast(firstLineEnd(source, body_start, body_end));
    const msg = if (mod_path) |p|
        if (p.len > 0)
            try sink.allocPrint(gpa, "module `{s}` has {d} lines, exceeding the {d}-line maintainability limit", .{ p, lines, max_file_lines })
        else
            try sink.allocPrint(gpa, "file has {d} lines, exceeding the {d}-line maintainability limit", .{ lines, max_file_lines })
    else
        try sink.allocPrint(gpa, "file has {d} lines, exceeding the {d}-line maintainability limit", .{ lines, max_file_lines });
    const ce = try sink.allocPrint(gpa, "{d} lines > lint.max_file_lines ({d})", .{ lines, max_file_lines });
    try sink.emit(
        gpa,
        source,
        bs,
        be,
        "W_FILE_TOO_LARGE",
        msg,
        ce,
        "Split tables and enums into `schema.hull` and domain modules via `use \"./schema.hull\"`, or set `lint { max_file_lines: 0 }` in `.config.hull` to disable.",
        null,
    );
}

fn firstLineEnd(source: []const u8, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit and source[i] != '\n' and source[i] != '\r') : (i += 1) {}
    return i;
}

pub fn isExternalDepPath(path: []const u8) bool {
    return std.mem.startsWith(u8, path, "node_modules/") or
        std.mem.startsWith(u8, path, "node_modules\\") or
        std.mem.indexOf(u8, path, "/node_modules/") != null or
        std.mem.indexOf(u8, path, "\\node_modules\\") != null;
}

fn makePaddedHull(gpa: std.mem.Allocator, total_lines: usize, name: []const u8) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    try buf.print(gpa, "hull {s} {{\n  x: u32\n}}\n", .{name});
    var n: usize = 3;
    while (n < total_lines) : (n += 1) {
        try buf.appendSlice(gpa, "// pad\n");
    }
    return buf.toOwnedSlice(gpa);
}

test "lint_file_size: default 500-line threshold, disable=0, custom limit, strict_lint toggle" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");

    const ok_500 = try makePaddedHull(gpa, 500, "ExactLimit");
    defer gpa.free(ok_500);
    var unit_500 = try syntax.parseUnit(gpa, ok_500);
    defer unit_500.deinit(gpa);
    var r500 = try root.verify(gpa, ok_500, &unit_500);
    defer r500.deinit(gpa);
    try std.testing.expect(!r500.hasCode("W_FILE_TOO_LARGE"));
    try std.testing.expectEqual(@as(usize, 0), r500.diagnostics.items.len);

    const over_501 = try makePaddedHull(gpa, 501, "TooLarge");
    defer gpa.free(over_501);
    var unit_501 = try syntax.parseUnit(gpa, over_501);
    defer unit_501.deinit(gpa);
    var r501 = try root.verify(gpa, over_501, &unit_501);
    defer r501.deinit(gpa);
    try std.testing.expect(r501.hasCode("W_FILE_TOO_LARGE"));
    const d = r501.diagnostics.items[0];
    try std.testing.expect(d.isWarning());
    try std.testing.expectEqual(@as(u32, 1), d.line);
    try std.testing.expectEqual(@as(u32, 1), d.col);
    try std.testing.expect(std.mem.indexOf(u8, d.tip, "schema.hull") != null);
    try std.testing.expect(std.mem.indexOf(u8, d.tip, "max_file_lines: 0") != null);

    var r_disabled = try root.verifyWithOptions(gpa, over_501, &unit_501, .{ .max_file_lines = 0 });
    defer r_disabled.deinit(gpa);
    try std.testing.expect(!r_disabled.hasCode("W_FILE_TOO_LARGE"));

    var r_nolint = try root.verifyWithOptions(gpa, over_501, &unit_501, .{ .strict_lint = false });
    defer r_nolint.deinit(gpa);
    try std.testing.expect(!r_nolint.hasCode("W_FILE_TOO_LARGE"));

    const mid_120 = try makePaddedHull(gpa, 120, "MidSize");
    defer gpa.free(mid_120);
    var unit_120 = try syntax.parseUnit(gpa, mid_120);
    defer unit_120.deinit(gpa);
    var r_custom = try root.verifyWithOptions(gpa, mid_120, &unit_120, .{ .max_file_lines = 100 });
    defer r_custom.deinit(gpa);
    try std.testing.expect(r_custom.hasCode("W_FILE_TOO_LARGE"));
}

test "lint_file_size: per-module counting across // @module boundaries, skips node_modules, ignores strings" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");

    // 3 modules x 300 lines = 900 total lines -> 0 warnings!
    var multi_ok: std.ArrayList(u8) = .empty;
    defer multi_ok.deinit(gpa);
    for ([_]struct { path: []const u8, name: []const u8 }{
        .{ .path = "src/a.hull", .name = "ModA" },
        .{ .path = "src/b.hull", .name = "ModB" },
        .{ .path = "src/c.hull", .name = "ModC" },
    }) |m| {
        try multi_ok.print(gpa, "// @module {s}\n", .{m.path});
        const body = try makePaddedHull(gpa, 300, m.name);
        defer gpa.free(body);
        try multi_ok.appendSlice(gpa, body);
    }
    var u_ok = try syntax.parseUnit(gpa, multi_ok.items);
    defer u_ok.deinit(gpa);
    var r_ok = try root.verify(gpa, multi_ok.items, &u_ok);
    defer r_ok.deinit(gpa);
    try std.testing.expect(!r_ok.hasCode("W_FILE_TOO_LARGE"));

    // External node_modules module with 600 lines is skipped, while local 520-line module warns at its line 1.
    var multi_mix: std.ArrayList(u8) = .empty;
    defer multi_mix.deinit(gpa);
    try multi_mix.appendSlice(gpa, "// @module node_modules/ext/big.hull\n");
    const ext_body = try makePaddedHull(gpa, 600, "ExtBig");
    defer gpa.free(ext_body);
    try multi_mix.appendSlice(gpa, ext_body);
    try multi_mix.appendSlice(gpa, "// @module src/big_local.hull\n");
    const local_start_line: u32 = countSourceLines(multi_mix.items) + 1;
    const loc_body = try makePaddedHull(gpa, 520, "LocalBig");
    defer gpa.free(loc_body);
    try multi_mix.appendSlice(gpa, loc_body);

    var u_mix = try syntax.parseUnit(gpa, multi_mix.items);
    defer u_mix.deinit(gpa);
    var r_mix = try root.verify(gpa, multi_mix.items, &u_mix);
    defer r_mix.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), r_mix.diagnostics.items.len);
    const wd = r_mix.diagnostics.items[0];
    try std.testing.expectEqualStrings("W_FILE_TOO_LARGE", wd.code);
    try std.testing.expectEqual(local_start_line, wd.line);
    try std.testing.expect(std.mem.indexOf(u8, wd.message, "src/big_local.hull") != null);

    // A string containing "// @module fake" must NOT split a 550-line file into smaller slices.
    var fake_str: std.ArrayList(u8) = .empty;
    defer fake_str.deinit(gpa);
    try fake_str.appendSlice(gpa, "hull S { x: u32 }\n");
    for (0..280) |_| try fake_str.appendSlice(gpa, "// pad\n");
    try fake_str.appendSlice(gpa, "view V(s: S) { @dom Stack(role: Main) { Text(label: \"// @module fake.hull\", value: s.x) } }\n");
    for (0..280) |_| try fake_str.appendSlice(gpa, "// pad\n");
    var u_fake = try syntax.parseUnit(gpa, fake_str.items);
    defer u_fake.deinit(gpa);
    var r_fake = try root.verify(gpa, fake_str.items, &u_fake);
    defer r_fake.deinit(gpa);
    try std.testing.expect(r_fake.hasCode("W_FILE_TOO_LARGE"));
}
