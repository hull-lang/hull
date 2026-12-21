//! Fuzzy-match quick-fixes for `E_UNKNOWN_STYLE`:
//! - Stack-only Levenshtein edit distance for identifiers (`<= 64` chars)
//! - Interactive LSP `codeAction`:
//!   1. Preferred replacement with closest declared `style` within `distance <= max(3, len / 2)`
//!   2. Secondary scaffold inserting an empty-safe `style <Name> { pad: 0px }` before the enclosing `view`
//! - `synthesizeSafeFix` (`hull check --fix` / `audit --fix`): auto-replaces only when
//!   `distance <= 2` and the best match is unambiguous (unique).

const std = @import("std");
const syntax = @import("hull_syntax");
const lint_fixes = @import("lsp_lint_fixes.zig");

const lexer = syntax.lexer;
const ast = syntax.ast;
const LintPatch = lint_fixes.LintPatch;
const JsonEscapeFn = lint_fixes.JsonEscapeFn;

pub const MAX_IDENT_LEN: usize = 64;

pub const StyleMatch = struct {
    name: []const u8,
    distance: u16,
    unique: bool,
};

/// Allocation-free (stack buffer) Levenshtein edit distance for identifiers (`<= 64` chars).
/// Returns `null` if either identifier exceeds `MAX_IDENT_LEN`.
pub fn levenshtein(a: []const u8, b: []const u8) ?u16 {
    if (a.len > MAX_IDENT_LEN or b.len > MAX_IDENT_LEN) return null;
    if (a.len == 0) return @intCast(b.len);
    if (b.len == 0) return @intCast(a.len);

    var prev: [MAX_IDENT_LEN + 1]u16 = undefined;
    var curr: [MAX_IDENT_LEN + 1]u16 = undefined;
    for (0..b.len + 1) |j| prev[j] = @intCast(j);

    for (a, 0..) |ca, i| {
        curr[0] = @intCast(i + 1);
        for (b, 0..) |cb, j| {
            const cost: u16 = if (ca == cb) 0 else 1;
            curr[j + 1] = @min(@min(curr[j] + 1, prev[j + 1] + 1), prev[j] + cost);
        }
        @memcpy(prev[0 .. b.len + 1], curr[0 .. b.len + 1]);
    }
    return prev[b.len];
}

/// Scans all `style <Name>` declarations in `unit` and returns the closest candidate
/// within edit distance `<= max(3, unknown.len / 2)`, plus whether it is unique.
pub fn findClosestStyle(unit: *const syntax.ParsedUnit, unknown: []const u8) ?StyleMatch {
    if (unknown.len == 0 or unknown.len > MAX_IDENT_LEN) return null;
    const max_dist: u16 = @intCast(@max(@as(usize, 3), unknown.len / 2));

    var best_name: ?[]const u8 = null;
    var best_dist: u16 = std.math.maxInt(u16);
    var tie = false;

    const decls = &unit.parse.decls;
    for (decls.items(.kind), decls.items(.name_id)) |k, nid| {
        if (k != .style) continue;
        const cand = unit.pool.slice(nid);
        if (cand.len == 0 or std.mem.eql(u8, cand, unknown)) continue;
        const d = levenshtein(unknown, cand) orelse continue;
        if (d > max_dist) continue;
        if (best_name) |bn| {
            if (std.mem.eql(u8, cand, bn)) continue;
        }
        if (d < best_dist) {
            best_dist = d;
            best_name = cand;
            tie = false;
        } else if (d == best_dist) {
            tie = true;
        }
    }
    const name = best_name orelse return null;
    return .{ .name = name, .distance = best_dist, .unique = !tie };
}

/// Safe auto-fix for `hull check --fix` / `audit --fix`:
/// only replaces `E_UNKNOWN_STYLE` when edit distance `<= 2` and unambiguous.
pub fn synthesizeSafeFix(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
    return try computeReplaceFix(gpa, src, unit, diag, true);
}

pub fn appendStyleCodeActions(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    count: *usize,
    doc_uri: []const u8,
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    diag: ast.Diagnostic,
    sline: u32,
    eline: u32,
    esc: JsonEscapeFn,
) !bool {
    if (!std.mem.eql(u8, diag.code, "E_UNKNOWN_STYLE")) return false;
    const dl0 = diag.line -| 1;
    const dl1 = lexer.lineCol(src, @intCast(@min(diag.byte_end, src.len))).line -| 1;
    if (dl1 < sline or dl0 > eline) return true;

    const repl_patch = try computeReplaceFix(gpa, src, unit, diag, false);
    const has_fuzzy = repl_patch != null;
    try lint_fixes.emitPatchIfSome(gpa, out, count, doc_uri, src, repl_patch, true, esc);
    try lint_fixes.emitPatchIfSome(gpa, out, count, doc_uri, src, try computeScaffoldFix(gpa, src, unit, diag), !has_fuzzy, esc);
    return true;
}

pub fn computeReplaceFix(
    gpa: std.mem.Allocator,
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    diag: ast.Diagnostic,
    require_safe: bool,
) !?LintPatch {
    if (!std.mem.eql(u8, diag.code, "E_UNKNOWN_STYLE")) return null;
    const bs: usize = @min(diag.byte_start, src.len);
    const be: usize = @min(diag.byte_end, src.len);
    if (bs >= be) return null;
    const unknown = src[bs..be];
    const m = findClosestStyle(unit, unknown) orelse return null;
    if (require_safe and (m.distance > 2 or !m.unique)) return null;

    const title = try std.fmt.allocPrint(gpa, "Replace unknown style '{s}' with '{s}'", .{ unknown, m.name });
    errdefer gpa.free(title);
    return .{
        .bs = bs,
        .be = be,
        .title = title,
        .replacement = try gpa.dupe(u8, m.name),
    };
}

pub fn computeScaffoldFix(
    gpa: std.mem.Allocator,
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    diag: ast.Diagnostic,
) !?LintPatch {
    if (!std.mem.eql(u8, diag.code, "E_UNKNOWN_STYLE")) return null;
    const bs: usize = @min(diag.byte_start, src.len);
    const be: usize = @min(diag.byte_end, src.len);
    if (bs >= be) return null;
    const unknown = src[bs..be];

    var view_start: usize = 0;
    const decls, const starts = .{ &unit.parse.decls, unit.tokens.items(.start) };
    for (decls.items(.kind), decls.items(.start_tok), decls.items(.end_tok)) |k, st, et| {
        if (k != .view or st >= starts.len or et == 0 or et - 1 >= starts.len) continue;
        if (bs >= starts[st] and bs <= starts[et - 1]) {
            view_start = @min(@as(usize, starts[st]), src.len);
            break;
        }
    }
    const ins = lineStart(src, view_start);
    const ind = leadingWs(src, ins);
    const title = try std.fmt.allocPrint(gpa, "Scaffold missing style '{s}'", .{unknown});
    errdefer gpa.free(title);
    const repl = try std.fmt.allocPrint(gpa, "{s}style {s} {{\n{s}  pad: 0px\n{s}}}\n\n", .{ ind, unknown, ind, ind });
    return .{ .bs = ins, .be = ins, .title = title, .replacement = repl };
}

fn lineStart(src: []const u8, off: usize) usize {
    var i = off;
    while (i > 0 and src[i - 1] != '\n') : (i -= 1) {}
    return i;
}

fn leadingWs(src: []const u8, ls: usize) []const u8 {
    var i = ls;
    while (i < src.len and (src[i] == ' ' or src[i] == '\t')) : (i += 1) {}
    return src[ls..i];
}

test {
    _ = @import("tests_lsp_style_fixes.zig");
}
