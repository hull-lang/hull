//! Synthesized quick-fixes for Pass 17e (`lint_perf_safety`):
//! - `E_CONFLICTING_LAYOUT`: remove conflicting `dir: ...` on Grid containers or zero-dimension `w:`/`h:` props
//! - `E_INVALID_WINDOW`: replace non-positive `@window` `slots:` with `16` and `row_height:` with `36px`

const std = @import("std");
const syntax = @import("hull_syntax");
const lint_fixes = @import("lsp_lint_fixes.zig");

const lexer = syntax.lexer;
const ast = syntax.ast;
const Tag = lexer.Tag;
const LintPatch = lint_fixes.LintPatch;
const JsonEscapeFn = lint_fixes.JsonEscapeFn;

/// Single-source-of-truth Pass 17e safe auto-fix synthesis (shared by LSP and `hull check --fix`).
pub fn synthesizeSafeFix(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
    if (std.mem.eql(u8, diag.code, "E_CONFLICTING_LAYOUT")) return try computeConflictingLayout(gpa, src, diag);
    if (std.mem.eql(u8, diag.code, "E_INVALID_WINDOW")) return try computeInvalidWindow(gpa, src, unit, diag);
    return null;
}

pub fn appendPerfLintCodeActions(gpa: std.mem.Allocator, out: *std.ArrayList(u8), count: *usize, doc_uri: []const u8, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic, sline: u32, eline: u32, esc: JsonEscapeFn) !bool {
    const handled = std.mem.eql(u8, diag.code, "E_CONFLICTING_LAYOUT") or std.mem.eql(u8, diag.code, "E_INVALID_WINDOW");
    if (!handled) return false;
    const dl0 = diag.line -| 1;
    const dl1 = lexer.lineCol(src, @intCast(@min(diag.byte_end, src.len))).line -| 1;
    if (dl1 < sline or dl0 > eline) return true;
    try lint_fixes.emitPatchIfSome(gpa, out, count, doc_uri, src, try synthesizeSafeFix(gpa, src, unit, diag), true, esc);
    return true;
}

pub fn computeConflictingLayout(gpa: std.mem.Allocator, src: []const u8, diag: ast.Diagnostic) !?LintPatch {
    const bs = @min(@as(usize, diag.byte_start), src.len);
    const be = @min(@as(usize, diag.byte_end), src.len);
    if (bs >= be) return null;

    const raw_prop = src[bs..be];
    const ls = lineStart(src, bs);
    const owns_prefix = (ls + leadingWs(src, ls).len == bs);

    const p = skipHws(src, be);
    const has_trailing_comma = p < src.len and src[p] == ',';
    const after_comma = if (has_trailing_comma) skipHws(src, p + 1) else p;

    var eol = after_comma;
    if (eol + 1 < src.len and src[eol] == '/' and src[eol + 1] == '/') {
        while (eol < src.len and src[eol] != '\n' and src[eol] != '\r') : (eol += 1) {}
    }
    const owns_suffix = (eol == src.len or src[eol] == '\n' or src[eol] == '\r');

    var del_s = bs;
    var del_e = be;

    if (owns_prefix and owns_suffix) {
        if (!has_trailing_comma) {
            if (prevNonWsByte(src, ls)) |ci| if (src[ci] == ',') {
                return try makeLayoutDeletePatch(gpa, ci, eol, raw_prop);
            };
        }
        del_s = ls;
        del_e = advancePastNewline(src, eol);
        if (!has_trailing_comma) {
            const nxt = skipAllWs(src, del_e);
            if (nxt < src.len and src[nxt] == ',') del_e = skipHws(src, nxt + 1);
        }
    } else if (has_trailing_comma) {
        const next_non_ws = skipAllWs(src, after_comma);
        if (next_non_ws < src.len and src[next_non_ws] == '}') {
            if (prevNonWsByte(src, bs)) |ci| if (src[ci] == ',') return try makeLayoutDeletePatch(gpa, ci, p + 1, raw_prop);
            del_s = bs;
            del_e = after_comma;
        } else if (owns_suffix) {
            if (prevNonHwsByte(src, bs)) |ci| if (src[ci] == ',') return try makeLayoutDeletePatch(gpa, ci, be, raw_prop);
            del_s = bs;
            del_e = after_comma;
        } else {
            del_s = bs;
            del_e = after_comma;
        }
    } else if (prevNonWsByte(src, bs)) |ci| {
        if (src[ci] == ',') {
            del_s = ci;
            del_e = be;
        } else if (owns_prefix) {
            del_s = if (p < src.len and src[p] == '}') ls else bs;
            del_e = p;
        } else if (owns_suffix) {
            del_s = if (prevNonHwsByte(src, bs)) |prev| prev + 1 else bs;
            del_e = eol;
        } else if (prevNonHwsByte(src, bs)) |prev| {
            del_s = if (src[prev] != '{') prev + 1 else bs;
            del_e = if (src[prev] != '{') be else p;
        } else {
            del_s = bs;
            del_e = p;
        }
    }

    return try makeLayoutDeletePatch(gpa, del_s, del_e, raw_prop);
}

pub fn computeInvalidWindow(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
    const tokens = &unit.tokens;
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const tok0 = findTokAtByte(starts, diag.byte_start) orelse return null;
    const be = @min(@as(usize, diag.byte_end), src.len);
    const col = skipComments(tags, tok0 + 1, tags.len);
    if (col >= tags.len or tags[col] != .colon) return null;
    const vs = skipComments(tags, col + 1, tags.len);
    if (vs >= tags.len) return null;
    const val_bs = @min(@as(usize, starts[vs]), src.len);
    if (val_bs >= be) return null;

    const prop = lexer.sliceOf(src, tokens, tok0);
    const repl_lit, const title_lit = if (std.mem.eql(u8, prop, "slots"))
        .{ "16", "Set @window `slots` to 16" }
    else if (std.mem.eql(u8, prop, "row_height"))
        .{ "36px", "Set @window `row_height` to 36px" }
    else
        return null;

    const title = try gpa.dupe(u8, title_lit);
    errdefer gpa.free(title);
    return .{ .bs = val_bs, .be = be, .title = title, .replacement = try gpa.dupe(u8, repl_lit) };
}

fn makeLayoutDeletePatch(gpa: std.mem.Allocator, bs: usize, be: usize, raw_prop: []const u8) !LintPatch {
    const title = if (std.mem.startsWith(u8, raw_prop, "dir"))
        try std.fmt.allocPrint(gpa, "Remove conflicting `{s}` on Grid container", .{raw_prop})
    else
        try std.fmt.allocPrint(gpa, "Remove zero-dimension `{s}`", .{raw_prop});
    errdefer gpa.free(title);
    return .{ .bs = bs, .be = be, .title = title, .replacement = try gpa.dupe(u8, "") };
}

fn findTokAtByte(starts: []const u32, off: usize) ?usize { for (starts, 0..) |s, i| if (s == off) return i; return null; }
fn skipComments(tags: []const Tag, s: usize, lim: usize) usize { var i = s; while (i < lim and tags[i] == .comment) : (i += 1) {} return i; }
fn lineStart(src: []const u8, off: usize) usize { var i = off; while (i > 0 and src[i - 1] != '\n') : (i -= 1) {} return i; }
fn leadingWs(src: []const u8, ls: usize) []const u8 { var i = ls; while (i < src.len and (src[i] == ' ' or src[i] == '\t')) : (i += 1) {} return src[ls..i]; }
fn skipHws(src: []const u8, pos: usize) usize { var i = pos; while (i < src.len and (src[i] == ' ' or src[i] == '\t')) : (i += 1) {} return i; }
fn skipAllWs(src: []const u8, pos: usize) usize { var i = pos; while (i < src.len and (src[i] == ' ' or src[i] == '\t' or src[i] == '\r' or src[i] == '\n')) : (i += 1) {} return i; }
fn prevNonWsByte(src: []const u8, pos: usize) ?usize { var i = pos; while (i > 0) { i -= 1; if (src[i] != ' ' and src[i] != '\t' and src[i] != '\r' and src[i] != '\n') return i; } return null; }
fn prevNonHwsByte(src: []const u8, pos: usize) ?usize { var i = pos; while (i > 0) { i -= 1; if (src[i] == '\n' or src[i] == '\r') return null; if (src[i] != ' ' and src[i] != '\t') return i; } return null; }
fn advancePastNewline(src: []const u8, eol: usize) usize { var p = eol; if (p < src.len and src[p] == '\r') p += 1; if (p < src.len and src[p] == '\n') p += 1; return p; }

test "lsp_perf_fixes: JSON-RPC codeAction edits clear Pass 17e E_CONFLICTING_LAYOUT and E_INVALID_WINDOW" {
    const root = @import("root.zig");
    const features = @import("lsp_features.zig");
    const gpa = std.testing.allocator;
    const uri = "file:///ws/app/perf_lint.hull";

    const cases = [_]struct { src: []const u8, code: []const u8, needle: []const u8, expect_sub: []const u8 }{
        // E_CONFLICTING_LAYOUT: dir: Row/Col on display: Grid (multi-line, comma-separated, single-line, nested)
        .{ .src = "style BadGrid {\n  display: Grid\n  dir: Row\n}\n", .code = "E_CONFLICTING_LAYOUT", .needle = "Remove conflicting `dir: Row`", .expect_sub = "style BadGrid {\n  display: Grid\n}\n" },
        .{ .src = "style BadGridComma {\n  display: Grid,\n  dir: Col,\n}\n", .code = "E_CONFLICTING_LAYOUT", .needle = "Remove conflicting `dir: Col`", .expect_sub = "style BadGridComma {\n  display: Grid,\n}\n" },
        .{ .src = "style BadGridLast {\n  display: Grid,\n  dir: Row\n}\n", .code = "E_CONFLICTING_LAYOUT", .needle = "Remove conflicting `dir: Row`", .expect_sub = "style BadGridLast {\n  display: Grid\n}\n" },
        .{ .src = "style BadGridInline { dir: Row, display: Grid }\n", .code = "E_CONFLICTING_LAYOUT", .needle = "Remove conflicting `dir: Row`", .expect_sub = "style BadGridInline { display: Grid }\n" },
        .{ .src = "style BadGridInlineEnd { display: Grid, dir: Col }\n", .code = "E_CONFLICTING_LAYOUT", .needle = "Remove conflicting `dir: Col`", .expect_sub = "style BadGridInlineEnd { display: Grid }\n" },
        .{ .src = "style BadGridTrail { display: Grid, dir: Row, }\n", .code = "E_CONFLICTING_LAYOUT", .needle = "Remove conflicting `dir: Row`", .expect_sub = "style BadGridTrail { display: Grid }\n" },
        .{ .src = "style BadGridHyb { display: Grid\n dir: Row }\n", .code = "E_CONFLICTING_LAYOUT", .needle = "Remove conflicting `dir: Row`", .expect_sub = "style BadGridHyb { display: Grid\n}\n" },
        .{ .src = "style BadGridTop { dir: Col\n display: Grid }\n", .code = "E_CONFLICTING_LAYOUT", .needle = "Remove conflicting `dir: Col`", .expect_sub = "style BadGridTop {\n display: Grid }\n" },
        .{ .src = "style BadSub {\n  display: Grid\n  hover { dir: Row }\n}\n", .code = "E_CONFLICTING_LAYOUT", .needle = "Remove conflicting `dir: Row`", .expect_sub = "hover { }" },
        // E_CONFLICTING_LAYOUT: zero or negative w:/h: on non-separator styles
        .{ .src = "style ZeroW {\n  w: 0px\n  h: 24px\n}\n", .code = "E_CONFLICTING_LAYOUT", .needle = "Remove zero-dimension `w: 0px`", .expect_sub = "style ZeroW {\n  h: 24px\n}\n" },
        .{ .src = "style ZeroH {\n  w: 24px\n  h: 0px\n}\n", .code = "E_CONFLICTING_LAYOUT", .needle = "Remove zero-dimension `h: 0px`", .expect_sub = "style ZeroH {\n  w: 24px\n}\n" },
        .{ .src = "style NegW {\n  w: -4px\n  h: 24px\n}\n", .code = "E_CONFLICTING_LAYOUT", .needle = "Remove zero-dimension `w: -4px`", .expect_sub = "style NegW {\n  h: 24px\n}\n" },
        .{ .src = "style ZeroInline { w: 0px, h: 24px }\n", .code = "E_CONFLICTING_LAYOUT", .needle = "Remove zero-dimension `w: 0px`", .expect_sub = "style ZeroInline { h: 24px }\n" },
        // E_INVALID_WINDOW: slots <= 0 -> 16, row_height <= 0 -> 36px
        .{ .src = "hull R[8, ring] { x: [8]u32 }\nview V(r: R) { @dom Stack(role: Main) { each row in r @window(slots: 0, row_height: 36px) { Text(value: r.x[row.slot]) } } }\n", .code = "E_INVALID_WINDOW", .needle = "Set @window `slots` to 16", .expect_sub = "@window(slots: 16, row_height: 36px)" },
        .{ .src = "hull R[8, ring] { x: [8]u32 }\nview V(r: R) { @dom Stack(role: Main) { each row in r @window(slots: -2, row_height: 36px) { Text(value: r.x[row.slot]) } } }\n", .code = "E_INVALID_WINDOW", .needle = "Set @window `slots` to 16", .expect_sub = "@window(slots: 16, row_height: 36px)" },
        .{ .src = "hull R[8, ring] { x: [8]u32 }\nview V(r: R) { @dom Stack(role: Main) { each row in r @window(slots: 8, row_height: 0px) { Text(value: r.x[row.slot]) } } }\n", .code = "E_INVALID_WINDOW", .needle = "Set @window `row_height` to 36px", .expect_sub = "@window(slots: 8, row_height: 36px)" },
        .{ .src = "hull R[8, ring] { x: [8]u32 }\nview V(r: R) { @dom Stack(role: Main) { each row in r @window(slots: 8\n row_height: 0) { Text(value: r.x[row.slot]) } } }\n", .code = "E_INVALID_WINDOW", .needle = "Set @window `row_height` to 36px", .expect_sub = "row_height: 36px)" },
        .{ .src = "hull R[8, ring] { x: [8]u32 }\nview V(r: R) { @dom Stack(role: Main) { each row in r @window(slots: 8, row_height: -8px) { Text(value: r.x[row.slot]) } } }\n", .code = "E_INVALID_WINDOW", .needle = "Set @window `row_height` to 36px", .expect_sub = "@window(slots: 8, row_height: 36px)" },
    };

    var srv: root.Server = .{};
    defer srv.deinit(gpa);
    for (cases, 0..) |c, idx| {
        var req: std.ArrayList(u8) = .empty;
        defer req.deinit(gpa);
        try req.appendSlice(gpa, "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{\"textDocument\":{\"uri\":\"" ++ uri ++ "\",\"text\":");
        try features.appendJsonEscaped(gpa, &req, c.src);
        try req.appendSlice(gpa, "}}}");
        const d1 = (try srv.handleMessage(gpa, req.items)).?;
        defer gpa.free(d1);
        try std.testing.expect(std.mem.indexOf(u8, d1, c.code) != null);

        const ca_req = try std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"textDocument/codeAction\",\"params\":{{\"textDocument\":{{\"uri\":\"{s}\"}},\"range\":{{\"start\":{{\"line\":0,\"character\":0}},\"end\":{{\"line\":20,\"character\":0}}}}}}}}", .{ idx + 1, uri });
        defer gpa.free(ca_req);
        const ca_resp = (try srv.handleMessage(gpa, ca_req)).?;
        defer gpa.free(ca_resp);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, ca_resp, .{});
        defer parsed.deinit();

        var applied: ?[]u8 = null;
        defer if (applied) |a| gpa.free(a);
        for (parsed.value.object.get("result").?.array.items) |act| {
            if (std.mem.indexOf(u8, act.object.get("title").?.string, c.needle) == null) continue;
            try std.testing.expect(act.object.get("isPreferred").?.bool);
            const ed = act.object.get("edit").?.object.get("changes").?.object.get(uri).?.array.items[0].object;
            const st, const en = .{ ed.get("range").?.object.get("start").?.object, ed.get("range").?.object.get("end").?.object };
            const bs = features.lineColToByte(c.src, @intCast(st.get("line").?.integer), @intCast(st.get("character").?.integer));
            const be = features.lineColToByte(c.src, @intCast(en.get("line").?.integer), @intCast(en.get("character").?.integer));
            applied = try std.mem.concat(gpa, u8, &.{ c.src[0..bs], ed.get("newText").?.string, c.src[be..] });
            break;
        }
        try std.testing.expect(applied != null and std.mem.indexOf(u8, applied.?, c.expect_sub) != null);

        req.clearRetainingCapacity();
        try req.appendSlice(gpa, "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didChange\",\"params\":{\"textDocument\":{\"uri\":\"" ++ uri ++ "\"},\"contentChanges\":[{\"text\":");
        try features.appendJsonEscaped(gpa, &req, applied.?);
        try req.appendSlice(gpa, "}]}}");
        const d2 = (try srv.handleMessage(gpa, req.items)).?;
        defer gpa.free(d2);
        try std.testing.expect(std.mem.indexOf(u8, d2, "\"diagnostics\":[]") != null);
    }
}
