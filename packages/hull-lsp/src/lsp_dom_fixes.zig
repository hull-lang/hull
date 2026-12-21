//! Synthesized quick-fixes for Pass 17c (`lint_dom_refs`) & Pass 17d (`lint_a11y_strict`):
//! - `E_POSITIVE_TABINDEX`: replace positive `tabindex` / `tab_index` / `tab-index` value with `"0"`
//! - `E_CONFLICTING_ROLE`: cleanly remove contradictory `role: ...` prop (single-line or multi-line)
//! - `E_IMG_ALT`: insert/fill `alt: "Image"` (preferred) or `aria_hidden: true` (secondary LSP)
//! - `E_UNSAFE_HREF`: replace unsafe `javascript:`/`vbscript:`/`data:text/html` URL with `"/"`
//! - `E_HEADING_SKIP`: clamp out-of-range `level:` to `1..6` or sequential `prev + 1`

const std = @import("std");
const syntax = @import("hull_syntax");
const lint_fixes = @import("lsp_lint_fixes.zig");
const perf_fixes = @import("lsp_perf_fixes.zig");

const lexer = syntax.lexer;
const ast = syntax.ast;
const Tag = lexer.Tag;
const LintPatch = lint_fixes.LintPatch;
const JsonEscapeFn = lint_fixes.JsonEscapeFn;

/// Single-source-of-truth Pass 17c/17d safe auto-fix synthesis (shared by LSP and `hull check --fix`).
pub fn synthesizeSafeFix(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
    if (std.mem.eql(u8, diag.code, "E_POSITIVE_TABINDEX")) return try computePositiveTabindex(gpa, src, unit, diag);
    if (std.mem.eql(u8, diag.code, "E_CONFLICTING_ROLE")) return try computeConflictingRole(gpa, src, diag);
    if (std.mem.eql(u8, diag.code, "E_IMG_ALT")) return try computeImgAlt(gpa, src, unit, diag, false);
    if (std.mem.eql(u8, diag.code, "E_UNSAFE_HREF")) return try computeUnsafeHref(gpa, src, unit, diag);
    if (std.mem.eql(u8, diag.code, "E_HEADING_SKIP")) return try computeHeadingSkip(gpa, src, unit, diag);
    return try perf_fixes.synthesizeSafeFix(gpa, src, unit, diag);
}

pub fn appendDomLintCodeActions(gpa: std.mem.Allocator, out: *std.ArrayList(u8), count: *usize, doc_uri: []const u8, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic, sline: u32, eline: u32, esc: JsonEscapeFn) !bool {
    const is_img = std.mem.eql(u8, diag.code, "E_IMG_ALT");
    const handled = is_img or std.mem.eql(u8, diag.code, "E_POSITIVE_TABINDEX") or std.mem.eql(u8, diag.code, "E_CONFLICTING_ROLE") or std.mem.eql(u8, diag.code, "E_UNSAFE_HREF") or std.mem.eql(u8, diag.code, "E_HEADING_SKIP");
    if (!handled) return try perf_fixes.appendPerfLintCodeActions(gpa, out, count, doc_uri, src, unit, diag, sline, eline, esc);
    const dl0 = diag.line -| 1;
    const dl1 = lexer.lineCol(src, @intCast(@min(diag.byte_end, src.len))).line -| 1;
    if (dl1 < sline or dl0 > eline) return true;
    try lint_fixes.emitPatchIfSome(gpa, out, count, doc_uri, src, try synthesizeSafeFix(gpa, src, unit, diag), true, esc);
    if (is_img) try lint_fixes.emitPatchIfSome(gpa, out, count, doc_uri, src, try computeImgAlt(gpa, src, unit, diag, true), false, esc);
    return true;
}

pub fn computePositiveTabindex(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
    const tokens = &unit.tokens;
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const tok0 = findTokAtByte(starts, diag.byte_start) orelse return null;
    const be = @min(@as(usize, diag.byte_end), src.len);

    // Walk prop name (including hyphenated `tab-index`) to its `:` separator.
    var name_end = tok0;
    var col = skipComments(tags, tok0 + 1, tags.len);
    while (col + 1 < tags.len and tags[col] == .minus) {
        name_end = col + 1;
        col = skipComments(tags, name_end + 1, tags.len);
    }
    if (col >= tags.len or tags[col] != .colon) return null;
    const vs = skipComments(tags, col + 1, tags.len);
    if (vs >= tags.len) return null;

    const val_bs = @min(@as(usize, starts[vs]), src.len);
    if (val_bs >= be) return null;
    const prop_name = src[starts[tok0]..lexer.tokenEnd(src, tags[name_end], starts[name_end])];

    const title = try std.fmt.allocPrint(gpa, "Set `{s}` to \"0\" (natural DOM focus order)", .{prop_name});
    errdefer gpa.free(title);
    return .{
        .bs = val_bs,
        .be = be,
        .title = title,
        .replacement = try gpa.dupe(u8, "\"0\""),
    };
}

pub fn computeConflictingRole(gpa: std.mem.Allocator, src: []const u8, diag: ast.Diagnostic) !?LintPatch {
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
                del_s = ci;
                del_e = eol;
                return try makeRolePatch(gpa, del_s, del_e, raw_prop);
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
        if (next_non_ws < src.len and src[next_non_ws] == ')') {
            if (prevNonWsByte(src, bs)) |ci| if (src[ci] == ',') {
                del_s = ci;
                del_e = p + 1;
                return try makeRolePatch(gpa, del_s, del_e, raw_prop);
            };
            del_s = bs;
            del_e = after_comma;
        } else if (owns_suffix) {
            if (prevNonHwsByte(src, bs)) |ci| if (src[ci] == ',') {
                del_s = ci;
                del_e = be;
                return try makeRolePatch(gpa, del_s, del_e, raw_prop);
            };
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
        }
    }

    return try makeRolePatch(gpa, del_s, del_e, raw_prop);
}

pub fn computeImgAlt(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic, decorative: bool) !?LintPatch {
    const tokens = &unit.tokens;
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const elem_tok = findTokAtByte(starts, diag.byte_start) orelse return null;
    const next = skipComments(tags, elem_tok + 1, tags.len);
    const prop_name, const val_str, const prop_kv, const title_str = if (decorative)
        .{ "aria_hidden", "true", "aria_hidden: true", "Mark image decorative (aria_hidden: true)" }
    else
        .{ "alt", "\"Image\"", "alt: \"Image\"", "Add accessible alt text (alt: \"Image\")" };

    if (next < tags.len and tags[next] == .l_brace) {
        const ins_pos = lexer.tokenEnd(src, tags[elem_tok], starts[elem_tok]);
        const repl = try std.fmt.allocPrint(gpa, "({s})", .{prop_kv});
        errdefer gpa.free(repl);
        return .{ .bs = ins_pos, .be = ins_pos, .title = try gpa.dupe(u8, title_str), .replacement = repl };
    }
    if (next >= tags.len or tags[next] != .l_paren) return null;
    const rp = lint_fixes.findMatchingParen(tags, next, tags.len) orelse return null;
    if (findPropVal(src, tokens, next + 1, rp, prop_name)) |sp| {
        const repl = try gpa.dupe(u8, val_str);
        errdefer gpa.free(repl);
        return .{ .bs = sp.bs, .be = sp.be, .title = try gpa.dupe(u8, title_str), .replacement = repl };
    }
    const ins = try lint_fixes.buildPropInsert(gpa, src, tokens, next, rp, prop_kv);
    errdefer gpa.free(ins.repl);
    return .{ .bs = ins.bs, .be = ins.be, .title = try gpa.dupe(u8, title_str), .replacement = ins.repl };
}

pub fn computeUnsafeHref(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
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
    const title = try gpa.dupe(u8, "Replace unsafe `href` with \"/\"");
    errdefer gpa.free(title);
    return .{ .bs = val_bs, .be = be, .title = title, .replacement = try gpa.dupe(u8, "\"/\"") };
}

pub fn computeHeadingSkip(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
    const tokens = &unit.tokens;
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const elem_tok = findTokAtByte(starts, diag.byte_start) orelse return null;
    const lp = skipComments(tags, elem_tok + 1, tags.len);
    if (lp >= tags.len or tags[lp] != .l_paren) return null;
    const rp = lint_fixes.findMatchingParen(tags, lp, tags.len) orelse return null;
    const sp = findPropVal(src, tokens, lp + 1, rp, "level") orelse return null;

    const skip_prefix = "Heading skips from level ";
    const target: i64 = if (std.mem.startsWith(u8, diag.message, skip_prefix)) blk: {
        const rest = diag.message[skip_prefix.len..];
        var n: usize = 0;
        while (n < rest.len and std.ascii.isDigit(rest[n])) : (n += 1) {}
        const prev = std.fmt.parseInt(i64, rest[0..n], 10) catch return null;
        break :blk std.math.clamp(prev + 1, 1, 6);
    } else blk: {
        const cur = parseSignedInt(src, tokens, sp.vs, sp.ve) orelse return null;
        if (cur <= 0) break :blk 1;
        if (cur > 6) break :blk 6;
        return null;
    };
    const repl = try std.fmt.allocPrint(gpa, "{d}", .{target});
    errdefer gpa.free(repl);
    return .{ .bs = sp.bs, .be = sp.be, .title = try std.fmt.allocPrint(gpa, "Set Heading `level` to {d}", .{target}), .replacement = repl };
}

fn findPropVal(src: []const u8, tokens: *const lexer.TokenList, start: usize, end: usize, canonical: []const u8) ?struct { bs: usize, be: usize, vs: usize, ve: usize } {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var depth: usize, var i: usize = .{ 0, start };
    while (i < end) : (i += 1) {
        if (tags[i] == .l_paren or tags[i] == .l_brace or tags[i] == .l_bracket) { depth += 1; continue; }
        if (tags[i] == .r_paren or tags[i] == .r_brace or tags[i] == .r_bracket) { depth -|= 1; continue; }
        if (depth != 0 or tags[i] == .comment) continue;
        var name_end = i;
        var col = skipComments(tags, i + 1, end);
        while (col + 1 < end and tags[col] == .minus) { name_end = col + 1; col = skipComments(tags, name_end + 1, end); }
        if (col >= end or tags[col] != .colon) continue;
        const raw = src[starts[i]..lexer.tokenEnd(src, tags[name_end], starts[name_end])];
        const vs = skipComments(tags, col + 1, end);
        if (vs >= end) return null;
        var ve, var vd: usize = .{ vs, 0 };
        var last: ?usize = null;
        while (ve < end) : (ve += 1) {
            if (tags[ve] == .l_paren or tags[ve] == .l_brace or tags[ve] == .l_bracket) { vd += 1; last = ve; }
            else if (tags[ve] == .r_paren or tags[ve] == .r_brace or tags[ve] == .r_bracket) { vd -|= 1; last = ve; }
            else if (vd == 0 and tags[ve] == .comma) break
            else if (tags[ve] != .comment) { last = ve; }
        }
        if (propEqlNorm(raw, canonical)) {
            const lt = last orelse return null;
            return .{ .bs = starts[vs], .be = lexer.tokenEnd(src, tags[lt], starts[lt]), .vs = vs, .ve = ve };
        }
        i = ve;
    }
    return null;
}

fn propEqlNorm(raw: []const u8, canonical: []const u8) bool {
    if (raw.len != canonical.len) return false;
    for (raw, canonical) |a, b| if ((if (a == '-') '_' else a) != b) return false;
    return true;
}

fn parseSignedInt(src: []const u8, tokens: *const lexer.TokenList, vs: usize, ve: usize) ?i64 {
    const tags = tokens.items(.tag);
    var t = skipComments(tags, vs, ve);
    if (t >= ve) return null;
    var neg = false;
    if (tags[t] == .minus) { neg = true; t = skipComments(tags, t + 1, ve); } else if (tags[t] == .plus) t = skipComments(tags, t + 1, ve);
    if (t >= ve or tags[t] != .number or skipComments(tags, t + 1, ve) < ve) return null;
    const val = std.fmt.parseInt(i64, lexer.sliceOf(src, tokens, t), 10) catch return null;
    return if (neg) -val else val;
}

fn makeRolePatch(gpa: std.mem.Allocator, bs: usize, be: usize, raw_prop: []const u8) !LintPatch {
    const title = try std.fmt.allocPrint(gpa, "Remove conflicting `{s}`", .{raw_prop});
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

const TestCase = struct { src: []const u8, code: []const u8, needle: []const u8, expect_sub: []const u8, expect_pref: bool = true };

fn runCodeActionCases(cases: []const TestCase) !void {
    const root = @import("root.zig");
    const features = @import("lsp_features.zig");
    const gpa = std.testing.allocator;
    const uri = "file:///ws/app/dom_lint.hull";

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
            try std.testing.expectEqual(c.expect_pref, act.object.get("isPreferred").?.bool);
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

test "lsp_dom_fixes: JSON-RPC codeAction edits clear Pass 17c E_POSITIVE_TABINDEX and E_CONFLICTING_ROLE" {
    try runCodeActionCases(&.{
        // E_POSITIVE_TABINDEX: quoted string, integer, unary-plus, hyphenated prop
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Stack(tabindex: \"5\") { Text(value: \"A\") }\n  }\n}\n", .code = "E_POSITIVE_TABINDEX", .needle = "\"0\"", .expect_sub = "Stack(tabindex: \"0\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Stack(tabindex: 2) { Text(value: \"A\") }\n  }\n}\n", .code = "E_POSITIVE_TABINDEX", .needle = "\"0\"", .expect_sub = "Stack(tabindex: \"0\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Stack(tab_index: +3) { Text(value: \"A\") }\n  }\n}\n", .code = "E_POSITIVE_TABINDEX", .needle = "\"0\"", .expect_sub = "Stack(tab_index: \"0\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Stack(tab-index: 4) { Text(value: \"A\") }\n  }\n}\n", .code = "E_POSITIVE_TABINDEX", .needle = "\"0\"", .expect_sub = "Stack(tab-index: \"0\")" },
        // E_CONFLICTING_ROLE: single-line first, middle, last, trailing-comma, only-prop
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Button(role: Link, disabled: true, label: \"Go\")\n  }\n}\n", .code = "E_CONFLICTING_ROLE", .needle = "Remove conflicting `role: Link`", .expect_sub = "Button(disabled: true, label: \"Go\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Button(disabled: true, role: Link, label: \"Go\")\n  }\n}\n", .code = "E_CONFLICTING_ROLE", .needle = "Remove conflicting `role: Link`", .expect_sub = "Button(disabled: true, label: \"Go\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Heading(label: \"Title\", level: 1, role: Button)\n  }\n}\n", .code = "E_CONFLICTING_ROLE", .needle = "Remove conflicting `role: Button`", .expect_sub = "Heading(label: \"Title\", level: 1)" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Input(label: \"Name\", role: \"link\")\n  }\n}\n", .code = "E_CONFLICTING_ROLE", .needle = "Remove conflicting `role: \"link\"`", .expect_sub = "Input(label: \"Name\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Button(disabled: true, label: \"Go\", role: Role.Link)\n  }\n}\n", .code = "E_CONFLICTING_ROLE", .needle = "Remove conflicting `role: Role.Link`", .expect_sub = "Button(disabled: true, label: \"Go\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Dialog(label: \"D\", role: none) { Text(value: \"Hi\") }\n  }\n}\n", .code = "E_CONFLICTING_ROLE", .needle = "Remove conflicting `role: none`", .expect_sub = "Dialog(label: \"D\") { Text(value: \"Hi\") }" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Button(disabled: true, label: \"Go\", role: Link,)\n  }\n}\n", .code = "E_CONFLICTING_ROLE", .needle = "Remove conflicting `role: Link`", .expect_sub = "Button(disabled: true, label: \"Go\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Nav(role: Main) { Link(href: \"/a\", label: \"A\") }\n  }\n}\n", .code = "E_CONFLICTING_ROLE", .needle = "Remove conflicting `role: Main`", .expect_sub = "Nav() { Link(href: \"/a\", label: \"A\") }" },
        // E_CONFLICTING_ROLE: multi-line standalone prop (first, middle, last with comma, last without comma)
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Button(\n      role: Link,\n      disabled: true,\n      label: \"Go\",\n    )\n  }\n}\n", .code = "E_CONFLICTING_ROLE", .needle = "Remove conflicting `role: Link`", .expect_sub = "Button(\n      disabled: true,\n      label: \"Go\",\n    )" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Button(\n      disabled: true,\n      role: Link,\n      label: \"Go\",\n    )\n  }\n}\n", .code = "E_CONFLICTING_ROLE", .needle = "Remove conflicting `role: Link`", .expect_sub = "Button(\n      disabled: true,\n      label: \"Go\",\n    )" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Heading(\n      label: \"Title\",\n      level: 1,\n      role: Button\n    )\n  }\n}\n", .code = "E_CONFLICTING_ROLE", .needle = "Remove conflicting `role: Button`", .expect_sub = "Heading(\n      label: \"Title\",\n      level: 1\n    )" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Nav(\n      role: Main\n    ) { Link(href: \"/a\", label: \"A\") }\n  }\n}\n", .code = "E_CONFLICTING_ROLE", .needle = "Remove conflicting `role: Main`", .expect_sub = "Nav(\n    ) { Link(href: \"/a\", label: \"A\") }" },
    });
}

test "lsp_dom_fixes: JSON-RPC codeAction edits clear Pass 17d E_IMG_ALT, E_UNSAFE_HREF, E_HEADING_SKIP" {
    try runCodeActionCases(&.{
        // E_IMG_ALT: preferred alt: "Image" (insert, replace blank, empty parens) + secondary aria_hidden: true
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Img(src: \"/a.png\")\n  }\n}\n", .code = "E_IMG_ALT", .needle = "alt: \"Image\"", .expect_sub = "Img(src: \"/a.png\", alt: \"Image\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Img(src: \"/a.png\")\n  }\n}\n", .code = "E_IMG_ALT", .needle = "aria_hidden: true", .expect_sub = "Img(src: \"/a.png\", aria_hidden: true)", .expect_pref = false },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Image(src: \"/b.png\", alt: \"\")\n  }\n}\n", .code = "E_IMG_ALT", .needle = "alt: \"Image\"", .expect_sub = "Image(src: \"/b.png\", alt: \"Image\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Img(src: \"/c.png\", alt: \"   \", aria_hidden: false)\n  }\n}\n", .code = "E_IMG_ALT", .needle = "aria_hidden: true", .expect_sub = "Img(src: \"/c.png\", alt: \"   \", aria_hidden: true)", .expect_pref = false },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Img()\n  }\n}\n", .code = "E_IMG_ALT", .needle = "alt: \"Image\"", .expect_sub = "Img(alt: \"Image\")" },
        // E_UNSAFE_HREF: javascript:, vbscript:, data:text/html
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Link(href: \"javascript:alert(1)\", label: \"Bad\")\n  }\n}\n", .code = "E_UNSAFE_HREF", .needle = "Replace unsafe `href` with \"/\"", .expect_sub = "Link(href: \"/\", label: \"Bad\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Link(href: \"\\tVBScript:msgbox(1)\", label: \"Bad\")\n  }\n}\n", .code = "E_UNSAFE_HREF", .needle = "Replace unsafe `href` with \"/\"", .expect_sub = "Link(href: \"/\", label: \"Bad\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Card(href: \" DATA:TEXT/HTML,<script>alert(1)</script>\")\n  }\n}\n", .code = "E_UNSAFE_HREF", .needle = "Replace unsafe `href` with \"/\"", .expect_sub = "Card(href: \"/\")" },
        // E_HEADING_SKIP: level 0, -1, 7, and skipped downward levels
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Heading(level: 0, label: \"Zero\")\n  }\n}\n", .code = "E_HEADING_SKIP", .needle = "Set Heading `level` to 1", .expect_sub = "Heading(level: 1, label: \"Zero\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Heading(level: -1, label: \"Neg\")\n  }\n}\n", .code = "E_HEADING_SKIP", .needle = "Set Heading `level` to 1", .expect_sub = "Heading(level: 1, label: \"Neg\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Heading(level: 7, label: \"Seven\")\n  }\n}\n", .code = "E_HEADING_SKIP", .needle = "Set Heading `level` to 6", .expect_sub = "Heading(level: 6, label: \"Seven\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Heading(level: 1, label: \"A\")\n    Heading(level: 4, label: \"B\")\n  }\n}\n", .code = "E_HEADING_SKIP", .needle = "Set Heading `level` to 2", .expect_sub = "Heading(level: 2, label: \"B\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Heading(label: \"A\", level: 2)\n    Heading(label: \"B\", level: 5)\n  }\n}\n", .code = "E_HEADING_SKIP", .needle = "Set Heading `level` to 3", .expect_sub = "Heading(label: \"B\", level: 3)" },
    });
}

test {
    _ = perf_fixes;
}
