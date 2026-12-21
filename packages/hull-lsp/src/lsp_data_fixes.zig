//! Synthesized quick-fixes for Pass 17f (`lint_data_safety`) & `E_A11Y_FOCUS_RING`:
//! - `E_EMPTY_ENUM`: insert placeholder `Default` variant inside empty `enum Name {}`
//! - `E_DUPLICATE_ENUM_VARIANT`: remove duplicate variant line/span (incl. payload/discriminant)
//! - `E_UNUSED_MACHINE`, `E_UNUSED_TABLE`: interactive LSP remove unused non-`pub` decl or make `pub`
//! - `E_A11Y_FOCUS_RING`: insert `focus_visible { outline: None, ring: 2px var(--ring) }` (or `<Theme>.ring`)

const std = @import("std");
const syntax = @import("hull_syntax");
const lint_fixes = @import("lsp_lint_fixes.zig");

const lexer = syntax.lexer;
const ast = syntax.ast;
const Tag = lexer.Tag;
const LintPatch = lint_fixes.LintPatch;
const JsonEscapeFn = lint_fixes.JsonEscapeFn;

/// Safe auto-fix synthesis for Pass 17f & `E_A11Y_FOCUS_RING` (shared by LSP and `hull check/audit --fix`).
/// Leaves `E_UNUSED_MACHINE` / `E_UNUSED_TABLE` to interactive LSP code actions, matching `E_UNUSED_STYLE`/`E_UNUSED_ACTION`.
pub fn synthesizeSafeFix(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
    if (std.mem.eql(u8, diag.code, "E_EMPTY_ENUM")) return try computeEmptyEnum(gpa, src, unit, diag);
    if (std.mem.eql(u8, diag.code, "E_DUPLICATE_ENUM_VARIANT")) return try computeDuplicateEnumVariant(gpa, src, unit, diag);
    if (std.mem.eql(u8, diag.code, "E_A11Y_FOCUS_RING")) return try computeFocusRing(gpa, src, unit, diag);
    return null;
}

pub fn appendDataLintCodeActions(gpa: std.mem.Allocator, out: *std.ArrayList(u8), count: *usize, doc_uri: []const u8, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic, sline: u32, eline: u32, esc: JsonEscapeFn) !bool {
    const is_unused = std.mem.eql(u8, diag.code, "E_UNUSED_MACHINE") or std.mem.eql(u8, diag.code, "E_UNUSED_TABLE");
    if (!is_unused and !std.mem.eql(u8, diag.code, "E_EMPTY_ENUM") and !std.mem.eql(u8, diag.code, "E_DUPLICATE_ENUM_VARIANT") and !std.mem.eql(u8, diag.code, "E_A11Y_FOCUS_RING")) return false;
    const dl0 = diag.line -| 1;
    const dl1 = lexer.lineCol(src, @intCast(@min(diag.byte_end, src.len))).line -| 1;
    if (dl1 < sline or dl0 > eline) return true;
    if (is_unused) {
        try lint_fixes.emitPatchIfSome(gpa, out, count, doc_uri, src, try computeUnusedDataDecl(gpa, src, unit, diag, false), true, esc);
        try lint_fixes.emitPatchIfSome(gpa, out, count, doc_uri, src, try computeUnusedDataDecl(gpa, src, unit, diag, true), false, esc);
    } else try lint_fixes.emitPatchIfSome(gpa, out, count, doc_uri, src, try synthesizeSafeFix(gpa, src, unit, diag), true, esc);
    return true;
}

pub fn computeEmptyEnum(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
    const decls, const tokens = .{ &unit.parse.decls, &unit.tokens };
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    for (decls.items(.kind), decls.items(.name_id), decls.items(.name_tok), decls.items(.start_tok), decls.items(.body_start_tok), decls.items(.end_tok)) |k, nid, nt, st, bst, et| {
        if (k != .enum_decl or nt >= starts.len or starts[nt] != diag.byte_start) continue;
        if (bst >= et or et > starts.len or tags[bst] != .l_brace or tags[et - 1] != .r_brace) return null;
        const title = try std.fmt.allocPrint(gpa, "Add placeholder `Default` variant to enum '{s}'", .{unit.pool.slice(nid)});
        errdefer gpa.free(title);
        return try insertBeforeCloseBrace(gpa, src, tokens, st, bst, et - 1, "Default", title);
    }
    return null;
}

pub fn computeDuplicateEnumVariant(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
    const tokens, const decls = .{ &unit.tokens, &unit.parse.decls };
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const vtok = findTokAtByte(starts, diag.byte_start) orelse return null;

    var body_end: usize = tags.len;
    for (decls.items(.kind), decls.items(.body_start_tok), decls.items(.end_tok)) |k, bst, et| {
        if (k == .enum_decl and vtok > bst and et > bst and vtok < et - 1) { body_end = @min(@as(usize, et - 1), tags.len); break; }
    }

    var last_tok = vtok;
    var nxt = skipComments(tags, vtok + 1, body_end);
    if (nxt < body_end and tags[nxt] == .l_paren) {
        if (lint_fixes.findMatchingParen(tags, nxt, body_end)) |rp| { last_tok = rp; nxt = skipComments(tags, rp + 1, body_end); }
    } else if (nxt < body_end and tags[nxt] == .l_brace) {
        if (findMatchingBrace(tags, nxt, body_end)) |rb| { last_tok = rb; nxt = skipComments(tags, rb + 1, body_end); }
    }
    if (nxt < body_end and tags[nxt] == .eq) {
        var k = nxt + 1;
        while (k < body_end and tags[k] != .comma and !lexer.hasNewlineBetween(src, tokens, nxt, k)) : (k += 1) {
            if (tags[k] != .comment) last_tok = k;
        }
    }

    const bs = @min(@as(usize, starts[vtok]), src.len);
    const be = @min(lexer.tokenEnd(src, tags[last_tok], starts[last_tok]), src.len);
    if (bs >= be) return null;
    const sp = itemDeleteSpan(src, bs, be);
    const title = try std.fmt.allocPrint(gpa, "Remove duplicate variant `{s}`", .{lexer.sliceOf(src, tokens, vtok)});
    errdefer gpa.free(title);
    return .{ .bs = sp.bs, .be = sp.be, .title = title, .replacement = try gpa.dupe(u8, "") };
}

pub fn computeUnusedDataDecl(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic, make_pub: bool) !?LintPatch {
    const decls, const tokens = .{ &unit.parse.decls, &unit.tokens };
    const tags, const starts, const is_pubs = .{ tokens.items(.tag), tokens.items(.start), decls.items(.is_pub) };
    for (decls.items(.kind), decls.items(.name_id), decls.items(.name_tok), decls.items(.start_tok), decls.items(.body_start_tok), decls.items(.end_tok), 0..) |k, nid, nt, st, bst, et, di| {
        if (nt >= starts.len or starts[nt] != diag.byte_start or is_pubs[di]) continue;
        if (bst >= et or et > starts.len or tags[bst] != .l_brace or tags[et - 1] != .r_brace) continue;
        const klabel = if (k == .machine and std.mem.eql(u8, diag.code, "E_UNUSED_MACHINE")) "machine" else if (k == .hull and std.mem.eql(u8, diag.code, "E_UNUSED_TABLE")) "slab" else continue;
        const dname = unit.pool.slice(nid);
        if (make_pub) {
            const st_byte = @min(@as(usize, starts[st]), src.len);
            const title = try std.fmt.allocPrint(gpa, "Make {s} '{s}' pub", .{ klabel, dname });
            errdefer gpa.free(title);
            return .{ .bs = st_byte, .be = st_byte, .title = title, .replacement = try gpa.dupe(u8, "pub ") };
        }
        const sp = declDeleteSpan(src, starts[st], lexer.tokenEnd(src, tags[et - 1], starts[et - 1]));
        const title = try std.fmt.allocPrint(gpa, "Remove unused {s} '{s}'", .{ klabel, dname });
        errdefer gpa.free(title);
        return .{ .bs = sp.bs, .be = sp.be, .title = title, .replacement = try gpa.dupe(u8, "") };
    }
    return null;
}

pub fn computeFocusRing(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
    const di = lint_fixes.enclosingStyleDecl(unit, diag.byte_start) orelse return null;
    const decls, const tokens = .{ &unit.parse.decls, &unit.tokens };
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const st: usize, const bst: usize, const et: usize = .{ decls.items(.start_tok)[di], decls.items(.body_start_tok)[di], decls.items(.end_tok)[di] };
    if (bst >= et or et > starts.len or tags[bst] != .l_brace or tags[et - 1] != .r_brace) return null;

    const ring_color = if (findStyleUsesTheme(src, tokens, st, bst)) |tname| try std.fmt.allocPrint(gpa, "{s}.ring", .{tname}) else try gpa.dupe(u8, "var(--ring)");
    defer gpa.free(ring_color);
    const fv_block = try std.fmt.allocPrint(gpa, "focus_visible {{ outline: None, ring: 2px {s} }}", .{ring_color});
    defer gpa.free(fv_block);

    var i: usize = bst + 1;
    while (i < et - 1) : (i += 1) {
        if (tags[i] != .kw_focus_visible) continue;
        const lb = skipComments(tags, i + 1, et - 1);
        if (lb >= et - 1 or tags[lb] != .l_brace) continue;
        const rb = findMatchingBrace(tags, lb, et) orelse continue;
        var has_prop = false;
        for (lb + 1..rb) |j| if (tags[j] == .colon) { has_prop = true; break; };
        if (!has_prop) {
            const title = try std.fmt.allocPrint(gpa, "Populate `focus_visible` ring ({s})", .{ring_color});
            errdefer gpa.free(title);
            return .{ .bs = @min(@as(usize, starts[i]), src.len), .be = @min(@as(usize, starts[rb]) + 1, src.len), .title = title, .replacement = try gpa.dupe(u8, fv_block) };
        }
        const ring_prop = try std.fmt.allocPrint(gpa, "ring: 2px {s}", .{ring_color});
        defer gpa.free(ring_prop);
        const title = try std.fmt.allocPrint(gpa, "Add `{s}` inside `focus_visible`", .{ring_prop});
        errdefer gpa.free(title);
        return try insertBeforeCloseBrace(gpa, src, tokens, i, lb, rb, ring_prop, title);
    }
    const title = try std.fmt.allocPrint(gpa, "Add `focus_visible` ring ({s})", .{ring_color});
    errdefer gpa.free(title);
    return try insertBeforeCloseBrace(gpa, src, tokens, st, bst, et - 1, fv_block, title);
}

fn insertBeforeCloseBrace(gpa: std.mem.Allocator, src: []const u8, tokens: *const lexer.TokenList, header_tok: usize, lb: usize, rb: usize, snippet: []const u8, title: []u8) !LintPatch {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const open_after = @min(@as(usize, starts[lb]) + 1, src.len);
    const close_byte = @min(@as(usize, starts[rb]), src.len);
    if (open_after > close_byte) return .{ .bs = close_byte, .be = close_byte, .title = title, .replacement = try gpa.dupe(u8, snippet) };

    if (std.mem.indexOfScalar(u8, src[open_after..close_byte], '\n') != null) {
        const ind = leadingWs(src, lineStart(src, @min(@as(usize, starts[header_tok]), src.len)));
        const close_ls = lineStart(src, close_byte);
        if (close_ls + leadingWs(src, close_ls).len == close_byte) {
            return .{ .bs = close_ls, .be = close_ls, .title = title, .replacement = try std.fmt.allocPrint(gpa, "{s}  {s}\n", .{ ind, snippet }) };
        }
        return .{ .bs = close_byte, .be = close_byte, .title = title, .replacement = try std.fmt.allocPrint(gpa, "\n{s}  {s}\n{s}", .{ ind, snippet, ind }) };
    }
    var last_tok: ?usize = null;
    for (lb + 1..rb) |ti| if (tags[ti] != .comment) { last_tok = ti; };
    const lt = last_tok orelse return .{ .bs = open_after, .be = close_byte, .title = title, .replacement = try std.fmt.allocPrint(gpa, " {s} ", .{snippet}) };
    const ins = @min(lexer.tokenEnd(src, tags[lt], starts[lt]), src.len);
    const repl = if (tags[lt] == .comma) try std.fmt.allocPrint(gpa, " {s}", .{snippet}) else try std.fmt.allocPrint(gpa, ", {s}", .{snippet});
    return .{ .bs = ins, .be = ins, .title = title, .replacement = repl };
}

fn findStyleUsesTheme(src: []const u8, tokens: *const lexer.TokenList, st: usize, bst: usize) ?[]const u8 {
    const tags = tokens.items(.tag);
    for (st..bst) |i| if (tags[i] == .kw_uses) {
        const nxt = skipComments(tags, i + 1, bst);
        if (nxt < bst and tags[nxt] == .ident) return lexer.sliceOf(src, tokens, nxt);
    };
    return null;
}

fn itemDeleteSpan(src: []const u8, bs: usize, be: usize) struct { bs: usize, be: usize } {
    const ls = lineStart(src, bs);
    const owns_prefix = (ls + leadingWs(src, ls).len == bs);
    const p = skipHws(src, be);
    const has_comma = p < src.len and src[p] == ',';
    const after_comma = if (has_comma) skipHws(src, p + 1) else p;
    var eol = after_comma;
    if (eol + 1 < src.len and src[eol] == '/' and src[eol + 1] == '/') {
        while (eol < src.len and src[eol] != '\n' and src[eol] != '\r') : (eol += 1) {}
    }
    const owns_suffix = (eol == src.len or src[eol] == '\n' or src[eol] == '\r');
    if (owns_prefix and owns_suffix) {
        if (!has_comma) if (prevNonWsByte(src, ls)) |ci| if (src[ci] == ',') return .{ .bs = ci, .be = eol };
        var de = advancePastNewline(src, eol);
        if (!has_comma) { const nxt = skipAllWs(src, de); if (nxt < src.len and src[nxt] == ',') de = skipHws(src, nxt + 1); }
        return .{ .bs = ls, .be = de };
    }
    if (has_comma) {
        const nxt = skipAllWs(src, after_comma);
        if (nxt < src.len and src[nxt] == '}') {
            if (prevNonWsByte(src, bs)) |ci| if (src[ci] == ',') return .{ .bs = ci, .be = p + 1 };
        } else if (owns_suffix) {
            if (prevNonHwsByte(src, bs)) |ci| if (src[ci] == ',') return .{ .bs = ci, .be = be };
        }
        return .{ .bs = bs, .be = after_comma };
    }
    if (prevNonWsByte(src, bs)) |ci| {
        if (src[ci] == ',') return .{ .bs = ci, .be = be };
        if (owns_prefix) return .{ .bs = if (p < src.len and src[p] == '}') ls else bs, .be = p };
        if (owns_suffix) return .{ .bs = if (prevNonHwsByte(src, bs)) |prev| prev + 1 else bs, .be = eol };
        if (prevNonHwsByte(src, bs)) |prev| return if (src[prev] != '{') .{ .bs = prev + 1, .be = be } else .{ .bs = bs, .be = p };
    }
    return .{ .bs = bs, .be = p };
}

fn declDeleteSpan(src: []const u8, ds_in: usize, de_in: usize) struct { bs: usize, be: usize } {
    var ds, var de = .{ @min(ds_in, src.len), @min(de_in, src.len) };
    const ls = lineStart(src, ds);
    if (ls + leadingWs(src, ls).len == ds) {
        var eol = skipHws(src, de);
        if (eol + 1 < src.len and src[eol] == '/' and src[eol + 1] == '/') while (eol < src.len and src[eol] != '\n' and src[eol] != '\r') : (eol += 1) {};
        if (eol < src.len and src[eol] == '\r') eol += 1;
        if (eol < src.len and src[eol] == '\n') { ds = ls; de = eol + 1; } else if (eol == src.len) { ds = ls; de = eol; }
    }
    return .{ .bs = ds, .be = de };
}

fn findTokAtByte(starts: []const u32, off: usize) ?usize { for (starts, 0..) |s, i| if (s == off) return i; return null; }
fn skipComments(tags: []const Tag, s: usize, lim: usize) usize { var i = s; while (i < lim and tags[i] == .comment) : (i += 1) {} return i; }
fn findMatchingBrace(tags: []const Tag, lb: usize, lim: usize) ?usize { var d: usize = 0; for (lb..lim) |i| if (tags[i] == .l_brace) { d += 1; } else if (tags[i] == .r_brace) { d -= 1; if (d == 0) return i; }; return null; }
fn lineStart(src: []const u8, off: usize) usize { var i = off; while (i > 0 and src[i - 1] != '\n') : (i -= 1) {} return i; }
fn leadingWs(src: []const u8, ls: usize) []const u8 { var i = ls; while (i < src.len and (src[i] == ' ' or src[i] == '\t')) : (i += 1) {} return src[ls..i]; }
fn skipHws(src: []const u8, pos: usize) usize { var i = pos; while (i < src.len and (src[i] == ' ' or src[i] == '\t')) : (i += 1) {} return i; }
fn skipAllWs(src: []const u8, pos: usize) usize { var i = pos; while (i < src.len and (src[i] == ' ' or src[i] == '\t' or src[i] == '\r' or src[i] == '\n')) : (i += 1) {} return i; }
fn prevNonWsByte(src: []const u8, pos: usize) ?usize { var i = pos; while (i > 0) { i -= 1; if (src[i] != ' ' and src[i] != '\t' and src[i] != '\r' and src[i] != '\n') return i; } return null; }
fn prevNonHwsByte(src: []const u8, pos: usize) ?usize { var i = pos; while (i > 0) { i -= 1; if (src[i] == '\n' or src[i] == '\r') return null; if (src[i] != ' ' and src[i] != '\t') return i; } return null; }
fn advancePastNewline(src: []const u8, eol: usize) usize { var p = eol; if (p < src.len and src[p] == '\r') p += 1; if (p < src.len and src[p] == '\n') p += 1; return p; }

test { _ = @import("tests_lsp_data_fixes.zig"); }
