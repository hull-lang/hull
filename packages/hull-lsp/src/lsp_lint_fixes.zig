//! Synthesized quick-fixes for Pass 16 (`control_check`), Pass 17 (`lint_agent`),
//! Pass 17b (`lint_hygiene`), Pass 17c (`lint_dom_refs`), and Pass 17d (`lint_a11y_strict`):
//! - `E_DEAD_CONTROL`, `E_FIXED_MOBILE_WIDTH`, `E_HARDCODED_COLOR`, `E_EMPTY_BLOCK`
//! - `E_MISSING_LABEL`, `E_UNREACHABLE_CODE`, `E_UNUSED_STYLE`, `E_UNUSED_ACTION`
//! - `E_POSITIVE_TABINDEX`, `E_CONFLICTING_ROLE`, `E_IMG_ALT`, `E_UNSAFE_HREF`, `E_HEADING_SKIP` (in `lsp_dom_fixes.zig`)

const std = @import("std");
const syntax = @import("hull_syntax");
const dom_fixes = @import("lsp_dom_fixes.zig");
const data_fixes = @import("lsp_data_fixes.zig");
const style_fixes = @import("lsp_style_fixes.zig");

const lexer = syntax.lexer;
const ast = syntax.ast;
const Tag = lexer.Tag;

pub const JsonEscapeFn = fn (std.mem.Allocator, *std.ArrayList(u8), []const u8) anyerror!void;

pub const LintPatch = struct {
    bs: usize,
    be: usize,
    title: []u8,
    replacement: []u8,

    pub fn deinit(self: *LintPatch, gpa: std.mem.Allocator) void {
        gpa.free(self.title);
        gpa.free(self.replacement);
    }
};

/// Returns the preferred safe auto-fix for `hull check --fix`.
/// Leaves `E_UNUSED_*` to interactive LSP code actions.
pub fn synthesizeSafeFix(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
    if (std.mem.eql(u8, diag.code, "E_DEAD_CONTROL")) return try computeDeadControlPrimary(gpa, src, unit, diag);
    if (std.mem.eql(u8, diag.code, "E_FIXED_MOBILE_WIDTH")) return try computeFixedWidth(gpa, src, diag);
    if (std.mem.eql(u8, diag.code, "E_HARDCODED_COLOR")) return try computeHardcodedColor(gpa, src, unit, diag, 0);
    if (std.mem.eql(u8, diag.code, "E_EMPTY_BLOCK")) return try computeEmptyBlock(gpa, src, unit, diag);
    if (std.mem.eql(u8, diag.code, "E_MISSING_LABEL")) return try computeMissingLabel(gpa, src, unit, diag);
    if (std.mem.eql(u8, diag.code, "E_UNREACHABLE_CODE")) return try computeUnreachable(gpa, src, unit, diag);
    if (try dom_fixes.synthesizeSafeFix(gpa, src, unit, diag)) |p| return p;
    if (try data_fixes.synthesizeSafeFix(gpa, src, unit, diag)) |p| return p;
    if (try style_fixes.synthesizeSafeFix(gpa, src, unit, diag)) |p| return p;
    return null;
}

pub fn enclosingStyleDecl(unit: *const syntax.ParsedUnit, byte_off: usize) ?usize {
    const decls, const starts = .{ &unit.parse.decls, unit.tokens.items(.start) };
    for (decls.items(.kind), decls.items(.body_start_tok), decls.items(.end_tok), 0..) |k, bst, et, di| {
        if (k != .style or bst >= starts.len or et == 0 or et - 1 >= starts.len) continue;
        if (byte_off >= starts[bst] and byte_off <= starts[et - 1]) return di;
    }
    return null;
}

pub fn appendLintCodeActions(gpa: std.mem.Allocator, out: *std.ArrayList(u8), count: *usize, doc_uri: []const u8, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic, sline: u32, eline: u32, esc: JsonEscapeFn) !bool {
    if (try dom_fixes.appendDomLintCodeActions(gpa, out, count, doc_uri, src, unit, diag, sline, eline, esc)) return true;
    const is_dead, const is_width = .{ std.mem.eql(u8, diag.code, "E_DEAD_CONTROL"), std.mem.eql(u8, diag.code, "E_FIXED_MOBILE_WIDTH") };
    const is_color, const is_empty = .{ std.mem.eql(u8, diag.code, "E_HARDCODED_COLOR"), std.mem.eql(u8, diag.code, "E_EMPTY_BLOCK") };
    const is_label, const is_unreach = .{ std.mem.eql(u8, diag.code, "E_MISSING_LABEL"), std.mem.eql(u8, diag.code, "E_UNREACHABLE_CODE") };
    const is_unused = std.mem.eql(u8, diag.code, "E_UNUSED_STYLE") or std.mem.eql(u8, diag.code, "E_UNUSED_ACTION");
    if (!is_dead and !is_width and !is_color and !is_empty and !is_label and !is_unreach and !is_unused) return false;

    const dl0 = diag.line -| 1;
    const dl1 = lexer.lineCol(src, @intCast(@min(diag.byte_end, src.len))).line -| 1;
    if (dl1 < sline or dl0 > eline) return true;

    if (is_dead) try emitDeadControlFixes(gpa, out, count, doc_uri, src, unit, diag, esc)
    else if (is_width) try emitPatchIfSome(gpa, out, count, doc_uri, src, try computeFixedWidth(gpa, src, diag), true, esc)
    else if (is_color) {
        try emitPatchIfSome(gpa, out, count, doc_uri, src, try computeHardcodedColor(gpa, src, unit, diag, 0), true, esc);
        try emitPatchIfSome(gpa, out, count, doc_uri, src, try computeHardcodedColor(gpa, src, unit, diag, 1), false, esc);
    } else if (is_empty) try emitPatchIfSome(gpa, out, count, doc_uri, src, try computeEmptyBlock(gpa, src, unit, diag), true, esc)
    else if (is_label) try emitPatchIfSome(gpa, out, count, doc_uri, src, try computeMissingLabel(gpa, src, unit, diag), true, esc)
    else if (is_unreach) try emitPatchIfSome(gpa, out, count, doc_uri, src, try computeUnreachable(gpa, src, unit, diag), true, esc)
    else try emitUnusedDeclFixes(gpa, out, count, doc_uri, src, unit, diag, esc);
    return true;
}

pub fn emitPatchIfSome(gpa: std.mem.Allocator, out: *std.ArrayList(u8), count: *usize, doc_uri: []const u8, src: []const u8, maybe_patch: ?LintPatch, pref: bool, esc: JsonEscapeFn) !void {
    var p = maybe_patch orelse return;
    defer p.deinit(gpa);
    try emitEdit(gpa, out, count, doc_uri, src, p.bs, p.be, p.title, p.replacement, pref, esc);
}

fn computeDeadControlPrimary(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
    const tokens = &unit.tokens;
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const elem_tok = findTokAtByte(starts, diag.byte_start) orelse return null;
    const elem_name = lexer.sliceOf(src, tokens, elem_tok);
    const lp = skipComments(tags, elem_tok + 1, tags.len);
    if (lp >= tags.len or tags[lp] != .l_paren) return null;
    const rp = findMatchingParen(tags, lp, tags.len) orelse return null;

    if (std.mem.eql(u8, elem_name, "Link")) {
        if (findPropValueSpan(src, tokens, lp + 1, rp, "href")) |sp| {
            const title = try gpa.dupe(u8, "Set Link destination (href: \"/\")");
            errdefer gpa.free(title);
            return .{ .bs = sp.bs, .be = sp.be, .title = title, .replacement = try gpa.dupe(u8, "\"/\"") };
        }
        const ins = try buildPropInsert(gpa, src, tokens, lp, rp, "to: \"/\"");
        errdefer gpa.free(ins.repl);
        return .{ .bs = ins.bs, .be = ins.be, .title = try gpa.dupe(u8, "Add Link destination (to: \"/\")"), .replacement = ins.repl };
    }
    return try computeDisablePatch(gpa, src, tokens, lp, rp, "Mark Button as disabled (disabled: true)");
}

fn emitDeadControlFixes(gpa: std.mem.Allocator, out: *std.ArrayList(u8), count: *usize, doc_uri: []const u8, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic, esc: JsonEscapeFn) !void {
    const tokens = &unit.tokens;
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const elem_tok = findTokAtByte(starts, diag.byte_start) orelse return;
    const elem_name = lexer.sliceOf(src, tokens, elem_tok);
    const lp = skipComments(tags, elem_tok + 1, tags.len);
    if (lp >= tags.len or tags[lp] != .l_paren) return;
    const rp = findMatchingParen(tags, lp, tags.len) orelse return;

    try emitPatchIfSome(gpa, out, count, doc_uri, src, try computeDeadControlPrimary(gpa, src, unit, diag), true, esc);
    if (std.mem.eql(u8, elem_name, "Link")) {
        try emitPatchIfSome(gpa, out, count, doc_uri, src, try computeDisablePatch(gpa, src, tokens, lp, rp, "Mark Link as disabled (disabled: true)"), false, esc);
    } else if (findPropValueSpan(src, tokens, lp + 1, rp, "data_hull_cmd")) |sp| {
        try emitEdit(gpa, out, count, doc_uri, src, sp.bs, sp.be, "Wire Button command (data_hull_cmd: \"todo\")", "\"todo\"", false, esc);
    } else {
        const ins = try buildPropInsert(gpa, src, tokens, lp, rp, "data_hull_cmd: \"todo\"");
        defer gpa.free(ins.repl);
        try emitEdit(gpa, out, count, doc_uri, src, ins.bs, ins.be, "Wire Button command (data_hull_cmd: \"todo\")", ins.repl, false, esc);
    }
}

fn computeDisablePatch(gpa: std.mem.Allocator, src: []const u8, tokens: *const lexer.TokenList, lp: usize, rp: usize, title: []const u8) !LintPatch {
    if (findPropValueSpan(src, tokens, lp + 1, rp, "disabled")) |sp| {
        const repl = try gpa.dupe(u8, "true");
        errdefer gpa.free(repl);
        return .{ .bs = sp.bs, .be = sp.be, .title = try gpa.dupe(u8, title), .replacement = repl };
    }
    const ins = try buildPropInsert(gpa, src, tokens, lp, rp, "disabled: true");
    errdefer gpa.free(ins.repl);
    return .{ .bs = ins.bs, .be = ins.be, .title = try gpa.dupe(u8, title), .replacement = ins.repl };
}

pub fn buildPropInsert(gpa: std.mem.Allocator, src: []const u8, tokens: *const lexer.TokenList, lp: usize, rp: usize, prop: []const u8) !struct { bs: usize, be: usize, repl: []u8 } {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var last_tok: ?usize = null;
    for (lp + 1..rp) |ti| if (tags[ti] != .comment) { last_tok = ti; };
    const lt = last_tok orelse return .{ .bs = starts[rp], .be = starts[rp], .repl = try gpa.dupe(u8, prop) };
    const ins = lexer.tokenEnd(src, tags[lt], starts[lt]);
    const has_nl = std.mem.indexOfScalar(u8, src[ins..@min(@as(usize, starts[rp]), src.len)], '\n') != null;
    const is_comma = tags[lt] == .comma;
    const text = if (has_nl) blk: {
        const ind = leadingWs(src, lineStart(src, starts[lt]));
        break :blk if (is_comma) try std.fmt.allocPrint(gpa, "\n{s}{s},", .{ ind, prop }) else try std.fmt.allocPrint(gpa, ",\n{s}{s}", .{ ind, prop });
    } else if (is_comma) try std.fmt.allocPrint(gpa, " {s}", .{prop}) else try std.fmt.allocPrint(gpa, ", {s}", .{prop});
    return .{ .bs = ins, .be = ins, .repl = text };
}

fn computeFixedWidth(gpa: std.mem.Allocator, src: []const u8, diag: ast.Diagnostic) !LintPatch {
    const bs, const be = .{ @min(@as(usize, diag.byte_start), src.len), @min(@as(usize, diag.byte_end), src.len) };
    const ins = if (be < src.len and src[be] == ',') be + 1 else be;
    const ls = lineStart(src, bs);
    const indent = leadingWs(src, ls);
    const pad: []const u8 = if (ls + indent.len < bs) "  " else "";
    const title = try gpa.dupe(u8, "Insert responsive mobile clamp (max_w: Full)");
    errdefer gpa.free(title);
    return .{ .bs = ins, .be = ins, .title = title, .replacement = try std.fmt.allocPrint(gpa, "\n{s}{s}max_w: Full", .{ indent, pad }) };
}

fn computeHardcodedColor(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic, idx: usize) !?LintPatch {
    const bs, const be = .{ @min(@as(usize, diag.byte_start), src.len), @min(@as(usize, diag.byte_end), src.len) };
    if (bs >= be) return null;
    const theme_name = resolveStyleTheme(src, unit, bs);
    const prefer_surface = std.mem.eql(u8, findPropNameBefore(src, &unit.tokens, bs) orelse "", "bg");
    const order = if (prefer_surface) [2][]const u8{ "surface", "primary" } else [2][]const u8{ "primary", "surface" };
    const repl = try std.fmt.allocPrint(gpa, "{s}.{s}", .{ theme_name, order[idx] });
    errdefer gpa.free(repl);
    return .{ .bs = bs, .be = be, .title = try std.fmt.allocPrint(gpa, "Replace hardcoded color with `{s}`", .{repl}), .replacement = repl };
}

fn computeEmptyBlock(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
    const decls, const starts = .{ &unit.parse.decls, unit.tokens.items(.start) };
    for (decls.items(.kind), decls.items(.name_id), decls.items(.start_tok), decls.items(.body_start_tok)) |k, nid, st, bst| {
        if (bst >= starts.len or starts[bst] != diag.byte_start) continue;
        const sp = declDeleteSpan(src, starts[st], diag.byte_end);
        const klabel = switch (k) { .action => "action", .style => "style", .view => "view", .theme => "theme", else => "block" };
        return .{ .bs = sp.bs, .be = sp.be, .title = try std.fmt.allocPrint(gpa, "Delete empty {s} '{s}' declaration", .{ klabel, unit.pool.slice(nid) }), .replacement = try gpa.dupe(u8, "") };
    }
    return null;
}

fn computeMissingLabel(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
    const tokens = &unit.tokens;
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const tok0 = findTokAtByte(starts, diag.byte_start) orelse return null;
    const is_canvas = tags[tok0] == .annotation;
    const elem_tok = if (is_canvas) skipComments(tags, tok0 + 1, tags.len) else tok0;
    if (elem_tok >= tags.len) return null;
    const lp = skipComments(tags, elem_tok + 1, tags.len);
    if (lp >= tags.len or tags[lp] != .l_paren) return null;
    const rp = findMatchingParen(tags, lp, tags.len) orelse return null;

    const val = if (is_canvas) "\"Chart\"" else "\"Field\"";
    const prop = if (is_canvas) "label: \"Chart\"" else "label: \"Field\"";
    const title = try std.fmt.allocPrint(gpa, "Add accessible label ({s})", .{prop});
    errdefer gpa.free(title);
    if (findPropValueSpan(src, tokens, lp + 1, rp, "label")) |sp| {
        return .{ .bs = sp.bs, .be = sp.be, .title = title, .replacement = try gpa.dupe(u8, val) };
    }
    const ins = try buildPropInsert(gpa, src, tokens, lp, rp, prop);
    return .{ .bs = ins.bs, .be = ins.be, .title = title, .replacement = ins.repl };
}

fn computeUnreachable(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic) !?LintPatch {
    const tokens = &unit.tokens;
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const dead = findTokAtByte(starts, diag.byte_start) orelse return null;
    var depth: usize, var last: usize, var j: usize = .{ 0, dead, dead };
    while (j < tags.len) : (j += 1) {
        const t = tags[j];
        if (t == .comment) continue;
        if (depth == 0) {
            if (t == .r_brace) break;
            if (j > dead and ((lexer.hasNewlineBetween(src, tokens, last, j) and !isUnreachContBefore(tags[last]) and !isUnreachContAfter(t)) or isStmtStartKw(t))) break;
        }
        switch (t) {
            .l_paren, .l_brace, .l_bracket => depth += 1,
            .r_paren, .r_brace, .r_bracket => depth -|= 1,
            else => {},
        }
        last = j;
    }
    var ds, var de = .{ @min(@as(usize, starts[dead]), src.len), @min(lexer.tokenEnd(src, tags[last], starts[last]), src.len) };
    const ls = lineStart(src, ds);
    const owns_prefix = (ls + leadingWs(src, ls).len == ds);
    var eol = de;
    while (eol < src.len and (src[eol] == ' ' or src[eol] == '\t')) : (eol += 1) {}
    if (eol + 1 < src.len and src[eol] == '/' and src[eol + 1] == '/') {
        while (eol < src.len and src[eol] != '\n' and src[eol] != '\r') : (eol += 1) {}
    }
    if (owns_prefix) {
        if (eol < src.len and src[eol] == '\r') eol += 1;
        if (eol < src.len and src[eol] == '\n') { ds = ls; de = eol + 1; } else if (eol == src.len or src[eol] == '}') { ds = ls; de = eol; }
    } else if (ds > 0 and (src[ds - 1] == ' ' or src[ds - 1] == '\t')) {
        ds -= 1;
    }
    return .{ .bs = ds, .be = de, .title = try gpa.dupe(u8, "Remove unreachable statement"), .replacement = try gpa.dupe(u8, "") };
}

fn emitUnusedDeclFixes(gpa: std.mem.Allocator, out: *std.ArrayList(u8), count: *usize, doc_uri: []const u8, src: []const u8, unit: *const syntax.ParsedUnit, diag: ast.Diagnostic, esc: JsonEscapeFn) !void {
    const decls, const tokens = .{ &unit.parse.decls, &unit.tokens };
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    for (decls.items(.kind), decls.items(.name_id), decls.items(.name_tok), decls.items(.start_tok), decls.items(.end_tok)) |k, nid, nt, st, et| {
        if (nt >= starts.len or starts[nt] != diag.byte_start or et == 0 or et - 1 >= starts.len) continue;
        const klabel = if (k == .style) "style" else if (k == .action) "action" else continue;
        const dname = unit.pool.slice(nid);
        const sp = declDeleteSpan(src, starts[st], lexer.tokenEnd(src, tags[et - 1], starts[et - 1]));
        const rm_title = try std.fmt.allocPrint(gpa, "Remove unused {s} '{s}'", .{ klabel, dname });
        defer gpa.free(rm_title);
        try emitEdit(gpa, out, count, doc_uri, src, sp.bs, sp.be, rm_title, "", true, esc);

        const pub_title = try std.fmt.allocPrint(gpa, "Make {s} '{s}' pub", .{ klabel, dname });
        defer gpa.free(pub_title);
        const st_byte = @min(@as(usize, starts[st]), src.len);
        try emitEdit(gpa, out, count, doc_uri, src, st_byte, st_byte, pub_title, "pub ", false, esc);
        return;
    }
}

fn declDeleteSpan(src: []const u8, ds_in: usize, de_in: usize) struct { bs: usize, be: usize } {
    var ds, var de = .{ @min(ds_in, src.len), @min(de_in, src.len) };
    const ls = lineStart(src, ds);
    if (ls + leadingWs(src, ls).len == ds) {
        var eol = de;
        while (eol < src.len and (src[eol] == ' ' or src[eol] == '\t')) : (eol += 1) {}
        if (eol < src.len and src[eol] == '\r') eol += 1;
        if (eol < src.len and src[eol] == '\n') { ds = ls; de = eol + 1; } else if (eol == src.len) { ds = ls; de = eol; }
    }
    return .{ .bs = ds, .be = de };
}

fn emitEdit(gpa: std.mem.Allocator, out: *std.ArrayList(u8), count: *usize, doc_uri: []const u8, src: []const u8, bs: usize, be: usize, title: []const u8, repl: []const u8, pref: bool, esc: JsonEscapeFn) !void {
    const slc, const elc = .{ lexer.lineCol(src, @intCast(bs)), lexer.lineCol(src, @intCast(be)) };
    if (count.* > 0) try out.append(gpa, ',');
    count.* += 1;
    try out.appendSlice(gpa, "{\"title\":");
    try esc(gpa, out, title);
    try out.print(gpa, ",\"kind\":\"quickfix\",\"isPreferred\":{s},\"edit\":{{\"changes\":{{", .{if (pref) "true" else "false"});
    try esc(gpa, out, doc_uri);
    try out.print(gpa, ":[{{\"range\":{{\"start\":{{\"line\":{d},\"character\":{d}}},\"end\":{{\"line\":{d},\"character\":{d}}}}},\"newText\":", .{ slc.line -| 1, slc.col -| 1, elc.line -| 1, elc.col -| 1 });
    try esc(gpa, out, repl);
    try out.appendSlice(gpa, "}]}}}");
}

fn resolveStyleTheme(src: []const u8, unit: *const syntax.ParsedUnit, byte_off: usize) []const u8 {
    const decls, const tokens = .{ &unit.parse.decls, &unit.tokens };
    const tags = tokens.items(.tag);
    if (enclosingStyleDecl(unit, byte_off)) |di| {
        const st, const bst = .{ decls.items(.start_tok)[di], decls.items(.body_start_tok)[di] };
        var i: usize = st;
        while (i < bst) : (i += 1) if (tags[i] == .kw_uses) {
            const nxt = skipComments(tags, i + 1, bst);
            if (nxt < bst and tags[nxt] == .ident) return lexer.sliceOf(src, tokens, nxt);
        };
    }
    for (decls.items(.kind), decls.items(.name_id)) |k, nid| if (k == .theme) return unit.pool.slice(nid);
    return "Theme";
}

fn findPropNameBefore(src: []const u8, tokens: *const lexer.TokenList, byte_off: usize) ?[]const u8 {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var idx = findTokAtByte(starts, byte_off) orelse return null;
    while (idx > 0) {
        idx -= 1;
        if (tags[idx] == .l_brace or tags[idx] == .r_brace) return null;
        if (tags[idx] == .colon) {
            var k = idx;
            while (k > 0) { k -= 1; if (tags[k] != .comment) return lexer.sliceOf(src, tokens, k); }
            return null;
        }
    }
    return null;
}

fn findPropValueSpan(src: []const u8, tokens: *const lexer.TokenList, start: usize, end: usize, name: []const u8) ?struct { bs: usize, be: usize } {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var depth: usize, var i: usize = .{ 0, start };
    while (i < end) : (i += 1) {
        if (tags[i] == .l_paren or tags[i] == .l_brace or tags[i] == .l_bracket) { depth += 1; continue; }
        if (tags[i] == .r_paren or tags[i] == .r_brace or tags[i] == .r_bracket) { depth -|= 1; continue; }
        if (depth != 0 or !std.mem.eql(u8, lexer.sliceOf(src, tokens, i), name)) continue;
        const col = skipComments(tags, i + 1, end);
        if (col >= end or tags[col] != .colon) continue;
        const vs = skipComments(tags, col + 1, end);
        if (vs >= end) return null;
        var ve, var last, var vd: usize = .{ vs, vs, 0 };
        while (ve < end) : (ve += 1) {
            if (tags[ve] == .l_paren or tags[ve] == .l_brace or tags[ve] == .l_bracket) { vd += 1; last = ve; }
            else if (tags[ve] == .r_paren or tags[ve] == .r_brace or tags[ve] == .r_bracket) { vd -|= 1; last = ve; }
            else if (vd == 0 and tags[ve] == .comma) break
            else if (tags[ve] != .comment) { last = ve; }
        }
        return .{ .bs = starts[vs], .be = lexer.tokenEnd(src, tags[last], starts[last]) };
    }
    return null;
}

fn isUnreachContBefore(t: Tag) bool { return switch (t) { .plus, .minus, .star, .slash, .dot, .comma, .kw_and, .kw_or, .eq, .plus_eq, .minus_eq, .caret_eq, .eq_eq, .bang_eq, .lt, .gt, .lt_eq, .gt_eq, .amp, .pipe, .caret => true, else => false }; }
fn isUnreachContAfter(t: Tag) bool { return switch (t) { .plus, .star, .slash, .dot, .kw_and, .kw_or, .eq_eq, .bang_eq, .lt, .gt, .lt_eq, .gt_eq, .amp, .pipe, .caret => true, else => false }; }
fn isStmtStartKw(t: Tag) bool { return switch (t) { .kw_let, .kw_if, .kw_for, .kw_each, .kw_match, .kw_return, .kw_emit, .kw_dispatch, .kw_assert => true, else => false }; }
fn findTokAtByte(starts: []const u32, off: usize) ?usize { for (starts, 0..) |s, i| if (s == off) return i; return null; }
fn skipComments(tags: []const Tag, s: usize, lim: usize) usize { var i = s; while (i < lim and tags[i] == .comment) : (i += 1) {} return i; }
pub fn findMatchingParen(tags: []const Tag, lp: usize, lim: usize) ?usize { var d: usize = 0; for (lp..lim) |i| if (tags[i] == .l_paren) { d += 1; } else if (tags[i] == .r_paren) { d -= 1; if (d == 0) return i; }; return null; }
fn lineStart(src: []const u8, off: usize) usize { var i = off; while (i > 0 and src[i - 1] != '\n') : (i -= 1) {} return i; }
fn leadingWs(src: []const u8, ls: usize) []const u8 { var i = ls; while (i < src.len and (src[i] == ' ' or src[i] == '\t')) : (i += 1) {} return src[ls..i]; }

test {
    _ = dom_fixes;
    _ = data_fixes;
    _ = style_fixes;
}

test "lsp_lint_fixes: JSON-RPC codeAction edits clear all Pass 16, 17, and 17b lint rules" {
    const root = @import("root.zig");
    const features = @import("lsp_features.zig");
    const gpa = std.testing.allocator;
    const uri = "file:///ws/app/lint.hull";

    const cases = [_]struct { src: []const u8, code: []const u8, needle: []const u8, expect_sub: []const u8 }{
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Button(label: \"Save\")\n  }\n}\n", .code = "E_DEAD_CONTROL", .needle = "disabled: true", .expect_sub = "Button(label: \"Save\", disabled: true)" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Button(\n      label: \"Multi\"\n    )\n  }\n}\n", .code = "E_DEAD_CONTROL", .needle = "disabled: true", .expect_sub = "label: \"Multi\",\n      disabled: true" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Button(label: \"Run\")\n  }\n}\n", .code = "E_DEAD_CONTROL", .needle = "data_hull_cmd", .expect_sub = "data_hull_cmd: \"todo\"" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Button(disabled: false, label: \"Retry\")\n  }\n}\n", .code = "E_DEAD_CONTROL", .needle = "disabled: true", .expect_sub = "Button(disabled: true, label: \"Retry\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Link(href: \"#\", label: \"Docs\")\n  }\n}\n", .code = "E_DEAD_CONTROL", .needle = "href: \"/\"", .expect_sub = "Link(href: \"/\", label: \"Docs\")" },
        .{ .src = "style Card {\n  w: 480px\n}\n", .code = "E_FIXED_MOBILE_WIDTH", .needle = "max_w: Full", .expect_sub = "w: 480px\n  max_w: Full\n" },
        .{ .src = "style Panel {\n  min_w: 640px\n}\n", .code = "E_FIXED_MOBILE_WIDTH", .needle = "max_w: Full", .expect_sub = "min_w: 640px\n  max_w: Full\n" },
        .{ .src = "style Box {\n  bg: #ff0000\n}\n", .code = "E_HARDCODED_COLOR", .needle = "Theme.surface", .expect_sub = "bg: Theme.surface" },
        .{ .src = "style Accent {\n  fg: rgb(12, 34, 56)\n}\n", .code = "E_HARDCODED_COLOR", .needle = "Theme.primary", .expect_sub = "fg: Theme.primary" },
        .{ .src = "theme Base { bg: #ffffff, surface: #f4f4f5, primary: #2563eb }\nstyle Tile {\n  bg: #ff0000\n}\n", .code = "E_HARDCODED_COLOR", .needle = "Base.surface", .expect_sub = "bg: Base.surface" },
        .{ .src = "action stub() {}\nhull State { x: u32 }\n", .code = "E_EMPTY_BLOCK", .needle = "Delete empty action 'stub'", .expect_sub = "hull State { x: u32 }" },
        .{ .src = "style EmptyS {\n  // todo\n}\nhull State { x: u32 }\n", .code = "E_EMPTY_BLOCK", .needle = "Delete empty style 'EmptyS'", .expect_sub = "hull State { x: u32 }" },
        .{ .src = "hull M[4, ring] { x: [4]f32 }\nview V(m: M) {\n  @dom Stack(role: Main) {\n    @canvas Canvas(role: Img) { Path(data: m.x) }\n  }\n}\n", .code = "E_MISSING_LABEL", .needle = "label: \"Chart\"", .expect_sub = "@canvas Canvas(role: Img, label: \"Chart\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Input(placeholder: \"Email\", type: \"email\")\n  }\n}\n", .code = "E_MISSING_LABEL", .needle = "label: \"Field\"", .expect_sub = "Input(placeholder: \"Email\", type: \"email\", label: \"Field\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Input(label: \"   \", type: \"text\")\n  }\n}\n", .code = "E_MISSING_LABEL", .needle = "label: \"Field\"", .expect_sub = "Input(label: \"Field\", type: \"text\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Textarea(placeholder: \"Bio\")\n  }\n}\n", .code = "E_MISSING_LABEL", .needle = "label: \"Field\"", .expect_sub = "Textarea(placeholder: \"Bio\", label: \"Field\")" },
        .{ .src = "view V() {\n  @dom Stack(role: Main) {\n    Select(id: \"country\")\n  }\n}\n", .code = "E_MISSING_LABEL", .needle = "label: \"Field\"", .expect_sub = "Select(id: \"country\", label: \"Field\")" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S) effects pure {\n  return\n  s.x = 1\n}\n", .code = "E_UNREACHABLE_CODE", .needle = "Remove unreachable statement", .expect_sub = "  return\n}\n" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S) effects pure { return\n s.x = 1 }\n", .code = "E_UNREACHABLE_CODE", .needle = "Remove unreachable statement", .expect_sub = "{ return\n}\n" },
        .{ .src = "style DeadCard { gap: 8px }\nview H() { @dom Stack(role: Main) { Text(label: \"A\", value: 1) } }\nroute \"/\" { view: H }\n", .code = "E_UNUSED_STYLE", .needle = "Remove unused style 'DeadCard'", .expect_sub = "view H()" },
        .{ .src = "style DeadCard { gap: 8px }\nview H() { @dom Stack(role: Main) { Text(label: \"A\", value: 1) } }\nroute \"/\" { view: H }\n", .code = "E_UNUSED_STYLE", .needle = "Make style 'DeadCard' pub", .expect_sub = "pub style DeadCard" },
        .{ .src = "hull S { x: u32 }\naction ghost(s: mut S) effects pure { s.x += 1 }\nview V(s: S) { @dom Stack(role: Main) { Text(label: \"X\", value: s.x) } }\n", .code = "E_UNUSED_ACTION", .needle = "Remove unused action 'ghost'", .expect_sub = "view V(s: S)" },
        .{ .src = "hull S { x: u32 }\naction ghost(s: mut S) effects pure { s.x += 1 }\nview V(s: S) { @dom Stack(role: Main) { Text(label: \"X\", value: s.x) } }\n", .code = "E_UNUSED_ACTION", .needle = "Make action 'ghost' pub", .expect_sub = "pub action ghost" },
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

        const ca_req = try std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"textDocument/codeAction\",\"params\":{{\"textDocument\":{{\"uri\":\"{s}\"}},\"range\":{{\"start\":{{\"line\":0,\"character\":0}},\"end\":{{\"line\":10,\"character\":0}}}}}}}}", .{ idx + 1, uri });
        defer gpa.free(ca_req);
        const ca_resp = (try srv.handleMessage(gpa, ca_req)).?;
        defer gpa.free(ca_resp);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, ca_resp, .{});
        defer parsed.deinit();

        var applied: ?[]u8 = null;
        defer if (applied) |a| gpa.free(a);
        for (parsed.value.object.get("result").?.array.items) |act| {
            if (std.mem.indexOf(u8, act.object.get("title").?.string, c.needle) == null) continue;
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
