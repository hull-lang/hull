//! Bool-flag state soup AST lint (`W_BOOL_STATE_SOUP`) for `lint_agent.zig`.
//! Flags multi-row `hull` tables (`Cap > 1`) declaring `>= 3` `bool` columns so
//! state machines use an explicit `enum` column and exhaustive `match`.
//! Pure Layer 1: imports ONLY `std`, `hull_syntax`, `layout.zig`, and `scan.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const scan = @import("scan.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;

pub fn checkHull(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    dname: []const u8,
    cap: u32,
    name_tok: u32,
    start: usize,
    end: usize,
    sink: DiagSink,
) !void {
    if (cap <= 1) return;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    var bool_cols: u32 = 0;
    var i = start;
    while (i < end) {
        if (tags[i] == .comment) {
            i += 1;
            continue;
        }
        if (tags[i] == .l_brace) {
            i = (scan.findMatchingBrace(tags, i, end) orelse end) + 1;
            continue;
        }
        if (tags[i] == .kw_when) {
            i = if (findBlockOpen(tags, i + 1, end)) |lb| (scan.findMatchingBrace(tags, lb, end) orelse end) + 1 else i + 1;
            continue;
        }
        if (tags[i] == .kw_derived) {
            const dn = scan.skipComments(tags, i + 1, end);
            const dc = scan.skipComments(tags, dn + 1, end);
            i = if (dc < end and tags[dc] == .colon) skipFieldValue(source, tokens, dc + 1, end) else dn;
            continue;
        }
        if (tags[i] == .kw_index) {
            i = skipFieldValue(source, tokens, i + 1, end);
            continue;
        }
        if (scan.isWordTag(tags[i])) {
            const col = scan.skipComments(tags, i + 1, end);
            if (col < end and tags[col] == .colon) {
                var ti = scan.skipComments(tags, col + 1, end);
                while (ti < end and tags[ti] == .annotation) {
                    ti = scan.skipComments(tags, ti + 1, end);
                    if (ti < end and tags[ti] == .l_paren) ti = scan.skipBalancedParens(tags, ti, end);
                    ti = scan.skipComments(tags, ti, end);
                }
                while (ti < end and tags[ti] == .l_bracket) {
                    while (ti < end and tags[ti] != .r_bracket) : (ti += 1) {}
                    if (ti < end) ti = scan.skipComments(tags, ti + 1, end);
                }
                if (ti < end and tags[ti] == .question) ti = scan.skipComments(tags, ti + 1, end);
                if (ti < end and tags[ti] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, ti), "bool")) {
                    bool_cols += 1;
                }
                i = skipFieldValue(source, tokens, col + 1, end);
                continue;
            }
        }
        i += 1;
    }
    if (bool_cols >= 3) {
        const bs = starts[name_tok];
        const be: u32 = @intCast(lexer.tokenEnd(source, tags[name_tok], bs));
        const ce = try sink.allocPrint(gpa, "hull '{s}[{d}]' declares {d} bool columns", .{ dname, cap, bool_cols });
        try sink.emit(
            gpa,
            source,
            bs,
            be,
            "W_BOOL_STATE_SOUP",
            "multi-row hull table declares 3 or more bool columns",
            ce,
            "Replace boolean state flags with an explicit `enum` column and exhaustive `match`.",
            null,
        );
    }
}

fn findBlockOpen(tags: []const Tag, start: usize, limit: usize) ?usize {
    var pdepth: usize = 0;
    for (start..limit) |i| {
        if (tags[i] == .l_paren) pdepth += 1 else if (tags[i] == .r_paren and pdepth > 0) pdepth -= 1 else if (tags[i] == .l_brace and pdepth == 0) return i;
    }
    return null;
}

fn skipFieldValue(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) usize {
    const tags = tokens.items(.tag);
    var pdepth: usize = 0;
    var kdepth: usize = 0;
    var bdepth: usize = 0;
    for (start..limit) |i| {
        switch (tags[i]) {
            .l_paren => { pdepth += 1; continue; },
            .r_paren => { if (pdepth > 0) pdepth -= 1; continue; },
            .l_bracket => { kdepth += 1; continue; },
            .r_bracket => { if (kdepth > 0) kdepth -= 1; continue; },
            .l_brace => { bdepth += 1; continue; },
            .r_brace => { if (bdepth > 0) bdepth -= 1; continue; },
            else => {},
        }
        if (pdepth != 0 or kdepth != 0 or bdepth != 0) continue;
        if (tags[i] == .comma) return i + 1;
        if (i > start and lexer.hasNewlineBetween(source, tokens, i - 1, i)) return i;
    }
    return limit;
}
