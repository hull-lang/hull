//! Parser and validator for `@layout(soa)` and `@layout(aosoa4)` table attributes.
//! Pure Layer 1: imports ONLY `std`, `lexer.zig`, and `ast.zig`.

const std = @import("std");
const lexer = @import("lexer.zig");
const ast = @import("ast.zig");

const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const ParseResult = ast.ParseResult;

pub const LayoutKind = enum(u8) {
    soa,
    aosoa4,
};

const LAYOUT_TIP = "Write `@layout(soa)` or `@layout(aosoa4)` directly before a `hull Name[Cap] { ... }` declaration.";

pub fn isLayoutAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return tokens.items(.tag)[idx] == .annotation and
        std.mem.eql(u8, lexer.sliceOf(source, tokens, idx), "@layout");
}

fn skipComments(tags: []const Tag, start: usize) usize {
    var i = start;
    while (i < tags.len and tags[i] == .comment) : (i += 1) {}
    return i;
}

fn consumeBalanced(tags: []const Tag, start: usize, open: Tag, close: Tag) ?u32 {
    if (start >= tags.len or tags[start] != open) return null;
    var depth: usize = 0;
    var i = start;
    while (i < tags.len and tags[i] != .eof) : (i += 1) {
        if (tags[i] == open) depth += 1 else if (tags[i] == close) {
            depth -= 1;
            if (depth == 0) return @intCast(i + 1);
        }
    }
    return null;
}

pub fn emitLayoutDiag(
    gpa: std.mem.Allocator,
    result: *ParseResult,
    source: []const u8,
    bs: u32,
    be: u32,
    msg: []const u8,
    ce: []const u8,
    tip: []const u8,
) !void {
    const lc = lexer.lineCol(source, bs);
    try result.diagnostics.append(gpa, .{
        .code = "E_LAYOUT_SYNTAX",
        .message = msg,
        .counterexample = ce,
        .tip = tip,
        .byte_start = bs,
        .byte_end = be,
        .line = lc.line,
        .col = lc.col,
        .fix = null,
    });
}

/// Parses `@layout(...)` arguments starting at the `(` token index. Returns token index after `)`.
pub fn parseLayoutArgs(
    gpa: std.mem.Allocator,
    result: *ParseResult,
    source: []const u8,
    tokens: *const TokenList,
    lp_idx: usize,
    layout_out: *LayoutKind,
) !usize {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const after_rp: usize = consumeBalanced(tags, lp_idx, .l_paren, .r_paren) orelse {
        try emitLayoutDiag(gpa, result, source, starts[lp_idx], starts[lp_idx] + 1, "unclosed `(` in `@layout(...)` attribute", "", LAYOUT_TIP);
        return lp_idx + 1;
    };
    const rp_idx = after_rp - 1;
    const args_end = starts[rp_idx] + 1;

    const cur = skipComments(tags, lp_idx + 1);
    if (cur >= rp_idx) {
        try emitLayoutDiag(gpa, result, source, starts[lp_idx], args_end, "`@layout(...)` requires a layout kind (`soa` or `aosoa4`)", "", LAYOUT_TIP);
        return after_rp;
    }
    if (tags[cur] != .ident) {
        const bs = starts[cur];
        const be: u32 = @intCast(lexer.tokenEnd(source, tags[cur], bs));
        try emitLayoutDiag(gpa, result, source, bs, be, "expected layout name (`soa` or `aosoa4`) inside `@layout(...)`", lexer.sliceOf(source, tokens, cur), LAYOUT_TIP);
        return after_rp;
    }
    const name = lexer.sliceOf(source, tokens, cur);
    const bs = starts[cur];
    const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
    const kind: LayoutKind = if (std.mem.eql(u8, name, "soa"))
        .soa
    else if (std.mem.eql(u8, name, "aosoa4"))
        .aosoa4
    else {
        try emitLayoutDiag(gpa, result, source, bs, be, "unknown `@layout(...)` kind; expected `soa` or `aosoa4`", name, LAYOUT_TIP);
        return after_rp;
    };
    const trailing = skipComments(tags, cur + 1);
    if (trailing != rp_idx) {
        const tbs = starts[trailing];
        const tbe: u32 = @intCast(lexer.tokenEnd(source, tags[trailing], tbs));
        try emitLayoutDiag(gpa, result, source, tbs, tbe, "unexpected extra tokens in `@layout(...)`", lexer.sliceOf(source, tokens, trailing), LAYOUT_TIP);
        return after_rp;
    }
    layout_out.* = kind;
    return after_rp;
}
