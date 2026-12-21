//! Shared zero-I/O token scanning & parsing helpers for `hull-ir`.

const std = @import("std");
const syntax = @import("hull_syntax");

const lexer = syntax.lexer;
const ast = syntax.ast;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

pub const ParamSpec = struct {
    name: []const u8,
    type_name: []const u8,
    is_optional: bool = false,
    is_mut: bool = false,
};

pub fn parseParams(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    out: *std.ArrayList(ParamSpec),
) !void {
    const tags = tokens.items(.tag);
    var i = start;
    var depth: usize = 0;
    while (i < end) : (i += 1) {
        if (tags[i] == .l_paren or tags[i] == .l_bracket) {
            depth += 1;
            continue;
        }
        if (tags[i] == .r_paren or tags[i] == .r_bracket) {
            if (depth > 0) depth -= 1;
            continue;
        }
        if (depth == 0 and isWordTag(tags[i])) {
            const c = skipComments(tags, i + 1, end);
            if (c < end and tags[c] == .colon) {
                var t = skipComments(tags, c + 1, end);
                var is_mut = false;
                var is_opt = false;
                if (t < end and tags[t] == .kw_mut) {
                    is_mut = true;
                    t = skipComments(tags, t + 1, end);
                }
                if (t < end and tags[t] == .question) {
                    is_opt = true;
                    t = skipComments(tags, t + 1, end);
                }
                if (t < end and isWordTag(tags[t])) {
                    try out.append(gpa, .{
                        .name = lexer.sliceOf(source, tokens, i),
                        .type_name = lexer.sliceOf(source, tokens, t),
                        .is_optional = is_opt,
                        .is_mut = is_mut,
                    });
                    i = t;
                }
            }
        }
    }
}

pub fn sliceRange(source: []const u8, tokens: *const TokenList, start: usize, end: usize) []const u8 {
    const end_clamped = @min(end, tokens.len);
    if (start >= end_clamped) return "";
    const bs = tokens.items(.start)[start];
    const last = end_clamped - 1;
    const be = lexer.tokenEnd(source, tokens.items(.tag)[last], tokens.items(.start)[last]);
    if (be < bs or be > source.len) return "";
    return source[bs..be];
}

pub fn parseByteSize(text: []const u8) ?u64 {
    if (text.len == 0) return null;
    var val: u64 = 0;
    var digits: usize = 0;
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        if (c == '_') continue;
        if (c >= '0' and c <= '9') {
            val = std.math.mul(u64, val, 10) catch return null;
            val = std.math.add(u64, val, c - '0') catch return null;
            digits += 1;
        } else break;
    }
    if (digits == 0) return null;
    const suf = text[i..];
    const mult: u64 = if (suf.len == 0 or std.mem.eql(u8, suf, "B")) 1 else if (std.mem.eql(u8, suf, "KB")) 1024 else if (std.mem.eql(u8, suf, "MB")) 1024 * 1024 else if (std.mem.eql(u8, suf, "GB")) 1024 * 1024 * 1024 else return null;
    return std.math.mul(u64, val, mult) catch null;
}

pub fn parseDurationMs(text: []const u8) ?u32 {
    if (text.len == 0) return null;
    const num = ast.parseUnsignedStripUnderscore(text) orelse return null;
    var i: usize = 0;
    while (i < text.len and ((text[i] >= '0' and text[i] <= '9') or text[i] == '_')) : (i += 1) {}
    const suf = text[i..];
    if (suf.len == 0 or std.mem.eql(u8, suf, "ms")) return num;
    if (std.mem.eql(u8, suf, "s")) return num *| 1000;
    if (std.mem.eql(u8, suf, "m")) return num *| 60_000;
    return num;
}

pub fn alignUp(offset: u32, alignment: u32) u32 {
    const a: u32 = if (alignment == 0) 1 else alignment;
    const rem = offset % a;
    return if (rem == 0) offset else offset +| (a - rem);
}

pub fn unquote(raw: []const u8) []const u8 {
    if (raw.len >= 2 and raw[0] == '"' and raw[raw.len - 1] == '"') return raw[1 .. raw.len - 1];
    return raw;
}

pub fn skipComments(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit and tags[i] == .comment) : (i += 1) {}
    return i;
}

pub fn skipBalancedParens(tags: []const Tag, start: usize, limit: usize) usize {
    return (findMatchingParen(tags, start, limit) orelse return limit) + 1;
}

pub fn findMatchingParen(tags: []const Tag, start: usize, limit: usize) ?usize {
    if (start >= limit or tags[start] != .l_paren) return null;
    var depth: usize = 0;
    var i = start;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_paren) depth += 1 else if (tags[i] == .r_paren) {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

pub fn findMatchingBrace(tags: []const Tag, start: usize, limit: usize) ?usize {
    if (start >= limit or tags[start] != .l_brace) return null;
    var depth: usize = 0;
    var i = start;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_brace) depth += 1 else if (tags[i] == .r_brace) {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

pub fn findPropValueEnd(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    var pdepth: usize = 0;
    var bdepth: usize = 0;
    var kdepth: usize = 0;
    while (i < limit) : (i += 1) {
        switch (tags[i]) {
            .l_paren => pdepth += 1,
            .r_paren => if (pdepth > 0) {
                pdepth -= 1;
            },
            .l_brace => bdepth += 1,
            .r_brace => if (bdepth > 0) {
                bdepth -= 1;
            },
            .l_bracket => kdepth += 1,
            .r_bracket => if (kdepth > 0) {
                kdepth -= 1;
            },
            .comma => if (pdepth == 0 and bdepth == 0 and kdepth == 0) return i,
            else => {},
        }
    }
    return limit;
}

pub fn isWordTag(t: Tag) bool {
    return t == .ident or (@intFromEnum(t) >= @intFromEnum(Tag.kw_pub) and @intFromEnum(t) <= @intFromEnum(Tag.kw_none));
}

pub const AssignOp = enum { set, add, sub, mul, div, xor, bit_or, bit_and, shl, shr };
pub const AssignTok = struct { op: AssignOp, tok_count: usize };

/// Reads the assignment operator at `pos`. Two-token operators (`*=`, `<<=`, ...) must be adjacent.
pub fn assignOpAt(tags: []const Tag, starts: []const u32, pos: usize, limit: usize) ?AssignTok {
    if (pos >= limit) return null;
    const next: Tag = if (pos + 1 < limit and starts[pos] + 1 == starts[pos + 1]) tags[pos + 1] else .eof;
    return switch (tags[pos]) {
        .eq => .{ .op = .set, .tok_count = 1 },
        .plus_eq => .{ .op = .add, .tok_count = 1 },
        .minus_eq => .{ .op = .sub, .tok_count = 1 },
        .caret_eq => .{ .op = .xor, .tok_count = 1 },
        .star => if (next == .eq) .{ .op = .mul, .tok_count = 2 } else null,
        .slash => if (next == .eq) .{ .op = .div, .tok_count = 2 } else null,
        .pipe => if (next == .eq) .{ .op = .bit_or, .tok_count = 2 } else null,
        .amp => if (next == .eq) .{ .op = .bit_and, .tok_count = 2 } else null,
        // `<<=` lexes as `.lt` + `.lt_eq`; `>>=` lexes as `.gt` + `.gt_eq`.
        .lt => if (next == .lt_eq) .{ .op = .shl, .tok_count = 2 } else null,
        .gt => if (next == .gt_eq) .{ .op = .shr, .tok_count = 2 } else null,
        else => null,
    };
}
