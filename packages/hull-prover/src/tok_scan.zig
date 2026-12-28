//! Pure Layer 1 `slab_syntax` token-range scanning & literal parsing helpers.
//! Zero duplicate lexing, zero heap allocations, zero I/O.

const std = @import("std");
const syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");
const iv = @import("interval.zig");
const report_mod = @import("report.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const tu = slab_ir.tok_util;
pub const Span = report_mod.Span;

pub const TokRange = struct {
    start: usize,
    end: usize,

    pub const EMPTY: TokRange = .{ .start = 0, .end = 0 };
    pub inline fn isEmpty(self: TokRange) bool {
        return self.start >= self.end;
    }
};

pub fn skipComments(tags: []const Tag, start: usize, limit: usize) usize {
    return tu.skipComments(tags, start, limit);
}

pub fn prevNonComment(tags: []const Tag, before: usize, min_i: usize) ?usize {
    var i = before;
    while (i > min_i) {
        i -= 1;
        if (tags[i] != .comment) return i;
    }
    return null;
}

pub fn trimRange(tags: []const Tag, range: TokRange) TokRange {
    const s = skipComments(tags, range.start, range.end);
    var e = range.end;
    while (e > s and tags[e - 1] == .comment) : (e -= 1) {}
    return .{ .start = s, .end = e };
}

pub fn stripOuterParens(tags: []const Tag, range: TokRange) TokRange {
    var r = trimRange(tags, range);
    while (!r.isEmpty() and tags[r.start] == .l_paren) {
        const rp = tu.findMatchingParen(tags, r.start, r.end) orelse break;
        if (rp + 1 != r.end) break;
        r = trimRange(tags, .{ .start = r.start + 1, .end = rp });
    }
    return r;
}

pub fn spanOfTok(source: []const u8, tokens: *const TokenList, idx: usize) Span {
    if (idx >= tokens.len) return .{ .start = 0, .end = 0 };
    const st = tokens.items(.start)[idx];
    return .{ .start = st, .end = @intCast(lexer.tokenEnd(source, tokens.items(.tag)[idx], st)) };
}

pub fn spanOfRange(source: []const u8, tokens: *const TokenList, range: TokRange) Span {
    const r = trimRange(tokens.items(.tag), range);
    if (r.isEmpty()) return .{ .start = 0, .end = 0 };
    const s = spanOfTok(source, tokens, r.start);
    const e = spanOfTok(source, tokens, r.end - 1);
    return .{ .start = s.start, .end = e.end };
}

pub fn isShiftLeft(tokens: *const TokenList, pos: usize, limit: usize) bool {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    return pos + 1 < limit and tags[pos] == .lt and tags[pos + 1] == .lt and starts[pos + 1] == starts[pos] + 1;
}

pub fn isShiftRight(tokens: *const TokenList, pos: usize, limit: usize) bool {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    return pos + 1 < limit and tags[pos] == .gt and tags[pos + 1] == .gt and starts[pos + 1] == starts[pos] + 1;
}

pub fn isAdjacentPair(tokens: *const TokenList, pos: usize, limit: usize, tag: Tag) bool {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    return pos + 1 < limit and tags[pos] == tag and tags[pos + 1] == tag and starts[pos + 1] == starts[pos] + 1;
}

pub fn isModTok(source: []const u8, tokens: *const TokenList, pos: usize, limit: usize) bool {
    if (pos >= limit) return false;
    const tag = tokens.items(.tag)[pos];
    if (tag == .percent) return true;
    if (tag != .invalid) return false;
    const st = tokens.items(.start)[pos];
    return st < source.len and source[st] == '%';
}

pub const AssignKind = enum { eq, add, sub, mul, div, rem, bit_xor, bit_or, bit_and, shl, shr };
pub const AssignMatch = struct { kind: AssignKind, next_tok: usize };

pub fn matchAssignOp(source: []const u8, tokens: *const TokenList, pos: usize, limit: usize) ?AssignMatch {
    if (pos >= limit) return null;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    switch (tags[pos]) {
        .eq => return .{ .kind = .eq, .next_tok = pos + 1 },
        .plus_eq => return .{ .kind = .add, .next_tok = pos + 1 },
        .minus_eq => return .{ .kind = .sub, .next_tok = pos + 1 },
        .caret_eq => return .{ .kind = .bit_xor, .next_tok = pos + 1 },
        .pipe => if (pos + 1 < limit and tags[pos + 1] == .eq and starts[pos + 1] == starts[pos] + 1)
            return .{ .kind = .bit_or, .next_tok = pos + 2 },
        .amp => if (pos + 1 < limit and tags[pos + 1] == .eq and starts[pos + 1] == starts[pos] + 1)
            return .{ .kind = .bit_and, .next_tok = pos + 2 },
        .lt => if (pos + 1 < limit and tags[pos + 1] == .lt_eq and starts[pos + 1] == starts[pos] + 1)
            return .{ .kind = .shl, .next_tok = pos + 2 },
        .gt => if (pos + 1 < limit and tags[pos + 1] == .gt_eq and starts[pos + 1] == starts[pos] + 1)
            return .{ .kind = .shr, .next_tok = pos + 2 },
        .star => if (pos + 1 < limit and tags[pos + 1] == .eq and starts[pos + 1] == starts[pos] + 1)
            return .{ .kind = .mul, .next_tok = pos + 2 },
        .slash => if (pos + 1 < limit and tags[pos + 1] == .eq and starts[pos + 1] == starts[pos] + 1)
            return .{ .kind = .div, .next_tok = pos + 2 },
        else => if (isModTok(source, tokens, pos, limit) and pos + 1 < limit and tags[pos + 1] == .eq and starts[pos + 1] == starts[pos] + 1)
            return .{ .kind = .rem, .next_tok = pos + 2 },
    }
    return null;
}

pub fn findMatchingBracket(tags: []const Tag, start: usize, limit: usize) ?usize {
    if (start >= limit or tags[start] != .l_bracket) return null;
    var depth: usize = 0;
    var i = start;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_bracket) depth += 1 else if (tags[i] == .r_bracket) {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

pub fn findClauseEnd(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    var depth: usize = 0;
    while (i < limit) : (i += 1) {
        switch (tags[i]) {
            .l_paren, .l_bracket => depth += 1,
            .r_paren, .r_bracket => depth -|= 1,
            .kw_requires, .kw_ensures, .kw_effects, .kw_optimistic => if (depth == 0) return i,
            else => {},
        }
    }
    return limit;
}

pub fn findBraceAtDepth0(tags: []const Tag, start: usize, limit: usize) ?usize {
    var i = start;
    var depth: usize = 0;
    var if_cond: usize = 0;
    var prev: Tag = .eof;
    while (i < limit) : (i += 1) {
        const t = tags[i];
        if (t == .comment) continue;
        switch (t) {
            .l_paren, .l_bracket => depth += 1,
            .r_paren, .r_bracket, .r_brace => depth -|= 1,
            .l_brace => {
                if (depth == 0) {
                    if (if_cond == 0 and prev != .kw_else) return i;
                    if (if_cond > 0 and prev != .kw_else) if_cond -= 1;
                }
                depth += 1;
            },
            else => if (depth == 0 and t == .kw_if) {
                if_cond += 1;
            },
        }
        prev = t;
    }
    return null;
}

pub fn findLineEnd(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) usize {
    const tags = tokens.items(.tag);
    var i = skipComments(tags, start, limit);
    var prev: ?usize = null;
    var depth: usize = 0;
    while (i < limit) : (i += 1) {
        if (tags[i] == .comment) continue;
        if (depth == 0) {
            if (tags[i] == .r_brace) return i;
            if (prev) |p| if (lexer.hasNewlineBetween(source, tokens, p, i)) return i;
        }
        if (tags[i] == .l_paren or tags[i] == .l_bracket or tags[i] == .l_brace) {
            depth += 1;
        } else if (tags[i] == .r_paren or tags[i] == .r_bracket or tags[i] == .r_brace) {
            depth -|= 1;
        }
        prev = i;
    }
    return limit;
}

pub fn findTopLevelTag(tags: []const Tag, range: TokRange, target: Tag) ?usize {
    var depth: usize = 0;
    var if_cond: usize = 0;
    var prev: Tag = .eof;
    var i = range.start;
    while (i < range.end) : (i += 1) {
        const t = tags[i];
        if (t == .comment) continue;
        switch (t) {
            .l_paren, .l_bracket => depth += 1,
            .l_brace => {
                if (depth == 0 and if_cond > 0 and prev != .kw_else) if_cond -= 1;
                depth += 1;
            },
            .r_paren, .r_bracket, .r_brace => depth -|= 1,
            else => if (depth == 0) {
                if (t == .kw_if) {
                    if_cond += 1;
                } else if (if_cond == 0 and t == target) return i;
            },
        }
        prev = t;
    }
    return null;
}

pub const CmpSplit = struct { idx: usize, op: iv.CmpOp };

pub fn findTopLevelCmp(tokens: *const TokenList, range: TokRange) ?CmpSplit {
    const tags = tokens.items(.tag);
    var depth: usize = 0;
    var if_cond: usize = 0;
    var prev: Tag = .eof;
    var i = range.start;
    while (i < range.end) : (i += 1) {
        const t = tags[i];
        if (t == .comment) continue;
        if (t == .l_paren or t == .l_bracket) {
            depth += 1;
            prev = t;
            continue;
        }
        if (t == .l_brace) {
            if (depth == 0 and if_cond > 0 and prev != .kw_else) if_cond -= 1;
            depth += 1;
            prev = t;
            continue;
        }
        if (t == .r_paren or t == .r_bracket or t == .r_brace) {
            depth -|= 1;
            prev = t;
            continue;
        }
        if (depth != 0) {
            prev = t;
            continue;
        }
        if (t == .kw_if) {
            if_cond += 1;
            prev = t;
            continue;
        }
        if (if_cond != 0) {
            prev = t;
            continue;
        }
        if (isShiftLeft(tokens, i, range.end) or isShiftRight(tokens, i, range.end)) {
            prev = t;
            i += 1;
            continue;
        }
        const op: ?iv.CmpOp = switch (t) {
            .lt => .lt,
            .lt_eq => .le,
            .gt => .gt,
            .gt_eq => .ge,
            .eq_eq => .eq,
            .bang_eq => .ne,
            else => null,
        };
        if (op) |o| return .{ .idx = i, .op = o };
        prev = t;
    }
    return null;
}

pub const AddSubSplit = struct { idx: usize, is_add: bool };

pub fn findTopLevelAddSub(tokens: *const TokenList, range: TokRange) ?AddSubSplit {
    const tags = tokens.items(.tag);
    var depth: usize = 0;
    var found: ?AddSubSplit = null;
    var prev_nc: ?Tag = null;
    var i = range.start;
    while (i < range.end) : (i += 1) {
        const t = tags[i];
        if (t == .comment) continue;
        if (t == .l_paren or t == .l_bracket or t == .l_brace) {
            depth += 1;
        } else if (t == .r_paren or t == .r_bracket or t == .r_brace) {
            depth -|= 1;
        } else if (depth == 0) {
            // Respect operator precedence: if any lower-precedence binary operator appears
            // at depth 0 (`|`, `^`, `&`, `<<`, `>>`), `+`/`-` is NOT the top-level operator.
            if (t == .pipe or t == .caret or t == .amp or isShiftLeft(tokens, i, range.end) or isShiftRight(tokens, i, range.end)) {
                return null;
            }
            if (t == .plus or t == .minus) {
                const is_unary = if (prev_nc) |pt|
                    pt == .plus or pt == .minus or pt == .star or pt == .slash or pt == .percent or pt == .amp or pt == .pipe or pt == .caret or pt == .l_paren or pt == .l_bracket or pt == .comma
                else
                    true;
                if (!is_unary) found = .{ .idx = i, .is_add = t == .plus };
            }
        }
        prev_nc = t;
    }
    return found;
}

pub fn intLiteralSuffixType(text: []const u8) ?iv.IntType {
    if (text.len < 2) return null;
    if (std.mem.indexOfAny(u8, text, ".eE") != null and !(text.len > 2 and text[0] == '0' and (text[1] == 'x' or text[1] == 'X'))) return null;
    return switch (text[text.len - 1]) {
        'u' => .u32,
        'i' => .i32,
        else => null,
    };
}

pub fn parseIntLiteral(text: []const u8, negate: bool) ?i128 {
    if (text.len == 0) return null;
    const is_hex = text.len > 2 and text[0] == '0' and (text[1] == 'x' or text[1] == 'X');
    const is_bin = text.len > 2 and text[0] == '0' and (text[1] == 'b' or text[1] == 'B');
    const body = if (text.len > 1 and (text[text.len - 1] == 'u' or text[text.len - 1] == 'i'))
        text[0 .. text.len - 1]
    else
        text;
    var acc: u128 = 0;
    var digits: usize = 0;
    const max_mag: u128 = @as(u128, std.math.maxInt(u64));
    if (is_hex) {
        for (body[2..]) |c| {
            if (c == '_') continue;
            const d: u128 = if (c >= '0' and c <= '9') c - '0' else if (c >= 'a' and c <= 'f') c - 'a' + 10 else if (c >= 'A' and c <= 'F') c - 'A' + 10 else return null;
            acc = acc * 16 + d;
            if (acc > max_mag) return null;
            digits += 1;
        }
    } else if (is_bin) {
        for (body[2..]) |c| {
            if (c == '_') continue;
            if (c != '0' and c != '1') return null;
            acc = acc * 2 + (c - '0');
            if (acc > max_mag) return null;
            digits += 1;
        }
    } else {
        for (body) |c| {
            if (c == '_') continue;
            if (c < '0' or c > '9') return null;
            acc = acc * 10 + (c - '0');
            if (acc > max_mag) return null;
            digits += 1;
        }
    }
    if (digits == 0) return null;
    return if (negate) -@as(i128, @intCast(acc)) else @as(i128, @intCast(acc));
}
