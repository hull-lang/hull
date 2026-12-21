//! Pure token-stream cursor helpers shared across `hull-verify` passes.
//! Imports ONLY `slab_syntax` (zero I/O, zero `slab_sys`).

const syntax = @import("hull_syntax");
const Tag = syntax.lexer.Tag;

pub fn skipComments(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit and tags[i] == .comment) : (i += 1) {}
    return i;
}

pub fn prevNonComment(tags: []const Tag, from: usize, min_i: usize) ?usize {
    var i = from;
    while (i > min_i) {
        i -= 1;
        if (tags[i] != .comment) return i;
    }
    return null;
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

pub fn skipBalancedParens(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    var depth: usize = 0;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_paren) depth += 1 else if (tags[i] == .r_paren) {
            if (depth <= 1) return i + 1;
            depth -= 1;
        }
    }
    return limit;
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

pub fn unquote(raw: []const u8) []const u8 {
    if (raw.len >= 2 and raw[0] == '"' and raw[raw.len - 1] == '"') {
        return raw[1 .. raw.len - 1];
    }
    return raw;
}
