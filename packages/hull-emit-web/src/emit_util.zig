//! Shared pure zero-I/O utilities for `hull-emit-web`.
//! Imports ONLY `std`, `slab_syntax`, and `slab_ir`.

const std = @import("std");
const syntax = @import("hull_syntax");

pub const lexer = syntax.lexer;
pub const Tag = lexer.Tag;
pub const TokenList = lexer.TokenList;

pub fn appendFmt(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    comptime fmt: []const u8,
    args: anytype,
) !void {
    const tmp = try std.fmt.allocPrint(gpa, fmt, args);
    defer gpa.free(tmp);
    try out.appendSlice(gpa, tmp);
}

fn appendHtmlEscapedChar(gpa: std.mem.Allocator, out: *std.ArrayList(u8), c: u8) !void {
    switch (c) {
        '&' => try out.appendSlice(gpa, "&amp;"),
        '<' => try out.appendSlice(gpa, "&lt;"),
        '>' => try out.appendSlice(gpa, "&gt;"),
        '"' => try out.appendSlice(gpa, "&quot;"),
        '\'' => try out.appendSlice(gpa, "&#39;"),
        else => try out.append(gpa, c),
    }
}

pub fn appendHtmlEscaped(gpa: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8) !void {
    for (text) |c| try appendHtmlEscapedChar(gpa, out, c);
}

fn decodeSlabEscape(next: u8) ?u8 {
    return switch (next) {
        '"' => '"',
        '\\' => '\\',
        'n' => '\n',
        't' => '\t',
        'r' => '\r',
        else => null,
    };
}

/// Unescapes Slab string-literal escapes (`\"`, `\\`, `\n`, `\t`, `\r`) from an unquoted slice.
pub fn appendUnescapedSlabStr(gpa: std.mem.Allocator, out: *std.ArrayList(u8), raw_inner: []const u8) !void {
    var i: usize = 0;
    while (i < raw_inner.len) : (i += 1) {
        if (raw_inner[i] == '\\' and i + 1 < raw_inner.len) {
            if (decodeSlabEscape(raw_inner[i + 1])) |rep| {
                try out.append(gpa, rep);
                i += 1;
                continue;
            }
        }
        try out.append(gpa, raw_inner[i]);
    }
}

pub fn unescapeSlabStr(gpa: std.mem.Allocator, raw_inner: []const u8) ![]u8 {
    if (std.mem.indexOfScalar(u8, raw_inner, '\\') == null) return gpa.dupe(u8, raw_inner);
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    try buf.ensureTotalCapacity(gpa, raw_inner.len);
    try appendUnescapedSlabStr(gpa, &buf, raw_inner);
    return buf.toOwnedSlice(gpa);
}

/// Unescapes a Slab string-literal inner slice (`\"`, `\\`, `\n`, `\t`, `\r`) and HTML-escapes
/// `&`, `<`, `>`, `"`, `'` in a single pass so literal `\&quot;` never leaks into HTML.
pub fn appendHtmlUnescapedStr(gpa: std.mem.Allocator, out: *std.ArrayList(u8), raw_inner: []const u8) !void {
    var i: usize = 0;
    while (i < raw_inner.len) : (i += 1) {
        var c = raw_inner[i];
        if (c == '\\' and i + 1 < raw_inner.len) {
            if (decodeSlabEscape(raw_inner[i + 1])) |rep| {
                c = rep;
                i += 1;
            }
        }
        try appendHtmlEscapedChar(gpa, out, c);
    }
}

pub fn appendJsonEscaped(gpa: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8) !void {
    for (text) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            '<' => try out.appendSlice(gpa, "\\u003c"),
            else => if (c < 0x20) {
                try appendFmt(gpa, out, "\\u{x:0>4}", .{c});
            } else try out.append(gpa, c),
        }
    }
}

pub fn appendJsQuoted(gpa: std.mem.Allocator, out: *std.ArrayList(u8), text: []const u8) !void {
    try out.append(gpa, '"');
    try appendJsonEscaped(gpa, out, text);
    try out.append(gpa, '"');
}

/// Validates a static `<a href>` URL against scheme injection (`javascript:`,
/// `vbscript:`, `data:text/html`, `data:image/svg+xml`, etc.) after stripping
/// ASCII control/whitespace bytes that browsers ignore inside URL schemes.
pub fn isSafeHref(raw: []const u8) bool {
    var scheme_buf: [16]u8 = undefined;
    var n: usize = 0;
    var saw_colon = false;
    for (raw) |c| {
        if (c <= 0x20 or c == 0x7f) continue;
        if (c == '/' or c == '?' or c == '#') break;
        if (c == ':') {
            saw_colon = true;
            break;
        }
        if (n < scheme_buf.len) {
            scheme_buf[n] = std.ascii.toLower(c);
            n += 1;
        } else return false;
    }
    if (!saw_colon) return true;
    const s = scheme_buf[0..n];
    return std.mem.eql(u8, s, "http") or std.mem.eql(u8, s, "https") or
        std.mem.eql(u8, s, "mailto") or std.mem.eql(u8, s, "tel");
}

pub fn unquote(raw: []const u8) []const u8 {
    if (raw.len >= 2 and raw[0] == '"' and raw[raw.len - 1] == '"') {
        return raw[1 .. raw.len - 1];
    }
    return raw;
}

pub fn toCssVarName(gpa: std.mem.Allocator, raw_name: []const u8) ![]u8 {
    const buf = try gpa.alloc(u8, raw_name.len + 2);
    buf[0] = '-';
    buf[1] = '-';
    for (raw_name, 0..) |c, idx| {
        buf[idx + 2] = if (c == '_') '-' else std.ascii.toLower(c);
    }
    return buf;
}

pub fn toCssVarRef(gpa: std.mem.Allocator, raw_name: []const u8) ![]u8 {
    const var_name = try toCssVarName(gpa, raw_name);
    defer gpa.free(var_name);
    return std.fmt.allocPrint(gpa, "var({s})", .{var_name});
}

pub fn blake3Hex8(data: []const u8) [8]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(data, &digest, .{});
    const hex = "0123456789abcdef";
    var out: [8]u8 = undefined;
    for (0..4) |i| {
        out[i * 2] = hex[digest[i] >> 4];
        out[i * 2 + 1] = hex[digest[i] & 0x0f];
    }
    return out;
}

pub fn blake3Hex16(data: []const u8) [16]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(data, &digest, .{});
    const hex = "0123456789abcdef";
    var out: [16]u8 = undefined;
    for (0..8) |i| {
        out[i * 2] = hex[digest[i] >> 4];
        out[i * 2 + 1] = hex[digest[i] & 0x0f];
    }
    return out;
}

pub fn alignUp(val: u32, alignment: u32) u32 {
    const a: u32 = if (alignment == 0) 1 else alignment;
    return (val + a - 1) & ~(a - 1);
}

pub fn skipComments(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit and tags[i] == .comment) : (i += 1) {}
    return i;
}

pub fn findToken(tags: []const Tag, start: usize, limit: usize, target: Tag) ?usize {
    var i = start;
    while (i < limit) : (i += 1) {
        if (tags[i] == target) return i;
    }
    return null;
}

pub fn findMatchingBrace(tags: []const Tag, open_idx: usize, limit: usize) ?usize {
    if (open_idx >= limit or tags[open_idx] != .l_brace) return null;
    var depth: usize = 0;
    var i = open_idx;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_brace) depth += 1 else if (tags[i] == .r_brace) {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

pub fn findMatchingParen(tags: []const Tag, open_idx: usize, limit: usize) ?usize {
    if (open_idx >= limit or tags[open_idx] != .l_paren) return null;
    var depth: usize = 0;
    var i = open_idx;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_paren) depth += 1 else if (tags[i] == .r_paren) {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

pub fn scanLineEnd(source: []const u8, tokens: *const TokenList, tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    var pdepth: usize = 0;
    var bdepth: usize = 0;
    while (i < limit) : (i += 1) {
        if (i > start and pdepth == 0 and bdepth == 0 and lexer.hasNewlineBetween(source, tokens, i - 1, i)) break;
        switch (tags[i]) {
            .l_paren => pdepth += 1,
            .r_paren => if (pdepth > 0) {
                pdepth -= 1;
            },
            .l_bracket => bdepth += 1,
            .r_bracket => if (bdepth > 0) {
                bdepth -= 1;
            },
            .l_brace, .r_brace => if (pdepth == 0 and bdepth == 0) break,
            else => {},
        }
    }
    return i;
}

pub fn scanPropEnd(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    var pdepth: usize = 0;
    var bdepth: usize = 0;
    while (i < limit) : (i += 1) {
        switch (tags[i]) {
            .l_paren => pdepth += 1,
            .r_paren => if (pdepth > 0) {
                pdepth -= 1;
            } else break,
            .l_bracket => bdepth += 1,
            .r_bracket => if (bdepth > 0) {
                bdepth -= 1;
            },
            .comma => if (pdepth == 0 and bdepth == 0) break,
            else => {},
        }
    }
    return i;
}

pub fn advanceToNextLine(source: []const u8, tokens: *const TokenList, tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    var pdepth: usize = 0;
    var bdepth: usize = 0;
    while (i < limit) : (i += 1) {
        if (i > start and pdepth == 0 and bdepth == 0 and lexer.hasNewlineBetween(source, tokens, i - 1, i)) break;
        switch (tags[i]) {
            .l_paren => pdepth += 1,
            .r_paren => if (pdepth > 0) {
                pdepth -= 1;
            },
            .l_bracket => bdepth += 1,
            .r_bracket => if (bdepth > 0) {
                bdepth -= 1;
            },
            else => {},
        }
    }
    return i;
}
