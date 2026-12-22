//! 5-byte Struct-of-Arrays (SoA) lexer for locked Slab v0.1 syntax.
//! Hot arrays store ONLY `tag: u8` and `start: u32` (5 bytes per token ->
//! 64 tags per 64-byte L1 cache line). Line and column numbers are NEVER stored
//! on the hot path and are computed lazily only when formatting diagnostics.
//!
//! Grammar invariants encoded at lex time:
//! - ASCII structural punctuation, `//` line comments only (no nested `/* */`),
//!   plain `"..."` strings (`{expr}` templates parsed in `hull-ir`), zero `<...>`
//!   generic tokens, no `;` required, plain-word boolean ops (`and`, `or`, `not`).

const std = @import("std");
const keywords = @import("keywords.zig");

pub const Tag = enum(u8) {
    // Literals & identifiers
    ident,
    number, // 42, 2_000_000_000, 12px, 150ms, 4KB, 1r, 0.9
    string, // "..."
    hex_color, // #09090b
    annotation, // @dom, @canvas, @compute, @window, @after, @batch, @debounce, @throttle, @latest, @serial
    comment, // // ...

    // Top-level & declaration keywords (kw_pub..kw_none contiguous for isWordTag)
    kw_pub,
    kw_use,
    kw_budget,
    kw_theme,
    kw_style,
    kw_enum,
    kw_machine,
    kw_hitch,
    kw_spec,
    kw_capability,
    kw_hull,
    kw_route,
    kw_wire,
    kw_query,
    kw_stream,
    kw_index,
    kw_derived,
    kw_action,
    kw_view,
    kw_test,
    kw_fuzz,
    kw_bench,
    kw_op,

    // Contract, clause, app-layer, and style block keywords
    kw_requires,
    kw_ensures,
    kw_effects,
    kw_optimistic,
    kw_persist,
    kw_params,
    kw_search,
    kw_preload,
    kw_from,
    kw_key_by,
    kw_decode,
    kw_when,
    kw_uses,
    kw_dark,
    kw_hover,
    kw_focus_visible,
    kw_active,
    kw_disabled,
    kw_checked,
    kw_selected,
    kw_open,
    kw_group_hover,
    kw_at,
    kw_container,

    // Statement, control-flow, ownership & boolean keywords
    kw_let,
    kw_if,
    kw_else,
    kw_match,
    kw_each,
    kw_for,
    kw_in,
    kw_dispatch,
    kw_assert,
    kw_emit,
    kw_return,
    kw_mut,
    kw_pure,
    kw_and,
    kw_or,
    kw_not,
    kw_borrow,
    kw_consume,
    kw_where,
    kw_on,
    kw_asc,
    kw_desc,
    kw_true,
    kw_false,
    kw_none,

    // Punctuation & operators (no `<...>` generics; `<` and `>` are strictly comparisons)
    l_brace,
    r_brace,
    l_paren,
    r_paren,
    l_bracket,
    r_bracket,
    comma,
    colon,
    dot,
    dot_dot, // ..
    arrow, // ->
    fat_arrow, // =>
    question, // ?
    eq, // =
    eq_eq, // ==
    bang_eq, // !=
    lt, // <
    gt, // >
    lt_eq, // <=
    gt_eq, // >=
    plus, // +
    plus_eq, // +=
    minus, // -
    minus_eq, // -=
    star, // *
    slash, // /
    percent, // %
    caret, // ^
    caret_eq, // ^=
    amp, // &
    pipe, // |

    invalid,
    eof,
};

comptime {
    std.debug.assert(@sizeOf(Tag) == 1);
}

/// 5-byte logical SoA record (`tag: u8` + `start: u32`).
/// Stored in `std.MultiArrayList(Token)` as separate flat `[u8]` and `[u32]` slices.
pub const Token = struct {
    tag: Tag,
    start: u32,
};

pub const TokenList = std.MultiArrayList(Token);

pub const LineCol = struct {
    line: u32,
    col: u32,
};

/// Lazily computes 1-based `(line, col)` for a byte offset — called ONLY on diagnostics.
pub fn lineCol(source: []const u8, byte_offset: u32) LineCol {
    const limit = @min(@as(usize, byte_offset), source.len);
    var line: u32 = 1;
    var line_start: usize = 0;
    for (source[0..limit], 0..) |c, idx| {
        if (c == '\n') {
            line += 1;
            line_start = idx + 1;
        }
    }
    return .{
        .line = line,
        .col = @intCast(limit - line_start + 1),
    };
}

/// Computes the exact source slice of token `idx` directly from `source` + `starts[idx]`.
/// Zero extra length storage needed on the hot path.
pub fn sliceOf(source: []const u8, tokens: *const TokenList, idx: usize) []const u8 {
    const tag = tokens.items(.tag)[idx];
    const start = tokens.items(.start)[idx];
    if (tag == .eof or start >= source.len) return "";
    const end = tokenEnd(source, tag, start);
    return source[start..end];
}

pub fn tokenEnd(source: []const u8, tag: Tag, start: u32) usize {
    var i: usize = start;
    return switch (tag) {
        .eof => i,
        .l_brace, .r_brace, .l_paren, .r_paren, .l_bracket, .r_bracket, .comma, .colon, .dot, .question, .eq, .lt, .gt, .plus, .minus, .star, .slash, .percent, .caret, .amp, .pipe => @min(i + 1, source.len),
        .dot_dot, .arrow, .fat_arrow, .eq_eq, .bang_eq, .lt_eq, .gt_eq, .plus_eq, .minus_eq, .caret_eq => @min(i + 2, source.len),
        .comment => {
            while (i < source.len and source[i] != '\n') : (i += 1) {}
            return i;
        },
        .string => {
            i += 1;
            while (i < source.len and source[i] != '"' and source[i] != '\n') : (i += 1) {
                if (source[i] == '\\' and i + 1 < source.len) i += 1;
            }
            if (i < source.len and source[i] == '"') i += 1;
            return i;
        },
        .hex_color => {
            i += 1;
            while (i < source.len and isHexDigit(source[i])) : (i += 1) {}
            return i;
        },
        .annotation => {
            i += 1;
            while (i < source.len and isIdentContinue(source[i])) : (i += 1) {}
            return i;
        },
        .number => scanNumberEnd(source, i),
        .invalid => @min(i + 1, source.len),
        else => {
            while (i < source.len and isIdentContinue(source[i])) : (i += 1) {}
            return i;
        },
    };
}

/// Returns true if a newline exists in `source` between token `a` and token `b`.
pub fn hasNewlineBetween(source: []const u8, tokens: *const TokenList, a: usize, b: usize) bool {
    const a_end = tokenEnd(source, tokens.items(.tag)[a], tokens.items(.start)[a]);
    const b_start = tokens.items(.start)[b];
    if (b_start <= a_end) return false;
    return std.mem.indexOfScalar(u8, source[a_end..b_start], '\n') != null;
}

/// Counts newlines between token `a` and token `b` (0, 1, or 2+ for blank-line detection).
pub fn countNewlinesBetween(source: []const u8, tokens: *const TokenList, a: usize, b: usize) u32 {
    const a_end = tokenEnd(source, tokens.items(.tag)[a], tokens.items(.start)[a]);
    const b_start = tokens.items(.start)[b];
    if (b_start <= a_end) return 0;
    var count: u32 = 0;
    for (source[a_end..b_start]) |c| {
        if (c == '\n') count += 1;
    }
    return count;
}

pub fn lex(gpa: std.mem.Allocator, source: []const u8) !TokenList {
    var tokens: TokenList = .empty;
    errdefer tokens.deinit(gpa);
    try tokens.ensureTotalCapacity(gpa, @max(64, source.len / 3 + 16));

    var i: usize = 0;
    while (i < source.len) {
        const c = source[i];
        if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
            i += 1;
            continue;
        }

        const start: u32 = @intCast(i);

        // Line comment (`//` only; no nested block comments)
        if (c == '/' and i + 1 < source.len and source[i + 1] == '/') {
            i += 2;
            while (i < source.len and source[i] != '\n') : (i += 1) {}
            try tokens.append(gpa, .{ .tag = .comment, .start = start });
            continue;
        }

        // Plain string literal `"..."`
        if (c == '"') {
            i += 1;
            var terminated = false;
            while (i < source.len and source[i] != '\n') {
                if (source[i] == '\\' and i + 1 < source.len) {
                    i += 2;
                    continue;
                }
                if (source[i] == '"') {
                    i += 1;
                    terminated = true;
                    break;
                }
                i += 1;
            }
            try tokens.append(gpa, .{ .tag = if (terminated) .string else .invalid, .start = start });
            continue;
        }

        // Hex color literal `#rrggbb` or `#rrggbbaa`
        if (c == '#') {
            i += 1;
            const hex_start = i;
            while (i < source.len and isHexDigit(source[i])) : (i += 1) {}
            const hex_len = i - hex_start;
            const valid_hex = hex_len == 3 or hex_len == 6 or hex_len == 8;
            try tokens.append(gpa, .{ .tag = if (valid_hex) .hex_color else .invalid, .start = start });
            continue;
        }

        // Annotation (`@dom`, `@canvas`, `@compute`, `@window`, `@after`, `@batch`, `@debounce`, `@idempotent`, etc.)
        if (c == '@') {
            i += 1;
            const name_start = i;
            while (i < source.len and isIdentContinue(source[i])) : (i += 1) {}
            try tokens.append(gpa, .{ .tag = if (i > name_start) .annotation else .invalid, .start = start });
            continue;
        }

        // Numeric literal: hex (0x..), binary (0b..), decimal/sci float, or unit suffix (`12px`, `4KB`)
        if (isDigit(c)) {
            i = scanNumberEnd(source, i);
            try tokens.append(gpa, .{ .tag = .number, .start = start });
            continue;
        }

        // Identifier or keyword
        if (isIdentStart(c)) {
            i += 1;
            while (i < source.len and isIdentContinue(source[i])) : (i += 1) {}
            const tag = keywords.keywordTag(source[start..i]);
            try tokens.append(gpa, .{ .tag = tag, .start = start });
            continue;
        }

        // Two-char & single-char punctuation/operators
        const next: u8 = if (i + 1 < source.len) source[i + 1] else 0;
        const two_tag: ?Tag = switch (c) {
            '.' => if (next == '.') .dot_dot else null,
            '-' => if (next == '>') .arrow else if (next == '=') .minus_eq else null,
            '=' => if (next == '=') .eq_eq else if (next == '>') .fat_arrow else null,
            '!' => if (next == '=') .bang_eq else null,
            '<' => if (next == '=') .lt_eq else null,
            '>' => if (next == '=') .gt_eq else null,
            '+' => if (next == '=') .plus_eq else null,
            '^' => if (next == '=') .caret_eq else null,
            else => null,
        };
        if (two_tag) |t| {
            i += 2;
            try tokens.append(gpa, .{ .tag = t, .start = start });
            continue;
        }

        const one_tag: Tag = switch (c) {
            '{' => .l_brace,
            '}' => .r_brace,
            '(' => .l_paren,
            ')' => .r_paren,
            '[' => .l_bracket,
            ']' => .r_bracket,
            ',' => .comma,
            ':' => .colon,
            '.' => .dot,
            '?' => .question,
            '=' => .eq,
            '<' => .lt,
            '>' => .gt,
            '+' => .plus,
            '-' => .minus,
            '*' => .star,
            '/' => .slash,
            '%' => .percent,
            '^' => .caret,
            '&' => .amp,
            '|' => .pipe,
            else => .invalid,
        };
        i += 1;
        try tokens.append(gpa, .{ .tag = one_tag, .start = start });
    }

    try tokens.append(gpa, .{ .tag = .eof, .start = @intCast(source.len) });
    return tokens;
}

fn scanNumberEnd(source: []const u8, start: usize) usize {
    var i = start;
    if (i + 1 < source.len and source[i] == '0') {
        const p = source[i + 1];
        if (p == 'x' or p == 'X') {
            i += 2;
            while (i < source.len and isIdentContinue(source[i])) : (i += 1) {}
            return i;
        }
        if ((p == 'b' or p == 'B') and i + 2 < source.len and (isDigit(source[i + 2]) or source[i + 2] == '_')) {
            i += 2;
            while (i < source.len and isIdentContinue(source[i])) : (i += 1) {}
            return i;
        }
    }
    while (i < source.len and (isDigit(source[i]) or source[i] == '_')) : (i += 1) {}
    if (i + 1 < source.len and source[i] == '.' and isDigit(source[i + 1])) {
        i += 1;
        while (i < source.len and (isDigit(source[i]) or source[i] == '_')) : (i += 1) {}
    }
    if (i < source.len and (source[i] == 'e' or source[i] == 'E')) {
        var exp_i = i + 1;
        if (exp_i < source.len and (source[exp_i] == '+' or source[exp_i] == '-')) exp_i += 1;
        if (exp_i < source.len and isDigit(source[exp_i])) {
            i = exp_i;
            while (i < source.len and (isDigit(source[i]) or source[i] == '_')) : (i += 1) {}
        }
    }
    while (i < source.len and isAlpha(source[i])) : (i += 1) {}
    return i;
}

fn isDigit(c: u8) bool {
    return c >= '0' and c <= '9';
}

fn isAlpha(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z');
}

fn isHexDigit(c: u8) bool {
    return isDigit(c) or (c >= 'a' and c <= 'f') or (c >= 'A' and c <= 'F');
}

fn isIdentStart(c: u8) bool {
    return isAlpha(c) or c == '_';
}

fn isIdentContinue(c: u8) bool {
    return isIdentStart(c) or isDigit(c);
}
