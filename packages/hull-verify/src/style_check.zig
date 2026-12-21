//! Theme, typed `style`, and accessibility verifier (`style_check`):
//! - Collects `theme` token names (light + `dark` override tables)
//! - Enforces design-token discipline when `view` or `style` declares `uses ThemeName`:
//!   rejects raw `#hex` colors and raw pixel literals in style/layout props unless wrapped in `raw(...)` (`E_RAW_STYLE_TOKEN`)
//! - Verifies `match` inside `style` over an `enum` covers every variant (`E_NON_EXHAUSTIVE_MATCH`)
//! - Verifies interactive view elements (`Button`, `TextInput`, `Dialog`, `Popover`, `Menu`) declare `label:` (`E_A11Y_MISSING`)

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const style_rules = @import("style_rules.zig");
const style_view = @import("style_view.zig");
const scan = @import("scan.zig");
const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;

pub const ThemeInfo = struct {
    name: []const u8,
    light_tokens: std.ArrayList([]const u8) = .empty,
    dark_tokens: std.ArrayList([]const u8) = .empty,

    pub fn deinit(self: *ThemeInfo, gpa: std.mem.Allocator) void {
        self.light_tokens.deinit(gpa);
        self.dark_tokens.deinit(gpa);
    }

    pub fn hasLightToken(self: *const ThemeInfo, tok: []const u8) bool {
        for (self.light_tokens.items) |t| {
            if (std.mem.eql(u8, t, tok)) return true;
        }
        return false;
    }

    pub fn hasDarkToken(self: *const ThemeInfo, tok: []const u8) bool {
        for (self.dark_tokens.items) |t| {
            if (std.mem.eql(u8, t, tok)) return true;
        }
        return false;
    }
};

pub const EnumVariants = struct {
    name: []const u8,
    variants: std.ArrayList([]const u8) = .empty,

    pub fn deinit(self: *EnumVariants, gpa: std.mem.Allocator) void {
        self.variants.deinit(gpa);
    }
};

pub const StyleParam = struct {
    name: []const u8,
    type_name: []const u8,
};

pub fn check(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    sink: DiagSink,
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const start_toks = decls.items(.start_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);

    // 1. Collect all `theme` token tables (light + dark) and `enum` variant tables.
    var themes: std.ArrayList(ThemeInfo) = .empty;
    defer {
        for (themes.items) |*t| t.deinit(gpa);
        themes.deinit(gpa);
    }

    var enums: std.ArrayList(EnumVariants) = .empty;
    defer {
        for (enums.items) |*e| e.deinit(gpa);
        enums.deinit(gpa);
    }

    for (kinds, 0..) |k, di| {
        if (k == .theme) {
            var info: ThemeInfo = .{ .name = unit.pool.slice(name_ids[di]) };
            errdefer info.deinit(gpa);
            try collectThemeTokens(gpa, source, tokens, body_starts[di] + 1, end_toks[di] -| 1, &info);
            try themes.append(gpa, info);
        } else if (k == .enum_decl) {
            var ev: EnumVariants = .{ .name = unit.pool.slice(name_ids[di]) };
            errdefer ev.deinit(gpa);
            var ti: usize = body_starts[di] + 1;
            const limit: usize = end_toks[di] -| 1;
            while (ti < limit) : (ti += 1) {
                if (tags[ti] == .ident) {
                    try ev.variants.append(gpa, lexer.sliceOf(source, tokens, ti));
                }
            }
            try enums.append(gpa, ev);
        }
    }

    // 2. Check `style` declarations (design tokens + exhaustive enum `match`).
    for (kinds, 0..) |k, di| {
        if (k != .style) continue;
        const uses_theme = findUsesTheme(source, tokens, start_toks[di], body_starts[di]);
        const b_start: usize = body_starts[di] + 1;
        const b_end: usize = end_toks[di] -| 1;

        if (uses_theme) |tname| {
            try style_rules.checkStyleRawTokens(gpa, source, tokens, b_start, b_end, tname, sink);
        }

        var params: std.ArrayList(StyleParam) = .empty;
        defer params.deinit(gpa);
        try style_rules.parseStyleParams(gpa, source, tokens, start_toks[di], body_starts[di], &params);
        try style_rules.checkStyleMatches(gpa, source, tokens, b_start, b_end, params.items, enums.items, sink);
    }

    // 3. Check `view` declarations (design tokens + interactive element a11y `label:`).
    for (kinds, 0..) |k, di| {
        if (k != .view) continue;
        const uses_theme = findUsesTheme(source, tokens, start_toks[di], body_starts[di]);
        const b_start: usize = body_starts[di] + 1;
        const b_end: usize = end_toks[di] -| 1;

        try style_view.checkViewBody(gpa, source, tokens, b_start, b_end, uses_theme, sink);
    }
}

fn collectThemeTokens(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    limit: usize,
    info: *ThemeInfo,
) !void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < limit) {
        if (tags[i] == .comment) {
            i += 1;
            continue;
        }
        if (tags[i] == .kw_dark) {
            const lb = scan.skipComments(tags, i + 1, limit);
            if (lb < limit and tags[lb] == .l_brace) {
                const rb = scan.findMatchingBrace(tags, lb, limit + 1) orelse limit;
                var d = lb + 1;
                while (d < rb) : (d += 1) {
                    if (scan.isWordTag(tags[d])) {
                        const colon_i = scan.skipComments(tags, d + 1, rb);
                        if (colon_i < rb and tags[colon_i] == .colon) {
                            try info.dark_tokens.append(gpa, lexer.sliceOf(source, tokens, d));
                            d = skipToLineEnd(source, tokens, colon_i + 1, rb);
                            if (d > 0) d -= 1;
                        }
                    }
                }
                i = rb + 1;
                continue;
            }
        }
        if (scan.isWordTag(tags[i])) {
            const colon_i = scan.skipComments(tags, i + 1, limit);
            if (colon_i < limit and tags[colon_i] == .colon) {
                try info.light_tokens.append(gpa, lexer.sliceOf(source, tokens, i));
                i = skipToLineEnd(source, tokens, colon_i + 1, limit);
                continue;
            }
        }
        i += 1;
    }
}

fn findUsesTheme(source: []const u8, tokens: *const TokenList, start: u32, end: u32) ?[]const u8 {
    const tags = tokens.items(.tag);
    var i: usize = start;
    while (i < end) : (i += 1) {
        if (tags[i] == .kw_uses) {
            const name_i = scan.skipComments(tags, i + 1, end);
            if (name_i < end and tags[name_i] == .ident) {
                return lexer.sliceOf(source, tokens, name_i);
            }
        }
    }
    return null;
}

pub fn isPxLiteral(text: []const u8) bool {
    return text.len > 2 and std.mem.endsWith(u8, text, "px");
}

fn skipToLineEnd(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit) : (i += 1) {
        if (i > start and lexer.hasNewlineBetween(source, tokens, i - 1, i)) return i;
    }
    return limit;
}
