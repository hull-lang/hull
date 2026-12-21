//! Typed `style` declaration checks for `style_check`:
//! - Raw hex/pixel token enforcement when `uses Theme` is active (`E_RAW_STYLE_TOKEN`)
//! - Exhaustive enum `match` coverage inside `style` bodies (`E_NON_EXHAUSTIVE_MATCH`)

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const style_check = @import("style_check.zig");
const scan = @import("scan.zig");
const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;
const EnumVariants = style_check.EnumVariants;
const StyleParam = style_check.StyleParam;

pub fn checkStyleRawTokens(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    theme_name: []const u8,
    sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);

    var current_prop: []const u8 = "";
    var i = start;
    while (i < end) {
        const tag = tags[i];
        if (tag == .comment) {
            i += 1;
            continue;
        }

        // Skip `raw(...)` escape hatches completely.
        if (tag == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "raw")) {
            const lp = scan.skipComments(tags, i + 1, end);
            if (lp < end and tags[lp] == .l_paren) {
                if (scan.findMatchingParen(tags, lp, end)) |rp| {
                    i = rp + 1;
                    continue;
                }
            }
        }

        // Track current style property name (`prop: ...`)
        if (scan.isWordTag(tag)) {
            const colon_i = scan.skipComments(tags, i + 1, end);
            if (colon_i < end and tags[colon_i] == .colon) {
                current_prop = lexer.sliceOf(source, tokens, i);
                i = colon_i + 1;
                continue;
            }
        }
        if (tag == .l_brace or tag == .r_brace) {
            current_prop = "";
            i += 1;
            continue;
        }

        if (tag == .hex_color) {
            const raw_hex = lexer.sliceOf(source, tokens, i);
            const bs = starts[i];
            const be: u32 = @intCast(lexer.tokenEnd(source, tag, bs));
            const ce = try sink.allocPrint(gpa, "raw hex color '{s}' in style using theme '{s}'", .{ raw_hex, theme_name });
            const tip = try sink.allocPrint(gpa, "Use a semantic token from `{s}.*` or wrap explicitly in `raw({s})`.", .{ theme_name, raw_hex });
            try sink.emit(gpa, source, bs, be, "E_RAW_STYLE_TOKEN", "raw hex color literal forbidden when `uses` theme is active", ce, tip, null);
        } else if (tag == .number and style_check.isPxLiteral(lexer.sliceOf(source, tokens, i)) and isThemeScaleStyleProp(current_prop)) {
            const raw_px = lexer.sliceOf(source, tokens, i);
            const bs = starts[i];
            const be: u32 = @intCast(lexer.tokenEnd(source, tag, bs));
            const ce = try sink.allocPrint(gpa, "raw pixel literal '{s}' on '{s}:' in style using theme '{s}'", .{ raw_px, current_prop, theme_name });
            const tip = try sink.allocPrint(gpa, "Use a spacing/type token from `{s}.*` or wrap explicitly in `raw({s})`.", .{ theme_name, raw_px });
            try sink.emit(gpa, source, bs, be, "E_RAW_STYLE_TOKEN", "raw pixel literal forbidden on theme-governed style property", ce, tip, null);
        }

        i += 1;
    }
}

pub fn checkStyleMatches(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    params: []const StyleParam,
    enums: []const EnumVariants,
    sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);

    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] != .kw_match) continue;
        const match_tok = i;
        const scrut_i = scan.skipComments(tags, i + 1, end);
        if (scrut_i >= end or tags[scrut_i] != .ident) continue;
        const scrut_name = lexer.sliceOf(source, tokens, scrut_i);

        const lb = scan.skipComments(tags, scrut_i + 1, end);
        if (lb >= end or tags[lb] != .l_brace) continue;
        const rb = scan.findMatchingBrace(tags, lb, end + 1) orelse continue;

        // Resolve scrutinee enum type from style params or infer from first arm `Enum.Variant =>`.
        var enum_type: ?[]const u8 = null;
        for (params) |p| {
            if (std.mem.eql(u8, p.name, scrut_name)) {
                enum_type = p.type_name;
                break;
            }
        }
        if (enum_type == null) {
            enum_type = inferEnumFromMatchArms(source, tokens, lb + 1, rb);
        }
        const et_name = enum_type orelse continue;
        const ev = findEnum(enums, et_name) orelse continue;

        var covered: std.ArrayList(bool) = .empty;
        defer covered.deinit(gpa);
        try covered.appendNTimes(gpa, false, ev.variants.items.len);
        var has_wildcard = false;

        // Walk top-level match arms inside `{ ... }`
        var depth: usize = 0;
        var a = lb + 1;
        while (a < rb) : (a += 1) {
            if (tags[a] == .l_brace) {
                depth += 1;
                continue;
            }
            if (tags[a] == .r_brace) {
                if (depth > 0) depth -= 1;
                continue;
            }
            if (depth != 0) continue;

            if (tags[a] == .fat_arrow) {
                // Pattern immediately precedes `=>`
                const prev = scan.prevNonComment(tags, a, lb + 1) orelse continue;
                if (tags[prev] == .ident) {
                    const pat_word = lexer.sliceOf(source, tokens, prev);
                    if (std.mem.eql(u8, pat_word, "_")) {
                        has_wildcard = true;
                    } else {
                        for (ev.variants.items, 0..) |vname, vi| {
                            if (std.mem.eql(u8, vname, pat_word)) {
                                covered.items[vi] = true;
                                break;
                            }
                        }
                    }
                }
            }
        }

        if (!has_wildcard) {
            for (ev.variants.items, 0..) |vname, vi| {
                if (!covered.items[vi]) {
                    const bs = starts[match_tok];
                    const be: u32 = @intCast(lexer.tokenEnd(source, .ident, starts[scrut_i]));
                    const ce = try sink.allocPrint(gpa, "missing arm '{s}.{s}' in `match {s}`", .{ et_name, vname, scrut_name });
                    const tip = try sink.allocPrint(gpa, "Add `{s}.{s} => {{ ... }}` so `match {s}` exhaustively covers every variant.", .{ et_name, vname, scrut_name });
                    try sink.emit(gpa, source, bs, be, "E_NON_EXHAUSTIVE_MATCH", "non-exhaustive `match` inside `style` declaration", ce, tip, null);
                    break;
                }
            }
        }
    }
}

pub fn parseStyleParams(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: u32,
    body_start: u32,
    out: *std.ArrayList(StyleParam),
) !void {
    const tags = tokens.items(.tag);
    var i: usize = start;
    while (i < body_start and tags[i] != .l_paren) : (i += 1) {}
    if (i >= body_start) return;
    const rp = scan.findMatchingParen(tags, i, body_start) orelse return;
    i += 1;
    while (i < rp) : (i += 1) {
        if (tags[i] == .ident) {
            const colon_i = scan.skipComments(tags, i + 1, rp);
            if (colon_i < rp and tags[colon_i] == .colon) {
                const t_i = scan.skipComments(tags, colon_i + 1, rp);
                if (t_i < rp and tags[t_i] == .ident) {
                    try out.append(gpa, .{
                        .name = lexer.sliceOf(source, tokens, i),
                        .type_name = lexer.sliceOf(source, tokens, t_i),
                    });
                    i = t_i;
                }
            }
        }
    }
}

fn inferEnumFromMatchArms(source: []const u8, tokens: *const TokenList, start: usize, end: usize) ?[]const u8 {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] == .fat_arrow) {
            const prev = scan.prevNonComment(tags, i, start) orelse continue;
            const dot_i = scan.prevNonComment(tags, prev, start) orelse continue;
            if (tags[dot_i] == .dot) {
                const enum_i = scan.prevNonComment(tags, dot_i, start) orelse continue;
                if (tags[enum_i] == .ident) return lexer.sliceOf(source, tokens, enum_i);
            }
        }
    }
    return null;
}

fn findEnum(enums: []const EnumVariants, name: []const u8) ?*const EnumVariants {
    for (enums) |*e| {
        if (std.mem.eql(u8, e.name, name)) return e;
    }
    return null;
}

fn isThemeScaleStyleProp(prop: []const u8) bool {
    return std.mem.eql(u8, prop, "gap") or
        std.mem.eql(u8, prop, "pad") or
        std.mem.eql(u8, prop, "radius") or
        std.mem.eql(u8, prop, "leading") or
        std.mem.eql(u8, prop, "text_size") or
        std.mem.eql(u8, prop, "margin");
}
