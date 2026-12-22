//! Theme token compiler (`:root`, `[data-theme="dark"]`) and CSS property/keyword maps.
//! Pure Layer 1 module: imports ONLY `std` and `slab_syntax`.

const std = @import("std");
const syntax = @import("hull_syntax");
const u = @import("emit_util.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

pub const StateKind = enum(u8) {
    none,
    hover,
    focus_visible,
    disabled,
    active,
    checked,
    selected,
    open,
    dark,
    group_hover,
    current,

    pub fn keyPrefix(self: StateKind) []const u8 {
        return switch (self) {
            .none => "n|",
            .hover => "h|",
            .focus_visible => "f|",
            .disabled => "d|",
            .active => "a|",
            .checked => "c|",
            .selected => "s|",
            .open => "o|",
            .dark => "k|",
            .group_hover => "gh|",
            .current => "cr|",
        };
    }
};

pub const ThemeToken = struct {
    css_name: []u8,
    css_value: []u8,
};

pub const ThemeBank = struct {
    light: std.ArrayList(ThemeToken) = .empty,
    dark: std.ArrayList(ThemeToken) = .empty,

    pub fn deinit(self: *ThemeBank, gpa: std.mem.Allocator) void {
        for ([_]*std.ArrayList(ThemeToken){ &self.light, &self.dark }) |list| {
            for (list.items) |t| { gpa.free(t.css_name); gpa.free(t.css_value); }
            list.deinit(gpa);
        }
    }

    pub fn addToken(self: *ThemeBank, gpa: std.mem.Allocator, is_dark: bool, raw_name: []const u8, css_value: []u8) !void {
        const list = if (is_dark) &self.dark else &self.light;
        const css_name = try u.toCssVarName(gpa, raw_name);
        errdefer gpa.free(css_name);
        for (list.items) |*existing| {
            if (std.mem.eql(u8, existing.css_name, css_name)) {
                gpa.free(css_name);
                gpa.free(existing.css_value);
                existing.css_value = css_value;
                return;
            }
        }
        try list.append(gpa, .{ .css_name = css_name, .css_value = css_value });
    }

    pub fn compileTheme(self: *ThemeBank, gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, body_start: usize, end_tok: usize) !void {
        const limit = if (end_tok > 0) end_tok - 1 else 0;
        try self.compileEntries(gpa, source, tokens, false, body_start + 1, limit);
    }

    fn compileEntries(self: *ThemeBank, gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, is_dark: bool, start: usize, limit: usize) std.mem.Allocator.Error!void {
        const tags = tokens.items(.tag);
        var i = start;
        while (i < limit) {
            i = u.skipComments(tags, i, limit);
            if (i >= limit) break;
            if (!is_dark and tags[i] == .kw_dark) {
                const brace = u.skipComments(tags, i + 1, limit);
                if (brace < limit and tags[brace] == .l_brace) {
                    const close = u.findMatchingBrace(tags, brace, limit) orelse break;
                    try self.compileEntries(gpa, source, tokens, true, brace + 1, close);
                    i = close + 1;
                    continue;
                }
            }
            if (tags[i] == .ident) {
                const colon = u.skipComments(tags, i + 1, limit);
                if (colon < limit and tags[colon] == .colon) {
                    const vs = u.skipComments(tags, colon + 1, limit);
                    const ve = u.scanLineEnd(source, tokens, tags, vs, limit);
                    const val = try formatThemeValue(gpa, source, tokens, vs, ve);
                    errdefer gpa.free(val);
                    try self.addToken(gpa, is_dark, lexer.sliceOf(source, tokens, i), val);
                    i = ve;
                    continue;
                }
            }
            i += 1;
        }
    }

    pub fn emitRootVars(self: *const ThemeBank, gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
        try emitTokenBlock(gpa, out, ":root{color-scheme:light;", self.light.items, "--bg:#ffffff;--fg:#09090b;--ring:#18181b;");
        try emitTokenBlock(gpa, out, "}\n[data-theme=\"dark\"]{color-scheme:dark;", self.dark.items, "--bg:#09090b;--fg:#fafafa;--ring:#d4d4d8;");
        try out.appendSlice(gpa, "}\n");
    }
};

fn emitTokenBlock(gpa: std.mem.Allocator, out: *std.ArrayList(u8), header: []const u8, items: []const ThemeToken, fallback: []const u8) !void {
    try out.appendSlice(gpa, header);
    if (items.len == 0) return out.appendSlice(gpa, fallback);
    for (items) |tok| {
        try out.appendSlice(gpa, tok.css_name);
        try out.append(gpa, ':');
        try out.appendSlice(gpa, tok.css_value);
        try out.append(gpa, ';');
    }
}

pub fn formatThemeValue(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize) ![]u8 {
    const tags = tokens.items(.tag);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    if (start < end and tags[start] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, start), "shadow")) {
        const lp = u.skipComments(tags, start + 1, end);
        if (lp < end and tags[lp] == .l_paren) {
            var depth: usize = 0;
            var i = lp + 1;
            var need_space = false;
            while (i < end) : (i += 1) {
                const t = tags[i];
                if (t == .comment) continue;
                if (t == .l_paren) {
                    depth += 1;
                    try out.append(gpa, '(');
                    need_space = false;
                } else if (t == .r_paren) {
                    if (depth == 0) break;
                    depth -= 1;
                    try out.append(gpa, ')');
                    need_space = true;
                } else if (t == .comma) {
                    if (depth == 0) {
                        if (out.items.len > 0 and out.items[out.items.len - 1] != ' ') try out.append(gpa, ' ');
                    } else try out.append(gpa, ',');
                    need_space = false;
                } else {
                    if (need_space and out.items.len > 0 and out.items[out.items.len - 1] != '(' and out.items[out.items.len - 1] != ' ') {
                        try out.append(gpa, ' ');
                    }
                    try out.appendSlice(gpa, lexer.sliceOf(source, tokens, i));
                    need_space = true;
                }
            }
            return out.toOwnedSlice(gpa);
        }
    }

    var i = start;
    var first = true;
    while (i < end) : (i += 1) {
        if (tags[i] == .comment) continue;
        if (!first) try out.append(gpa, ' ');
        first = false;
        try out.appendSlice(gpa, lexer.sliceOf(source, tokens, i));
    }
    return out.toOwnedSlice(gpa);
}

pub fn isViewStyleProp(prop: []const u8) bool {
    const names = [_][]const u8{
        "dir",            "gap",            "pad",           "pad_x",      "pad_y",     "align",
        "justify",        "w",              "h",             "bg",         "fg",        "radius",
        "min_w",          "max_w",          "min_h",         "max_h",      "wrap",      "shrink",
        "grow",           "flex",           "container_type", "container_name", "bg_gradient", "gradient",
        "backdrop_blur",  "transform",      "box_sizing",    "object_fit", "grid_cols", "grid_rows",
        "col_span",       "row_span",       "tabular_nums",  "white_space", "user_select", "pointer_events",
        "overscroll",     "aspect",         "letter_spacing", "line_height", "truncate",
    };
    for (names) |n| if (std.mem.eql(u8, prop, n)) return true;
    return false;
}

pub fn isMultiTokenStyleProp(prop: []const u8) bool {
    const names = [_][]const u8{ "border", "border_top", "border_bottom", "border_left", "border_right", "flex", "inset" };
    for (names) |n| if (std.mem.eql(u8, prop, n)) return true;
    return false;
}

pub fn mapStylePropName(prop: []const u8) ?[]const u8 {
    const map = .{
        .{ "bg", "background-color" },           .{ "fg", "color" },                    .{ "radius", "border-radius" },
        .{ "shadow", "box-shadow" },             .{ "gap", "gap" },                     .{ "pad", "padding" },
        .{ "pad_x", "padding-inline" },          .{ "pad_y", "padding-block" },         .{ "h", "height" },
        .{ "w", "width" },                       .{ "min_h", "min-height" },            .{ "max_h", "max-height" },
        .{ "min_w", "min-width" },               .{ "max_w", "max-width" },             .{ "display", "display" },
        .{ "dir", "flex-direction" },            .{ "align", "align-items" },           .{ "justify", "justify-content" },
        .{ "wrap", "flex-wrap" },                .{ "shrink", "flex-shrink" },          .{ "grow", "flex-grow" },
        .{ "flex", "flex" },                     .{ "font_weight", "font-weight" },     .{ "text_size", "font-size" },
        .{ "leading", "line-height" },           .{ "line_height", "line-height" },     .{ "white_space", "white-space" },
        .{ "text_align", "text-align" },         .{ "letter_spacing", "letter-spacing" }, .{ "border", "border" },
        .{ "border_color", "border-color" },     .{ "border_top", "border-top" },       .{ "border_bottom", "border-bottom" },
        .{ "border_left", "border-left" },       .{ "border_right", "border-right" },   .{ "top", "top" },
        .{ "right", "right" },                   .{ "bottom", "bottom" },               .{ "left", "left" },
        .{ "inset", "inset" },                   .{ "inset_x", "inset-inline" },        .{ "inset_y", "inset-block" },
        .{ "margin", "margin" },                 .{ "margin_x", "margin-inline" },      .{ "margin_y", "margin-block" },
        .{ "cursor", "cursor" },                 .{ "select", "user-select" },          .{ "user_select", "user-select" },
        .{ "opacity", "opacity" },               .{ "pointer_events", "pointer-events" }, .{ "overscroll", "overscroll-behavior" },
        .{ "outline", "outline" },               .{ "overflow", "overflow" },           .{ "overflow_x", "overflow-x" },
        .{ "overflow_y", "overflow-y" },         .{ "text_overflow", "text-overflow" }, .{ "pos", "position" },
        .{ "z", "z-index" },                     .{ "contain", "contain" },             .{ "tabular_nums", "font-variant-numeric" },
        .{ "container_type", "container-type" }, .{ "container_name", "container-name" }, .{ "box_sizing", "box-sizing" },
        .{ "object_fit", "object-fit" },         .{ "bg_gradient", "background-image" }, .{ "gradient", "background-image" },
        .{ "backdrop_blur", "backdrop-filter" }, .{ "transform", "transform" },         .{ "grid_cols", "grid-template-columns" },
        .{ "grid_rows", "grid-template-rows" },  .{ "col_span", "grid-column" },        .{ "row_span", "grid-row" },
        .{ "aspect", "aspect-ratio" },           .{ "truncate", "overflow" },
    };
    inline for (map) |e| if (std.mem.eql(u8, prop, e[0])) return e[1];
    return null;
}

pub fn mapDisplay(raw: []const u8) []const u8 {
    const map = .{ .{ "InlineFlex", "inline-flex" }, .{ "Flex", "flex" }, .{ "Grid", "grid" }, .{ "Block", "block" }, .{ "Inline", "inline" }, .{ "None", "none" } };
    inline for (map) |e| if (std.mem.eql(u8, raw, e[0])) return e[1];
    return raw;
}

pub fn mapDir(raw: []const u8) []const u8 {
    const map = .{ .{ "Row", "row" }, .{ "Col", "column" }, .{ "RowReverse", "row-reverse" }, .{ "ColReverse", "column-reverse" } };
    inline for (map) |e| if (std.mem.eql(u8, raw, e[0])) return e[1];
    return raw;
}

pub fn mapAlign(raw: []const u8) []const u8 {
    const map = .{ .{ "Center", "center" }, .{ "Start", "flex-start" }, .{ "End", "flex-end" }, .{ "Stretch", "stretch" }, .{ "Baseline", "baseline" } };
    inline for (map) |e| if (std.mem.eql(u8, raw, e[0])) return e[1];
    return raw;
}

pub fn mapJustify(raw: []const u8) []const u8 {
    const map = .{ .{ "Center", "center" }, .{ "Start", "flex-start" }, .{ "End", "flex-end" }, .{ "Between", "space-between" }, .{ "Around", "space-around" }, .{ "Evenly", "space-evenly" } };
    inline for (map) |e| if (std.mem.eql(u8, raw, e[0])) return e[1];
    return raw;
}

pub fn mapTransitionProp(raw: []const u8) []const u8 {
    const map = .{ .{ "bg", "background-color" }, .{ "border_color", "border-color" }, .{ "color", "color" }, .{ "opacity", "opacity" }, .{ "transform", "transform" }, .{ "shadow", "box-shadow" } };
    inline for (map) |e| if (std.mem.eql(u8, raw, e[0])) return e[1];
    return raw;
}

pub fn mapEasing(raw: []const u8) []const u8 {
    const map = .{ .{ "EaseOut", "ease-out" }, .{ "EaseIn", "ease-in" }, .{ "EaseInOut", "ease-in-out" }, .{ "Linear", "linear" } };
    inline for (map) |e| if (std.mem.eql(u8, raw, e[0])) return e[1];
    return "ease";
}

pub fn mapStyleKeywordOrRaw(gpa: std.mem.Allocator, raw: []const u8) ![]u8 {
    const map = .{
        .{ "None", "none" },               .{ "Pointer", "pointer" },     .{ "Default", "default" },
        .{ "NotAllowed", "not-allowed" },  .{ "Transparent", "transparent" }, .{ "Solid", "solid" },
        .{ "Dashed", "dashed" },           .{ "Dotted", "dotted" },       .{ "Auto", "auto" },
        .{ "Hidden", "hidden" },           .{ "Relative", "relative" },   .{ "Absolute", "absolute" },
        .{ "Sticky", "sticky" },           .{ "Fixed", "fixed" },         .{ "Strict", "strict" },
        .{ "NoWrap", "nowrap" },           .{ "Nowrap", "nowrap" },       .{ "Pre", "pre" },
        .{ "PreWrap", "pre-wrap" },        .{ "PreLine", "pre-line" },    .{ "Normal", "normal" },
        .{ "Wrap", "wrap" },               .{ "WrapReverse", "wrap-reverse" }, .{ "Left", "left" },
        .{ "Right", "right" },             .{ "Text", "text" },           .{ "All", "all" },
        .{ "Ellipsis", "ellipsis" },       .{ "InlineSize", "inline-size" }, .{ "Size", "size" },
        .{ "BorderBox", "border-box" },    .{ "ContentBox", "content-box" }, .{ "Cover", "cover" },
        .{ "Contain", "contain" },         .{ "Fill", "fill" },           .{ "ScaleDown", "scale-down" },
        .{ "Full", "100%" },               .{ "Fit", "fit-content" },     .{ "Screen", "100vw" },
    };
    inline for (map) |e| if (std.mem.eql(u8, raw, e[0])) return gpa.dupe(u8, e[1]);
    return gpa.dupe(u8, raw);
}

pub fn tagToStateKind(tag: Tag) ?StateKind {
    return switch (tag) {
        .kw_hover => .hover,
        .kw_focus_visible => .focus_visible,
        .kw_disabled => .disabled,
        .kw_active => .active,
        .kw_checked => .checked,
        .kw_selected => .selected,
        .kw_open => .open,
        .kw_dark => .dark,
        .kw_group_hover => .group_hover,
        else => null,
    };
}

pub fn tokenToStateKind(tag: Tag, text: []const u8) ?StateKind {
    if (tagToStateKind(tag)) |k| return k;
    return if (tag == .ident and std.mem.eql(u8, text, "current")) .current else null;
}

pub fn formatTransitionDecl(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize) ![]u8 {
    const tags = tokens.items(.tag);
    var props: std.ArrayList([]const u8) = .empty;
    defer props.deinit(gpa);
    var dur: []const u8 = "150ms";
    var ease: []const u8 = "ease-out";
    var in_list = false;
    for (start..end) |i| {
        const t = tags[i];
        if (t == .comment or t == .comma) continue;
        if (t == .l_bracket) {
            in_list = true;
        } else if (t == .r_bracket) {
            in_list = false;
        } else if (in_list) {
            try props.append(gpa, mapTransitionProp(lexer.sliceOf(source, tokens, i)));
        } else if (t == .number) {
            dur = lexer.sliceOf(source, tokens, i);
        } else if (t == .ident) {
            ease = mapEasing(lexer.sliceOf(source, tokens, i));
        }
    }
    if (props.items.len == 0) return gpa.dupe(u8, "");
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "transition:");
    for (props.items, 0..) |p, idx| {
        if (idx > 0) try out.append(gpa, ',');
        try u.appendFmt(gpa, &out, "{s} {s} {s}", .{ p, dur, ease });
    }
    return out.toOwnedSlice(gpa);
}

pub fn collectStyleAtoms(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, out: *std.ArrayList([]u8)) !void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) {
        i = u.skipComments(tags, i, end);
        if (i >= end) break;
        try out.ensureUnusedCapacity(gpa, 1);
        if (tags[i] == .ident and i + 2 < end and tags[i + 1] == .dot and tags[i + 2] == .ident) {
            out.appendAssumeCapacity(try u.toCssVarRef(gpa, lexer.sliceOf(source, tokens, i + 2)));
            i += 3;
            continue;
        }
        out.appendAssumeCapacity(try mapStyleKeywordOrRaw(gpa, lexer.sliceOf(source, tokens, i)));
        i += 1;
    }
}

pub fn formatStyleValueList(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize) ![]u8 {
    var parts: std.ArrayList([]u8) = .empty;
    defer {
        for (parts.items) |p| gpa.free(p);
        parts.deinit(gpa);
    }
    try collectStyleAtoms(gpa, source, tokens, start, end, &parts);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (parts.items, 0..) |p, idx| {
        if (idx > 0) try out.append(gpa, ' ');
        try out.appendSlice(gpa, p);
    }
    return out.toOwnedSlice(gpa);
}

fn formatAspectValue(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize) ![]u8 {
    const tags = tokens.items(.tag);
    if (tags[start] == .string) return gpa.dupe(u8, u.unquote(lexer.sliceOf(source, tokens, start)));
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var prev_slash = false;
    for (start..end) |j| {
        if (tags[j] == .comment) continue;
        if (tags[j] == .comma) break;
        if (tags[j] == .slash) { try out.append(gpa, '/'); prev_slash = true; continue; }
        if (out.items.len > 0 and !prev_slash) try out.append(gpa, ' ');
        const mapped = try mapStyleKeywordOrRaw(gpa, lexer.sliceOf(source, tokens, j));
        defer gpa.free(mapped);
        try out.appendSlice(gpa, mapped);
        prev_slash = false;
    }
    return out.toOwnedSlice(gpa);
}

pub fn formatSingleStyleValue(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, prop: []const u8, start: usize, end: usize) ![]u8 {
    const tags = tokens.items(.tag);
    const i = u.skipComments(tags, start, end);
    if (i >= end) return gpa.dupe(u8, "");
    if (std.mem.eql(u8, prop, "aspect")) return formatAspectValue(gpa, source, tokens, i, end);
    if (tags[i] == .ident and i + 2 < end and tags[i + 1] == .dot and tags[i + 2] == .ident) {
        return u.toCssVarRef(gpa, lexer.sliceOf(source, tokens, i + 2));
    }
    if (tags[i] == .minus) {
        const nxt = u.skipComments(tags, i + 1, end);
        if (nxt < end and tags[nxt] == .number) return std.fmt.allocPrint(gpa, "-{s}", .{lexer.sliceOf(source, tokens, nxt)});
    }
    const raw = lexer.sliceOf(source, tokens, i);
    if (std.mem.eql(u8, prop, "tabular_nums")) {
        if (std.mem.eql(u8, raw, "true")) return gpa.dupe(u8, "tabular-nums");
        if (std.mem.eql(u8, raw, "false")) return gpa.dupe(u8, "normal");
    }
    if (std.mem.eql(u8, prop, "truncate")) {
        return gpa.dupe(u8, if (std.mem.eql(u8, raw, "true")) "hidden;text-overflow:ellipsis;white-space:nowrap" else "");
    }
    if (std.mem.eql(u8, prop, "display")) return gpa.dupe(u8, mapDisplay(raw));
    if (std.mem.eql(u8, prop, "dir")) return gpa.dupe(u8, mapDir(raw));
    if (std.mem.eql(u8, prop, "align")) return gpa.dupe(u8, mapAlign(raw));
    if (std.mem.eql(u8, prop, "justify")) return gpa.dupe(u8, mapJustify(raw));
    return mapStyleKeywordOrRaw(gpa, raw);
}

pub fn formatViewPropDecl(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, prop: []const u8, vs: usize, ve: usize) !?[]u8 {
    if (!isViewStyleProp(prop)) return null;
    const css_prop = mapStylePropName(prop) orelse return null;
    const val = if (isMultiTokenStyleProp(prop))
        try formatStyleValueList(gpa, source, tokens, vs, ve)
    else
        try formatSingleStyleValue(gpa, source, tokens, prop, vs, ve);
    defer gpa.free(val);
    if (val.len == 0) return null;
    return try std.fmt.allocPrint(gpa, "{s}:{s}", .{ css_prop, val });
}
