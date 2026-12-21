//! Style/color/surface parsing helpers for `a11y_tree_contrast`.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `slab_ir`, `scan`, `a11y_check`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const scan = @import("scan.zig");
const a11y_check = @import("a11y_check.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const ThemeTable = ir_mod.theme_ir.ThemeTable;
const Rgba = ir_mod.theme_ir.Rgba;

pub const ColorKind = enum { none, transparent, token, hex, rgba };
pub const ResolvedColor = struct { rgba: Rgba, raw: []const u8, has_dark: bool };
pub const StateBg = struct { state: []const u8, bg: ColorRef = .{}, fg: ColorRef = .{} };
pub const StyleArm = struct { variant: []const u8, props: StyleProps = .{} };
pub const StyleInfo = struct { name: []const u8, base: StyleProps = .{}, arms: std.ArrayList(StyleArm) = .empty };

pub const ColorRef = struct {
    kind: ColorKind = .none,
    theme: []const u8 = "",
    token: []const u8 = "",
    rgba_val: Rgba = .{},
    pub fn isSet(self: ColorRef) bool {
        return self.kind == .token or self.kind == .hex or self.kind == .rgba;
    }
    pub fn resolve(self: ColorRef, themes: *const ThemeTable, is_dark: bool) ?ResolvedColor {
        return switch (self.kind) {
            .none, .transparent => null,
            .rgba => .{ .rgba = self.rgba_val, .raw = self.token, .has_dark = false },
            .hex => if (ir_mod.theme_ir.hexToLinearRgba(self.token)) |c| .{ .rgba = c, .raw = self.token, .has_dark = false } else null,
            .token => {
                const spec = themes.findTheme(self.theme) orelse return null;
                const tok = spec.resolveToken(self.token, is_dark) orelse return null;
                return if (tok.kind == .color) .{ .rgba = tok.rgba, .raw = tok.raw, .has_dark = specHasDarkColor(spec, self.token) } else null;
            },
        };
    }
};

pub const ResolvedSurface = struct {
    is_set: bool = false,
    light: Rgba = .{},
    dark: Rgba = .{},
    has_dark: bool = false,
    theme: []const u8 = "",
    token: []const u8 = "",
    raw_l: []const u8 = "",
    raw_d: []const u8 = "",
    pub fn eqlMeta(a: ResolvedSurface, b: ResolvedSurface) bool {
        return a.is_set == b.is_set and std.mem.eql(u8, a.theme, b.theme) and std.mem.eql(u8, a.token, b.token) and std.mem.eql(u8, a.raw_l, b.raw_l);
    }
};

pub const ResolvedStateBg = struct { state: []const u8, surface: ResolvedSurface };

pub fn resolveSurface(bg: ColorRef, parent: ResolvedSurface, themes: *const ThemeTable) ResolvedSurface {
    if (!bg.isSet()) return parent;
    const bg_l = bg.resolve(themes, false) orelse return parent;
    const has_dark = bg_l.has_dark or parent.has_dark;
    const bg_d = if (has_dark) (bg.resolve(themes, true) orelse bg_l) else bg_l;
    if (bg_l.rgba.a >= 0.999 and bg_d.rgba.a >= 0.999) {
        return .{
            .is_set = true,
            .light = bg_l.rgba,
            .dark = bg_d.rgba,
            .has_dark = bg_l.has_dark,
            .theme = bg.theme,
            .token = bg.token,
            .raw_l = bg_l.raw,
            .raw_d = bg_d.raw,
        };
    }
    if (!parent.is_set) return .{};
    return .{
        .is_set = true,
        .light = a11y_check.compositeOverSrgb(bg_l.rgba, parent.light),
        .dark = a11y_check.compositeOverSrgb(bg_d.rgba, if (parent.has_dark) parent.dark else parent.light),
        .has_dark = has_dark,
        .theme = if (bg.theme.len > 0) bg.theme else parent.theme,
        .token = if (bg.token.len > 0) bg.token else parent.token,
        .raw_l = bg_l.raw,
        .raw_d = bg_d.raw,
    };
}

pub const StyleProps = struct {
    bg: ColorRef = .{},
    fg: ColorRef = .{},
    text_size_px: ?f32 = null,
    font_weight: ?u32 = null,
    states: [8]StateBg = undefined,
    state_len: u8 = 0,
    pub fn addState(self: *StyleProps, st: StateBg) void {
        for (self.states[0..self.state_len]) |*e| if (std.mem.eql(u8, e.state, st.state)) {
            if (st.bg.kind != .none) e.bg = st.bg;
            if (st.fg.kind != .none) e.fg = st.fg;
            return;
        };
        if (self.state_len < self.states.len) {
            self.states[self.state_len] = st;
            self.state_len += 1;
        }
    }
    pub fn overlay(self: *StyleProps, other: StyleProps) void {
        if (other.bg.kind != .none) self.bg = other.bg;
        if (other.fg.kind != .none) self.fg = other.fg;
        if (other.text_size_px) |sz| self.text_size_px = sz;
        if (other.font_weight) |fw| self.font_weight = fw;
        for (other.states[0..other.state_len]) |st| self.addState(st);
    }
};

pub const Ctx = struct {
    source: []const u8,
    tokens: *const TokenList,
    themes: *const ThemeTable,
    styles: []const StyleInfo = &.{},
    style_map: *const std.StringHashMapUnmanaged(usize),
};

pub fn parseStyleBlock(gpa: std.mem.Allocator, ctx: *const Ctx, start: usize, end: usize, ut: []const u8, out: *StyleProps, arms: ?*std.ArrayList(StyleArm)) std.mem.Allocator.Error!void {
    const tags = ctx.tokens.items(.tag);
    var i = start;
    while (i < end) {
        i = scan.skipComments(tags, i, end);
        if (i >= end) break;
        if (stateBlockName(ctx.source, ctx.tokens, i)) |sname| {
            const lb = scan.skipComments(tags, i + 1, end);
            if (lb < end and tags[lb] == .l_brace) {
                const rb = scan.findMatchingBrace(tags, lb, end) orelse end;
                var sp: StyleProps = .{};
                try parseStyleBlock(gpa, ctx, lb + 1, rb, ut, &sp, null);
                if (sp.bg.kind != .none or sp.fg.kind != .none) out.addState(.{ .state = sname, .bg = sp.bg, .fg = sp.fg });
                i = @min(rb + 1, end);
                continue;
            }
        }
        if (tags[i] == .kw_match and arms != null) {
            const nxt = scan.skipComments(tags, i + 1, end);
            if (nxt < end and tags[nxt] != .colon) if (findNextBrace(tags, nxt, end)) |b| {
                const rb = scan.findMatchingBrace(tags, b, end) orelse end;
                var a = b + 1;
                while (a < rb) : (a += 1) {
                    if (tags[a] != .fat_arrow) continue;
                    const prev = scan.prevNonComment(tags, a, b + 1) orelse continue;
                    const alb = scan.skipComments(tags, a + 1, rb);
                    if (tags[prev] != .ident or alb >= rb or tags[alb] != .l_brace) continue;
                    const arb = scan.findMatchingBrace(tags, alb, rb) orelse rb;
                    var arm: StyleArm = .{ .variant = lexer.sliceOf(ctx.source, ctx.tokens, prev) };
                    try parseStyleBlock(gpa, ctx, alb + 1, arb, ut, &arm.props, null);
                    try arms.?.append(gpa, arm);
                    a = arb;
                }
                i = @min(rb + 1, end);
                continue;
            };
        }
        if (isSkippedSubblock(tags[i])) {
            const nxt = scan.skipComments(tags, i + 1, end);
            if (nxt < end and tags[nxt] == .l_brace) {
                i = @min((scan.findMatchingBrace(tags, nxt, end) orelse end) + 1, end);
                continue;
            }
            if ((tags[i] == .kw_at or tags[i] == .kw_container) and nxt < end and tags[nxt] != .colon) if (findNextBrace(tags, nxt, end)) |lb| {
                i = @min((scan.findMatchingBrace(tags, lb, end) orelse end) + 1, end);
                continue;
            };
        }
        if (scan.isWordTag(tags[i])) {
            const col = scan.skipComments(tags, i + 1, end);
            if (col < end and tags[col] == .colon) {
                const vs = scan.skipComments(tags, col + 1, end);
                const ve = findStyleValEnd(ctx.source, ctx.tokens, vs, end);
                applyProp(ctx, lexer.sliceOf(ctx.source, ctx.tokens, i), vs, ve, ut, out);
                i = if (ve < end and tags[ve] == .comma) ve + 1 else ve;
                continue;
            }
        }
        i += 1;
    }
}

pub fn parseElemProps(ctx: *const Ctx, start: usize, end: usize, view_theme: []const u8, has_text_prop: *bool) StyleProps {
    const tags = ctx.tokens.items(.tag);
    var from_style: StyleProps, var inline_props: StyleProps = .{ .{}, .{} };
    var pdepth: usize, var bdepth: usize, var kdepth: usize = .{ 0, 0, 0 };
    var j = start;
    while (j < end) {
        const t = tags[j];
        if (t == .comment) { j += 1; continue; }
        if (t == .l_paren or t == .l_brace or t == .l_bracket) {
            if (t == .l_paren) pdepth += 1 else if (t == .l_brace) bdepth += 1 else kdepth += 1;
            j += 1;
            continue;
        }
        if (t == .r_paren or t == .r_brace or t == .r_bracket) {
            if (t == .r_paren and pdepth > 0) pdepth -= 1 else if (t == .r_brace and bdepth > 0) bdepth -= 1 else if (t == .r_bracket and kdepth > 0) kdepth -= 1;
            j += 1;
            continue;
        }
        if (pdepth == 0 and bdepth == 0 and kdepth == 0 and scan.isWordTag(t)) {
            const col = scan.skipComments(tags, j + 1, end);
            if (col < end and tags[col] == .colon) {
                const prop = lexer.sliceOf(ctx.source, ctx.tokens, j);
                const vs = scan.skipComments(tags, col + 1, end);
                const ve = scan.findPropValueEnd(tags, vs, end);
                if (t == .kw_style and vs < ve and tags[vs] == .ident) applyStyleRef(ctx, vs, ve, &from_style)
                else if (std.mem.eql(u8, prop, "label") or std.mem.eql(u8, prop, "value")) has_text_prop.* = true
                else applyProp(ctx, prop, vs, ve, view_theme, &inline_props);
                j = if (ve < end and tags[ve] == .comma) ve + 1 else ve;
                continue;
            }
        }
        j += 1;
    }
    from_style.overlay(inline_props);
    return from_style;
}

fn applyStyleRef(ctx: *const Ctx, vs: usize, ve: usize, out: *StyleProps) void {
    const tags = ctx.tokens.items(.tag);
    const info = &ctx.styles[ctx.style_map.get(lexer.sliceOf(ctx.source, ctx.tokens, vs)) orelse return];
    out.overlay(info.base);
    const lp = scan.skipComments(tags, vs + 1, ve);
    if (lp >= ve or tags[lp] != .l_paren) return;
    const rp = scan.findMatchingParen(tags, lp, ve) orelse return;
    var k = lp + 1;
    while (k < rp) {
        const ae = scan.findPropValueEnd(tags, k, rp);
        const last = scan.prevNonComment(tags, ae, k) orelse ae;
        if (last < ae and tags[last] == .ident) {
            const vname = lexer.sliceOf(ctx.source, ctx.tokens, last);
            for (info.arms.items) |arm| if (std.mem.eql(u8, arm.variant, vname)) out.overlay(arm.props);
        }
        k = if (ae < rp and tags[ae] == .comma) ae + 1 else ae;
    }
}

fn applyProp(ctx: *const Ctx, prop: []const u8, vs: usize, ve: usize, ut: []const u8, out: *StyleProps) void {
    if (std.mem.eql(u8, prop, "bg")) {
        const c = parseColorVal(ctx, vs, ve, ut);
        if (c.kind != .none) out.bg = c;
    } else if (std.mem.eql(u8, prop, "fg")) {
        const c = parseColorVal(ctx, vs, ve, ut);
        if (c.kind != .none) out.fg = c;
    } else if (std.mem.eql(u8, prop, "text_size")) {
        if (parseTextSizePx(ctx, vs, ve, ut)) |px| out.text_size_px = px;
    } else if (std.mem.eql(u8, prop, "font_weight")) {
        if (parseFontWeight(ctx, vs, ve)) |fw| out.font_weight = fw;
    }
}

fn parseThemeRef(ctx: *const Ctx, t0: usize, ve: usize, ut: []const u8) ?struct { theme: []const u8, tok: []const u8 } {
    const tags = ctx.tokens.items(.tag);
    const w = lexer.sliceOf(ctx.source, ctx.tokens, t0);
    const n1 = scan.skipComments(tags, t0 + 1, ve);
    if (n1 < ve and tags[n1] == .dot) {
        const n2 = scan.skipComments(tags, n1 + 1, ve);
        if (n2 < ve and scan.isWordTag(tags[n2]) and scan.skipComments(tags, n2 + 1, ve) >= ve) {
            return .{ .theme = w, .tok = lexer.sliceOf(ctx.source, ctx.tokens, n2) };
        }
        return null;
    }
    return if (n1 >= ve and ut.len > 0) .{ .theme = ut, .tok = w } else null;
}

fn parseInlineRgba(ctx: *const Ctx, start: usize, limit: usize) ?Rgba {
    const tags = ctx.tokens.items(.tag);
    const lp = scan.skipComments(tags, start, limit);
    if (lp >= limit or tags[lp] != .l_paren) return null;
    const rp = scan.findMatchingParen(tags, lp, limit) orelse return null;
    var vals: [4]f32 = .{ 0, 0, 0, 1 };
    var count: usize = 0;
    for (lp + 1..rp) |i| {
        if (tags[i] == .number and count < 4) {
            vals[count] = std.fmt.parseFloat(f32, lexer.sliceOf(ctx.source, ctx.tokens, i)) catch return null;
            count += 1;
        }
    }
    if (count < 3) return null;
    return .{
        .r = a11y_check.srgbToLinear(std.math.clamp(vals[0] / 255.0, 0.0, 1.0)),
        .g = a11y_check.srgbToLinear(std.math.clamp(vals[1] / 255.0, 0.0, 1.0)),
        .b = a11y_check.srgbToLinear(std.math.clamp(vals[2] / 255.0, 0.0, 1.0)),
        .a = std.math.clamp(vals[3], 0.0, 1.0),
    };
}

fn parseColorVal(ctx: *const Ctx, vs: usize, ve: usize, ut: []const u8) ColorRef {
    const tags = ctx.tokens.items(.tag);
    const t0 = scan.skipComments(tags, vs, ve);
    if (t0 >= ve) return .{};
    if (tags[t0] == .hex_color) return .{ .kind = .hex, .token = lexer.sliceOf(ctx.source, ctx.tokens, t0) };
    if (tags[t0] == .kw_none) return .{ .kind = .transparent };
    if (tags[t0] != .ident) return .{};
    const w = lexer.sliceOf(ctx.source, ctx.tokens, t0);
    if (std.ascii.eqlIgnoreCase(w, "transparent") or std.ascii.eqlIgnoreCase(w, "none")) return .{ .kind = .transparent };
    if (std.mem.eql(u8, w, "rgba") or std.mem.eql(u8, w, "rgb")) {
        if (parseInlineRgba(ctx, t0 + 1, ve)) |c| return .{ .kind = .rgba, .token = w, .rgba_val = c };
        return .{};
    }
    if (std.mem.eql(u8, w, "raw")) {
        const lp = scan.skipComments(tags, t0 + 1, ve);
        if (lp < ve and tags[lp] == .l_paren) {
            const rp = scan.findMatchingParen(tags, lp, ve) orelse ve;
            return parseColorVal(ctx, lp + 1, rp, ut);
        }
        return .{};
    }
    if (parseThemeRef(ctx, t0, ve, ut)) |ref| {
        if (ctx.themes.resolveToken(ref.theme, ref.tok, false)) |t| {
            if (t.kind == .color) return .{ .kind = .token, .theme = ref.theme, .token = ref.tok };
        }
    }
    return .{};
}

fn parseTextSizePx(ctx: *const Ctx, vs: usize, ve: usize, ut: []const u8) ?f32 {
    const tags = ctx.tokens.items(.tag);
    const t0 = scan.skipComments(tags, vs, ve);
    if (t0 >= ve) return null;
    if (tags[t0] == .number) {
        const raw = lexer.sliceOf(ctx.source, ctx.tokens, t0);
        if (std.mem.endsWith(u8, raw, "px")) return ir_mod.theme_ir.parsePxFloat(raw);
    }
    if (tags[t0] == .ident) if (parseThemeRef(ctx, t0, ve, ut)) |ref| {
        if (ctx.themes.resolveToken(ref.theme, ref.tok, false)) |t| if (t.kind == .px) return t.px_val;
    };
    return null;
}

fn parseFontWeight(ctx: *const Ctx, vs: usize, ve: usize) ?u32 {
    const tags = ctx.tokens.items(.tag);
    const t0 = scan.skipComments(tags, vs, ve);
    if (t0 >= ve) return null;
    if (tags[t0] == .number) return std.fmt.parseInt(u32, lexer.sliceOf(ctx.source, ctx.tokens, t0), 10) catch null;
    if (tags[t0] != .ident) return null;
    const w = lexer.sliceOf(ctx.source, ctx.tokens, t0);
    if (std.ascii.eqlIgnoreCase(w, "bold") or std.ascii.eqlIgnoreCase(w, "extrabold") or std.ascii.eqlIgnoreCase(w, "black")) return 700;
    if (std.ascii.eqlIgnoreCase(w, "semibold")) return 600;
    if (std.ascii.eqlIgnoreCase(w, "medium")) return 500;
    return if (std.ascii.eqlIgnoreCase(w, "normal") or std.ascii.eqlIgnoreCase(w, "regular")) 400 else null;
}

fn stateBlockName(source: []const u8, tokens: *const TokenList, i: usize) ?[]const u8 {
    return switch (tokens.items(.tag)[i]) {
        .kw_hover => "hover",
        .kw_focus_visible => "focus_visible",
        .kw_active => "active",
        .kw_selected => "selected",
        .kw_checked => "checked",
        .ident => blk: {
            const w = lexer.sliceOf(source, tokens, i);
            if (std.mem.eql(u8, w, "current")) break :blk "current";
            if (std.mem.eql(u8, w, "focus")) break :blk "focus";
            break :blk null;
        },
        else => null,
    };
}
fn isSkippedSubblock(t: lexer.Tag) bool {
    return t == .kw_disabled or t == .kw_open or t == .kw_group_hover or t == .kw_at or t == .kw_container;
}
fn findNextBrace(tags: []const lexer.Tag, start: usize, end: usize) ?usize {
    for (start..end) |j| if (tags[j] == .l_brace) return j;
    return null;
}
fn specHasDarkColor(spec: *const ir_mod.theme_ir.ThemeSpec, token_name: []const u8) bool {
    for (spec.tokens.items) |t| if (t.is_dark and t.kind == .color and std.mem.eql(u8, t.name, token_name)) return true;
    return false;
}
fn findStyleValEnd(source: []const u8, tokens: *const TokenList, vs: usize, end: usize) usize {
    const tags = tokens.items(.tag);
    var ve, var pdepth: usize = .{ vs, 0 };
    while (ve < end) : (ve += 1) {
        if (tags[ve] == .l_paren) pdepth += 1 else if (tags[ve] == .r_paren and pdepth > 0) pdepth -= 1 else if (pdepth == 0 and (tags[ve] == .comma or tags[ve] == .l_brace or (ve > vs and lexer.hasNewlineBetween(source, tokens, ve - 1, ve)))) break;
    }
    return ve;
}
pub fn findUsesTheme(source: []const u8, tokens: *const TokenList, start: u32, end: u32) ?[]const u8 {
    const tags = tokens.items(.tag);
    for (start..end) |i| if (tags[i] == .kw_uses) {
        const ni = scan.skipComments(tags, i + 1, end);
        if (ni < end and tags[ni] == .ident) return lexer.sliceOf(source, tokens, ni);
    };
    return null;
}
