//! Style property value types (`CssLen`, `BoxStyle`, `StylePatch`) and key-value
//! property resolution (px/vw/% lengths, inset, overflow, transform, theme tokens)
//! for `style_resolve.zig`.

const std = @import("std");
const ir_mod = @import("hull_ir");

const tu = ir_mod.tok_util;

pub const FlexDir = enum(u8) { col, row };
pub const WhiteSpace = enum(u8) { unset, normal, nowrap, pre, pre_wrap };

pub const CssLen = union(enum) {
    unset,
    auto,
    px: f32,
    vw: f32,
    pct: f32,

    pub fn resolve(self: CssLen, viewport_w: f32) ?f32 {
        return switch (self) {
            .px => |v| v,
            .vw, .pct => |v| viewport_w * (v / 100.0),
            .unset, .auto => null,
        };
    }
};

pub const BoxStyle = struct {
    dir: FlexDir = .col,
    has_dir: bool = false,
    is_grid: bool = false,
    grid_cols: u16 = 0,
    wrap: bool = false,
    gap: f32 = 0,
    pad_x: f32 = 0,
    pad_y: f32 = 0,
    w: ?f32 = null,
    h: ?f32 = null,
    min_w: f32 = 0,
    min_h: f32 = 0,
    max_w: ?f32 = null,
    max_h: ?f32 = null,
    w_len: CssLen = .unset,
    min_w_len: CssLen = .unset,
    max_w_len: CssLen = .unset,
    left: CssLen = .unset,
    right: CssLen = .unset,
    radius: f32 = 0,
    font_size: f32 = 14,
    border_w: f32 = 0,
    white_space: WhiteSpace = .unset,
    bg_hex: []const u8 = "",
    fg_hex: []const u8 = "",
    border_hex: []const u8 = "",
    is_fixed: bool = false,
    margin_zero: bool = false,
    has_translate_x_center: bool = false,
    scrollable: bool = false,
    clips_x: bool = false,
    overflow_hidden_x: bool = false,
    overflow_hidden_y: bool = false,
};

pub const StylePatch = struct {
    dir: ?FlexDir = null,
    is_grid: ?bool = null,
    grid_cols: ?u16 = null,
    wrap: ?bool = null,
    gap: ?f32 = null,
    pad_x: ?f32 = null,
    pad_y: ?f32 = null,
    w: ?f32 = null,
    h: ?f32 = null,
    min_w: ?f32 = null,
    min_h: ?f32 = null,
    max_w: ?f32 = null,
    max_h: ?f32 = null,
    w_len: ?CssLen = null,
    min_w_len: ?CssLen = null,
    max_w_len: ?CssLen = null,
    left: ?CssLen = null,
    right: ?CssLen = null,
    radius: ?f32 = null,
    font_size: ?f32 = null,
    border_w: ?f32 = null,
    white_space: ?WhiteSpace = null,
    bg_hex: ?[]const u8 = null,
    fg_hex: ?[]const u8 = null,
    border_hex: ?[]const u8 = null,
    is_fixed: ?bool = null,
    margin_zero: ?bool = null,
    has_translate_x_center: ?bool = null,
    scrollable: ?bool = null,
    clips_x: ?bool = null,
    overflow_hidden_x: ?bool = null,
    overflow_hidden_y: ?bool = null,

    pub fn applyTo(self: *const StylePatch, dst: *BoxStyle) void {
        if (self.dir) |v| {
            dst.dir = v;
            dst.has_dir = true;
        }
        inline for (.{
            "is_grid", "grid_cols", "wrap", "gap", "pad_x", "pad_y", "w", "h",
            "min_w", "min_h", "max_w", "max_h", "w_len", "min_w_len", "max_w_len",
            "left", "right", "radius", "font_size", "border_w", "white_space",
            "bg_hex", "fg_hex", "border_hex", "is_fixed", "margin_zero",
            "has_translate_x_center", "scrollable", "clips_x",
            "overflow_hidden_x", "overflow_hidden_y",
        }) |field| {
            if (@field(self, field)) |v| @field(dst, field) = v;
        }
    }
};

pub fn applyKeyVal(
    key: []const u8,
    raw_in: []const u8,
    themes: *const ir_mod.theme_ir.ThemeTable,
    default_theme: []const u8,
    is_dark: bool,
    patch: *StylePatch,
) void {
    const raw = std.mem.trim(u8, tu.unquote(raw_in), " \t");
    if (raw.len == 0) return;

    if (std.mem.eql(u8, key, "dir")) {
        if (std.ascii.eqlIgnoreCase(raw, "Row")) patch.dir = .row else if (std.ascii.eqlIgnoreCase(raw, "Col")) patch.dir = .col;
    } else if (std.mem.eql(u8, key, "display")) {
        if (std.ascii.eqlIgnoreCase(raw, "Grid")) patch.is_grid = true;
    } else if (std.mem.eql(u8, key, "cols") or std.mem.eql(u8, key, "grid_cols")) {
        if (std.fmt.parseInt(u16, raw, 10) catch null) |c| {
            patch.is_grid = true;
            patch.grid_cols = c;
        }
    } else if (std.mem.eql(u8, key, "wrap")) {
        patch.wrap = std.ascii.eqlIgnoreCase(raw, "Wrap") or std.ascii.eqlIgnoreCase(raw, "true");
    } else if (std.mem.eql(u8, key, "gap")) {
        if (resolvePx(raw, themes, default_theme, is_dark)) |v| patch.gap = v;
    } else if (std.mem.eql(u8, key, "pad")) {
        if (resolvePx(raw, themes, default_theme, is_dark)) |v| {
            patch.pad_x = v;
            patch.pad_y = v;
        }
    } else if (std.mem.eql(u8, key, "pad_x")) {
        if (resolvePx(raw, themes, default_theme, is_dark)) |v| patch.pad_x = v;
    } else if (std.mem.eql(u8, key, "pad_y")) {
        if (resolvePx(raw, themes, default_theme, is_dark)) |v| patch.pad_y = v;
    } else if (std.mem.eql(u8, key, "w")) {
        if (resolvePx(raw, themes, default_theme, is_dark)) |v| patch.w = v;
        if (parseCssLen(raw, themes, default_theme, is_dark)) |l| patch.w_len = l;
    } else if (std.mem.eql(u8, key, "h")) {
        if (resolvePx(raw, themes, default_theme, is_dark)) |v| patch.h = v;
    } else if (std.mem.eql(u8, key, "min_w")) {
        if (resolvePx(raw, themes, default_theme, is_dark)) |v| patch.min_w = v;
        if (parseCssLen(raw, themes, default_theme, is_dark)) |l| patch.min_w_len = l;
    } else if (std.mem.eql(u8, key, "min_h")) {
        if (resolvePx(raw, themes, default_theme, is_dark)) |v| patch.min_h = v;
    } else if (std.mem.eql(u8, key, "max_w")) {
        if (resolvePx(raw, themes, default_theme, is_dark)) |v| patch.max_w = v;
        if (parseCssLen(raw, themes, default_theme, is_dark)) |l| patch.max_w_len = l;
    } else if (std.mem.eql(u8, key, "max_h")) {
        if (resolvePx(raw, themes, default_theme, is_dark)) |v| patch.max_h = v;
    } else if (std.mem.eql(u8, key, "left")) {
        if (parseCssLen(raw, themes, default_theme, is_dark)) |l| patch.left = l;
    } else if (std.mem.eql(u8, key, "right")) {
        if (parseCssLen(raw, themes, default_theme, is_dark)) |l| patch.right = l;
    } else if (std.mem.eql(u8, key, "inset")) {
        applyInset(raw, themes, default_theme, is_dark, patch);
    } else if (std.mem.eql(u8, key, "margin") or std.mem.eql(u8, key, "margin_x")) {
        patch.margin_zero = isZeroLengthList(raw);
    } else if (std.mem.eql(u8, key, "transform")) {
        patch.has_translate_x_center = hasTranslateXNeg50(raw);
    } else if (std.mem.eql(u8, key, "radius")) {
        if (resolvePx(raw, themes, default_theme, is_dark)) |v| patch.radius = v;
    } else if (std.mem.eql(u8, key, "text_size")) {
        if (resolvePx(raw, themes, default_theme, is_dark)) |v| patch.font_size = v;
    } else if (std.mem.eql(u8, key, "bg")) {
        if (resolveColorHex(raw, themes, default_theme, is_dark)) |hex| patch.bg_hex = hex;
    } else if (std.mem.eql(u8, key, "fg")) {
        if (resolveColorHex(raw, themes, default_theme, is_dark)) |hex| patch.fg_hex = hex;
    } else if (std.mem.eql(u8, key, "border")) {
        var it = std.mem.tokenizeAny(u8, raw, " \t");
        while (it.next()) |tok| {
            if (resolvePx(tok, themes, default_theme, is_dark)) |v| patch.border_w = v;
            if (resolveColorHex(tok, themes, default_theme, is_dark)) |hex| patch.border_hex = hex;
        }
    } else if (std.mem.eql(u8, key, "white_space")) {
        if (std.ascii.eqlIgnoreCase(raw, "NoWrap") or std.ascii.eqlIgnoreCase(raw, "no_wrap")) {
            patch.white_space = .nowrap;
        } else if (std.ascii.eqlIgnoreCase(raw, "Pre")) {
            patch.white_space = .pre;
        } else if (std.ascii.eqlIgnoreCase(raw, "PreWrap") or std.ascii.eqlIgnoreCase(raw, "pre-wrap") or std.ascii.eqlIgnoreCase(raw, "pre_wrap")) {
            patch.white_space = .pre_wrap;
        } else if (std.ascii.eqlIgnoreCase(raw, "Normal")) {
            patch.white_space = .normal;
        }
    } else if (std.mem.eql(u8, key, "pos")) {
        patch.is_fixed = std.ascii.eqlIgnoreCase(raw, "Fixed");
    } else if (std.mem.eql(u8, key, "overflow")) {
        applyOverflow(raw, true, true, patch);
    } else if (std.mem.eql(u8, key, "overflow_x")) {
        applyOverflow(raw, true, false, patch);
    } else if (std.mem.eql(u8, key, "overflow_y")) {
        applyOverflow(raw, false, true, patch);
    }
}

fn applyOverflow(raw: []const u8, set_x: bool, set_y: bool, patch: *StylePatch) void {
    if (std.ascii.eqlIgnoreCase(raw, "Auto") or std.ascii.eqlIgnoreCase(raw, "Scroll")) {
        if (set_x) {
            patch.scrollable = true;
            patch.clips_x = true;
            patch.overflow_hidden_x = false;
        }
        if (set_y) patch.overflow_hidden_y = false;
    } else if (std.ascii.eqlIgnoreCase(raw, "Hidden") or std.ascii.eqlIgnoreCase(raw, "Clip")) {
        if (set_x) {
            patch.clips_x = true;
            patch.overflow_hidden_x = true;
        }
        if (set_y) patch.overflow_hidden_y = true;
    } else if (std.ascii.eqlIgnoreCase(raw, "Visible")) {
        if (set_x) {
            patch.scrollable = false;
            patch.clips_x = false;
            patch.overflow_hidden_x = false;
        }
        if (set_y) patch.overflow_hidden_y = false;
    }
}

fn applyInset(raw: []const u8, themes: *const ir_mod.theme_ir.ThemeTable, default_theme: []const u8, is_dark: bool, patch: *StylePatch) void {
    var toks: [4][]const u8 = undefined;
    var n: usize = 0;
    var it = std.mem.tokenizeAny(u8, raw, " \t");
    while (it.next()) |t| : (n += 1) {
        if (n < 4) toks[n] = t;
    }
    if (n == 1) {
        if (parseCssLen(toks[0], themes, default_theme, is_dark)) |l| {
            patch.left = l;
            patch.right = l;
        }
    } else if (n == 2 or n == 3) {
        if (parseCssLen(toks[1], themes, default_theme, is_dark)) |l| {
            patch.left = l;
            patch.right = l;
        }
    } else if (n >= 4) {
        if (parseCssLen(toks[1], themes, default_theme, is_dark)) |r| patch.right = r;
        if (parseCssLen(toks[3], themes, default_theme, is_dark)) |l| patch.left = l;
    }
}

pub fn parseCssLen(raw: []const u8, themes: *const ir_mod.theme_ir.ThemeTable, default_theme: []const u8, is_dark: bool) ?CssLen {
    const t = std.mem.trim(u8, raw, " \t");
    if (t.len == 0) return null;
    if (std.ascii.eqlIgnoreCase(t, "Auto")) return .auto;
    if (std.mem.endsWith(u8, t, "vw")) {
        if (std.fmt.parseFloat(f32, t[0 .. t.len - 2]) catch null) |v| if (std.math.isFinite(v)) return .{ .vw = v };
    }
    if (std.mem.endsWith(u8, t, "%")) {
        if (std.fmt.parseFloat(f32, t[0 .. t.len - 1]) catch null) |v| if (std.math.isFinite(v)) return .{ .pct = v };
    }
    if (resolvePx(t, themes, default_theme, is_dark)) |v| if (std.math.isFinite(v)) return .{ .px = v };
    return null;
}

fn isZeroLengthList(raw: []const u8) bool {
    var it = std.mem.tokenizeAny(u8, raw, " \t");
    var any = false;
    while (it.next()) |t| {
        any = true;
        const v = ir_mod.theme_ir.parsePxFloat(t) orelse return false;
        if (@abs(v) > 0.001) return false;
    }
    return any;
}

fn hasTranslateXNeg50(raw: []const u8) bool {
    const prefixes = [_][]const u8{ "translate3d(", "translateX(", "translatex(", "translate(" };
    for (prefixes) |p| {
        if (std.mem.indexOf(u8, raw, p)) |idx| {
            const rest = raw[idx + p.len ..];
            const end = std.mem.indexOfAny(u8, rest, ",)") orelse rest.len;
            if (std.mem.eql(u8, std.mem.trim(u8, rest[0..end], " \t"), "-50%")) return true;
        }
    }
    return false;
}

pub fn resolvePx(
    raw: []const u8,
    themes: *const ir_mod.theme_ir.ThemeTable,
    default_theme: []const u8,
    is_dark: bool,
) ?f32 {
    if (themes.resolveRef(raw, default_theme, is_dark)) |tok| {
        if (tok.kind == .px) return tok.px_val;
        if (ir_mod.theme_ir.parsePxFloat(tok.raw)) |v| return v;
    }
    return ir_mod.theme_ir.parsePxFloat(raw);
}

pub fn resolveColorHex(
    raw: []const u8,
    themes: *const ir_mod.theme_ir.ThemeTable,
    default_theme: []const u8,
    is_dark: bool,
) ?[]const u8 {
    if (std.ascii.eqlIgnoreCase(raw, "Transparent")) return "none";
    if (raw.len >= 4 and raw[0] == '#') return raw;
    if (themes.resolveRef(raw, default_theme, is_dark)) |tok| {
        if (tok.kind == .color and tok.raw.len > 0) return tok.raw;
    }
    return null;
}
