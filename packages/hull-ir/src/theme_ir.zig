//! Open, dynamic `theme` IR extraction with sRGB -> linear RGBA conversion.
//! Zero hardcoded token whitelists and zero hardcoded default colors.
//! Pure Layer 1 module: imports ONLY `std` and `slab_syntax`.

const std = @import("std");
const syntax = @import("hull_syntax");
const tu = @import("tok_util.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;

pub const Rgba = struct { r: f32 = 0, g: f32 = 0, b: f32 = 0, a: f32 = 0 };
pub const ShadowVal = struct { dx: f32 = 0, dy: f32 = 0, blur: f32 = 0, spread: f32 = 0, rgba: Rgba = .{} };
pub const TokenKind = enum(u8) { color, px, shadow, raw };

pub const ThemeToken = struct {
    name: []const u8,
    is_dark: bool = false,
    kind: TokenKind = .raw,
    raw: []const u8 = "",
    rgba: Rgba = .{},
    px_val: f32 = 0,
    shadow: ShadowVal = .{},
};

pub const ThemeSpec = struct {
    name: []const u8,
    tokens: std.ArrayList(ThemeToken) = .empty,

    pub fn deinit(self: *ThemeSpec, gpa: std.mem.Allocator) void {
        self.tokens.deinit(gpa);
    }

    /// Resolves `token_name` within this theme (dark -> light fallback within same theme).
    pub fn resolveToken(self: *const ThemeSpec, token_name: []const u8, is_dark: bool) ?*const ThemeToken {
        if (is_dark) {
            var i = self.tokens.items.len;
            while (i > 0) {
                i -= 1;
                const tok = &self.tokens.items[i];
                if (tok.is_dark and std.mem.eql(u8, tok.name, token_name)) return tok;
            }
        }
        var i = self.tokens.items.len;
        while (i > 0) {
            i -= 1;
            const tok = &self.tokens.items[i];
            if (!tok.is_dark and std.mem.eql(u8, tok.name, token_name)) return tok;
        }
        return null;
    }
};

pub const ThemeTable = struct {
    themes: std.ArrayList(ThemeSpec) = .empty,

    pub fn deinit(self: *ThemeTable, gpa: std.mem.Allocator) void {
        for (self.themes.items) |*t| t.deinit(gpa);
        self.themes.deinit(gpa);
    }

    pub fn findTheme(self: *const ThemeTable, name: []const u8) ?*const ThemeSpec {
        for (self.themes.items) |*t| if (std.mem.eql(u8, t.name, name)) return t;
        return null;
    }

    pub fn resolveToken(self: *const ThemeTable, theme_name: []const u8, token_name: []const u8, is_dark: bool) ?*const ThemeToken {
        const spec = self.findTheme(theme_name) orelse return null;
        return spec.resolveToken(token_name, is_dark);
    }

    /// Resolves `"Theme.token"` or bare `"token"` (using `default_theme`).
    pub fn resolveRef(self: *const ThemeTable, ref_expr: []const u8, default_theme: []const u8, is_dark: bool) ?*const ThemeToken {
        const trimmed = std.mem.trim(u8, ref_expr, " \t");
        if (trimmed.len == 0) return null;
        if (std.mem.indexOfScalar(u8, trimmed, '.')) |dot| {
            return self.resolveToken(trimmed[0..dot], trimmed[dot + 1 ..], is_dark);
        }
        if (default_theme.len == 0) return null;
        return self.resolveToken(default_theme, trimmed, is_dark);
    }
};

pub fn extract(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, out: *ThemeTable) !void {
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);
    for (kinds, 0..) |k, di| {
        if (k != .theme) continue;
        var spec: ThemeSpec = .{ .name = unit.pool.slice(name_ids[di]) };
        errdefer spec.deinit(gpa);
        try parseThemeRange(gpa, source, &unit.tokens, body_starts[di] + 1, end_toks[di] -| 1, false, &spec.tokens);
        try out.themes.append(gpa, spec);
    }
}

fn parseThemeRange(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, limit: usize, is_dark: bool, out: *std.ArrayList(ThemeToken)) std.mem.Allocator.Error!void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < limit) {
        i = tu.skipComments(tags, i, limit);
        if (i >= limit) break;
        if (!is_dark and tags[i] == .kw_dark) {
            const lb = tu.skipComments(tags, i + 1, limit);
            if (lb < limit and tags[lb] == .l_brace) {
                const rb = tu.findMatchingBrace(tags, lb, limit) orelse limit;
                try parseThemeRange(gpa, source, tokens, lb + 1, rb, true, out);
                i = rb + 1;
                continue;
            }
        }
        if (tu.isWordTag(tags[i])) {
            const col = tu.skipComments(tags, i + 1, limit);
            if (col < limit and tags[col] == .colon) {
                const name = lexer.sliceOf(source, tokens, i);
                const vs = tu.skipComments(tags, col + 1, limit);
                var ve = vs;
                var pdepth: usize = 0;
                while (ve < limit) : (ve += 1) {
                    if (tags[ve] == .l_paren) pdepth += 1 else if (tags[ve] == .r_paren and pdepth > 0) pdepth -= 1 else if (pdepth == 0 and (tags[ve] == .comma or (ve > vs and lexer.hasNewlineBetween(source, tokens, ve - 1, ve)))) break;
                }
                var trim_ve = ve;
                while (trim_ve > vs and tags[trim_ve - 1] == .comment) : (trim_ve -= 1) {}
                if (trim_ve > vs) try out.append(gpa, parseTokenValue(source, tokens, name, vs, trim_ve, is_dark));
                i = if (ve < limit and tags[ve] == .comma) ve + 1 else ve;
                continue;
            }
        }
        i += 1;
    }
}

fn parseTokenValue(source: []const u8, tokens: *const TokenList, name: []const u8, vs: usize, ve: usize, is_dark: bool) ThemeToken {
    const tags = tokens.items(.tag);
    const raw = tu.sliceRange(source, tokens, vs, ve);
    var tok: ThemeToken = .{ .name = name, .is_dark = is_dark, .raw = raw };
    if (tags[vs] == .hex_color) {
        if (hexToLinearRgba(lexer.sliceOf(source, tokens, vs))) |rgba| {
            tok.kind = .color;
            tok.rgba = rgba;
            return tok;
        }
    } else if (tags[vs] == .ident) {
        const w = lexer.sliceOf(source, tokens, vs);
        if (std.mem.eql(u8, w, "shadow")) {
            if (parseShadowCall(source, tokens, vs + 1, ve)) |sv| { tok.kind = .shadow; tok.shadow = sv; return tok; }
        } else if (std.mem.eql(u8, w, "rgba") or std.mem.eql(u8, w, "rgb")) {
            if (parseRgbaCall(source, tokens, vs + 1, ve)) |rgba| { tok.kind = .color; tok.rgba = rgba; return tok; }
        }
    }
    if (parseSignedPx(source, tokens, vs, ve)) |px| { tok.kind = .px; tok.px_val = px; return tok; }
    return tok;
}

/// Converts CSS `#rgb`, `#rrggbb`, or `#rrggbbaa` sRGB hex color to linear RGBA floats.
pub fn hexToLinearRgba(hex: []const u8) ?Rgba {
    if (hex.len < 4 or hex[0] != '#') return null;
    const d = hex[1..];
    var r8: u8 = 0;
    var g8: u8 = 0;
    var b8: u8 = 0;
    var a8: u8 = 255;
    if (d.len == 3) {
        r8 = (hexNibble(d[0]) orelse return null) * 17;
        g8 = (hexNibble(d[1]) orelse return null) * 17;
        b8 = (hexNibble(d[2]) orelse return null) * 17;
    } else if (d.len == 6 or d.len == 8) {
        r8 = hexByte(d[0], d[1]) orelse return null;
        g8 = hexByte(d[2], d[3]) orelse return null;
        b8 = hexByte(d[4], d[5]) orelse return null;
        if (d.len == 8) a8 = hexByte(d[6], d[7]) orelse return null;
    } else return null;
    return .{
        .r = srgbToLinear(@as(f32, @floatFromInt(r8)) / 255.0),
        .g = srgbToLinear(@as(f32, @floatFromInt(g8)) / 255.0),
        .b = srgbToLinear(@as(f32, @floatFromInt(b8)) / 255.0),
        .a = @as(f32, @floatFromInt(a8)) / 255.0,
    };
}

pub fn parsePxFloat(raw: []const u8) ?f32 {
    const trimmed = std.mem.trim(u8, raw, " \t");
    if (trimmed.len == 0) return null;
    const body = if (std.mem.endsWith(u8, trimmed, "px")) trimmed[0 .. trimmed.len - 2] else trimmed;
    return std.fmt.parseFloat(f32, body) catch null;
}

fn parseSignedPx(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) ?f32 {
    const tags = tokens.items(.tag);
    var idx = vs;
    var sign: f32 = 1.0;
    if (idx < ve and tags[idx] == .minus) { sign = -1.0; idx += 1; }
    if (idx != ve - 1 or tags[idx] != .number) return null;
    const s = lexer.sliceOf(source, tokens, idx);
    if (!std.mem.endsWith(u8, s, "px")) return null;
    return sign * (parsePxFloat(s) orelse return null);
}

fn parseShadowCall(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) ?ShadowVal {
    const tags = tokens.items(.tag);
    const lp = tu.skipComments(tags, start, limit);
    if (lp >= limit or tags[lp] != .l_paren) return null;
    const rp = tu.findMatchingParen(tags, lp, limit) orelse return null;
    var sv: ShadowVal = .{};
    var nums: [4]f32 = .{ 0, 0, 0, 0 };
    var ncount: usize = 0;
    var i = lp + 1;
    while (i < rp) {
        if (tags[i] == .comment or tags[i] == .comma) { i += 1; continue; }
        if (tags[i] == .hex_color) {
            if (hexToLinearRgba(lexer.sliceOf(source, tokens, i))) |c| sv.rgba = c;
            i += 1;
            continue;
        }
        if (tags[i] == .ident) {
            const w = lexer.sliceOf(source, tokens, i);
            if (std.mem.eql(u8, w, "rgba") or std.mem.eql(u8, w, "rgb")) {
                if (parseRgbaCall(source, tokens, i + 1, rp)) |c| sv.rgba = c;
                const clp = tu.skipComments(tags, i + 1, rp);
                i = if (clp < rp and tags[clp] == .l_paren) (tu.findMatchingParen(tags, clp, rp) orelse rp) + 1 else i + 1;
                continue;
            }
        }
        var sign: f32 = 1.0;
        if (tags[i] == .minus and i + 1 < rp and tags[i + 1] == .number) { sign = -1.0; i += 1; }
        if (tags[i] == .number and ncount < 4) {
            if (parsePxFloat(lexer.sliceOf(source, tokens, i))) |v| { nums[ncount] = sign * v; ncount += 1; }
        }
        i += 1;
    }
    sv.dx = nums[0]; sv.dy = nums[1]; sv.blur = nums[2]; sv.spread = nums[3];
    return sv;
}

fn parseRgbaCall(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) ?Rgba {
    const tags = tokens.items(.tag);
    const lp = tu.skipComments(tags, start, limit);
    if (lp >= limit or tags[lp] != .l_paren) return null;
    const rp = tu.findMatchingParen(tags, lp, limit) orelse return null;
    var vals: [4]f32 = .{ 0, 0, 0, 1 };
    var count: usize = 0;
    for (lp + 1..rp) |i| {
        if (tags[i] == .number and count < 4) {
            vals[count] = std.fmt.parseFloat(f32, lexer.sliceOf(source, tokens, i)) catch return null;
            count += 1;
        }
    }
    if (count < 3) return null;
    return .{
        .r = srgbToLinear(std.math.clamp(vals[0] / 255.0, 0.0, 1.0)),
        .g = srgbToLinear(std.math.clamp(vals[1] / 255.0, 0.0, 1.0)),
        .b = srgbToLinear(std.math.clamp(vals[2] / 255.0, 0.0, 1.0)),
        .a = std.math.clamp(vals[3], 0.0, 1.0),
    };
}

fn srgbToLinear(c: f32) f32 { const d: f64 = c; return @floatCast(if (d <= 0.04045) d / 12.92 else std.math.pow(f64, (d + 0.055) / 1.055, 2.4)); }
fn hexNibble(c: u8) ?u8 { return if (c >= '0' and c <= '9') c - '0' else if (c >= 'a' and c <= 'f') c - 'a' + 10 else if (c >= 'A' and c <= 'F') c - 'A' + 10 else null; }
fn hexByte(hi: u8, lo: u8) ?u8 { return ((hexNibble(hi) orelse return null) << 4) | (hexNibble(lo) orelse return null); }

test "theme_ir extracts arbitrary custom tokens, shadows, px, and dark->light fallback" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  bull: #16a34a
        \\  bear: #dc262680
        \\  surface: #f4f4f5
        \\  radius_md: 10px
        \\  shadow_sm: shadow(0px, 4px, 12px, -1px, rgba(0, 0, 0, 0.25))
        \\  dark {
        \\    bull: #22c55e
        \\    surface: #141821
        \\  }
        \\}
        \\theme Secondary { ink: #fff }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var table: ThemeTable = .{};
    defer table.deinit(gpa);
    try extract(gpa, src, &unit, &table);

    try std.testing.expectEqual(@as(usize, 2), table.themes.items.len);
    const bull_l = table.resolveToken("Ui", "bull", false).?;
    const bull_d = table.resolveToken("Ui", "bull", true).?;
    try std.testing.expectEqual(TokenKind.color, bull_l.kind);
    try std.testing.expectEqualStrings("#16a34a", bull_l.raw);
    try std.testing.expectEqualStrings("#22c55e", bull_d.raw);
    try std.testing.expect(bull_d.rgba.g > bull_l.rgba.g);

    const bear_d = table.resolveToken("Ui", "bear", true).?;
    try std.testing.expectEqualStrings("#dc262680", bear_d.raw);
    try std.testing.expectApproxEqAbs(@as(f32, 128.0 / 255.0), bear_d.rgba.a, 0.002);

    const rad = table.resolveRef("Ui.radius_md", "", true).?;
    try std.testing.expectEqual(TokenKind.px, rad.kind);
    try std.testing.expectApproxEqAbs(@as(f32, 10.0), rad.px_val, 0.001);

    const sh = table.resolveToken("Ui", "shadow_sm", false).?;
    try std.testing.expectEqual(TokenKind.shadow, sh.kind);
    try std.testing.expectApproxEqAbs(@as(f32, 4.0), sh.shadow.dy, 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 12.0), sh.shadow.blur, 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, -1.0), sh.shadow.spread, 0.001);
    try std.testing.expectApproxEqAbs(@as(f32, 0.25), sh.shadow.rgba.a, 0.001);

    try std.testing.expect(table.resolveToken("Ui", "nonexistent", false) == null);
    try std.testing.expect(table.resolveToken("Ui", "ink", false) == null);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), table.resolveToken("Secondary", "ink", false).?.rgba.r, 0.001);
    try std.testing.expect(hexToLinearRgba("#1234") == null);
}
