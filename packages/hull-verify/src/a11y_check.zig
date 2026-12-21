//! Default-ON WCAG 2.1 AA/AAA Accessibility Verifier (`a11y_check`):
//! - `E_A11Y_CONTRAST`: exact WCAG 2.1 relative-luminance contrast across semantic
//!   theme fg/bg pairs (light + dark), with deterministic `--fix` hex patches
//! - `E_A11Y_FONT_SIZE`: rejects `text_size: Npx` and `theme` `text_*` tokens `< min_font_px`
//! - `E_A11Y_TAP_TARGET`: rejects interactive styles with `h: Npx` where `0 < N < min_tap_px`
//! - `E_A11Y_FOCUS_RING`: flags `cursor: Pointer` + `outline: None` without `focus_visible` ring/border,
//!   or `cursor: Pointer` + `hover { ... }` without a non-empty `focus_visible { ... }` block
//! - `E_A11Y_HEADING_ORDER`: rejects `Heading(level: N)` jumps > 1 level down
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, and `slab_ir`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const layout = @import("layout.zig");
const scan = @import("scan.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;
const Rgba = ir_mod.theme_ir.Rgba;

pub const ContrastLevel = enum { off, warn, aa, aaa };
pub const RuleMode = enum { off, warn, error_level };

pub const A11yConfig = struct {
    contrast: ContrastLevel = .aa,
    min_font_px: f32 = 12.0,
    min_tap_px: f32 = 24.0,
    focus_ring: RuleMode = .error_level,
    heading_order: bool = true,
};

const CONTRAST_PAIRS = [_][2][]const u8{
    .{ "fg", "bg" },            .{ "fg", "surface" },           .{ "fg_muted", "surface" },
    .{ "primary_fg", "primary" }, .{ "secondary_fg", "secondary" }, .{ "accent_fg", "accent" },
    .{ "destructive_fg", "destructive" }, .{ "success_fg", "success" }, .{ "warning_fg", "warning" },
};

const ThemeEntry = struct {
    name: []const u8,
    is_dark: bool,
    hex_raw: []const u8 = "",
    rgba: ?Rgba = null,
    px_val: ?f32 = null,
    byte_start: u32 = 0,
    byte_end: u32 = 0,
};
const ContrastFail = struct {
    fg_name: []const u8, bg_name: []const u8, fg_hex: []const u8, bg_hex: []const u8,
    is_dark: bool, ratio: f32, byte_start: u32, byte_end: u32, repl: []const u8, can_fix: bool,
};

pub fn relativeLuminance(c: Rgba) f32 {
    return 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
}

pub fn linearToSrgb(c: f32) f32 {
    const v: f64 = std.math.clamp(c, 0.0, 1.0);
    return @floatCast(if (v <= 0.0031308) 12.92 * v else 1.055 * std.math.pow(f64, v, 1.0 / 2.4) - 0.055);
}

pub fn srgbToLinear(c: f32) f32 {
    const v: f64 = std.math.clamp(c, 0.0, 1.0);
    return @floatCast(if (v <= 0.04045) v / 12.92 else std.math.pow(f64, (v + 0.055) / 1.055, 2.4));
}

/// Composites translucent linear RGBA `fg` over opaque/resolved linear RGBA `bg` in sRGB space
/// (matching browser/CSS Porter-Duff source-over compositing), returning linear RGBA (`a = 1.0`).
pub fn compositeOverSrgb(fg: Rgba, bg: Rgba) Rgba {
    const a: f32 = std.math.clamp(fg.a, 0.0, 1.0);
    if (a >= 0.999) return .{ .r = fg.r, .g = fg.g, .b = fg.b, .a = 1.0 };
    if (a <= 0.001) return .{ .r = bg.r, .g = bg.g, .b = bg.b, .a = 1.0 };
    const inv_a = 1.0 - a;
    const sr = linearToSrgb(fg.r) * a + linearToSrgb(bg.r) * inv_a;
    const sg = linearToSrgb(fg.g) * a + linearToSrgb(bg.g) * inv_a;
    const sb = linearToSrgb(fg.b) * a + linearToSrgb(bg.b) * inv_a;
    return .{ .r = srgbToLinear(sr), .g = srgbToLinear(sg), .b = srgbToLinear(sb), .a = 1.0 };
}

/// Exact WCAG 2.1 relative-luminance contrast ratio for linear RGBA colors (with sRGB alpha compositing).
pub fn contrastRatio(fg: Rgba, bg: Rgba) f32 {
    const eff = compositeOverSrgb(fg, bg);
    const l1, const l2 = .{ relativeLuminance(eff), relativeLuminance(bg) };
    return (@max(l1, l2) + 0.05) / (@min(l1, l2) + 0.05);
}

pub fn contrastRatioHex(fg_hex: []const u8, bg_hex: []const u8) ?f32 {
    return contrastRatio(ir_mod.theme_ir.hexToLinearRgba(fg_hex) orelse return null, ir_mod.theme_ir.hexToLinearRgba(bg_hex) orelse return null);
}

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, cfg: A11yConfig, sink: DiagSink) !void {
    const tokens = &unit.tokens;
    const d = &unit.parse.decls;
    const kinds, const name_ids = .{ d.items(.kind), d.items(.name_id) };
    const body_starts, const end_toks = .{ d.items(.body_start_tok), d.items(.end_tok) };
    for (kinds, 0..) |k, di| {
        const bs: usize = body_starts[di] + 1;
        const be: usize = end_toks[di] -| 1;
        if (bs >= be or be > tokens.len) continue;
        switch (k) {
            .theme => try checkTheme(gpa, source, tokens, unit.pool.slice(name_ids[di]), bs, be, cfg, sink),
            .style => try checkStyle(gpa, source, tokens, bs, be, cfg, sink),
            .view => if (cfg.heading_order) try checkViewHeadings(gpa, source, tokens, bs, be, sink),
            else => {},
        }
    }
}

fn checkTheme(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, theme_name: []const u8, start: usize, limit: usize, cfg: A11yConfig, sink: DiagSink) !void {
    var entries: std.ArrayList(ThemeEntry) = .empty;
    defer entries.deinit(gpa);
    try collectThemeEntries(gpa, source, tokens, start, limit, false, &entries);

    if (cfg.min_font_px > 0) for (entries.items) |e| {
        if (!std.mem.startsWith(u8, e.name, "text_")) continue;
        const px = e.px_val orelse continue;
        if (px < cfg.min_font_px) {
            const msg = try sink.allocPrint(gpa, "theme font token `{s}.{s}` ({d:.0}px) is below minimum {d:.0}px", .{ theme_name, e.name, px, cfg.min_font_px });
            const ce = try sink.allocPrint(gpa, "{s}: {d:.0}px < {d:.0}px", .{ e.name, px, cfg.min_font_px });
            const tip = try sink.allocPrint(gpa, "Raise `{s}` to at least {d:.0}px for WCAG readability.", .{ e.name, cfg.min_font_px });
            const repl = try sink.allocPrint(gpa, "{d:.0}px", .{cfg.min_font_px});
            try sink.emit(gpa, source, e.byte_start, e.byte_end, "E_A11Y_FONT_SIZE", msg, ce, tip, .{ .start_byte = e.byte_start, .end_byte = e.byte_end, .replacement = repl });
        }
    };

    if (cfg.contrast == .off) return;
    const min_ratio: f32 = if (cfg.contrast == .aaa) 7.0 else 4.5;
    const lvl: []const u8 = if (cfg.contrast == .aaa) "AAA" else "AA";
    const white = ir_mod.theme_ir.hexToLinearRgba("#ffffff").?;
    const black = ir_mod.theme_ir.hexToLinearRgba("#000000").?;

    var fails: std.ArrayList(ContrastFail) = .empty;
    defer fails.deinit(gpa);
    for ([_]bool{ false, true }) |is_dark| {
        for (CONTRAST_PAIRS) |pair| {
            if (is_dark and !hasDarkEntry(entries.items, pair[0]) and !hasDarkEntry(entries.items, pair[1])) continue;
            const fg = resolveEntry(entries.items, pair[0], is_dark) orelse continue;
            const bg = resolveEntry(entries.items, pair[1], is_dark) orelse continue;
            const fg_c = fg.rgba orelse continue;
            const bg_c = bg.rgba orelse continue;
            const ratio = contrastRatio(fg_c, bg_c);
            if (ratio + 1e-4 < min_ratio) {
                const r_white = contrastRatio(white, bg_c);
                const r_black = contrastRatio(black, bg_c);
                const repl: []const u8 = if (r_white >= r_black) "#ffffff" else "#000000";
                const meets_target = @max(r_white, r_black) + 1e-4 >= min_ratio;
                try fails.append(gpa, .{
                    .fg_name = pair[0], .bg_name = pair[1], .fg_hex = fg.hex_raw, .bg_hex = bg.hex_raw,
                    .is_dark = is_dark, .ratio = ratio, .byte_start = fg.byte_start, .byte_end = fg.byte_end,
                    .repl = repl,
                    .can_fix = meets_target and fg.hex_raw.len > 0 and fg.is_dark == is_dark and !std.mem.eql(u8, fg.hex_raw, repl),
                });
            }
        }
    }

    std.mem.sort(ContrastFail, fails.items, {}, struct {
        fn lt(_: void, a: ContrastFail, b: ContrastFail) bool { return a.byte_start < b.byte_start; }
    }.lt);

    var last_fix_start: ?u32 = null;
    for (fails.items) |f| {
        const mode: []const u8 = if (f.is_dark) "dark" else "light";
        const msg = try sink.allocPrint(gpa, "WCAG {s} contrast {d:.2}:1 < {d:.2}:1 for {s}.{s} on {s}.{s} ({s})", .{ lvl, f.ratio, min_ratio, theme_name, f.fg_name, theme_name, f.bg_name, mode });
        const ce = try sink.allocPrint(gpa, "{s} ({s}) on {s} ({s}) = {d:.2}:1 < {d:.2}:1", .{ f.fg_name, f.fg_hex, f.bg_name, f.bg_hex, f.ratio, min_ratio });
        const tip = try sink.allocPrint(gpa, "Change `{s}` to `{s}` (or adjust `{s}`) to meet WCAG {s} ({d:.1}:1).", .{ f.fg_name, f.repl, f.bg_name, lvl, min_ratio });
        const fix: ?syntax.ast.Fix = if (f.can_fix and (last_fix_start == null or last_fix_start.? != f.byte_start)) blk: {
            last_fix_start = f.byte_start;
            break :blk .{ .start_byte = f.byte_start, .end_byte = f.byte_end, .replacement = f.repl };
        } else null;
        try sink.emit(gpa, source, f.byte_start, f.byte_end, "E_A11Y_CONTRAST", msg, ce, tip, fix);
    }
}

fn collectThemeEntries(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, limit: usize, is_dark: bool, out: *std.ArrayList(ThemeEntry)) std.mem.Allocator.Error!void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var i = start;
    while (i < limit) {
        i = scan.skipComments(tags, i, limit);
        if (i >= limit) break;
        if (!is_dark and tags[i] == .kw_dark) {
            const lb = scan.skipComments(tags, i + 1, limit);
            if (lb < limit and tags[lb] == .l_brace) {
                const rb = scan.findMatchingBrace(tags, lb, limit) orelse limit;
                try collectThemeEntries(gpa, source, tokens, lb + 1, rb, true, out);
                i = @min(rb + 1, limit);
                continue;
            }
        }
        if (scan.isWordTag(tags[i])) {
            const col = scan.skipComments(tags, i + 1, limit);
            if (col < limit and tags[col] == .colon) {
                const name = lexer.sliceOf(source, tokens, i);
                const vs = scan.skipComments(tags, col + 1, limit);
                var ve = vs;
                var pdepth: usize = 0;
                while (ve < limit) : (ve += 1) {
                    if (tags[ve] == .l_paren) pdepth += 1
                    else if (tags[ve] == .r_paren and pdepth > 0) pdepth -= 1
                    else if (pdepth == 0 and (tags[ve] == .comma or (ve > vs and lexer.hasNewlineBetween(source, tokens, ve - 1, ve)))) break;
                }
                if (vs < ve and tags[vs] == .hex_color) {
                    const hex = lexer.sliceOf(source, tokens, vs);
                    const bs = starts[vs];
                    try out.append(gpa, .{ .name = name, .is_dark = is_dark, .hex_raw = hex, .rgba = ir_mod.theme_ir.hexToLinearRgba(hex), .byte_start = bs, .byte_end = @intCast(lexer.tokenEnd(source, .hex_color, bs)) });
                } else if (vs < ve and tags[vs] == .number) {
                    const raw = lexer.sliceOf(source, tokens, vs);
                    if (std.mem.endsWith(u8, raw, "px")) {
                        const bs = starts[vs];
                        try out.append(gpa, .{ .name = name, .is_dark = is_dark, .px_val = ir_mod.theme_ir.parsePxFloat(raw), .byte_start = bs, .byte_end = @intCast(lexer.tokenEnd(source, .number, bs)) });
                    }
                }
                i = if (ve < limit and tags[ve] == .comma) ve + 1 else ve;
                continue;
            }
        }
        i += 1;
    }
}

fn hasDarkEntry(entries: []const ThemeEntry, name: []const u8) bool {
    for (entries) |e| if (e.is_dark and std.mem.eql(u8, e.name, name)) return true;
    return false;
}

fn resolveEntry(entries: []const ThemeEntry, name: []const u8, is_dark: bool) ?ThemeEntry {
    if (is_dark) {
        var i = entries.len;
        while (i > 0) : (i -= 1) if (entries[i - 1].is_dark and std.mem.eql(u8, entries[i - 1].name, name)) return entries[i - 1];
    }
    var i = entries.len;
    while (i > 0) : (i -= 1) if (!entries[i - 1].is_dark and std.mem.eql(u8, entries[i - 1].name, name)) return entries[i - 1];
    return null;
}

fn checkStyle(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, cfg: A11yConfig, sink: DiagSink) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var has_cursor_pointer, var has_hover, var has_focus_visible, var has_nonempty_focus_visible, var has_focus_ring, var has_outline_none = .{ false, false, false, false, false, false };
    var outline_bs: u32, var outline_be: u32 = .{ 0, 0 };
    var hover_bs: u32, var hover_be: u32 = .{ 0, 0 };
    var fv_bs: u32, var fv_be: u32 = .{ 0, 0 };

    for (start..end) |i| {
        if (tags[i] == .kw_hover) {
            const lb = scan.skipComments(tags, i + 1, end);
            if (lb < end and tags[lb] == .l_brace and !has_hover) {
                has_hover = true;
                hover_bs = starts[i];
                hover_be = @intCast(lexer.tokenEnd(source, tags[i], starts[i]));
            }
            continue;
        }
        if (tags[i] == .kw_focus_visible) {
            const lb = scan.skipComments(tags, i + 1, end);
            if (lb < end and tags[lb] == .l_brace) {
                if (!has_focus_visible) {
                    fv_bs = starts[i];
                    fv_be = @intCast(lexer.tokenEnd(source, tags[i], starts[i]));
                }
                has_focus_visible = true;
                const rb = scan.findMatchingBrace(tags, lb, end) orelse end;
                for (lb + 1..rb) |j| {
                    if (!scan.isWordTag(tags[j])) continue;
                    const c = scan.skipComments(tags, j + 1, rb);
                    if (c >= rb or tags[c] != .colon) continue;
                    has_nonempty_focus_visible = true;
                    const p = lexer.sliceOf(source, tokens, j);
                    if (std.mem.eql(u8, p, "ring") or std.mem.eql(u8, p, "border")) has_focus_ring = true;
                }
            }
            continue;
        }
        if (!scan.isWordTag(tags[i])) continue;
        const c = scan.skipComments(tags, i + 1, end);
        if (c >= end or tags[c] != .colon) continue;
        const prop = lexer.sliceOf(source, tokens, i);
        const v = scan.skipComments(tags, c + 1, end);
        if (v >= end) continue;

        if (std.mem.eql(u8, prop, "cursor") and scan.isWordTag(tags[v]) and std.ascii.eqlIgnoreCase(lexer.sliceOf(source, tokens, v), "pointer")) {
            has_cursor_pointer = true;
        } else if (std.mem.eql(u8, prop, "outline") and scan.isWordTag(tags[v]) and std.ascii.eqlIgnoreCase(lexer.sliceOf(source, tokens, v), "none")) {
            if (!has_outline_none) {
                has_outline_none = true;
                outline_bs = starts[i];
                outline_be = @intCast(lexer.tokenEnd(source, tags[v], starts[v]));
            }
        } else if (cfg.min_font_px > 0 and std.mem.eql(u8, prop, "text_size") and tags[v] == .number) {
            const raw = lexer.sliceOf(source, tokens, v);
            if (std.mem.endsWith(u8, raw, "px")) if (ir_mod.theme_ir.parsePxFloat(raw)) |px| if (px < cfg.min_font_px) {
                const bs = starts[v];
                const be: u32 = @intCast(lexer.tokenEnd(source, .number, bs));
                const msg = try sink.allocPrint(gpa, "`text_size: {s}` is smaller than minimum {d:.0}px", .{ raw, cfg.min_font_px });
                const ce = try sink.allocPrint(gpa, "text_size: {s} < {d:.0}px", .{ raw, cfg.min_font_px });
                const tip = try sink.allocPrint(gpa, "Use at least {d:.0}px (or a theme `text_*` token >= {d:.0}px).", .{ cfg.min_font_px, cfg.min_font_px });
                const repl = try sink.allocPrint(gpa, "{d:.0}px", .{cfg.min_font_px});
                try sink.emit(gpa, source, bs, be, "E_A11Y_FONT_SIZE", msg, ce, tip, .{ .start_byte = bs, .end_byte = be, .replacement = repl });
            };
        }
    }

    if (cfg.focus_ring != .off and has_cursor_pointer) {
        if (has_outline_none and !has_focus_ring) {
            try sink.emit(gpa, source, outline_bs, outline_be, "E_A11Y_FOCUS_RING", "interactive style removes focus outline without a visible focus ring", "cursor: Pointer with outline: None and no focus_visible ring/border", "Add `focus_visible { outline: None, ring: 2px Theme.ring }` or `border:`.", null);
        } else if (has_hover and !has_nonempty_focus_visible) {
            const bs = if (has_focus_visible) fv_bs else hover_bs;
            const be = if (has_focus_visible) fv_be else hover_be;
            try sink.emit(gpa, source, bs, be, "E_A11Y_FOCUS_RING", "interactive style with hover lacks a non-empty focus_visible indicator", "cursor: Pointer with hover { ... } and missing/empty focus_visible", "Add `focus_visible { outline: None, ring: 2px Theme.ring }`.", null);
        }
    }

    if (cfg.min_tap_px > 0 and (has_cursor_pointer or has_focus_visible)) for (start..end) |k| {
        if (!scan.isWordTag(tags[k]) or !std.mem.eql(u8, lexer.sliceOf(source, tokens, k), "h")) continue;
        const c = scan.skipComments(tags, k + 1, end);
        if (c >= end or tags[c] != .colon) continue;
        const v = scan.skipComments(tags, c + 1, end);
        if (v >= end or tags[v] != .number) continue;
        const raw = lexer.sliceOf(source, tokens, v);
        if (!std.mem.endsWith(u8, raw, "px")) continue;
        const px = ir_mod.theme_ir.parsePxFloat(raw) orelse continue;
        if (px > 0 and px < cfg.min_tap_px) {
            const bs = starts[v];
            const be: u32 = @intCast(lexer.tokenEnd(source, .number, bs));
            const msg = try sink.allocPrint(gpa, "interactive tap target height `{s}` is below WCAG minimum {d:.0}px", .{ raw, cfg.min_tap_px });
            const ce = try sink.allocPrint(gpa, "h: {s} < {d:.0}px", .{ raw, cfg.min_tap_px });
            const tip = try sink.allocPrint(gpa, "Raise interactive element height to at least {d:.0}px (WCAG 2.5.8 target size).", .{cfg.min_tap_px});
            const repl = try sink.allocPrint(gpa, "{d:.0}px", .{cfg.min_tap_px});
            try sink.emit(gpa, source, bs, be, "E_A11Y_TAP_TARGET", msg, ce, tip, .{ .start_byte = bs, .end_byte = be, .replacement = repl });
        }
    };
}

fn checkViewHeadings(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, sink: DiagSink) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var last_level: ?u32 = null;
    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] != .ident or !std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "Heading")) continue;
        const lp = scan.skipComments(tags, i + 1, end);
        if (lp >= end or tags[lp] != .l_paren) continue;
        const rp = scan.findMatchingParen(tags, lp, end) orelse continue;
        var depth: usize = 0;
        for (lp + 1..rp) |j| {
            if (tags[j] == .l_paren or tags[j] == .l_brace or tags[j] == .l_bracket) { depth += 1; continue; }
            if (tags[j] == .r_paren or tags[j] == .r_brace or tags[j] == .r_bracket) { if (depth > 0) depth -= 1; continue; }
            if (depth != 0 or !scan.isWordTag(tags[j]) or !std.mem.eql(u8, lexer.sliceOf(source, tokens, j), "level")) continue;
            const c = scan.skipComments(tags, j + 1, rp);
            if (c >= rp or tags[c] != .colon) continue;
            const v = scan.skipComments(tags, c + 1, rp);
            if (v >= rp or tags[v] != .number) continue;
            const lvl = std.fmt.parseInt(u32, lexer.sliceOf(source, tokens, v), 10) catch continue;
            if (last_level) |prev| if (lvl > prev + 1) {
                const msg = try sink.allocPrint(gpa, "heading level skips from h{d} to h{d}", .{ prev, lvl });
                const ce = try sink.allocPrint(gpa, "Heading(level: {d}) follows Heading(level: {d})", .{ lvl, prev });
                const tip = try sink.allocPrint(gpa, "Use `Heading(level: {d})` before level {d} to keep heading hierarchy sequential.", .{ prev + 1, lvl });
                try sink.emit(gpa, source, starts[i], @intCast(lexer.tokenEnd(source, .number, starts[v])), "E_A11Y_HEADING_ORDER", msg, ce, tip, null);
            };
            last_level = lvl;
            break;
        }
        i = rp;
    }
}

test "a11y_check: WCAG 2.1 contrast math, auto-fix, font size, tap target, focus ring, heading order" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");
    try std.testing.expectApproxEqAbs(@as(f32, 21.0), contrastRatioHex("#ffffff", "#000000").?, 0.01);
    try std.testing.expect(contrastRatioHex("#fafafa", "#ef4444").? < 4.5);
    try std.testing.expect(contrastRatioHex("#09090b", "#ef4444").? >= 4.5);

    const bad_contrast = "theme T {\n  bg: #ffffff\n  fg: #a1a1aa\n  dark {\n    destructive: #ef4444\n    destructive_fg: #fafafa\n  }\n}\n";
    var unit1 = try syntax.parseUnit(gpa, bad_contrast); defer unit1.deinit(gpa);
    var r1 = try root.verify(gpa, bad_contrast, &unit1); defer r1.deinit(gpa);
    try std.testing.expect(r1.hasCode("E_A11Y_CONTRAST") and r1.diagnostics.items.len == 2);
    const fixed = try syntax.applyFixes(gpa, bad_contrast, r1.diagnostics.items); defer gpa.free(fixed);
    var unit2 = try syntax.parseUnit(gpa, fixed); defer unit2.deinit(gpa);
    var r2 = try root.verify(gpa, fixed, &unit2); defer r2.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r2.diagnostics.items.len);

    var r_off = try root.verifyWithOptions(gpa, bad_contrast, &unit1, .{ .a11y = .{ .contrast = .off } }); defer r_off.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r_off.diagnostics.items.len);
    var r_aaa = try root.verifyWithOptions(gpa, fixed, &unit2, .{ .a11y = .{ .contrast = .aaa } }); defer r_aaa.deinit(gpa);
    try std.testing.expect(r_aaa.hasCode("E_A11Y_CONTRAST"));

    const bad_ui =
        \\theme Sm { text_xs: 10px }
        \\style TinyBtn { cursor: Pointer, h: 18px, outline: None, text_size: 10px }
        \\hull S { x: u8 }
        \\view V(s: S) { @dom Stack(label: "M", role: Main) { Heading(level: 1, label: "A") Heading(level: 3, label: "B") } }
    ;
    var unit3 = try syntax.parseUnit(gpa, bad_ui); defer unit3.deinit(gpa);
    var r3 = try root.verify(gpa, bad_ui, &unit3); defer r3.deinit(gpa);
    try std.testing.expect(r3.hasCode("E_A11Y_FONT_SIZE") and r3.hasCode("E_A11Y_TAP_TARGET") and r3.hasCode("E_A11Y_FOCUS_RING") and r3.hasCode("E_A11Y_HEADING_ORDER"));

    const ok_ui =
        \\style GoodBtn { cursor: Pointer, h: 28px, text_size: 14px, focus_visible { outline: None, ring: 2px #18181b } }
        \\style Divider { h: 2px }
        \\hull S { x: u8 }
        \\view V(s: S) { @dom Stack(label: "M", role: Main) { Heading(level: 1, label: "A") Heading(level: 2, label: "B") Heading(level: 3, label: "C") Heading(level: 2, label: "D") } }
    ;
    var unit4 = try syntax.parseUnit(gpa, ok_ui); defer unit4.deinit(gpa);
    var r4 = try root.verify(gpa, ok_ui, &unit4); defer r4.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r4.diagnostics.items.len);

    // Tighter focus_visible check: cursor: Pointer + hover { ... } requires non-empty focus_visible { ... }
    const hover_no_fv = "theme T { surface: #f4f4f5, ring: #18181b }\nstyle HoverOnly { cursor: Pointer, h: 32px, hover { bg: T.surface } }\n";
    var unit5 = try syntax.parseUnit(gpa, hover_no_fv); defer unit5.deinit(gpa);
    var r5 = try root.verify(gpa, hover_no_fv, &unit5); defer r5.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), r5.diagnostics.items.len);
    try std.testing.expect(r5.hasCode("E_A11Y_FOCUS_RING"));
    try std.testing.expect(std.mem.indexOf(u8, r5.diagnostics.items[0].tip, "focus_visible { outline: None, ring: 2px Theme.ring }") != null);

    var r5_off = try root.verifyWithOptions(gpa, hover_no_fv, &unit5, .{ .a11y = .{ .focus_ring = .off } }); defer r5_off.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r5_off.diagnostics.items.len);

    const hover_empty_fv = "theme T { surface: #f4f4f5, ring: #18181b }\nstyle EmptyFv { cursor: Pointer, h: 32px, hover { bg: T.surface }, focus_visible {\n  // empty\n} }\n";
    var unit6 = try syntax.parseUnit(gpa, hover_empty_fv); defer unit6.deinit(gpa);
    var r6 = try root.verify(gpa, hover_empty_fv, &unit6); defer r6.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), r6.diagnostics.items.len);
    try std.testing.expect(r6.hasCode("E_A11Y_FOCUS_RING"));

    const hover_with_fv =
        \\theme T { surface: #f4f4f5, ring: #18181b }
        \\style GoodHoverBtn { cursor: Pointer, h: 32px, hover { bg: T.surface }, focus_visible { outline: None, ring: 2px T.ring } }
        \\style NonPointerRow { h: 32px, hover { bg: T.surface } }
    ;
    var unit7 = try syntax.parseUnit(gpa, hover_with_fv); defer unit7.deinit(gpa);
    var r7 = try root.verify(gpa, hover_with_fv, &unit7); defer r7.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r7.diagnostics.items.len);

    // #777777 bg: #000000 (4.69:1) passes AA, while #ffffff (4.48:1) fails! Auto-fix MUST pick #000000.
    const mid_gray = "theme Mid { bg: #777777, fg: #888888 }\n";
    var unit8 = try syntax.parseUnit(gpa, mid_gray); defer unit8.deinit(gpa);
    var r8 = try root.verify(gpa, mid_gray, &unit8); defer r8.deinit(gpa);
    try std.testing.expect(r8.hasCode("E_A11Y_CONTRAST") and r8.diagnostics.items[0].fix != null);
    try std.testing.expectEqualStrings("#000000", r8.diagnostics.items[0].fix.?.replacement);
    const fixed_mid = try syntax.applyFixes(gpa, mid_gray, r8.diagnostics.items); defer gpa.free(fixed_mid);
    var unit9 = try syntax.parseUnit(gpa, fixed_mid); defer unit9.deinit(gpa);
    var r9 = try root.verify(gpa, fixed_mid, &unit9); defer r9.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r9.diagnostics.items.len);
    var r8_aaa = try root.verifyWithOptions(gpa, mid_gray, &unit8, .{ .a11y = .{ .contrast = .aaa } }); defer r8_aaa.deinit(gpa);
    try std.testing.expect(r8_aaa.hasCode("E_A11Y_CONTRAST") and r8_aaa.diagnostics.items[0].fix == null);
}
