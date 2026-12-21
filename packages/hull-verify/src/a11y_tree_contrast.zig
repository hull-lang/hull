//! First-Principles Tree-Inherited Contrast Prover (`a11y_tree_contrast`):
//! Walks every `view` DOM tree maintaining an ancestor `effective_bg` stack (base +
//! interactive surface states: `hover`, `focus`, `focus_visible`, `active`, `selected`, `current`, `checked`)
//! and proves WCAG 2.1 contrast in BOTH Light and Dark theme palettes:
//! 1. Own `fg:` vs own `bg:` on the same element (with sRGB composited translucent `rgba`/`#RRGGBBAA`).
//! 2. Child `fg:` without opaque `bg:` against ancestor base or state `bg:` (with sRGB compositing).
//! 3. Interactive state blocks (`hover`/`focus`/`focus_visible`/`active`/`selected`/`current`/`checked`).
//! 4. Exact WCAG 2.1 large-text thresholds: `>= 24px` (18pt) normal or `>= 18.67px` (14pt) bold.
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, and `slab_ir`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const layout = @import("layout.zig");
const scan = @import("scan.zig");
const a11y_check = @import("a11y_check.zig");
const parse = @import("a11y_tree_parse.zig");

const lexer = syntax.lexer;
const ThemeTable = ir_mod.theme_ir.ThemeTable;
const ColorRef = parse.ColorRef;
const ResolvedSurface = parse.ResolvedSurface;
const ResolvedStateBg = parse.ResolvedStateBg;
const StyleInfo = parse.StyleInfo;
const Ctx = parse.Ctx;

const WCAG_LARGE_NORMAL_PX: f32 = 24.0;
const WCAG_LARGE_BOLD_PX: f32 = 18.67;

const ScopeFrame = struct {
    close_tok: usize,
    base_bg: ResolvedSurface = .{},
    base_fg: ColorRef = .{},
    text_size_px: f32 = 14.0,
    font_weight: u32 = 400,
    state_bgs: [10]ResolvedStateBg = undefined,
    state_len: u8 = 0,
    fn addStateBg(self: *ScopeFrame, st: ResolvedStateBg) void {
        for (self.state_bgs[0..self.state_len]) |e| {
            if (e.surface.eqlMeta(st.surface) and std.mem.eql(u8, e.state, st.state)) return;
        }
        if (self.state_len < self.state_bgs.len) {
            self.state_bgs[self.state_len] = st;
            self.state_len += 1;
        }
    }
};

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, cfg: a11y_check.A11yConfig, sink: layout.DiagSink) !void {
    if (cfg.contrast == .off) return;
    var themes: ThemeTable = .{};
    defer themes.deinit(gpa);
    try ir_mod.theme_ir.extract(gpa, source, unit, &themes);

    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const d = &unit.parse.decls;
    const kinds, const name_ids = .{ d.items(.kind), d.items(.name_id) };
    const start_toks, const body_starts, const end_toks = .{ d.items(.start_tok), d.items(.body_start_tok), d.items(.end_tok) };

    var styles: std.ArrayList(StyleInfo) = .empty;
    defer {
        for (styles.items) |*s| s.arms.deinit(gpa);
        styles.deinit(gpa);
    }
    var style_map: std.StringHashMapUnmanaged(usize) = .empty;
    defer style_map.deinit(gpa);

    var ctx: Ctx = .{ .source = source, .tokens = tokens, .themes = &themes, .style_map = &style_map };
    for (kinds, 0..) |k, di| {
        if (k != .style) continue;
        const bs: usize, const et: usize = .{ body_starts[di], @min(@as(usize, end_toks[di]), tags.len) };
        if (bs >= et or tags[bs] != .l_brace or et < bs + 2) continue;
        const sname = unit.pool.slice(name_ids[di]);
        if (sname.len == 0) continue;
        const ut = parse.findUsesTheme(source, tokens, start_toks[di], body_starts[di]) orelse "";
        var info: StyleInfo = .{ .name = sname };
        errdefer info.arms.deinit(gpa);
        try parse.parseStyleBlock(gpa, &ctx, bs + 1, et - 1, ut, &info.base, &info.arms);
        try style_map.put(gpa, sname, styles.items.len);
        try styles.append(gpa, info);
    }
    ctx.styles = styles.items;

    var scopes: std.ArrayList(ScopeFrame) = .empty;
    defer scopes.deinit(gpa);
    for (kinds, 0..) |k, di| {
        if (k != .view) continue;
        const bs: usize, const et: usize = .{ body_starts[di], @min(@as(usize, end_toks[di]), tags.len) };
        if (bs >= et or tags[bs] != .l_brace or et < bs + 2) continue;
        const ut = parse.findUsesTheme(source, tokens, start_toks[di], body_starts[di]) orelse "";
        scopes.clearRetainingCapacity();
        var rf: ScopeFrame = .{ .close_tok = et - 1 };
        if (ut.len > 0) {
            const rbg: ColorRef = .{ .kind = .token, .theme = ut, .token = "bg" };
            rf.base_bg = parse.resolveSurface(rbg, .{}, &themes);
            const rfg: ColorRef = .{ .kind = .token, .theme = ut, .token = "fg" };
            if (rfg.resolve(&themes, false) != null) rf.base_fg = rfg;
        }
        try scopes.append(gpa, rf);
        try walkViewBody(gpa, &ctx, bs + 1, et - 1, ut, &scopes, cfg, sink);
    }
}

fn walkViewBody(
    gpa: std.mem.Allocator,
    ctx: *const Ctx,
    start: usize,
    end: usize,
    view_theme: []const u8,
    scopes: *std.ArrayList(ScopeFrame),
    cfg: a11y_check.A11yConfig,
    sink: layout.DiagSink,
) !void {
    const tags, const starts = .{ ctx.tokens.items(.tag), ctx.tokens.items(.start) };
    var i = start;
    while (i < end) : (i += 1) {
        while (scopes.items.len > 1 and scopes.items[scopes.items.len - 1].close_tok <= i) _ = scopes.pop();
        if (tags[i] != .ident) continue;
        const elem = lexer.sliceOf(ctx.source, ctx.tokens, i);
        if (elem.len == 0 or !std.ascii.isUpper(elem[0])) continue;
        if (scan.prevNonComment(tags, i, start)) |prev| if (tags[prev] == .dot or tags[prev] == .colon or tags[prev] == .eq) continue;

        const next = scan.skipComments(tags, i + 1, end);
        if (next >= end) continue;
        if (tags[next] == .l_brace) {
            i = next;
            continue;
        }
        if (tags[next] != .l_paren) continue;
        const rp = scan.findMatchingParen(tags, next, end) orelse continue;
        const after = scan.skipComments(tags, rp + 1, end);
        const body_rb: ?usize = if (after < end and tags[after] == .l_brace) scan.findMatchingBrace(tags, after, end) else null;

        var has_text_prop = false;
        const node = parse.parseElemProps(ctx, next + 1, rp, view_theme, &has_text_prop);
        const parent = scopes.items[scopes.items.len - 1];
        const eff_size = node.text_size_px orelse parent.text_size_px;
        const eff_weight = node.font_weight orelse parent.font_weight;
        const is_large = (eff_size >= WCAG_LARGE_NORMAL_PX) or (eff_weight >= 700 and eff_size >= WCAG_LARGE_BOLD_PX);
        const min_ratio: f32 = if (cfg.contrast == .aaa) (if (is_large) 4.5 else 7.0) else (if (is_large) 3.0 else 4.5);

        const bs = starts[i];
        const be: u32 = @intCast(lexer.tokenEnd(ctx.source, .ident, bs));
        const eff_bg = parse.resolveSurface(node.bg, parent.base_bg, ctx.themes);
        const own_bg_fully_opaque = if (node.bg.resolve(ctx.themes, false)) |c| c.rgba.a >= 0.999 else false;

        if (node.fg.isSet()) {
            var reported = false;
            if (eff_bg.is_set) {
                reported = try checkPair(gpa, ctx, node.fg, eff_bg, null, min_ratio, bs, be, node.bg.isSet(), sink);
            }
            if (!reported and !own_bg_fully_opaque) {
                for (parent.state_bgs[0..parent.state_len]) |st| {
                    const st_eff = if (node.bg.isSet()) parse.resolveSurface(node.bg, st.surface, ctx.themes) else st.surface;
                    if (st_eff.is_set and !st_eff.eqlMeta(eff_bg)) {
                        if (try checkPair(gpa, ctx, node.fg, st_eff, st.state, min_ratio, bs, be, false, sink)) break;
                    }
                }
            }
        }

        const eff_fg = if (node.fg.isSet()) node.fg else parent.base_fg;
        for (node.states[0..node.state_len]) |st| {
            const st_bg = if (st.bg.isSet()) parse.resolveSurface(st.bg, eff_bg, ctx.themes) else eff_bg;
            if (!st_bg.is_set) continue;
            if (st.fg.isSet()) {
                _ = try checkPair(gpa, ctx, st.fg, st_bg, st.state, min_ratio, bs, be, true, sink);
            } else if ((has_text_prop or body_rb != null) and st.bg.isSet() and eff_fg.isSet()) {
                _ = try checkPair(gpa, ctx, eff_fg, st_bg, st.state, min_ratio, bs, be, false, sink);
            }
        }

        if (body_rb) |rb| {
            var frame: ScopeFrame = .{
                .close_tok = rb,
                .text_size_px = eff_size,
                .font_weight = eff_weight,
                .base_fg = eff_fg,
                .base_bg = eff_bg,
            };
            if (!own_bg_fully_opaque) {
                for (parent.state_bgs[0..parent.state_len]) |st| {
                    const comp = if (node.bg.isSet()) parse.resolveSurface(node.bg, st.surface, ctx.themes) else st.surface;
                    if (comp.is_set) frame.addStateBg(.{ .state = st.state, .surface = comp });
                }
            }
            for (node.states[0..node.state_len]) |st| {
                if (st.bg.isSet()) {
                    const st_surf = parse.resolveSurface(st.bg, eff_bg, ctx.themes);
                    if (st_surf.is_set) frame.addStateBg(.{ .state = st.state, .surface = st_surf });
                }
            }
            try scopes.append(gpa, frame);
            i = after;
            continue;
        }
        i = rp;
    }
}

fn checkPair(
    gpa: std.mem.Allocator,
    ctx: *const Ctx,
    fg_ref: ColorRef,
    bg: ResolvedSurface,
    state_name: ?[]const u8,
    min_ratio: f32,
    bs: u32,
    be: u32,
    is_own_surface: bool,
    sink: layout.DiagSink,
) !bool {
    const fg_l = fg_ref.resolve(ctx.themes, false) orelse return false;
    const ratio_l = a11y_check.contrastRatio(fg_l.rgba, bg.light);
    const fail_l = (ratio_l + 1e-4 < min_ratio);

    var fail_d, var ratio_d, var fg_d_raw, var bg_d_raw = .{ false, ratio_l, fg_l.raw, bg.raw_l };
    if (fg_l.has_dark or bg.has_dark) {
        if (fg_ref.resolve(ctx.themes, true)) |fg_d| {
            const dark_bg = if (bg.has_dark) bg.dark else bg.light;
            ratio_d = a11y_check.contrastRatio(fg_d.rgba, dark_bg);
            fail_d = (ratio_d + 1e-4 < min_ratio);
            fg_d_raw = fg_d.raw;
            bg_d_raw = if (bg.has_dark) bg.raw_d else bg.raw_l;
        }
    }
    if (!fail_l and !fail_d) return false;

    const mode: []const u8 = if (fail_l and fail_d) "light/dark" else if (fail_l) "light" else "dark";
    const fg_hex, const bg_hex, const ratio = if (fail_l) .{ fg_l.raw, bg.raw_l, ratio_l } else .{ fg_d_raw, bg_d_raw, ratio_d };
    const scope_lbl: []const u8 = if (is_own_surface) "element" else "ancestor";
    const msg = if (state_name) |st|
        try sink.allocPrint(gpa, "Inherited contrast fail: child fg '{s}' ({s}) on {s} {s} bg '{s}' ({s}) has ratio {d:.2}:1 (< {d:.1}:1 in {s})", .{ fg_ref.token, fg_hex, scope_lbl, st, bg.token, bg_hex, ratio, min_ratio, mode })
    else
        try sink.allocPrint(gpa, "Inherited contrast fail: child fg '{s}' ({s}) on {s} bg '{s}' ({s}) has ratio {d:.2}:1 (< {d:.1}:1 in {s})", .{ fg_ref.token, fg_hex, scope_lbl, bg.token, bg_hex, ratio, min_ratio, mode });
    const ce = try sink.allocPrint(gpa, "{s} ({s}) on {s} ({s}) = {d:.2}:1 < {d:.1}:1 ({s})", .{ fg_ref.token, fg_hex, bg.token, bg_hex, ratio, min_ratio, mode });
    const tip = if (suggestContrastingToken(ctx.themes, bg, min_ratio)) |best|
        try sink.allocPrint(gpa, "Use `{s}.{s}` or inherit parent `fg` instead of overriding with `{s}` (or set an opaque `bg:`).", .{ bg.theme, best, fg_ref.token })
    else
        try sink.allocPrint(gpa, "Inherit parent `fg` instead of overriding with `{s}`, or set an opaque `bg:` on this element.", .{fg_ref.token});
    try sink.emit(gpa, ctx.source, bs, be, "E_A11Y_CONTRAST", msg, ce, tip, null);
    return true;
}

fn suggestContrastingToken(themes: *const ThemeTable, bg: ResolvedSurface, min_ratio: f32) ?[]const u8 {
    if (bg.theme.len == 0) return null;
    const spec = themes.findTheme(bg.theme) orelse return null;
    var buf: [96]u8 = undefined;
    const stems = [_][]const u8{ bg.token, if (std.mem.endsWith(u8, bg.token, "_bg")) bg.token[0 .. bg.token.len - 3] else "" };
    for (stems) |stem| if (stem.len > 0 and stem.len + 3 <= buf.len) {
        @memcpy(buf[0..stem.len], stem);
        @memcpy(buf[stem.len .. stem.len + 3], "_fg");
        if (spec.resolveToken(buf[0 .. stem.len + 3], false)) |t| if (tokenPassesBoth(themes, bg, t.name, min_ratio)) return t.name;
    };
    if (spec.resolveToken("fg", false)) |t| if (tokenPassesBoth(themes, bg, t.name, min_ratio)) return t.name;
    for (spec.tokens.items) |t| {
        if (!t.is_dark and t.kind == .color and std.mem.endsWith(u8, t.name, "_fg") and tokenPassesBoth(themes, bg, t.name, min_ratio)) return t.name;
    }
    return null;
}

fn tokenPassesBoth(themes: *const ThemeTable, bg: ResolvedSurface, fg_tok: []const u8, min_ratio: f32) bool {
    const fg_ref: ColorRef = .{ .kind = .token, .theme = bg.theme, .token = fg_tok };
    const fg_l = fg_ref.resolve(themes, false) orelse return false;
    if (a11y_check.contrastRatio(fg_l.rgba, bg.light) + 1e-4 < min_ratio) return false;
    if (fg_l.has_dark or bg.has_dark) {
        const fg_d = fg_ref.resolve(themes, true) orelse return false;
        const dark_bg = if (bg.has_dark) bg.dark else bg.light;
        if (a11y_check.contrastRatio(fg_d.rgba, dark_bg) + 1e-4 < min_ratio) return false;
    }
    return true;
}
