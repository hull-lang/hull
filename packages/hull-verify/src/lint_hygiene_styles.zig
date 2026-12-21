//! `E_UNKNOWN_STYLE` check for Pass 17b (`lint_hygiene`):
//! Verifies every `style: Ident` / `style: Ident(...)` reference inside `view` bodies
//! resolves to a declared `style` (including `pub style` across bundled modules) or
//! a parameter of that `view`, preventing silent CSS class drop at emit time.
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, `layout.zig`, `scan.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const scan = @import("scan.zig");
const suggest = @import("suggest.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, sink: DiagSink) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const decls = &unit.parse.decls;
    const kinds, const name_ids = .{ decls.items(.kind), decls.items(.name_id) };
    const start_toks, const body_starts, const end_toks = .{
        decls.items(.start_tok), decls.items(.body_start_tok), decls.items(.end_tok),
    };

    var declared_styles: std.StringHashMapUnmanaged(void) = .empty;
    defer declared_styles.deinit(gpa);
    var style_names: std.ArrayList([]const u8) = .empty;
    defer style_names.deinit(gpa);
    for (kinds, 0..) |k, di| {
        if (k == .style) {
            const sname = unit.pool.slice(name_ids[di]);
            if (sname.len > 0) {
                try declared_styles.put(gpa, sname, {});
                try style_names.append(gpa, sname);
            }
        }
    }

    var view_params: std.StringHashMapUnmanaged(void) = .empty;
    defer view_params.deinit(gpa);

    for (kinds, 0..) |kind, di| {
        if (kind != .view) continue;
        const st: usize = start_toks[di];
        const bs: usize = body_starts[di];
        const et: usize = @min(@as(usize, end_toks[di]), tags.len);
        if (bs >= et or tags[bs] != .l_brace or et < bs + 2) continue;

        view_params.clearRetainingCapacity();
        try collectViewParams(gpa, source, tokens, st, @min(bs, tags.len), &view_params);
        try checkViewStyles(gpa, source, tokens, bs + 1, et - 1, &declared_styles, style_names.items, &view_params, sink);
    }
}

fn collectViewParams(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    limit: usize,
    out: *std.StringHashMapUnmanaged(void),
) !void {
    const tags = tokens.items(.tag);
    var lp = start;
    while (lp < limit and tags[lp] != .l_paren) : (lp += 1) {}
    if (lp >= limit) return;
    const rp = scan.findMatchingParen(tags, lp, limit) orelse return;
    var depth: usize = 0;
    var i = lp + 1;
    while (i < rp) : (i += 1) {
        switch (tags[i]) {
            .l_paren, .l_bracket, .l_brace => depth += 1,
            .r_paren, .r_bracket, .r_brace => if (depth > 0) {
                depth -= 1;
            },
            .ident => if (depth == 0) {
                const col = scan.skipComments(tags, i + 1, rp);
                if (col < rp and tags[col] == .colon) {
                    try out.put(gpa, lexer.sliceOf(source, tokens, i), {});
                }
            },
            else => {},
        }
    }
}

fn checkViewStyles(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    declared_styles: *const std.StringHashMapUnmanaged(void),
    style_names: []const []const u8,
    view_params: *const std.StringHashMapUnmanaged(void),
    sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] != .ident) continue;
        const elem = lexer.sliceOf(source, tokens, i);
        if (elem.len == 0 or !std.ascii.isUpper(elem[0])) continue;
        if (scan.prevNonComment(tags, i, start)) |prev| {
            if (tags[prev] == .dot or tags[prev] == .eq) continue;
        }
        const lp = scan.skipComments(tags, i + 1, end);
        if (lp >= end or tags[lp] != .l_paren) continue;
        const rp = scan.findMatchingParen(tags, lp, end) orelse continue;

        try checkElemStyleProps(gpa, source, tokens, lp + 1, rp, declared_styles, style_names, view_params, sink);
    }
}

fn checkElemStyleProps(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    declared_styles: *const std.StringHashMapUnmanaged(void),
    style_names: []const []const u8,
    view_params: *const std.StringHashMapUnmanaged(void),
    sink: DiagSink,
) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var pdepth: usize, var bdepth: usize, var kdepth: usize = .{ 0, 0, 0 };
    var j = start;
    while (j < end) {
        switch (tags[j]) {
            .comment => { j += 1; continue; },
            .l_paren => { pdepth += 1; j += 1; continue; },
            .r_paren => { if (pdepth > 0) pdepth -= 1; j += 1; continue; },
            .l_brace => { bdepth += 1; j += 1; continue; },
            .r_brace => { if (bdepth > 0) bdepth -= 1; j += 1; continue; },
            .l_bracket => { kdepth += 1; j += 1; continue; },
            .r_bracket => { if (kdepth > 0) kdepth -= 1; j += 1; continue; },
            else => {},
        }
        if (pdepth == 0 and bdepth == 0 and kdepth == 0 and scan.isWordTag(tags[j])) {
            var name_end = j;
            var col = scan.skipComments(tags, j + 1, end);
            while (col + 1 < end and tags[col] == .minus and scan.isWordTag(tags[col + 1])) {
                name_end = col + 1;
                col = scan.skipComments(tags, name_end + 1, end);
            }
            if (col < end and tags[col] == .colon) {
                const vs = scan.skipComments(tags, col + 1, end);
                const ve = scan.findPropValueEnd(tags, vs, end);
                if (j == name_end and tags[j] == .kw_style and vs < ve and tags[vs] == .ident) {
                    const after = scan.skipComments(tags, vs + 1, ve);
                    const is_style_ref = after >= ve or tags[after] == .l_paren or lexer.hasNewlineBetween(source, tokens, vs, after);
                    if (is_style_ref) {
                        const sname = lexer.sliceOf(source, tokens, vs);
                        if (!declared_styles.contains(sname) and !view_params.contains(sname)) {
                            const byte_s = starts[vs];
                            const byte_e: u32 = @intCast(lexer.tokenEnd(source, .ident, byte_s));
                            const m = suggest.findClosest(sname, style_names);
                            const fix = try suggest.makeFix(gpa, sink, byte_s, byte_e, m);
                            const msg = try sink.allocPrint(gpa, "unknown style `{s}` is not declared", .{sname});
                            const ce = try sink.allocPrint(gpa, "style '{s}' referenced in `style:` prop has no matching `style {s}` declaration", .{ sname, sname });
                            const base_tip = try sink.allocPrint(gpa, "Unknown style '{s}' — declare it or import the module that defines it; referencing an undefined style silently drops all CSS classes.", .{sname});
                            const tip = try suggest.tipWithSuggestion(gpa, sink, "", base_tip, m);
                            try sink.emit(gpa, source, byte_s, byte_e, "E_UNKNOWN_STYLE", msg, ce, tip, fix);
                        }
                    }
                }
                j = if (ve < end and tags[ve] == .comma) ve + 1 else ve;
                continue;
            }
        }
        j += 1;
    }
}

test "lint_hygiene_styles: E_UNKNOWN_STYLE catches missing styles, preserves byte span, allows valid/param/non-ident values" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");

    const bad_cases = [_]struct { src: []const u8, missing: []const u8 }{
        .{
            .src = "view V() { @dom Stack(role: Main, style: MissingStyle) { Text(value: \"Hi\") } }",
            .missing = "MissingStyle",
        },
        .{
            .src = "enum Arg { A, B }\nview V() { @dom Stack(role: Main) { Button(label: \"Go\", style: MissingStyle(Arg.A)) } }",
            .missing = "MissingStyle",
        },
        .{
            .src = "style RealStyle { gap: 8px }\nview V() { @dom Stack(role: Main, style: RealStyle) { Switch(label: \"Dark\", style: SwitchBtnStyle) } }",
            .missing = "SwitchBtnStyle",
        },
        .{
            .src = "view V() { @dom Stack(role: Main) { Popover(label: \"Menu\", trigger: Button(label: \"Open\", style: MissingNested)) } }",
            .missing = "MissingNested",
        },
    };
    for (bad_cases) |c| {
        var u = try syntax.parseUnit(gpa, c.src);
        defer u.deinit(gpa);
        var r = try root.verify(gpa, c.src, &u);
        defer r.deinit(gpa);
        try std.testing.expect(r.hasCode("E_UNKNOWN_STYLE"));

        var found_span = false;
        for (r.diagnostics.items) |d| {
            if (std.mem.eql(u8, d.code, "E_UNKNOWN_STYLE")) {
                try std.testing.expectEqualStrings(c.missing, c.src[d.byte_start..d.byte_end]);
                try std.testing.expect(std.mem.indexOf(u8, d.tip, c.missing) != null);
                found_span = true;
            }
        }
        try std.testing.expect(found_span);

        var r_off = try root.verifyWithOptions(gpa, c.src, &u, .{ .strict_lint = false });
        defer r_off.deinit(gpa);
        try std.testing.expect(!r_off.hasCode("E_UNKNOWN_STYLE"));
    }

    const clean_cases = [_][]const u8{
        // Local and parameterized known styles
        "enum Size { Sm, Md }\nstyle KnownStyle(s: Size) { match s { Size.Sm => { gap: 4px } Size.Md => { gap: 8px } } }\nstyle CardStyle { pad: 12px }\nview V() { @dom Stack(role: Main, style: CardStyle) { Text(style: KnownStyle(Size.Md), value: \"Ok\") } }",
        // Cross-module pub style and local style from bundled module
        "// @module acme-kit/switch.hull\npub style PubBtnStyle { gap: 4px }\nstyle LibLocalStyle { pad: 8px }\n// @module app/main.hull\naction go() effects pure { let x = 1 }\nview V() { @dom Stack(role: Main, style: LibLocalStyle) { Button(action: go, label: \"Go\", style: PubBtnStyle) } }\nroute \"/\" { view: V }",
        // View parameters passed into style: (bare and parameterized)
        "enum Size { Sm, Md }\nview Card(card_style: Style, badge_style: Style, label: Str) { @dom Stack(role: Main, style: card_style) { Text(style: badge_style(Size.Md), value: label) } }",
        // Inline style props, hyphenated CSS props, and non-ident style: values
        "view V() { @dom Stack(role: Main, gap: 8px, pad: 12px, border-style: Solid) { Text(style: \"color: red\", value: \"A\") Text(style: none, value: \"B\") Text(style: { pad: 4px }, value: \"C\") } }",
    };
    for (clean_cases) |src| {
        var u = try syntax.parseUnit(gpa, src);
        defer u.deinit(gpa);
        var r = try root.verify(gpa, src, &u);
        defer r.deinit(gpa);
        try std.testing.expect(!r.hasCode("E_UNKNOWN_STYLE"));
        try std.testing.expectEqual(@as(usize, 0), r.diagnostics.items.len);
    }
}

test "lint_hygiene_styles: all first-class typography/surface/interaction style properties verify with 0 errors" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");

    const src =
        \\theme Ui {
        \\  bg: #ffffff
        \\  fg: #09090b
        \\  surface: #f4f4f6
        \\  dark {
        \\    bg: #09090b
        \\    fg: #fafafa
        \\    surface: #18181b
        \\  }
        \\}
        \\style TelemetryStyle uses Ui {
        \\  bg: Ui.surface
        \\  fg: Ui.fg
        \\  tabular_nums: true
        \\  white_space: Nowrap
        \\  user_select: None
        \\  pointer_events: None
        \\  overscroll: Contain
        \\  backdrop_blur: 12px
        \\  aspect: "16/9"
        \\  letter_spacing: -0.01em
        \\  line_height: 1.5
        \\  shrink: 0
        \\  grow: 1
        \\  truncate: true
        \\}
        \\style CodeBlockStyle {
        \\  tabular_nums: false
        \\  white_space: Pre
        \\  user_select: Text
        \\  pointer_events: Auto
        \\  overscroll: None
        \\  aspect: 16/9
        \\  line_height: 20px
        \\}
        \\style CardStyle {
        \\  white_space: PreWrap
        \\  user_select: All
        \\  overscroll: Auto
        \\  aspect: 1
        \\}
        \\view Dashboard() {
        \\  @dom Stack(role: Main, style: TelemetryStyle, tabular_nums: true, white_space: Normal, user_select: Auto, pointer_events: Auto, overscroll: Contain, backdrop_blur: 8px, aspect: 16/9, letter_spacing: -0.01em, line_height: 1.5, shrink: 0, grow: 1, truncate: true) {
        \\    Text(style: CodeBlockStyle, value: "let x = 1")
        \\    Text(style: CardStyle, value: "99.95%")
        \\  }
        \\}
        \\route "/" { view: Dashboard }
    ;
    var u = try syntax.parseUnit(gpa, src);
    defer u.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), u.parse.diagnostics.items.len);

    var r = try root.verify(gpa, src, &u);
    defer r.deinit(gpa);
    try std.testing.expect(!r.hasCode("E_UNKNOWN_STYLE"));
    try std.testing.expectEqual(@as(usize, 0), r.diagnostics.items.len);
}
