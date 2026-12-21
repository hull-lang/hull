//! Unit tests for First-Principles Tree-Inherited Contrast Prover (`a11y_tree_contrast.zig`).

const std = @import("std");
const syntax = @import("hull_syntax");
const root = @import("root.zig");

const THEME_HEADER =
    \\theme Theme {
    \\  bg: #ffffff
    \\  fg: #0f172a
    \\  surface: #ffffff
    \\  muted_fg: #475569
    \\  primary: #4f46e5
    \\  primary_fg: #ffffff
    \\  destructive: #dc2626
    \\  destructive_fg: #ffffff
    \\  accent: #e0f2fe
    \\  accent_fg: #0c4a6e
    \\  text_sm: 14px
    \\  text_lg: 18px
    \\  dark {
    \\    bg: #0a0d14
    \\    fg: #f8fafc
    \\    surface: #111622
    \\    muted_fg: #94a3b8
    \\    primary: #818cf8
    \\    primary_fg: #0a0d14
    \\    destructive: #f87171
    \\    destructive_fg: #0a0d14
    \\    accent: #17253d
    \\    accent_fg: #bae6fd
    \\  }
    \\}
    \\
;

fn verifySrc(gpa: std.mem.Allocator, src: []const u8) !root.VerifyReport {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    return try root.verify(gpa, src, &unit);
}

test "a11y_tree_contrast: Button(PrimaryBtn) > Text(MutedSubtext) is CAUGHT with exact span & tip" {
    const gpa = std.testing.allocator;
    const src = THEME_HEADER ++
        \\style PrimaryBtn uses Theme { bg: Theme.primary, fg: Theme.primary_fg, h: 36px }
        \\style MutedSubtext uses Theme { fg: Theme.muted_fg, text_size: Theme.text_sm }
        \\action go() effects pure { let x = 1 }
        \\view V() uses Theme {
        \\  @dom Stack(role: Main) {
        \\    Button(action: go, label: "Save", style: PrimaryBtn) {
        \\      Text(style: MutedSubtext, label: "Subtext")
        \\    }
        \\  }
        \\}
    ;
    var r = try verifySrc(gpa, src);
    defer r.deinit(gpa);
    try std.testing.expect(r.hasCode("E_A11Y_CONTRAST"));
    var found = false;
    for (r.diagnostics.items) |d| {
        if (!std.mem.eql(u8, d.code, "E_A11Y_CONTRAST")) continue;
        try std.testing.expectEqualStrings("Text", src[d.byte_start..d.byte_end]);
        try std.testing.expect(std.mem.indexOf(u8, d.message, "Inherited contrast fail: child fg 'muted_fg' (#475569) on ancestor bg 'primary' (#4f46e5)") != null);
        try std.testing.expect(std.mem.indexOf(u8, d.message, "light/dark") != null);
        try std.testing.expect(std.mem.indexOf(u8, d.tip, "primary_fg") != null);
        found = true;
    }
    try std.testing.expect(found);

    // Turning contrast off disables the prover cleanly
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var r_off = try root.verifyWithOptions(gpa, src, &unit, .{ .a11y = .{ .contrast = .off } });
    defer r_off.deinit(gpa);
    try std.testing.expect(!r_off.hasCode("E_A11Y_CONTRAST"));
}

test "a11y_tree_contrast: inline Stack(bg: Theme.primary) > Text(fg: Theme.muted_fg) is CAUGHT in light/dark" {
    const gpa = std.testing.allocator;
    const src = THEME_HEADER ++
        \\view V() uses Theme {
        \\  @dom Stack(role: Main, bg: Theme.primary) {
        \\    Text(fg: Theme.muted_fg, label: "Unreadable")
        \\  }
        \\}
    ;
    var r = try verifySrc(gpa, src);
    defer r.deinit(gpa);
    try std.testing.expect(r.hasCode("E_A11Y_CONTRAST"));
    try std.testing.expect(std.mem.indexOf(u8, r.diagnostics.items[0].message, "light/dark") != null);
}

test "a11y_tree_contrast: Button(PrimaryBtn) > Text(OnPrimaryText) PASSES with 0 errors" {
    const gpa = std.testing.allocator;
    const src = THEME_HEADER ++
        \\style PrimaryBtn uses Theme { bg: Theme.primary, fg: Theme.primary_fg, h: 36px }
        \\style OnPrimaryText uses Theme { fg: Theme.primary_fg, text_size: Theme.text_sm }
        \\action go() effects pure { let x = 1 }
        \\view V() uses Theme {
        \\  @dom Stack(role: Main) {
        \\    Button(action: go, label: "Save", style: PrimaryBtn) {
        \\      Text(style: OnPrimaryText, label: "Readable")
        \\    }
        \\  }
        \\}
    ;
    var r = try verifySrc(gpa, src);
    defer r.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r.diagnostics.items.len);
}

test "a11y_tree_contrast: inner opaque surface shields child, while Transparent passes ancestor bg through" {
    const gpa = std.testing.allocator;
    const shielded = THEME_HEADER ++
        \\view V() uses Theme {
        \\  @dom Stack(role: Main, bg: Theme.primary) {
        \\    Stack(bg: Theme.surface) {
        \\      Text(fg: Theme.muted_fg, label: "Shielded")
        \\    }
        \\  }
        \\}
    ;
    var r_ok = try verifySrc(gpa, shielded);
    defer r_ok.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r_ok.diagnostics.items.len);

    const passthrough = THEME_HEADER ++
        \\view V() uses Theme {
        \\  @dom Stack(role: Main, bg: Theme.primary) {
        \\    Stack(bg: Transparent) {
        \\      Text(fg: Theme.muted_fg, label: "Leaked through Transparent")
        \\    }
        \\  }
        \\}
    ;
    var r_bad = try verifySrc(gpa, passthrough);
    defer r_bad.deinit(gpa);
    try std.testing.expect(r_bad.hasCode("E_A11Y_CONTRAST"));
    try std.testing.expect(std.mem.indexOf(u8, r_bad.diagnostics.items[0].message, "on ancestor bg 'primary'") != null);
}

test "a11y_tree_contrast: interactive ancestor hover/selected/current/active surfaces catch unshielded fg override & missing state fg" {
    const gpa = std.testing.allocator;

    // 1. Child overrides fg: inside ancestor with `selected { bg: Theme.primary, fg: Theme.primary_fg }` -> CAUGHT
    const bad_selected_child = THEME_HEADER ++
        \\style NavItem uses Theme {
        \\  bg: Transparent
        \\  fg: Theme.muted_fg
        \\  selected { bg: Theme.primary, fg: Theme.primary_fg }
        \\}
        \\style MutedLabel uses Theme { fg: Theme.muted_fg }
        \\view V() uses Theme {
        \\  @dom Stack(role: Main) {
        \\    Link(to: "/docs", label: "Docs", style: NavItem) {
        \\      Text(style: MutedLabel, value: "Docs")
        \\    }
        \\  }
        \\}
    ;
    var r1 = try verifySrc(gpa, bad_selected_child);
    defer r1.deinit(gpa);
    try std.testing.expect(r1.hasCode("E_A11Y_CONTRAST"));
    try std.testing.expect(std.mem.indexOf(u8, r1.diagnostics.items[0].message, "ancestor selected bg 'primary'") != null);

    // 2. Child omits fg: (inherits parent fg:) OR sets own opaque bg -> PASSES
    const good_selected_child = THEME_HEADER ++
        \\style NavItem uses Theme {
        \\  bg: Transparent
        \\  fg: Theme.muted_fg
        \\  selected { bg: Theme.primary, fg: Theme.primary_fg }
        \\}
        \\style InheritLabel uses Theme { text_size: Theme.text_sm }
        \\style ShieldedIcon uses Theme { bg: Theme.surface, fg: Theme.muted_fg }
        \\view V() uses Theme {
        \\  @dom Stack(role: Main) {
        \\    Link(to: "/docs", label: "Docs", style: NavItem) {
        \\      Text(style: ShieldedIcon, value: "01")
        \\      Text(style: InheritLabel, value: "Docs")
        \\    }
        \\  }
        \\}
    ;
    var r2 = try verifySrc(gpa, good_selected_child);
    defer r2.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r2.diagnostics.items.len);

    // 3. Ancestor `current { bg: Theme.destructive }` forgets to reset `fg:` -> CAUGHT
    const bad_missing_state_fg = THEME_HEADER ++
        \\style BadCurrent uses Theme {
        \\  bg: Theme.surface
        \\  fg: Theme.fg
        \\  current { bg: Theme.destructive }
        \\}
        \\view V() uses Theme {
        \\  @dom Stack(role: Main) {
        \\    Link(to: "/danger", label: "Danger", style: BadCurrent)
        \\  }
        \\}
    ;
    var r3 = try verifySrc(gpa, bad_missing_state_fg);
    defer r3.deinit(gpa);
    try std.testing.expect(r3.hasCode("E_A11Y_CONTRAST"));
    try std.testing.expect(std.mem.indexOf(u8, r3.diagnostics.items[0].message, "current bg 'destructive'") != null);
    try std.testing.expect(std.mem.indexOf(u8, r3.diagnostics.items[0].tip, "destructive_fg") != null);
}

test "a11y_tree_contrast: dark-only failure, large text 3.0:1 threshold, and parameterized match styles" {
    const gpa = std.testing.allocator;

    // 1. Passes Light (#0f172a on #e0f2fe = 15.1:1) but FAILS Dark (#0f172a on #17253d = 1.13:1)
    const dark_only_fail =
        \\theme T {
        \\  bg: #ffffff
        \\  fg: #0f172a
        \\  ink_fixed: #0f172a
        \\  accent: #e0f2fe
        \\  accent_fg: #0c4a6e
        \\  dark {
        \\    bg: #0a0d14
        \\    fg: #f8fafc
        \\    accent: #17253d
        \\    accent_fg: #bae6fd
        \\  }
        \\}
        \\view V() uses T {
        \\  @dom Stack(role: Main, bg: T.accent) {
        \\    Text(fg: T.ink_fixed, value: "Breaks in dark mode")
        \\  }
        \\}
    ;
    var r_dark = try verifySrc(gpa, dark_only_fail);
    defer r_dark.deinit(gpa);
    try std.testing.expect(r_dark.hasCode("E_A11Y_CONTRAST"));
    try std.testing.expect(std.mem.indexOf(u8, r_dark.diagnostics.items[0].message, "in dark)") != null);

    // 2. Exact WCAG 2.1 large text thresholds: #000000 on #4f46e5 has ratio 3.34:1 ->
    //    PASSES 24px (18pt) normal & 18.67px (14pt) bold (>= 3.0), FAILS 18px normal & 14px bold (< 4.5)!
    const threshold_src =
        \\theme L {
        \\  bg: #ffffff
        \\  fg: #000000
        \\  primary: #4f46e5
        \\  primary_fg: #ffffff
        \\  text_sm: 14px
        \\  text_md: 18px
        \\  text_lg: 24px
        \\}
        \\style Normal18Fg uses L { fg: L.fg, text_size: L.text_md }
        \\style Bold14Fg uses L { fg: L.fg, text_size: L.text_sm, font_weight: 700 }
        \\style Large24Fg uses L { fg: L.fg, text_size: L.text_lg }
        \\style Bold19Fg uses L { fg: L.fg, text_size: 19px, font_weight: 700 }
        \\view OkLarge() uses L {
        \\  @dom Stack(role: Main, bg: L.primary) {
        \\    Text(style: Large24Fg, value: "24px passes 3.0:1")
        \\    Text(style: Bold19Fg, value: "19px bold passes 3.0:1")
        \\  }
        \\}
        \\view BadNotLarge() uses L {
        \\  @dom Stack(role: Main, bg: L.primary) {
        \\    Text(style: Normal18Fg, value: "18px normal fails 4.5:1")
        \\    Text(style: Bold14Fg, value: "14px bold fails 4.5:1")
        \\  }
        \\}
    ;
    var r_th = try verifySrc(gpa, threshold_src);
    defer r_th.deinit(gpa);
    var contrast_fails: usize = 0;
    for (r_th.diagnostics.items) |d| if (std.mem.eql(u8, d.code, "E_A11Y_CONTRAST")) {
        contrast_fails += 1;
    };
    try std.testing.expectEqual(@as(usize, 2), contrast_fails);

    // 3. Parameterized match style: Primary catches MutedText, Outline passes MutedText
    const match_src = THEME_HEADER ++
        \\enum BtnVar { Primary, Outline }
        \\style BtnStyle(v: BtnVar) uses Theme {
        \\  h: 36px
        \\  match v {
        \\    BtnVar.Primary => { bg: Theme.primary, fg: Theme.primary_fg }
        \\    BtnVar.Outline => { bg: Theme.surface, fg: Theme.fg }
        \\  }
        \\}
        \\style MutedTxt uses Theme { fg: Theme.muted_fg }
        \\action click() effects pure { let x = 1 }
        \\view V() uses Theme {
        \\  @dom Stack(role: Main) {
        \\    Button(action: click, label: "Ok", style: BtnStyle(BtnVar.Outline)) {
        \\      Text(style: MutedTxt, value: "Fine on Outline")
        \\    }
        \\    Button(action: click, label: "Bad", style: BtnStyle(BtnVar.Primary)) {
        \\      Text(style: MutedTxt, value: "Bad on Primary")
        \\    }
        \\  }
        \\}
    ;
    var r_m = try verifySrc(gpa, match_src);
    defer r_m.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), r_m.diagnostics.items.len);
    try std.testing.expect(r_m.hasCode("E_A11Y_CONTRAST"));
}

test "a11y_tree_contrast: own fg vs own bg, focus_visible overlay, and sRGB translucent compositing" {
    const gpa = std.testing.allocator;

    // 1. Own fg vs own bg on the same element MUST be caught
    const own_bad = THEME_HEADER ++
        \\view V() uses Theme {
        \\  @dom Stack(role: Main) {
        \\    Text(bg: Theme.primary, fg: Theme.muted_fg, value: "Same-element fail")
        \\  }
        \\}
    ;
    var r_own = try verifySrc(gpa, own_bad);
    defer r_own.deinit(gpa);
    try std.testing.expect(r_own.hasCode("E_A11Y_CONTRAST"));

    // 2. focus_visible overlay with unreadable fg on bg MUST be caught
    const focus_bad = THEME_HEADER ++
        \\style BadFocus uses Theme {
        \\  bg: Theme.surface
        \\  fg: Theme.fg
        \\  focus_visible { bg: Theme.primary, fg: Theme.muted_fg }
        \\}
        \\view V() uses Theme {
        \\  @dom Stack(role: Main) {
        \\    Text(style: BadFocus, value: "Focus fail")
        \\  }
        \\}
    ;
    var r_foc = try verifySrc(gpa, focus_bad);
    defer r_foc.deinit(gpa);
    try std.testing.expect(r_foc.hasCode("E_A11Y_CONTRAST"));

    // 3. Translucent #00000040 bg over #ffffff composites to light gray (~#bfbfbf) -> white fg FAILS
    const trans_bad =
        \\theme Tr {
        \\  bg: #ffffff
        \\  fg: #000000
        \\  scrim: #00000040
        \\  ink_white: #ffffff
        \\}
        \\view V() uses Tr {
        \\  @dom Stack(role: Main, bg: Tr.bg) {
        \\    Stack(bg: Tr.scrim) {
        \\      Text(fg: Tr.ink_white, value: "Unreadable on 25% black over white")
        \\    }
        \\  }
        \\}
    ;
    var r_tr = try verifySrc(gpa, trans_bad);
    defer r_tr.deinit(gpa);
    try std.testing.expect(r_tr.hasCode("E_A11Y_CONTRAST"));
}
