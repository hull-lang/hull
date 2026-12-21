//! Deterministic proof tests for open-overlay mobile `375px` geometry (`E_LAYOUT_OVERLAY_OVERFLOW`),
//! cramped overlay tap targets (`E_LAYOUT_OVERLAY_TAP`), and focus-ring clipping (`E_LAYOUT_FOCUS_CLIP`).

const std = @import("std");
const syntax = @import("hull_syntax");
const rp = @import("responsive_proof.zig");
const lc = @import("layout_check.zig");
const source_link = @import("source_link.zig");

fn hasDiag(
    diags: []const rp.LayoutDiagnostic,
    vp: ?[]const u8,
    code: rp.DiagnosticCode,
    dom_id: ?[]const u8,
) bool {
    for (diags) |d| {
        if (d.code != code) continue;
        if (vp) |vn| if (!std.mem.eql(u8, d.viewport_name, vn)) continue;
        if (dom_id) |id| if (!std.mem.eql(u8, d.dom_id, id)) continue;
        return true;
    }
    return false;
}

test "overlay proof 1: OLD broken CommandDialogStyle fails at 375px with E_LAYOUT_OVERLAY_OVERFLOW and E_LAYOUT_OVERLAY_TAP" {
    const gpa = std.testing.allocator;
    const broken_cmd_src =
        \\style CommandDialogStyle {
        \\  pos: Fixed
        \\  left: 50vw
        \\  right: Auto
        \\  w: 92vw
        \\  max_w: 520px
        \\  pad: 16px
        \\  overflow: Auto
        \\  transform: "translate3d(-50%, -50%, 0)"
        \\}
        \\style CommandItemStyle {
        \\  h: 34px
        \\  pad_x: 10px
        \\  text_size: 14px
        \\  white_space: NoWrap
        \\}
        \\view BrokenPaletteApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 12px, role: Main) {
        \\    Button(id: "open-cmd", label: "Open Palette", data_hull_open_target: "cmd-palette")
        \\    Dialog(
        \\      id: "cmd-palette",
        \\      behavior: "focus_trap dismiss_layer command",
        \\      data_state: "closed",
        \\      data_ui: "UiCommandPalette",
        \\      label: "Site command palette",
        \\      role: Dialog,
        \\      style: CommandDialogStyle,
        \\    ) {
        \\      Stack(dir: Col, gap: 8px) {
        \\        Input(id: "cmd-search", label: "Filter commands", min_w: 0px, h: 38px)
        \\        Stack(dir: Col, gap: 4px, role: Listbox, overflow: Auto) {
        \\          Button(
        \\            id: "cmd-item-long",
        \\            label: "Jump to Distributed Telemetry & Real-Time Signal Diagnostics Dashboard",
        \\            role: Option,
        \\            style: CommandItemStyle,
        \\          )
        \\        }
        \\      }
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, broken_cmd_src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var rep = try rp.proveResponsive(gpa, broken_cmd_src, &unit);
    defer rep.deinit(gpa);

    try std.testing.expect(!rep.ok());
    const mob = rep.byName("mobile").?;
    try std.testing.expectEqual(@as(u32, 1), mob.overlay_overflow_count);
    try std.testing.expectEqual(@as(u32, 1), mob.overlay_tap_count);
    try std.testing.expect(hasDiag(rep.diagnostics.items, "mobile", .overlay_overflow, "cmd-palette"));
    try std.testing.expect(hasDiag(rep.diagnostics.items, "mobile", .overlay_tap, "cmd-item-long"));
    try std.testing.expectEqualStrings("E_LAYOUT_OVERLAY_OVERFLOW", rp.DiagnosticCode.overlay_overflow.asStr());
    try std.testing.expectEqualStrings("E_LAYOUT_OVERLAY_TAP", rp.DiagnosticCode.overlay_tap.asStr());
}

test "overlay proof 2: isolated triggers (left: 50vw dialog, unclipped NoWrap child, min_w > 359px, fixed right-edge overflow)" {
    const gpa = std.testing.allocator;

    // (a) Safari/mobile <dialog> left: 50vw + w: 92vw without margin: 0 (even with short label and h: 40px)
    const safari_50vw_src =
        \\style LegacyDialog { pos: Fixed left: 50vw right: Auto w: 92vw max_w: 520px pad: 16px transform: "translate3d(-50%, -50%, 0)" }
        \\view SafariDlg() {
        \\  @dom Stack(dir: Col, pad: 16px, role: Main) {
        \\    Dialog(id: "safari-dlg", data_state: "closed", label: "Search", style: LegacyDialog) {
        \\      Button(id: "ok", label: "Run", h: 40px)
        \\    }
        \\  }
        \\}
    ;
    var unit_a = try syntax.parseUnit(gpa, safari_50vw_src);
    defer unit_a.deinit(gpa);
    var r1 = try rp.proveResponsive(gpa, safari_50vw_src, &unit_a);
    defer r1.deinit(gpa);
    try std.testing.expect(!r1.ok());
    try std.testing.expect(hasDiag(r1.diagnostics.items, "mobile", .overlay_overflow, "safari-dlg"));

    // (b) Safe insets on dialog, but unclipped white_space: NoWrap child pushes width past 359px
    const nowrap_child_src =
        \\style SafeDialog { pos: Fixed left: 12px right: 12px max_w: 540px pad: 16px }
        \\style UnclippedItem { h: 40px pad_x: 10px text_size: 14px white_space: NoWrap }
        \\view NowrapDlg() {
        \\  @dom Stack(dir: Col, pad: 16px, role: Main) {
        \\    Dialog(id: "nowrap-dlg", data_state: "closed", label: "Commands", style: SafeDialog) {
        \\      Button(id: "wide-item", label: "Navigate to Cluster Replication Metrics & Incident Postmortem Console", style: UnclippedItem)
        \\    }
        \\  }
        \\}
    ;
    var unit_b = try syntax.parseUnit(gpa, nowrap_child_src);
    defer unit_b.deinit(gpa);
    var r2 = try rp.proveResponsive(gpa, nowrap_child_src, &unit_b);
    defer r2.deinit(gpa);
    try std.testing.expect(!r2.ok());
    try std.testing.expect(hasDiag(r2.diagnostics.items, "mobile", .overlay_overflow, "nowrap-dlg"));

    // (c) min_w > 359px AND fixed overlay right edge > 375px
    const minw_fixed_src =
        \\style WideMinW { pos: Fixed min_w: 380px pad: 16px }
        \\style OffRightFixed { pos: Fixed left: 200px w: 220px pad: 12px }
        \\view FixedOverflowApp() {
        \\  @dom Stack(dir: Col, pad: 16px, role: Main) {
        \\    Popover(id: "wide-pop", data_state: "closed", label: "Filters", style: WideMinW) {
        \\      Text(value: "Filter options")
        \\    }
        \\    Stack(id: "off-toast", data_ui: "UiDrawer", hidden: true, style: OffRightFixed) {
        \\      Text(value: "Off-screen fixed drawer")
        \\    }
        \\  }
        \\}
    ;
    var unit_c = try syntax.parseUnit(gpa, minw_fixed_src);
    defer unit_c.deinit(gpa);
    var r3 = try rp.proveResponsive(gpa, minw_fixed_src, &unit_c);
    defer r3.deinit(gpa);
    try std.testing.expect(!r3.ok());
    try std.testing.expectEqual(@as(u32, 2), r3.byName("mobile").?.overlay_overflow_count);
    try std.testing.expect(hasDiag(r3.diagnostics.items, "mobile", .overlay_overflow, "wide-pop"));
    try std.testing.expect(hasDiag(r3.diagnostics.items, "mobile", .overlay_overflow, "off-toast"));
}

test "overlay proof 3: FIXED responsive CommandDialogStyle passes at 375px with 0 issues" {
    const gpa = std.testing.allocator;
    const fixed_cmd_src =
        \\style CommandDialogStyle {
        \\  pos: Fixed
        \\  left: 12px
        \\  right: 12px
        \\  max_w: 540px
        \\  pad: 16px
        \\  overflow: Auto
        \\}
        \\style CommandItemStyle {
        \\  h: 40px
        \\  pad_x: 10px
        \\  text_size: 14px
        \\  overflow: Hidden
        \\  white_space: NoWrap
        \\}
        \\view FixedPaletteApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 12px, role: Main) {
        \\    Button(id: "open-cmd", label: "Open Palette", data_hull_open_target: "cmd-palette")
        \\    Dialog(
        \\      id: "cmd-palette",
        \\      behavior: "focus_trap dismiss_layer command",
        \\      data_state: "closed",
        \\      data_ui: "UiCommandPalette",
        \\      label: "Site command palette",
        \\      role: Dialog,
        \\      style: CommandDialogStyle,
        \\    ) {
        \\      Stack(dir: Col, gap: 8px) {
        \\        Input(id: "cmd-search", label: "Filter commands", min_w: 0px, h: 38px)
        \\        Stack(dir: Col, gap: 4px, role: Listbox, overflow: Auto) {
        \\          Button(
        \\            id: "cmd-item-long",
        \\            label: "Jump to Distributed Telemetry & Real-Time Signal Diagnostics Dashboard",
        \\            role: Option,
        \\            style: CommandItemStyle,
        \\          )
        \\        }
        \\      }
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, fixed_cmd_src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var rep = try rp.proveResponsive(gpa, fixed_cmd_src, &unit);
    defer rep.deinit(gpa);

    try std.testing.expect(rep.ok());
    try std.testing.expectEqual(@as(u32, 0), rep.totalViolations());
    const mob = rep.byName("mobile").?;
    try std.testing.expectEqual(@as(u32, 0), mob.overlay_overflow_count);
    try std.testing.expectEqual(@as(u32, 0), mob.overlay_tap_count);
    try std.testing.expectEqual(@as(u32, 0), mob.focus_clip_count);
}

test "focus clip proof 4: E_LAYOUT_FOCUS_CLIP catches button inside overflow: Hidden pad: 0px and passes with pad: 4px" {
    const gpa = std.testing.allocator;
    const clipped_src =
        \\style ClipBox { overflow: Hidden pad: 0px }
        \\style ClipXBox { overflow_x: Hidden pad_x: 1px pad_y: 8px }
        \\style ClipYBox { overflow_y: Hidden pad_x: 8px pad_y: 0px }
        \\view FocusClipBadApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 12px, role: Main) {
        \\    Stack(id: "clip-both", style: ClipBox) {
        \\      Button(id: "btn-clipped", label: "Submit")
        \\      Textarea(id: "ta-clipped", label: "Notes")
        \\      Select(id: "sel-clipped", label: "Region")
        \\      A(id: "a-clipped", label: "Docs")
        \\    }
        \\    Stack(id: "clip-x", style: ClipXBox) {
        \\      Input(id: "inp-clipped", label: "Email")
        \\    }
        \\    Stack(id: "clip-y", style: ClipYBox) {
        \\      Stack(id: "focusable-row", tabindex: "0", min_h: 36px) { Text(value: "Focusable row") }
        \\    }
        \\  }
        \\}
    ;
    var u_bad = try syntax.parseUnit(gpa, clipped_src);
    defer u_bad.deinit(gpa);
    var r_bad = try rp.proveResponsive(gpa, clipped_src, &u_bad);
    defer r_bad.deinit(gpa);

    try std.testing.expect(!r_bad.ok());
    const mob = r_bad.byName("mobile").?;
    try std.testing.expectEqual(@as(u32, 6), mob.focus_clip_count);
    try std.testing.expect(hasDiag(r_bad.diagnostics.items, "mobile", .focus_clip, "btn-clipped"));
    try std.testing.expect(hasDiag(r_bad.diagnostics.items, "mobile", .focus_clip, "ta-clipped"));
    try std.testing.expect(hasDiag(r_bad.diagnostics.items, "mobile", .focus_clip, "sel-clipped"));
    try std.testing.expect(hasDiag(r_bad.diagnostics.items, "mobile", .focus_clip, "a-clipped"));
    try std.testing.expect(hasDiag(r_bad.diagnostics.items, "mobile", .focus_clip, "inp-clipped"));
    try std.testing.expect(hasDiag(r_bad.diagnostics.items, "mobile", .focus_clip, "focusable-row"));
    try std.testing.expectEqualStrings("E_LAYOUT_FOCUS_CLIP", rp.DiagnosticCode.focus_clip.asStr());
    for (r_bad.diagnostics.items) |d| {
        if (d.code == .focus_clip) try std.testing.expectEqualStrings(lc.FOCUS_CLIP_TIP, d.tip);
    }

    const padded_src =
        \\style SafeClipBox { overflow: Hidden pad: 4px }
        \\style SafeClipXBox { overflow_x: Hidden pad_x: 4px pad_y: 0px }
        \\view FocusClipGoodApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 12px, role: Main) {
        \\    Stack(id: "safe-both", style: SafeClipBox) {
        \\      Button(id: "btn-safe", label: "Submit")
        \\    }
        \\    Stack(id: "safe-x", style: SafeClipXBox) {
        \\      Input(id: "inp-safe", label: "Email")
        \\    }
        \\  }
        \\}
    ;
    var u_good = try syntax.parseUnit(gpa, padded_src);
    defer u_good.deinit(gpa);
    var r_good = try rp.proveResponsive(gpa, padded_src, &u_good);
    defer r_good.deinit(gpa);

    try std.testing.expect(r_good.ok());
    try std.testing.expectEqual(@as(u32, 0), r_good.totalViolations());
}

test "focus & overlay proof 5: valid non-clipping cards, padded overflow cards, and existing fixtures have 0 false positives" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const valid_cards_src =
        \\style CardSurface { bg: #ffffff border: 1px Solid #e4e4e7 radius: 8px pad: 16px }
        \\style RoundedMediaCard { overflow: Hidden radius: 8px pad: 0px }
        \\style TableShell { overflow: Hidden radius: 8px pad: 0px }
        \\style TableRow { pad_x: 16px pad_y: 12px }
        \\style SafeSheet { pos: Fixed right: 16px left: Auto w: 92vw max_w: 400px pad: 16px overflow: Auto }
        \\view ValidCardsApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 12px, role: Main) {
        \\    Section(id: "plain-card", style: CardSurface) {
        \\      Button(id: "card-btn", label: "Action")
        \\    }
        \\    Section(id: "static-clipped-card", style: RoundedMediaCard) {
        \\      Text(id: "static-txt", value: "Pure static display card")
        \\      Progress(id: "prog", label: "Upload", aria_valuenow: "60")
        \\    }
        \\    Section(id: "table-card", style: TableShell) {
        \\      Stack(id: "table-row", style: TableRow) {
        \\        Button(id: "row-btn", label: "Inspect")
        \\      }
        \\    }
        \\    Stack(id: "scroll-strip", overflow: Auto, pad: 0px) {
        \\      Button(id: "scroll-btn", label: "Scrollable Action")
        \\    }
        \\    Dialog(id: "right-sheet", data_state: "closed", data_ui: "UiSheet", label: "Details", style: SafeSheet) {
        \\      Button(id: "sheet-close", label: "Close", h: 40px)
        \\    }
        \\  }
        \\}
    ;
    var u_cards = try syntax.parseUnit(gpa, valid_cards_src);
    defer u_cards.deinit(gpa);
    var r_cards = try rp.proveResponsive(gpa, valid_cards_src, &u_cards);
    defer r_cards.deinit(gpa);
    try std.testing.expect(r_cards.ok());
    try std.testing.expectEqual(@as(u32, 0), r_cards.totalViolations());

    // Existing clean fixture must remain 100% green with zero false focus-clip or overlay violations
    const counter_src = try source_link.loadLinkedSource(io, gpa, "tests/fixtures/counter.hull");
    defer gpa.free(counter_src);
    var u_ctr = try syntax.parseUnit(gpa, counter_src);
    defer u_ctr.deinit(gpa);
    var r_ctr = try rp.proveResponsive(gpa, counter_src, &u_ctr);
    defer r_ctr.deinit(gpa);
    try std.testing.expect(r_ctr.ok());
    try std.testing.expectEqual(@as(u32, 0), r_ctr.totalViolations());
}
