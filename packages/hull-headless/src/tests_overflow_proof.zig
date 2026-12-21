//! Focused 375px mobile horizontal overflow proof tests:
//! - Test A: 82-char `nowrap` Badge overflows 375px with exact `viewport_overflow > 0`
//! - Test B: Long `Pre` code block fails without `overflow_x: Auto`, passes with it
//! - Test C: Non-wrapping `Row` of 6 wide buttons fails at 375px, passes with `wrap: Wrap` or `overflow_x: Auto`

const std = @import("std");
const syntax = @import("hull_syntax");
const rp = @import("responsive_proof.zig");

test "overflow proof A: 82-char nowrap Badge fails responsive_proof at 375px with viewport_overflow > 0" {
    const gpa = std.testing.allocator;
    const badge_src =
        \\style PillStyle {
        \\  border: 1px Solid #e4e4e7
        \\  pad_x: 10px
        \\  text_size: 12px
        \\  white_space: NoWrap
        \\}
        \\view LongBadgeApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 8px, role: Main) {
        \\    Badge(
        \\      id: "hero-badge-82",
        \\      label: "Zero-overhead SoA slab verification with deterministic 375px mobile overflow proof",
        \\      style: PillStyle,
        \\    )
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, badge_src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var rep = try rp.proveResponsive(gpa, badge_src, &unit);
    defer rep.deinit(gpa);

    try std.testing.expect(!rep.ok());
    const mob = rep.byName("mobile").?;
    try std.testing.expect(mob.overflow_count > 0);
    try std.testing.expect(mob.viewport_overflow > 200.0);
    try std.testing.expectEqual(@as(u32, 0), rep.byName("desktop").?.overflow_count);

    var found = false;
    for (rep.diagnostics.items) |d| {
        if (d.code == .overflow and std.mem.eql(u8, d.viewport_name, "mobile") and std.mem.eql(u8, d.dom_id, "hero-badge-82")) {
            try std.testing.expect(std.mem.indexOf(u8, d.message, "overflow") != null);
            try std.testing.expect(std.mem.indexOf(u8, d.message, "Zero-overhead SoA") != null);
            found = true;
        }
    }
    try std.testing.expect(found);
}

test "overflow proof B: long Pre code block fails without overflow_x: Auto at 375px, passes with overflow_x: Auto" {
    const gpa = std.testing.allocator;
    const unclipped_src =
        \\view RawCodeApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 8px, role: Main) {
        \\    Pre(
        \\      id: "raw-pre",
        \\      pad_x: 12px,
        \\      value: "const report = proveResponsive(gpa, source, unit, .{ .mobile = 375, .tablet = 768, .desktop = 1280 });",
        \\    )
        \\  }
        \\}
    ;
    var u_bad = try syntax.parseUnit(gpa, unclipped_src);
    defer u_bad.deinit(gpa);
    var r_bad = try rp.proveResponsive(gpa, unclipped_src, &u_bad);
    defer r_bad.deinit(gpa);

    try std.testing.expect(!r_bad.ok());
    const bad_mob = r_bad.byName("mobile").?;
    try std.testing.expect(bad_mob.overflow_count > 0);
    try std.testing.expect(bad_mob.viewport_overflow > 200.0);
    try std.testing.expectEqualStrings("raw-pre", r_bad.diagnostics.items[0].dom_id);

    // Passing case 1: overflow_x: Auto directly on Pre
    const self_scroll_src =
        \\view ScrollPreApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 8px, role: Main) {
        \\    Pre(
        \\      id: "scroll-pre",
        \\      overflow_x: Auto,
        \\      pad_x: 12px,
        \\      value: "const report = proveResponsive(gpa, source, unit, .{ .mobile = 375, .tablet = 768, .desktop = 1280 });",
        \\    )
        \\  }
        \\}
    ;
    var u_self = try syntax.parseUnit(gpa, self_scroll_src);
    defer u_self.deinit(gpa);
    var r_self = try rp.proveResponsive(gpa, self_scroll_src, &u_self);
    defer r_self.deinit(gpa);
    try std.testing.expect(r_self.ok());
    try std.testing.expectEqual(@as(f32, 0.0), r_self.byName("mobile").?.viewport_overflow);

    // Passing case 2: ancestor container clips with overflow_x: Auto around Pre
    const ancestor_scroll_src =
        \\view AncestorScrollPreApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 8px, role: Main) {
        \\    Stack(id: "code-wrap", overflow_x: Auto) {
        \\      Pre(
        \\        id: "wrapped-pre",
        \\        pad_x: 12px,
        \\        value: "const report = proveResponsive(gpa, source, unit, .{ .mobile = 375, .tablet = 768, .desktop = 1280 });",
        \\      )
        \\    }
        \\  }
        \\}
    ;
    var u_anc = try syntax.parseUnit(gpa, ancestor_scroll_src);
    defer u_anc.deinit(gpa);
    var r_anc = try rp.proveResponsive(gpa, ancestor_scroll_src, &u_anc);
    defer r_anc.deinit(gpa);
    try std.testing.expect(r_anc.ok());
    try std.testing.expectEqual(@as(f32, 0.0), r_anc.byName("mobile").?.viewport_overflow);
}

test "overflow proof C: non-wrapping Row of 6 wide buttons fails at 375px, passes with wrap: Wrap or overflow_x: Auto" {
    const gpa = std.testing.allocator;
    const raw_row_src =
        \\view WideToolbarApp() {
        \\  @dom Stack(dir: Col, pad: 16px, role: Main) {
        \\    Stack(id: "toolbar", dir: Row, gap: 8px, role: Toolbar) {
        \\      Button(id: "b1", label: "Overview")
        \\      Button(id: "b2", label: "Analytics")
        \\      Button(id: "b3", label: "Components")
        \\      Button(id: "b4", label: "Telemetry")
        \\      Button(id: "b5", label: "Benchmarks")
        \\      Button(id: "b6", label: "Settings")
        \\    }
        \\  }
        \\}
    ;
    var u_bad = try syntax.parseUnit(gpa, raw_row_src);
    defer u_bad.deinit(gpa);
    var r_bad = try rp.proveResponsive(gpa, raw_row_src, &u_bad);
    defer r_bad.deinit(gpa);

    try std.testing.expect(!r_bad.ok());
    const bad_mob = r_bad.byName("mobile").?;
    try std.testing.expect(bad_mob.overflow_count > 0);
    try std.testing.expect(bad_mob.viewport_overflow > 100.0);
    try std.testing.expectEqual(@as(u32, 0), r_bad.byName("desktop").?.overflow_count);

    // Passing case 1: wrap: Wrap
    const wrap_row_src =
        \\view WrappedToolbarApp() {
        \\  @dom Stack(dir: Col, pad: 16px, role: Main) {
        \\    Stack(id: "toolbar", dir: Row, wrap: Wrap, gap: 8px, role: Toolbar) {
        \\      Button(id: "b1", label: "Overview")
        \\      Button(id: "b2", label: "Analytics")
        \\      Button(id: "b3", label: "Components")
        \\      Button(id: "b4", label: "Telemetry")
        \\      Button(id: "b5", label: "Benchmarks")
        \\      Button(id: "b6", label: "Settings")
        \\    }
        \\  }
        \\}
    ;
    var u_wrap = try syntax.parseUnit(gpa, wrap_row_src);
    defer u_wrap.deinit(gpa);
    var r_wrap = try rp.proveResponsive(gpa, wrap_row_src, &u_wrap);
    defer r_wrap.deinit(gpa);
    try std.testing.expect(r_wrap.ok());
    try std.testing.expectEqual(@as(f32, 0.0), r_wrap.byName("mobile").?.viewport_overflow);

    // Passing case 2: overflow_x: Auto
    const scroll_row_src =
        \\view ScrollToolbarApp() {
        \\  @dom Stack(dir: Col, pad: 16px, role: Main) {
        \\    Stack(id: "toolbar", dir: Row, overflow_x: Auto, gap: 8px, role: Toolbar) {
        \\      Button(id: "b1", label: "Overview")
        \\      Button(id: "b2", label: "Analytics")
        \\      Button(id: "b3", label: "Components")
        \\      Button(id: "b4", label: "Telemetry")
        \\      Button(id: "b5", label: "Benchmarks")
        \\      Button(id: "b6", label: "Settings")
        \\    }
        \\  }
        \\}
    ;
    var u_scroll = try syntax.parseUnit(gpa, scroll_row_src);
    defer u_scroll.deinit(gpa);
    var r_scroll = try rp.proveResponsive(gpa, scroll_row_src, &u_scroll);
    defer r_scroll.deinit(gpa);
    try std.testing.expect(r_scroll.ok());
    try std.testing.expectEqual(@as(f32, 0.0), r_scroll.byName("mobile").?.viewport_overflow);
}
