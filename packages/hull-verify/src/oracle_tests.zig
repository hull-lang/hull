//! Negative diagnostic oracle tests for `hull-verify`.

const std = @import("std");
const syntax = @import("hull_syntax");
const root = @import("root.zig");

fn expectVerifyCode(gpa: std.mem.Allocator, src: []const u8, expected_code: []const u8) !root.VerifyReport {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var report = try root.verify(gpa, src, &unit);
    errdefer report.deinit(gpa);
    try std.testing.expect(report.hasCode(expected_code));
    return report;
}

test "negative oracle 1: E_RING_NOT_POW2 on non-power-of-2 ring capacity" {
    const gpa = std.testing.allocator;
    const src =
        \\hull BadRing[1000, ring] {
        \\  code: [1000]u16
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_RING_NOT_POW2");
    defer report.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, report.diagnostics.items[0].counterexample, "1000") != null);
}

test "negative oracle 2: E_BUDGET_EXCEEDED with exact counterexample bytes" {
    const gpa = std.testing.allocator;
    const src =
        \\budget {
        \\  hull_bytes: 32B
        \\}
        \\hull Big[64] {
        \\  vals: [64]u32
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_BUDGET_EXCEEDED");
    defer report.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, report.diagnostics.items[0].counterexample, "32B") != null);
    try std.testing.expect(report.total_hull_bytes > 32);
}

test "negative oracle 3: E_UNBOUNDED_DOM_FANOUT with tip and working auto-fix" {
    const gpa = std.testing.allocator;
    const src =
        \\budget {
        \\  max_dom_nodes: 32
        \\  hull_bytes: 64KB
        \\}
        \\hull Rows[512] {
        \\  val: [512]u32
        \\}
        \\view List(rows: Rows) {
        \\  @dom Stack(dir: Col, role: Main) {
        \\    each row in rows {
        \\      Text(label: "Item", role: Status, value: rows.val[row.slot])
        \\    }
        \\  }
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_UNBOUNDED_DOM_FANOUT");
    defer report.deinit(gpa);

    const diag = report.diagnostics.items[0];
    try std.testing.expect(diag.tip.len > 0);
    try std.testing.expect(diag.fix != null);

    // Apply auto-fix and verify repaired source now passes with 0 errors!
    const fixed = try syntax.applyFixes(gpa, src, report.diagnostics.items);
    defer gpa.free(fixed);

    var unit2 = try syntax.parseUnit(gpa, fixed);
    defer unit2.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit2.parse.diagnostics.items.len);

    var report2 = try root.verify(gpa, fixed, &unit2);
    defer report2.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), report2.diagnostics.items.len);
}

test "negative oracle 4: E_UNIT_MISMATCH on mixed Px + Ms" {
    const gpa = std.testing.allocator;
    const src =
        \\hull S {
        \\  x: u32
        \\}
        \\action bad(s: mut S) effects pure {
        \\  let nope = 12px + 150ms
        \\  s.x = 1
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_UNIT_MISMATCH");
    defer report.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, report.diagnostics.items[0].counterexample, "Px") != null);
    try std.testing.expect(std.mem.indexOf(u8, report.diagnostics.items[0].counterexample, "Ms") != null);
}

test "negative oracle 5: E_TAINT_UNESCAPED when Untrusted flows to html:/href:" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Posts[16] {
        \\  body: Untrusted(Arena(1024))
        \\}
        \\view PostView(posts: Posts) {
        \\  @dom Stack(dir: Col, role: Main) {
        \\    Text(html: posts.body[0..16], label: "Post")
        \\    Link(href: posts.body[0..16], label: "Open")
        \\  }
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_TAINT_UNESCAPED");
    defer report.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), report.diagnostics.items.len);

    // Escaped flow passes cleanly
    const safe_src =
        \\hull Posts[16] {
        \\  body: Untrusted(Arena(1024))
        \\}
        \\view PostView(posts: Posts) {
        \\  @dom Stack(dir: Col, role: Main) {
        \\    Text(html: escape(posts.body[0..16]), label: "Post")
        \\  }
        \\}
    ;
    var safe_unit = try syntax.parseUnit(gpa, safe_src);
    defer safe_unit.deinit(gpa);
    var safe_rep = try root.verify(gpa, safe_src, &safe_unit);
    defer safe_rep.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), safe_rep.diagnostics.items.len);
}

test "negative oracle 6: E_PURE_EMIT on emit inside effects pure" {
    const gpa = std.testing.allocator;
    const src =
        \\hitch Log {
        \\  op write(code: u16) -> unit
        \\}
        \\hull C {
        \\  v: i32
        \\}
        \\action bad(c: mut C) effects pure {
        \\  c.v += 1
        \\  emit Log.write(1)
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_PURE_EMIT");
    defer report.deinit(gpa);
}

test "negative oracle 7: E_MISSING_ON_ERR on Result-returning hitch op without on_err:" {
    const gpa = std.testing.allocator;
    const src =
        \\enum IoErr {
        \\  DiskFull
        \\}
        \\hitch Storage {
        \\  op save(rev: u32) -> Result(unit, IoErr)
        \\}
        \\hull Doc {
        \\  dirty: u8
        \\}
        \\action save_doc(d: mut Doc) effects Storage.save {
        \\  d.dirty = 0
        \\  emit Storage.save(d.state_rev)
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_MISSING_ON_ERR");
    defer report.deinit(gpa);
}

test "negative oracle 8: E_ASYNC_RACE on @after / @debounce without @latest or @serial" {
    const gpa = std.testing.allocator;
    const src =
        \\hitch Net {
        \\  op sync(rev: u32) -> unit
        \\}
        \\hull Doc {
        \\  dirty: u8
        \\}
        \\action flush_later(d: mut Doc) effects Net.sync @debounce(150ms) {
        \\  emit Net.sync(d.state_rev)
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_ASYNC_RACE");
    defer report.deinit(gpa);
}

test "negative oracle 9: E_RAW_STYLE_TOKEN on raw #hex and raw px (with raw(...) escape hatch)" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  bg: #ffffff
        \\  gap_sm: 8px
        \\}
        \\style CardStyle uses Ui {
        \\  bg: #ff0000
        \\  gap: 13px
        \\}
        \\hull S {
        \\  x: u8
        \\}
        \\view App(s: S) uses Ui {
        \\  @dom Stack(dir: Col, gap: 15px, pad: raw(7px), role: Main) {
        \\    Text(label: "Hi", value: s.x)
        \\  }
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_RAW_STYLE_TOKEN");
    defer report.deinit(gpa);
    // 3 violations: #ff0000, 13px in style, 15px in view; raw(7px) is allowed!
    try std.testing.expectEqual(@as(usize, 3), report.diagnostics.items.len);
}

test "negative oracle 10: E_NON_EXHAUSTIVE_MATCH on style match missing enum variant" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  bg: #ffffff
        \\  danger: #ef4444
        \\  primary: #18181b
        \\}
        \\enum Tone {
        \\  Danger
        \\  Ghost
        \\  Primary
        \\}
        \\style BadgeStyle(tone: Tone) uses Ui {
        \\  match tone {
        \\    Tone.Danger => {
        \\      bg: Ui.danger
        \\    }
        \\    Tone.Primary => {
        \\      bg: Ui.primary
        \\    }
        \\  }
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_NON_EXHAUSTIVE_MATCH");
    defer report.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, report.diagnostics.items[0].counterexample, "Tone.Ghost") != null);
}

test "negative oracle 11: E_A11Y_MISSING on Button missing label:" {
    const gpa = std.testing.allocator;
    const src =
        \\hull C {
        \\  v: i32
        \\}
        \\action inc(c: mut C) effects pure {
        \\  c.v += 1
        \\}
        \\view App(c: C) {
        \\  @dom Stack(dir: Row, role: Main) {
        \\    Button(action: inc)
        \\  }
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_A11Y_MISSING");
    defer report.deinit(gpa);
}

test "negative oracle 12: E_PROP_DUPLICATE on duplicate named prop in view element" {
    const gpa = std.testing.allocator;
    const src =
        \\hull C {
        \\  v: i32
        \\}
        \\action inc(c: mut C) effects pure {
        \\  c.v += 1
        \\}
        \\view App(c: C) {
        \\  @dom Stack(dir: Row, role: Main) {
        \\    Button(action: inc, label: "One", label: "Two")
        \\  }
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_PROP_DUPLICATE");
    defer report.deinit(gpa);
}

test "negative oracle 13: E_PLATFORM_UNSUPPORTED with safari == 18 counterexample" {
    const gpa = std.testing.allocator;
    const src =
        \\spec WebGpuOnly {
        \\  capability webgpu_only
        \\    when chrome >= 94 or safari >= 26 or firefox >= 51
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_PLATFORM_UNSUPPORTED");
    defer report.deinit(gpa);
    try std.testing.expectEqualStrings("safari == 18", report.diagnostics.items[0].counterexample);
}

test "negative oracle 14: E_RESOURCE_LEAK on consume without ensures released" {
    const gpa = std.testing.allocator;
    const src =
        \\spec GpuSpec {
        \\  hitch Dev(Frame) {
        \\    op drop_frame(frame: consume Frame) -> unit
        \\  }
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_RESOURCE_LEAK");
    defer report.deinit(gpa);
}

test "negative oracle 15: E_HEADER_PRECONDITION on incomplete COOP/COEP headers" {
    const gpa = std.testing.allocator;
    const src =
        \\spec SharedMem {
        \\  hitch Sab(Buf) {
        \\    op alloc(bytes: Bytes) -> Buf
        \\      requires response_header("Cross-Origin-Opener-Policy", "same-origin")
        \\  }
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_HEADER_PRECONDITION");
    defer report.deinit(gpa);
}

test "negative oracle 16: transitive let taint propagation into html:" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Notes[16] {
        \\  raw_md: Untrusted(Arena(512))
        \\}
        \\view NoteView(notes: Notes) {
        \\  @dom Stack(dir: Col, role: Main) {
        \\    let snippet = notes.raw_md[0..16]
        \\    Text(html: snippet, label: "Preview")
        \\  }
        \\}
    ;
    var report = try expectVerifyCode(gpa, src, "E_TAINT_UNESCAPED");
    defer report.deinit(gpa);
}
