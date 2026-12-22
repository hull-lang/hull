//! Unit tests for agentic feedback, Levenshtein "did you mean" + auto-fix patches,
//! and zero-empty-tip / valid-span / valid-fix self-consistency across `hull-verify`.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, and `root.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const root = @import("root.zig");

fn assertAllDiagsWellFormed(src: []const u8, diags: []const syntax.ast.Diagnostic) !void {
    for (diags) |d| {
        try std.testing.expect(d.code.len > 0);
        try std.testing.expect(d.message.len > 0);
        try std.testing.expect(d.tip.len > 0);
        try std.testing.expect(d.byte_start <= d.byte_end and d.byte_end <= src.len);
        try std.testing.expect(d.line >= 1 and d.col >= 1);
        if (d.fix) |f| {
            try std.testing.expect(f.start_byte <= f.end_byte and f.end_byte <= src.len);
        }
    }
}

fn expectTypoAutoFix(
    gpa: std.mem.Allocator,
    broken_src: []const u8,
    expected_code: []const u8,
    expected_tip_needle: []const u8,
) !void {
    var unit_broken = try syntax.parseUnit(gpa, broken_src);
    defer unit_broken.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit_broken.parse.diagnostics.items.len);

    var r1 = try root.verify(gpa, broken_src, &unit_broken);
    defer r1.deinit(gpa);
    try assertAllDiagsWellFormed(broken_src, r1.diagnostics.items);

    var matched = false;
    for (r1.diagnostics.items) |d| {
        if (std.mem.eql(u8, d.code, expected_code)) {
            try std.testing.expect(std.mem.indexOf(u8, d.tip, expected_tip_needle) != null);
            try std.testing.expect(d.fix != null);
            matched = true;
        }
    }
    try std.testing.expect(matched);

    const fixed = try syntax.applyFixes(gpa, broken_src, r1.diagnostics.items);
    defer gpa.free(fixed);

    var u_fixed = try syntax.parseUnit(gpa, fixed);
    defer u_fixed.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), u_fixed.parse.diagnostics.items.len);

    var r_fixed = try root.verify(gpa, fixed, &u_fixed);
    defer r_fixed.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r_fixed.diagnostics.items.len);
}

test "Levenshtein did-you-mean + one-shot auto-fix on unknown action handlers, columns, and theme tokens" {
    const gpa = std.testing.allocator;

    // 1. Unknown action handler (`incremnt` -> `increment`)
    try expectTypoAutoFix(
        gpa,
        \\hull Counter { count: u32 }
        \\action increment(c: mut Counter) effects pure { c.count += 1 }
        \\view App(c: Counter) { @dom Stack(role: Main) { Button(on_click: incremnt, label: "Inc") } }
        \\route "/" { view: App }
        ,
        "E_UNKNOWN_ACTION",
        "Did you mean `increment`?",
    );

    // 2. Unknown column name (`cuont` -> `count`)
    try expectTypoAutoFix(
        gpa,
        \\hull Counter { count: u32 }
        \\action increment(c: mut Counter) effects pure { c.cuont += 1 }
        \\view App(c: Counter) { @dom Stack(role: Main) { Button(action: increment, label: "Inc") } }
        \\route "/" { view: App }
        ,
        "E_UNKNOWN_COLUMN",
        "Did you mean `count`?",
    );

    // 3. Unknown theme token in style (`Ui.primry` -> `Ui.primary`)
    try expectTypoAutoFix(
        gpa,
        \\theme Ui { bg: #ffffff, fg: #09090b, primary: #1e3a8a, primary_fg: #ffffff }
        \\style Badge uses Ui { bg: Ui.primry, fg: Ui.primary_fg }
        \\view App() uses Ui { @dom Stack(role: Main, style: Badge) { Text(value: "Ok") } }
        \\route "/" { view: App }
        ,
        "E_UNKNOWN_THEME_TOKEN",
        "Did you mean `Ui.primary`?",
    );

    // 4. Unknown theme token in @canvas Canvas (`Ui.surfac` -> `Ui.surface`)
    try expectTypoAutoFix(
        gpa,
        \\theme Ui { surface: #fafafa, primary: #1e3a8a }
        \\hull Series[8, ring] { val: [8]f32 }
        \\view Chart(s: Series) uses Ui { @dom Stack(role: Main) { @canvas Canvas(label: "Chart", role: Img, bg: Ui.surfac) { Path(data: s.val, stroke: Ui.primary) } } }
        \\route "/" { view: Chart }
        ,
        "E_GPU_UNKNOWN_TOKEN",
        "Did you mean `Ui.surface`?",
    );
}

test "Levenshtein did-you-mean + one-shot auto-fix on unknown tables, machines, events, styles, ARIA refs, routes, and @budget keys" {
    const gpa = std.testing.allocator;

    // 1. Unknown table in `query` (`Taks` -> `Tasks`)
    try expectTypoAutoFix(
        gpa,
        \\hull Tasks[16] { done: [16]u8 }
        \\wire Api { get list "/api/tasks" -> Tasks }
        \\query AllTasks from Api.list -> Taks { key_by: id }
        \\view App(t: Tasks) { @dom Stack(role: Main) { Text(value: t.count) } }
        \\route "/" { preload: AllTasks, view: App }
        ,
        "E_QUERY_UNKNOWN_TARGET",
        "Did you mean `Tasks`?",
    );

    // 2. Unknown table in `action` parameter (`Cuonter` -> `Counter`)
    try expectTypoAutoFix(
        gpa,
        \\hull Counter { count: u32 }
        \\action inc(c: mut Cuonter) effects pure { c.count += 1 }
        \\view App(c: Counter) { @dom Stack(role: Main) { Button(action: inc, label: "Inc") } }
        \\route "/" { view: App }
        ,
        "E_UNKNOWN_TABLE",
        "Did you mean `Counter`?",
    );

    // 3. Unknown machine name + unknown event in `data_hull_send` (`DialogStat:OPNE` -> `DialogState:OPEN`)
    try expectTypoAutoFix(
        gpa,
        \\machine DialogState {
        \\  initial: Closed
        \\  state Closed { on OPEN -> Open }
        \\  state Open { on CLOSE -> Closed }
        \\}
        \\view App() { @dom Stack(role: Main) { Button(data_hull_send: "DialogState:OPNE", label: "Open") } }
        \\route "/" { view: App }
        ,
        "E_UNKNOWN_MACHINE_EVENT",
        "Did you mean `OPEN`?",
    );
    try expectTypoAutoFix(
        gpa,
        \\machine DialogState {
        \\  initial: Closed
        \\  state Closed { on OPEN -> Open }
        \\  state Open { on CLOSE -> Closed }
        \\}
        \\view App() { @dom Stack(role: Main) { Button(data_hull_send: "DialogStat:OPEN", label: "Open") } }
        \\route "/" { view: App }
        ,
        "E_UNKNOWN_MACHINE",
        "Did you mean `DialogState`?",
    );

    // 4. Machine `initial:` and transition target state typos (`Closd` -> `Closed`, `Oepn` -> `Open`)
    try expectTypoAutoFix(
        gpa,
        \\machine Flow {
        \\  initial: Closd
        \\  state Closed { on OPEN -> Oepn }
        \\  state Open { on CLOSE -> Closed }
        \\}
        ,
        "E_MACHINE_UNKNOWN_STATE",
        "Did you mean `Open`?",
    );

    // 5. Unknown style (`CardStyl` -> `CardStyle`), ARIA ref (`pnael-1` -> `panel-1`), route view (`HomPage` -> `HomePage`)
    try expectTypoAutoFix(
        gpa,
        \\style CardStyle { gap: 8px }
        \\view HomePage() {
        \\  @dom Stack(role: Main, style: CardStyl) {
        \\    Button(aria_controls: "pnael-1", label: "Toggle")
        \\    Section(id: "panel-1", label: "Panel") { Text(value: "Body") }
        \\  }
        \\}
        \\route "/" { view: HomPage }
        ,
        "E_UNKNOWN_STYLE",
        "Did you mean `CardStyle`?",
    );

    // 6. Unknown @budget key (`hull_byte` -> `hull_bytes`)
    try expectTypoAutoFix(
        gpa,
        \\@budget(hull_byte: 4096)
        \\hull S[4] { x: [4]u32 }
        ,
        "E_BUDGET_INVALID",
        "Did you mean `hull_bytes`?",
    );
}

test "ambiguous Levenshtein tie emits did-you-mean tip WITHOUT unsafe auto-fix" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Counter { item_a: u32, item_b: u32 }
        \\action bump(c: mut Counter) effects pure { c.item_c += 1 }
    ;
    var u = try syntax.parseUnit(gpa, src);
    defer u.deinit(gpa);
    var r = try root.verify(gpa, src, &u);
    defer r.deinit(gpa);
    try assertAllDiagsWellFormed(src, r.diagnostics.items);

    var saw = false;
    for (r.diagnostics.items) |d| {
        if (std.mem.eql(u8, d.code, "E_UNKNOWN_COLUMN")) {
            try std.testing.expect(std.mem.indexOf(u8, d.tip, "Did you mean") != null);
            try std.testing.expect(d.fix == null); // tie between item_a and item_b!
            saw = true;
        }
    }
    try std.testing.expect(saw);
}

test "zero-empty-tip & valid-span self-consistency audit across all verifier passes" {
    const gpa = std.testing.allocator;
    const corpus = [_][]const u8{
        // Multi-fault program covering Passes 1-17
        \\@budget(hull_bytes: 32, tables: 1, bogus_key: 2)
        \\budget { hull_bytes: 16B }
        \\theme BadT { bg: #ffffff, fg: #a1a1aa, text_xs: 10px }
        \\spec Narrow { capability c when chrome >= 200 }
        \\hitch Host { op ping(f: consume Frame) -> Result(unit, Err) requires response_header("Cross-Origin-Opener-Policy", "same-origin") }
        \\machine Broken {
        \\  initial: Ghost
        \\  @never(A, TRIP -> Dead)
        \\  state A { on TRIP -> Dead, on TRIP -> A, on BAD -> Nowhere }
        \\  state Dead {}
        \\  state Orphan { on BACK -> A }
        \\}
        \\hull BadRing[10, ring] { speed: [10]f32 @unit(Knots), dist: [10]f32 @unit(Meters), raw_txt: Untrusted(Arena(64)) }
        \\hull BadCrdt[8, ring] @crdt(lww) { x: u32, y: u32, invariant x + y == 10 }
        \\style BadStyle uses BadT { transition: width 120ms, bg: #ff0000, w: 480px, display: Grid, dir: Row, h: 0px, cursor: Pointer, outline: None }
        \\action bad_act(b: mut BadRing) optimistic effects pure {
        \\  let fr = VideoFrame(0)
        \\  let mix = b.speed[0] + b.dist[0]
        \\  let d = b.speed[0] / 0
        \\  if true { while true { b.sped[0] = 1.0 } }
        \\  emit Host.ping(fr)
        \\  return
        \\  let dead = 1
        \\}
        \\view BadView(b: BadRing) uses BadT {
        \\  @boundary(on_err: ErrV)
        \\  @dom Stack(dir: Col, role: Main, style: BadStyl) {
        \\    Heading(level: 1, label: "H1")
        \\    Heading(level: 3, label: "H3")
        \\    Text(id: "dup", html: b.raw_txt[0..8], label: "A", label: "B")
        \\    Text(id: "dup", value: BadT.missng)
        \\    Button(action: bad_ac, aria_controls: "missing-id", role: Link)
        \\    Button(label: "Dead") { Link(href: "javascript:alert(1)", label: "Xss") }
        \\    Img(src: "/a.png")
        \\    Input(placeholder: "No label")
        \\  }
        \\}
        \\route "/bad" { preload: MissingQ, view: MissingView }
        ,
        // Truncated / malformed response_header edge case (verifies clamped spans)
        \\hitch H { op broken(x: u32) -> unit requires response_header(123, 456) }
        ,
    };

    var total_diags: usize = 0;
    for (corpus) |src| {
        var u = try syntax.parseUnit(gpa, src);
        defer u.deinit(gpa);
        var r = try root.verify(gpa, src, &u);
        defer r.deinit(gpa);
        try assertAllDiagsWellFormed(src, r.diagnostics.items);
        total_diags += r.diagnostics.items.len;
    }
    try std.testing.expect(total_diags >= 25);
}

test "W_BOOL_STATE_SOUP warns on multi-row hull tables with >= 3 bool columns and allows Cap==1, <= 2 bools, or enums" {
    const gpa = std.testing.allocator;

    const bad_cases = [_][]const u8{
        \\hull Units[64] {
        \\  hp: f32
        \\  alive: bool
        \\  stunned: bool
        \\  burning: bool
        \\}
        ,
        \\hull Actors[16] {
        \\  alive: [16]bool
        \\  jumping: [16]bool
        \\  invulnerable: [16]bool
        \\  grounded: [16]bool
        \\}
        ,
    };
    for (bad_cases) |src| {
        var u = try syntax.parseUnit(gpa, src);
        defer u.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), u.parse.diagnostics.items.len);

        var r = try root.verify(gpa, src, &u);
        defer r.deinit(gpa);
        try assertAllDiagsWellFormed(src, r.diagnostics.items);
        try std.testing.expect(r.hasCode("W_BOOL_STATE_SOUP"));
        var found = false;
        for (r.diagnostics.items) |d| {
            if (std.mem.eql(u8, d.code, "W_BOOL_STATE_SOUP")) {
                try std.testing.expect(d.isWarning());
                try std.testing.expect(std.mem.indexOf(u8, d.tip, "enum") != null);
                try std.testing.expect(std.mem.indexOf(u8, d.tip, "match") != null);
                found = true;
            }
        }
        try std.testing.expect(found);

        var r_off = try root.verifyWithOptions(gpa, src, &u, .{ .strict_lint = false });
        defer r_off.deinit(gpa);
        try std.testing.expect(!r_off.hasCode("W_BOOL_STATE_SOUP"));
    }

    const clean_cases = [_][]const u8{
        // Single-row config table (default Cap == 1) with 4 bool flags -> allowed
        \\hull Settings {
        \\  muted: bool
        \\  vsync: bool
        \\  fullscreen: bool
        \\  debug_hud: bool
        \\}
        ,
        // Explicit Cap == 1 config table with 3 bool flags -> allowed
        \\hull Config[1] {
        \\  a: bool
        \\  b: bool
        \\  c: bool
        \\}
        ,
        // Multi-row table with 2 bool columns + derived bool -> allowed
        \\hull Entities[32] {
        \\  alive: bool
        \\  visible: bool
        \\  derived any_alive: bool = false
        \\}
        ,
        // Multi-row table using explicit enum state instead of bool flags -> allowed
        \\enum UnitState { Idle, Moving, Stunned, Dead }
        \\hull Units[64] {
        \\  hp: f32
        \\  state: UnitState
        \\  alive: bool
        \\}
        ,
    };
    for (clean_cases) |src| {
        var u = try syntax.parseUnit(gpa, src);
        defer u.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), u.parse.diagnostics.items.len);
        var r = try root.verify(gpa, src, &u);
        defer r.deinit(gpa);
        try std.testing.expect(!r.hasCode("W_BOOL_STATE_SOUP"));
        try std.testing.expectEqual(@as(usize, 0), r.diagnostics.items.len);
    }
}
