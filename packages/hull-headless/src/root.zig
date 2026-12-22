//! Ultra-fast zero-browser headless UI/DOM/Layout/A11y/SVG test & render package (`hull-headless`).
//! Pure native Zig: builds a flat-arena `HeadlessDom` from `slab_ir.IrModule`, solves Flexbox & Grid
//! bounding geometry, drives WCAG APG keyboard behaviors, serializes deterministic A11y+geometry JSON
//! and SVG visual snapshots, and runs multi-core parallel test suites via `std.Thread`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");

pub const style_resolve = @import("style_resolve.zig");
pub const dom_sim = @import("dom_sim.zig");
pub const interact = @import("interact.zig");
pub const layout_box = @import("layout_box.zig");
pub const layout_check = @import("layout_check.zig");
pub const a11y_tree = @import("a11y_tree.zig");
pub const svg_snap = @import("svg_snap.zig");
pub const source_link = @import("source_link.zig");
pub const parallel_runner = @import("parallel_runner.zig");
pub const responsive_proof = @import("responsive_proof.zig");

pub const Viewport = dom_sim.Viewport;
pub const BuildOptions = dom_sim.BuildOptions;
pub const Key = interact.Key;
pub const ResponsiveReport = responsive_proof.ResponsiveReport;
pub const BreakpointSpec = responsive_proof.BreakpointSpec;
pub const MultiViewportReport = responsive_proof.MultiViewportReport;

pub const HeadlessResult = struct {
    ir: ir_mod.IrModule,
    dom: dom_sim.HeadlessDom,
    audit: layout_box.LayoutAudit,

    pub fn deinit(self: *HeadlessResult, gpa: std.mem.Allocator) void {
        self.audit.deinit(gpa);
        self.dom.deinit(gpa);
        self.ir.deinit(gpa);
    }

    pub fn toA11yJsonAlloc(self: *const HeadlessResult, gpa: std.mem.Allocator) ![]u8 {
        return a11y_tree.toJsonAlloc(gpa, &self.dom, &self.audit);
    }

    pub fn toSvgAlloc(self: *const HeadlessResult, gpa: std.mem.Allocator) ![]u8 {
        return svg_snap.renderSvgAlloc(gpa, &self.dom, &self.audit);
    }
};

pub fn renderHeadless(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    viewport: Viewport,
) !HeadlessResult {
    return renderHeadlessWithOptions(gpa, source, unit, .{ .viewport = viewport });
}

pub fn renderHeadlessWithOptions(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    opts: BuildOptions,
) !HeadlessResult {
    var ir = try ir_mod.lower(gpa, source, unit);
    errdefer ir.deinit(gpa);

    var dom = try dom_sim.HeadlessDom.build(gpa, source, unit, &ir, opts);
    errdefer dom.deinit(gpa);

    var audit = try layout_box.solve(gpa, &dom);
    errdefer audit.deinit(gpa);

    return .{ .ir = ir, .dom = dom, .audit = audit };
}

pub fn renderSvg(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    viewport: Viewport,
) ![]u8 {
    var res = try renderHeadless(gpa, source, unit, viewport);
    defer res.deinit(gpa);
    return res.toSvgAlloc(gpa);
}

pub fn runParallelSuite(
    gpa: std.mem.Allocator,
    io: Io,
    paths: []const []const u8,
) !parallel_runner.SuiteReport {
    return parallel_runner.runSuite(gpa, io, paths, .{ .parallel = true });
}

pub fn proveResponsive(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
) !ResponsiveReport {
    return responsive_proof.proveResponsive(gpa, source, unit);
}

pub fn proveResponsiveTimed(
    io: Io,
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
) !ResponsiveReport {
    return responsive_proof.proveResponsiveTimed(io, gpa, source, unit);
}

pub fn proveViewports(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    specs: []const BreakpointSpec,
) !MultiViewportReport {
    return responsive_proof.proveViewports(gpa, source, unit, specs);
}

const FIXTURE_DS_SRC =
    \\theme Base { bg: #ffffff, fg: #09090b, border: #e4e4e7, primary: #18181b, primary_fg: #fafafa, dark { bg: #09090b, fg: #fafafa, border: #27272a, primary: #fafafa, primary_fg: #18181b } }
    \\hull DsState { open: bool }
    \\action close_dlg(s: mut DsState) effects pure { s.open = false }
    \\view DesignSystemFixture(s: DsState) uses Base {
    \\  @dom Stack(dir: Col, gap: 12px, pad: 16px, role: Main, label: "Design System") {
    \\    Button(id: "ds-open-dialog", data_hull_open_target: "ds-dialog", label: "Open Dialog")
    \\    Button(id: "ds-checkbox", role: Checkbox, aria_checked: "false", behavior: "selection", label: "Strict checks")
    \\    Button(id: "ds-switch", role: Switch, aria_checked: "false", behavior: "selection", label: "Live telemetry")
    \\    Slider(id: "ds-slider", role: Slider, label: "Concurrency", min: "0", max: "100", step: "5", value: "40")
    \\    Stack(dir: Row, role: TabList, behavior: "roving_focus", label: "Sections") {
    \\      Button(id: "ds-tabs-t0", role: Tab, aria_selected: "true", aria_controls: "ds-tabs-p0", data_hull_tab_panel: "ds-tabs-p0", tabindex: "0", label: "Overview")
    \\      Button(id: "ds-tabs-t1", role: Tab, aria_selected: "false", aria_controls: "ds-tabs-p1", data_hull_tab_panel: "ds-tabs-p1", tabindex: "-1", label: "Metrics")
    \\    }
    \\    Stack(id: "ds-tabs-p0", role: TabPanel, label: "Overview panel") { Text(value: "Overview content") }
    \\    Stack(id: "ds-tabs-p1", role: TabPanel, hidden: true, label: "Metrics panel") { Text(value: "Metrics content") }
    \\    Dialog(id: "ds-dialog", role: Dialog, open: false, hidden: true, on_close: close_dlg, behavior: "focus_trap dismiss_layer", label: "Edit Profile") {
    \\      Button(id: "ds-dialog-cancel", data_hull_close_target: "ds-dialog", label: "Cancel")
    \\      Button(id: "ds-dialog-save", data_hull_close_target: "ds-dialog", label: "Save")
    \\    }
    \\  }
    \\}
;

const FIXTURE_CC_SRC =
    \\theme Ops { bg: #ffffff, fg: #09090b, border: #e4e4e7, primary: #18181b, primary_fg: #fafafa, dark { bg: #09090b, fg: #fafafa, border: #27272a, primary: #fafafa, primary_fg: #18181b } }
    \\hull Metrics[64, ring] { x: [64]f32, y: [64]f32 }
    \\view CommandCenterFixture(m: Metrics) uses Ops {
    \\  @dom Stack(dir: Col, gap: 12px, pad: 16px, role: Main, label: "Command Center") {
    \\    Heading(label: "Operations Overview")
    \\    @canvas Canvas(label: "Telemetry Stream", role: Img, h: 320px, bg: Ops.bg, border: Ops.border) {
    \\      Line(source: m, x: x, y: y, stroke: Ops.primary)
    \\    }
    \\  }
    \\}
;

test "headless renders counter, task_board, design_system, and command_center cleanly" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const vp: Viewport = .{ .w = 1280, .h = 800 };

    const disk_files = [_][]const u8{ "tests/fixtures/counter.hull", "tests/fixtures/task_board.hull" };
    var sources: [4][]const u8 = .{ "", "", FIXTURE_DS_SRC, FIXTURE_CC_SRC };
    var owned: [2]?[]u8 = .{ null, null };
    defer for (owned) |o| if (o) |buf| gpa.free(buf);
    for (disk_files, 0..) |path, i| {
        owned[i] = try source_link.loadLinkedSource(io, gpa, path);
        sources[i] = owned[i].?;
    }

    for (sources) |src| {
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

        var ir = try ir_mod.lower(gpa, src, &unit);
        defer ir.deinit(gpa);

        const t0 = sys.nowMonotonic(io);
        var dom = try dom_sim.HeadlessDom.build(gpa, src, &unit, &ir, .{ .viewport = vp });
        defer dom.deinit(gpa);
        var audit = try layout_box.solve(gpa, &dom);
        defer audit.deinit(gpa);
        const render_us = sys.elapsedUs(io, t0);

        try std.testing.expect(dom.nodes.items.len > 0);
        try std.testing.expect(audit.visible_nodes > 0);
        try std.testing.expectEqual(@as(u32, 0), audit.zero_size_count);
        try std.testing.expect(audit.content_height > 0);
        // Native DOM build + Flexbox/Grid solve completes in microseconds/low ms
        // (allow headroom under parallel Debug CPU saturation; stay strict < 50ms in Release).
        const max_render_us: u64 = if (@import("builtin").mode == .Debug) 250_000 else 50_000;
        try std.testing.expect(render_us < max_render_us);
    }
}

test "headless keyboard simulation drives Dialog Escape + FocusTrap, Tabs ArrowRight, Checkbox/Switch Space, and Slider" {
    const gpa = std.testing.allocator;
    const src = FIXTURE_DS_SRC;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);

    var res = try renderHeadless(gpa, src, &unit, .{ .w = 1280, .h = 800 });
    defer res.deinit(gpa);

    // 1. Open Dialog via trigger click -> focus trapped inside -> Tab cycles inside -> Escape closes & restores focus
    const open_btn = res.dom.findById("ds-open-dialog").?;
    const dlg = res.dom.findById("ds-dialog").?;
    try std.testing.expect(res.dom.nodes.items[dlg].hidden);
    try res.dom.click(gpa, open_btn);
    try std.testing.expect(!res.dom.nodes.items[dlg].hidden and res.dom.nodes.items[dlg].open);
    try std.testing.expect(res.dom.focused_node != null and res.dom.isDescendant(dlg, res.dom.focused_node.?));

    try res.dom.keydown(gpa, .tab);
    try std.testing.expect(res.dom.isDescendant(dlg, res.dom.focused_node.?));

    try res.dom.keydown(gpa, .escape);
    try std.testing.expect(res.dom.nodes.items[dlg].hidden and !res.dom.nodes.items[dlg].open);
    try std.testing.expectEqual(@as(?u32, open_btn), res.dom.focused_node);

    // 2. Roving focus ArrowRight on Tabs updates aria-selected and tabpanel visibility
    const t0_id = res.dom.findById("ds-tabs-t0").?;
    const t1_id = res.dom.findById("ds-tabs-t1").?;
    const p0_id = res.dom.findById("ds-tabs-p0").?;
    const p1_id = res.dom.findById("ds-tabs-p1").?;
    try std.testing.expect(res.dom.focus(t0_id));
    try res.dom.keydown(gpa, .arrow_right);
    try std.testing.expectEqual(@as(?u32, t1_id), res.dom.focused_node);
    try std.testing.expectEqual(@as(?bool, false), res.dom.nodes.items[t0_id].selected);
    try std.testing.expectEqual(@as(?bool, true), res.dom.nodes.items[t1_id].selected);
    try std.testing.expect(res.dom.nodes.items[p0_id].hidden and !res.dom.nodes.items[p1_id].hidden);

    // 3. Space toggles Checkbox and Switch
    const cb = res.dom.findById("ds-checkbox").?;
    const sw = res.dom.findById("ds-switch").?;
    try std.testing.expectEqual(@as(?bool, false), res.dom.nodes.items[cb].checked);
    try std.testing.expect(res.dom.focus(cb));
    try res.dom.keydown(gpa, .space);
    try std.testing.expectEqual(@as(?bool, true), res.dom.nodes.items[cb].checked);

    try std.testing.expectEqual(@as(?bool, false), res.dom.nodes.items[sw].checked);
    try std.testing.expect(res.dom.focus(sw));
    try res.dom.keydown(gpa, .space);
    try std.testing.expectEqual(@as(?bool, true), res.dom.nodes.items[sw].checked);

    // 4. Slider ArrowRight steps value by step_val (5)
    const sl = res.dom.findById("ds-slider").?;
    const sl_before = res.dom.nodes.items[sl].val_now;
    try std.testing.expect(res.dom.focus(sl));
    try res.dom.keydown(gpa, .arrow_right);
    try std.testing.expectApproxEqAbs(sl_before + 5.0, res.dom.nodes.items[sl].val_now, 0.01);

    // 5. Serialize A11y JSON and verify state + rects
    const json = try res.toA11yJsonAlloc(gpa);
    defer gpa.free(json);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"dom_id\":\"ds-checkbox\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"checked\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"role\":\"tablist\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"rect\":[") != null);
}

test "headless SVG snapshot renders valid XML with resolved theme tokens and GPU Canvas regions" {
    const gpa = std.testing.allocator;
    const src = FIXTURE_CC_SRC;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);

    const svg = try renderSvg(gpa, src, &unit, .{ .w = 1280, .h = 800 });
    defer gpa.free(svg);

    try std.testing.expect(std.mem.startsWith(u8, svg, "<svg xmlns=\"http://www.w3.org/2000/svg\""));
    try std.testing.expect(std.mem.endsWith(u8, svg, "</svg>\n"));
    try std.testing.expect(std.mem.indexOf(u8, svg, "data-gpu-canvas=\"1\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, svg, "<rect ") != null);
    try std.testing.expect(std.mem.indexOf(u8, svg, "<text ") != null);
}

test "parallel_runner executes 5 examples concurrently across cores with zero races and zero leaks" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const paths = [_][]const u8{
        "tests/fixtures/counter.hull",
        "tests/fixtures/task_board.hull",
        "tests/fixtures/styled_controls.hull",
        "tests/fixtures/telemetry_ring.hull",
        "tests/fixtures/gpu_compute_flow.hull",
    };

    var rep = try runParallelSuite(gpa, io, &paths);
    defer rep.deinit(gpa);

    try std.testing.expectEqual(@as(u32, 5), rep.passed);
    try std.testing.expectEqual(@as(u32, 0), rep.failed);
    for (rep.results) |r| {
        try std.testing.expect(r.ok);
        try std.testing.expect(r.dom_nodes > 0);
        try std.testing.expectEqual(@as(u32, 0), r.zero_size_count);
    }
}

test "grid layout, flex wrap, dark theme SVG tokens, and geometry bug detection" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Brand {
        \\  bg: #ffffff
        \\  fg: #09090b
        \\  border: #e4e4e7
        \\  dark {
        \\    bg: #09090b
        \\    fg: #fafafa
        \\    border: #27272a
        \\  }
        \\}
        \\view GridDemo() uses Brand {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 12px, role: Main) {
        \\    Grid(cols: 3, gap: 12px) {
        \\      Button(id: "g0", label: "Cell A")
        \\      Button(id: "g1", label: "Cell B")
        \\      Button(id: "g2", label: "Cell C")
        \\      Button(id: "g3", label: "Cell D")
        \\    }
        \\    Button(id: "tiny", label: "x", w: 16px, h: 16px)
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);

    var res = try renderHeadlessWithOptions(gpa, src, &unit, .{
        .viewport = .{ .w = 960, .h = 600 },
        .is_dark = true,
    });
    defer res.deinit(gpa);

    const g0 = res.dom.nodes.items[res.dom.findById("g0").?].rect;
    const g1 = res.dom.nodes.items[res.dom.findById("g1").?].rect;
    const g3 = res.dom.nodes.items[res.dom.findById("g3").?].rect;
    // Grid cols=3: g0 and g1 share row 0 (same y, g1.x > g0.x), g3 wraps to row 1 (g3.y > g0.y, g3.x == g0.x)
    try std.testing.expectApproxEqAbs(g0.y, g1.y, 0.01);
    try std.testing.expect(g1.x > g0.x + g0.w);
    try std.testing.expect(g3.y > g0.y + g0.h);
    try std.testing.expectApproxEqAbs(g0.x, g3.x, 0.01);
    // Tiny 16x16 button flagged by tap-target geometry audit
    try std.testing.expectEqual(@as(u32, 1), res.audit.small_tap_target_count);

    // Dark-mode SVG resolves #09090b canvas background and focus ring when focused
    try std.testing.expect(res.dom.focus(res.dom.findById("g0").?));
    const svg = try res.toSvgAlloc(gpa);
    defer gpa.free(svg);
    try std.testing.expect(std.mem.indexOf(u8, svg, "fill=\"#09090b\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, svg, "stroke-width=\"2\"") != null);
}

test "disclosure single-mode accordion collapses sibling panel and Shift+Tab wraps focus trap" {
    const gpa = std.testing.allocator;
    const src =
        \\view AccDemo() {
        \\  @dom Stack(dir: Col, role: Main) {
        \\    Stack(data_hull_accordion: "single") {
        \\      Button(id: "acc-b0", aria_controls: "acc-p0", aria_expanded: "true", behavior: "disclosure", label: "First")
        \\      Section(id: "acc-p0") { Text(value: "Panel 0") }
        \\      Button(id: "acc-b1", aria_controls: "acc-p1", aria_expanded: "false", behavior: "disclosure", label: "Second")
        \\      Section(id: "acc-p1", hidden: true) { Text(value: "Panel 1") }
        \\    }
        \\    Dialog(id: "modal", behavior: "focus_trap dismiss_layer", data_state: "closed", label: "Modal") {
        \\      Button(id: "m-first", label: "First Btn")
        \\      Button(id: "m-last", label: "Last Btn")
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);

    var res = try renderHeadless(gpa, src, &unit, .{ .w = 800, .h = 600 });
    defer res.deinit(gpa);

    const b0 = res.dom.findById("acc-b0").?;
    const p0 = res.dom.findById("acc-p0").?;
    const b1 = res.dom.findById("acc-b1").?;
    const p1 = res.dom.findById("acc-p1").?;
    try res.dom.click(gpa, b1);
    try std.testing.expectEqual(@as(?bool, false), res.dom.nodes.items[b0].expanded);
    try std.testing.expect(res.dom.nodes.items[p0].hidden);
    try std.testing.expectEqual(@as(?bool, true), res.dom.nodes.items[b1].expanded);
    try std.testing.expect(!res.dom.nodes.items[p1].hidden);

    // Focus trap Shift+Tab from first button wraps cleanly to last button inside modal
    const modal = res.dom.findById("modal").?;
    const m_first = res.dom.findById("m-first").?;
    const m_last = res.dom.findById("m-last").?;
    try res.dom.openLayer(gpa, modal, b1);
    try std.testing.expectEqual(@as(?u32, m_first), res.dom.focused_node);
    try res.dom.keydown(gpa, .shift_tab);
    try std.testing.expectEqual(@as(?u32, m_last), res.dom.focused_node);
    try res.dom.keydown(gpa, .tab);
    try std.testing.expectEqual(@as(?u32, m_first), res.dom.focused_node);
    try res.dom.keydown(gpa, .escape);
    try std.testing.expectEqual(@as(?u32, b1), res.dom.focused_node);
}

test {
    _ = responsive_proof;
    _ = @import("tests_layout_a11y_stress.zig");
    _ = @import("tests_overflow_proof.zig");
    _ = @import("tests_overlay_focus_proof.zig");
    _ = @import("tests_hardening_proof.zig");
}
