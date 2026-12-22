//! M106 Stress Suite: 6-Viewport Responsive Layout Sweep, Adversarial Defect Detection
//! Matrix, Multi-Widget Keyboard/Focus Transitions, and 10x Deterministic SVG/A11y Parity.

const std = @import("std");
const syntax = @import("hull_syntax");
const root = @import("root.zig");
const rp = @import("responsive_proof.zig");
const a11y_tree = @import("a11y_tree.zig");
const layout_box = @import("layout_box.zig");

const Blake3 = std.crypto.hash.Blake3;

const six_viewports = [_]rp.BreakpointSpec{
    .{ .name = "mobile_se", .viewport = .{ .w = 320, .h = 568 } },   .{ .name = "mobile", .viewport = .{ .w = 375, .h = 812 } },
    .{ .name = "tablet", .viewport = .{ .w = 768, .h = 1024 } },     .{ .name = "tablet_land", .viewport = .{ .w = 1024, .h = 768 } },
    .{ .name = "desktop", .viewport = .{ .w = 1280, .h = 800 } },    .{ .name = "desktop_fhd", .viewport = .{ .w = 1920, .h = 1080 } },
};

fn blake3Digest(bytes: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    Blake3.hash(bytes, &out, .{});
    return out;
}

fn countCode(diags: []const rp.LayoutDiagnostic, vp: ?[]const u8, code: rp.DiagnosticCode, dom_id: ?[]const u8) usize {
    var n: usize = 0;
    for (diags) |d| {
        if (d.code != code) continue;
        if (vp) |vn| if (!std.mem.eql(u8, d.viewport_name, vn)) continue;
        if (dom_id) |id| if (!std.mem.eql(u8, d.dom_id, id)) continue;
        n += 1;
    }
    return n;
}

test "stress 1: 6-viewport responsive layout sweep passes with zero false positives and >=44px tap targets" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Surface {
        \\  bg: #fafafa
        \\  fg: #09090b
        \\  border: #e4e4e7
        \\  primary: #2563eb
        \\}
        \\view Column() { @dom Stack(dir: Col, gap: 12px) { Slot } }
        \\view Row() { @dom Stack(dir: Row, wrap: Wrap, gap: 10px) { Slot } }
        \\view ResponsiveApp() uses Surface {
        \\  @dom Stack(id: "shell", dir: Col, w: 100vw, max_w: 1120px, pad: 12px, gap: 16px, role: Main) {
        \\    Header(id: "hdr", pad: 8px) { Heading(id: "title", label: "Operations Console") }
        \\    Column() {
        \\      Section(id: "controls", pad: 12px, gap: 10px) {
        \\        Row() {
        \\          Button(id: "btn-save", label: "Save", min_w: 44px, min_h: 44px)
        \\          Button(id: "btn-sync", label: "Sync", min_w: 44px, min_h: 44px)
        \\          Input(id: "search", label: "Filter items", min_w: 160px, min_h: 44px)
        \\          Checkbox(id: "chk-live", label: "Live", min_w: 44px, min_h: 44px)
        \\          Switch(id: "sw-auto", label: "Auto", min_w: 44px, min_h: 44px)
        \\        }
        \\      }
        \\      Section(id: "scroll-wrap", pad: 8px, gap: 8px) {
        \\        Text(id: "strip-hdr", value: "Horizontal Metrics Strip")
        \\        Stack(id: "h-scroll", dir: Row, gap: 12px, overflow: Auto) {
        \\          Section(id: "card-a", w: 460px, pad: 12px) { Text(id: "ca-t", value: "Metric A") }
        \\          Section(id: "card-b", w: 460px, pad: 12px) { Text(id: "cb-t", value: "Metric B") }
        \\        }
        \\      }
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var rep = try rp.proveViewports(gpa, src, &unit, &six_viewports);
    defer rep.deinit(gpa);
    try std.testing.expect(rep.ok() and rep.totalViolations() == 0 and rep.diagnostics.items.len == 0);
    try std.testing.expectEqual(six_viewports.len, rep.breakpoints.len);
    for (six_viewports, 0..) |spec, idx| {
        const bp = rep.breakpoints[idx];
        try std.testing.expectEqual(@as(u32, @intFromFloat(spec.viewport.w)), bp.width);
        try std.testing.expectEqual(@as(u32, @intFromFloat(spec.viewport.h)), bp.height);
        try std.testing.expect(bp.ok() and bp.node_count >= 12);
    }

    for ([_]root.Viewport{ .{ .w = 320, .h = 568 }, .{ .w = 1920, .h = 1080 } }) |vp| {
        var res = try root.renderHeadless(gpa, src, &unit, vp);
        defer res.deinit(gpa);
        try std.testing.expect(a11y_tree.auditA11y(&res.dom).ok());
        try std.testing.expectEqual(@as(u32, 0), res.audit.overflow_count + res.audit.zero_size_count + res.audit.small_tap_target_count);
        var tap_checked: u32 = 0;
        for (res.dom.nodes.items) |*n| {
            if (!res.dom.isNodeVisible(n.id) or !layout_box.isTapTarget(n)) continue;
            try std.testing.expect(n.rect.w >= 44.0 and n.rect.h >= 44.0);
            tap_checked += 1;
        }
        try std.testing.expectEqual(@as(u32, 5), tap_checked);
    }
}

test "stress 2: adversarial defect detection matrix catches all 4 codes with zero escapes and scroll exemption" {
    const gpa = std.testing.allocator;
    const ovf_src =
        \\view OverflowMatrix() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 8px, role: Main) {
        \\    Button(id: "fixed-420", label: "Too Wide", w: 420px, min_h: 44px)
        \\    Stack(id: "scroller", overflow: Auto) { Button(id: "scroll-420", label: "Scrollable", w: 420px, min_h: 44px) }
        \\  }
        \\}
    ;
    var u_ovf = try syntax.parseUnit(gpa, ovf_src);
    defer u_ovf.deinit(gpa);
    var r_ovf = try rp.proveViewports(gpa, ovf_src, &u_ovf, &six_viewports);
    defer r_ovf.deinit(gpa);
    try std.testing.expect(!r_ovf.ok());
    try std.testing.expectEqual(@as(u32, 1), r_ovf.byName("mobile_se").?.overflow_count);
    try std.testing.expectEqual(@as(u32, 1), r_ovf.byName("mobile").?.overflow_count);
    try std.testing.expectEqual(@as(u32, 0), r_ovf.byName("tablet").?.overflow_count + r_ovf.byName("desktop").?.overflow_count);
    try std.testing.expectEqual(@as(usize, 2), countCode(r_ovf.diagnostics.items, null, .overflow, "fixed-420"));
    try std.testing.expectEqual(@as(usize, 0), countCode(r_ovf.diagnostics.items, null, .overflow, "scroll-420"));
    try std.testing.expectEqualStrings("E_LAYOUT_OVERFLOW", r_ovf.diagnostics.items[0].code.asStr());

    // Combined matrix: overflow (420px) + tap_target (20x20 < 24px WCAG AA) + zero_box + unlabeled a11y.
    const matrix_src =
        \\view AdversarialMatrix() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 10px, role: Main) {
        \\    Button(id: "ovf-420", label: "Overflow", w: 420px, h: 44px)
        \\    Stack(id: "safe-scroll", overflow: Auto) { Button(id: "exempt-420", label: "Exempt", w: 420px, h: 44px) }
        \\    Button(id: "tiny-20", label: "X", w: 20px, h: 20px)
        \\    Button(id: "good-44", label: "OK", min_w: 44px, min_h: 44px)
        \\    Text(id: "zero-txt", value: "Collapsed", w: 0px)
        \\    Button(id: "zero-btn", label: "Flat", w: 44px, h: 0px)
        \\    Button(id: "anon-btn", min_w: 44px, min_h: 44px)
        \\    Input(id: "anon-inp", min_w: 120px, min_h: 44px)
        \\  }
        \\}
    ;
    var u_mat = try syntax.parseUnit(gpa, matrix_src);
    defer u_mat.deinit(gpa);
    var r_mat = try rp.proveViewports(gpa, matrix_src, &u_mat, &six_viewports);
    defer r_mat.deinit(gpa);
    try std.testing.expect(!r_mat.ok());

    const mob = r_mat.byName("mobile").?;
    try std.testing.expectEqual(@as(u32, 1), mob.overflow_count);
    try std.testing.expectEqual(@as(u32, 2), mob.tap_violations);
    try std.testing.expectEqual(@as(u32, 2), mob.zero_box_count);
    try std.testing.expectEqual(@as(u32, 2), mob.a11y_errors);
    const ds = r_mat.diagnostics.items;
    try std.testing.expectEqual(@as(usize, 1), countCode(ds, "mobile", .overflow, "ovf-420"));
    try std.testing.expectEqual(@as(usize, 0), countCode(ds, "mobile", .overflow, "exempt-420"));
    try std.testing.expectEqual(@as(usize, 1), countCode(ds, "mobile", .tap_target, "tiny-20"));
    try std.testing.expectEqual(@as(usize, 0), countCode(ds, "mobile", .tap_target, "good-44"));
    try std.testing.expectEqual(@as(usize, 1), countCode(ds, "mobile", .zero_box, "zero-txt"));
    try std.testing.expectEqual(@as(usize, 1), countCode(ds, "mobile", .zero_box, "zero-btn"));
    try std.testing.expectEqual(@as(usize, 1), countCode(ds, "mobile", .a11y, "anon-btn"));
    try std.testing.expectEqual(@as(usize, 1), countCode(ds, "mobile", .a11y, "anon-inp"));
    try std.testing.expectEqualStrings("E_LAYOUT_OVERFLOW", rp.DiagnosticCode.overflow.asStr());
    try std.testing.expectEqualStrings("E_LAYOUT_TAP_TARGET", rp.DiagnosticCode.tap_target.asStr());
    try std.testing.expectEqualStrings("E_LAYOUT_ZERO_BOX", rp.DiagnosticCode.zero_box.asStr());
    try std.testing.expectEqualStrings("E_LAYOUT_A11Y", rp.DiagnosticCode.a11y.asStr());
}

fn runKeyboardStressPass(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit) ![32]u8 {
    var res = try root.renderHeadless(gpa, src, unit, .{ .w = 1280, .h = 800 });
    defer res.deinit(gpa);
    const open_btn, const dlg = .{ res.dom.findById("open-dlg").?, res.dom.findById("prefs-dlg").? };
    const t0, const t1, const t2 = .{ res.dom.findById("tab-0").?, res.dom.findById("tab-1").?, res.dom.findById("tab-2").? };
    const p0, const p1, const p2 = .{ res.dom.findById("panel-0").?, res.dom.findById("panel-1").?, res.dom.findById("panel-2").? };
    const stepper = res.dom.findById("gain-stepper").?;
    const chk, const sw = .{ res.dom.findById("mute-chk").?, res.dom.findById("auto-sw").? };
    const s1, const s2 = .{ res.dom.findById("step-1").?, res.dom.findById("step-2").? };
    const sp1, const sp2 = .{ res.dom.findById("sp-1").?, res.dom.findById("sp-2").? };

    for (0..12) |round| {
        try res.dom.click(gpa, open_btn);
        try std.testing.expect(res.dom.nodes.items[dlg].open and !res.dom.nodes.items[dlg].hidden);
        for (0..6) |_| {
            try res.dom.keydown(gpa, .tab);
            try std.testing.expect(res.dom.focused_node != null and res.dom.isDescendant(dlg, res.dom.focused_node.?));
        }
        for (0..4) |_| {
            try res.dom.keydown(gpa, .shift_tab);
            try std.testing.expect(res.dom.focused_node != null and res.dom.isDescendant(dlg, res.dom.focused_node.?));
        }
        try std.testing.expect(res.dom.focus(t0));
        try res.dom.keydown(gpa, .arrow_right);
        try std.testing.expectEqual(@as(?u32, t1), res.dom.focused_node);
        try std.testing.expectEqual(@as(?bool, true), res.dom.nodes.items[t1].selected);
        try std.testing.expect(res.dom.nodes.items[p0].hidden and !res.dom.nodes.items[p1].hidden and res.dom.nodes.items[p2].hidden);

        try std.testing.expect(res.dom.focus(chk));
        try res.dom.keydown(gpa, .space);
        try std.testing.expect(res.dom.focus(sw));
        try res.dom.keydown(gpa, .enter);

        try std.testing.expect(res.dom.focus(t1));
        try res.dom.keydown(gpa, .end);
        try std.testing.expectEqual(@as(?u32, t2), res.dom.focused_node);
        try std.testing.expect(!res.dom.nodes.items[p2].hidden and res.dom.nodes.items[p1].hidden);
        try res.dom.keydown(gpa, .home);
        try std.testing.expectEqual(@as(?u32, t0), res.dom.focused_node);
        try std.testing.expect(!res.dom.nodes.items[p0].hidden and res.dom.nodes.items[p2].hidden);

        try std.testing.expect(res.dom.focus(stepper));
        try res.dom.keydown(gpa, .home);
        try std.testing.expectApproxEqAbs(@as(f32, 0.0), res.dom.nodes.items[stepper].val_now, 0.01);
        try res.dom.keydown(gpa, .arrow_right);
        try res.dom.keydown(gpa, .arrow_up);
        try std.testing.expectApproxEqAbs(@as(f32, 20.0), res.dom.nodes.items[stepper].val_now, 0.01);
        try res.dom.keydown(gpa, .arrow_left);
        try std.testing.expectApproxEqAbs(@as(f32, 10.0), res.dom.nodes.items[stepper].val_now, 0.01);

        try res.dom.keydown(gpa, .escape);
        try std.testing.expect(res.dom.nodes.items[dlg].hidden and !res.dom.nodes.items[dlg].open);
        try std.testing.expectEqual(@as(?u32, open_btn), res.dom.focused_node);

        try std.testing.expect(res.dom.focus(if (round % 2 == 0) s2 else s1));
        try res.dom.keydown(gpa, .enter);
        try std.testing.expectEqual(round % 2 == 0, res.dom.nodes.items[sp1].hidden);
        try std.testing.expectEqual(round % 2 != 0, res.dom.nodes.items[sp2].hidden);
        try std.testing.expect(a11y_tree.auditA11y(&res.dom).ok());
    }
    const json = try res.toA11yJsonAlloc(gpa);
    defer gpa.free(json);
    return blake3Digest(json);
}

test "stress 3: multi-widget Dialog + Tabs + Stepper keyboard/focus transitions with deterministic state hash" {
    const gpa = std.testing.allocator;
    const src =
        \\view KeyboardStressApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 12px, role: Main) {
        \\    Button(id: "open-dlg", label: "Open Settings", data_hull_open_target: "prefs-dlg", min_w: 44px, min_h: 44px)
        \\    Stack(id: "wizard", data_hull_accordion: "single", gap: 8px) {
        \\      Button(id: "step-1", label: "Step 1", aria_controls: "sp-1", aria_expanded: "true", behavior: "disclosure", min_h: 44px)
        \\      Section(id: "sp-1") { Text(id: "sp-1-t", value: "Account Setup") }
        \\      Button(id: "step-2", label: "Step 2", aria_controls: "sp-2", aria_expanded: "false", behavior: "disclosure", min_h: 44px)
        \\      Section(id: "sp-2", hidden: true) { Text(id: "sp-2-t", value: "Confirm") }
        \\    }
        \\    Dialog(id: "prefs-dlg", behavior: "focus_trap dismiss_layer", data_state: "closed", label: "Preferences") {
        \\      Stack(dir: Col, gap: 10px) {
        \\        Stack(id: "tabs-list", dir: Row, role: TabList, gap: 6px) {
        \\          Button(id: "tab-0", role: Tab, label: "Audio", aria_controls: "panel-0", aria_selected: "true", tabindex: "0")
        \\          Button(id: "tab-1", role: Tab, label: "Alerts", aria_controls: "panel-1", aria_selected: "false", tabindex: "-1")
        \\          Button(id: "tab-2", role: Tab, label: "About", aria_controls: "panel-2", aria_selected: "false", tabindex: "-1")
        \\        }
        \\        Section(id: "panel-0", role: TabPanel) { Slider(id: "gain-stepper", label: "Gain", min: "0", max: "100", step: "10", value: "20") }
        \\        Section(id: "panel-1", role: TabPanel, hidden: true) {
        \\          Checkbox(id: "mute-chk", label: "Mute")
        \\          Switch(id: "auto-sw", label: "Auto-sync")
        \\        }
        \\        Section(id: "panel-2", role: TabPanel, hidden: true) { Text(id: "about-txt", value: "Slab Headless Engine") }
        \\        Button(id: "close-dlg", label: "Done", data_hull_close_target: "prefs-dlg")
        \\      }
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    const hash_a = try runKeyboardStressPass(gpa, src, &unit);
    const hash_b = try runKeyboardStressPass(gpa, src, &unit);
    try std.testing.expectEqualSlices(u8, &hash_a, &hash_b);
}

test "stress 4: 10x fresh-allocator SVG snapshot and A11y JSON byte-for-byte BLAKE3 parity" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Brand {
        \\  bg: #ffffff
        \\  fg: #09090b
        \\  border: #e4e4e7
        \\  primary: #2563eb
        \\  ring: #0ea5e9
        \\  dark {
        \\    bg: #09090b
        \\    fg: #fafafa
        \\    border: #27272a
        \\    primary: #38bdf8
        \\  }
        \\}
        \\hull Telemetry[64, ring] { ts: [64]u32, val: [64]f32 }
        \\view SnapshotApp(t: Telemetry) uses Brand {
        \\  @dom Stack(id: "root", dir: Col, pad: 16px, gap: 12px, role: Main) {
        \\    Header(id: "top") { Heading(id: "h1", label: "Deterministic Snapshot & Telemetry") }
        \\    Grid(id: "metrics", cols: 3, gap: 10px) {
        \\      Button(id: "act-run", label: "Run <Check>", min_h: 44px)
        \\      Input(id: "inp-q", label: "Query", value: "alpha & beta", min_h: 44px)
        \\      Badge(id: "bdg-ok", label: "PASS")
        \\    }
        \\    Stack(dir: Row, wrap: Wrap, gap: 8px) {
        \\      Checkbox(id: "cb-0", label: "Strict", checked: true)
        \\      Switch(id: "sw-0", label: "Trace", checked: false)
        \\      Slider(id: "sl-0", label: "Threshold", min: "0", max: "100", step: "5", value: "65")
        \\      Progress(id: "pr-0", label: "Coverage", aria_valuenow: "80")
        \\    }
        \\    @canvas Canvas(id: "wave", label: "Latency Wave", role: Img, bg: Brand.bg, h: 180px) {
        \\      Path(data: t.val, x: t.ts, y: t.val, reduce: minmax(32), stroke: Brand.primary)
        \\    }
        \\    Dialog(id: "overlay", open: true, label: "Live Audit") {
        \\      Text(id: "ov-msg", value: "Zero drift verified")
        \\      Button(id: "ov-ok", label: "Acknowledge", min_h: 44px)
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);

    for ([_]bool{ false, true }) |is_dark| {
        var ref_svg: ?[]u8 = null;
        defer if (ref_svg) |b| gpa.free(b);
        var ref_json: ?[]u8 = null;
        defer if (ref_json) |b| gpa.free(b);
        var ref_svg_hash: [32]u8 = undefined;
        var ref_json_hash: [32]u8 = undefined;

        for (0..10) |iter| {
            var arena = std.heap.ArenaAllocator.init(gpa);
            defer arena.deinit();
            const aa = arena.allocator();
            var res = try root.renderHeadlessWithOptions(aa, src, &unit, .{ .viewport = .{ .w = 1280, .h = 800 }, .is_dark = is_dark });
            defer res.deinit(aa);

            try std.testing.expect(res.dom.focus(res.dom.findById("act-run").?));
            const svg, const json = .{ try res.toSvgAlloc(aa), try res.toA11yJsonAlloc(aa) };
            const svg_hash, const json_hash = .{ blake3Digest(svg), blake3Digest(json) };

            if (iter == 0) {
                try std.testing.expect(std.mem.startsWith(u8, svg, "<svg xmlns=\"http://www.w3.org/2000/svg\""));
                try std.testing.expect(std.mem.endsWith(u8, svg, "</svg>\n"));
                try std.testing.expect(std.mem.indexOf(u8, svg, "data-gpu-canvas=\"1\"") != null and std.mem.indexOf(u8, svg, "stroke-width=\"2\"") != null);
                try std.testing.expectEqual(std.mem.count(u8, svg, "<g "), std.mem.count(u8, svg, "</g>"));
                if (is_dark) try std.testing.expect(std.mem.indexOf(u8, svg, "fill=\"#09090b\"") != null);

                var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
                defer parsed.deinit();
                try std.testing.expect(parsed.value.object.get("node_count").?.integer > 10 and parsed.value.object.get("tree").?.array.items.len > 0 and parsed.value.object.get("layout") != null);
                ref_svg, ref_json = .{ try gpa.dupe(u8, svg), try gpa.dupe(u8, json) };
                ref_svg_hash, ref_json_hash = .{ svg_hash, json_hash };
            } else {
                try std.testing.expectEqualSlices(u8, &ref_svg_hash, &svg_hash);
                try std.testing.expectEqualSlices(u8, &ref_json_hash, &json_hash);
                try std.testing.expectEqualSlices(u8, ref_svg.?, svg);
                try std.testing.expectEqualSlices(u8, ref_json.?, json);
            }
        }
    }
}
