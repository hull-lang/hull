//! Hardening proof tests for `hull-headless`:
//! 1. Deterministic JSON escaping (`a11y_tree`, `responsive_proof`, `parallel_runner`)
//! 2. Deterministic SVG XML escaping (text + attributes + UTF-8 truncation boundary)
//! 3. ARIA attributes, focusable count, landmarks, live regions, overlays/dialogs/sidebars/toasts
//! 4. Multi-viewport (`375px`/`768px`/`1280px`) responsive open overlays & zero-size interactive containers
//! 5. Non-finite float resilience (`NaN`/`inf`) and PopoverTrigger layer-stack + hidden-ancestor guards

const std = @import("std");
const syntax = @import("hull_syntax");
const root = @import("root.zig");
const rp = @import("responsive_proof.zig");
const a11y_tree = @import("a11y_tree.zig");
const parallel_runner = @import("parallel_runner.zig");

test "hardening 1: A11y JSON, responsive JSON, and suite JSON escape quotes, backslashes, controls, and UTF-8" {
    const gpa = std.testing.allocator;
    const src =
        \\view EscapeJsonApp() {
        \\  @dom Stack(id: "root", dir: Col, pad: 16px, gap: 10px, role: Main) {
        \\    Button(id: "btn-esc", label: "Save \"Draft\" \\ v1\t\n<ok>", aria_describedby: "desc-\"1\"\\x")
        \\    Text(id: "utf8-txt", value: "Latency — 42µs ✓ 日本語")
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);

    var res = try root.renderHeadless(gpa, src, &unit, .{ .w = 1280, .h = 800 });
    defer res.deinit(gpa);

    // Inject raw control character into node name to verify JSON \u00xx escaping
    const btn_id = res.dom.findById("btn-esc").?;
    res.dom.nodes.items[btn_id].name = "Say \"Hi\" \\ path\tline\n\r\x01\x1f<end>";

    const json1 = try res.toA11yJsonAlloc(gpa);
    defer gpa.free(json1);
    const json2 = try res.toA11yJsonAlloc(gpa);
    defer gpa.free(json2);
    try std.testing.expectEqualSlices(u8, json1, json2);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json1, .{});
    defer parsed.deinit();
    try std.testing.expect(std.mem.indexOf(u8, json1, "\\u0001") != null);
    try std.testing.expect(std.mem.indexOf(u8, json1, "\\u001f") != null);
    try std.testing.expect(std.mem.indexOf(u8, json1, "\\\"Hi\\\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json1, "\\\\ path") != null);

    // Verify parallel_runner.writeSuiteJson escapes adversarial file paths and error strings
    var file_results = [_]parallel_runner.FileResult{
        .{
            .path = "dir\\sub\"quoted\"\tline\n\x07.hull",
            .ok = false,
            .err_name = "Err\"Bad\"\\Path\x08",
        },
    };
    const suite_rep: parallel_runner.SuiteReport = .{
        .results = &file_results,
        .passed = 0,
        .failed = 1,
        .workers_used = 1,
        .total_us = 12,
    };
    var aw_suite: std.Io.Writer.Allocating = .init(gpa);
    defer aw_suite.deinit();
    try parallel_runner.writeSuiteJson(&suite_rep, &aw_suite.writer);
    var parsed_suite = try std.json.parseFromSlice(std.json.Value, gpa, aw_suite.written(), .{});
    defer parsed_suite.deinit();
    const f0 = parsed_suite.value.object.get("files").?.array.items[0].object;
    try std.testing.expectEqualStrings("dir\\sub\"quoted\"\tline\n\x07.hull", f0.get("file").?.string);
    try std.testing.expectEqualStrings("Err\"Bad\"\\Path\x08", f0.get("error").?.string);

    // Verify responsive_proof.writeJsonField escapes breakpoint names and diagnostic fields
    var rep = try rp.proveResponsive(gpa, src, &unit);
    defer rep.deinit(gpa);
    rep.breakpoints[0].name = "mob\"ile\\375\x02";
    var aw_rp: std.Io.Writer.Allocating = .init(gpa);
    defer aw_rp.deinit();
    try aw_rp.writer.writeByte('{');
    try rp.writeJsonField(&rep, &aw_rp.writer);
    try aw_rp.writer.writeByte('}');
    var parsed_rp = try std.json.parseFromSlice(std.json.Value, gpa, aw_rp.written(), .{});
    defer parsed_rp.deinit();
    const bp0 = parsed_rp.value.object.get("layout").?.object.get("breakpoints").?.array.items[0].object;
    try std.testing.expectEqualStrings("mob\"ile\\375\x02", bp0.get("name").?.string);
}

test "hardening 2: SVG snapshot escapes XML special chars in text and color attributes and preserves UTF-8" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Sig[16, ring] { ts: [16]u32, val: [16]f32 }
        \\view SvgEscapeApp(s: Sig) {
        \\  @dom Stack(id: "root", dir: Col, pad: 16px, gap: 10px, role: Main) {
        \\    Button(id: "btn-xml", label: "A & B <C> 'D' \"E\" — 日本語テストテスト", w: 120px)
        \\    @canvas Canvas(id: "gpu-xml", label: "Wave <1> & '2' \"3\"", role: Img, h: 120px) {
        \\      Path(data: s.val, x: s.ts, y: s.val)
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);

    var res = try root.renderHeadless(gpa, src, &unit, .{ .w = 800, .h = 600 });
    defer res.deinit(gpa);

    // Inject adversarial XML characters into color token fields to verify attribute escaping
    const btn_id = res.dom.findById("btn-xml").?;
    res.dom.nodes.items[btn_id].style.bg_hex = "#fff\" onload=\"alert(1)&<x>";
    res.dom.canvas_ring_hex = "#0ea5e9\"'><script>";
    try std.testing.expect(res.dom.focus(btn_id));

    const svg1 = try res.toSvgAlloc(gpa);
    defer gpa.free(svg1);
    const svg2 = try res.toSvgAlloc(gpa);
    defer gpa.free(svg2);
    try std.testing.expectEqualSlices(u8, svg1, svg2);

    // Output must be valid UTF-8 even after width-based truncation of multi-byte labels
    try std.testing.expect(std.unicode.utf8ValidateSlice(svg1));
    // Zero raw unescaped injected attributes or tags
    try std.testing.expect(std.mem.indexOf(u8, svg1, "onload=\"alert") == null);
    try std.testing.expect(std.mem.indexOf(u8, svg1, "<script>") == null);
    try std.testing.expect(std.mem.indexOf(u8, svg1, "<C>") == null);
    try std.testing.expect(std.mem.indexOf(u8, svg1, "<1>") == null);
    // Properly escaped entities appear
    try std.testing.expect(std.mem.indexOf(u8, svg1, "&quot; onload=&quot;alert(1)&amp;&lt;x&gt;") != null);
    try std.testing.expect(std.mem.indexOf(u8, svg1, "&lt;script&gt;") != null);
    try std.testing.expect(std.mem.indexOf(u8, svg1, "A &amp; B &lt;C&gt;") != null);
    try std.testing.expect(std.mem.indexOf(u8, svg1, "Wave &lt;1&gt; &amp; &apos;2&apos;") != null);
}

test "hardening 3: ARIA attributes, landmarks, focusable count, toasts, dialogs, sidebars, and negative oracles" {
    const gpa = std.testing.allocator;
    const good_src =
        \\view ShellAriaApp() {
        \\  @dom Stack(id: "app", dir: Col, pad: 16px, gap: 12px, role: Main) {
        \\    Header(id: "hdr", role: Banner) { Heading(id: "h1", label: "Control Plane") }
        \\    Aside(id: "sidebar", role: Complementary, label: "Primary sidebar") {
        \\      Nav(id: "nav", role: Navigation, aria_label: "Sections") {
        \\        Link(id: "nav-home", label: "Overview", aria_current: "page")
        \\        A(id: "nav-docs") { Text(value: "Docs") }
        \\      }
        \\    }
        \\    Button(id: "pop-trig", label: "Filters", aria_controls: "flt-pop", aria_expanded: "false", aria_haspopup: "dialog")
        \\    Popover(id: "flt-pop", behavior: "popup_anchor dismiss_layer", data_state: "closed", label: "Filter menu") {
        \\      Button(id: "pop-apply", label: "Apply")
        \\    }
        \\    Dialog(id: "cfg-dlg", open: true, aria_labelledby: "cfg-title", aria_describedby: "cfg-desc") {
        \\      Heading(id: "cfg-title", label: "Cluster Settings")
        \\      Text(id: "cfg-desc", value: "Edit cluster targets")
        \\      Button(id: "cfg-close", label: "Close", data_hull_close_target: "cfg-dlg")
        \\    }
        \\    Stack(id: "toaster", aria_live: "polite", label: "Notifications", role: Region) {
        \\      Stack(id: "toast-1", role: Status) { Text(value: "Saved") }
        \\    }
        \\    Stack(id: "hidden-wrap", hidden: true) {
        \\      Dialog(id: "ghost-dlg", open: true, label: "Ghost") {
        \\        Button(id: "ghost-btn", label: "Never visible")
        \\      }
        \\    }
        \\  }
        \\}
    ;
    var u_good = try syntax.parseUnit(gpa, good_src);
    defer u_good.deinit(gpa);
    var res = try root.renderHeadless(gpa, good_src, &u_good, .{ .w = 1280, .h = 800 });
    defer res.deinit(gpa);

    // aria_labelledby resolved onto Dialog name
    const cfg_dlg = res.dom.findById("cfg-dlg").?;
    try std.testing.expectEqualStrings("Cluster Settings", res.dom.nodes.items[cfg_dlg].name);
    try std.testing.expectEqual(@as(?bool, true), res.dom.nodes.items[cfg_dlg].aria_modal);

    // Ghost dialog inside hidden ancestor must NOT be on layer_stack or rendered in SVG
    const ghost_dlg = res.dom.findById("ghost-dlg").?;
    for (res.dom.layer_stack.items) |lid| try std.testing.expect(lid != ghost_dlg);
    const svg = try res.toSvgAlloc(gpa);
    defer gpa.free(svg);
    try std.testing.expect(std.mem.indexOf(u8, svg, "Never visible") == null);

    // A11y audit counts: Main + Banner + Complementary + Navigation + named Region = 5 landmarks;
    // Toaster (aria_live="polite") + ToastCard (role="status") = 2 live regions;
    // Focusable visible controls: nav-home (Link), nav-docs (A), pop-trig, cfg-close = 4
    const audit = a11y_tree.auditA11y(&res.dom);
    try std.testing.expect(audit.ok());
    try std.testing.expect(audit.has_main_landmark);
    try std.testing.expectEqual(@as(u32, 5), audit.landmark_count);
    try std.testing.expectEqual(@as(u32, 2), audit.live_regions);
    try std.testing.expectEqual(@as(u32, 4), audit.focusable_nodes);

    // A11y JSON emits ARIA fields cleanly and parses as valid JSON
    const json = try res.toA11yJsonAlloc(gpa);
    defer gpa.free(json);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json, .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(i64, 5), parsed.value.object.get("landmark_count").?.integer);
    try std.testing.expectEqual(@as(i64, 2), parsed.value.object.get("live_region_count").?.integer);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"aria_modal\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"aria_live\":\"polite\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"aria_labelledby\":\"cfg-title\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"aria_describedby\":\"cfg-desc\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"aria_haspopup\":\"dialog\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, json, "\"aria_current\":\"page\"") != null);

    // PopoverTrigger click opens Popover on layer_stack (not disclosure), Escape dismisses & restores focus
    const pop_trig = res.dom.findById("pop-trig").?;
    const flt_pop = res.dom.findById("flt-pop").?;
    try res.dom.click(gpa, pop_trig);
    try std.testing.expect(res.dom.nodes.items[flt_pop].open and !res.dom.nodes.items[flt_pop].hidden);
    try std.testing.expectEqual(@as(?bool, true), res.dom.nodes.items[pop_trig].expanded);
    try res.dom.keydown(gpa, .escape);
    try std.testing.expect(!res.dom.nodes.items[flt_pop].open and res.dom.nodes.items[flt_pop].hidden);
    try std.testing.expectEqual(@as(?u32, pop_trig), res.dom.focused_node);

    // Negative oracles: unnamed open Dialog + empty focus-trap Dialog + focusable inside aria_hidden
    const bad_aria_src =
        \\view BadAriaApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 10px, role: Main) {
        \\    Dialog(id: "bad-dlg", open: true) {
        \\      Text(value: "No label and no focusable button")
        \\    }
        \\    Stack(id: "sr-hidden", aria_hidden: "true") {
        \\      Button(id: "trap-btn", label: "Hidden from SR but focusable")
        \\    }
        \\  }
        \\}
    ;
    var u_bad = try syntax.parseUnit(gpa, bad_aria_src);
    defer u_bad.deinit(gpa);
    var res_bad = try root.renderHeadless(gpa, bad_aria_src, &u_bad, .{ .w = 1280, .h = 800 });
    defer res_bad.deinit(gpa);
    const bad_audit = a11y_tree.auditA11y(&res_bad.dom);
    try std.testing.expect(!bad_audit.ok());
    try std.testing.expectEqual(@as(u32, 1), bad_audit.unnamed_overlays);
    try std.testing.expectEqual(@as(u32, 1), bad_audit.empty_focus_trap_overlays);
    try std.testing.expectEqual(@as(u32, 1), bad_audit.aria_hidden_focusable);

    var rp_bad = try rp.proveResponsive(gpa, bad_aria_src, &u_bad);
    defer rp_bad.deinit(gpa);
    try std.testing.expect(!rp_bad.ok());
    for (rp_bad.breakpoints) |bp| try std.testing.expectEqual(@as(u32, 3), bp.a11y_errors);
}

test "hardening 4: multi-viewport 375/768/1280 open responsive Dialog passes and zero-size interactive containers fail" {
    const gpa = std.testing.allocator;
    // Valid open responsive Dialog with safe left/right insets must NOT false-overflow at 375px!
    const open_dlg_src =
        \\style SafeOpenDialog { pos: Fixed left: 12px right: 12px max_w: 480px pad: 16px overflow: Auto }
        \\view OpenDlgApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 12px, role: Main) {
        \\    Heading(label: "Main View")
        \\    Dialog(id: "open-dlg", open: true, label: "Confirm", style: SafeOpenDialog) {
        \\      Text(value: "Proceed with update?")
        \\      Button(id: "dlg-ok", label: "Confirm", h: 40px)
        \\    }
        \\  }
        \\}
    ;
    var u_dlg = try syntax.parseUnit(gpa, open_dlg_src);
    defer u_dlg.deinit(gpa);
    var r_dlg = try rp.proveResponsive(gpa, open_dlg_src, &u_dlg);
    defer r_dlg.deinit(gpa);
    try std.testing.expect(r_dlg.ok());
    try std.testing.expectEqual(@as(u32, 375), r_dlg.byName("mobile").?.width);
    try std.testing.expectEqual(@as(u32, 768), r_dlg.byName("tablet").?.width);
    try std.testing.expectEqual(@as(u32, 1280), r_dlg.byName("desktop").?.width);

    // Zero-width and zero-height interactive CONTAINER elements must be caught as E_LAYOUT_ZERO_BOX across 375/768/1280
    const zero_interactive_src =
        \\view ZeroInteractiveApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 12px, role: Main) {
        \\    Button(id: "zero-w-btn", label: "Flat W", w: 0px) { Text(value: "Child") }
        \\    Link(id: "zero-h-link", label: "Flat H", h: 0px) { Text(value: "Child") }
        \\    Stack(id: "zero-role-btn", role: Button, label: "Custom", tabindex: "0", h: 0px) { Text(value: "Child") }
        \\  }
        \\}
    ;
    var u_zero = try syntax.parseUnit(gpa, zero_interactive_src);
    defer u_zero.deinit(gpa);
    var r_zero = try rp.proveResponsive(gpa, zero_interactive_src, &u_zero);
    defer r_zero.deinit(gpa);
    try std.testing.expect(!r_zero.ok());
    for (r_zero.breakpoints) |bp| {
        // 3 collapsed interactive containers + 1 child Text collapsed inside zero-w-btn (avail_w = 0)
        try std.testing.expectEqual(@as(u32, 4), bp.zero_box_count);
    }
    for ([_][]const u8{ "mobile", "tablet", "desktop" }) |vp_name| {
        var found_w = false;
        var found_h = false;
        var found_role = false;
        for (r_zero.diagnostics.items) |d| {
            if (d.code != .zero_box or !std.mem.eql(u8, d.viewport_name, vp_name)) continue;
            if (std.mem.eql(u8, d.dom_id, "zero-w-btn")) found_w = true;
            if (std.mem.eql(u8, d.dom_id, "zero-h-link")) found_h = true;
            if (std.mem.eql(u8, d.dom_id, "zero-role-btn")) found_role = true;
        }
        try std.testing.expect(found_w and found_h and found_role);
    }

    // Non-finite float resilience (NaN / inf in slider/CSS props) never emits invalid JSON or SVG
    const nan_src =
        \\view NanApp() {
        \\  @dom Stack(dir: Col, pad: 16px, role: Main) {
        \\    Slider(id: "sl-nan", label: "Level", min: "NaN", max: "inf", step: "NaN", value: "NaN")
        \\  }
        \\}
    ;
    var u_nan = try syntax.parseUnit(gpa, nan_src);
    defer u_nan.deinit(gpa);
    var res_nan = try root.renderHeadless(gpa, nan_src, &u_nan, .{ .w = 800, .h = 600 });
    defer res_nan.deinit(gpa);
    const nan_json = try res_nan.toA11yJsonAlloc(gpa);
    defer gpa.free(nan_json);
    var parsed_nan = try std.json.parseFromSlice(std.json.Value, gpa, nan_json, .{});
    defer parsed_nan.deinit();
    const nan_svg = try res_nan.toSvgAlloc(gpa);
    defer gpa.free(nan_svg);
    try std.testing.expect(std.mem.indexOf(u8, nan_svg, "=\"nan") == null and
        std.mem.indexOf(u8, nan_svg, "=\"inf") == null and
        std.mem.indexOf(u8, nan_svg, "=\"-inf") == null);
}
