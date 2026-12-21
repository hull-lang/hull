//! Multi-breakpoint responsive geometry proof engine (`375px` / `768px` / `1280px`).
//! Evaluates a compiled `IrModule` across mobile, tablet, and desktop viewports and
//! proves absence of horizontal overflow, undersized tap targets, zero-area leaves,
//! and interactive A11y naming violations with actionable per-node diagnostics.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const dom_sim = @import("dom_sim.zig");
const style_resolve = @import("style_resolve.zig");
const layout_box = @import("layout_box.zig");
const layout_check = @import("layout_check.zig");
const a11y_tree = @import("a11y_tree.zig");
const source_link = @import("source_link.zig");

pub const BreakpointSpec = struct { name: []const u8, viewport: dom_sim.Viewport };

pub const canonical_breakpoints = [_]BreakpointSpec{
    .{ .name = "mobile", .viewport = .{ .w = 375, .h = 812 } },
    .{ .name = "tablet", .viewport = .{ .w = 768, .h = 1024 } },
    .{ .name = "desktop", .viewport = .{ .w = 1280, .h = 800 } },
};

pub const DiagnosticCode = enum(u8) {
    overflow,
    tap_target,
    zero_box,
    a11y,
    overlay_overflow,
    overlay_tap,
    focus_clip,

    pub fn asStr(self: DiagnosticCode) []const u8 {
        return switch (self) {
            .overflow => "E_LAYOUT_OVERFLOW",
            .tap_target => "E_LAYOUT_TAP_TARGET",
            .zero_box => "E_LAYOUT_ZERO_BOX",
            .a11y => "E_LAYOUT_A11Y",
            .overlay_overflow => "E_LAYOUT_OVERLAY_OVERFLOW",
            .overlay_tap => "E_LAYOUT_OVERLAY_TAP",
            .focus_clip => "E_LAYOUT_FOCUS_CLIP",
        };
    }
};

pub const LayoutDiagnostic = struct {
    code: DiagnosticCode,
    viewport_name: []const u8,
    viewport_w: f32,
    viewport_h: f32,
    node_id: u32,
    tag_name: []const u8,
    dom_id: []const u8,
    rect: dom_sim.Rect,
    message: []const u8,
    tip: []const u8,
};

pub const BreakpointReport = struct {
    name: []const u8,
    width: u32,
    height: u32,
    node_count: u32 = 0,
    overflow_count: u32 = 0,
    viewport_overflow: f32 = 0,
    tap_violations: u32 = 0,
    zero_box_count: u32 = 0,
    a11y_errors: u32 = 0,
    overlay_overflow_count: u32 = 0,
    overlay_tap_count: u32 = 0,
    focus_clip_count: u32 = 0,
    elapsed_us: u64 = 0,
    pub fn ok(self: BreakpointReport) bool { return self.violationCount() == 0; }
    pub fn violationCount(self: BreakpointReport) u32 {
        return self.overflow_count + self.tap_violations + self.zero_box_count + self.a11y_errors +
            self.overlay_overflow_count + self.overlay_tap_count + self.focus_clip_count;
    }
};

pub const ResponsiveReport = struct {
    arena: std.heap.ArenaAllocator,
    breakpoints: [canonical_breakpoints.len]BreakpointReport,
    diagnostics: std.ArrayList(LayoutDiagnostic) = .empty,

    pub fn deinit(self: *ResponsiveReport, gpa: std.mem.Allocator) void {
        self.diagnostics.deinit(gpa);
        self.arena.deinit();
    }

    pub fn ok(self: *const ResponsiveReport) bool {
        for (self.breakpoints) |bp| if (!bp.ok()) return false;
        return true;
    }

    pub fn totalViolations(self: *const ResponsiveReport) u32 {
        var total: u32 = 0;
        for (self.breakpoints) |bp| total += bp.violationCount();
        return total;
    }

    pub fn byName(self: *const ResponsiveReport, name: []const u8) ?BreakpointReport {
        for (self.breakpoints) |bp| if (std.mem.eql(u8, bp.name, name)) return bp;
        return null;
    }
};

pub const MultiViewportReport = struct {
    arena: std.heap.ArenaAllocator,
    breakpoints: []BreakpointReport,
    diagnostics: std.ArrayList(LayoutDiagnostic) = .empty,

    pub fn deinit(self: *MultiViewportReport, gpa: std.mem.Allocator) void {
        self.diagnostics.deinit(gpa);
        gpa.free(self.breakpoints);
        self.arena.deinit();
    }

    pub fn ok(self: *const MultiViewportReport) bool {
        for (self.breakpoints) |bp| if (!bp.ok()) return false;
        return true;
    }

    pub fn totalViolations(self: *const MultiViewportReport) u32 {
        var total: u32 = 0;
        for (self.breakpoints) |bp| total += bp.violationCount();
        return total;
    }

    pub fn byName(self: *const MultiViewportReport, name: []const u8) ?BreakpointReport {
        for (self.breakpoints) |bp| if (std.mem.eql(u8, bp.name, name)) return bp;
        return null;
    }
};

pub fn proveResponsive(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit) !ResponsiveReport {
    return proveResponsiveOpt(null, gpa, source, unit);
}

pub fn proveResponsiveTimed(io: Io, gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit) !ResponsiveReport {
    return proveResponsiveOpt(io, gpa, source, unit);
}

pub fn proveViewports(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    specs: []const BreakpointSpec,
) !MultiViewportReport {
    var ir = try ir_mod.lower(gpa, source, unit);
    defer ir.deinit(gpa);
    return proveViewportsIr(gpa, null, source, unit, &ir, specs);
}

pub fn proveViewportsIr(
    gpa: std.mem.Allocator,
    io: ?Io,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir: *const ir_mod.IrModule,
    specs: []const BreakpointSpec,
) !MultiViewportReport {
    var rep: MultiViewportReport = .{
        .arena = std.heap.ArenaAllocator.init(gpa),
        .breakpoints = try gpa.alloc(BreakpointReport, specs.len),
    };
    errdefer rep.deinit(gpa);
    var styles = try style_resolve.StyleTable.extract(gpa, source, unit, &ir.themes, false);
    defer styles.deinit(gpa);
    for (specs, 0..) |spec, idx| {
        rep.breakpoints[idx] = try evaluateBreakpoint(gpa, io, ir, &styles, spec, &rep.arena, &rep.diagnostics);
    }
    return rep;
}

fn proveResponsiveOpt(io: ?Io, gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit) !ResponsiveReport {
    var ir = try ir_mod.lower(gpa, source, unit);
    defer ir.deinit(gpa);
    return proveResponsiveIr(gpa, io, source, unit, &ir);
}

pub fn proveResponsiveIr(
    gpa: std.mem.Allocator,
    io: ?Io,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir: *const ir_mod.IrModule,
) !ResponsiveReport {
    var rep: ResponsiveReport = .{ .arena = std.heap.ArenaAllocator.init(gpa), .breakpoints = undefined };
    errdefer rep.deinit(gpa);
    var styles = try style_resolve.StyleTable.extract(gpa, source, unit, &ir.themes, false);
    defer styles.deinit(gpa);
    for (canonical_breakpoints, 0..) |spec, idx| {
        rep.breakpoints[idx] = try evaluateBreakpoint(gpa, io, ir, &styles, spec, &rep.arena, &rep.diagnostics);
    }
    return rep;
}

fn evaluateBreakpoint(
    gpa: std.mem.Allocator,
    io: ?Io,
    ir: *const ir_mod.IrModule,
    styles: *const style_resolve.StyleTable,
    spec: BreakpointSpec,
    arena: *std.heap.ArenaAllocator,
    diagnostics: *std.ArrayList(LayoutDiagnostic),
) !BreakpointReport {
    const t0 = if (io) |i| sys.nowMonotonic(i) else undefined;
    var dom = try dom_sim.HeadlessDom.buildWithStyles(gpa, ir, styles, .{ .viewport = spec.viewport });
    defer dom.deinit(gpa);
    var audit = try layout_box.solve(gpa, &dom);
    defer audit.deinit(gpa);

    var bp: BreakpointReport = .{
        .name = spec.name,
        .width = @intFromFloat(spec.viewport.w),
        .height = @intFromFloat(spec.viewport.h),
        .node_count = @intCast(dom.nodes.items.len),
    };
    const aa = arena.allocator();

    for (dom.nodes.items) |*n| {
        if (!dom.isNodeVisible(n.id)) continue;

        if (!layout_box.hasClippingAncestor(&dom, n.id) and (n.rect.x < -0.5 or n.rect.x + n.rect.w > spec.viewport.w + 0.5)) {
            const ovf_px: f32 = @max(if (n.rect.x < 0) -n.rect.x else 0.0, (n.rect.x + n.rect.w) - spec.viewport.w);
            if (ovf_px > bp.viewport_overflow) bp.viewport_overflow = ovf_px;
            bp.overflow_count += 1;
            const txt = if (n.name.len > 0) n.name else n.value_text;
            const clip_txt = clipUtf8(txt, 48);
            const msg = if (clip_txt.len > 0)
                try std.fmt.allocPrint(aa, "right edge {d:.0}px exceeds {s} viewport {d:.0}px (+{d:.0}px overflow, text=\"{s}\")", .{ n.rect.x + n.rect.w, spec.name, spec.viewport.w, ovf_px, clip_txt })
            else
                try std.fmt.allocPrint(aa, "right edge {d:.0}px exceeds {s} viewport {d:.0}px (+{d:.0}px overflow)", .{ n.rect.x + n.rect.w, spec.name, spec.viewport.w, ovf_px });
            const tip = try std.fmt.allocPrint(aa, "Use responsive width (max_w/wrap) or wrap <{s}> in an `overflow_x: Auto` container to fit within {d:.0}px.", .{ n.tag_name, spec.viewport.w });
            try appendDiag(gpa, aa, diagnostics, .overflow, spec, n.id, n.tag_name, n.dom_id, n.rect, msg, tip);
        }

        if (layout_box.isTapTarget(n) and (n.rect.w < 24.0 or n.rect.h < 24.0)) {
            bp.tap_violations += 1;
            const msg = try std.fmt.allocPrint(aa, "interactive tap target is {d:.0}x{d:.0}px (< 24x24px minimum) on {s}", .{ n.rect.w, n.rect.h, spec.name });
            const tip = try std.fmt.allocPrint(aa, "Increase min_w/min_h or padding on <{s}> so its bounding box is at least 24x24px.", .{n.tag_name});
            try appendDiag(gpa, aa, diagnostics, .tap_target, spec, n.id, n.tag_name, n.dom_id, n.rect, msg, tip);
        }

        const is_interactive = layout_box.isTapTarget(n) or n.focusable;
        if ((n.first_child == null or n.is_gpu_canvas or is_interactive) and n.kind != .separator and (n.rect.w <= 0.0 or n.rect.h <= 0.0)) {
            bp.zero_box_count += 1;
            const msg = try std.fmt.allocPrint(aa, "visible {s} collapsed to {d:.0}x{d:.0}px on {s}", .{ if (is_interactive) "interactive element" else "leaf", n.rect.w, n.rect.h, spec.name });
            const tip = try std.fmt.allocPrint(aa, "Ensure <{s}> has positive width and height on {s} (check w/h and parent padding).", .{ n.tag_name, spec.name });
            try appendDiag(gpa, aa, diagnostics, .zero_box, spec, n.id, n.tag_name, n.dom_id, n.rect, msg, tip);
        }

        if (a11y_tree.isUnnamedInteractive(&dom, n)) {
            bp.a11y_errors += 1;
            const msg = try std.fmt.allocPrint(aa, "interactive <{s}> lacks an accessible name on {s}", .{ n.tag_name, spec.name });
            const tip = try std.fmt.allocPrint(aa, "Add a non-empty `label: \"...\"` or `aria_label: \"...\"` prop to <{s}>.", .{n.tag_name});
            try appendDiag(gpa, aa, diagnostics, .a11y, spec, n.id, n.tag_name, n.dom_id, n.rect, msg, tip);
        }
        if (a11y_tree.isUnnamedOverlay(&dom, n)) {
            bp.a11y_errors += 1;
            const msg = try std.fmt.allocPrint(aa, "visible overlay <{s}> lacks an accessible name on {s}", .{ n.tag_name, spec.name });
            const tip = try std.fmt.allocPrint(aa, "Add `label`, `aria_label`, or `aria_labelledby` to <{s}>.", .{n.tag_name});
            try appendDiag(gpa, aa, diagnostics, .a11y, spec, n.id, n.tag_name, n.dom_id, n.rect, msg, tip);
        }
        if (a11y_tree.isEmptyFocusTrapOverlay(&dom, n)) {
            bp.a11y_errors += 1;
            const msg = try std.fmt.allocPrint(aa, "open focus-trap overlay <{s}> has zero focusable elements on {s}", .{ n.tag_name, spec.name });
            const tip = try std.fmt.allocPrint(aa, "Include at least one enabled focusable control (e.g. Close Button) inside <{s}>.", .{n.tag_name});
            try appendDiag(gpa, aa, diagnostics, .a11y, spec, n.id, n.tag_name, n.dom_id, n.rect, msg, tip);
        }
        if (n.focusable and !n.disabled and dom.isAriaHidden(n.id)) {
            bp.a11y_errors += 1;
            const msg = try std.fmt.allocPrint(aa, "focusable <{s}> is inside an aria_hidden subtree on {s}", .{ n.tag_name, spec.name });
            const tip = try std.fmt.allocPrint(aa, "Remove `aria_hidden: \"true\"` from ancestors of focusable <{s}> or disable/hide it.", .{n.tag_name});
            try appendDiag(gpa, aa, diagnostics, .a11y, spec, n.id, n.tag_name, n.dom_id, n.rect, msg, tip);
        }
    }

    if (a11y_tree.auditA11y(&dom).focus_hidden_violation) {
        bp.a11y_errors += 1;
        try appendDiag(
            gpa, aa, diagnostics, .a11y, spec, dom.focused_node orelse 0, "Focus", "", .{},
            try aa.dupe(u8, "focused element is hidden or disabled"),
            try aa.dupe(u8, "Move focus to a visible enabled element when hiding or disabling controls."),
        );
    }
    try layout_check.auditBreakpoint(gpa, aa, &dom, spec, &bp, diagnostics);
    bp.elapsed_us = if (io) |i| sys.elapsedUs(i, t0) else 0;
    return bp;
}

pub fn appendDiag(
    gpa: std.mem.Allocator,
    aa: std.mem.Allocator,
    diagnostics: *std.ArrayList(LayoutDiagnostic),
    code: DiagnosticCode,
    spec: BreakpointSpec,
    node_id: u32,
    tag_name: []const u8,
    dom_id: []const u8,
    rect: dom_sim.Rect,
    msg: []const u8,
    tip: []const u8,
) !void {
    try diagnostics.append(gpa, .{
        .code = code, .viewport_name = spec.name, .viewport_w = spec.viewport.w, .viewport_h = spec.viewport.h,
        .node_id = node_id, .tag_name = try aa.dupe(u8, tag_name), .dom_id = try aa.dupe(u8, dom_id),
        .rect = rect, .message = msg, .tip = tip,
    });
}

pub fn writeHuman(rep: *const ResponsiveReport, path: []const u8, w: anytype) !void {
    try w.print("layout[{s}] {s}:\n", .{ if (rep.ok()) "PASS" else "FAIL", path });
    for (rep.breakpoints) |bp| {
        try w.print(
            "  {s:<7} ({d}x{d}) {s}  nodes={d} overflow={d} tap={d} zero_box={d} a11y={d} ovl_ovf={d} ovl_tap={d} focus_clip={d} ({d} us)\n",
            .{ bp.name, bp.width, bp.height, if (bp.ok()) "PASS" else "FAIL", bp.node_count, bp.overflow_count, bp.tap_violations, bp.zero_box_count, bp.a11y_errors, bp.overlay_overflow_count, bp.overlay_tap_count, bp.focus_clip_count, bp.elapsed_us },
        );
    }
    for (rep.diagnostics.items) |d| {
        try w.print("  error[{s}] [{s} {d:.0}x{d:.0}] <{s}", .{ d.code.asStr(), d.viewport_name, d.viewport_w, d.viewport_h, d.tag_name });
        if (d.dom_id.len > 0) try w.print("#{s}", .{d.dom_id}) else try w.print("@{d}", .{d.node_id});
        try w.print("> rect=[{d:.0},{d:.0},{d:.0},{d:.0}]: {s}\n    tip: {s}\n", .{ d.rect.x, d.rect.y, d.rect.w, d.rect.h, d.message, d.tip });
    }
}

pub fn writeJsonField(rep: *const ResponsiveReport, w: anytype) !void {
    try w.print("\"layout\":{{\"ok\":{s},\"violations\":{d},\"breakpoints\":[", .{ if (rep.ok()) "true" else "false", rep.totalViolations() });
    for (rep.breakpoints, 0..) |bp, idx| {
        if (idx > 0) try w.writeByte(',');
        try w.writeAll("{\"name\":");
        try a11y_tree.writeJsonStrWriter(w, bp.name);
        try w.print(
            ",\"width\":{d},\"height\":{d},\"ok\":{s},\"node_count\":{d},\"overflow_count\":{d},\"viewport_overflow\":{d:.0},\"tap_violations\":{d},\"zero_box_count\":{d},\"a11y_errors\":{d},\"overlay_overflow_count\":{d},\"overlay_tap_count\":{d},\"focus_clip_count\":{d},\"elapsed_us\":{d}}}",
            .{ bp.width, bp.height, if (bp.ok()) "true" else "false", bp.node_count, bp.overflow_count, bp.viewport_overflow, bp.tap_violations, bp.zero_box_count, bp.a11y_errors, bp.overlay_overflow_count, bp.overlay_tap_count, bp.focus_clip_count, bp.elapsed_us },
        );
    }
    try w.writeAll("],\"diagnostics\":[");
    for (rep.diagnostics.items, 0..) |d, idx| {
        if (idx > 0) try w.writeByte(',');
        try w.print("{{\"code\":\"{s}\",\"viewport\":", .{d.code.asStr()});
        try a11y_tree.writeJsonStrWriter(w, d.viewport_name);
        try w.print(",\"width\":{d:.0},\"height\":{d:.0},\"node_id\":{d},\"tag\":", .{ d.viewport_w, d.viewport_h, d.node_id });
        try a11y_tree.writeJsonStrWriter(w, d.tag_name);
        try w.writeAll(",\"dom_id\":");
        try a11y_tree.writeJsonStrWriter(w, d.dom_id);
        try w.print(",\"rect\":[{d:.0},{d:.0},{d:.0},{d:.0}],\"message\":", .{ d.rect.x, d.rect.y, d.rect.w, d.rect.h });
        try a11y_tree.writeJsonStrWriter(w, d.message);
        try w.writeAll(",\"tip\":");
        try a11y_tree.writeJsonStrWriter(w, d.tip);
        try w.writeByte('}');
    }
    try w.writeAll("]}");
}

fn clipUtf8(s: []const u8, max_bytes: usize) []const u8 {
    var n = @min(s.len, max_bytes);
    while (n > 0 and n < s.len and (s[n] & 0xC0) == 0x80) : (n -= 1) {}
    return s[0..n];
}

test "responsive proof passes across 375/768/1280 for clean fixture and tests/fixtures/counter.hull" {
    const gpa, const io = .{ std.testing.allocator, std.testing.io };
    const clean_src =
        \\view CleanApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 12px, role: Main) {
        \\    Heading(label: "Responsive Dashboard")
        \\    Stack(dir: Row, wrap: Wrap, gap: 8px) { Button(id: "ok-btn", label: "Save") Input(id: "q", label: "Search") }
        \\  }
        \\}
    ;
    var unit_clean = try syntax.parseUnit(gpa, clean_src);
    defer unit_clean.deinit(gpa);
    var r1 = try proveResponsiveTimed(io, gpa, clean_src, &unit_clean);
    defer r1.deinit(gpa);
    try std.testing.expect(r1.ok());
    try std.testing.expectEqual(@as(u32, 0), r1.totalViolations());
    try std.testing.expectEqual(@as(u32, 375), r1.breakpoints[0].width);
    try std.testing.expectEqual(@as(u32, 768), r1.breakpoints[1].width);
    try std.testing.expectEqual(@as(u32, 1280), r1.breakpoints[2].width);

    const counter_src = try source_link.loadLinkedSource(io, gpa, "tests/fixtures/counter.hull");
    defer gpa.free(counter_src);
    var unit_ctr = try syntax.parseUnit(gpa, counter_src);
    defer unit_ctr.deinit(gpa);
    var r2 = try proveResponsive(gpa, counter_src, &unit_ctr);
    defer r2.deinit(gpa);
    try std.testing.expect(r2.ok());
    for (r2.breakpoints) |bp| try std.testing.expect(bp.node_count > 0);
}

test "negative oracle: fixed w: 600px button overflows mobile 375px only, tiny 12x12 fails tap target" {
    const gpa = std.testing.allocator;
    const wide_src = "view WideApp() { @dom Stack(dir: Col, pad: 16px, role: Main) { Button(id: \"wide-btn\", label: \"Wide\", w: 600px) } }";
    var uw = try syntax.parseUnit(gpa, wide_src);
    defer uw.deinit(gpa);
    var rw = try proveResponsive(gpa, wide_src, &uw);
    defer rw.deinit(gpa);
    try std.testing.expect(!rw.ok());
    try std.testing.expect(rw.byName("mobile").?.overflow_count > 0);
    try std.testing.expectEqual(@as(u32, 0), rw.byName("tablet").?.overflow_count);
    try std.testing.expectEqual(@as(u32, 0), rw.byName("desktop").?.overflow_count);
    try std.testing.expectEqual(DiagnosticCode.overflow, rw.diagnostics.items[0].code);
    try std.testing.expectEqualStrings("wide-btn", rw.diagnostics.items[0].dom_id);

    const tiny_src =
        \\view TinyApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 8px, role: Main) {
        \\    Button(id: "tiny-btn", label: "x", w: 12px, h: 12px)
        \\    Stack(id: "send-chip", data_hull_send: "ping", w: 16px, h: 16px)
        \\  }
        \\}
    ;
    var ut = try syntax.parseUnit(gpa, tiny_src);
    defer ut.deinit(gpa);
    var rt = try proveResponsive(gpa, tiny_src, &ut);
    defer rt.deinit(gpa);
    try std.testing.expect(!rt.ok());
    for (rt.breakpoints) |bp| try std.testing.expectEqual(@as(u32, 2), bp.tap_violations);
    try std.testing.expectEqual(DiagnosticCode.tap_target, rt.diagnostics.items[0].code);
}

test "negative oracle: zero-box leaf, unnamed button a11y, and scrollable container exemption" {
    const gpa = std.testing.allocator;
    const bad_src =
        \\view DefectApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 8px, role: Main) {
        \\    Text(id: "zero-txt", value: "Gone", w: 0px)
        \\    Button(id: "anon-btn")
        \\    Stack(id: "scroller", overflow: Auto) { Button(id: "scroll-wide", label: "Scrollable", w: 600px) }
        \\  }
        \\}
    ;
    var ud = try syntax.parseUnit(gpa, bad_src);
    defer ud.deinit(gpa);
    var rep = try proveResponsive(gpa, bad_src, &ud);
    defer rep.deinit(gpa);
    try std.testing.expect(!rep.ok());
    for (rep.breakpoints) |bp| {
        try std.testing.expectEqual(@as(u32, 0), bp.overflow_count);
        try std.testing.expectEqual(@as(u32, 1), bp.zero_box_count);
        try std.testing.expectEqual(@as(u32, 1), bp.a11y_errors);
    }
}
