//! Deterministic zero-browser SVG visual snapshot renderer for `HeadlessDom`.
//! Uses resolved light/dark theme hex tokens, rounded rectangles, borders,
//! focus rings, clipped text labels, and `@canvas Canvas` region diagrams in < 1 ms.

const std = @import("std");
const dom_sim = @import("dom_sim.zig");
const layout_box = @import("layout_box.zig");

const HeadlessDom = dom_sim.HeadlessDom;
const HeadlessNode = dom_sim.HeadlessNode;

pub fn renderSvgAlloc(
    gpa: std.mem.Allocator,
    dom: *const HeadlessDom,
    audit: ?*const layout_box.LayoutAudit,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try writeSvg(gpa, &out, dom, audit);
    return out.toOwnedSlice(gpa);
}

pub fn writeSvg(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    dom: *const HeadlessDom,
    audit: ?*const layout_box.LayoutAudit,
) !void {
    const pal = Palette.fromDom(dom);
    const w = @max(finiteOrZero(dom.viewport.w), 320.0);
    const content_h: f32 = finiteOrZero(if (audit) |a| a.content_height else computeContentHeight(dom));
    const h = std.math.clamp(@max(finiteOrZero(dom.viewport.h), content_h + 24.0), 200.0, 12000.0);

    try appendFmt(
        gpa,
        out,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{d:.0}\" height=\"{d:.0}\" viewBox=\"0 0 {d:.0} {d:.0}\">\n" ++
            "  <style>text{{font-family:-apple-system,BlinkMacSystemFont,'Inter',sans-serif;dominant-baseline:central;}}</style>\n" ++
            "  <rect x=\"0\" y=\"0\" width=\"{d:.0}\" height=\"{d:.0}\" fill=\"",
        .{ w, h, w, h, w, h },
    );
    try writeXmlAttr(gpa, out, pal.bg);
    try out.appendSlice(gpa, "\"/>\n");

    // Pass 1: normal flow nodes
    for (dom.root_nodes.items) |rid| {
        try renderSubtree(gpa, out, dom, rid, pal, false);
    }
    // Pass 2: open visible overlays on top
    for (dom.nodes.items) |*n| {
        if (dom.isNodeVisible(n.id) and (n.kind == .dialog or n.kind == .popover) and n.open) {
            try renderSubtree(gpa, out, dom, n.id, pal, true);
        }
    }

    try out.appendSlice(gpa, "</svg>\n");
}

const Palette = struct {
    bg: []const u8,
    surface: []const u8,
    fg: []const u8,
    muted_fg: []const u8,
    border: []const u8,
    primary: []const u8,
    ring: []const u8,
    gpu_fill: []const u8,
    gpu_stroke: []const u8,

    fn fromDom(dom: *const HeadlessDom) Palette {
        const dark = dom.is_dark;
        return .{
            .bg = pick(dom.canvas_bg_hex, if (dark) "#09090b" else "#fafafa"),
            .surface = if (dark) "#141821" else "#ffffff",
            .fg = pick(dom.canvas_fg_hex, if (dark) "#fafafa" else "#09090b"),
            .muted_fg = if (dark) "#a1a1aa" else "#71717a",
            .border = pick(dom.canvas_border_hex, if (dark) "#27272a" else "#e4e4e7"),
            .primary = pick(dom.canvas_primary_hex, if (dark) "#e4e4e7" else "#18181b"),
            .ring = pick(dom.canvas_ring_hex, "#2563eb"),
            .gpu_fill = if (dark) "#111827" else "#f1f5f9",
            .gpu_stroke = pick(dom.canvas_primary_hex, "#0ea5e9"),
        };
    }
};

fn renderSubtree(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    dom: *const HeadlessDom,
    node_id: u32,
    pal: Palette,
    is_overlay_pass: bool,
) std.mem.Allocator.Error!void {
    const n = &dom.nodes.items[node_id];
    if (n.hidden) return;
    if (!is_overlay_pass and (n.kind == .dialog or n.kind == .popover) and n.open) return;

    const r = n.rect;
    if (r.w > 0 and r.h > 0) {
        try renderNodeBox(gpa, out, dom, n, pal);
    }

    var ch = n.first_child;
    while (ch) |cid| : (ch = dom.nodes.items[cid].next_sibling) {
        try renderSubtree(gpa, out, dom, cid, pal, false);
    }
}

fn renderNodeBox(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    dom: *const HeadlessDom,
    n: *const HeadlessNode,
    pal: Palette,
) !void {
    const r = n.rect;
    const is_focused = dom.focused_node != null and dom.focused_node.? == n.id;
    const rx = if (n.style.radius > 0) @min(n.style.radius, @min(r.w, r.h) * 0.5) else defaultRadius(n);

    const fill = resolveFill(n, pal);
    const stroke = resolveStroke(n, pal);
    const fg = if (n.style.fg_hex.len > 0) n.style.fg_hex else pal.fg;

    if (n.is_gpu_canvas) {
        try appendFmt(gpa, out, "  <g data-id=\"{d}\" data-gpu-canvas=\"1\">\n    <rect x=\"{d:.1}\" y=\"{d:.1}\" width=\"{d:.1}\" height=\"{d:.1}\" rx=\"{d:.1}\" fill=\"", .{
            n.id, r.x, r.y, r.w, r.h, @max(rx, 6.0),
        });
        try writeXmlAttr(gpa, out, pick(n.style.bg_hex, pal.gpu_fill));
        try out.appendSlice(gpa, "\" stroke=\"");
        try writeXmlAttr(gpa, out, pal.gpu_stroke);
        try out.appendSlice(gpa, "\" stroke-width=\"1.5\"/>\n");
        // Subtle deterministic waveform preview polyline inside @canvas Canvas
        const gx0 = r.x + 12.0;
        const gy_mid = r.y + r.h * 0.58;
        const gw = @max(r.w - 24.0, 20.0);
        const amp = @min(r.h * 0.22, 36.0);
        try out.appendSlice(gpa, "    <polyline fill=\"none\" stroke=\"");
        try writeXmlAttr(gpa, out, pal.gpu_stroke);
        try appendFmt(
            gpa,
            out,
            "\" stroke-width=\"2\" points=\"{d:.1},{d:.1} {d:.1},{d:.1} {d:.1},{d:.1} {d:.1},{d:.1} {d:.1},{d:.1}\"/>\n",
            .{
                gx0,             gy_mid,
                gx0 + gw * 0.25, gy_mid - amp,
                gx0 + gw * 0.50, gy_mid + amp * 0.5,
                gx0 + gw * 0.75, gy_mid - amp * 0.7,
                gx0 + gw,        gy_mid - amp * 0.2,
            },
        );
        const cap = if (n.name.len > 0) n.name else "GPU Canvas";
        try appendFmt(gpa, out, "    <text x=\"{d:.1}\" y=\"{d:.1}\" font-size=\"12\" fill=\"", .{ r.x + 12.0, r.y + 18.0 });
        try writeXmlAttr(gpa, out, fg);
        try out.appendSlice(gpa, "\">[GPU] ");
        try writeXmlEscaped(gpa, out, cap, maxCharsForWidth(r.w - 64.0, 12.0));
        try out.appendSlice(gpa, "</text>\n  </g>\n");
        return;
    }

    const draw_box = !std.mem.eql(u8, fill, "none") or !std.mem.eql(u8, stroke, "none") or is_focused;
    if (draw_box) {
        try appendFmt(gpa, out, "  <rect x=\"{d:.1}\" y=\"{d:.1}\" width=\"{d:.1}\" height=\"{d:.1}\" rx=\"{d:.1}\" fill=\"", .{
            r.x, r.y, r.w, r.h, rx,
        });
        try writeXmlAttr(gpa, out, fill);
        try out.appendSlice(gpa, "\" stroke=\"");
        try writeXmlAttr(gpa, out, stroke);
        try appendFmt(gpa, out, "\" stroke-width=\"{s}\"/>\n", .{if (std.mem.eql(u8, stroke, "none")) "0" else "1"});
    }

    if (is_focused) {
        try appendFmt(gpa, out, "  <rect x=\"{d:.1}\" y=\"{d:.1}\" width=\"{d:.1}\" height=\"{d:.1}\" rx=\"{d:.1}\" fill=\"none\" stroke=\"", .{
            r.x - 2.0, r.y - 2.0, r.w + 4.0, r.h + 4.0, rx + 2.0,
        });
        try writeXmlAttr(gpa, out, pal.ring);
        try out.appendSlice(gpa, "\" stroke-width=\"2\"/>\n");
    }

    if (n.kind == .progress or n.kind == .slider) {
        const frac = if (n.val_max > n.val_min) std.math.clamp((finiteOrZero(n.val_now) - n.val_min) / (n.val_max - n.val_min), 0.0, 1.0) else 0.5;
        const fill_w = @max(4.0, r.w * frac);
        try appendFmt(gpa, out, "  <rect x=\"{d:.1}\" y=\"{d:.1}\" width=\"{d:.1}\" height=\"{d:.1}\" rx=\"{d:.1}\" fill=\"", .{
            r.x, r.y, fill_w, r.h, rx,
        });
        try writeXmlAttr(gpa, out, pal.primary);
        try out.appendSlice(gpa, "\"/>\n");
    }

    if (shouldRenderText(n)) {
        const label = if (n.value_text.len > 0 and (n.kind == .text or n.kind == .input or n.kind == .textarea))
            n.value_text
        else
            n.name;
        if (label.len > 0) {
            const fs = std.math.clamp(n.style.font_size, 10.0, 24.0);
            const tx = r.x + @max(n.style.pad_x, 8.0);
            const ty = r.y + r.h * 0.5;
            const max_chars = maxCharsForWidth(r.w - 12.0, fs);
            if (max_chars > 0) {
                try appendFmt(gpa, out, "  <text x=\"{d:.1}\" y=\"{d:.1}\" font-size=\"{d:.0}\" fill=\"", .{ tx, ty, fs });
                try writeXmlAttr(gpa, out, fg);
                try out.appendSlice(gpa, "\">");
                try writeXmlEscaped(gpa, out, label, max_chars);
                try out.appendSlice(gpa, "</text>\n");
            }
        }
    }
}

fn shouldRenderText(n: *const HeadlessNode) bool {
    return switch (n.kind) {
        .button, .heading, .text, .badge, .label, .input, .textarea, .checkbox, .switch_el, .avatar => true,
        else => false,
    };
}

fn resolveFill(n: *const HeadlessNode, pal: Palette) []const u8 {
    if (n.style.bg_hex.len > 0) return n.style.bg_hex;
    return switch (n.kind) {
        .button, .checkbox, .switch_el, .input, .textarea, .dialog, .popover => pal.surface,
        .badge, .progress, .slider => pal.border,
        .separator => pal.border,
        else => "none",
    };
}

fn resolveStroke(n: *const HeadlessNode, pal: Palette) []const u8 {
    if (n.style.border_hex.len > 0) return n.style.border_hex;
    return switch (n.kind) {
        .button, .checkbox, .switch_el, .input, .textarea, .dialog, .popover, .section, .header, .aside => pal.border,
        else => "none",
    };
}

fn defaultRadius(n: *const HeadlessNode) f32 {
    return switch (n.kind) {
        .button, .input, .textarea, .checkbox => 6.0,
        .switch_el, .badge, .slider, .progress => 12.0,
        .dialog, .popover, .section, .header, .aside => 8.0,
        .avatar => 18.0,
        else => 0.0,
    };
}

fn computeContentHeight(dom: *const HeadlessDom) f32 {
    var max_y: f32 = 0;
    for (dom.nodes.items) |*n| {
        if (!dom.isNodeVisible(n.id)) continue;
        const b = n.rect.y + n.rect.h;
        if (b > max_y) max_y = b;
    }
    return max_y;
}

fn maxCharsForWidth(w: f32, font_size: f32) usize {
    if (w <= 4.0) return 0;
    const est = @as(usize, @intFromFloat(@max(1.0, w / (font_size * 0.54))));
    return @min(est, 120);
}

fn pick(a: []const u8, fallback: []const u8) []const u8 {
    return if (a.len > 0) a else fallback;
}

fn finiteOrZero(v: f32) f32 {
    return if (std.math.isFinite(v)) v else 0.0;
}

fn writeXmlAttr(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try writeXmlEscaped(gpa, out, s, s.len);
}

fn writeXmlEscaped(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8, limit: usize) !void {
    var n = @min(s.len, limit);
    while (n > 0 and n < s.len and (s[n] & 0xC0) == 0x80) : (n -= 1) {}
    for (s[0..n]) |c| {
        switch (c) {
            '&' => try out.appendSlice(gpa, "&amp;"),
            '<' => try out.appendSlice(gpa, "&lt;"),
            '>' => try out.appendSlice(gpa, "&gt;"),
            '"' => try out.appendSlice(gpa, "&quot;"),
            '\'' => try out.appendSlice(gpa, "&apos;"),
            else => if (c >= 0x20 and c != 0x7f) try out.append(gpa, c),
        }
    }
}

fn appendFmt(gpa: std.mem.Allocator, out: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) std.mem.Allocator.Error!void {
    var stack_buf: [512]u8 = undefined;
    if (std.fmt.bufPrint(&stack_buf, fmt, args)) |slice| {
        try out.appendSlice(gpa, slice);
    } else |_| {
        const heap = try std.fmt.allocPrint(gpa, fmt, args);
        defer gpa.free(heap);
        try out.appendSlice(gpa, heap);
    }
}
