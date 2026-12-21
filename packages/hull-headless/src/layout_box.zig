//! Deterministic Flexbox (`Row` / `Col`, `wrap`, `gap`, `pad`, `w`/`h`/`min_*`/`max_*`)
//! and Grid box layout solver for `HeadlessDom`, computing exact `(x, y, w, h)` bounding
//! rectangles and detecting overflow, zero-size, small tap-target, and overlap bugs in us.

const std = @import("std");
const dom_sim = @import("dom_sim.zig");
const metrics = @import("layout_metrics.zig");

const HeadlessDom = dom_sim.HeadlessDom;
const HeadlessNode = dom_sim.HeadlessNode;
const Rect = dom_sim.Rect;
const Size = metrics.Size;
const clampOpt = metrics.clampOpt;

pub const IssueKind = enum(u8) {
    overflow_x,
    zero_size,
    small_tap_target,
    overlapping_tap_target,
};

pub const LayoutIssue = struct {
    kind: IssueKind,
    node_id: u32,
    other_node_id: ?u32 = null,
    rect: Rect,
};

pub const LayoutAudit = struct {
    visible_nodes: u32 = 0,
    content_height: f32 = 0,
    overflow_count: u32 = 0,
    viewport_overflow: f32 = 0,
    zero_size_count: u32 = 0,
    small_tap_target_count: u32 = 0,
    overlapping_tap_targets: u32 = 0,
    issues: std.ArrayList(LayoutIssue) = .empty,

    pub fn deinit(self: *LayoutAudit, gpa: std.mem.Allocator) void {
        self.issues.deinit(gpa);
    }
};

pub fn solve(gpa: std.mem.Allocator, dom: *HeadlessDom) !LayoutAudit {
    for (dom.nodes.items) |*n| n.rect = .{};

    var y_cursor: f32 = 0;
    for (dom.root_nodes.items) |rid| {
        if (dom.nodes.items[rid].hidden) continue;
        const used = try layoutSubtree(gpa, dom, rid, 0, y_cursor, dom.viewport.w, null);
        y_cursor += used.h;
    }

    // Position any visible modal overlays using responsive width/insets
    for (dom.nodes.items) |*n| {
        if (!dom.isNodeVisible(n.id)) continue;
        if ((n.kind == .dialog or n.kind == .popover) and n.open) {
            const vp_w = dom.viewport.w;
            const st = n.style;
            const left_px = st.left.resolve(vp_w);
            const right_px = st.right.resolve(vp_w);
            const w_px = st.w_len.resolve(vp_w) orelse st.w;
            const min_w_px = st.min_w_len.resolve(vp_w) orelse st.min_w;
            const max_w_px = st.max_w_len.resolve(vp_w) orelse st.max_w;
            const base_w: f32 = if (w_px) |ew|
                ew
            else if (left_px != null and right_px != null)
                @max(0.0, vp_w - left_px.? - right_px.?)
            else
                @min(@max(vp_w - 32.0, 0.0), @max(min_w_px, 400.0));
            const ow = clampOpt(base_w, min_w_px, max_w_px);
            const ox: f32 = if (left_px != null and right_px != null and w_px == null)
                left_px.?
            else if (right_px != null and left_px == null)
                vp_w - right_px.? - ow
            else
                @max(16.0, (vp_w - ow) * 0.5);
            const oy: f32 = 64.0;
            _ = try layoutSubtree(gpa, dom, n.id, ox, oy, ow, null);
        }
    }

    var audit: LayoutAudit = .{};
    errdefer audit.deinit(gpa);
    try auditGeometry(gpa, dom, &audit);
    return audit;
}

fn layoutSubtree(
    gpa: std.mem.Allocator,
    dom: *HeadlessDom,
    node_id: u32,
    x: f32,
    y: f32,
    avail_w: f32,
    forced_h: ?f32,
) std.mem.Allocator.Error!Size {
    const n = dom.nodes.items[node_id];
    if (n.hidden) {
        dom.nodes.items[node_id].rect = .{};
        return .{ .w = 0, .h = 0 };
    }

    var vis_children: std.ArrayList(u32) = .empty;
    defer vis_children.deinit(gpa);
    var ch = n.first_child;
    while (ch) |cid| : (ch = dom.nodes.items[cid].next_sibling) {
        const cn = &dom.nodes.items[cid];
        if (cn.hidden) continue;
        if ((cn.kind == .dialog or cn.kind == .popover) and cn.open) continue;
        try vis_children.append(gpa, cid);
    }

    const st = n.style;
    const max_w_lim = if (st.max_w) |mw| @min(avail_w, mw) else avail_w;

    // Leaf node (or GPU canvas / separator / slider / input)
    if (vis_children.items.len == 0 or n.is_gpu_canvas) {
        const unbreakable = metrics.isUnbreakableNode(dom, node_id);
        const sz = metrics.intrinsicLeafSize(&n, max_w_lim, unbreakable);
        const clamped_w = clampOpt(sz.w, st.min_w, st.max_w orelse @max(max_w_lim, st.min_w));
        const final_w = if (st.w) |ew|
            clampOpt(ew, st.min_w, st.max_w)
        else if (unbreakable and !st.clips_x)
            @max(clamped_w, sz.w)
        else
            clamped_w;
        const base_h = forced_h orelse st.h orelse sz.h;
        const final_h = clampOpt(base_h, st.min_h, st.max_h);
        dom.nodes.items[node_id].rect = .{ .x = x, .y = y, .w = final_w, .h = final_h };
        return .{ .w = final_w, .h = final_h };
    }

    // Container node
    const box_w = if (st.w) |ew|
        clampOpt(ew, st.min_w, st.max_w)
    else
        clampOpt(max_w_lim, st.min_w, st.max_w);
    const pad_x = st.pad_x;
    const pad_y = st.pad_y;
    const inner_w = @max(0.0, box_w - pad_x * 2.0);
    const gap = st.gap;
    const row_h_hint: ?f32 = if (n.window_row_height > 0) @floatFromInt(n.window_row_height) else null;

    var content_w: f32 = 0;
    var content_h: f32 = 0;

    if (st.is_grid) {
        const cols: u16 = if (st.grid_cols > 0) st.grid_cols else 2;
        const cols_f: f32 = @floatFromInt(cols);
        const cell_w = @max(1.0, (inner_w - gap * (cols_f - 1.0)) / cols_f);
        var cur_y = y + pad_y;
        var row_max_h: f32 = 0;
        for (vis_children.items, 0..) |cid, idx| {
            const col_i = idx % cols;
            if (col_i == 0 and idx > 0) {
                cur_y += row_max_h + gap;
                row_max_h = 0;
            }
            const cx = x + pad_x + @as(f32, @floatFromInt(col_i)) * (cell_w + gap);
            const csz = try layoutSubtree(gpa, dom, cid, cx, cur_y, cell_w, row_h_hint);
            if (csz.h > row_max_h) row_max_h = csz.h;
        }
        content_w = inner_w;
        content_h = (cur_y - (y + pad_y)) + row_max_h;
    } else if (st.dir == .row) {
        var est_ws = try gpa.alloc(f32, vis_children.items.len);
        defer gpa.free(est_ws);
        var min_ws = try gpa.alloc(f32, vis_children.items.len);
        defer gpa.free(min_ws);
        var sum_w: f32 = 0;
        var sum_min_w: f32 = 0;
        for (vis_children.items, 0..) |cid, idx| {
            min_ws[idx] = metrics.estimateMinContentWidth(dom, cid);
            est_ws[idx] = @max(metrics.estimatePreferredWidth(dom, cid, inner_w), min_ws[idx]);
            sum_w += est_ws[idx];
            sum_min_w += min_ws[idx];
        }
        const total_gaps = if (vis_children.items.len > 1) gap * @as(f32, @floatFromInt(vis_children.items.len - 1)) else 0;
        const slack = sum_w - sum_min_w;
        const avail_slack = inner_w - total_gaps - sum_min_w;

        var cur_x = x + pad_x;
        var cur_y = y + pad_y;
        var line_h: f32 = 0;
        var max_line_w: f32 = 0;

        for (vis_children.items, 0..) |cid, idx| {
            const child_avail = if (st.wrap)
                @min(est_ws[idx], inner_w)
            else if (sum_w + total_gaps <= inner_w)
                est_ws[idx]
            else if (avail_slack > 0 and slack > 0)
                min_ws[idx] + (est_ws[idx] - min_ws[idx]) * (avail_slack / slack)
            else
                min_ws[idx];
            if (st.wrap and cur_x > x + pad_x and (cur_x - (x + pad_x)) + child_avail > inner_w + 0.5) {
                const used_w = (cur_x - (x + pad_x)) - gap;
                if (used_w > max_line_w) max_line_w = used_w;
                cur_x = x + pad_x;
                cur_y += line_h + gap;
                line_h = 0;
            }
            const csz = try layoutSubtree(gpa, dom, cid, cur_x, cur_y, child_avail, row_h_hint);
            cur_x += csz.w + gap;
            if (csz.h > line_h) line_h = csz.h;
        }
        const last_line_w = if (cur_x > x + pad_x) (cur_x - (x + pad_x)) - gap else 0;
        if (last_line_w > max_line_w) max_line_w = last_line_w;
        content_w = max_line_w;
        content_h = (cur_y - (y + pad_y)) + line_h;
    } else {
        // Flex column
        var cur_y = y + pad_y;
        for (vis_children.items, 0..) |cid, idx| {
            if (idx > 0) cur_y += gap;
            const csz = try layoutSubtree(gpa, dom, cid, x + pad_x, cur_y, inner_w, row_h_hint);
            if (csz.w > content_w) content_w = csz.w;
            cur_y += csz.h;
        }
        content_h = cur_y - (y + pad_y);
    }

    const fit_w = if (st.w != null)
        box_w
    else if (isIntrinsicInlineContainer(&n))
        clampOpt(@max(st.min_w, content_w + pad_x * 2.0), st.min_w, st.max_w orelse @max(max_w_lim, st.min_w))
    else
        box_w;
    const natural_h = content_h + pad_y * 2.0;
    const final_h = clampOpt(forced_h orelse st.h orelse natural_h, st.min_h, st.max_h);
    dom.nodes.items[node_id].rect = .{ .x = x, .y = y, .w = fit_w, .h = final_h };
    return .{ .w = fit_w, .h = final_h };
}

fn isIntrinsicInlineContainer(n: *const HeadlessNode) bool {
    return n.kind == .button or n.kind == .checkbox or n.kind == .switch_el or n.kind == .badge or
        std.mem.eql(u8, n.role, "tablist") or std.mem.eql(u8, n.role, "radiogroup");
}

fn auditGeometry(gpa: std.mem.Allocator, dom: *const HeadlessDom, audit: *LayoutAudit) !void {
    for (dom.nodes.items) |*n| {
        if (!dom.isNodeVisible(n.id)) continue;
        audit.visible_nodes += 1;
        const bottom = n.rect.y + n.rect.h;
        if (bottom > audit.content_height) audit.content_height = bottom;

        if (!hasClippingAncestor(dom, n.id) and (n.rect.x < -0.5 or n.rect.x + n.rect.w > dom.viewport.w + 1.0)) {
            const ovf_px: f32 = @max(if (n.rect.x < 0) -n.rect.x else 0.0, (n.rect.x + n.rect.w) - dom.viewport.w);
            if (ovf_px > audit.viewport_overflow) audit.viewport_overflow = ovf_px;
            audit.overflow_count += 1;
            try audit.issues.append(gpa, .{ .kind = .overflow_x, .node_id = n.id, .rect = n.rect });
        }
        if (n.kind != .separator and (n.rect.w <= 0 or n.rect.h <= 0)) {
            audit.zero_size_count += 1;
            try audit.issues.append(gpa, .{ .kind = .zero_size, .node_id = n.id, .rect = n.rect });
        }
        if (isTapTarget(n) and (n.rect.w < 24.0 or n.rect.h < 24.0)) {
            audit.small_tap_target_count += 1;
            try audit.issues.append(gpa, .{ .kind = .small_tap_target, .node_id = n.id, .rect = n.rect });
        }

        if (isTapTarget(n)) {
            var sib = n.next_sibling;
            while (sib) |sid| : (sib = dom.nodes.items[sid].next_sibling) {
                const sn = &dom.nodes.items[sid];
                if (!dom.isNodeVisible(sid) or !isTapTarget(sn)) continue;
                if (rectsOverlap(n.rect, sn.rect)) {
                    audit.overlapping_tap_targets += 1;
                    try audit.issues.append(gpa, .{
                        .kind = .overlapping_tap_target,
                        .node_id = n.id,
                        .other_node_id = sid,
                        .rect = n.rect,
                    });
                }
            }
        }
    }
}

pub fn hasClippingAncestor(dom: *const HeadlessDom, node_id: u32) bool {
    var cur = dom.nodes.items[node_id].parent;
    while (cur) |cid| {
        const st = dom.nodes.items[cid].style;
        if (st.clips_x or st.scrollable) return true;
        cur = dom.nodes.items[cid].parent;
    }
    return false;
}

pub fn isScrollable(dom: *const HeadlessDom, node_id: u32) bool {
    const n = &dom.nodes.items[node_id];
    if ((n.style.clips_x or n.style.scrollable) and n.style.w == null) return true;
    return hasClippingAncestor(dom, node_id);
}

pub fn isTapTarget(n: *const HeadlessNode) bool {
    if (n.disabled) return false;
    if (n.has_slab_send) return true;
    if (std.ascii.eqlIgnoreCase(n.tag_name, "A") or std.ascii.eqlIgnoreCase(n.tag_name, "Link") or std.ascii.eqlIgnoreCase(n.role, "link")) return true;
    return switch (n.kind) {
        .button, .checkbox, .switch_el, .slider, .input, .textarea, .select_el => true,
        else => std.mem.eql(u8, n.role, "button") or std.mem.eql(u8, n.role, "tab") or
            std.mem.eql(u8, n.role, "radio") or std.mem.eql(u8, n.role, "menuitem") or
            std.mem.eql(u8, n.role, "option") or std.mem.eql(u8, n.role, "checkbox") or
            std.mem.eql(u8, n.role, "switch") or std.mem.eql(u8, n.role, "combobox") or
            std.mem.eql(u8, n.role, "slider"),
    };
}

fn rectsOverlap(a: Rect, b: Rect) bool {
    const ox = @min(a.x + a.w, b.x + b.w) - @max(a.x, b.x);
    const oy = @min(a.y + a.h, b.y + b.h) - @max(a.y, b.y);
    return ox > 1.0 and oy > 1.0;
}
