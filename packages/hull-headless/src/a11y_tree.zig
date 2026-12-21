//! Deterministic Accessibility Tree + Computed Geometry JSON serializer and
//! runtime A11y invariant auditor for `HeadlessDom`.

const std = @import("std");
const dom_sim = @import("dom_sim.zig");
const layout_box = @import("layout_box.zig");

const HeadlessDom = dom_sim.HeadlessDom;
const HeadlessNode = dom_sim.HeadlessNode;

pub const A11yAudit = struct {
    total_nodes: u32 = 0,
    visible_nodes: u32 = 0,
    focusable_nodes: u32 = 0,
    interactive_unnamed: u32 = 0,
    focus_hidden_violation: bool = false,
    landmark_count: u32 = 0,
    has_main_landmark: bool = false,
    live_regions: u32 = 0,
    unnamed_overlays: u32 = 0,
    empty_focus_trap_overlays: u32 = 0,
    aria_hidden_focusable: u32 = 0,

    pub fn ok(self: A11yAudit) bool {
        return self.interactive_unnamed == 0 and
            !self.focus_hidden_violation and
            self.unnamed_overlays == 0 and
            self.empty_focus_trap_overlays == 0 and
            self.aria_hidden_focusable == 0;
    }
};

pub fn auditA11y(dom: *const HeadlessDom) A11yAudit {
    var out: A11yAudit = .{ .total_nodes = @intCast(dom.nodes.items.len) };
    for (dom.nodes.items) |*n| {
        const vis = dom.isNodeVisible(n.id);
        const a11y_hidden = dom.isAriaHidden(n.id);
        if (vis) out.visible_nodes += 1;
        if (vis and n.focusable and !n.disabled) {
            out.focusable_nodes += 1;
            if (a11y_hidden) out.aria_hidden_focusable += 1;
        }
        if (vis and !a11y_hidden) {
            if (isLandmark(n)) {
                out.landmark_count += 1;
                if (std.ascii.eqlIgnoreCase(n.role, "main")) out.has_main_landmark = true;
            }
            if (isLiveRegion(n)) out.live_regions += 1;
            if (isUnnamedOverlay(dom, n)) out.unnamed_overlays += 1;
            if (isEmptyFocusTrapOverlay(dom, n)) out.empty_focus_trap_overlays += 1;
        }
        if (isUnnamedInteractive(dom, n)) {
            out.interactive_unnamed += 1;
        }
    }
    if (dom.focused_node) |fid| {
        if (fid >= dom.nodes.items.len or !dom.isNodeVisible(fid) or dom.isAriaHidden(fid) or dom.nodes.items[fid].disabled) {
            out.focus_hidden_violation = true;
        }
    }
    return out;
}

pub fn toJsonAlloc(gpa: std.mem.Allocator, dom: *const HeadlessDom, layout_audit: ?*const layout_box.LayoutAudit) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    try writeJson(gpa, &buf, dom, layout_audit);
    return buf.toOwnedSlice(gpa);
}

pub fn writeJson(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    dom: *const HeadlessDom,
    layout_audit: ?*const layout_box.LayoutAudit,
) !void {
    const a11y = auditA11y(dom);
    try appendFmt(gpa, out, "{{\"viewport\":[{d:.0},{d:.0}],\"node_count\":{d},\"visible_count\":{d},\"focusable_count\":{d},\"landmark_count\":{d},\"live_region_count\":{d},", .{
        finiteOrZero(dom.viewport.w), finiteOrZero(dom.viewport.h), a11y.total_nodes, a11y.visible_nodes, a11y.focusable_nodes, a11y.landmark_count, a11y.live_regions,
    });
    if (dom.focused_node) |fid| {
        try appendFmt(gpa, out, "\"focused_node\":{d},", .{fid});
    } else {
        try out.appendSlice(gpa, "\"focused_node\":null,");
    }
    if (layout_audit) |la| {
        try appendFmt(gpa, out, "\"layout\":{{\"content_height\":{d:.0},\"overflow\":{d},\"zero_size\":{d},\"small_tap_targets\":{d},\"overlapping_tap_targets\":{d}}},", .{
            finiteOrZero(la.content_height), la.overflow_count, la.zero_size_count, la.small_tap_target_count, la.overlapping_tap_targets,
        });
    }
    try out.appendSlice(gpa, "\"tree\":[");
    for (dom.root_nodes.items, 0..) |rid, idx| {
        if (idx > 0) try out.append(gpa, ',');
        try writeNodeJson(gpa, out, dom, rid);
    }
    try out.appendSlice(gpa, "]}");
}

fn writeNodeJson(gpa: std.mem.Allocator, out: *std.ArrayList(u8), dom: *const HeadlessDom, node_id: u32) std.mem.Allocator.Error!void {
    const n = &dom.nodes.items[node_id];
    const focused = dom.focused_node != null and dom.focused_node.? == node_id;

    try appendFmt(gpa, out, "{{\"id\":{d},", .{n.id});
    if (n.dom_id.len > 0) {
        try out.appendSlice(gpa, "\"dom_id\":");
        try writeJsonStr(gpa, out, n.dom_id);
        try out.append(gpa, ',');
    }
    try out.appendSlice(gpa, "\"role\":");
    try writeJsonStr(gpa, out, n.role);
    try out.appendSlice(gpa, ",\"name\":");
    try writeJsonStr(gpa, out, n.name);
    try appendFmt(gpa, out, ",\"focusable\":{s},\"focused\":{s},\"expanded\":", .{
        boolStr(n.focusable), boolStr(focused),
    });
    try writeOptBool(gpa, out, n.expanded);
    try out.appendSlice(gpa, ",\"selected\":");
    try writeOptBool(gpa, out, n.selected);
    try out.appendSlice(gpa, ",\"checked\":");
    try writeOptBool(gpa, out, n.checked);
    try appendFmt(gpa, out, ",\"hidden\":{s}", .{boolStr(n.hidden)});
    if (n.disabled) try out.appendSlice(gpa, ",\"disabled\":true");
    if (n.aria_hidden) try out.appendSlice(gpa, ",\"aria_hidden\":true");
    if (n.aria_modal) |m| try appendFmt(gpa, out, ",\"aria_modal\":{s}", .{boolStr(m)});
    const eff_live = effectiveAriaLive(n);
    if (eff_live.len > 0) try writeJsonKv(gpa, out, ",\"aria_live\":", eff_live);
    if (n.aria_labelledby.len > 0) try writeJsonKv(gpa, out, ",\"aria_labelledby\":", n.aria_labelledby);
    if (n.aria_describedby.len > 0) try writeJsonKv(gpa, out, ",\"aria_describedby\":", n.aria_describedby);
    if (n.aria_controls.len > 0) try writeJsonKv(gpa, out, ",\"aria_controls\":", n.aria_controls);
    if (n.aria_haspopup.len > 0) try writeJsonKv(gpa, out, ",\"aria_haspopup\":", n.aria_haspopup);
    if (n.aria_current.len > 0) try writeJsonKv(gpa, out, ",\"aria_current\":", n.aria_current);

    if (n.kind == .slider or n.behaviors.slider) {
        try appendFmt(gpa, out, ",\"value_now\":{d:.0}", .{finiteOrZero(n.val_now)});
    }
    if (n.is_gpu_canvas) {
        try out.appendSlice(gpa, ",\"gpu_canvas\":true");
    }
    if (n.behavior_raw.len > 0) try writeJsonKv(gpa, out, ",\"behavior\":", n.behavior_raw);
    if (n.motion_raw.len > 0) try writeJsonKv(gpa, out, ",\"motion\":", n.motion_raw);
    try appendFmt(gpa, out, ",\"rect\":[{d:.0},{d:.0},{d:.0},{d:.0}]", .{
        finiteOrZero(n.rect.x), finiteOrZero(n.rect.y), finiteOrZero(n.rect.w), finiteOrZero(n.rect.h),
    });

    if (n.first_child != null) {
        try out.appendSlice(gpa, ",\"children\":[");
        var ch = n.first_child;
        var first = true;
        while (ch) |cid| : (ch = dom.nodes.items[cid].next_sibling) {
            if (!first) try out.append(gpa, ',');
            first = false;
            try writeNodeJson(gpa, out, dom, cid);
        }
        try out.append(gpa, ']');
    }
    try out.append(gpa, '}');
}

pub fn isUnnamedInteractive(dom: *const HeadlessDom, n: *const HeadlessNode) bool {
    if (!dom.isNodeVisible(n.id) or dom.isAriaHidden(n.id) or !isInteractiveControl(n)) return false;
    if (n.name.len > 0 or n.value_text.len > 0) return false;
    if (supportsNameFromContent(n) and hasVisibleTextDescendant(dom, n.id)) return false;
    return true;
}

pub fn isInteractiveControl(n: *const HeadlessNode) bool {
    if (std.ascii.eqlIgnoreCase(n.tag_name, "A") or std.ascii.eqlIgnoreCase(n.tag_name, "Link") or std.ascii.eqlIgnoreCase(n.role, "link")) return true;
    return switch (n.kind) {
        .button, .input, .textarea, .checkbox, .switch_el, .slider, .select_el => true,
        else => std.mem.eql(u8, n.role, "button") or std.mem.eql(u8, n.role, "tab") or
            std.mem.eql(u8, n.role, "menuitem") or std.mem.eql(u8, n.role, "option") or
            std.mem.eql(u8, n.role, "radio") or std.mem.eql(u8, n.role, "checkbox") or
            std.mem.eql(u8, n.role, "switch") or std.mem.eql(u8, n.role, "slider") or
            std.mem.eql(u8, n.role, "combobox"),
    };
}

pub fn isLandmark(n: *const HeadlessNode) bool {
    const r = n.role;
    if (std.ascii.eqlIgnoreCase(r, "main") or std.ascii.eqlIgnoreCase(r, "banner") or
        std.ascii.eqlIgnoreCase(r, "navigation") or std.ascii.eqlIgnoreCase(r, "complementary") or
        std.ascii.eqlIgnoreCase(r, "contentinfo") or std.ascii.eqlIgnoreCase(r, "search")) return true;
    return std.ascii.eqlIgnoreCase(r, "region") and n.name.len > 0;
}

pub fn isLiveRegion(n: *const HeadlessNode) bool {
    const live = effectiveAriaLive(n);
    return live.len > 0 and !std.ascii.eqlIgnoreCase(live, "off");
}

pub fn isUnnamedOverlay(dom: *const HeadlessDom, n: *const HeadlessNode) bool {
    if (!dom.isNodeVisible(n.id) or dom.isAriaHidden(n.id)) return false;
    const is_ovl = n.kind == .dialog or std.ascii.eqlIgnoreCase(n.role, "dialog") or
        std.ascii.eqlIgnoreCase(n.role, "alertdialog") or (n.kind == .popover and n.open);
    return is_ovl and n.name.len == 0;
}

pub fn isEmptyFocusTrapOverlay(dom: *const HeadlessDom, n: *const HeadlessNode) bool {
    if (!dom.isNodeVisible(n.id) or dom.isAriaHidden(n.id) or !n.open) return false;
    const is_trap = n.kind == .dialog or n.behaviors.focus_trap or
        std.ascii.eqlIgnoreCase(n.role, "dialog") or std.ascii.eqlIgnoreCase(n.role, "alertdialog");
    return is_trap and !n.focusable and !hasFocusableDescendant(dom, n.id);
}

fn hasFocusableDescendant(dom: *const HeadlessDom, parent_id: u32) bool {
    var ch = dom.nodes.items[parent_id].first_child;
    while (ch) |cid| : (ch = dom.nodes.items[cid].next_sibling) {
        const c = &dom.nodes.items[cid];
        if (c.hidden or c.aria_hidden) continue;
        if (c.focusable and !c.disabled) return true;
        if (hasFocusableDescendant(dom, cid)) return true;
    }
    return false;
}

fn supportsNameFromContent(n: *const HeadlessNode) bool {
    if (std.ascii.eqlIgnoreCase(n.tag_name, "A") or std.ascii.eqlIgnoreCase(n.tag_name, "Link") or std.ascii.eqlIgnoreCase(n.role, "link")) return true;
    return switch (n.kind) {
        .button, .checkbox, .switch_el => true,
        else => std.mem.eql(u8, n.role, "button") or std.mem.eql(u8, n.role, "tab") or
            std.mem.eql(u8, n.role, "menuitem") or std.mem.eql(u8, n.role, "option") or
            std.mem.eql(u8, n.role, "radio"),
    };
}

fn hasVisibleTextDescendant(dom: *const HeadlessDom, parent_id: u32) bool {
    var ch = dom.nodes.items[parent_id].first_child;
    while (ch) |cid| : (ch = dom.nodes.items[cid].next_sibling) {
        const c = &dom.nodes.items[cid];
        if (c.hidden or c.aria_hidden) continue;
        if (c.name.len > 0 or c.value_text.len > 0) return true;
        if (hasVisibleTextDescendant(dom, cid)) return true;
    }
    return false;
}

fn effectiveAriaLive(n: *const HeadlessNode) []const u8 {
    if (n.aria_live.len > 0) return n.aria_live;
    if (std.ascii.eqlIgnoreCase(n.role, "alert")) return "assertive";
    if (std.ascii.eqlIgnoreCase(n.role, "status") or std.ascii.eqlIgnoreCase(n.role, "log")) return "polite";
    return "";
}

fn finiteOrZero(v: f32) f32 {
    return if (std.math.isFinite(v)) v else 0.0;
}

fn writeJsonKv(gpa: std.mem.Allocator, out: *std.ArrayList(u8), prefix: []const u8, val: []const u8) !void {
    try out.appendSlice(gpa, prefix);
    try writeJsonStr(gpa, out, val);
}

fn boolStr(b: bool) []const u8 {
    return if (b) "true" else "false";
}

fn writeOptBool(gpa: std.mem.Allocator, out: *std.ArrayList(u8), v: ?bool) !void {
    if (v) |b| try out.appendSlice(gpa, boolStr(b)) else try out.appendSlice(gpa, "null");
}

pub fn writeJsonStr(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(gpa, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            else => {
                if (c < 0x20) {
                    try appendFmt(gpa, out, "\\u{x:0>4}", .{c});
                } else {
                    try out.append(gpa, c);
                }
            },
        }
    }
    try out.append(gpa, '"');
}

pub fn writeJsonStrWriter(w: anytype, s: []const u8) !void {
    try w.writeByte('"');
    for (s) |c| switch (c) {
        '"' => try w.writeAll("\\\""),
        '\\' => try w.writeAll("\\\\"),
        '\n' => try w.writeAll("\\n"),
        '\r' => try w.writeAll("\\r"),
        '\t' => try w.writeAll("\\t"),
        else => if (c < 0x20) try w.print("\\u{x:0>4}", .{c}) else try w.writeByte(c),
    };
    try w.writeByte('"');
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
