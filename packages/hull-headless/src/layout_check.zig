//! Compile-time & headless responsive layout provers for:
//! 1. Open-overlay mobile (`<= 480px`, canonical `375px`) geometry & tap targets:
//!    - `E_LAYOUT_OVERLAY_OVERFLOW`: open `Dialog`/`Popover`/`Sheet`/`Drawer`/`UiCommandPalette`/`pos: Fixed`
//!      width > `vp_w - 16`, right/left edge overflow, unclipped `white_space: NoWrap` children, or
//!      Safari/mobile `<dialog>` `left: 50vw` + `w >= 80vw` without `margin: 0` / safe insets.
//!    - `E_LAYOUT_OVERLAY_TAP`: interactive buttons/options inside modal/command/menu overlays with explicit `h < 36px`.
//! 2. Focus-ring clipping (`E_LAYOUT_FOCUS_CLIP`):
//!    - Focusable interactive controls (`Button`, `Input`, `Textarea`, `Select`, `A`/`Link`, `tabindex="0"`, etc.)
//!      inside an `overflow: Hidden` / `overflow_x: Hidden` / `overflow_y: Hidden` ancestor with `< 2px` padding
//!      on the clipped axis.

const std = @import("std");
const dom_sim = @import("dom_sim.zig");
const metrics = @import("layout_metrics.zig");
const rp = @import("responsive_proof.zig");

const HeadlessDom = dom_sim.HeadlessDom;
const HeadlessNode = dom_sim.HeadlessNode;
const Rect = dom_sim.Rect;

pub const FOCUS_CLIP_TIP = "Add >= 3px padding on the clipping container or remove overflow: Hidden so focus rings stay visible";

pub const OverlaySim = struct {
    rect: Rect,
    box_w: f32,
    effective_w: f32,
    unbreakable_w: f32,
    right_edge: f32,
    unsafe_dialog_50vw: bool,
    exceeds_viewport: bool,
    exceeds_safe_width: bool,

    pub fn overflows(self: OverlaySim) bool {
        return self.unsafe_dialog_50vw or self.exceeds_viewport or self.exceeds_safe_width;
    }
};

pub fn auditBreakpoint(
    gpa: std.mem.Allocator,
    aa: std.mem.Allocator,
    dom: *const HeadlessDom,
    spec: rp.BreakpointSpec,
    bp: *rp.BreakpointReport,
    diagnostics: *std.ArrayList(rp.LayoutDiagnostic),
) !void {
    try checkFocusRingClipping(gpa, aa, dom, spec, bp, diagnostics);
    if (spec.viewport.w <= 480.0) {
        try checkOpenOverlays(gpa, aa, dom, spec, bp, diagnostics);
    }
}

pub fn isOverlayNode(n: *const HeadlessNode) bool {
    if (n.kind == .dialog or n.kind == .popover) return true;
    if (std.ascii.eqlIgnoreCase(n.role, "dialog") or std.ascii.eqlIgnoreCase(n.role, "alertdialog")) return true;
    if (n.style.is_fixed) return true;
    if (n.data_ui.len > 0) {
        const pats = [_][]const u8{ "Dialog", "Command", "Popover", "Sheet", "Drawer" };
        for (pats) |p| if (containsIgnoreCase(n.data_ui, p)) return true;
    }
    return false;
}

pub fn isModalCommandMenuOverlay(n: *const HeadlessNode) bool {
    if (n.kind == .dialog or n.behaviors.focus_trap or n.behaviors.command or n.behaviors.dismiss_layer) return true;
    if (std.ascii.eqlIgnoreCase(n.role, "dialog") or std.ascii.eqlIgnoreCase(n.role, "alertdialog") or
        std.ascii.eqlIgnoreCase(n.role, "menu") or std.ascii.eqlIgnoreCase(n.role, "listbox")) return true;
    if (n.data_ui.len > 0) {
        const pats = [_][]const u8{ "Dialog", "Command", "Menu", "Sheet", "Drawer", "Popover", "Dropdown", "Select", "Combobox" };
        for (pats) |p| if (containsIgnoreCase(n.data_ui, p)) return true;
    }
    return false;
}

pub fn simulateOpenOverlay(dom: *const HeadlessDom, ov: *const HeadlessNode, vp_w: f32) OverlaySim {
    const st = ov.style;
    const max_safe_w = vp_w - 16.0;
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
        @min(vp_w - 32.0, @max(min_w_px, 400.0));

    const box_w = cssClamp(base_w, min_w_px, max_w_px);
    const chrome_x = st.pad_x * 2.0 + st.border_w * 2.0;
    const unbreakable_w = maxUnbreakableChildWidth(dom, ov.id, ov.id, chrome_x);
    const effective_w = @max(box_w, unbreakable_w);

    const ox: f32 = if (left_px != null and right_px != null and w_px == null)
        left_px.?
    else if (left_px) |lp|
        (if (st.has_translate_x_center) lp - effective_w * 0.5 else lp)
    else if (right_px) |rp_val|
        vp_w - rp_val - effective_w
    else
        (vp_w - effective_w) * 0.5;

    const right_edge = ox + effective_w;
    const is_dialog_el = ov.kind == .dialog or std.ascii.eqlIgnoreCase(ov.tag_name, "Dialog");
    const left_is_50vw = switch (st.left) {
        .vw, .pct => |v| v >= 45.0,
        else => false,
    };
    const w_is_wide = switch (st.w_len) {
        .vw, .pct => |v| v >= 80.0,
        else => if (w_px) |ew| ew >= vp_w * 0.80 else false,
    };
    const has_safe_inset = st.left == .px and st.right == .px;
    const unsafe_dialog_50vw = is_dialog_el and left_is_50vw and w_is_wide and !st.margin_zero and !has_safe_inset;
    const h_est: f32 = st.h orelse @max(st.min_h, if (ov.rect.h > 0) ov.rect.h else 160.0);

    return .{
        .rect = .{ .x = ox, .y = if (ov.rect.y > 0) ov.rect.y else 64.0, .w = effective_w, .h = h_est },
        .box_w = box_w,
        .effective_w = effective_w,
        .unbreakable_w = unbreakable_w,
        .right_edge = right_edge,
        .unsafe_dialog_50vw = unsafe_dialog_50vw,
        .exceeds_viewport = (ox < -0.5) or (right_edge > vp_w + 0.5),
        .exceeds_safe_width = effective_w > max_safe_w + 0.5,
    };
}

fn checkOpenOverlays(
    gpa: std.mem.Allocator,
    aa: std.mem.Allocator,
    dom: *const HeadlessDom,
    spec: rp.BreakpointSpec,
    bp: *rp.BreakpointReport,
    diagnostics: *std.ArrayList(rp.LayoutDiagnostic),
) !void {
    const vp_w = spec.viewport.w;
    const max_safe_w = vp_w - 16.0;

    for (dom.nodes.items) |*ov| {
        if (!isOverlayNode(ov)) continue;
        const sim = simulateOpenOverlay(dom, ov, vp_w);
        if (sim.overflows()) {
            bp.overlay_overflow_count += 1;
            const ovf_px = @max(
                if (sim.rect.x < 0) -sim.rect.x else 0.0,
                @max(sim.right_edge - vp_w, sim.effective_w - max_safe_w),
            );
            if (ovf_px > bp.viewport_overflow) bp.viewport_overflow = ovf_px;

            const msg = if (sim.unsafe_dialog_50vw and sim.unbreakable_w > max_safe_w + 0.5)
                try std.fmt.allocPrint(aa, "open <dialog> combines left: 50vw + wide w without margin: 0/safe inset AND unclipped NoWrap child pushes width to {d:.0}px (> {d:.0}px safe on {s})", .{ sim.unbreakable_w, max_safe_w, spec.name })
            else if (sim.unsafe_dialog_50vw)
                try std.fmt.allocPrint(aa, "open <dialog> combines left: 50vw + w >= 80vw without margin: 0 or safe left/right px insets on {s} ({d:.0}px viewport)", .{ spec.name, vp_w })
            else if (sim.unbreakable_w > sim.box_w + 0.5 and sim.unbreakable_w > max_safe_w + 0.5)
                try std.fmt.allocPrint(aa, "open overlay unclipped white_space: NoWrap child pushes width to {d:.0}px (> {d:.0}px safe width on {s})", .{ sim.unbreakable_w, max_safe_w, spec.name })
            else if (sim.exceeds_viewport)
                try std.fmt.allocPrint(aa, "open overlay bounds [{d:.0}..{d:.0}]px exceed {s} viewport {d:.0}px", .{ sim.rect.x, sim.right_edge, spec.name, vp_w })
            else
                try std.fmt.allocPrint(aa, "open overlay effective width {d:.0}px exceeds {d:.0}px safe mobile width ({d:.0}px - 16px margin)", .{ sim.effective_w, max_safe_w, vp_w });

            const tip = try aa.dupe(u8, "Use safe insets (left: 12px, right: 12px, max_w: 540px) or margin: 0, keep min_w <= 359px, and add overflow: Hidden on white_space: NoWrap children.");
            try rp.appendDiag(gpa, aa, diagnostics, .overlay_overflow, spec, ov.id, ov.tag_name, ov.dom_id, sim.rect, msg, tip);
        }

        if (isModalCommandMenuOverlay(ov)) {
            try checkOverlayTapTargets(gpa, aa, dom, ov.id, sim.rect, spec, bp, diagnostics);
        }
    }
}

fn checkOverlayTapTargets(
    gpa: std.mem.Allocator,
    aa: std.mem.Allocator,
    dom: *const HeadlessDom,
    parent_id: u32,
    ov_rect: Rect,
    spec: rp.BreakpointSpec,
    bp: *rp.BreakpointReport,
    diagnostics: *std.ArrayList(rp.LayoutDiagnostic),
) std.mem.Allocator.Error!void {
    var ch = dom.nodes.items[parent_id].first_child;
    while (ch) |cid| : (ch = dom.nodes.items[cid].next_sibling) {
        const c = &dom.nodes.items[cid];
        if (c.hidden or isOverlayNode(c)) continue;
        if (isOverlayTapControl(c)) {
            if (c.style.h) |eh| {
                if (eh < 36.0) {
                    bp.overlay_tap_count += 1;
                    const crect: Rect = if (c.rect.w > 0 and c.rect.h > 0) c.rect else .{
                        .x = ov_rect.x + 12.0,
                        .y = ov_rect.y + 12.0,
                        .w = c.style.w orelse @max(ov_rect.w - 24.0, 64.0),
                        .h = eh,
                    };
                    const msg = try std.fmt.allocPrint(aa, "interactive <{s}> inside overlay has cramped height {d:.0}px (< 36px mobile tap target)", .{ c.tag_name, eh });
                    const tip = try std.fmt.allocPrint(aa, "Increase explicit height on <{s}> inside modal/command/menu overlays to h >= 36px (recommended 40px-44px).", .{c.tag_name});
                    try rp.appendDiag(gpa, aa, diagnostics, .overlay_tap, spec, c.id, c.tag_name, c.dom_id, crect, msg, tip);
                }
            }
        }
        try checkOverlayTapTargets(gpa, aa, dom, cid, ov_rect, spec, bp, diagnostics);
    }
}

fn isOverlayTapControl(n: *const HeadlessNode) bool {
    if (n.disabled) return false;
    if (n.kind == .button or n.has_slab_send) return true;
    return std.ascii.eqlIgnoreCase(n.role, "button") or
        std.ascii.eqlIgnoreCase(n.role, "option") or
        std.ascii.eqlIgnoreCase(n.role, "menuitem");
}

fn maxUnbreakableChildWidth(dom: *const HeadlessDom, parent_id: u32, overlay_id: u32, chrome_x: f32) f32 {
    const p = &dom.nodes.items[parent_id];
    const is_nowrap_row = parent_id != overlay_id and p.style.dir == .row and !p.style.wrap and !p.style.scrollable and !p.style.overflow_hidden_x;
    var max_w: f32 = 0;
    var row_sum: f32 = 0;
    var row_unbr_count: u32 = 0;

    var ch = p.first_child;
    while (ch) |cid| : (ch = dom.nodes.items[cid].next_sibling) {
        const c = &dom.nodes.items[cid];
        if (c.hidden or isOverlayNode(c)) continue;
        if (c.style.overflow_hidden_x) continue;

        var child_unbr: f32 = 0;
        const own_unbr = isNoWrapInOverlay(dom, cid, overlay_id) and
            (c.first_child == null or c.is_gpu_canvas or ((c.kind == .button or c.kind == .text or c.kind == .label or c.kind == .heading) and c.name.len > 0));
        if (own_unbr) {
            child_unbr = metrics.intrinsicUnbreakableWidth(c);
            const total = child_unbr + chrome_x;
            if (total > max_w) max_w = total;
        }
        if (c.first_child != null and !c.is_gpu_canvas) {
            const sub_chrome = chrome_x + c.style.pad_x * 2.0 + c.style.border_w * 2.0;
            const sub_w = maxUnbreakableChildWidth(dom, cid, overlay_id, sub_chrome);
            if (sub_w > max_w) max_w = sub_w;
            if (sub_w > chrome_x and sub_w - chrome_x > child_unbr) child_unbr = sub_w - chrome_x;
        }
        if (is_nowrap_row and child_unbr > 0) {
            row_sum += child_unbr;
            row_unbr_count += 1;
        }
    }
    if (is_nowrap_row and row_unbr_count > 1) {
        const gaps = p.style.gap * @as(f32, @floatFromInt(row_unbr_count - 1));
        const row_total = row_sum + gaps + chrome_x;
        if (row_total > max_w) max_w = row_total;
    }
    return max_w;
}

fn isNoWrapInOverlay(dom: *const HeadlessDom, node_id: u32, overlay_id: u32) bool {
    var cur: ?u32 = node_id;
    while (cur) |cid| {
        const cn = &dom.nodes.items[cid];
        switch (cn.style.white_space) {
            .nowrap, .pre => return true,
            .normal, .pre_wrap => return false,
            .unset => {},
        }
        if (cn.kind == .badge or metrics.isPreOrCodeTag(cn.tag_name)) return true;
        if (cid == overlay_id) break;
        cur = cn.parent;
    }
    return false;
}

pub fn checkFocusRingClipping(
    gpa: std.mem.Allocator,
    aa: std.mem.Allocator,
    dom: *const HeadlessDom,
    spec: rp.BreakpointSpec,
    bp: *rp.BreakpointReport,
    diagnostics: *std.ArrayList(rp.LayoutDiagnostic),
) !void {
    for (dom.nodes.items) |*n| {
        if (!isFocusRingTarget(n)) continue;
        if (!isNodeReachableForFocusClip(dom, n.id)) continue;

        var sum_pad_x: f32 = 0;
        var sum_pad_y: f32 = 0;
        var cur = n.parent;
        while (cur) |cid| {
            const anc = &dom.nodes.items[cid];
            sum_pad_x += anc.style.pad_x;
            sum_pad_y += anc.style.pad_y;

            const clip_x = anc.style.overflow_hidden_x and sum_pad_x < 2.0;
            const clip_y = anc.style.overflow_hidden_y and sum_pad_y < 2.0;
            if (clip_x or clip_y) {
                bp.focus_clip_count += 1;
                const axis: []const u8 = if (clip_x and clip_y) "x/y" else if (clip_x) "x" else "y";
                const pad_val: f32 = if (clip_x and clip_y) @min(sum_pad_x, sum_pad_y) else if (clip_x) sum_pad_x else sum_pad_y;
                const msg = if (anc.dom_id.len > 0)
                    try std.fmt.allocPrint(aa, "focusable <{s}> inside overflow: Hidden container <{s}#{s}> has {d:.0}px {s}-padding (< 2px clips focus ring)", .{ n.tag_name, anc.tag_name, anc.dom_id, pad_val, axis })
                else
                    try std.fmt.allocPrint(aa, "focusable <{s}> inside overflow: Hidden container <{s}@{d}> has {d:.0}px {s}-padding (< 2px clips focus ring)", .{ n.tag_name, anc.tag_name, anc.id, pad_val, axis });
                const tip = try aa.dupe(u8, FOCUS_CLIP_TIP);
                try rp.appendDiag(gpa, aa, diagnostics, .focus_clip, spec, n.id, n.tag_name, n.dom_id, n.rect, msg, tip);
                break;
            }
            if (anc.style.is_fixed or anc.kind == .dialog or anc.kind == .popover) break;
            cur = anc.parent;
        }
    }
}

pub fn isFocusRingTarget(n: *const HeadlessNode) bool {
    if (n.disabled) return false;
    if (n.tabindex) |ti| if (ti >= 0) return true;
    if (std.ascii.eqlIgnoreCase(n.tag_name, "A") or std.ascii.eqlIgnoreCase(n.tag_name, "Link") or std.ascii.eqlIgnoreCase(n.role, "link")) return true;
    return switch (n.kind) {
        .button, .input, .textarea, .select_el, .checkbox, .switch_el, .slider => true,
        else => false,
    };
}

fn isNodeReachableForFocusClip(dom: *const HeadlessDom, node_id: u32) bool {
    var cur: ?u32 = node_id;
    while (cur) |cid| {
        const cn = &dom.nodes.items[cid];
        if (cn.hidden) {
            if (cid != node_id and isOverlayNode(cn)) {
                cur = cn.parent;
                continue;
            }
            return false;
        }
        cur = cn.parent;
    }
    return true;
}

fn cssClamp(val: f32, min_v: f32, max_opt: ?f32) f32 {
    const capped = if (max_opt) |mv| @min(val, mv) else val;
    return @max(min_v, capped);
}

fn containsIgnoreCase(haystack: []const u8, needle: []const u8) bool {
    if (needle.len == 0 or needle.len > haystack.len) return false;
    var i: usize = 0;
    while (i + needle.len <= haystack.len) : (i += 1) {
        if (std.ascii.eqlIgnoreCase(haystack[i .. i + needle.len], needle)) return true;
    }
    return false;
}
