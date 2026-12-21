//! Pure native Zig headless interaction engine driving WCAG APG behaviors
//! (`roving_focus`, `focus_trap`, `dismiss_layer`, `selection`, `disclosure`, `slider`)
//! directly on `HeadlessDom` in microseconds with zero browser overhead.

const std = @import("std");
const dom_sim = @import("dom_sim.zig");

const HeadlessDom = dom_sim.HeadlessDom;
const HeadlessNode = dom_sim.HeadlessNode;

pub const Key = enum(u8) {
    tab,
    shift_tab,
    escape,
    arrow_right,
    arrow_left,
    arrow_up,
    arrow_down,
    home,
    end,
    enter,
    space,
};

pub fn focus(dom: *HeadlessDom, node_id: u32) bool {
    if (node_id >= dom.nodes.items.len) return false;
    const n = &dom.nodes.items[node_id];
    if (n.disabled or !dom.isNodeVisible(node_id)) return false;
    if (!n.focusable and !n.behaviors.focus_trap and n.kind != .dialog) return false;
    dom.focused_node = node_id;
    return true;
}

pub fn openLayer(dom: *HeadlessDom, gpa: std.mem.Allocator, layer_id: u32, trigger: ?u32) !void {
    if (layer_id >= dom.nodes.items.len) return;
    const prev = trigger orelse dom.focused_node;
    const layer = &dom.nodes.items[layer_id];
    layer.hidden = false;
    layer.open = true;

    for (dom.layer_stack.items, 0..) |lid, i| {
        if (lid == layer_id) {
            _ = dom.layer_stack.orderedRemove(i);
            _ = dom.prev_focus.orderedRemove(i);
            break;
        }
    }
    try dom.layer_stack.append(gpa, layer_id);
    try dom.prev_focus.append(gpa, prev);

    if (layer.behaviors.focus_trap or layer.kind == .dialog or
        std.mem.eql(u8, layer.role, "dialog") or std.mem.eql(u8, layer.role, "alertdialog"))
    {
        var foc_buf: std.ArrayList(u32) = .empty;
        defer foc_buf.deinit(gpa);
        try collectTabbables(dom, gpa, layer_id, &foc_buf);
        dom.focused_node = if (foc_buf.items.len > 0) foc_buf.items[0] else layer_id;
    }
}

pub fn closeLayer(dom: *HeadlessDom, layer_id: u32) void {
    if (layer_id >= dom.nodes.items.len) return;
    var restored: ?u32 = null;
    var i = dom.layer_stack.items.len;
    while (i > 0) {
        i -= 1;
        if (dom.layer_stack.items[i] == layer_id) {
            _ = dom.layer_stack.orderedRemove(i);
            restored = dom.prev_focus.orderedRemove(i);
            break;
        }
    }
    const layer = &dom.nodes.items[layer_id];
    layer.open = false;
    layer.hidden = true;
    if (restored) |pid| if (pid < dom.nodes.items.len and dom.isNodeVisible(pid)) {
        dom.focused_node = pid;
        return;
    };
    if (dom.focused_node) |fid| if (dom.isDescendant(layer_id, fid)) {
        dom.focused_node = null;
    };
}

pub fn click(dom: *HeadlessDom, gpa: std.mem.Allocator, node_id: u32) !void {
    if (node_id >= dom.nodes.items.len) return;
    const n = dom.nodes.items[node_id];
    if (n.disabled or !dom.isNodeVisible(node_id)) return;
    if (n.focusable) dom.focused_node = node_id;

    if (n.open_target.len > 0) if (dom.findById(n.open_target)) |tid| {
        try openLayer(dom, gpa, tid, node_id);
        return;
    };
    if (n.close_target.len > 0) if (dom.findById(n.close_target)) |tid| {
        closeLayer(dom, tid);
        return;
    };
    if (std.mem.eql(u8, n.role, "tab")) if (findRovingContainer(dom, node_id)) |cid| {
        try activateRovingItem(dom, gpa, cid, node_id);
        return;
    };
    if (n.aria_controls.len > 0) if (dom.findById(n.aria_controls)) |tid| {
        const target = &dom.nodes.items[tid];
        if (target.kind == .dialog or target.kind == .popover or target.behaviors.dismiss_layer or target.behaviors.focus_trap) {
            if (target.open and dom.isNodeVisible(tid)) {
                closeLayer(dom, tid);
                dom.nodes.items[node_id].expanded = false;
            } else {
                try openLayer(dom, gpa, tid, node_id);
                dom.nodes.items[node_id].expanded = true;
            }
            return;
        }
    };
    if (n.behaviors.disclosure or (n.aria_controls.len > 0 and n.expanded != null)) {
        toggleDisclosure(dom, node_id);
        return;
    }
    if (activateSelection(dom, node_id)) return;
    if (n.aria_controls.len > 0) if (dom.findById(n.aria_controls)) |tid| {
        const target = &dom.nodes.items[tid];
        if (target.open and dom.isNodeVisible(tid)) {
            closeLayer(dom, tid);
            dom.nodes.items[node_id].expanded = false;
        } else {
            try openLayer(dom, gpa, tid, node_id);
            dom.nodes.items[node_id].expanded = true;
        }
    };
}

pub fn keydown(dom: *HeadlessDom, gpa: std.mem.Allocator, key: Key) !void {
    if (key == .escape) {
        if (dom.layer_stack.items.len > 0) {
            closeLayer(dom, dom.layer_stack.items[dom.layer_stack.items.len - 1]);
            return;
        }
        // Fallback: dismiss any open visible dialog/popover
        var i = dom.nodes.items.len;
        while (i > 0) {
            i -= 1;
            const n = &dom.nodes.items[i];
            if ((n.kind == .dialog or n.kind == .popover or n.behaviors.dismiss_layer) and n.open and dom.isNodeVisible(n.id)) {
                closeLayer(dom, n.id);
                return;
            }
        }
        return;
    }

    if (key == .tab or key == .shift_tab) {
        try handleTab(dom, gpa, key == .shift_tab);
        return;
    }

    const fid = dom.focused_node orelse return;
    if (fid >= dom.nodes.items.len or !dom.isNodeVisible(fid)) return;
    const focused = &dom.nodes.items[fid];

    if (focused.behaviors.slider or focused.kind == .slider or std.mem.eql(u8, focused.role, "slider")) {
        if (handleSliderKey(focused, key)) return;
    }

    if (key == .arrow_right or key == .arrow_left or key == .arrow_up or key == .arrow_down or key == .home or key == .end) {
        if (findRovingContainer(dom, fid)) |cid| {
            try handleRovingKey(dom, gpa, cid, fid, key);
            return;
        }
    }

    if (key == .space or key == .enter) {
        if (activateSelection(dom, fid)) return;
        try click(dom, gpa, fid);
    }
}

fn handleTab(dom: *HeadlessDom, gpa: std.mem.Allocator, reverse: bool) !void {
    var scope: ?u32 = null;
    if (dom.layer_stack.items.len > 0) {
        const top = dom.layer_stack.items[dom.layer_stack.items.len - 1];
        const tn = &dom.nodes.items[top];
        if (tn.behaviors.focus_trap or tn.kind == .dialog or
            std.mem.eql(u8, tn.role, "dialog") or std.mem.eql(u8, tn.role, "alertdialog"))
        {
            scope = top;
        }
    }

    var list: std.ArrayList(u32) = .empty;
    defer list.deinit(gpa);
    if (scope) |s| {
        try collectTabbables(dom, gpa, s, &list);
    } else {
        for (dom.root_nodes.items) |rid| try collectTabbables(dom, gpa, rid, &list);
    }
    if (list.items.len == 0) {
        if (scope) |s| dom.focused_node = s;
        return;
    }

    var cur_idx: ?usize = null;
    if (dom.focused_node) |fid| {
        for (list.items, 0..) |id, idx| {
            if (id == fid) {
                cur_idx = idx;
                break;
            }
        }
    }

    const next_idx: usize = if (cur_idx) |ci| blk: {
        if (reverse) {
            break :blk if (ci == 0) list.items.len - 1 else ci - 1;
        } else {
            break :blk (ci + 1) % list.items.len;
        }
    } else if (reverse) list.items.len - 1 else 0;

    dom.focused_node = list.items[next_idx];
}

fn collectTabbables(dom: *const HeadlessDom, gpa: std.mem.Allocator, node_id: u32, out: *std.ArrayList(u32)) std.mem.Allocator.Error!void {
    const n = &dom.nodes.items[node_id];
    if (n.hidden) return;
    if (n.focusable and !n.disabled and (n.tabindex orelse 0) >= 0) {
        try out.append(gpa, node_id);
    }
    var ch = n.first_child;
    while (ch) |cid| : (ch = dom.nodes.items[cid].next_sibling) {
        try collectTabbables(dom, gpa, cid, out);
    }
}

fn findRovingContainer(dom: *const HeadlessDom, node_id: u32) ?u32 {
    var cur = dom.nodes.items[node_id].parent;
    while (cur) |cid| {
        const c = &dom.nodes.items[cid];
        if (c.behaviors.roving_focus or
            std.mem.eql(u8, c.role, "tablist") or
            std.mem.eql(u8, c.role, "radiogroup") or
            std.mem.eql(u8, c.role, "menu"))
        {
            return cid;
        }
        cur = c.parent;
    }
    return null;
}

fn handleRovingKey(dom: *HeadlessDom, gpa: std.mem.Allocator, cid: u32, fid: u32, key: Key) !void {
    const c = &dom.nodes.items[cid];
    const is_tl = std.mem.eql(u8, c.role, "tablist");
    const is_vert = std.mem.eql(u8, c.orientation, "vertical");
    const both = std.mem.eql(u8, c.orientation, "both") or
        std.mem.eql(u8, c.role, "menu") or std.mem.eql(u8, c.role, "radiogroup");

    var items: std.ArrayList(u32) = .empty;
    defer items.deinit(gpa);
    try collectRovingItems(dom, gpa, cid, is_tl, &items);
    if (items.items.len == 0) return;

    var cur: usize = 0;
    for (items.items, 0..) |id, idx| if (id == fid) {
        cur = idx;
        break;
    };

    var next_opt: ?usize = null;
    if (key == .home) {
        next_opt = 0;
    } else if (key == .end) {
        next_opt = items.items.len - 1;
    } else if ((!is_vert and key == .arrow_right) or ((is_vert or both) and key == .arrow_down)) {
        next_opt = (cur + 1) % items.items.len;
    } else if ((!is_vert and key == .arrow_left) or ((is_vert or both) and key == .arrow_up)) {
        next_opt = if (cur == 0) items.items.len - 1 else cur - 1;
    }
    if (next_opt) |ni| try syncRovingIndex(dom, cid, items.items, ni, is_tl);
}

fn activateRovingItem(dom: *HeadlessDom, gpa: std.mem.Allocator, cid: u32, target_id: u32) !void {
    const is_tl = std.mem.eql(u8, dom.nodes.items[cid].role, "tablist");
    var items: std.ArrayList(u32) = .empty;
    defer items.deinit(gpa);
    try collectRovingItems(dom, gpa, cid, is_tl, &items);
    for (items.items, 0..) |id, idx| {
        if (id == target_id) {
            try syncRovingIndex(dom, cid, items.items, idx, is_tl);
            return;
        }
    }
}

fn syncRovingIndex(dom: *HeadlessDom, cid: u32, items: []const u32, ni: usize, is_tl: bool) !void {
    for (items, 0..) |id, j| {
        const it = &dom.nodes.items[id];
        it.tabindex = if (j == ni) 0 else -1;
        if (is_tl) it.selected = (j == ni);
        if (std.mem.eql(u8, it.role, "radio")) it.checked = (j == ni);
    }
    if (is_tl) {
        for (items, 0..) |id, j| {
            const ctrl = dom.nodes.items[id].aria_controls;
            if (dom.findById(ctrl)) |pid| {
                dom.nodes.items[pid].hidden = (j != ni);
                dom.nodes.items[pid].open = (j == ni);
            }
        }
        // Also sync sibling data_hull_tab_panel nodes inside tab group if aria_controls was absent
        if (dom.nodes.items[cid].parent) |grp_id| {
            var ch = dom.nodes.items[grp_id].first_child;
            var pidx: usize = 0;
            while (ch) |ch_id| : (ch = dom.nodes.items[ch_id].next_sibling) {
                if (dom.nodes.items[ch_id].tab_panel.len > 0 or std.mem.eql(u8, dom.nodes.items[ch_id].role, "tabpanel")) {
                    dom.nodes.items[ch_id].hidden = (pidx != ni);
                    dom.nodes.items[ch_id].open = (pidx == ni);
                    pidx += 1;
                }
            }
        }
    }
    dom.focused_node = items[ni];
}

fn collectRovingItems(dom: *const HeadlessDom, gpa: std.mem.Allocator, cid: u32, tabs_only: bool, out: *std.ArrayList(u32)) std.mem.Allocator.Error!void {
    var ch = dom.nodes.items[cid].first_child;
    while (ch) |id| : (ch = dom.nodes.items[id].next_sibling) {
        const n = &dom.nodes.items[id];
        if (n.hidden or n.disabled) continue;
        const match = if (tabs_only)
            std.mem.eql(u8, n.role, "tab")
        else
            (std.mem.eql(u8, n.role, "tab") or std.mem.eql(u8, n.role, "radio") or
                std.mem.eql(u8, n.role, "menuitem") or std.mem.eql(u8, n.role, "option") or n.focusable);
        if (match) {
            try out.append(gpa, id);
        } else {
            try collectRovingItems(dom, gpa, id, tabs_only, out);
        }
    }
}

fn activateSelection(dom: *HeadlessDom, node_id: u32) bool {
    const n = &dom.nodes.items[node_id];
    if (std.mem.eql(u8, n.role, "checkbox") or std.mem.eql(u8, n.role, "switch") or
        n.kind == .checkbox or n.kind == .switch_el)
    {
        n.checked = !(n.checked orelse false);
        return true;
    }
    if (std.mem.eql(u8, n.role, "radio")) {
        const grp = findRovingContainer(dom, node_id) orelse n.parent;
        if (grp) |gid| {
            var ch = dom.nodes.items[gid].first_child;
            while (ch) |cid| : (ch = dom.nodes.items[cid].next_sibling) {
                if (std.mem.eql(u8, dom.nodes.items[cid].role, "radio")) {
                    dom.nodes.items[cid].checked = (cid == node_id);
                    dom.nodes.items[cid].tabindex = if (cid == node_id) 0 else -1;
                }
            }
        } else {
            n.checked = true;
        }
        return true;
    }
    if (std.mem.eql(u8, n.role, "option")) {
        if (n.parent) |pid| {
            var ch = dom.nodes.items[pid].first_child;
            while (ch) |cid| : (ch = dom.nodes.items[cid].next_sibling) {
                if (std.mem.eql(u8, dom.nodes.items[cid].role, "option")) {
                    dom.nodes.items[cid].selected = (cid == node_id);
                }
            }
        }
        return true;
    }
    if (n.pressed != null) {
        n.pressed = !n.pressed.?;
        return true;
    }
    return false;
}

fn toggleDisclosure(dom: *HeadlessDom, node_id: u32) void {
    const next_exp = !(dom.nodes.items[node_id].expanded orelse false);
    if (next_exp) {
        // Collapse siblings in single-mode accordion
        var cur = dom.nodes.items[node_id].parent;
        while (cur) |aid| : (cur = dom.nodes.items[aid].parent) {
            if (std.mem.eql(u8, dom.nodes.items[aid].accordion_mode, "single")) {
                for (dom.nodes.items) |*other| {
                    if (other.id != node_id and other.aria_controls.len > 0 and dom.isDescendant(aid, other.id)) {
                        other.expanded = false;
                        if (dom.findById(other.aria_controls)) |opid| {
                            dom.nodes.items[opid].hidden = true;
                            dom.nodes.items[opid].open = false;
                        }
                    }
                }
                break;
            }
        }
    }
    dom.nodes.items[node_id].expanded = next_exp;
    if (dom.findById(dom.nodes.items[node_id].aria_controls)) |pid| {
        dom.nodes.items[pid].hidden = !next_exp;
        dom.nodes.items[pid].open = next_exp;
    }
}

fn handleSliderKey(n: *HeadlessNode, key: Key) bool {
    const step = if (n.val_step > 0) n.val_step else 1;
    const nv: f32 = switch (key) {
        .arrow_right, .arrow_up => n.val_now + step,
        .arrow_left, .arrow_down => n.val_now - step,
        .home => n.val_min,
        .end => n.val_max,
        else => return false,
    };
    n.val_now = std.math.clamp(nv, n.val_min, n.val_max);
    return true;
}
