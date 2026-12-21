//! Property application, scoped parameter/template resolution, ARIA role normalization,
//! and behavior flag parsing for `HeadlessDom` construction.

const std = @import("std");
const ir_mod = @import("hull_ir");
const style_resolve = @import("style_resolve.zig");
const dom_sim = @import("dom_sim.zig");

const tu = ir_mod.tok_util;
const ViewNodeKind = ir_mod.view_tree.ViewNodeKind;
const HeadlessNode = dom_sim.HeadlessNode;
const BehaviorFlags = dom_sim.BehaviorFlags;

pub const ParamVal = struct { name: []const u8, val: []const u8, is_dynamic: bool = false };
pub const ResolvedExpr = struct { val: []const u8, is_dynamic: bool = false };

pub const Frame = struct {
    bindings: []const ParamVal,
    slot_owner_view_node: ?u32,
    slot_parent_frame: ?*const Frame,
    theme_name: []const u8,
    parent: ?*const Frame,
};

pub fn applyProp(
    styles: *const style_resolve.StyleTable,
    themes: *const ir_mod.theme_ir.ThemeTable,
    is_dark: bool,
    pname: []const u8,
    val: []const u8,
    is_dynamic: bool,
    theme_name: []const u8,
    node: *HeadlessNode,
    has_open: *bool,
    data_state: *[]const u8,
) void {
    if (std.mem.eql(u8, pname, "style")) {
        styles.resolveStyleRef(val, &node.style);
    } else if (std.mem.eql(u8, pname, "id")) {
        node.dom_id = val;
    } else if (std.mem.eql(u8, pname, "role")) {
        node.role = normalizeRole(val);
    } else if (std.mem.eql(u8, pname, "label") or std.mem.eql(u8, pname, "aria_label") or std.mem.eql(u8, pname, "title")) {
        if (node.name.len == 0 or std.mem.eql(u8, pname, "aria_label")) {
            node.name = val;
            node.has_dynamic_text = is_dynamic;
        }
    } else if (std.mem.eql(u8, pname, "value") or std.mem.eql(u8, pname, "text") or std.mem.eql(u8, pname, "placeholder")) {
        if (node.value_text.len == 0) {
            node.value_text = val;
            if (node.name.len == 0) node.has_dynamic_text = is_dynamic;
        }
        if (node.kind == .slider) {
            if (std.fmt.parseFloat(f32, val) catch null) |f| if (std.math.isFinite(f)) {
                node.val_now = f;
            };
        }
    } else if (std.mem.eql(u8, pname, "behavior") or std.mem.eql(u8, pname, "data_hull_behavior")) {
        node.behavior_raw = val;
        parseBehaviors(val, &node.behaviors);
    } else if (std.mem.eql(u8, pname, "motion") or std.mem.eql(u8, pname, "data_hull_motion")) {
        node.motion_raw = val;
    } else if (std.mem.eql(u8, pname, "hidden")) {
        node.hidden = std.mem.eql(u8, val, "true");
    } else if (std.mem.eql(u8, pname, "aria_hidden")) {
        node.aria_hidden = std.mem.eql(u8, val, "true");
    } else if (std.mem.eql(u8, pname, "disabled") or std.mem.eql(u8, pname, "aria_disabled")) {
        node.disabled = std.mem.eql(u8, val, "true");
    } else if (std.mem.eql(u8, pname, "aria_modal")) {
        node.aria_modal = std.mem.eql(u8, val, "true");
    } else if (std.mem.eql(u8, pname, "aria_labelledby")) {
        node.aria_labelledby = val;
    } else if (std.mem.eql(u8, pname, "aria_describedby")) {
        node.aria_describedby = val;
    } else if (std.mem.eql(u8, pname, "aria_live")) {
        node.aria_live = val;
    } else if (std.mem.eql(u8, pname, "aria_haspopup")) {
        node.aria_haspopup = val;
    } else if (std.mem.eql(u8, pname, "aria_current")) {
        node.aria_current = val;
    } else if (std.mem.eql(u8, pname, "open")) {
        has_open.* = true;
        node.open = std.mem.eql(u8, val, "true");
    } else if (std.mem.eql(u8, pname, "data_state")) {
        data_state.* = val;
        if (std.mem.eql(u8, val, "checked")) node.checked = true;
        if (std.mem.eql(u8, val, "active")) node.selected = true;
    } else if (std.mem.eql(u8, pname, "checked") or std.mem.eql(u8, pname, "aria_checked")) {
        node.checked = std.mem.eql(u8, val, "true");
    } else if (std.mem.eql(u8, pname, "selected") or std.mem.eql(u8, pname, "aria_selected")) {
        node.selected = std.mem.eql(u8, val, "true");
    } else if (std.mem.eql(u8, pname, "pressed") or std.mem.eql(u8, pname, "aria_pressed")) {
        node.pressed = std.mem.eql(u8, val, "true");
    } else if (std.mem.eql(u8, pname, "aria_expanded")) {
        node.expanded = std.mem.eql(u8, val, "true");
    } else if (std.mem.eql(u8, pname, "aria_controls")) {
        node.aria_controls = val;
    } else if (std.mem.eql(u8, pname, "data_hull_open_target")) {
        node.open_target = val;
    } else if (std.mem.eql(u8, pname, "data_hull_close_target")) {
        node.close_target = val;
    } else if (std.mem.eql(u8, pname, "data_hull_tab_group")) {
        node.tab_group = val;
    } else if (std.mem.eql(u8, pname, "data_hull_tab_panel")) {
        node.tab_panel = val;
    } else if (std.mem.eql(u8, pname, "data_hull_accordion")) {
        node.accordion_mode = val;
    } else if (std.mem.eql(u8, pname, "data_hull_modal")) {
        node.modal_kind = val;
    } else if (std.mem.eql(u8, pname, "data_ui")) {
        node.data_ui = val;
    } else if (std.mem.eql(u8, pname, "data_hull_send")) {
        if (val.len > 0) node.has_slab_send = true;
    } else if (std.mem.eql(u8, pname, "aria_orientation") or std.mem.eql(u8, pname, "orientation")) {
        node.orientation = val;
    } else if (std.mem.eql(u8, pname, "tabindex")) {
        if (std.fmt.parseInt(i8, val, 10) catch null) |ti| node.tabindex = ti;
    } else if (std.mem.eql(u8, pname, "min") or std.mem.eql(u8, pname, "aria_valuemin")) {
        if (std.fmt.parseFloat(f32, val) catch null) |f| if (std.math.isFinite(f)) {
            node.val_min = f;
        };
    } else if (std.mem.eql(u8, pname, "max") or std.mem.eql(u8, pname, "aria_valuemax")) {
        if (std.fmt.parseFloat(f32, val) catch null) |f| if (std.math.isFinite(f)) {
            node.val_max = f;
        };
    } else if (std.mem.eql(u8, pname, "step")) {
        if (std.fmt.parseFloat(f32, val) catch null) |f| if (std.math.isFinite(f)) {
            node.val_step = if (f > 0) f else 1;
        };
    } else if (std.mem.eql(u8, pname, "aria_valuenow")) {
        if (std.fmt.parseFloat(f32, val) catch null) |f| if (std.math.isFinite(f)) {
            node.val_now = f;
        };
    } else {
        style_resolve.applyDirectProp(pname, val, themes, theme_name, is_dark, &node.style);
    }
}

pub fn resolveExpr(aa: std.mem.Allocator, raw_in: []const u8, frame_opt: ?*const Frame) std.mem.Allocator.Error!ResolvedExpr {
    const trimmed = std.mem.trim(u8, raw_in, " \t");
    if (trimmed.len == 0) return .{ .val = "" };
    const is_str = trimmed.len >= 2 and trimmed[0] == '"' and trimmed[trimmed.len - 1] == '"';
    if (!is_str) {
        if (lookupFrame(frame_opt, trimmed)) |bound| return .{ .val = bound.val, .is_dynamic = bound.is_dynamic };
        if (std.mem.indexOfScalar(u8, trimmed, '(') != null and frame_opt != null) {
            return .{ .val = try substituteCallParams(aa, trimmed, frame_opt.?), .is_dynamic = true };
        }
        return .{ .val = trimmed, .is_dynamic = true };
    }
    const inner = tu.unquote(trimmed);
    if (frame_opt == null or std.mem.indexOfScalar(u8, inner, '{') == null) return .{ .val = inner };
    return .{ .val = try expandTemplate(aa, inner, frame_opt.?) };
}

fn substituteCallParams(aa: std.mem.Allocator, raw: []const u8, fr: *const Frame) std.mem.Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < raw.len) {
        if (std.ascii.isAlphabetic(raw[i]) or raw[i] == '_') {
            const start = i;
            while (i < raw.len and (std.ascii.isAlphanumeric(raw[i]) or raw[i] == '_')) : (i += 1) {}
            const ident = raw[start..i];
            if (!(start > 0 and raw[start - 1] == '.')) {
                if (lookupFrame(fr, ident)) |bound| {
                    try out.appendSlice(aa, bound.val);
                    continue;
                }
            }
            try out.appendSlice(aa, ident);
        } else {
            try out.append(aa, raw[i]);
            i += 1;
        }
    }
    return out.toOwnedSlice(aa);
}

fn expandTemplate(aa: std.mem.Allocator, inner: []const u8, fr: *const Frame) std.mem.Allocator.Error![]const u8 {
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < inner.len) {
        if (inner[i] == '{') {
            if (std.mem.indexOfScalarPos(u8, inner, i + 1, '}')) |close| {
                const key = std.mem.trim(u8, inner[i + 1 .. close], " \t");
                if (lookupFrame(fr, key)) |bound| {
                    try out.appendSlice(aa, bound.val);
                    i = close + 1;
                    continue;
                }
            }
        }
        try out.append(aa, inner[i]);
        i += 1;
    }
    return out.toOwnedSlice(aa);
}

fn lookupFrame(frame_opt: ?*const Frame, name: []const u8) ?ParamVal {
    var cur = frame_opt;
    while (cur) |fr| : (cur = fr.parent) {
        for (fr.bindings) |b| if (std.mem.eql(u8, b.name, name)) return b;
    }
    return null;
}

pub fn parseBehaviors(raw: []const u8, b: *BehaviorFlags) void {
    var it = std.mem.tokenizeAny(u8, raw, " \t,");
    while (it.next()) |tok| {
        if (std.mem.eql(u8, tok, "roving_focus")) b.roving_focus = true;
        if (std.mem.eql(u8, tok, "focus_trap")) b.focus_trap = true;
        if (std.mem.eql(u8, tok, "dismiss_layer")) b.dismiss_layer = true;
        if (std.mem.eql(u8, tok, "popup_anchor")) b.popup_anchor = true;
        if (std.mem.eql(u8, tok, "selection")) b.selection = true;
        if (std.mem.eql(u8, tok, "disclosure")) b.disclosure = true;
        if (std.mem.eql(u8, tok, "slider")) b.slider = true;
        if (std.mem.eql(u8, tok, "command")) b.command = true;
    }
}

pub fn finalizeInteractiveDefaults(n: *HeadlessNode) void {
    if ((n.kind == .checkbox or n.kind == .switch_el) and n.checked == null) n.checked = false;
    if (n.kind == .slider) n.behaviors.slider = true;
    if (std.mem.eql(u8, n.role, "tablist")) n.behaviors.roving_focus = true;
    if (n.kind == .dialog) {
        n.behaviors.focus_trap = true;
        n.behaviors.dismiss_layer = true;
        if (n.aria_modal == null) n.aria_modal = true;
    }
    const is_link = std.ascii.eqlIgnoreCase(n.tag_name, "A") or
        std.ascii.eqlIgnoreCase(n.tag_name, "Link") or
        std.ascii.eqlIgnoreCase(n.role, "link");
    const native_foc = is_link or switch (n.kind) {
        .button, .input, .textarea, .checkbox, .switch_el, .slider, .select_el => true,
        else => false,
    };
    const ti_foc = if (n.tabindex) |ti| ti >= -1 else false;
    n.focusable = !n.disabled and (native_foc or ti_foc);
    if (n.name.len == 0 and n.value_text.len > 0) n.name = n.value_text;
}

pub fn defaultRoleForNode(k: ViewNodeKind, tag_name: []const u8) []const u8 {
    if (k == .section or k == .custom_view) {
        if (std.ascii.eqlIgnoreCase(tag_name, "A") or std.ascii.eqlIgnoreCase(tag_name, "Link")) return "link";
        if (std.ascii.eqlIgnoreCase(tag_name, "Footer")) return "contentinfo";
        if (std.ascii.eqlIgnoreCase(tag_name, "Main")) return "main";
    }
    return defaultRoleForKind(k);
}

pub fn defaultRoleForKind(k: ViewNodeKind) []const u8 {
    return switch (k) {
        .button => "button",
        .input, .textarea => "textbox",
        .checkbox => "checkbox",
        .switch_el => "switch",
        .slider => "slider",
        .select_el => "combobox",
        .separator => "separator",
        .progress => "progressbar",
        .nav => "navigation",
        .table_el => "table",
        .dialog => "dialog",
        .popover, .section => "region",
        .heading => "heading",
        .header => "banner",
        .aside => "complementary",
        .canvas => "img",
        .text, .badge, .label, .avatar => "text",
        else => "generic",
    };
}

pub fn normalizeRole(raw: []const u8) []const u8 {
    const map = .{
        .{ "Main", "main" },             .{ "Region", "region" },           .{ "Toolbar", "toolbar" },
        .{ "Status", "status" },         .{ "ListItem", "listitem" },       .{ "Dialog", "dialog" },
        .{ "AlertDialog", "alertdialog" }, .{ "Group", "group" },           .{ "TabList", "tablist" },
        .{ "Tab", "tab" },               .{ "TabPanel", "tabpanel" },       .{ "RadioGroup", "radiogroup" },
        .{ "Radio", "radio" },           .{ "Option", "option" },           .{ "Listbox", "listbox" },
        .{ "Combobox", "combobox" },     .{ "Banner", "banner" },           .{ "Complementary", "complementary" },
        .{ "Navigation", "navigation" }, .{ "Menu", "menu" },               .{ "MenuItem", "menuitem" },
        .{ "Alert", "alert" },           .{ "Tooltip", "tooltip" },         .{ "Img", "img" },
        .{ "Checkbox", "checkbox" },     .{ "Switch", "switch" },           .{ "Slider", "slider" },
        .{ "Separator", "separator" },   .{ "Progressbar", "progressbar" }, .{ "Button", "button" },
        .{ "Link", "link" },             .{ "ContentInfo", "contentinfo" }, .{ "Search", "search" },
        .{ "Form", "form" },             .{ "Row", "row" },                 .{ "ColumnHeader", "columnheader" },
        .{ "List", "list" },             .{ "Log", "log" },                 .{ "Grid", "grid" },
        .{ "GridCell", "gridcell" },     .{ "Table", "table" },             .{ "Cell", "cell" },
        .{ "Heading", "heading" },       .{ "Textbox", "textbox" },         .{ "Searchbox", "searchbox" },
        .{ "Spinbutton", "spinbutton" }, .{ "Tree", "tree" },               .{ "TreeItem", "treeitem" },
        .{ "MenuBar", "menubar" },
    };
    inline for (map) |e| if (std.ascii.eqlIgnoreCase(raw, e[0])) return e[1];
    return raw;
}
