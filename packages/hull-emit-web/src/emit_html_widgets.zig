//! Core HTML Element Emitters (`Button`, `Text`, `Heading`, `Badge`, `Dialog`, `Popover`,
//! and semantic container elements) (`emit_html_widgets.zig`).
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, `slab_ir`, and local emitters.

const std = @import("std");
const syntax = @import("hull_syntax");
const html_snap = @import("emit_html_snap.zig");
const compose = @import("emit_html_compose.zig");
const primitives = @import("emit_html_primitives.zig");
const u = @import("emit_util.zig");

const ast = syntax.ast;

const PropSpan = html_snap.PropSpan;
const ComposeFrame = compose.ComposeFrame;

pub const CoreProps = struct {
    value: ?PropSpan = null,
    action: ?PropSpan = null,
    on_close: ?PropSpan = null,
    open: ?PropSpan = null,
    pressed: ?PropSpan = null,
    selected: ?PropSpan = null,
    disabled: ?PropSpan = null,
};

pub fn emitCoreElement(
    r: anytype,
    out: *std.ArrayList(u8),
    elem_name: []const u8,
    props: []const PropSpan,
    cp: CoreProps,
    class_str: []const u8,
    aria_role: ?[]const u8,
    label_val: ?[]const u8,
    child_start: ?usize,
    child_end: ?usize,
    depth: usize,
    frame: ?*const ComposeFrame,
    compose_depth: usize,
) !void {
    if (std.mem.eql(u8, elem_name, "Button")) {
        r.interactive_count += 1;
        var btn_type: []const u8 = "button";
        var btn_type_owned: ?[]u8 = null;
        defer if (btn_type_owned) |bt| r.gpa.free(bt);
        if (findPropSpan(props, "type")) |tp| {
            if (try compose.resolveScalarText(r.gpa, r.source, r.tokens, frame, tp.val_start, tp.val_end)) |tv| {
                btn_type_owned = tv;
                if (std.ascii.eqlIgnoreCase(tv, "submit")) btn_type = "submit"
                else if (std.ascii.eqlIgnoreCase(tv, "reset")) btn_type = "reset"
                else if (std.ascii.eqlIgnoreCase(tv, "button")) btn_type = "button"
                else btn_type = tv;
            }
        }
        try out.appendSlice(r.gpa, "<button type=\"");
        try u.appendHtmlEscaped(r.gpa, out, btn_type);
        try out.append(r.gpa, '"');
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        if (aria_role) |ar| try html_snap.appendDataAttr(r.gpa, out, "role", ar);
        if (label_val) |lbl| try html_snap.appendAriaLabel(r.gpa, out, lbl);
        if (cp.pressed) |pp| {
            const rs = compose.resolveSpan(r.source, r.tokens, frame, pp.val_start, pp.val_end);
            const expr = try r.formatBindingExpr(rs.start, rs.end);
            defer r.gpa.free(expr);
            try out.appendSlice(r.gpa, if (html_snap.isInitiallyTrueExpr(expr)) " aria-pressed=\"true\"" else " aria-pressed=\"false\"");
            if (expr.len > 0) try html_snap.appendDataAttr(r.gpa, out, "data-hull-pressed", expr);
        }
        if (cp.disabled) |dp| {
            const rs = compose.resolveSpan(r.source, r.tokens, frame, dp.val_start, dp.val_end);
            const t0 = u.skipComments(r.tags, rs.start, rs.end);
            if (t0 < rs.end and r.tags[t0] == .kw_true) {
                try out.appendSlice(r.gpa, " disabled aria-disabled=\"true\"");
            } else {
                const expr = try r.formatBindingExpr(rs.start, rs.end);
                defer r.gpa.free(expr);
                try out.appendSlice(r.gpa, " aria-disabled=\"false\"");
                if (expr.len > 0) try html_snap.appendDataAttr(r.gpa, out, "data-hull-disabled", expr);
            }
        }
        try primitives.emitEventAttrs(r, out, props, frame);
        try primitives.emitPassthroughAttrs(r, out, props, frame, .{ .aria_label = label_val != null, .type_attr = true });
        try out.append(r.gpa, '>');
        if (label_val) |lbl| try u.appendHtmlEscaped(r.gpa, out, lbl);
        try out.appendSlice(r.gpa, "</button>\n");
        return;
    }

    if (std.mem.eql(u8, elem_name, "Text") or std.mem.eql(u8, elem_name, "Heading") or std.mem.eql(u8, elem_name, "Badge")) {
        const is_heading = std.mem.eql(u8, elem_name, "Heading");
        const tag_name: []const u8 = if (is_heading) "h2" else if (aria_role != null and std.mem.eql(u8, aria_role.?, "status")) "output" else "span";
        try u.appendFmt(r.gpa, out, "<{s}", .{tag_name});
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        if (aria_role) |ar| try html_snap.appendDataAttr(r.gpa, out, "role", ar);
        if (label_val) |lbl| if (!is_heading) try html_snap.appendAriaLabel(r.gpa, out, lbl);
        var init_text: []const u8 = if (label_val != null and (is_heading or cp.value == null)) label_val.? else "0";
        var val_owned: ?[]u8 = null;
        defer if (val_owned) |vo| r.gpa.free(vo);
        if (cp.value) |vp| {
            const rs = compose.resolveSpan(r.source, r.tokens, frame, vp.val_start, vp.val_end);
            const t0 = u.skipComments(r.tags, rs.start, rs.end);
            if (t0 < rs.end and r.tags[t0] == .string) {
                val_owned = try compose.resolveScalarText(r.gpa, r.source, r.tokens, rs.frame, rs.start, rs.end);
                if (val_owned) |vo| init_text = vo;
            } else if (r.extractFieldName(rs.start, rs.end)) |fname| {
                try u.appendFmt(r.gpa, out, " data-hull-bind=\"{s}\"", .{fname});
                if (r.isStringField(fname)) init_text = "";
            }
        }
        try primitives.emitEventAttrs(r, out, props, frame);
        try primitives.emitPassthroughAttrs(r, out, props, frame, .{ .aria_label = label_val != null and !is_heading });
        try out.append(r.gpa, '>');
        try u.appendHtmlEscaped(r.gpa, out, init_text);
        try u.appendFmt(r.gpa, out, "</{s}>\n", .{tag_name});
        return;
    }

    if (std.mem.eql(u8, elem_name, "Dialog") or std.mem.eql(u8, elem_name, "Popover")) {
        const is_dlg = elem_name[0] == 'D';
        try out.appendSlice(r.gpa, if (is_dlg) "<dialog" else "<div popover=\"manual\" hidden");
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        if (is_dlg) try html_snap.appendDataAttr(r.gpa, out, "role", aria_role orelse "dialog") else if (aria_role) |ar| try html_snap.appendDataAttr(r.gpa, out, "role", ar);
        if (label_val) |lbl| try html_snap.appendAriaLabel(r.gpa, out, lbl);
        if (cp.open) |op| {
            const rs = compose.resolveSpan(r.source, r.tokens, frame, op.val_start, op.val_end);
            if (r.extractFieldName(rs.start, rs.end)) |fname| {
                try html_snap.appendDataAttr(r.gpa, out, if (is_dlg) "data-hull-dialog" else "data-hull-popover", fname);
            }
        }
        if (cp.on_close) |oc| {
            try r.emitEventAttr(out, "data-hull-on-close", oc.val_start, oc.val_end, frame, false);
        }
        try primitives.emitEventAttrs(r, out, props, frame);
        try primitives.emitPassthroughAttrs(r, out, props, frame, .{ .aria_label = label_val != null });
        try out.appendSlice(r.gpa, ">\n");
        if (child_start != null and child_end != null) try r.emitViewBody(out, child_start.?, child_end.?, depth + 1, frame, compose_depth);
        try html_snap.writeIndent(r.gpa, out, depth);
        try out.appendSlice(r.gpa, if (is_dlg) "</dialog>\n" else "</div>\n");
        return;
    }

    if (std.mem.eql(u8, elem_name, "Link")) {
        r.interactive_count += 1;
        try out.appendSlice(r.gpa, "<a");
        if (findPropSpan(props, "to") orelse findPropSpan(props, "data_hull_route_link") orelse findPropSpan(props, "data-hull-route-link") orelse findPropSpan(props, "href")) |tp| {
            if (try compose.resolveScalarText(r.gpa, r.source, r.tokens, frame, tp.val_start, tp.val_end)) |href| {
                defer r.gpa.free(href);
                try html_snap.appendDataAttr(r.gpa, out, "href", if (u.isSafeHref(href)) href else "#");
            }
        } else try out.appendSlice(r.gpa, " href=\"#\"");
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        if (aria_role) |ar| try html_snap.appendDataAttr(r.gpa, out, "role", ar);
        if (label_val) |lbl| try html_snap.appendAriaLabel(r.gpa, out, lbl);
        try primitives.emitEventAttrs(r, out, props, frame);
        try primitives.emitPassthroughAttrs(r, out, props, frame, .{ .aria_label = label_val != null });
        try out.append(r.gpa, '>');
        if (child_start != null and child_end != null) {
            try out.append(r.gpa, '\n');
            try r.emitViewBody(out, child_start.?, child_end.?, depth + 1, frame, compose_depth);
            try html_snap.writeIndent(r.gpa, out, depth);
        } else if (label_val) |lbl| try u.appendHtmlEscaped(r.gpa, out, lbl);
        try out.appendSlice(r.gpa, "</a>\n");
        return;
    }

    if (std.mem.eql(u8, elem_name, "Outlet")) {
        try out.appendSlice(r.gpa, "<div data-hull-outlet=\"1\"");
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        if (aria_role) |ar| try html_snap.appendDataAttr(r.gpa, out, "role", ar);
        if (label_val) |lbl| try html_snap.appendAriaLabel(r.gpa, out, lbl);
        try primitives.emitEventAttrs(r, out, props, frame);
        try primitives.emitPassthroughAttrs(r, out, props, frame, .{ .aria_label = label_val != null });
        if (r.outlet_views.len > 0 and !r.in_outlet) {
            try out.appendSlice(r.gpa, ">\n");
            r.in_outlet = true;
            defer r.in_outlet = false;
            for (r.outlet_views, 0..) |vi, oi| {
                const vspec = &r.ir.views.views.items[vi];
                const v_limit = if (vspec.end_tok > 0) vspec.end_tok - 1 else 0;
                const is_init = if (r.first_layout_name.len > 0 and r.outlet_layout.len > 0)
                    std.mem.eql(u8, r.outlet_layout, r.first_layout_name) and std.mem.eql(u8, vspec.name, r.first_view_name)
                else
                    oi == 0;
                try html_snap.writeIndent(r.gpa, out, depth + 1);
                try u.appendFmt(r.gpa, out, "<section data-hull-route-view=\"{s}\"{s}>\n", .{ vspec.name, if (is_init) "" else " hidden" });
                try r.emitViewBody(out, vspec.body_start_tok + 1, v_limit, depth + 2, null, 0);
                try html_snap.writeIndent(r.gpa, out, depth + 1);
                try out.appendSlice(r.gpa, "</section>\n");
            }
            try html_snap.writeIndent(r.gpa, out, depth);
            try out.appendSlice(r.gpa, "</div>\n");
        } else if (child_start != null and child_end != null) {
            try out.appendSlice(r.gpa, ">\n");
            try r.emitViewBody(out, child_start.?, child_end.?, depth + 1, frame, compose_depth);
            try html_snap.writeIndent(r.gpa, out, depth);
            try out.appendSlice(r.gpa, "</div>\n");
        } else {
            try out.appendSlice(r.gpa, "></div>\n");
        }
        return;
    }

    if (std.mem.eql(u8, elem_name, "Hitch") or r.isDeclaredHitch(elem_name)) {
        r.hitch_count += 1;
        var name_owned: ?[]u8 = null;
        defer if (name_owned) |no| r.gpa.free(no);
        var hname: []const u8 = elem_name;
        if (std.mem.eql(u8, elem_name, "Hitch")) if (findPropSpan(props, "name")) |np| {
            name_owned = try compose.resolveScalarText(r.gpa, r.source, r.tokens, frame, np.val_start, np.val_end);
            if (name_owned) |no| hname = no;
        };
        try out.appendSlice(r.gpa, "<div");
        try html_snap.appendDataAttr(r.gpa, out, "data-hull-hitch", hname);
        var pjson: std.ArrayList(u8) = .empty;
        defer pjson.deinit(r.gpa);
        try formatHitchPropsJson(r, props, frame, &pjson);
        if (pjson.items.len > 2) try html_snap.appendDataAttr(r.gpa, out, "data-hull-hitch-props", pjson.items);
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        if (aria_role) |ar| try html_snap.appendDataAttr(r.gpa, out, "role", ar);
        if (label_val) |lbl| try html_snap.appendAriaLabel(r.gpa, out, lbl);
        try primitives.emitEventAttrs(r, out, props, frame);
        try primitives.emitPassthroughAttrs(r, out, props, frame, .{ .aria_label = label_val != null });
        if (child_start != null and child_end != null) {
            try out.appendSlice(r.gpa, ">\n");
            try r.emitViewBody(out, child_start.?, child_end.?, depth + 1, frame, compose_depth);
            try html_snap.writeIndent(r.gpa, out, depth);
            try out.appendSlice(r.gpa, "</div>\n");
        } else try out.appendSlice(r.gpa, "></div>\n");
        return;
    }

    const ctag = html_snap.mapContainerTag(aria_role, elem_name);
    try u.appendFmt(r.gpa, out, "<{s}", .{ctag});
    try html_snap.appendClassAttr(r.gpa, out, class_str);
    if (aria_role) |ar| try html_snap.appendDataAttr(r.gpa, out, "role", ar);
    if (label_val) |lbl| try html_snap.appendAriaLabel(r.gpa, out, lbl);
    if (cp.selected != null) try out.appendSlice(r.gpa, " aria-selected=\"false\"");
    try primitives.emitEventAttrs(r, out, props, frame);
    try primitives.emitPassthroughAttrs(r, out, props, frame, .{ .aria_label = label_val != null });
    try out.appendSlice(r.gpa, ">\n");
    if (child_start != null and child_end != null) try r.emitViewBody(out, child_start.?, child_end.?, depth + 1, frame, compose_depth);
    try html_snap.writeIndent(r.gpa, out, depth);
    try u.appendFmt(r.gpa, out, "</{s}>\n", .{ctag});
}

pub fn emitEachBlock(
    r: anytype,
    out: *std.ArrayList(u8),
    each_idx: usize,
    limit: usize,
    depth: usize,
    frame: ?*const ComposeFrame,
    compose_depth: usize,
) std.mem.Allocator.Error!usize {
    var i = each_idx + 1;
    var list_name: []const u8 = "items";
    var slots: u32 = 24;
    var overscan: u32 = 4;
    var row_height: u32 = 40;
    var has_window = false;

    while (i < limit and r.tags[i] != .l_brace) : (i += 1) {
        if (r.tags[i] == .kw_in) {
            const cs = u.skipComments(r.tags, i + 1, limit);
            if (cs + 2 < limit and r.tags[cs] == .ident and r.tags[cs + 1] == .dot and r.tags[cs + 2] == .ident) {
                list_name = r.slice(cs + 2);
            } else if (cs < limit and r.tags[cs] == .ident) {
                list_name = r.slice(cs);
            }
        } else if (r.tags[i] == .annotation and std.mem.eql(u8, r.slice(i), "@window")) {
            has_window = true;
            const lp = u.skipComments(r.tags, i + 1, limit);
            if (lp < limit and r.tags[lp] == .l_paren) {
                const rp = u.findMatchingParen(r.tags, lp, limit) orelse break;
                var p = lp + 1;
                while (p < rp) : (p += 1) {
                    if (r.tags[p] != .ident) continue;
                    const k = r.slice(p);
                    const c = u.skipComments(r.tags, p + 1, rp);
                    if (c < rp and r.tags[c] == .colon) {
                        const v = u.skipComments(r.tags, c + 1, rp);
                        if (v < rp and r.tags[v] == .number) {
                            const n = ast.parseUnsignedStripUnderscore(r.slice(v)) orelse 0;
                            if (std.mem.eql(u8, k, "slots") and n > 0) slots = n;
                            if (std.mem.eql(u8, k, "overscan")) overscan = n;
                            if (std.mem.eql(u8, k, "row_height") and n > 0) row_height = n;
                        }
                    }
                }
                i = rp;
            }
        }
    }
    if (i >= limit or r.tags[i] != .l_brace) return i;
    const close = u.findMatchingBrace(r.tags, i, limit) orelse return limit;

    r.landmark_count += 1;
    try html_snap.writeIndent(r.gpa, out, depth);
    try out.appendSlice(r.gpa, if (has_window) "<div class=\"b-win\" role=\"list\" aria-label=\"" else "<div role=\"list\" aria-label=\"");
    try u.appendHtmlEscaped(r.gpa, out, list_name);
    try out.append(r.gpa, '"');
    if (has_window) {
        try u.appendFmt(r.gpa, out, " data-hull-window=\"{s}\" data-hull-slots=\"{d}\" data-hull-overscan=\"{d}\" data-hull-row-height=\"{d}\"", .{ list_name, slots, overscan, row_height });
    } else {
        try u.appendFmt(r.gpa, out, " data-hull-list=\"{s}\"", .{list_name});
    }
    try out.appendSlice(r.gpa, ">\n");
    try r.emitViewBody(out, i + 1, close, depth + 1, frame, compose_depth);
    try html_snap.writeIndent(r.gpa, out, depth);
    try out.appendSlice(r.gpa, "</div>\n");
    return close + 1;
}

fn findPropSpan(props: []const PropSpan, name: []const u8) ?PropSpan {
    for (props) |pr| if (std.mem.eql(u8, pr.name, name)) return pr;
    return null;
}

fn isJsonPrimitive(val: []const u8) bool {
    if (std.mem.eql(u8, val, "true") or std.mem.eql(u8, val, "false")) return true;
    if (val.len == 0) return false;
    var i: usize = if (val[0] == '-') 1 else 0;
    if (i >= val.len) return false;
    var dot = false;
    while (i < val.len) : (i += 1) {
        if (val[i] == '.' and !dot and i + 1 < val.len) {
            dot = true;
        } else if (val[i] < '0' or val[i] > '9') return false;
    }
    return true;
}

fn formatHitchPropsJson(r: anytype, props: []const PropSpan, frame: ?*const ComposeFrame, out: *std.ArrayList(u8)) !void {
    try out.append(r.gpa, '{');
    var first = true;
    for (props) |pr| {
        if (std.mem.eql(u8, pr.name, "name") or std.mem.eql(u8, pr.name, "style") or std.mem.eql(u8, pr.name, "role") or
            std.mem.eql(u8, pr.name, "label") or std.mem.eql(u8, pr.name, "id") or std.mem.eql(u8, pr.name, "tabindex") or
            std.mem.eql(u8, pr.name, "hidden") or std.mem.eql(u8, pr.name, "behavior") or std.mem.eql(u8, pr.name, "motion") or
            std.mem.eql(u8, pr.name, "to") or std.mem.eql(u8, pr.name, "action") or std.mem.eql(u8, pr.name, "on_click") or
            std.mem.eql(u8, pr.name, "on_input") or std.mem.eql(u8, pr.name, "on_change") or std.mem.eql(u8, pr.name, "on_submit") or
            std.mem.eql(u8, pr.name, "on_keydown") or std.mem.eql(u8, pr.name, "on_focus") or std.mem.eql(u8, pr.name, "on_blur") or
            std.mem.startsWith(u8, pr.name, "aria-") or std.mem.startsWith(u8, pr.name, "aria_") or
            std.mem.startsWith(u8, pr.name, "data-") or std.mem.startsWith(u8, pr.name, "data_")) continue;
        const val = (try compose.resolveScalarText(r.gpa, r.source, r.tokens, frame, pr.val_start, pr.val_end)) orelse continue;
        defer r.gpa.free(val);
        if (!first) try out.append(r.gpa, ',');
        first = false;
        try out.append(r.gpa, '"');
        try u.appendJsonEscaped(r.gpa, out, pr.name);
        try out.appendSlice(r.gpa, "\":");
        if (isJsonPrimitive(val)) try out.appendSlice(r.gpa, val) else {
            try out.append(r.gpa, '"');
            try u.appendJsonEscaped(r.gpa, out, val);
            try out.append(r.gpa, '"');
        }
    }
    try out.append(r.gpa, '}');
}
