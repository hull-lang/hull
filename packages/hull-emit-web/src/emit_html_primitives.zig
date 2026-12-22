//! Semantic HTML Primitives, `@canvas Canvas` Placeholders, and Standard Attribute Pass-Through
//! (`emit_html_primitives.zig`). Imported by `emit_html_render.zig`.
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, `slab_ir`, and local emitters.

const std = @import("std");
const ir_mod = @import("hull_ir");
const html_snap = @import("emit_html_snap.zig");
const compose = @import("emit_html_compose.zig");
const u = @import("emit_util.zig");

const PropSpan = html_snap.PropSpan;
const ComposeFrame = compose.ComposeFrame;

pub const PassthroughSkip = struct {
    aria_label: bool = false,
    type_attr: bool = false,
    placeholder: bool = false,
    min_max_step: bool = false,
};

fn findProp(props: []const PropSpan, name: []const u8) ?PropSpan {
    for (props) |pr| if (std.mem.eql(u8, pr.name, name)) return pr;
    return null;
}

fn hasExplicitAriaLabel(props: []const PropSpan) bool {
    return findProp(props, "aria-label") != null or findProp(props, "aria_label") != null;
}

fn isValidHtmlAttrName(name: []const u8) bool {
    if (name.len == 0 or !std.ascii.isAlphabetic(name[0])) return false;
    for (name) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '-' or c == '_')) return false;
    }
    return true;
}

fn appendNormalizedAttrName(gpa: std.mem.Allocator, out: *std.ArrayList(u8), name: []const u8) !void {
    try out.append(gpa, ' ');
    for (name) |c| try out.append(gpa, if (c == '_') '-' else c);
}

fn emitResolvedPropAttr(r: anytype, out: *std.ArrayList(u8), prop: ?PropSpan, attr: []const u8, frame: ?*const ComposeFrame) !void {
    const p = prop orelse return;
    if (try compose.resolveScalarText(r.gpa, r.source, r.tokens, frame, p.val_start, p.val_end)) |val| {
        defer r.gpa.free(val);
        try html_snap.appendDataAttr(r.gpa, out, attr, val);
    }
}

pub fn emitEventAttrs(r: anytype, out: *std.ArrayList(u8), props: []const PropSpan, frame: ?*const ComposeFrame) !void {
    if (findProp(props, "action") orelse findProp(props, "on_click")) |p| try r.emitEventAttr(out, "data-hull-action", p.val_start, p.val_end, frame, true);
    if (findProp(props, "on_input")) |p| try r.emitEventAttr(out, "data-hull-on-input", p.val_start, p.val_end, frame, false);
    if (findProp(props, "on_change")) |p| try r.emitEventAttr(out, "data-hull-on-change", p.val_start, p.val_end, frame, false);
    if (findProp(props, "on_submit")) |p| try r.emitEventAttr(out, "data-hull-on-submit", p.val_start, p.val_end, frame, false);
    if (findProp(props, "on_keydown")) |p| try r.emitEventAttr(out, "data-hull-on-keydown", p.val_start, p.val_end, frame, false);
    if (findProp(props, "on_focus")) |p| try r.emitEventAttr(out, "data-hull-on-focus", p.val_start, p.val_end, frame, false);
    if (findProp(props, "on_blur")) |p| try r.emitEventAttr(out, "data-hull-on-blur", p.val_start, p.val_end, frame, false);
}

/// Emits standard pass-through HTML attributes: `aria-*`, `data-*`, `id`, `placeholder`,
/// `type`, `min`, `max`, `step`, `behavior` (`data-hull-behavior`), and `motion` (`data-hull-motion`).
pub fn emitPassthroughAttrs(
    r: anytype,
    out: *std.ArrayList(u8),
    props: []const PropSpan,
    frame: ?*const ComposeFrame,
    skip: PassthroughSkip,
) !void {
    for (props) |pr| {
        const is_aria = std.mem.startsWith(u8, pr.name, "aria-") or std.mem.startsWith(u8, pr.name, "aria_");
        const is_data = std.mem.startsWith(u8, pr.name, "data-") or std.mem.startsWith(u8, pr.name, "data_");
        const is_beh = std.mem.eql(u8, pr.name, "behavior");
        const is_mot = std.mem.eql(u8, pr.name, "motion");
        const is_to = std.mem.eql(u8, pr.name, "to");
        const is_hidden = std.mem.eql(u8, pr.name, "hidden");
        const is_std = std.mem.eql(u8, pr.name, "id") or
            std.mem.eql(u8, pr.name, "tabindex") or
            (!skip.placeholder and std.mem.eql(u8, pr.name, "placeholder")) or
            (!skip.type_attr and std.mem.eql(u8, pr.name, "type")) or
            (!skip.min_max_step and (std.mem.eql(u8, pr.name, "min") or std.mem.eql(u8, pr.name, "max") or std.mem.eql(u8, pr.name, "step")));

        if (is_aria and skip.aria_label and (std.mem.eql(u8, pr.name, "aria-label") or std.mem.eql(u8, pr.name, "aria_label"))) continue;
        if (!is_aria and !is_data and !is_beh and !is_mot and !is_to and !is_std and !is_hidden) continue;

        if (is_hidden) {
            const rs = compose.resolveSpan(r.source, r.tokens, frame, pr.val_start, pr.val_end);
            const t0 = u.skipComments(r.tags, rs.start, rs.end);
            if (t0 < rs.end and (r.tags[t0] == .kw_true or (r.tags[t0] == .string and std.mem.eql(u8, u.unquote(r.slice(t0)), "true")))) {
                try out.appendSlice(r.gpa, " hidden");
            }
            continue;
        }

        const val = (try compose.resolveScalarText(r.gpa, r.source, r.tokens, frame, pr.val_start, pr.val_end)) orelse continue;
        defer r.gpa.free(val);

        if (is_beh) {
            try html_snap.appendDataAttr(r.gpa, out, "data-hull-behavior", val);
        } else if (is_mot) {
            try html_snap.appendDataAttr(r.gpa, out, "data-hull-motion", val);
        } else if (is_to) {
            try html_snap.appendDataAttr(r.gpa, out, "data-hull-route-link", val);
        } else if (isValidHtmlAttrName(pr.name)) {
            try appendNormalizedAttrName(r.gpa, out, pr.name);
            try out.appendSlice(r.gpa, "=\"");
            try u.appendHtmlEscaped(r.gpa, out, val);
            try out.append(r.gpa, '"');
            if ((std.mem.eql(u8, pr.name, "data_hull_machine") or std.mem.eql(u8, pr.name, "data-hull-machine")) and
                findProp(props, "data_hull_state") == null and findProp(props, "data-hull-state") == null)
            {
                for (r.ir.machines.items) |*m| {
                    if (std.mem.eql(u8, m.name, val) and m.initial_idx < m.states.items.len) {
                        try html_snap.appendDataAttr(r.gpa, out, "data-hull-state", m.states.items[m.initial_idx].name);
                        break;
                    }
                }
            }
        }
    }
}

fn emitDisabledAttrs(r: anytype, out: *std.ArrayList(u8), dp: PropSpan, frame: ?*const ComposeFrame) !void {
    const rs = compose.resolveSpan(r.source, r.tokens, frame, dp.val_start, dp.val_end);
    const t0 = u.skipComments(r.tags, rs.start, rs.end);
    if (t0 < rs.end and r.tags[t0] == .kw_true) {
        try out.appendSlice(r.gpa, " disabled aria-disabled=\"true\"");
        return;
    }
    const expr = try r.formatBindingExpr(rs.start, rs.end);
    defer r.gpa.free(expr);
    try out.appendSlice(r.gpa, " aria-disabled=\"false\"");
    if (expr.len > 0) try html_snap.appendDataAttr(r.gpa, out, "data-hull-disabled", expr);
}

fn emitBoolStateAttr(r: anytype, out: *std.ArrayList(u8), prop: ?PropSpan, frame: ?*const ComposeFrame, attr_name: []const u8, data_attr: []const u8) !void {
    var init_true = false;
    var expr_opt: ?[]u8 = null;
    defer if (expr_opt) |ex| r.gpa.free(ex);

    if (prop) |p| {
        const rs = compose.resolveSpan(r.source, r.tokens, frame, p.val_start, p.val_end);
        const t0 = u.skipComments(r.tags, rs.start, rs.end);
        if (t0 < rs.end and r.tags[t0] == .kw_true) {
            init_true = true;
        } else {
            const ex = try r.formatBindingExpr(rs.start, rs.end);
            if (ex.len > 0) {
                init_true = html_snap.isInitiallyTrueExpr(ex);
                expr_opt = ex;
            } else r.gpa.free(ex);
        }
    }
    try u.appendFmt(r.gpa, out, " {s}=\"{s}\"", .{ attr_name, if (init_true) "true" else "false" });
    if (expr_opt) |ex| try html_snap.appendDataAttr(r.gpa, out, data_attr, ex);
}

fn resolveNumOrDefault(r: anytype, prop: ?PropSpan, frame: ?*const ComposeFrame, def: []const u8) ![]u8 {
    if (prop) |p| {
        const rs = compose.resolveSpan(r.source, r.tokens, frame, p.val_start, p.val_end);
        const t0 = u.skipComments(r.tags, rs.start, rs.end);
        if (t0 < rs.end and (r.tags[t0] == .number or r.tags[t0] == .string)) {
            return if (r.tags[t0] == .string) u.unescapeSlabStr(r.gpa, u.unquote(r.slice(t0))) else r.gpa.dupe(u8, r.slice(t0));
        }
    }
    return r.gpa.dupe(u8, def);
}

/// Emits specialized semantic HTML primitives and `@canvas Canvas` placeholders.
/// Returns `true` if handled, `false` to fall back to `emit_html_render`.
pub fn tryEmitPrimitive(
    r: anytype,
    out: *std.ArrayList(u8),
    elem_name: []const u8,
    is_gpu: bool,
    props: []const PropSpan,
    class_str: []const u8,
    aria_role: ?[]const u8,
    label_val: ?[]const u8,
    child_start: ?usize,
    child_end: ?usize,
    depth: usize,
    frame: ?*const ComposeFrame,
    compose_depth: usize,
) !bool {
    const exp_aria = hasExplicitAriaLabel(props);
    const skip_al = label_val != null and !exp_aria;

    if (is_gpu and ir_mod.view_tree.isGpuCanvasTag(elem_name)) {
        const gid = r.gpu_canvas_count;
        r.gpu_canvas_count += 1;
        r.landmark_count += 1;
        try u.appendFmt(r.gpa, out, "<canvas data-hull-gpu=\"{d}\"", .{gid});
        try html_snap.appendDataAttr(r.gpa, out, "role", aria_role orelse "img");
        if (skip_al) try html_snap.appendAriaLabel(r.gpa, out, label_val.?);
        try out.appendSlice(r.gpa, " tabindex=\"0\"");
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        try emitEventAttrs(r, out, props, frame);
        try emitPassthroughAttrs(r, out, props, frame, .{ .aria_label = skip_al });
        try out.appendSlice(r.gpa, "></canvas>\n");
        return true;
    }

    if (!is_gpu and std.mem.eql(u8, elem_name, "Canvas")) {
        r.landmark_count += 1;
        try out.appendSlice(r.gpa, "<canvas");
        try html_snap.appendDataAttr(r.gpa, out, "role", aria_role orelse "img");
        if (skip_al) try html_snap.appendAriaLabel(r.gpa, out, label_val.?);
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        try emitEventAttrs(r, out, props, frame);
        try emitPassthroughAttrs(r, out, props, frame, .{ .aria_label = skip_al });
        try out.appendSlice(r.gpa, "></canvas>\n");
        return true;
    }

    if (std.mem.eql(u8, elem_name, "Input") or std.mem.eql(u8, elem_name, "TextInput") or std.mem.eql(u8, elem_name, "Textarea")) {
        const is_ta = elem_name[0] == 'T' and elem_name.len == 8;
        r.interactive_count += 1;
        if (is_ta) {
            try out.appendSlice(r.gpa, "<textarea");
        } else {
            const tv = if (findProp(props, "type")) |tp|
                (try compose.resolveScalarText(r.gpa, r.source, r.tokens, frame, tp.val_start, tp.val_end)) orelse try r.gpa.dupe(u8, "text")
            else
                try r.gpa.dupe(u8, "text");
            defer r.gpa.free(tv);
            try out.appendSlice(r.gpa, "<input type=\"");
            try u.appendHtmlEscaped(r.gpa, out, tv);
            try out.append(r.gpa, '"');
        }
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        try emitResolvedPropAttr(r, out, findProp(props, "placeholder"), "placeholder", frame);
        var input_key: []const u8 = "1";
        var ta_init: ?[]u8 = null;
        defer if (ta_init) |iv| r.gpa.free(iv);
        if (findProp(props, "value")) |vp| {
            const rs = compose.resolveSpan(r.source, r.tokens, frame, vp.val_start, vp.val_end);
            const t0 = u.skipComments(r.tags, rs.start, rs.end);
            if (t0 < rs.end and (r.tags[t0] == .string or r.tags[t0] == .number)) {
                const vtxt = try compose.resolveScalarText(r.gpa, r.source, r.tokens, rs.frame, rs.start, rs.end);
                if (is_ta) ta_init = vtxt else if (vtxt) |vt| {
                    defer r.gpa.free(vt);
                    try html_snap.appendDataAttr(r.gpa, out, "value", vt);
                }
            } else if (r.extractFieldName(rs.start, rs.end)) |fname| input_key = fname;
        }
        if (skip_al) try html_snap.appendAriaLabel(r.gpa, out, label_val.?);
        if (findProp(props, "disabled")) |dp| try emitDisabledAttrs(r, out, dp, frame);
        try html_snap.appendDataAttr(r.gpa, out, "data-hull-input", input_key);
        try emitEventAttrs(r, out, props, frame);
        try emitPassthroughAttrs(r, out, props, frame, .{ .aria_label = skip_al, .type_attr = !is_ta, .placeholder = true });
        if (is_ta) {
            try out.append(r.gpa, '>');
            if (ta_init) |iv| try u.appendHtmlEscaped(r.gpa, out, iv);
            try out.appendSlice(r.gpa, "</textarea>\n");
        } else try out.appendSlice(r.gpa, ">\n");
        return true;
    }

    if (std.mem.eql(u8, elem_name, "Label")) {
        try out.appendSlice(r.gpa, "<label");
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        try emitResolvedPropAttr(r, out, findProp(props, "for") orelse findProp(props, "html_for"), "for", frame);
        try emitEventAttrs(r, out, props, frame);
        try emitPassthroughAttrs(r, out, props, frame, .{});
        if (child_start != null and child_end != null) {
            try out.appendSlice(r.gpa, ">\n");
            try r.emitViewBody(out, child_start.?, child_end.?, depth + 1, frame, compose_depth);
            try html_snap.writeIndent(r.gpa, out, depth);
        } else {
            try out.append(r.gpa, '>');
            if (label_val) |lbl| try u.appendHtmlEscaped(r.gpa, out, lbl);
        }
        try out.appendSlice(r.gpa, "</label>\n");
        return true;
    }

    if (std.mem.eql(u8, elem_name, "Checkbox") or std.mem.eql(u8, elem_name, "Switch")) {
        r.interactive_count += 1;
        try u.appendFmt(r.gpa, out, "<button type=\"button\" role=\"{s}\"", .{if (elem_name[0] == 'C') "checkbox" else "switch"});
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        try emitBoolStateAttr(r, out, findProp(props, "checked") orelse findProp(props, "value"), frame, "aria-checked", "data-hull-checked");
        if (skip_al) try html_snap.appendAriaLabel(r.gpa, out, label_val.?);
        if (findProp(props, "disabled")) |dp| try emitDisabledAttrs(r, out, dp, frame);
        try emitEventAttrs(r, out, props, frame);
        try emitPassthroughAttrs(r, out, props, frame, .{ .aria_label = skip_al, .type_attr = true });
        try out.append(r.gpa, '>');
        if (child_start != null and child_end != null) {
            try out.append(r.gpa, '\n');
            try r.emitViewBody(out, child_start.?, child_end.?, depth + 1, frame, compose_depth);
            try html_snap.writeIndent(r.gpa, out, depth);
        } else if (label_val) |lbl| try u.appendHtmlEscaped(r.gpa, out, lbl);
        try out.appendSlice(r.gpa, "</button>\n");
        return true;
    }

    if (std.mem.eql(u8, elem_name, "Slider") or std.mem.eql(u8, elem_name, "Progress")) {
        const is_sl = elem_name[0] == 'S';
        if (is_sl) r.interactive_count += 1;
        const min_s = try resolveNumOrDefault(r, findProp(props, "min"), frame, "0");
        defer r.gpa.free(min_s);
        const max_s = try resolveNumOrDefault(r, findProp(props, "max"), frame, "100");
        defer r.gpa.free(max_s);
        const vp = findProp(props, "value");
        const now_s = try resolveNumOrDefault(r, vp, frame, "0");
        defer r.gpa.free(now_s);

        try out.appendSlice(r.gpa, if (is_sl) "<div role=\"slider\" tabindex=\"0\"" else "<div role=\"progressbar\"");
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        try html_snap.appendDataAttr(r.gpa, out, "aria-valuemin", min_s);
        try html_snap.appendDataAttr(r.gpa, out, "aria-valuemax", max_s);
        try html_snap.appendDataAttr(r.gpa, out, "aria-valuenow", now_s);
        if (vp) |v| {
            const rs = compose.resolveSpan(r.source, r.tokens, frame, v.val_start, v.val_end);
            if (r.extractFieldName(rs.start, rs.end)) |fnm| try html_snap.appendDataAttr(r.gpa, out, "data-hull-bind", fnm);
        }
        if (skip_al) try html_snap.appendAriaLabel(r.gpa, out, label_val.?);
        try emitEventAttrs(r, out, props, frame);
        try emitPassthroughAttrs(r, out, props, frame, .{ .aria_label = skip_al });
        if (child_start != null and child_end != null) {
            try out.appendSlice(r.gpa, ">\n");
            try r.emitViewBody(out, child_start.?, child_end.?, depth + 1, frame, compose_depth);
            try html_snap.writeIndent(r.gpa, out, depth);
        } else try out.append(r.gpa, '>');
        try out.appendSlice(r.gpa, "</div>\n");
        return true;
    }

    if (std.mem.eql(u8, elem_name, "Select") or std.mem.eql(u8, elem_name, "Combobox")) {
        r.interactive_count += 1;
        r.landmark_count += 1;
        try out.appendSlice(r.gpa, "<div");
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        if (findProp(props, "on_change")) |p| try r.emitEventAttr(out, "data-hull-on-change", p.val_start, p.val_end, frame, false);
        if (findProp(props, "on_submit")) |p| try r.emitEventAttr(out, "data-hull-on-submit", p.val_start, p.val_end, frame, false);
        try emitPassthroughAttrs(r, out, props, frame, .{ .aria_label = true });
        try out.appendSlice(r.gpa, ">\n");
        try html_snap.writeIndent(r.gpa, out, depth + 1);
        try out.appendSlice(r.gpa, "<button type=\"button\" role=\"combobox\"");
        try emitBoolStateAttr(r, out, findProp(props, "open") orelse findProp(props, "expanded"), frame, "aria-expanded", "data-hull-expanded");
        try out.appendSlice(r.gpa, " aria-haspopup=\"listbox\"");
        if (label_val) |lbl| try html_snap.appendAriaLabel(r.gpa, out, lbl) else try emitResolvedPropAttr(r, out, findProp(props, "aria-label") orelse findProp(props, "aria_label"), "aria-label", frame);
        if (findProp(props, "disabled")) |dp| try emitDisabledAttrs(r, out, dp, frame);
        if (findProp(props, "action") orelse findProp(props, "on_click")) |p| try r.emitEventAttr(out, "data-hull-action", p.val_start, p.val_end, frame, true);
        if (findProp(props, "on_keydown")) |p| try r.emitEventAttr(out, "data-hull-on-keydown", p.val_start, p.val_end, frame, false);
        if (findProp(props, "on_focus")) |p| try r.emitEventAttr(out, "data-hull-on-focus", p.val_start, p.val_end, frame, false);
        if (findProp(props, "on_blur")) |p| try r.emitEventAttr(out, "data-hull-on-blur", p.val_start, p.val_end, frame, false);
        try out.append(r.gpa, '>');
        if (findProp(props, "placeholder")) |pp| {
            if (try compose.resolveScalarText(r.gpa, r.source, r.tokens, frame, pp.val_start, pp.val_end)) |ph| {
                defer r.gpa.free(ph);
                try u.appendHtmlEscaped(r.gpa, out, ph);
            }
        } else if (label_val) |lbl| try u.appendHtmlEscaped(r.gpa, out, lbl);
        try out.appendSlice(r.gpa, "</button>\n");
        try html_snap.writeIndent(r.gpa, out, depth + 1);
        try out.appendSlice(r.gpa, "<div role=\"listbox\">\n");
        if (child_start != null and child_end != null) try r.emitViewBody(out, child_start.?, child_end.?, depth + 2, frame, compose_depth);
        try html_snap.writeIndent(r.gpa, out, depth + 1);
        try out.appendSlice(r.gpa, "</div>\n");
        try html_snap.writeIndent(r.gpa, out, depth);
        try out.appendSlice(r.gpa, "</div>\n");
        return true;
    }

    if (std.mem.eql(u8, elem_name, "Separator")) {
        var orient: []const u8 = "horizontal";
        var owned: ?[]u8 = null;
        defer if (owned) |o| r.gpa.free(o);
        if (findProp(props, "orientation")) |op| {
            if (try compose.resolveScalarText(r.gpa, r.source, r.tokens, frame, op.val_start, op.val_end)) |ov| {
                owned = ov;
                if (std.ascii.eqlIgnoreCase(ov, "vertical") or std.mem.endsWith(u8, ov, "Vertical")) orient = "vertical";
            }
        }
        try out.appendSlice(r.gpa, "<div role=\"separator\"");
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        try html_snap.appendDataAttr(r.gpa, out, "aria-orientation", orient);
        try emitEventAttrs(r, out, props, frame);
        try emitPassthroughAttrs(r, out, props, frame, .{});
        try out.appendSlice(r.gpa, "></div>\n");
        return true;
    }

    if (std.mem.eql(u8, elem_name, "Avatar")) {
        try out.appendSlice(r.gpa, "<span role=\"img\"");
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        if (skip_al) try html_snap.appendAriaLabel(r.gpa, out, label_val.?);
        try emitEventAttrs(r, out, props, frame);
        try emitPassthroughAttrs(r, out, props, frame, .{ .aria_label = skip_al });
        try out.append(r.gpa, '>');
        if (child_start != null and child_end != null) {
            try out.append(r.gpa, '\n');
            try r.emitViewBody(out, child_start.?, child_end.?, depth + 1, frame, compose_depth);
            try html_snap.writeIndent(r.gpa, out, depth);
        } else if (findProp(props, "fallback") orelse findProp(props, "value")) |fp| {
            if (try compose.resolveScalarText(r.gpa, r.source, r.tokens, frame, fp.val_start, fp.val_end)) |fv| {
                defer r.gpa.free(fv);
                try u.appendHtmlEscaped(r.gpa, out, fv);
            }
        }
        try out.appendSlice(r.gpa, "</span>\n");
        return true;
    }

    if (std.mem.eql(u8, elem_name, "Nav") or std.mem.eql(u8, elem_name, "Table")) {
        const is_nav = elem_name[0] == 'N';
        r.landmark_count += 1;
        try out.appendSlice(r.gpa, if (is_nav) "<nav" else "<div role=\"table\"");
        try html_snap.appendClassAttr(r.gpa, out, class_str);
        if (is_nav) if (aria_role) |ar| try html_snap.appendDataAttr(r.gpa, out, "role", ar);
        if (skip_al) try html_snap.appendAriaLabel(r.gpa, out, label_val.?);
        try emitEventAttrs(r, out, props, frame);
        try emitPassthroughAttrs(r, out, props, frame, .{ .aria_label = skip_al });
        try out.appendSlice(r.gpa, ">\n");
        if (child_start != null and child_end != null) try r.emitViewBody(out, child_start.?, child_end.?, depth + 1, frame, compose_depth);
        try html_snap.writeIndent(r.gpa, out, depth);
        try out.appendSlice(r.gpa, if (is_nav) "</nav>\n" else "</div>\n");
        return true;
    }

    return false;
}
