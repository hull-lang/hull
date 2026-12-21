//! Compile-time Dead Interactive Control Verifier (`control_check`):
//! - `E_DEAD_CONTROL`: rejects `Button(...)` and `Link(...)` elements that have
//!   no wired interaction handler, navigation target, declarative Slab runtime
//!   trigger, atomic headless behavior, form submit/reset type, or static
//!   `disabled: true` / `aria_disabled: true` state.
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, `layout.zig`, `scan.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const scan = @import("scan.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;

const Scope = struct { close_tok: usize, has_selection: bool };

const BUTTON_HANDLER_PROPS = [_][]const u8{
    "action",               "on_click",                 "on_press",                 "on_change",
    "on_submit",            "on_keydown",               "to",                       "aria_controls",
    "data_hull_send",      "data_hull_open_target",   "data_hull_open",          "data_hull_close_target",
    "data_hull_close",     "data_hull_route_link",    "data_hull_nav",           "data_hull_theme_toggle",
    "data_hull_theme",     "data_hull_toast_trigger", "data_hull_toast",         "data_hull_stream_toggle",
    "data_hull_cmd",       "data_hull_toggle",        "data_hull_copy",          "data_hull_tab",
    "data_hull_sort",      "data_hull_filter",        "data_hull_reset",
};

const LINK_HANDLER_PROPS = [_][]const u8{
    "to",                      "action",                   "on_click",              "on_press",
    "data_hull_route_link",   "data_hull_nav",           "data_hull_send",       "data_hull_open_target",
    "data_hull_open",         "data_hull_close_target",  "data_hull_close",      "data_hull_theme_toggle",
    "data_hull_theme",        "data_hull_toast_trigger", "data_hull_toast",
};

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, sink: DiagSink) !void {
    const tokens = &unit.tokens;
    const decls = &unit.parse.decls;
    const kinds, const body_starts, const end_toks = .{ decls.items(.kind), decls.items(.body_start_tok), decls.items(.end_tok) };
    for (kinds, 0..) |k, di| {
        if (k != .view) continue;
        const bs: usize = body_starts[di] + 1;
        const be: usize = end_toks[di] -| 1;
        if (bs >= be or be > tokens.len) continue;
        try checkViewBody(gpa, source, tokens, bs, be, sink);
    }
}

fn checkViewBody(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, sink: DiagSink) !void {
    const tags = tokens.items(.tag);
    var scopes: std.ArrayList(Scope) = .empty;
    defer scopes.deinit(gpa);

    var i = start;
    while (i < end) : (i += 1) {
        while (scopes.items.len > 0 and scopes.items[scopes.items.len - 1].close_tok <= i) _ = scopes.pop();
        if (tags[i] != .ident) continue;

        const elem_name = lexer.sliceOf(source, tokens, i);
        if (elem_name.len == 0 or elem_name[0] < 'A' or elem_name[0] > 'Z') continue;
        if (scan.prevNonComment(tags, i, start)) |prev| if (tags[prev] == .dot) continue;

        const next = scan.skipComments(tags, i + 1, end);
        if (next >= end) continue;
        if (tags[next] == .l_brace) {
            if (scan.findMatchingBrace(tags, next, end)) |rb| try scopes.append(gpa, .{ .close_tok = rb, .has_selection = false });
            i = next;
            continue;
        }
        if (tags[next] != .l_paren) continue;
        const rp = scan.findMatchingParen(tags, next, end) orelse continue;

        const is_btn = std.mem.eql(u8, elem_name, "Button");
        const is_lnk = std.mem.eql(u8, elem_name, "Link");
        if (is_btn or is_lnk) {
            var in_sel = false;
            for (scopes.items) |sc| if (sc.has_selection) { in_sel = true; break; };
            try checkControlProps(gpa, source, tokens, i, is_btn, next + 1, rp, scopes.items.len, in_sel, sink);
        }

        const after = scan.skipComments(tags, rp + 1, end);
        if (after < end and tags[after] == .l_brace) {
            if (scan.findMatchingBrace(tags, after, end)) |rb| {
                try scopes.append(gpa, .{ .close_tok = rb, .has_selection = propsHaveBehavior(source, tokens, next + 1, rp, "selection") });
            }
        }
        i = rp;
    }
}

fn checkControlProps(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    elem_tok: usize,
    is_button: bool,
    start: usize,
    end: usize,
    enclosing_depth: usize,
    in_selection: bool,
    sink: DiagSink,
) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var wired, var has_radio, var has_option, var has_checked, var has_selected = .{ false, false, false, false, false };
    var label_text: []const u8 = "";

    var pdepth: usize = 0;
    var bdepth: usize = 0;
    var kdepth: usize = 0;
    var j = start;
    while (j < end) {
        switch (tags[j]) {
            .comment => { j += 1; continue; },
            .l_paren => { pdepth += 1; j += 1; continue; },
            .r_paren => { if (pdepth > 0) pdepth -= 1; j += 1; continue; },
            .l_brace => { bdepth += 1; j += 1; continue; },
            .r_brace => { if (bdepth > 0) bdepth -= 1; j += 1; continue; },
            .l_bracket => { kdepth += 1; j += 1; continue; },
            .r_bracket => { if (kdepth > 0) kdepth -= 1; j += 1; continue; },
            else => {},
        }
        if (pdepth == 0 and bdepth == 0 and kdepth == 0 and scan.isWordTag(tags[j])) {
            var name_end = j;
            var col = scan.skipComments(tags, j + 1, end);
            while (col + 1 < end and tags[col] == .minus and scan.isWordTag(tags[col + 1])) {
                name_end = col + 1;
                col = scan.skipComments(tags, name_end + 1, end);
            }
            if (col < end and tags[col] == .colon) {
                const prop_name = source[starts[j]..lexer.tokenEnd(source, tags[name_end], starts[name_end])];
                const vs = scan.skipComments(tags, col + 1, end);
                const ve = scan.findPropValueEnd(tags, vs, end);

                if (propEqlNorm(prop_name, "label")) {
                    label_text = extractLabelPreview(source, tokens, vs, ve);
                } else if (propEqlNorm(prop_name, "href")) {
                    if (hasValidHref(source, tokens, vs, ve)) wired = true;
                } else if (propEqlNorm(prop_name, "disabled") or propEqlNorm(prop_name, "aria_disabled")) {
                    if (isStaticTrue(source, tokens, vs, ve)) wired = true;
                } else if (is_button) {
                    if (matchesPropList(prop_name, &BUTTON_HANDLER_PROPS)) {
                        if (hasNonEmptyValue(source, tokens, vs, ve)) wired = true;
                    } else if (propEqlNorm(prop_name, "type")) {
                        if (isFormSubmitOrReset(source, tokens, vs, ve)) wired = true;
                    } else if (propEqlNorm(prop_name, "behavior")) {
                        if (hasInteractiveBehavior(source, tokens, vs, ve)) wired = true;
                    } else if (propEqlNorm(prop_name, "role")) {
                        if (valueEqlIgnoreCase(source, tokens, vs, ve, "radio")) has_radio = true;
                        if (valueEqlIgnoreCase(source, tokens, vs, ve, "option")) has_option = true;
                    } else if (propEqlNorm(prop_name, "aria_checked")) {
                        if (hasNonEmptyValue(source, tokens, vs, ve)) has_checked = true;
                    } else if (propEqlNorm(prop_name, "aria_selected")) {
                        if (hasNonEmptyValue(source, tokens, vs, ve)) has_selected = true;
                    }
                } else if (matchesPropList(prop_name, &LINK_HANDLER_PROPS)) {
                    if (hasNonEmptyValue(source, tokens, vs, ve)) wired = true;
                }

                j = if (ve < end and tags[ve] == .comma) ve + 1 else ve;
                continue;
            }
        }
        j += 1;
    }

    // Selection-delegated radio/option items: wired inside a `behavior: "... selection ..."`
    // container OR when authored as a root-level reusable item view (`enclosing_depth == 0`).
    if (is_button and !wired and (in_selection or enclosing_depth == 0)) {
        if ((has_radio and has_checked) or (has_option and has_selected)) wired = true;
    }
    if (wired) return;

    const bs = starts[elem_tok];
    const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
    if (is_button) {
        const msg = if (label_text.len > 0)
            try sink.allocPrint(gpa, "dead Button \"{s}\" has no action, machine event (data_hull_send), href, or disabled state", .{label_text})
        else
            "dead Button has no action, machine event (data_hull_send), href, or disabled state";
        const ce = if (label_text.len > 0)
            try sink.allocPrint(gpa, "Button(label: \"{s}\") has no wired interaction handler", .{label_text})
        else
            "Button(...) has no wired interaction handler";
        try sink.emit(
            gpa, source, bs, be, "E_DEAD_CONTROL", msg, ce,
            "Wire an interaction (`action: <fn>`, `on_click: <fn>`, `data_hull_send: \"Machine:EVENT\"`, `data_hull_open_target: \"<id>\"`, `to: \"/route\"`, `href: \"...\"`, `type: Submit`), or mark `disabled: true`.",
            null,
        );
    } else {
        const msg = if (label_text.len > 0)
            try sink.allocPrint(gpa, "dead Link \"{s}\" has no href, to route, action, or disabled state", .{label_text})
        else
            "dead Link has no href, to route, action, or disabled state";
        const ce = if (label_text.len > 0)
            try sink.allocPrint(gpa, "Link(label: \"{s}\") has no navigation target or click handler", .{label_text})
        else
            "Link(...) has no navigation target or click handler";
        try sink.emit(
            gpa, source, bs, be, "E_DEAD_CONTROL", msg, ce,
            "Add `href: \"...\"` or `to: \"/route\"`, bind `action:` / `on_click:`, or mark `disabled: true`.",
            null,
        );
    }
}

fn propEqlNorm(raw: []const u8, canonical: []const u8) bool {
    if (raw.len != canonical.len) return false;
    for (raw, canonical) |a, b| if ((if (a == '-') '_' else a) != b) return false;
    return true;
}

fn matchesPropList(raw: []const u8, list: []const []const u8) bool {
    for (list) |item| if (propEqlNorm(raw, item)) return true;
    return false;
}

fn extractLabelPreview(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) []const u8 {
    const tags = tokens.items(.tag);
    const t0 = scan.skipComments(tags, vs, ve);
    if (t0 >= ve) return "";
    const raw = lexer.sliceOf(source, tokens, t0);
    return if (tags[t0] == .string) scan.unquote(raw) else raw;
}

fn hasNonEmptyValue(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) bool {
    const tags = tokens.items(.tag);
    const t0 = scan.skipComments(tags, vs, ve);
    if (t0 >= ve) return false;
    if (tags[t0] == .string) return std.mem.trim(u8, scan.unquote(lexer.sliceOf(source, tokens, t0)), " \t\r\n").len > 0;
    return true;
}

fn hasValidHref(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) bool {
    const tags = tokens.items(.tag);
    const t0 = scan.skipComments(tags, vs, ve);
    if (t0 >= ve) return false;
    if (tags[t0] == .string) {
        const trimmed = std.mem.trim(u8, scan.unquote(lexer.sliceOf(source, tokens, t0)), " \t\r\n");
        return trimmed.len > 0 and !std.mem.eql(u8, trimmed, "#");
    }
    return true;
}

fn isStaticTrue(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) bool {
    const tags = tokens.items(.tag);
    const t0 = scan.skipComments(tags, vs, ve);
    if (t0 >= ve) return false;
    if (tags[t0] == .kw_true) return true;
    return tags[t0] == .string and std.ascii.eqlIgnoreCase(scan.unquote(lexer.sliceOf(source, tokens, t0)), "true");
}

fn valueEqlIgnoreCase(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize, target: []const u8) bool {
    const tags = tokens.items(.tag);
    const t0 = scan.skipComments(tags, vs, ve);
    if (t0 >= ve) return false;
    var tok = t0;
    const after = scan.skipComments(tags, t0 + 1, ve);
    if (after < ve and tags[after] == .dot) {
        const rhs = scan.skipComments(tags, after + 1, ve);
        if (rhs < ve) tok = rhs;
    }
    const raw = lexer.sliceOf(source, tokens, tok);
    return std.ascii.eqlIgnoreCase(if (tags[tok] == .string) scan.unquote(raw) else raw, target);
}

fn isFormSubmitOrReset(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) bool {
    return valueEqlIgnoreCase(source, tokens, vs, ve, "submit") or valueEqlIgnoreCase(source, tokens, vs, ve, "reset");
}

fn hasInteractiveBehavior(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) bool {
    return hasBehaviorToken(source, tokens, vs, ve, "disclosure") or
        hasBehaviorToken(source, tokens, vs, ve, "selection") or
        hasBehaviorToken(source, tokens, vs, ve, "theme_toggle") or
        hasBehaviorToken(source, tokens, vs, ve, "triggers");
}

fn hasBehaviorToken(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize, needle: []const u8) bool {
    const tags = tokens.items(.tag);
    var v = vs;
    while (v < ve) : (v += 1) {
        if (tags[v] == .string) {
            var it = std.mem.tokenizeAny(u8, scan.unquote(lexer.sliceOf(source, tokens, v)), " \t,");
            while (it.next()) |w| if (std.mem.eql(u8, w, needle)) return true;
        } else if (tags[v] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, v), needle)) return true;
    }
    return false;
}

fn propsHaveBehavior(source: []const u8, tokens: *const TokenList, start: usize, end: usize, needle: []const u8) bool {
    const tags = tokens.items(.tag);
    var depth: usize = 0;
    var j = start;
    while (j < end) {
        if (tags[j] == .l_paren or tags[j] == .l_brace or tags[j] == .l_bracket) { depth += 1; j += 1; continue; }
        if (tags[j] == .r_paren or tags[j] == .r_brace or tags[j] == .r_bracket) { if (depth > 0) depth -= 1; j += 1; continue; }
        if (depth == 0 and scan.isWordTag(tags[j]) and std.mem.eql(u8, lexer.sliceOf(source, tokens, j), "behavior")) {
            const col = scan.skipComments(tags, j + 1, end);
            if (col < end and tags[col] == .colon) {
                const vs = scan.skipComments(tags, col + 1, end);
                const ve = scan.findPropValueEnd(tags, vs, end);
                if (hasBehaviorToken(source, tokens, vs, ve, needle)) return true;
                j = if (ve < end and tags[ve] == .comma) ve + 1 else ve;
                continue;
            }
        }
        j += 1;
    }
    return false;
}

test "control_check: E_DEAD_CONTROL rejects unwired Button and Link, accepts real bindings" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");

    const dead_cases = [_][]const u8{
        "view V() { @dom Stack(role: Main) { Button(label: \"Cmd K\") } }",
        "view V() { @dom Stack(role: Main) { Button(data_testid: \"cmd-btn\", id: \"cmd\", label: \"Cmd K\") } }",
        "view V() { @dom Stack(role: Main) { Button(data_hull_send: \"\", label: \"Empty Send\") } }",
        "view V() { @dom Stack(role: Main) { Button(disabled: false, label: \"Enabled Dead\") } }",
        "hull S { busy: bool }\nview V(s: S) { @dom Stack(role: Main) { Button(disabled: s.busy, label: \"Dyn Disabled\") } }",
        "view V() { @dom Stack(role: Main) { Button(behavior: \"toggle\", label: \"Unwired Toggle\") } }",
        "view V() { @dom Stack(role: Main) { Button(aria_checked: \"false\", label: \"Orphan Radio\", role: Radio) } }",
        "view V() { @dom Stack(role: Main) { Dialog(behavior: \"command\", label: \"Cmd\") { Button(aria_selected: \"false\", label: \"Dead Cmd\", role: Option) } } }",
        "view V() { @dom Stack(role: Main) { Link(label: \"Docs\") } }",
        "view V() { @dom Stack(role: Main) { Link(href: \"#\", label: \"Placeholder\") } }",
        "view V() { @dom Stack(role: Main) { Link(href: \"\", label: \"Empty\") } }",
    };
    for (dead_cases) |src| {
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        var rep = try root.verify(gpa, src, &unit);
        defer rep.deinit(gpa);
        try std.testing.expect(rep.hasCode("E_DEAD_CONTROL"));
    }

    // Verify diagnostic message includes the dead button label
    const msg_src = "view V() { @dom Stack(role: Main) { Button(label: \"Cmd K\") } }";
    var mu = try syntax.parseUnit(gpa, msg_src);
    defer mu.deinit(gpa);
    var mrep = try root.verify(gpa, msg_src, &mu);
    defer mrep.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), mrep.diagnostics.items.len);
    try std.testing.expect(std.mem.indexOf(u8, mrep.diagnostics.items[0].message, "Cmd K") != null);

    const wired_src =
        \\hull S { count: u32 }
        \\action inc(s: mut S) { s.count += 1 }
        \\view SelectOpt(label: Str) { Button(aria_selected: "false", label: label, role: Option) }
        \\view V(s: S) {
        \\  @dom Stack(role: Main) {
        \\    Button(action: inc, label: "Increment")
        \\    Button(on_click: inc, label: "Click")
        \\    Button(on-press: inc, label: "Press")
        \\    Button(data_hull_send: "Flow:NEXT", label: "Next")
        \\    Button(data-hull-open-target: "cmd-palette", label: "Command")
        \\    Dialog(id: "cmd-palette", label: "Palette") { Text(value: "Search") }
        \\    Button(data_hull_theme_toggle: "1", label: "Theme")
        \\    Button(href: "/docs", label: "Docs")
        \\    Button(to: "/charts", label: "Charts")
        \\    Button(type: Submit, label: "Save")
        \\    Button(type: "reset", label: "Reset")
        \\    Button(disabled: true, label: "Coming Soon")
        \\    Button(aria-disabled: "true", label: "Locked")
        \\    Button(behavior: "disclosure", aria_controls: "panel-1", label: "Expand")
        \\    Section(id: "panel-1", label: "Details") { Text(value: "Body") }
        \\    Stack(behavior: "roving_focus selection", role: RadioGroup, label: "Days") {
        \\      Button(aria_checked: "true", label: "1", role: Radio)
        \\    }
        \\    Link(href: "/about", label: "About")
        \\    Link(to: "/sync", label: "Sync")
        \\    Link(action: inc, label: "Act Link")
        \\    Link(on_click: inc, label: "Click Link")
        \\  }
        \\}
    ;
    var ok_unit = try syntax.parseUnit(gpa, wired_src);
    defer ok_unit.deinit(gpa);
    var ok_rep = try root.verify(gpa, wired_src, &ok_unit);
    defer ok_rep.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), ok_rep.diagnostics.items.len);
}
