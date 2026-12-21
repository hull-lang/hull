//! Resumable HTML5 shell, `<link rel="modulepreload">` hints, and `<script id="__hull">` SoA JSON snapshot.
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, and `slab_ir`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const emit_css = @import("emit_css.zig");
const u = @import("emit_util.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

pub const PropSpan = struct {
    name: []const u8,
    val_start: usize,
    val_end: usize,
};

pub const PreloadHint = struct {
    href: []const u8,
};

pub fn resolvePageTitle(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir: *const ir_mod.IrModule,
    entries: []const ir_mod.view_plan.RootEntry,
    first_view_name: []const u8,
) !?[]u8 {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);

    // 1. Root @dom container `title: "..."` prop on the first rendered root view
    if (entries.len > 0 and entries[0].view_idx < ir.views.views.items.len) {
        const vspec = &ir.views.views.items[entries[0].view_idx];
        if (vspec.root_node) |root_idx| {
            if (root_idx < ir.views.nodes.items.len) {
                for (ir.views.nodeProps(&ir.views.nodes.items[root_idx])) |pr| {
                    if (std.mem.eql(u8, pr.name, "title") and pr.tok_start < pr.tok_end and tags[pr.tok_start] == .string) {
                        return try u.unescapeSlabStr(gpa, u.unquote(lexer.sliceOf(source, tokens, pr.tok_start)));
                    }
                }
            }
        }
    }

    // 2. Route metadata `title: "..."` matching initial view (fallback to first route with title)
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_toks = decls.items(.name_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);
    var first_route_title: ?[]const u8 = null;

    for (kinds, 0..) |k, di| {
        if (k != .route) continue;
        const b_start: usize = body_starts[di];
        const b_end: usize = end_toks[di];
        var route_view: []const u8 = "";
        var route_title: ?[]const u8 = null;
        var i: usize = name_toks[di] + 1;
        while (i < b_end) : (i += 1) {
            if (tags[i] == .kw_view or tags[i] == .arrow) {
                var v = u.skipComments(tags, i + 1, b_end);
                if (v < b_end and tags[v] == .colon) v = u.skipComments(tags, v + 1, b_end);
                if (v < b_end and tags[v] == .ident) route_view = lexer.sliceOf(source, tokens, v);
            } else if (i >= b_start and tags[i] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "title")) {
                var t = u.skipComments(tags, i + 1, b_end);
                if (t < b_end and tags[t] == .colon) t = u.skipComments(tags, t + 1, b_end);
                if (t < b_end and tags[t] == .string) route_title = lexer.sliceOf(source, tokens, t);
            }
        }
        if (route_title) |rt| {
            if (std.mem.eql(u8, route_view, first_view_name)) {
                return try u.unescapeSlabStr(gpa, u.unquote(rt));
            }
            if (first_route_title == null) first_route_title = rt;
        }
    }
    if (first_route_title) |rt| return try u.unescapeSlabStr(gpa, u.unquote(rt));
    return null;
}

pub fn emitShellHead(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    view_name: []const u8,
    page_title: ?[]const u8,
    preload_href: ?[]const u8,
) !void {
    try out.appendSlice(gpa, "<!DOCTYPE html>\n<html lang=\"en\" data-theme=\"light\">\n<head>\n");
    try out.appendSlice(gpa, "  <meta charset=\"utf-8\">\n");
    try out.appendSlice(gpa, "  <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n");
    try out.appendSlice(gpa, "  <title>");
    try u.appendHtmlEscaped(gpa, out, page_title orelse view_name);
    try out.appendSlice(gpa, "</title>\n");
    try out.appendSlice(gpa, "  <link rel=\"stylesheet\" href=\"app.css\">\n");
    if (preload_href) |href| {
        try out.appendSlice(gpa, "  <link rel=\"modulepreload\" href=\"./");
        try u.appendHtmlEscaped(gpa, out, href);
        try out.appendSlice(gpa, "\">\n");
    }
    try out.appendSlice(gpa, "</head>\n<body>\n");
    try out.appendSlice(gpa, "  <div id=\"hull-root\" data-hull-view=\"");
    try u.appendHtmlEscaped(gpa, out, view_name);
    try out.appendSlice(gpa, "\">\n");
}

pub fn emitShellFoot(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    ir: *const ir_mod.IrModule,
    slab_sig_hex: []const u8,
) !void {
    try out.appendSlice(gpa, "  </div>\n");
    try emitSnapshotScript(gpa, out, ir, slab_sig_hex);
    try out.appendSlice(gpa, "  <script type=\"module\" src=\"./app.js\"></script>\n");
    try out.appendSlice(gpa, "</body>\n</html>\n");
}

pub fn emitSnapshotScript(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    ir: *const ir_mod.IrModule,
    slab_sig_hex: []const u8,
) !void {
    const has_tbl = ir.tables.items.len > 0;
    const slab_name: []const u8 = if (has_tbl) ir.tables.items[0].name else "State";
    const slab_cap: u32 = if (has_tbl) @max(@as(u32, 1), ir.tables.items[0].capacity) else 1;

    try out.appendSlice(gpa, "  <script id=\"__hull\" type=\"application/json\">{\"slab\":\"");
    try u.appendJsonEscaped(gpa, out, slab_name);
    try u.appendFmt(gpa, out, "\",\"sig\":\"{s}\",\"capacity\":{d},\"count\":0,\"state_rev\":0,\"fields\":{{", .{
        slab_sig_hex,
        slab_cap,
    });

    if (has_tbl) {
        const tbl = &ir.tables.items[0];
        var first = true;
        for (tbl.columns.items) |col| {
            if (col.kind != .scalar) continue;
            if (!first) try out.append(gpa, ',');
            first = false;
            try out.append(gpa, '"');
            try u.appendJsonEscaped(gpa, out, col.name);
            const is_str = std.mem.eql(u8, col.type_name, "Str") or std.mem.eql(u8, col.type_name, "String") or std.mem.eql(u8, col.type_name, "str");
            try out.appendSlice(gpa, if (is_str) "\":\"\"" else if (col.is_optional) "\":-1" else "\":0");
        }
        for (tbl.derived.items) |d| {
            if (!first) try out.append(gpa, ',');
            first = false;
            try out.append(gpa, '"');
            try u.appendJsonEscaped(gpa, out, d.name);
            try out.appendSlice(gpa, "\":0");
        }
    }

    try out.appendSlice(gpa, "}}</script>\n");
}

pub fn isInitiallyTrueExpr(expr: []const u8) bool {
    return if (std.mem.indexOf(u8, expr, "==")) |pos| std.mem.eql(u8, expr[pos + 2 ..], "0") else false;
}

pub fn mapAriaRole(role_opt: ?[]const u8, elem_name: []const u8) ?[]const u8 {
    if (role_opt) |r| {
        const map = .{
            .{ "Main", "main" },             .{ "Region", "region" },     .{ "Toolbar", "toolbar" },
            .{ "Status", "status" },         .{ "Dialog", "dialog" },     .{ "Group", "group" },
            .{ "ListItem", "listitem" },     .{ "List", "list" },         .{ "Navigation", "navigation" },
            .{ "Alert", "alert" },           .{ "Img", "img" },           .{ "Option", "option" },
            .{ "Listbox", "listbox" },       .{ "Combobox", "combobox" }, .{ "Tab", "tab" },
            .{ "TabList", "tablist" },       .{ "TabPanel", "tabpanel" }, .{ "Menu", "menu" },
            .{ "MenuItem", "menuitem" },     .{ "Table", "table" },       .{ "Row", "row" },
            .{ "Cell", "cell" },             .{ "ColumnHeader", "columnheader" },
            .{ "Banner", "banner" },         .{ "Search", "search" },     .{ "Form", "form" },
            .{ "Separator", "separator" },   .{ "Slider", "slider" },     .{ "ProgressBar", "progressbar" },
            .{ "Switch", "switch" },         .{ "Checkbox", "checkbox" }, .{ "AlertDialog", "alertdialog" },
            .{ "RadioGroup", "radiogroup" }, .{ "Radio", "radio" },       .{ "Tooltip", "tooltip" },
        };
        inline for (map) |e| if (std.mem.eql(u8, r, e[0])) return e[1];
        return r;
    }
    return if (std.mem.eql(u8, elem_name, "Dialog")) "dialog" else null;
}

pub fn mapContainerTag(aria_role: ?[]const u8, elem_name: []const u8) []const u8 {
    if (aria_role) |r| {
        if (std.mem.eql(u8, r, "main")) return "main";
        if (std.mem.eql(u8, r, "region")) return "section";
        if (std.mem.eql(u8, r, "navigation")) return "nav";
    }
    if (std.mem.eql(u8, elem_name, "Nav")) return "nav";
    if (std.mem.eql(u8, elem_name, "Section")) return "section";
    if (std.mem.eql(u8, elem_name, "Header")) return "header";
    if (std.mem.eql(u8, elem_name, "Aside")) return "aside";
    if (std.mem.eql(u8, elem_name, "Footer")) return "footer";
    if (std.mem.eql(u8, elem_name, "Main")) return "main";
    if (std.mem.eql(u8, elem_name, "Form")) return "form";
    return "div";
}

pub fn isPropNameToken(tag: Tag) bool {
    return tag == .ident or tag == .kw_action or tag == .kw_style or tag == .kw_disabled or
        tag == .kw_selected or tag == .kw_checked or tag == .kw_open or tag == .kw_active or
        tag == .kw_for;
}

pub fn appendClassAttr(gpa: std.mem.Allocator, out: *std.ArrayList(u8), classes: []const u8) !void {
    if (classes.len == 0) return;
    try u.appendFmt(gpa, out, " class=\"{s}\"", .{classes});
}

pub fn appendAriaLabel(gpa: std.mem.Allocator, out: *std.ArrayList(u8), lbl: []const u8) !void {
    try out.appendSlice(gpa, " aria-label=\"");
    try u.appendHtmlEscaped(gpa, out, lbl);
    try out.append(gpa, '"');
}

pub fn appendDataAttr(gpa: std.mem.Allocator, out: *std.ArrayList(u8), attr: []const u8, val: []const u8) !void {
    try u.appendFmt(gpa, out, " {s}=\"", .{attr});
    try u.appendHtmlEscaped(gpa, out, val);
    try out.append(gpa, '"');
}

pub fn writeIndent(gpa: std.mem.Allocator, out: *std.ArrayList(u8), depth: usize) !void {
    for (0..depth) |_| try out.appendSlice(gpa, "  ");
}

pub fn skipLetStatement(source: []const u8, tokens: *const TokenList, tags: []const Tag, start: usize, limit: usize) usize {
    var i = start + 1;
    var bd: usize = 0;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_brace) bd += 1 else if (tags[i] == .r_brace and bd > 0) {
            bd -= 1;
            if (bd == 0) return i + 1;
        } else if (bd == 0 and lexer.hasNewlineBetween(source, tokens, i - 1, i)) return i;
    }
    return i;
}

pub fn parseProps(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, limit: usize, out: *std.ArrayList(PropSpan)) !void {
    const tags = tokens.items(.tag);
    var i = start;
    var pdepth: usize = 0;
    while (i < limit) {
        if (tags[i] == .comment) {
            i += 1;
            continue;
        }
        if (tags[i] == .l_paren) {
            pdepth += 1;
            i += 1;
            continue;
        }
        if (tags[i] == .r_paren) {
            if (pdepth > 0) pdepth -= 1;
            i += 1;
            continue;
        }
        if (pdepth == 0 and isPropNameToken(tags[i])) {
            const starts = tokens.items(.start);
            var name_end_tok = i;
            var prev_end = lexer.tokenEnd(source, tags[i], starts[i]);
            var c = i + 1;
            while (c + 1 < limit and tags[c] == .minus and isPropNameToken(tags[c + 1]) and
                starts[c] == prev_end and starts[c + 1] == starts[c] + 1)
            {
                name_end_tok = c + 1;
                prev_end = lexer.tokenEnd(source, tags[name_end_tok], starts[name_end_tok]);
                c = name_end_tok + 1;
            }
            c = u.skipComments(tags, name_end_tok + 1, limit);
            if (c < limit and tags[c] == .colon) {
                const name_slice = if (name_end_tok == i)
                    lexer.sliceOf(source, tokens, i)
                else
                    source[starts[i]..prev_end];
                const vs = u.skipComments(tags, c + 1, limit);
                const ve = u.scanPropEnd(tags, vs, limit);
                try out.append(gpa, .{ .name = name_slice, .val_start = vs, .val_end = ve });
                i = if (ve < limit and tags[ve] == .comma) ve + 1 else ve;
                continue;
            }
        }
        i += 1;
    }
}

pub fn resolveStyleProp(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, css: *const emit_css.CssOutput, start: usize, end: usize, class_buf: *std.ArrayList(u8)) !void {
    const tags = tokens.items(.tag);
    const i = u.skipComments(tags, start, end);
    if (i >= end or tags[i] != .ident) return;
    const style_name = lexer.sliceOf(source, tokens, i);
    var variants: std.ArrayList([]u8) = .empty;
    defer {
        for (variants.items) |v| gpa.free(v);
        variants.deinit(gpa);
    }
    const lp = u.skipComments(tags, i + 1, end);
    if (lp < end and tags[lp] == .l_paren) {
        const rp = u.findMatchingParen(tags, lp, end) orelse end;
        var p = lp + 1;
        while (p < rp) {
            p = u.skipComments(tags, p, rp);
            if (p >= rp) break;
            var ab: std.ArrayList(u8) = .empty;
            defer ab.deinit(gpa);
            while (p < rp and tags[p] != .comma) : (p += 1) {
                if (tags[p] != .comment) try ab.appendSlice(gpa, lexer.sliceOf(source, tokens, p));
            }
            if (ab.items.len > 0) try variants.append(gpa, try ab.toOwnedSlice(gpa));
            if (p < rp and tags[p] == .comma) p += 1;
        }
    }
    var vs: std.ArrayList([]const u8) = .empty;
    defer vs.deinit(gpa);
    for (variants.items) |v| try vs.append(gpa, v);
    try css.appendStyleClasses(gpa, class_buf, style_name, vs.items);
}
