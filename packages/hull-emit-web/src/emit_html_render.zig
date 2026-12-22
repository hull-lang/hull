//! Resumable SSR HTML View Renderer (`index.html`) with Zero-Overhead Inline `view`
//! Composition, `Slot()` Expansion, Semantic UI Primitives, and `@canvas Canvas` Placeholders.
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, `slab_ir`, and local emitters.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const emit_css = @import("emit_css.zig");
const html_snap = @import("emit_html_snap.zig");
const compose = @import("emit_html_compose.zig");
const primitives = @import("emit_html_primitives.zig");
const widgets = @import("emit_html_widgets.zig");
const u = @import("emit_util.zig");

const lexer = syntax.lexer;
const ast = syntax.ast;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const PropSpan = html_snap.PropSpan;
const ComposeFrame = compose.ComposeFrame;

pub const HtmlOutput = struct {
    html: []u8,
    landmark_count: usize,
    interactive_count: usize,
    hitch_count: usize = 0,

    pub fn deinit(self: *HtmlOutput, gpa: std.mem.Allocator) void {
        gpa.free(self.html);
    }
};

const Renderer = struct {
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    tokens: *const TokenList,
    tags: []const Tag,
    ir: *const ir_mod.IrModule,
    css: *const emit_css.CssOutput,
    landmark_count: usize = 0,
    interactive_count: usize = 0,
    gpu_canvas_count: usize = 0,
    hitch_count: usize = 0,
    outlet_views: []const usize = &.{},
    outlet_layout: []const u8 = "",
    first_view_name: []const u8 = "",
    first_layout_name: []const u8 = "",
    in_outlet: bool = false,

    pub fn isDeclaredHitch(self: *const Renderer, name: []const u8) bool {
        const decls = &self.unit.parse.decls;
        for (decls.items(.kind), decls.items(.name_id)) |k, nid| {
            if (k == .hitch and std.mem.eql(u8, self.unit.pool.slice(nid), name)) return true;
        }
        return false;
    }

    pub fn slice(self: *const Renderer, idx: usize) []const u8 {
        return lexer.sliceOf(self.source, self.tokens, idx);
    }

    pub fn lookupActionId(self: *const Renderer, name: []const u8) ?u32 {
        if (self.ir.findAction(name)) |a| return a.id;
        return null;
    }

    fn lookupEnumOrdinal(self: *const Renderer, ename: []const u8, vname: []const u8) ?u32 {
        for (self.ir.enums.items) |e| {
            if (!std.mem.eql(u8, e.name, ename)) continue;
            for (e.variants.items, 0..) |v, ord| {
                if (std.mem.eql(u8, v, vname)) return @intCast(ord);
            }
        }
        return null;
    }

    pub fn emitViewBody(
        self: *Renderer,
        out: *std.ArrayList(u8),
        start: usize,
        limit: usize,
        depth: usize,
        frame: ?*const ComposeFrame,
        compose_depth: usize,
    ) std.mem.Allocator.Error!void {
        var i = start;
        var pending_gpu = false;
        while (i < limit) {
            i = u.skipComments(self.tags, i, limit);
            if (i >= limit) break;
            if (self.tags[i] == .annotation) {
                const ann = self.slice(i);
                if (std.mem.eql(u8, ann, "@canvas")) {
                    pending_gpu = true;
                } else if (std.mem.eql(u8, ann, "@dom")) {
                    pending_gpu = false;
                }
                i += 1;
                continue;
            }
            if (self.tags[i] == .kw_let) {
                pending_gpu = false;
                i = html_snap.skipLetStatement(self.source, self.tokens, self.tags, i, limit);
                continue;
            }
            if (self.tags[i] == .kw_when or self.tags[i] == .kw_if) {
                pending_gpu = false;
                i = try self.emitWhenBlock(out, i, limit, depth, frame, compose_depth);
                continue;
            }
            if (self.tags[i] == .kw_each) {
                pending_gpu = false;
                i = try widgets.emitEachBlock(self, out, i, limit, depth, frame, compose_depth);
                continue;
            }
            if (self.tags[i] == .ident) {
                const elem_name = self.slice(i);
                const is_upper = elem_name.len > 0 and elem_name[0] >= 'A' and elem_name[0] <= 'Z';
                const next = u.skipComments(self.tags, i + 1, limit);

                if (std.mem.eql(u8, elem_name, "Slot")) {
                    pending_gpu = false;
                    var after = next;
                    if (next < limit and self.tags[next] == .l_paren) {
                        const rp = u.findMatchingParen(self.tags, next, limit) orelse next;
                        after = rp + 1;
                    }
                    if (frame) |fr| {
                        if (fr.slot_start != null and fr.slot_end != null and compose_depth < compose.MAX_COMPOSE_DEPTH) {
                            try self.emitViewBody(out, fr.slot_start.?, fr.slot_end.?, depth, fr.parent, compose_depth + 1);
                        }
                    }
                    i = after;
                    continue;
                }

                const is_bare_outlet = std.mem.eql(u8, elem_name, "Outlet") and
                    (next >= limit or (self.tags[next] != .l_paren and self.tags[next] != .l_brace and self.tags[next] != .dot and self.tags[next] != .colon));
                if (is_upper and (is_bare_outlet or (next < limit and (self.tags[next] == .l_paren or self.tags[next] == .l_brace)))) {
                    const is_gpu = pending_gpu;
                    pending_gpu = false;
                    var props_start: usize = next;
                    var props_end: usize = next;
                    var child_start: ?usize = null;
                    var child_end: ?usize = null;
                    var after: usize = next;

                    if (next < limit and self.tags[next] == .l_paren) {
                        const close_paren = u.findMatchingParen(self.tags, next, limit) orelse {
                            i += 1;
                            continue;
                        };
                        props_start = next + 1;
                        props_end = close_paren;
                        after = u.skipComments(self.tags, close_paren + 1, limit);
                        if (after < limit and self.tags[after] == .l_brace) {
                            const close_brace = u.findMatchingBrace(self.tags, after, limit) orelse {
                                i = close_paren + 1;
                                continue;
                            };
                            child_start = after + 1;
                            child_end = close_brace;
                            after = close_brace + 1;
                        }
                    } else if (next < limit and self.tags[next] == .l_brace) {
                        const close_brace = u.findMatchingBrace(self.tags, next, limit) orelse {
                            i += 1;
                            continue;
                        };
                        child_start = next + 1;
                        child_end = close_brace;
                        after = close_brace + 1;
                    }

                    if (!(is_gpu and ir_mod.view_tree.isGpuCanvasTag(elem_name))) {
                        if (compose.findViewSpec(self.ir, elem_name)) |vspec| {
                            if (compose_depth < compose.MAX_COMPOSE_DEPTH) {
                                var bindings: std.ArrayList(compose.ParamBinding) = .empty;
                                defer bindings.deinit(self.gpa);
                                try compose.collectCallBindings(self.gpa, self.source, self.tokens, vspec, props_start, props_end, &bindings);
                                const child_frame: ComposeFrame = .{
                                    .bindings = bindings.items,
                                    .slot_start = child_start,
                                    .slot_end = child_end,
                                    .parent = frame,
                                };
                                const v_limit = if (vspec.end_tok > 0) vspec.end_tok - 1 else 0;
                                try self.emitViewBody(out, vspec.body_start_tok + 1, v_limit, depth, &child_frame, compose_depth + 1);
                            }
                            i = after;
                            continue;
                        }
                    }

                    try self.emitElement(out, elem_name, is_gpu, props_start, props_end, child_start, child_end, depth, frame, compose_depth);
                    i = after;
                    continue;
                }
            }
            pending_gpu = false;
            i += 1;
        }
    }

    fn emitWhenBlock(
        self: *Renderer,
        out: *std.ArrayList(u8),
        start: usize,
        limit: usize,
        depth: usize,
        frame: ?*const ComposeFrame,
        compose_depth: usize,
    ) std.mem.Allocator.Error!usize {
        var i = start + 1;
        while (i < limit and self.tags[i] != .l_brace) : (i += 1) {}
        if (i >= limit) return i;
        const close = u.findMatchingBrace(self.tags, i, limit) orelse return limit;
        const rs = compose.resolveSpan(self.source, self.tokens, frame, start + 1, i);
        const expr = try self.formatBindingExpr(rs.start, rs.end);
        defer self.gpa.free(expr);
        try html_snap.writeIndent(self.gpa, out, depth);
        try out.appendSlice(self.gpa, "<div data-hull-when=\"");
        try u.appendHtmlEscaped(self.gpa, out, expr);
        try out.appendSlice(self.gpa, "\">\n");
        try self.emitViewBody(out, i + 1, close, depth + 1, frame, compose_depth);
        try html_snap.writeIndent(self.gpa, out, depth);
        try out.appendSlice(self.gpa, "</div>\n");
        return close + 1;
    }

    fn emitElement(
        self: *Renderer,
        out: *std.ArrayList(u8),
        elem_name: []const u8,
        is_gpu: bool,
        props_start: usize,
        props_end: usize,
        child_start: ?usize,
        child_end: ?usize,
        depth: usize,
        frame: ?*const ComposeFrame,
        compose_depth: usize,
    ) std.mem.Allocator.Error!void {
        var props: std.ArrayList(PropSpan) = .empty;
        defer props.deinit(self.gpa);
        if (props_start < props_end) try html_snap.parseProps(self.gpa, self.source, self.tokens, props_start, props_end, &props);

        var class_buf: std.ArrayList(u8) = .empty;
        defer class_buf.deinit(self.gpa);
        if (std.mem.eql(u8, elem_name, "Stack")) {
            if (self.css.lookupClass(.none, "display:flex")) |cid| try emit_css.CssOutput.appendClassId(self.gpa, &class_buf, cid);
        } else if (std.mem.eql(u8, elem_name, "Grid")) {
            if (self.css.lookupClass(.none, "display:grid")) |cid| try emit_css.CssOutput.appendClassId(self.gpa, &class_buf, cid);
        }

        var role_owned: ?[]u8 = null;
        defer if (role_owned) |ro| self.gpa.free(ro);
        var label_owned: ?[]u8 = null;
        defer if (label_owned) |lo| self.gpa.free(lo);
        var cp: widgets.CoreProps = .{};
        var has_group = false;

        // Apply `style:` recipe before inline layout props so inline overrides always win regardless of prop order
        for (props.items) |pr| {
            if (std.mem.eql(u8, pr.name, "style")) {
                try compose.resolveStylePropWithFrame(self.gpa, self.source, self.tokens, self.css, frame, pr.val_start, pr.val_end, &class_buf);
            }
        }

        for (props.items) |pr| {
            if (std.mem.eql(u8, pr.name, "role") and pr.val_start < pr.val_end) {
                if (role_owned) |old| { role_owned = null; self.gpa.free(old); }
                role_owned = try compose.resolveScalarText(self.gpa, self.source, self.tokens, frame, pr.val_start, pr.val_end);
            } else if (std.mem.eql(u8, pr.name, "label") and pr.val_start < pr.val_end) {
                if (label_owned) |old| { label_owned = null; self.gpa.free(old); }
                label_owned = try compose.resolveScalarText(self.gpa, self.source, self.tokens, frame, pr.val_start, pr.val_end);
            } else if (std.mem.eql(u8, pr.name, "value") or (std.mem.eql(u8, pr.name, "text") and cp.value == null)) {
                cp.value = pr;
            } else if (std.mem.eql(u8, pr.name, "action")) {
                cp.action = pr;
            } else if (std.mem.eql(u8, pr.name, "on_close")) {
                cp.on_close = pr;
            } else if (std.mem.eql(u8, pr.name, "open")) {
                cp.open = pr;
            } else if (std.mem.eql(u8, pr.name, "pressed")) {
                cp.pressed = pr;
            } else if (std.mem.eql(u8, pr.name, "selected")) {
                cp.selected = pr;
            } else if (std.mem.eql(u8, pr.name, "disabled")) {
                cp.disabled = pr;
            } else if (std.mem.eql(u8, pr.name, "style")) {
                continue;
            } else if (std.mem.eql(u8, pr.name, "group")) {
                const rs = compose.resolveSpan(self.source, self.tokens, frame, pr.val_start, pr.val_end);
                const t0 = u.skipComments(self.tags, rs.start, rs.end);
                if (t0 < rs.end and (self.tags[t0] == .kw_true or (self.tags[t0] == .string and std.mem.eql(u8, u.unquote(self.slice(t0)), "true")))) {
                    has_group = true;
                }
            } else {
                const rs = compose.resolveSpan(self.source, self.tokens, frame, pr.val_start, pr.val_end);
                if (try emit_css.formatViewPropDecl(self.gpa, self.source, self.tokens, pr.name, rs.start, rs.end)) |decl| {
                    defer self.gpa.free(decl);
                    if (self.css.lookupClass(.none, decl)) |cid| try emit_css.CssOutput.appendClassId(self.gpa, &class_buf, cid);
                }
            }
        }
        try self.css.dedupClassBuf(self.gpa, &class_buf);
        if (has_group) {
            if (class_buf.items.len > 0 and class_buf.items[class_buf.items.len - 1] != ' ') try class_buf.append(self.gpa, ' ');
            try class_buf.appendSlice(self.gpa, "b-grp");
        }

        const role_val: ?[]const u8 = if (role_owned) |ro| ro else null;
        const aria_role = html_snap.mapAriaRole(role_val, elem_name);
        const label_val: ?[]const u8 = if (label_owned) |lo| lo else null;
        try html_snap.writeIndent(self.gpa, out, depth);

        if (try primitives.tryEmitPrimitive(self, out, elem_name, is_gpu, props.items, class_buf.items, aria_role, label_val, child_start, child_end, depth, frame, compose_depth)) {
            return;
        }
        if (aria_role != null) self.landmark_count += 1;
        try widgets.emitCoreElement(self, out, elem_name, props.items, cp, class_buf.items, aria_role, label_val, child_start, child_end, depth, frame, compose_depth);
    }

    pub fn isStringField(self: *const Renderer, fname: []const u8) bool {
        for (self.ir.tables.items) |*t| if (t.findColumn(fname)) |c| {
            return std.mem.eql(u8, c.type_name, "Str") or std.mem.eql(u8, c.type_name, "String") or std.mem.eql(u8, c.type_name, "str");
        };
        return false;
    }

    pub fn emitEventAttr(self: *const Renderer, out: *std.ArrayList(u8), attr: []const u8, start: usize, end: usize, frame: ?*const ComposeFrame, with_payload: bool) !void {
        const rs = compose.resolveSpan(self.source, self.tokens, frame, start, end);
        const i = u.skipComments(self.tags, rs.start, rs.end);
        if (i >= rs.end) return;
        const aid = self.lookupActionId(self.slice(i)) orelse return;
        try u.appendFmt(self.gpa, out, " {s}=\"{d}\"", .{ attr, aid });
        if (!with_payload) return;
        const lp = u.skipComments(self.tags, i + 1, rs.end);
        if (lp < rs.end and self.tags[lp] == .l_paren) {
            const rp = u.findMatchingParen(self.tags, lp, rs.end) orelse rs.end;
            const ars = compose.resolveSpan(self.source, self.tokens, rs.frame, lp + 1, rp);
            const a = u.skipComments(self.tags, ars.start, ars.end);
            if (a + 2 < ars.end and self.tags[a] == .ident and self.tags[a + 1] == .dot and self.tags[a + 2] == .ident) {
                if (self.lookupEnumOrdinal(self.slice(a), self.slice(a + 2))) |ord| try u.appendFmt(self.gpa, out, " data-hull-payload=\"{d}\"", .{ord});
            } else if (a < ars.end and self.tags[a] == .number) {
                if (ast.parseUnsignedStripUnderscore(self.slice(a))) |n| try u.appendFmt(self.gpa, out, " data-hull-payload=\"{d}\"", .{n});
            } else if (a < ars.end and self.tags[a] == .string) {
                try out.appendSlice(self.gpa, " data-hull-payload=\"");
                try u.appendHtmlUnescapedStr(self.gpa, out, u.unquote(self.slice(a)));
                try out.append(self.gpa, '"');
            }
        }
    }

    pub fn extractFieldName(self: *const Renderer, start: usize, end: usize) ?[]const u8 {
        const i = u.skipComments(self.tags, start, end);
        return if (i + 2 < end and self.tags[i] == .ident and self.tags[i + 1] == .dot and ir_mod.tok_util.isWordTag(self.tags[i + 2])) self.slice(i + 2) else null;
    }

    pub fn formatBindingExpr(self: *const Renderer, start: usize, end: usize) ![]u8 {
        const i = u.skipComments(self.tags, start, end);
        if (i >= end) return self.gpa.dupe(u8, "");
        if (i + 2 < end and self.tags[i] == .ident and self.tags[i + 1] == .dot and ir_mod.tok_util.isWordTag(self.tags[i + 2])) {
            const fname = self.slice(i + 2);
            const after = u.skipComments(self.tags, i + 3, end);
            if (after < end and self.tags[after] == .eq_eq) {
                const rhs = u.skipComments(self.tags, after + 1, end);
                if (rhs + 2 < end and self.tags[rhs] == .ident and self.tags[rhs + 1] == .dot and self.tags[rhs + 2] == .ident) {
                    if (self.lookupEnumOrdinal(self.slice(rhs), self.slice(rhs + 2))) |ord| return std.fmt.allocPrint(self.gpa, "{s}=={d}", .{ fname, ord });
                }
                if (rhs < end and self.tags[rhs] == .number) return std.fmt.allocPrint(self.gpa, "{s}=={s}", .{ fname, self.slice(rhs) });
            }
            return self.gpa.dupe(u8, fname);
        }
        return self.gpa.dupe(u8, "");
    }
};

pub fn emitHtml(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir: *const ir_mod.IrModule,
    css_out: *const emit_css.CssOutput,
    preload_href: ?[]const u8,
    slab_sig_hex: []const u8,
) !HtmlOutput {
    var plan = try compose.planRootViews(gpa, source, &unit.tokens, ir);
    defer plan.deinit(gpa);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, 2048);

    const page_title = try html_snap.resolvePageTitle(gpa, source, unit, ir, plan.entries, plan.first_view_name);
    defer if (page_title) |pt| gpa.free(pt);
    try html_snap.emitShellHead(gpa, &out, plan.first_view_name, page_title, preload_href);

    var renderer: Renderer = .{
        .gpa = gpa, .source = source, .unit = unit, .tokens = &unit.tokens,
        .tags = unit.tokens.items(.tag), .ir = ir, .css = css_out,
        .first_view_name = plan.first_view_name, .first_layout_name = plan.first_layout_name,
    };

    for (plan.entries) |entry| {
        const vspec = &ir.views.views.items[entry.view_idx];
        const limit = if (vspec.end_tok > 0) vspec.end_tok - 1 else 0;
        switch (entry.kind) {
            .layout_shell => {
                renderer.outlet_views = entry.outlet_views;
                renderer.outlet_layout = vspec.name;
                renderer.in_outlet = false;
                if (plan.multi_shell) {
                    const is_init = std.mem.eql(u8, vspec.name, plan.first_layout_name);
                    try u.appendFmt(gpa, &out, "    <div data-hull-layout=\"{s}\"{s}>\n", .{ vspec.name, if (is_init) "" else " hidden" });
                    try renderer.emitViewBody(&out, vspec.body_start_tok + 1, limit, 3, null, 0);
                    try out.appendSlice(gpa, "    </div>\n");
                } else {
                    try renderer.emitViewBody(&out, vspec.body_start_tok + 1, limit, 2, null, 0);
                }
            },
            .bare_route => {
                renderer.outlet_views = &.{};
                renderer.outlet_layout = "";
                if (plan.multi_route_views or plan.multi_shell) {
                    const is_init = plan.first_layout_name.len == 0 and std.mem.eql(u8, vspec.name, plan.first_view_name);
                    try u.appendFmt(gpa, &out, "    <section data-hull-route-view=\"{s}\"{s}>\n", .{ vspec.name, if (is_init) "" else " hidden" });
                    try renderer.emitViewBody(&out, vspec.body_start_tok + 1, limit, 3, null, 0);
                    try out.appendSlice(gpa, "    </section>\n");
                } else {
                    try renderer.emitViewBody(&out, vspec.body_start_tok + 1, limit, 2, null, 0);
                }
            },
            .standalone => {
                renderer.outlet_views = &.{};
                renderer.outlet_layout = "";
                try renderer.emitViewBody(&out, vspec.body_start_tok + 1, limit, 2, null, 0);
            },
        }
    }

    try html_snap.emitShellFoot(gpa, &out, ir, slab_sig_hex);
    return .{
        .html = try out.toOwnedSlice(gpa), .landmark_count = renderer.landmark_count,
        .interactive_count = renderer.interactive_count, .hitch_count = renderer.hitch_count,
    };
}
