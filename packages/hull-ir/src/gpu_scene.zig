//! Composable `@canvas Canvas` & 6-mark GPU scene IR lowering with WGSL feature flags.
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, and sibling IR modules.

const std = @import("std");
const syntax = @import("hull_syntax");
const tu = @import("tok_util.zig");
const schema = @import("schema.zig");
const view_tree = @import("view_tree.zig");
const theme_ir = @import("theme_ir.zig");
const route_graph = @import("route_graph.zig");
const view_plan = @import("view_plan.zig");
const gm = @import("gpu_marks.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;

pub const ReduceMode = gm.ReduceMode;
pub const GpuFeatures = gm.GpuFeatures;
pub const PathMark = gm.PathMark;
pub const RectMark = gm.RectMark;
pub const SegmentMark = gm.SegmentMark;
pub const CircleMark = gm.CircleMark;
pub const ArcMark = gm.ArcMark;
pub const MediaQuadMark = gm.MediaQuadMark;
pub const GpuMarkIr = gm.GpuMarkIr;

pub const ResolvedThemeProp = struct {
    token_ref: []const u8 = "",
    light: ?theme_ir.ThemeToken = null,
    dark: ?theme_ir.ThemeToken = null,
};

pub const GpuCanvasIr = struct {
    id: u32 = 0,
    node_idx: u32 = 0,
    view_name: []const u8 = "",
    uses_theme: []const u8 = "",
    aria_label: []const u8 = "",
    aria_role: []const u8 = "",
    table_name: []const u8 = "",
    style_ref: []const u8 = "",
    width_px: f32 = 0,
    height_px: f32 = 0,
    padding_px: [4]f32 = .{ 0, 0, 0, 0 },
    interactive: bool = false,
    bg_token: ResolvedThemeProp = .{},
    border_token: ResolvedThemeProp = .{},
    radius_token: ResolvedThemeProp = .{},
    shadow_token: ResolvedThemeProp = .{},
    primary_token: ResolvedThemeProp = .{},
    accent_token: ResolvedThemeProp = .{},
    marks: std.ArrayList(GpuMarkIr) = .empty,
    features: GpuFeatures = .{},

    pub fn deinit(self: *GpuCanvasIr, gpa: std.mem.Allocator) void {
        self.marks.deinit(gpa);
    }
};

const MarkCtx = struct {
    vspec: *const view_tree.ViewSpec,
    tables: []const schema.SlabTable,
    frame: ?*const gm.ExpandFrame = null,
    each_table: []const u8 = "",
    each_col: []const u8 = "",
    cond_expr: []const u8 = "",
    explicit_interactive: ?bool = null,
};

const LowerState = struct {
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    tables: []const schema.SlabTable,
    themes: *const theme_ir.ThemeTable,
    views: *view_tree.ViewTree,
    out_canvases: *std.ArrayList(GpuCanvasIr),
    out_features: *GpuFeatures,
    outlet_views: []const usize = &.{},
    in_outlet: bool = false,

    fn expandView(self: *LowerState, vspec: *const view_tree.ViewSpec, frame: ?*const gm.ExpandFrame, depth: usize) std.mem.Allocator.Error!void {
        if (depth >= 16) return;
        for (vspec.node_start .. vspec.node_start + vspec.node_count) |ni| {
            if (self.views.nodes.items[ni].parent == null) try self.walkNode(vspec, @intCast(ni), frame, depth);
        }
    }

    fn walkChildren(self: *LowerState, vspec: *const view_tree.ViewSpec, parent_idx: u32, frame: ?*const gm.ExpandFrame, depth: usize) std.mem.Allocator.Error!void {
        var child = self.views.nodes.items[parent_idx].first_child;
        while (child) |ci| {
            try self.walkNode(vspec, ci, frame, depth);
            child = self.views.nodes.items[ci].next_sibling;
        }
    }

    fn walkNode(self: *LowerState, vspec: *const view_tree.ViewSpec, ni: u32, frame: ?*const gm.ExpandFrame, depth: usize) std.mem.Allocator.Error!void {
        const node = &self.views.nodes.items[ni];
        if (node.is_gpu_canvas) {
            const cid: u32 = @intCast(self.out_canvases.items.len);
            if (node.gpu_canvas_id == null) node.gpu_canvas_id = cid;
            var canvas: GpuCanvasIr = .{ .id = cid, .node_idx = ni, .view_name = vspec.name, .uses_theme = vspec.uses_theme, .style_ref = node.style_ref };
            errdefer canvas.deinit(self.gpa);
            var ctx: MarkCtx = .{ .vspec = vspec, .tables = self.tables, .frame = frame };
            applyCanvasProps(self.views.nodeProps(node), self.themes, &ctx, &canvas);
            if (node.body_start_tok < node.body_end_tok) {
                try lowerMarkBlock(self.gpa, self.source, &self.unit.tokens, node.body_start_tok, node.body_end_tok, &ctx, &canvas);
            } else if (eql(node.tag_name, "Chart")) {
                try lowerLegacyChart(self.gpa, self.views.nodeProps(node), &ctx, &canvas);
            }
            self.out_features.merge(canvas.features);
            try self.out_canvases.append(self.gpa, canvas);
            return;
        }
        if (eql(node.tag_name, "Outlet") and self.outlet_views.len > 0 and !self.in_outlet) {
            self.in_outlet = true;
            defer self.in_outlet = false;
            for (self.outlet_views) |ovi| {
                try self.expandView(&self.views.views.items[ovi], null, 0);
            }
            return;
        }
        if (node.kind == .slot) {
            if (frame) |fr| if (fr.slot_parent) |sp| try self.walkChildren(fr.caller_vspec orelse vspec, sp, fr.parent, depth + 1);
            return;
        }
        if (node.kind == .custom_view and depth < 16) {
            for (self.views.views.items) |*target| {
                if (!eql(target.name, node.tag_name)) continue;
                var subs: std.ArrayList(gm.ParamSub) = .empty;
                defer subs.deinit(self.gpa);
                for (self.views.nodeProps(node)) |p| try subs.append(self.gpa, .{ .name = p.name, .value_raw = gm.resolveFrameVal(frame, p.value_raw) });
                const cf: gm.ExpandFrame = .{ .subs = subs.items, .slot_parent = if (node.first_child != null) ni else null, .caller_vspec = vspec, .parent = frame };
                try self.expandView(target, &cf, depth + 1);
                return;
            }
        }
        try self.walkChildren(vspec, ni, frame, depth);
    }
};

pub fn lower(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    tables: []const schema.SlabTable,
    themes: *const theme_ir.ThemeTable,
    views: *view_tree.ViewTree,
    routes: []const route_graph.RouteSpec,
    out_canvases: *std.ArrayList(GpuCanvasIr),
    out_features: *GpuFeatures,
) !void {
    const vlist = views.views.items;
    if (vlist.len == 0) return;
    var plan = try view_plan.plan(gpa, views, routes);
    defer plan.deinit(gpa);
    var state: LowerState = .{
        .gpa = gpa,
        .source = source,
        .unit = unit,
        .tables = tables,
        .themes = themes,
        .views = views,
        .out_canvases = out_canvases,
        .out_features = out_features,
    };
    for (plan.entries) |entry| {
        state.outlet_views = entry.outlet_views;
        state.in_outlet = false;
        try state.expandView(&vlist[entry.view_idx], null, 0);
    }
}

fn applyCanvasProps(props: []const view_tree.PropBinding, themes: *const theme_ir.ThemeTable, ctx: *MarkCtx, canvas: *GpuCanvasIr) void {
    const dt = canvas.uses_theme;
    for (props) |p| {
        const raw = gm.resolveFrameVal(ctx.frame, p.value_raw);
        if (eql(p.name, "label") or eql(p.name, "aria_label")) canvas.aria_label = tu.unquote(raw)
        else if (eql(p.name, "role") or eql(p.name, "aria_role")) canvas.aria_role = tu.unquote(raw)
        else if (eql(p.name, "style")) canvas.style_ref = raw
        else if (eql(p.name, "width") or eql(p.name, "w")) canvas.width_px = resolvePx(themes, dt, raw) orelse canvas.width_px
        else if (eql(p.name, "height") or eql(p.name, "h")) canvas.height_px = resolvePx(themes, dt, raw) orelse canvas.height_px
        else if (eql(p.name, "pad") or eql(p.name, "padding")) parsePadding(raw, themes, dt, &canvas.padding_px)
        else if (eql(p.name, "pad_x") or eql(p.name, "padding_x")) { if (resolvePx(themes, dt, raw)) |v| { canvas.padding_px[1] = v; canvas.padding_px[3] = v; } }
        else if (eql(p.name, "pad_y") or eql(p.name, "padding_y")) { if (resolvePx(themes, dt, raw)) |v| { canvas.padding_px[0] = v; canvas.padding_px[2] = v; } }
        else if (eql(p.name, "pad_top") or eql(p.name, "padding_top")) { if (resolvePx(themes, dt, raw)) |v| canvas.padding_px[0] = v; }
        else if (eql(p.name, "pad_right") or eql(p.name, "padding_right")) { if (resolvePx(themes, dt, raw)) |v| canvas.padding_px[1] = v; }
        else if (eql(p.name, "pad_bottom") or eql(p.name, "padding_bottom")) { if (resolvePx(themes, dt, raw)) |v| canvas.padding_px[2] = v; }
        else if (eql(p.name, "pad_left") or eql(p.name, "padding_left")) { if (resolvePx(themes, dt, raw)) |v| canvas.padding_px[3] = v; }
        else if (eql(p.name, "interactive")) { const b = eql(raw, "true"); ctx.explicit_interactive = b; canvas.interactive = b; }
        else if (eql(p.name, "bg")) canvas.bg_token = resolveThemeProp(themes, dt, raw)
        else if (eql(p.name, "border")) canvas.border_token = resolveThemeProp(themes, dt, raw)
        else if (eql(p.name, "radius")) canvas.radius_token = resolveThemeProp(themes, dt, raw)
        else if (eql(p.name, "shadow")) canvas.shadow_token = resolveThemeProp(themes, dt, raw)
        else if (eql(p.name, "primary")) canvas.primary_token = resolveThemeProp(themes, dt, raw)
        else if (eql(p.name, "accent")) canvas.accent_token = resolveThemeProp(themes, dt, raw)
        else if (eql(p.name, "data") or eql(p.name, "table")) {
            const tc = gm.splitTableCol(raw, ctx.vspec.params.items, ctx.tables, ctx.frame);
            if (tc.table.len > 0) canvas.table_name = tc.table;
        }
    }
}

fn lowerMarkBlock(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, ctx: *const MarkCtx, canvas: *GpuCanvasIr) std.mem.Allocator.Error!void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) {
        const tag = tags[i];
        if (tag == .comment or tag == .annotation) { i += 1; continue; }
        if (tag == .kw_each) {
            var cur = tu.skipComments(tags, i + 1, end);
            if (cur < end and tu.isWordTag(tags[cur])) cur = tu.skipComments(tags, cur + 1, end);
            if (cur < end and tags[cur] == .kw_in) cur = tu.skipComments(tags, cur + 1, end);
            const src_s = cur;
            while (cur < end and tags[cur] != .l_brace) : (cur += 1) {}
            const src_raw = std.mem.trim(u8, tu.sliceRange(source, tokens, src_s, cur), " \t");
            var child_ctx = ctx.*;
            const tc = gm.splitTableCol(src_raw, ctx.vspec.params.items, ctx.tables, ctx.frame);
            if (tc.table.len > 0) {
                child_ctx.each_table = tc.table;
                child_ctx.each_col = tc.col;
                if (canvas.table_name.len == 0) canvas.table_name = tc.table;
            }
            if (cur < end and tags[cur] == .l_brace) {
                const rb = tu.findMatchingBrace(tags, cur, end) orelse end;
                try lowerMarkBlock(gpa, source, tokens, cur + 1, rb, &child_ctx, canvas);
                i = rb + 1;
                continue;
            }
            i = cur + 1;
            continue;
        }
        if (tag == .kw_when or tag == .kw_if) {
            const cs = tu.skipComments(tags, i + 1, end);
            var bi = cs;
            while (bi < end and tags[bi] != .l_brace) : (bi += 1) {}
            var child_ctx = ctx.*;
            child_ctx.cond_expr = std.mem.trim(u8, tu.sliceRange(source, tokens, cs, bi), " \t");
            if (bi < end and tags[bi] == .l_brace) {
                const rb = tu.findMatchingBrace(tags, bi, end) orelse end;
                try lowerMarkBlock(gpa, source, tokens, bi + 1, rb, &child_ctx, canvas);
                i = rb + 1;
                continue;
            }
            i = bi + 1;
            continue;
        }
        if (tag == .ident) {
            const name = lexer.sliceOf(source, tokens, i);
            var cur = tu.skipComments(tags, i + 1, end);
            var ps: usize = cur;
            var pe: usize = cur;
            if (cur < end and tags[cur] == .l_paren) {
                const rp = tu.findMatchingParen(tags, cur, end) orelse end;
                ps = cur + 1;
                pe = rp;
                cur = tu.skipComments(tags, rp + 1, end);
            }
            if (gm.parseMark(source, tokens, name, ps, pe, ctx.vspec.params.items, ctx.tables, ctx.frame, ctx.each_table, ctx.each_col, ctx.cond_expr)) |mark| {
                recordMarkFeatures(&mark, ctx, canvas);
                try canvas.marks.append(gpa, mark);
            }
            if (cur < end and tags[cur] == .l_brace) {
                const rb = tu.findMatchingBrace(tags, cur, end) orelse end;
                try lowerMarkBlock(gpa, source, tokens, cur + 1, rb, ctx, canvas);
                i = rb + 1;
                continue;
            }
            i = if (cur > i) cur else i + 1;
            continue;
        }
        i += 1;
    }
}

fn recordMarkFeatures(m: *const GpuMarkIr, ctx: *const MarkCtx, canvas: *GpuCanvasIr) void {
    switch (m.*) {
        .path => |p| {
            canvas.features.uses_path = true;
            if (p.reduce_mode == .minmax) canvas.features.uses_compute_minmax = true;
            if (p.reduce_mode == .bin) canvas.features.uses_compute_bin = true;
            if (p.hover_expr.len > 0 and ctx.explicit_interactive == null) canvas.interactive = true;
            if (canvas.table_name.len == 0 and p.data_table.len > 0) canvas.table_name = p.data_table;
        },
        .rect => |r| {
            canvas.features.uses_rect = true;
            if (r.hover_fill_expr.len > 0 and ctx.explicit_interactive == null) canvas.interactive = true;
            if (canvas.table_name.len == 0 and r.table.len > 0) canvas.table_name = r.table;
        },
        .segment => |s| { canvas.features.uses_segment = true; if (canvas.table_name.len == 0 and s.table.len > 0) canvas.table_name = s.table; },
        .circle => |c| { canvas.features.uses_circle = true; if (canvas.table_name.len == 0 and c.table.len > 0) canvas.table_name = c.table; },
        .arc => |a| { canvas.features.uses_arc = true; if (canvas.table_name.len == 0 and a.table.len > 0) canvas.table_name = a.table; },
        .media_quad => |q| { canvas.features.uses_media_quad = true; if (canvas.table_name.len == 0 and q.table.len > 0) canvas.table_name = q.table; },
    }
}

fn lowerLegacyChart(gpa: std.mem.Allocator, props: []const view_tree.PropBinding, ctx: *const MarkCtx, canvas: *GpuCanvasIr) !void {
    var pm: PathMark = .{ .reduce_mode = .minmax };
    for (props) |p| {
        if (eql(p.name, "data")) {
            const tc = gm.splitTableCol(p.value_raw, ctx.vspec.params.items, ctx.tables, ctx.frame);
            pm.data_table = tc.table; pm.data_col = tc.col; pm.y_col = tc.col;
        } else if (eql(p.name, "timestamps")) {
            const tc = gm.splitTableCol(p.value_raw, ctx.vspec.params.items, ctx.tables, ctx.frame);
            pm.x_col = tc.col;
            if (pm.data_table.len == 0) pm.data_table = tc.table;
        } else if (eql(p.name, "primary")) { pm.stroke_expr = p.value_raw; pm.fill_from_expr = p.value_raw; }
    }
    const mark: GpuMarkIr = .{ .path = pm };
    recordMarkFeatures(&mark, ctx, canvas);
    try canvas.marks.append(gpa, mark);
}

fn resolveThemeProp(themes: *const theme_ir.ThemeTable, default_theme: []const u8, raw: []const u8) ResolvedThemeProp {
    var out: ResolvedThemeProp = .{ .token_ref = raw };
    if (raw.len == 0) return out;
    if (themes.resolveRef(raw, default_theme, false)) |lt| out.light = lt.*;
    if (themes.resolveRef(raw, default_theme, true)) |dt| out.dark = dt.*;
    if (out.light == null and out.dark == null) {
        if (theme_ir.hexToLinearRgba(raw)) |rgba| {
            const tok: theme_ir.ThemeToken = .{ .name = "", .kind = .color, .raw = raw, .rgba = rgba };
            out.light = tok; out.dark = tok;
        } else if (std.mem.endsWith(u8, raw, "px")) {
            if (theme_ir.parsePxFloat(raw)) |px| {
                const tok: theme_ir.ThemeToken = .{ .name = "", .kind = .px, .raw = raw, .px_val = px };
                out.light = tok; out.dark = tok;
            }
        }
    }
    return out;
}

fn resolvePx(themes: *const theme_ir.ThemeTable, default_theme: []const u8, raw: []const u8) ?f32 {
    if (themes.resolveRef(raw, default_theme, false)) |tok| if (tok.kind == .px) return tok.px_val;
    return theme_ir.parsePxFloat(raw);
}

fn parsePadding(raw: []const u8, themes: *const theme_ir.ThemeTable, dt: []const u8, dst: *[4]f32) void {
    const trimmed = std.mem.trim(u8, raw, " \t()[]");
    var vals: [4]f32 = .{ 0, 0, 0, 0 };
    var n: usize = 0;
    var it = std.mem.splitScalar(u8, trimmed, ',');
    while (it.next()) |part| {
        if (n >= 4) break;
        if (resolvePx(themes, dt, part)) |v| { vals[n] = v; n += 1; }
    }
    if (n == 1) dst.* = .{ vals[0], vals[0], vals[0], vals[0] }
    else if (n == 2) dst.* = .{ vals[0], vals[1], vals[0], vals[1] }
    else if (n == 4) dst.* = vals;
}

fn eql(a: []const u8, b: []const u8) bool { return std.mem.eql(u8, a, b); }

test "gpu_scene lowers multi-canvas dashboard with exact WGSL feature flags" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  bull: #16a34a
        \\  surface: #f4f4f5
        \\  border: #e4e4e7
        \\  primary: #2563eb
        \\  accent: #10b981
        \\  radius_md: 8px
        \\  dark { surface: #141821 }
        \\}
        \\hull Candles[128] { close: [128]f32 }
        \\hull Points[64] { x: [64]f32 }
        \\hull Streams[16] { fps: [16]u16 }
        \\view Dashboard(candles: Candles, points: Points, streams: Streams) uses Ui {
        \\  @dom Stack(dir: Col) {
        \\    @canvas Canvas(label: "Candles", role: Img, bg: Ui.surface, pad: (8px, 12px), width: 640px, height: 320px) {
        \\      each c in candles.close {
        \\        Segment(x0: c.x, y0: c.low, x1: c.x, y1: c.high, stroke: Ui.border, width: 1px)
        \\        Rect(x: c.x, y: c.open, w: 6px, h: c.body, fill: Ui.bull, hover_fill: Ui.accent)
        \\      }
        \\    }
        \\    @canvas Canvas(label: "Scatter", role: Img, height: 240px) {
        \\      each p in points.x { Circle(x: p.x, y: p.y, r: 4px, fill: Ui.primary) }
        \\    }
        \\    @canvas Canvas(label: "Wall", role: Region) {
        \\      each s in streams.fps { MediaQuad(x: s.x, y: s.y, w: s.w, h: s.h, radius: Ui.radius_md, glow: s.active, fit: Cover) }
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var enums: std.ArrayList(schema.EnumSpec) = .empty; defer { for (enums.items) |*e| e.deinit(gpa); enums.deinit(gpa); }
    var tables: std.ArrayList(schema.SlabTable) = .empty; defer { for (tables.items) |*t| t.deinit(gpa); tables.deinit(gpa); }
    var wires: std.ArrayList(schema.WireSpec) = .empty; defer { for (wires.items) |*w| w.deinit(gpa); wires.deinit(gpa); }
    var queries: std.ArrayList(schema.QuerySpec) = .empty; defer { for (queries.items) |*q| q.deinit(gpa); queries.deinit(gpa); }
    var streams: std.ArrayList(schema.StreamSpec) = .empty; defer streams.deinit(gpa);
    try schema.extract(gpa, src, &unit, &enums, &tables, &wires, &queries, &streams);
    var themes: theme_ir.ThemeTable = .{}; defer themes.deinit(gpa);
    try theme_ir.extract(gpa, src, &unit, &themes);
    var views: view_tree.ViewTree = .{}; defer views.deinit(gpa);
    try view_tree.lowerViews(gpa, src, &unit, &views);
    var canvases: std.ArrayList(GpuCanvasIr) = .empty; defer { for (canvases.items) |*c| c.deinit(gpa); canvases.deinit(gpa); }
    var mod_feat: GpuFeatures = .{};
    try lower(gpa, src, &unit, tables.items, &themes, &views, &.{}, &canvases, &mod_feat);

    try std.testing.expectEqual(@as(usize, 3), canvases.items.len);
    const c0 = &canvases.items[0];
    try std.testing.expectEqual(@as(u32, 0), c0.id);
    try std.testing.expectEqualStrings("Candles", c0.table_name);
    try std.testing.expectEqual([4]f32{ 8, 12, 8, 12 }, c0.padding_px);
    try std.testing.expect(c0.interactive and c0.features.uses_segment and c0.features.uses_rect);
    try std.testing.expect(!c0.features.uses_circle and !c0.features.uses_path and !c0.features.uses_arc);
    try std.testing.expectEqualStrings("#f4f4f5", c0.bg_token.light.?.raw);
    try std.testing.expectEqualStrings("#141821", c0.bg_token.dark.?.raw);
    try std.testing.expectEqualStrings("Points", canvases.items[1].table_name);
    try std.testing.expect(canvases.items[1].features.uses_circle and canvases.items[1].bg_token.light == null);
    try std.testing.expectEqualStrings("Streams", canvases.items[2].table_name);
    try std.testing.expect(canvases.items[2].features.uses_media_quad);
    try std.testing.expect(mod_feat.uses_segment and mod_feat.uses_rect and mod_feat.uses_circle and mod_feat.uses_media_quad);
    try std.testing.expect(!mod_feat.uses_path and !mod_feat.uses_arc and !mod_feat.uses_compute_minmax and !mod_feat.uses_compute_bin);
}
