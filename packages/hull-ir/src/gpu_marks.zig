//! 6 composable GPU mark primitives & prop lowering helpers for `gpu_scene.zig`.
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, and sibling IR modules.

const std = @import("std");
const syntax = @import("hull_syntax");
const tu = @import("tok_util.zig");
const schema = @import("schema.zig");
const theme_ir = @import("theme_ir.zig");
const view_tree = @import("view_tree.zig");

const lexer = syntax.lexer;
const ast = syntax.ast;
const TokenList = lexer.TokenList;

pub const ReduceMode = enum(u8) { none, minmax, bin };

pub const GpuFeatures = packed struct(u16) {
    uses_path: bool = false,
    uses_rect: bool = false,
    uses_segment: bool = false,
    uses_circle: bool = false,
    uses_arc: bool = false,
    uses_media_quad: bool = false,
    uses_compute_minmax: bool = false,
    uses_compute_bin: bool = false,
    _pad: u8 = 0,

    pub fn merge(self: *GpuFeatures, other: GpuFeatures) void {
        self.* = @bitCast(@as(u16, @bitCast(self.*)) | @as(u16, @bitCast(other)));
    }
};

pub const PathMark = struct {
    data_table: []const u8 = "",
    data_col: []const u8 = "",
    x_col: []const u8 = "",
    y_col: []const u8 = "",
    reduce_mode: ReduceMode = .none,
    reduce_buckets: u32 = 0,
    stroke_expr: []const u8 = "",
    stroke_width_px: f32 = 0,
    fill_from_expr: []const u8 = "",
    fill_to_expr: []const u8 = "",
    min_y_expr: []const u8 = "",
    max_y_expr: []const u8 = "",
    hover_expr: []const u8 = "",
};

pub const RectMark = struct {
    table: []const u8 = "",
    x_expr: []const u8 = "",
    y_expr: []const u8 = "",
    w_expr: []const u8 = "",
    h_expr: []const u8 = "",
    fill_expr: []const u8 = "",
    hover_fill_expr: []const u8 = "",
    radius_expr: []const u8 = "",
    border_expr: []const u8 = "",
    border_width_px: f32 = 0,
    shadow_expr: []const u8 = "",
    cond_expr: []const u8 = "",
};

pub const SegmentMark = struct {
    table: []const u8 = "",
    x0_expr: []const u8 = "",
    y0_expr: []const u8 = "",
    x1_expr: []const u8 = "",
    y1_expr: []const u8 = "",
    stroke_expr: []const u8 = "",
    width_px: f32 = 0,
};

pub const CircleMark = struct {
    table: []const u8 = "",
    x_expr: []const u8 = "",
    y_expr: []const u8 = "",
    r_expr: []const u8 = "",
    fill_expr: []const u8 = "",
    stroke_expr: []const u8 = "",
    stroke_width_px: f32 = 0,
};

pub const ArcMark = struct {
    table: []const u8 = "",
    cx_expr: []const u8 = "",
    cy_expr: []const u8 = "",
    r_inner_expr: []const u8 = "",
    r_outer_expr: []const u8 = "",
    start_expr: []const u8 = "",
    end_expr: []const u8 = "",
    fill_expr: []const u8 = "",
};

pub const MediaQuadMark = struct {
    table: []const u8 = "",
    x_expr: []const u8 = "",
    y_expr: []const u8 = "",
    w_expr: []const u8 = "",
    h_expr: []const u8 = "",
    radius_expr: []const u8 = "",
    border_expr: []const u8 = "",
    border_width_px: f32 = 0,
    glow_expr: []const u8 = "",
    glow_color_expr: []const u8 = "",
    dim_expr: []const u8 = "",
    fit_mode: []const u8 = "",
};

pub const GpuMarkIr = union(enum) {
    path: PathMark,
    rect: RectMark,
    segment: SegmentMark,
    circle: CircleMark,
    arc: ArcMark,
    media_quad: MediaQuadMark,
};

pub const TableCol = struct { table: []const u8, col: []const u8 };

pub const ParamSub = struct {
    name: []const u8,
    value_raw: []const u8,
};

pub const ExpandFrame = struct {
    subs: []const ParamSub = &.{},
    slot_parent: ?u32 = null,
    caller_vspec: ?*const view_tree.ViewSpec = null,
    parent: ?*const ExpandFrame = null,
};

pub fn resolveFrameVal(frame_opt: ?*const ExpandFrame, raw: []const u8) []const u8 {
    var cur = std.mem.trim(u8, raw, " \t");
    var fr_opt = frame_opt;
    var hops: usize = 0;
    while (fr_opt) |fr| : (hops += 1) {
        if (hops >= 16) break;
        var matched: ?[]const u8 = null;
        for (fr.subs) |s| {
            if (eql(s.name, cur)) {
                matched = std.mem.trim(u8, s.value_raw, " \t");
                break;
            }
        }
        cur = matched orelse break;
        fr_opt = fr.parent;
    }
    return cur;
}

pub fn splitTableCol(raw: []const u8, params: []const tu.ParamSpec, tables: []const schema.SlabTable, frame: ?*const ExpandFrame) TableCol {
    const t = resolveFrameVal(frame, raw);
    const dot = std.mem.indexOfScalar(u8, t, '.');
    const base_raw = if (dot) |d| t[0..d] else t;
    const base = resolveFrameVal(frame, base_raw);
    const col = if (dot) |d| t[d + 1 ..] else "";
    for (tables) |tb| if (eql(tb.name, base)) return .{ .table = tb.name, .col = col };
    for (params) |p| if (eql(p.name, base_raw) or eql(p.name, base)) return .{ .table = p.type_name, .col = col };
    return .{ .table = base, .col = col };
}

pub fn parseReduce(raw: []const u8) struct { mode: ReduceMode, buckets: u32 } {
    const lp = std.mem.indexOfScalar(u8, raw, '(');
    const head = std.mem.trim(u8, if (lp) |idx| raw[0..idx] else raw, " \t");
    const mode: ReduceMode = if (std.ascii.eqlIgnoreCase(head, "minmax") or std.ascii.eqlIgnoreCase(head, "min_max")) .minmax else if (std.ascii.eqlIgnoreCase(head, "bin")) .bin else .none;
    var buckets: u32 = 0;
    if (lp) |idx| {
        const inner = std.mem.trim(u8, raw[idx + 1 ..], " \t)");
        buckets = ast.parseUnsignedStripUnderscore(inner) orelse 0;
    }
    return .{ .mode = mode, .buckets = buckets };
}

pub fn parseMark(
    source: []const u8,
    tokens: *const TokenList,
    name: []const u8,
    ps: usize,
    pe: usize,
    params: []const tu.ParamSpec,
    tables: []const schema.SlabTable,
    frame: ?*const ExpandFrame,
    each_table: []const u8,
    each_col: []const u8,
    cond_expr: []const u8,
) ?GpuMarkIr {
    const tags = tokens.items(.tag);
    var m: GpuMarkIr = if (eql(name, "Path")) .{ .path = .{ .data_table = each_table, .data_col = each_col } }
    else if (eql(name, "Rect")) .{ .rect = .{ .table = each_table, .cond_expr = cond_expr } }
    else if (eql(name, "Segment")) .{ .segment = .{ .table = each_table } }
    else if (eql(name, "Circle")) .{ .circle = .{ .table = each_table } }
    else if (eql(name, "Arc")) .{ .arc = .{ .table = each_table } }
    else if (eql(name, "MediaQuad")) .{ .media_quad = .{ .table = each_table } }
    else return null;

    var i = ps;
    while (i < pe) {
        if (tags[i] == .comment or tags[i] == .comma) { i += 1; continue; }
        if (tu.isWordTag(tags[i])) {
            const c = tu.skipComments(tags, i + 1, pe);
            if (c < pe and tags[c] == .colon) {
                const k = lexer.sliceOf(source, tokens, i);
                const vs = tu.skipComments(tags, c + 1, pe);
                const ve = tu.findPropValueEnd(tags, vs, pe);
                const v = resolveFrameVal(frame, std.mem.trim(u8, tu.sliceRange(source, tokens, vs, ve), " \t"));
                applyMarkProp(&m, k, v, params, tables, frame);
                i = if (ve < pe and tags[ve] == .comma) ve + 1 else ve;
                continue;
            }
        }
        i += 1;
    }
    return m;
}

fn applyMarkProp(m: *GpuMarkIr, k: []const u8, v: []const u8, params: []const tu.ParamSpec, tables: []const schema.SlabTable, frame: ?*const ExpandFrame) void {
    switch (m.*) {
        .path => |*p| {
            if (eql(k, "data") or eql(k, "table")) {
                const tc = splitTableCol(v, params, tables, frame);
                if (tc.table.len > 0) p.data_table = tc.table;
                if (tc.col.len > 0) p.data_col = tc.col;
            } else if (eql(k, "x") or eql(k, "x_col") or eql(k, "timestamps")) {
                const tc = splitTableCol(v, params, tables, frame);
                p.x_col = if (tc.col.len > 0) tc.col else v;
                if (p.data_table.len == 0 and tc.table.len > 0) p.data_table = tc.table;
            } else if (eql(k, "y") or eql(k, "y_col")) {
                const tc = splitTableCol(v, params, tables, frame);
                p.y_col = if (tc.col.len > 0) tc.col else v;
                if (p.data_table.len == 0 and tc.table.len > 0) p.data_table = tc.table;
            } else if (eql(k, "reduce")) {
                const red = parseReduce(v);
                p.reduce_mode = red.mode;
                if (red.buckets > 0) p.reduce_buckets = red.buckets;
            } else if (eql(k, "buckets") or eql(k, "reduce_buckets")) p.reduce_buckets = ast.parseUnsignedStripUnderscore(v) orelse p.reduce_buckets
            else if (eql(k, "stroke")) p.stroke_expr = v
            else if (eql(k, "stroke_width") or eql(k, "width")) p.stroke_width_px = theme_ir.parsePxFloat(v) orelse p.stroke_width_px
            else if (eql(k, "fill_from")) p.fill_from_expr = v else if (eql(k, "fill_to")) p.fill_to_expr = v
            else if (eql(k, "min_y")) p.min_y_expr = v else if (eql(k, "max_y")) p.max_y_expr = v
            else if (eql(k, "hover")) p.hover_expr = v;
        },
        .rect => |*r| {
            if (eql(k, "table") or eql(k, "data")) r.table = splitTableCol(v, params, tables, frame).table
            else if (eql(k, "x")) r.x_expr = v else if (eql(k, "y")) r.y_expr = v
            else if (eql(k, "w") or eql(k, "width")) r.w_expr = v else if (eql(k, "h") or eql(k, "height")) r.h_expr = v
            else if (eql(k, "fill")) r.fill_expr = v else if (eql(k, "hover_fill")) r.hover_fill_expr = v
            else if (eql(k, "radius") or eql(k, "r")) r.radius_expr = v else if (eql(k, "border")) r.border_expr = v
            else if (eql(k, "border_width")) r.border_width_px = theme_ir.parsePxFloat(v) orelse r.border_width_px
            else if (eql(k, "shadow")) r.shadow_expr = v else if (eql(k, "cond") or eql(k, "when")) r.cond_expr = v;
        },
        .segment => |*s| {
            if (eql(k, "table") or eql(k, "data")) s.table = splitTableCol(v, params, tables, frame).table
            else if (eql(k, "x0")) s.x0_expr = v else if (eql(k, "y0")) s.y0_expr = v
            else if (eql(k, "x1")) s.x1_expr = v else if (eql(k, "y1")) s.y1_expr = v
            else if (eql(k, "stroke")) s.stroke_expr = v
            else if (eql(k, "width") or eql(k, "stroke_width")) s.width_px = theme_ir.parsePxFloat(v) orelse s.width_px;
        },
        .circle => |*c| {
            if (eql(k, "table") or eql(k, "data")) c.table = splitTableCol(v, params, tables, frame).table
            else if (eql(k, "x") or eql(k, "cx")) c.x_expr = v else if (eql(k, "y") or eql(k, "cy")) c.y_expr = v
            else if (eql(k, "r") or eql(k, "radius")) c.r_expr = v else if (eql(k, "fill")) c.fill_expr = v
            else if (eql(k, "stroke")) c.stroke_expr = v
            else if (eql(k, "stroke_width")) c.stroke_width_px = theme_ir.parsePxFloat(v) orelse c.stroke_width_px;
        },
        .arc => |*a| {
            if (eql(k, "table") or eql(k, "data")) a.table = splitTableCol(v, params, tables, frame).table
            else if (eql(k, "cx")) a.cx_expr = v else if (eql(k, "cy")) a.cy_expr = v
            else if (eql(k, "r_inner") or eql(k, "inner_r")) a.r_inner_expr = v
            else if (eql(k, "r_outer") or eql(k, "outer_r")) a.r_outer_expr = v
            else if (eql(k, "start") or eql(k, "start_angle")) a.start_expr = v
            else if (eql(k, "end") or eql(k, "end_angle")) a.end_expr = v
            else if (eql(k, "fill")) a.fill_expr = v;
        },
        .media_quad => |*q| {
            if (eql(k, "table") or eql(k, "data")) q.table = splitTableCol(v, params, tables, frame).table
            else if (eql(k, "x")) q.x_expr = v else if (eql(k, "y")) q.y_expr = v
            else if (eql(k, "w") or eql(k, "width")) q.w_expr = v else if (eql(k, "h") or eql(k, "height")) q.h_expr = v
            else if (eql(k, "radius") or eql(k, "r")) q.radius_expr = v else if (eql(k, "border")) q.border_expr = v
            else if (eql(k, "border_width")) q.border_width_px = theme_ir.parsePxFloat(v) orelse q.border_width_px
            else if (eql(k, "glow")) q.glow_expr = v else if (eql(k, "glow_color")) q.glow_color_expr = v
            else if (eql(k, "dim")) q.dim_expr = v else if (eql(k, "fit") or eql(k, "fit_mode")) q.fit_mode = v;
        },
    }
}

fn eql(a: []const u8, b: []const u8) bool { return std.mem.eql(u8, a, b); }
