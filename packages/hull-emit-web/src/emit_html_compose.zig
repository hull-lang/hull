//! Zero-Overhead Inline `view` Composition, Scoped Param Substitution, `Slot()` Frames,
//! and Root-View Discovery (`emit_html_compose.zig`).
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, `slab_ir`, and local emitters.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const emit_css = @import("emit_css.zig");
const html_snap = @import("emit_html_snap.zig");
const u = @import("emit_util.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

pub const MAX_COMPOSE_DEPTH: usize = 16;

pub const ParamBinding = struct {
    name: []const u8,
    val_start: usize,
    val_end: usize,
};

pub const ComposeFrame = struct {
    bindings: []const ParamBinding,
    slot_start: ?usize,
    slot_end: ?usize,
    parent: ?*const ComposeFrame,
};

pub const ResolvedSpan = struct {
    start: usize,
    end: usize,
    frame: ?*const ComposeFrame,
};

pub const RootViewPlan = ir_mod.view_plan.ViewPlan;

pub fn findViewSpec(ir: *const ir_mod.IrModule, name: []const u8) ?*const ir_mod.view_tree.ViewSpec {
    for (ir.views.views.items) |*v| {
        if (std.mem.eql(u8, v.name, name)) return v;
    }
    return null;
}

pub fn lookupBinding(frame: *const ComposeFrame, name: []const u8) ?ParamBinding {
    for (frame.bindings) |b| {
        if (std.mem.eql(u8, b.name, name)) return b;
    }
    return null;
}

/// Resolves a token span through lexical `ComposeFrame` parameter bindings (up to MAX_COMPOSE_DEPTH).
/// If `start..end` is a single identifier bound in the active frame, substitutes the caller's span
/// and continues resolving in `frame.parent`.
pub fn resolveSpan(
    source: []const u8,
    tokens: *const TokenList,
    frame_opt: ?*const ComposeFrame,
    start: usize,
    end: usize,
) ResolvedSpan {
    const tags = tokens.items(.tag);
    var s = start;
    var e = end;
    var cur_frame = frame_opt;
    var hops: usize = 0;

    while (cur_frame) |fr| : (hops += 1) {
        if (hops >= MAX_COMPOSE_DEPTH) break;
        const t0 = u.skipComments(tags, s, e);
        if (t0 >= e or !html_snap.isPropNameToken(tags[t0])) break;
        const t1 = u.skipComments(tags, t0 + 1, e);
        if (t1 < e) break;
        const name = lexer.sliceOf(source, tokens, t0);
        const bound = lookupBinding(fr, name) orelse break;
        s = bound.val_start;
        e = bound.val_end;
        cur_frame = fr.parent;
    }
    return .{ .start = s, .end = e, .frame = cur_frame };
}

/// Resolves a prop span into an owned scalar text value (unquoting string literals and expanding
/// `{param}` references against active `ComposeFrame` bindings).
pub fn resolveScalarText(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    frame_opt: ?*const ComposeFrame,
    start: usize,
    end: usize,
) std.mem.Allocator.Error!?[]u8 {
    const tags = tokens.items(.tag);
    const rs = resolveSpan(source, tokens, frame_opt, start, end);
    const t0 = u.skipComments(tags, rs.start, rs.end);
    if (t0 >= rs.end) return null;

    if (tags[t0] == .string) {
        const unesc = try u.unescapeSlabStr(gpa, u.unquote(lexer.sliceOf(source, tokens, t0)));
        if (rs.frame == null or std.mem.indexOfScalar(u8, unesc, '{') == null) return unesc;
        defer gpa.free(unesc);
        return try expandTemplateParams(gpa, source, tokens, rs.frame, unesc);
    }

    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    var i = t0;
    while (i < rs.end) : (i += 1) {
        if (tags[i] == .comment) continue;
        const sl = lexer.sliceOf(source, tokens, i);
        if (tags[i] == .string) {
            try u.appendUnescapedSlabStr(gpa, &buf, u.unquote(sl));
        } else {
            try buf.appendSlice(gpa, sl);
        }
    }
    if (buf.items.len == 0) {
        buf.deinit(gpa);
        return null;
    }
    return try buf.toOwnedSlice(gpa);
}

fn expandTemplateParams(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    frame_opt: ?*const ComposeFrame,
    raw: []const u8,
) std.mem.Allocator.Error![]u8 {
    if (frame_opt == null or std.mem.indexOfScalar(u8, raw, '{') == null) {
        return gpa.dupe(u8, raw);
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var i: usize = 0;
    while (i < raw.len) {
        if (raw[i] == '{') {
            if (std.mem.indexOfScalarPos(u8, raw, i + 1, '}')) |close| {
                const key = std.mem.trim(u8, raw[i + 1 .. close], " \t");
                if (lookupBinding(frame_opt.?, key)) |b| {
                    if (try resolveScalarText(gpa, source, tokens, frame_opt.?.parent, b.val_start, b.val_end)) |val| {
                        defer gpa.free(val);
                        try out.appendSlice(gpa, val);
                        i = close + 1;
                        continue;
                    }
                }
            }
        }
        try out.append(gpa, raw[i]);
        i += 1;
    }
    return out.toOwnedSlice(gpa);
}

/// Collects named (`prop: val`) and positional (`val`) arguments passed to a component `view`.
pub fn collectCallBindings(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    vspec: *const ir_mod.view_tree.ViewSpec,
    props_start: usize,
    props_end: usize,
    out: *std.ArrayList(ParamBinding),
) !void {
    const tags = tokens.items(.tag);
    var i = props_start;
    var pos_idx: usize = 0;

    while (i < props_end) {
        i = u.skipComments(tags, i, props_end);
        if (i >= props_end) break;
        if (tags[i] == .comma) {
            i += 1;
            continue;
        }
        if (html_snap.isPropNameToken(tags[i])) {
            const c = u.skipComments(tags, i + 1, props_end);
            if (c < props_end and tags[c] == .colon) {
                const name = lexer.sliceOf(source, tokens, i);
                const vs = u.skipComments(tags, c + 1, props_end);
                const ve = u.scanPropEnd(tags, vs, props_end);
                try out.append(gpa, .{ .name = name, .val_start = vs, .val_end = ve });
                i = if (ve < props_end and tags[ve] == .comma) ve + 1 else ve;
                continue;
            }
        }
        const ve = u.scanPropEnd(tags, i, props_end);
        if (pos_idx < vspec.params.items.len and i < ve) {
            try out.append(gpa, .{
                .name = vspec.params.items[pos_idx].name,
                .val_start = i,
                .val_end = ve,
            });
        }
        pos_idx += 1;
        i = if (ve < props_end and tags[ve] == .comma) ve + 1 else ve;
    }
}

/// Resolves a `style:` prop with active `ComposeFrame` substitution for both the style expression
/// and any variant arguments inside `StyleName(arg1, arg2, ...)`.
pub fn resolveStylePropWithFrame(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    css: *const emit_css.CssOutput,
    frame_opt: ?*const ComposeFrame,
    start: usize,
    end: usize,
    class_buf: *std.ArrayList(u8),
) !void {
    const tags = tokens.items(.tag);
    const rs = resolveSpan(source, tokens, frame_opt, start, end);
    const i = u.skipComments(tags, rs.start, rs.end);
    if (i >= rs.end or tags[i] != .ident) return;
    const style_name = lexer.sliceOf(source, tokens, i);

    var variants: std.ArrayList([]u8) = .empty;
    defer {
        for (variants.items) |v| gpa.free(v);
        variants.deinit(gpa);
    }

    const lp = u.skipComments(tags, i + 1, rs.end);
    if (lp < rs.end and tags[lp] == .l_paren) {
        const rp = u.findMatchingParen(tags, lp, rs.end) orelse rs.end;
        var p = lp + 1;
        while (p < rp) {
            p = u.skipComments(tags, p, rp);
            if (p >= rp) break;
            const arg_end = u.scanPropEnd(tags, p, rp);
            const arg_rs = resolveSpan(source, tokens, rs.frame, p, arg_end);
            var ab: std.ArrayList(u8) = .empty;
            defer ab.deinit(gpa);
            for (arg_rs.start..arg_rs.end) |k| {
                if (tags[k] != .comment) try ab.appendSlice(gpa, lexer.sliceOf(source, tokens, k));
            }
            try variants.ensureUnusedCapacity(gpa, 1);
            if (ab.items.len > 0) variants.appendAssumeCapacity(try ab.toOwnedSlice(gpa));
            p = if (arg_end < rp and tags[arg_end] == .comma) arg_end + 1 else arg_end;
        }
    }

    var vs: std.ArrayList([]const u8) = .empty;
    defer vs.deinit(gpa);
    for (variants.items) |v| try vs.append(gpa, v);
    try css.appendStyleClasses(gpa, class_buf, style_name, vs.items);
}

/// Delegates to the canonical `slab_ir.view_plan.plan()` shared with `gpu_scene.zig`
/// so HTML emission and GPU scene lowering visit views and canvases in identical order.
pub fn planRootViews(
    gpa: std.mem.Allocator,
    _: []const u8,
    _: *const TokenList,
    ir: *const ir_mod.IrModule,
) !RootViewPlan {
    return ir_mod.view_plan.plan(gpa, &ir.views, ir.routes.items);
}
