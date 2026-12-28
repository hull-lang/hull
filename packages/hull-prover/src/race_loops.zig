//! Pure Layer 1 loop fixed-point & `break`/`continue` merge helpers for `race_check.zig`.
//! Zero heap allocations, zero I/O, zero external deps.

const std = @import("std");
const syntax = @import("hull_syntax");
const aw = @import("ast_walk.zig");
const rd = @import("race_dep.zig");
const re = @import("race_eval.zig");
const report_mod = @import("report.zig");

const lexer = syntax.lexer;
const ts = aw.ts;
const Dep = rd.Dep;
const FloatMask = report_mod.FloatMask;
const Err = error{OutOfMemory};

fn extractLoopUpperBound(ctx: anytype, cond_opt: ?aw.TokRange, vname: []const u8) u32 {
    const cond_raw = cond_opt orelse return std.math.maxInt(u32);
    const tags = ctx.tokens.items(.tag);
    const cond = ts.stripOuterParens(tags, cond_raw);
    if (cond.isEmpty() or ts.findTopLevelTag(tags, cond, .kw_or) != null) return std.math.maxInt(u32);
    var best: u32 = std.math.maxInt(u32);
    var pos = cond.start;
    while (pos < cond.end) {
        const sep = ts.findTopLevelTag(tags, .{ .start = pos, .end = cond.end }, .kw_and) orelse cond.end;
        const clause = ts.stripOuterParens(tags, .{ .start = pos, .end = sep });
        if (ts.findTopLevelCmp(ctx.tokens, clause)) |cmp| {
            const l = ts.trimRange(tags, .{ .start = clause.start, .end = cmp.idx });
            const r = ts.trimRange(tags, .{ .start = cmp.idx + 1, .end = clause.end });
            const is_l = l.start + 1 == l.end and syntax.isContextualIdent(tags[l.start]) and std.mem.eql(u8, lexer.sliceOf(ctx.source, ctx.tokens, l.start), vname);
            const is_r = r.start + 1 == r.end and syntax.isContextualIdent(tags[r.start]) and std.mem.eql(u8, lexer.sliceOf(ctx.source, ctx.tokens, r.start), vname);
            const lim_opt: ?i128 = if (is_l and cmp.op == .lt)
                rd.parseConstInt(ctx.source, ctx.tokens, r)
            else if (is_l and cmp.op == .le)
                if (rd.parseConstInt(ctx.source, ctx.tokens, r)) |k| k + 1 else null
            else if (is_r and cmp.op == .gt)
                rd.parseConstInt(ctx.source, ctx.tokens, l)
            else if (is_r and cmp.op == .ge)
                if (rd.parseConstInt(ctx.source, ctx.tokens, l)) |k| k + 1 else null
            else
                null;
            if (lim_opt) |lim| if (lim > 0 and lim < std.math.maxInt(u32)) {
                best = @min(best, @as(u32, @intCast(lim)));
            };
        }
        pos = if (sep < cond.end) sep + 1 else cond.end;
    }
    return best;
}

/// Returns the strided `Dep` when `vid` starts as an unscaled single bounded local-lane axis
/// and every non-shadowed mutation inside `body_r` adds a positive constant multiple of `domain`.
fn stridedLaneDep(ctx: anytype, cond_r: ?aw.TokRange, body_r: aw.TokRange, pre_dep: Dep, vid: usize) ?Dep {
    if (pre_dep.collapsed or pre_dep.unique or pre_dep.atomic_key != null or pre_dep.loop_var) return null;
    if (@popCount(pre_dep.axes) != 1 or pre_dep.scaled != 0) return null;
    const domain = ctx.axis_domain[@ctz(pre_dep.axes)];
    if (domain == 0 or (pre_dep.bit_permuted and (domain & (domain - 1)) != 0)) return null;
    const vname = ctx.act.var_names[vid];
    const tags = ctx.tokens.items(.tag);
    var pos = body_r.start;
    var depth: u32 = 0;
    var shadow_depth: ?u32 = null;
    var saw_stride = false;
    while (pos < body_r.end) {
        pos = ts.skipComments(tags, pos, body_r.end);
        if (pos >= body_r.end) break;
        const t = tags[pos];
        if (t == .l_brace) {
            depth += 1;
            pos += 1;
            continue;
        }
        if (t == .r_brace) {
            if (shadow_depth) |sd| if (depth <= sd) { shadow_depth = null; };
            depth -|= 1;
            pos += 1;
            continue;
        }
        if (t == .kw_let or t == .kw_mut) {
            var n = ts.skipComments(tags, pos + 1, body_r.end);
            if (t == .kw_let and n < body_r.end and tags[n] == .kw_mut) n = ts.skipComments(tags, n + 1, body_r.end);
            if (n < body_r.end and syntax.isContextualIdent(tags[n])) {
                if (std.mem.eql(u8, lexer.sliceOf(ctx.source, ctx.tokens, n), vname)) {
                    if (depth == 0) return null;
                    if (shadow_depth == null) shadow_depth = depth;
                }
                pos = n + 1;
                continue;
            }
        } else if (t == .kw_for) {
            const n = ts.skipComments(tags, pos + 1, body_r.end);
            if (n < body_r.end and syntax.isContextualIdent(tags[n]) and
                std.mem.eql(u8, lexer.sliceOf(ctx.source, ctx.tokens, n), vname))
            {
                if (shadow_depth == null) shadow_depth = depth + 1;
                pos = n + 1;
                continue;
            }
        } else if (shadow_depth == null and syntax.isContextualIdent(t) and
            std.mem.eql(u8, lexer.sliceOf(ctx.source, ctx.tokens, pos), vname))
        {
            const prev_dot = if (ts.prevNonComment(tags, pos, body_r.start)) |p| tags[p] == .dot else false;
            if (!prev_dot) {
                const n1 = ts.skipComments(tags, pos + 1, body_r.end);
                if (ts.matchAssignOp(ctx.source, ctx.tokens, n1, body_r.end)) |am| {
                    const end = ts.findLineEnd(ctx.source, ctx.tokens, am.next_tok, body_r.end);
                    const rhs_r = ts.trimRange(tags, .{ .start = am.next_tok, .end = end });
                    const stride_opt: ?i128 = switch (am.kind) {
                        .add => rd.parseConstInt(ctx.source, ctx.tokens, rhs_r),
                        .eq => blk: {
                            const sp = ts.findTopLevelAddSub(ctx.tokens, rhs_r) orelse break :blk null;
                            if (!sp.is_add) break :blk null;
                            const l = ts.trimRange(tags, .{ .start = rhs_r.start, .end = sp.idx });
                            const r = ts.trimRange(tags, .{ .start = sp.idx + 1, .end = rhs_r.end });
                            const is_l = l.start + 1 == l.end and syntax.isContextualIdent(tags[l.start]) and
                                std.mem.eql(u8, lexer.sliceOf(ctx.source, ctx.tokens, l.start), vname);
                            const is_r = r.start + 1 == r.end and syntax.isContextualIdent(tags[r.start]) and
                                std.mem.eql(u8, lexer.sliceOf(ctx.source, ctx.tokens, r.start), vname);
                            if (is_l) break :blk rd.parseConstInt(ctx.source, ctx.tokens, r);
                            if (is_r) break :blk rd.parseConstInt(ctx.source, ctx.tokens, l);
                            break :blk null;
                        },
                        else => null,
                    };
                    const stride = stride_opt orelse return null;
                    const dom: i128 = domain;
                    if (stride < dom or @rem(stride, dom) != 0) return null;
                    saw_stride = true;
                    pos = end;
                    continue;
                }
            }
        }
        pos += 1;
    }
    if (!saw_stride) return null;
    var out = pre_dep;
    out.strided_limit = @max(pre_dep.strided_limit, extractLoopUpperBound(ctx, cond_r, vname));
    return out;
}

inline fn setMaskBit(mask: *FloatMask, vid: aw.VarId) void {
    mask[vid >> 6] |= (@as(u64, 1) << @intCast(vid & 63));
}

inline fn hasMaskBit(mask: FloatMask, vid: usize) bool {
    return (mask[vid >> 6] & (@as(u64, 1) << @intCast(vid & 63))) != 0;
}

/// Captures `ctx.deps` at a `break`/`continue` site with all inner scopes since `loop_scope_mark`
/// unwound (invalidating outer vars keyed to inner shadowed bindings first).
fn captureLoopSnap(ctx: anytype, out: *[aw.MAX_VARS]Dep) void {
    const n = ctx.act.var_count;
    if (ctx.scope_overflowed) {
        for (0..n) |vi| out[vi] = Dep.COLLAPSED;
        return;
    }
    @memcpy(out[0..n], ctx.deps[0..n]);
    var i = ctx.scope_len;
    while (i > ctx.loop_scope_mark) {
        i -= 1;
        const e = ctx.scope_stack[i];
        _ = rd.invalidateDepsKey(out, n, e.vid);
        out[e.vid] = e.dep;
    }
}

pub fn recordLoopJump(ctx: anytype, is_break: bool) void {
    if (ctx.nonuniform_depth > 0) ctx.loop_nonuniform_break = true;
    const dst_opt = if (is_break) ctx.loop_break_deps else ctx.loop_cont_deps;
    const dst = dst_opt orelse return;
    const has_ptr = if (is_break) &ctx.loop_break_has else &ctx.loop_cont_has;
    var snap: [aw.MAX_VARS]Dep = undefined;
    captureLoopSnap(ctx, &snap);
    const n = ctx.act.var_count;
    if (!has_ptr.*) {
        @memcpy(dst[0..n], snap[0..n]);
        has_ptr.* = true;
    } else {
        for (0..n) |vi| dst[vi] = rd.joinDep(dst[vi], snap[vi]);
    }
}

pub fn walkLoop(
    ctx: anytype,
    body_r: aw.TokRange,
    cond_r: ?aw.TokRange,
    init_uniform: bool,
    iter_vid: ?aw.VarId,
    iter_dep: Dep,
) Err!void {
    const n = ctx.act.var_count;
    var pre_deps: [aw.MAX_VARS]Dep = undefined;
    @memcpy(pre_deps[0..n], ctx.deps[0..n]);
    var inv_deps: [aw.MAX_VARS]Dep = undefined;
    @memcpy(inv_deps[0..n], pre_deps[0..n]);
    if (iter_vid) |iv| _ = rd.invalidateDepsKey(&inv_deps, n, iv);

    const prev_emit = ctx.emit_warnings;
    const prev_written = ctx.written_mask;
    const prev_wmark = ctx.written_scope_mark;
    const prev_lmark = ctx.loop_scope_mark;
    const prev_break = ctx.loop_nonuniform_break;
    const prev_nonuniform = ctx.nonuniform_depth;
    const prev_bdeps = ctx.loop_break_deps;
    const prev_bhas = ctx.loop_break_has;
    const prev_cdeps = ctx.loop_cont_deps;
    const prev_chas = ctx.loop_cont_has;

    var cont_deps: [aw.MAX_VARS]Dep = undefined;
    var break_deps: [aw.MAX_VARS]Dep = undefined;
    ctx.loop_depth += 1;
    ctx.loop_nonuniform_break = false;
    ctx.nonuniform_depth = 0;
    ctx.written_scope_mark = ctx.scope_len;
    ctx.loop_scope_mark = ctx.scope_len;
    ctx.loop_cont_deps = &cont_deps;
    ctx.loop_cont_has = false;
    ctx.loop_break_deps = null;
    ctx.loop_break_has = false;
    defer {
        ctx.loop_depth -= 1;
        ctx.loop_nonuniform_break = prev_break;
        ctx.nonuniform_depth = prev_nonuniform;
        ctx.written_scope_mark = prev_wmark;
        ctx.loop_scope_mark = prev_lmark;
        ctx.loop_break_deps = prev_bdeps;
        ctx.loop_break_has = prev_bhas;
        ctx.loop_cont_deps = prev_cdeps;
        ctx.loop_cont_has = prev_chas;
    }

    var loop_written: FloatMask = report_mod.ZERO_FLOAT_MASK;
    var cond_uniform = init_uniform and (if (cond_r) |cr| re.evalDep(ctx, cr).isLaneUniform() else true);
    var converged = false;

    ctx.emit_warnings = false;
    var step: u32 = 0;
    while (step < 8) : (step += 1) {
        @memcpy(ctx.deps[0..n], inv_deps[0..n]);
        if (iter_vid) |iv| ctx.deps[iv] = iter_dep;
        if (cond_r) |cr| cond_uniform = cond_uniform and re.evalDep(ctx, cr).isLaneUniform();
        var step_written: FloatMask = report_mod.ZERO_FLOAT_MASK;
        ctx.written_mask = &step_written;
        ctx.loop_cont_has = false;
        try ctx.walkScopedRange(body_r);
        if (ctx.loop_nonuniform_break) cond_uniform = false;

        var changed = false;
        for (0..n) |vi| {
            if (!hasMaskBit(step_written, vi)) continue;
            setMaskBit(&loop_written, @intCast(vi));
            const end_dep = if (ctx.loop_cont_has) rd.joinDep(ctx.deps[vi], cont_deps[vi]) else ctx.deps[vi];
            const next = blk: {
                if (iter_vid == null) if (stridedLaneDep(ctx, cond_r, body_r, pre_deps[vi], vi)) |sd| break :blk sd;
                if (!cond_uniform) break :blk Dep.COLLAPSED;
                if ((pre_deps[vi].unique and end_dep.unique) or (pre_deps[vi].atomic_key != null and end_dep.atomic_key != null)) break :blk Dep.COLLAPSED;
                var j = rd.joinDep(inv_deps[vi], end_dep);
                j.scaled_key = null;
                j.scaled_key_pow2 = false;
                if (j.axes != 0 and (j.axes & ~j.scaled) != 0) break :blk Dep.COLLAPSED;
                if (j.isInvariant() and inv_deps[vi].isInvariant()) break :blk Dep{ .loop_var = true };
                break :blk j;
            };
            if (!std.meta.eql(next, inv_deps[vi])) {
                inv_deps[vi] = next;
                changed = true;
            }
        }
        for (0..n) |vi| {
            if (hasMaskBit(step_written, vi) and rd.invalidateDepsKey(&inv_deps, n, @intCast(vi))) changed = true;
        }
        if (!changed) {
            converged = true;
            break;
        }
    }
    if (!converged) {
        for (0..n) |vi| {
            if (!hasMaskBit(loop_written, vi)) continue;
            inv_deps[vi] = Dep.COLLAPSED;
            _ = rd.invalidateDepsKey(&inv_deps, n, @intCast(vi));
        }
    }

    ctx.emit_warnings = prev_emit;
    ctx.written_mask = prev_written;
    ctx.written_scope_mark = prev_wmark;
    ctx.loop_cont_deps = null;
    ctx.loop_cont_has = false;
    ctx.loop_break_deps = &break_deps;
    ctx.loop_break_has = false;
    @memcpy(ctx.deps[0..n], inv_deps[0..n]);
    if (iter_vid) |iv| ctx.deps[iv] = iter_dep;
    if (cond_r) |cr| try checkExprGpuFnCalls(ctx, cr);
    try ctx.walkScopedRange(body_r);

    for (0..n) |vi| {
        if (!hasMaskBit(loop_written, vi)) {
            ctx.deps[vi] = pre_deps[vi];
            continue;
        }
        ctx.markWritten(@intCast(vi));
        const post_dep = if (ctx.loop_break_has) rd.joinDep(inv_deps[vi], break_deps[vi]) else inv_deps[vi];
        if (!cond_uniform) {
            ctx.deps[vi] = Dep.COLLAPSED;
        } else if (pre_deps[vi].isLaneUniform() and post_dep.isLaneUniform()) {
            ctx.deps[vi] = if (ctx.loop_depth == 1) Dep.INV else .{ .loop_var = true };
        } else {
            var j = rd.joinDep(pre_deps[vi], post_dep);
            if (ctx.loop_depth > 1) {
                j.scaled_key = null;
                j.scaled_key_pow2 = false;
                if ((j.axes != 0 and (j.axes & ~j.scaled) != 0) or (j.unique and !j.unique_scaled) or j.atomic_key != null) {
                    j = Dep.COLLAPSED;
                }
            }
            ctx.deps[vi] = j;
        }
    }
    if (iter_vid) |iv| ctx.deps[iv] = pre_deps[iv];
    for (0..n) |vi| {
        if (hasMaskBit(loop_written, vi)) ctx.invalidateKey(@intCast(vi));
    }
    if (ctx.scope_overflowed) {
        for (0..n) |vi| ctx.deps[vi] = Dep.COLLAPSED;
    }
}

pub const checkExprGpuFnCalls = @import("race_helpers.zig").checkExprGpuFnCalls;
