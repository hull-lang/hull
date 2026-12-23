//! Pure Layer 1 loop fixed-point & `break`/`continue` merge helpers for `race_check.zig`.
//! Zero heap allocations, zero I/O, zero external deps.

const std = @import("std");
const aw = @import("ast_walk.zig");
const rd = @import("race_dep.zig");
const re = @import("race_eval.zig");
const report_mod = @import("report.zig");

const Dep = rd.Dep;
const FloatMask = report_mod.FloatMask;
const Err = error{OutOfMemory};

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
