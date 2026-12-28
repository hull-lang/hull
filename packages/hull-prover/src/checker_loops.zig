//! Loop abstract interpretation (`execFor`, `execWhile`, `runLoopBody`) for `checker.zig`.
//! Pure Layer 1: zero allocations, zero I/O.

const std = @import("std");
const syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");
const iv = @import("interval.zig");
const aw = @import("ast_walk.zig");
const ee = @import("expr_eval.zig");
const report_mod = @import("report.zig");

const lexer = syntax.lexer;
const tu = slab_ir.tok_util;
const ts = aw.ts;
const Env = report_mod.Env;

pub const MAX_WIDEN_STEPS: u32 = 64;
pub const MAX_NARROW_STEPS: u32 = 8;

pub fn runLoopBody(ctx: anytype, body_env: *Env, body_r: aw.TokRange, out_break: *Env, out_cont: *Env, emit_checks: bool) anyerror!void {
    out_break.resetUnreachable(body_env.len);
    out_cont.resetUnreachable(body_env.len);
    ctx.break_env = out_break;
    ctx.continue_env = out_cont;
    const prev_loop_mark = ctx.loop_scope_mark;
    ctx.loop_scope_mark = ctx.scope_len;
    defer ctx.loop_scope_mark = prev_loop_mark;
    try ctx.execScopedBlock(body_env, body_r, emit_checks);
}

pub fn execFor(ctx: anytype, env: *Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!void {
    const tags, const starts = .{ ctx.tokens.items(.tag), ctx.tokens.items(.start) };
    pos.* = ts.skipComments(tags, pos.* + 1, limit);
    if (pos.* >= limit or !syntax.isContextualIdent(tags[pos.*])) return;
    const iter_name = lexer.sliceOf(ctx.source, ctx.tokens, pos.*);
    pos.* = ts.skipComments(tags, pos.* + 1, limit);
    if (pos.* >= limit or tags[pos.*] != .kw_in) return;
    pos.* = ts.skipComments(tags, pos.* + 1, limit);
    const lb = ts.findBraceAtDepth0(tags, pos.*, limit) orelse { pos.* = limit; return; };
    const rb = tu.findMatchingBrace(tags, lb, limit) orelse { pos.* = limit; return; };
    const range_r = ts.trimRange(tags, .{ .start = pos.*, .end = lb });
    const body_r: aw.TokRange = .{ .start = lb + 1, .end = rb };
    pos.* = ts.skipComments(tags, rb + 1, limit);
    const dd = ts.findTopLevelTag(tags, range_r, .dot_dot) orelse return;
    const inclusive = dd + 1 < range_r.end and tags[dd + 1] == .eq and starts[dd + 1] == starts[dd] + 2;
    const s_ev = try ee.evalExprRange(ctx, env, .{ .start = range_r.start, .end = dd }, emit_checks);
    const e_ev = try ee.evalExprRange(ctx, env, .{ .start = if (inclusive) dd + 2 else dd + 1, .end = range_r.end }, emit_checks);
    const s_val = s_ev.val;
    const e_val = e_ev.val;
    if (s_val.isBottom() or e_val.isBottom()) { env.reachable = false; return; }
    if (emit_checks) try ctx.checkForBound(s_val.iv, e_val.iv, inclusive, ts.spanOfRange(ctx.source, ctx.tokens, range_r));
    const iter_iv = iv.Interval.range(s_val.iv.lo, if (inclusive) e_val.iv.hi else iv.Interval.satSub1(e_val.iv.hi));
    if (iter_iv.isBottom()) return;
    const iter_abs = iv.AbsVal.fromInterval(iter_iv);
    const iter_vid = ctx.act.findVar(iter_name) orelse return;
    const saved_iter = report_mod.ScopeEntry.capture(env, iter_vid);
    const may_skip = if (inclusive) s_val.iv.hi > e_val.iv.lo else s_val.iv.hi >= e_val.iv.lo;
    var inv: Env = undefined;
    inv.copyFrom(env);
    var body_env: Env = undefined;
    var ib: Env, var ic: Env = .{ undefined, undefined };
    const prev_break, const prev_cont = .{ ctx.break_env, ctx.continue_env };
    defer { ctx.break_env = prev_break; ctx.continue_env = prev_cont; }

    for ([2]bool{ true, false }) |is_widen| {
        const cap: u32 = if (is_widen) MAX_WIDEN_STEPS else MAX_NARROW_STEPS;
        var steps: u32 = 0;
        while (steps < cap) : (steps += 1) {
            body_env.copyFrom(&inv);
            body_env.vars[iter_vid] = iter_abs;
            body_env.setDeclFloat(iter_vid, false);
            body_env.setDeclInt(iter_vid, false);
            body_env.setVec3u(iter_vid, false);
            body_env.setVec3uParam(iter_vid, false);
            body_env.setType(iter_vid, false, null);
            try runLoopBody(ctx, &body_env, body_r, &ib, &ic, false);
            body_env.joinWith(&ic);
            body_env.joinWith(env);
            if (!(if (is_widen) inv.widenWith(&body_env) else inv.narrowWith(&body_env))) break;
        }
        if (emit_checks) if (is_widen) { ctx.proof.widen_iterations += steps; } else { ctx.proof.narrow_iterations += steps; };
    }
    body_env.copyFrom(&inv);
    body_env.vars[iter_vid] = iter_abs;
    body_env.setDeclFloat(iter_vid, false);
    body_env.setDeclInt(iter_vid, false);
    body_env.setVec3u(iter_vid, false);
    body_env.setType(iter_vid, false, null);
    try runLoopBody(ctx, &body_env, body_r, &ib, &ic, emit_checks);
    env.reachable = env.reachable and may_skip;
    env.joinWith(&body_env);
    env.joinWith(&ic);
    env.joinWith(&ib);
    if (env.reachable) saved_iter.restore(env);
}

pub fn execWhile(ctx: anytype, env: *Env, cond_r: aw.TokRange, body_r: aw.TokRange, emit_checks: bool) anyerror!void {
    var inv: Env = undefined;
    inv.copyFrom(env);
    var body_env: Env = undefined;
    var ib: Env, var ic: Env = .{ undefined, undefined };
    const prev_break, const prev_cont = .{ ctx.break_env, ctx.continue_env };
    defer { ctx.break_env = prev_break; ctx.continue_env = prev_cont; }
    for ([2]bool{ true, false }) |is_widen| {
        const cap: u32 = if (is_widen) MAX_WIDEN_STEPS else MAX_NARROW_STEPS;
        var steps: u32 = 0;
        while (steps < cap) : (steps += 1) {
            body_env.copyFrom(&inv);
            ee.refineCond(ctx, &body_env, cond_r, true);
            if (!body_env.reachable) break;
            try runLoopBody(ctx, &body_env, body_r, &ib, &ic, false);
            body_env.joinWith(&ic);
            body_env.joinWith(env);
            if (!(if (is_widen) inv.widenWith(&body_env) else inv.narrowWith(&body_env))) break;
        }
        if (emit_checks) if (is_widen) { ctx.proof.widen_iterations += steps; } else { ctx.proof.narrow_iterations += steps; };
    }
    if (emit_checks) try ee.checkCondExprs(ctx, &inv, cond_r);
    body_env.copyFrom(&inv);
    ee.refineCond(ctx, &body_env, cond_r, true);
    ib.resetUnreachable(env.len);
    if (body_env.reachable) try runLoopBody(ctx, &body_env, body_r, &ib, &ic, emit_checks);
    env.copyFrom(&inv);
    ee.refineCond(ctx, env, cond_r, false);
    env.joinWith(&ib);
}
