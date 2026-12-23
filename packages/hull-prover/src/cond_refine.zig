//! Pure Layer 1 boolean condition refinement and back-propagation over `Env`.
//! Strictly enforces locked Hull grammar (`and`/`or`/`not` only; never `&&`/`||`/`!`).
//! Zero allocations, zero I/O.

const iv = @import("interval.zig");
const aw = @import("ast_walk.zig");
const ee = @import("expr_eval.zig");
const ts = aw.ts;

const Env = aw.Env;
const ExprVal = aw.ExprVal;

fn evalPure(ctx: anytype, env: *const Env, range: aw.TokRange) ExprVal {
    return ee.evalExprRange(ctx, env, range, false) catch .{
        .val = iv.AbsVal.TOP,
        .span = .{ .start = 0, .end = 0 },
        .complete = false,
    };
}

pub fn backPropagate(ctx: anytype, env: *Env, range: aw.TokRange, refined: iv.AbsVal) void {
    if (refined.isBottom()) {
        env.reachable = false;
        return;
    }
    const tags = ctx.tokens.items(.tag);
    const r = ts.stripOuterParens(tags, range);
    if (aw.resolveVarInRange(ctx.source, ctx.tokens, ctx.act, r)) |vid| {
        const next = env.vars[vid].meet(refined);
        env.vars[vid] = next;
        if (next.isBottom()) env.reachable = false;
        return;
    }
    if (ts.findTopLevelAddSub(ctx.tokens, r)) |sp| {
        const lhs_r: aw.TokRange = .{ .start = r.start, .end = sp.idx };
        const rhs_r: aw.TokRange = .{ .start = sp.idx + 1, .end = r.end };
        if (sp.is_add) {
            if (aw.resolveVarInRange(ctx.source, ctx.tokens, ctx.act, lhs_r)) |vid| {
                env.vars[vid] = env.vars[vid].meet(refined.sub(evalPure(ctx, env, rhs_r).val));
                if (env.vars[vid].isBottom()) env.reachable = false;
            } else if (aw.resolveVarInRange(ctx.source, ctx.tokens, ctx.act, rhs_r)) |vid| {
                env.vars[vid] = env.vars[vid].meet(refined.sub(evalPure(ctx, env, lhs_r).val));
                if (env.vars[vid].isBottom()) env.reachable = false;
            }
        } else if (aw.resolveVarInRange(ctx.source, ctx.tokens, ctx.act, lhs_r)) |vid| {
            env.vars[vid] = env.vars[vid].meet(refined.add(evalPure(ctx, env, rhs_r).val));
            if (env.vars[vid].isBottom()) env.reachable = false;
        }
    }
}

pub fn checkCondExprs(ctx: anytype, env: *const Env, range: aw.TokRange) anyerror!void {
    if (!env.reachable) return;
    const tags = ctx.tokens.items(.tag);
    const r = ts.stripOuterParens(tags, range);
    if (r.isEmpty()) return;
    if (ts.findTopLevelTag(tags, r, .kw_or)) |k| {
        const lhs: aw.TokRange = .{ .start = r.start, .end = k };
        const rhs: aw.TokRange = .{ .start = k + 1, .end = r.end };
        try checkCondExprs(ctx, env, lhs);
        var after_not: Env = undefined;
        after_not.copyFrom(env);
        refineCond(ctx, &after_not, lhs, false);
        try checkCondExprs(ctx, &after_not, rhs);
        return;
    }
    if (ts.findTopLevelTag(tags, r, .kw_and)) |k| {
        const lhs: aw.TokRange = .{ .start = r.start, .end = k };
        const rhs: aw.TokRange = .{ .start = k + 1, .end = r.end };
        try checkCondExprs(ctx, env, lhs);
        var after_lhs: Env = undefined;
        after_lhs.copyFrom(env);
        refineCond(ctx, &after_lhs, lhs, true);
        try checkCondExprs(ctx, &after_lhs, rhs);
        return;
    }
    if (tags[r.start] == .kw_not) return checkCondExprs(ctx, env, .{ .start = r.start + 1, .end = r.end });
    if (ts.findTopLevelCmp(ctx.tokens, r)) |cmp| {
        _ = try ee.evalExprRange(ctx, env, .{ .start = r.start, .end = cmp.idx }, true);
        _ = try ee.evalExprRange(ctx, env, .{ .start = cmp.idx + 1, .end = r.end }, true);
    }
}

fn refineConjunction(ctx: anytype, env: *Env, lhs: aw.TokRange, rhs: aw.TokRange, branch_truth: bool) void {
    refineCond(ctx, env, lhs, branch_truth);
    refineCond(ctx, env, rhs, branch_truth);
    refineCond(ctx, env, lhs, branch_truth);
    refineCond(ctx, env, rhs, branch_truth);
}

fn refineDisjunction(ctx: anytype, env: *Env, lhs: aw.TokRange, rhs: aw.TokRange, branch_truth: bool) void {
    var rhs_env: Env = undefined;
    rhs_env.copyFrom(env);
    refineCond(ctx, env, lhs, branch_truth);
    refineCond(ctx, &rhs_env, rhs, branch_truth);
    env.joinWith(&rhs_env);
}

/// True when `env` has a state in which `range` evaluates to `truth`.
pub fn mayHold(ctx: anytype, env: *const Env, range: aw.TokRange, truth: bool) bool {
    var out: Env = undefined;
    out.copyFrom(env);
    refineCond(ctx, &out, range, truth);
    return out.reachable;
}

/// Narrows `env` in place to the states in which `range` evaluates to `truth`.
pub fn refineCond(ctx: anytype, env: *Env, range: aw.TokRange, truth: bool) void {
    if (!env.reachable) return;
    const tags = ctx.tokens.items(.tag);
    const r = ts.stripOuterParens(tags, range);
    if (r.isEmpty()) return;
    if (ts.findTopLevelTag(tags, r, .kw_or)) |k| {
        const lhs: aw.TokRange = .{ .start = r.start, .end = k };
        const rhs: aw.TokRange = .{ .start = k + 1, .end = r.end };
        return if (truth) refineDisjunction(ctx, env, lhs, rhs, true) else refineConjunction(ctx, env, lhs, rhs, false);
    }
    if (ts.findTopLevelTag(tags, r, .kw_and)) |k| {
        const lhs: aw.TokRange = .{ .start = r.start, .end = k };
        const rhs: aw.TokRange = .{ .start = k + 1, .end = r.end };
        return if (truth) refineConjunction(ctx, env, lhs, rhs, true) else refineDisjunction(ctx, env, lhs, rhs, false);
    }
    if (tags[r.start] == .kw_not) return refineCond(ctx, env, .{ .start = r.start + 1, .end = r.end }, !truth);
    if (ts.findTopLevelCmp(ctx.tokens, r)) |cmp| {
        const lhs_r: aw.TokRange = .{ .start = r.start, .end = cmp.idx };
        const rhs_r: aw.TokRange = .{ .start = cmp.idx + 1, .end = r.end };
        const lv = evalPure(ctx, env, lhs_r);
        const rv = evalPure(ctx, env, rhs_r);
        if (!lv.complete or !rv.complete or lv.is_float or rv.is_float) return;
        const ref = iv.refineCmp(cmp.op, lv.val, rv.val, truth);
        if (ref.lhs.isBottom() or ref.rhs.isBottom()) {
            env.reachable = false;
            return;
        }
        backPropagate(ctx, env, lhs_r, ref.lhs);
        if (env.reachable) backPropagate(ctx, env, rhs_r, ref.rhs);
    }
}
