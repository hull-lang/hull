//! Pure Layer 1 boolean condition refinement and back-propagation over `Env`.
//! Strictly enforces locked Hull grammar (`and`/`or`/`not` only; never `&&`/`||`/`!`).
//! Zero allocations, zero I/O.

const iv = @import("interval.zig");
const aw = @import("ast_walk.zig");
const ee = @import("expr_eval.zig");
const tu = @import("hull_ir").tok_util;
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
    if (aw.resolveVarInRange(ctx.source, ctx.tokens, ctx.act, env, r)) |vid| {
        const next = env.vars[vid].meet(refined);
        env.vars[vid] = next;
        if (next.isBottom()) env.reachable = false;
        return;
    }
    if (ts.findTopLevelAddSub(ctx.tokens, r)) |sp| {
        const lhs_r: aw.TokRange = .{ .start = r.start, .end = sp.idx };
        const rhs_r: aw.TokRange = .{ .start = sp.idx + 1, .end = r.end };
        if (sp.is_add) {
            if (aw.resolveVarInRange(ctx.source, ctx.tokens, ctx.act, env, lhs_r)) |vid| {
                env.vars[vid] = env.vars[vid].meet(refined.sub(evalPure(ctx, env, rhs_r).val));
                if (env.vars[vid].isBottom()) env.reachable = false;
            } else if (aw.resolveVarInRange(ctx.source, ctx.tokens, ctx.act, env, rhs_r)) |vid| {
                env.vars[vid] = env.vars[vid].meet(refined.sub(evalPure(ctx, env, lhs_r).val));
                if (env.vars[vid].isBottom()) env.reachable = false;
            }
        } else if (aw.resolveVarInRange(ctx.source, ctx.tokens, ctx.act, env, lhs_r)) |vid| {
            env.vars[vid] = env.vars[vid].meet(refined.add(evalPure(ctx, env, rhs_r).val));
            if (env.vars[vid].isBottom()) env.reachable = false;
        }
    }
}

pub fn hasTopLevelBoolOp(tokens: anytype, range: aw.TokRange) bool {
    const tags = tokens.items(.tag);
    const r = ts.stripOuterParens(tags, range);
    if (r.isEmpty()) return false;
    return tags[r.start] == .kw_not or
        ts.findTopLevelTag(tags, r, .kw_or) != null or
        ts.findTopLevelTag(tags, r, .kw_and) != null or
        ts.findTopLevelCmp(tokens, r) != null;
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
        return;
    }
    _ = try ee.evalExprRange(ctx, env, r, true);
}

fn refineConjunction(ctx: anytype, env: *Env, lhs: aw.TokRange, rhs: aw.TokRange, branch_truth: bool, is_contract: bool) void {
    refineCondImpl(ctx, env, lhs, branch_truth, is_contract);
    refineCondImpl(ctx, env, rhs, branch_truth, is_contract);
    refineCondImpl(ctx, env, lhs, branch_truth, is_contract);
    refineCondImpl(ctx, env, rhs, branch_truth, is_contract);
}

fn refineDisjunction(ctx: anytype, env: *Env, lhs: aw.TokRange, rhs: aw.TokRange, branch_truth: bool, is_contract: bool) void {
    var rhs_env: Env = undefined;
    rhs_env.copyFrom(env);
    refineCondImpl(ctx, env, lhs, branch_truth, is_contract);
    refineCondImpl(ctx, &rhs_env, rhs, branch_truth, is_contract);
    env.joinWith(&rhs_env);
}

/// True when `env` has a state in which `range` evaluates to `truth`.
pub fn mayHold(ctx: anytype, env: *const Env, range: aw.TokRange, truth: bool) bool {
    var out: Env = undefined;
    out.copyFrom(env);
    refineCond(ctx, &out, range, truth);
    return out.reachable;
}

/// Narrows `env` in place to the states in which runtime condition `range` evaluates to `truth`.
pub fn refineCond(ctx: anytype, env: *Env, range: aw.TokRange, truth: bool) void {
    refineCondImpl(ctx, env, range, truth, false);
}

/// Narrows `env` in place using mathematical `requires(...)` contract semantics (no modular wraparound).
pub fn refineContract(ctx: anytype, env: *Env, range: aw.TokRange) void {
    refineCondImpl(ctx, env, range, true, true);
}

fn refineCondImpl(ctx: anytype, env: *Env, range: aw.TokRange, truth: bool, is_contract: bool) void {
    if (!env.reachable) return;
    const tags = ctx.tokens.items(.tag);
    const r = ts.stripOuterParens(tags, range);
    if (r.isEmpty()) return;
    if (ts.findTopLevelTag(tags, r, .kw_or)) |k| {
        const lhs: aw.TokRange = .{ .start = r.start, .end = k };
        const rhs: aw.TokRange = .{ .start = k + 1, .end = r.end };
        return if (truth) refineDisjunction(ctx, env, lhs, rhs, true, is_contract) else refineConjunction(ctx, env, lhs, rhs, false, is_contract);
    }
    if (ts.findTopLevelTag(tags, r, .kw_and)) |k| {
        const lhs: aw.TokRange = .{ .start = r.start, .end = k };
        const rhs: aw.TokRange = .{ .start = k + 1, .end = r.end };
        return if (truth) refineConjunction(ctx, env, lhs, rhs, true, is_contract) else refineDisjunction(ctx, env, lhs, rhs, false, is_contract);
    }
    if (tags[r.start] == .kw_not) return refineCondImpl(ctx, env, .{ .start = r.start + 1, .end = r.end }, !truth, is_contract);
    if (r.start + 1 == r.end) {
        if ((tags[r.start] == .kw_false and truth) or (tags[r.start] == .kw_true and !truth)) env.reachable = false;
        return;
    }
    if (ts.findTopLevelCmp(ctx.tokens, r)) |cmp| {
        const lhs_r: aw.TokRange = .{ .start = r.start, .end = cmp.idx };
        const rhs_r: aw.TokRange = .{ .start = cmp.idx + 1, .end = r.end };
        const lv = evalPure(ctx, env, lhs_r);
        const rv = evalPure(ctx, env, rhs_r);
        if (!lv.complete or !rv.complete or lv.is_float or rv.is_float) return;
        // Modular wraparound soundness for runtime conditions: if a typed operand exceeds its
        // integer width, wrap its comparison interval to the type's full range so reachable
        // wrapped branches stay live, and skip back-propagation on wrapped compound expressions.
        const l_wraps = !is_contract and if (lv.int_ty) |lt| !lv.val.isBottom() and !lv.val.iv.isSubsetOf(lt.range()) else false;
        const r_wraps = !is_contract and if (rv.int_ty) |rt| !rv.val.isBottom() and !rv.val.iv.isSubsetOf(rt.range()) else false;
        const l_val = if (l_wraps) iv.AbsVal.fromInterval(lv.int_ty.?.range()) else lv.val;
        const r_val = if (r_wraps) iv.AbsVal.fromInterval(rv.int_ty.?.range()) else rv.val;
        const ref = iv.refineCmp(cmp.op, l_val, r_val, truth);
        if (ref.lhs.isBottom() or ref.rhs.isBottom()) {
            env.reachable = false;
            return;
        }
        if (!l_wraps or aw.resolveVarInRange(ctx.source, ctx.tokens, ctx.act, env, lhs_r) != null) backPropagate(ctx, env, lhs_r, ref.lhs);
        if (env.reachable and (!r_wraps or aw.resolveVarInRange(ctx.source, ctx.tokens, ctx.act, env, rhs_r) != null)) backPropagate(ctx, env, rhs_r, ref.rhs);
        return;
    }
    if (tags[r.start] == .kw_if) {
        if (ts.findBraceAtDepth0(tags, r.start + 1, r.end)) |lb| {
            if (tu.findMatchingBrace(tags, lb, r.end)) |rb| {
                const cond_r = ts.trimRange(tags, .{ .start = r.start + 1, .end = lb });
                const then_r: aw.TokRange = .{ .start = lb + 1, .end = rb };
                var p = ts.skipComments(tags, rb + 1, r.end);
                if (p < r.end and tags[p] == .kw_else) {
                    p = ts.skipComments(tags, p + 1, r.end);
                    const else_r: ?aw.TokRange = if (p < r.end and tags[p] == .kw_if)
                        .{ .start = p, .end = r.end }
                    else if (p < r.end and tags[p] == .l_brace) blk: {
                        const erb = tu.findMatchingBrace(tags, p, r.end) orelse break :blk null;
                        if (ts.skipComments(tags, erb + 1, r.end) != r.end) break :blk null;
                        break :blk .{ .start = p + 1, .end = erb };
                    } else null;
                    if (else_r) |er| {
                        var else_env: Env = undefined;
                        else_env.copyFrom(env);
                        refineCondImpl(ctx, env, cond_r, true, is_contract);
                        refineCondImpl(ctx, env, then_r, truth, is_contract);
                        refineCondImpl(ctx, &else_env, cond_r, false, is_contract);
                        refineCondImpl(ctx, &else_env, er, truth, is_contract);
                        env.joinWith(&else_env);
                    }
                }
            }
        }
    }
}
