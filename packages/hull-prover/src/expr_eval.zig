//! Direct recursive-descent abstract expression evaluator and boolean condition
//! refiner over `slab_syntax` tokens and `slab_ir` schemas.
//! Zero intermediate AST allocations, zero I/O.
//! Strictly enforces locked Slab grammar (`and`/`or`/`not` only; never `&&`/`||`/`!`).

const std = @import("std");
const syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");
const iv = @import("interval.zig");
const aw = @import("ast_walk.zig");
const typed = @import("typed_ops.zig");
const ts = aw.ts;

const lexer = syntax.lexer;
const tu = slab_ir.tok_util;
const Span = aw.Span;
const Env = aw.Env;
const ExprVal = aw.ExprVal;

pub fn evalExprRange(ctx: anytype, env: *const Env, range: aw.TokRange, emit_checks: bool) anyerror!ExprVal {
    const tags = ctx.tokens.items(.tag);
    const r = ts.trimRange(tags, range);
    if (!env.reachable) return .{ .val = iv.AbsVal.BOTTOM, .span = ts.spanOfRange(ctx.source, ctx.tokens, r) };
    if (r.isEmpty()) return .{ .val = iv.AbsVal.TOP, .span = .{ .start = 0, .end = 0 }, .complete = false };
    var pos = r.start;
    var res = try evalExprCursor(ctx, env, &pos, r.end, emit_checks);
    pos = ts.skipComments(tags, pos, r.end);
    if (pos < r.end) {
        res.complete = false;
        res.val = iv.AbsVal.TOP;
    }
    return res;
}

pub fn evalExprCursor(ctx: anytype, env: *const Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!ExprVal {
    if (!env.reachable) return .{ .val = iv.AbsVal.BOTTOM, .span = ts.spanOfTok(ctx.source, ctx.tokens, @min(pos.*, limit)) };
    return evalBitOr(ctx, env, pos, limit, emit_checks);
}

fn evalPure(ctx: anytype, env: *const Env, range: aw.TokRange) ExprVal {
    return evalExprRange(ctx, env, range, false) catch .{ .val = iv.AbsVal.TOP, .span = .{ .start = 0, .end = 0 }, .complete = false };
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
        _ = try evalExprRange(ctx, env, .{ .start = r.start, .end = cmp.idx }, true);
        _ = try evalExprRange(ctx, env, .{ .start = cmp.idx + 1, .end = r.end }, true);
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

fn evalBitOr(ctx: anytype, env: *const Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!ExprVal {
    const tags = ctx.tokens.items(.tag);
    var lhs = try evalBitXor(ctx, env, pos, limit, emit_checks);
    while (true) {
        pos.* = ts.skipComments(tags, pos.*, limit);
        if (pos.* >= limit or tags[pos.*] != .pipe or ts.isAdjacentPair(ctx.tokens, pos.*, limit, .pipe)) break;
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        const rhs = try evalBitXor(ctx, env, pos, limit, emit_checks);
        lhs = typed.bitExpr(.@"or", lhs, rhs);
    }
    return lhs;
}

fn evalBitXor(ctx: anytype, env: *const Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!ExprVal {
    const tags = ctx.tokens.items(.tag);
    var lhs = try evalBitAnd(ctx, env, pos, limit, emit_checks);
    while (true) {
        pos.* = ts.skipComments(tags, pos.*, limit);
        if (pos.* >= limit or tags[pos.*] != .caret) break;
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        const rhs = try evalBitAnd(ctx, env, pos, limit, emit_checks);
        lhs = typed.bitExpr(.xor, lhs, rhs);
    }
    return lhs;
}

fn evalBitAnd(ctx: anytype, env: *const Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!ExprVal {
    const tags = ctx.tokens.items(.tag);
    var lhs = try evalShift(ctx, env, pos, limit, emit_checks);
    while (true) {
        pos.* = ts.skipComments(tags, pos.*, limit);
        if (pos.* >= limit or tags[pos.*] != .amp or ts.isAdjacentPair(ctx.tokens, pos.*, limit, .amp)) break;
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        const rhs = try evalShift(ctx, env, pos, limit, emit_checks);
        lhs = typed.bitExpr(.@"and", lhs, rhs);
    }
    return lhs;
}

fn evalShift(ctx: anytype, env: *const Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!ExprVal {
    const tags = ctx.tokens.items(.tag);
    var lhs = try evalAddSub(ctx, env, pos, limit, emit_checks);
    while (true) {
        pos.* = ts.skipComments(tags, pos.*, limit);
        const is_shl = ts.isShiftLeft(ctx.tokens, pos.*, limit);
        const is_shr = ts.isShiftRight(ctx.tokens, pos.*, limit);
        if (!is_shl and !is_shr) break;
        pos.* = ts.skipComments(tags, pos.* + 2, limit);
        const rhs = try evalAddSub(ctx, env, pos, limit, emit_checks);
        lhs = typed.bitExpr(if (is_shl) .shl else .shr, lhs, rhs);
    }
    return lhs;
}

fn evalAddSub(ctx: anytype, env: *const Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!ExprVal {
    const tags = ctx.tokens.items(.tag);
    var lhs = try evalMulDiv(ctx, env, pos, limit, emit_checks);
    while (true) {
        pos.* = ts.skipComments(tags, pos.*, limit);
        if (pos.* >= limit or (tags[pos.*] != .plus and tags[pos.*] != .minus)) break;
        if (ts.prevNonComment(tags, pos.*, 0)) |prev| {
            if (lexer.hasNewlineBetween(ctx.source, ctx.tokens, prev, pos.*)) break;
        }
        const is_add = tags[pos.*] == .plus;
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        const rhs = try evalMulDiv(ctx, env, pos, limit, emit_checks);
        const is_flt = lhs.is_float or rhs.is_float;
        const val = if (is_flt) iv.AbsVal.TOP else if (is_add) lhs.val.add(rhs.val) else lhs.val.sub(rhs.val);
        lhs = .{ .val = val, .span = .{ .start = lhs.span.start, .end = rhs.span.end }, .is_float = is_flt, .int_ty = typed.resultType(lhs, rhs), .complete = lhs.complete and rhs.complete };
    }
    return lhs;
}

fn evalMulDiv(ctx: anytype, env: *const Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!ExprVal {
    const tags = ctx.tokens.items(.tag);
    var lhs = try evalUnary(ctx, env, pos, limit, emit_checks);
    while (true) {
        pos.* = ts.skipComments(tags, pos.*, limit);
        if (pos.* >= limit) break;
        const is_star = tags[pos.*] == .star;
        const is_slash = tags[pos.*] == .slash;
        const is_mod = ts.isModTok(ctx.source, ctx.tokens, pos.*, limit);
        if (!is_star and !is_slash and !is_mod) break;
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        const rhs = try evalUnary(ctx, env, pos, limit, emit_checks);
        const sp: Span = .{ .start = lhs.span.start, .end = rhs.span.end };
        const is_flt = lhs.is_float or rhs.is_float;
        const val = if (is_flt)
            (if (is_star) typed.floatMul(lhs, rhs) else iv.AbsVal.TOP)
        else if (is_star)
            lhs.val.mul(rhs.val)
        else
            try ctx.evalDivRem(lhs.val, rhs.val, rhs.is_literal_zero, sp, is_mod, emit_checks);
        lhs = .{ .val = val, .span = sp, .is_float = is_flt, .int_ty = typed.resultType(lhs, rhs), .complete = lhs.complete and rhs.complete };
    }
    return lhs;
}

fn floatOrUnknown(text: []const u8, negate: bool, span: Span) ExprVal {
    if (std.mem.indexOfAny(u8, text, ".eE") == null) return .{ .val = iv.AbsVal.TOP, .span = span };
    return .{ .val = typed.floatLiteral(text, negate), .span = span, .is_float = true };
}

fn evalUnary(ctx: anytype, env: *const Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!ExprVal {
    const tags = ctx.tokens.items(.tag);
    pos.* = ts.skipComments(tags, pos.*, limit);
    if (pos.* < limit and tags[pos.*] == .minus) {
        const st = ctx.tokens.items(.start)[pos.*];
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        if (pos.* < limit and tags[pos.*] == .number) {
            const nt = pos.*;
            const nsp = ts.spanOfTok(ctx.source, ctx.tokens, nt);
            const ntxt = lexer.sliceOf(ctx.source, ctx.tokens, nt);
            pos.* = ts.skipComments(tags, nt + 1, limit);
            const v = ts.parseIntLiteral(ntxt, true) orelse
                return floatOrUnknown(ntxt, true, .{ .start = st, .end = nsp.end });
            return .{ .val = iv.AbsVal.constVal(v), .span = .{ .start = st, .end = nsp.end }, .is_literal_zero = (v == 0) };
        }
        const inner = try evalUnary(ctx, env, pos, limit, emit_checks);
        return .{ .val = if (inner.is_float) iv.AbsVal.TOP else inner.val.neg(), .span = .{ .start = st, .end = inner.span.end }, .is_float = inner.is_float, .int_ty = inner.int_ty, .complete = inner.complete };
    }
    if (pos.* < limit and tags[pos.*] == .plus) {
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        return evalUnary(ctx, env, pos, limit, emit_checks);
    }
    return evalPrimary(ctx, env, pos, limit, emit_checks);
}

fn evalPrimary(ctx: anytype, env: *const Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!ExprVal {
    const tags = ctx.tokens.items(.tag);
    pos.* = ts.skipComments(tags, pos.*, limit);
    if (pos.* >= limit) return .{ .val = iv.AbsVal.TOP, .span = .{ .start = 0, .end = 0 }, .complete = false };
    const idx = pos.*;
    const sp = ts.spanOfTok(ctx.source, ctx.tokens, idx);
    switch (tags[idx]) {
        .number => {
            const ntxt = lexer.sliceOf(ctx.source, ctx.tokens, idx);
            pos.* = ts.skipComments(tags, idx + 1, limit);
            const v = ts.parseIntLiteral(ntxt, false) orelse
                return floatOrUnknown(ntxt, false, sp);
            return .{ .val = iv.AbsVal.constVal(v), .span = sp, .is_literal_zero = (v == 0) };
        },
        .l_paren => {
            pos.* = ts.skipComments(tags, idx + 1, limit);
            var inner = try evalExprCursor(ctx, env, pos, limit, emit_checks);
            pos.* = ts.skipComments(tags, pos.*, limit);
            if (pos.* < limit and tags[pos.*] == .r_paren) {
                inner.span = .{ .start = sp.start, .end = ts.spanOfTok(ctx.source, ctx.tokens, pos.*).end };
                pos.* = ts.skipComments(tags, pos.* + 1, limit);
            }
            return inner;
        },
        .ident => {
            const name = lexer.sliceOf(ctx.source, ctx.tokens, idx);
            pos.* = ts.skipComments(tags, idx + 1, limit);
            if (pos.* < limit and tags[pos.*] == .l_paren and !lexer.hasNewlineBetween(ctx.source, ctx.tokens, idx, pos.*)) {
                return evalCall(ctx, env, name, sp.start, pos, limit, emit_checks);
            }
            if (pos.* < limit and tags[pos.*] == .dot) {
                const f_idx = ts.skipComments(tags, pos.* + 1, limit);
                if (f_idx < limit and tu.isWordTag(tags[f_idx])) {
                    const col_name = lexer.sliceOf(ctx.source, ctx.tokens, f_idx);
                    const col_sp = ts.spanOfTok(ctx.source, ctx.tokens, f_idx);
                    pos.* = ts.skipComments(tags, f_idx + 1, limit);
                    const tbl = ctx.act.findTableParam(name);
                    const col = if (tbl) |t| t.findColumn(col_name) else null;
                    if (pos.* < limit and tags[pos.*] == .l_bracket) {
                        const lb = pos.*;
                        const rb = ts.findMatchingBracket(tags, lb, limit) orelse limit;
                        const idx_ev = try evalExprRange(ctx, env, .{ .start = lb + 1, .end = rb }, emit_checks);
                        var end_b = if (rb < limit) ts.spanOfTok(ctx.source, ctx.tokens, rb).end else idx_ev.span.end;
                        pos.* = ts.skipComments(tags, if (rb < limit) rb + 1 else limit, limit);
                        if (aw.skipVecField(tags, pos.*, limit)) |vf| {
                            end_b = ts.spanOfTok(ctx.source, ctx.tokens, vf).end;
                            pos.* = ts.skipComments(tags, vf + 1, limit);
                        }
                        if (emit_checks and !idx_ev.val.isBottom()) {
                            try ctx.checkBounds(if (tbl) |t| t.name else name, col_name, aw.colCapacity(tbl, col), idx_ev.val.iv, idx_ev.span);
                        }
                        const elem_val = if (aw.colIntType(col)) |et| iv.AbsVal.fromInterval(et.range()) else iv.AbsVal.TOP;
                        return .{ .val = elem_val, .span = .{ .start = sp.start, .end = end_b }, .is_float = aw.colIsFloat(col), .int_ty = aw.colIntType(col) };
                    }
                    var end_b = col_sp.end;
                    const is_flt = aw.colIsFloat(col);
                    if (is_flt) if (aw.skipVecField(tags, pos.*, limit)) |vf| {
                        end_b = ts.spanOfTok(ctx.source, ctx.tokens, vf).end;
                        pos.* = ts.skipComments(tags, vf + 1, limit);
                    };
                    const fkey = ctx.source[sp.start..col_sp.end];
                    const v = if (ctx.act.findVar(fkey)) |vid|
                        env.vars[vid]
                    else if (aw.colIntType(col)) |et|
                        iv.AbsVal.fromInterval(et.range())
                    else if (col == null and tbl != null)
                        (aw.tableMetaVal(tbl.?, col_name) orelse iv.AbsVal.TOP)
                    else
                        iv.AbsVal.TOP;
                    return .{ .val = v, .span = .{ .start = sp.start, .end = end_b }, .is_float = is_flt, .int_ty = aw.colIntType(col) };
                }
            }
            if (ctx.act.findVar(name)) |vid| return .{ .val = env.vars[vid], .span = sp, .is_float = env.isFloat(vid), .int_ty = env.int_tys[vid] };
            return .{ .val = iv.AbsVal.TOP, .span = sp };
        },
        else => {
            if (tags[idx] != .eof) pos.* = ts.skipComments(tags, idx + 1, limit);
            return .{ .val = iv.AbsVal.TOP, .span = sp, .complete = false };
        },
    }
}

fn evalCall(ctx: anytype, env: *const Env, name: []const u8, start_byte: u32, pos: *usize, limit: usize, emit_checks: bool) anyerror!ExprVal {
    const tags = ctx.tokens.items(.tag);
    pos.* = ts.skipComments(tags, pos.* + 1, limit);
    var args: [4]ExprVal = undefined;
    var argc: usize = 0;
    while (pos.* < limit and tags[pos.*] != .r_paren and tags[pos.*] != .eof) {
        const before = pos.*;
        const a = try evalExprCursor(ctx, env, pos, limit, emit_checks);
        if (argc < args.len) {
            args[argc] = a;
            argc += 1;
        }
        pos.* = ts.skipComments(tags, pos.*, limit);
        if (pos.* < limit and tags[pos.*] == .comma) {
            pos.* = ts.skipComments(tags, pos.* + 1, limit);
        } else if (pos.* == before) {
            pos.* += 1;
            break;
        } else break;
    }
    const end_b = if (pos.* < limit and tags[pos.*] == .r_paren) blk: {
        const e = ts.spanOfTok(ctx.source, ctx.tokens, pos.*).end;
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        break :blk e;
    } else ts.spanOfTok(ctx.source, ctx.tokens, @min(pos.*, limit -| 1)).end;
    const sp: Span = .{ .start = start_byte, .end = end_b };

    if (typed.evalBuiltin(name, args[0..argc], sp)) |builtin| return builtin;
    if (std.mem.eql(u8, name, "clamp") and argc == 3) {
        const flt = args[0].is_float or args[1].is_float or args[2].is_float;
        return .{ .val = if (flt) iv.AbsVal.TOP else args[0].val.clamp(args[1].val, args[2].val), .span = sp, .is_float = flt, .int_ty = typed.resultType(args[0], args[1]) };
    }
    if (std.mem.eql(u8, name, "min") and argc == 2) {
        const flt = args[0].is_float or args[1].is_float;
        return .{ .val = if (flt) iv.AbsVal.TOP else args[0].val.min(args[1].val), .span = sp, .is_float = flt, .int_ty = typed.resultType(args[0], args[1]) };
    }
    if (std.mem.eql(u8, name, "max") and argc == 2) {
        const flt = args[0].is_float or args[1].is_float;
        return .{ .val = if (flt) iv.AbsVal.TOP else args[0].val.max(args[1].val), .span = sp, .is_float = flt, .int_ty = typed.resultType(args[0], args[1]) };
    }
    if (std.mem.eql(u8, name, "abs") and argc == 1) {
        return .{ .val = if (args[0].is_float) iv.AbsVal.TOP else args[0].val.abs(), .span = sp, .is_float = args[0].is_float, .int_ty = args[0].int_ty };
    }
    if (std.mem.eql(u8, name, "rem") and argc == 2) {
        return .{ .val = try ctx.evalDivRem(args[0].val, args[1].val, args[1].is_literal_zero, sp, true, emit_checks), .span = sp, .int_ty = typed.resultType(args[0], args[1]) };
    }
    if (aw.isFloatBuiltinCall(name)) return .{ .val = iv.AbsVal.TOP, .span = sp, .is_float = true };
    if (argc == 1) if (iv.IntType.fromSlice(name)) |ty| {
        const fits = !args[0].is_float and !args[0].val.isBottom() and args[0].val.iv.isSubsetOf(ty.range());
        if (fits and emit_checks) ctx.proof.overflow_checks_eliminated += 1;
        return typed.evalCast(ty, args[0], sp);
    };
    if (aw.findActionRetType(ctx.source, ctx.act.unit, name)) |rt| {
        if (aw.isFloatTypeName(rt)) return .{ .val = iv.AbsVal.TOP, .span = sp, .is_float = true };
        if (iv.IntType.fromSlice(rt)) |it| return .{ .val = iv.AbsVal.fromInterval(it.range()), .span = sp, .int_ty = it };
    }
    return .{ .val = iv.AbsVal.TOP, .span = sp };
}
