//! Direct recursive-descent abstract expression evaluator over `hull_syntax`
//! tokens and `hull_ir` schemas. Zero intermediate AST allocations, zero I/O.
//! Condition checking & refinement live in `cond_refine.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");
const iv = @import("interval.zig");
const aw = @import("ast_walk.zig");
const typed = @import("typed_ops.zig");
const cr = @import("cond_refine.zig");
const ts = aw.ts;

const lexer = syntax.lexer;
const tu = slab_ir.tok_util;
const Span = aw.Span;
const Env = aw.Env;
const ExprVal = aw.ExprVal;

pub const backPropagate = cr.backPropagate;
pub const checkCondExprs = cr.checkCondExprs;
pub const mayHold = cr.mayHold;
pub const refineCond = cr.refineCond;
pub const refineContract = cr.refineContract;

pub fn evalExprRange(ctx: anytype, env: *const Env, range: aw.TokRange, emit_checks: bool) anyerror!ExprVal {
    const tags = ctx.tokens.items(.tag);
    const r = ts.trimRange(tags, range);
    if (!env.reachable) return .{ .val = iv.AbsVal.BOTTOM, .span = ts.spanOfRange(ctx.source, ctx.tokens, r) };
    if (r.isEmpty()) return .{ .val = iv.AbsVal.TOP, .span = .{ .start = 0, .end = 0 }, .complete = false };
    if (cr.hasTopLevelBoolOp(ctx.tokens, r)) {
        if (emit_checks) try cr.checkCondExprs(ctx, env, r);
        return .{ .val = iv.AbsVal.TOP, .span = ts.spanOfRange(ctx.source, ctx.tokens, r), .complete = false };
    }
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
        const is_v3u = !is_flt and (lhs.is_vec3u or rhs.is_vec3u);
        const val = if (is_flt or is_v3u) iv.AbsVal.TOP else if (is_add) lhs.val.add(rhs.val) else lhs.val.sub(rhs.val);
        lhs = .{ .val = val, .span = .{ .start = lhs.span.start, .end = rhs.span.end }, .is_float = is_flt, .is_vec3u = is_v3u, .int_ty = if (is_flt or is_v3u) null else typed.resultType(lhs, rhs), .complete = lhs.complete and rhs.complete };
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
        const is_v3u = !is_flt and (lhs.is_vec3u or rhs.is_vec3u);
        const res_ty = if (is_flt or is_v3u) null else typed.resultType(lhs, rhs);
        var val = if (is_flt)
            (if (is_star) typed.floatMul(lhs, rhs) else iv.AbsVal.TOP)
        else if (is_star)
            lhs.val.mul(rhs.val)
        else
            try ctx.evalDivRem(lhs.val, rhs.val, rhs.is_literal_zero, sp, is_mod, res_ty, emit_checks);
        if (is_v3u) val = iv.AbsVal.TOP;
        lhs = .{ .val = val, .span = sp, .is_float = is_flt, .is_vec3u = is_v3u, .int_ty = res_ty, .complete = lhs.complete and rhs.complete };
    }
    return lhs;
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
                return typed.floatOrUnknown(ntxt, true, .{ .start = st, .end = nsp.end });
            return .{ .val = iv.AbsVal.constVal(v), .span = .{ .start = st, .end = nsp.end }, .is_literal_zero = (v == 0), .int_ty = ts.intLiteralSuffixType(ntxt) };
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
    var base = try evalAtom(ctx, env, pos, limit, emit_checks);
    return applyPostfix(ctx, env, &base, pos, limit, emit_checks);
}

fn applyPostfix(ctx: anytype, env: *const Env, base: *ExprVal, pos: *usize, limit: usize, emit_checks: bool) anyerror!ExprVal {
    const tags = ctx.tokens.items(.tag);
    while (true) {
        pos.* = ts.skipComments(tags, pos.*, limit);
        if (pos.* >= limit) break;
        if (ts.prevNonComment(tags, pos.*, 0)) |prev| {
            if (lexer.hasNewlineBetween(ctx.source, ctx.tokens, prev, pos.*)) break;
        }
        if (tags[pos.*] == .dot) {
            const f_idx = ts.skipComments(tags, pos.* + 1, limit);
            if (f_idx >= limit or !tu.isWordTag(tags[f_idx])) break;
            const fname = lexer.sliceOf(ctx.source, ctx.tokens, f_idx);
            base.span.end = ts.spanOfTok(ctx.source, ctx.tokens, f_idx).end;
            pos.* = ts.skipComments(tags, f_idx + 1, limit);
            const u32_comp = base.is_vec3u and aw.isVec3uComponent(fname) != null;
            const keep_v3u = base.is_vec3u and fname.len == 3 and aw.isMultiCharVecSwizzle(fname);
            base.is_float = !base.is_vec3u and (base.is_float or aw.isMultiCharVecSwizzle(fname));
            base.is_vec3u = keep_v3u;
            base.vec3u_var = null;
            base.val = if (u32_comp) iv.AbsVal.fromInterval(iv.IntType.u32.range()) else iv.AbsVal.TOP;
            base.int_ty = if (u32_comp) .u32 else null;
            base.is_literal_zero = false;
            continue;
        }
        if (tags[pos.*] == .l_bracket and (base.is_float or base.is_vec3u)) {
            const lb = pos.*;
            const rb = ts.findMatchingBracket(tags, lb, limit) orelse break;
            const idx_ev = try evalExprRange(ctx, env, .{ .start = lb + 1, .end = rb }, emit_checks);
            base.span.end = ts.spanOfTok(ctx.source, ctx.tokens, rb).end;
            pos.* = ts.skipComments(tags, rb + 1, limit);
            const was_v3u = base.is_vec3u;
            base.val = if (was_v3u) try typed.evalVec3uIndex(ctx, env, base, idx_ev, emit_checks) else iv.AbsVal.TOP;
            base.is_vec3u = false;
            base.vec3u_var = null;
            base.int_ty = if (was_v3u) .u32 else null;
            base.is_literal_zero = false;
            continue;
        }
        if (tags[pos.*] == .ident and std.mem.eql(u8, lexer.sliceOf(ctx.source, ctx.tokens, pos.*), "as")) {
            const ty_idx = ts.skipComments(tags, pos.* + 1, limit);
            if (ty_idx >= limit or !tu.isWordTag(tags[ty_idx])) break;
            const ty_name = lexer.sliceOf(ctx.source, ctx.tokens, ty_idx);
            const sp: Span = .{ .start = base.span.start, .end = ts.spanOfTok(ctx.source, ctx.tokens, ty_idx).end };
            if (aw.isFloatTypeName(ty_name)) {
                pos.* = ts.skipComments(tags, ty_idx + 1, limit);
                base.* = .{ .val = iv.AbsVal.TOP, .span = sp, .is_float = true, .complete = base.complete };
                continue;
            }
            if (iv.IntType.fromSlice(ty_name)) |it| {
                pos.* = ts.skipComments(tags, ty_idx + 1, limit);
                const fits = !base.is_float and !base.val.isBottom() and base.val.iv.isSubsetOf(it.range());
                if (fits and emit_checks) ctx.proof.overflow_checks_eliminated += 1;
                base.* = typed.evalCast(it, base.*, sp);
                continue;
            }
        }
        break;
    }
    return base.*;
}

fn evalAtom(ctx: anytype, env: *const Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!ExprVal {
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
                return typed.floatOrUnknown(ntxt, false, sp);
            return .{ .val = iv.AbsVal.constVal(v), .span = sp, .is_literal_zero = (v == 0), .int_ty = ts.intLiteralSuffixType(ntxt) };
        },
        .l_paren => {
            if (tu.findMatchingParen(tags, idx, limit)) |rp| {
                pos.* = ts.skipComments(tags, rp + 1, limit);
                var inner = try evalExprRange(ctx, env, .{ .start = idx + 1, .end = rp }, emit_checks);
                inner.span = .{ .start = sp.start, .end = ts.spanOfTok(ctx.source, ctx.tokens, rp).end };
                return inner;
            }
            pos.* = ts.skipComments(tags, idx + 1, limit);
            return evalExprCursor(ctx, env, pos, limit, emit_checks);
        },
        .kw_if => return evalIfExpr(ctx, env, pos, limit, emit_checks),
        else => {
            if (!syntax.isContextualIdent(tags[idx])) {
                if (tags[idx] != .eof) pos.* = ts.skipComments(tags, idx + 1, limit);
                return .{ .val = iv.AbsVal.TOP, .span = sp, .complete = false };
            }
            const name = lexer.sliceOf(ctx.source, ctx.tokens, idx);
            pos.* = ts.skipComments(tags, idx + 1, limit);
            if (pos.* < limit and tags[pos.*] == .l_paren and !lexer.hasNewlineBetween(ctx.source, ctx.tokens, idx, pos.*)) {
                return evalCall(ctx, env, name, sp.start, pos, limit, emit_checks);
            }
            if (pos.* < limit and tags[pos.*] == .dot) {
                if (ctx.act.findTableParam(name)) |tbl| {
                    return evalTableAccess(ctx, env, name, tbl, sp.start, pos, limit, emit_checks);
                }
                const f_idx = ts.skipComments(tags, pos.* + 1, limit);
                if (f_idx < limit and tu.isWordTag(tags[f_idx])) {
                    const fname = lexer.sliceOf(ctx.source, ctx.tokens, f_idx);
                    const fsp = ts.spanOfTok(ctx.source, ctx.tokens, f_idx);
                    if (ctx.act.findStructParam(name)) |sdi| {
                        pos.* = ts.skipComments(tags, f_idx + 1, limit);
                        if (aw.findVaryingFieldType(ctx.source, ctx.act.unit, sdi, fname)) |ft| {
                            if (aw.isFloatTypeName(ft)) return .{ .val = iv.AbsVal.TOP, .span = .{ .start = sp.start, .end = fsp.end }, .is_float = true };
                            if (std.mem.eql(u8, ft, "Vec3u")) return .{ .val = iv.AbsVal.TOP, .span = .{ .start = sp.start, .end = fsp.end }, .is_vec3u = true };
                            if (iv.IntType.fromSlice(ft)) |it| return .{ .val = iv.AbsVal.fromInterval(it.range()), .span = .{ .start = sp.start, .end = fsp.end }, .int_ty = it };
                        }
                        return .{ .val = iv.AbsVal.TOP, .span = .{ .start = sp.start, .end = fsp.end } };
                    }
                    if (ctx.act.findVar(name)) |pvid| if (env.isVec3uParam(pvid)) {
                        if (ctx.act.findVar(ctx.source[sp.start..fsp.end])) |fvid| {
                            pos.* = ts.skipComments(tags, f_idx + 1, limit);
                            return .{ .val = env.vars[fvid], .span = .{ .start = sp.start, .end = fsp.end }, .int_ty = env.int_tys[fvid] orelse .u32 };
                        }
                    };
                }
            }
            if (ctx.act.findVar(name)) |vid| return .{ .val = env.vars[vid], .span = sp, .is_float = env.isFloat(vid), .is_vec3u = env.isVec3u(vid), .vec3u_var = if (env.isVec3u(vid)) vid else null, .int_ty = env.int_tys[vid] };
            return .{ .val = iv.AbsVal.TOP, .span = sp };
        },
    }
}

fn evalTableAccess(ctx: anytype, env: *const Env, name: []const u8, tbl: *const slab_ir.schema.SlabTable, start_b: u32, pos: *usize, limit: usize, emit_checks: bool) anyerror!ExprVal {
    const tags = ctx.tokens.items(.tag);
    const f_idx = ts.skipComments(tags, pos.* + 1, limit);
    if (f_idx >= limit or !tu.isWordTag(tags[f_idx])) return .{ .val = iv.AbsVal.TOP, .span = .{ .start = start_b, .end = start_b } };
    const col_name = lexer.sliceOf(ctx.source, ctx.tokens, f_idx);
    const col_sp = ts.spanOfTok(ctx.source, ctx.tokens, f_idx);
    pos.* = ts.skipComments(tags, f_idx + 1, limit);
    const col = tbl.findColumn(col_name);
    if (pos.* < limit and tags[pos.*] == .l_bracket) {
        const lb = pos.*;
        const rb = ts.findMatchingBracket(tags, lb, limit) orelse limit;
        const idx_ev = try evalExprRange(ctx, env, .{ .start = lb + 1, .end = rb }, emit_checks);
        const end_b = if (rb < limit) ts.spanOfTok(ctx.source, ctx.tokens, rb).end else idx_ev.span.end;
        pos.* = ts.skipComments(tags, if (rb < limit) rb + 1 else limit, limit);
        if (emit_checks and !idx_ev.val.isBottom()) {
            try ctx.checkBounds(tbl.name, col_name, aw.colCapacity(tbl, col), idx_ev.val.iv, idx_ev.span);
        }
        const elem_val = if (aw.colIntType(col)) |et| iv.AbsVal.fromInterval(et.range()) else iv.AbsVal.TOP;
        return .{ .val = elem_val, .span = .{ .start = start_b, .end = end_b }, .is_float = aw.colIsFloat(col), .int_ty = aw.colIntType(col) };
    }
    _ = name;
    const fkey = ctx.source[start_b..col_sp.end];
    const v = if (ctx.act.findVar(fkey)) |vid|
        env.vars[vid]
    else if (aw.colIntType(col)) |et|
        iv.AbsVal.fromInterval(et.range())
    else if (col == null)
        (aw.tableMetaVal(tbl, col_name) orelse iv.AbsVal.TOP)
    else
        iv.AbsVal.TOP;
    return .{ .val = v, .span = .{ .start = start_b, .end = col_sp.end }, .is_float = aw.colIsFloat(col), .int_ty = aw.colIntType(col) };
}

fn evalIfExpr(ctx: anytype, env: *const Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!ExprVal {
    const tags = ctx.tokens.items(.tag);
    const start_b = ctx.tokens.items(.start)[pos.*];
    pos.* = ts.skipComments(tags, pos.* + 1, limit);
    const lb = ts.findBraceAtDepth0(tags, pos.*, limit) orelse { pos.* = limit; return .{ .val = iv.AbsVal.TOP, .span = .{ .start = start_b, .end = start_b }, .complete = false }; };
    const rb = tu.findMatchingBrace(tags, lb, limit) orelse { pos.* = limit; return .{ .val = iv.AbsVal.TOP, .span = .{ .start = start_b, .end = start_b }, .complete = false }; };
    const cond_r = ts.trimRange(tags, .{ .start = pos.*, .end = lb });
    pos.* = ts.skipComments(tags, rb + 1, limit);
    if (emit_checks and env.reachable) try cr.checkCondExprs(ctx, env, cond_r);
    var then_env: Env = undefined;
    then_env.copyFrom(env);
    cr.refineCond(ctx, &then_env, cond_r, true);
    const then_ev = try evalExprRange(ctx, &then_env, .{ .start = lb + 1, .end = rb }, emit_checks);
    var end_b = ts.spanOfTok(ctx.source, ctx.tokens, rb).end;
    if (pos.* < limit and tags[pos.*] == .kw_else) {
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        var else_env: Env = undefined;
        else_env.copyFrom(env);
        cr.refineCond(ctx, &else_env, cond_r, false);
        var else_ev: ExprVal = .{ .val = iv.AbsVal.TOP, .span = .{ .start = end_b, .end = end_b }, .complete = false };
        if (pos.* < limit and tags[pos.*] == .kw_if) {
            else_ev = try evalIfExpr(ctx, &else_env, pos, limit, emit_checks);
            end_b = else_ev.span.end;
        } else if (pos.* < limit and tags[pos.*] == .l_brace) {
            const erb = tu.findMatchingBrace(tags, pos.*, limit) orelse limit;
            else_ev = try evalExprRange(ctx, &else_env, .{ .start = pos.* + 1, .end = erb }, emit_checks);
            end_b = if (erb < limit) ts.spanOfTok(ctx.source, ctx.tokens, erb).end else else_ev.span.end;
            pos.* = ts.skipComments(tags, if (erb < limit) erb + 1 else limit, limit);
        }
        const is_flt = then_ev.is_float or else_ev.is_float;
        const is_v3u = then_ev.is_vec3u or else_ev.is_vec3u;
        const v3u_var: ?aw.VarId = if (is_v3u and then_ev.vec3u_var != null and then_ev.vec3u_var == else_ev.vec3u_var) then_ev.vec3u_var else null;
        const val = if (is_flt or is_v3u) iv.AbsVal.TOP else then_ev.val.join(else_ev.val);
        return .{ .val = val, .span = .{ .start = start_b, .end = end_b }, .is_float = is_flt, .is_vec3u = is_v3u, .vec3u_var = v3u_var, .int_ty = if (is_flt or is_v3u) null else typed.resultType(then_ev, else_ev), .complete = then_ev.complete and else_ev.complete };
    }
    return .{ .val = then_ev.val, .span = .{ .start = start_b, .end = end_b }, .is_float = then_ev.is_float, .is_vec3u = then_ev.is_vec3u, .vec3u_var = then_ev.vec3u_var, .int_ty = then_ev.int_ty, .complete = then_ev.complete };
}

fn evalCall(ctx: anytype, env: *const Env, name: []const u8, start_byte: u32, pos: *usize, limit: usize, emit_checks: bool) anyerror!ExprVal {
    const tags = ctx.tokens.items(.tag);
    const lp = pos.*;
    const rp_opt = tu.findMatchingParen(tags, lp, limit);
    const arg_end = rp_opt orelse limit;
    var cur = ts.skipComments(tags, lp + 1, arg_end);
    var args: [4]ExprVal = undefined;
    var argc: usize = 0;
    while (cur < arg_end and tags[cur] != .eof) {
        const comma = ts.findTopLevelTag(tags, .{ .start = cur, .end = arg_end }, .comma) orelse arg_end;
        const arg_r = ts.trimRange(tags, .{ .start = cur, .end = comma });
        if (!arg_r.isEmpty()) {
            const a = try evalExprRange(ctx, env, arg_r, emit_checks);
            if (argc < args.len) {
                args[argc] = a;
                argc += 1;
            }
        }
        cur = if (comma < arg_end) ts.skipComments(tags, comma + 1, arg_end) else arg_end;
    }
    const end_b = if (rp_opt) |rp| blk: {
        const e = ts.spanOfTok(ctx.source, ctx.tokens, rp).end;
        pos.* = ts.skipComments(tags, rp + 1, limit);
        break :blk e;
    } else blk: {
        pos.* = arg_end;
        break :blk ts.spanOfTok(ctx.source, ctx.tokens, @min(arg_end, limit -| 1)).end;
    };
    const sp: Span = .{ .start = start_byte, .end = end_b };

    if (typed.evalBuiltin(name, args[0..argc], sp)) |builtin| return builtin;
    if (std.mem.eql(u8, name, "clamp") and argc == 3) return typed.evalMinMaxClamp(args[0..3], sp, .clamp);
    if (std.mem.eql(u8, name, "min") and argc == 2) return typed.evalMinMaxClamp(args[0..2], sp, .min);
    if (std.mem.eql(u8, name, "max") and argc == 2) return typed.evalMinMaxClamp(args[0..2], sp, .max);
    if (std.mem.eql(u8, name, "select") and argc == 3) return typed.evalMinMaxClamp(args[0..2], sp, .select);
    if (std.mem.eql(u8, name, "abs") and argc == 1) {
        return .{ .val = if (args[0].is_float) iv.AbsVal.TOP else args[0].val.abs(), .span = sp, .is_float = args[0].is_float, .int_ty = if (args[0].is_float) null else args[0].int_ty };
    }
    // Resolve user-declared `action`/`fn` before non-reserved builtins (`rem`, `step`, `length`, ...).
    switch (aw.lookupActionRetType(ctx.source, ctx.act.unit, name)) {
        .typed => |rt| {
            if (aw.isFloatTypeName(rt)) return .{ .val = iv.AbsVal.TOP, .span = sp, .is_float = true };
            if (std.mem.eql(u8, rt, "Vec3u")) return .{ .val = iv.AbsVal.TOP, .span = sp, .is_vec3u = true };
            if (iv.IntType.fromSlice(rt)) |it| return .{ .val = iv.AbsVal.fromInterval(it.range()), .span = sp, .int_ty = it };
            return .{ .val = iv.AbsVal.TOP, .span = sp };
        },
        .untyped => return .{ .val = iv.AbsVal.TOP, .span = sp },
        .not_found => {},
    }
    if (std.mem.eql(u8, name, "rem") and argc == 2) {
        const flt = args[0].is_float or args[1].is_float;
        if (flt) return .{ .val = iv.AbsVal.TOP, .span = sp, .is_float = true };
        const res_ty = typed.resultType(args[0], args[1]);
        return .{ .val = try ctx.evalDivRem(args[0].val, args[1].val, args[1].is_literal_zero, sp, true, res_ty, emit_checks), .span = sp, .int_ty = res_ty };
    }
    if (std.mem.eql(u8, name, "Vec3u")) return .{ .val = iv.AbsVal.TOP, .span = sp, .is_vec3u = true };
    if (aw.isFloatBuiltinCall(name)) return .{ .val = iv.AbsVal.TOP, .span = sp, .is_float = true };
    if (argc == 1) if (iv.IntType.fromSlice(name)) |ty| {
        const fits = !args[0].is_float and !args[0].val.isBottom() and args[0].val.iv.isSubsetOf(ty.range());
        if (fits and emit_checks) ctx.proof.overflow_checks_eliminated += 1;
        return typed.evalCast(ty, args[0], sp);
    };
    return .{ .val = iv.AbsVal.TOP, .span = sp };
}
