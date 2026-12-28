//! Pure Layer 1 expression write-injectivity evaluator for `race_check.zig`.
//! Evaluates `Dep` over Hull expressions (including boolean/comparison ops, inline `if`
//! expressions, `as` casts, `atomic_add` single/keyed counters, calls, and table accesses)
//! and extracts single-lane fixed-axis guards (`if gid == 0`). Zero allocations, zero I/O.

const std = @import("std");
const syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");
const aw = @import("ast_walk.zig");
const rd = @import("race_dep.zig");

const lexer = syntax.lexer;
const tu = slab_ir.tok_util;
const ts = aw.ts;
const Dep = rd.Dep;

pub fn evalDep(ctx: anytype, range: aw.TokRange) Dep {
    const tags = ctx.tokens.items(.tag);
    const r = ts.stripOuterParens(tags, range);
    if (r.isEmpty()) return Dep.INV;
    var scan_r = r;
    if (tags[r.start] == .kw_if) {
        const if_end = findIfExprEnd(tags, r) orelse return Dep.COLLAPSED;
        const tail = ts.skipComments(tags, if_end, r.end);
        if (tail == r.end) return evalIfExprDep(ctx, r);
        scan_r = .{ .start = tail, .end = r.end };
    }
    if (ts.findTopLevelTag(tags, scan_r, .kw_or)) |k| {
        const ld = evalDep(ctx, .{ .start = r.start, .end = k });
        const rd_v = evalDep(ctx, .{ .start = k + 1, .end = r.end });
        return combineBoolDep(ld, rd_v);
    }
    if (ts.findTopLevelTag(tags, scan_r, .kw_and)) |k| {
        const ld = evalDep(ctx, .{ .start = r.start, .end = k });
        const rd_v = evalDep(ctx, .{ .start = k + 1, .end = r.end });
        return combineBoolDep(ld, rd_v);
    }
    if (tags[r.start] == .kw_not) {
        const inner = evalDep(ctx, .{ .start = r.start + 1, .end = r.end });
        return if (inner.isInvariant()) Dep.INV else if (inner.isLaneUniform()) .{ .loop_var = true } else Dep.COLLAPSED;
    }
    if (ts.findTopLevelCmp(ctx.tokens, scan_r)) |cmp| {
        const ld = evalDep(ctx, .{ .start = r.start, .end = cmp.idx });
        const rd_v = evalDep(ctx, .{ .start = cmp.idx + 1, .end = r.end });
        return combineBoolDep(ld, rd_v);
    }
    if (rd.findTopOp(ctx.source, ctx.tokens, scan_r, .bit_or_xor)) |op| {
        const l = ts.trimRange(tags, .{ .start = r.start, .end = op.idx });
        const rhs = ts.trimRange(tags, .{ .start = op.idx + 1, .end = r.end });
        if (tags[op.idx] == .pipe) {
            return rd.combineBitOr(evalDep(ctx, l), evalDep(ctx, rhs), rd.isLit(ctx.source, ctx.tokens, l, 0), rd.isLit(ctx.source, ctx.tokens, rhs, 0));
        }
        if (rd.sameIdent(ctx.source, ctx.tokens, l, rhs)) return Dep.INV;
        return rd.combineBitXor(evalDep(ctx, l), evalDep(ctx, rhs));
    }
    if (ts.findTopLevelTag(tags, scan_r, .amp)) |op_i| {
        const l = ts.trimRange(tags, .{ .start = r.start, .end = op_i });
        const rhs = ts.trimRange(tags, .{ .start = op_i + 1, .end = r.end });
        if (rd.isLit(ctx.source, ctx.tokens, l, 0) or rd.isLit(ctx.source, ctx.tokens, rhs, 0)) return Dep.INV;
        const ld = evalDep(ctx, l);
        const rd_val = evalDep(ctx, rhs);
        if (ld.isInvariant() and rd_val.isInvariant()) return Dep.INV;
        return if (ld.isLaneUniform() and rd_val.isLaneUniform()) .{ .loop_var = true } else Dep.COLLAPSED;
    }
    if (rd.findTopOp(ctx.source, ctx.tokens, scan_r, .shift)) |op| {
        const l = ts.trimRange(tags, .{ .start = r.start, .end = op.idx });
        const rhs = ts.trimRange(tags, .{ .start = op.idx + 2, .end = r.end });
        const ld = evalDep(ctx, l);
        const rd_val = evalDep(ctx, rhs);
        if (!rd_val.isInvariant()) {
            return if (ld.isLaneUniform() and rd_val.isLaneUniform()) .{ .loop_var = true } else Dep.COLLAPSED;
        }
        if (op.tag == .gt) {
            if (ld.isInvariant()) return Dep.INV;
            if (ld.isLaneUniform()) return .{ .loop_var = true };
            if (ld.collapsed) return Dep.COLLAPSED;
            return if (ld.hasLaneInfo() and !rd.isLit(ctx.source, ctx.tokens, rhs, 0)) Dep.COLLAPSED else ld;
        }
        const shift_zero = rd.isLit(ctx.source, ctx.tokens, rhs, 0);
        const sk = if (shift_zero) ld.scaled_key else (ld.scaled_key orelse ld.src_var);
        const p2 = sk != null and ((shift_zero and ld.scaled_key_pow2) or (!shift_zero and (ld.scaled_key == null or ld.scaled_key_pow2)));
        if (ld.collapsed) return .{ .collapsed = true, .scaled_key = sk, .scaled_key_pow2 = p2 };
        if (ld.loop_var) return .{ .loop_var = true, .scaled_key = sk, .scaled_key_pow2 = p2 };
        if (ld.unique) return .{ .unique = true, .unique_scaled = ld.unique_scaled or !shift_zero };
        if (ld.atomic_key != null) return .{ .atomic_key = ld.atomic_key };
        if (ld.axes != 0 and !shift_zero) {
            const k = rd.shiftStride(rd.parseConstInt(ctx.source, ctx.tokens, rhs));
            const stride_u: u32 = if (k) |kv| @intCast(@min(kv, std.math.maxInt(u32))) else 0;
            const ms: u32 = if (stride_u == 0) 0 else if (ld.scaled == 0) stride_u else ld.min_stride *| stride_u;
            const sl: u32 = if (ld.strided_limit > 0 and stride_u > 0) ld.strided_limit *| stride_u else if (ld.strided_limit > 0) std.math.maxInt(u32) else 0;
            return .{ .axes = ld.axes, .scaled = ld.axes, .scaled_key = sk, .scaled_key_pow2 = p2, .bit_permuted = ld.bit_permuted, .min_stride = ms, .strided_limit = sl };
        }
        return ld;
    }
    if (findAddSubAfter(ctx.tokens, r, scan_r.start)) |as| {
        const l = ts.trimRange(tags, .{ .start = r.start, .end = as.idx });
        const rhs = ts.trimRange(tags, .{ .start = as.idx + 1, .end = r.end });
        if (!as.is_add and rd.sameIdent(ctx.source, ctx.tokens, l, rhs)) return Dep.INV;
        return rd.combineAdd(evalDep(ctx, l), evalDep(ctx, rhs), as.is_add);
    }
    if (rd.findTopOp(ctx.source, ctx.tokens, scan_r, .mul_div)) |op| {
        const l = ts.trimRange(tags, .{ .start = r.start, .end = op.idx });
        const rhs = ts.trimRange(tags, .{ .start = op.idx + 1, .end = r.end });
        const ld = evalDep(ctx, l);
        const rd_val = evalDep(ctx, rhs);
        return switch (op.tag) {
            .star => blk: {
                if (rd.isLit(ctx.source, ctx.tokens, l, 0) or rd.isLit(ctx.source, ctx.tokens, rhs, 0)) break :blk Dep.INV;
                break :blk rd.combineMul(
                    ld,
                    rd_val,
                    rd.parseConstInt(ctx.source, ctx.tokens, l),
                    rd.parseConstInt(ctx.source, ctx.tokens, rhs),
                );
            },
            .slash => if (ld.isInvariant() and rd_val.isInvariant()) Dep.INV else if (ld.isLaneUniform() and rd_val.isLaneUniform()) .{ .loop_var = true } else if (ld.collapsed or !rd_val.isInvariant() or (ld.hasLaneInfo() and !rd.isLit(ctx.source, ctx.tokens, rhs, 1))) Dep.COLLAPSED else ld,
            else => if (rd.isLit(ctx.source, ctx.tokens, rhs, 1) or (ld.isInvariant() and rd_val.isInvariant())) Dep.INV else if (ld.isLaneUniform() and rd_val.isLaneUniform()) .{ .loop_var = true } else Dep.COLLAPSED,
        };
    }
    // Postfix `expr as Type` cast
    if (findTrailingAsCast(ctx.source, ctx.tokens, r)) |ac| {
        const inner = evalDep(ctx, .{ .start = r.start, .end = ac.as_idx });
        const ty_name = lexer.sliceOf(ctx.source, ctx.tokens, ac.ty_idx);
        return if (rd.isPreservingCast(ty_name)) inner else if (inner.isInvariant()) Dep.INV else Dep.COLLAPSED;
    }
    if (tags[r.start] == .kw_if) return Dep.COLLAPSED;
    if (tags[r.start] == .minus or tags[r.start] == .plus) return evalDep(ctx, .{ .start = r.start + 1, .end = r.end }).withoutSrc();
    if (r.start + 1 == r.end and (tags[r.start] == .number or tags[r.start] == .kw_true or tags[r.start] == .kw_false)) return Dep.INV;
    if (!tu.isWordTag(tags[r.start])) return Dep.COLLAPSED;

    const n1 = ts.skipComments(tags, r.start + 1, r.end);
    if (n1 < r.end and tags[n1] == .l_paren) {
        if (tu.findMatchingParen(tags, n1, r.end)) |rp| {
            if (ts.skipComments(tags, rp + 1, r.end) == r.end) {
                return evalCallDep(ctx, lexer.sliceOf(ctx.source, ctx.tokens, r.start), .{ .start = n1 + 1, .end = rp });
            }
        }
        return Dep.COLLAPSED;
    }
    if (n1 < r.end and tags[n1] == .dot) {
        const n2 = ts.skipComments(tags, n1 + 1, r.end);
        if (n2 < r.end and tu.isWordTag(tags[n2])) {
            var tail = ts.skipComments(tags, n2 + 1, r.end);
            if (tail < r.end and tags[tail] == .l_bracket) {
                const rb = ts.findMatchingBracket(tags, tail, r.end) orelse return Dep.COLLAPSED;
                var after = ts.skipComments(tags, rb + 1, r.end);
                if (aw.skipVecField(tags, after, r.end)) |vf| after = ts.skipComments(tags, vf + 1, r.end);
                if (after == r.end) return evalDep(ctx, .{ .start = tail + 1, .end = rb }).withoutSrc();
                return Dep.COLLAPSED;
            }
            if (aw.skipVecField(tags, tail, r.end)) |vf| tail = ts.skipComments(tags, vf + 1, r.end);
            if (tail == r.end) {
                const base_name = lexer.sliceOf(ctx.source, ctx.tokens, r.start);
                if (ctx.act.findTableParam(base_name) != null) return Dep.INV;
                if (ctx.act.findVar(base_name)) |vid| return if (ctx.deps[vid].isInvariant()) Dep.INV else Dep.COLLAPSED;
                return Dep.INV;
            }
        }
        return Dep.COLLAPSED;
    }
    if (n1 == r.end and syntax.isContextualIdent(tags[r.start])) {
        if (ctx.act.findVar(lexer.sliceOf(ctx.source, ctx.tokens, r.start))) |vid| {
            var d = ctx.deps[vid];
            d.src_var = vid;
            return d;
        }
        return Dep.INV;
    }
    return Dep.COLLAPSED;
}

fn combineBoolDep(a: Dep, b: Dep) Dep {
    if (a.isInvariant() and b.isInvariant()) return Dep.INV;
    if (a.isLaneUniform() and b.isLaneUniform()) return .{ .loop_var = true };
    return Dep.COLLAPSED;
}

fn findAddSubAfter(tokens: *const lexer.TokenList, r: aw.TokRange, scan_start: usize) ?ts.AddSubSplit {
    if (scan_start == r.start) return ts.findTopLevelAddSub(tokens, r);
    const tags = tokens.items(.tag);
    if (scan_start < r.end and (tags[scan_start] == .plus or tags[scan_start] == .minus)) {
        return .{ .idx = scan_start, .is_add = tags[scan_start] == .plus };
    }
    return ts.findTopLevelAddSub(tokens, .{ .start = scan_start, .end = r.end });
}

fn findIfExprEnd(tags: []const lexer.Tag, r: aw.TokRange) ?usize {
    var p = r.start;
    while (p < r.end and tags[p] == .kw_if) {
        const lb = ts.findBraceAtDepth0(tags, p + 1, r.end) orelse return null;
        const rb = tu.findMatchingBrace(tags, lb, r.end) orelse return null;
        p = ts.skipComments(tags, rb + 1, r.end);
        if (p >= r.end or tags[p] != .kw_else) return rb + 1;
        p = ts.skipComments(tags, p + 1, r.end);
        if (p < r.end and tags[p] == .kw_if) continue;
        if (p < r.end and tags[p] == .l_brace) {
            const erb = tu.findMatchingBrace(tags, p, r.end) orelse return null;
            return erb + 1;
        }
        return null;
    }
    return null;
}

const AsCastHit = struct { as_idx: usize, ty_idx: usize };
fn findTrailingAsCast(source: []const u8, tokens: *const lexer.TokenList, r: aw.TokRange) ?AsCastHit {
    const tags = tokens.items(.tag);
    const ty_idx = ts.prevNonComment(tags, r.end, r.start) orelse return null;
    if (!tu.isWordTag(tags[ty_idx])) return null;
    const as_idx = ts.prevNonComment(tags, ty_idx, r.start) orelse return null;
    if (as_idx <= r.start or tags[as_idx] != .ident) return null;
    if (!std.mem.eql(u8, lexer.sliceOf(source, tokens, as_idx), "as")) return null;
    return .{ .as_idx = as_idx, .ty_idx = ty_idx };
}

fn evalIfExprDep(ctx: anytype, r: aw.TokRange) Dep {
    const tags = ctx.tokens.items(.tag);
    const lb = ts.findBraceAtDepth0(tags, r.start + 1, r.end) orelse return Dep.COLLAPSED;
    const rb = tu.findMatchingBrace(tags, lb, r.end) orelse return Dep.COLLAPSED;
    const cond_dep = evalDep(ctx, ts.trimRange(tags, .{ .start = r.start + 1, .end = lb }));
    if (!cond_dep.isLaneUniform()) return Dep.COLLAPSED;
    const then_dep = evalDep(ctx, .{ .start = lb + 1, .end = rb });
    var p = ts.skipComments(tags, rb + 1, r.end);
    if (p >= r.end or tags[p] != .kw_else) return rd.joinBranchDep(cond_dep, then_dep, then_dep);
    p = ts.skipComments(tags, p + 1, r.end);
    if (p < r.end and tags[p] == .kw_if) {
        return rd.joinBranchDep(cond_dep, then_dep, evalIfExprDep(ctx, .{ .start = p, .end = r.end }));
    }
    if (p < r.end and tags[p] == .l_brace) {
        const erb = tu.findMatchingBrace(tags, p, r.end) orelse return Dep.COLLAPSED;
        if (ts.skipComments(tags, erb + 1, r.end) != r.end) return Dep.COLLAPSED;
        return rd.joinBranchDep(cond_dep, then_dep, evalDep(ctx, .{ .start = p + 1, .end = erb }));
    }
    return Dep.COLLAPSED;
}

fn evalAtomicAddDep(ctx: anytype, args: aw.TokRange) Dep {
    const tags = ctx.tokens.items(.tag);
    const comma = ts.findTopLevelTag(tags, args, .comma) orelse return Dep.COLLAPSED;
    if (ts.findTopLevelTag(tags, .{ .start = comma + 1, .end = args.end }, .comma) != null) return Dep.COLLAPSED;
    const target_r = ts.stripOuterParens(tags, .{ .start = args.start, .end = comma });
    const step_r = ts.trimRange(tags, .{ .start = comma + 1, .end = args.end });
    const step = rd.parseConstInt(ctx.source, ctx.tokens, step_r) orelse return Dep.COLLAPSED;
    if (step <= 0) return Dep.COLLAPSED;
    if (target_r.isEmpty() or !tu.isWordTag(tags[target_r.start])) return Dep.COLLAPSED;
    if (ctx.act.findTableParam(lexer.sliceOf(ctx.source, ctx.tokens, target_r.start)) == null) return Dep.COLLAPSED;
    const d1 = ts.skipComments(tags, target_r.start + 1, target_r.end);
    if (d1 >= target_r.end or tags[d1] != .dot) return Dep.COLLAPSED;
    const col_i = ts.skipComments(tags, d1 + 1, target_r.end);
    if (col_i >= target_r.end or !tu.isWordTag(tags[col_i])) return Dep.COLLAPSED;
    const after_col = ts.skipComments(tags, col_i + 1, target_r.end);
    if (after_col == target_r.end) return .{ .unique = true };
    if (tags[after_col] != .l_bracket) return Dep.COLLAPSED;
    const rb = ts.findMatchingBracket(tags, after_col, target_r.end) orelse return Dep.COLLAPSED;
    if (ts.skipComments(tags, rb + 1, target_r.end) != target_r.end) return Dep.COLLAPSED;

    const idx_dep = evalDep(ctx, .{ .start = after_col + 1, .end = rb });
    if (idx_dep.isInvariant()) return .{ .unique = true };
    if (idx_dep.scaled_key) |kv| return .{ .atomic_key = kv };
    if (idx_dep.src_var) |kv| return .{ .atomic_key = kv };
    return Dep.COLLAPSED;
}

fn evalCallDep(ctx: anytype, fname: []const u8, raw_args: aw.TokRange) Dep {
    const tags = ctx.tokens.items(.tag);
    const args = rd.trimTrailingComma(tags, raw_args);
    if (std.mem.eql(u8, fname, "atomic_add")) return evalAtomicAddDep(ctx, args);
    if (std.mem.startsWith(u8, fname, "atomic_")) return Dep.COLLAPSED;
    if (rd.isPreservingCast(fname) and ts.findTopLevelTag(tags, args, .comma) == null) {
        return evalDep(ctx, args);
    }
    const collapsing = rd.isCollapsingCall(fname);
    var axes: u3 = 0;
    var scaled: u3 = 0;
    var gid_args: u32 = 0;
    var has_non_axis_dep = false;
    var all_uniform = true;
    var has_loop_var = false;
    var pos = args.start;
    while (pos < args.end) {
        const comma = ts.findTopLevelTag(tags, .{ .start = pos, .end = args.end }, .comma) orelse args.end;
        const arg_dep = evalDep(ctx, .{ .start = pos, .end = comma });
        if (!arg_dep.isLaneUniform()) all_uniform = false;
        if (arg_dep.loop_var) has_loop_var = true;
        if (arg_dep.collapsed) return Dep.COLLAPSED;
        if (arg_dep.hasLaneInfo() or arg_dep.loop_var) {
            if (collapsing and !arg_dep.isLaneUniform()) return Dep.COLLAPSED;
            if (arg_dep.axes != 0) {
                axes |= arg_dep.axes;
                scaled |= arg_dep.scaled;
                gid_args += 1;
            } else {
                has_non_axis_dep = true;
            }
        }
        pos = if (comma < args.end) comma + 1 else args.end;
    }
    if (all_uniform and has_loop_var) return .{ .loop_var = true };
    if (has_non_axis_dep) return Dep.COLLAPSED;
    if (gid_args >= 2) scaled = axes;
    return .{ .axes = axes, .scaled = scaled };
}

pub fn extractFixedAxes(ctx: anytype, cond_raw: aw.TokRange) u3 {
    const tags = ctx.tokens.items(.tag);
    const cond = ts.stripOuterParens(tags, cond_raw);
    if (cond.isEmpty()) return 0;
    if (ts.findTopLevelTag(tags, cond, .kw_or) != null) return 0;
    var fixed: u3 = 0;
    var pos = cond.start;
    while (pos < cond.end) {
        const sep = ts.findTopLevelTag(tags, .{ .start = pos, .end = cond.end }, .kw_and) orelse cond.end;
        const clause = ts.stripOuterParens(tags, .{ .start = pos, .end = sep });
        if (ts.findTopLevelCmp(ctx.tokens, clause)) |cmp| {
            if (cmp.op == .eq) {
                const ld = evalDep(ctx, .{ .start = clause.start, .end = cmp.idx });
                const rd_val = evalDep(ctx, .{ .start = cmp.idx + 1, .end = clause.end });
                if (!ld.collapsed and @popCount(ld.axes) == 1 and rd_val.isInvariant()) fixed |= ld.axes;
                if (!rd_val.collapsed and @popCount(rd_val.axes) == 1 and ld.isInvariant()) fixed |= rd_val.axes;
            }
        }
        pos = if (sep < cond.end) sep + 1 else cond.end;
    }
    return fixed;
}
