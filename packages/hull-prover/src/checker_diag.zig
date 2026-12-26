//! Pure Layer 1 prover diagnostic emitters (`evalDivRem`, `checkBounds`, `checkOverflow`,
//! `verifyEnsures`) extracted from `checker.zig` to keep every file modular and `< 450` lines.
//! Zero I/O, zero external deps.

const std = @import("std");
const iv = @import("interval.zig");
const ee = @import("expr_eval.zig");
const report_mod = @import("report.zig");

const Span = report_mod.Span;
const Env = report_mod.Env;

pub fn evalDivRem(ctx: anytype, a: iv.AbsVal, b: iv.AbsVal, rhs_is_lit_zero: bool, span: Span, is_rem: bool, int_ty: ?iv.IntType, emit_checks: bool) !iv.AbsVal {
    const dr = if (is_rem) blk: {
        if (int_ty) |ty| if (ty.isUnsigned()) break :blk a.iv.remUnsigned(b.iv, ty);
        break :blk a.iv.rem(b.iv);
    } else a.iv.div(b.iv);
    if (emit_checks) {
        if (dr.div_by_zero) {
            if (!(ctx.options.skip_literal_div_zero and rhs_is_lit_zero)) {
                const msg = try ctx.report.allocStr(ctx.gpa, "potential {s} by zero in action `{s}`", .{ if (is_rem) "modulo" else "division", ctx.proof.name });
                const ce = if (b.iv.containsZero())
                    try ctx.report.allocStr(ctx.gpa, "divisor [{d}, {d}] contains 0", .{ b.iv.lo, b.iv.hi })
                else
                    try ctx.report.allocStr(ctx.gpa, "unsigned divisor [{d}, {d}] may wrap to 0 or overflow", .{ b.iv.lo, b.iv.hi });
                try ctx.report.emitDiag(ctx.gpa, ctx.source, ctx.proof, span, "E_PROVER_DIV_ZERO", msg, ce, "Guard the divisor with `if d != 0`, `clamp(d, 1, ...)`, or `requires d >= 1`.");
            }
        } else if (!a.isBottom() and !b.isBottom()) {
            ctx.proof.div_checks_eliminated += 1;
        }
    }
    return iv.AbsVal.fromInterval(dr.value);
}

pub fn checkBounds(ctx: anytype, table_name: []const u8, col_name: []const u8, cap: i64, idx: iv.Interval, span: Span) !void {
    const expected = iv.Interval.range(0, iv.Interval.satSub1(cap));
    const in_bounds = cap > 0 and idx.isSubsetOf(expected);
    const owned_tbl = try ctx.report.dupeStr(ctx.gpa, table_name);
    const owned_col = try ctx.report.dupeStr(ctx.gpa, col_name);
    try ctx.report.bce_sites.append(ctx.gpa, .{ .action_name = ctx.proof.name, .table_name = owned_tbl, .col_name = owned_col, .capacity = cap, .span = span, .index_interval = idx, .in_bounds = in_bounds });
    if (in_bounds) {
        ctx.proof.bounds_checks_eliminated += 1;
    } else {
        const msg = try ctx.report.allocStr(ctx.gpa, "array index on `{s}.{s}` may be out of bounds (capacity {d})", .{ owned_tbl, owned_col, cap });
        const ce = try ctx.report.allocStr(ctx.gpa, "index [{d}, {d}] exceeds [0, {d}]", .{ idx.lo, idx.hi, expected.hi });
        try ctx.report.emitDiag(ctx.gpa, ctx.source, ctx.proof, span, "E_PROVER_OOB", msg, ce, "Clamp index, mask with `& (CAP - 1)` for power-of-two capacity, or guard with `if idx >= 0 and idx < CAP`.");
    }
}

pub fn checkOverflow(ctx: anytype, target: iv.IntType, label: []const u8, actual: iv.Interval, span: Span) !void {
    const expected = target.range();
    if (actual.isSubsetOf(expected)) {
        ctx.proof.overflow_checks_eliminated += 1;
    } else {
        const msg = try ctx.report.allocStr(ctx.gpa, "integer store to `{s}` ({s}) may overflow", .{ label, target.name() });
        const ce = try ctx.report.allocStr(ctx.gpa, "{s} overflow [{d}, {d}] exceeds [{d}, {d}]", .{ target.name(), actual.lo, actual.hi, expected.lo, expected.hi });
        try ctx.report.emitDiag(ctx.gpa, ctx.source, ctx.proof, span, "E_PROVER_OVERFLOW", msg, ce, "Clamp the value within the column type bounds before storing or widen the column type.");
    }
}

pub fn checkForBound(ctx: anytype, start_iv: iv.Interval, end_iv: iv.Interval, inclusive: bool, span: Span) !void {
    if (start_iv.isBottom() or end_iv.isBottom()) return;
    const upper_iter = if (inclusive) end_iv.hi else iv.Interval.satSub1(end_iv.hi);
    if (start_iv.lo > upper_iter) return;
    const max_trips: i128 = std.math.maxInt(i32);
    const min_start: i128 = std.math.minInt(i32);
    const bounded = start_iv.isFinite() and end_iv.isFinite() and
        end_iv.hi < max_trips and start_iv.lo > min_start and
        (upper_iter - start_iv.lo) < max_trips;
    if (bounded) return;
    const msg = try ctx.report.allocStr(ctx.gpa, "unbounded `for` loop in action `{s}`", .{ctx.proof.name});
    const ce = if (!end_iv.isFinite())
        "loop upper bound has no proven finite limit"
    else
        try ctx.report.allocStr(ctx.gpa, "loop upper bound [{d}, {d}] is not bounded below a finite constant", .{ end_iv.lo, end_iv.hi });
    try ctx.report.emitDiag(
        ctx.gpa,
        ctx.source,
        ctx.proof,
        span,
        "E_PROVER_UNBOUNDED_LOOP",
        msg,
        ce,
        "Bound the loop upper limit with `clamp(n, 0, MAX)`, `min(n, MAX)`, `if n <= MAX`, or `requires n <= MAX`.",
    );
}

pub fn verifyEnsures(ctx: anytype, env: *const Env, span: Span) !void {
    for (ctx.act.ensures[0..ctx.act.ensures_len]) |ens| {
        if (!ee.mayHold(ctx, env, ens, false)) {
            ctx.proof.invariants_proven += 1;
        } else {
            const msg = try ctx.report.allocStr(ctx.gpa, "postcondition `ensures` not proven in action `{s}`", .{ctx.proof.name});
            const rv = env.vars[ctx.act.result_var].iv;
            const ce = try ctx.report.allocStr(ctx.gpa, "return interval [{d}, {d}] violates `ensures` clause", .{ rv.lo, rv.hi });
            try ctx.report.emitDiag(ctx.gpa, ctx.source, ctx.proof, span, "E_PROVER_INVARIANT", msg, ce, "Clamp or guard the returned value so the `ensures` predicate holds on all paths.");
        }
    }
}
