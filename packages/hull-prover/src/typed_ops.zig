//! Type-directed abstract operations: `u32` bitwise results, compound assignment,
//! bounded float products, and the deterministic RNG / wrapping builtins.
//! Runtime `u32` `<<` discards high bits, so an in-range `u32` operand always gives an
//! in-range `u32` result. Pure Layer 1: zero allocations, zero I/O.

const std = @import("std");
const iv = @import("interval.zig");
const aw = @import("ast_walk.zig");

const AbsVal = iv.AbsVal;
const ExprVal = aw.ExprVal;
const IntType = iv.IntType;
const Interval = iv.Interval;
const Span = aw.Span;

pub const BitOp = enum { @"and", @"or", shl, shr, xor };

/// Largest magnitude below which every integer is exact in `f32`.
const F32_EXACT_INT: i128 = 1 << 24;

/// The integer type of `a op b`: a typed operand gives its type to an untyped literal.
pub fn resultType(a: ExprVal, b: ExprVal) ?IntType {
    return a.int_ty orelse b.int_ty;
}

/// Evaluates `a op b`. When `a` is a `u32` in range, bits that leave the 32-bit word
/// are discarded, so the result is in the `u32` range.
pub fn evalBitOp(op: BitOp, a: ExprVal, b: ExprVal) AbsVal {
    const exact = switch (op) {
        .@"and" => a.val.bitAnd(b.val),
        .@"or" => a.val.bitOr(b.val),
        .shl => a.val.bitShl(b.val),
        .shr => a.val.bitShr(b.val),
        .xor => a.val.bitXor(b.val),
    };
    if (exact.isBottom()) return exact;
    const is_shift = op == .shl or op == .shr;
    const ty = if (is_shift) a.int_ty else resultType(a, b);
    if (ty != .u32) return exact;
    const word = IntType.u32.range();
    if (exact.iv.isSubsetOf(word)) return exact;
    if (!a.val.iv.isSubsetOf(word)) return exact;
    if (!is_shift and !b.val.iv.isSubsetOf(word)) return exact;
    return AbsVal.fromInterval(word);
}

pub fn bitExpr(op: BitOp, a: ExprVal, b: ExprVal) ExprVal {
    return .{
        .val = evalBitOp(op, a, b),
        .span = .{ .start = a.span.start, .end = b.span.end },
        .int_ty = if (op == .shl or op == .shr) a.int_ty else resultType(a, b),
        .complete = a.complete and b.complete,
    };
}

/// Bounds of `f32` product `a * b`. Rounding is monotonic and keeps exact integers,
/// so integer bounds inside the exact `f32` range stay valid. Else `TOP`.
pub fn floatMul(a: ExprVal, b: ExprVal) AbsVal {
    const exact = Interval.range(-F32_EXACT_INT, F32_EXACT_INT);
    if (!a.is_float or !b.is_float) return AbsVal.TOP;
    if (!a.val.iv.isSubsetOf(exact) or !b.val.iv.isSubsetOf(exact)) return AbsVal.TOP;
    const product = a.val.iv.mul(b.val.iv);
    return if (product.isSubsetOf(exact)) AbsVal.fromInterval(product) else AbsVal.TOP;
}

/// Bounds of a float literal: a point when it is an exact integer, else `TOP`.
pub fn floatLiteral(text: []const u8, negate: bool) AbsVal {
    if (std.mem.indexOfScalar(u8, text, '_') != null) return AbsVal.TOP;
    const v = std.fmt.parseFloat(f64, text) catch return AbsVal.TOP;
    if (!(@abs(v) <= @as(f64, @floatFromInt(F32_EXACT_INT))) or @floor(v) != v) return AbsVal.TOP;
    const n: i128 = @intFromFloat(v);
    return AbsVal.constVal(if (negate) -n else n);
}

/// `ty(value)` cast. A bounded float truncates toward zero and stays inside its integer bounds.
pub fn evalCast(ty: IntType, arg: ExprVal, span: Span) ExprVal {
    if (!arg.val.isBottom() and arg.val.iv.isSubsetOf(ty.range())) {
        const val = if (arg.is_float) AbsVal.fromInterval(arg.val.iv) else arg.val;
        return .{ .val = val, .span = span, .int_ty = ty };
    }
    return .{ .val = AbsVal.fromInterval(ty.range()), .span = span, .int_ty = ty };
}

/// Evaluates `atomic_add` (the old value), `hash_u32`, `rand_f32`, and `wrapping_*`. Returns null for all other names.
pub fn evalBuiltin(name: []const u8, args: []const ExprVal, span: Span) ?ExprVal {
    if ((std.mem.eql(u8, name, "hash_u32") or std.mem.eql(u8, name, "bitcast_u32")) and args.len == 1) {
        return .{ .val = AbsVal.fromInterval(IntType.u32.range()), .span = span, .int_ty = .u32 };
    }
    if (std.mem.eql(u8, name, "f32_to_f16") and args.len == 1) {
        return .{ .val = AbsVal.fromInterval(Interval.range(0, 65535)), .span = span, .int_ty = .u32 };
    }
    if (std.mem.eql(u8, name, "rand_f32") and args.len == 1) {
        return .{ .val = AbsVal.fromInterval(Interval.range(0, 1)), .span = span, .is_float = true };
    }
    if (args.len != 2) return null;
    if (std.mem.eql(u8, name, "atomic_add") or std.mem.eql(u8, name, "atomic_exchange")) {
        const range = if (args[0].int_ty) |ty| ty.range() else Interval.TOP;
        return .{ .val = AbsVal.fromInterval(range), .span = span, .int_ty = args[0].int_ty };
    }
    const a = args[0];
    const b = args[1];
    const exact = if (std.mem.eql(u8, name, "wrapping_add"))
        a.val.add(b.val)
    else if (std.mem.eql(u8, name, "wrapping_sub"))
        a.val.sub(b.val)
    else if (std.mem.eql(u8, name, "wrapping_mul"))
        a.val.mul(b.val)
    else
        return null;
    const ty = wordType(a) orelse wordType(b);
    if (exact.isBottom()) return .{ .val = exact, .span = span, .int_ty = ty };
    // An operand of unknown word type can wrap as `i32` or as `u32`.
    const fits = exact.iv.isSubsetOf(if (ty) |t| t.range() else Interval.range(0, std.math.maxInt(i32)));
    const range = if (ty) |t| t.range() else IntType.i32.range().join(IntType.u32.range());
    return .{ .val = if (fits) exact else AbsVal.fromInterval(range), .span = span, .int_ty = ty };
}

fn wordType(v: ExprVal) ?IntType {
    return if (v.int_ty == .u32 or v.int_ty == .i32) v.int_ty else null;
}

/// New abstract value of `cur op= rhs`. The caller checks it against the target type.
pub fn applyAssign(ctx: anytype, kind: aw.ts.AssignKind, cur: ExprVal, rhs: ExprVal, emit_checks: bool) !AbsVal {
    if (cur.is_float or rhs.is_float) switch (kind) {
        .add, .div, .eq, .mul, .rem, .sub => return AbsVal.TOP,
        else => {},
    };
    const res_ty = resultType(cur, rhs);
    return switch (kind) {
        .eq => rhs.val,
        .add => cur.val.add(rhs.val),
        .sub => cur.val.sub(rhs.val),
        .mul => cur.val.mul(rhs.val),
        .div => try ctx.evalDivRem(cur.val, rhs.val, rhs.is_literal_zero, rhs.span, false, res_ty, emit_checks),
        .rem => try ctx.evalDivRem(cur.val, rhs.val, rhs.is_literal_zero, rhs.span, true, res_ty, emit_checks),
        .bit_and => evalBitOp(.@"and", cur, rhs),
        .bit_or => evalBitOp(.@"or", cur, rhs),
        .bit_xor => evalBitOp(.xor, cur, rhs),
        .shl => evalBitOp(.shl, cur, rhs),
        .shr => evalBitOp(.shr, cur, rhs),
    };
}

pub fn floatOrUnknown(text: []const u8, negate: bool, span: aw.Span) ExprVal {
    const has_float_mark = std.mem.indexOfAny(u8, text, ".eE") != null or
        (text.len > 1 and (text[text.len - 1] == 'f' or text[text.len - 1] == 'h'));
    if (!has_float_mark) return .{ .val = AbsVal.TOP, .span = span };
    const clean = if (text.len > 1 and (text[text.len - 1] == 'f' or text[text.len - 1] == 'h'))
        text[0 .. text.len - 1]
    else
        text;
    return .{ .val = floatLiteral(clean, negate), .span = span, .is_float = true };
}

fn wrapIfOverflow(e: ExprVal) AbsVal {
    const ty = e.int_ty orelse return e.val;
    if (e.val.isBottom() or e.val.iv.isSubsetOf(ty.range())) return e.val;
    return AbsVal.fromInterval(ty.range());
}

pub fn evalMinMaxClamp(args: []const ExprVal, sp: aw.Span, op: enum { min, max, clamp, select }) ExprVal {
    const flt = args[0].is_float or args[1].is_float or (args.len > 2 and args[2].is_float);
    const v3u = !flt and (args[0].is_vec3u or args[1].is_vec3u or (args.len > 2 and args[2].is_vec3u));
    const v3u_var: ?aw.VarId = if (v3u and op == .select and args[0].vec3u_var != null and args[0].vec3u_var == args[1].vec3u_var) args[0].vec3u_var else null;
    const a0 = wrapIfOverflow(args[0]);
    const a1 = wrapIfOverflow(args[1]);
    const v = if (flt or v3u) AbsVal.TOP else switch (op) {
        .min => a0.min(a1),
        .max => a0.max(a1),
        .clamp => a0.clamp(a1, wrapIfOverflow(args[2])),
        .select => a0.join(a1),
    };
    return .{ .val = v, .span = sp, .is_float = flt, .is_vec3u = v3u, .vec3u_var = v3u_var, .int_ty = if (flt or v3u) null else resultType(args[0], args[1]) };
}

pub fn evalVec3uIndex(ctx: anytype, env: *const aw.Env, base: *const ExprVal, idx_ev: ExprVal, emit_checks: bool) anyerror!AbsVal {
    if (emit_checks and !idx_ev.val.isBottom()) {
        try ctx.checkBounds("Vec3u", "component", 3, idx_ev.val.iv, idx_ev.span);
    }
    if (base.vec3u_var) |pvid| if (env.isVec3uParam(pvid)) {
        const pname = ctx.act.var_names[pvid];
        var buf: [64]u8 = undefined;
        const axes = [_]u8{ 'x', 'y', 'z' };
        var acc = AbsVal.BOTTOM;
        const lo: i128 = @max(@as(i128, 0), idx_ev.val.iv.lo);
        const hi: i128 = @min(@as(i128, 2), idx_ev.val.iv.hi);
        if (lo <= hi) {
            var a: usize = @intCast(lo);
            const a_hi: usize = @intCast(hi);
            while (a <= a_hi) : (a += 1) {
                const key = std.fmt.bufPrint(&buf, "{s}.{c}", .{ pname, axes[a] }) catch break;
                if (ctx.act.findVar(key)) |fvid| {
                    acc = acc.join(env.vars[fvid]);
                } else if (ctx.act.local_id_vec3u == pvid and ctx.act.wg_size[a] > 0) {
                    acc = acc.join(AbsVal.fromInterval(Interval.range(0, @as(i64, ctx.act.wg_size[a]) - 1)));
                } else {
                    acc = AbsVal.fromInterval(IntType.u32.range());
                    break;
                }
            }
            if (!acc.isBottom()) return acc;
        }
    };
    return AbsVal.fromInterval(IntType.u32.range());
}
