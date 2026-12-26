//! Bit-exact WGSL algebraic identities and power-of-two strength reduction.
//! Every rewrite preserves IEEE-754 f32 / Wasm i32 / u32 bit-exactness and strips
//! lvalue/literal metadata via `rvalue` so folded expressions never leak places or
//! untyped integer-literal coercions.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const binop_mod = @import("wasm_compile_binop.zig");
const val = @import("wgsl_value.zig");
const low_mod = @import("wgsl_lower.zig");
const expr_mod = @import("wgsl_expr.zig");

const BinOp = binop_mod.BinOp;
const CompileError = low_mod.CompileError;
const Expr = val.Expr;
const Lowerer = low_mod.Lowerer;
const Ty = val.Ty;

/// Strips lvalue, atomic-place, and untyped-literal metadata from an expression
/// returned by an identity or constant-condition fold.
pub fn rvalue(e: Expr) Expr {
    var out = e;
    out.int_lit = false;
    out.place = .none;
    out.atomic_place = null;
    return out;
}

/// Returns `1.0 / f` when `f` is a normal power-of-two f32 whose reciprocal is
/// also normal (division by a normal power of two is bit-exact multiplication by
/// its exact reciprocal across IEEE-754 normal/subnormal/signed-zero/Inf/NaN).
pub fn exactPow2Recip(f: f32) ?f32 {
    const bits: u32 = @bitCast(f);
    if ((bits & 0x007f_ffff) != 0) return null;
    const exp: u32 = (bits >> 23) & 0xff;
    if (exp == 0 or exp == 255) return null;
    const recip_exp: i32 = 254 - @as(i32, @intCast(exp));
    if (recip_exp < 1 or recip_exp > 254) return null;
    const recip_bits: u32 = (bits & 0x8000_0000) | (@as(u32, @intCast(recip_exp)) << 23);
    return @bitCast(recip_bits);
}

pub fn tryOptimizeBinary(low: *Lowerer, op: BinOp, ty: Ty, lhs: Expr, rhs: Expr) CompileError!?Expr {
    if (ty == .f32_t) {
        if (rhs.value) |b| {
            if (b.float == 1.0 and (op == .mul or op == .div)) return rvalue(lhs);
            if (op == .div) if (exactPow2Recip(b.float)) |recip| {
                return try expr_mod.join(low, .mul, .f32_t, lhs, try low.constant(.{ .float = recip }, .f32_t));
            };
        }
        if (lhs.value) |a| {
            if (a.float == 1.0 and op == .mul) return rvalue(rhs);
        }
        return null;
    }
    if (!ty.isInt()) return null;

    if (rhs.value) |b| {
        const c = b.int;
        if (c == 0 and (op == .add or op == .sub or op == .bit_or or op == .bit_xor)) return rvalue(lhs);
        if ((c & 31) == 0 and (op == .shl or op == .shr)) return rvalue(lhs);
        if (c == 1 and (op == .mul or op == .div)) return rvalue(lhs);
        if (c == 0xffff_ffff and op == .bit_and) return rvalue(lhs);
        if (ty == .u32_t and c >= 2 and (c & (c - 1)) == 0) {
            if (op == .div) {
                return try expr_mod.join(low, .shr, .u32_t, lhs, try low.constant(.{ .int = @ctz(c) }, .u32_t));
            }
            if (op == .rem) {
                return try expr_mod.join(low, .bit_and, .u32_t, lhs, try low.constant(.{ .int = c - 1 }, .u32_t));
            }
        }
    }
    if (lhs.value) |a| {
        const c = a.int;
        if (c == 0 and (op == .add or op == .bit_or or op == .bit_xor)) return rvalue(rhs);
        if (c == 1 and op == .mul) return rvalue(rhs);
        if (c == 0xffff_ffff and op == .bit_and) return rvalue(rhs);
    }
    return null;
}

pub fn tryOptimizeVectorOp(low: *Lowerer, op: BinOp, res_ty: Ty, lhs: Expr, rhs: Expr) CompileError!?Expr {
    if (lhs.ty == res_ty and rhs.ty == .f32_t) {
        if (rhs.value) |b| {
            if (b.float == 1.0 and (op == .mul or op == .div)) return rvalue(lhs);
            if (op == .div) if (exactPow2Recip(b.float)) |recip| {
                return try expr_mod.join(low, .mul, res_ty, lhs, try low.constant(.{ .float = recip }, .f32_t));
            };
        }
    }
    if (rhs.ty == res_ty and lhs.ty == .f32_t) {
        if (lhs.value) |a| {
            if (a.float == 1.0 and op == .mul) return rvalue(rhs);
        }
    }
    return null;
}
