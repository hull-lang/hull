//! Branchless `select(on_false, on_true, cond)` builtin compiler for `.hull` -> Wasm32.
//! Matches Hull's WGSL & Rust argument order `(on_false, on_true, cond)`, evaluating
//! arguments left-to-right and emitting Wasm `select` (`0x1B`) so `wasm_simd_vec.zig`
//! can auto-vectorize `f32` comparisons to portable `f32x4.<cmp>` + `v128.bitselect`.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const expr = @import("wasm_compile_expr.zig");
const lit_mod = @import("wasm_literal.zig");

const SlabType = pir.SlabType;
const FuncCompiler = ctx_mod.FuncCompiler;
const CompileError = ctx_mod.CompileError;
const ExprVal = lit_mod.ExprVal;

fn expectComma(fc: *FuncCompiler) CompileError!void {
    if (fc.peek() != .comma) return error.ArityMismatch;
    fc.pos += 1;
}

fn expectCloseParen(fc: *FuncCompiler) CompileError!void {
    if (fc.peek() == .comma) fc.pos += 1;
    if (fc.peek() != .r_paren) return error.ArityMismatch;
    fc.pos += 1;
}

fn commonType(a: ExprVal, b: ExprVal) CompileError!SlabType {
    if (a.ty == .void_t or b.ty == .void_t) return error.TypeMismatch;
    if (a.ty == b.ty) return a.ty;
    if (a.ty == .f64_t or b.ty == .f64_t) return .f64_t;
    if (a.ty == .f32_t or b.ty == .f32_t) return .f32_t;
    if (a.is_int_lit and !b.is_int_lit) {
        if (b.ty.isUnsignedInt() and !a.is_nonneg_lit) return error.TypeMismatch;
        return b.ty;
    }
    if (b.is_int_lit and !a.is_int_lit) {
        if (a.ty.isUnsignedInt() and !b.is_nonneg_lit) return error.TypeMismatch;
        return a.ty;
    }
    if ((a.ty.isSignedInt() and b.ty.isUnsignedInt()) or (a.ty.isUnsignedInt() and b.ty.isSignedInt())) return error.TypeMismatch;
    if (a.ty.is64() != b.ty.is64()) return error.TypeMismatch;
    return a.ty;
}

pub fn compileSelect(fc: *FuncCompiler) CompileError!ExprVal {
    if (fc.peek() == .r_paren) return error.ArityMismatch;
    const vf = try expr.compileExprVal(fc, null);
    const vf_wt = vf.ty.toWasm() orelse return error.TypeMismatch;
    const lf = try fc.allocLocal(vf_wt);
    try fc.fb.localSet(lf);

    try expectComma(fc);
    const vt = try expr.compileExprVal(fc, if (!vf.is_int_lit) vf.ty else null);
    const res_ty = try commonType(vf, vt);
    try fc.coerce(vt.ty, res_ty);

    try fc.fb.localGet(lf);
    try fc.coerce(vf.ty, res_ty);

    try expectComma(fc);
    const vc = try expr.compileExprVal(fc, .bool_t);
    if (vc.ty == .void_t) return error.TypeMismatch;
    try fc.coerce(vc.ty, .bool_t);
    try expectCloseParen(fc);

    try fc.fb.select();
    return .{ .ty = res_ty, .is_handle = vf.is_handle and vt.is_handle };
}
