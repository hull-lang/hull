//! `atomic_add(Table.col[i], value)` for Wasm32. A `@compute fn` body runs one invocation at a time
//! on the CPU, so a load, a wrapping add, and a store give the same result as WGSL `atomicAdd`.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const ctx_mod = @import("wasm_compile_ctx.zig");
const expr = @import("wasm_compile_expr.zig");
const lit_mod = @import("wasm_literal.zig");
const pir = @import("wasm_prog_ir.zig");

const CompileError = ctx_mod.CompileError;
const ExprVal = lit_mod.ExprVal;
const FuncCompiler = ctx_mod.FuncCompiler;

/// Compiles the arguments after `(` and leaves the old column value on the stack.
pub fn compileAtomicAdd(fc: *FuncCompiler) CompileError!ExprVal {
    if (!fc.cur_func.is_compute) return fc.fail(error.AtomicTarget);
    _ = fc.peek();
    const target_tok = fc.pos;
    if (!pir.isContextualIdentTag(fc.peek())) return fc.fail(error.AtomicTarget);
    const tbl = fc.findTableRef(fc.sliceAt(fc.pos)) orelse return fc.fail(error.AtomicTarget);
    fc.pos += 1;
    if (fc.peek() != .dot) return fc.failAt(target_tok, error.AtomicTarget);
    fc.pos += 1;
    if (!pir.isWordTag(fc.peek())) return fc.fail(error.AtomicTarget);
    const col = tbl.findColumn(fc.sliceAt(fc.pos)) orelse return fc.fail(error.UnknownColumn);
    fc.pos += 1;
    if (!col.is_atomic or fc.peek() != .l_bracket) return fc.failAt(target_tok, error.AtomicTarget);
    fc.pos += 1;

    try expr.compileExprAs(fc, .i32_t);
    if (fc.peek() != .r_bracket) return fc.fail(error.InvalidSyntax);
    fc.pos += 1;
    try fc.emitBoundsCheck(col.len);
    try fc.emitStrideScale(col.elem_size);
    const addr = try fc.allocLocal(.i32);
    try fc.fb.localSet(addr);

    if (fc.peek() != .comma) return fc.fail(error.ArityMismatch);
    fc.pos += 1;
    if (fc.peek() == .r_paren) return fc.fail(error.ArityMismatch);
    // The value can contain another `atomic_add` on the same cell. WGSL evaluates it before the load.
    const ty: pir.SlabType = if (col.elem_type == .u32_t) .u32_t else .i32_t;
    try expr.compileExprAs(fc, ty);
    const value = try fc.allocLocal(.i32);
    try fc.fb.localSet(value);
    if (fc.peek() == .comma) fc.pos += 1;
    if (fc.peek() != .r_paren) return fc.fail(error.ArityMismatch);
    fc.pos += 1;

    const old = try fc.allocLocal(.i32);
    try fc.fb.localGet(addr);
    try fc.fb.localGet(addr);
    try fc.fb.i32Load(2, col.abs_offset);
    try fc.fb.localTee(old);
    try fc.fb.localGet(value);
    try fc.fb.i32Add();
    try fc.fb.i32Store(2, col.abs_offset);
    try fc.fb.localGet(old);
    return .{ .ty = ty };
}
