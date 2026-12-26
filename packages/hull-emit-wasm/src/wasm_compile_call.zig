//! Function call, cast, `insert(t)`, and deterministic math intrinsic compiler
//! (`f32`/`f64`/`i32`/`u32`/`i64`/`u64`/`bool`, `sqrt`, `abs`, `min`, `max`, `floor`, `ceil`,
//! `trunc`, `clamp`, `sin`, `cos`, `exp`, `atan2`, `insert`, and user `fn`/`action`).
//! Strictly validates arity & non-void argument types, failing closed on unknown functions.
//! Pure Layer 1: ZERO external deps, ZERO `slab_sys`.

const std = @import("std");
const ext = @import("wasm_enc_ext.zig");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const expr = @import("wasm_compile_expr.zig");
const lit_mod = @import("wasm_literal.zig");
const atomic = @import("wasm_compile_atomic.zig");
const select_mod = @import("wasm_compile_select.zig");
const handle_mod = @import("wasm_compile_handle.zig");
const rng = @import("wasm_rng.zig");

const SlabType = pir.SlabType;
const FuncCompiler = ctx_mod.FuncCompiler;
const CompileError = ctx_mod.CompileError;
const ExprVal = lit_mod.ExprVal;

fn expectComma(fc: *FuncCompiler) CompileError!void {
    if (fc.peek() != .comma) return error.ArityMismatch;
    fc.pos += 1;
}

fn expectCloseParen(fc: *FuncCompiler, allow_trailing_comma: bool) CompileError!void {
    if (allow_trailing_comma and fc.peek() == .comma) fc.pos += 1;
    if (fc.peek() != .r_paren) return error.ArityMismatch;
    fc.pos += 1;
}

pub fn compileCall(fc: *FuncCompiler, name: []const u8) CompileError!ExprVal {
    fc.pos += 1; // consume '('

    // Casts: f32(x), f64(x), i32(x), u32(x), i64(x), u64(x), bool(x), some(x)
    if (std.mem.eql(u8, name, "f32") or std.mem.eql(u8, name, "f64") or
        std.mem.eql(u8, name, "i32") or std.mem.eql(u8, name, "u32") or
        std.mem.eql(u8, name, "i64") or std.mem.eql(u8, name, "u64") or
        std.mem.eql(u8, name, "bool") or std.mem.eql(u8, name, "some"))
    {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        const target = if (std.mem.eql(u8, name, "some")) SlabType.i32_t else pir.parseScalarTypeName(name);
        const val = try expr.compileExprVal(fc, target);
        if (val.ty == .void_t) return error.TypeMismatch;
        try fc.coerce(val.ty, target);
        try expectCloseParen(fc, true);
        return .{ .ty = target };
    }

    // Table row lifecycle intrinsics: `insert(tbl)`, `alive(tbl, h)`, `delete(tbl, h)`
    if (std.mem.eql(u8, name, "insert")) return handle_mod.compileInsert(fc);
    if (std.mem.eql(u8, name, "alive")) return handle_mod.compileAlive(fc);
    if (std.mem.eql(u8, name, "delete")) return handle_mod.compileDelete(fc);

    if (std.mem.eql(u8, name, "atomic_add")) return atomic.compileAtomicAdd(fc);
    if (std.mem.eql(u8, name, "select")) return select_mod.compileSelect(fc);
    if (try rng.compileCall(fc, name)) |result| return result;

    // 1-arg float intrinsics
    if (std.mem.eql(u8, name, "sqrt") or std.mem.eql(u8, name, "floor") or
        std.mem.eql(u8, name, "ceil") or std.mem.eql(u8, name, "round") or std.mem.eql(u8, name, "trunc"))
    {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        const val = try expr.compileExprVal(fc, null);
        if (val.ty == .void_t) return error.TypeMismatch;
        try expectCloseParen(fc, true);
        if (val.ty == .f64_t) {
            if (std.mem.eql(u8, name, "sqrt")) try ext.f64Sqrt(&fc.fb)
            else if (std.mem.eql(u8, name, "floor")) try ext.f64Floor(&fc.fb)
            else if (std.mem.eql(u8, name, "ceil")) try ext.f64Ceil(&fc.fb)
            else if (std.mem.eql(u8, name, "round")) try ext.f64Nearest(&fc.fb)
            else try ext.f64Trunc(&fc.fb);
            return .{ .ty = .f64_t };
        }
        try fc.coerce(val.ty, .f32_t);
        if (std.mem.eql(u8, name, "sqrt")) try ext.f32Sqrt(&fc.fb)
        else if (std.mem.eql(u8, name, "floor")) try ext.f32Floor(&fc.fb)
        else if (std.mem.eql(u8, name, "ceil")) try ext.f32Ceil(&fc.fb)
        else if (std.mem.eql(u8, name, "round")) try ext.f32Nearest(&fc.fb)
        else try ext.f32Trunc(&fc.fb);
        return .{ .ty = .f32_t };
    }

    if (std.mem.eql(u8, name, "fract")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        try expr.compileExprAs(fc, .f32_t);
        try expectCloseParen(fc, true);
        const ta = try fc.scratchF32A();
        try fc.fb.localTee(ta);
        try fc.fb.localGet(ta);
        try ext.f32Floor(&fc.fb);
        try fc.fb.f32Sub();
        return .{ .ty = .f32_t };
    }

    if (std.mem.eql(u8, name, "sign")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        try expr.compileExprAs(fc, .f32_t);
        try expectCloseParen(fc, true);
        const ta = try fc.scratchF32A();
        try fc.fb.localTee(ta);
        try fc.fb.f32Const(0.0);
        try fc.fb.f32Gt();
        try fc.fb.ifBlock(.f32);
        try fc.fb.f32Const(1.0);
        try fc.fb.elseBlock();
        try fc.fb.localGet(ta);
        try fc.fb.f32Const(0.0);
        try fc.fb.f32Lt();
        try fc.fb.ifBlock(.f32);
        try fc.fb.f32Const(-1.0);
        try fc.fb.elseBlock();
        try fc.fb.f32Const(0.0);
        try fc.fb.end();
        try fc.fb.end();
        return .{ .ty = .f32_t };
    }

    if (std.mem.eql(u8, name, "fma")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        try expr.compileExprAs(fc, .f32_t);
        try expectComma(fc);
        try expr.compileExprAs(fc, .f32_t);
        try fc.fb.f32Mul();
        try expectComma(fc);
        try expr.compileExprAs(fc, .f32_t);
        try expectCloseParen(fc, true);
        try fc.fb.f32Add();
        return .{ .ty = .f32_t };
    }

    if (std.mem.eql(u8, name, "mix")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        const la = try fc.allocLocal(.f32);
        try expr.compileExprAs(fc, .f32_t);
        try fc.fb.localTee(la);
        try expectComma(fc);
        try expr.compileExprAs(fc, .f32_t);
        try fc.fb.localGet(la);
        try fc.fb.f32Sub();
        try expectComma(fc);
        try expr.compileExprAs(fc, .f32_t);
        try expectCloseParen(fc, true);
        try fc.fb.f32Mul();
        try fc.fb.f32Add();
        return .{ .ty = .f32_t };
    }

    if (std.mem.eql(u8, name, "smoothstep")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        const le0 = try fc.allocLocal(.f32);
        const le1 = try fc.allocLocal(.f32);
        const lt = try fc.allocLocal(.f32);
        try expr.compileExprAs(fc, .f32_t);
        try fc.fb.localSet(le0);
        try expectComma(fc);
        try expr.compileExprAs(fc, .f32_t);
        try fc.fb.localSet(le1);
        try expectComma(fc);
        try expr.compileExprAs(fc, .f32_t);
        try expectCloseParen(fc, true);
        try fc.fb.localGet(le0);
        try fc.fb.f32Sub();
        try fc.fb.localGet(le1);
        try fc.fb.localGet(le0);
        try fc.fb.f32Sub();
        try ext.f32Div(&fc.fb);
        try fc.fb.f32Const(0.0);
        try fc.fb.f32Max();
        try fc.fb.f32Const(1.0);
        try fc.fb.f32Min();
        try fc.fb.localTee(lt);
        try fc.fb.localGet(lt);
        try fc.fb.f32Mul();
        try fc.fb.f32Const(3.0);
        try fc.fb.f32Const(2.0);
        try fc.fb.localGet(lt);
        try fc.fb.f32Mul();
        try fc.fb.f32Sub();
        try fc.fb.f32Mul();
        return .{ .ty = .f32_t };
    }

    if (std.mem.eql(u8, name, "sin") or std.mem.eql(u8, name, "cos") or
        std.mem.eql(u8, name, "exp") or std.mem.eql(u8, name, "exp2") or
        std.mem.eql(u8, name, "log") or std.mem.eql(u8, name, "log2") or
        std.mem.eql(u8, name, "tanh"))
    {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        try expr.compileExprAs(fc, .f32_t);
        try expectCloseParen(fc, true);
        const callee_idx = if (std.mem.eql(u8, name, "sin")) fc.math_helpers.sin.?
        else if (std.mem.eql(u8, name, "cos")) fc.math_helpers.cos.?
        else if (std.mem.eql(u8, name, "exp")) fc.math_helpers.exp.?
        else if (std.mem.eql(u8, name, "exp2")) fc.math_helpers.exp2.?
        else if (std.mem.eql(u8, name, "log")) fc.math_helpers.log.?
        else if (std.mem.eql(u8, name, "log2")) fc.math_helpers.log2.?
        else fc.math_helpers.tanh.?;
        try ext.call(&fc.fb, callee_idx);
        return .{ .ty = .f32_t };
    }

    if (std.mem.eql(u8, name, "bitcast_u32")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        const val = try expr.compileExprVal(fc, .f32_t);
        try expectCloseParen(fc, true);
        if (val.ty == .f32_t) {
            try ext.i32ReinterpretF32(&fc.fb);
        } else if (val.ty != .i32_t and val.ty != .u32_t) {
            return error.TypeMismatch;
        }
        return .{ .ty = .u32_t };
    }

    if (std.mem.eql(u8, name, "bitcast_f32")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        const val = try expr.compileExprVal(fc, .u32_t);
        try expectCloseParen(fc, true);
        if (val.ty == .i32_t or val.ty == .u32_t) {
            try ext.f32ReinterpretI32(&fc.fb);
        } else if (val.ty != .f32_t) {
            return error.TypeMismatch;
        }
        return .{ .ty = .f32_t };
    }

    if (std.mem.eql(u8, name, "f32_to_f16")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        try expr.compileExprAs(fc, .f32_t);
        try expectCloseParen(fc, true);
        try ext.call(&fc.fb, fc.math_helpers.f32_to_f16.?);
        return .{ .ty = .u32_t };
    }

    if (std.mem.eql(u8, name, "f16_to_f32")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        try expr.compileExprAs(fc, .u32_t);
        try expectCloseParen(fc, true);
        try ext.call(&fc.fb, fc.math_helpers.f16_to_f32.?);
        return .{ .ty = .f32_t };
    }

    // 2-arg deterministic float intrinsics (`atan2`, `pow`)
    if (std.mem.eql(u8, name, "atan2") or std.mem.eql(u8, name, "pow")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        try expr.compileExprAs(fc, .f32_t);
        try expectComma(fc);
        try expr.compileExprAs(fc, .f32_t);
        try expectCloseParen(fc, true);
        try ext.call(&fc.fb, if (name[0] == 'a') fc.math_helpers.atan2.? else fc.math_helpers.pow.?);
        return .{ .ty = .f32_t };
    }

    if (std.mem.eql(u8, name, "abs")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        const val = try expr.compileExprVal(fc, null);
        if (val.ty == .void_t) return error.TypeMismatch;
        try expectCloseParen(fc, true);
        if (val.ty == .f32_t) { try ext.f32Abs(&fc.fb); return .{ .ty = .f32_t }; }
        if (val.ty == .f64_t) { try ext.f64Abs(&fc.fb); return .{ .ty = .f64_t }; }
        if (val.ty == .u32_t or val.ty == .u64_t) return .{ .ty = val.ty };
        if (val.ty == .i64_t) {
            const ta = try fc.scratchI64A();
            try fc.fb.localTee(ta);
            try ext.i64Const(&fc.fb, 0);
            try fc.fb.localGet(ta);
            try ext.i64Sub(&fc.fb);
            try fc.fb.localGet(ta);
            try ext.i64Const(&fc.fb, 0);
            try ext.i64GeS(&fc.fb);
            try fc.fb.select();
            return .{ .ty = .i64_t };
        }
        const ta = try fc.scratchI32A();
        try fc.fb.localTee(ta);
        try fc.fb.i32Const(0);
        try fc.fb.localGet(ta);
        try fc.fb.i32Sub();
        try fc.fb.localGet(ta);
        try fc.fb.i32Const(0);
        try fc.fb.i32GeS();
        try fc.fb.select();
        return .{ .ty = .i32_t };
    }

    if (std.mem.eql(u8, name, "min") or std.mem.eql(u8, name, "max")) {
        const is_min = name[1] == 'i';
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        const va = try expr.compileExprVal(fc, null);
        try expectComma(fc);
        const vb = try expr.compileExprVal(fc, if (!va.is_int_lit) va.ty else null);
        try expectCloseParen(fc, true);
        return emitMinMax(fc, is_min, va, vb);
    }

    if (std.mem.eql(u8, name, "clamp")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        const vx = try expr.compileExprVal(fc, null);
        try expectComma(fc);
        const vlo = try expr.compileExprVal(fc, if (!vx.is_int_lit) vx.ty else null);
        const v1 = try emitMinMax(fc, false, vx, vlo);
        try expectComma(fc);
        const vhi = try expr.compileExprVal(fc, if (!v1.is_int_lit) v1.ty else null);
        try expectCloseParen(fc, true);
        return emitMinMax(fc, true, v1, vhi);
    }

    // Direct user function / action call (strict arity & table/scalar type validation!)
    if (fc.findFunc(name)) |callee| {
        var pi: usize = 0;
        while (fc.peek() != .r_paren and fc.peek() != .eof) {
            if (pi >= callee.params.items.len) return error.ArityMismatch;
            const param = callee.params.items[pi];
            if (param.table_idx) |expected_ti| {
                if (!pir.isContextualIdentTag(fc.peek())) return fc.fail(error.TypeMismatch);
                const arg_tbl = fc.findTableRefIdx(fc.sliceAt(fc.pos)) orelse return fc.fail(error.TypeMismatch);
                if (arg_tbl != expected_ti) return fc.fail(error.TypeMismatch);
                fc.pos += 1;
            } else {
                const arg_pos = fc.pos;
                const arg_val = try expr.compileExprVal(fc, param.scalar_type);
                if (arg_val.ty == .void_t) return fc.failAt(arg_pos, error.TypeMismatch);
                if (arg_val.is_int_lit and !arg_val.is_nonneg_lit and param.scalar_type.isUnsignedInt()) return fc.failAt(arg_pos, error.TypeMismatch);
                if (param.is_handle) {
                    handle_mod.checkHandleTarget(param.handle_target, arg_val.is_handle, arg_val.handle_target) catch |e| return fc.failAt(arg_pos, e);
                }
                handle_mod.checkEnumCompat(param.enum_name, arg_val.enum_name) catch |e| return fc.failAt(arg_pos, e);
                try fc.coerce(arg_val.ty, param.scalar_type);
            }
            pi += 1;
            if (fc.peek() == .comma) fc.pos += 1 else break;
        }
        if (pi != callee.params.items.len) return error.ArityMismatch;
        try expectCloseParen(fc, false);
        try ext.call(&fc.fb, callee.wasm_func_idx);
        return .{
            .ty = callee.ret_type,
            .is_handle = callee.ret_is_handle,
            .handle_target = callee.ret_handle_target,
            .enum_name = callee.ret_enum_name,
        };
    }

    return error.UnknownFunction;
}

fn emitMinMax(fc: *FuncCompiler, is_min: bool, va: ExprVal, vb: ExprVal) CompileError!ExprVal {
    if (va.ty == .void_t or vb.ty == .void_t) return error.TypeMismatch;
    if (va.ty == .f64_t or vb.ty == .f64_t) {
        if (va.ty != .f64_t) {
            const tmp = try fc.scratchF64A();
            try fc.fb.localSet(tmp);
            try fc.coerce(va.ty, .f64_t);
            try fc.fb.localGet(tmp);
        } else if (vb.ty != .f64_t) {
            try fc.coerce(vb.ty, .f64_t);
        }
        if (is_min) try ext.f64Min(&fc.fb) else try ext.f64Max(&fc.fb);
        return .{ .ty = .f64_t };
    }
    if (va.ty == .f32_t or vb.ty == .f32_t) {
        if (va.ty != .f32_t) {
            const tmp = try fc.scratchF32A();
            try fc.fb.localSet(tmp);
            try fc.coerce(va.ty, .f32_t);
            try fc.fb.localGet(tmp);
        } else if (vb.ty != .f32_t) {
            try fc.coerce(vb.ty, .f32_t);
        }
        if (is_min) try fc.fb.f32Min() else try fc.fb.f32Max();
        return .{ .ty = .f32_t };
    }

    var ta = va.ty;
    var tb = vb.ty;
    if (va.is_int_lit and !vb.is_int_lit) {
        if (tb.isUnsignedInt() and !va.is_nonneg_lit) return error.TypeMismatch;
        if (tb.is64() and !ta.is64()) {
            const tmp = try fc.scratchI64A();
            try fc.fb.localSet(tmp);
            try fc.coerce(ta, tb);
            try fc.fb.localGet(tmp);
        }
        ta = tb;
    } else if (vb.is_int_lit and !va.is_int_lit) {
        if (ta.isUnsignedInt() and !vb.is_nonneg_lit) return error.TypeMismatch;
        if (ta.is64() and !tb.is64()) try fc.coerce(tb, ta);
        tb = ta;
    }
    if ((ta.isSignedInt() and tb.isUnsignedInt()) or (ta.isUnsignedInt() and tb.isSignedInt())) return error.TypeMismatch;
    if (ta.is64() != tb.is64()) return error.TypeMismatch;

    const unsigned = ta.isUnsignedInt();
    if (ta.is64()) {
        const lb = try fc.scratchI64B();
        const la = try fc.scratchI64A();
        try fc.fb.localSet(lb);
        try fc.fb.localSet(la);
        try fc.fb.localGet(la);
        try fc.fb.localGet(lb);
        try fc.fb.localGet(la);
        try fc.fb.localGet(lb);
        if (is_min) {
            if (unsigned) try ext.i64LtU(&fc.fb) else try ext.i64LtS(&fc.fb);
        } else {
            if (unsigned) try ext.i64GtU(&fc.fb) else try ext.i64GtS(&fc.fb);
        }
        try fc.fb.select();
        return .{ .ty = ta };
    }

    const lb = try fc.scratchI32B();
    const la = try fc.scratchI32A();
    try fc.fb.localSet(lb);
    try fc.fb.localSet(la);
    try fc.fb.localGet(la);
    try fc.fb.localGet(lb);
    try fc.fb.localGet(la);
    try fc.fb.localGet(lb);
    if (is_min) {
        if (unsigned) try fc.fb.i32LtU() else try fc.fb.i32LtS();
    } else {
        if (unsigned) try fc.fb.i32GtU() else try fc.fb.i32GtS();
    }
    try fc.fb.select();
    return .{ .ty = ta };
}
