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
const rng = @import("wasm_rng.zig");

const SlabType = pir.SlabType;
const FuncCompiler = ctx_mod.FuncCompiler;
const CompileError = ctx_mod.CompileError;
const ExprVal = lit_mod.ExprVal;

fn expectComma(fc: *FuncCompiler) CompileError!void {
    if (fc.peek() != .comma) return error.ArityMismatch;
    fc.pos += 1;
}

fn expectCloseParen(fc: *FuncCompiler) CompileError!void {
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
        try expectCloseParen(fc);
        return .{ .ty = target };
    }

    // Table row allocator: `insert(tbl)` -> packed Handle `(gen << 16) | slot`, increments `tbl.len`
    if (std.mem.eql(u8, name, "insert")) {
        return compileInsert(fc);
    }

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
        try expectCloseParen(fc);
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
        try expectCloseParen(fc);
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
        try expectCloseParen(fc);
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
        try expectCloseParen(fc);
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
        try expectCloseParen(fc);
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
        try expectCloseParen(fc);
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

    if (std.mem.eql(u8, name, "sin") or std.mem.eql(u8, name, "cos") or std.mem.eql(u8, name, "exp")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        try expr.compileExprAs(fc, .f32_t);
        try expectCloseParen(fc);
        if (std.mem.eql(u8, name, "sin")) try ext.call(&fc.fb, fc.math_helpers.sin.?)
        else if (std.mem.eql(u8, name, "cos")) try ext.call(&fc.fb, fc.math_helpers.cos.?)
        else try ext.call(&fc.fb, fc.math_helpers.exp.?);
        return .{ .ty = .f32_t };
    }

    // 2-arg deterministic float intrinsics (`atan2`, `pow`)
    if (std.mem.eql(u8, name, "atan2") or std.mem.eql(u8, name, "pow")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        try expr.compileExprAs(fc, .f32_t);
        try expectComma(fc);
        try expr.compileExprAs(fc, .f32_t);
        try expectCloseParen(fc);
        try ext.call(&fc.fb, if (name[0] == 'a') fc.math_helpers.atan2.? else fc.math_helpers.pow.?);
        return .{ .ty = .f32_t };
    }

    if (std.mem.eql(u8, name, "abs")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        const val = try expr.compileExprVal(fc, null);
        if (val.ty == .void_t) return error.TypeMismatch;
        try expectCloseParen(fc);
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
        try expectCloseParen(fc);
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
        try expectCloseParen(fc);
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
                try expr.compileExprAs(fc, param.scalar_type);
            }
            pi += 1;
            if (fc.peek() == .comma) fc.pos += 1 else break;
        }
        if (pi != callee.params.items.len) return error.ArityMismatch;
        try expectCloseParen(fc);
        try ext.call(&fc.fb, callee.wasm_func_idx);
        return .{ .ty = callee.ret_type, .is_handle = callee.ret_is_handle };
    }

    return error.UnknownFunction;
}

fn compileInsert(fc: *FuncCompiler) CompileError!ExprVal {
    if (!pir.isContextualIdentTag(fc.peek())) return fc.fail(error.ArityMismatch);
    const tbl = fc.findTableRef(fc.sliceAt(fc.pos)) orelse return fc.fail(error.UnknownIdentifier);
    fc.pos += 1;
    try expectCloseParen(fc);

    const l_slot = try fc.scratchI32A();
    const l_gen = try fc.scratchI32B();

    // l_slot = load_u32(base)
    try fc.fb.i32Const(0);
    try fc.fb.i32Load(2, tbl.base_offset);
    try fc.fb.localTee(l_slot);
    try fc.fb.i32Const(@bitCast(tbl.capacity));
    try fc.fb.i32GeU();
    try fc.fb.ifBlock(.void);
    if (tbl.policy == .ring) {
        // l_slot = ring_cursor; ring_cursor = (l_slot + 1) % cap
        try fc.fb.i32Const(0);
        try fc.fb.i32Load(2, tbl.base_offset + 4);
        try fc.fb.localSet(l_slot);
        try fc.fb.i32Const(0);
        try fc.fb.localGet(l_slot);
        try fc.fb.i32Const(1);
        try fc.fb.i32Add();
        try fc.fb.i32Const(@bitCast(tbl.capacity));
        try ext.i32RemU(&fc.fb);
        try fc.fb.i32Store(2, tbl.base_offset + 4);
    } else {
        try ext.unreachableOp(&fc.fb);
    }
    try fc.fb.elseBlock();
    // tbl.len = l_slot + 1
    try fc.fb.i32Const(0);
    try fc.fb.localGet(l_slot);
    try fc.fb.i32Const(1);
    try fc.fb.i32Add();
    try fc.fb.i32Store(2, tbl.base_offset);
    // tbl.order[l_slot] = l_slot
    try fc.fb.localGet(l_slot);
    try fc.fb.i32Const(1);
    try fc.fb.i32Shl();
    try fc.fb.localGet(l_slot);
    try ext.i32Store16(&fc.fb, 1, tbl.order_offset);
    try fc.fb.end();

    // l_gen = (gens[l_slot] + 1) & 0xFFFF; if (l_gen == 0) l_gen = 1; gens[l_slot] = l_gen
    try fc.fb.localGet(l_slot);
    try fc.fb.i32Const(1);
    try fc.fb.i32Shl();
    try fc.fb.i32Load16U(1, tbl.gens_offset);
    try fc.fb.i32Const(1);
    try fc.fb.i32Add();
    try fc.fb.i32Const(0xFFFF);
    try fc.fb.i32And();
    try fc.fb.localTee(l_gen);
    try fc.fb.i32Eqz();
    try fc.fb.ifBlock(.void);
    try fc.fb.i32Const(1);
    try fc.fb.localSet(l_gen);
    try fc.fb.end();

    try fc.fb.localGet(l_slot);
    try fc.fb.i32Const(1);
    try fc.fb.i32Shl();
    try fc.fb.localGet(l_gen);
    try ext.i32Store16(&fc.fb, 1, tbl.gens_offset);

    // Return packed handle: (l_gen << 16) | (l_slot & 0xFFFF)
    try fc.fb.localGet(l_gen);
    try fc.fb.i32Const(16);
    try fc.fb.i32Shl();
    try fc.fb.localGet(l_slot);
    try fc.fb.i32Const(0xFFFF);
    try fc.fb.i32And();
    try ext.i32Or(&fc.fb);
    return .{ .ty = .u32_t, .is_handle = true };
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
