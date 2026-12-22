//! Binary operator type resolution & Wasm32/64 instruction emission for `.hull` expressions.
//! Handles bidirectional integer literal adoption, strict signed/unsigned mismatch rejection,
//! float-on-bitwise rejection, and native i32/u32/i64/u64/f32/f64 arithmetic & comparisons.
//! Pure Layer 1: ZERO external deps, ZERO `slab_sys`.

const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const ext = @import("wasm_enc_ext.zig");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const lit_mod = @import("wasm_literal.zig");
const handle_mod = @import("wasm_compile_handle.zig");

const AssignOp = ir.tok_util.AssignOp;

const SlabType = pir.SlabType;
const FuncCompiler = ctx_mod.FuncCompiler;
const CompileError = ctx_mod.CompileError;
const ExprVal = lit_mod.ExprVal;

pub const BinOp = enum {
    or_op,
    and_op,
    bit_or,
    bit_xor,
    bit_and,
    eq,
    ne,
    lt,
    le,
    gt,
    ge,
    shl,
    shr,
    add,
    sub,
    mul,
    div,
    rem,

    pub fn prec(self: BinOp) u8 {
        return switch (self) {
            .or_op => 1,
            .and_op => 2,
            .bit_or => 3,
            .bit_xor => 4,
            .bit_and => 5,
            .eq, .ne => 6,
            .lt, .le, .gt, .ge => 7,
            .shl, .shr => 8,
            .add, .sub => 9,
            .mul, .div, .rem => 10,
        };
    }
};

pub const PeekedOp = struct { op: BinOp, tok_count: usize };

/// Reads the binary operator at `pos`. `<<` and `>>` are two adjacent tokens.
pub fn binOpAt(tags: []const syntax.lexer.Tag, starts: []const u32, pos: usize, limit: usize) ?PeekedOp {
    if (pos >= limit) return null;
    const t = tags[pos];
    const doubled = pos + 1 < limit and tags[pos + 1] == t and starts[pos] + 1 == starts[pos + 1];
    return switch (t) {
        .kw_or => .{ .op = .or_op, .tok_count = 1 },
        .kw_and => .{ .op = .and_op, .tok_count = 1 },
        .pipe => .{ .op = .bit_or, .tok_count = 1 },
        .caret => .{ .op = .bit_xor, .tok_count = 1 },
        .amp => .{ .op = .bit_and, .tok_count = 1 },
        .eq_eq => .{ .op = .eq, .tok_count = 1 },
        .bang_eq => .{ .op = .ne, .tok_count = 1 },
        .lt_eq => .{ .op = .le, .tok_count = 1 },
        .gt_eq => .{ .op = .ge, .tok_count = 1 },
        .lt => if (doubled) .{ .op = .shl, .tok_count = 2 } else .{ .op = .lt, .tok_count = 1 },
        .gt => if (doubled) .{ .op = .shr, .tok_count = 2 } else .{ .op = .gt, .tok_count = 1 },
        .plus => .{ .op = .add, .tok_count = 1 },
        .minus => .{ .op = .sub, .tok_count = 1 },
        .star => .{ .op = .mul, .tok_count = 1 },
        .slash => .{ .op = .div, .tok_count = 1 },
        .percent => .{ .op = .rem, .tok_count = 1 },
        else => null,
    };
}

fn promoteLhsTo(fc: *FuncCompiler, lhs_ty: SlabType, rhs_ty: SlabType, target: SlabType) CompileError!void {
    switch (rhs_ty) {
        .f64_t => {
            const tmp = try fc.scratchF64A();
            try fc.fb.localSet(tmp);
            try fc.coerce(lhs_ty, target);
            try fc.fb.localGet(tmp);
        },
        .f32_t => {
            const tmp = try fc.scratchF32A();
            try fc.fb.localSet(tmp);
            try fc.coerce(lhs_ty, target);
            try fc.fb.localGet(tmp);
        },
        .i64_t, .u64_t => {
            const tmp = try fc.scratchI64A();
            try fc.fb.localSet(tmp);
            try fc.coerce(lhs_ty, target);
            try fc.fb.localGet(tmp);
        },
        else => {
            const tmp = try fc.scratchI32A();
            try fc.fb.localSet(tmp);
            try fc.coerce(lhs_ty, target);
            try fc.fb.localGet(tmp);
        },
    }
}

fn resolveIntPair(fc: *FuncCompiler, lhs: ExprVal, rhs: ExprVal) CompileError!SlabType {
    var lt = lhs.ty;
    var rt = rhs.ty;

    if (lhs.is_int_lit and !rhs.is_int_lit) {
        if (rt.isUnsignedInt() and !lhs.is_nonneg_lit) return error.TypeMismatch;
        if (rt.is64() and !lt.is64()) try promoteLhsTo(fc, lt, rt, rt);
        lt = rt;
    } else if (rhs.is_int_lit and !lhs.is_int_lit) {
        if (lt.isUnsignedInt() and !rhs.is_nonneg_lit) return error.TypeMismatch;
        if (lt.is64() and !rt.is64()) try fc.coerce(rt, lt);
        rt = lt;
    } else if (lhs.is_int_lit and rhs.is_int_lit) {
        if (lt.is64() and !rt.is64()) {
            try fc.coerce(rt, lt);
            rt = lt;
        } else if (rt.is64() and !lt.is64()) {
            try promoteLhsTo(fc, lt, rt, rt);
            lt = rt;
        } else if (lt == .u32_t and rt == .i32_t and rhs.is_nonneg_lit) {
            rt = .u32_t;
        } else if (rt == .u32_t and lt == .i32_t and lhs.is_nonneg_lit) {
            lt = .u32_t;
        }
    }

    if ((lt.isSignedInt() and rt.isUnsignedInt()) or (lt.isUnsignedInt() and rt.isSignedInt())) {
        return error.TypeMismatch;
    }
    if (lt.is64() != rt.is64()) return error.TypeMismatch;
    return if (lt == .bool_t and rt != .bool_t) rt else lt;
}

pub fn emitBinaryOp(fc: *FuncCompiler, op: BinOp, lhs: ExprVal, rhs: ExprVal) CompileError!ExprVal {
    if (lhs.is_handle and rhs.is_handle) try handle_mod.checkHandleTarget(lhs.handle_target, true, rhs.handle_target);
    try handle_mod.checkEnumCompat(lhs.enum_name, rhs.enum_name);
    switch (op) {
        .bit_and, .bit_or, .bit_xor, .shl, .shr => {
            if (lhs.ty.isFloat() or rhs.ty.isFloat()) return error.TypeMismatch;
            const ty = try resolveIntPair(fc, lhs, rhs);
            if (ty.is64()) {
                switch (op) {
                    .bit_and => try ext.i64And(&fc.fb),
                    .bit_or => try ext.i64Or(&fc.fb),
                    .bit_xor => try ext.i64Xor(&fc.fb),
                    .shl => try ext.i64Shl(&fc.fb),
                    .shr => if (ty == .u64_t) try ext.i64ShrU(&fc.fb) else try ext.i64ShrS(&fc.fb),
                    else => unreachable,
                }
            } else {
                switch (op) {
                    .bit_and => try fc.fb.i32And(),
                    .bit_or => try ext.i32Or(&fc.fb),
                    .bit_xor => try ext.i32Xor(&fc.fb),
                    .shl => try fc.fb.i32Shl(),
                    .shr => if (ty == .u32_t) try fc.fb.i32ShrU() else try ext.i32ShrS(&fc.fb),
                    else => unreachable,
                }
            }
            return .{ .ty = ty };
        },
        else => {},
    }

    if (lhs.ty == .f64_t or rhs.ty == .f64_t) {
        if (lhs.ty != .f64_t) try promoteLhsTo(fc, lhs.ty, rhs.ty, .f64_t)
        else if (rhs.ty != .f64_t) try fc.coerce(rhs.ty, .f64_t);
        return emitFloatOp(fc, op, true);
    }
    if (lhs.ty == .f32_t or rhs.ty == .f32_t) {
        if (lhs.ty != .f32_t) try promoteLhsTo(fc, lhs.ty, rhs.ty, .f32_t)
        else if (rhs.ty != .f32_t) try fc.coerce(rhs.ty, .f32_t);
        return emitFloatOp(fc, op, false);
    }

    const ty = try resolveIntPair(fc, lhs, rhs);
    const unsigned = ty.isUnsignedInt();
    if (ty.is64()) {
        return switch (op) {
            .add => { try ext.i64Add(&fc.fb); return .{ .ty = ty }; },
            .sub => { try ext.i64Sub(&fc.fb); return .{ .ty = ty }; },
            .mul => { try ext.i64Mul(&fc.fb); return .{ .ty = ty }; },
            .div => { if (unsigned) try ext.i64DivU(&fc.fb) else try ext.i64DivS(&fc.fb); return .{ .ty = ty }; },
            .rem => { if (unsigned) try ext.i64RemU(&fc.fb) else try ext.i64RemS(&fc.fb); return .{ .ty = ty }; },
            .eq => { try ext.i64Eq(&fc.fb); return .{ .ty = .bool_t }; },
            .ne => { try ext.i64Ne(&fc.fb); return .{ .ty = .bool_t }; },
            .lt => { if (unsigned) try ext.i64LtU(&fc.fb) else try ext.i64LtS(&fc.fb); return .{ .ty = .bool_t }; },
            .le => { if (unsigned) try ext.i64LeU(&fc.fb) else try ext.i64LeS(&fc.fb); return .{ .ty = .bool_t }; },
            .gt => { if (unsigned) try ext.i64GtU(&fc.fb) else try ext.i64GtS(&fc.fb); return .{ .ty = .bool_t }; },
            .ge => { if (unsigned) try ext.i64GeU(&fc.fb) else try ext.i64GeS(&fc.fb); return .{ .ty = .bool_t }; },
            else => error.TypeMismatch,
        };
    }
    return switch (op) {
        .add => { try fc.fb.i32Add(); return .{ .ty = ty }; },
        .sub => { try fc.fb.i32Sub(); return .{ .ty = ty }; },
        .mul => { try ext.i32Mul(&fc.fb); return .{ .ty = ty }; },
        .div => { if (unsigned) try ext.i32DivU(&fc.fb) else try ext.i32DivS(&fc.fb); return .{ .ty = ty }; },
        .rem => { if (unsigned) try ext.i32RemU(&fc.fb) else try ext.i32RemS(&fc.fb); return .{ .ty = ty }; },
        .eq => { try fc.fb.i32Eq(); return .{ .ty = .bool_t }; },
        .ne => { try fc.fb.i32Ne(); return .{ .ty = .bool_t }; },
        .lt => { if (unsigned) try fc.fb.i32LtU() else try fc.fb.i32LtS(); return .{ .ty = .bool_t }; },
        .le => { if (unsigned) try fc.fb.i32LeU() else try fc.fb.i32LeS(); return .{ .ty = .bool_t }; },
        .gt => { if (unsigned) try fc.fb.i32GtU() else try fc.fb.i32GtS(); return .{ .ty = .bool_t }; },
        .ge => { if (unsigned) try fc.fb.i32GeU() else try fc.fb.i32GeS(); return .{ .ty = .bool_t }; },
        else => error.TypeMismatch,
    };
}

fn emitFloatOp(fc: *FuncCompiler, op: BinOp, is_f64: bool) CompileError!ExprVal {
    const fty: SlabType = if (is_f64) .f64_t else .f32_t;
    if (is_f64) {
        return switch (op) {
            .add => { try ext.f64Add(&fc.fb); return .{ .ty = fty }; },
            .sub => { try ext.f64Sub(&fc.fb); return .{ .ty = fty }; },
            .mul => { try ext.f64Mul(&fc.fb); return .{ .ty = fty }; },
            .div => { try ext.f64Div(&fc.fb); return .{ .ty = fty }; },
            .rem => {
                const tb = try fc.scratchF64A();
                const ta = try fc.allocLocal(.f64);
                try fc.fb.localSet(tb);
                try fc.fb.localTee(ta);
                try fc.fb.localGet(ta);
                try fc.fb.localGet(tb);
                try ext.f64Div(&fc.fb);
                try ext.f64Trunc(&fc.fb);
                try fc.fb.localGet(tb);
                try ext.f64Mul(&fc.fb);
                try ext.f64Sub(&fc.fb);
                return .{ .ty = fty };
            },
            .eq => { try ext.f64Eq(&fc.fb); return .{ .ty = .bool_t }; },
            .ne => { try ext.f64Ne(&fc.fb); return .{ .ty = .bool_t }; },
            .lt => { try ext.f64Lt(&fc.fb); return .{ .ty = .bool_t }; },
            .le => { try ext.f64Le(&fc.fb); return .{ .ty = .bool_t }; },
            .gt => { try ext.f64Gt(&fc.fb); return .{ .ty = .bool_t }; },
            .ge => { try ext.f64Ge(&fc.fb); return .{ .ty = .bool_t }; },
            else => error.TypeMismatch,
        };
    }
    return switch (op) {
        .add => { try fc.fb.f32Add(); return .{ .ty = fty }; },
        .sub => { try fc.fb.f32Sub(); return .{ .ty = fty }; },
        .mul => { try fc.fb.f32Mul(); return .{ .ty = fty }; },
        .div => { try ext.f32Div(&fc.fb); return .{ .ty = fty }; },
        .rem => {
            const tb = try fc.scratchF32A();
            const ta = try fc.allocLocal(.f32);
            try fc.fb.localSet(tb);
            try fc.fb.localTee(ta);
            try fc.fb.localGet(ta);
            try fc.fb.localGet(tb);
            try ext.f32Div(&fc.fb);
            try ext.f32Trunc(&fc.fb);
            try fc.fb.localGet(tb);
            try fc.fb.f32Mul();
            try fc.fb.f32Sub();
            return .{ .ty = fty };
        },
        .eq => { try ext.f32Eq(&fc.fb); return .{ .ty = .bool_t }; },
        .ne => { try ext.f32Ne(&fc.fb); return .{ .ty = .bool_t }; },
        .lt => { try fc.fb.f32Lt(); return .{ .ty = .bool_t }; },
        .le => { try fc.fb.f32Le(); return .{ .ty = .bool_t }; },
        .gt => { try fc.fb.f32Gt(); return .{ .ty = .bool_t }; },
        .ge => { try ext.f32Ge(&fc.fb); return .{ .ty = .bool_t }; },
        else => error.TypeMismatch,
    };
}

pub fn emitCompoundOp(fc: *FuncCompiler, op: AssignOp, ty: SlabType) CompileError!void {
    switch (ty) {
        .f32_t => switch (op) {
            .add => try fc.fb.f32Add(), .sub => try fc.fb.f32Sub(), .mul => try fc.fb.f32Mul(), .div => try ext.f32Div(&fc.fb),
            else => return error.TypeMismatch,
        },
        .f64_t => switch (op) {
            .add => try ext.f64Add(&fc.fb), .sub => try ext.f64Sub(&fc.fb), .mul => try ext.f64Mul(&fc.fb), .div => try ext.f64Div(&fc.fb),
            else => return error.TypeMismatch,
        },
        .i64_t, .u64_t => switch (op) {
            .add => try ext.i64Add(&fc.fb), .sub => try ext.i64Sub(&fc.fb), .mul => try ext.i64Mul(&fc.fb),
            .div => if (ty == .u64_t) try ext.i64DivU(&fc.fb) else try ext.i64DivS(&fc.fb),
            .xor => try ext.i64Xor(&fc.fb), .bit_or => try ext.i64Or(&fc.fb), .bit_and => try ext.i64And(&fc.fb),
            .shl => try ext.i64Shl(&fc.fb), .shr => if (ty == .u64_t) try ext.i64ShrU(&fc.fb) else try ext.i64ShrS(&fc.fb),
            .set => {},
        },
        else => switch (op) {
            .add => try fc.fb.i32Add(), .sub => try fc.fb.i32Sub(), .mul => try ext.i32Mul(&fc.fb),
            .div => if (ty == .u32_t) try ext.i32DivU(&fc.fb) else try ext.i32DivS(&fc.fb),
            .xor => try ext.i32Xor(&fc.fb), .bit_or => try ext.i32Or(&fc.fb), .bit_and => try fc.fb.i32And(),
            .shl => try fc.fb.i32Shl(), .shr => if (ty == .u32_t) try fc.fb.i32ShrU() else try ext.i32ShrS(&fc.fb),
            .set => {},
        },
    }
}
