//! Precedence-climbing expression compiler from `.hull` tokens directly to Wasm32 bytecode.
//! Supports bidirectional integer literal typing, native i32/u32/i64/u64/f32/f64 ops,
//! canonical literals, fail-closed name/type checks, bounds-checked SoA loads with constant-index
//! memarg.offset folding, `Handle(T)` `.slot`/`.gen`, and `t.order[i]`.
//! Pure Layer 1: ZERO external deps, ZERO `slab_sys`.

const std = @import("std");
const ext = @import("wasm_enc_ext.zig");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const lit_mod = @import("wasm_literal.zig");
const binop_mod = @import("wasm_compile_binop.zig");
const call_mod = @import("wasm_compile_call.zig");

const SlabType = pir.SlabType;
const FuncCompiler = ctx_mod.FuncCompiler;
const CompileError = ctx_mod.CompileError;
const BinOp = binop_mod.BinOp;
pub const ExprVal = lit_mod.ExprVal;

const PeekedOp = struct { op: BinOp, tok_count: usize };

fn peekBinOp(fc: *FuncCompiler) ?PeekedOp {
    fc.skipComments();
    if (fc.pos >= fc.limit) return null;
    const t = fc.tags[fc.pos];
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
        .lt => if (fc.pos + 1 < fc.limit and fc.tags[fc.pos + 1] == .lt and fc.starts[fc.pos] + 1 == fc.starts[fc.pos + 1])
            .{ .op = .shl, .tok_count = 2 }
        else
            .{ .op = .lt, .tok_count = 1 },
        .gt => if (fc.pos + 1 < fc.limit and fc.tags[fc.pos + 1] == .gt and fc.starts[fc.pos] + 1 == fc.starts[fc.pos + 1])
            .{ .op = .shr, .tok_count = 2 }
        else
            .{ .op = .gt, .tok_count = 1 },
        .plus => .{ .op = .add, .tok_count = 1 },
        .minus => .{ .op = .sub, .tok_count = 1 },
        .star => .{ .op = .mul, .tok_count = 1 },
        .slash => .{ .op = .div, .tok_count = 1 },
        .percent => .{ .op = .rem, .tok_count = 1 },
        else => null,
    };
}

pub fn compileExprVal(fc: *FuncCompiler, hint: ?SlabType) CompileError!ExprVal {
    return compileExprPrec(fc, 1, hint);
}

pub fn compileExpr(fc: *FuncCompiler) CompileError!SlabType {
    return (try compileExprPrec(fc, 1, null)).ty;
}

pub fn compileExprAs(fc: *FuncCompiler, expected: SlabType) CompileError!void {
    const got = try compileExprPrec(fc, 1, expected);
    if (got.ty == .void_t) return error.TypeMismatch;
    if (got.is_int_lit and !got.is_nonneg_lit and expected.isUnsignedInt()) return error.TypeMismatch;
    try fc.coerce(got.ty, expected);
}

fn compileExprPrec(fc: *FuncCompiler, min_prec: u8, hint: ?SlabType) CompileError!ExprVal {
    var lhs = try compileUnary(fc, hint);

    while (true) {
        const peeked = peekBinOp(fc) orelse break;
        const p = peeked.op.prec();
        if (p < min_prec) break;
        if (lhs.ty == .void_t) return error.TypeMismatch;
        fc.pos += peeked.tok_count;

        if (peeked.op == .and_op) {
            try fc.coerce(lhs.ty, .bool_t);
            try fc.fb.ifBlock(.i32);
            fc.ctrl_depth += 1;
            const rhs = try compileExprPrec(fc, p + 1, .bool_t);
            if (rhs.ty == .void_t) return error.TypeMismatch;
            try fc.coerce(rhs.ty, .bool_t);
            try fc.fb.elseBlock();
            try fc.fb.i32Const(0);
            try fc.fb.end();
            fc.ctrl_depth -= 1;
            lhs = .{ .ty = .bool_t };
            continue;
        }
        if (peeked.op == .or_op) {
            try fc.coerce(lhs.ty, .bool_t);
            try fc.fb.ifBlock(.i32);
            fc.ctrl_depth += 1;
            try fc.fb.i32Const(1);
            try fc.fb.elseBlock();
            const rhs = try compileExprPrec(fc, p + 1, .bool_t);
            if (rhs.ty == .void_t) return error.TypeMismatch;
            try fc.coerce(rhs.ty, .bool_t);
            try fc.fb.end();
            fc.ctrl_depth -= 1;
            lhs = .{ .ty = .bool_t };
            continue;
        }

        const rhs_hint: ?SlabType = if (!lhs.is_int_lit and lhs.ty != .bool_t) lhs.ty else hint;
        const rhs = try compileExprPrec(fc, p + 1, rhs_hint);
        if (rhs.ty == .void_t) return error.TypeMismatch;
        lhs = try binop_mod.emitBinaryOp(fc, peeked.op, lhs, rhs);
    }

    return lhs;
}

fn compileUnary(fc: *FuncCompiler, hint: ?SlabType) CompileError!ExprVal {
    const t = fc.peek();
    if (t == .minus) {
        fc.pos += 1;
        if (fc.peek() == .number) return lit_mod.compileNumberLiteral(fc, true, hint);
        const val = try compileUnary(fc, hint);
        switch (val.ty) {
            .f32_t => { try ext.f32Neg(&fc.fb); return .{ .ty = .f32_t }; },
            .f64_t => { try ext.f64Neg(&fc.fb); return .{ .ty = .f64_t }; },
            .i64_t, .u64_t => {
                const tmp = try fc.scratchI64A();
                try fc.fb.localSet(tmp);
                try ext.i64Const(&fc.fb, 0);
                try fc.fb.localGet(tmp);
                try ext.i64Sub(&fc.fb);
                return .{ .ty = .i64_t };
            },
            .i32_t, .u32_t => {
                const tmp = try fc.scratchI32A();
                try fc.fb.localSet(tmp);
                try fc.fb.i32Const(0);
                try fc.fb.localGet(tmp);
                try fc.fb.i32Sub();
                return .{ .ty = .i32_t };
            },
            else => return error.TypeMismatch,
        }
    }
    if (t == .kw_not) {
        fc.pos += 1;
        const val = try compileUnary(fc, .bool_t);
        try fc.coerce(val.ty, .bool_t);
        try fc.fb.i32Eqz();
        return .{ .ty = .bool_t };
    }

    var val = try compilePrimary(fc, hint);

    // Postfix handle field extraction: `.slot` (`& 0xFFFF`) and `.gen` (`>>> 16`)
    if (val.is_handle and fc.peek() == .dot) {
        fc.pos += 1;
        fc.skipComments();
        if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return error.InvalidSyntax;
        const field = fc.sliceAt(fc.pos);
        fc.pos += 1;
        if (std.mem.eql(u8, field, "slot")) {
            try fc.fb.i32Const(0xFFFF);
            try fc.fb.i32And();
            val = .{ .ty = .u32_t };
        } else if (std.mem.eql(u8, field, "gen")) {
            try fc.fb.i32Const(16);
            try fc.fb.i32ShrU();
            val = .{ .ty = .u32_t };
        } else {
            return error.UnknownIdentifier;
        }
    }

    // Postfix `as Type` casts
    while (fc.isIdentWord("as")) {
        fc.pos += 1;
        fc.skipComments();
        if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return error.InvalidSyntax;
        const target = pir.parseScalarTypeName(fc.sliceAt(fc.pos));
        fc.pos += 1;
        try fc.coerce(val.ty, target);
        val = .{ .ty = target };
    }
    return val;
}

fn compilePrimary(fc: *FuncCompiler, hint: ?SlabType) CompileError!ExprVal {
    const t = fc.peek();
    switch (t) {
        .number => return lit_mod.compileNumberLiteral(fc, false, hint),
        .kw_true => { fc.pos += 1; try fc.fb.i32Const(1); return .{ .ty = .bool_t }; },
        .kw_false, .kw_none => { fc.pos += 1; try fc.fb.i32Const(0); return .{ .ty = .bool_t }; },
        .l_paren => {
            fc.pos += 1;
            const val = try compileExprPrec(fc, 1, hint);
            if (fc.peek() != .r_paren) return error.InvalidSyntax;
            fc.pos += 1;
            return val;
        },
        .ident => return compileIdentExpr(fc),
        else => return error.InvalidSyntax,
    }
}

fn compileIdentExpr(fc: *FuncCompiler) CompileError!ExprVal {
    const name = fc.sliceAt(fc.pos);
    fc.pos += 1;

    if (fc.peek() == .l_paren) return call_mod.compileCall(fc, name);

    if (fc.peek() == .dot) {
        if (fc.findTableRef(name)) |tbl| return compileTableAccess(fc, tbl);
        if (fc.findLocal(name)) |loc| {
            if (loc.is_handle) {
                try fc.fb.localGet(loc.slot);
                return .{ .ty = loc.ty, .is_handle = true };
            }
            return error.UnknownIdentifier;
        }
        fc.pos += 1;
        fc.skipComments();
        if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return error.InvalidSyntax;
        const field = fc.sliceAt(fc.pos);
        fc.pos += 1;
        if (fc.findEnumVariant(name, field)) |val| {
            try fc.fb.i32Const(val);
            return .{ .ty = .u32_t };
        }
        return error.UnknownIdentifier;
    }

    if (fc.findLocal(name)) |loc| {
        try fc.fb.localGet(loc.slot);
        return .{ .ty = loc.ty, .is_handle = loc.is_handle };
    }
    return error.UnknownIdentifier;
}

fn compileTableAccess(fc: *FuncCompiler, tbl: *const pir.TableLayout) CompileError!ExprVal {
    fc.pos += 1; // consume '.'
    fc.skipComments();
    if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return error.InvalidSyntax;
    const field = fc.sliceAt(fc.pos);
    fc.pos += 1;

    if (std.mem.eql(u8, field, "cap")) {
        try fc.fb.i32Const(@intCast(tbl.capacity));
        return .{ .ty = .i32_t, .is_int_lit = true, .is_nonneg_lit = true };
    }
    if (std.mem.eql(u8, field, "len") or std.mem.eql(u8, field, "count")) {
        try fc.fb.i32Const(@intCast(tbl.base_offset));
        try fc.fb.i32Load(2, 0);
        return .{ .ty = .i32_t };
    }

    const order_col = tbl.orderColumn();
    const col: *const pir.ColLayout = if (std.mem.eql(u8, field, "order"))
        &order_col
    else
        tbl.findColumn(field) orelse return error.UnknownColumn;

    var folded_off: u32 = 0;
    if (fc.peek() == .l_bracket) {
        fc.pos += 1;
        if (lit_mod.tryConsumeConstIndex(fc, col.len)) |k| {
            try fc.fb.i32Const(0);
            folded_off = k *| col.elem_size;
        } else {
            try compileExprAs(fc, .i32_t);
            if (fc.peek() != .r_bracket) return error.InvalidSyntax;
            fc.pos += 1;
            try fc.emitBoundsCheck(col.len);
            try fc.emitStrideScale(col.elem_size);
        }
    } else {
        try fc.fb.i32Const(0);
    }

    var lane_off: u32 = 0;
    if (fc.peek() == .dot) {
        const save = fc.pos;
        fc.pos += 1;
        fc.skipComments();
        if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return error.InvalidSyntax;
        const lane_name = fc.sliceAt(fc.pos);
        if (col.elem_type == .handle_t and (std.mem.eql(u8, lane_name, "slot") or std.mem.eql(u8, lane_name, "gen"))) {
            fc.pos = save;
        } else if (ctx_mod.laneByteOffset(lane_name, col.elem_type)) |lo| {
            lane_off = lo;
            fc.pos += 1;
        } else {
            return error.UnknownIdentifier;
        }
    }
    const ty = try fc.emitColLoad(col, col.abs_offset + folded_off + lane_off);
    return .{ .ty = ty, .is_handle = col.elem_type == .handle_t };
}
