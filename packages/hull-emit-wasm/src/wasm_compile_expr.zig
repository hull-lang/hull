//! Precedence-climbing expression compiler from `.hull` tokens directly to Wasm32 bytecode.
//! Supports bidirectional integer literal typing, native i32/u32/i64/u64/f32/f64 ops,
//! canonical literals, fail-closed name/type checks, bounds-checked SoA loads with constant-index
//! memarg.offset folding, `Handle(T)` `.slot`/`.gen`, and `t.order[i]`.
//! Pure Layer 1: ZERO external deps, ZERO `slab_sys`.

const std = @import("std");
const ir = @import("hull_ir");
const enc = @import("wasm_enc.zig");
const ext = @import("wasm_enc_ext.zig");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const lit_mod = @import("wasm_literal.zig");
const binop_mod = @import("wasm_compile_binop.zig");
const call_mod = @import("wasm_compile_call.zig");
const handle_mod = @import("wasm_compile_handle.zig");
const match_mod = @import("wasm_compile_match.zig");
const aosoa = @import("wasm_aosoa.zig");

const compute_sig = ir.compute_sig;
const SlabType = pir.SlabType;
const FuncCompiler = ctx_mod.FuncCompiler;
const CompileError = ctx_mod.CompileError;
pub const ExprVal = lit_mod.ExprVal;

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
        fc.skipComments();
        const peeked = binop_mod.binOpAt(fc.tags, fc.starts, fc.pos, fc.limit) orelse break;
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

fn slabTypeToBlockType(ty: SlabType) enc.BlockType {
    return switch (ty) {
        .void_t => .void,
        .i32_t, .u32_t, .bool_t => .i32,
        .i64_t, .u64_t => .i64,
        .f32_t => .f32,
        .f64_t => .f64,
    };
}

fn compileIfExpr(fc: *FuncCompiler, hint: ?SlabType) CompileError!ExprVal {
    const if_pos = fc.pos;
    fc.pos += 1; // consume `if`
    const cond_ty = try compileExpr(fc);
    try fc.coerce(cond_ty, .bool_t);

    try fc.fb.ifBlock(.i32);
    const bt_pos = fc.fb.code.items.len - 1;
    fc.ctrl_depth += 1;

    if (fc.peek() != .l_brace) return fc.fail(error.InvalidSyntax);
    fc.pos += 1;
    const then_val = try compileExprPrec(fc, 1, hint);
    if (then_val.ty == .void_t) return fc.failAt(if_pos, error.TypeMismatch);
    if (fc.peek() != .r_brace) return fc.fail(error.InvalidSyntax);
    fc.pos += 1;

    if (fc.peek() != .kw_else) return fc.fail(error.InvalidSyntax);
    fc.pos += 1;
    try fc.fb.elseBlock();

    const else_hint: ?SlabType = if (hint != null) hint else if (!then_val.is_int_lit) then_val.ty else null;
    const else_pos = fc.pos;
    const else_val = if (fc.peek() == .kw_if)
        try compileIfExpr(fc, else_hint)
    else blk: {
        if (fc.peek() != .l_brace) return fc.fail(error.InvalidSyntax);
        fc.pos += 1;
        const ev = try compileExprPrec(fc, 1, else_hint);
        if (fc.peek() != .r_brace) return fc.fail(error.InvalidSyntax);
        fc.pos += 1;
        break :blk ev;
    };
    if (else_val.ty == .void_t) return fc.failAt(else_pos, error.TypeMismatch);

    const res_ty: SlabType = if (then_val.ty == else_val.ty)
        then_val.ty
    else if (then_val.is_int_lit and then_val.is_nonneg_lit and then_val.ty == .i32_t and else_val.ty == .u32_t)
        .u32_t
    else if (else_val.is_int_lit and else_val.is_nonneg_lit and else_val.ty == .i32_t and then_val.ty == .u32_t)
        .u32_t
    else
        return fc.failAt(else_pos, error.TypeMismatch);

    fc.fb.code.items[bt_pos] = @intFromEnum(slabTypeToBlockType(res_ty));
    try fc.fb.end();
    fc.ctrl_depth -= 1;
    handle_mod.checkHandleTarget(then_val.handle_target, else_val.is_handle, else_val.handle_target) catch |e| return fc.failAt(else_pos, e);
    handle_mod.checkEnumCompat(then_val.enum_name, else_val.enum_name) catch |e| return fc.failAt(else_pos, e);
    const same_handle = then_val.is_handle and else_val.is_handle;
    return .{
        .ty = res_ty,
        .is_handle = same_handle,
        .handle_target = if (same_handle) (then_val.handle_target orelse else_val.handle_target) else null,
        .enum_name = if (then_val.enum_name != null and else_val.enum_name != null) then_val.enum_name else null,
    };
}

fn compilePrimary(fc: *FuncCompiler, hint: ?SlabType) CompileError!ExprVal {
    const t = fc.peek();
    switch (t) {
        .number => return lit_mod.compileNumberLiteral(fc, false, hint),
        .kw_true => { fc.pos += 1; try fc.fb.i32Const(1); return .{ .ty = .bool_t }; },
        .kw_false, .kw_none => { fc.pos += 1; try fc.fb.i32Const(0); return .{ .ty = .bool_t }; },
        .kw_if => return compileIfExpr(fc, hint),
        .kw_match => return match_mod.compileMatchExpr(fc, hint),
        .l_paren => {
            fc.pos += 1;
            const val = try compileExprPrec(fc, 1, hint);
            if (fc.peek() != .r_paren) return fc.fail(error.InvalidSyntax);
            fc.pos += 1;
            return val;
        },
        .ident => return compileIdentExpr(fc),
        else => if (pir.isContextualIdentTag(t)) return compileIdentExpr(fc) else return fc.fail(error.InvalidSyntax),
    }
}

fn compileIdentExpr(fc: *FuncCompiler) CompileError!ExprVal {
    const name_pos = fc.pos;
    const name = fc.sliceAt(fc.pos);
    fc.pos += 1;

    if (fc.peek() == .l_paren) return call_mod.compileCall(fc, name) catch |err| {
        if (err == error.UnknownFunction) return fc.failAt(name_pos, err);
        return err;
    };

    if (fc.peek() == .dot) {
        if (fc.findTableRef(name)) |tbl| return compileTableAccess(fc, tbl);
        if (fc.findLocal(name)) |loc| {
            if (loc.is_handle) {
                try fc.fb.localGet(loc.slot);
                return .{ .ty = loc.ty, .is_handle = true, .handle_target = loc.handle_target };
            }
            return fc.failAt(name_pos, error.UnknownIdentifier);
        }
        fc.pos += 1;
        fc.skipComments();
        if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return fc.fail(error.InvalidSyntax);
        const field = fc.sliceAt(fc.pos);
        fc.pos += 1;
        if (fc.findEnumVariant(name, field)) |val| {
            try fc.fb.i32Const(val);
            return .{ .ty = .u32_t, .enum_name = fc.findEnum(name).?.name };
        }
        return fc.failAt(name_pos, error.UnknownIdentifier);
    }

    if (fc.findLocal(name)) |loc| {
        try fc.fb.localGet(loc.slot);
        return .{ .ty = loc.ty, .is_handle = loc.is_handle, .handle_target = loc.handle_target, .enum_name = loc.enum_name };
    }
    return fc.failAt(name_pos, error.UnknownIdentifier);
}

fn compileTableAccess(fc: *FuncCompiler, tbl: *const pir.TableLayout) CompileError!ExprVal {
    fc.pos += 1; // consume '.'
    fc.skipComments();
    if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return fc.fail(error.InvalidSyntax);
    const field_pos = fc.pos;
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
    const is_order = std.mem.eql(u8, field, "order");
    const col: *const pir.ColLayout = if (is_order) &order_col else tbl.findColumn(field) orelse return fc.failAt(field_pos, error.UnknownColumn);
    const is_aosoa = tbl.layout_kind == .aosoa4 and !is_order;

    var folded_off: u32 = 0;
    if (fc.peek() == .l_bracket) {
        fc.pos += 1;
        if (lit_mod.tryConsumeConstIndex(fc, col.len)) |k| {
            try fc.fb.i32Const(0);
            folded_off = if (is_aosoa) aosoa.constElemOffset(tbl, k) else k *| col.elem_size;
        } else {
            fc.skipComments();
            const idx_start = fc.pos;
            const idx_val = try compileExprVal(fc, .i32_t);
            const idx_end = fc.pos;
            if (fc.peek() != .r_bracket) return error.InvalidSyntax;
            fc.pos += 1;
            if (idx_val.is_handle) {
                handle_mod.checkHandleTarget(tbl.name, true, idx_val.handle_target) catch |e| return fc.failAt(idx_start, e);
                try handle_mod.emitHandleCheckAndSlot(fc, tbl, col.len);
            } else {
                if (idx_val.ty == .void_t) return fc.failAt(idx_start, error.TypeMismatch);
                try fc.coerce(idx_val.ty, .i32_t);
                if (!fc.isGuardedComputeGidIndex(tbl, col.len, idx_start, idx_end)) try fc.emitBoundsCheck(col.len);
            }
            if (is_aosoa) try aosoa.emitDynIndexOffset(fc, tbl.block_stride) else try fc.emitStrideScale(col.elem_size);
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
    return .{
        .ty = ty,
        .is_handle = col.elem_type == .handle_t,
        .handle_target = col.handle_target,
        .enum_name = col.enum_name,
    };
}

/// Returns true if local `name` is never the target of an assignment in the current function body.
fn isLocalNeverAssigned(fc: *const FuncCompiler, name: []const u8) bool {
    const start = fc.cur_func.body_start_tok + 1;
    var i: usize = start;
    while (i < fc.limit) : (i += 1) {
        if (fc.tags[i] != .ident) continue;
        if (!std.mem.eql(u8, fc.sliceAt(i), name)) continue;
        if (i > start) {
            var prev = i - 1;
            while (prev > start and fc.tags[prev] == .comment) : (prev -= 1) {}
            if (fc.tags[prev] == .dot) continue;
        }
        var nxt = i + 1;
        while (nxt < fc.limit and fc.tags[nxt] == .comment) : (nxt += 1) {}
        if (ir.tok_util.assignOpAt(fc.tags, fc.starts, nxt, fc.limit) != null) return false;
    }
    return true;
}

/// Emits `if (gid >= primary_table._len || gid >= primary_table.capacity) { return; }` at the
/// start of 1D `@compute fn` Wasm bodies, and enables sound gid-only BCE when `gid` is immutable.
pub fn emitComputeBoundsGuard(fc: *FuncCompiler) CompileError!void {
    const gti = fc.cur_func.guard_table_idx orelse return;
    const tbl = &fc.layout.tables.items[gti];
    const gid_param = for (fc.cur_func.params.items) |p| {
        if (p.table_idx == null and compute_sig.isGidType(p.type_name)) break p;
    } else return;
    const gid_slot = gid_param.wasm_param_idx;
    try fc.fb.localGet(gid_slot);
    try fc.fb.i32Const(@intCast(tbl.base_offset));
    try fc.fb.i32Load(2, 0);
    try fc.fb.i32GeU();
    try fc.fb.localGet(gid_slot);
    try fc.fb.i32Const(@bitCast(tbl.capacity));
    try fc.fb.i32GeU();
    try ext.i32Or(&fc.fb);
    try fc.fb.ifBlock(.void);
    try fc.fb.ret();
    try fc.fb.end();
    if (isLocalNeverAssigned(fc, gid_param.name)) {
        fc.guarded_table_idx = gti;
        fc.guarded_gid_slot = gid_slot;
    }
}
