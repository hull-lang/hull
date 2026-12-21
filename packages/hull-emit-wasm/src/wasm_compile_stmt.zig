//! Statement & structured control-flow compiler from `.hull` tokens to Wasm32 bytecode.
//! Supports `let` / `let mut`, `if`/`else if`/`else`, `for i in a..b` & `a..=b`, `while`,
//! `break`, `continue`, `return`, scalar/table/vector/`order` assignments, compound assignments
//! (`+=`, `-=`, `*=`, `/=`, `^=`, `|=`, `&=`, `<<=`, `>>=`), bounds-checked SoA stores with
//! constant-index memarg.offset folding, and fail-closed diagnostics.
//! Pure Layer 1: ZERO external deps, ZERO `slab_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ext = @import("wasm_enc_ext.zig");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const lit_mod = @import("wasm_literal.zig");
const expr = @import("wasm_compile_expr.zig");

const lexer = syntax.lexer;
const SlabType = pir.SlabType;
const FuncCompiler = ctx_mod.FuncCompiler;
const CompileError = ctx_mod.CompileError;

const AssignOp = enum { set, add, sub, mul, div, xor, bit_or, bit_and, shl, shr };

pub fn compileFuncBody(fc: *FuncCompiler) CompileError![]u8 {
    var ended_with_ret = false;
    while (fc.peek() != .eof and fc.peek() != .r_brace) {
        ended_with_ret = try compileStmt(fc);
    }
    if (fc.cur_func.ret_type != .void_t and !ended_with_ret) {
        try fc.emitZeroConst(fc.cur_func.ret_type);
    }
    return fc.finishBody();
}

fn compileBlock(fc: *FuncCompiler) CompileError!bool {
    if (fc.peek() != .l_brace) return error.InvalidSyntax;
    fc.pos += 1;
    fc.pushScope();
    var last_ret = false;
    while (fc.peek() != .eof and fc.peek() != .r_brace) {
        last_ret = try compileStmt(fc);
    }
    if (fc.peek() != .r_brace) return error.InvalidSyntax;
    fc.pos += 1;
    fc.popScope();
    return last_ret;
}

fn compileStmt(fc: *FuncCompiler) CompileError!bool {
    const t = fc.peek();
    switch (t) {
        .kw_let => { try compileLet(fc); return false; },
        .kw_if => { try compileIf(fc); return false; },
        .kw_for => { try compileFor(fc); return false; },
        .kw_return => { try compileReturn(fc); return true; },
        .kw_assert => { try compileAssert(fc); return false; },
        .kw_emit, .kw_dispatch => { skipLineStmt(fc); return false; },
        .ident => {
            const w = fc.sliceAt(fc.pos);
            if (std.mem.eql(u8, w, "while")) { try compileWhile(fc); return false; }
            if (std.mem.eql(u8, w, "break")) { try compileBreak(fc); return false; }
            if (std.mem.eql(u8, w, "continue")) { try compileContinue(fc); return false; }
            try compileIdentStmt(fc);
            return false;
        },
        .l_brace => return compileBlock(fc),
        else => return error.InvalidSyntax,
    }
}

fn compileLet(fc: *FuncCompiler) CompileError!void {
    fc.pos += 1; // consume `let`
    if (fc.peek() == .kw_mut) fc.pos += 1;
    fc.skipComments();
    if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return error.InvalidSyntax;
    const name = fc.sliceAt(fc.pos);
    fc.pos += 1;

    var declared_ty: ?SlabType = null;
    var is_handle = false;
    if (fc.peek() == .colon) {
        fc.pos += 1;
        if (fc.peek() == .question) fc.pos += 1;
        fc.skipComments();
        if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return error.InvalidSyntax;
        const tname = fc.sliceAt(fc.pos);
        declared_ty = pir.parseScalarTypeName(tname);
        is_handle = std.mem.eql(u8, tname, "Handle");
        fc.pos += 1;
        if (is_handle and fc.peek() == .l_paren) {
            const rp = pir.findMatching(fc.tags, fc.pos, fc.limit, .l_paren, .r_paren) orelse return error.InvalidSyntax;
            fc.pos = rp + 1;
        }
    }

    var actual_ty: SlabType = declared_ty orelse .i32_t;
    if (fc.peek() == .eq) {
        fc.pos += 1;
        if (declared_ty) |dt| {
            try expr.compileExprAs(fc, dt);
            actual_ty = dt;
        } else {
            const val = try expr.compileExprVal(fc, null);
            if (val.ty == .void_t) return error.TypeMismatch;
            actual_ty = val.ty;
            is_handle = val.is_handle;
        }
    } else {
        try fc.emitZeroConst(actual_ty);
    }

    const slot = try fc.defineLocal(name, actual_ty, is_handle);
    try fc.fb.localSet(slot);
}

fn compileIf(fc: *FuncCompiler) CompileError!void {
    fc.pos += 1; // consume `if`
    const cond_ty = try expr.compileExpr(fc);
    try fc.coerce(cond_ty, .bool_t);

    try fc.fb.ifBlock(.void);
    fc.ctrl_depth += 1;
    _ = try compileBlock(fc);

    if (fc.peek() == .kw_else) {
        fc.pos += 1;
        try fc.fb.elseBlock();
        if (fc.peek() == .kw_if) {
            try compileIf(fc);
        } else {
            _ = try compileBlock(fc);
        }
    }

    try fc.fb.end();
    fc.ctrl_depth -= 1;
}

fn compileFor(fc: *FuncCompiler) CompileError!void {
    fc.pos += 1; // consume `for`
    fc.skipComments();
    if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return error.InvalidSyntax;
    const var_name = fc.sliceAt(fc.pos);
    fc.pos += 1;
    if (fc.peek() != .kw_in) return error.InvalidSyntax;
    fc.pos += 1;

    fc.pushScope();
    try expr.compileExprAs(fc, .i32_t);
    const i_slot = try fc.defineLocal(var_name, .i32_t, false);
    try fc.fb.localSet(i_slot);

    var inclusive = false;
    if (fc.peek() != .dot_dot) return error.InvalidSyntax;
    const dd_pos = fc.pos;
    fc.pos += 1;
    if (fc.pos < fc.limit and fc.tags[fc.pos] == .eq and fc.starts[dd_pos] + 2 == fc.starts[fc.pos]) {
        inclusive = true;
        fc.pos += 1;
    }

    try expr.compileExprAs(fc, .i32_t);
    const lim_slot = try fc.allocLocal(.i32);
    try fc.fb.localSet(lim_slot);

    try fc.fb.block(.void);
    fc.ctrl_depth += 1;
    const break_depth = fc.ctrl_depth;
    try fc.fb.loop(.void);
    fc.ctrl_depth += 1;

    try fc.fb.localGet(i_slot);
    try fc.fb.localGet(lim_slot);
    if (inclusive) try fc.fb.i32GtS() else try fc.fb.i32GeS();
    try fc.fb.brIf(1);

    try fc.fb.block(.void);
    fc.ctrl_depth += 1;
    try fc.loops.append(fc.gpa, .{ .break_depth = break_depth, .continue_depth = fc.ctrl_depth });
    _ = try compileBlock(fc);
    _ = fc.loops.pop();
    try fc.fb.end();
    fc.ctrl_depth -= 1;

    try fc.fb.localGet(i_slot);
    try fc.fb.i32Const(1);
    try fc.fb.i32Add();
    try fc.fb.localSet(i_slot);
    try fc.fb.br(0);
    try fc.fb.end();
    try fc.fb.end();
    fc.ctrl_depth -= 2;
    fc.popScope();
}

fn compileWhile(fc: *FuncCompiler) CompileError!void {
    fc.pos += 1;
    try fc.fb.block(.void);
    fc.ctrl_depth += 1;
    const break_depth = fc.ctrl_depth;

    try fc.fb.loop(.void);
    fc.ctrl_depth += 1;
    const cont_depth = fc.ctrl_depth;

    const cond_ty = try expr.compileExpr(fc);
    try fc.coerce(cond_ty, .bool_t);
    try fc.fb.i32Eqz();
    try fc.fb.brIf(1);

    try fc.loops.append(fc.gpa, .{ .break_depth = break_depth, .continue_depth = cont_depth });
    _ = try compileBlock(fc);
    _ = fc.loops.pop();

    try fc.fb.br(0);
    try fc.fb.end();
    fc.ctrl_depth -= 1;
    try fc.fb.end();
    fc.ctrl_depth -= 1;
}

fn compileBreak(fc: *FuncCompiler) CompileError!void {
    fc.pos += 1;
    if (fc.loops.items.len == 0) return error.InvalidSyntax;
    try fc.fb.br(fc.ctrl_depth - fc.loops.items[fc.loops.items.len - 1].break_depth);
}

fn compileContinue(fc: *FuncCompiler) CompileError!void {
    fc.pos += 1;
    if (fc.loops.items.len == 0) return error.InvalidSyntax;
    try fc.fb.br(fc.ctrl_depth - fc.loops.items[fc.loops.items.len - 1].continue_depth);
}

fn compileReturn(fc: *FuncCompiler) CompileError!void {
    const ret_tok = fc.pos;
    fc.pos += 1;
    const nxt = fc.peek();
    const has_expr = nxt != .eof and nxt != .r_brace and
        !lexer.hasNewlineBetween(fc.source, fc.tokens, ret_tok, fc.pos);
    if (fc.cur_func.ret_type == .void_t) {
        if (has_expr) return error.TypeMismatch;
    } else {
        if (!has_expr) return error.TypeMismatch;
        try expr.compileExprAs(fc, fc.cur_func.ret_type);
    }
    try fc.fb.ret();
}

fn compileAssert(fc: *FuncCompiler) CompileError!void {
    fc.pos += 1;
    const cond_ty = try expr.compileExpr(fc);
    try fc.coerce(cond_ty, .bool_t);
    try fc.fb.i32Eqz();
    try fc.fb.ifBlock(.void);
    try ext.unreachableOp(&fc.fb);
    try fc.fb.end();
}

fn peekAssignOp(fc: *FuncCompiler) ?struct { op: AssignOp, tok_count: usize } {
    fc.skipComments();
    if (fc.pos >= fc.limit) return null;
    const p = fc.pos;
    const has1 = p + 1 < fc.limit and fc.starts[p] + 1 == fc.starts[p + 1];
    return switch (fc.tags[p]) {
        .eq => .{ .op = .set, .tok_count = 1 },
        .plus_eq => .{ .op = .add, .tok_count = 1 },
        .minus_eq => .{ .op = .sub, .tok_count = 1 },
        .caret_eq => .{ .op = .xor, .tok_count = 1 },
        .star => if (has1 and fc.tags[p + 1] == .eq) .{ .op = .mul, .tok_count = 2 } else null,
        .slash => if (has1 and fc.tags[p + 1] == .eq) .{ .op = .div, .tok_count = 2 } else null,
        .pipe => if (has1 and fc.tags[p + 1] == .eq) .{ .op = .bit_or, .tok_count = 2 } else null,
        .amp => if (has1 and fc.tags[p + 1] == .eq) .{ .op = .bit_and, .tok_count = 2 } else null,
        // `<<=` lexes as `.lt` + `.lt_eq`; `>>=` lexes as `.gt` + `.gt_eq`
        .lt => if (has1 and fc.tags[p + 1] == .lt_eq) .{ .op = .shl, .tok_count = 2 } else null,
        .gt => if (has1 and fc.tags[p + 1] == .gt_eq) .{ .op = .shr, .tok_count = 2 } else null,
        else => null,
    };
}

fn emitCompoundOp(fc: *FuncCompiler, op: AssignOp, ty: SlabType) CompileError!void {
    switch (ty) {
        .f32_t => switch (op) {
            .add => try fc.fb.f32Add(),
            .sub => try fc.fb.f32Sub(),
            .mul => try fc.fb.f32Mul(),
            .div => try ext.f32Div(&fc.fb),
            else => return error.TypeMismatch,
        },
        .f64_t => switch (op) {
            .add => try ext.f64Add(&fc.fb),
            .sub => try ext.f64Sub(&fc.fb),
            .mul => try ext.f64Mul(&fc.fb),
            .div => try ext.f64Div(&fc.fb),
            else => return error.TypeMismatch,
        },
        .i64_t, .u64_t => switch (op) {
            .add => try ext.i64Add(&fc.fb),
            .sub => try ext.i64Sub(&fc.fb),
            .mul => try ext.i64Mul(&fc.fb),
            .div => if (ty == .u64_t) try ext.i64DivU(&fc.fb) else try ext.i64DivS(&fc.fb),
            .xor => try ext.i64Xor(&fc.fb),
            .bit_or => try ext.i64Or(&fc.fb),
            .bit_and => try ext.i64And(&fc.fb),
            .shl => try ext.i64Shl(&fc.fb),
            .shr => if (ty == .u64_t) try ext.i64ShrU(&fc.fb) else try ext.i64ShrS(&fc.fb),
            .set => {},
        },
        else => switch (op) {
            .add => try fc.fb.i32Add(),
            .sub => try fc.fb.i32Sub(),
            .mul => try ext.i32Mul(&fc.fb),
            .div => if (ty == .u32_t) try ext.i32DivU(&fc.fb) else try ext.i32DivS(&fc.fb),
            .xor => try ext.i32Xor(&fc.fb),
            .bit_or => try ext.i32Or(&fc.fb),
            .bit_and => try fc.fb.i32And(),
            .shl => try fc.fb.i32Shl(),
            .shr => if (ty == .u32_t) try fc.fb.i32ShrU() else try ext.i32ShrS(&fc.fb),
            .set => {},
        },
    }
}

fn compileIdentStmt(fc: *FuncCompiler) CompileError!void {
    const start_pos = fc.pos;
    const name = fc.sliceAt(fc.pos);
    fc.pos += 1;

    // 1. Local variable assignment: `x = expr` / `x += expr` / `x |= expr` etc.
    if (peekAssignOp(fc)) |aop| {
        fc.pos += aop.tok_count;
        const loc = fc.findLocal(name) orelse return error.InvalidAssignTarget;
        if (aop.op == .set) {
            try expr.compileExprAs(fc, loc.ty);
        } else {
            try fc.fb.localGet(loc.slot);
            try expr.compileExprAs(fc, loc.ty);
            try emitCompoundOp(fc, aop.op, loc.ty);
        }
        try fc.fb.localSet(loc.slot);
        return;
    }

    // 2. Table field assignment: `t.len = ...`, `t.order[i] = ...`, `t.col[idx].x += ...`
    if (fc.peek() == .dot) {
        if (fc.findTableRef(name)) |tbl| {
            try compileTableAssign(fc, tbl);
            return;
        }
        return error.InvalidAssignTarget;
    }

    // 3. Expression statement (must be a call statement like `helper(a, b)`)
    if (fc.peek() != .l_paren) return error.InvalidSyntax;
    fc.pos = start_pos;
    const ty = try expr.compileExpr(fc);
    if (ty != .void_t) try ext.drop(&fc.fb);
}

fn compileTableAssign(fc: *FuncCompiler, tbl: *const pir.TableLayout) CompileError!void {
    fc.pos += 1; // consume '.'
    fc.skipComments();
    if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return error.InvalidAssignTarget;
    const field = fc.sliceAt(fc.pos);
    fc.pos += 1;

    if (std.mem.eql(u8, field, "cap")) return error.InvalidAssignTarget;

    if (std.mem.eql(u8, field, "len") or std.mem.eql(u8, field, "count")) {
        const aop = peekAssignOp(fc) orelse return error.InvalidAssignTarget;
        fc.pos += aop.tok_count;
        try fc.fb.i32Const(@intCast(tbl.base_offset));
        if (aop.op == .set) {
            try expr.compileExprAs(fc, .i32_t);
        } else {
            try fc.fb.i32Const(@intCast(tbl.base_offset));
            try fc.fb.i32Load(2, 0);
            try expr.compileExprAs(fc, .i32_t);
            try emitCompoundOp(fc, aop.op, .i32_t);
        }
        try fc.fb.i32Store(2, 0);
        return;
    }

    const order_col = tbl.orderColumn();
    const col: *const pir.ColLayout = if (std.mem.eql(u8, field, "order"))
        &order_col
    else
        tbl.findColumn(field) orelse return error.UnknownColumn;

    var is_dyn_indexed = false;
    var folded_off: u32 = 0;
    if (fc.peek() == .l_bracket) {
        fc.pos += 1;
        if (lit_mod.tryConsumeConstIndex(fc, col.len)) |k| {
            try fc.fb.i32Const(0);
            folded_off = k *| col.elem_size;
        } else {
            is_dyn_indexed = true;
            try expr.compileExprAs(fc, .i32_t);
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
        fc.pos += 1;
        fc.skipComments();
        if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return error.InvalidAssignTarget;
        lane_off = ctx_mod.laneByteOffset(fc.sliceAt(fc.pos), col.elem_type) orelse return error.InvalidAssignTarget;
        fc.pos += 1;
    }

    const aop = peekAssignOp(fc) orelse return error.InvalidAssignTarget;
    fc.pos += aop.tok_count;

    const abs_off = col.abs_offset + folded_off + lane_off;
    const val_ty = pir.scalarColToSlabType(col.elem_type);

    if (aop.op == .set) {
        try expr.compileExprAs(fc, val_ty);
    } else {
        if (is_dyn_indexed) {
            const addr_slot = try fc.scratchAddr();
            try fc.fb.localTee(addr_slot);
            try fc.fb.localGet(addr_slot);
        } else {
            try fc.fb.i32Const(0);
        }
        const loaded_ty = try fc.emitColLoad(col, abs_off);
        try expr.compileExprAs(fc, loaded_ty);
        try emitCompoundOp(fc, aop.op, loaded_ty);
    }
    try fc.emitColStore(col, abs_off);
}

fn skipLineStmt(fc: *FuncCompiler) void {
    const start = fc.pos;
    if (fc.pos < fc.limit) fc.pos += 1;
    while (fc.pos < fc.limit and fc.tags[fc.pos] != .r_brace) {
        if (fc.pos > start and lexer.hasNewlineBetween(fc.source, fc.tokens, fc.pos - 1, fc.pos)) break;
        fc.pos += 1;
    }
}
