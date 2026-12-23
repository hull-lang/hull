//! Statement & structured control-flow compiler from `.hull` tokens to Wasm32 bytecode.
//! Supports `let` / `let mut`, `if`/`else if`/`else`, `for i in a..b` & `a..=b`, `while`,
//! `break`, `continue`, `return`, scalar/table/vector/`order` assignments, compound assignments
//! (`+=`, `-=`, `*=`, `/=`, `^=`, `|=`, `&=`, `<<=`, `>>=`), bounds-checked SoA stores with
//! constant-index memarg.offset folding, and fail-closed diagnostics.
//! Pure Layer 1: ZERO external deps, ZERO `slab_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const ext = @import("wasm_enc_ext.zig");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const lit_mod = @import("wasm_literal.zig");
const binop_mod = @import("wasm_compile_binop.zig");
const expr = @import("wasm_compile_expr.zig");
const handle_mod = @import("wasm_compile_handle.zig");
const match_mod = @import("wasm_compile_match.zig");
const tune_loop = @import("wasm_tune_loop.zig");
const aosoa = @import("wasm_aosoa.zig");

const lexer = syntax.lexer;
const tok_util = ir.tok_util;
const AssignOp = tok_util.AssignOp;
const SlabType = pir.SlabType;
const FuncCompiler = ctx_mod.FuncCompiler;
const CompileError = ctx_mod.CompileError;


pub fn compileFuncBody(fc: *FuncCompiler) CompileError![]u8 {
    if (fc.cur_func.is_compute) try expr.emitComputeBoundsGuard(fc);
    var ended_with_ret = false;
    while (fc.peek() != .eof and fc.peek() != .r_brace) {
        ended_with_ret = try compileStmt(fc);
    }
    if (fc.cur_func.ret_type != .void_t and !ended_with_ret) {
        try fc.emitZeroConst(fc.cur_func.ret_type);
    }
    return fc.finishBody();
}

pub fn compileBlock(fc: *FuncCompiler) CompileError!bool {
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

pub fn compileStmt(fc: *FuncCompiler) CompileError!bool {
    const t = fc.peek();
    switch (t) {
        .kw_let => { try compileLet(fc); return false; },
        .kw_if => { try compileIf(fc); return false; },
        .kw_match => { try match_mod.compileMatchStmt(fc); return false; },
        .kw_for => { try compileFor(fc); return false; },
        .kw_return => { try compileReturn(fc); return true; },
        .kw_assert => { try compileAssert(fc); return false; },
        .kw_emit, .kw_dispatch => return fc.fail(error.UnsupportedEmitDispatch),
        .ident => {
            const w = fc.sliceAt(fc.pos);
            if (std.mem.eql(u8, w, "while")) { try compileWhile(fc); return false; }
            if (std.mem.eql(u8, w, "break")) { try compileBreak(fc); return false; }
            if (std.mem.eql(u8, w, "continue")) { try compileContinue(fc); return false; }
            try compileIdentStmt(fc);
            return false;
        },
        .l_brace => return compileBlock(fc),
        else => if (pir.isContextualIdentTag(t)) { try compileIdentStmt(fc); return false; } else return fc.fail(error.InvalidSyntax),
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
    var handle_target: ?[]const u8 = null;
    var enum_name: ?[]const u8 = null;
    if (fc.peek() == .colon) {
        fc.pos += 1;
        if (fc.peek() == .question) fc.pos += 1;
        fc.skipComments();
        if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return error.InvalidSyntax;
        const tname = fc.sliceAt(fc.pos);
        is_handle = std.mem.eql(u8, tname, "Handle");
        if (!is_handle) {
            if (fc.findEnum(tname)) |en| enum_name = en.name;
        }
        declared_ty = if (enum_name != null) .u32_t else pir.parseScalarTypeName(tname);
        fc.pos += 1;
        if (is_handle and fc.peek() == .l_paren) {
            const inner = pir.skipComments(fc.tags, fc.pos + 1, fc.limit);
            if (inner < fc.limit and pir.isWordTag(fc.tags[inner])) handle_target = fc.sliceAt(inner);
            const rp = pir.findMatching(fc.tags, fc.pos, fc.limit, .l_paren, .r_paren) orelse return error.InvalidSyntax;
            fc.pos = rp + 1;
        }
    }

    var actual_ty: SlabType = declared_ty orelse .i32_t;
    if (fc.peek() == .eq) {
        fc.pos += 1;
        const rhs_pos = fc.pos;
        if (declared_ty) |dt| {
            const val = try expr.compileExprVal(fc, dt);
            if (val.ty == .void_t or (val.is_int_lit and !val.is_nonneg_lit and dt.isUnsignedInt())) return fc.failAt(rhs_pos, error.TypeMismatch);
            if (is_handle) handle_mod.checkHandleTarget(handle_target, val.is_handle, val.handle_target) catch |e| return fc.failAt(rhs_pos, e);
            handle_mod.checkEnumCompat(enum_name, val.enum_name) catch |e| return fc.failAt(rhs_pos, e);
            try fc.coerce(val.ty, dt);
            actual_ty = dt;
        } else {
            const val = try expr.compileExprVal(fc, null);
            if (val.ty == .void_t) return error.TypeMismatch;
            actual_ty = val.ty;
            is_handle = val.is_handle;
            handle_target = val.handle_target;
            enum_name = val.enum_name;
        }
    } else {
        try fc.emitZeroConst(actual_ty);
    }

    const slot = try fc.defineLocalMeta(name, actual_ty, is_handle, handle_target, enum_name);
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
    fc.fb.has_last_set = false;
    const lo_start = fc.fb.code.items.len;
    try expr.compileExprAs(fc, .i32_t);
    const lo_end = fc.fb.code.items.len;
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

    fc.fb.has_last_set = false;
    const hi_start = fc.fb.code.items.len;
    try expr.compileExprAs(fc, .i32_t);
    const hi_end = fc.fb.code.items.len;
    const lim_slot = try fc.allocLocal(.i32);
    try fc.fb.localSet(lim_slot);
    const head = fc.fb.code.items.len;
    const capture_inner = tune_loop.beginForCapture(fc);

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
    const body_start = fc.fb.code.items.len;
    const first_tok = fc.pos;
    _ = try compileBlock(fc);
    const body_end = fc.fb.code.items.len;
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
    try tune_loop.finishForLoop(fc, capture_inner, .{
        .iv_slot = i_slot, .limit_slot = lim_slot, .inclusive = inclusive,
        .lo_start = lo_start, .lo_end = lo_end, .hi_start = hi_start, .hi_end = hi_end,
        .head = head, .body_start = body_start, .body_end = body_end,
        .first_tok = first_tok, .last_tok = fc.pos,
    });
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
        const val_pos = fc.pos;
        const val = try expr.compileExprVal(fc, fc.cur_func.ret_type);
        if (val.ty == .void_t or (val.is_int_lit and !val.is_nonneg_lit and fc.cur_func.ret_type.isUnsignedInt())) return fc.failAt(val_pos, error.TypeMismatch);
        if (fc.cur_func.ret_is_handle) handle_mod.checkHandleTarget(fc.cur_func.ret_handle_target, val.is_handle, val.handle_target) catch |e| return fc.failAt(val_pos, e);
        handle_mod.checkEnumCompat(fc.cur_func.ret_enum_name, val.enum_name) catch |e| return fc.failAt(val_pos, e);
        try fc.coerce(val.ty, fc.cur_func.ret_type);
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

fn peekAssignOp(fc: *FuncCompiler) ?tok_util.AssignTok {
    fc.skipComments();
    return tok_util.assignOpAt(fc.tags, fc.starts, fc.pos, fc.limit);
}

fn compileIdentStmt(fc: *FuncCompiler) CompileError!void {
    const start_pos = fc.pos;
    const name = fc.sliceAt(fc.pos);
    fc.pos += 1;

    // 1. Local variable assignment: `x = expr` / `x += expr` / `x |= expr` etc.
    if (peekAssignOp(fc)) |aop| {
        fc.pos += aop.tok_count;
        const loc = fc.findLocal(name) orelse return fc.failAt(start_pos, error.InvalidAssignTarget);
        if (aop.op == .set) {
            const rhs_pos = fc.pos;
            const val = try expr.compileExprVal(fc, loc.ty);
            if (val.ty == .void_t or (val.is_int_lit and !val.is_nonneg_lit and loc.ty.isUnsignedInt())) return fc.failAt(rhs_pos, error.TypeMismatch);
            if (loc.is_handle) handle_mod.checkHandleTarget(loc.handle_target, val.is_handle, val.handle_target) catch |e| return fc.failAt(rhs_pos, e);
            handle_mod.checkEnumCompat(loc.enum_name, val.enum_name) catch |e| return fc.failAt(rhs_pos, e);
            try fc.coerce(val.ty, loc.ty);
        } else {
            try fc.fb.localGet(loc.slot);
            try expr.compileExprAs(fc, loc.ty);
            try binop_mod.emitCompoundOp(fc, aop.op, loc.ty);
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
        return fc.failAt(start_pos, error.InvalidAssignTarget);
    }

    // 3. Expression statement (must be a call statement like `helper(a, b)`)
    if (fc.peek() != .l_paren) return fc.failAt(start_pos, error.InvalidSyntax);
    fc.pos = start_pos;
    const ty = try expr.compileExpr(fc);
    if (ty != .void_t) try ext.drop(&fc.fb);
}

fn compileTableAssign(fc: *FuncCompiler, tbl: *const pir.TableLayout) CompileError!void {
    fc.pos += 1; // consume '.'
    fc.skipComments();
    if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return fc.fail(error.InvalidAssignTarget);
    const field_pos = fc.pos;
    const field = fc.sliceAt(fc.pos);
    fc.pos += 1;

    if (std.mem.eql(u8, field, "cap")) return fc.failAt(field_pos, error.InvalidAssignTarget);

    if (std.mem.eql(u8, field, "len") or std.mem.eql(u8, field, "count")) {
        const aop = peekAssignOp(fc) orelse return fc.fail(error.InvalidAssignTarget);
        fc.pos += aop.tok_count;
        try fc.fb.i32Const(@intCast(tbl.base_offset));
        if (aop.op == .set) {
            try expr.compileExprAs(fc, .i32_t);
        } else {
            try fc.fb.i32Const(@intCast(tbl.base_offset));
            try fc.fb.i32Load(2, 0);
            try expr.compileExprAs(fc, .i32_t);
            try binop_mod.emitCompoundOp(fc, aop.op, .i32_t);
        }
        try fc.fb.i32Store(2, 0);
        return;
    }

    const order_col = tbl.orderColumn();
    const is_order = std.mem.eql(u8, field, "order");
    const col: *const pir.ColLayout = if (is_order) &order_col else tbl.findColumn(field) orelse return fc.failAt(field_pos, error.UnknownColumn);
    const is_aosoa = tbl.layout_kind == .aosoa4 and !is_order;

    var is_dyn_indexed = false;
    var folded_off: u32 = 0;
    if (fc.peek() == .l_bracket) {
        fc.pos += 1;
        if (lit_mod.tryConsumeConstIndex(fc, col.len)) |k| {
            try fc.fb.i32Const(0);
            folded_off = if (is_aosoa) aosoa.constElemOffset(tbl, k) else k *| col.elem_size;
        } else {
            is_dyn_indexed = true;
            fc.skipComments();
            const idx_start = fc.pos;
            const idx_val = try expr.compileExprVal(fc, .i32_t);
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
        const rhs_pos = fc.pos;
        const val = try expr.compileExprVal(fc, val_ty);
        if (val.ty == .void_t or (val.is_int_lit and !val.is_nonneg_lit and val_ty.isUnsignedInt())) return fc.failAt(rhs_pos, error.TypeMismatch);
        if (col.elem_type == .handle_t) handle_mod.checkHandleTarget(col.handle_target, val.is_handle, val.handle_target) catch |e| return fc.failAt(rhs_pos, e);
        handle_mod.checkEnumCompat(col.enum_name, val.enum_name) catch |e| return fc.failAt(rhs_pos, e);
        try fc.coerce(val.ty, val_ty);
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
        try binop_mod.emitCompoundOp(fc, aop.op, loaded_ty);
    }
    try fc.emitColStore(col, abs_off);
}
