//! Pure Layer 1 Slab Core intrinsic & ALU instruction lowering helpers.
//! Extracted from `core_emit_fn.zig` to keep every module compact (< 420 lines).
//! Lowers `byte_at(ptr, idx)` -> `LDRB Wt, [Xn, Xm]`, `byte_set(ptr, idx, val)` -> `STRB Wt, [Xn, Xm]`,
//! `i64_at(ptr, idx)` -> `LDR Xt, [Xn, Xm, LSL #3]`, and `i64_set(ptr, idx, val)` -> `STR Xt, [Xn, Xm, LSL #3]`
//! (all 1-instruction, zero call overhead, leaf-safe, with full stack-spill support).

const std = @import("std");
const ast = @import("core_ast.zig");
const enc = @import("arm64_enc.zig");
const cg_mod = @import("core_codegen.zig");
const emit_fn = @import("core_emit_fn.zig");

const Reg = enc.Reg;
const Cond = enc.Cond;
const FnCodegen = emit_fn.FnCodegen;
const SavedTemp = emit_fn.SavedTemp;

pub fn isByteAtIntrinsic(name: []const u8) bool {
    return std.mem.eql(u8, name, "byte_at");
}

pub fn isByteSetIntrinsic(name: []const u8) bool {
    return std.mem.eql(u8, name, "byte_set");
}

pub fn isI64AtIntrinsic(name: []const u8) bool {
    return std.mem.eql(u8, name, "i64_at");
}

pub fn isI64SetIntrinsic(name: []const u8) bool {
    return std.mem.eql(u8, name, "i64_set");
}

pub fn isByteIntrinsic(name: []const u8) bool {
    return isByteAtIntrinsic(name) or isByteSetIntrinsic(name);
}

pub fn isMemIntrinsic(name: []const u8) bool {
    return isByteAtIntrinsic(name) or isByteSetIntrinsic(name) or
        isI64AtIntrinsic(name) or isI64SetIntrinsic(name);
}

pub fn exprHasCall(mod: *const ast.CoreModule, eid: u32) bool {
    return switch (mod.exprs.items[eid]) {
        .int_lit, .ident => false,
        .unary => |u| exprHasCall(mod, u.operand),
        .binary => |b| exprHasCall(mod, b.lhs) or exprHasCall(mod, b.rhs),
        .call => |c| if (isMemIntrinsic(c.callee)) blk: {
            for (mod.arg_lists.items[c.args_start..][0..c.args_len]) |aid| {
                if (exprHasCall(mod, aid)) break :blk true;
            }
            break :blk false;
        } else true,
    };
}

pub fn cmpCond(op: ast.BinOp) ?Cond {
    return switch (op) {
        .eq => .eq, .ne => .ne, .lt => .lt, .le => .le, .gt => .gt, .ge => .ge,
        else => null,
    };
}

/// Lowers `byte_at(ptr, idx)` -> `LDRB Wd, [Xn, Xm]` or `i64_at(ptr, idx)` -> `LDR Xd, [Xn, Xm, LSL #3]`.
pub fn emitMemLoad(
    cg: *FnCodegen,
    dst: Reg,
    args_start: u32,
    args_len: u32,
    is_i64: bool,
) cg_mod.CodegenError!void {
    if (args_len != 2) return error.ArityMismatch;
    const args = cg.mod.arg_lists.items[args_start..][0..2];
    if (cg.localReg(args[0])) |pr| {
        if (cg.localReg(args[1])) |ir| {
            return if (is_i64) cg.a.ldrXRegLsl3(dst, pr, ir) else cg.a.ldrbReg(dst, pr, ir);
        }
        try cg.emitExpr(args[1]);
        return if (is_i64) cg.a.ldrXRegLsl3(dst, pr, .x0) else cg.a.ldrbReg(dst, pr, .x0);
    }
    try cg.emitExpr(args[0]);
    if (cg.localReg(args[1])) |ir| {
        return if (is_i64) cg.a.ldrXRegLsl3(dst, .x0, ir) else cg.a.ldrbReg(dst, .x0, ir);
    }
    const saved = try cg.pushTemp(.x0, exprHasCall(cg.mod, args[1]));
    try cg.emitExpr(args[1]);
    const ptr_reg = try cg.materializeSaved(saved, .x8);
    if (is_i64) try cg.a.ldrXRegLsl3(dst, ptr_reg, .x0) else try cg.a.ldrbReg(dst, ptr_reg, .x0);
    cg.popTemp(saved);
}

pub fn emitByteAt(cg: *FnCodegen, dst: Reg, args_start: u32, args_len: u32) cg_mod.CodegenError!void {
    return emitMemLoad(cg, dst, args_start, args_len, false);
}

pub fn emitI64At(cg: *FnCodegen, dst: Reg, args_start: u32, args_len: u32) cg_mod.CodegenError!void {
    return emitMemLoad(cg, dst, args_start, args_len, true);
}

/// Lowers `byte_set(ptr, idx, val)` -> `STRB Wt, [Xn, Xm]` or `i64_set(ptr, idx, val)` -> `STR Xt, [Xn, Xm, LSL #3]`.
/// When `need_result` is true (expression position), also leaves `val` in `X0`.
pub fn emitMemStore(
    cg: *FnCodegen,
    args_start: u32,
    args_len: u32,
    need_result: bool,
    is_i64: bool,
) cg_mod.CodegenError!void {
    if (args_len != 3) return error.ArityMismatch;
    const args = cg.mod.arg_lists.items[args_start..][0..3];

    var ptr_saved: ?SavedTemp = null;
    const ptr_local = cg.localReg(args[0]);
    if (ptr_local == null) {
        try cg.emitExpr(args[0]);
        ptr_saved = try cg.pushTemp(.x0, exprHasCall(cg.mod, args[1]) or exprHasCall(cg.mod, args[2]));
    }

    var idx_saved: ?SavedTemp = null;
    const idx_local = cg.localReg(args[1]);
    if (idx_local == null) {
        try cg.emitExpr(args[1]);
        idx_saved = try cg.pushTemp(.x0, exprHasCall(cg.mod, args[2]));
    }

    const val_reg: Reg = if (cg.localReg(args[2])) |vr| vr else blk: {
        try cg.emitExpr(args[2]);
        break :blk Reg.x0;
    };

    const ptr_reg = if (ptr_local) |pr| pr else try cg.materializeSaved(ptr_saved.?, .x8);
    const idx_reg = if (idx_local) |ir| ir else try cg.materializeSaved(idx_saved.?, .x16);
    if (is_i64) try cg.a.strXRegLsl3(val_reg, ptr_reg, idx_reg) else try cg.a.strbReg(val_reg, ptr_reg, idx_reg);

    if (idx_saved) |s| cg.popTemp(s);
    if (ptr_saved) |s| cg.popTemp(s);

    if (need_result and val_reg != .x0) {
        try cg.a.movReg(.x0, val_reg);
    }
}

pub fn emitByteSet(cg: *FnCodegen, args_start: u32, args_len: u32, need_result: bool) cg_mod.CodegenError!void {
    return emitMemStore(cg, args_start, args_len, need_result, false);
}

pub fn emitI64Set(cg: *FnCodegen, args_start: u32, args_len: u32, need_result: bool) cg_mod.CodegenError!void {
    return emitMemStore(cg, args_start, args_len, need_result, true);
}

pub fn emitBinReg(cg: *FnCodegen, op: ast.BinOp, lhs: Reg, rhs: Reg) enc.EncodeError!void {
    switch (op) {
        .add => try cg.a.addReg(.x0, lhs, rhs),
        .sub => try cg.a.subReg(.x0, lhs, rhs),
        .mul => try cg.a.mul(.x0, lhs, rhs),
        .div => try cg.a.sdiv(.x0, lhs, rhs),
        .mod => {
            try cg.a.sdiv(.x16, lhs, rhs);
            try cg.a.msub(.x0, .x16, rhs, lhs);
        },
        .bit_and => try cg.a.andReg(.x0, lhs, rhs),
        .bit_or => try cg.a.orrReg(.x0, lhs, rhs),
        .bit_xor => try cg.a.eorReg(.x0, lhs, rhs),
        .shl => try cg.a.lslv(.x0, lhs, rhs),
        .shr => try cg.a.asrv(.x0, lhs, rhs),
        .eq, .ne, .lt, .le, .gt, .ge => {
            try cg.a.cmpReg(lhs, rhs);
            try cg.a.cset(.x0, cmpCond(op).?);
        },
        .log_and, .log_or => unreachable,
    }
}
