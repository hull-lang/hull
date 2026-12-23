//! Generational `Handle(T)` allocator & lifecycle intrinsics (`insert`, `alive`, `delete`)
//! plus inline checked handle indexing (`Table.col[h]`) for `.hull` -> WebAssembly 2.0.
//!
//! Encoding matches `hull-sim` parity with zero extra table header bytes:
//! - `gens[slot]` (`u16` at `tbl.gens_offset`): `0` = never used / dead;
//!   live generations are odd (`(old_gen + 1) | 1`); deleted generations are even (`(old_gen + 1) & 0xFFFE`).
//! - `base + 0` (`u32`): live row count `len`.
//! - `base + 4` (`u32`): for `.ring` -> `ring_cursor: u32`;
//!   for non-ring -> `high_water: u16` (`base + 4`) and `free_count: u16` (`base + 6`).
//! - `order[0..len]` (`u16` at `tbl.order_offset`): dense live slot order;
//!   for non-ring, `order[cap - free_count .. cap]` stores the recycled free stack (`len + free_count <= cap`).
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const ext = @import("wasm_enc_ext.zig");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const expr = @import("wasm_compile_expr.zig");
const lit_mod = @import("wasm_literal.zig");

const FuncCompiler = ctx_mod.FuncCompiler;
const CompileError = ctx_mod.CompileError;
const ExprVal = lit_mod.ExprVal;

pub const MAX_HANDLE_CAPACITY: u32 = 65534;

fn checkHandleCapacity(fc: *FuncCompiler, tbl: *const pir.TableLayout, pos: usize) CompileError!void {
    if (tbl.capacity > MAX_HANDLE_CAPACITY) return fc.failAt(pos, error.HandleCapacityExceeded);
}

pub fn checkHandleTarget(expected: ?[]const u8, got_is_handle: bool, got_target: ?[]const u8) CompileError!void {
    if (!got_is_handle) return;
    if (expected) |exp| if (got_target) |got| if (!std.mem.eql(u8, exp, got)) return error.TypeMismatch;
}

pub fn checkEnumCompat(expected: ?[]const u8, got: ?[]const u8) CompileError!void {
    if (expected) |exp| if (got) |g| if (!std.mem.eql(u8, exp, g)) return error.TypeMismatch;
}

fn emitAddConst(fc: *FuncCompiler, local: u32, delta: i32) CompileError!void {
    try fc.fb.localGet(local);
    try fc.fb.i32Const(delta);
    try fc.fb.i32Add();
}

fn emitLoadU32(fc: *FuncCompiler, offset: u32) CompileError!void {
    try fc.fb.i32Const(0);
    try fc.fb.i32Load(2, offset);
}

fn emitLoadU16Idx(fc: *FuncCompiler, idx_local: u32, offset: u32) CompileError!void {
    try fc.fb.localGet(idx_local);
    try fc.fb.i32Const(1);
    try fc.fb.i32Shl();
    try fc.fb.i32Load16U(1, offset);
}

fn emitStoreU16Idx(fc: *FuncCompiler, idx_local: u32, val_local: u32, offset: u32) CompileError!void {
    try fc.fb.localGet(idx_local);
    try fc.fb.i32Const(1);
    try fc.fb.i32Shl();
    try fc.fb.localGet(val_local);
    try ext.i32Store16(&fc.fb, 1, offset);
}

fn emitUnpackAndCheckRange(fc: *FuncCompiler, cap: u32, l_slot: u32, l_gen: u32) CompileError!void {
    try fc.fb.localTee(l_slot);
    try fc.fb.i32Const(16);
    try fc.fb.i32ShrU();
    try fc.fb.localTee(l_gen);
    try fc.fb.i32Const(1);
    try fc.fb.i32And();

    try fc.fb.localGet(l_slot);
    try fc.fb.i32Const(0xFFFF);
    try fc.fb.i32And();
    try fc.fb.localTee(l_slot);
    try fc.fb.i32Const(@bitCast(cap));
    try fc.fb.i32LtU();
    try fc.fb.i32And();
}

/// Validates a packed `Handle(T)` on the Wasm stack against `tbl` and `col_len`:
/// traps (`unreachable`) if null, even/dead generation, out-of-bounds slot, or stale generation.
/// Leaves the validated `slot = h & 0xFFFF` on the stack.
pub fn emitHandleCheckAndSlot(fc: *FuncCompiler, tbl: *const pir.TableLayout, col_len: u32) CompileError!void {
    if (tbl.capacity > MAX_HANDLE_CAPACITY) return fc.fail(error.HandleCapacityExceeded);
    const l_slot = try fc.scratchIdx();
    const l_gen = try fc.scratchI32A();

    try emitUnpackAndCheckRange(fc, @min(col_len, tbl.capacity), l_slot, l_gen);
    try fc.fb.i32Eqz();
    try fc.fb.ifBlock(.void);
    try ext.unreachableOp(&fc.fb);
    try fc.fb.end();

    try emitLoadU16Idx(fc, l_slot, tbl.gens_offset);
    try fc.fb.localGet(l_gen);
    try fc.fb.i32Ne();
    try fc.fb.ifBlock(.void);
    try ext.unreachableOp(&fc.fb);
    try fc.fb.end();

    try fc.fb.localGet(l_slot);
}

fn expectComma(fc: *FuncCompiler) CompileError!void {
    if (fc.peek() != .comma) return error.ArityMismatch;
    fc.pos += 1;
}

fn expectCloseParen(fc: *FuncCompiler) CompileError!void {
    if (fc.peek() == .comma) fc.pos += 1;
    if (fc.peek() != .r_paren) return error.ArityMismatch;
    fc.pos += 1;
}

/// Compiles `insert(Table)` -> packed `Handle(Table)` `(gen << 16) | slot`, or `0` when full for `reject`/`drop_newest`.
pub fn compileInsert(fc: *FuncCompiler) CompileError!ExprVal {
    if (!pir.isContextualIdentTag(fc.peek())) return fc.fail(error.ArityMismatch);
    const tbl_pos = fc.pos;
    const tbl = fc.findTableRef(fc.sliceAt(fc.pos)) orelse return fc.fail(error.UnknownIdentifier);
    try checkHandleCapacity(fc, tbl, tbl_pos);
    fc.pos += 1;
    try expectCloseParen(fc);

    if (tbl.policy == .ring) try emitInsertRing(fc, tbl) else try emitInsertBounded(fc, tbl);
    return .{ .ty = .u32_t, .is_handle = true, .handle_target = tbl.name };
}

fn emitBumpOddGenAndPack(fc: *FuncCompiler, tbl: *const pir.TableLayout, l_slot: u32, l_gen: u32) CompileError!void {
    // l_gen = ((gens[l_slot] + 1) | 1) & 0xFFFF
    try emitLoadU16Idx(fc, l_slot, tbl.gens_offset);
    try fc.fb.i32Const(1);
    try fc.fb.i32Add();
    try fc.fb.i32Const(1);
    try ext.i32Or(&fc.fb);
    try fc.fb.i32Const(0xFFFF);
    try fc.fb.i32And();
    try fc.fb.localSet(l_gen);

    try emitStoreU16Idx(fc, l_slot, l_gen, tbl.gens_offset);

    // Push (l_gen << 16) | (l_slot & 0xFFFF)
    try fc.fb.localGet(l_gen);
    try fc.fb.i32Const(16);
    try fc.fb.i32Shl();
    try fc.fb.localGet(l_slot);
    try fc.fb.i32Const(0xFFFF);
    try fc.fb.i32And();
    try ext.i32Or(&fc.fb);
}

fn emitInsertRing(fc: *FuncCompiler, tbl: *const pir.TableLayout) CompileError!void {
    const l_slot = try fc.allocLocal(.i32);
    const l_gen = try fc.allocLocal(.i32);
    const l_len = try fc.allocLocal(.i32);
    const l_k = try fc.allocLocal(.i32);

    // l_slot = ring_cursor % cap; ring_cursor = (l_slot + 1) % cap
    try emitLoadU32(fc, tbl.base_offset + 4);
    try fc.fb.i32Const(@bitCast(tbl.capacity));
    try ext.i32RemU(&fc.fb);
    try fc.fb.localSet(l_slot);
    try fc.fb.i32Const(0);
    try emitAddConst(fc, l_slot, 1);
    try fc.fb.i32Const(@bitCast(tbl.capacity));
    try ext.i32RemU(&fc.fb);
    try fc.fb.i32Store(2, tbl.base_offset + 4);

    // Dead/fresh slot -> append to order & increment len; live slot -> rotate to tail of order
    try emitLoadU16Idx(fc, l_slot, tbl.gens_offset);
    try fc.fb.i32Const(1);
    try fc.fb.i32And();
    try fc.fb.i32Eqz();
    try fc.fb.ifBlock(.void);
    try emitLoadU32(fc, tbl.base_offset);
    try fc.fb.localTee(l_len);
    try fc.fb.i32Const(@bitCast(tbl.capacity));
    try fc.fb.i32LtU();
    try fc.fb.ifBlock(.void);
    try emitStoreU16Idx(fc, l_len, l_slot, tbl.order_offset);
    try fc.fb.i32Const(0);
    try emitAddConst(fc, l_len, 1);
    try fc.fb.i32Store(2, tbl.base_offset);
    try fc.fb.end();
    try fc.fb.elseBlock();
    try emitRemoveFromOrder(fc, tbl, l_slot, l_len, l_k, false);
    try fc.fb.localGet(l_len);
    try fc.fb.i32Const(0);
    try fc.fb.i32GtU();
    try fc.fb.ifBlock(.void);
    try emitAddConst(fc, l_len, -1);
    try fc.fb.localSet(l_k);
    try emitStoreU16Idx(fc, l_k, l_slot, tbl.order_offset);
    try fc.fb.end();
    try fc.fb.end();

    try emitBumpOddGenAndPack(fc, tbl, l_slot, l_gen);
}

fn emitInsertBounded(fc: *FuncCompiler, tbl: *const pir.TableLayout) CompileError!void {
    const l_slot = try fc.allocLocal(.i32);
    const l_gen = try fc.allocLocal(.i32);
    const l_len = try fc.allocLocal(.i32);
    const l_fc = try fc.allocLocal(.i32);

    // If len >= cap: for .lru evict order[0] (oldest live slot); otherwise return 0 (null handle).
    try emitLoadU32(fc, tbl.base_offset);
    try fc.fb.localTee(l_len);
    try fc.fb.i32Const(@bitCast(tbl.capacity));
    try fc.fb.i32GeU();
    try fc.fb.ifBlock(.i32);
    if (tbl.policy == .lru) {
        try emitEvictLru(fc, tbl, l_slot, l_gen);
    } else {
        try fc.fb.i32Const(0);
    }
    try fc.fb.elseBlock();
    // Pop from free stack at order[cap - free_count] if free_count > 0, else bump high_water
    try fc.fb.i32Const(0);
    try fc.fb.i32Load16U(1, tbl.base_offset + 6);
    try fc.fb.localTee(l_fc);
    try fc.fb.i32Const(0);
    try fc.fb.i32GtU();
    try fc.fb.ifBlock(.void);
    try fc.fb.i32Const(@bitCast(tbl.capacity));
    try fc.fb.localGet(l_fc);
    try fc.fb.i32Sub();
    try fc.fb.localSet(l_slot);
    try emitLoadU16Idx(fc, l_slot, tbl.order_offset);
    try fc.fb.localSet(l_slot);
    try fc.fb.i32Const(0);
    try emitAddConst(fc, l_fc, -1);
    try ext.i32Store16(&fc.fb, 1, tbl.base_offset + 6);
    try fc.fb.elseBlock();
    try fc.fb.i32Const(0);
    try fc.fb.i32Load16U(1, tbl.base_offset + 4);
    try fc.fb.localTee(l_slot);
    try fc.fb.i32Const(@bitCast(tbl.capacity));
    try fc.fb.i32LtU();
    try fc.fb.ifBlock(.void);
    try fc.fb.i32Const(0);
    try emitAddConst(fc, l_slot, 1);
    try ext.i32Store16(&fc.fb, 1, tbl.base_offset + 4);
    try fc.fb.end();
    try fc.fb.end();

    try fc.fb.localGet(l_slot);
    try fc.fb.i32Const(@bitCast(tbl.capacity));
    try fc.fb.i32GeU();
    try fc.fb.ifBlock(.i32);
    try fc.fb.i32Const(0);
    try fc.fb.elseBlock();
    try emitStoreU16Idx(fc, l_len, l_slot, tbl.order_offset);
    try fc.fb.i32Const(0);
    try emitAddConst(fc, l_len, 1);
    try fc.fb.i32Store(2, tbl.base_offset);
    try emitBumpOddGenAndPack(fc, tbl, l_slot, l_gen);
    try fc.fb.end();
    try fc.fb.end();
}

/// Shifts `order[l_k .. l_lim - 1]` left by 1 from `order[l_k + 1 .. l_lim]`.
fn emitShiftOrderLeft(fc: *FuncCompiler, tbl: *const pir.TableLayout, l_k: u32, l_lim: u32) CompileError!void {
    try fc.fb.block(.void);
    try fc.fb.loop(.void);
    try fc.fb.localGet(l_k);
    try fc.fb.localGet(l_lim);
    try fc.fb.i32GeU();
    try fc.fb.brIf(1);
    try fc.fb.localGet(l_k);
    try fc.fb.i32Const(1);
    try fc.fb.i32Shl();
    try emitAddConst(fc, l_k, 1);
    try fc.fb.i32Const(1);
    try fc.fb.i32Shl();
    try fc.fb.i32Load16U(1, tbl.order_offset);
    try ext.i32Store16(&fc.fb, 1, tbl.order_offset);
    try emitAddConst(fc, l_k, 1);
    try fc.fb.localSet(l_k);
    try fc.fb.br(0);
    try fc.fb.end();
    try fc.fb.end();
}

/// Evicts oldest live slot (`order[0]`), shifts `order` left, appends evicted slot at `order[cap - 1]`,
/// bumps its generation to the next odd value, and leaves the new packed handle on the stack.
fn emitEvictLru(fc: *FuncCompiler, tbl: *const pir.TableLayout, l_slot: u32, l_gen: u32) CompileError!void {
    try fc.fb.i32Const(0);
    try fc.fb.i32Load16U(1, tbl.order_offset);
    try fc.fb.localSet(l_slot);
    if (tbl.capacity > 1) {
        const l_k = try fc.allocLocal(.i32);
        const l_lim = try fc.allocLocal(.i32);
        try fc.fb.i32Const(0);
        try fc.fb.localSet(l_k);
        try fc.fb.i32Const(@bitCast(tbl.capacity - 1));
        try fc.fb.localSet(l_lim);
        try emitShiftOrderLeft(fc, tbl, l_k, l_lim);
    }
    try fc.fb.i32Const(@bitCast((tbl.capacity - 1) * 2));
    try fc.fb.localGet(l_slot);
    try ext.i32Store16(&fc.fb, 1, tbl.order_offset);
    try emitBumpOddGenAndPack(fc, tbl, l_slot, l_gen);
}

/// Removes `l_slot` from `order[0..len]`, shifting trailing entries left by 1.
fn emitRemoveFromOrder(
    fc: *FuncCompiler,
    tbl: *const pir.TableLayout,
    l_slot: u32,
    l_len: u32,
    l_k: u32,
    decrement_len: bool,
) CompileError!void {
    try emitLoadU32(fc, tbl.base_offset);
    try fc.fb.localTee(l_len);
    try fc.fb.i32Const(0);
    try fc.fb.i32GtU();
    try fc.fb.ifBlock(.void);
    try fc.fb.i32Const(0);
    try fc.fb.localSet(l_k);
    try fc.fb.block(.void);
    try fc.fb.loop(.void);
    try fc.fb.localGet(l_k);
    try fc.fb.localGet(l_len);
    try fc.fb.i32GeU();
    try fc.fb.brIf(1);
    try emitLoadU16Idx(fc, l_k, tbl.order_offset);
    try fc.fb.localGet(l_slot);
    try fc.fb.i32Eq();
    try fc.fb.ifBlock(.void);
    const l_lim = try fc.allocLocal(.i32);
    try emitAddConst(fc, l_len, -1);
    try fc.fb.localSet(l_lim);
    if (decrement_len) {
        try fc.fb.i32Const(0);
        try fc.fb.localGet(l_lim);
        try fc.fb.i32Store(2, tbl.base_offset);
    }
    try emitShiftOrderLeft(fc, tbl, l_k, l_lim);
    try fc.fb.br(2);
    try fc.fb.end();
    try emitAddConst(fc, l_k, 1);
    try fc.fb.localSet(l_k);
    try fc.fb.br(0);
    try fc.fb.end();
    try fc.fb.end();
    try fc.fb.end();
}

fn parseTableAndHandleArgs(fc: *FuncCompiler) CompileError!*const pir.TableLayout {
    if (!pir.isContextualIdentTag(fc.peek())) return fc.fail(error.ArityMismatch);
    const tbl_pos = fc.pos;
    const tbl = fc.findTableRef(fc.sliceAt(fc.pos)) orelse return fc.fail(error.UnknownIdentifier);
    try checkHandleCapacity(fc, tbl, tbl_pos);
    fc.pos += 1;
    try expectComma(fc);
    const arg_pos = fc.pos;
    const hv = try expr.compileExprVal(fc, .u32_t);
    if (hv.ty == .void_t) return fc.failAt(arg_pos, error.TypeMismatch);
    checkHandleTarget(tbl.name, hv.is_handle, hv.handle_target) catch |e| return fc.failAt(arg_pos, e);
    try fc.coerce(hv.ty, .u32_t);
    try expectCloseParen(fc);
    return tbl;
}

/// Compiles `alive(Table, h) -> bool`: returns `1` iff `h != 0`, `(gen & 1) == 1`, `slot < cap`, and `gens[slot] == gen`.
pub fn compileAlive(fc: *FuncCompiler) CompileError!ExprVal {
    const tbl = try parseTableAndHandleArgs(fc);
    const l_slot = try fc.allocLocal(.i32);
    const l_gen = try fc.allocLocal(.i32);

    try emitUnpackAndCheckRange(fc, tbl.capacity, l_slot, l_gen);
    try fc.fb.ifBlock(.i32);
    try emitLoadU16Idx(fc, l_slot, tbl.gens_offset);
    try fc.fb.localGet(l_gen);
    try fc.fb.i32Eq();
    try fc.fb.elseBlock();
    try fc.fb.i32Const(0);
    try fc.fb.end();

    return .{ .ty = .bool_t };
}

/// Compiles `delete(Table, h) -> bool`: invalidates `gens[slot]` to even, updates `order`/`len`, recycles slot.
pub fn compileDelete(fc: *FuncCompiler) CompileError!ExprVal {
    const tbl = try parseTableAndHandleArgs(fc);
    const l_slot = try fc.allocLocal(.i32);
    const l_gen = try fc.allocLocal(.i32);
    const l_len = try fc.allocLocal(.i32);
    const l_k = try fc.allocLocal(.i32);

    try emitUnpackAndCheckRange(fc, tbl.capacity, l_slot, l_gen);
    try fc.fb.ifBlock(.i32);
    try emitLoadU16Idx(fc, l_slot, tbl.gens_offset);
    try fc.fb.localGet(l_gen);
    try fc.fb.i32Eq();
    try fc.fb.ifBlock(.i32);
    // Invalidate gens[slot] to even: (l_gen + 1) & 0xFFFE
    try fc.fb.localGet(l_gen);
    try fc.fb.i32Const(1);
    try fc.fb.i32Add();
    try fc.fb.i32Const(0xFFFE);
    try fc.fb.i32And();
    try fc.fb.localSet(l_gen);
    try emitStoreU16Idx(fc, l_slot, l_gen, tbl.gens_offset);

    try emitRemoveFromOrder(fc, tbl, l_slot, l_len, l_k, true);

    // Push l_slot onto free stack at order[cap - free_count] for non-ring policies
    if (tbl.policy != .ring) {
        try fc.fb.i32Const(0);
        try fc.fb.i32Const(0);
        try fc.fb.i32Load16U(1, tbl.base_offset + 6);
        try fc.fb.i32Const(1);
        try fc.fb.i32Add();
        try fc.fb.localTee(l_k);
        try ext.i32Store16(&fc.fb, 1, tbl.base_offset + 6);

        try fc.fb.localGet(l_k);
        try fc.fb.i32Const(@bitCast(tbl.capacity));
        try fc.fb.i32LeU();
        try fc.fb.ifBlock(.void);
        try fc.fb.i32Const(@bitCast(tbl.capacity));
        try fc.fb.localGet(l_k);
        try fc.fb.i32Sub();
        try fc.fb.localSet(l_k);
        try emitStoreU16Idx(fc, l_k, l_slot, tbl.order_offset);
        try fc.fb.end();
    }
    try fc.fb.i32Const(1);
    try fc.fb.elseBlock();
    try fc.fb.i32Const(0);
    try fc.fb.end();
    try fc.fb.elseBlock();
    try fc.fb.i32Const(0);
    try fc.fb.end();

    return .{ .ty = .bool_t };
}
