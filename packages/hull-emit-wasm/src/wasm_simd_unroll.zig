//! Unrolled SIMD128 main-loop emitters for `wasm_simd_emit.zig`:
//!   1. 4-accumulator 16-lane (`64 B/iter`) `f32x4` sum/dot reductions with deterministic
//!      pairwise tree reduction `(a0 + a1) + (a2 + a3)` into `red_vecs[0]`.
//!   2. 2× unrolled 8-lane (`32 B/iter`) low-pressure non-reduction store loops with zero
//!      extra live `v128` registers across sub-iterations.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const simd = @import("wasm_simd_enc.zig");
const emit_mod = @import("wasm_simd_emit.zig");

const Emitter = emit_mod.Emitter;
const Simd = simd.Simd;

pub const UnrollPlan = enum { none, red4, store2 };

/// Alignment is worth up to 3 extra scalar rows from about this capacity (measured in V8 on arm64).
pub const min_peel_rows: u32 = 256;

/// Runs up to 3 scalar rows, so that most column addresses are multiples of 16. Column
/// offsets are constants, so the row phase is known here and an aligned layout costs nothing.
pub fn peelToAlignment(em: *Emitter, loop: emit_mod.ScalarLoop, end: u32) error{OutOfMemory}!void {
    var votes: [4]u32 = @splat(0);
    for (em.nodes, 0..) |n, id| {
        const is_access = n.kind == .store or n.op == @intFromEnum(Simd.v128_load);
        if (is_access and em.isLiveOp(id)) votes[(0 -% (n.imm >> 2)) & 3] += 1;
    }
    const phase = std.mem.indexOfMax(u32, &votes);
    if (phase == 0) return;

    const fb = &em.fb;
    try fb.block(.void);
    try fb.loop(.void);
    try fb.localGet(loop.iv_slot);
    try fb.i32Const(3);
    try fb.i32And();
    try fb.i32Const(@intCast(phase));
    try fb.i32Eq();
    try fb.brIf(1);
    try fb.localGet(loop.iv_slot);
    try fb.localGet(end);
    try fb.i32GeS();
    try fb.brIf(1);
    // The body has no branch out of itself, so its bytes are valid at any depth.
    try fb.code.appendSlice(fb.gpa, em.fc.fb.code.items[loop.body_start..loop.body_end]);
    fb.has_last_set = false;
    try fb.localGet(loop.iv_slot);
    try fb.i32Const(1);
    try fb.i32Add();
    try fb.localSet(loop.iv_slot);
    try fb.br(0);
    try fb.end();
    try fb.end();
}

/// Safe upper bound on `memarg.offset` so `n.imm + 3 * step_bytes` and `4 * step_bytes` never overflow `u32`.
pub fn allMemImmsSafe(em: *const Emitter) bool {
    const max_step: u64 = @as(u64, em.step_bytes) * 4;
    if (max_step >= std.math.maxInt(u32)) return false;
    const limit: u32 = std.math.maxInt(u32) - @as(u32, @intCast(max_step));
    for (em.nodes, 0..) |n, id| {
        if (!em.isLiveOp(id)) continue;
        const is_mem = n.kind == .store or (n.kind == .vec and n.op == @intFromEnum(Simd.v128_load));
        if (is_mem and n.imm > limit) return false;
    }
    return true;
}

/// Selects a register-pressure-safe unroll strategy for the hoisted SIMD loop.
pub fn choosePlan(em: *const Emitter, min_cap: u32, hoist_v128: usize, iter_v128: usize) UnrollPlan {
    if (min_cap < 16 or !allMemImmsSafe(em)) return .none;

    if (em.reds.len == 1) {
        for (em.shifted_bounds) |sb| if (sb.cap < 16) return .none;
        // Total live `v128` locals: hoisted splats + 4 accumulators (a0..a3) + per-sub-iter temps.
        // Capped at <= 10 v128 locals to limit register pressure on 16-XMM targets.
        if (hoist_v128 + 4 + iter_v128 <= 10) return .red4;
        return .none;
    }

    if (em.reds.len == 0 and em.shifted_bounds.len == 0 and em.nodes.len <= 64) {
        // Sub-iteration 0 completes before sub-iteration 1 starts, reusing the exact same temp locals.
        if (hoist_v128 + iter_v128 <= 8) return .store2;
    }
    return .none;
}

/// Emits a 16-lane (`64 B/iter`) 4-accumulator reduction loop when `(end - ptr) >= 64`,
/// then folds `(a0 + a1) + (a2 + a3)` into `accs[0]` (`red_vecs[0]`).
pub fn emitRed4Loop(
    em: *Emitter,
    end: u32,
    crosses_store: []const bool,
    accs: [4]u32,
) error{OutOfMemory}!void {
    const fb = &em.fb;
    const step = em.step_bytes;
    const big_step = step * 4;
    const lim = try em.fc.allocLocal(.i32);

    try fb.localGet(end);
    try fb.localGet(em.ptr);
    try fb.i32Sub();
    try fb.i32Const(@bitCast(big_step));
    try fb.i32GeU();
    try fb.ifBlock(.void);

    try fb.localGet(end);
    try fb.i32Const(@bitCast(big_step));
    try fb.i32Sub();
    try fb.localSet(lim);

    // accs[0] (`red_vecs[0]`) is already initialized to 0 before this block.
    for (accs[1..]) |a| {
        try fb.v128Const(.{0} ** 16);
        try fb.localSet(a);
    }

    try fb.loop(.void);
    inline for (0..4) |k| {
        try em.emitSubIter(crosses_store, @as(u32, k) * step, accs[k]);
    }
    try fb.localGet(em.ptr);
    try fb.i32Const(@bitCast(big_step));
    try fb.i32Add();
    try fb.localTee(em.ptr);
    try fb.localGet(lim);
    try fb.i32LeU();
    try fb.brIf(0);
    try fb.end();

    // Deterministic pairwise reduction tree: (a0 + a1) + (a2 + a3) -> red_vecs[0]
    try fb.localGet(accs[0]);
    try fb.localGet(accs[1]);
    try fb.f32x4Add();
    try fb.localGet(accs[2]);
    try fb.localGet(accs[3]);
    try fb.f32x4Add();
    try fb.f32x4Add();
    try fb.localSet(accs[0]);

    try fb.end();
}

/// Emits a 2× unrolled 8-lane main loop for low-pressure non-reduction store loops.
/// Sub-iteration 0 (`+0`) finishes completely before sub-iteration 1 (`+step`) starts, reusing the
/// same temp `v128` locals with zero cross-iteration aliasing (proven by `Lifter.checkAliases`).
pub fn emitStore2Loop(
    em: *Emitter,
    end: u32,
    crosses_store: []const bool,
) error{OutOfMemory}!void {
    const fb = &em.fb;
    const step = em.step_bytes;
    const big_step = step * 2;
    const lim = try em.fc.allocLocal(.i32);

    try fb.localGet(end);
    try fb.localGet(em.ptr);
    try fb.i32Sub();
    try fb.i32Const(@bitCast(big_step));
    try fb.i32GeU();
    try fb.ifBlock(.void);

    try fb.localGet(end);
    try fb.i32Const(@bitCast(big_step));
    try fb.i32Sub();
    try fb.localSet(lim);

    try fb.loop(.void);
    try em.emitSubIter(crosses_store, 0, null);
    try em.emitSubIter(crosses_store, step, null);
    try fb.localGet(em.ptr);
    try fb.i32Const(@bitCast(big_step));
    try fb.i32Add();
    try fb.localTee(em.ptr);
    try fb.localGet(lim);
    try fb.i32LeU();
    try fb.brIf(0);
    try fb.end();

    try fb.end();
}

/// Emits a 4× unrolled 16-lane main loop for CPU `@tune` store loops.
/// Each sub-iteration completes before the next starts, reusing temp `v128` locals with zero aliasing.
pub fn emitStore4Loop(
    em: *Emitter,
    end: u32,
    crosses_store: []const bool,
) error{OutOfMemory}!void {
    const fb = &em.fb;
    const step = em.step_bytes;
    const big_step = step * 4;
    const lim = try em.fc.allocLocal(.i32);

    try fb.localGet(end);
    try fb.localGet(em.ptr);
    try fb.i32Sub();
    try fb.i32Const(@bitCast(big_step));
    try fb.i32GeU();
    try fb.ifBlock(.void);

    try fb.localGet(end);
    try fb.i32Const(@bitCast(big_step));
    try fb.i32Sub();
    try fb.localSet(lim);

    try fb.loop(.void);
    inline for (0..4) |k| {
        try em.emitSubIter(crosses_store, @as(u32, k) * step, null);
    }
    try fb.localGet(em.ptr);
    try fb.i32Const(@bitCast(big_step));
    try fb.i32Add();
    try fb.localTee(em.ptr);
    try fb.localGet(lim);
    try fb.i32LeU();
    try fb.brIf(0);
    try fb.end();

    try fb.end();
}
