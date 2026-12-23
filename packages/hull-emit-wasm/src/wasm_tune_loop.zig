//! Runtime-tiled & runtime-unrolled SIMD128 standalone loop emitter and `for`-loop hook
//! for CPU `@tune` functions.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const enc = @import("wasm_enc.zig");
const ext = @import("wasm_enc_ext.zig");
const vec = @import("wasm_simd_vec.zig");
const simd_emit = @import("wasm_simd_emit.zig");
const unroll = @import("wasm_simd_unroll.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const tune_mod = @import("wasm_tune.zig");
const temporal = @import("wasm_tune_temporal.zig");
const aosoa = @import("wasm_aosoa.zig");

const FuncBuilder = enc.FuncBuilder;
const FuncCompiler = ctx_mod.FuncCompiler;
const Emitter = simd_emit.Emitter;
const none = vec.none;

pub const OuterForInfo = temporal.OuterForInfo;

pub fn beginForCapture(fc: *FuncCompiler) bool {
    const capture = tune_mod.isCpuTuneActive(fc.cur_func) and
        !fc.tune_state.capturing_temporal_inner and
        temporal.isTemporalOuterCandidate(fc, fc.pos);
    if (capture) {
        fc.tune_state.capturing_temporal_inner = true;
        fc.tune_state.capture_loop_depth = @intCast(fc.loops.items.len + 1);
        fc.tune_state.captured_inner = null;
    }
    return capture;
}

pub fn finishForLoop(
    fc: *FuncCompiler,
    capture_inner: bool,
    info: tune_mod.CapturedInnerLoop,
) error{OutOfMemory}!void {
    if (capture_inner) {
        fc.tune_state.capturing_temporal_inner = false;
        if (fc.tune_state.captured_inner) |inner| {
            fc.tune_state.captured_inner = null;
            const outer: OuterForInfo = .{
                .iv_slot = info.iv_slot,
                .limit_slot = info.limit_slot,
                .inclusive = info.inclusive,
                .head = info.head,
            };
            if (!try temporal.tryEmitTemporalTiledLoop(fc, outer, inner)) {
                try simd_emit.vectorize(fc, .{
                    .iv_slot = inner.iv_slot,
                    .limit_slot = inner.limit_slot,
                    .inclusive = inner.inclusive,
                    .head = inner.head,
                    .body_start = inner.body_start,
                    .body_end = inner.body_end,
                    .first_tok = inner.first_tok,
                    .last_tok = inner.last_tok,
                });
            }
        }
    } else if (fc.tune_state.capturing_temporal_inner and
        fc.tune_state.captured_inner == null and
        fc.loops.items.len == fc.tune_state.capture_loop_depth)
    {
        fc.tune_state.captured_inner = info;
    } else {
        try simd_emit.vectorize(fc, .{
            .iv_slot = info.iv_slot,
            .limit_slot = info.limit_slot,
            .inclusive = info.inclusive,
            .head = info.head,
            .body_start = info.body_start,
            .body_end = info.body_end,
            .first_tok = info.first_tok,
            .last_tok = info.last_tok,
        });
    }
}

/// Emits runtime unroll dispatch (`u4` = 64 B/iter, `u2` = 32 B/iter, shared `u1` = 16 B/iter tail).
pub fn emitUnrollDispatch(
    em: *Emitter,
    vec_end: u32,
    crosses_store: []const bool,
    unroll_global: u32,
    spec: syntax.ast.TuneSpec,
) error{OutOfMemory}!void {
    const fb = &em.fb;
    const safe_imm = unroll.allMemImmsSafe(em);
    const allow4 = safe_imm and tune_mod.specAllowsUnroll(spec, 4);
    const allow2 = safe_imm and tune_mod.specAllowsUnroll(spec, 2);

    if (allow4 and allow2) {
        try ext.globalGet(fb, unroll_global);
        try fb.i32Const(4);
        try fb.i32Eq();
        try fb.ifBlock(.void);
        try unroll.emitStore4Loop(em, vec_end, crosses_store);
        try fb.elseBlock();
        try ext.globalGet(fb, unroll_global);
        try fb.i32Const(2);
        try fb.i32Eq();
        try fb.ifBlock(.void);
        try unroll.emitStore2Loop(em, vec_end, crosses_store);
        try fb.end();
        try fb.end();
    } else if (allow4) {
        try ext.globalGet(fb, unroll_global);
        try fb.i32Const(4);
        try fb.i32Eq();
        try fb.ifBlock(.void);
        try unroll.emitStore4Loop(em, vec_end, crosses_store);
        try fb.end();
    } else if (allow2) {
        try ext.globalGet(fb, unroll_global);
        try fb.i32Const(2);
        try fb.i32Eq();
        try fb.ifBlock(.void);
        try unroll.emitStore2Loop(em, vec_end, crosses_store);
        try fb.end();
    }

    if (allow4 or allow2) {
        try fb.localGet(em.ptr);
        try fb.localGet(vec_end);
        try fb.i32LtU();
        try fb.ifBlock(.void);
    }
    try fb.loop(.void);
    try em.emitSubIter(crosses_store, 0, null);
    try fb.localGet(em.ptr);
    try fb.i32Const(@bitCast(em.step_bytes));
    try fb.i32Add();
    try fb.localSet(em.ptr);
    try fb.localGet(em.ptr);
    try fb.localGet(vec_end);
    try fb.i32LtU();
    try fb.brIf(0);
    try fb.end();
    if (allow4 or allow2) try fb.end();
}

/// Emits `chunk_end = base + select(t, rem, (t > 0) & (t < rem))` where `rem = end - base`.
pub fn emitTileChunkEnd(
    fb: *FuncBuilder,
    tile_global: u32,
    base: u32,
    end_excl: u32,
    rem: u32,
    t_loc: u32,
    chunk_end: u32,
) error{OutOfMemory}!void {
    try fb.localGet(end_excl);
    try fb.localGet(base);
    try fb.i32Sub();
    try fb.localSet(rem);

    try ext.globalGet(fb, tile_global);
    try fb.localTee(t_loc);
    try fb.localGet(rem);
    try fb.localGet(t_loc);
    try fb.i32Const(0);
    try fb.i32GtS();
    try fb.localGet(t_loc);
    try fb.localGet(rem);
    try fb.i32LtS();
    try fb.i32And();
    try fb.select();
    try fb.localGet(base);
    try fb.i32Add();
    try fb.localSet(chunk_end);
}

pub fn emitScalarTail(
    fb: *FuncBuilder,
    iv_slot: u32,
    tail_start: u32,
    chunk_end: u32,
    body_code: []const u8,
) error{OutOfMemory}!void {
    try fb.localGet(tail_start);
    try fb.localGet(chunk_end);
    try fb.i32LtS();
    try fb.ifBlock(.void);
    try fb.localGet(tail_start);
    try fb.localSet(iv_slot);
    try fb.loop(.void);
    try fb.code.appendSlice(fb.gpa, body_code);
    fb.has_last_set = false;
    try fb.localGet(iv_slot);
    try fb.i32Const(1);
    try fb.i32Add();
    try fb.localTee(iv_slot);
    try fb.localGet(chunk_end);
    try fb.i32LtS();
    try fb.brIf(0);
    try fb.end();
    try fb.end();
}

/// Emits a runtime-tiled, runtime-unrolled SIMD128 main loop in front of a standalone `for` loop.
pub fn emitTunedStandaloneLoop(
    fc: *FuncCompiler,
    loop: simd_emit.ScalarLoop,
    lifter: *const vec.Lifter,
) error{OutOfMemory}!void {
    const gbase = fc.cur_func.tune_global_base orelse return;
    const tile_global = gbase;
    const unroll_global = gbase + 1;

    const n = lifter.nodes.items.len;
    const slots = try fc.gpa.alloc(u32, 4 * n);
    defer fc.gpa.free(slots);
    @memset(slots, none);

    const aosoa_stride = lifter.aosoaStride();
    var em: Emitter = .{
        .fc = fc,
        .fb = FuncBuilder.init(fc.gpa),
        .nodes = lifter.nodes.items,
        .reds = lifter.reds.items,
        .shifted_bounds = lifter.shifted_bounds.items,
        .uses = slots[0..n],
        .lanes = slots[n .. 2 * n],
        .counts = slots[2 * n .. 3 * n],
        .base_ptrs = slots[3 * n ..],
        .is_aosoa = aosoa_stride > 0,
        .step_bytes = if (aosoa_stride > 0) aosoa_stride else 16,
    };
    defer em.fb.deinit();

    const fb = &em.fb;
    const iv = loop.iv_slot;
    const end = try fc.allocLocal(.i32);
    const base = try fc.allocLocal(.i32);
    const chunk_end = try fc.allocLocal(.i32);
    const rem = try fc.allocLocal(.i32);
    const t_loc = try fc.allocLocal(.i32);
    const vec_rows = try fc.allocLocal(.i32);
    const tail_start = try fc.allocLocal(.i32);
    const vec_end = try fc.allocLocal(.i32);
    em.ptr = try fc.allocLocal(.i32);
    em.countUses();

    // end = min(limit, min_cap) (exclusive)
    const last: i32 = @intCast(if (loop.inclusive) lifter.min_cap - 1 else lifter.min_cap);
    try fb.localGet(loop.limit_slot);
    try fb.i32Const(last);
    try fb.localGet(loop.limit_slot);
    try fb.i32Const(last);
    try fb.i32LtS();
    try fb.select();
    if (loop.inclusive) {
        try fb.i32Const(1);
        try fb.i32Add();
    }
    try fb.localSet(end);

    // if (iv <u min_cap and iv <s end)
    try fb.localGet(iv);
    try fb.i32Const(@intCast(lifter.min_cap));
    try fb.i32LtU();
    try fb.localGet(iv);
    try fb.localGet(end);
    try fb.i32LtS();
    try fb.i32And();
    try fb.ifBlock(.void);

    try em.hoistInvariants();
    const crosses_store = try em.computeCrossesStore();
    defer fc.gpa.free(crosses_store);
    em.temp_v128_base = em.v128_used;

    try fb.localGet(iv);
    try fb.localSet(base);

    try fb.loop(.void);
    if (em.is_aosoa) {
        try aosoa.emitTileChunkEndAosoa(fb, tile_global, base, end, rem, t_loc, chunk_end);
    } else {
        try emitTileChunkEnd(fb, tile_global, base, end, rem, t_loc, chunk_end);
    }

    try fb.localGet(chunk_end);
    try fb.localGet(base);
    try fb.i32Sub();
    try fb.i32Const(-4);
    try fb.i32And();
    try fb.localSet(vec_rows);
    try aosoa.emitRowToPtr(fb, base, em.is_aosoa, em.step_bytes);
    try fb.localSet(em.ptr);
    try fb.localGet(base);
    try fb.localGet(vec_rows);
    try fb.i32Add();
    try fb.localSet(tail_start);
    try aosoa.emitRowToPtr(fb, tail_start, em.is_aosoa, em.step_bytes);
    try fb.localSet(vec_end);

    try fb.localGet(em.ptr);
    try fb.localGet(vec_end);
    try fb.i32LtU();
    try fb.ifBlock(.void);
    try emitUnrollDispatch(&em, vec_end, crosses_store, unroll_global, fc.cur_func.tune_spec);
    try fb.end();

    try emitScalarTail(fb, iv, tail_start, chunk_end, fc.fb.code.items[loop.body_start..loop.body_end]);

    try fb.localGet(chunk_end);
    try fb.localTee(base);
    try fb.localGet(end);
    try fb.i32LtS();
    try fb.brIf(0);
    try fb.end();

    try fb.localGet(end);
    try fb.localSet(iv);
    try fb.end();

    try fc.fb.code.insertSlice(fc.gpa, loop.head, em.fb.code.items);
    fc.fb.has_last_set = false;
    fc.tune_state.loops_tuned += 1;
    fc.tune_state.max_cap = @max(fc.tune_state.max_cap, lifter.min_cap);
}
