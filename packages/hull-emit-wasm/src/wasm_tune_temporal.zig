//! Temporal multi-step loop tiling for CPU `@tune` functions:
//! `for step in s0..s1 { for i in i0..i1 { <row-independent SIMD store body> } }`
//! Interchanges the outer `step` loop inside each L1d tile `[base, min(base + tile, i1))`,
//! guaranteeing 100% bit-exact parity and exact trap preservation on out-of-bounds inputs.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const enc = @import("wasm_enc.zig");
const pir = @import("wasm_prog_ir.zig");
const vec = @import("wasm_simd_vec.zig");
const simd_emit = @import("wasm_simd_emit.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const tune_mod = @import("wasm_tune.zig");
const tune_loop = @import("wasm_tune_loop.zig");
const aosoa = @import("wasm_aosoa.zig");

const FuncBuilder = enc.FuncBuilder;
const FuncCompiler = ctx_mod.FuncCompiler;
const Emitter = simd_emit.Emitter;
const none = vec.none;

pub const OuterForInfo = struct {
    iv_slot: u32,
    limit_slot: u32,
    inclusive: bool,
    head: usize,
};

/// True if `{ ... }` at `brace_tok` contains ONLY a single flat `for` statement (no sibling statements
/// and no nested `for`/`while` loops inside the inner loop body).
pub fn isTemporalOuterCandidate(fc: *const FuncCompiler, brace_tok: usize) bool {
    if (brace_tok >= fc.limit or fc.tags[brace_tok] != .l_brace) return false;
    const close_tok = pir.findMatching(fc.tags, brace_tok, fc.limit, .l_brace, .r_brace) orelse return false;
    const first = pir.skipComments(fc.tags, brace_tok + 1, close_tok);
    if (first >= close_tok or fc.tags[first] != .kw_for) return false;
    var i = first + 1;
    var pdepth: usize = 0;
    var bdepth: usize = 0;
    while (i < close_tok) : (i += 1) {
        switch (fc.tags[i]) {
            .l_paren => pdepth += 1,
            .r_paren => pdepth -|= 1,
            .l_bracket => bdepth += 1,
            .r_bracket => bdepth -|= 1,
            .l_brace => if (pdepth == 0 and bdepth == 0) {
                const inner_close = pir.findMatching(fc.tags, i, close_tok, .l_brace, .r_brace) orelse return false;
                if (pir.skipComments(fc.tags, inner_close + 1, close_tok) != close_tok) return false;
                // Inner loop body must not contain nested `for`/`while` loops (prevents 3-deep mis-capture).
                for (i + 1..inner_close) |k| {
                    if (fc.tags[k] == .kw_for) return false;
                    if (fc.tags[k] == .ident and std.mem.eql(u8, fc.sliceAt(k), "while")) return false;
                }
                return true;
            },
            else => {},
        }
    }
    return false;
}

/// Decodes `code` to prove it is a pure, trap-free `i32` expression invariant across `outer_iv_slot`
/// and disjoint from every written memory region in `lifter`.
fn isInvariantBoundCode(code: []const u8, outer_iv_slot: u32, lifter: *const vec.Lifter) bool {
    var at: usize = 0;
    var last_const: ?u32 = null;
    while (at < code.len) {
        const op = code[at];
        at += 1;
        switch (op) {
            0x41 => {
                const val = readSleb(code, &at) orelse return false;
                last_const = @bitCast(val);
            },
            0x20 => {
                const slot = readUleb(code, &at) orelse return false;
                if (slot == outer_iv_slot) return false;
                last_const = null;
            },
            0x28 => {
                const base = last_const orelse return false;
                _ = readUleb(code, &at) orelse return false;
                const off = readUleb(code, &at) orelse return false;
                const addr: u64 = @as(u64, base) + off;
                for (lifter.regions.items) |r| {
                    if (r.written and addr < r.off + r.len and r.off < addr + 4) return false;
                }
                last_const = null;
            },
            0x6A, 0x6B, 0x6C, 0x71, 0x72, 0x73, 0x74, 0x75, 0x76 => last_const = null,
            else => return false,
        }
    }
    return true;
}

fn readUleb(code: []const u8, at: *usize) ?u32 {
    var out: u32 = 0;
    var shift: u5 = 0;
    while (at.* < code.len) : (shift += 7) {
        const b = code[at.*];
        at.* += 1;
        out |= @as(u32, b & 0x7F) << shift;
        if (b & 0x80 == 0) return out;
        if (shift == 28) break;
    }
    return null;
}

fn readSleb(code: []const u8, at: *usize) ?i32 {
    const start = at.*;
    const raw = readUleb(code, at) orelse return null;
    const bits = 7 * (at.* - start);
    if (bits >= 32) return @bitCast(raw);
    const unused: u5 = @intCast(32 - bits);
    return @as(i32, @bitCast(raw << unused)) >> unused;
}

/// Attempts temporal loop tiling on `for step in s0..s1 { for i in i0..i1 { ... } }`.
/// Returns true if temporal tiling was emitted; otherwise leaves the outer loop untouched.
pub fn tryEmitTemporalTiledLoop(
    fc: *FuncCompiler,
    outer: OuterForInfo,
    inner: tune_mod.CapturedInnerLoop,
) error{OutOfMemory}!bool {
    const gbase = fc.cur_func.tune_global_base orelse return false;
    const tile_global = gbase;
    const unroll_global = gbase + 1;

    for (inner.first_tok..inner.last_tok) |t| {
        if (fc.tags[t] == .ident and std.mem.eql(u8, fc.sliceAt(t), "atomic_add")) return false;
    }

    var types: std.ArrayList(enc.ValType) = .empty;
    defer types.deinit(fc.gpa);
    for (fc.cur_func.params.items) |p| {
        if (p.table_idx == null) try types.append(fc.gpa, p.scalar_type.toWasm() orelse return false);
    }
    try types.appendSlice(fc.gpa, fc.extra_locals.items);

    var live_out: std.ArrayList(u32) = .empty;
    defer live_out.deinit(fc.gpa);
    for (fc.bindings.items) |b| try live_out.append(fc.gpa, b.slot);

    var lifter = try vec.Lifter.init(fc.gpa, .{
        .code = fc.fb.code.items[inner.body_start..inner.body_end],
        .iv_slot = inner.iv_slot,
        .local_types = types.items,
        .live_out = live_out.items,
    });
    defer lifter.deinit();
    lifter.lift() catch |err| switch (err) {
        error.NotVectorizable => {
            if (lifter.mismatch_a != 0 and fc.tune_state.stride_mismatch_a == 0) {
                fc.tune_state.stride_mismatch_a = lifter.mismatch_a;
                fc.tune_state.stride_mismatch_b = lifter.mismatch_b;
            }
            return false;
        },
        error.OutOfMemory => |e| return e,
    };

    if (lifter.epoch == 0 or lifter.reds.items.len > 0 or lifter.shifted_bounds.items.len > 0) return false;
    if (!isInvariantBoundCode(fc.fb.code.items[inner.lo_start..inner.lo_end], outer.iv_slot, &lifter)) return false;
    if (!isInvariantBoundCode(fc.fb.code.items[inner.hi_start..inner.hi_end], outer.iv_slot, &lifter)) return false;

    const fallback_code = try fc.gpa.dupe(u8, fc.fb.code.items[outer.head..]);
    defer fc.gpa.free(fallback_code);
    const lo_code = fallback_code[inner.lo_start - outer.head .. inner.lo_end - outer.head];
    const hi_code = fallback_code[inner.hi_start - outer.head .. inner.hi_end - outer.head];
    const body_code = fallback_code[inner.body_start - outer.head .. inner.body_end - outer.head];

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
    const step_start = try fc.allocLocal(.i32);
    const step_end = try fc.allocLocal(.i32);
    const lo_save = try fc.allocLocal(.i32);
    const hi_excl = try fc.allocLocal(.i32);
    const can_tile = try fc.allocLocal(.i32);
    const base = try fc.allocLocal(.i32);
    const chunk_end = try fc.allocLocal(.i32);
    const rem = try fc.allocLocal(.i32);
    const t_loc = try fc.allocLocal(.i32);
    const vec_rows = try fc.allocLocal(.i32);
    const tile_ptr = try fc.allocLocal(.i32);
    const tail_start = try fc.allocLocal(.i32);
    const vec_end = try fc.allocLocal(.i32);
    em.ptr = try fc.allocLocal(.i32);
    em.countUses();

    const crosses_store = try em.computeCrossesStore();
    defer fc.gpa.free(crosses_store);
    const reads_step = outer.iv_slot < lifter.read_outer.len and lifter.read_outer[outer.iv_slot];

    try fb.i32Const(0);
    try fb.localSet(can_tile);

    try fb.localGet(outer.iv_slot);
    try fb.localGet(outer.limit_slot);
    if (outer.inclusive) {
        try fb.i32LeS();
        try fb.localGet(outer.limit_slot);
        try fb.i32Const(std.math.maxInt(i32));
        try fb.i32LtS();
        try fb.i32And();
    } else {
        try fb.i32LtS();
    }
    try fb.ifBlock(.void);
    try fb.localGet(outer.iv_slot);
    try fb.localSet(step_start);
    try fb.localGet(outer.limit_slot);
    if (outer.inclusive) {
        try fb.i32Const(1);
        try fb.i32Add();
    }
    try fb.localSet(step_end);

    try fb.code.appendSlice(fb.gpa, lo_code);
    fb.has_last_set = false;
    try fb.localSet(lo_save);
    try fb.code.appendSlice(fb.gpa, hi_code);
    fb.has_last_set = false;
    try fb.localSet(hi_excl);

    try fb.localGet(lo_save);
    try fb.i32Const(0);
    try fb.i32GeS();
    try fb.localGet(lo_save);
    try fb.localGet(hi_excl);
    if (inner.inclusive) try fb.i32LeS() else try fb.i32LtS();
    try fb.i32And();
    try fb.localGet(hi_excl);
    try fb.i32Const(@intCast(lifter.min_cap));
    if (inner.inclusive) try fb.i32LtS() else try fb.i32LeS();
    try fb.i32And();
    try fb.localSet(can_tile);
    if (inner.inclusive) {
        try fb.localGet(can_tile);
        try fb.ifBlock(.void);
        try fb.localGet(hi_excl);
        try fb.i32Const(1);
        try fb.i32Add();
        try fb.localSet(hi_excl);
        try fb.end();
    }
    try fb.end();

    try fb.localGet(can_tile);
    try fb.ifBlock(.void);
    if (!reads_step) {
        try em.hoistInvariants();
        em.temp_v128_base = em.v128_used;
    }

    try fb.localGet(lo_save);
    try fb.localSet(base);

    try fb.loop(.void);
    if (em.is_aosoa) {
        try aosoa.emitTileChunkEndAosoa(fb, tile_global, base, hi_excl, rem, t_loc, chunk_end);
    } else {
        try tune_loop.emitTileChunkEnd(fb, tile_global, base, hi_excl, rem, t_loc, chunk_end);
    }

    try fb.localGet(chunk_end);
    try fb.localGet(base);
    try fb.i32Sub();
    try fb.i32Const(-4);
    try fb.i32And();
    try fb.localSet(vec_rows);
    try aosoa.emitRowToPtr(fb, base, em.is_aosoa, em.step_bytes);
    try fb.localSet(tile_ptr);
    try fb.localGet(base);
    try fb.localGet(vec_rows);
    try fb.i32Add();
    try fb.localSet(tail_start);
    try aosoa.emitRowToPtr(fb, tail_start, em.is_aosoa, em.step_bytes);
    try fb.localSet(vec_end);

    try fb.localGet(step_start);
    try fb.localSet(outer.iv_slot);

    try fb.loop(.void);
    try fb.localGet(tile_ptr);
    try fb.localGet(vec_end);
    try fb.i32LtU();
    try fb.ifBlock(.void);
    try fb.localGet(tile_ptr);
    try fb.localSet(em.ptr);
    if (reads_step) {
        try em.hoistInvariants();
        em.temp_v128_base = em.v128_used;
    }
    try tune_loop.emitUnrollDispatch(&em, vec_end, crosses_store, unroll_global, fc.cur_func.tune_spec);
    try fb.end();

    try tune_loop.emitScalarTail(fb, inner.iv_slot, tail_start, chunk_end, body_code);

    try fb.localGet(outer.iv_slot);
    try fb.i32Const(1);
    try fb.i32Add();
    try fb.localTee(outer.iv_slot);
    try fb.localGet(step_end);
    try fb.i32LtS();
    try fb.brIf(0);
    try fb.end();

    try fb.localGet(chunk_end);
    try fb.localTee(base);
    try fb.localGet(hi_excl);
    try fb.i32LtS();
    try fb.brIf(0);
    try fb.end();

    try fb.elseBlock();
    try fb.code.appendSlice(fb.gpa, fallback_code);
    fb.has_last_set = false;
    try fb.end();

    fc.fb.code.shrinkRetainingCapacity(outer.head);
    try fc.fb.code.appendSlice(fc.gpa, em.fb.code.items);
    fc.fb.has_last_set = false;
    fc.tune_state.loops_tuned += 1;
    fc.tune_state.max_cap = @max(fc.tune_state.max_cap, lifter.min_cap);
    return true;
}
