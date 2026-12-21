//! Pure Layer 1 SIMD128 SoA table filter & aggregation kernels (ported from Experiment 02).
//! Emits 2 zero-copy WebAssembly 2.0 + SIMD128 kernels sharing `env.mem`:
//!   6. `simd_filter_u8_eq(flags_ptr, order_ptr, out_ptr, len, target) -> i32`
//!   7. `simd_sum_minmax_f32(vals_ptr, len, out_ptr) -> void`

const std = @import("std");
const enc = @import("wasm_enc.zig");

const FuncBuilder = enc.FuncBuilder;

fn emitAddLocalConst(f: *FuncBuilder, local_idx: u32, delta: i32) !void {
    try f.localGet(local_idx);
    try f.i32Const(delta);
    try f.i32Add();
    try f.localSet(local_idx);
}

fn emitBeginRangeLoop(f: *FuncBuilder, cur_local: u32, end_local: u32) !void {
    try f.block(.void);
    try f.localGet(cur_local);
    try f.localGet(end_local);
    try f.i32GeU();
    try f.brIf(0);
    try f.loop(.void);
}

fn emitEndRangeLoop(f: *FuncBuilder, cur_local: u32, step: i32, end_local: u32) !void {
    try f.localGet(cur_local);
    try f.i32Const(step);
    try f.i32Add();
    try f.localTee(cur_local);
    try f.localGet(end_local);
    try f.i32LtU();
    try f.brIf(0);
    try f.end();
    try f.end();
}

fn emitFilterU8Body(f: *FuncBuilder, comptime with_order: bool) !void {
    const p_order: u32 = 1;
    const p_len: u32 = 3;
    const p_target: u32 = 4;
    const l_i: u32 = 5;
    const l_vec_limit: u32 = 6;
    const l_out_cur: u32 = 7;
    const l_mask: u32 = 8;
    const l_cur_ptr: u32 = 9;
    const l_target_vec: u32 = 10;

    // SIMD128 main loop: 16 u8 flags/iter
    try emitBeginRangeLoop(f, l_i, l_vec_limit);
    try f.localGet(l_cur_ptr);
    try f.v128Load(0, 0);
    try f.localGet(l_target_vec);
    try f.i8x16Eq();
    try f.i8x16Bitmask();
    try f.localTee(l_mask);
    try f.ifBlock(.void);
    try f.loop(.void);
    try f.localGet(l_out_cur);
    if (with_order) try f.localGet(p_order);
    try f.localGet(l_i);
    try f.localGet(l_mask);
    try f.i32Ctz();
    try f.i32Add();
    if (with_order) {
        try f.i32Const(2);
        try f.i32Shl();
        try f.i32Add();
        try f.i32Load(0, 0);
    }
    try f.i32Store(0, 0);
    try emitAddLocalConst(f, l_out_cur, 4);
    try f.localGet(l_mask);
    try f.localGet(l_mask);
    try f.i32Const(1);
    try f.i32Sub();
    try f.i32And();
    try f.localTee(l_mask);
    try f.brIf(0);
    try f.end();
    try f.end();
    try emitAddLocalConst(f, l_cur_ptr, 16);
    try emitEndRangeLoop(f, l_i, 16, l_vec_limit);

    // Scalar tail: 1 u8 flag/iter
    try emitBeginRangeLoop(f, l_i, p_len);
    try f.localGet(l_cur_ptr);
    try f.i32Load8U(0, 0);
    try f.localGet(p_target);
    try f.i32Eq();
    try f.ifBlock(.void);
    try f.localGet(l_out_cur);
    if (with_order) {
        try f.localGet(p_order);
        try f.localGet(l_i);
        try f.i32Const(2);
        try f.i32Shl();
        try f.i32Add();
        try f.i32Load(0, 0);
    } else {
        try f.localGet(l_i);
    }
    try f.i32Store(0, 0);
    try emitAddLocalConst(f, l_out_cur, 4);
    try f.end();
    try emitAddLocalConst(f, l_cur_ptr, 1);
    try emitEndRangeLoop(f, l_i, 1, p_len);
}

/// Kernel 6: `simd_filter_u8_eq(flags_ptr: i32, order_ptr: i32, out_ptr: i32, len: i32, target: i32) -> i32`
/// Scans `Uint8Array` flags 16 bytes/iter via `v128.load` + `i8x16.eq` + `i8x16.bitmask`,
/// fast-skipping empty 16-row blocks and unpacking set lanes with `i32.ctz` + `mask &= mask - 1`.
/// Writes `order[i]` when `order_ptr != 0` or identity index `i` when `order_ptr == 0`.
pub fn buildFilterU8Eq(gpa: std.mem.Allocator) ![]u8 {
    var f = FuncBuilder.init(gpa);
    defer f.deinit();

    const p_flags: u32 = 0;
    const p_order: u32 = 1;
    const p_out: u32 = 2;
    const p_len: u32 = 3;
    const p_target: u32 = 4;
    const l_vec_limit: u32 = 6;
    const l_out_cur: u32 = 7;
    const l_cur_ptr: u32 = 9;
    const l_target_vec: u32 = 10;

    // Early exits for len <= 0 or target outside [0, 255]
    try f.localGet(p_len);
    try f.i32Const(0);
    try f.i32LeS();
    try f.ifBlock(.void);
    try f.i32Const(0);
    try f.ret();
    try f.end();

    try f.localGet(p_target);
    try f.i32Const(255);
    try f.i32GtU();
    try f.ifBlock(.void);
    try f.i32Const(0);
    try f.ret();
    try f.end();

    try f.localGet(p_flags);
    try f.localSet(l_cur_ptr);
    try f.localGet(p_out);
    try f.localSet(l_out_cur);

    try f.localGet(p_len);
    try f.i32Const(-16);
    try f.i32And();
    try f.localSet(l_vec_limit);

    try f.localGet(p_target);
    try f.i8x16Splat();
    try f.localSet(l_target_vec);

    try f.localGet(p_order);
    try f.i32Eqz();
    try f.ifBlock(.void);
    try emitFilterU8Body(&f, false);
    try f.elseBlock();
    try emitFilterU8Body(&f, true);
    try f.end();

    // return (out_cur - out_ptr) >> 2;
    try f.localGet(l_out_cur);
    try f.localGet(p_out);
    try f.i32Sub();
    try f.i32Const(2);
    try f.i32ShrU();

    return f.finishBody(&.{
        .{ .count = 5, .val_type = .i32 },
        .{ .count = 1, .val_type = .v128 },
    });
}

fn emitAccumChunkF32x4(f: *FuncBuilder, ptr_local: u32, offset: u32, vsum: u32, vmin: u32, vmax: u32, vcur: u32) !void {
    try f.localGet(ptr_local);
    try f.v128Load(0, offset);
    try f.localTee(vcur);
    try f.localGet(vsum);
    try f.f32x4Add();
    try f.localSet(vsum);

    try f.localGet(vmin);
    try f.localGet(vcur);
    try f.f32x4Pmin();
    try f.localSet(vmin);

    try f.localGet(vmax);
    try f.localGet(vcur);
    try f.f32x4Pmax();
    try f.localSet(vmax);
}

fn emitSelectPmin(f: *FuncBuilder, val_local: u32, dst_local: u32) !void {
    try f.localGet(val_local);
    try f.localGet(dst_local);
    try f.localGet(val_local);
    try f.localGet(dst_local);
    try f.f32Lt();
    try f.select();
    try f.localSet(dst_local);
}

fn emitSelectPmax(f: *FuncBuilder, val_local: u32, dst_local: u32) !void {
    try f.localGet(val_local);
    try f.localGet(dst_local);
    try f.localGet(val_local);
    try f.localGet(dst_local);
    try f.f32Gt();
    try f.select();
    try f.localSet(dst_local);
}

/// Kernel 7: `simd_sum_minmax_f32(vals_ptr: i32, len: i32, out_ptr: i32) -> void`
/// 4x unrolled 4-wide SIMD128 (16 f32s/iter) using `f32x4.add` + `f32x4.pmin` (`0xFD 0xEA`)
/// + `f32x4.pmax` (`0xFD 0xEB`), followed by a 4-wide tail and branchless scalar tail.
/// Writes `[sum, min, max]` (`[0.0, 0.0, 0.0]` when `len <= 0`) to `out_ptr`.
pub fn buildSumMinMaxF32(gpa: std.mem.Allocator) ![]u8 {
    var f = FuncBuilder.init(gpa);
    defer f.deinit();

    const p_ptr: u32 = 0;
    const p_len: u32 = 1;
    const p_out: u32 = 2;
    const l_end_vec16: u32 = 3;
    const l_end_vec4: u32 = 4;
    const l_end_all: u32 = 5;
    const l_ssum: u32 = 6;
    const l_smin: u32 = 7;
    const l_smax: u32 = 8;
    const l_cur_f: u32 = 9;
    const l_vsum0: u32 = 10;
    const l_vsum1: u32 = 11;
    const l_vsum2: u32 = 12;
    const l_vsum3: u32 = 13;
    const l_vmin0: u32 = 14;
    const l_vmin1: u32 = 15;
    const l_vmin2: u32 = 16;
    const l_vmin3: u32 = 17;
    const l_vmax0: u32 = 18;
    const l_vmax1: u32 = 19;
    const l_vmax2: u32 = 20;
    const l_vmax3: u32 = 21;
    const l_vcur: u32 = 22;

    // if (len <= 0) { out[0..3] = [0, 0, 0]; return; }
    try f.localGet(p_len);
    try f.i32Const(0);
    try f.i32LeS();
    try f.ifBlock(.void);
    inline for (.{ 0, 4, 8 }) |off| {
        try f.localGet(p_out);
        try f.f32Const(0.0);
        try f.f32Store(0, off);
    }
    try f.ret();
    try f.end();

    // end_all = ptr + (len << 2); end_vec4 = ptr + ((len & -4) << 2); end_vec16 = ptr + ((len & -16) << 2);
    try f.localGet(p_ptr);
    try f.localGet(p_len);
    try f.i32Const(2);
    try f.i32Shl();
    try f.i32Add();
    try f.localSet(l_end_all);

    try f.localGet(p_ptr);
    try f.localGet(p_len);
    try f.i32Const(-4);
    try f.i32And();
    try f.i32Const(2);
    try f.i32Shl();
    try f.i32Add();
    try f.localSet(l_end_vec4);

    try f.localGet(p_ptr);
    try f.localGet(p_len);
    try f.i32Const(-16);
    try f.i32And();
    try f.i32Const(2);
    try f.i32Shl();
    try f.i32Add();
    try f.localSet(l_end_vec16);

    // Seed all min/max vectors with splat(vals[0]); sum vectors default-init to 0.0
    try f.localGet(p_ptr);
    try f.f32Load(0, 0);
    try f.f32x4Splat();
    inline for (.{ l_vmin0, l_vmin1, l_vmin2, l_vmin3, l_vmax0, l_vmax1, l_vmax2 }) |dst| {
        try f.localTee(dst);
    }
    try f.localSet(l_vmax3);

    // 4x unrolled SIMD128 main loop: 16 f32s/iter (64 bytes)
    try emitBeginRangeLoop(&f, p_ptr, l_end_vec16);
    try emitAccumChunkF32x4(&f, p_ptr, 0, l_vsum0, l_vmin0, l_vmax0, l_vcur);
    try emitAccumChunkF32x4(&f, p_ptr, 16, l_vsum1, l_vmin1, l_vmax1, l_vcur);
    try emitAccumChunkF32x4(&f, p_ptr, 32, l_vsum2, l_vmin2, l_vmax2, l_vcur);
    try emitAccumChunkF32x4(&f, p_ptr, 48, l_vsum3, l_vmin3, l_vmax3, l_vcur);
    try emitEndRangeLoop(&f, p_ptr, 64, l_end_vec16);

    // Merge 4 accumulator chains into chain 0
    try f.localGet(l_vsum0);
    try f.localGet(l_vsum1);
    try f.f32x4Add();
    try f.localGet(l_vsum2);
    try f.localGet(l_vsum3);
    try f.f32x4Add();
    try f.f32x4Add();
    try f.localSet(l_vsum0);

    try f.localGet(l_vmin0);
    try f.localGet(l_vmin1);
    try f.f32x4Pmin();
    try f.localGet(l_vmin2);
    try f.localGet(l_vmin3);
    try f.f32x4Pmin();
    try f.f32x4Pmin();
    try f.localSet(l_vmin0);

    try f.localGet(l_vmax0);
    try f.localGet(l_vmax1);
    try f.f32x4Pmax();
    try f.localGet(l_vmax2);
    try f.localGet(l_vmax3);
    try f.f32x4Pmax();
    try f.f32x4Pmax();
    try f.localSet(l_vmax0);

    // Remaining 4-wide SIMD vectors (at most 3 vectors)
    try emitBeginRangeLoop(&f, p_ptr, l_end_vec4);
    try emitAccumChunkF32x4(&f, p_ptr, 0, l_vsum0, l_vmin0, l_vmax0, l_vcur);
    try emitEndRangeLoop(&f, p_ptr, 16, l_end_vec4);

    // Horizontal lane reduction: (s[0] + s[1]) + (s[2] + s[3]) and pmin/pmax across 4 lanes
    try f.localGet(l_vsum0);
    try f.f32x4ExtractLane(0);
    try f.localGet(l_vsum0);
    try f.f32x4ExtractLane(1);
    try f.f32Add();
    try f.localGet(l_vsum0);
    try f.f32x4ExtractLane(2);
    try f.localGet(l_vsum0);
    try f.f32x4ExtractLane(3);
    try f.f32Add();
    try f.f32Add();
    try f.localSet(l_ssum);

    try f.localGet(l_vmin0);
    try f.f32x4ExtractLane(0);
    try f.localSet(l_smin);
    inline for (1..4) |lane| {
        try f.localGet(l_vmin0);
        try f.f32x4ExtractLane(lane);
        try f.localSet(l_cur_f);
        try emitSelectPmin(&f, l_cur_f, l_smin);
    }

    try f.localGet(l_vmax0);
    try f.f32x4ExtractLane(0);
    try f.localSet(l_smax);
    inline for (1..4) |lane| {
        try f.localGet(l_vmax0);
        try f.f32x4ExtractLane(lane);
        try f.localSet(l_cur_f);
        try emitSelectPmax(&f, l_cur_f, l_smax);
    }

    // Scalar tail: 1 f32/iter (len % 4)
    try emitBeginRangeLoop(&f, p_ptr, l_end_all);
    try f.localGet(p_ptr);
    try f.f32Load(0, 0);
    try f.localTee(l_cur_f);
    try f.localGet(l_ssum);
    try f.f32Add();
    try f.localSet(l_ssum);
    try emitSelectPmin(&f, l_cur_f, l_smin);
    try emitSelectPmax(&f, l_cur_f, l_smax);
    try emitEndRangeLoop(&f, p_ptr, 4, l_end_all);

    // Store [sum, min, max] into out_ptr[0..3]
    try f.localGet(p_out);
    try f.localGet(l_ssum);
    try f.f32Store(0, 0);
    try f.localGet(p_out);
    try f.localGet(l_smin);
    try f.f32Store(0, 4);
    try f.localGet(p_out);
    try f.localGet(l_smax);
    try f.f32Store(0, 8);

    return f.finishBody(&.{
        .{ .count = 3, .val_type = .i32 },
        .{ .count = 4, .val_type = .f32 },
        .{ .count = 13, .val_type = .v128 },
    });
}
