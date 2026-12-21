//! Pure Layer 1 SIMD128 SoA compute kernel generator.
//! Emits 7 zero-copy WebAssembly 2.0 + SIMD128 kernels sharing an imported
//! `env.mem` (`WebAssembly.Memory`) backing a Slab Struct-of-Arrays slab:
//!   1. `simd_count_zero_u8(ptr: i32, len: i32) -> i32`
//!   2. `simd_minmax_f32(ptr: i32, len: i32, out_ptr: i32)`
//!   3. `simd_filter_u16_le(col_ptr: i32, len: i32, threshold: i32, out_idx_ptr: i32) -> i32`
//!   4. `simd_integrate_pos_f32(x_ptr: i32, y_ptr: i32, vx_ptr: i32, vy_ptr: i32, len: i32, dt: f32)`
//!   5. `simd_radius_mask_f32(x_ptr: i32, y_ptr: i32, len: i32, cx: f32, cy: f32, r2: f32, out_idx_ptr: i32) -> i32`
//!   6. `simd_filter_u8_eq(flags_ptr: i32, order_ptr: i32, out_ptr: i32, len: i32, target: i32) -> i32`
//!   7. `simd_sum_minmax_f32(vals_ptr: i32, len: i32, out_ptr: i32)`

const std = @import("std");
const enc = @import("wasm_enc.zig");
const physics = @import("physics_kernels.zig");
const table = @import("table_kernels.zig");

const FuncBuilder = enc.FuncBuilder;
const ModuleBuilder = enc.ModuleBuilder;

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

fn emitReduceF32x4(f: *FuncBuilder, vec_local: u32, dst_local: u32, is_max: bool) !void {
    try f.localGet(vec_local);
    try f.f32x4ExtractLane(0);
    try f.localGet(vec_local);
    try f.f32x4ExtractLane(1);
    if (is_max) try f.f32Max() else try f.f32Min();
    try f.localGet(vec_local);
    try f.f32x4ExtractLane(2);
    try f.localGet(vec_local);
    try f.f32x4ExtractLane(3);
    if (is_max) try f.f32Max() else try f.f32Min();
    if (is_max) try f.f32Max() else try f.f32Min();
    try f.localSet(dst_local);
}

/// Kernel 1: `simd_count_zero_u8(ptr: i32, len: i32) -> i32`
/// Processes 16 bytes/iteration (`v128.load` -> `i8x16.eq(0)` -> `i8x16.bitmask` -> `i32.popcnt`)
/// followed by a branchless scalar tail for non-multiple-of-16 lengths.
fn buildCountZeroU8(gpa: std.mem.Allocator) ![]u8 {
    var f = FuncBuilder.init(gpa);
    defer f.deinit();

    const p_ptr: u32 = 0;
    const p_len: u32 = 1;
    const l_acc: u32 = 2;
    const l_end_vec: u32 = 3;
    const l_end_all: u32 = 4;
    const l_zero_vec: u32 = 5;

    // if (len <= 0) return 0;
    try f.localGet(p_len);
    try f.i32Const(0);
    try f.i32LeS();
    try f.ifBlock(.void);
    try f.i32Const(0);
    try f.ret();
    try f.end();

    // end_all = ptr + len; end_vec = ptr + (len & -16);
    try f.localGet(p_ptr);
    try f.localGet(p_len);
    try f.i32Add();
    try f.localSet(l_end_all);

    try f.localGet(p_ptr);
    try f.localGet(p_len);
    try f.i32Const(-16);
    try f.i32And();
    try f.i32Add();
    try f.localSet(l_end_vec);

    try f.v128Const(.{0} ** 16);
    try f.localSet(l_zero_vec);

    // SIMD128 main loop: 16 bytes/iter
    try emitBeginRangeLoop(&f, p_ptr, l_end_vec);
    try f.localGet(l_acc);
    try f.localGet(p_ptr);
    try f.v128Load(0, 0);
    try f.localGet(l_zero_vec);
    try f.i8x16Eq();
    try f.i8x16Bitmask();
    try f.i32Popcnt();
    try f.i32Add();
    try f.localSet(l_acc);
    try emitEndRangeLoop(&f, p_ptr, 16, l_end_vec);

    // Scalar tail: 1 byte/iter
    try emitBeginRangeLoop(&f, p_ptr, l_end_all);
    try f.localGet(l_acc);
    try f.localGet(p_ptr);
    try f.i32Load8U(0, 0);
    try f.i32Eqz();
    try f.i32Add();
    try f.localSet(l_acc);
    try emitEndRangeLoop(&f, p_ptr, 1, l_end_all);

    try f.localGet(l_acc);
    return f.finishBody(&.{
        .{ .count = 3, .val_type = .i32 },
        .{ .count = 1, .val_type = .v128 },
    });
}

/// Kernel 2: `simd_minmax_f32(ptr: i32, len: i32, out_ptr: i32)`
/// Processes 4 `f32` elements/iteration (`v128.load` -> `f32x4.min` / `f32x4.max`),
/// horizontally reduces lanes with `f32x4.extract_lane`, handles scalar tail, and
/// stores `[min, max]` straight into `out_ptr` in shared memory.
fn buildMinMaxF32(gpa: std.mem.Allocator) ![]u8 {
    var f = FuncBuilder.init(gpa);
    defer f.deinit();

    const p_ptr: u32 = 0;
    const p_len: u32 = 1;
    const p_out: u32 = 2;
    const l_end_vec: u32 = 3;
    const l_end_all: u32 = 4;
    const l_smin: u32 = 5;
    const l_smax: u32 = 6;
    const l_cur_f: u32 = 7;
    const l_vmin: u32 = 8;
    const l_vmax: u32 = 9;
    const l_vcur: u32 = 10;

    // if (len <= 0) { out[0] = +Inf; out[1] = -Inf; return; }
    try f.localGet(p_len);
    try f.i32Const(0);
    try f.i32LeS();
    try f.ifBlock(.void);
    try f.localGet(p_out);
    try f.f32Const(std.math.inf(f32));
    try f.f32Store(0, 0);
    try f.localGet(p_out);
    try f.f32Const(-std.math.inf(f32));
    try f.f32Store(0, 4);
    try f.ret();
    try f.end();

    // end_all = ptr + (len << 2); end_vec = ptr + ((len & -4) << 2);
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
    try f.localSet(l_end_vec);

    // if (len >= 4) SIMD path else scalar seed
    try f.localGet(p_len);
    try f.i32Const(4);
    try f.i32GeS();
    try f.ifBlock(.void);

    try f.localGet(p_ptr);
    try f.v128Load(0, 0);
    try f.localTee(l_vmin);
    try f.localSet(l_vmax);
    try emitAddLocalConst(&f, p_ptr, 16);

    try emitBeginRangeLoop(&f, p_ptr, l_end_vec);
    try f.localGet(l_vmin);
    try f.localGet(p_ptr);
    try f.v128Load(0, 0);
    try f.localTee(l_vcur);
    try f.f32x4Min();
    try f.localSet(l_vmin);
    try f.localGet(l_vmax);
    try f.localGet(l_vcur);
    try f.f32x4Max();
    try f.localSet(l_vmax);
    try emitEndRangeLoop(&f, p_ptr, 16, l_end_vec);

    try emitReduceF32x4(&f, l_vmin, l_smin, false);
    try emitReduceF32x4(&f, l_vmax, l_smax, true);

    try f.elseBlock();
    try f.localGet(p_ptr);
    try f.f32Load(0, 0);
    try f.localTee(l_smin);
    try f.localSet(l_smax);
    try emitAddLocalConst(&f, p_ptr, 4);
    try f.end();

    // Scalar tail: 1 f32/iter
    try emitBeginRangeLoop(&f, p_ptr, l_end_all);
    try f.localGet(p_ptr);
    try f.f32Load(0, 0);
    try f.localSet(l_cur_f);
    try f.localGet(l_smin);
    try f.localGet(l_cur_f);
    try f.f32Min();
    try f.localSet(l_smin);
    try f.localGet(l_smax);
    try f.localGet(l_cur_f);
    try f.f32Max();
    try f.localSet(l_smax);
    try emitEndRangeLoop(&f, p_ptr, 4, l_end_all);

    try f.localGet(p_out);
    try f.localGet(l_smin);
    try f.f32Store(0, 0);
    try f.localGet(p_out);
    try f.localGet(l_smax);
    try f.f32Store(0, 4);

    return f.finishBody(&.{
        .{ .count = 2, .val_type = .i32 },
        .{ .count = 3, .val_type = .f32 },
        .{ .count = 3, .val_type = .v128 },
    });
}

/// Kernel 3: `simd_filter_u16_le(col_ptr: i32, len: i32, threshold: i32, out_idx_ptr: i32) -> i32`
/// Scans `Uint16Array` column (`col[i] <= threshold` unsigned) 8 elements/iter with
/// `v128.load` + `i16x8.le_u` + `i16x8.bitmask`, skipping empty 8-element blocks in 1 check
/// and extracting set lanes via `i32.ctz` + `mask &= mask - 1`.
fn buildFilterU16Le(gpa: std.mem.Allocator) ![]u8 {
    var f = FuncBuilder.init(gpa);
    defer f.deinit();

    const p_col: u32 = 0;
    const p_len: u32 = 1;
    const p_thresh: u32 = 2;
    const p_out: u32 = 3;
    const l_i: u32 = 4;
    const l_vec_limit: u32 = 5;
    const l_out_cur: u32 = 6;
    const l_mask: u32 = 7;
    const l_cur_ptr: u32 = 8;
    const l_thresh_vec: u32 = 9;

    // Early exits for len <= 0 or threshold < 0; clamp threshold > 65535
    try f.localGet(p_len);
    try f.i32Const(0);
    try f.i32LeS();
    try f.ifBlock(.void);
    try f.i32Const(0);
    try f.ret();
    try f.end();

    try f.localGet(p_thresh);
    try f.i32Const(0);
    try f.i32LtS();
    try f.ifBlock(.void);
    try f.i32Const(0);
    try f.ret();
    try f.end();

    try f.localGet(p_thresh);
    try f.i32Const(65535);
    try f.i32GtS();
    try f.ifBlock(.void);
    try f.i32Const(65535);
    try f.localSet(p_thresh);
    try f.end();

    try f.localGet(p_col);
    try f.localSet(l_cur_ptr);
    try f.localGet(p_out);
    try f.localSet(l_out_cur);

    try f.localGet(p_len);
    try f.i32Const(-8);
    try f.i32And();
    try f.localSet(l_vec_limit);

    try f.localGet(p_thresh);
    try f.i16x8Splat();
    try f.localSet(l_thresh_vec);

    // SIMD128 main loop: 8 u16s/iter
    try emitBeginRangeLoop(&f, l_i, l_vec_limit);
    try f.localGet(l_cur_ptr);
    try f.v128Load(0, 0);
    try f.localGet(l_thresh_vec);
    try f.i16x8LeU();
    try f.i16x8Bitmask();
    try f.localTee(l_mask);
    try f.ifBlock(.void);
    try f.loop(.void);
    try f.localGet(l_out_cur);
    try f.localGet(l_i);
    try f.localGet(l_mask);
    try f.i32Ctz();
    try f.i32Add();
    try f.i32Store(0, 0);
    try emitAddLocalConst(&f, l_out_cur, 4);
    try f.localGet(l_mask);
    try f.localGet(l_mask);
    try f.i32Const(1);
    try f.i32Sub();
    try f.i32And();
    try f.localTee(l_mask);
    try f.brIf(0);
    try f.end();
    try f.end();
    try emitAddLocalConst(&f, l_cur_ptr, 16);
    try emitEndRangeLoop(&f, l_i, 8, l_vec_limit);

    // Scalar tail: 1 u16/iter
    try emitBeginRangeLoop(&f, l_i, p_len);
    try f.localGet(l_cur_ptr);
    try f.i32Load16U(0, 0);
    try f.localGet(p_thresh);
    try f.i32LeU();
    try f.ifBlock(.void);
    try f.localGet(l_out_cur);
    try f.localGet(l_i);
    try f.i32Store(0, 0);
    try emitAddLocalConst(&f, l_out_cur, 4);
    try f.end();
    try emitAddLocalConst(&f, l_cur_ptr, 2);
    try emitEndRangeLoop(&f, l_i, 1, p_len);

    // return (out_cur - out_idx_ptr) >> 2;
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

/// Emits the complete spec-valid WebAssembly 2.0 + SIMD128 SoA compute module.
/// Caller owns the returned slice and must free it with `gpa.free`.
pub fn emitSoaWasmModule(gpa: std.mem.Allocator) ![]u8 {
    var mod = ModuleBuilder.init(gpa);
    defer mod.deinit();

    const t_count = try mod.addType(.{ .params = &.{ .i32, .i32 }, .results = &.{.i32} });
    const t_minmax = try mod.addType(.{ .params = &.{ .i32, .i32, .i32 }, .results = &.{} });
    const t_filter = try mod.addType(.{ .params = &.{ .i32, .i32, .i32, .i32 }, .results = &.{.i32} });
    const t_integrate = try mod.addType(.{ .params = &.{ .i32, .i32, .i32, .i32, .i32, .f32 }, .results = &.{} });
    const t_radius = try mod.addType(.{ .params = &.{ .i32, .i32, .i32, .f32, .f32, .f32, .i32 }, .results = &.{.i32} });
    const t_filter_u8 = try mod.addType(.{ .params = &.{ .i32, .i32, .i32, .i32, .i32 }, .results = &.{.i32} });

    try mod.importMemory("env", "mem", 1, null);

    const f_count = try mod.addFunction(t_count, try buildCountZeroU8(gpa));
    const f_minmax = try mod.addFunction(t_minmax, try buildMinMaxF32(gpa));
    const f_filter = try mod.addFunction(t_filter, try buildFilterU16Le(gpa));
    const f_integrate = try mod.addFunction(t_integrate, try physics.buildIntegratePosF32(gpa));
    const f_radius = try mod.addFunction(t_radius, try physics.buildRadiusMaskF32(gpa));
    const f_filter_u8 = try mod.addFunction(t_filter_u8, try table.buildFilterU8Eq(gpa));
    const f_sum_minmax = try mod.addFunction(t_minmax, try table.buildSumMinMaxF32(gpa));

    try mod.addExport("simd_count_zero_u8", .func, f_count);
    try mod.addExport("simd_minmax_f32", .func, f_minmax);
    try mod.addExport("simd_filter_u16_le", .func, f_filter);
    try mod.addExport("simd_integrate_pos_f32", .func, f_integrate);
    try mod.addExport("simd_radius_mask_f32", .func, f_radius);
    try mod.addExport("simd_filter_u8_eq", .func, f_filter_u8);
    try mod.addExport("simd_sum_minmax_f32", .func, f_sum_minmax);

    return mod.finish();
}
