//! Pure Layer 1 SIMD128 `f32x4` physics & spatial radius compute kernels.
//! Emits 2 zero-copy WebAssembly 2.0 + SIMD128 kernels sharing `env.mem`:
//!   4. `simd_integrate_pos_f32(x_ptr, y_ptr, vx_ptr, vy_ptr, len, dt) -> void`
//!   5. `simd_radius_mask_f32(x_ptr, y_ptr, len, cx, cy, r2, out_idx_ptr) -> i32`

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

fn emitIntegrateAxisSimd(f: *FuncBuilder, pos_ptr: u32, vel_ptr: u32, vdt: u32) !void {
    try f.localGet(pos_ptr);
    try f.localGet(pos_ptr);
    try f.v128Load(0, 0);
    try f.localGet(vel_ptr);
    try f.v128Load(0, 0);
    try f.localGet(vdt);
    try f.f32x4Mul();
    try f.f32x4Add();
    try f.v128Store(0, 0);
}

fn emitIntegrateAxisScalar(f: *FuncBuilder, pos_ptr: u32, vel_ptr: u32, dt: u32) !void {
    try f.localGet(pos_ptr);
    try f.localGet(pos_ptr);
    try f.f32Load(0, 0);
    try f.localGet(vel_ptr);
    try f.f32Load(0, 0);
    try f.localGet(dt);
    try f.f32Mul();
    try f.f32Add();
    try f.f32Store(0, 0);
}

/// Kernel 4: `simd_integrate_pos_f32(x_ptr: i32, y_ptr: i32, vx_ptr: i32, vy_ptr: i32, len: i32, dt: f32) -> void`
/// Updates `x[i] += vx[i] * dt` and `y[i] += vy[i] * dt` 4 entities per iteration via
/// `v128.load` -> `f32x4.mul(v, splat(dt))` -> `f32x4.add` -> `v128.store`, followed by
/// an IEEE-754 bit-exact scalar tail for `len % 4`.
pub fn buildIntegratePosF32(gpa: std.mem.Allocator) ![]u8 {
    var f = FuncBuilder.init(gpa);
    defer f.deinit();

    const p_x: u32 = 0;
    const p_y: u32 = 1;
    const p_vx: u32 = 2;
    const p_vy: u32 = 3;
    const p_len: u32 = 4;
    const p_dt: u32 = 5;
    const l_end_vec: u32 = 6;
    const l_end_all: u32 = 7;
    const l_vdt: u32 = 8;

    // if (len <= 0) return;
    try f.localGet(p_len);
    try f.i32Const(0);
    try f.i32LeS();
    try f.ifBlock(.void);
    try f.ret();
    try f.end();

    // end_all = x_ptr + (len << 2); end_vec = x_ptr + ((len & -4) << 2);
    try f.localGet(p_x);
    try f.localGet(p_len);
    try f.i32Const(2);
    try f.i32Shl();
    try f.i32Add();
    try f.localSet(l_end_all);

    try f.localGet(p_x);
    try f.localGet(p_len);
    try f.i32Const(-4);
    try f.i32And();
    try f.i32Const(2);
    try f.i32Shl();
    try f.i32Add();
    try f.localSet(l_end_vec);

    try f.localGet(p_dt);
    try f.f32x4Splat();
    try f.localSet(l_vdt);

    // SIMD128 main loop: 4 entities/iter (16 bytes per column)
    try emitBeginRangeLoop(&f, p_x, l_end_vec);
    try emitIntegrateAxisSimd(&f, p_x, p_vx, l_vdt);
    try emitIntegrateAxisSimd(&f, p_y, p_vy, l_vdt);
    try emitAddLocalConst(&f, p_y, 16);
    try emitAddLocalConst(&f, p_vx, 16);
    try emitAddLocalConst(&f, p_vy, 16);
    try emitEndRangeLoop(&f, p_x, 16, l_end_vec);

    // Scalar tail: 1 entity/iter (4 bytes per column)
    try emitBeginRangeLoop(&f, p_x, l_end_all);
    try emitIntegrateAxisScalar(&f, p_x, p_vx, p_dt);
    try emitIntegrateAxisScalar(&f, p_y, p_vy, p_dt);
    try emitAddLocalConst(&f, p_y, 4);
    try emitAddLocalConst(&f, p_vx, 4);
    try emitAddLocalConst(&f, p_vy, 4);
    try emitEndRangeLoop(&f, p_x, 4, l_end_all);

    return f.finishBody(&.{
        .{ .count = 2, .val_type = .i32 },
        .{ .count = 1, .val_type = .v128 },
    });
}

/// Kernel 5: `simd_radius_mask_f32(x_ptr: i32, y_ptr: i32, len: i32, cx: f32, cy: f32, r2: f32, out_idx_ptr: i32) -> i32`
/// Computes `dx = x - cx`, `dy = y - cy`, `d2 = dx*dx + dy*dy`, `mask = i32x4.bitmask(f32x4.le(d2, r2))`
/// 4 entities per iteration, fast-skipping all-zero masks and unpacking matching indices into `u32`
/// `out_idx_ptr` via `i32.ctz` + `mask &= mask - 1`, followed by an exact scalar tail for `len % 4`.
pub fn buildRadiusMaskF32(gpa: std.mem.Allocator) ![]u8 {
    var f = FuncBuilder.init(gpa);
    defer f.deinit();

    const p_x: u32 = 0;
    const p_y: u32 = 1;
    const p_len: u32 = 2;
    const p_cx: u32 = 3;
    const p_cy: u32 = 4;
    const p_r2: u32 = 5;
    const p_out: u32 = 6;
    const l_i: u32 = 7;
    const l_vec_limit: u32 = 8;
    const l_out_cur: u32 = 9;
    const l_mask: u32 = 10;
    const l_dtmp: u32 = 11;
    const l_vcx: u32 = 12;
    const l_vcy: u32 = 13;
    const l_vr2: u32 = 14;
    const l_vtmp: u32 = 15;

    // if (len <= 0) return 0;
    try f.localGet(p_len);
    try f.i32Const(0);
    try f.i32LeS();
    try f.ifBlock(.void);
    try f.i32Const(0);
    try f.ret();
    try f.end();

    try f.localGet(p_out);
    try f.localSet(l_out_cur);

    try f.localGet(p_len);
    try f.i32Const(-4);
    try f.i32And();
    try f.localSet(l_vec_limit);

    try f.localGet(p_cx);
    try f.f32x4Splat();
    try f.localSet(l_vcx);

    try f.localGet(p_cy);
    try f.f32x4Splat();
    try f.localSet(l_vcy);

    try f.localGet(p_r2);
    try f.f32x4Splat();
    try f.localSet(l_vr2);

    // SIMD128 main loop: 4 entities/iter
    try emitBeginRangeLoop(&f, l_i, l_vec_limit);
    try f.localGet(p_x);
    try f.v128Load(0, 0);
    try f.localGet(l_vcx);
    try f.f32x4Sub();
    try f.localTee(l_vtmp);
    try f.localGet(l_vtmp);
    try f.f32x4Mul();

    try f.localGet(p_y);
    try f.v128Load(0, 0);
    try f.localGet(l_vcy);
    try f.f32x4Sub();
    try f.localTee(l_vtmp);
    try f.localGet(l_vtmp);
    try f.f32x4Mul();

    try f.f32x4Add();
    try f.localGet(l_vr2);
    try f.f32x4Le();
    try f.i32x4Bitmask();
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
    try emitAddLocalConst(&f, p_x, 16);
    try emitAddLocalConst(&f, p_y, 16);
    try emitEndRangeLoop(&f, l_i, 4, l_vec_limit);

    // Scalar tail: 1 entity/iter
    try emitBeginRangeLoop(&f, l_i, p_len);
    try f.localGet(p_x);
    try f.f32Load(0, 0);
    try f.localGet(p_cx);
    try f.f32Sub();
    try f.localTee(l_dtmp);
    try f.localGet(l_dtmp);
    try f.f32Mul();

    try f.localGet(p_y);
    try f.f32Load(0, 0);
    try f.localGet(p_cy);
    try f.f32Sub();
    try f.localTee(l_dtmp);
    try f.localGet(l_dtmp);
    try f.f32Mul();

    try f.f32Add();
    try f.localGet(p_r2);
    try f.f32Le();
    try f.ifBlock(.void);
    try f.localGet(l_out_cur);
    try f.localGet(l_i);
    try f.i32Store(0, 0);
    try emitAddLocalConst(&f, l_out_cur, 4);
    try f.end();
    try emitAddLocalConst(&f, p_x, 4);
    try emitAddLocalConst(&f, p_y, 4);
    try emitEndRangeLoop(&f, l_i, 1, p_len);

    // return (out_cur - out_idx_ptr) >> 2;
    try f.localGet(l_out_cur);
    try f.localGet(p_out);
    try f.i32Sub();
    try f.i32Const(2);
    try f.i32ShrU();

    return f.finishBody(&.{
        .{ .count = 4, .val_type = .i32 },
        .{ .count = 1, .val_type = .f32 },
        .{ .count = 4, .val_type = .v128 },
    });
}
