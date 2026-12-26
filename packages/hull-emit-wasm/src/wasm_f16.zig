//! Pure Layer 1 IEEE-754 binary16 (`f32_to_f16`, `f16_to_f32`) Zig reference, WGSL helper
//! sources, and zero-dep Wasm32 emitters with exact round-to-nearest-even semantics.
//! Pure Layer 1 module: imports ONLY `std`, `wasm_enc.zig`, and `wasm_enc_ext.zig`.

const std = @import("std");
const enc = @import("wasm_enc.zig");
const ext = @import("wasm_enc_ext.zig");

const FuncBuilder = enc.FuncBuilder;

fn i32U(fb: *FuncBuilder, v: u32) !void {
    try fb.i32Const(@bitCast(v));
}

/// Exact IEEE-754 binary32 -> binary16 round-to-nearest-even conversion (returns 0..=0xFFFF).
pub fn f32ToF16(x: f32) u32 {
    const b: u32 = @bitCast(x);
    const s: u32 = (b >> 16) & 0x8000;
    const e: u32 = (b >> 23) & 0xFF;
    const m: u32 = b & 0x007F_FFFF;
    if (e == 0xFF) {
        if (m == 0) return s | 0x7C00;
        return s | 0x7E00 | (m >> 13);
    }
    if (e > 142) return s | 0x7C00;
    if (e < 113) {
        if (e < 102) return s;
        const full: u32 = m | 0x0080_0000;
        const sh: u5 = @intCast(126 - e);
        const mid: u32 = @as(u32, 1) << (sh - 1);
        const rm: u32 = full & ((@as(u32, 1) << sh) - 1);
        var q: u32 = full >> sh;
        if (rm > mid or (rm == mid and (q & 1) != 0)) q += 1;
        return s | q;
    }
    var raw: u32 = ((e - 112) << 10) | (m >> 13);
    const rm: u32 = m & 0x1FFF;
    if (rm > 0x1000 or (rm == 0x1000 and (raw & 1) != 0)) raw += 1;
    return s | raw;
}

/// Exact IEEE-754 binary16 -> binary32 conversion (reads low 16 bits of `h`).
pub fn f16ToF32(h: u32) f32 {
    const b: u32 = h & 0xFFFF;
    const s: u32 = (b & 0x8000) << 16;
    const e: u32 = (b >> 10) & 0x1F;
    const m: u32 = b & 0x03FF;
    if (e == 0) {
        if (m == 0) return @bitCast(s);
        const v: f32 = @as(f32, @floatFromInt(m)) * 5.9604644775390625e-8;
        return @bitCast(s | @as(u32, @bitCast(v)));
    }
    if (e == 31) {
        if (m == 0) return @bitCast(s | 0x7F80_0000);
        return @bitCast(s | 0x7FC0_0000 | (m << 13));
    }
    return @bitCast(s | ((e + 112) << 23) | (m << 13));
}

pub const WGSL_F32_TO_F16 =
    \\
    \\fn _hull_f32_to_f16(x: f32) -> u32 {
    \\  let b: u32 = bitcast<u32>(x);
    \\  let s: u32 = (b >> 16u) & 0x8000u;
    \\  let e: u32 = (b >> 23u) & 0xFFu;
    \\  let m: u32 = b & 0x007FFFFFu;
    \\  if (e == 0xFFu) {
    \\    if (m == 0u) { return s | 0x7C00u; }
    \\    return s | 0x7E00u | (m >> 13u);
    \\  }
    \\  if (e > 142u) { return s | 0x7C00u; }
    \\  if (e < 113u) {
    \\    if (e < 102u) { return s; }
    \\    let full: u32 = m | 0x00800000u;
    \\    let sh: u32 = 126u - e;
    \\    let mid: u32 = 1u << (sh - 1u);
    \\    let rm: u32 = full & ((1u << sh) - 1u);
    \\    var q: u32 = full >> sh;
    \\    if (rm > mid || (rm == mid && (q & 1u) != 0u)) { q = q + 1u; }
    \\    return s | q;
    \\  }
    \\  var raw: u32 = ((e - 112u) << 10u) | (m >> 13u);
    \\  let rm: u32 = m & 0x1FFFu;
    \\  if (rm > 0x1000u || (rm == 0x1000u && (raw & 1u) != 0u)) { raw = raw + 1u; }
    \\  return s | raw;
    \\}
    \\
;

pub const WGSL_F16_TO_F32 =
    \\
    \\fn _hull_f16_to_f32(h: u32) -> f32 {
    \\  let b: u32 = h & 0xFFFFu;
    \\  let s: u32 = (b & 0x8000u) << 16u;
    \\  let e: u32 = (b >> 10u) & 0x1Fu;
    \\  let m: u32 = b & 0x03FFu;
    \\  if (e == 0u) {
    \\    if (m == 0u) { return bitcast<f32>(s); }
    \\    let v: f32 = f32(m) * 5.9604644775390625e-8;
    \\    return bitcast<f32>(s | bitcast<u32>(v));
    \\  }
    \\  if (e == 31u) {
    \\    if (m == 0u) { return bitcast<f32>(s | 0x7F800000u); }
    \\    return bitcast<f32>(s | 0x7FC00000u | (m << 13u));
    \\  }
    \\  return bitcast<f32>(s | ((e + 112u) << 23u) | (m << 13u));
    \\}
    \\
;

/// Emits bit-exact IEEE-754 `f32_to_f16(x: f32) -> u32` (round-to-nearest-even).
pub fn emitDetF32ToF16Body(gpa: std.mem.Allocator) ![]u8 {
    var fb = FuncBuilder.init(gpa);
    defer fb.deinit();

    // Param 0: x (f32); Locals 1..9 (i32): b, s, e, m, sh, mid, rm, q/raw, full
    const p_x: u32 = 0;
    const l_b: u32 = 1;
    const l_s: u32 = 2;
    const l_e: u32 = 3;
    const l_m: u32 = 4;
    const l_sh: u32 = 5;
    const l_mid: u32 = 6;
    const l_rm: u32 = 7;
    const l_q: u32 = 8;
    const l_full: u32 = 9;

    try fb.localGet(p_x);
    try ext.i32ReinterpretF32(&fb);
    try fb.localTee(l_b);
    try fb.i32Const(16);
    try fb.i32ShrU();
    try i32U(&fb, 0x8000);
    try fb.i32And();
    try fb.localSet(l_s);

    try fb.localGet(l_b);
    try fb.i32Const(23);
    try fb.i32ShrU();
    try fb.i32Const(0xFF);
    try fb.i32And();
    try fb.localSet(l_e);

    try fb.localGet(l_b);
    try i32U(&fb, 0x007F_FFFF);
    try fb.i32And();
    try fb.localSet(l_m);

    // Inf / NaN
    try fb.localGet(l_e);
    try fb.i32Const(0xFF);
    try fb.i32Eq();
    try fb.ifBlock(.void);
    try fb.localGet(l_m);
    try fb.i32Eqz();
    try fb.ifBlock(.void);
    try fb.localGet(l_s);
    try i32U(&fb, 0x7C00);
    try ext.i32Or(&fb);
    try fb.ret();
    try fb.end();
    try fb.localGet(l_s);
    try i32U(&fb, 0x7E00);
    try ext.i32Or(&fb);
    try fb.localGet(l_m);
    try fb.i32Const(13);
    try fb.i32ShrU();
    try ext.i32Or(&fb);
    try fb.ret();
    try fb.end();

    // Overflow -> ±Inf
    try fb.localGet(l_e);
    try fb.i32Const(142);
    try fb.i32GtU();
    try fb.ifBlock(.void);
    try fb.localGet(l_s);
    try i32U(&fb, 0x7C00);
    try ext.i32Or(&fb);
    try fb.ret();
    try fb.end();

    // Subnormal / underflow
    try fb.localGet(l_e);
    try fb.i32Const(113);
    try fb.i32LtU();
    try fb.ifBlock(.void);
    try fb.localGet(l_e);
    try fb.i32Const(102);
    try fb.i32LtU();
    try fb.ifBlock(.void);
    try fb.localGet(l_s);
    try fb.ret();
    try fb.end();
    try fb.localGet(l_m);
    try i32U(&fb, 0x0080_0000);
    try ext.i32Or(&fb);
    try fb.localSet(l_full);
    try fb.i32Const(126);
    try fb.localGet(l_e);
    try fb.i32Sub();
    try fb.localSet(l_sh);
    try fb.i32Const(1);
    try fb.localGet(l_sh);
    try fb.i32Const(1);
    try fb.i32Sub();
    try fb.i32Shl();
    try fb.localSet(l_mid);
    try fb.localGet(l_full);
    try fb.i32Const(1);
    try fb.localGet(l_sh);
    try fb.i32Shl();
    try fb.i32Const(1);
    try fb.i32Sub();
    try fb.i32And();
    try fb.localSet(l_rm);
    try fb.localGet(l_full);
    try fb.localGet(l_sh);
    try fb.i32ShrU();
    try fb.localSet(l_q);
    try fb.localGet(l_rm);
    try fb.localGet(l_mid);
    try fb.i32GtU();
    try fb.localGet(l_rm);
    try fb.localGet(l_mid);
    try fb.i32Eq();
    try fb.localGet(l_q);
    try fb.i32Const(1);
    try fb.i32And();
    try fb.i32And();
    try ext.i32Or(&fb);
    try fb.ifBlock(.void);
    try fb.localGet(l_q);
    try fb.i32Const(1);
    try fb.i32Add();
    try fb.localSet(l_q);
    try fb.end();
    try fb.localGet(l_s);
    try fb.localGet(l_q);
    try ext.i32Or(&fb);
    try fb.ret();
    try fb.end();

    // Normal
    try fb.localGet(l_e);
    try fb.i32Const(112);
    try fb.i32Sub();
    try fb.i32Const(10);
    try fb.i32Shl();
    try fb.localGet(l_m);
    try fb.i32Const(13);
    try fb.i32ShrU();
    try ext.i32Or(&fb);
    try fb.localSet(l_q);
    try fb.localGet(l_m);
    try i32U(&fb, 0x1FFF);
    try fb.i32And();
    try fb.localSet(l_rm);
    try fb.localGet(l_rm);
    try i32U(&fb, 0x1000);
    try fb.i32GtU();
    try fb.localGet(l_rm);
    try i32U(&fb, 0x1000);
    try fb.i32Eq();
    try fb.localGet(l_q);
    try fb.i32Const(1);
    try fb.i32And();
    try fb.i32And();
    try ext.i32Or(&fb);
    try fb.ifBlock(.void);
    try fb.localGet(l_q);
    try fb.i32Const(1);
    try fb.i32Add();
    try fb.localSet(l_q);
    try fb.end();
    try fb.localGet(l_s);
    try fb.localGet(l_q);
    try ext.i32Or(&fb);

    return fb.finishBody(&.{.{ .count = 9, .val_type = .i32 }});
}

/// Emits bit-exact IEEE-754 `f16_to_f32(h: u32) -> f32`.
pub fn emitDetF16ToF32Body(gpa: std.mem.Allocator) ![]u8 {
    var fb = FuncBuilder.init(gpa);
    defer fb.deinit();

    const p_h: u32 = 0;
    const l_b: u32 = 1;
    const l_s: u32 = 2;
    const l_e: u32 = 3;
    const l_m: u32 = 4;

    try fb.localGet(p_h);
    try i32U(&fb, 0xFFFF);
    try fb.i32And();
    try fb.localTee(l_b);
    try i32U(&fb, 0x8000);
    try fb.i32And();
    try fb.i32Const(16);
    try fb.i32Shl();
    try fb.localSet(l_s);

    try fb.localGet(l_b);
    try fb.i32Const(10);
    try fb.i32ShrU();
    try fb.i32Const(0x1F);
    try fb.i32And();
    try fb.localSet(l_e);

    try fb.localGet(l_b);
    try i32U(&fb, 0x03FF);
    try fb.i32And();
    try fb.localSet(l_m);

    // Zero or subnormal
    try fb.localGet(l_e);
    try fb.i32Eqz();
    try fb.ifBlock(.void);
    try fb.localGet(l_m);
    try fb.i32Eqz();
    try fb.ifBlock(.void);
    try fb.localGet(l_s);
    try ext.f32ReinterpretI32(&fb);
    try fb.ret();
    try fb.end();
    try fb.localGet(l_s);
    try fb.localGet(l_m);
    try ext.f32ConvertI32U(&fb);
    try fb.f32Const(5.9604644775390625e-8);
    try fb.f32Mul();
    try ext.i32ReinterpretF32(&fb);
    try ext.i32Or(&fb);
    try ext.f32ReinterpretI32(&fb);
    try fb.ret();
    try fb.end();

    // Inf or NaN
    try fb.localGet(l_e);
    try fb.i32Const(31);
    try fb.i32Eq();
    try fb.ifBlock(.void);
    try fb.localGet(l_m);
    try fb.i32Eqz();
    try fb.ifBlock(.void);
    try fb.localGet(l_s);
    try i32U(&fb, 0x7F80_0000);
    try ext.i32Or(&fb);
    try ext.f32ReinterpretI32(&fb);
    try fb.ret();
    try fb.end();
    try fb.localGet(l_s);
    try i32U(&fb, 0x7FC0_0000);
    try ext.i32Or(&fb);
    try fb.localGet(l_m);
    try fb.i32Const(13);
    try fb.i32Shl();
    try ext.i32Or(&fb);
    try ext.f32ReinterpretI32(&fb);
    try fb.ret();
    try fb.end();

    // Normal
    try fb.localGet(l_s);
    try fb.localGet(l_e);
    try fb.i32Const(112);
    try fb.i32Add();
    try fb.i32Const(23);
    try fb.i32Shl();
    try ext.i32Or(&fb);
    try fb.localGet(l_m);
    try fb.i32Const(13);
    try fb.i32Shl();
    try ext.i32Or(&fb);
    try ext.f32ReinterpretI32(&fb);

    return fb.finishBody(&.{.{ .count = 4, .val_type = .i32 }});
}
