//! Self-contained, 100% cross-ISA deterministic Layer-1 WebAssembly extended math helpers
//! (`log`, `log2`, `exp2`, `tanh`), re-exporting IEEE-754 `f16` helpers from `wasm_f16.zig`.
//! Emitted on demand (tree-shaken) with ZERO JS Math imports.
//! Pure Layer 1 module: imports ONLY `std`, `wasm_enc.zig`, `wasm_enc_ext.zig`, `wasm_f16.zig`.

const std = @import("std");
const enc = @import("wasm_enc.zig");
const ext = @import("wasm_enc_ext.zig");
const f16_mod = @import("wasm_f16.zig");

const FuncBuilder = enc.FuncBuilder;

pub const f32ToF16 = f16_mod.f32ToF16;
pub const f16ToF32 = f16_mod.f16ToF32;
pub const WGSL_F32_TO_F16 = f16_mod.WGSL_F32_TO_F16;
pub const WGSL_F16_TO_F32 = f16_mod.WGSL_F16_TO_F32;
pub const emitDetF32ToF16Body = f16_mod.emitDetF32ToF16Body;
pub const emitDetF16ToF32Body = f16_mod.emitDetF16ToF32Body;

/// Emits `log(x: f32) -> f32` (base e) or `log2(x: f32) -> f32` (base 2) in f64 precision.
/// Handles NaN, negative -> NaN, ±0 -> -Inf, +Inf -> +Inf, 1.0 -> +0.0, and f32 subnormals.
fn emitDetLogCommon(gpa: std.mem.Allocator, comptime base2: bool) ![]u8 {
    var fb = FuncBuilder.init(gpa);
    defer fb.deinit();

    // Param 0: x (f32); Locals: 1..4 = e, m, t, t2 (f64); 5 = bits (i64)
    const p_x: u32 = 0;
    const l_e: u32 = 1;
    const l_m: u32 = 2;
    const l_t: u32 = 3;
    const l_t2: u32 = 4;
    const l_bits: u32 = 5;

    try fb.localGet(p_x);
    try fb.localGet(p_x);
    try ext.f32Ne(&fb);
    try fb.ifBlock(.void);
    try fb.localGet(p_x);
    try fb.ret();
    try fb.end();

    try fb.localGet(p_x);
    try fb.f32Const(0.0);
    try fb.f32Lt();
    try fb.ifBlock(.void);
    try fb.f32Const(std.math.nan(f32));
    try fb.ret();
    try fb.end();

    try fb.localGet(p_x);
    try fb.f32Const(0.0);
    try ext.f32Eq(&fb);
    try fb.ifBlock(.void);
    try fb.f32Const(-std.math.inf(f32));
    try fb.ret();
    try fb.end();

    try fb.localGet(p_x);
    try fb.f32Const(std.math.inf(f32));
    try ext.f32Eq(&fb);
    try fb.ifBlock(.void);
    try fb.f32Const(std.math.inf(f32));
    try fb.ret();
    try fb.end();

    // Every finite positive f32 (including subnormals) is normal in f64
    try fb.localGet(p_x);
    try ext.f64PromoteF32(&fb);
    try ext.i64ReinterpretF64(&fb);
    try fb.localTee(l_bits);
    try ext.i64Const(&fb, 52);
    try ext.i64ShrU(&fb);
    try ext.i64Const(&fb, 0x7FF);
    try ext.i64And(&fb);
    try ext.i64Const(&fb, 1023);
    try ext.i64Sub(&fb);
    try ext.f64ConvertI64S(&fb);
    try fb.localSet(l_e);

    try fb.localGet(l_bits);
    try ext.i64Const(&fb, 0x000F_FFFF_FFFF_FFFF);
    try ext.i64And(&fb);
    try ext.i64Const(&fb, 0x3FF0_0000_0000_0000);
    try ext.i64Or(&fb);
    try ext.f64ReinterpretI64(&fb);
    try fb.localTee(l_m);
    try ext.f64Const(&fb, std.math.sqrt2);
    try ext.f64Gt(&fb);
    try fb.ifBlock(.void);
    try fb.localGet(l_m);
    try ext.f64Const(&fb, 0.5);
    try ext.f64Mul(&fb);
    try fb.localSet(l_m);
    try fb.localGet(l_e);
    try ext.f64Const(&fb, 1.0);
    try ext.f64Add(&fb);
    try fb.localSet(l_e);
    try fb.end();

    // t = (m - 1) / (m + 1), t2 = t * t; ln(m) = 2*t * sum_{k=0..6} t2^k / (2k+1)
    try fb.localGet(l_m);
    try ext.f64Const(&fb, 1.0);
    try ext.f64Sub(&fb);
    try fb.localGet(l_m);
    try ext.f64Const(&fb, 1.0);
    try ext.f64Add(&fb);
    try ext.f64Div(&fb);
    try fb.localTee(l_t);
    try fb.localGet(l_t);
    try ext.f64Mul(&fb);
    try fb.localSet(l_t2);

    const coeffs = [_]f64{ 1.0 / 13.0, 1.0 / 11.0, 1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0, 1.0 };
    try ext.f64Const(&fb, coeffs[0]);
    for (coeffs[1..]) |c| {
        try fb.localGet(l_t2);
        try ext.f64Mul(&fb);
        try ext.f64Const(&fb, c);
        try ext.f64Add(&fb);
    }
    try fb.localGet(l_t);
    try ext.f64Const(&fb, 2.0);
    try ext.f64Mul(&fb);
    try ext.f64Mul(&fb);
    if (base2) {
        try ext.f64Const(&fb, std.math.log2e);
        try ext.f64Mul(&fb);
        try fb.localGet(l_e);
        try ext.f64Add(&fb);
    } else {
        try fb.localGet(l_e);
        try ext.f64Const(&fb, std.math.ln2);
        try ext.f64Mul(&fb);
        try ext.f64Add(&fb);
    }
    try ext.f32DemoteF64(&fb);

    return fb.finishBody(&.{
        .{ .count = 4, .val_type = .f64 },
        .{ .count = 1, .val_type = .i64 },
    });
}

pub fn emitDetLogBody(gpa: std.mem.Allocator) ![]u8 {
    return emitDetLogCommon(gpa, false);
}

pub fn emitDetLog2Body(gpa: std.mem.Allocator) ![]u8 {
    return emitDetLogCommon(gpa, true);
}

/// Emits deterministic `exp2(x: f32) -> f32` using f64 range reduction and 2^k bit scaling.
pub fn emitDetExp2Body(gpa: std.mem.Allocator) ![]u8 {
    var fb = FuncBuilder.init(gpa);
    defer fb.deinit();

    const p_x: u32 = 0;
    const l_xd: u32 = 1;
    const l_k: u32 = 2;
    const l_r: u32 = 3;

    try fb.localGet(p_x);
    try fb.localGet(p_x);
    try ext.f32Ne(&fb);
    try fb.ifBlock(.void);
    try fb.localGet(p_x);
    try fb.ret();
    try fb.end();

    try fb.localGet(p_x);
    try fb.f32Const(128.0);
    try ext.f32Ge(&fb);
    try fb.ifBlock(.void);
    try fb.f32Const(std.math.inf(f32));
    try fb.ret();
    try fb.end();

    try fb.localGet(p_x);
    try fb.f32Const(-150.0);
    try fb.f32Le();
    try fb.ifBlock(.void);
    try fb.f32Const(0.0);
    try fb.ret();
    try fb.end();

    try fb.localGet(p_x);
    try ext.f64PromoteF32(&fb);
    try fb.localTee(l_xd);
    try ext.f64Nearest(&fb);
    try fb.localSet(l_k);

    try fb.localGet(l_xd);
    try fb.localGet(l_k);
    try ext.f64Sub(&fb);
    try ext.f64Const(&fb, std.math.ln2);
    try ext.f64Mul(&fb);
    try fb.localSet(l_r);

    const coeffs = [_]f64{ 1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0 };
    try ext.f64Const(&fb, coeffs[0]);
    for (coeffs[1..]) |c| {
        try fb.localGet(l_r);
        try ext.f64Mul(&fb);
        try ext.f64Const(&fb, c);
        try ext.f64Add(&fb);
    }

    try fb.localGet(l_k);
    try ext.i64TruncF64S(&fb);
    try ext.i64Const(&fb, 1023);
    try ext.i64Add(&fb);
    try ext.i64Const(&fb, 52);
    try ext.i64Shl(&fb);
    try ext.f64ReinterpretI64(&fb);
    try ext.f64Mul(&fb);
    try ext.f32DemoteF64(&fb);

    return fb.finishBody(&.{.{ .count = 3, .val_type = .f64 }});
}

/// Emits self-contained deterministic `tanh(x: f32) -> f32` with `< 0.51 ULP` accuracy across
/// all f32 values (including NaN, ±Inf, ±0.0, subnormals, and saturation at `|x| >= 10.0`).
pub fn emitDetTanhBody(gpa: std.mem.Allocator) ![]u8 {
    var fb = FuncBuilder.init(gpa);
    defer fb.deinit();

    const p_x: u32 = 0;
    const l_ax: u32 = 1;
    const l_z: u32 = 2;
    const l_k: u32 = 3;
    const l_r: u32 = 4;
    const l_e2: u32 = 5;

    try fb.localGet(p_x);
    try fb.localGet(p_x);
    try ext.f32Ne(&fb);
    try fb.ifBlock(.void);
    try fb.localGet(p_x);
    try fb.ret();
    try fb.end();

    // |x| < 2^-12 => exact f32 identity (preserves -0.0 and subnormals)
    try fb.localGet(p_x);
    try ext.f32Abs(&fb);
    try fb.localTee(l_ax);
    try fb.f32Const(0.000244140625);
    try fb.f32Lt();
    try fb.ifBlock(.void);
    try fb.localGet(p_x);
    try fb.ret();
    try fb.end();

    // |x| >= 10.0 (including ±Inf) => ±1.0
    try fb.localGet(l_ax);
    try fb.f32Const(10.0);
    try ext.f32Ge(&fb);
    try fb.ifBlock(.void);
    try fb.f32Const(-1.0);
    try fb.f32Const(1.0);
    try fb.localGet(p_x);
    try fb.f32Const(0.0);
    try fb.f32Lt();
    try fb.select();
    try fb.ret();
    try fb.end();

    // z = 2.0 * f64(|x|), e2 = exp_f64(z), y = (e2 - 1) / (e2 + 1)
    try fb.localGet(l_ax);
    try ext.f64PromoteF32(&fb);
    try ext.f64Const(&fb, 2.0);
    try ext.f64Mul(&fb);
    try fb.localTee(l_z);
    try ext.f64Const(&fb, std.math.log2e);
    try ext.f64Mul(&fb);
    try ext.f64Nearest(&fb);
    try fb.localSet(l_k);

    try fb.localGet(l_z);
    try fb.localGet(l_k);
    try ext.f64Const(&fb, std.math.ln2);
    try ext.f64Mul(&fb);
    try ext.f64Sub(&fb);
    try fb.localSet(l_r);

    const coeffs = [_]f64{ 1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0 };
    try ext.f64Const(&fb, coeffs[0]);
    for (coeffs[1..]) |c| {
        try fb.localGet(l_r);
        try ext.f64Mul(&fb);
        try ext.f64Const(&fb, c);
        try ext.f64Add(&fb);
    }
    try fb.localGet(l_k);
    try ext.i64TruncF64S(&fb);
    try ext.i64Const(&fb, 1023);
    try ext.i64Add(&fb);
    try ext.i64Const(&fb, 52);
    try ext.i64Shl(&fb);
    try ext.f64ReinterpretI64(&fb);
    try ext.f64Mul(&fb);
    try fb.localTee(l_e2);

    try ext.f64Const(&fb, 1.0);
    try ext.f64Sub(&fb);
    try fb.localGet(l_e2);
    try ext.f64Const(&fb, 1.0);
    try ext.f64Add(&fb);
    try ext.f64Div(&fb);
    try ext.f32DemoteF64(&fb);
    try fb.localSet(l_ax);

    try fb.localGet(p_x);
    try fb.f32Const(0.0);
    try fb.f32Lt();
    try fb.ifBlock(.void);
    try fb.localGet(l_ax);
    try ext.f32Neg(&fb);
    try fb.localSet(l_ax);
    try fb.end();
    try fb.localGet(l_ax);

    return fb.finishBody(&.{
        .{ .count = 1, .val_type = .f32 },
        .{ .count = 4, .val_type = .f64 },
    });
}
