//! Self-contained, 100% cross-ISA deterministic Layer-1 WebAssembly math helpers
//! (`sin`, `cos`, `exp`, `atan2`). Emitted on demand (tree-shaken) with ZERO JS Math imports.
//! Uses native Wasm32 `f64` instructions for high-precision range reduction and IEEE-754 edge cases.
//! Pure Layer 1 module: imports ONLY `std`, `wasm_enc.zig`, and `wasm_enc_ext.zig`.

const std = @import("std");
const enc = @import("wasm_enc.zig");
const ext = @import("wasm_enc_ext.zig");

const FuncBuilder = enc.FuncBuilder;

// 3-part Cody-Waite split of 2*pi in f64 (15 + 15 + 53 = 83 bits precision).
// Each of HI/MID has 38 trailing zero mantissa bits -> `k * HI` and `k * MID` are exact for |k| <= 2^38 (|x| <= 1.7e12).
const MASK_15BIT: u64 = ~@as(u64, 0x0000_003F_FFFF_FFFF);
const TWO_PI_HI: f64 = @bitCast(@as(u64, @bitCast(@as(f64, std.math.tau))) & MASK_15BIT);
const TWO_PI_REM1_CF: comptime_float = std.math.tau - @as(comptime_float, TWO_PI_HI);
const TWO_PI_MID: f64 = @bitCast(@as(u64, @bitCast(@as(f64, TWO_PI_REM1_CF))) & MASK_15BIT);
const TWO_PI_LO: f64 = @floatCast(TWO_PI_REM1_CF - @as(comptime_float, TWO_PI_MID));
const INV_TWO_PI: f64 = 1.0 / std.math.tau;
const PI_F64: f64 = std.math.pi;
const HALF_PI_F64: f64 = std.math.pi / 2.0;

fn emitReduceMod2PiF64(fb: *FuncBuilder, l_xd: u32, l_k: u32, l_yd: u32) !void {
    // k = nearest(xd * (1 / 2pi))
    try fb.localGet(l_xd);
    try ext.f64Const(fb, INV_TWO_PI);
    try ext.f64Mul(fb);
    try ext.f64Nearest(fb);
    try fb.localSet(l_k);

    // yd = ((xd - k * TWO_PI_HI) - k * TWO_PI_MID) - k * TWO_PI_LO
    try fb.localGet(l_xd);
    try fb.localGet(l_k);
    try ext.f64Const(fb, TWO_PI_HI);
    try ext.f64Mul(fb);
    try ext.f64Sub(fb);
    try fb.localGet(l_k);
    try ext.f64Const(fb, TWO_PI_MID);
    try ext.f64Mul(fb);
    try ext.f64Sub(fb);
    try fb.localGet(l_k);
    try ext.f64Const(fb, TWO_PI_LO);
    try ext.f64Mul(fb);
    try ext.f64Sub(fb);
    try fb.localSet(l_yd);
}

/// Emits a self-contained, 100% cross-ISA deterministic `sin(x: f32) -> f32` body.
/// Uses 3-part f64 Cody-Waite range reduction (accurate to < 1e-6 up to |x| = 1e12)
/// followed by a degree-11 odd Horner polynomial on `[-pi/2, pi/2]`.
pub fn emitDetSinBody(gpa: std.mem.Allocator) ![]u8 {
    var fb = FuncBuilder.init(gpa);
    defer fb.deinit();

    // Param 0: x (f32)
    // Locals: 1 = xd (f64), 2 = k (f64), 3 = yd (f64), 4 = y (f32), 5 = y2 (f32)
    const p_x: u32 = 0;
    const l_xd: u32 = 1;
    const l_k: u32 = 2;
    const l_yd: u32 = 3;
    const l_y: u32 = 4;
    const l_y2: u32 = 5;

    // Preserve signed zero: sin(+0.0) = +0.0, sin(-0.0) = -0.0
    try fb.localGet(p_x);
    try fb.f32Const(0.0);
    try ext.f32Eq(&fb);
    try fb.ifBlock(.void);
    try fb.localGet(p_x);
    try fb.ret();
    try fb.end();

    try fb.localGet(p_x);
    try ext.f64PromoteF32(&fb);
    try fb.localSet(l_xd);
    try emitReduceMod2PiF64(&fb, l_xd, l_k, l_yd);

    // Fold [-pi, pi] -> [-pi/2, pi/2] in f64
    try fb.localGet(l_yd);
    try ext.f64Const(&fb, HALF_PI_F64);
    try ext.f64Gt(&fb);
    try fb.ifBlock(.void);
    try ext.f64Const(&fb, PI_F64);
    try fb.localGet(l_yd);
    try ext.f64Sub(&fb);
    try fb.localSet(l_yd);
    try fb.elseBlock();
    try fb.localGet(l_yd);
    try ext.f64Const(&fb, -HALF_PI_F64);
    try ext.f64Lt(&fb);
    try fb.ifBlock(.void);
    try ext.f64Const(&fb, -PI_F64);
    try fb.localGet(l_yd);
    try ext.f64Sub(&fb);
    try fb.localSet(l_yd);
    try fb.end();
    try fb.end();

    // y = f32(yd), y2 = y * y
    try fb.localGet(l_yd);
    try ext.f32DemoteF64(&fb);
    try fb.localTee(l_y);
    try fb.localGet(l_y);
    try fb.f32Mul();
    try fb.localSet(l_y2);

    // Degree-11 odd Horner polynomial on [-pi/2, pi/2]
    try fb.f32Const(-2.5052108e-8); // -1 / 11!
    try fb.localGet(l_y2);
    try fb.f32Mul();
    try fb.f32Const(2.7557319e-6); // +1 / 9!
    try fb.f32Add();
    try fb.localGet(l_y2);
    try fb.f32Mul();
    try fb.f32Const(-1.9841270e-4); // -1 / 7!
    try fb.f32Add();
    try fb.localGet(l_y2);
    try fb.f32Mul();
    try fb.f32Const(8.3333338e-3); // +1 / 5!
    try fb.f32Add();
    try fb.localGet(l_y2);
    try fb.f32Mul();
    try fb.f32Const(-1.6666667e-1); // -1 / 3!
    try fb.f32Add();
    try fb.localGet(l_y2);
    try fb.f32Mul();
    try fb.localGet(l_y);
    try fb.f32Mul();
    try fb.localGet(l_y);
    try fb.f32Add();

    return fb.finishBody(&.{
        .{ .count = 3, .val_type = .f64 },
        .{ .count = 2, .val_type = .f32 },
    });
}

/// Emits a deterministic `cos(x: f32) -> f32` body using f64 3-part range reduction BEFORE
/// adding `pi/2` (preserving < 1e-6 accuracy up to |x| = 1e12 without f32 addition loss).
pub fn emitDetCosBody(gpa: std.mem.Allocator, sin_fn_idx: u32) ![]u8 {
    var fb = FuncBuilder.init(gpa);
    defer fb.deinit();

    // Param 0: x (f32)
    // Locals: 1 = xd (f64), 2 = k (f64), 3 = yd (f64)
    const p_x: u32 = 0;
    const l_xd: u32 = 1;
    const l_k: u32 = 2;
    const l_yd: u32 = 3;

    try fb.localGet(p_x);
    try ext.f64PromoteF32(&fb);
    try fb.localSet(l_xd);
    try emitReduceMod2PiF64(&fb, l_xd, l_k, l_yd);

    // yd is in [-pi, pi]; shift by +pi/2 -> [-pi/2, 3*pi/2], fold > pi/2 to [-pi/2, pi/2]
    try fb.localGet(l_yd);
    try ext.f64Const(&fb, HALF_PI_F64);
    try ext.f64Add(&fb);
    try fb.localTee(l_yd);
    try ext.f64Const(&fb, HALF_PI_F64);
    try ext.f64Gt(&fb);
    try fb.ifBlock(.void);
    try ext.f64Const(&fb, PI_F64);
    try fb.localGet(l_yd);
    try ext.f64Sub(&fb);
    try fb.localSet(l_yd);
    try fb.end();

    try fb.localGet(l_yd);
    try ext.f32DemoteF64(&fb);
    try ext.call(&fb, sin_fn_idx);

    return fb.finishBody(&.{.{ .count = 3, .val_type = .f64 }});
}

/// Emits a self-contained, 100% cross-ISA deterministic `exp(x: f32) -> f32` body.
/// Exact IEEE-754 edge handling:
///   - `NaN` -> `NaN`
///   - `x >= 88.72283935546875` (`ln(FLT_MAX)`) -> `+Inf`
///   - `x <= -104.0` -> `0.0`
///   - Subnormals (`-104 < x < -87.33`) and near-max (`88.0..88.72283`) reconstructed via `f64`
///     exponent scaling `f64.reinterpret_i64((i64(k) + 1023) << 52)` then `f32.demote_f64`.
pub fn emitDetExpBody(gpa: std.mem.Allocator) ![]u8 {
    var fb = FuncBuilder.init(gpa);
    defer fb.deinit();

    // Param 0: x (f32)
    // Locals: 1 = xd (f64), 2 = k (f64), 3 = r (f64)
    const p_x: u32 = 0;
    const l_xd: u32 = 1;
    const l_k: u32 = 2;
    const l_r: u32 = 3;

    // NaN guard
    try fb.localGet(p_x);
    try fb.localGet(p_x);
    try ext.f32Ne(&fb);
    try fb.ifBlock(.void);
    try fb.localGet(p_x);
    try fb.ret();
    try fb.end();

    // Overflow guard: x >= ln(FLT_MAX) (~88.72283935546875) -> +Inf
    try fb.localGet(p_x);
    try fb.f32Const(88.72283935546875);
    try ext.f32Ge(&fb);
    try fb.ifBlock(.void);
    try fb.f32Const(std.math.inf(f32));
    try fb.ret();
    try fb.end();

    // Underflow guard: x <= -104.0 -> 0.0
    try fb.localGet(p_x);
    try fb.f32Const(-104.0);
    try fb.f32Le();
    try fb.ifBlock(.void);
    try fb.f32Const(0.0);
    try fb.ret();
    try fb.end();

    // xd = f64(x), k = nearest(xd * log2(e)), r = xd - k * ln(2)
    try fb.localGet(p_x);
    try ext.f64PromoteF32(&fb);
    try fb.localTee(l_xd);
    try ext.f64Const(&fb, std.math.log2e);
    try ext.f64Mul(&fb);
    try ext.f64Nearest(&fb);
    try fb.localSet(l_k);

    try fb.localGet(l_xd);
    try fb.localGet(l_k);
    try ext.f64Const(&fb, std.math.ln2);
    try ext.f64Mul(&fb);
    try ext.f64Sub(&fb);
    try fb.localSet(l_r);

    // Degree-7 Horner polynomial in f64 on [-ln(2)/2, ln(2)/2]
    const coeffs = [_]f64{
        1.0 / 5040.0,
        1.0 / 720.0,
        1.0 / 120.0,
        1.0 / 24.0,
        1.0 / 6.0,
        0.5,
        1.0,
        1.0,
    };
    try ext.f64Const(&fb, coeffs[0]);
    for (coeffs[1..]) |c| {
        try fb.localGet(l_r);
        try ext.f64Mul(&fb);
        try ext.f64Const(&fb, c);
        try ext.f64Add(&fb);
    }

    // Scale by 2^k via f64 IEEE-754 exponent: f64.reinterpret_i64((i64(k) + 1023) << 52)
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

/// Emits a self-contained, 100% cross-ISA deterministic `atan2(y: f32, x: f32) -> f32` body.
/// Full IEEE-754 special-case compliance: NaN propagation, all 4 `(±0, ±0)` signed-zero quadrants,
/// all 4 `(±Inf, ±Inf)` diagonals (`±pi/4`, `±3*pi/4`), and single-Inf axes.
pub fn emitDetAtan2Body(gpa: std.mem.Allocator) ![]u8 {
    var fb = FuncBuilder.init(gpa);
    defer fb.deinit();

    // Params: 0 = y (f32), 1 = x (f32)
    // Locals: 2..7 = ax, ay, mx, t, t2, r (f32); 8 = y_neg (i32), 9 = x_neg (i32)
    const p_y: u32 = 0;
    const p_x: u32 = 1;
    const l_ax: u32 = 2;
    const l_ay: u32 = 3;
    const l_mx: u32 = 4;
    const l_t: u32 = 5;
    const l_t2: u32 = 6;
    const l_r: u32 = 7;
    const l_y_neg: u32 = 8;
    const l_x_neg: u32 = 9;

    // NaN propagation: if (y != y || x != x) return y + x
    try fb.localGet(p_y);
    try fb.localGet(p_y);
    try ext.f32Ne(&fb);
    try fb.localGet(p_x);
    try fb.localGet(p_x);
    try ext.f32Ne(&fb);
    try ext.i32Or(&fb);
    try fb.ifBlock(.void);
    try fb.localGet(p_y);
    try fb.localGet(p_x);
    try fb.f32Add();
    try fb.ret();
    try fb.end();

    // Extract IEEE-754 sign bits (distinguishes -0.0 from +0.0)
    try fb.localGet(p_y);
    try ext.i32ReinterpretF32(&fb);
    try fb.i32Const(0);
    try fb.i32LtS();
    try fb.localSet(l_y_neg);

    try fb.localGet(p_x);
    try ext.i32ReinterpretF32(&fb);
    try fb.i32Const(0);
    try fb.i32LtS();
    try fb.localSet(l_x_neg);

    // ax = |x|, ay = |y|, mx = max(ax, ay)
    try fb.localGet(p_x);
    try ext.f32Abs(&fb);
    try fb.localSet(l_ax);
    try fb.localGet(p_y);
    try ext.f32Abs(&fb);
    try fb.localSet(l_ay);
    try fb.localGet(l_ax);
    try fb.localGet(l_ay);
    try fb.f32Max();
    try fb.localSet(l_mx);

    // (±0, ±0) special cases
    try fb.localGet(l_mx);
    try fb.f32Const(0.0);
    try ext.f32Eq(&fb);
    try fb.ifBlock(.void);
    try fb.f32Const(3.141592653589793);
    try fb.f32Const(0.0);
    try fb.localGet(l_x_neg);
    try fb.select();
    try fb.localSet(l_r);
    try fb.localGet(l_y_neg);
    try fb.ifBlock(.void);
    try fb.localGet(l_r);
    try ext.f32Neg(&fb);
    try fb.localSet(l_r);
    try fb.end();
    try fb.localGet(l_r);
    try fb.ret();
    try fb.end();

    // (±Inf, ±Inf) special cases -> ±pi/4 or ±3*pi/4
    try fb.localGet(l_ax);
    try fb.f32Const(std.math.inf(f32));
    try ext.f32Eq(&fb);
    try fb.localGet(l_ay);
    try fb.f32Const(std.math.inf(f32));
    try ext.f32Eq(&fb);
    try fb.i32And();
    try fb.ifBlock(.void);
    try fb.f32Const(2.356194490192345); // 3*pi/4
    try fb.f32Const(0.7853981633974483); // pi/4
    try fb.localGet(l_x_neg);
    try fb.select();
    try fb.localSet(l_r);
    try fb.localGet(l_y_neg);
    try fb.ifBlock(.void);
    try fb.localGet(l_r);
    try ext.f32Neg(&fb);
    try fb.localSet(l_r);
    try fb.end();
    try fb.localGet(l_r);
    try fb.ret();
    try fb.end();

    // t = min(ax, ay) / mx, t2 = t * t
    try fb.localGet(l_ax);
    try fb.localGet(l_ay);
    try fb.f32Min();
    try fb.localGet(l_mx);
    try ext.f32Div(&fb);
    try fb.localTee(l_t);
    try fb.localGet(l_t);
    try fb.f32Mul();
    try fb.localSet(l_t2);

    // Minimax odd polynomial on [0, 1]
    const coeffs = [_]f32{
        -0.0040540580,
        0.0218612288,
        -0.0559098861,
        0.0964200441,
        -0.1390853351,
        0.1994653599,
        -0.3332985605,
        0.9999993329,
    };
    try fb.f32Const(coeffs[0]);
    for (coeffs[1..]) |c| {
        try fb.localGet(l_t2);
        try fb.f32Mul();
        try fb.f32Const(c);
        try fb.f32Add();
    }
    try fb.localGet(l_t);
    try fb.f32Mul();
    try fb.localSet(l_r);

    // Quadrant reconstruction using IEEE sign bits
    try fb.localGet(l_ay);
    try fb.localGet(l_ax);
    try fb.f32Gt();
    try fb.ifBlock(.void);
    try fb.f32Const(1.5707963267948966);
    try fb.localGet(l_r);
    try fb.f32Sub();
    try fb.localSet(l_r);
    try fb.end();

    try fb.localGet(l_x_neg);
    try fb.ifBlock(.void);
    try fb.f32Const(3.141592653589793);
    try fb.localGet(l_r);
    try fb.f32Sub();
    try fb.localSet(l_r);
    try fb.end();

    try fb.localGet(l_y_neg);
    try fb.ifBlock(.void);
    try fb.localGet(l_r);
    try ext.f32Neg(&fb);
    try fb.localSet(l_r);
    try fb.end();

    try fb.localGet(l_r);
    return fb.finishBody(&.{
        .{ .count = 6, .val_type = .f32 },
        .{ .count = 2, .val_type = .i32 },
    });
}
