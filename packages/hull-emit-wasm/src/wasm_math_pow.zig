//! Self-contained, 100% cross-ISA deterministic Layer-1 WebAssembly `pow(x: f32, y: f32) -> f32`.
//! Emitted on demand (tree-shaken) with ZERO JS Math imports. Uses native Wasm32 `f64` bit
//! decomposition + atanh log series + Cody-Waite exp for `< 1 ULP` f32 accuracy.
//! Trap-free for every `(f32, f32)` bit pattern and preserves IEEE-754 `-0.0` / underflow signs.
//! Pure Layer 1 module: imports ONLY `std`, `wasm_enc.zig`, and `wasm_enc_ext.zig`.

const std = @import("std");
const enc = @import("wasm_enc.zig");
const ext = @import("wasm_enc_ext.zig");

const FuncBuilder = enc.FuncBuilder;

/// Pushes `i32` (`1` iff `y` is a finite odd integer, `0` otherwise).
/// For `±Inf`, `y * 0.5 == floor(y * 0.5)` evaluates to `0`, so infinities are never odd.
fn emitIsOddInt(fb: *FuncBuilder, p_y: u32) !void {
    try fb.localGet(p_y);
    try fb.localGet(p_y);
    try ext.f32Floor(fb);
    try ext.f32Eq(fb);
    try fb.localGet(p_y);
    try fb.f32Const(0.5);
    try fb.f32Mul();
    try fb.localGet(p_y);
    try fb.f32Const(0.5);
    try fb.f32Mul();
    try ext.f32Floor(fb);
    try ext.f32Ne(fb);
    try fb.i32And();
}

pub fn emitDetPowBody(gpa: std.mem.Allocator) ![]u8 {
    var fb = FuncBuilder.init(gpa);
    defer fb.deinit();

    // Params: 0 = x (f32), 1 = y (f32)
    // Locals: 2..10 = ax, yd, e, m, t, t2, p, k, r (f64); 11 = bits (i64); 12 = neg (i32)
    const p_x: u32 = 0;
    const p_y: u32 = 1;
    const l_ax: u32 = 2;
    const l_yd: u32 = 3;
    const l_e: u32 = 4;
    const l_m: u32 = 5;
    const l_t: u32 = 6;
    const l_t2: u32 = 7;
    const l_p: u32 = 8;
    const l_k: u32 = 9;
    const l_r: u32 = 10;
    const l_bits: u32 = 11;
    const l_neg: u32 = 12;

    // y == 0.0 => 1.0 (IEEE-754 pow(x, ±0) == 1 even for x = NaN / ±Inf)
    try fb.localGet(p_y);
    try fb.f32Const(0.0);
    try ext.f32Eq(&fb);
    try fb.ifBlock(.void);
    try fb.f32Const(1.0);
    try fb.ret();
    try fb.end();

    // x == 1.0 => 1.0 (IEEE-754 pow(1, y) == 1 even for y = ±Inf / NaN)
    try fb.localGet(p_x);
    try fb.f32Const(1.0);
    try ext.f32Eq(&fb);
    try fb.ifBlock(.void);
    try fb.f32Const(1.0);
    try fb.ret();
    try fb.end();

    // NaN propagation
    try fb.localGet(p_x);
    try fb.localGet(p_x);
    try ext.f32Ne(&fb);
    try fb.localGet(p_y);
    try fb.localGet(p_y);
    try ext.f32Ne(&fb);
    try ext.i32Or(&fb);
    try fb.ifBlock(.void);
    try fb.localGet(p_x);
    try fb.localGet(p_y);
    try fb.f32Add();
    try fb.ret();
    try fb.end();

    // x == ±0.0 => (y > 0 ? 0.0 : +Inf), preserving `-0.0` sign bit for odd integer y
    try fb.localGet(p_x);
    try fb.f32Const(0.0);
    try ext.f32Eq(&fb);
    try fb.ifBlock(.void);
    try fb.localGet(p_x);
    try ext.i32ReinterpretF32(&fb);
    try fb.i32Const(0);
    try fb.i32LtS();
    try emitIsOddInt(&fb, p_y);
    try fb.i32And();
    try fb.localSet(l_neg);
    try fb.f32Const(0.0);
    try fb.f32Const(std.math.inf(f32));
    try fb.localGet(p_y);
    try fb.f32Const(0.0);
    try fb.f32Gt();
    try fb.select();
    try fb.localSet(p_x);
    try fb.localGet(l_neg);
    try fb.ifBlock(.void);
    try fb.localGet(p_x);
    try ext.f32Neg(&fb);
    try fb.localSet(p_x);
    try fb.end();
    try fb.localGet(p_x);
    try fb.ret();
    try fb.end();

    // ax = f64(|x|); handle x == ±Inf before finite negative-base checks
    try fb.localGet(p_x);
    try ext.f32Abs(&fb);
    try ext.f64PromoteF32(&fb);
    try fb.localTee(l_ax);
    try ext.f64Const(&fb, std.math.inf(f64));
    try ext.f64Eq(&fb);
    try fb.ifBlock(.void);
    try fb.localGet(p_x);
    try fb.f32Const(0.0);
    try fb.f32Lt();
    try emitIsOddInt(&fb, p_y);
    try fb.i32And();
    try fb.localSet(l_neg);
    try fb.f32Const(std.math.inf(f32));
    try fb.f32Const(0.0);
    try fb.localGet(p_y);
    try fb.f32Const(0.0);
    try fb.f32Gt();
    try fb.select();
    try fb.localSet(p_x);
    try fb.localGet(l_neg);
    try fb.ifBlock(.void);
    try fb.localGet(p_x);
    try ext.f32Neg(&fb);
    try fb.localSet(p_x);
    try fb.end();
    try fb.localGet(p_x);
    try fb.ret();
    try fb.end();

    // Finite negative base handling:
    //   - pow(-1.0, ±Inf) => 1.0 (avoids 0 * Inf = NaN into i64.trunc_f64_s)
    //   - |y| == Inf with x != -1 => sign is positive (handled via ±Inf overflow/underflow)
    //   - finite non-integer y => NaN; finite integer y => l_neg = odd(y)
    try fb.i32Const(0);
    try fb.localSet(l_neg);
    try fb.localGet(p_x);
    try fb.f32Const(0.0);
    try fb.f32Lt();
    try fb.ifBlock(.void);
    try fb.localGet(p_y);
    try ext.f32Abs(&fb);
    try fb.f32Const(std.math.inf(f32));
    try ext.f32Eq(&fb);
    try fb.ifBlock(.void);
    try fb.localGet(p_x);
    try fb.f32Const(-1.0);
    try ext.f32Eq(&fb);
    try fb.ifBlock(.void);
    try fb.f32Const(1.0);
    try fb.ret();
    try fb.end();
    try fb.elseBlock();
    try fb.localGet(p_y);
    try fb.localGet(p_y);
    try ext.f32Floor(&fb);
    try ext.f32Ne(&fb);
    try fb.ifBlock(.void);
    try fb.f32Const(std.math.nan(f32));
    try fb.ret();
    try fb.end();
    try emitIsOddInt(&fb, p_y);
    try fb.localSet(l_neg);
    try fb.end();
    try fb.end();

    try fb.localGet(p_y);
    try ext.f64PromoteF32(&fb);
    try fb.localSet(l_yd);

    // IEEE-754 f64 decomposition (every finite non-zero f32 is a normal f64)
    try fb.localGet(l_ax);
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

    // t = (m - 1) / (m + 1), t2 = t * t; ln(m) = 2*t * sum(t2^k / (2k+1))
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

    const log_coeffs = [_]f64{ 1.0 / 11.0, 1.0 / 9.0, 1.0 / 7.0, 1.0 / 5.0, 1.0 / 3.0, 1.0 };
    try ext.f64Const(&fb, log_coeffs[0]);
    for (log_coeffs[1..]) |c| {
        try fb.localGet(l_t2);
        try ext.f64Mul(&fb);
        try ext.f64Const(&fb, c);
        try ext.f64Add(&fb);
    }
    try fb.localGet(l_t);
    try ext.f64Const(&fb, 2.0);
    try ext.f64Mul(&fb);
    try ext.f64Mul(&fb);
    try fb.localGet(l_e);
    try ext.f64Const(&fb, std.math.ln2);
    try ext.f64Mul(&fb);
    try ext.f64Add(&fb);
    try fb.localGet(l_yd);
    try ext.f64Mul(&fb);
    try fb.localSet(l_p);

    // Belt-and-suspenders NaN guard before f64.nearest / i64.trunc_f64_s (eliminates all traps)
    try fb.localGet(l_p);
    try fb.localGet(l_p);
    try ext.f64Ne(&fb);
    try fb.ifBlock(.void);
    try fb.f32Const(std.math.nan(f32));
    try fb.ret();
    try fb.end();

    // Overflow & underflow guards on p = y * ln(|x|), preserving `-0.0` / `-Inf` sign bit
    try fb.localGet(l_p);
    try ext.f64Const(&fb, 88.72283935546875);
    try ext.f64Ge(&fb);
    try fb.ifBlock(.void);
    try fb.f32Const(-std.math.inf(f32));
    try fb.f32Const(std.math.inf(f32));
    try fb.localGet(l_neg);
    try fb.select();
    try fb.ret();
    try fb.end();

    try fb.localGet(l_p);
    try ext.f64Const(&fb, -104.0);
    try ext.f64Le(&fb);
    try fb.ifBlock(.void);
    try fb.f32Const(-@as(f32, 0.0));
    try fb.f32Const(0.0);
    try fb.localGet(l_neg);
    try fb.select();
    try fb.ret();
    try fb.end();

    // exp(p) via k = nearest(p * log2e), r = p - k * ln2, degree-7 Horner, 2^k bit scale
    try fb.localGet(l_p);
    try ext.f64Const(&fb, std.math.log2e);
    try ext.f64Mul(&fb);
    try ext.f64Nearest(&fb);
    try fb.localSet(l_k);

    try fb.localGet(l_p);
    try fb.localGet(l_k);
    try ext.f64Const(&fb, std.math.ln2);
    try ext.f64Mul(&fb);
    try ext.f64Sub(&fb);
    try fb.localSet(l_r);

    const exp_coeffs = [_]f64{ 1.0 / 5040.0, 1.0 / 720.0, 1.0 / 120.0, 1.0 / 24.0, 1.0 / 6.0, 0.5, 1.0, 1.0 };
    try ext.f64Const(&fb, exp_coeffs[0]);
    for (exp_coeffs[1..]) |c| {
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
    try fb.localSet(p_x);

    try fb.localGet(l_neg);
    try fb.ifBlock(.void);
    try fb.localGet(p_x);
    try ext.f32Neg(&fb);
    try fb.localSet(p_x);
    try fb.end();
    try fb.localGet(p_x);

    return fb.finishBody(&.{
        .{ .count = 9, .val_type = .f64 },
        .{ .count = 1, .val_type = .i64 },
        .{ .count = 1, .val_type = .i32 },
    });
}
