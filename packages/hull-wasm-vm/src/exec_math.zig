//! Pure Layer 1 Wasm 2.0 IEEE-754 floating-point, checked conversions & integer ALU semantics.
//! Guarantees bit-exact parity with V8 / SpiderMonkey / Wasmtime on NaN, -0.0,
//! round-ties-to-even (`nearest`), and trapping float-to-int range boundaries.

const std = @import("std");
const ir = @import("ir.zig");

const W = ir.W;
const VmError = ir.VmError;

fn BitsOf(comptime T: type) type {
    return std.meta.Int(.unsigned, @bitSizeOf(T));
}

pub inline fn floatMin(comptime T: type, a: T, b: T) T {
    if (a < b) return a;
    if (b < a) return b;
    // Equal operands differ at most in the sign of zero; `or` keeps -0.0.
    if (a == b) return @bitCast(@as(BitsOf(T), @bitCast(a)) | @as(BitsOf(T), @bitCast(b)));
    return a + b; // propagates the NaN operand, as hardware min/max does
}

pub inline fn floatMax(comptime T: type, a: T, b: T) T {
    if (a > b) return a;
    if (b > a) return b;
    if (a == b) return @bitCast(@as(BitsOf(T), @bitCast(a)) & @as(BitsOf(T), @bitCast(b)));
    return a + b; // propagates the NaN operand, as hardware min/max does
}

const V4f32 = @Vector(4, f32);
const V4u32 = @Vector(4, u32);

pub inline fn vectorMin(a: V4f32, b: V4f32) V4f32 {
    const tie: V4f32 = @bitCast(@as(V4u32, @bitCast(a)) | @as(V4u32, @bitCast(b)));
    return pick(a < b, b < a, a == b, a, b, tie);
}

pub inline fn vectorMax(a: V4f32, b: V4f32) V4f32 {
    const tie: V4f32 = @bitCast(@as(V4u32, @bitCast(a)) & @as(V4u32, @bitCast(b)));
    return pick(a > b, b > a, a == b, a, b, tie);
}

inline fn pick(use_a: @Vector(4, bool), use_b: @Vector(4, bool), eq: @Vector(4, bool), a: V4f32, b: V4f32, tie: V4f32) V4f32 {
    return @select(f32, use_a, a, @select(f32, use_b, b, @select(f32, eq, tie, a + b)));
}

/// Round ties to even: adding 2^23 rounds off the fraction. Larger magnitudes are integers,
/// and `v + 0` quiets a signaling NaN.
pub inline fn vectorNearest(v: V4f32) V4f32 {
    const sign: V4u32 = @as(V4u32, @bitCast(v)) & @as(V4u32, @splat(0x8000_0000));
    const two23: V4f32 = @splat(8388608.0);
    const mag = @abs(v);
    const rounded: V4u32 = @bitCast((mag + two23) - two23);
    return @select(f32, mag < two23, @as(V4f32, @bitCast(rounded | sign)), v + @as(V4f32, @splat(0)));
}

pub inline fn floatCopysign(comptime T: type, a: T, b: T) T {
    return std.math.copysign(a, b);
}

pub inline fn floatNearest(comptime T: type, x: T) T {
    if (x == 0.0) return x;
    if (!std.math.isFinite(x)) return x + x; // keeps infinities and quiets a signaling NaN
    const fl = @floor(x);
    const diff = x - fl;
    if (diff < 0.5) {
        return if (fl == 0.0 and std.math.signbit(x)) -@as(T, 0.0) else fl;
    }
    if (diff > 0.5) return @ceil(x);
    if (@mod(fl, 2.0) == 0.0) {
        return if (fl == 0.0 and std.math.signbit(x)) -@as(T, 0.0) else fl;
    }
    return @ceil(x);
}

pub inline fn truncF32ToI32S(x: f32) VmError!i32 {
    if (std.math.isNan(x)) return error.InvalidConversionToInteger;
    const t = @trunc(x);
    if (t < -2147483648.0 or t >= 2147483648.0) return error.IntegerOverflow;
    return @intFromFloat(t);
}

pub inline fn truncF32ToI32U(x: f32) VmError!u32 {
    if (std.math.isNan(x)) return error.InvalidConversionToInteger;
    const t = @trunc(x);
    if (t < 0.0 or t >= 4294967296.0) return error.IntegerOverflow;
    return @intFromFloat(t);
}

pub inline fn truncF64ToI32S(x: f64) VmError!i32 {
    if (std.math.isNan(x)) return error.InvalidConversionToInteger;
    const t = @trunc(x);
    if (t < -2147483648.0 or t > 2147483647.0) return error.IntegerOverflow;
    return @intFromFloat(t);
}

pub inline fn truncF64ToI32U(x: f64) VmError!u32 {
    if (std.math.isNan(x)) return error.InvalidConversionToInteger;
    const t = @trunc(x);
    if (t < 0.0 or t > 4294967295.0) return error.IntegerOverflow;
    return @intFromFloat(t);
}

pub inline fn truncF32ToI64S(x: f32) VmError!i64 {
    if (std.math.isNan(x)) return error.InvalidConversionToInteger;
    const t = @trunc(x);
    if (t < -9223372036854775808.0 or t >= 9223372036854775808.0) return error.IntegerOverflow;
    return @intFromFloat(t);
}

pub inline fn truncF32ToI64U(x: f32) VmError!u64 {
    if (std.math.isNan(x)) return error.InvalidConversionToInteger;
    const t = @trunc(x);
    if (t < 0.0 or t >= 18446744073709551616.0) return error.IntegerOverflow;
    return @intFromFloat(t);
}

pub inline fn truncF64ToI64S(x: f64) VmError!i64 {
    if (std.math.isNan(x)) return error.InvalidConversionToInteger;
    const t = @trunc(x);
    if (t < -9223372036854775808.0 or t >= 9223372036854775808.0) return error.IntegerOverflow;
    return @intFromFloat(t);
}

pub inline fn truncF64ToI64U(x: f64) VmError!u64 {
    if (std.math.isNan(x)) return error.InvalidConversionToInteger;
    const t = @trunc(x);
    if (t < 0.0 or t >= 18446744073709551616.0) return error.IntegerOverflow;
    return @intFromFloat(t);
}

pub inline fn divS32(a: i32, b: i32) VmError!i32 {
    if (b == 0) return error.IntegerDivideByZero;
    if (a == std.math.minInt(i32) and b == -1) return error.IntegerOverflow;
    return @divTrunc(a, b);
}

pub inline fn remS32(a: i32, b: i32) VmError!i32 {
    if (b == 0) return error.IntegerDivideByZero;
    if (a == std.math.minInt(i32) and b == -1) return 0;
    return @rem(a, b);
}

pub inline fn divS64(a: i64, b: i64) VmError!i64 {
    if (b == 0) return error.IntegerDivideByZero;
    if (a == std.math.minInt(i64) and b == -1) return error.IntegerOverflow;
    return @divTrunc(a, b);
}

pub inline fn remS64(a: i64, b: i64) VmError!i64 {
    if (b == 0) return error.IntegerDivideByZero;
    if (a == std.math.minInt(i64) and b == -1) return 0;
    return @rem(a, b);
}

inline fn signed(v: anytype) std.meta.Int(.signed, @bitSizeOf(@TypeOf(v))) {
    return @bitCast(v);
}

pub inline fn compare(comptime w: W, comptime T: type, a: T, b: T) bool {
    return switch (w) {
        .i32_eq, .i64_eq, .f32_eq, .f64_eq => a == b,
        .i32_ne, .i64_ne, .f32_ne, .f64_ne => a != b,
        .i32_lt_u, .i64_lt_u, .f32_lt, .f64_lt => a < b,
        .i32_gt_u, .i64_gt_u, .f32_gt, .f64_gt => a > b,
        .i32_le_u, .i64_le_u, .f32_le, .f64_le => a <= b,
        .i32_ge_u, .i64_ge_u, .f32_ge, .f64_ge => a >= b,
        .i32_lt_s, .i64_lt_s => signed(a) < signed(b),
        .i32_gt_s, .i64_gt_s => signed(a) > signed(b),
        .i32_le_s, .i64_le_s => signed(a) <= signed(b),
        .i32_ge_s, .i64_ge_s => signed(a) >= signed(b),
        else => comptime unreachable,
    };
}

pub inline fn binary(comptime w: W, comptime T: type, a: T, b: T) VmError!T {
    return switch (w) {
        .i32_add, .i64_add => a +% b,
        .i32_sub, .i64_sub => a -% b,
        .i32_mul, .i64_mul => a *% b,
        .i32_div_s => @bitCast(try divS32(signed(a), signed(b))),
        .i64_div_s => @bitCast(try divS64(signed(a), signed(b))),
        .i32_rem_s => @bitCast(try remS32(signed(a), signed(b))),
        .i64_rem_s => @bitCast(try remS64(signed(a), signed(b))),
        .i32_div_u, .i64_div_u => if (b == 0) error.IntegerDivideByZero else a / b,
        .i32_rem_u, .i64_rem_u => if (b == 0) error.IntegerDivideByZero else a % b,
        .i32_and, .i64_and => a & b,
        .i32_or, .i64_or => a | b,
        .i32_xor, .i64_xor => a ^ b,
        .i32_shl, .i64_shl => a << @truncate(b),
        .i32_shr_s, .i64_shr_s => @bitCast(signed(a) >> @truncate(b)),
        .i32_shr_u, .i64_shr_u => a >> @truncate(b),
        .i32_rotl, .i64_rotl => std.math.rotl(T, a, b % @bitSizeOf(T)),
        .i32_rotr, .i64_rotr => std.math.rotr(T, a, b % @bitSizeOf(T)),
        .f32_add, .f64_add => a + b,
        .f32_sub, .f64_sub => a - b,
        .f32_mul, .f64_mul => a * b,
        .f32_div, .f64_div => a / b,
        .f32_min, .f64_min => floatMin(T, a, b),
        .f32_max, .f64_max => floatMax(T, a, b),
        .f32_copysign, .f64_copysign => floatCopysign(T, a, b),
        else => comptime unreachable,
    };
}

pub inline fn unary(comptime w: W, comptime In: type, comptime Out: type, v: In) VmError!Out {
    return switch (w) {
        .i32_eqz, .i64_eqz => @intFromBool(v == 0),
        .i32_clz, .i64_clz => @clz(v),
        .i32_ctz, .i64_ctz => @ctz(v),
        .i32_popcnt, .i64_popcnt => @popCount(v),
        .f32_abs, .f64_abs => @abs(v),
        .f32_neg, .f64_neg => -v,
        .f32_ceil, .f64_ceil => @ceil(v),
        .f32_floor, .f64_floor => @floor(v),
        .f32_trunc, .f64_trunc => @trunc(v),
        .f32_nearest, .f64_nearest => floatNearest(In, v),
        .f32_sqrt, .f64_sqrt => @sqrt(v),
        .i32_wrap_i64 => @truncate(v),
        .i32_trunc_f32_s => @bitCast(try truncF32ToI32S(v)),
        .i32_trunc_f32_u => try truncF32ToI32U(v),
        .i32_trunc_f64_s => @bitCast(try truncF64ToI32S(v)),
        .i32_trunc_f64_u => try truncF64ToI32U(v),
        .i64_trunc_f32_s => @bitCast(try truncF32ToI64S(v)),
        .i64_trunc_f32_u => try truncF32ToI64U(v),
        .i64_trunc_f64_s => @bitCast(try truncF64ToI64S(v)),
        .i64_trunc_f64_u => try truncF64ToI64U(v),
        .i64_extend_i32_s => @bitCast(@as(i64, signed(v))),
        .i64_extend_i32_u => v,
        .f32_convert_i32_s, .f32_convert_i64_s, .f64_convert_i32_s, .f64_convert_i64_s => @floatFromInt(signed(v)),
        .f32_convert_i32_u, .f32_convert_i64_u, .f64_convert_i32_u, .f64_convert_i64_u => @floatFromInt(v),
        .f32_demote_f64, .f64_promote_f32 => @floatCast(v),
        .i32_reinterpret_f32, .i64_reinterpret_f64, .f32_reinterpret_i32, .f64_reinterpret_i64 => @bitCast(v),
        .i32_extend8_s, .i64_extend8_s => signExtend(i8, v),
        .i32_extend16_s, .i64_extend16_s => signExtend(i16, v),
        .i64_extend32_s => signExtend(i32, v),
        else => comptime unreachable,
    };
}

inline fn signExtend(comptime Narrow: type, v: anytype) @TypeOf(v) {
    const low: Narrow = @truncate(signed(v));
    return @bitCast(@as(std.meta.Int(.signed, @bitSizeOf(@TypeOf(v))), low));
}
