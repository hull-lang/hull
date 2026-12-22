//! WebAssembly 2.0 SIMD128 (`0xFD`) handlers over native Zig `@Vector`, which lowers
//! to NEON / SSE in release builds.

const std = @import("std");
const ir = @import("ir.zig");
const eng = @import("engine.zig");
const math = @import("exec_math.zig");

const S = ir.S;
const V16u8 = @Vector(16, u8);
const V8u16 = @Vector(8, u16);
const V4u32 = @Vector(4, u32);
const V4f32 = @Vector(4, f32);

/// All-ones lanes where `mask` is set.
inline fn lanes(comptime V: type, mask: @Vector(@typeInfo(V).vector.len, bool)) V16u8 {
    const ones: V = @splat(std.math.maxInt(@typeInfo(V).vector.child));
    return @bitCast(@select(@typeInfo(V).vector.child, mask, ones, @as(V, @splat(0))));
}

/// One bit per lane, taken from the lane's sign bit.
inline fn signBits(comptime V: type, v: V16u8) u32 {
    const info = @typeInfo(V).vector;
    const top: V = @splat(@as(info.child, 1) << (@bitSizeOf(info.child) - 1));
    const bits: std.meta.Int(.unsigned, info.len) = @bitCast((@as(V, @bitCast(v)) & top) != @as(V, @splat(0)));
    return bits;
}

inline fn unaryOp(comptime s: S, comptime In: type, comptime Out: type, v: In, lane: u8) Out {
    return switch (s) {
        .i8x16_splat => @splat(@as(u8, @truncate(v))),
        .i16x8_splat => @bitCast(@as(V8u16, @splat(@as(u16, @truncate(v))))),
        .i32x4_splat => @bitCast(@as(V4u32, @splat(v))),
        .f32x4_splat => @bitCast(@as(V4f32, @splat(v))),
        .f32x4_extract_lane => @as([4]f32, @bitCast(v))[lane & 3],
        .v128_not => ~v,
        .v128_any_true => @intFromBool(@reduce(.Or, v) != 0),
        .i8x16_bitmask => signBits(V16u8, v),
        .i16x8_bitmask => signBits(V8u16, v),
        .i32x4_bitmask => signBits(V4u32, v),
        else => comptime unreachable,
    };
}

inline fn binaryOp(comptime s: S, a: V16u8, b: V16u8) V16u8 {
    const fa: V4f32 = @bitCast(a);
    const fb: V4f32 = @bitCast(b);
    return switch (s) {
        .i8x16_eq => lanes(V16u8, a == b),
        .i16x8_le_u => lanes(V8u16, @as(V8u16, @bitCast(a)) <= @as(V8u16, @bitCast(b))),
        .i32x4_eq => lanes(V4u32, @as(V4u32, @bitCast(a)) == @as(V4u32, @bitCast(b))),
        .f32x4_le => lanes(V4u32, fa <= fb),
        .v128_and => a & b,
        .v128_or => a | b,
        .v128_xor => a ^ b,
        .f32x4_add => @bitCast(fa + fb),
        .f32x4_sub => @bitCast(fa - fb),
        .f32x4_mul => @bitCast(fa * fb),
        .f32x4_min => @bitCast(math.vectorMin(fa, fb)),
        .f32x4_max => @bitCast(math.vectorMax(fa, fb)),
        .f32x4_pmin => @bitCast(@select(f32, fb < fa, fb, fa)),
        .f32x4_pmax => @bitCast(@select(f32, fa < fb, fb, fa)),
        else => comptime unreachable,
    };
}

pub fn simd(comptime s: S) eng.Handler {
    const sig = comptime ir.simdSig(s);
    const In = eng.NativeOf(sig.in);
    const Out = eng.NativeOf(sig.out);
    return struct {
        fn h(ip: eng.Ip, fp: eng.Fp, mem: [*]u8, len: usize, m: *eng.Machine, table: eng.Table) eng.Exit {
            const lhs = eng.get(In, fp, ip[0].b);
            const out: Out = if (sig.n == 2)
                binaryOp(s, lhs, eng.get(In, fp, ip[0].c))
            else
                unaryOp(s, In, Out, lhs, @truncate(ip[0].x.u64));
            eng.set(Out, fp, ip[0].a, out);
            return eng.next(ip + 1, fp, mem, len, m, table);
        }
    }.h;
}
