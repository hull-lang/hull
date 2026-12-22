//! SIMD128 (`0xFD`) opcodes that the auto-vectorizer emits, and the scalar-to-vector opcode map.
//! Each mapped pair has the same per-lane IEEE-754 or wrapping integer result.
//! Pure Layer 1: imports ONLY `std` and `wasm_enc.zig`.

const std = @import("std");
const enc = @import("wasm_enc.zig");

const FuncBuilder = enc.FuncBuilder;

/// The tag value is the LEB128 sub-opcode after the 0xFD prefix.
pub const Simd = enum(u8) {
    v128_load = 0x00,
    v128_store = 0x0B,
    i32x4_splat = 0x11,
    f32x4_splat = 0x13,
    f32x4_eq = 0x41,
    f32x4_ne = 0x42,
    f32x4_lt = 0x43,
    f32x4_gt = 0x44,
    f32x4_le = 0x45,
    f32x4_ge = 0x46,
    v128_and = 0x4E,
    v128_or = 0x50,
    v128_xor = 0x51,
    v128_bitselect = 0x52,
    f32x4_ceil = 0x67,
    f32x4_floor = 0x68,
    f32x4_trunc = 0x69,
    f32x4_nearest = 0x6A,
    i32x4_abs = 0xA0,
    i32x4_shl = 0xAB,
    i32x4_shr_s = 0xAC,
    i32x4_shr_u = 0xAD,
    i32x4_add = 0xAE,
    i32x4_sub = 0xB1,
    i32x4_mul = 0xB5,
    i32x4_min_s = 0xB6,
    i32x4_min_u = 0xB7,
    i32x4_max_s = 0xB8,
    i32x4_max_u = 0xB9,
    f32x4_abs = 0xE0,
    f32x4_neg = 0xE1,
    f32x4_sqrt = 0xE3,
    f32x4_add = 0xE4,
    f32x4_sub = 0xE5,
    f32x4_mul = 0xE6,
    f32x4_div = 0xE7,
    f32x4_min = 0xE8,
    f32x4_max = 0xE9,
    f32x4_convert_i32x4_s = 0xFA,
    f32x4_convert_i32x4_u = 0xFB,

    /// The count of these is a scalar `i32`, taken modulo 32 as in the scalar opcodes.
    pub fn isShift(self: Simd) bool {
        return self == .i32x4_shl or self == .i32x4_shr_s or self == .i32x4_shr_u;
    }
};

pub fn emit(fb: *FuncBuilder, s: Simd) !void {
    fb.has_last_set = false;
    try fb.code.append(fb.gpa, 0xFD);
    try enc.writeUleb128(fb.gpa, &fb.code, @intFromEnum(s));
}

pub fn f32CmpFromScalar(op: u8) ?Simd {
    return switch (op) {
        0x5B => .f32x4_eq,
        0x5C => .f32x4_ne,
        0x5D => .f32x4_lt,
        0x5E => .f32x4_gt,
        0x5F => .f32x4_le,
        0x60 => .f32x4_ge,
        else => null,
    };
}

/// The lane-wise equal of a scalar opcode, or null if a lane could trap or has no equal.
pub fn fromScalar(op: u8) ?Simd {
    return switch (op) {
        0x6A => .i32x4_add,
        0x6B => .i32x4_sub,
        0x6C => .i32x4_mul,
        0x71 => .v128_and,
        0x72 => .v128_or,
        0x73 => .v128_xor,
        0x74 => .i32x4_shl,
        0x75 => .i32x4_shr_s,
        0x76 => .i32x4_shr_u,
        0x8B => .f32x4_abs,
        0x8C => .f32x4_neg,
        0x8D => .f32x4_ceil,
        0x8E => .f32x4_floor,
        0x8F => .f32x4_trunc,
        0x90 => .f32x4_nearest,
        0x91 => .f32x4_sqrt,
        0x92 => .f32x4_add,
        0x93 => .f32x4_sub,
        0x94 => .f32x4_mul,
        0x95 => .f32x4_div,
        0x96 => .f32x4_min,
        0x97 => .f32x4_max,
        0xB2 => .f32x4_convert_i32x4_s,
        0xB3 => .f32x4_convert_i32x4_u,
        else => null,
    };
}

pub const ScalarSig = struct { args: u2, out: enc.ValType };

/// Signature of the non-trapping scalar opcodes over `i32` and `f32`, else null.
pub fn scalarSig(op: u8) ?ScalarSig {
    return switch (op) {
        0x45, 0x67...0x69, 0xBC => .{ .args = 1, .out = .i32 },
        0x46...0x4F, 0x5B...0x60, 0x6A...0x6C, 0x71...0x78 => .{ .args = 2, .out = .i32 },
        0x8B...0x91, 0xB2, 0xB3, 0xBE => .{ .args = 1, .out = .f32 },
        0x92...0x98 => .{ .args = 2, .out = .f32 },
        else => null,
    };
}
