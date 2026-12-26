//! Pure Layer 1 Rust math-helper catalog & type/call lowering for `@shared fn` -> Rust.
//! Emits only the tiny inline `#[inline] fn _hull_*` helpers actually referenced by a module,
//! matching Wasm32 IEEE-754 semantics (`round_ties_even`, unfused `fma`, NaN-propagating
//! `min`/`max`/`clamp`, and polymorphic `i32`/`u32`/`f32` dispatch).
//! Pure Layer 1: imports ONLY `std` and `rust_layout.zig` (ZERO `hull_sys`).

const std = @import("std");
const rust_layout = @import("rust_layout.zig");

const Oom = std.mem.Allocator.Error;

pub const ExprType = enum(u8) {
    unknown, int_lit, f32_t, i32_t, u32_t, bool_t, vec2_t, vec3_t, vec4_t, mat4_t,
};

pub const ExprOut = struct {
    text: []const u8,
    prec: u8,
    ty: ExprType = .unknown,
};

pub const HelperId = enum(u6) {
    sin, cos, tan, asin, acos, atan, atan2, sinh, cosh, tanh,
    sqrt, abs, floor, ceil, round, trunc, min, max, clamp,
    exp, exp2, log, log2, pow, mix, smoothstep, step,
    dot, cross, length, distance, normalize, reflect, fract, sign, fma, saturate, inverse_sqrt, radians, degrees,
    hash_u32, rand_f32, f32_to_f16, f16_to_f32,
};
pub const HelperSet = std.EnumSet(HelperId);

pub fn mapRustType(name: []const u8) ?[]const u8 {
    if (std.mem.eql(u8, name, "f32")) return "f32";
    if (std.mem.eql(u8, name, "i32")) return "i32";
    if (std.mem.eql(u8, name, "u32")) return "u32";
    if (std.mem.eql(u8, name, "bool")) return "bool";
    if (std.mem.eql(u8, name, "Vec2")) return "[f32; 2]";
    if (std.mem.eql(u8, name, "Vec3")) return "[f32; 3]";
    if (std.mem.eql(u8, name, "Vec4") or std.mem.eql(u8, name, "Quat")) return "[f32; 4]";
    if (std.mem.eql(u8, name, "Mat4")) return "[[f32; 4]; 4]";
    return null;
}

pub fn parseExprType(name: []const u8) ExprType {
    if (std.mem.eql(u8, name, "f32")) return .f32_t;
    if (std.mem.eql(u8, name, "i32")) return .i32_t;
    if (std.mem.eql(u8, name, "u32")) return .u32_t;
    if (std.mem.eql(u8, name, "bool")) return .bool_t;
    if (std.mem.eql(u8, name, "Vec2")) return .vec2_t;
    if (std.mem.eql(u8, name, "Vec3")) return .vec3_t;
    if (std.mem.eql(u8, name, "Vec4") or std.mem.eql(u8, name, "Quat")) return .vec4_t;
    if (std.mem.eql(u8, name, "Mat4")) return .mat4_t;
    return .unknown;
}

pub fn isIntType(t: ExprType) bool {
    return t == .i32_t or t == .u32_t;
}

pub fn isIntOrLit(t: ExprType) bool {
    return t == .i32_t or t == .u32_t or t == .int_lit;
}

pub fn rustIntName(t: ExprType) []const u8 {
    return if (t == .u32_t) "u32" else "i32";
}

pub fn resolveIntOpType(a: ExprType, b: ExprType, expected: ?ExprType) ?ExprType {
    if (a == .f32_t or b == .f32_t) return null;
    if (a == .i32_t or a == .u32_t) return a;
    if (b == .i32_t or b == .u32_t) return b;
    if (a == .int_lit and b == .int_lit) {
        if (expected) |e| {
            if (isIntType(e)) return e;
        }
        return .i32_t;
    }
    return null;
}

pub fn cleanNumber(arena: std.mem.Allocator, raw: []const u8) Oom![]const u8 {
    if (std.mem.indexOfScalar(u8, raw, '_') == null) return raw;
    var buf: std.ArrayList(u8) = .empty;
    for (raw) |c| {
        if (c != '_') try buf.append(arena, c);
    }
    return buf.items;
}

pub fn isFloatNumber(num: []const u8) bool {
    if (num.len >= 2 and num[0] == '0' and
        (num[1] == 'x' or num[1] == 'X' or num[1] == 'b' or num[1] == 'B'))
    {
        return false;
    }
    return std.mem.indexOfAny(u8, num, ".eE") != null;
}

pub fn parseIntValue(num: []const u8) ?u64 {
    if (num.len >= 2 and num[0] == '0' and (num[1] == 'x' or num[1] == 'X')) {
        return std.fmt.parseInt(u64, num[2..], 16) catch null;
    }
    if (num.len >= 2 and num[0] == '0' and (num[1] == 'b' or num[1] == 'B')) {
        return std.fmt.parseInt(u64, num[2..], 2) catch null;
    }
    return std.fmt.parseInt(u64, num, 10) catch null;
}

pub fn lookupHelper(name: []const u8) ?HelperId {
    const map = .{
        .{ "sin", HelperId.sin }, .{ "cos", HelperId.cos }, .{ "tan", HelperId.tan },
        .{ "asin", HelperId.asin }, .{ "acos", HelperId.acos }, .{ "atan", HelperId.atan },
        .{ "atan2", HelperId.atan2 }, .{ "sinh", HelperId.sinh }, .{ "cosh", HelperId.cosh },
        .{ "tanh", HelperId.tanh }, .{ "sqrt", HelperId.sqrt }, .{ "abs", HelperId.abs },
        .{ "floor", HelperId.floor }, .{ "ceil", HelperId.ceil }, .{ "round", HelperId.round },
        .{ "trunc", HelperId.trunc }, .{ "min", HelperId.min }, .{ "max", HelperId.max },
        .{ "clamp", HelperId.clamp }, .{ "exp", HelperId.exp }, .{ "exp2", HelperId.exp2 },
        .{ "log", HelperId.log }, .{ "log2", HelperId.log2 }, .{ "pow", HelperId.pow },
        .{ "mix", HelperId.mix }, .{ "smoothstep", HelperId.smoothstep }, .{ "step", HelperId.step },
        .{ "dot", HelperId.dot }, .{ "cross", HelperId.cross }, .{ "length", HelperId.length },
        .{ "distance", HelperId.distance }, .{ "normalize", HelperId.normalize }, .{ "reflect", HelperId.reflect },
        .{ "fract", HelperId.fract }, .{ "sign", HelperId.sign }, .{ "fma", HelperId.fma },
        .{ "saturate", HelperId.saturate }, .{ "inverseSqrt", HelperId.inverse_sqrt },
        .{ "radians", HelperId.radians }, .{ "degrees", HelperId.degrees },
        .{ "hash_u32", HelperId.hash_u32 }, .{ "rand_f32", HelperId.rand_f32 },
        .{ "f32_to_f16", HelperId.f32_to_f16 }, .{ "f16_to_f32", HelperId.f16_to_f32 },
    };
    inline for (map) |e| {
        if (std.mem.eql(u8, name, e[0])) return e[1];
    }
    return null;
}

pub fn helperFnName(id: HelperId) []const u8 {
    return switch (id) {
        .sin => "_hull_sin", .cos => "_hull_cos", .tan => "_hull_tan",
        .asin => "_hull_asin", .acos => "_hull_acos", .atan => "_hull_atan", .atan2 => "_hull_atan2",
        .sinh => "_hull_sinh", .cosh => "_hull_cosh", .tanh => "_hull_tanh",
        .sqrt => "_hull_sqrt", .abs => "_hull_abs", .floor => "_hull_floor",
        .ceil => "_hull_ceil", .round => "_hull_round", .trunc => "_hull_trunc",
        .min => "_hull_min", .max => "_hull_max", .clamp => "_hull_clamp",
        .exp => "_hull_exp", .exp2 => "_hull_exp2", .log => "_hull_log", .log2 => "_hull_log2",
        .pow => "_hull_pow", .mix => "_hull_mix", .smoothstep => "_hull_smoothstep", .step => "_hull_step",
        .dot => "_hull_dot", .cross => "_hull_cross", .length => "_hull_length",
        .distance => "_hull_distance", .normalize => "_hull_normalize", .reflect => "_hull_reflect",
        .fract => "_hull_fract", .sign => "_hull_sign", .fma => "_hull_fma",
        .saturate => "_hull_saturate", .inverse_sqrt => "_hull_inverse_sqrt",
        .radians => "_hull_radians", .degrees => "_hull_degrees",
        .hash_u32 => "_hull_hash_u32", .rand_f32 => "_hull_rand_f32",
        .f32_to_f16 => "_hull_f32_to_f16", .f16_to_f32 => "_hull_f16_to_f32",
    };
}

fn helperDef(id: HelperId) []const u8 {
    return switch (id) {
        .sin => "#[inline] fn _hull_sin(x: f32) -> f32 { x.sin() }\n",
        .cos => "#[inline] fn _hull_cos(x: f32) -> f32 { x.cos() }\n",
        .tan => "#[inline] fn _hull_tan(x: f32) -> f32 { x.tan() }\n",
        .asin => "#[inline] fn _hull_asin(x: f32) -> f32 { x.asin() }\n",
        .acos => "#[inline] fn _hull_acos(x: f32) -> f32 { x.acos() }\n",
        .atan => "#[inline] fn _hull_atan(x: f32) -> f32 { x.atan() }\n",
        .atan2 => "#[inline] fn _hull_atan2(y: f32, x: f32) -> f32 { y.atan2(x) }\n",
        .sinh => "#[inline] fn _hull_sinh(x: f32) -> f32 { x.sinh() }\n",
        .cosh => "#[inline] fn _hull_cosh(x: f32) -> f32 { x.cosh() }\n",
        .tanh => "#[inline] fn _hull_tanh(x: f32) -> f32 { x.tanh() }\n",
        .sqrt => "#[inline] fn _hull_sqrt(x: f32) -> f32 { x.sqrt() }\n",
        .abs => "#[inline] fn _hull_abs(x: f32) -> f32 { x.abs() }\n",
        .floor => "#[inline] fn _hull_floor(x: f32) -> f32 { x.floor() }\n",
        .ceil => "#[inline] fn _hull_ceil(x: f32) -> f32 { x.ceil() }\n",
        .round => "#[inline] fn _hull_round(x: f32) -> f32 { x.round_ties_even() }\n",
        .trunc => "#[inline] fn _hull_trunc(x: f32) -> f32 { x.trunc() }\n",
        .min => "#[inline] fn _hull_min(a: f32, b: f32) -> f32 { if a.is_nan() || b.is_nan() { f32::NAN } else if a < b { a } else if b < a { b } else if a.is_sign_negative() { a } else { b } }\n",
        .max => "#[inline] fn _hull_max(a: f32, b: f32) -> f32 { if a.is_nan() || b.is_nan() { f32::NAN } else if a > b { a } else if b > a { b } else if a.is_sign_positive() { a } else { b } }\n",
        .clamp => "#[inline] fn _hull_clamp(x: f32, lo: f32, hi: f32) -> f32 { let a = if x.is_nan() || lo.is_nan() { f32::NAN } else if x > lo { x } else if lo > x { lo } else if x.is_sign_positive() { x } else { lo }; if a.is_nan() || hi.is_nan() { f32::NAN } else if a < hi { a } else if hi < a { hi } else if a.is_sign_negative() { a } else { hi } }\n",
        .exp => "#[inline] fn _hull_exp(x: f32) -> f32 { x.exp() }\n",
        .exp2 => "#[inline] fn _hull_exp2(x: f32) -> f32 { x.exp2() }\n",
        .log => "#[inline] fn _hull_log(x: f32) -> f32 { x.ln() }\n",
        .log2 => "#[inline] fn _hull_log2(x: f32) -> f32 { x.log2() }\n",
        .pow => "#[inline] fn _hull_pow(x: f32, y: f32) -> f32 { x.powf(y) }\n",
        .mix => "#[inline] fn _hull_mix(a: f32, b: f32, t: f32) -> f32 { a + (b - a) * t }\n",
        .smoothstep => "#[inline] fn _hull_smoothstep(e0: f32, e1: f32, x: f32) -> f32 { let raw = (x - e0) / (e1 - e0); let t = if raw.is_nan() { f32::NAN } else if raw < 0.0 { 0.0 } else if raw > 1.0 { 1.0 } else { raw }; t * t * (3.0 - 2.0 * t) }\n",
        .step => "#[inline] fn _hull_step(edge: f32, x: f32) -> f32 { if x < edge { 0.0 } else { 1.0 } }\n",
        .dot => "#[inline] fn _hull_dot<const N: usize>(a: [f32; N], b: [f32; N]) -> f32 { let mut s = 0.0_f32; let mut i = 0; while i < N { s += a[i] * b[i]; i += 1; } s }\n",
        .cross => "#[inline] fn _hull_cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] { [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]] }\n",
        .length => "#[inline] fn _hull_length<const N: usize>(v: [f32; N]) -> f32 { let mut s = 0.0_f32; let mut i = 0; while i < N { s += v[i] * v[i]; i += 1; } s.sqrt() }\n",
        .distance => "#[inline] fn _hull_distance<const N: usize>(a: [f32; N], b: [f32; N]) -> f32 { let mut s = 0.0_f32; let mut i = 0; while i < N { let d = a[i] - b[i]; s += d * d; i += 1; } s.sqrt() }\n",
        .normalize => "#[inline] fn _hull_normalize<const N: usize>(v: [f32; N]) -> [f32; N] { let mut s = 0.0_f32; let mut i = 0; while i < N { s += v[i] * v[i]; i += 1; } let l = s.sqrt(); let mut o = [0.0_f32; N]; let mut j = 0; while j < N { o[j] = v[j] / l; j += 1; } o }\n",
        .reflect => "#[inline] fn _hull_reflect<const N: usize>(e1: [f32; N], e2: [f32; N]) -> [f32; N] { let mut d = 0.0_f32; let mut i = 0; while i < N { d += e1[i] * e2[i]; i += 1; } let mut o = [0.0_f32; N]; let mut j = 0; while j < N { o[j] = e1[j] - 2.0 * d * e2[j]; j += 1; } o }\n",
        .fract => "#[inline] fn _hull_fract(x: f32) -> f32 { x - x.floor() }\n",
        .sign => "#[inline] fn _hull_sign(x: f32) -> f32 { if x > 0.0 { 1.0 } else if x < 0.0 { -1.0 } else { 0.0 } }\n",
        .fma => "#[inline] fn _hull_fma(a: f32, b: f32, c: f32) -> f32 { (a * b) + c }\n",
        .saturate => "#[inline] fn _hull_saturate(x: f32) -> f32 { if x.is_nan() { f32::NAN } else if x < 0.0 { 0.0 } else if x > 1.0 { 1.0 } else { x } }\n",
        .inverse_sqrt => "#[inline] fn _hull_inverse_sqrt(x: f32) -> f32 { 1.0 / x.sqrt() }\n",
        .radians => "#[inline] fn _hull_radians(x: f32) -> f32 { x.to_radians() }\n",
        .degrees => "#[inline] fn _hull_degrees(x: f32) -> f32 { x.to_degrees() }\n",
        .hash_u32 => "#[inline] fn _hull_hash_u32(x: u32) -> u32 { let s = x.wrapping_mul(747796405).wrapping_add(2891336453); let w = ((s >> ((s >> 28) + 4)) ^ s).wrapping_mul(277803737); (w >> 22) ^ w }\n",
        .rand_f32 => "#[inline] fn _hull_rand_f32(seed: u32) -> f32 { ((_hull_hash_u32(seed) >> 8) as f32) * (1.0 / 16777216.0) }\n",
        .f32_to_f16 => "#[inline] fn _hull_f32_to_f16(x: f32) -> u32 { let b = x.to_bits(); let s = (b >> 16) & 0x8000; let e = (b >> 23) & 0xFF; let m = b & 0x007F_FFFF; if e == 0xFF { return if m == 0 { s | 0x7C00 } else { s | 0x7E00 | (m >> 13) }; } if e > 142 { return s | 0x7C00; } if e < 113 { if e < 102 { return s; } let full = m | 0x0080_0000; let sh = 126 - e; let mid = 1u32 << (sh - 1); let rm = full & ((1u32 << sh) - 1); let mut q = full >> sh; if rm > mid || (rm == mid && (q & 1) != 0) { q += 1; } return s | q; } let mut raw = ((e - 112) << 10) | (m >> 13); let rm = m & 0x1FFF; if rm > 0x1000 || (rm == 0x1000 && (raw & 1) != 0) { raw += 1; } s | raw }\n",
        .f16_to_f32 => "#[inline] fn _hull_f16_to_f32(h: u32) -> f32 { let b = h & 0xFFFF; let s = (b & 0x8000) << 16; let e = (b >> 10) & 0x1F; let m = b & 0x03FF; if e == 0 { if m == 0 { return f32::from_bits(s); } let v = (m as f32) * 5.9604644775390625e-8; return f32::from_bits(s | v.to_bits()); } if e == 31 { return if m == 0 { f32::from_bits(s | 0x7F80_0000) } else { f32::from_bits(s | 0x7FC0_0000 | (m << 13)) }; } f32::from_bits(s | ((e + 112) << 23) | (m << 13)) }\n",
    };
}

pub fn emitUsedHelpers(gpa: std.mem.Allocator, out: *std.ArrayList(u8), used: HelperSet) Oom!void {
    if (used.count() == 0) return;
    try out.append(gpa, '\n');
    inline for (std.meta.fields(HelperId)) |f| {
        const id: HelperId = @enumFromInt(f.value);
        if (used.contains(id)) try out.appendSlice(gpa, helperDef(id));
    }
}

fn lowerPolyMath(arena: std.mem.Allocator, name: []const u8, args: []const ExprOut, expected: ?ExprType) Oom!?ExprOut {
    if (std.mem.eql(u8, name, "abs") and args.len == 1) {
        if (args[0].ty == .i32_t) {
            return .{ .text = try std.fmt.allocPrint(arena, "({s}).wrapping_abs()", .{args[0].text}), .prec = 20, .ty = .i32_t };
        }
        if (args[0].ty == .int_lit) {
            if (expected == .u32_t) {
                return .{ .text = try std.fmt.allocPrint(arena, "(({s}) as u32)", .{args[0].text}), .prec = 20, .ty = .u32_t };
            }
            return .{ .text = try std.fmt.allocPrint(arena, "(({s}) as i32).wrapping_abs()", .{args[0].text}), .prec = 20, .ty = .i32_t };
        }
        if (args[0].ty == .u32_t) {
            return .{ .text = try std.fmt.allocPrint(arena, "({s})", .{args[0].text}), .prec = 20, .ty = .u32_t };
        }
    }
    if ((std.mem.eql(u8, name, "min") or std.mem.eql(u8, name, "max")) and args.len == 2 and
        isIntOrLit(args[0].ty) and isIntOrLit(args[1].ty))
    {
        const it = resolveIntOpType(args[0].ty, args[1].ty, expected) orelse .i32_t;
        const op = if (name[1] == 'i') "min" else "max";
        const a0 = if ((args[0].ty == .int_lit and args[1].ty == .int_lit) or (isIntType(args[0].ty) and args[0].ty != it))
            try std.fmt.allocPrint(arena, "(({s}) as {s})", .{ args[0].text, rustIntName(it) })
        else
            args[0].text;
        const a1 = if (isIntType(args[1].ty) and args[1].ty != it)
            try std.fmt.allocPrint(arena, "(({s}) as {s})", .{ args[1].text, rustIntName(it) })
        else
            args[1].text;
        return .{ .text = try std.fmt.allocPrint(arena, "core::cmp::Ord::{s}({s}, {s})", .{ op, a0, a1 }), .prec = 20, .ty = it };
    }
    if (std.mem.eql(u8, name, "clamp") and args.len == 3 and
        isIntOrLit(args[0].ty) and isIntOrLit(args[1].ty) and isIntOrLit(args[2].ty))
    {
        const it = resolveIntOpType(args[0].ty, args[1].ty, expected) orelse
            resolveIntOpType(args[0].ty, args[2].ty, expected) orelse .i32_t;
        const all_lit = args[0].ty == .int_lit and args[1].ty == .int_lit and args[2].ty == .int_lit;
        const a0 = if (all_lit or (isIntType(args[0].ty) and args[0].ty != it))
            try std.fmt.allocPrint(arena, "(({s}) as {s})", .{ args[0].text, rustIntName(it) })
        else
            args[0].text;
        const a1 = if (isIntType(args[1].ty) and args[1].ty != it)
            try std.fmt.allocPrint(arena, "(({s}) as {s})", .{ args[1].text, rustIntName(it) })
        else
            args[1].text;
        const a2 = if (isIntType(args[2].ty) and args[2].ty != it)
            try std.fmt.allocPrint(arena, "(({s}) as {s})", .{ args[2].text, rustIntName(it) })
        else
            args[2].text;
        return .{
            .text = try std.fmt.allocPrint(arena, "core::cmp::Ord::min(core::cmp::Ord::max({s}, {s}), {s})", .{ a0, a1, a2 }),
            .prec = 20,
            .ty = it,
        };
    }
    return null;
}

fn typedLiteral(arena: std.mem.Allocator, text: []const u8, ty: ExprType) Oom![]const u8 {
    const separator = if (std.ascii.isAlphanumeric(text[text.len - 1])) "_" else " as ";
    return std.fmt.allocPrint(arena, "({s}{s}{s})", .{ text, separator, rustIntName(ty) });
}

/// `wrapping_add` / `wrapping_sub` / `wrapping_mul` lower to the Rust integer methods.
fn lowerWrapping(arena: std.mem.Allocator, name: []const u8, args: []const ExprOut, expected: ?ExprType) Oom!?ExprOut {
    const Op = enum { wrapping_add, wrapping_mul, wrapping_sub };
    if (std.meta.stringToEnum(Op, name) == null or args.len != 2) return null;
    const it = resolveIntOpType(args[0].ty, args[1].ty, expected) orelse .i32_t;
    const receiver = if (args[0].ty == .int_lit)
        try typedLiteral(arena, args[0].text, it)
    else
        try std.fmt.allocPrint(arena, "({s})", .{args[0].text});
    return .{ .text = try std.fmt.allocPrint(arena, "{s}.{s}({s})", .{ receiver, name, args[1].text }), .prec = 20, .ty = it };
}

pub fn lowerCallExpr(
    arena: std.mem.Allocator,
    helpers: *HelperSet,
    fn_ret_types: *const std.StringHashMapUnmanaged(ExprType),
    name: []const u8,
    args: []const ExprOut,
    expected: ?ExprType,
) Oom!ExprOut {
    if (args.len == 1) {
        if (std.mem.eql(u8, name, "f32") or std.mem.eql(u8, name, "i32") or std.mem.eql(u8, name, "u32")) {
            return .{ .text = try std.fmt.allocPrint(arena, "(({s}) as {s})", .{ args[0].text, name }), .prec = 20, .ty = parseExprType(name) };
        }
        if (std.mem.eql(u8, name, "bitcast_u32")) {
            const txt = if (isIntOrLit(args[0].ty))
                try std.fmt.allocPrint(arena, "(({s}) as u32)", .{args[0].text})
            else
                try std.fmt.allocPrint(arena, "f32::to_bits({s})", .{args[0].text});
            return .{ .text = txt, .prec = 20, .ty = .u32_t };
        }
        if (std.mem.eql(u8, name, "bitcast_f32")) {
            const txt = if (args[0].ty == .f32_t)
                try std.fmt.allocPrint(arena, "({s})", .{args[0].text})
            else
                try std.fmt.allocPrint(arena, "f32::from_bits(({s}) as u32)", .{args[0].text});
            return .{ .text = txt, .prec = 20, .ty = .f32_t };
        }
        if (std.mem.eql(u8, name, "bool")) {
            const txt = if (args[0].ty == .f32_t)
                try std.fmt.allocPrint(arena, "(({s}) != 0.0)", .{args[0].text})
            else if (args[0].ty == .bool_t)
                try std.fmt.allocPrint(arena, "({s})", .{args[0].text})
            else
                try std.fmt.allocPrint(arena, "(({s}) != 0)", .{args[0].text});
            return .{ .text = txt, .prec = 20, .ty = .bool_t };
        }
    }
    if (std.mem.eql(u8, name, "Vec2") or std.mem.eql(u8, name, "Vec3") or
        std.mem.eql(u8, name, "Vec4") or std.mem.eql(u8, name, "Quat"))
    {
        const dim: usize = if (std.mem.eql(u8, name, "Vec2")) 2 else if (std.mem.eql(u8, name, "Vec3")) 3 else 4;
        if (args.len == 1) {
            return .{ .text = try std.fmt.allocPrint(arena, "[{s}; {d}]", .{ args[0].text, dim }), .prec = 20, .ty = parseExprType(name) };
        }
        var buf: std.ArrayList(u8) = .empty;
        try buf.append(arena, '[');
        for (args, 0..) |a, ai| {
            if (ai > 0) try buf.appendSlice(arena, ", ");
            try buf.appendSlice(arena, a.text);
        }
        try buf.append(arena, ']');
        return .{ .text = buf.items, .prec = 20, .ty = parseExprType(name) };
    }
    if (std.mem.eql(u8, name, "Mat4")) {
        var buf: std.ArrayList(u8) = .empty;
        try buf.append(arena, '[');
        if (args.len == 16) {
            for (0..4) |col| {
                if (col > 0) try buf.appendSlice(arena, ", ");
                try buf.print(arena, "[{s}, {s}, {s}, {s}]", .{ args[col * 4].text, args[col * 4 + 1].text, args[col * 4 + 2].text, args[col * 4 + 3].text });
            }
        } else {
            for (args, 0..) |a, ai| {
                if (ai > 0) try buf.appendSlice(arena, ", ");
                try buf.appendSlice(arena, a.text);
            }
        }
        try buf.append(arena, ']');
        return .{ .text = buf.items, .prec = 20, .ty = .mat4_t };
    }
    if (std.mem.eql(u8, name, "select") and args.len == 3) {
        return .{ .text = try std.fmt.allocPrint(arena, "(if {s} {{ {s} }} else {{ {s} }})", .{ args[2].text, args[1].text, args[0].text }), .prec = 20, .ty = args[0].ty };
    }
    if (try lowerPolyMath(arena, name, args, expected)) |poly| return poly;
    if (try lowerWrapping(arena, name, args, expected)) |wrapped| return wrapped;

    const hid_opt = lookupHelper(name);
    const callee: []const u8 = if (hid_opt) |hid| blk: {
        helpers.insert(hid);
        if (hid == .rand_f32) helpers.insert(.hash_u32);
        break :blk helperFnName(hid);
    } else try rust_layout.fmtRustIdent(arena, name);

    var buf: std.ArrayList(u8) = .empty;
    try buf.appendSlice(arena, callee);
    try buf.append(arena, '(');
    for (args, 0..) |a, ai| {
        if (ai > 0) try buf.appendSlice(arena, ", ");
        if (hid_opt == .hash_u32 or hid_opt == .rand_f32 or hid_opt == .f16_to_f32) {
            // Rust rejects unary `-` on a literal that the cast types as `u32`.
            const is_negative = a.ty == .int_lit and a.text[0] == '-';
            try buf.print(arena, "(({s}) as u32)", .{if (is_negative) try typedLiteral(arena, a.text, .i32_t) else a.text});
        } else if (hid_opt != null and a.ty == .int_lit) {
            try buf.print(arena, "(({s}) as f32)", .{a.text});
        } else {
            try buf.appendSlice(arena, a.text);
        }
    }
    try buf.append(arena, ')');
    const ret_ty: ExprType = if (hid_opt) |hid| switch (hid) {
        .cross => .vec3_t,
        .hash_u32, .f32_to_f16 => .u32_t,
        .normalize, .reflect => if (args.len > 0) args[0].ty else .unknown,
        else => .f32_t,
    } else fn_ret_types.get(name) orelse .unknown;
    return .{ .text = buf.items, .prec = 20, .ty = ret_ty };
}
