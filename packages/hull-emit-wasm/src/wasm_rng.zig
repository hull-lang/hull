//! Deterministic `hash_u32` / `rand_f32` helper bodies and the `hash_u32`, `rand_f32`,
//! and `wrapping_*` call compiler. The hash is PCG RXS-M-XS-32, and its constants are the
//! source for the Wasm32 and WGSL lowerings. `hull-emit-rust` holds the same formula, and
//! the cross-target parity tests compare the results.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const enc = @import("wasm_enc.zig");
const ext = @import("wasm_enc_ext.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const expr = @import("wasm_compile_expr.zig");
const lit_mod = @import("wasm_literal.zig");

const CompileError = ctx_mod.CompileError;
const ExprVal = lit_mod.ExprVal;
const FuncBuilder = enc.FuncBuilder;
const FuncCompiler = ctx_mod.FuncCompiler;

const LCG_MUL: u32 = 747796405;
const LCG_ADD: u32 = 2891336453;
const WORD_MUL: u32 = 277803737;
const RAND_SCALE: f32 = 1.0 / 16777216.0;

pub const WGSL_HASH_U32 = std.fmt.comptimePrint(
    \\
    \\fn _hull_hash_u32(x: u32) -> u32 {{
    \\  let s: u32 = x * {d}u + {d}u;
    \\  let w: u32 = ((s >> ((s >> 28u) + 4u)) ^ s) * {d}u;
    \\  return (w >> 22u) ^ w;
    \\}}
    \\
, .{ LCG_MUL, LCG_ADD, WORD_MUL });

/// `h >> 8` has 24 bits, so the conversion and the power-of-two scale are both exact.
pub const WGSL_RAND_F32 =
    \\
    \\fn _hull_rand_f32(seed: u32) -> f32 {
    \\  return f32(_hull_hash_u32(seed) >> 8u) * 5.9604644775390625e-8;
    \\}
    \\
;

pub fn hashU32(x: u32) u32 {
    const s = x *% LCG_MUL +% LCG_ADD;
    const w = ((s >> @intCast((s >> 28) + 4)) ^ s) *% WORD_MUL;
    return (w >> 22) ^ w;
}

pub fn randF32(seed: u32) f32 {
    return @as(f32, @floatFromInt(hashU32(seed) >> 8)) * RAND_SCALE;
}

fn i32Bits(fb: *FuncBuilder, bits: u32) !void {
    try fb.i32Const(@bitCast(bits));
}

pub fn emitHashBody(gpa: std.mem.Allocator) ![]u8 {
    var fb = FuncBuilder.init(gpa);
    defer fb.deinit();
    const x: u32 = 0;
    const tmp: u32 = 1;

    try fb.localGet(x);
    try i32Bits(&fb, LCG_MUL);
    try ext.i32Mul(&fb);
    try i32Bits(&fb, LCG_ADD);
    try fb.i32Add();
    try fb.localTee(tmp);
    try fb.localGet(tmp);
    try fb.i32Const(28);
    try fb.i32ShrU();
    try fb.i32Const(4);
    try fb.i32Add();
    try fb.i32ShrU();
    try fb.localGet(tmp);
    try ext.i32Xor(&fb);
    try i32Bits(&fb, WORD_MUL);
    try ext.i32Mul(&fb);
    try fb.localTee(tmp);
    try fb.i32Const(22);
    try fb.i32ShrU();
    try fb.localGet(tmp);
    try ext.i32Xor(&fb);
    return fb.finishBody(&.{.{ .count = 1, .val_type = .i32 }});
}

pub fn emitRandBody(gpa: std.mem.Allocator, hash_idx: u32) ![]u8 {
    var fb = FuncBuilder.init(gpa);
    defer fb.deinit();
    try fb.localGet(0);
    try ext.call(&fb, hash_idx);
    try fb.i32Const(8);
    try fb.i32ShrU();
    try ext.f32ConvertI32U(&fb);
    try fb.f32Const(RAND_SCALE);
    try fb.f32Mul();
    return fb.finishBody(&.{});
}

fn closeCall(fc: *FuncCompiler) CompileError!void {
    if (fc.peek() == .comma) fc.pos += 1;
    if (fc.peek() != .r_paren) return error.ArityMismatch;
    fc.pos += 1;
}

/// Compiles the arguments and the call of an RNG or wrapping builtin. The cursor is after `(`.
/// Returns null, with the cursor unchanged, for all other names.
pub fn compileCall(fc: *FuncCompiler, name: []const u8) CompileError!?ExprVal {
    const is_hash = std.mem.eql(u8, name, "hash_u32");
    if (is_hash or std.mem.eql(u8, name, "rand_f32")) {
        if (fc.peek() == .r_paren) return error.ArityMismatch;
        try expr.compileExprAs(fc, .u32_t);
        try closeCall(fc);
        const helper = if (is_hash) fc.math_helpers.hash_u32 else fc.math_helpers.rand_f32;
        try ext.call(&fc.fb, helper.?);
        return .{ .ty = if (is_hash) .u32_t else .f32_t };
    }
    const op = std.meta.stringToEnum(enum { wrapping_add, wrapping_mul, wrapping_sub }, name) orelse return null;
    if (fc.peek() == .r_paren) return error.ArityMismatch;
    const a = try expr.compileExprVal(fc, null);
    if (fc.peek() != .comma) return error.ArityMismatch;
    fc.pos += 1;
    if (fc.peek() == .r_paren) return error.ArityMismatch;
    const b = try expr.compileExprVal(fc, if (a.is_int_lit) null else a.ty);
    try closeCall(fc);

    if (!isWord(a) or !isWord(b)) return error.TypeMismatch;
    const adopts = a.is_int_lit and !b.is_int_lit;
    const ty = if (adopts) b.ty else a.ty;
    if (a.ty != b.ty) {
        const literal = if (adopts) a else b;
        if (!literal.is_int_lit) return error.TypeMismatch;
        if (ty == .u32_t and !literal.is_nonneg_lit) return error.TypeMismatch;
    }
    switch (op) {
        .wrapping_add => try fc.fb.i32Add(),
        .wrapping_mul => try ext.i32Mul(&fc.fb),
        .wrapping_sub => try fc.fb.i32Sub(),
    }
    return .{ .ty = ty };
}

fn isWord(v: ExprVal) bool {
    return v.ty == .i32_t or v.ty == .u32_t;
}
