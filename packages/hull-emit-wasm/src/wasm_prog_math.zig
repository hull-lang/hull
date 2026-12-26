//! Tree-shaken deterministic math, RNG, and IEEE-754 f16 helper scanner, index assignment,
//! and Wasm module emission extracted from `wasm_prog_emit.zig` (`< 450` lines per file).
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const enc = @import("wasm_enc.zig");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const math_helpers = @import("wasm_math_helpers.zig");
const math_pow = @import("wasm_math_pow.zig");
const math_ext = @import("wasm_math_ext.zig");
const rng = @import("wasm_rng.zig");

const lexer = syntax.lexer;

pub const MathUsage = struct {
    uses_sin: bool = false,
    uses_cos: bool = false,
    uses_exp: bool = false,
    uses_exp2: bool = false,
    uses_log: bool = false,
    uses_log2: bool = false,
    uses_tanh: bool = false,
    uses_atan2: bool = false,
    uses_pow: bool = false,
    uses_hash_u32: bool = false,
    uses_rand_f32: bool = false,
    uses_f32_to_f16: bool = false,
    uses_f16_to_f32: bool = false,
};

pub fn scanMathUsage(source: []const u8, unit: *const syntax.ParsedUnit, funcs: []const pir.ProgFunc) MathUsage {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    var u: MathUsage = .{};
    for (funcs) |*f| {
        var i: usize = f.body_start_tok + 1;
        const limit: usize = f.end_tok -| 1;
        while (i < limit) : (i += 1) {
            if (tags[i] != .ident) continue;
            const nxt = pir.skipComments(tags, i + 1, limit);
            if (nxt >= limit or tags[nxt] != .l_paren) continue;
            const w = lexer.sliceOf(source, tokens, i);
            if (std.mem.eql(u8, w, "sin")) {
                u.uses_sin = true;
            } else if (std.mem.eql(u8, w, "cos")) {
                u.uses_sin = true;
                u.uses_cos = true;
            } else if (std.mem.eql(u8, w, "exp")) {
                u.uses_exp = true;
            } else if (std.mem.eql(u8, w, "exp2")) {
                u.uses_exp2 = true;
            } else if (std.mem.eql(u8, w, "log")) {
                u.uses_log = true;
            } else if (std.mem.eql(u8, w, "log2")) {
                u.uses_log2 = true;
            } else if (std.mem.eql(u8, w, "tanh")) {
                u.uses_tanh = true;
            } else if (std.mem.eql(u8, w, "atan2")) {
                u.uses_atan2 = true;
            } else if (std.mem.eql(u8, w, "pow")) {
                u.uses_pow = true;
            } else if (std.mem.eql(u8, w, "hash_u32")) {
                u.uses_hash_u32 = true;
            } else if (std.mem.eql(u8, w, "rand_f32")) {
                u.uses_hash_u32 = true;
                u.uses_rand_f32 = true;
            } else if (std.mem.eql(u8, w, "f32_to_f16")) {
                u.uses_f32_to_f16 = true;
            } else if (std.mem.eql(u8, w, "f16_to_f32")) {
                u.uses_f16_to_f32 = true;
            }
        }
    }
    return u;
}

pub fn assignHelperIndices(u: MathUsage, start_idx: u32) ctx_mod.MathHelperIndices {
    var ids: ctx_mod.MathHelperIndices = .{};
    var next: u32 = start_idx;
    inline for (.{
        .{ "uses_sin", "sin" },
        .{ "uses_cos", "cos" },
        .{ "uses_exp", "exp" },
        .{ "uses_exp2", "exp2" },
        .{ "uses_log", "log" },
        .{ "uses_log2", "log2" },
        .{ "uses_tanh", "tanh" },
        .{ "uses_atan2", "atan2" },
        .{ "uses_pow", "pow" },
        .{ "uses_hash_u32", "hash_u32" },
        .{ "uses_rand_f32", "rand_f32" },
        .{ "uses_f32_to_f16", "f32_to_f16" },
        .{ "uses_f16_to_f32", "f16_to_f32" },
    }) |pair| {
        if (@field(u, pair[0])) {
            @field(ids, pair[1]) = next;
            next += 1;
        }
    }
    return ids;
}

pub fn emitMathHelpers(
    gpa: std.mem.Allocator,
    mod: *enc.ModuleBuilder,
    u: MathUsage,
    ids: ctx_mod.MathHelperIndices,
) !void {
    if (u.uses_sin or u.uses_cos or u.uses_exp or u.uses_exp2 or u.uses_log or u.uses_log2 or u.uses_tanh) {
        const t_f32_f32 = try mod.addType(.{ .params = &.{.f32}, .results = &.{.f32} });
        if (u.uses_sin) {
            const actual = try mod.addFunction(t_f32_f32, try math_helpers.emitDetSinBody(gpa));
            std.debug.assert(actual == ids.sin.?);
        }
        if (u.uses_cos) {
            const actual = try mod.addFunction(t_f32_f32, try math_helpers.emitDetCosBody(gpa, ids.sin.?));
            std.debug.assert(actual == ids.cos.?);
        }
        if (u.uses_exp) {
            const actual = try mod.addFunction(t_f32_f32, try math_helpers.emitDetExpBody(gpa));
            std.debug.assert(actual == ids.exp.?);
        }
        if (u.uses_exp2) {
            const actual = try mod.addFunction(t_f32_f32, try math_ext.emitDetExp2Body(gpa));
            std.debug.assert(actual == ids.exp2.?);
        }
        if (u.uses_log) {
            const actual = try mod.addFunction(t_f32_f32, try math_ext.emitDetLogBody(gpa));
            std.debug.assert(actual == ids.log.?);
        }
        if (u.uses_log2) {
            const actual = try mod.addFunction(t_f32_f32, try math_ext.emitDetLog2Body(gpa));
            std.debug.assert(actual == ids.log2.?);
        }
        if (u.uses_tanh) {
            const actual = try mod.addFunction(t_f32_f32, try math_ext.emitDetTanhBody(gpa));
            std.debug.assert(actual == ids.tanh.?);
        }
    }
    if (u.uses_atan2 or u.uses_pow) {
        const t_f32_f32_f32 = try mod.addType(.{ .params = &.{ .f32, .f32 }, .results = &.{.f32} });
        if (u.uses_atan2) {
            const actual = try mod.addFunction(t_f32_f32_f32, try math_helpers.emitDetAtan2Body(gpa));
            std.debug.assert(actual == ids.atan2.?);
        }
        if (u.uses_pow) {
            const actual = try mod.addFunction(t_f32_f32_f32, try math_pow.emitDetPowBody(gpa));
            std.debug.assert(actual == ids.pow.?);
        }
    }
    if (ids.hash_u32) |want| {
        const t_u32_u32 = try mod.addType(.{ .params = &.{.i32}, .results = &.{.i32} });
        const got = try mod.addFunction(t_u32_u32, try rng.emitHashBody(gpa));
        std.debug.assert(got == want);
    }
    if (ids.rand_f32) |want| {
        const t_u32_f32 = try mod.addType(.{ .params = &.{.i32}, .results = &.{.f32} });
        const got = try mod.addFunction(t_u32_f32, try rng.emitRandBody(gpa, ids.hash_u32.?));
        std.debug.assert(got == want);
    }
    if (ids.f32_to_f16) |want| {
        const t_f32_u32 = try mod.addType(.{ .params = &.{.f32}, .results = &.{.i32} });
        const got = try mod.addFunction(t_f32_u32, try math_ext.emitDetF32ToF16Body(gpa));
        std.debug.assert(got == want);
    }
    if (ids.f16_to_f32) |want| {
        const t_u32_f32 = try mod.addType(.{ .params = &.{.i32}, .results = &.{.f32} });
        const got = try mod.addFunction(t_u32_f32, try math_ext.emitDetF16ToF32Body(gpa));
        std.debug.assert(got == want);
    }
}
