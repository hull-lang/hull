//! Canonical numeric literal parser & constant-index helper for the `.hull` -> Wasm32 compiler.
//! Handles hex (`0xFF_00`), binary (`0b1010`), decimal with underscores, and scientific floats
//! (`1e3`, `1.5e-4`), failing closed (`error.InvalidLiteral`) on malformed or out-of-range literals.
//! Pure Layer 1: imports ONLY `std`, `wasm_enc_ext.zig`, `wasm_prog_ir.zig`, `wasm_compile_ctx.zig`.

const std = @import("std");
const ext = @import("wasm_enc_ext.zig");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");

const SlabType = pir.SlabType;
const FuncCompiler = ctx_mod.FuncCompiler;
const CompileError = ctx_mod.CompileError;

pub const ExprVal = struct {
    ty: SlabType,
    is_int_lit: bool = false,
    is_nonneg_lit: bool = false,
    is_handle: bool = false,
    handle_target: ?[]const u8 = null,
    enum_name: ?[]const u8 = null,
};

pub fn compileNumberLiteral(fc: *FuncCompiler, negated: bool, hint: ?SlabType) CompileError!ExprVal {
    const lit_pos = fc.pos;
    const raw = fc.sliceAt(fc.pos);
    fc.pos += 1;
    if (raw.len == 0) return fc.failAt(lit_pos, error.InvalidLiteral);

    // Explicit WGSL-compatible integer suffixes: `16u` (u32), `16i` (i32)
    const is_hex = raw.len >= 2 and raw[0] == '0' and (raw[1] == 'x' or raw[1] == 'X');
    const is_bin = raw.len >= 2 and raw[0] == '0' and (raw[1] == 'b' or raw[1] == 'B');
    const force_u32 = raw.len > 1 and raw[raw.len - 1] == 'u';
    const force_i32 = raw.len > 1 and raw[raw.len - 1] == 'i';
    const body = if (force_u32 or force_i32) raw[0 .. raw.len - 1] else raw;

    // 1. Hexadecimal integer literal: `0x...` / `0X...` (optional `u`/`i` suffix)
    if (is_hex) {
        const val = parseIntRadix(body[2..], 16) catch |e| return fc.failAt(lit_pos, e);
        return emitSuffixedIntLiteral(fc, val, negated, hint, force_u32, force_i32) catch |e| return fc.failAt(lit_pos, e);
    }
    // 2. Binary integer literal: `0b...` / `0B...` (optional `u`/`i` suffix)
    if (is_bin) {
        const val = parseIntRadix(body[2..], 2) catch |e| return fc.failAt(lit_pos, e);
        return emitSuffixedIntLiteral(fc, val, negated, hint, force_u32, force_i32) catch |e| return fc.failAt(lit_pos, e);
    }

    // 3. Float literal (contains `.` or scientific `e`/`E`)
    if (!force_u32 and !force_i32) {
        var is_float = false;
        for (raw) |c| {
            if (c == '.' or c == 'e' or c == 'E') {
                is_float = true;
                break;
            }
        }
        if (is_float) {
            return emitFloatLiteral(fc, raw, negated, hint) catch |e| return fc.failAt(lit_pos, e);
        }
    }

    // 4. Decimal integer literal (optional `u`/`i` suffix)
    const val = parseIntRadix(body, 10) catch |e| return fc.failAt(lit_pos, e);
    return emitSuffixedIntLiteral(fc, val, negated, hint, force_u32, force_i32) catch |e| return fc.failAt(lit_pos, e);
}

fn emitSuffixedIntLiteral(
    fc: *FuncCompiler,
    val: u64,
    negated: bool,
    hint: ?SlabType,
    force_u32: bool,
    force_i32: bool,
) CompileError!ExprVal {
    if (hint) |h| {
        if (force_i32 and h.isUnsignedInt()) return error.TypeMismatch;
        if (force_u32 and (h == .i32_t or h == .i64_t)) return error.TypeMismatch;
    }
    const eff_hint: ?SlabType = if (force_u32) .u32_t else if (force_i32) .i32_t else hint;
    var res = try emitIntLiteral(fc, val, negated, eff_hint);
    if (force_u32 or force_i32) res.is_int_lit = false;
    return res;
}

pub fn parseIntRadix(digits: []const u8, radix: u64) CompileError!u64 {
    if (digits.len == 0) return error.InvalidLiteral;
    var val: u64 = 0;
    var count: usize = 0;
    for (digits) |c| {
        if (c == '_') continue;
        const d: u64 = if (c >= '0' and c <= '9')
            c - '0'
        else if (c >= 'a' and c <= 'f')
            10 + (c - 'a')
        else if (c >= 'A' and c <= 'F')
            10 + (c - 'A')
        else
            return error.InvalidLiteral;
        if (d >= radix) return error.InvalidLiteral;
        val = std.math.mul(u64, val, radix) catch return error.InvalidLiteral;
        val = std.math.add(u64, val, d) catch return error.InvalidLiteral;
        count += 1;
    }
    if (count == 0) return error.InvalidLiteral;
    return val;
}

fn emitFloatLiteral(fc: *FuncCompiler, raw: []const u8, negated: bool, hint: ?SlabType) CompileError!ExprVal {
    var buf: [128]u8 = undefined;
    var blen: usize = 0;
    if (negated) {
        buf[0] = '-';
        blen = 1;
    }
    for (raw) |c| {
        if (c == '_') continue;
        if (blen >= buf.len) return error.InvalidLiteral;
        if ((c >= '0' and c <= '9') or c == '.' or c == 'e' or c == 'E' or c == '+' or c == '-') {
            buf[blen] = c;
            blen += 1;
        } else {
            return error.InvalidLiteral;
        }
    }
    const clean = buf[0..blen];
    const v64 = std.fmt.parseFloat(f64, clean) catch return error.InvalidLiteral;
    if (!std.math.isFinite(v64)) return error.InvalidLiteral;

    if (hint == .f64_t) {
        try ext.f64Const(&fc.fb, v64);
        return .{ .ty = .f64_t };
    }
    const v32: f32 = @floatCast(v64);
    if (!std.math.isFinite(v32)) return error.InvalidLiteral;
    try fc.fb.f32Const(v32);
    return .{ .ty = .f32_t };
}

fn emitIntLiteral(fc: *FuncCompiler, val: u64, negated: bool, hint: ?SlabType) CompileError!ExprVal {
    if (negated) {
        if (hint) |h| {
            switch (h) {
                .u32_t, .u64_t => return error.TypeMismatch,
                .i32_t => {
                    if (val > 2147483648) return error.InvalidLiteral;
                    const v32: i32 = if (val == 2147483648) std.math.minInt(i32) else -@as(i32, @intCast(val));
                    try fc.fb.i32Const(v32);
                    return .{ .ty = .i32_t, .is_int_lit = true, .is_nonneg_lit = false };
                },
                .i64_t => {
                    if (val > 9223372036854775808) return error.InvalidLiteral;
                    const v64: i64 = if (val == 9223372036854775808) std.math.minInt(i64) else -@as(i64, @intCast(val));
                    try ext.i64Const(&fc.fb, v64);
                    return .{ .ty = .i64_t, .is_int_lit = true, .is_nonneg_lit = false };
                },
                .f32_t => {
                    const vf: f32 = -@as(f32, @floatFromInt(val));
                    try fc.fb.f32Const(vf);
                    return .{ .ty = .f32_t };
                },
                .f64_t => {
                    const vf: f64 = -@as(f64, @floatFromInt(val));
                    try ext.f64Const(&fc.fb, vf);
                    return .{ .ty = .f64_t };
                },
                else => {},
            }
        }
        if (val <= 2147483648) {
            const v32: i32 = if (val == 2147483648) std.math.minInt(i32) else -@as(i32, @intCast(val));
            try fc.fb.i32Const(v32);
            return .{ .ty = .i32_t, .is_int_lit = true, .is_nonneg_lit = false };
        }
        if (val <= 9223372036854775808) {
            const v64: i64 = if (val == 9223372036854775808) std.math.minInt(i64) else -@as(i64, @intCast(val));
            try ext.i64Const(&fc.fb, v64);
            return .{ .ty = .i64_t, .is_int_lit = true, .is_nonneg_lit = false };
        }
        return error.InvalidLiteral;
    }

    if (hint) |h| {
        switch (h) {
            .f32_t => {
                try fc.fb.f32Const(@floatFromInt(val));
                return .{ .ty = .f32_t };
            },
            .f64_t => {
                try ext.f64Const(&fc.fb, @floatFromInt(val));
                return .{ .ty = .f64_t };
            },
            .i32_t => {
                if (val > std.math.maxInt(i32)) return error.InvalidLiteral;
                try fc.fb.i32Const(@intCast(val));
                return .{ .ty = .i32_t, .is_int_lit = true, .is_nonneg_lit = true };
            },
            .u32_t => {
                if (val > std.math.maxInt(u32)) return error.InvalidLiteral;
                try fc.fb.i32Const(@bitCast(@as(u32, @intCast(val))));
                return .{ .ty = .u32_t, .is_int_lit = true, .is_nonneg_lit = true };
            },
            .i64_t => {
                if (val > std.math.maxInt(i64)) return error.InvalidLiteral;
                try ext.i64Const(&fc.fb, @intCast(val));
                return .{ .ty = .i64_t, .is_int_lit = true, .is_nonneg_lit = true };
            },
            .u64_t => {
                try ext.i64Const(&fc.fb, @bitCast(val));
                return .{ .ty = .u64_t, .is_int_lit = true, .is_nonneg_lit = true };
            },
            else => {},
        }
    }

    if (val <= std.math.maxInt(i32)) {
        try fc.fb.i32Const(@intCast(val));
        return .{ .ty = .i32_t, .is_int_lit = true, .is_nonneg_lit = true };
    }
    if (val <= std.math.maxInt(u32)) {
        try fc.fb.i32Const(@bitCast(@as(u32, @intCast(val))));
        return .{ .ty = .u32_t, .is_int_lit = true, .is_nonneg_lit = true };
    }
    if (val <= std.math.maxInt(i64)) {
        try ext.i64Const(&fc.fb, @intCast(val));
        return .{ .ty = .i64_t, .is_int_lit = true, .is_nonneg_lit = true };
    }
    try ext.i64Const(&fc.fb, @bitCast(val));
    return .{ .ty = .u64_t, .is_int_lit = true, .is_nonneg_lit = true };
}

/// If the tokens immediately after `[` are a single constant integer literal followed by `]`,
/// AND `0 <= k < col_len`, consumes both tokens and returns `k` so the caller can fold
/// `k * elem_size` directly into `memarg.offset` without a runtime bounds check!
pub fn tryConsumeConstIndex(fc: *FuncCompiler, col_len: u32) ?u32 {
    const save = fc.pos;
    if (fc.peek() != .number) return null;
    const raw = fc.sliceAt(fc.pos);
    fc.pos += 1;
    if (fc.peek() != .r_bracket) {
        fc.pos = save;
        return null;
    }
    const parsed: ?u64 = blk: {
        const body = if (raw.len > 1 and (raw[raw.len - 1] == 'u' or raw[raw.len - 1] == 'i'))
            raw[0 .. raw.len - 1]
        else
            raw;
        if (body.len >= 2 and body[0] == '0' and (body[1] == 'x' or body[1] == 'X')) {
            break :blk parseIntRadix(body[2..], 16) catch null;
        }
        if (body.len >= 2 and body[0] == '0' and (body[1] == 'b' or body[1] == 'B')) {
            break :blk parseIntRadix(body[2..], 2) catch null;
        }
        break :blk parseIntRadix(body, 10) catch null;
    };
    const k = parsed orelse {
        fc.pos = save;
        return null;
    };
    if (k >= col_len) {
        fc.pos = save;
        return null;
    }
    fc.pos += 1; // consume ']'
    return @intCast(k);
}
