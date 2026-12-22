//! Exhaustive `match` statement & expression compiler for `.hull` -> WebAssembly 2.0.
//! Supports enum patterns (`Enum.Variant`, `.Variant`, bare `Variant`), integer/bool literals,
//! `|` multi-patterns, `_` wildcard arm, and nested `match`, compiled to an if-else chain.
//! Enforces compile-time exhaustiveness (`error.NonExhaustiveMatch`) for enums, bools, and match exprs.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const ir = @import("hull_ir");
const enc = @import("wasm_enc.zig");
const ext = @import("wasm_enc_ext.zig");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const lit_mod = @import("wasm_literal.zig");
const expr = @import("wasm_compile_expr.zig");
const stmt = @import("wasm_compile_stmt.zig");
const handle_mod = @import("wasm_compile_handle.zig");

const SlabType = pir.SlabType;
const FuncCompiler = ctx_mod.FuncCompiler;
const CompileError = ctx_mod.CompileError;
const ExprVal = lit_mod.ExprVal;

const ArmPattern = struct {
    is_wildcard: bool = false,
    vals: [32]i64 = undefined,
    len: usize = 0,
};

fn slabTypeToBlockType(ty: SlabType) enc.BlockType {
    return switch (ty) {
        .void_t => .void,
        .i32_t, .u32_t, .bool_t => .i32,
        .i64_t, .u64_t => .i64,
        .f32_t => .f32,
        .f64_t => .f64,
    };
}

fn ensureCoveredInit(
    fc: *FuncCompiler,
    covered: *std.ArrayList(bool),
    e: *const ir.schema.EnumSpec,
) CompileError!void {
    if (covered.items.len == 0) {
        try covered.resize(fc.gpa, e.variants.items.len);
        @memset(covered.items, false);
    }
}

fn parseOnePatternVal(
    fc: *FuncCompiler,
    scrut_ty: SlabType,
    scrut_enum: ?*const ir.schema.EnumSpec,
    covered: *std.ArrayList(bool),
    cov_false: *bool,
    cov_true: *bool,
) CompileError!i64 {
    const t = fc.peek();
    const pos = fc.pos;

    if (t == .kw_true) {
        fc.pos += 1;
        if (scrut_enum != null) return fc.failAt(pos, error.TypeMismatch);
        cov_true.* = true;
        return 1;
    }
    if (t == .kw_false) {
        fc.pos += 1;
        if (scrut_enum != null) return fc.failAt(pos, error.TypeMismatch);
        cov_false.* = true;
        return 0;
    }
    if (t == .minus or t == .number) {
        if (scrut_enum != null or scrut_ty == .bool_t) return fc.failAt(pos, error.TypeMismatch);
        var neg = false;
        if (t == .minus) {
            neg = true;
            fc.pos += 1;
            if (fc.peek() != .number) return fc.failAt(pos, error.InvalidLiteral);
        }
        const raw = fc.sliceAt(fc.pos);
        fc.pos += 1;
        const mag = if (raw.len >= 2 and raw[0] == '0' and (raw[1] == 'x' or raw[1] == 'X'))
            lit_mod.parseIntRadix(raw[2..], 16) catch |e| return fc.failAt(pos, e)
        else if (raw.len >= 2 and raw[0] == '0' and (raw[1] == 'b' or raw[1] == 'B'))
            lit_mod.parseIntRadix(raw[2..], 2) catch |e| return fc.failAt(pos, e)
        else
            lit_mod.parseIntRadix(raw, 10) catch |e| return fc.failAt(pos, e);
        if (neg) {
            if (scrut_ty.isUnsignedInt()) return fc.failAt(pos, error.TypeMismatch);
            const max_neg: u64 = switch (scrut_ty) {
                .i32_t => 2147483648,
                .i64_t => 9223372036854775808,
                else => return fc.failAt(pos, error.TypeMismatch),
            };
            if (mag > max_neg) return fc.failAt(pos, error.InvalidLiteral);
            return if (mag == 9223372036854775808) std.math.minInt(i64) else -@as(i64, @intCast(mag));
        }
        const max_pos: u64 = switch (scrut_ty) {
            .u32_t => std.math.maxInt(u32),
            .u64_t => std.math.maxInt(u64),
            .i32_t => std.math.maxInt(i32),
            .i64_t => std.math.maxInt(i64),
            else => return fc.failAt(pos, error.TypeMismatch),
        };
        if (mag > max_pos) return fc.failAt(pos, error.InvalidLiteral);
        return @bitCast(mag);
    }

    // Optional leading `.Variant` shorthand
    if (t == .dot) {
        fc.pos += 1;
        fc.skipComments();
        if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return fc.fail(error.InvalidSyntax);
        const vname = fc.sliceAt(fc.pos);
        fc.pos += 1;
        const e = scrut_enum orelse return fc.failAt(pos, error.UnknownIdentifier);
        const vi = findVariantIndex(e, vname) orelse return fc.failAt(pos, error.UnknownIdentifier);
        try ensureCoveredInit(fc, covered, e);
        covered.items[vi] = true;
        return @intCast(vi);
    }

    if (!pir.isWordTag(t)) return fc.failAt(pos, error.InvalidSyntax);
    const word = fc.sliceAt(fc.pos);
    fc.pos += 1;

    // Qualified `EnumName.Variant`
    if (fc.peek() == .dot) {
        fc.pos += 1;
        fc.skipComments();
        if (fc.pos >= fc.limit or !pir.isWordTag(fc.tags[fc.pos])) return fc.fail(error.InvalidSyntax);
        const vname = fc.sliceAt(fc.pos);
        fc.pos += 1;
        const e = fc.findEnum(word) orelse return fc.failAt(pos, error.UnknownIdentifier);
        const vi = findVariantIndex(e, vname) orelse return fc.failAt(pos, error.UnknownIdentifier);
        if (scrut_enum) |existing| {
            if (!std.mem.eql(u8, existing.name, e.name)) return fc.failAt(pos, error.TypeMismatch);
            try ensureCoveredInit(fc, covered, e);
            covered.items[vi] = true;
            return @intCast(vi);
        }
        if (scrut_ty == .bool_t) return fc.failAt(pos, error.TypeMismatch);
        return @intCast(vi);
    }

    // Bare `Variant` resolved against scrutinee's enum
    const e = scrut_enum orelse return fc.failAt(pos, error.UnknownIdentifier);
    const vi = findVariantIndex(e, word) orelse return fc.failAt(pos, error.UnknownIdentifier);
    try ensureCoveredInit(fc, covered, e);
    covered.items[vi] = true;
    return @intCast(vi);
}

fn findVariantIndex(e: *const ir.schema.EnumSpec, vname: []const u8) ?usize {
    for (e.variants.items, 0..) |v, vi| {
        if (std.mem.eql(u8, v, vname)) return vi;
    }
    return null;
}

fn parseArmPattern(
    fc: *FuncCompiler,
    scrut_ty: SlabType,
    scrut_enum: ?*const ir.schema.EnumSpec,
    covered: *std.ArrayList(bool),
    cov_false: *bool,
    cov_true: *bool,
) CompileError!ArmPattern {
    var pat: ArmPattern = .{};
    if (fc.isIdentWord("_")) {
        fc.pos += 1;
        pat.is_wildcard = true;
    } else {
        while (true) {
            if (pat.len >= pat.vals.len) return fc.fail(error.InvalidSyntax);
            pat.vals[pat.len] = try parseOnePatternVal(fc, scrut_ty, scrut_enum, covered, cov_false, cov_true);
            pat.len += 1;
            if (fc.peek() == .pipe) {
                fc.pos += 1;
                continue;
            }
            break;
        }
    }
    if (fc.peek() != .fat_arrow) return fc.fail(error.InvalidSyntax);
    fc.pos += 1;
    return pat;
}

fn emitPatCondition(fc: *FuncCompiler, l_scrut: u32, scrut_ty: SlabType, pat: *const ArmPattern) CompileError!void {
    for (pat.vals[0..pat.len], 0..) |v, idx| {
        try fc.fb.localGet(l_scrut);
        if (scrut_ty.is64()) {
            try ext.i64Const(&fc.fb, v);
            try ext.i64Eq(&fc.fb);
        } else {
            try fc.fb.i32Const(@truncate(v));
            try fc.fb.i32Eq();
        }
        if (idx > 0) try ext.i32Or(&fc.fb);
    }
}

fn checkExhaustive(
    fc: *FuncCompiler,
    match_pos: usize,
    scrut_ty: SlabType,
    scrut_enum: ?*const ir.schema.EnumSpec,
    covered: []const bool,
    cov_false: bool,
    cov_true: bool,
    has_wildcard: bool,
) CompileError!void {
    if (has_wildcard) return;
    if (scrut_enum) |e| {
        if (covered.len < e.variants.items.len) return fc.failAt(match_pos, error.NonExhaustiveMatch);
        for (covered) |c| {
            if (!c) return fc.failAt(match_pos, error.NonExhaustiveMatch);
        }
        return;
    }
    if (scrut_ty == .bool_t) {
        if (!cov_false or !cov_true) return fc.failAt(match_pos, error.NonExhaustiveMatch);
        return;
    }
    return fc.failAt(match_pos, error.NonExhaustiveMatch);
}

/// Compiles statement-form `match expr { pat => { ... }, _ => { ... } }`.
pub fn compileMatchStmt(fc: *FuncCompiler) CompileError!void {
    const match_pos = fc.pos;
    fc.pos += 1; // consume `match`

    const scrut = try expr.compileExprVal(fc, null);
    if (!scrut.ty.isInt()) return fc.failAt(match_pos, error.TypeMismatch);
    const l_scrut = try fc.allocLocal(scrut.ty.toWasm() orelse return error.TypeMismatch);
    try fc.fb.localSet(l_scrut);

    if (fc.peek() != .l_brace) return fc.fail(error.InvalidSyntax);
    fc.pos += 1;

    const scrut_enum: ?*const ir.schema.EnumSpec = if (scrut.enum_name) |en| fc.findEnum(en) else null;
    var covered: std.ArrayList(bool) = .empty;
    defer covered.deinit(fc.gpa);
    if (scrut_enum) |e| try ensureCoveredInit(fc, &covered, e);

    var cov_false = false;
    var cov_true = false;
    var has_wildcard = false;
    var open_ifs: u32 = 0;
    var arm_count: u32 = 0;

    while (fc.peek() != .r_brace and fc.peek() != .eof) {
        if (has_wildcard) return fc.fail(error.InvalidSyntax);
        const pat = try parseArmPattern(fc, scrut.ty, scrut_enum, &covered, &cov_false, &cov_true);
        arm_count += 1;

        if (pat.is_wildcard) {
            has_wildcard = true;
            if (fc.peek() == .l_brace) _ = try stmt.compileBlock(fc) else _ = try stmt.compileStmt(fc);
            if (fc.peek() == .comma) fc.pos += 1;
            continue;
        }

        try emitPatCondition(fc, l_scrut, scrut.ty, &pat);
        try fc.fb.ifBlock(.void);
        fc.ctrl_depth += 1;
        open_ifs += 1;

        if (fc.peek() == .l_brace) _ = try stmt.compileBlock(fc) else _ = try stmt.compileStmt(fc);
        if (fc.peek() == .comma) fc.pos += 1;
        if (fc.peek() != .r_brace) try fc.fb.elseBlock();
    }

    if (fc.peek() != .r_brace or arm_count == 0) return fc.failAt(match_pos, error.InvalidSyntax);
    fc.pos += 1;

    try checkExhaustive(fc, match_pos, scrut.ty, scrut_enum, covered.items, cov_false, cov_true, has_wildcard);

    while (open_ifs > 0) : (open_ifs -= 1) {
        try fc.fb.end();
        fc.ctrl_depth -= 1;
    }
}

fn unifyArmVal(prev: ?ExprVal, next: ExprVal) CompileError!ExprVal {
    const p = prev orelse return next;
    try handle_mod.checkHandleTarget(p.handle_target, next.is_handle, next.handle_target);
    try handle_mod.checkEnumCompat(p.enum_name, next.enum_name);
    const same_handle = p.is_handle and next.is_handle;
    const h_target = if (same_handle) (p.handle_target orelse next.handle_target) else null;
    const e_name = if (p.enum_name != null and next.enum_name != null) p.enum_name else null;

    if (p.ty == next.ty) {
        return .{
            .ty = p.ty,
            .is_int_lit = p.is_int_lit and next.is_int_lit,
            .is_nonneg_lit = p.is_nonneg_lit and next.is_nonneg_lit,
            .is_handle = same_handle,
            .handle_target = h_target,
            .enum_name = e_name,
        };
    }
    if (p.is_int_lit and p.is_nonneg_lit and p.ty == .i32_t and next.ty == .u32_t) {
        return .{ .ty = .u32_t, .is_handle = next.is_handle, .handle_target = next.handle_target, .enum_name = next.enum_name };
    }
    if (next.is_int_lit and next.is_nonneg_lit and next.ty == .i32_t and p.ty == .u32_t) {
        return .{ .ty = .u32_t, .is_handle = p.is_handle, .handle_target = p.handle_target, .enum_name = p.enum_name };
    }
    return error.TypeMismatch;
}

/// Compiles expression-form `match expr { pat => expr, ... }` returning its unified `ExprVal`.
pub fn compileMatchExpr(fc: *FuncCompiler, hint: ?SlabType) CompileError!ExprVal {
    const match_pos = fc.pos;
    fc.pos += 1; // consume `match`

    const scrut = try expr.compileExprVal(fc, null);
    if (!scrut.ty.isInt()) return fc.failAt(match_pos, error.TypeMismatch);
    const l_scrut = try fc.allocLocal(scrut.ty.toWasm() orelse return error.TypeMismatch);
    try fc.fb.localSet(l_scrut);

    if (fc.peek() != .l_brace) return fc.fail(error.InvalidSyntax);
    fc.pos += 1;

    const scrut_enum: ?*const ir.schema.EnumSpec = if (scrut.enum_name) |en| fc.findEnum(en) else null;
    var covered: std.ArrayList(bool) = .empty;
    defer covered.deinit(fc.gpa);
    if (scrut_enum) |e| try ensureCoveredInit(fc, &covered, e);

    var bt_positions: std.ArrayList(usize) = .empty;
    defer bt_positions.deinit(fc.gpa);

    var cov_false = false;
    var cov_true = false;
    var has_wildcard = false;
    var res_val: ?ExprVal = null;
    var arm_count: u32 = 0;

    while (fc.peek() != .r_brace and fc.peek() != .eof) {
        if (has_wildcard) return fc.fail(error.InvalidSyntax);
        const pat = try parseArmPattern(fc, scrut.ty, scrut_enum, &covered, &cov_false, &cov_true);
        arm_count += 1;

        const arm_hint: ?SlabType = if (hint != null) hint else if (res_val) |rv| (if (!rv.is_int_lit) rv.ty else null) else null;

        if (!pat.is_wildcard) {
            try emitPatCondition(fc, l_scrut, scrut.ty, &pat);
            try fc.fb.ifBlock(.i32);
            try bt_positions.append(fc.gpa, fc.fb.code.items.len - 1);
            fc.ctrl_depth += 1;
        } else {
            has_wildcard = true;
        }

        const arm_pos = fc.pos;
        const val = if (fc.peek() == .l_brace) blk: {
            fc.pos += 1;
            const inner = try expr.compileExprVal(fc, arm_hint);
            if (fc.peek() != .r_brace) return fc.fail(error.InvalidSyntax);
            fc.pos += 1;
            break :blk inner;
        } else try expr.compileExprVal(fc, arm_hint);

        if (val.ty == .void_t) return fc.failAt(arm_pos, error.TypeMismatch);
        res_val = unifyArmVal(res_val, val) catch |e| return fc.failAt(arm_pos, e);

        if (fc.peek() == .comma) fc.pos += 1;
        if (!pat.is_wildcard) try fc.fb.elseBlock();
    }

    if (fc.peek() != .r_brace or arm_count == 0) return fc.failAt(match_pos, error.InvalidSyntax);
    fc.pos += 1;

    try checkExhaustive(fc, match_pos, scrut.ty, scrut_enum, covered.items, cov_false, cov_true, has_wildcard);

    // Exhaustive non-wildcard match: trap cleanly if memory held an out-of-range discriminant
    if (!has_wildcard) try ext.unreachableOp(&fc.fb);

    const final_val = res_val orelse return fc.failAt(match_pos, error.InvalidSyntax);
    const bt_byte = @intFromEnum(slabTypeToBlockType(final_val.ty));
    for (bt_positions.items) |pos| fc.fb.code.items[pos] = bt_byte;

    var open_ifs: usize = bt_positions.items.len;
    while (open_ifs > 0) : (open_ifs -= 1) {
        try fc.fb.end();
        fc.ctrl_depth -= 1;
    }

    return final_val;
}
