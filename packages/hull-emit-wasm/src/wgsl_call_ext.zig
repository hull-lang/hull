//! Extended WGSL call helpers for `wgsl_call.zig`: vector/half constructors,
//! compute memory barriers (`workgroup_barrier`, `storage_barrier`), and
//! WGSL §15.5 subgroup builtins (`subgroup_add`, `subgroup_min`, `subgroup_max`,
//! `subgroup_elect`, `subgroup_broadcast`).
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const val = @import("wgsl_value.zig");
const low_mod = @import("wgsl_lower.zig");
const expr_mod = @import("wgsl_expr.zig");

const CompileError = low_mod.CompileError;
const Expr = val.Expr;
const Lowerer = low_mod.Lowerer;
const Ty = val.Ty;

const arity_message = "wrong number of arguments";

fn parseArg(low: *Lowerer, hint: ?Ty) CompileError!Expr {
    if (low.peek() == .r_paren) return low.fail(low.pos, error.ArityMismatch, arity_message);
    const e = try expr_mod.parseExpr(low, hint);
    if (e.ty == .void_t) return low.fail(low.pos, error.TypeMismatch, "argument has no value");
    return e;
}

fn closeCall(low: *Lowerer, allow_trailing_comma: bool) CompileError!void {
    if (allow_trailing_comma) _ = low.accept(.comma);
    if (!low.accept(.r_paren)) return low.fail(low.pos, error.ArityMismatch, arity_message);
}

fn finish(low: *Lowerer, name_tok: usize, name: []const u8, ty: Ty, args: []const Expr, stable_override: ?bool) CompileError!Expr {
    var buf: std.ArrayList(u8) = .empty;
    try buf.print(low.arena, "{s}(", .{try low.callee(name_tok, name)});
    var stable = stable_override orelse true;
    for (args, 0..) |arg, i| {
        if (i > 0) try buf.appendSlice(low.arena, ", ");
        try buf.appendSlice(low.arena, if (args.len > 1) try low.argument(arg) else arg.text);
        if (stable_override == null) stable = stable and arg.stable;
    }
    try buf.append(low.arena, ')');
    return .{ .text = buf.items, .ty = ty, .stable = stable };
}

/// `Vec3(x, y, z)`, `Vec4h(v4)`, `Vec4(v4h)`, `Vec4h(s)`, `Vec3u(x, y, z)`, `Mat4(...)`.
pub fn parseConstructor(low: *Lowerer, name_tok: usize, ty: Ty) CompileError!Expr {
    if (ty.isHalf()) low.uses_f16 = true;
    const elem = if (ty == .mat4_t) Ty.f32_t else ty.elemTy();
    var args: std.ArrayList(Expr) = .empty;
    var components: u32 = 0;
    while (low.peek() != .r_paren) {
        low.skipComments();
        const tok = low.pos;
        var arg = try parseArg(low, elem);
        if (arg.ty.isHalf()) low.uses_f16 = true;
        if (arg.ty.lanes() == 0) arg = try low.coerce(tok, arg, elem);
        components += @max(1, arg.ty.lanes());
        try args.append(low.arena, arg);
        if (!low.accept(.comma)) break;
    }
    try closeCall(low, false);

    // Cross-precision vector cast: `Vec4(v4h)` -> `vec4<f32>(v4h)` or `Vec4h(v4)` -> `vec4<f16>(v4)`.
    if (ty != .mat4_t and args.items.len == 1 and args.items[0].ty.lanes() == ty.lanes()) {
        const a0 = args.items[0];
        if (a0.ty.elemTy().isFloat() and elem.isFloat()) {
            return finish(low, name_tok, ty.wgsl(), ty, args.items, null);
        }
    }

    const is_splat = ty != .mat4_t and args.items.len == 1 and args.items[0].ty == elem;
    const all_columns = for (args.items) |a| {
        if (a.ty != .vec4_t) break false;
    } else true;
    const all_scalars = for (args.items) |a| {
        if (a.ty != elem) break false;
    } else true;
    const all_elem_match = for (args.items) |a| {
        if (a.ty.elemTy() != elem) break false;
    } else true;
    const needed = if (ty == .mat4_t) 16 else ty.lanes();
    const shape_ok = if (ty == .mat4_t) (all_columns or all_scalars) else all_elem_match;
    if (!is_splat and (components != needed or !shape_ok)) {
        return low.fail(name_tok, error.ArityMismatch, "constructor arguments do not fill the type exactly");
    }
    return finish(low, name_tok, ty.wgsl(), ty, args.items, null);
}

pub fn parseBarrier(low: *Lowerer, tok: usize, name: []const u8) CompileError!Expr {
    if (low.stage != .compute and low.stage != .gpu_fn_compute) {
        return low.unsupported(tok, "barrier builtins (`workgroup_barrier`, `storage_barrier`) require `@compute`", "Call barriers only inside `@compute fn` or compute-only `@gpu_fn` helpers.");
    }
    try closeCall(low, false);
    low.loop_has_sync = true;
    low.fn_has_sync = true;
    const wgsl_name = if (std.mem.eql(u8, name, "workgroup_barrier")) "workgroupBarrier" else "storageBarrier";
    return finish(low, tok, wgsl_name, .void_t, &.{}, false);
}

fn requireSubgroupStage(low: *Lowerer, tok: usize) CompileError!void {
    if (low.stage == .vertex or low.stage == .gpu_fn_vertex) {
        return low.unsupported(tok, "subgroup builtins are not available in `@vertex` shaders", "Use subgroup builtins only in `@compute` or `@fragment` shaders.");
    }
}

pub fn parseSubgroupUnary(low: *Lowerer, tok: usize, name: []const u8) CompileError!Expr {
    try requireSubgroupStage(low, tok);
    low.uses_subgroups = true;
    low.loop_has_sync = true;
    low.fn_has_sync = true;
    const a = try parseArg(low, null);
    try closeCall(low, true);
    if (a.ty == .bool_t or a.ty == .mat4_t or a.ty == .struct_t or a.ty == .void_t) {
        return low.fail(tok, error.TypeMismatch, "subgroup reduction requires a numeric scalar or vector");
    }
    const wgsl_name = if (std.mem.eql(u8, name, "subgroup_add"))
        "subgroupAdd"
    else if (std.mem.eql(u8, name, "subgroup_min"))
        "subgroupMin"
    else
        "subgroupMax";
    return finish(low, tok, wgsl_name, a.ty, &.{a}, false);
}

pub fn parseSubgroupElect(low: *Lowerer, tok: usize) CompileError!Expr {
    try requireSubgroupStage(low, tok);
    low.uses_subgroups = true;
    low.loop_has_sync = true;
    low.fn_has_sync = true;
    try closeCall(low, false);
    return finish(low, tok, "subgroupElect", .bool_t, &.{}, false);
}

pub fn parseSubgroupBroadcast(low: *Lowerer, tok: usize) CompileError!Expr {
    try requireSubgroupStage(low, tok);
    low.uses_subgroups = true;
    low.loop_has_sync = true;
    low.fn_has_sync = true;
    const v = try parseArg(low, null);
    if (!low.accept(.comma)) return low.fail(low.pos, error.ArityMismatch, arity_message);
    if (low.peek() == .r_paren) return low.fail(low.pos, error.ArityMismatch, arity_message);
    const lane_tok = low.pos;
    const lane = try expr_mod.parseExprAs(low, .u32_t);
    try closeCall(low, true);
    if (v.ty == .bool_t or v.ty == .mat4_t or v.ty == .struct_t or v.ty == .void_t) {
        return low.fail(tok, error.TypeMismatch, "`subgroup_broadcast` requires a numeric scalar or vector");
    }
    if (lane.value == null or lane.value.?.int >= 128) {
        return low.unsupported(lane_tok, "`subgroup_broadcast` lane id must be a compile-time constant in `0..127`", "Pass a constant lane index (for example `subgroup_broadcast(val, 0u)`).");
    }
    return finish(low, tok, "subgroupBroadcast", v.ty, &.{ v, lane }, false);
}
