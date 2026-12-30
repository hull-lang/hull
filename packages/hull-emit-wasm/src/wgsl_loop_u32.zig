//! Loop counter `u32` promotion analysis for `.hull` -> WGSL `for` loops.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const ir = @import("hull_ir");
const pir = @import("wasm_prog_ir.zig");
const val = @import("wgsl_value.zig");
const low_mod = @import("wgsl_lower.zig");

const Expr = val.Expr;
const Lowerer = low_mod.Lowerer;
const Ty = val.Ty;

fn nonnegConstInt(e: Expr) ?u32 {
    if (!e.ty.isInt() or e.isNegative()) return null;
    const c = e.value orelse return null;
    return switch (c) {
        .int => |iv| iv,
        else => null,
    };
}

/// Chooses `.u32_t` or `.i32_t` for a `for` loop counter.
/// Inside `@shared fn` and dual-target `@compute fn` (`unroll_mode != .builtin_inner`), Wasm lowers
/// every `for` counter as signed `i32`, so WGSL only promotes to `u32` when bounds are proven
/// non-negative constants within `i32` range AND every use of the loop variable in the body is
/// `u32(name)`. In GPU-only kernels (`@builtin(...)` compute & `@gpu_fn`), explicit `u32` start
/// bounds paired with a `u32` or non-negative folded `i32` end also use `u32`, except inclusive
/// (`..=`) ranges whose upper bound is not proven strictly `< u32::MAX` (preventing `u32` wrap).
pub fn selectForLoopTy(
    low: *Lowerer,
    name: []const u8,
    first_raw: Expr,
    last_raw: Expr,
    is_inclusive: bool,
) Ty {
    const first_int = nonnegConstInt(first_raw);
    const last_int = nonnegConstInt(last_raw);
    const inclusive_safe_u32 = !is_inclusive or
        (last_int != null and last_int.? < std.math.maxInt(u32));
    const explicit_u32 = inclusive_safe_u32 and !first_raw.int_lit and first_raw.ty == .u32_t and
        (last_raw.ty == .u32_t or (last_raw.ty == .i32_t and last_int != null));
    const nonneg_const_range = first_int != null and last_int != null and
        first_int.? <= std.math.maxInt(i32) and
        last_int.? < (if (is_inclusive) @as(u32, std.math.maxInt(i32)) else @as(u32, std.math.maxInt(i32)) + 1);
    const is_dual_target = low.stage == .shared or
        (low.stage == .compute and low.unroll_mode != .builtin_inner);
    if (is_dual_target) {
        return if (nonneg_const_range and bodyConsumesLoopVarAsU32Only(low, name)) .u32_t else .i32_t;
    }
    if (explicit_u32 or (nonneg_const_range and bodyConsumesLoopVarAsU32Only(low, name))) {
        return .u32_t;
    }
    return .i32_t;
}

/// Scans `{ ... }` starting at `low.pos` and returns true if `name` is never shadowed or assigned
/// and every value reference to `name` in the loop body is wrapped in `u32(name)`.
pub fn bodyConsumesLoopVarAsU32Only(low: *Lowerer, name: []const u8) bool {
    const l_brace = pir.skipComments(low.tags, low.pos, low.limit);
    if (l_brace >= low.limit or low.tags[l_brace] != .l_brace) return false;
    const r_brace = pir.findMatching(low.tags, l_brace, low.limit, .l_brace, .r_brace) orelse return false;

    var saw_u32 = false;
    var prev_non_comment: ?usize = null;
    var prev2_non_comment: ?usize = null;
    var t: usize = l_brace + 1;
    while (t < r_brace) : (t += 1) {
        const tag = low.tags[t];
        if (tag == .comment) continue;
        defer {
            prev2_non_comment = prev_non_comment;
            prev_non_comment = t;
        }
        if (tag == .kw_let) {
            var nt = pir.skipComments(low.tags, t + 1, r_brace);
            if (nt < r_brace and low.tags[nt] == .kw_mut) nt = pir.skipComments(low.tags, nt + 1, r_brace);
            if (nt < r_brace and pir.isWordTag(low.tags[nt]) and std.mem.eql(u8, low.sliceAt(nt), name)) return false;
            continue;
        }
        if (tag == .kw_for) {
            const nt = pir.skipComments(low.tags, t + 1, r_brace);
            if (nt < r_brace and pir.isWordTag(low.tags[nt]) and std.mem.eql(u8, low.sliceAt(nt), name)) return false;
            continue;
        }
        if (!pir.isWordTag(tag)) continue;
        if (!std.mem.eql(u8, low.sliceAt(t), name)) continue;
        if (prev_non_comment) |p| if (low.tags[p] == .dot) continue;
        const next = pir.skipComments(low.tags, t + 1, r_brace);
        if (next < r_brace and low.tags[next] == .l_paren) continue;
        if (ir.tok_util.assignOpAt(low.tags, low.starts, next, r_brace) != null) return false;

        const is_u32_call = prev_non_comment != null and prev2_non_comment != null and
            low.tags[prev_non_comment.?] == .l_paren and
            pir.isWordTag(low.tags[prev2_non_comment.?]) and
            std.mem.eql(u8, low.sliceAt(prev2_non_comment.?), "u32") and
            next < r_brace and low.tags[next] == .r_paren;
        if (!is_u32_call) return false;
        saw_u32 = true;
    }
    return saw_u32;
}
