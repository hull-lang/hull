//! Component, index, and table-column access for the `.hull` -> WGSL lowerer.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const ir = @import("hull_ir");
const val = @import("wgsl_value.zig");
const low_mod = @import("wgsl_lower.zig");
const expr_mod = @import("wgsl_expr.zig");

const CompileError = low_mod.CompileError;
const Expr = val.Expr;
const Lowerer = low_mod.Lowerer;
const TableAlias = low_mod.TableAlias;
const Ty = val.Ty;

pub fn parseComponent(low: *Lowerer, field_tok: usize, base: Expr) CompileError!Expr {
    const field = low.sliceAt(field_tok);
    if (base.ty == .struct_t) {
        const v = low.varyings[base.struct_idx.?];
        for (v.fields) |f| {
            if (std.mem.eql(u8, f.name, field)) {
                return .{
                    .text = try low.text("{s}.{s}", .{ try low.operand(base, val.PREC_PRIMARY), field }),
                    .ty = f.ty,
                    .stable = base.stable,
                    .place = base.place,
                };
            }
        }
        return low.fail(field_tok, error.UnknownIdentifier, "varying struct has no field with this name");
    }
    const lanes = base.ty.lanes();
    const ty = Ty.ofElemLanes(base.ty.elemTy(), field.len);
    const set: []const u8 = if (std.mem.indexOfScalar(u8, "rgba", field[0]) != null) "rgba" else "xyzw";
    var valid = lanes > 0 and ty != null;
    for (field) |c| {
        const lane = std.mem.indexOfScalar(u8, set, c) orelse lanes;
        if (lane >= lanes) valid = false;
    }
    if (!valid) return low.fail(field_tok, error.UnknownIdentifier, "value has no component with this name");
    return .{
        .text = try low.text("{s}.{s}", .{ try low.operand(base, val.PREC_PRIMARY), field }),
        .ty = ty.?,
        .stable = base.stable,
        .place = if (field.len == 1) base.place else .none,
    };
}

/// Parses `index]` for a sequence of `len` elements. Wasm traps on an index that is out of range.
pub fn parseIndex(low: *Lowerer, len: u32) CompileError!Expr {
    low.skipComments();
    const tok = low.pos;
    var index = try expr_mod.parseExpr(low, .i32_t);
    if (index.ty != .u32_t or index.value != null) index = try low.coerce(tok, index, .i32_t);
    try low.expect(.r_bracket, "expected `]` after the index");
    if (index.value) |v| if (v.int >= len) {
        return low.unsupported(tok, "constant index is out of range", "Use an index that is less than the declared length.");
    };
    return index;
}

/// Parses `.len`, `.cap`, or `.column[index]` after a table name. The cursor is at `.`.
pub fn parseTableAccess(low: *Lowerer, alias: TableAlias) CompileError!Expr {
    low.pos += 1;
    const field_tok = try low.expectWord("expected a column name after `.`");
    const field = low.sliceAt(field_tok);
    if (std.mem.eql(u8, field, "cap")) {
        var cap = try low.constant(.{ .int = alias.table.capacity }, .i32_t);
        cap.int_lit = true;
        return cap;
    }
    if (std.mem.eql(u8, field, "len") or std.mem.eql(u8, field, "count")) {
        if (alias.table.is_workgroup) return low.unsupported(field_tok, "`@workgroup hull` has no runtime `.len`", "Workgroup SRAM arrays have fixed compile-time sizes.");
        if (alias.table.is_uniform) return low.unsupported(field_tok, "`uniform hull` has no runtime `.len`", "Uniform buffers have fixed std140 fields.");
        return .{ .text = try low.text("i32({s}._len)", .{alias.binding}), .ty = .i32_t, .stable = true };
    }
    if (std.mem.eql(u8, field, "order")) {
        return low.unsupported(field_tok, "`order` is not available in GPU functions", "Copy the order into a u32 column from an `action`.");
    }
    const col = alias.table.findColumn(field) orelse return low.fail(field_tok, error.UnknownColumn, "unknown table column");
    if (!(low.allowsRichColumns() and col.elem_type == .mat4_t)) {
        if (ir.compute_sig.unsupportedColumn(col.elem_type)) |why| return low.unsupported(field_tok, why.message, why.hint);
    }

    const is_array = col.is_array or col.len > 1;
    var place = if (alias.table.is_workgroup)
        try low.text("_wg_{s}_{s}", .{ alias.table.name, col.name })
    else
        try low.text("{s}.{s}", .{ alias.binding, col.name });
    if (low.accept(.l_bracket)) {
        const index = try parseIndex(low, col.len);
        if (is_array) {
            place = try low.text("{s}[{s}]", .{ place, index.text });
        } else if (index.value == null) {
            return low.unsupported(field_tok, "scalar column has a variable index", "Remove the index, or declare the column as an array.");
        }
    } else if (is_array) {
        place = try low.text("{s}[0]", .{place});
    }

    const ty: Ty = switch (col.elem_type) {
        .f16_t => .f16_t,
        .f32_t => .f32_t,
        .i32_t => .i32_t,
        .vec2_t => .vec2_t,
        .vec3_t => .vec3_t,
        .vec4_t, .quat_t => .vec4_t,
        .vec2h_t => .vec2h_t,
        .vec3h_t => .vec3h_t,
        .vec4h_t => .vec4h_t,
        .mat4_t => .mat4_t,
        else => .u32_t,
    };
    if (ty.isHalf()) low.uses_f16 = true;
    const e: Expr = .{ .text = place, .ty = ty, .place = if (alias.is_writable) .writable else .immutable_table };
    if (col.is_atomic and !low.isRenderStage()) return .{
        .text = try low.text("{s}(&{s})", .{ try low.callee(field_tok, "atomicLoad"), place }),
        .ty = ty,
        .place = e.place,
        .atomic_place = place,
    };
    if (ty.lanes() == 0 or low.allowsRichColumns() or alias.table.is_workgroup) return e;
    if (!low.accept(.dot)) {
        return low.unsupported(field_tok, "vector column is used without a component", "Select one component, for example `.x`.");
    }
    const lane_tok = try low.expectWord("expected a component name after `.`");
    if (low.sliceAt(lane_tok).len != 1) {
        return low.unsupported(lane_tok, "vector column access needs a single component", "Read `.x`, `.y`, `.z`, and `.w` separately.");
    }
    return parseComponent(low, lane_tok, e);
}
