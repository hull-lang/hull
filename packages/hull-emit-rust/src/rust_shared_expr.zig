//! Pure Layer 1 expression parser & Rust emitter for `.hull` `@shared fn` bodies.
//! Fails closed (`error.UnsupportedSyntax`) on unsupported tokens and emits wrapping
//! integer arithmetic (`wrapping_add`/`sub`/`mul`/`neg`/`shl`/`shr`) for exact Wasm32 parity.
//! Pure Layer 1: imports ONLY `std`, `rust_layout.zig`, `rust_math_helpers.zig`, `rust_shared_fn.zig`.

const std = @import("std");
const rust_layout = @import("rust_layout.zig");
const mh = @import("rust_math_helpers.zig");
const fn_mod = @import("rust_shared_fn.zig");

const Lowerer = fn_mod.Lowerer;
const ExprType = mh.ExprType;
const ExprOut = mh.ExprOut;

pub const LowerError = std.mem.Allocator.Error || error{UnsupportedSyntax};
pub const WrapKind = enum(u8) { none, add, sub, mul, shl, shr };

pub const AssignOp = struct {
    text: []const u8,
    tok_count: usize,
    wrap: WrapKind = .none,
};

pub const BinOp = struct {
    text: []const u8,
    prec: u8,
    tok_count: usize,
    non_assoc: bool = false,
    wrap_kind: WrapKind = .none,
};

pub fn wrapMethodName(kind: WrapKind) []const u8 {
    return switch (kind) {
        .add => "wrapping_add",
        .sub => "wrapping_sub",
        .mul => "wrapping_mul",
        .shl => "wrapping_shl",
        .shr => "wrapping_shr",
        .none => unreachable,
    };
}

pub fn emitAssign(low: *Lowerer, lhs: ExprOut, aop: AssignOp, rhs: ExprOut) std.mem.Allocator.Error!void {
    if (aop.wrap != .none and mh.isIntType(lhs.ty)) {
        const meth = wrapMethodName(aop.wrap);
        if (aop.wrap == .shl or aop.wrap == .shr) {
            try low.out.print(low.gpa, "{s} = ({s}).{s}(({s}) as u32);\n", .{ lhs.text, lhs.text, meth, rhs.text });
        } else {
            try low.out.print(low.gpa, "{s} = ({s}).{s}({s});\n", .{ lhs.text, lhs.text, meth, rhs.text });
        }
        return;
    }
    try low.out.print(low.gpa, "{s} {s} {s};\n", .{ lhs.text, aop.text, rhs.text });
}

pub fn peekAssignOp(low: *Lowerer) ?AssignOp {
    low.skipComments();
    if (low.pos >= low.limit) return null;
    const p = low.pos;
    const adj = p + 1 < low.limit and low.starts[p] + 1 == low.starts[p + 1];
    return switch (low.tags[p]) {
        .eq => .{ .text = "=", .tok_count = 1 },
        .plus_eq => .{ .text = "+=", .tok_count = 1, .wrap = .add },
        .minus_eq => .{ .text = "-=", .tok_count = 1, .wrap = .sub },
        .caret_eq => .{ .text = "^=", .tok_count = 1 },
        .star => if (adj and low.tags[p + 1] == .eq) .{ .text = "*=", .tok_count = 2, .wrap = .mul } else null,
        .slash => if (adj and low.tags[p + 1] == .eq) .{ .text = "/=", .tok_count = 2 } else null,
        .pipe => if (adj and low.tags[p + 1] == .eq) .{ .text = "|=", .tok_count = 2 } else null,
        .amp => if (adj and low.tags[p + 1] == .eq) .{ .text = "&=", .tok_count = 2 } else null,
        .lt => if (adj and low.tags[p + 1] == .lt_eq) .{ .text = "<<=", .tok_count = 2, .wrap = .shl } else null,
        .gt => if (adj and low.tags[p + 1] == .gt_eq) .{ .text = ">>=", .tok_count = 2, .wrap = .shr } else null,
        else => null,
    };
}

pub fn peekBinOp(low: *Lowerer) ?BinOp {
    low.skipComments();
    if (low.pos >= low.limit) return null;
    const p = low.pos;
    const adj = p + 1 < low.limit and low.starts[p] + 1 == low.starts[p + 1];
    return switch (low.tags[p]) {
        .kw_or => .{ .text = "||", .prec = 1, .tok_count = 1 },
        .kw_and => .{ .text = "&&", .prec = 2, .tok_count = 1 },
        .pipe => if (adj and low.tags[p + 1] == .eq) null else .{ .text = "|", .prec = 3, .tok_count = 1 },
        .caret => .{ .text = "^", .prec = 4, .tok_count = 1 },
        .amp => if (adj and low.tags[p + 1] == .eq) null else .{ .text = "&", .prec = 5, .tok_count = 1 },
        .eq_eq => .{ .text = "==", .prec = 6, .tok_count = 1 },
        .bang_eq => .{ .text = "!=", .prec = 6, .tok_count = 1 },
        .lt_eq => .{ .text = "<=", .prec = 7, .tok_count = 1 },
        .gt_eq => .{ .text = ">=", .prec = 7, .tok_count = 1 },
        .lt => if (adj and low.tags[p + 1] == .lt)
            .{ .text = "<<", .prec = 8, .tok_count = 2, .wrap_kind = .shl }
        else if (adj and low.tags[p + 1] == .lt_eq)
            null
        else
            .{ .text = "<", .prec = 7, .tok_count = 1 },
        .gt => if (adj and low.tags[p + 1] == .gt)
            .{ .text = ">>", .prec = 8, .tok_count = 2, .wrap_kind = .shr }
        else if (adj and low.tags[p + 1] == .gt_eq)
            null
        else
            .{ .text = ">", .prec = 7, .tok_count = 1 },
        .plus => .{ .text = "+", .prec = 9, .tok_count = 1, .wrap_kind = .add },
        .minus => .{ .text = "-", .prec = 9, .tok_count = 1, .non_assoc = true, .wrap_kind = .sub },
        .star => if (adj and low.tags[p + 1] == .eq) null else .{ .text = "*", .prec = 10, .tok_count = 1, .wrap_kind = .mul },
        .slash => if (adj and low.tags[p + 1] == .eq) null else .{ .text = "/", .prec = 10, .tok_count = 1, .non_assoc = true },
        .percent => .{ .text = "%", .prec = 10, .tok_count = 1, .non_assoc = true },
        else => null,
    };
}

pub fn parseExpr(low: *Lowerer, min_prec: u8, expected: ?ExprType) LowerError!ExprOut {
    var lhs = try parseUnary(low, expected);
    while (true) {
        const op = peekBinOp(low) orelse break;
        if (op.prec < min_prec) break;
        low.pos += op.tok_count;
        const rhs_hint: ?ExprType = if (mh.isIntType(lhs.ty)) lhs.ty else expected;
        const rhs = try parseExpr(low, op.prec + 1, rhs_hint);

        if (op.wrap_kind != .none) {
            if (mh.resolveIntOpType(lhs.ty, rhs.ty, expected)) |int_ty| {
                lhs = try emitWrappingBinOp(low.arena, op.wrap_kind, int_ty, lhs, rhs);
                continue;
            }
        }

        const res_ty: ExprType = if (op.prec == 1 or op.prec == 2 or op.prec == 6 or op.prec == 7)
            .bool_t
        else if (lhs.ty == .f32_t or rhs.ty == .f32_t)
            .f32_t
        else if (mh.isIntType(lhs.ty))
            lhs.ty
        else if (mh.isIntType(rhs.ty))
            rhs.ty
        else if (lhs.ty != .unknown)
            lhs.ty
        else
            rhs.ty;

        const strict = op.prec <= 5 or op.prec == 8;
        const wrap_l = (strict and lhs.prec < 15) or (op.prec >= 6 and op.prec <= 7 and lhs.prec <= 8) or lhs.prec < op.prec;
        const wrap_r = (strict and rhs.prec < 15) or (op.prec >= 6 and op.prec <= 7 and rhs.prec <= 8) or rhs.prec < op.prec or (op.non_assoc and rhs.prec == op.prec);
        const lt = if (wrap_l) try std.fmt.allocPrint(low.arena, "({s})", .{lhs.text}) else lhs.text;
        const rt = if (wrap_r) try std.fmt.allocPrint(low.arena, "({s})", .{rhs.text}) else rhs.text;
        lhs = .{ .text = try std.fmt.allocPrint(low.arena, "{s} {s} {s}", .{ lt, op.text, rt }), .prec = op.prec, .ty = res_ty };
    }
    return lhs;
}

fn emitWrappingBinOp(arena: std.mem.Allocator, kind: WrapKind, int_ty: ExprType, lhs: ExprOut, rhs: ExprOut) LowerError!ExprOut {
    const lhs_txt = if (lhs.ty == .int_lit)
        try std.fmt.allocPrint(arena, "(({s}) as {s})", .{ lhs.text, mh.rustIntName(int_ty) })
    else
        try std.fmt.allocPrint(arena, "({s})", .{lhs.text});
    const meth = wrapMethodName(kind);
    const text = if (kind == .shl or kind == .shr)
        try std.fmt.allocPrint(arena, "{s}.{s}(({s}) as u32)", .{ lhs_txt, meth, rhs.text })
    else
        try std.fmt.allocPrint(arena, "{s}.{s}({s})", .{ lhs_txt, meth, rhs.text });
    return .{ .text = text, .prec = 20, .ty = int_ty };
}

pub fn parseUnary(low: *Lowerer, expected: ?ExprType) LowerError!ExprOut {
    const t = low.peek();
    if (t == .minus) {
        low.pos += 1;
        if (low.peek() == .number) return parseNegatedNumber(low);
        const v = try parseUnary(low, expected);
        if (mh.isIntType(v.ty)) {
            return .{ .text = try std.fmt.allocPrint(low.arena, "({s}).wrapping_neg()", .{v.text}), .prec = 20, .ty = v.ty };
        }
        if (v.ty == .int_lit) {
            const it: ExprType = if (expected == .u32_t) .u32_t else .i32_t;
            return .{ .text = try std.fmt.allocPrint(low.arena, "(({s}) as {s}).wrapping_neg()", .{ v.text, mh.rustIntName(it) }), .prec = 20, .ty = it };
        }
        const txt = if (v.prec >= 20)
            try std.fmt.allocPrint(low.arena, "-{s}", .{v.text})
        else
            try std.fmt.allocPrint(low.arena, "-({s})", .{v.text});
        return .{ .text = txt, .prec = 15, .ty = v.ty };
    }
    if (t == .kw_not) {
        low.pos += 1;
        const v = try parseUnary(low, .bool_t);
        const txt = if (v.prec >= 20)
            try std.fmt.allocPrint(low.arena, "!{s}", .{v.text})
        else
            try std.fmt.allocPrint(low.arena, "!({s})", .{v.text});
        return .{ .text = txt, .prec = 15, .ty = .bool_t };
    }

    var val = try parsePrimary(low, expected);
    while (true) {
        const p = low.peek();
        if (p == .dot) {
            low.pos += 1;
            low.skipComments();
            if (low.pos >= low.limit or low.tags[low.pos] != .ident) return error.UnsupportedSyntax;
            const fld = low.sliceAt(low.pos);
            low.pos += 1;
            if (fld.len == 1 and (fld[0] == 'x' or fld[0] == 'y' or fld[0] == 'z' or fld[0] == 'w')) {
                const idx: u8 = switch (fld[0]) { 'x' => 0, 'y' => 1, 'z' => 2, else => 3 };
                val = .{ .text = try std.fmt.allocPrint(low.arena, "{s}[{d}]", .{ val.text, idx }), .prec = 20, .ty = .f32_t };
            } else {
                const rfld = try rust_layout.fmtRustIdent(low.arena, fld);
                val = .{ .text = try std.fmt.allocPrint(low.arena, "{s}.{s}", .{ val.text, rfld }), .prec = 20, .ty = .unknown };
            }
        } else if (p == .l_bracket) {
            low.pos += 1;
            const idx_e = try parseExpr(low, 1, null);
            if (low.peek() != .r_bracket) return error.UnsupportedSyntax;
            low.pos += 1;
            const elem_ty: ExprType = switch (val.ty) {
                .vec2_t, .vec3_t, .vec4_t => .f32_t,
                .mat4_t => .vec4_t,
                else => .unknown,
            };
            val = .{ .text = try std.fmt.allocPrint(low.arena, "{s}[({s}) as usize]", .{ val.text, idx_e.text }), .prec = 20, .ty = elem_ty };
        } else if (p == .ident and std.mem.eql(u8, low.sliceAt(low.pos), "as")) {
            low.pos += 1;
            low.skipComments();
            if (low.pos >= low.limit or low.tags[low.pos] != .ident) return error.UnsupportedSyntax;
            const raw_ty = low.sliceAt(low.pos);
            low.pos += 1;
            const mapped = mh.mapRustType(raw_ty) orelse return error.UnsupportedSyntax;
            val = .{ .text = try std.fmt.allocPrint(low.arena, "(({s}) as {s})", .{ val.text, mapped }), .prec = 20, .ty = mh.parseExprType(raw_ty) };
        } else {
            break;
        }
    }
    return val;
}

fn parseNegatedNumber(low: *Lowerer) LowerError!ExprOut {
    const raw = low.sliceAt(low.pos);
    if (raw.len > 1 and raw[raw.len - 1] == 'u') return error.UnsupportedSyntax;
    const has_i = raw.len > 1 and raw[raw.len - 1] == 'i';
    const stripped = if (has_i) raw[0 .. raw.len - 1] else raw;
    const num = try mh.cleanNumber(low.arena, stripped);
    low.pos += 1;
    if (!has_i and mh.isFloatNumber(num)) {
        return .{ .text = try std.fmt.allocPrint(low.arena, "-{s}", .{num}), .prec = 15, .ty = .f32_t };
    }
    const val = mh.parseIntValue(num) orelse return error.UnsupportedSyntax;
    if (val == 2147483648) return .{ .text = "(-2147483648_i32)", .prec = 20, .ty = .i32_t };
    if (val > 2147483648) return error.UnsupportedSyntax;
    if (has_i) return .{ .text = try std.fmt.allocPrint(low.arena, "-{d}_i32", .{val}), .prec = 15, .ty = .i32_t };
    return .{ .text = try std.fmt.allocPrint(low.arena, "-{d}", .{val}), .prec = 15, .ty = .int_lit };
}

pub fn parsePrimary(low: *Lowerer, expected: ?ExprType) LowerError!ExprOut {
    switch (low.peek()) {
        .number => {
            const raw = low.sliceAt(low.pos);
            const has_u = raw.len > 1 and raw[raw.len - 1] == 'u';
            const has_i = raw.len > 1 and raw[raw.len - 1] == 'i';
            const stripped = if (has_u or has_i) raw[0 .. raw.len - 1] else raw;
            const num = try mh.cleanNumber(low.arena, stripped);
            low.pos += 1;
            if (!has_u and !has_i and mh.isFloatNumber(num)) return .{ .text = num, .prec = 20, .ty = .f32_t };
            const val = mh.parseIntValue(num) orelse return error.UnsupportedSyntax;
            if (has_u) {
                if (val > std.math.maxInt(u32)) return error.UnsupportedSyntax;
                return .{ .text = try std.fmt.allocPrint(low.arena, "{d}_u32", .{val}), .prec = 20, .ty = .u32_t };
            }
            if (has_i) {
                if (val > std.math.maxInt(i32)) return error.UnsupportedSyntax;
                return .{ .text = try std.fmt.allocPrint(low.arena, "{d}_i32", .{val}), .prec = 20, .ty = .i32_t };
            }
            if (val > std.math.maxInt(i32) and val <= std.math.maxInt(u32)) {
                if (expected == .i32_t) {
                    return .{ .text = try std.fmt.allocPrint(low.arena, "({s}_u32 as i32)", .{num}), .prec = 20, .ty = .i32_t };
                }
                return .{ .text = try std.fmt.allocPrint(low.arena, "{s}_u32", .{num}), .prec = 20, .ty = .u32_t };
            }
            return .{ .text = num, .prec = 20, .ty = .int_lit };
        },
        .kw_true => {
            low.pos += 1;
            return .{ .text = "true", .prec = 20, .ty = .bool_t };
        },
        .kw_false => {
            low.pos += 1;
            return .{ .text = "false", .prec = 20, .ty = .bool_t };
        },
        .l_paren => {
            low.pos += 1;
            const inner = try parseExpr(low, 1, expected);
            if (low.peek() != .r_paren) return error.UnsupportedSyntax;
            low.pos += 1;
            return .{ .text = try std.fmt.allocPrint(low.arena, "({s})", .{inner.text}), .prec = 20, .ty = inner.ty };
        },
        .ident => {
            const name = low.sliceAt(low.pos);
            low.pos += 1;
            if (low.peek() == .l_paren) {
                low.pos += 1;
                var args: std.ArrayList(ExprOut) = .empty;
                while (low.peek() != .r_paren and low.peek() != .eof) {
                    try args.append(low.arena, try parseExpr(low, 1, null));
                    if (low.peek() == .comma) {
                        low.pos += 1;
                        if (low.peek() == .r_paren) break;
                    } else break;
                }
                if (low.peek() != .r_paren) return error.UnsupportedSyntax;
                low.pos += 1;
                return mh.lowerCallExpr(low.arena, low.helpers, low.fn_ret_types, name, args.items, expected);
            }
            const rname = try rust_layout.fmtRustIdent(low.arena, name);
            return .{ .text = rname, .prec = 20, .ty = low.var_types.get(name) orelse .unknown };
        },
        else => return error.UnsupportedSyntax,
    }
}
