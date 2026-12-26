//! Pure Layer 1 expression lowering for `.hull` `pub action` / helper `fn` -> Rust.
//! Supports SoA table column reads (scalar, array, vector lanes, packed sub-32-bit, 64-bit),
//! wrapping integer ops matching Wasm32/64, enum discriminants, inline `if` expressions,
//! `@shared fn` and helper calls (with automatic global-table forwarding), and all math/bitcast/f16 builtins.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const emit_wasm = @import("hull_emit_wasm");
const rust_layout = @import("rust_layout.zig");
const mh = @import("rust_math_helpers.zig");
const act_mod = @import("rust_action.zig");
const stmt_mod = @import("rust_action_stmt.zig");

const pir = emit_wasm.wasm_prog_ir;
const ActionLowerer = stmt_mod.ActionLowerer;
const ActionError = act_mod.ActionError;
const ActionHelper = act_mod.ActionHelper;
const ActionTy = act_mod.ActionTy;
const AExpr = act_mod.AExpr;
const WrapKind = enum(u8) { none, add, sub, mul, shl, shr };

pub const AssignOp = struct { text: []const u8, tok_count: usize, wrap: WrapKind = .none };
const BinOp = struct { text: []const u8, prec: u8, tok_count: usize, non_assoc: bool = false, wrap: WrapKind = .none };

pub fn wrapMethod(k: WrapKind) []const u8 {
    return switch (k) {
        .add => "wrapping_add", .sub => "wrapping_sub", .mul => "wrapping_mul",
        .shl => "wrapping_shl", .shr => "wrapping_shr", .none => unreachable,
    };
}

pub fn peekAssignOp(low: *ActionLowerer) ?AssignOp {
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
        .percent => if (adj and low.tags[p + 1] == .eq) .{ .text = "%=", .tok_count = 2 } else null,
        .pipe => if (adj and low.tags[p + 1] == .eq) .{ .text = "|=", .tok_count = 2 } else null,
        .amp => if (adj and low.tags[p + 1] == .eq) .{ .text = "&=", .tok_count = 2 } else null,
        .lt => if (adj and low.tags[p + 1] == .lt_eq) .{ .text = "<<=", .tok_count = 2, .wrap = .shl } else null,
        .gt => if (adj and low.tags[p + 1] == .gt_eq) .{ .text = ">>=", .tok_count = 2, .wrap = .shr } else null,
        else => null,
    };
}

fn peekBinOp(low: *ActionLowerer) ?BinOp {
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
        .lt => if (adj and low.tags[p + 1] == .lt) .{ .text = "<<", .prec = 8, .tok_count = 2, .wrap = .shl }
            else if (adj and low.tags[p + 1] == .lt_eq) null else .{ .text = "<", .prec = 7, .tok_count = 1 },
        .gt => if (adj and low.tags[p + 1] == .gt) .{ .text = ">>", .prec = 8, .tok_count = 2, .wrap = .shr }
            else if (adj and low.tags[p + 1] == .gt_eq) null else .{ .text = ">", .prec = 7, .tok_count = 1 },
        .plus => .{ .text = "+", .prec = 9, .tok_count = 1, .wrap = .add },
        .minus => .{ .text = "-", .prec = 9, .tok_count = 1, .non_assoc = true, .wrap = .sub },
        .star => if (adj and low.tags[p + 1] == .eq) null else .{ .text = "*", .prec = 10, .tok_count = 1, .wrap = .mul },
        .slash => if (adj and low.tags[p + 1] == .eq) null else .{ .text = "/", .prec = 10, .tok_count = 1, .non_assoc = true },
        .percent => .{ .text = "%", .prec = 10, .tok_count = 1, .non_assoc = true },
        else => null,
    };
}

pub fn coerce(arena: std.mem.Allocator, e: AExpr, target: ActionTy) ActionError!AExpr {
    if (target == .unknown or target == .void_t or e.ty == target) return e;
    if (target == .bool_t) {
        const txt = if (e.ty.isFloat())
            try std.fmt.allocPrint(arena, "(({s}) != 0.0)", .{e.text})
        else
            try std.fmt.allocPrint(arena, "(({s}) != 0)", .{e.text});
        return .{ .text = txt, .prec = 20, .ty = .bool_t };
    }
    if (e.ty == .int_lit and e.text.len > 0 and e.text[0] == '-' and target.isUnsigned()) {
        const st = if (target == .u64_t) "i64" else "i32";
        return .{ .text = try std.fmt.allocPrint(arena, "((({s}) as {s}) as {s})", .{ e.text, st, target.rustName() }), .prec = 20, .ty = target };
    }
    return .{ .text = try std.fmt.allocPrint(arena, "(({s}) as {s})", .{ e.text, target.rustName() }), .prec = 20, .ty = target };
}

pub fn parseExpr(low: *ActionLowerer, min_prec: u8, expected: ?ActionTy) ActionError!AExpr {
    var lhs = try parseUnary(low, expected);
    while (true) {
        const op = peekBinOp(low) orelse break;
        if (op.prec < min_prec) break;
        low.pos += op.tok_count;
        const rhs_hint: ?ActionTy = if (op.prec <= 2) .bool_t else if (lhs.ty.isNumeric()) lhs.ty else expected;
        var rhs = try parseExpr(low, op.prec + 1, rhs_hint);

        if (op.prec <= 2) {
            lhs = try coerce(low.arena, lhs, .bool_t);
            rhs = try coerce(low.arena, rhs, .bool_t);
        } else if (lhs.ty == .f64_t or rhs.ty == .f64_t) {
            lhs = try coerce(low.arena, lhs, .f64_t);
            rhs = try coerce(low.arena, rhs, .f64_t);
        } else if (lhs.ty == .f32_t or rhs.ty == .f32_t) {
            lhs = try coerce(low.arena, lhs, .f32_t);
            rhs = try coerce(low.arena, rhs, .f32_t);
        } else if (op.wrap != .none) {
            if (resolveIntTy(lhs.ty, rhs.ty, expected)) |ity| {
                const lc = try coerce(low.arena, lhs, ity);
                const meth = wrapMethod(op.wrap);
                const txt = if (op.wrap == .shl or op.wrap == .shr)
                    try std.fmt.allocPrint(low.arena, "({s}).{s}(({s}) as u32)", .{ lc.text, meth, rhs.text })
                else blk: {
                    const rc = try coerce(low.arena, rhs, ity);
                    break :blk try std.fmt.allocPrint(low.arena, "({s}).{s}({s})", .{ lc.text, meth, rc.text });
                };
                lhs = .{ .text = txt, .prec = 20, .ty = ity };
                continue;
            }
        } else if (resolveIntTy(lhs.ty, rhs.ty, expected)) |ity| {
            lhs = try coerce(low.arena, lhs, ity);
            rhs = try coerce(low.arena, rhs, ity);
        }

        const res_ty: ActionTy = if (op.prec == 1 or op.prec == 2 or op.prec == 6 or op.prec == 7) .bool_t else lhs.ty;
        const strict = op.prec <= 5 or op.prec == 8;
        const wl = (strict and lhs.prec < 15) or (op.prec >= 6 and op.prec <= 7 and lhs.prec <= 8) or lhs.prec < op.prec;
        const wr = (strict and rhs.prec < 15) or (op.prec >= 6 and op.prec <= 7 and rhs.prec <= 8) or rhs.prec < op.prec or (op.non_assoc and rhs.prec == op.prec);
        const lt = if (wl) try std.fmt.allocPrint(low.arena, "({s})", .{lhs.text}) else lhs.text;
        const rt = if (wr) try std.fmt.allocPrint(low.arena, "({s})", .{rhs.text}) else rhs.text;
        lhs = .{ .text = try std.fmt.allocPrint(low.arena, "{s} {s} {s}", .{ lt, op.text, rt }), .prec = op.prec, .ty = res_ty };
    }
    return lhs;
}

fn resolveIntTy(a: ActionTy, b: ActionTy, expected: ?ActionTy) ?ActionTy {
    if (a.isFloat() or b.isFloat()) return null;
    if (a.isInt()) return a;
    if (b.isInt()) return b;
    if (a == .int_lit and b == .int_lit) {
        if (expected) |e| if (e.isInt()) return e;
        return .i32_t;
    }
    return null;
}

fn parseUnary(low: *ActionLowerer, expected: ?ActionTy) ActionError!AExpr {
    const t = low.peek();
    if (t == .minus) {
        low.pos += 1;
        if (low.peek() == .number) return parseNegNumber(low);
        const v = try parseUnary(low, expected);
        if (v.ty.isInt()) {
            return .{ .text = try std.fmt.allocPrint(low.arena, "({s}).wrapping_neg()", .{v.text}), .prec = 20, .ty = v.ty };
        }
        if (v.ty == .int_lit) {
            const it: ActionTy = if (expected) |e| (if (e.isInt()) e else .i32_t) else .i32_t;
            return .{ .text = try std.fmt.allocPrint(low.arena, "(({s}) as {s}).wrapping_neg()", .{ v.text, it.rustName() }), .prec = 20, .ty = it };
        }
        const txt = if (v.prec >= 20) try std.fmt.allocPrint(low.arena, "-{s}", .{v.text}) else try std.fmt.allocPrint(low.arena, "-({s})", .{v.text});
        return .{ .text = txt, .prec = 15, .ty = v.ty };
    }
    if (t == .kw_not) {
        low.pos += 1;
        const v = try coerce(low.arena, try parseUnary(low, .bool_t), .bool_t);
        return .{ .text = try std.fmt.allocPrint(low.arena, "!({s})", .{v.text}), .prec = 15, .ty = .bool_t };
    }

    var val = try parsePrimary(low, expected);
    while (low.peek() == .ident and std.mem.eql(u8, low.sliceAt(low.pos), "as")) {
        low.pos += 1;
        low.skipComments();
        if (low.pos >= low.limit or !pir.isWordTag(low.tags[low.pos])) return error.UnsupportedAction;
        const target = ActionTy.fromHull(low.sliceAt(low.pos)) orelse return error.UnsupportedAction;
        low.pos += 1;
        val = try coerce(low.arena, val, target);
    }
    return val;
}

fn parseNegNumber(low: *ActionLowerer) ActionError!AExpr {
    const num = try mh.cleanNumber(low.arena, low.sliceAt(low.pos));
    low.pos += 1;
    if (mh.isFloatNumber(num)) return .{ .text = try std.fmt.allocPrint(low.arena, "-{s}", .{num}), .prec = 15, .ty = .f32_t };
    const val = mh.parseIntValue(num) orelse return error.UnsupportedAction;
    if (val == 2147483648) return .{ .text = "(-2147483648_i32)", .prec = 20, .ty = .i32_t };
    if (val > 2147483648) return .{ .text = try std.fmt.allocPrint(low.arena, "(-{s}_i64)", .{num}), .prec = 20, .ty = .i64_t };
    return .{ .text = try std.fmt.allocPrint(low.arena, "-{s}", .{num}), .prec = 15, .ty = .int_lit };
}

fn parseIfExpr(low: *ActionLowerer, expected: ?ActionTy) ActionError!AExpr {
    low.pos += 1; // `if`
    const cond = try coerce(low.arena, try parseExpr(low, 1, .bool_t), .bool_t);
    if (low.peek() != .l_brace) return error.UnsupportedAction;
    low.pos += 1;
    const then_e = try parseExpr(low, 1, expected);
    if (low.peek() != .r_brace) return error.UnsupportedAction;
    low.pos += 1;
    if (low.peek() != .kw_else) return error.UnsupportedAction;
    low.pos += 1;
    const e_hint = expected orelse (if (then_e.ty != .int_lit) then_e.ty else null);
    const else_e = if (low.peek() == .kw_if)
        try parseIfExpr(low, e_hint)
    else blk: {
        if (low.peek() != .l_brace) return error.UnsupportedAction;
        low.pos += 1;
        const ev = try parseExpr(low, 1, e_hint);
        if (low.peek() != .r_brace) return error.UnsupportedAction;
        low.pos += 1;
        break :blk ev;
    };
    const rty = if (then_e.ty != .int_lit and then_e.ty != .unknown) then_e.ty else else_e.ty;
    const tc = try coerce(low.arena, then_e, rty);
    const ec = try coerce(low.arena, else_e, rty);
    return .{ .text = try std.fmt.allocPrint(low.arena, "(if {s} {{ {s} }} else {{ {s} }})", .{ cond.text, tc.text, ec.text }), .prec = 20, .ty = rty };
}

fn parsePrimary(low: *ActionLowerer, expected: ?ActionTy) ActionError!AExpr {
    switch (low.peek()) {
        .number => {
            const raw = low.sliceAt(low.pos);
            const has_u = raw.len > 1 and raw[raw.len - 1] == 'u';
            const has_i = raw.len > 1 and raw[raw.len - 1] == 'i';
            const stripped = if (has_u or has_i) raw[0 .. raw.len - 1] else raw;
            const num = try mh.cleanNumber(low.arena, stripped);
            low.pos += 1;
            if (!has_u and !has_i and mh.isFloatNumber(num)) {
                const fty: ActionTy = if (expected == .f64_t) .f64_t else .f32_t;
                return .{ .text = num, .prec = 20, .ty = fty };
            }
            const val = mh.parseIntValue(num) orelse return error.UnsupportedAction;
            if (has_u) return .{ .text = try std.fmt.allocPrint(low.arena, "{s}_u32", .{num}), .prec = 20, .ty = .u32_t };
            if (has_i) return .{ .text = try std.fmt.allocPrint(low.arena, "{s}_i32", .{num}), .prec = 20, .ty = .i32_t };
            if (val > std.math.maxInt(u32)) return .{ .text = try std.fmt.allocPrint(low.arena, "{s}_u64", .{num}), .prec = 20, .ty = .u64_t };
            if (val > std.math.maxInt(i32)) {
                if (expected == .i32_t) return .{ .text = try std.fmt.allocPrint(low.arena, "({s}_u32 as i32)", .{num}), .prec = 20, .ty = .i32_t };
                return .{ .text = try std.fmt.allocPrint(low.arena, "{s}_u32", .{num}), .prec = 20, .ty = .u32_t };
            }
            return .{ .text = num, .prec = 20, .ty = .int_lit };
        },
        .kw_true => { low.pos += 1; return .{ .text = "true", .prec = 20, .ty = .bool_t }; },
        .kw_false => { low.pos += 1; return .{ .text = "false", .prec = 20, .ty = .bool_t }; },
        .kw_if => return parseIfExpr(low, expected),
        .l_paren => {
            low.pos += 1;
            const inner = try parseExpr(low, 1, expected);
            if (low.peek() != .r_paren) return error.UnsupportedAction;
            low.pos += 1;
            return .{ .text = try std.fmt.allocPrint(low.arena, "({s})", .{inner.text}), .prec = 20, .ty = inner.ty };
        },
        else => |tag| {
            if (!pir.isContextualIdentTag(tag)) return error.UnsupportedAction;
            const name = low.sliceAt(low.pos);
            low.pos += 1;
            if (low.peek() == .l_paren) return parseCall(low, name, expected);
            if (low.peek() == .dot) {
                if (low.findTableBinding(name)) |tb| return parseTableRead(low, tb);
                if (low.findEnumVariant(name)) |ev| return ev;
                return error.UnsupportedAction;
            }
            const loc_ty = low.var_types.get(name) orelse return error.UnsupportedAction;
            return .{ .text = try rust_layout.fmtRustIdent(low.arena, name), .prec = 20, .ty = loc_ty };
        },
    }
}

pub fn parseTableRead(low: *ActionLowerer, tb: act_mod.TableBinding) ActionError!AExpr {
    low.pos += 1; // `.`
    low.skipComments();
    if (low.pos >= low.limit or !pir.isWordTag(low.tags[low.pos])) return error.UnsupportedAction;
    const fld = low.sliceAt(low.pos);
    low.pos += 1;
    const rvar = try rust_layout.fmtRustIdent(low.arena, tb.rust_name);

    if (std.mem.eql(u8, fld, "cap")) {
        return .{ .text = try std.fmt.allocPrint(low.arena, "{d}", .{tb.table.capacity}), .prec = 20, .ty = .int_lit };
    }
    if (std.mem.eql(u8, fld, "len") or std.mem.eql(u8, fld, "count")) {
        return .{ .text = try std.fmt.allocPrint(low.arena, "({s}._len as i32)", .{rvar}), .prec = 20, .ty = .i32_t };
    }
    const ci = act_mod.findColumnIndex(tb.table, fld) orelse return error.UnsupportedAction;
    const col = &tb.table.columns.items[ci];
    const rfld = try rust_layout.fmtRustIdent(low.arena, col.name);
    var idx_text: ?[]const u8 = null;
    if (low.peek() == .l_bracket) {
        low.pos += 1;
        const idx_e = try parseExpr(low, 1, .i32_t);
        if (low.peek() != .r_bracket) return error.UnsupportedAction;
        low.pos += 1;
        idx_text = idx_e.text;
    }

    if (act_mod.isPackedSub32(col.elem_type)) {
        if (!rust_layout.packedFitsU32(tb.table, ci)) return error.UnsupportedAction;
        const words = @max(@as(u32, 1), (col.byte_size + 3) / 4);
        const slice_arg = if (words == 1)
            try std.fmt.allocPrint(low.arena, "core::slice::from_ref(&{s}.{s})", .{ rvar, rfld })
        else
            try std.fmt.allocPrint(low.arena, "&{s}.{s}", .{ rvar, rfld });
        const idx = idx_text orelse "0";
        const info = act_mod.packedLoadHelper(col.elem_type) orelse return error.UnsupportedAction;
        low.action_helpers.insert(info.helper);
        return .{ .text = try std.fmt.allocPrint(low.arena, "{s}({s}, ({s}) as usize)", .{ info.fn_name, slice_arg, idx }), .prec = 20, .ty = info.ty };
    }

    const base_expr = if (col.is_array or col.len > 1)
        try std.fmt.allocPrint(low.arena, "{s}.{s}[({s}) as usize]", .{ rvar, rfld, idx_text orelse "0" })
    else
        try std.fmt.allocPrint(low.arena, "{s}.{s}", .{ rvar, rfld });

    if (col.elem_type == .f64_t or col.elem_type == .i64_t or col.elem_type == .u64_t) {
        const h: ActionHelper = switch (col.elem_type) {
            .f64_t => .load_f64, .i64_t => .load_i64, else => .load_u64,
        };
        low.action_helpers.insert(h);
        const fname = switch (col.elem_type) {
            .f64_t => "_hull_load_f64", .i64_t => "_hull_load_i64", else => "_hull_load_u64",
        };
        const rty: ActionTy = switch (col.elem_type) {
            .f64_t => .f64_t, .i64_t => .i64_t, else => .u64_t,
        };
        return .{ .text = try std.fmt.allocPrint(low.arena, "{s}({s})", .{ fname, base_expr }), .prec = 20, .ty = rty };
    }

    if (low.peek() == .dot) {
        low.pos += 1;
        low.skipComments();
        if (low.pos >= low.limit or !pir.isWordTag(low.tags[low.pos])) return error.UnsupportedAction;
        const lane_name = low.sliceAt(low.pos);
        const lane = act_mod.vecLaneIndex(lane_name, col.elem_type) orelse return error.UnsupportedAction;
        low.pos += 1;
        return .{ .text = try std.fmt.allocPrint(low.arena, "{s}[{d}]", .{ base_expr, lane }), .prec = 20, .ty = .f32_t };
    }

    const col_ty = ActionTy.fromScalarCol(col.elem_type) orelse return error.UnsupportedAction;
    return .{ .text = base_expr, .prec = 20, .ty = col_ty };
}

fn parseCall(low: *ActionLowerer, name: []const u8, expected: ?ActionTy) ActionError!AExpr {
    low.pos += 1; // `(`
    if (std.mem.eql(u8, name, "insert") or std.mem.eql(u8, name, "alive") or
        std.mem.eql(u8, name, "delete") or std.mem.eql(u8, name, "atomic_add") or
        std.mem.eql(u8, name, "some"))
    {
        return error.UnsupportedAction;
    }

    // Direct call to another lowered action / helper fn (may take table params + implicit global tables)
    if (low.findActionSig(name)) |sig| {
        var out_args: std.ArrayList([]const u8) = .empty;
        var pi: usize = 0;
        while (low.peek() != .r_paren and low.peek() != .eof) {
            if (pi >= sig.params.len) return error.UnsupportedAction;
            const p = sig.params[pi];
            if (p.table_idx != null) {
                if (!pir.isContextualIdentTag(low.peek())) return error.UnsupportedAction;
                const arg_name = low.sliceAt(low.pos);
                low.pos += 1;
                const tb = low.findTableBinding(arg_name) orelse return error.UnsupportedAction;
                if (p.is_mut and !tb.is_mut) return error.UnsupportedAction;
                const rvar = try rust_layout.fmtRustIdent(low.arena, tb.rust_name);
                try out_args.append(low.arena, try std.fmt.allocPrint(low.arena, "{s}{s}", .{ if (p.is_mut) "&mut *" else "&*", rvar }));
            } else {
                const a = try coerce(low.arena, try parseExpr(low, 1, p.ty), p.ty);
                try out_args.append(low.arena, a.text);
            }
            pi += 1;
            if (low.peek() == .comma) {
                low.pos += 1;
                if (low.peek() == .r_paren) break;
            } else break;
        }
        if (pi != sig.params.len or low.peek() != .r_paren) return error.UnsupportedAction;
        low.pos += 1;
        for (sig.implicit_tables) |imp| {
            const tb = low.findTableBinding(imp.table.name) orelse return error.UnsupportedAction;
            if (imp.is_mut and !tb.is_mut) return error.UnsupportedAction;
            const rvar = try rust_layout.fmtRustIdent(low.arena, tb.rust_name);
            try out_args.append(low.arena, try std.fmt.allocPrint(low.arena, "{s}{s}", .{ if (imp.is_mut) "&mut *" else "&*", rvar }));
        }
        var buf: std.ArrayList(u8) = .empty;
        try buf.print(low.arena, "{s}(", .{try rust_layout.fmtRustIdent(low.arena, name)});
        for (out_args.items, 0..) |a, ai| {
            if (ai > 0) try buf.appendSlice(low.arena, ", ");
            try buf.appendSlice(low.arena, a);
        }
        try buf.append(low.arena, ')');
        return .{ .text = buf.items, .prec = 20, .ty = sig.ret_ty };
    }

    // Scalar casts (`f64`, `i64`, `u64`, `u8`, `u16`, `i8`, `i16`)
    if (std.mem.eql(u8, name, "f64") or std.mem.eql(u8, name, "i64") or std.mem.eql(u8, name, "u64") or
        std.mem.eql(u8, name, "u8") or std.mem.eql(u8, name, "u16") or std.mem.eql(u8, name, "i8") or std.mem.eql(u8, name, "i16"))
    {
        const target = ActionTy.fromHull(name) orelse return error.UnsupportedAction;
        const a = try parseExpr(low, 1, target);
        if (low.peek() == .comma) low.pos += 1;
        if (low.peek() != .r_paren) return error.UnsupportedAction;
        low.pos += 1;
        return coerce(low.arena, a, target);
    }

    // Builtins & `@shared fn` calls (delegated to `rust_math_helpers.lowerCallExpr`)
    const shared_sig = low.shared_sigs.get(name);
    const is_builtin = isKnownBuiltin(name);
    if (shared_sig == null and !is_builtin) return error.UnsupportedAction;

    var args: std.ArrayList(mh.ExprOut) = .empty;
    var ai: usize = 0;
    while (low.peek() != .r_paren and low.peek() != .eof) {
        const param_hint: ?ActionTy = if (shared_sig) |ss| (if (ai < ss.param_tys.len) ActionTy.fromMathTy(ss.param_tys[ai]) else null) else null;
        var ae = try parseExpr(low, 1, param_hint);
        if (param_hint) |pt| ae = try coerce(low.arena, ae, pt);
        const mty = ae.ty.toMathTy() orelse return error.UnsupportedAction;
        try args.append(low.arena, .{ .text = ae.text, .prec = ae.prec, .ty = mty });
        ai += 1;
        if (low.peek() == .comma) {
            low.pos += 1;
            if (low.peek() == .r_paren) break;
        } else break;
    }
    if (low.peek() != .r_paren) return error.UnsupportedAction;
    low.pos += 1;
    const exp_m = if (expected) |e| e.toMathTy() else null;
    const res = try mh.lowerCallExpr(low.arena, low.helpers, low.shared_ret_types, name, args.items, exp_m);
    return .{ .text = res.text, .prec = res.prec, .ty = ActionTy.fromMathTy(res.ty) };
}

fn isKnownBuiltin(name: []const u8) bool {
    if (mh.lookupHelper(name) != null) return true;
    const extra = [_][]const u8{
        "f32", "i32", "u32", "bool", "Vec2", "Vec3", "Vec4", "Quat", "Mat4",
        "select", "wrapping_add", "wrapping_sub", "wrapping_mul", "bitcast_u32", "bitcast_f32",
    };
    for (extra) |b| if (std.mem.eql(u8, name, b)) return true;
    return false;
}
