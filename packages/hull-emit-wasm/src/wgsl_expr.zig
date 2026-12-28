//! Typed expression parser for the `.hull` -> WGSL lowerer.
//! Mirrors `wasm_compile_expr.zig`: same precedence, literal hints, implicit coercions, and errors.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const pir = @import("wasm_prog_ir.zig");
const lit_mod = @import("wasm_literal.zig");
const binop_mod = @import("wasm_compile_binop.zig");
const val = @import("wgsl_value.zig");
const low_mod = @import("wgsl_lower.zig");
const access_mod = @import("wgsl_access.zig");
const call_mod = @import("wgsl_call.zig");
const opt_mod = @import("wgsl_expr_opt.zig");

const BinOp = binop_mod.BinOp;
const CompileError = low_mod.CompileError;
const Expr = val.Expr;
const Lowerer = low_mod.Lowerer;
const Ty = val.Ty;

pub fn parseExpr(low: *Lowerer, hint: ?Ty) CompileError!Expr {
    return parsePrec(low, 1, hint);
}

/// Parses an expression and converts it to `expected`, like `compileExprAs`.
pub fn parseExprAs(low: *Lowerer, expected: Ty) CompileError!Expr {
    low.skipComments();
    const tok = low.pos;
    const e = try parseExpr(low, scalarHint(expected));
    if (e.int_lit and e.isNegative() and expected == .u32_t) {
        return low.fail(tok, error.TypeMismatch, "negative literal used as u32");
    }
    return low.coerce(tok, e, expected);
}

/// Literals beside a vector or matrix operand are f32.
fn scalarHint(ty: Ty) ?Ty {
    return switch (ty) {
        .void_t => null,
        .vec2_t, .vec3_t, .vec4_t, .mat4_t => .f32_t,
        .vec2h_t, .vec3h_t, .vec4h_t => .f16_t,
        .vec3u_t => .u32_t,
        else => ty,
    };
}

fn parsePrec(low: *Lowerer, min_prec: u8, hint: ?Ty) CompileError!Expr {
    var lhs = try parseUnary(low, hint);
    while (true) {
        low.skipComments();
        const peeked = binop_mod.binOpAt(low.tags, low.starts, low.pos, low.limit) orelse break;
        const prec = peeked.op.prec();
        if (prec < min_prec) break;
        const op_tok = low.pos;
        low.pos += peeked.tok_count;

        const is_logical = peeked.op == .and_op or peeked.op == .or_op;
        const rhs_hint = if (is_logical) .bool_t else if (!lhs.int_lit and lhs.ty != .bool_t) scalarHint(lhs.ty) else hint;
        const rhs = try parsePrec(low, prec + 1, rhs_hint);
        lhs = try emitBinary(low, op_tok, peeked.op, lhs, rhs);
    }
    return lhs;
}

fn emitBinary(low: *Lowerer, tok: usize, op: BinOp, lhs: Expr, rhs: Expr) CompileError!Expr {
    if (lhs.ty == .void_t or rhs.ty == .void_t) return low.fail(tok, error.TypeMismatch, "operand has no value");
    if (op == .and_op or op == .or_op) {
        return join(low, op, .bool_t, try low.coerce(tok, lhs, .bool_t), try low.coerce(tok, rhs, .bool_t));
    }
    if (lhs.ty.lanes() > 0 or rhs.ty.lanes() > 0 or lhs.ty == .mat4_t or rhs.ty == .mat4_t) {
        return emitVectorOp(low, tok, op, lhs, rhs);
    }
    if (lhs.ty == .bool_t and rhs.ty == .bool_t) return emitBoolOp(low, tok, op, lhs, rhs);
    if (lhs.ty == .f16_t or rhs.ty == .f16_t) {
        if (val.isBitwise(op)) return low.fail(tok, error.TypeMismatch, "bitwise and shift operators need integer operands");
        if ((lhs.ty == .f32_t and lhs.value == null) or (rhs.ty == .f32_t and rhs.value == null)) {
            return low.failWith(tok, error.TypeMismatch, "operator mixes `f16` and `f32` operands", "Cast explicitly with `f32(x)` or `f16(x)`.");
        }
        return finishBinary(low, tok, op, .f16_t, try low.coerce(tok, lhs, .f16_t), try low.coerce(tok, rhs, .f16_t));
    }
    if (lhs.ty == .f32_t or rhs.ty == .f32_t) {
        if (val.isBitwise(op)) return low.fail(tok, error.TypeMismatch, "bitwise and shift operators need integer operands");
        return finishBinary(low, tok, op, .f32_t, try low.coerce(tok, lhs, .f32_t), try low.coerce(tok, rhs, .f32_t));
    }
    if ((lhs.ty == .bool_t and rhs.int_lit) or (rhs.ty == .bool_t and lhs.int_lit)) {
        return low.unsupported(tok, "operator mixes a bool with an integer literal", "Test the bool directly, or cast it first with `u32(flag)`.");
    }
    const ty = try resolveIntPair(low, tok, lhs, rhs);
    return finishBinary(low, tok, op, ty, try low.coerce(tok, lhs, ty), try low.coerce(tok, rhs, ty));
}

/// Common integer type of two operands. Only a literal, or a bool, adopts the other operand's type.
pub fn resolveIntPair(low: *Lowerer, tok: usize, lhs: Expr, rhs: Expr) CompileError!Ty {
    if (lhs.ty == .bool_t) return rhs.ty;
    if (rhs.ty == .bool_t) return lhs.ty;
    if (lhs.ty == rhs.ty) return lhs.ty;
    const ty: Ty = if (lhs.int_lit and !rhs.int_lit)
        rhs.ty
    else if (rhs.int_lit and !lhs.int_lit)
        lhs.ty
    else if (lhs.int_lit and rhs.int_lit)
        .u32_t
    else
        return low.fail(tok, error.TypeMismatch, "operator mixes i32 and u32 operands");
    if (ty == .u32_t and (lhs.isNegative() or rhs.isNegative())) {
        return low.fail(tok, error.TypeMismatch, "operator mixes a negative literal and a u32 operand");
    }
    return ty;
}

pub fn finishBinary(low: *Lowerer, tok: usize, op: BinOp, ty: Ty, lhs: Expr, rhs: Expr) CompileError!Expr {
    const res_ty: Ty = if (val.isComparison(op)) .bool_t else ty;
    if (ty != .f16_t) if (lhs.value) |a| if (rhs.value) |b| {
        const folded = if (ty.isFloat()) val.foldFloat(op, a.float, b.float) else val.foldInt(op, ty, a.int, b.int);
        return low.constant(folded catch |err| return failFold(low, tok, err), res_ty);
    };
    if (ty.isInt()) {
        const rhs_const: ?u32 = if (rhs.value) |b| b.int else null;
        if ((op == .div or op == .rem) and rhs_const == 0) return failFold(low, tok, error.DivideByZero);
    }
    if (!val.isComparison(op)) {
        if (try opt_mod.tryOptimizeBinary(low, op, ty, lhs, rhs)) |opt| return opt;
    }
    if (!ty.isInt()) return join(low, op, res_ty, lhs, rhs);

    if (op == .shl or op == .shr) return join(low, op, res_ty, lhs, try shiftAmount(low, tok, rhs));
    return join(low, op, res_ty, lhs, rhs);
}

/// WGSL needs a u32 shift amount and rejects a constant amount above 31. Wasm uses the low 5 bits.
pub fn shiftAmount(low: *Lowerer, tok: usize, amount: Expr) CompileError!Expr {
    if (amount.value) |v| return low.constant(.{ .int = v.int & 31 }, .u32_t);
    return low.coerce(tok, amount, .u32_t);
}

pub fn failFold(low: *Lowerer, tok: usize, err: val.FoldError) CompileError {
    return switch (err) {
        error.DivideByZero => low.unsupported(tok, "integer division by a constant zero", "Wasm traps here. Use a divisor that is not zero."),
        error.IntOverflow => low.unsupported(tok, "constant i32 division overflows", "Wasm traps here. Change one of the operands."),
        error.NonFinite => low.unsupported(tok, "constant f32 expression is infinite or NaN", "WGSL rejects constant expressions that are not finite. Change one of the operands."),
    };
}

fn emitBoolOp(low: *Lowerer, tok: usize, op: BinOp, lhs: Expr, rhs: Expr) CompileError!Expr {
    return switch (op) {
        .eq, .ne, .bit_and, .bit_or => join(low, op, .bool_t, lhs, rhs),
        .bit_xor => join(low, .ne, .bool_t, lhs, rhs),
        else => low.unsupported(tok, "operator does not accept two bool operands", "Use `and`, `or`, `==`, or `!=`, or cast with `u32(flag)`."),
    };
}

fn emitVectorOp(low: *Lowerer, tok: usize, op: BinOp, a: Expr, b: Expr) CompileError!Expr {
    if (val.isComparison(op) or val.isBitwise(op)) {
        return low.unsupported(tok, "operator does not accept vector or matrix operands", "Apply it to single components, for example `a.x < b.x`.");
    }
    const s_ty: Ty = if (a.ty.lanes() > 0) a.ty.elemTy() else if (b.ty.lanes() > 0) b.ty.elemTy() else .f32_t;
    const lhs = if (a.ty.lanes() == 0 and a.ty != .mat4_t and a.ty != s_ty and (a.ty.isInt() or a.ty == .bool_t or (s_ty == .f16_t and a.ty == .f32_t and a.value != null))) try low.coerce(tok, a, s_ty) else a;
    const rhs = if (b.ty.lanes() == 0 and b.ty != .mat4_t and b.ty != s_ty and (b.ty.isInt() or b.ty == .bool_t or (s_ty == .f16_t and b.ty == .f32_t and b.value != null))) try low.coerce(tok, b, s_ty) else b;
    const has_mat = lhs.ty == .mat4_t or rhs.ty == .mat4_t;
    const res_ty: ?Ty = if (!has_mat)
        (if (lhs.ty == rhs.ty or rhs.ty == s_ty) lhs.ty else if (lhs.ty == s_ty) rhs.ty else null)
    else if (lhs.ty == rhs.ty)
        (if (op == .add or op == .sub or op == .mul) .mat4_t else null)
    else if (op != .mul)
        null
    else if (lhs.ty == .f32_t or rhs.ty == .f32_t)
        .mat4_t
    else if (lhs.ty == .vec4_t or rhs.ty == .vec4_t)
        .vec4_t
    else
        null;
    const out_ty = res_ty orelse return low.fail(tok, error.TypeMismatch, "operator does not accept these vector or matrix types");
    if (try opt_mod.tryOptimizeVectorOp(low, op, out_ty, lhs, rhs)) |opt| return opt;
    return join(low, op, out_ty, lhs, rhs);
}

pub fn join(low: *Lowerer, op: BinOp, ty: Ty, lhs: Expr, rhs: Expr) CompileError!Expr {
    const prec = op.prec();
    // WGSL does not define a relative precedence for logical, bitwise, or shift operators.
    const strict = prec <= 5 or prec == 8;
    const min: u8 = if (strict) val.PREC_UNARY else if (prec <= 7) 9 else prec;
    const right_min = if (op == .sub or op == .div or op == .rem) prec + 1 else min;
    return .{
        .text = try low.text("{s} {s} {s}", .{ try low.operand(lhs, min), val.opText(op), try low.operand(rhs, right_min) }),
        .ty = ty,
        .prec = prec,
        .stable = lhs.stable and rhs.stable,
    };
}

fn parseUnary(low: *Lowerer, hint: ?Ty) CompileError!Expr {
    const tag = low.peek();
    const tok = low.pos;
    if (tag == .minus) {
        low.pos += 1;
        if (low.peek() == .number) return parseNumber(low, true, hint);
        return negate(low, tok, try parseUnary(low, hint));
    }
    if (tag == .kw_not) {
        low.pos += 1;
        const e = try low.coerce(tok, try parseUnary(low, .bool_t), .bool_t);
        if (e.value) |v| return low.constant(.{ .boolean = !v.boolean }, .bool_t);
        const inner = try low.operand(e, val.PREC_PRIMARY);
        return .{ .text = try low.text("!{s}", .{inner}), .ty = .bool_t, .prec = val.PREC_UNARY, .stable = e.stable };
    }
    return parsePostfix(low, hint);
}

fn negate(low: *Lowerer, tok: usize, operand: Expr) CompileError!Expr {
    if (operand.value) |v| switch (v) {
        .int => |bits| return low.constant(.{ .int = 0 -% bits }, .i32_t),
        .float => |f| return low.constant(.{ .float = -f }, .f32_t),
        .boolean => {},
    };
    const e = if (operand.ty == .u32_t) try low.coerce(tok, operand, .i32_t) else operand;
    switch (e.ty) {
        .i32_t, .f16_t, .f32_t, .vec2_t, .vec3_t, .vec4_t, .vec2h_t, .vec3h_t, .vec4h_t => {},
        else => return low.fail(tok, error.TypeMismatch, "unary `-` needs a number or a vector"),
    }
    const inner = try low.operand(e, val.PREC_PRIMARY);
    return .{ .text = try low.text("-{s}", .{inner}), .ty = e.ty, .prec = val.PREC_UNARY, .stable = e.stable };
}

/// Parses a primary expression, then vector components, vector or matrix indexes, and `as` casts.
/// The statement parser also uses it for assignment targets (see `Expr.place`).
pub fn parsePostfix(low: *Lowerer, hint: ?Ty) CompileError!Expr {
    low.skipComments();
    const start_tok = low.pos;
    var e = try parsePrimary(low, hint);
    while (true) {
        const tag = low.peek();
        const tok = low.pos;
        if (tag == .dot) {
            low.pos += 1;
            const field_tok = try low.expectWord("expected a component name after `.`");
            e = try access_mod.parseComponent(low, field_tok, e);
        } else if (tag == .l_bracket and (e.ty.lanes() > 0 or e.ty == .mat4_t)) {
            low.pos += 1;
            const len = if (e.ty == .mat4_t) 4 else e.ty.lanes();
            const index = try access_mod.parseIndex(low, len);
            e = .{
                .text = try low.text("{s}[{s}]", .{ try low.operand(e, val.PREC_PRIMARY), index.text }),
                .ty = if (e.ty == .mat4_t) .vec4_t else e.ty.elemTy(),
                .stable = e.stable and index.stable,
                .place = e.place,
            };
        } else if (tag == .ident and std.mem.eql(u8, low.sliceAt(tok), "as")) {
            low.pos += 1;
            const ty_tok = try low.expectWord("expected a type after `as`");
            const ty = Ty.fromHull(low.sliceAt(ty_tok)) orelse
                return low.unsupported(ty_tok, "cast target type does not exist in WGSL", "Cast to f32, i32, u32, or bool.");
            e = try low.coerce(start_tok, e, ty);
            e.int_lit = false;
            e.place = .none;
        } else return e;
    }
}

fn parsePrimary(low: *Lowerer, hint: ?Ty) CompileError!Expr {
    const tag = low.peek();
    switch (tag) {
        .number => return parseNumber(low, false, hint),
        .kw_true, .kw_false => {
            low.pos += 1;
            return low.constant(.{ .boolean = tag == .kw_true }, .bool_t);
        },
        .kw_none => return low.unsupported(low.pos, "`none` has no WGSL equivalent", "Use a bool or a sentinel number."),
        .kw_if => return parseIfExpr(low, hint),
        .l_paren => {
            low.pos += 1;
            var inner = try parseExpr(low, hint);
            try low.expect(.r_paren, "expected `)`");
            inner.text = try low.text("({s})", .{inner.text});
            inner.prec = val.PREC_PRIMARY;
            inner.place = .none;
            return inner;
        },
        else => {
            if (pir.isContextualIdentTag(tag)) return parseName(low);
            return low.fail(low.pos, error.InvalidSyntax, "expected an expression");
        },
    }
}

fn parseNumber(low: *Lowerer, negated: bool, hint: ?Ty) CompileError!Expr {
    const tok = low.pos;
    const raw = low.sliceAt(tok);
    low.pos += 1;
    const is_hex = std.ascii.startsWithIgnoreCase(raw, "0x");
    const is_binary = std.ascii.startsWithIgnoreCase(raw, "0b");
    if (!is_hex and !is_binary and std.mem.indexOfAny(u8, raw, ".eE") != null) return parseFloat(low, tok, raw, negated);

    const force_u32 = !is_hex and !is_binary and raw.len > 1 and raw[raw.len - 1] == 'u';
    const force_i32 = !is_hex and !is_binary and raw.len > 1 and raw[raw.len - 1] == 'i';
    const body = if (force_u32 or force_i32) raw[0 .. raw.len - 1] else raw;
    const digits = if (is_hex or is_binary) body[2..] else body;
    const magnitude = lit_mod.parseIntRadix(digits, if (is_hex) 16 else if (is_binary) 2 else 10) catch |err|
        return low.fail(tok, err, "malformed integer literal");
    const eff_hint: ?Ty = if (force_u32) .u32_t else if (force_i32) .i32_t else hint;
    if (eff_hint == .f32_t) {
        const f: f32 = @floatFromInt(magnitude);
        return low.constant(.{ .float = if (negated) -f else f }, .f32_t);
    }
    if (negated and eff_hint == .u32_t) return low.fail(tok, error.TypeMismatch, "negative literal used as u32");

    const max: u64 = if (negated) 1 << 31 else if (eff_hint == .i32_t) std.math.maxInt(i32) else std.math.maxInt(u32);
    if (magnitude > max) return low.fail(tok, error.InvalidLiteral, "integer literal does not fit 32 bits");
    const bits: u32 = @intCast(magnitude);
    const ty: Ty = if (!negated and (eff_hint == .u32_t or bits > std.math.maxInt(i32))) .u32_t else .i32_t;
    var e = try low.constant(.{ .int = if (negated) 0 -% bits else bits }, ty);
    e.int_lit = !force_u32 and !force_i32;
    return e;
}

fn parseFloat(low: *Lowerer, tok: usize, raw: []const u8, negated: bool) CompileError!Expr {
    const sign: []const u8 = if (negated) "-" else "";
    const clean = try low.text("{s}{s}", .{ sign, try std.mem.replaceOwned(u8, low.arena, raw, "_", "") });
    if (std.mem.indexOfNone(u8, clean, "0123456789.eE+-") != null) return low.fail(tok, error.InvalidLiteral, "malformed float literal");
    // Same double rounding as `wasm_literal.zig`: decimal to f64, then to f32.
    const wide = std.fmt.parseFloat(f64, clean) catch return low.fail(tok, error.InvalidLiteral, "malformed float literal");
    const f: f32 = @floatCast(wide);
    if (!std.math.isFinite(f)) return low.fail(tok, error.InvalidLiteral, "float literal does not fit f32");
    return .{
        .text = clean,
        .ty = .f32_t,
        .prec = if (negated) val.PREC_UNARY else val.PREC_PRIMARY,
        .value = .{ .float = f },
        .stable = true,
    };
}

fn parseIfExpr(low: *Lowerer, hint: ?Ty) CompileError!Expr {
    const if_tok = low.pos;
    low.pos += 1;
    const cond = try low.coerce(if_tok, try parseExpr(low, null), .bool_t);
    const atomic_adds = low.atomic_add_count;
    const then_val = try parseArm(low, hint);
    if (!low.accept(.kw_else)) {
        return low.fail(low.pos, error.InvalidSyntax, "`if` expression needs an `else` arm");
    }
    const else_hint = if (hint != null) hint else if (!then_val.int_lit) scalarHint(then_val.ty) else null;
    const else_val = if (low.peek() == .kw_if) try parseIfExpr(low, else_hint) else try parseArm(low, else_hint);

    if (low.atomic_add_count != atomic_adds) {
        return low.unsupported(if_tok, "`atomic_add` is in an arm of an `if` expression", "Use an `if` statement. WGSL `select` evaluates both arms.");
    }

    const adopts_u32 = (isNonNegativeI32Literal(then_val) and else_val.ty == .u32_t) or
        (isNonNegativeI32Literal(else_val) and then_val.ty == .u32_t);
    if (then_val.ty == .void_t or (then_val.ty != else_val.ty and !adopts_u32)) {
        return low.fail(if_tok, error.TypeMismatch, "arms of the `if` expression have different types");
    }
    if (then_val.ty == .mat4_t or then_val.ty == .struct_t) {
        return low.unsupported(if_tok, "`if` expression cannot select a matrix or struct in WGSL", "Use an `if` statement that assigns a `let mut` local.");
    }
    const ty: Ty = if (then_val.ty == else_val.ty) then_val.ty else .u32_t;
    if (cond.value) |cv| {
        return opt_mod.rvalue(try low.coerce(if_tok, if (cv.boolean) then_val else else_val, ty));
    }
    return .{
        .text = try low.text("{s}({s}, {s}, {s})", .{
            try low.callee(if_tok, "select"),
            try low.argument(try low.coerce(if_tok, else_val, ty)),
            try low.argument(try low.coerce(if_tok, then_val, ty)),
            try low.argument(cond),
        }),
        .ty = ty,
        .stable = cond.stable and then_val.stable and else_val.stable,
    };
}

fn isNonNegativeI32Literal(e: Expr) bool {
    return e.int_lit and e.ty == .i32_t and !e.isNegative();
}

fn parseArm(low: *Lowerer, hint: ?Ty) CompileError!Expr {
    try low.expect(.l_brace, "`if` expression arm needs `{ value }`");
    const e = try parseExpr(low, hint);
    try low.expect(.r_brace, "`if` expression arm must contain one value");
    return e;
}

fn parseName(low: *Lowerer) CompileError!Expr {
    const name_tok = low.pos;
    const name = low.sliceAt(name_tok);
    low.pos += 1;
    const next = low.peek();
    if (next == .l_paren) return call_mod.parseCall(low, name_tok);
    if (low.findTable(name)) |alias| {
        if (next == .dot) return access_mod.parseTableAccess(low, alias);
        if (low.findLocal(name) == null) return low.fail(name_tok, error.TypeMismatch, "table used as a value");
    }
    const local = low.findLocal(name) orelse {
        if (next == .dot) return low.failWith(name_tok, error.UnknownIdentifier, "unknown table, vector, or enum in a GPU function", "Pass the table as a parameter. Replace enum variants with u32 literals.");
        return low.fail(name_tok, error.UnknownIdentifier, "unknown identifier");
    };
    return .{
        .text = name,
        .ty = local.ty,
        .stable = !local.is_mut,
        .place = if (local.is_mut) .writable else .immutable_local,
        .struct_idx = local.struct_idx,
    };
}
