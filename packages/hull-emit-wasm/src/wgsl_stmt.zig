//! Statement lowering for the `.hull` -> WGSL lowerer: `let`, assignment, `if`, `for`, `while`,
//! `break`, `continue`, `return`, blocks, and call statements.
//! Every emit function returns true when control can reach the next statement.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const pir = @import("wasm_prog_ir.zig");
const val = @import("wgsl_value.zig");
const low_mod = @import("wgsl_lower.zig");
const expr_mod = @import("wgsl_expr.zig");
const loop_u32 = @import("wgsl_loop_u32.zig");
const unroll_mod = @import("wgsl_unroll.zig");

const lexer = syntax.lexer;
const AssignTok = ir.tok_util.AssignTok;
const CompileError = low_mod.CompileError;
const Expr = val.Expr;
const Lowerer = low_mod.Lowerer;
const Ty = val.Ty;

/// Lowers a complete function body at indent level 1. The function parameters are already in scope.
pub fn emitBody(low: *Lowerer) CompileError!void {
    _ = try emitBodyAt(low, 1);
}

/// Lowers a complete function body at explicit indent `depth`, returning whether control falls through.
pub fn emitBodyAt(low: *Lowerer, depth: usize) CompileError!bool {
    const falls_through = try emitStmts(low, depth);
    if (low.peek() != .eof) return low.fail(low.pos, error.InvalidSyntax, "unexpected `}` in function body");
    if (falls_through and low.ret_ty != .void_t) {
        return low.failWith(low.limit, error.InvalidSyntax, "function can end without returning a value", "Add a final `return`.");
    }
    return falls_through;
}

fn emitStmts(low: *Lowerer, depth: usize) CompileError!bool {
    var falls_through = true;
    while (low.peek() != .eof and low.peek() != .r_brace) {
        if (!try emitStmt(low, depth)) falls_through = false;
    }
    return falls_through;
}

/// Emits the contents of `{ ... }` and the closing brace line prefix, without a line break.
fn emitBlock(low: *Lowerer, depth: usize) CompileError!bool {
    try low.expect(.l_brace, "expected `{`");
    try low.write("{{\n", .{});
    low.pushScope();
    const falls_through = try emitStmts(low, depth + 1);
    low.popScope();
    try low.expect(.r_brace, "expected `}`");
    try low.writeIndent(depth);
    try low.write("}}", .{});
    return falls_through;
}

fn emitStmt(low: *Lowerer, depth: usize) CompileError!bool {
    const tag = low.peek();
    const tok = low.pos;
    switch (tag) {
        .kw_let => {
            try emitLet(low, depth);
            return true;
        },
        .kw_if => {
            try low.writeIndent(depth);
            const falls_through = try emitIf(low, depth);
            try low.write("\n", .{});
            return falls_through;
        },
        .kw_for => {
            try emitFor(low, depth);
            return true;
        },
        .kw_return => {
            try emitReturn(low, depth);
            return false;
        },
        .l_brace => {
            try low.writeIndent(depth);
            const falls_through = try emitBlock(low, depth);
            try low.write("\n", .{});
            return falls_through;
        },
        .kw_assert => return low.unsupported(tok, "`assert` is not available in GPU functions", "Assert in an `action`. A GPU invocation cannot trap."),
        .kw_emit, .kw_dispatch => return low.unsupported(tok, "`emit` and `dispatch` are not available in GPU functions", "Move host effects to an `action`."),
        else => {},
    }
    if (tag == .ident) {
        const word = low.sliceAt(tok);
        if (std.mem.eql(u8, word, "while")) {
            try emitWhile(low, depth);
            return true;
        }
        if (std.mem.eql(u8, word, "discard")) {
            low.pos += 1;
            if (low.stage != .fragment and low.stage != .gpu_fn_fragment) {
                return low.unsupported(tok, "`discard` is only valid inside a `@fragment fn` or fragment-only `@gpu_fn`", "Remove `discard` or move it into a `@fragment fn` or fragment-only `@gpu_fn`.");
            }
            try low.writeIndent(depth);
            try low.write("discard;\n", .{});
            return true;
        }
        if (std.mem.eql(u8, word, "break") or std.mem.eql(u8, word, "continue")) {
            low.pos += 1;
            if (low.loop_depth == 0) return low.fail(tok, error.InvalidSyntax, "`break` and `continue` need an enclosing loop");
            low.has_loop_exit = true;
            try low.writeIndent(depth);
            try low.write("{s};\n", .{word});
            return false;
        }
    }
    if (!pir.isContextualIdentTag(tag)) return low.fail(tok, error.InvalidSyntax, "statement is not supported in a GPU function");
    try emitAssignOrCall(low, depth);
    return true;
}

fn emitLet(low: *Lowerer, depth: usize) CompileError!void {
    low.pos += 1;
    const is_mut = low.accept(.kw_mut);
    const name_tok = try low.expectWord("expected a name after `let`");

    var declared: ?Ty = null;
    var declared_struct: ?u16 = null;
    if (low.accept(.colon)) {
        low.skipComments();
        const ty_tok = low.pos;
        const ty_name = low.sliceAt(ty_tok);
        if (Ty.fromHull(ty_name)) |ty| {
            declared = ty;
        } else if (low.findVarying(ty_name)) |vi| {
            declared = .struct_t;
            declared_struct = vi;
        } else {
            return low.unsupported(ty_tok, "local type does not exist in WGSL", "Use f32, i32, u32, bool, Vec2, Vec3, Vec4, Quat, Mat4, or a `@varying struct`.");
        }
        low.pos += 1;
    }

    const keyword: []const u8 = if (is_mut) "var" else "let";
    const name = low.sliceAt(name_tok);
    if (!low.accept(.eq)) {
        const ty = declared orelse .i32_t;
        const wgsl_ty = if (declared_struct) |vi| low.varyings[vi].name else ty.wgsl();
        try low.declareLocalStruct(name_tok, ty, declared_struct, is_mut);
        try low.writeIndent(depth);
        return low.write("{s} {s}: {s} = {s}();\n", .{ keyword, name, wgsl_ty, wgsl_ty });
    }
    const init = if (declared) |ty| try expr_mod.parseExprAs(low, ty) else try expr_mod.parseExpr(low, null);
    if (init.ty == .void_t) return low.fail(name_tok, error.TypeMismatch, "initializer has no value");
    if (declared_struct) |vi| if (init.struct_idx != vi) return low.fail(name_tok, error.TypeMismatch, "initializer struct type does not match annotation");
    try low.declareLocalStruct(name_tok, init.ty, init.struct_idx orelse declared_struct, is_mut);
    try low.writeIndent(depth);
    if (declared) |ty| {
        const wgsl_ty = if (declared_struct) |vi| low.varyings[vi].name else ty.wgsl();
        return low.write("{s} {s}: {s} = {s};\n", .{ keyword, name, wgsl_ty, init.text });
    }
    return low.write("{s} {s} = {s};\n", .{ keyword, name, init.text });
}

fn parseCondition(low: *Lowerer) CompileError!Expr {
    low.skipComments();
    const tok = low.pos;
    return low.coerce(tok, try expr_mod.parseExpr(low, null), .bool_t);
}

fn emitIf(low: *Lowerer, depth: usize) CompileError!bool {
    low.pos += 1;
    try low.write("if ({s}) ", .{(try parseCondition(low)).text});
    const then_falls = try emitBlock(low, depth);
    if (!low.accept(.kw_else)) return true;
    try low.write(" else ", .{});
    const else_falls = if (low.peek() == .kw_if) try emitIf(low, depth) else try emitBlock(low, depth);
    return then_falls or else_falls;
}

fn emitWhile(low: *Lowerer, depth: usize) CompileError!void {
    low.pos += 1;
    low.loop_has_inner_loop = true;
    const cond = try parseCondition(low);
    try low.writeIndent(depth);
    try low.write("while ({s}) ", .{cond.text});
    _ = try emitLoopBody(low, depth);
}

const LoopBodyResult = struct {
    is_straight: bool,
    has_sync: bool,
    has_inner_loop: bool,
};

/// Returns straight-line status (no `break`, `continue`, or final `return`), whether any
/// barrier or subgroup op occurred inside the body, and whether any nested loop appeared inside.
fn emitLoopBody(low: *Lowerer, depth: usize) CompileError!LoopBodyResult {
    const outer_exit = low.has_loop_exit;
    const outer_sync = low.loop_has_sync;
    const outer_inner = low.loop_has_inner_loop;
    defer low.has_loop_exit = outer_exit;
    low.has_loop_exit = false;
    low.loop_has_sync = false;
    low.loop_has_inner_loop = false;
    low.loop_depth += 1;
    const falls_through = try emitBlock(low, depth);
    low.loop_depth -= 1;
    const body_sync = low.loop_has_sync;
    const body_inner = low.loop_has_inner_loop;
    low.loop_has_sync = outer_sync or body_sync;
    low.loop_has_inner_loop = outer_inner or true;
    try low.write("\n", .{});
    return .{ .is_straight = falls_through and !low.has_loop_exit, .has_sync = body_sync, .has_inner_loop = body_inner };
}

/// `for i in a..b`. Uses `u32` via `wgsl_loop_u32.selectForLoopTy`; otherwise `i32`.
/// Evaluates `b` once before the first pass.
fn emitFor(low: *Lowerer, depth: usize) CompileError!void {
    low.pos += 1;
    const name_tok = try low.expectWord("expected a loop variable after `for`");
    const name = low.sliceAt(name_tok);
    try low.expect(.kw_in, "expected `in` after the loop variable");
    low.skipComments();
    const first_tok = low.pos;
    const first_raw = try expr_mod.parseExpr(low, null);

    low.skipComments();
    const range_tok = low.pos;
    try low.expect(.dot_dot, "expected `..` or `..=` in the loop range");
    const is_inclusive = low.pos < low.limit and low.tags[low.pos] == .eq and low.starts[range_tok] + 2 == low.starts[low.pos];
    if (is_inclusive) low.pos += 1;

    low.skipComments();
    const last_tok = low.pos;
    const last_raw = try expr_mod.parseExpr(low, null);

    const loop_ty = loop_u32.selectForLoopTy(low, name, first_raw, last_raw, is_inclusive);

    const first = try low.coerce(first_tok, first_raw, loop_ty);
    const last = try low.coerce(last_tok, last_raw, loop_ty);
    // The body can change an unstable bound, so evaluate that bound before the loop.
    const bound = if (last.stable) try low.operand(last, 9) else blk: {
        const hoisted = try low.text("_hull_end_{d}", .{low.loop_bound_count});
        low.loop_bound_count += 1;
        try low.writeIndent(depth);
        try low.write("let {s}: {s} = {s};\n", .{ hoisted, loop_ty.wgsl(), last.text });
        break :blk hoisted;
    };

    low.pushScope();
    defer low.popScope();
    try low.declareLocal(name_tok, loop_ty, true);
    const header = low.out.items.len;
    const step: []const u8 = if (loop_ty == .u32_t) "1u" else "1";
    try low.writeIndent(depth);
    try low.write("for (var {s}: {s} = {s}; {s} {s} {s}; {s} += {s}) ", .{
        name, loop_ty.wgsl(), first.text, name, if (is_inclusive) "<=" else "<", bound, name, step,
    });
    const body = low.out.items.len + "{\n".len;
    const outer_inlined = low.inlined_bytes;
    low.inlined_bytes = 0;
    const loop_res = try emitLoopBody(low, depth);
    const inlined = low.inlined_bytes;
    low.inlined_bytes = outer_inlined +| inlined;

    const is_assigned = low.locals.items[low.locals.items.len - 1].is_assigned;
    if (low.unroll_mode == .none or !loop_res.is_straight or is_assigned) return;
    if (low.unroll_mode == .builtin_inner and (loop_res.has_sync or loop_res.has_inner_loop or inlined > 0)) return;
    const range = unroll_mod.Range.of(first, last, is_inclusive) orelse return;
    const copies = try unroll_mod.unroll(low, .{
        .name = name,
        .range = range,
        .header = header,
        .body = body,
        .inlined_bytes = inlined,
        .depth = depth,
        .is_u32 = loop_ty == .u32_t,
        .max_trips = if (low.unroll_mode == .builtin_inner) unroll_mod.MAX_BUILTIN_INNER_TRIPS else unroll_mod.MAX_FULL_TRIPS,
        .forbid_nested_loops = low.unroll_mode == .builtin_inner,
    });
    low.inlined_bytes = outer_inlined +| inlined *| copies;
}

fn emitReturn(low: *Lowerer, depth: usize) CompileError!void {
    const ret_tok = low.pos;
    low.pos += 1;
    const next = low.peek();
    const has_value = next != .eof and next != .r_brace and !lexer.hasNewlineBetween(low.source, low.tokens, ret_tok, low.pos);
    if (has_value != (low.ret_ty != .void_t)) {
        return low.fail(ret_tok, error.TypeMismatch, if (has_value) "function has no return type but returns a value" else "`return` needs a value");
    }
    if (!has_value) {
        try low.writeIndent(depth);
        return low.write("return;\n", .{});
    }
    const e = try expr_mod.parseExprAs(low, low.ret_ty);
    if (low.ret_ty == .struct_t and e.struct_idx != low.ret_struct) {
        return low.fail(ret_tok, error.TypeMismatch, "return struct does not match function return type");
    }
    try low.writeIndent(depth);
    return low.write("return {s};\n", .{e.text});
}

fn emitAssignOrCall(low: *Lowerer, depth: usize) CompileError!void {
    const start_tok = low.pos;
    const target = try expr_mod.parsePostfix(low, null);
    low.skipComments();
    const op_tok = low.pos;
    if (ir.tok_util.assignOpAt(low.tags, low.starts, low.pos, low.limit)) |assign| {
        low.pos += assign.tok_count;
        return emitAssign(low, depth, start_tok, op_tok, target, assign);
    }
    const after_name = pir.skipComments(low.tags, start_tok + 1, low.limit);
    if (after_name >= low.limit or low.tags[after_name] != .l_paren) {
        return low.fail(start_tok, error.InvalidSyntax, "expression has no effect as a statement");
    }
    try low.writeIndent(depth);
    try low.write("{s}{s};\n", .{ if (target.ty == .void_t) "" else "_ = ", target.text });
}

fn emitAssign(low: *Lowerer, depth: usize, target_tok: usize, op_tok: usize, target: Expr, assign: AssignTok) CompileError!void {
    switch (target.place) {
        .writable => {},
        .none => return low.fail(target_tok, error.InvalidAssignTarget, "expression is not assignable in a GPU function"),
        .immutable_local => return low.failWith(target_tok, error.InvalidAssignTarget, "assignment to an immutable local or parameter", "Declare the local with `let mut`, or copy the parameter into one."),
        .immutable_table => return low.failWith(target_tok, error.InvalidAssignTarget, "assignment to a table parameter that is not `mut`", "Declare the parameter as `mut`, for example `b: mut Bodies`."),
    }
    low.markAssigned(low.sliceAt(target_tok));

    if (target.atomic_place) |place| return emitAtomicAssign(low, depth, op_tok, target.ty, place, assign);

    const op: []const u8 = switch (assign.op) {
        .set => "=",
        .add => "+=",
        .sub => "-=",
        .mul => "*=",
        .div => "/=",
        .xor => "^=",
        .bit_or => "|=",
        .bit_and => "&=",
        .shl => "<<=",
        .shr => ">>=",
    };
    const is_arithmetic = switch (assign.op) {
        .add, .sub, .mul, .div => true,
        else => false,
    };
    const accepts = assign.op == .set or target.ty.isInt() or (is_arithmetic and (target.ty.isFloat() or target.ty.lanes() > 0));
    if (!accepts) return low.fail(op_tok, error.TypeMismatch, "compound assignment does not accept this target type");

    const rhs = if (is_arithmetic and target.ty.lanes() > 0)
        try vectorOperand(low, target.ty)
    else
        try expr_mod.parseExprAs(low, target.ty);
    if (target.ty == .struct_t and rhs.struct_idx != target.struct_idx) {
        return low.fail(op_tok, error.TypeMismatch, "struct assignment types do not match");
    }
    const is_shift = assign.op == .shl or assign.op == .shr;
    if (assign.op == .div and target.ty.isInt()) if (rhs.value) |v| if (v.int == 0) {
        return expr_mod.failFold(low, op_tok, error.DivideByZero);
    };
    const amount = if (is_shift) try expr_mod.shiftAmount(low, op_tok, rhs) else rhs;
    try low.writeIndent(depth);
    try low.write("{s} {s} {s};\n", .{ target.text, op, amount.text });
}

/// Assignment to a column that some kernel targets with `atomic_add`. WGSL has no plain access to it.
fn emitAtomicAssign(low: *Lowerer, depth: usize, op_tok: usize, ty: Ty, place: []const u8, assign: AssignTok) CompileError!void {
    const builtin: []const u8 = switch (assign.op) {
        .set => "atomicStore",
        .add => "atomicAdd",
        .sub => "atomicSub",
        .bit_and => "atomicAnd",
        .bit_or => "atomicOr",
        .xor => "atomicXor",
        .mul, .div, .shl, .shr => return low.unsupported(op_tok, "operator has no atomic form in WGSL", "This column is atomic because a kernel calls `atomic_add` on it. Use `=`, `+=`, `-=`, `&=`, `|=`, or `^=`."),
    };
    const atomic_adds = low.atomic_add_count;
    const rhs = try expr_mod.parseExprAs(low, ty);
    // Wasm loads the target before the right side. The WGSL read-modify-write loads it after.
    if (assign.op != .set and low.atomic_add_count != atomic_adds) {
        return low.unsupported(op_tok, "`atomic_add` is on the right side of a compound assignment to an atomic column", "Store the `atomic_add` result in a local first.");
    }
    const callee = try low.callee(op_tok, builtin);
    try low.writeIndent(depth);
    if (assign.op != .set) try low.write("_ = ", .{});
    try low.write("{s}(&{s}, {s});\n", .{ callee, place, rhs.text });
}

/// Right side of `v *= x` for a vector `v`: the same vector type or its scalar element type.
fn vectorOperand(low: *Lowerer, ty: Ty) CompileError!Expr {
    low.skipComments();
    const tok = low.pos;
    const elem = ty.elemTy();
    const e = try expr_mod.parseExpr(low, elem);
    return if (e.ty == ty) e else low.coerce(tok, e, elem);
}
