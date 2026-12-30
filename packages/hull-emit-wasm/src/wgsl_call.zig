//! Calls for the `.hull` -> WGSL lowerer: casts, vector constructors, `@shared fn`s, and WGSL
//! builtins with checked arity and types. Scalar argument typing mirrors `wasm_compile_call.zig`.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const val = @import("wgsl_value.zig");
const low_mod = @import("wgsl_lower.zig");
const expr_mod = @import("wgsl_expr.zig");
const call_ext = @import("wgsl_call_ext.zig");
const rng = @import("wasm_rng.zig");
const math_ext = @import("wasm_math_ext.zig");

const CompileError = low_mod.CompileError;
const Expr = val.Expr;
const Lowerer = low_mod.Lowerer;
const Ty = val.Ty;

/// Argument and result shape of a WGSL builtin. `T` is f32 or a vector type.
const Shape = enum {
    /// `f(T) -> T`. The argument is parsed without a type hint, so `floor(5 / 2)` divides integers.
    unary_unhinted,
    /// `f(T, ...) -> T` with one to three arguments of the same type.
    unary,
    binary,
    ternary,
    /// `f(vecN) -> vecN`
    vec_unary,
    /// `f(vecN, vecN) -> vecN`
    vec_binary,
    /// `f(vec3, vec3) -> vec3`
    vec3_binary,
    /// `f(T) -> f32`
    measure,
    /// `f(T, T) -> f32`
    measure_binary,
    /// `f(vecN, vecN) -> f32`
    dot,
    abs,
    min_max,
    clamp,
    mix,
    smoothstep,
    select,
    /// `f(u32) -> T`, emitted as a call to the `_hull_` helper.
    hash_u32,
    rand_f32,
    atomic_add,
    atomic_exchange,
    pack4x8,
    unpack4x8,
    wrapping_add,
    wrapping_mul,
    wrapping_sub,
    /// Fragment screen-space derivatives (`dpdx`, `dpdy`, `fwidth`): `f(T) -> T` for f32/vecN.
    deriv,
    bitcast_u32,
    bitcast_f32,
    f32_to_f16,
    f16_to_f32,
    barrier,
    subgroup_unary,
    subgroup_elect,
    subgroup_broadcast,
};

const builtins = std.StaticStringMap(Shape).initComptime(.{
    .{ "sqrt", .unary_unhinted },       .{ "floor", .unary_unhinted },
    .{ "ceil", .unary_unhinted },       .{ "round", .unary_unhinted },
    .{ "trunc", .unary_unhinted },      .{ "fract", .unary },
    .{ "sign", .unary },                .{ "sin", .unary },
    .{ "cos", .unary },                 .{ "tan", .unary },
    .{ "asin", .unary },                .{ "acos", .unary },
    .{ "atan", .unary },                .{ "sinh", .unary },
    .{ "cosh", .unary },                .{ "tanh", .unary },
    .{ "exp", .unary },                 .{ "exp2", .unary },
    .{ "log", .unary },                 .{ "log2", .unary },
    .{ "inverseSqrt", .unary },         .{ "radians", .unary },
    .{ "degrees", .unary },             .{ "saturate", .unary },
    .{ "atan2", .binary },              .{ "pow", .binary },
    .{ "step", .binary },               .{ "fma", .ternary },
    .{ "normalize", .vec_unary },       .{ "reflect", .vec_binary },
    .{ "cross", .vec3_binary },         .{ "length", .measure },
    .{ "distance", .measure_binary },   .{ "dot", .dot },
    .{ "abs", .abs },                   .{ "min", .min_max },
    .{ "max", .min_max },               .{ "clamp", .clamp },
    .{ "mix", .mix },                   .{ "smoothstep", .smoothstep },
    .{ "select", .select },             .{ "atomic_add", .atomic_add },
    .{ "atomic_exchange", .atomic_exchange },
    .{ "pack4x8snorm", .pack4x8 },      .{ "pack4x8unorm", .pack4x8 },
    .{ "unpack4x8snorm", .unpack4x8 },  .{ "unpack4x8unorm", .unpack4x8 },
    .{ "hash_u32", .hash_u32 },         .{ "rand_f32", .rand_f32 },
    .{ "wrapping_add", .wrapping_add }, .{ "wrapping_mul", .wrapping_mul },
    .{ "wrapping_sub", .wrapping_sub }, .{ "dpdx", .deriv },
    .{ "dpdy", .deriv },                .{ "fwidth", .deriv },
    .{ "bitcast_u32", .bitcast_u32 },   .{ "bitcast_f32", .bitcast_f32 },
    .{ "f32_to_f16", .f32_to_f16 },     .{ "f16_to_f32", .f16_to_f32 },
    .{ "workgroup_barrier", .barrier }, .{ "storage_barrier", .barrier },
    .{ "subgroup_add", .subgroup_unary }, .{ "subgroup_min", .subgroup_unary },
    .{ "subgroup_max", .subgroup_unary }, .{ "subgroup_elect", .subgroup_elect },
    .{ "subgroup_broadcast", .subgroup_broadcast },
});

/// Builtins that emitted code calls even when the `.hull` source does not name them.
pub fn isGeneratedCallee(name: []const u8) bool {
    const names = [_][]const u8{ "atomicAdd", "atomicAnd", "atomicLoad", "atomicOr", "atomicStore", "atomicSub", "atomicXor", "max", "min", "select" };
    return for (names) |n| {
        if (std.mem.eql(u8, name, n)) break true;
    } else false;
}

const arity_message = "wrong number of arguments";

/// Parses a call. `name_tok` is the callee and the cursor is at `(`.
pub fn parseCall(low: *Lowerer, name_tok: usize) CompileError!Expr {
    low.pos += 1;
    const name = low.sliceAt(name_tok);
    if (low.findFn(name)) |f| return parseUserCall(low, name_tok, f);
    if (low.findVarying(name)) |vi| return parseVaryingCtor(low, name_tok, vi);
    if (Ty.fromHull(name)) |ty| {
        if (ty.isHalf()) low.uses_f16 = true;
        if (ty.lanes() > 0 or ty == .mat4_t) return call_ext.parseConstructor(low, name_tok, ty);
        var e = try low.coerce(name_tok, try parseArg(low, ty), ty);
        try closeCall(low, true);
        e.int_lit = false;
        e.place = .none;
        return e;
    }
    const shape = builtins.get(name) orelse
        return low.failWith(name_tok, error.UnknownFunction, "GPU functions can call only `@shared fn`s, `@gpu_fn`s, and WGSL math builtins", "Mark the callee with `@shared` or `@gpu_fn`, or inline its code.");
    return parseBuiltin(low, name_tok, name, shape);
}

fn parseArg(low: *Lowerer, hint: ?Ty) CompileError!Expr {
    if (low.peek() == .r_paren) return low.fail(low.pos, error.ArityMismatch, arity_message);
    const e = try expr_mod.parseExpr(low, hint);
    if (e.ty == .void_t) return low.fail(low.pos, error.TypeMismatch, "argument has no value");
    return e;
}

fn nextArg(low: *Lowerer, hint: ?Ty) CompileError!Expr {
    try expectComma(low);
    return parseArg(low, hint);
}

fn expectComma(low: *Lowerer) CompileError!void {
    if (!low.accept(.comma)) return low.fail(low.pos, error.ArityMismatch, arity_message);
}

fn closeCall(low: *Lowerer, allow_trailing_comma: bool) CompileError!void {
    if (allow_trailing_comma) _ = low.accept(.comma);
    if (!low.accept(.r_paren)) return low.fail(low.pos, error.ArityMismatch, arity_message);
}

fn parseUserCall(low: *Lowerer, name_tok: usize, f: low_mod.FnSig) CompileError!Expr {
    var args: std.ArrayList(Expr) = .empty;
    for (f.params, 0..) |param, i| {
        if (i > 0) try expectComma(low);
        if (low.peek() == .r_paren) return low.fail(low.pos, error.ArityMismatch, arity_message);
        if (param.table_name) |expected_tbl| {
            const arg_tok = try low.expectWord("expected table parameter argument");
            const arg_name = low.sliceAt(arg_tok);
            if (low.findLocal(arg_name) != null) {
                return low.failWith(arg_tok, error.TypeMismatch, "table argument is shadowed by a local variable", "Rename the local variable or pass the unshadowed table parameter.");
            }
            if (low.findTable(arg_name)) |alias| {
                if (!std.mem.eql(u8, alias.table.name, expected_tbl)) {
                    return low.failWith(arg_tok, error.TypeMismatch, "table argument does not match `@gpu_fn` parameter table type", "Pass the matching table parameter or table name.");
                }
                if (param.table_is_mut and !alias.is_writable) {
                    return low.failWith(arg_tok, error.InvalidAssignTarget, "cannot pass a read-only table to a `mut` table parameter", "Declare the caller's table parameter as `mut`.");
                }
            } else if (!param.table_is_mut and std.mem.eql(u8, arg_name, expected_tbl)) {
                // Read-only table passed by direct global table name.
            } else if (param.table_is_mut and std.mem.eql(u8, arg_name, expected_tbl)) {
                return low.failWith(arg_tok, error.InvalidAssignTarget, "cannot pass a table directly by name to a `mut` table parameter", "Declare a `mut` table parameter on the caller and pass that parameter.");
            } else {
                return low.failWith(arg_tok, error.TypeMismatch, "table argument does not match `@gpu_fn` parameter table type", "Pass the matching table parameter or table name.");
            }
            continue;
        }
        const arg = try expr_mod.parseExprAs(low, param.ty);
        if (param.struct_idx) |vi| if (arg.struct_idx != vi) {
            return low.fail(name_tok, error.TypeMismatch, "struct argument does not match parameter type");
        };
        try args.append(low.arena, arg);
    }
    try closeCall(low, f.params.len > 0);
    if (f.has_side_effects) low.atomic_add_count += 1;
    if (f.has_sync) {
        low.loop_has_sync = true;
        low.fn_has_sync = true;
    }
    low.inlined_bytes +|= f.inlined_bytes;
    var call = try finish(low, name_tok, f.name, f.ret, args.items);
    call.struct_idx = f.ret_struct;
    call.stable = false;
    return call;
}

fn finish(low: *Lowerer, name_tok: usize, name: []const u8, ty: Ty, args: []const Expr) CompileError!Expr {
    var buf: std.ArrayList(u8) = .empty;
    try buf.print(low.arena, "{s}(", .{try low.callee(name_tok, name)});
    var stable = true;
    for (args, 0..) |arg, i| {
        if (i > 0) try buf.appendSlice(low.arena, ", ");
        try buf.appendSlice(low.arena, if (args.len > 1) try low.argument(arg) else arg.text);
        stable = stable and arg.stable;
    }
    try buf.append(low.arena, ')');
    return .{ .text = buf.items, .ty = ty, .stable = stable };
}

fn parseVaryingCtor(low: *Lowerer, name_tok: usize, vi: u16) CompileError!Expr {
    const v = low.varyings[vi];
    var args: std.ArrayList(Expr) = .empty;
    for (v.fields, 0..) |f, i| {
        if (i > 0) try expectComma(low);
        if (low.peek() == .r_paren) return low.fail(low.pos, error.ArityMismatch, arity_message);
        try args.append(low.arena, try expr_mod.parseExprAs(low, f.ty));
    }
    try closeCall(low, v.fields.len > 0);
    var res = try finish(low, name_tok, v.name, .struct_t, args.items);
    res.struct_idx = vi;
    return res;
}

/// Parses a float argument. Scalars convert to f32 unless already f16, and vectors stay unchanged.
fn floatArg(low: *Lowerer, e: Expr) CompileError!Expr {
    return if (e.ty.lanes() > 0 or e.ty == .f16_t) e else low.coerce(low.pos, e, .f32_t);
}

fn parseBuiltin(low: *Lowerer, tok: usize, name: []const u8, shape: Shape) CompileError!Expr {
    switch (shape) {
        .abs => return parseAbs(low, tok),
        .min_max => {
            const a = try parseArg(low, null);
            const b = try nextArg(low, adoptedHint(a));
            try closeCall(low, true);
            return minMax(low, tok, name, a, b);
        },
        .clamp => return parseClamp(low, tok),
        .select => return parseSelect(low, tok),
        .hash_u32, .rand_f32 => {
            if (low.peek() == .r_paren) return low.fail(low.pos, error.ArityMismatch, arity_message);
            const seed = try expr_mod.parseExprAs(low, .u32_t);
            try closeCall(low, true);
            low.inlined_bytes +|= rng.WGSL_HASH_U32.len + if (shape == .rand_f32) rng.WGSL_RAND_F32.len else 0;
            const helper = if (shape == .hash_u32) "_hull_hash_u32" else "_hull_rand_f32";
            return finish(low, tok, helper, if (shape == .hash_u32) .u32_t else .f32_t, &.{seed});
        },
        .atomic_add => return parseAtomicOp(low, tok, "atomicAdd"),
        .atomic_exchange => return parseAtomicOp(low, tok, "atomicExchange"),
        .pack4x8 => {
            if (low.peek() == .r_paren) return low.fail(low.pos, error.ArityMismatch, arity_message);
            const v = try expr_mod.parseExprAs(low, .vec4_t);
            try closeCall(low, true);
            return finish(low, tok, name, .u32_t, &.{v});
        },
        .unpack4x8 => {
            if (low.peek() == .r_paren) return low.fail(low.pos, error.ArityMismatch, arity_message);
            const u = try expr_mod.parseExprAs(low, .u32_t);
            try closeCall(low, true);
            return finish(low, tok, name, .vec4_t, &.{u});
        },
        .wrapping_add => return parseWrapping(low, tok, .add),
        .wrapping_mul => return parseWrapping(low, tok, .mul),
        .wrapping_sub => return parseWrapping(low, tok, .sub),
        .deriv => {
            if (low.stage != .fragment and low.stage != .shared and low.stage != .gpu_fn_fragment) {
                return low.unsupported(tok, "derivative builtins (`dpdx`, `dpdy`, `fwidth`) require a fragment-only stage", "Call `dpdx`/`dpdy`/`fwidth` only in `@fragment fn` or a fragment-only `@gpu_fn` helper (not reachable from `@vertex` or `@compute`).");
            }
            const a = try floatArg(low, try parseArg(low, .f32_t));
            try closeCall(low, true);
            return finish(low, tok, name, a.ty, &.{a});
        },
        .bitcast_u32 => return parseBitcast(low, tok, .u32_t, "u32"),
        .bitcast_f32 => return parseBitcast(low, tok, .f32_t, "f32"),
        .f32_to_f16 => {
            if (low.peek() == .r_paren) return low.fail(low.pos, error.ArityMismatch, arity_message);
            const x = try expr_mod.parseExprAs(low, .f32_t);
            try closeCall(low, true);
            low.inlined_bytes +|= math_ext.WGSL_F32_TO_F16.len;
            return finish(low, tok, "_hull_f32_to_f16", .u32_t, &.{x});
        },
        .f16_to_f32 => {
            if (low.peek() == .r_paren) return low.fail(low.pos, error.ArityMismatch, arity_message);
            const h = try expr_mod.parseExprAs(low, .u32_t);
            try closeCall(low, true);
            low.inlined_bytes +|= math_ext.WGSL_F16_TO_F32.len;
            return finish(low, tok, "_hull_f16_to_f32", .f32_t, &.{h});
        },
        .barrier => return call_ext.parseBarrier(low, tok, name),
        .subgroup_unary => return call_ext.parseSubgroupUnary(low, tok, name),
        .subgroup_elect => return call_ext.parseSubgroupElect(low, tok),
        .subgroup_broadcast => return call_ext.parseSubgroupBroadcast(low, tok),
        else => {},
    }

    const arg_count: usize = switch (shape) {
        .unary_unhinted, .unary, .vec_unary, .measure => 1,
        .binary, .vec_binary, .vec3_binary, .measure_binary, .dot => 2,
        else => 3,
    };
    var args: [3]Expr = undefined;
    for (args[0..arg_count], 0..) |*arg, i| {
        if (i > 0) try expectComma(low);
        arg.* = try floatArg(low, try parseArg(low, if (shape == .unary_unhinted) null else .f32_t));
    }
    try closeCall(low, true);

    const ty = args[0].ty;
    // `mix(vecN, vecN, f32)` / `mix(vecNh, vecNh, f16)` accepts scalar factor.
    const same_count = if (shape == .mix and args[2].ty == ty.elemTy()) 2 else arg_count;
    for (args[1..same_count]) |arg| if (arg.ty != ty) {
        return low.fail(tok, error.TypeMismatch, "builtin arguments have different types");
    };
    const accepts = switch (shape) {
        .vec_unary, .vec_binary, .dot => ty.lanes() > 0 and ty.elemTy().isFloat(),
        .vec3_binary => ty == .vec3_t or ty == .vec3h_t,
        else => true,
    };
    if (!accepts) return low.fail(tok, error.TypeMismatch, "builtin does not accept this argument type");
    if (shape == .smoothstep) try checkSmoothstepEdges(low, tok, args[0], args[1]);

    const ret: Ty = switch (shape) {
        .measure, .measure_binary, .dot => ty.elemTy(),
        else => ty,
    };
    return finish(low, tok, name, ret, args[0..arg_count]);
}

fn checkSmoothstepEdges(low: *Lowerer, tok: usize, e0: Expr, e1: Expr) CompileError!void {
    const a = e0.value orelse return;
    const b = e1.value orelse return;
    if (a.float < b.float) return;
    return low.unsupported(tok, "`smoothstep` has constant edges that are not in ascending order", "Write `1.0 - smoothstep(low, high, x)` for a falling edge.");
}

fn parseAbs(low: *Lowerer, tok: usize) CompileError!Expr {
    const e = try parseArg(low, null);
    try closeCall(low, true);
    if (e.ty == .bool_t or e.ty == .mat4_t) return low.fail(tok, error.TypeMismatch, "`abs` needs a number or a vector");
    if (e.value) |v| switch (v) {
        .int => |bits| return low.constant(.{ .int = if (e.isNegative()) 0 -% bits else bits }, e.ty),
        else => {},
    };
    return finish(low, tok, "abs", e.ty, &.{e});
}

/// Like Wasm, a later argument takes the type of an earlier one unless that one is an integer literal.
fn adoptedHint(e: Expr) ?Ty {
    if (e.int_lit) return null;
    return if (e.ty.lanes() > 0) .f32_t else e.ty;
}

fn minMax(low: *Lowerer, tok: usize, name: []const u8, a: Expr, b: Expr) CompileError!Expr {
    const pair = try sameType(low, tok, a, b);
    return finish(low, tok, name, pair[0].ty, &pair);
}

/// WGSL integer `+`, `-`, and `*` wrap, the same as Wasm32.
fn parseWrapping(low: *Lowerer, tok: usize, op: val.BinOp) CompileError!Expr {
    const a = try parseArg(low, null);
    const b = try nextArg(low, adoptedHint(a));
    try closeCall(low, true);
    if (!a.ty.isInt() or !b.ty.isInt()) return low.fail(tok, error.TypeMismatch, "wrapping arithmetic needs two i32 or two u32 arguments");
    const ty = try expr_mod.resolveIntPair(low, tok, a, b);
    return expr_mod.finishBinary(low, tok, op, ty, try low.coerce(tok, a, ty), try low.coerce(tok, b, ty));
}

/// `atomic_add` / `atomic_exchange(Table.col[i], value)`. The result is the value before the op.
fn parseAtomicOp(low: *Lowerer, tok: usize, wgsl_name: []const u8) CompileError!Expr {
    low.skipComments();
    const target_tok = low.pos;
    const target = try expr_mod.parsePostfix(low, null);
    const place = target.atomic_place orelse
        return low.failWith(target_tok, error.AtomicTarget, "atomic target is not a u32 or i32 array column", "Write `atomic_add(Table.col[i], value)` or `atomic_exchange(Table.col[i], value)`.");
    switch (target.place) {
        .writable => {},
        .immutable_table => return low.failWith(target_tok, error.InvalidAssignTarget, "atomic op changes a table parameter that is not `mut`", "Declare the parameter as `mut`, for example `b: mut Bodies`."),
        else => return low.failWith(target_tok, error.AtomicTarget, "atomic target is not a table column", "Write `atomic_add(Table.col[i], value)`."),
    }
    try expectComma(low);
    if (low.peek() == .r_paren) return low.fail(low.pos, error.ArityMismatch, arity_message);
    const amount = try expr_mod.parseExprAs(low, target.ty);
    try closeCall(low, true);
    low.atomic_add_count += 1;
    return .{ .text = try low.text("{s}(&{s}, {s})", .{ try low.callee(tok, wgsl_name), place, amount.text }), .ty = target.ty };
}

fn sameType(low: *Lowerer, tok: usize, a: Expr, b: Expr) CompileError![2]Expr {
    if (a.ty == .bool_t or b.ty == .bool_t) return low.fail(tok, error.TypeMismatch, "builtin does not accept a bool argument");
    if (a.ty.lanes() > 0 and a.ty == b.ty) return .{ a, b };
    if (a.ty == .f16_t and b.ty == .f16_t) return .{ a, b };
    if (a.ty == .f16_t and b.value != null) return .{ a, try low.coerce(tok, b, .f16_t) };
    if (b.ty == .f16_t and a.value != null) return .{ try low.coerce(tok, a, .f16_t), b };
    if (a.ty == .f32_t or b.ty == .f32_t) return .{ try low.coerce(tok, a, .f32_t), try low.coerce(tok, b, .f32_t) };
    if (!a.ty.isInt() or !b.ty.isInt()) return low.fail(tok, error.TypeMismatch, "builtin arguments have different types");
    const ty = try expr_mod.resolveIntPair(low, tok, a, b);
    return .{ try low.coerce(tok, a, ty), try low.coerce(tok, b, ty) };
}

/// Wasm computes `min(max(x, lo), hi)`. WGSL `clamp` gives the same result only when `lo <= hi`.
fn parseClamp(low: *Lowerer, tok: usize) CompileError!Expr {
    const x = try parseArg(low, null);
    const lo = try nextArg(low, adoptedHint(x));
    const lower = try sameType(low, tok, x, lo);
    // An int literal pair stays an i32 result here, but it is no longer a literal. This matches Wasm.
    const hi = try nextArg(low, adoptedHint(.{ .text = "", .ty = lower[0].ty }));
    try closeCall(low, true);
    const upper = try sameType(low, tok, .{ .text = "", .ty = lower[0].ty }, hi);
    const ty = upper[0].ty;
    const args: [3]Expr = .{ try low.coerce(tok, lower[0], ty), try low.coerce(tok, lower[1], ty), upper[1] };

    const is_ordered = if (args[1].value) |a| (if (args[2].value) |b| switch (a) {
        .int => |bits| if (ty == .i32_t) @as(i32, @bitCast(bits)) <= @as(i32, @bitCast(b.int)) else bits <= b.int,
        .float => |f| f <= b.float,
        .boolean => false,
    } else false) else false;
    if (is_ordered or ty.lanes() > 0) return finish(low, tok, "clamp", ty, &args);
    const at_least = try finish(low, tok, "max", ty, args[0..2]);
    return finish(low, tok, "min", ty, &.{ at_least, args[2] });
}

fn parseBitcast(low: *Lowerer, tok: usize, out_ty: Ty, wgsl_ty: []const u8) CompileError!Expr {
    const in_hint: Ty = if (out_ty == .u32_t) .f32_t else .u32_t;
    const arg = try parseArg(low, in_hint);
    try closeCall(low, true);
    if (arg.ty != .f32_t and arg.ty != .i32_t and arg.ty != .u32_t) {
        return low.fail(tok, error.TypeMismatch, "`bitcast` needs a 32-bit scalar (f32, i32, or u32)");
    }
    return .{
        .text = try low.text("bitcast<{s}>({s})", .{ wgsl_ty, arg.text }),
        .ty = out_ty,
        .stable = arg.stable,
    };
}

fn parseSelect(low: *Lowerer, tok: usize) CompileError!Expr {
    const on_false = try parseArg(low, null);
    const on_true = try nextArg(low, adoptedHint(on_false));
    const cond = try low.coerce(tok, try nextArg(low, null), .bool_t);
    try closeCall(low, true);
    const pair = if (on_false.ty == .bool_t and on_true.ty == .bool_t) [2]Expr{ on_false, on_true } else try sameType(low, tok, on_false, on_true);
    return finish(low, tok, "select", pair[0].ty, &.{ pair[0], pair[1], cond });
}
