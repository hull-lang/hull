//! Pass 18: Fail-closed static verifier for `@shared fn` pure Wasm32 + WGSL math functions.
//! - `E_SHARED_FN_UNSUPPORTED_TYPE`: rejects non-WGSL types (`f64`, `i64`, `u64`, `Handle(...)`,
//!   `Utf8`, `Arena(...)`, `?T`, `[N]T`, or hull table types) in params, return, `let`, or `as`.
//! - `E_SHARED_FN_IMPURE`: rejects hull table mutations/references, `mut` table params, `insert`,
//!   `emit`, `dispatch`, or non-pure `effects` inside `@shared fn`.
//! - `E_SHARED_FN_UNKNOWN_CALL`: rejects calls to non-builtin, non-`@shared` functions.
//! Pure Layer 1: imports ONLY `std`, `hull_syntax`, `layout.zig`, `scan.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const scan = @import("scan.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;
const SlabLayout = layout.SlabLayout;

const ALLOWED_VALUE_TYPES = [_][]const u8{
    "f32", "i32", "u32", "bool", "Vec2", "Vec3", "Vec4", "Quat", "Mat4",
};

const ALLOWED_WGSL_BUILTINS = [_][]const u8{
    "sin",         "cos",      "tan",        "asin",        "acos",     "atan",     "atan2",
    "sinh",        "cosh",     "tanh",       "sqrt",        "abs",      "floor",    "ceil",
    "round",       "trunc",    "min",        "max",         "clamp",    "exp",      "exp2",
    "log",         "log2",     "pow",        "mix",         "smoothstep", "step",   "dot",
    "cross",       "length",   "distance",   "normalize",   "reflect",  "fract",    "sign",
    "fma",         "saturate", "select",     "inverseSqrt", "radians",  "degrees",
    "hash_u32",    "rand_f32", "wrapping_add", "wrapping_mul", "wrapping_sub",
    "bitcast_u32", "bitcast_f32", "f32_to_f16", "f16_to_f32",
};

const UNSUPPORTED_CTORS = [_][]const u8{
    "f64", "i64", "u64", "Handle", "Utf8", "Arena", "some",
};

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn inList(list: []const []const u8, name: []const u8) bool {
    for (list) |item| if (eql(item, name)) return true;
    return false;
}

fn isAllowedValueType(name: []const u8) bool {
    return inList(&ALLOWED_VALUE_TYPES, name);
}

fn isAllowedReturnType(name: []const u8) bool {
    return isAllowedValueType(name) or eql(name, "unit") or eql(name, "void");
}

fn isAllowedCall(name: []const u8, shared_names: []const []const u8) bool {
    return isAllowedValueType(name) or inList(&ALLOWED_WGSL_BUILTINS, name) or inList(shared_names, name);
}

fn isTableName(slabs: []const SlabLayout, name: []const u8) bool {
    for (slabs) |*s| if (eql(s.name, name)) return true;
    return false;
}

fn emitErr(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    tok_i: usize,
    code: []const u8,
    msg: []const u8,
    ce: []const u8,
    tip: []const u8,
    sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const ti = @min(tok_i, starts.len - 1);
    const bs = starts[ti];
    const be: u32 = @intCast(lexer.tokenEnd(source, tags[ti], bs));
    try sink.emit(gpa, source, bs, be, code, msg, ce, tip, null);
}

pub fn check(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    slabs: []const SlabLayout,
    sink: DiagSink,
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const is_shared = decls.items(.is_shared);
    const name_ids = decls.items(.name_id);
    const start_toks = decls.items(.start_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);

    var shared_names: std.ArrayList([]const u8) = .empty;
    defer shared_names.deinit(gpa);
    var gpu_fn_names: std.ArrayList([]const u8) = .empty;
    defer gpu_fn_names.deinit(gpa);
    var non_shared_fns: std.ArrayList([]const u8) = .empty;
    defer non_shared_fns.deinit(gpa);

    const is_gpu_fn = decls.items(.is_gpu_fn);
    for (kinds, 0..) |k, di| {
        if (k != .action) continue;
        const name = unit.pool.slice(name_ids[di]);
        if (name.len == 0) continue;
        if (is_shared[di]) {
            try shared_names.append(gpa, name);
        } else if (is_gpu_fn[di]) {
            try gpu_fn_names.append(gpa, name);
        } else {
            try non_shared_fns.append(gpa, name);
        }
    }
    if (shared_names.items.len == 0) return;

    var table_params: std.ArrayList([]const u8) = .empty;
    defer table_params.deinit(gpa);

    for (kinds, 0..) |k, di| {
        if (k != .action or !is_shared[di]) continue;
        table_params.clearRetainingCapacity();

        const fn_name = unit.pool.slice(name_ids[di]);
        const st: usize = start_toks[di];
        const bs: usize = body_starts[di];
        const et: usize = @min(@as(usize, end_toks[di]), tags.len);

        try checkHeader(gpa, source, tokens, fn_name, st, @min(bs, et), slabs, &table_params, sink);
        if (bs < et and tags[bs] == .l_brace and et >= bs + 2) {
            try checkBody(gpa, source, tokens, fn_name, bs + 1, et - 1, slabs, table_params.items, shared_names.items, gpu_fn_names.items, non_shared_fns.items, sink);
        }
    }
}

fn checkHeader(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    fn_name: []const u8,
    start: usize,
    limit: usize,
    slabs: []const SlabLayout,
    table_params: *std.ArrayList([]const u8),
    sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < limit) : (i += 1) {
        if (tags[i] == .kw_effects) {
            const nxt = scan.skipComments(tags, i + 1, limit);
            if (nxt >= limit or tags[nxt] != .kw_pure) {
                const ce = try sink.allocPrint(gpa, "@shared fn '{s}' declares non-pure effects", .{fn_name});
                try emitErr(gpa, source, tokens, i, "E_SHARED_FN_IMPURE", "`@shared fn` must be pure math with no host effects", ce, "Remove the `effects` clause or use `effects pure`.", sink);
            }
            continue;
        }
        if (tags[i] == .l_paren) {
            const rp = scan.findMatchingParen(tags, i, limit) orelse break;
            try checkParams(gpa, source, tokens, fn_name, i + 1, rp, slabs, table_params, sink);
            i = rp;
            continue;
        }
        if (tags[i] == .arrow) {
            const rt = scan.skipComments(tags, i + 1, limit);
            if (rt < limit) {
                if (tags[rt] == .question or tags[rt] == .l_bracket) {
                    const ce = try sink.allocPrint(gpa, "@shared fn '{s}' returns unsupported WGSL type", .{fn_name});
                    try emitErr(gpa, source, tokens, rt, "E_SHARED_FN_UNSUPPORTED_TYPE", "unsupported return type in `@shared fn`", ce, "Use WGSL-compatible types: f32, i32, u32, bool, Vec2, Vec3, Vec4, Quat, or Mat4.", sink);
                } else if (scan.isWordTag(tags[rt])) {
                    const tname = lexer.sliceOf(source, tokens, rt);
                    if (!isAllowedReturnType(tname)) {
                        const ce = try sink.allocPrint(gpa, "@shared fn '{s}' returns unsupported WGSL type '{s}'", .{ fn_name, tname });
                        try emitErr(gpa, source, tokens, rt, "E_SHARED_FN_UNSUPPORTED_TYPE", "unsupported return type in `@shared fn`", ce, "Use WGSL-compatible types: f32, i32, u32, bool, Vec2, Vec3, Vec4, Quat, or Mat4.", sink);
                    }
                }
            }
        }
    }
}

fn checkParams(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    fn_name: []const u8,
    start: usize,
    end: usize,
    slabs: []const SlabLayout,
    table_params: *std.ArrayList([]const u8),
    sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    var i = start;
    var depth: usize = 0;
    while (i < end) : (i += 1) {
        if (tags[i] == .l_paren or tags[i] == .l_bracket) { depth += 1; continue; }
        if (tags[i] == .r_paren or tags[i] == .r_bracket) { depth -|= 1; continue; }
        if (depth != 0 or !scan.isWordTag(tags[i])) continue;

        const col = scan.skipComments(tags, i + 1, end);
        if (col >= end or tags[col] != .colon) continue;
        const pname = lexer.sliceOf(source, tokens, i);

        var t_i = scan.skipComments(tags, col + 1, end);
        var has_mut = false;
        if (t_i < end and (tags[t_i] == .kw_mut or tags[t_i] == .kw_borrow or tags[t_i] == .kw_consume)) {
            has_mut = tags[t_i] == .kw_mut or tags[t_i] == .kw_consume;
            if (has_mut) {
                const ce = try sink.allocPrint(gpa, "@shared fn '{s}' parameter '{s}' is mutable", .{ fn_name, pname });
                try emitErr(gpa, source, tokens, t_i, "E_SHARED_FN_IMPURE", "`@shared fn` cannot take `mut` parameters or mutate hull tables", ce, "Pass immutable scalar/vector values (f32, i32, u32, bool, Vec2..4, Quat, Mat4) instead.", sink);
            }
            t_i = scan.skipComments(tags, t_i + 1, end);
        }
        if (t_i >= end) break;

        if (tags[t_i] == .question or tags[t_i] == .l_bracket) {
            const ce = try sink.allocPrint(gpa, "@shared fn '{s}' param '{s}' uses unsupported optional/array type", .{ fn_name, pname });
            try emitErr(gpa, source, tokens, t_i, "E_SHARED_FN_UNSUPPORTED_TYPE", "unsupported parameter type in `@shared fn`", ce, "Use WGSL-compatible types: f32, i32, u32, bool, Vec2, Vec3, Vec4, Quat, or Mat4.", sink);
            continue;
        }
        if (scan.isWordTag(tags[t_i])) {
            const tname = lexer.sliceOf(source, tokens, t_i);
            if (isTableName(slabs, tname)) {
                try table_params.append(gpa, pname);
                if (!has_mut) {
                    const ce = try sink.allocPrint(gpa, "@shared fn '{s}' param '{s}' references hull table '{s}'", .{ fn_name, pname, tname });
                    try emitErr(gpa, source, tokens, t_i, "E_SHARED_FN_UNSUPPORTED_TYPE", "`@shared fn` cannot take a hull table parameter", ce, "Pass scalar/vector values into `@shared fn` and read/write hull tables from an `action`.", sink);
                }
            } else if (!isAllowedValueType(tname)) {
                const ce = try sink.allocPrint(gpa, "@shared fn '{s}' param '{s}' has unsupported WGSL type '{s}'", .{ fn_name, pname, tname });
                try emitErr(gpa, source, tokens, t_i, "E_SHARED_FN_UNSUPPORTED_TYPE", "unsupported parameter type in `@shared fn`", ce, "Use WGSL-compatible types: f32, i32, u32, bool, Vec2, Vec3, Vec4, Quat, or Mat4.", sink);
            }
            i = t_i;
        }
    }
}

fn checkBody(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    fn_name: []const u8,
    start: usize,
    end: usize,
    slabs: []const SlabLayout,
    table_params: []const []const u8,
    shared_names: []const []const u8,
    gpu_fn_names: []const []const u8,
    non_shared_fns: []const []const u8,
    sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) : (i += 1) {
        const t = tags[i];
        if (t == .comment) continue;
        if (t == .kw_emit or t == .kw_dispatch) {
            const ce = try sink.allocPrint(gpa, "`{s}` is forbidden inside @shared fn '{s}'", .{ lexer.sliceOf(source, tokens, i), fn_name });
            try emitErr(gpa, source, tokens, i, "E_SHARED_FN_IMPURE", "`@shared fn` cannot emit or dispatch host effects", ce, "Move side effects into a calling `action` and keep `@shared fn` pure math.", sink);
            continue;
        }
        if (t == .kw_let) {
            var k = scan.skipComments(tags, i + 1, end);
            if (k < end and tags[k] == .kw_mut) k = scan.skipComments(tags, k + 1, end);
            if (k < end and scan.isWordTag(tags[k])) {
                const col = scan.skipComments(tags, k + 1, end);
                if (col < end and tags[col] == .colon) {
                    const ty = scan.skipComments(tags, col + 1, end);
                    if (ty < end) {
                        if (tags[ty] == .question or tags[ty] == .l_bracket) {
                            const ce = try sink.allocPrint(gpa, "local binding in @shared fn '{s}' uses unsupported WGSL type", .{fn_name});
                            try emitErr(gpa, source, tokens, ty, "E_SHARED_FN_UNSUPPORTED_TYPE", "unsupported local type in `@shared fn`", ce, "Use f32, i32, u32, bool, Vec2, Vec3, Vec4, Quat, or Mat4.", sink);
                        } else if (scan.isWordTag(tags[ty])) {
                            const tname = lexer.sliceOf(source, tokens, ty);
                            if (!isAllowedValueType(tname)) {
                                const ce = try sink.allocPrint(gpa, "local binding in @shared fn '{s}' uses unsupported WGSL type '{s}'", .{ fn_name, tname });
                                try emitErr(gpa, source, tokens, ty, "E_SHARED_FN_UNSUPPORTED_TYPE", "unsupported local type in `@shared fn`", ce, "Use f32, i32, u32, bool, Vec2, Vec3, Vec4, Quat, or Mat4.", sink);
                            }
                        }
                    }
                }
            }
            continue;
        }
        if (t != .ident) continue;

        const prev_is_dot = if (scan.prevNonComment(tags, i, start)) |p| tags[p] == .dot else false;
        if (prev_is_dot) continue;

        const word = lexer.sliceOf(source, tokens, i);
        if (eql(word, "as")) {
            const ty = scan.skipComments(tags, i + 1, end);
            if (ty < end and scan.isWordTag(tags[ty])) {
                const tname = lexer.sliceOf(source, tokens, ty);
                if (!isAllowedValueType(tname)) {
                    const ce = try sink.allocPrint(gpa, "`as {s}` cast in @shared fn '{s}' is not supported in WGSL", .{ tname, fn_name });
                    try emitErr(gpa, source, tokens, ty, "E_SHARED_FN_UNSUPPORTED_TYPE", "unsupported cast target type in `@shared fn`", ce, "Cast only to WGSL scalar/vector types (`f32`, `i32`, `u32`, `bool`).", sink);
                }
            }
            continue;
        }

        const nxt = scan.skipComments(tags, i + 1, end);
        if (nxt < end and tags[nxt] == .l_paren) {
            if (eql(word, "insert")) {
                const ce = try sink.allocPrint(gpa, "`insert(...)` mutates hull state inside @shared fn '{s}'", .{fn_name});
                try emitErr(gpa, source, tokens, i, "E_SHARED_FN_IMPURE", "`@shared fn` cannot mutate hull tables via `insert`", ce, "Perform table insertions inside a calling `action`.", sink);
            } else if (inList(&UNSUPPORTED_CTORS, word)) {
                const ce = try sink.allocPrint(gpa, "`{s}(...)` is not a supported WGSL type in @shared fn '{s}'", .{ word, fn_name });
                try emitErr(gpa, source, tokens, i, "E_SHARED_FN_UNSUPPORTED_TYPE", "unsupported type constructor/cast in `@shared fn`", ce, "Use `f32`, `i32`, `u32`, `bool`, `Vec2`, `Vec3`, `Vec4`, `Quat`, or `Mat4`.", sink);
            } else if (inList(gpu_fn_names, word)) {
                // Reported as `E_GPU_FN_CPU_CALL` by `gpu_fn_check.zig`.
            } else if (!isAllowedCall(word, shared_names)) {
                const is_non_shared = inList(non_shared_fns, word);
                const ce = try sink.allocPrint(gpa, "@shared fn '{s}' calls non-shared function '{s}'", .{ fn_name, word });
                const tip = if (is_non_shared)
                    try sink.allocPrint(gpa, "Mark `{s}` with `@shared` or call only WGSL math builtins and `@shared fn`s.", .{word})
                else
                    "Call only WGSL math builtins (`sin`, `cos`, `clamp`, `length`, ...) or other `@shared fn` declarations.";
                try emitErr(gpa, source, tokens, i, "E_SHARED_FN_UNKNOWN_CALL", "`@shared fn` can only call WGSL builtins or other `@shared fn`s", ce, tip, sink);
            }
            continue;
        }

        if (isTableName(slabs, word) or inList(table_params, word)) {
            const ce = try sink.allocPrint(gpa, "@shared fn '{s}' accesses hull table '{s}'", .{ fn_name, word });
            try emitErr(gpa, source, tokens, i, "E_SHARED_FN_IMPURE", "`@shared fn` cannot read or mutate hull tables directly", ce, "Pass scalar/vector values as arguments and update hull tables in an `action`.", sink);
        }
    }
}

test "shared_fn_check accepts valid multi-helper @shared fn and rejects f64, non-shared calls, and table mutations" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");

    const ok_src =
        \\hull Grid[16] { val: f32 }
        \\@shared
        \\fn ramp(x: f32, a: f32, b: f32) -> f32 {
        \\  return clamp((x - a) / (b - a), 0.0, 1.0)
        \\}
        \\@shared
        \\fn sd_sphere(p: Vec3, r: f32) -> f32 {
        \\  let u = ramp(p.y, -1.0, 1.0)
        \\  return length(p) - r + u * 0.01
        \\}
    ;
    var ok_unit = try syntax.parseUnit(gpa, ok_src);
    defer ok_unit.deinit(gpa);
    var ok_rep = try root.verify(gpa, ok_src, &ok_unit);
    defer ok_rep.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), ok_rep.diagnostics.items.len);

    // 1. Unsupported WGSL type (`f64`, `?f32`, `Handle(Grid)`)
    const bad_ty =
        \\hull Grid[16] { val: f32 }
        \\@shared fn bad_f64(x: f64) -> f64 { return x }
        \\@shared fn bad_opt(x: ?f32) -> f32 { return 0.0 }
        \\@shared fn bad_handle(h: Handle(Grid)) -> u32 { return 0 }
    ;
    var unit1 = try syntax.parseUnit(gpa, bad_ty);
    defer unit1.deinit(gpa);
    var r1 = try root.verify(gpa, bad_ty, &unit1);
    defer r1.deinit(gpa);
    try std.testing.expect(r1.hasCode("E_SHARED_FN_UNSUPPORTED_TYPE"));

    // 2. Calling a non-@shared fn
    const bad_call =
        \\fn cpu_only(x: f32) -> f32 { return x * 2.0 }
        \\@shared fn calls_cpu(x: f32) -> f32 { return cpu_only(x) }
    ;
    var unit2 = try syntax.parseUnit(gpa, bad_call);
    defer unit2.deinit(gpa);
    var r2 = try root.verify(gpa, bad_call, &unit2);
    defer r2.deinit(gpa);
    try std.testing.expect(r2.hasCode("E_SHARED_FN_UNKNOWN_CALL"));

    // 3. Mutating a hull table directly or via mut param
    const bad_mut =
        \\hull Grid[16] { val: f32 }
        \\@shared fn mutates_table(x: f32) -> f32 {
        \\  Grid.val[0] = x
        \\  return x
        \\}
    ;
    var unit3 = try syntax.parseUnit(gpa, bad_mut);
    defer unit3.deinit(gpa);
    var r3 = try root.verify(gpa, bad_mut, &unit3);
    defer r3.deinit(gpa);
    try std.testing.expect(r3.hasCode("E_SHARED_FN_IMPURE"));
}
