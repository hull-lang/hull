//! Pure Layer 1 type, builtin, swizzle, and `@varying struct` metadata lookups
//! shared across `ast_walk.zig`, `expr_eval.zig`, and `checker.zig`.
//! Zero allocations, zero I/O.

const std = @import("std");
const syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");
const iv = @import("interval.zig");
const ts = @import("tok_scan.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const tu = slab_ir.tok_util;
const schema = slab_ir.schema;

pub fn isFloatTypeName(name: []const u8) bool {
    const names = [_][]const u8{ "f16", "f32", "f64", "Vec2", "Vec3", "Vec4", "Vec2h", "Vec3h", "Vec4h", "Quat", "Mat4", "Aabb" };
    for (names) |n| if (std.mem.eql(u8, name, n)) return true;
    return false;
}

pub fn colIsFloat(col: ?*const schema.ColumnSpec) bool {
    const c = col orelse return false;
    return switch (c.elem_type) {
        .f16_t, .f32_t, .f64_t, .vec2_t, .vec3_t, .vec4_t, .vec2h_t, .vec3h_t, .vec4h_t, .quat_t, .mat4_t, .aabb_t => true,
        else => false,
    };
}

pub fn tableMetaVal(tbl: *const schema.SlabTable, field: []const u8) ?iv.AbsVal {
    if (std.mem.eql(u8, field, "len") or std.mem.eql(u8, field, "count")) {
        return iv.AbsVal.fromInterval(iv.Interval.range(0, @intCast(tbl.capacity)));
    }
    if (std.mem.eql(u8, field, "cap")) return iv.AbsVal.constVal(@intCast(tbl.capacity));
    return null;
}

pub fn skipVecField(tags: []const lexer.Tag, pos: usize, limit: usize) ?usize {
    if (pos >= limit or tags[pos] != .dot) return null;
    const f = ts.skipComments(tags, pos + 1, limit);
    return if (f < limit and tu.isWordTag(tags[f])) f else null;
}

pub fn isVec3uComponent(name: []const u8) ?u2 {
    if (name.len != 1) return null;
    return switch (name[0]) {
        'x', 'r' => 0,
        'y', 'g' => 1,
        'z', 'b' => 2,
        else => null,
    };
}

/// True for 2..4-char pure vector swizzles (`.xy`, `.xyz`, `.xyzw`, `.rgb`, `.rgba`, `.xz`, ...).
/// Hull only has float vectors (never integer vectors), so a multi-char swizzle is always float.
pub fn isMultiCharVecSwizzle(name: []const u8) bool {
    if (name.len < 2 or name.len > 4) return false;
    var xyzw = true;
    var rgba = true;
    for (name) |c| {
        if (c != 'x' and c != 'y' and c != 'z' and c != 'w') xyzw = false;
        if (c != 'r' and c != 'g' and c != 'b' and c != 'a') rgba = false;
    }
    return xyzw or rgba;
}

/// Builtin functions and vector/matrix constructors that always produce an IEEE-754 float or float vector.
pub fn isFloatBuiltinCall(name: []const u8) bool {
    const fns = [_][]const u8{
        // Scalar & vector/matrix constructors
        "f32", "f64", "Vec2", "Vec3", "Vec4", "Quat", "Mat4", "Aabb",
        // Trig, hyperbolic, exp/log, rounding
        "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "sinh", "cosh", "tanh", "asinh", "acosh", "atanh",
        "sqrt", "inverseSqrt", "inversesqrt", "exp", "exp2", "ln", "log", "log2", "pow",
        "floor", "ceil", "round", "trunc", "fract", "sign", "radians", "degrees",
        "ldexp", "frexp", "modf",
        // Interpolation, step, FMA, RNG
        "lerp", "mix", "smoothstep", "step", "saturate", "fma", "hypot", "rand_f32",
        // Vector / matrix math
        "normalize", "length", "distance", "dot", "cross", "reflect", "refract",
        "faceforward", "determinant", "transpose",
        // Fragment derivatives & float bitcasts
        "fwidth", "fwidthCoarse", "fwidthFine",
        "dpdx", "dpdxCoarse", "dpdxFine",
        "dpdy", "dpdyCoarse", "dpdyFine",
        "bitcast_f32", "bitcast_f64", "f16_to_f32",
    };
    for (fns) |f| if (std.mem.eql(u8, name, f)) return true;
    return false;
}

pub const ActionRetLookup = union(enum) {
    not_found,
    untyped,
    typed: []const u8,
};

pub fn lookupActionRetType(source: []const u8, unit: *const syntax.ParsedUnit, name: []const u8) ActionRetLookup {
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const name_toks = decls.items(.name_tok);
    const body_starts = decls.items(.body_start_tok);
    const tags = unit.tokens.items(.tag);
    for (kinds, name_ids, name_toks, body_starts) |k, nid, nt, bs| {
        if (k != .action or !std.mem.eql(u8, unit.pool.slice(nid), name)) continue;
        var hi = ts.skipComments(tags, nt + 1, bs);
        if (hi < bs and tags[hi] == .l_paren) hi = (tu.findMatchingParen(tags, hi, bs) orelse bs) + 1;
        while (hi < bs) : (hi += 1) {
            if (tags[hi] == .arrow) {
                const ti = ts.skipComments(tags, hi + 1, bs);
                if (ti < bs and tu.isWordTag(tags[ti])) return .{ .typed = lexer.sliceOf(source, &unit.tokens, ti) };
                return .untyped;
            }
        }
        return .untyped;
    }
    return .not_found;
}

pub fn findActionRetType(source: []const u8, unit: *const syntax.ParsedUnit, name: []const u8) ?[]const u8 {
    return switch (lookupActionRetType(source, unit, name)) {
        .typed => |rt| rt,
        else => null,
    };
}

/// Finds a `@varying struct Name { ... }` declaration index by name.
pub fn findVaryingStructDecl(unit: *const syntax.ParsedUnit, name: []const u8) ?usize {
    const decls = &unit.parse.decls;
    const is_var = decls.items(.is_varying);
    const name_ids = decls.items(.name_id);
    for (is_var, name_ids, 0..) |v, nid, di| {
        if (v and std.mem.eql(u8, unit.pool.slice(nid), name)) return di;
    }
    return null;
}

/// Resolves a field's type name inside a `@varying struct` declaration body.
pub fn findVaryingFieldType(
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    decl_idx: usize,
    field_name: []const u8,
) ?[]const u8 {
    const decls = &unit.parse.decls;
    const body_start: usize = decls.items(.body_start_tok)[decl_idx] + 1;
    const body_end: usize = decls.items(.end_tok)[decl_idx] -| 1;
    const tags = unit.tokens.items(.tag);
    var i = body_start;
    var depth: usize = 0;
    while (i < body_end) : (i += 1) {
        if (tags[i] == .l_paren or tags[i] == .l_bracket) {
            depth += 1;
            continue;
        }
        if (tags[i] == .r_paren or tags[i] == .r_bracket) {
            depth -|= 1;
            continue;
        }
        if (depth != 0 or !tu.isWordTag(tags[i])) continue;
        const c = ts.skipComments(tags, i + 1, body_end);
        if (c < body_end and tags[c] == .colon) {
            const t = ts.skipComments(tags, c + 1, body_end);
            if (t < body_end and tu.isWordTag(tags[t])) {
                if (std.mem.eql(u8, lexer.sliceOf(source, &unit.tokens, i), field_name)) {
                    return lexer.sliceOf(source, &unit.tokens, t);
                }
                i = t;
            }
        }
    }
    return null;
}

pub fn scalarToIntType(st: schema.ScalarType) ?iv.IntType {
    return switch (st) {
        .u8_t => .u8,
        .i8_t => .i8,
        .u16_t => .u16,
        .i16_t => .i16,
        .u32_t => .u32,
        .i32_t => .i32,
        .u64_t => .u64,
        .i64_t => .i64,
        else => null,
    };
}

pub fn colIntType(col: ?*const schema.ColumnSpec) ?iv.IntType {
    return if (col) |c| scalarToIntType(c.elem_type) else null;
}

pub fn colCapacity(tbl: ?*const schema.SlabTable, col: ?*const schema.ColumnSpec) i64 {
    if (col) |c| if (c.kind == .array) return @intCast(c.len);
    if (tbl) |t| return @intCast(t.capacity);
    return 0;
}
