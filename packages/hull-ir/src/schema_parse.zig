//! Table column, index, and derived field parsers for `schema.zig`.
//! Pure Layer 1 module: imports ONLY `std`, `hull_syntax`, `tok_util.zig`, and `schema.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const tu = @import("tok_util.zig");
const schema = @import("schema.zig");

const lexer = syntax.lexer;
const ast = syntax.ast;
const TokenList = lexer.TokenList;

pub const ParsedCol = struct { col: schema.ColumnSpec, next_idx: usize };

pub fn parseIndexEntry(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    limit: usize,
    cap: u32,
    out: *std.ArrayList(schema.IndexSpec),
) !usize {
    const tags = tokens.items(.tag);
    var i = tu.skipComments(tags, start, limit);
    if (i >= limit or !tu.isWordTag(tags[i])) return i;
    var spec: schema.IndexSpec = .{ .name = lexer.sliceOf(source, tokens, i), .byte_size = (2 *| cap) +| 2 };
    i += 1;
    while (i < limit) : (i += 1) {
        if (i > start and lexer.hasNewlineBetween(source, tokens, i - 1, i)) break;
        if (tags[i] == .kw_where) {
            const c = tu.skipComments(tags, i + 1, limit);
            if (c < limit) spec.where_col = lexer.sliceOf(source, tokens, c);
            const op = tu.skipComments(tags, c + 1, limit);
            if (op < limit) spec.where_op = lexer.sliceOf(source, tokens, op);
            const v = tu.skipComments(tags, op + 1, limit);
            if (v < limit) spec.where_val = lexer.sliceOf(source, tokens, v);
        } else if (tags[i] == .kw_on) {
            const lp = tu.skipComments(tags, i + 1, limit);
            if (lp < limit and tags[lp] == .l_paren) {
                var k = lp + 1;
                var col_idx: u8 = 0;
                while (k < limit and tags[k] != .r_paren) : (k += 1) {
                    if (!tu.isWordTag(tags[k]) or tags[k] == .kw_asc or tags[k] == .kw_desc) continue;
                    const nxt = tu.skipComments(tags, k + 1, limit);
                    const is_desc = nxt < limit and tags[nxt] == .kw_desc;
                    if (col_idx == 0) {
                        spec.order_col = lexer.sliceOf(source, tokens, k);
                        spec.order_desc = is_desc;
                    } else if (col_idx == 1) {
                        spec.secondary_col = lexer.sliceOf(source, tokens, k);
                        spec.secondary_desc = is_desc;
                    }
                    col_idx += 1;
                }
                i = k;
            }
        }
    }
    try out.append(gpa, spec);
    return i;
}

pub fn parseDerivedEntry(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    limit: usize,
    enums: []const schema.EnumSpec,
    out: *std.ArrayList(schema.DerivedSpec),
) !usize {
    const tags = tokens.items(.tag);
    var i = tu.skipComments(tags, start, limit);
    if (i >= limit or !tu.isWordTag(tags[i])) return i;
    var d: schema.DerivedSpec = .{ .name = lexer.sliceOf(source, tokens, i), .type_name = "u32" };
    i = tu.skipComments(tags, i + 1, limit);
    if (i < limit and tags[i] == .colon) {
        const pt = parseColumnType(source, tokens, i + 1, limit, d.name, enums);
        d.type_name = pt.col.type_name;
        d.byte_size = pt.col.byte_size;
        d.alignment = pt.col.alignment;
        i = pt.next_idx;
    }
    while (i < limit) : (i += 1) {
        if (i > start and lexer.hasNewlineBetween(source, tokens, i - 1, i)) break;
        if (tags[i] == .eq) {
            const fn_i = tu.skipComments(tags, i + 1, limit);
            if (fn_i < limit and tu.isWordTag(tags[fn_i])) {
                d.agg_op = lexer.sliceOf(source, tokens, fn_i);
                const lp = tu.skipComments(tags, fn_i + 1, limit);
                if (lp < limit and tags[lp] == .l_paren) {
                    const arg = tu.skipComments(tags, lp + 1, limit);
                    if (arg < limit) d.target = lexer.sliceOf(source, tokens, arg);
                }
            }
        }
    }
    try out.append(gpa, d);
    return i;
}

pub fn parseColumnType(
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    limit: usize,
    col_name: []const u8,
    enums: []const schema.EnumSpec,
) ParsedCol {
    const tags = tokens.items(.tag);
    var i = tu.skipComments(tags, start, limit);
    if (i >= limit) return .{ .col = .{ .name = col_name, .kind = .scalar, .elem_type = .u32_t, .type_name = "u32", .elem_size = 4, .alignment = 4, .byte_size = 4 }, .next_idx = i };

    if (tags[i] == .question) {
        var inner = parseColumnType(source, tokens, i + 1, limit, col_name, enums);
        inner.col.is_optional = true;
        if (inner.col.elem_type != .handle_t) inner.col.byte_size = tu.alignUp(tu.alignUp(1, inner.col.alignment) +| inner.col.byte_size, inner.col.alignment);
        return inner;
    }
    if (tags[i] == .l_bracket) {
        i = tu.skipComments(tags, i + 1, limit);
        var count: u32 = 1;
        if (i < limit and tags[i] == .number) {
            count = ast.parseUnsignedStripUnderscore(lexer.sliceOf(source, tokens, i)) orelse 1;
            i = tu.skipComments(tags, i + 1, limit);
        }
        if (i < limit and tags[i] == .r_bracket) i += 1;
        var elem = parseColumnType(source, tokens, i, limit, col_name, enums);
        elem.col.kind = .array;
        elem.col.len = count;
        elem.col.byte_size = count *| elem.col.byte_size;
        return elem;
    }

    const word = lexer.sliceOf(source, tokens, i);
    if (std.mem.eql(u8, word, "Untrusted")) {
        const lp = tu.skipComments(tags, i + 1, limit);
        if (lp < limit and tags[lp] == .l_paren) {
            var inner = parseColumnType(source, tokens, lp + 1, limit, col_name, enums);
            inner.col.is_untrusted = true;
            var end_i = tu.skipComments(tags, inner.next_idx, limit);
            if (end_i < limit and tags[end_i] == .r_paren) end_i += 1;
            inner.next_idx = end_i;
            return inner;
        }
    }
    if (std.mem.eql(u8, word, "Arena") or std.mem.eql(u8, word, "Utf8")) {
        const is_arena = word[0] == 'A';
        var j = tu.skipComments(tags, i + 1, limit);
        var cap_bytes: u32 = 0;
        var is_ring = false;
        if (j < limit and tags[j] == .l_paren) {
            j = tu.skipComments(tags, j + 1, limit);
            if (j < limit and tags[j] == .number) {
                cap_bytes = @intCast(@min(tu.parseByteSize(lexer.sliceOf(source, tokens, j)) orelse 0, std.math.maxInt(u32)));
                j = tu.skipComments(tags, j + 1, limit);
            }
            if (j < limit and tags[j] == .comma) {
                j = tu.skipComments(tags, j + 1, limit);
                if (j < limit and std.mem.eql(u8, lexer.sliceOf(source, tokens, j), "ring")) is_ring = true;
                while (j < limit and tags[j] != .r_paren) : (j += 1) {}
            }
            if (j < limit and tags[j] == .r_paren) j += 1;
        }
        return .{ .col = .{ .name = col_name, .kind = if (is_arena) .string_arena else .utf8_inline, .elem_type = if (is_arena) .arena_t else .utf8_t, .type_name = word, .elem_size = 1, .alignment = if (is_ring) 8 else 1, .len = cap_bytes, .byte_size = if (is_ring) cap_bytes +| 8 else cap_bytes, .is_ring_arena = is_ring }, .next_idx = j };
    }
    if (std.mem.eql(u8, word, "Handle")) {
        var j = tu.skipComments(tags, i + 1, limit);
        var target: ?[]const u8 = null;
        if (j < limit and tags[j] == .l_paren) {
            const inner = tu.skipComments(tags, j + 1, limit);
            if (inner < limit and tu.isWordTag(tags[inner])) target = lexer.sliceOf(source, tokens, inner);
            j = tu.skipBalancedParens(tags, j, limit);
        }
        return .{ .col = .{ .name = col_name, .kind = .scalar, .elem_type = .handle_t, .type_name = "Handle", .handle_target = target, .elem_size = 4, .alignment = 4, .byte_size = 4 }, .next_idx = j };
    }
    if (scalarFromName(word)) |st| return .{ .col = .{ .name = col_name, .kind = .scalar, .elem_type = st, .type_name = word, .elem_size = st.elemSize(), .alignment = st.elemAlign(), .byte_size = st.elemSize() }, .next_idx = i + 1 };
    for (enums) |e| {
        if (std.mem.eql(u8, e.name, word)) return .{ .col = .{ .name = col_name, .kind = .scalar, .elem_type = .enum_t, .type_name = word, .elem_size = e.byte_size, .alignment = e.byte_size, .byte_size = e.byte_size }, .next_idx = i + 1 };
    }
    var next_i = i + 1;
    if (next_i < limit and tags[next_i] == .l_paren) next_i = tu.skipBalancedParens(tags, next_i, limit);
    return .{ .col = .{ .name = col_name, .kind = .scalar, .elem_type = .u32_t, .type_name = word, .elem_size = 4, .alignment = 4, .byte_size = 4 }, .next_idx = next_i };
}

pub fn scalarFromName(w: []const u8) ?schema.ScalarType {
    const map = .{
        .{ "u8", schema.ScalarType.u8_t },       .{ "i8", schema.ScalarType.i8_t },       .{ "bool", schema.ScalarType.bool_t },
        .{ "u16", schema.ScalarType.u16_t },     .{ "Frames", schema.ScalarType.u16_t },  .{ "i16", schema.ScalarType.i16_t },
        .{ "u32", schema.ScalarType.u32_t },     .{ "Px", schema.ScalarType.u32_t },      .{ "Ms", schema.ScalarType.u32_t },
        .{ "Bytes", schema.ScalarType.u32_t },   .{ "i32", schema.ScalarType.i32_t },     .{ "f32", schema.ScalarType.f32_t },
        .{ "u64", schema.ScalarType.u64_t },     .{ "i64", schema.ScalarType.i64_t },     .{ "f64", schema.ScalarType.f64_t },
        .{ "Vec2", schema.ScalarType.vec2_t },   .{ "Vec3", schema.ScalarType.vec3_t },   .{ "Vec4", schema.ScalarType.vec4_t },
        .{ "f16", schema.ScalarType.f16_t },     .{ "Vec2h", schema.ScalarType.vec2h_t }, .{ "Vec3h", schema.ScalarType.vec3h_t },
        .{ "Vec4h", schema.ScalarType.vec4h_t },
        .{ "Quat", schema.ScalarType.quat_t },   .{ "Mat4", schema.ScalarType.mat4_t },   .{ "Aabb", schema.ScalarType.aabb_t },
        .{ "unit", schema.ScalarType.unit_t },
    };
    inline for (map) |entry| if (std.mem.eql(u8, w, entry[0])) return entry[1];
    return null;
}
