//! Table & enum schema IR extraction (`SlabTable`, columns, aligned ArrayBuffer offsets,
//! indexes, derived scalars, enums) + re-exports for `wire`, `query`, `stream`.
//! Pure Layer 1 module: imports ONLY `std` and `slab_syntax`.

const std = @import("std");
const syntax = @import("hull_syntax");
const tu = @import("tok_util.zig");
const net = @import("net_schema.zig");

const lexer = syntax.lexer;
const ast = syntax.ast;
const TokenList = lexer.TokenList;

pub const ParamSpec = tu.ParamSpec;
pub const HttpMethod = net.HttpMethod;
pub const EndpointSpec = net.EndpointSpec;
pub const WireSpec = net.WireSpec;
pub const QuerySpec = net.QuerySpec;
pub const StreamSpec = net.StreamSpec;

pub const EnumSpec = struct {
    name: []const u8,
    variants: std.ArrayList([]const u8) = .empty,
    byte_size: u32 = 1,
    pub fn deinit(self: *EnumSpec, gpa: std.mem.Allocator) void {
        self.variants.deinit(gpa);
    }
};

pub const ColumnKind = enum(u8) { scalar, array, string_arena, utf8_inline };
pub const ScalarType = enum(u8) {
    u8_t, i8_t, u16_t, i16_t, u32_t, i32_t, u64_t, i64_t,
    f32_t, f64_t, bool_t, handle_t, enum_t, utf8_t, arena_t, unit_t,
    // Layer-1 value math types (WGSL storage-buffer & WASM SIMD128 zero-copy ABI):
    // - Vec2: 8B  (2 x f32), align 8  — WGSL `vec2<f32>`
    // - Vec3: 16B (3 x f32 + 4B pad), align 16 — WGSL `vec3<f32>` 16B storage-buffer stride
    // - Vec4: 16B (4 x f32), align 16 — WGSL `vec4<f32>` & SIMD128 `v128`
    // - Quat: 16B (4 x f32 unit quaternion), align 16 — SIMD128 `v128` & WGSL `vec4<f32>`
    // - Mat4: 64B (16 x f32 column-major), align 16 — WGSL `mat4x4<f32>`
    // - Aabb: 32B (min: vec3<f32>+pad, max: vec3<f32>+pad), align 16 — 2x SIMD128 / WGSL zero-copy
    vec2_t, vec3_t, vec4_t, quat_t, mat4_t, aabb_t,

    pub fn elemSize(self: ScalarType) u32 {
        return switch (self) {
            .unit_t => 0,
            .u8_t, .i8_t, .bool_t, .enum_t, .utf8_t, .arena_t => 1,
            .u16_t, .i16_t => 2,
            .u32_t, .i32_t, .f32_t, .handle_t => 4,
            .u64_t, .i64_t, .f64_t, .vec2_t => 8,
            .vec3_t, .vec4_t, .quat_t => 16,
            .aabb_t => 32,
            .mat4_t => 64,
        };
    }

    pub fn elemAlign(self: ScalarType) u32 {
        return switch (self) {
            .unit_t, .u8_t, .i8_t, .bool_t, .enum_t, .utf8_t, .arena_t => 1,
            .u16_t, .i16_t => 2,
            .u32_t, .i32_t, .f32_t, .handle_t => 4,
            .u64_t, .i64_t, .f64_t, .vec2_t => 8,
            .vec3_t, .vec4_t, .quat_t, .aabb_t, .mat4_t => 16,
        };
    }

    pub fn f32Lanes(self: ScalarType) u32 {
        return switch (self) {
            .f32_t => 1,
            .vec2_t => 2,
            .vec3_t, .vec4_t, .quat_t => 4,
            .aabb_t => 8,
            .mat4_t => 16,
            else => 0,
        };
    }
};

pub const ColumnSpec = struct {
    name: []const u8,
    kind: ColumnKind,
    elem_type: ScalarType,
    type_name: []const u8,
    handle_target: ?[]const u8 = null,
    elem_size: u32,
    alignment: u32,
    len: u32 = 1,
    byte_size: u32,
    byte_offset: u32 = 0,
    is_optional: bool = false,
    is_untrusted: bool = false,
    is_ring_arena: bool = false,
    dirty_bit: u5 = 0,
    dirty_word: u1 = 0,
};

pub const IndexSpec = struct {
    name: []const u8,
    where_col: []const u8 = "",
    where_op: []const u8 = "",
    where_val: []const u8 = "",
    order_col: []const u8 = "",
    order_desc: bool = false,
    secondary_col: []const u8 = "",
    secondary_desc: bool = false,
    byte_offset: u32 = 0,
    byte_size: u32 = 0,
};

pub const DerivedSpec = struct {
    name: []const u8,
    type_name: []const u8,
    agg_op: []const u8 = "",
    target: []const u8 = "",
    byte_offset: u32 = 0,
    byte_size: u32 = 4,
    alignment: u32 = 4,
};

pub const SlabTable = struct {
    name: []const u8,
    capacity: u32,
    policy: ast.OverflowPolicy,
    persist: bool = false,
    /// `gpu hull`: the table has no bytes in CPU memory.
    is_gpu_only: bool = false,
    is_uniform: bool = false,
    is_ephemeral: bool = false,
    columns: std.ArrayList(ColumnSpec) = .empty,
    indexes: std.ArrayList(IndexSpec) = .empty,
    derived: std.ArrayList(DerivedSpec) = .empty,
    header_bytes: u32 = 0,
    dirty_offset: u32 = 0,
    total_bytes: u32 = 0,
    has_overflow_cols: bool = false,

    pub fn deinit(self: *SlabTable, gpa: std.mem.Allocator) void {
        self.columns.deinit(gpa);
        self.indexes.deinit(gpa);
        self.derived.deinit(gpa);
    }

    pub fn findColumn(self: *const SlabTable, col_name: []const u8) ?*const ColumnSpec {
        for (self.columns.items) |*c| {
            if (std.mem.eql(u8, c.name, col_name)) return c;
        }
        return null;
    }
};

pub fn extract(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, enums: *std.ArrayList(EnumSpec), tables: *std.ArrayList(SlabTable), wires: *std.ArrayList(WireSpec), queries: *std.ArrayList(QuerySpec), streams: *std.ArrayList(StreamSpec)) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const name_toks = decls.items(.name_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);
    const caps = decls.items(.capacity);
    const policies = decls.items(.policy);
    const persists = decls.items(.persist);

    for (kinds, 0..) |k, di| {
        if (k != .enum_decl) continue;
        var ev: EnumSpec = .{ .name = unit.pool.slice(name_ids[di]) };
        errdefer ev.deinit(gpa);
        for (body_starts[di] + 1..end_toks[di] -| 1) |ti| {
            if (tags[ti] == .ident) try ev.variants.append(gpa, lexer.sliceOf(source, tokens, ti));
        }
        ev.byte_size = if (ev.variants.items.len <= 256) 1 else 2;
        try enums.append(gpa, ev);
    }

    for (kinds, 0..) |k, di| {
        const dname = unit.pool.slice(name_ids[di]);
        switch (k) {
            .hull => {
                try tables.ensureUnusedCapacity(gpa, 1);
                tables.appendAssumeCapacity(try extractTable(gpa, source, tokens, dname, caps[di], policies[di], persists[di], body_starts[di], end_toks[di], enums.items));
                tables.items[tables.items.len - 1].is_gpu_only = decls.items(.is_gpu_only)[di];
                tables.items[tables.items.len - 1].is_uniform = decls.items(.is_uniform)[di];
                tables.items[tables.items.len - 1].is_ephemeral = decls.items(.is_ephemeral)[di];
            },
            .wire => {
                try wires.ensureUnusedCapacity(gpa, 1);
                wires.appendAssumeCapacity(try net.extractWire(gpa, source, tokens, dname, body_starts[di], end_toks[di]));
            },
            .query => {
                try queries.ensureUnusedCapacity(gpa, 1);
                queries.appendAssumeCapacity(try net.extractQuery(gpa, source, tokens, dname, name_toks[di] + 1, end_toks[di]));
            },
            .stream => try streams.append(gpa, net.extractStream(source, tokens, dname, name_toks[di] + 1, end_toks[di])),
            else => {},
        }
    }
}

fn extractTable(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, name: []const u8, capacity: u32, policy: ast.OverflowPolicy, persist: bool, body_start: u32, end_tok: u32, enums: []const EnumSpec) !SlabTable {
    const tags = tokens.items(.tag);
    var tbl: SlabTable = .{ .name = name, .capacity = capacity, .policy = policy, .persist = persist };
    errdefer tbl.deinit(gpa);
    var ti: usize = body_start + 1;
    const limit: usize = end_tok -| 1;
    while (ti < limit) {
        if (tags[ti] == .comment) {
            ti += 1;
            continue;
        }
        if (tags[ti] == .kw_index) {
            ti = try parseIndexEntry(gpa, source, tokens, ti + 1, limit, capacity, &tbl.indexes);
            continue;
        }
        if (tags[ti] == .kw_derived) {
            ti = try parseDerivedEntry(gpa, source, tokens, ti + 1, limit, enums, &tbl.derived);
            continue;
        }
        if (tu.isWordTag(tags[ti])) {
            const colon_i = tu.skipComments(tags, ti + 1, limit);
            if (colon_i < limit and tags[colon_i] == .colon) {
                const parsed = parseColumnType(source, tokens, colon_i + 1, limit, lexer.sliceOf(source, tokens, ti), enums);
                try tbl.columns.append(gpa, parsed.col);
                ti = parsed.next_idx;
                continue;
            }
        }
        ti += 1;
    }
    layoutTable(&tbl);
    return tbl;
}

fn layoutTable(tbl: *SlabTable) void {
    const policy_bytes: u32 = switch (tbl.policy) {
        .reject, .drop_newest => 0,
        .ring => 4,
        .lru => (4 *| tbl.capacity) +| 4,
    };
    var cursor: u32 = 8 +| (4 *| tbl.capacity);
    if (policy_bytes > 0) cursor = tu.alignUp(cursor, if (tbl.policy == .ring) 4 else 2) +| policy_bytes;
    tbl.header_bytes = cursor;

    std.mem.sort(ColumnSpec, tbl.columns.items, {}, colOrderLess);
    var max_align: u32 = 4;
    for (tbl.columns.items) |*c| {
        if (c.alignment > max_align) max_align = c.alignment;
        cursor = tu.alignUp(cursor, c.alignment);
        c.byte_offset = cursor;
        cursor +|= c.byte_size;
    }
    for (tbl.indexes.items) |*ix| {
        cursor = tu.alignUp(cursor, 2);
        ix.byte_offset = cursor;
        cursor +|= ix.byte_size;
    }
    for (tbl.derived.items) |*d| {
        const al = @max(d.alignment, 1);
        if (al > max_align) max_align = al;
        cursor = tu.alignUp(cursor, al);
        d.byte_offset = cursor;
        cursor +|= d.byte_size;
    }
    cursor = tu.alignUp(cursor, 4);
    tbl.dirty_offset = cursor;
    tbl.total_bytes = tu.alignUp(cursor +| 4, max_align);
}

fn colOrderLess(_: void, a: ColumnSpec, b: ColumnSpec) bool {
    const a_arena = a.kind == .string_arena;
    const b_arena = b.kind == .string_arena;
    if (a_arena != b_arena) return !a_arena;
    if (a.alignment != b.alignment) return a.alignment > b.alignment;
    return std.mem.order(u8, a.name, b.name) == .lt;
}

fn parseIndexEntry(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, limit: usize, cap: u32, out: *std.ArrayList(IndexSpec)) !usize {
    const tags = tokens.items(.tag);
    var i = tu.skipComments(tags, start, limit);
    if (i >= limit or !tu.isWordTag(tags[i])) return i;
    var spec: IndexSpec = .{ .name = lexer.sliceOf(source, tokens, i), .byte_size = (2 *| cap) +| 2 };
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

fn parseDerivedEntry(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, limit: usize, enums: []const EnumSpec, out: *std.ArrayList(DerivedSpec)) !usize {
    const tags = tokens.items(.tag);
    var i = tu.skipComments(tags, start, limit);
    if (i >= limit or !tu.isWordTag(tags[i])) return i;
    var d: DerivedSpec = .{ .name = lexer.sliceOf(source, tokens, i), .type_name = "u32" };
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

const ParsedCol = struct { col: ColumnSpec, next_idx: usize };

fn parseColumnType(source: []const u8, tokens: *const TokenList, start: usize, limit: usize, col_name: []const u8, enums: []const EnumSpec) ParsedCol {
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
        elem.col.byte_size = count *| elem.col.elem_size;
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

pub fn scalarFromName(w: []const u8) ?ScalarType {
    const map = .{
        .{ "u8", ScalarType.u8_t },       .{ "i8", ScalarType.i8_t },       .{ "bool", ScalarType.bool_t },
        .{ "u16", ScalarType.u16_t },     .{ "Frames", ScalarType.u16_t },  .{ "i16", ScalarType.i16_t },
        .{ "u32", ScalarType.u32_t },     .{ "Px", ScalarType.u32_t },      .{ "Ms", ScalarType.u32_t },
        .{ "Bytes", ScalarType.u32_t },   .{ "i32", ScalarType.i32_t },     .{ "f32", ScalarType.f32_t },
        .{ "u64", ScalarType.u64_t },     .{ "i64", ScalarType.i64_t },     .{ "f64", ScalarType.f64_t },
        .{ "Vec2", ScalarType.vec2_t },   .{ "Vec3", ScalarType.vec3_t },   .{ "Vec4", ScalarType.vec4_t },
        .{ "Quat", ScalarType.quat_t },   .{ "Mat4", ScalarType.mat4_t },   .{ "Aabb", ScalarType.aabb_t },
        .{ "unit", ScalarType.unit_t },
    };
    inline for (map) |entry| if (std.mem.eql(u8, w, entry[0])) return entry[1];
    return null;
}
