//! Table & enum schema IR extraction (`SlabTable`, columns, aligned ArrayBuffer offsets,
//! indexes, derived scalars, enums) + re-exports for `wire`, `query`, `stream`.
//! Pure Layer 1 module: imports ONLY `std` and `slab_syntax`.

const std = @import("std");
const syntax = @import("hull_syntax");
const tu = @import("tok_util.zig");
const net = @import("net_schema.zig");
const sp = @import("schema_parse.zig");

/// Universal L1d set-associativity anti-aliasing column stagger:
/// 3×128B Apple Silicon cache lines = 6×64B x86/ARM cache lines, 16-byte SIMD128 aligned.
pub const COLUMN_STAGGER_BYTES: u32 = 384;
pub const STAGGER_MIN_COLS: u32 = 4;
pub const scalarFromName = sp.scalarFromName;

pub fn isStaggerSize(byte_size: u64) bool {
    return byte_size >= 4096 and (byte_size % 4096) == 0;
}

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
    // - f16 / Vec2h / Vec3h / Vec4h: IEEE-754 half-precision GPU compute/workgroup types (`enable f16;`)
    vec2_t, vec3_t, vec4_t, quat_t, mat4_t, aabb_t, f16_t, vec2h_t, vec3h_t, vec4h_t,

    pub fn elemSize(self: ScalarType) u32 {
        return switch (self) {
            .unit_t => 0,
            .u8_t, .i8_t, .bool_t, .enum_t, .utf8_t, .arena_t => 1,
            .u16_t, .i16_t, .f16_t => 2,
            .u32_t, .i32_t, .f32_t, .handle_t, .vec2h_t => 4,
            .u64_t, .i64_t, .f64_t, .vec2_t, .vec3h_t, .vec4h_t => 8,
            .vec3_t, .vec4_t, .quat_t => 16,
            .aabb_t => 32,
            .mat4_t => 64,
        };
    }

    pub fn elemAlign(self: ScalarType) u32 {
        return switch (self) {
            .unit_t, .u8_t, .i8_t, .bool_t, .enum_t, .utf8_t, .arena_t => 1,
            .u16_t, .i16_t, .f16_t => 2,
            .u32_t, .i32_t, .f32_t, .handle_t, .vec2h_t => 4,
            .u64_t, .i64_t, .f64_t, .vec2_t, .vec3h_t, .vec4h_t => 8,
            .vec3_t, .vec4_t, .quat_t, .aabb_t, .mat4_t => 16,
        };
    }

    pub fn isHalf(self: ScalarType) bool {
        return self == .f16_t or self == .vec2h_t or self == .vec3h_t or self == .vec4h_t;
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
    /// Offset of this column's 4-lane SIMD block inside an AoSoA-4 block (`col_k * 16`).
    block_offset: u32 = 0,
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
    is_workgroup: bool = false,
    is_ephemeral: bool = false,
    layout_kind: ast.LayoutKind = .soa,
    columns: std.ArrayList(ColumnSpec) = .empty,
    indexes: std.ArrayList(IndexSpec) = .empty,
    derived: std.ArrayList(DerivedSpec) = .empty,
    header_bytes: u32 = 0,
    data_offset: u32 = 0,
    block_stride: u32 = 0,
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
                tables.appendAssumeCapacity(try extractTable(
                    gpa,
                    source,
                    tokens,
                    dname,
                    caps[di],
                    policies[di],
                    persists[di],
                    decls.items(.is_gpu_only)[di],
                    decls.items(.is_uniform)[di],
                    decls.items(.is_workgroup)[di],
                    decls.items(.is_ephemeral)[di],
                    decls.items(.layout_kind)[di],
                    body_starts[di],
                    end_toks[di],
                    enums.items,
                ));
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

pub fn isStaggerColumn(c: *const ColumnSpec) bool {
    return c.kind == .array and isStaggerSize(c.byte_size);
}

pub fn hasCompactGpuHeader(tbl: *const SlabTable) bool {
    if (!tbl.is_gpu_only or tbl.is_uniform or tbl.is_workgroup) return false;
    if (tbl.policy != .reject and tbl.policy != .drop_newest) return false;
    for (tbl.columns.items) |*c| {
        if (c.elem_type == .handle_t) return false;
    }
    return true;
}

/// Returns true when a CPU SoA table has >= `STAGGER_MIN_COLS` page-multiple array columns
/// (>= 4 KiB each) that would otherwise alias into the same L1d cache sets.
pub fn shouldStaggerTable(tbl: *const SlabTable) bool {
    if (tbl.is_uniform or tbl.is_gpu_only or tbl.layout_kind == .aosoa4) return false;
    var qual: u32 = 0;
    for (tbl.columns.items) |*c| {
        if (isStaggerColumn(c)) {
            qual += 1;
            if (qual >= STAGGER_MIN_COLS) return true;
        }
    }
    return false;
}

fn extractTable(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    name: []const u8,
    capacity: u32,
    policy: ast.OverflowPolicy,
    persist: bool,
    is_gpu_only: bool,
    is_uniform: bool,
    is_workgroup: bool,
    is_ephemeral: bool,
    layout_kind: ast.LayoutKind,
    body_start: u32,
    end_tok: u32,
    enums: []const EnumSpec,
) !SlabTable {
    const tags = tokens.items(.tag);
    var tbl: SlabTable = .{
        .name = name,
        .capacity = capacity,
        .policy = policy,
        .persist = persist,
        .is_gpu_only = is_gpu_only,
        .is_uniform = is_uniform,
        .is_workgroup = is_workgroup,
        .is_ephemeral = is_ephemeral,
        .layout_kind = layout_kind,
    };
    errdefer tbl.deinit(gpa);
    var ti: usize = body_start + 1;
    const limit: usize = end_tok -| 1;
    while (ti < limit) {
        if (tags[ti] == .comment) {
            ti += 1;
            continue;
        }
        if (tags[ti] == .kw_index) {
            ti = try sp.parseIndexEntry(gpa, source, tokens, ti + 1, limit, capacity, &tbl.indexes);
            continue;
        }
        if (tags[ti] == .kw_derived) {
            ti = try sp.parseDerivedEntry(gpa, source, tokens, ti + 1, limit, enums, &tbl.derived);
            continue;
        }
        if (tu.isWordTag(tags[ti])) {
            const colon_i = tu.skipComments(tags, ti + 1, limit);
            if (colon_i < limit and tags[colon_i] == .colon) {
                const parsed = sp.parseColumnType(source, tokens, colon_i + 1, limit, lexer.sliceOf(source, tokens, ti), enums);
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
    var cursor: u32 = if (hasCompactGpuHeader(tbl))
        8
    else blk: {
        const policy_bytes: u32 = switch (tbl.policy) {
            .reject, .drop_newest => 0,
            .ring => 4,
            .lru => (4 *| tbl.capacity) +| 4,
        };
        var c: u32 = 8 +| (4 *| tbl.capacity);
        if (policy_bytes > 0) c = tu.alignUp(c, if (tbl.policy == .ring) 4 else 2) +| policy_bytes;
        break :blk c;
    };
    tbl.header_bytes = cursor;

    std.mem.sort(ColumnSpec, tbl.columns.items, {}, colOrderLess);
    if (tbl.layout_kind == .aosoa4) {
        const data_off = tu.alignUp(cursor, 16);
        const stride: u32 = @as(u32, @intCast(tbl.columns.items.len)) *| 16;
        tbl.data_offset = data_off;
        tbl.block_stride = stride;
        for (tbl.columns.items, 0..) |*c, k| {
            if (c.kind == .scalar) c.len = tbl.capacity;
            c.byte_size = tbl.capacity *| 4;
            c.alignment = 16;
            c.block_offset = @as(u32, @intCast(k)) *| 16;
            c.byte_offset = data_off +| c.block_offset;
        }
        const data_bytes = (tbl.capacity / 4) *| stride;
        cursor = tu.alignUp(data_off +| data_bytes, 4);
        tbl.dirty_offset = cursor;
        tbl.total_bytes = tu.alignUp(cursor +| 4, 16);
        return;
    }
    const stagger = shouldStaggerTable(tbl);
    var placed_qual: u32 = 0;
    var max_align: u32 = 4;
    for (tbl.columns.items) |*c| {
        if (c.alignment > max_align) max_align = c.alignment;
        if (stagger and isStaggerColumn(c)) {
            if (placed_qual > 0) cursor +|= COLUMN_STAGGER_BYTES;
            placed_qual += 1;
        }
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
