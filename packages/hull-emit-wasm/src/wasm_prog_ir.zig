//! Program IR, linear-memory SoA slab layout types, and `action`/`fn` signature extraction
//! for the general-purpose `.hull` -> WebAssembly 2.0 compiler.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `slab_ir`, `wasm_enc.zig`, `wasm_prog_layout.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const enc = @import("wasm_enc.zig");
const layout_mod = @import("wasm_prog_layout.zig");
const collect_mod = @import("wasm_prog_collect.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const schema = ir.schema;

pub const SLAB_BASE_OFFSET: u32 = 64;

pub const SlabType = enum(u8) {
    void_t,
    i32_t,
    u32_t,
    i64_t,
    u64_t,
    f32_t,
    f64_t,
    bool_t,

    pub fn toWasm(self: SlabType) ?enc.ValType {
        return switch (self) {
            .void_t => null,
            .i32_t, .u32_t, .bool_t => .i32,
            .i64_t, .u64_t => .i64,
            .f32_t => .f32,
            .f64_t => .f64,
        };
    }

    pub fn isInt(self: SlabType) bool {
        return switch (self) {
            .i32_t, .u32_t, .i64_t, .u64_t, .bool_t => true,
            else => false,
        };
    }

    pub fn isSignedInt(self: SlabType) bool { return self == .i32_t or self == .i64_t; }
    pub fn isUnsignedInt(self: SlabType) bool { return self == .u32_t or self == .u64_t; }
    pub fn isFloat(self: SlabType) bool { return self == .f32_t or self == .f64_t; }
    pub fn is64(self: SlabType) bool { return self == .i64_t or self == .u64_t or self == .f64_t; }
};

pub const ColLayout = struct {
    name: []const u8,
    elem_type: schema.ScalarType,
    elem_size: u32,
    alignment: u32,
    len: u32,
    rel_offset: u32,
    abs_offset: u32,
    /// Offset of this column's 4-lane SIMD block inside an AoSoA-4 block (`col_k * 16`).
    block_offset: u32 = 0,
    byte_size: u32,
    is_array: bool,
    /// A kernel calls `atomic_add` on this column, so WGSL declares it as `atomic<T>`.
    is_atomic: bool = false,
    handle_target: ?[]const u8 = null,
    enum_name: ?[]const u8 = null,
};

pub const EnumLayout = struct {
    name: []const u8,
    variants: []const []const u8,
};

pub const TableLayout = struct {
    name: []const u8,
    capacity: u32,
    policy: syntax.ast.OverflowPolicy = .reject,
    base_offset: u32,
    header_bytes: u32 = 16,
    order_offset: u32 = 0,
    gens_offset: u32 = 0,
    total_bytes: u32,
    /// `gpu hull` / `uniform hull`: no linear memory. `base_offset` is 0, so absolute offsets equal relative ones.
    is_gpu_only: bool = false,
    /// `uniform hull`: 16-byte std140 WGSL uniform struct (no `_len`/`_gen` header).
    is_uniform: bool = false,
    /// `@workgroup hull`: workgroup-shared SRAM table (`var<workgroup>`, 0 B Wasm RAM, 0 bindings).
    is_workgroup: bool = false,
    /// `@ephemeral hull`: transient CPU table excluded from `hull_slab_hash` and `hull_reset_authoritative`.
    is_ephemeral: bool = false,
    layout_kind: syntax.ast.LayoutKind = .soa,
    data_offset: u32 = 0,
    block_stride: u32 = 0,
    columns: std.ArrayList(ColLayout) = .empty,

    pub fn deinit(self: *TableLayout, gpa: std.mem.Allocator) void {
        self.columns.deinit(gpa);
    }

    pub fn findColumn(self: *const TableLayout, name: []const u8) ?*const ColLayout {
        for (self.columns.items) |*c| {
            if (std.mem.eql(u8, c.name, name)) return c;
        }
        return null;
    }

    /// Synthetic `[capacity]u16` column descriptor for `t.order[i]` backed by the table header.
    pub fn orderColumn(self: *const TableLayout) ColLayout {
        return .{
            .name = "order",
            .elem_type = .u16_t,
            .elem_size = 2,
            .alignment = 2,
            .len = self.capacity,
            .rel_offset = 8,
            .abs_offset = self.order_offset,
            .byte_size = 2 *| self.capacity,
            .is_array = true,
        };
    }
};

pub const SlabLayout = struct {
    tables: std.ArrayList(TableLayout) = .empty,
    enums: std.ArrayList(EnumLayout) = .empty,
    total_bytes: u32 = SLAB_BASE_OFFSET,
    min_pages: u32 = 1,
    layout_hash: [16]u8 = "0000000000000000".*,

    pub fn deinit(self: *SlabLayout, gpa: std.mem.Allocator) void {
        for (self.tables.items) |*t| t.deinit(gpa);
        self.tables.deinit(gpa);
        for (self.enums.items) |*e| gpa.free(e.variants);
        self.enums.deinit(gpa);
    }

    /// GPU buffer bytes of all `gpu hull` tables. `total_bytes` does not include them.
    pub fn gpuBytes(self: *const SlabLayout) u32 {
        var sum: u32 = 0;
        for (self.tables.items) |*t| if (t.is_gpu_only and !t.is_workgroup) {
            sum +|= t.total_bytes;
        };
        return sum;
    }

    pub fn findTable(self: *const SlabLayout, name: []const u8) ?*const TableLayout {
        for (self.tables.items) |*t| {
            if (std.mem.eql(u8, t.name, name)) return t;
        }
        return null;
    }
};

pub const ProgParam = struct {
    name: []const u8,
    type_name: []const u8,
    is_mut: bool,
    is_handle: bool = false,
    handle_target: ?[]const u8 = null,
    enum_name: ?[]const u8 = null,
    table_idx: ?u32,
    scalar_type: SlabType,
    wasm_param_idx: u32,
};

pub const ProgFunc = struct {
    name: []const u8,
    is_action: bool,
    is_pub: bool = false,
    is_shared: bool = false,
    is_compute: bool = false,
    tune_spec: syntax.ast.TuneSpec = .{},
    /// First of 2 mutable `i32` globals (`base` = tile, `base+1` = unroll) for CPU `@tune` functions.
    tune_global_base: ?u32 = null,
    /// Table whose `len` bounds a `@compute fn` invocation id (index into `IrModule.tables`).
    guard_table_idx: ?u32 = null,
    has_vec_sig: bool = false,
    is_exported: bool = true,
    export_dispatch: bool = false,
    ret_is_handle: bool = false,
    ret_handle_target: ?[]const u8 = null,
    ret_enum_name: ?[]const u8 = null,
    wasm_func_idx: u32,
    params: std.ArrayList(ProgParam) = .empty,
    scalar_param_count: u32 = 0,
    ret_type: SlabType = .void_t,
    name_tok: u32 = 0,
    body_start_tok: u32 = 0,
    end_tok: u32 = 0,

    pub fn deinit(self: *ProgFunc, gpa: std.mem.Allocator) void {
        self.params.deinit(gpa);
    }
};

/// Returns true when a 1D exported `@compute fn k(i: u32, ...)` emits `<k>_dispatch(start, count)`
/// without colliding with an existing function or action named `<k>_dispatch`.
pub fn hasBatchDispatch(f: *const ProgFunc, funcs: []const ProgFunc) bool {
    if (!f.is_compute or !f.is_exported or f.scalar_param_count != 1 or f.ret_type != .void_t) return false;
    const suffix = "_dispatch";
    for (funcs) |*other| {
        if (other.name.len == f.name.len + suffix.len and
            std.mem.startsWith(u8, other.name, f.name) and
            std.mem.endsWith(u8, other.name, suffix))
        {
            return false;
        }
    }
    return true;
}

pub fn buildSlabLayout(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir_mod: *const ir.IrModule,
    funcs: []const ProgFunc,
) !SlabLayout {
    return layout_mod.buildSlabLayout(gpa, source, unit, ir_mod, funcs);
}

pub fn parseScalarTypeName(name: []const u8) SlabType {
    if (std.mem.eql(u8, name, "f64")) return .f64_t;
    if (std.mem.eql(u8, name, "f32")) return .f32_t;
    if (std.mem.eql(u8, name, "i64")) return .i64_t;
    if (std.mem.eql(u8, name, "u64")) return .u64_t;
    if (std.mem.eql(u8, name, "bool")) return .bool_t;
    if (std.mem.eql(u8, name, "u32") or std.mem.eql(u8, name, "u16") or std.mem.eql(u8, name, "u8") or
        std.mem.eql(u8, name, "Px") or std.mem.eql(u8, name, "Ms") or std.mem.eql(u8, name, "Bytes") or
        std.mem.eql(u8, name, "Frames") or std.mem.eql(u8, name, "Handle")) return .u32_t;
    if (std.mem.eql(u8, name, "unit") or std.mem.eql(u8, name, "void")) return .void_t;
    return .i32_t;
}

pub fn scalarColToSlabType(st: schema.ScalarType) SlabType {
    return switch (st) {
        .f32_t, .vec2_t, .vec3_t, .vec4_t, .quat_t, .aabb_t, .mat4_t => .f32_t,
        .f64_t => .f64_t,
        .bool_t => .bool_t,
        .u8_t, .u16_t, .u32_t, .enum_t, .handle_t => .u32_t,
        .u64_t => .u64_t,
        .i8_t, .i16_t, .i32_t => .i32_t,
        .i64_t => .i64_t,
        else => .i32_t,
    };
}

pub fn alignUp(val: u32, alignment: u32) u32 {
    const a: u32 = if (alignment == 0) 1 else alignment;
    const rem = val % a;
    return if (rem == 0) val else val +| (a - rem);
}

pub fn skipComments(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit and tags[i] == .comment) : (i += 1) {}
    return i;
}

pub fn findMatching(tags: []const Tag, start: usize, limit: usize, open: Tag, close: Tag) ?usize {
    if (start >= limit or tags[start] != open) return null;
    var depth: usize = 0;
    var i = start;
    while (i < limit) : (i += 1) {
        if (tags[i] == open) depth += 1 else if (tags[i] == close) {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

pub fn isWordTag(t: Tag) bool {
    return t == .ident or (@intFromEnum(t) >= @intFromEnum(Tag.kw_pub) and @intFromEnum(t) <= @intFromEnum(Tag.kw_none));
}

pub const isContextualIdentTag = syntax.isContextualIdent;

pub fn scalarTypeName(st: schema.ScalarType) []const u8 {
    return switch (st) {
        .u8_t => "u8",       .i8_t => "i8",       .u16_t => "u16",     .i16_t => "i16",
        .u32_t => "u32",     .i32_t => "i32",     .u64_t => "u64",     .i64_t => "i64",
        .f32_t => "f32",     .f64_t => "f64",     .bool_t => "bool",   .handle_t => "handle",
        .enum_t => "enum",   .utf8_t => "utf8",   .arena_t => "arena", .unit_t => "unit",
        .vec2_t => "vec2",   .vec3_t => "vec3",   .vec4_t => "vec4",   .quat_t => "quat",
        .mat4_t => "mat4",   .aabb_t => "aabb",
        .f16_t => "f16",     .vec2h_t => "vec2h", .vec3h_t => "vec3h", .vec4h_t => "vec4h",
    };
}

pub fn policyName(p: syntax.ast.OverflowPolicy) []const u8 {
    return switch (p) {
        .reject => "reject",
        .ring => "ring",
        .lru => "lru",
        .drop_newest => "drop_newest",
    };
}

pub const TypedArrayInfo = struct {
    ctor: []const u8,
    lanes: u32,
};

pub fn colTypedArray(col: *const ColLayout) TypedArrayInfo {
    return switch (col.elem_type) {
        .f32_t => .{ .ctor = "Float32Array", .lanes = 1 },
        .vec2_t => .{ .ctor = "Float32Array", .lanes = 2 },
        .vec3_t, .vec4_t, .quat_t => .{ .ctor = "Float32Array", .lanes = 4 },
        .aabb_t => .{ .ctor = "Float32Array", .lanes = 8 },
        .mat4_t => .{ .ctor = "Float32Array", .lanes = 16 },
        .f64_t => .{ .ctor = "Float64Array", .lanes = 1 },
        .i32_t => .{ .ctor = "Int32Array", .lanes = 1 },
        .u32_t, .handle_t => .{ .ctor = "Uint32Array", .lanes = 1 },
        .i16_t => .{ .ctor = "Int16Array", .lanes = 1 },
        .u16_t, .f16_t => .{ .ctor = "Uint16Array", .lanes = 1 },
        .vec2h_t => .{ .ctor = "Uint16Array", .lanes = 2 },
        .vec3h_t, .vec4h_t => .{ .ctor = "Uint16Array", .lanes = 4 },
        .i8_t => .{ .ctor = "Int8Array", .lanes = 1 },
        .u8_t, .bool_t, .enum_t, .utf8_t, .arena_t, .unit_t => .{ .ctor = "Uint8Array", .lanes = 1 },
        .u64_t => .{ .ctor = "BigUint64Array", .lanes = 1 },
        .i64_t => .{ .ctor = "BigInt64Array", .lanes = 1 },
    };
}

pub fn colLanes(st: schema.ScalarType) u32 {
    return switch (st) {
        .vec2_t, .vec2h_t => 2,
        .vec3_t, .vec4_t, .quat_t, .vec3h_t, .vec4h_t => 4,
        .aabb_t => 8,
        .mat4_t => 16,
        else => 1,
    };
}

pub fn isBuiltinName(name: []const u8) bool {
    const builtins = [_][]const u8{
        "f32",   "f64",  "i32",  "u32",   "i64",  "u64",   "bool", "some",
        "sqrt",  "floor", "ceil", "round", "trunc", "sin",  "cos",   "exp",  "exp2", "log", "log2", "tanh", "atan2", "pow",
        "abs",   "min",  "max",  "clamp", "fract", "sign",  "fma",   "mix",  "smoothstep", "select",
        "bitcast_u32", "bitcast_f32", "f32_to_f16", "f16_to_f32",
        "insert", "alive", "delete", "atomic_add", "hash_u32", "rand_f32", "wrapping_add", "wrapping_mul", "wrapping_sub",
    };
    for (builtins) |b| if (std.mem.eql(u8, name, b)) return true;
    return false;
}

pub fn isVectorTypeName(name: []const u8) bool {
    return std.mem.eql(u8, name, "Vec2") or std.mem.eql(u8, name, "Vec3") or
        std.mem.eql(u8, name, "Vec4") or std.mem.eql(u8, name, "Quat") or
        std.mem.eql(u8, name, "Mat4") or std.mem.eql(u8, name, "f16") or
        std.mem.eql(u8, name, "Vec2h") or std.mem.eql(u8, name, "Vec3h") or
        std.mem.eql(u8, name, "Vec4h") or std.mem.eql(u8, name, "Vec3u");
}

/// Returns true if `unit` contains at least one top-level `action` or `fn` declaration with a `{ ... }` body.
pub fn hasProgramFunctions(source: []const u8, unit: *const syntax.ParsedUnit) bool {
    return collect_mod.hasProgramFunctions(source, unit);
}

/// Scans top-level `action` and `fn` declarations from `unit.tokens`.
pub fn collectFunctions(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir_mod: *const ir.IrModule,
) !std.ArrayList(ProgFunc) {
    return collect_mod.collectFunctions(gpa, source, unit, ir_mod);
}
