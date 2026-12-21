//! Program IR, linear-memory SoA slab layout types, and `action`/`fn` signature extraction
//! for the general-purpose `.hull` -> WebAssembly 2.0 compiler.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `slab_ir`, `wasm_enc.zig`, `wasm_prog_layout.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const enc = @import("wasm_enc.zig");
const layout_mod = @import("wasm_prog_layout.zig");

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

    pub fn isSignedInt(self: SlabType) bool {
        return self == .i32_t or self == .i64_t;
    }

    pub fn isUnsignedInt(self: SlabType) bool {
        return self == .u32_t or self == .u64_t;
    }

    pub fn isFloat(self: SlabType) bool {
        return self == .f32_t or self == .f64_t;
    }

    pub fn is64(self: SlabType) bool {
        return self == .i64_t or self == .u64_t or self == .f64_t;
    }
};

pub const ColLayout = struct {
    name: []const u8,
    elem_type: schema.ScalarType,
    elem_size: u32,
    alignment: u32,
    len: u32,
    rel_offset: u32,
    abs_offset: u32,
    byte_size: u32,
    is_array: bool,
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
    total_bytes: u32 = SLAB_BASE_OFFSET,
    min_pages: u32 = 1,

    pub fn deinit(self: *SlabLayout, gpa: std.mem.Allocator) void {
        for (self.tables.items) |*t| t.deinit(gpa);
        self.tables.deinit(gpa);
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
    table_idx: ?u32,
    scalar_type: SlabType,
    wasm_param_idx: u32,
};

pub const ProgFunc = struct {
    name: []const u8,
    is_action: bool,
    is_pub: bool = false,
    is_shared: bool = false,
    has_vec_sig: bool = false,
    is_exported: bool = true,
    ret_is_handle: bool = false,
    wasm_func_idx: u32,
    params: std.ArrayList(ProgParam) = .empty,
    scalar_param_count: u32 = 0,
    ret_type: SlabType = .void_t,
    body_start_tok: u32 = 0,
    end_tok: u32 = 0,

    pub fn deinit(self: *ProgFunc, gpa: std.mem.Allocator) void {
        self.params.deinit(gpa);
    }
};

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

pub fn isBuiltinName(name: []const u8) bool {
    const builtins = [_][]const u8{
        "f32",   "f64",  "i32",  "u32",   "i64",  "u64",   "bool", "some",
        "sqrt",  "floor", "ceil", "round", "trunc", "sin",  "cos",   "exp",  "atan2", "pow",
        "abs",   "min",  "max",  "clamp", "fract", "sign",  "fma",   "mix",  "smoothstep",
        "insert",
    };
    for (builtins) |b| if (std.mem.eql(u8, name, b)) return true;
    return false;
}

pub fn isVectorTypeName(name: []const u8) bool {
    return std.mem.eql(u8, name, "Vec2") or std.mem.eql(u8, name, "Vec3") or
        std.mem.eql(u8, name, "Vec4") or std.mem.eql(u8, name, "Quat") or
        std.mem.eql(u8, name, "Mat4");
}

/// Returns true if `unit` contains at least one top-level `action` or `fn` declaration with a `{ ... }` body.
pub fn hasProgramFunctions(source: []const u8, unit: *const syntax.ParsedUnit) bool {
    const tags = unit.tokens.items(.tag);
    var depth: usize = 0;
    var i: usize = 0;
    while (i < tags.len and tags[i] != .eof) : (i += 1) {
        if (tags[i] == .l_brace) { depth += 1; continue; }
        if (tags[i] == .r_brace) { depth -|= 1; continue; }
        if (depth == 0) {
            if (tags[i] == .kw_action) return true;
            if (tags[i] == .ident and std.mem.eql(u8, lexer.sliceOf(source, &unit.tokens, i), "fn")) {
                const nxt = skipComments(tags, i + 1, tags.len);
                if (nxt < tags.len and tags[nxt] == .ident) return true;
            }
        }
    }
    return false;
}

const FnPrefix = struct { is_pub: bool = false, is_shared: bool = false };

fn scanFnPrefix(source: []const u8, tokens: *const TokenList, pos: usize) FnPrefix {
    const tags = tokens.items(.tag);
    var res: FnPrefix = .{};
    var i = pos;
    var steps: usize = 0;
    while (i > 0 and steps < 2) {
        i -= 1;
        if (tags[i] == .comment) continue;
        if (tags[i] == .kw_pub) {
            res.is_pub = true;
            steps += 1;
        } else if (tags[i] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "@shared")) {
            res.is_shared = true;
            steps += 1;
        } else break;
    }
    return res;
}

/// Scans top-level `action` and `fn` declarations from `unit.tokens`.
pub fn collectFunctions(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir_mod: *const ir.IrModule,
) !std.ArrayList(ProgFunc) {
    var funcs: std.ArrayList(ProgFunc) = .empty;
    errdefer {
        for (funcs.items) |*f| f.deinit(gpa);
        funcs.deinit(gpa);
    }

    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    var i: usize = 0;
    var depth: usize = 0;

    while (i < tags.len and tags[i] != .eof) : (i += 1) {
        if (tags[i] == .l_brace) { depth += 1; continue; }
        if (tags[i] == .r_brace) { depth -|= 1; continue; }
        if (depth != 0) continue;

        const is_action = tags[i] == .kw_action;
        const is_fn = !is_action and tags[i] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "fn");
        if (!is_action and !is_fn) continue;

        const prefix = scanFnPrefix(source, tokens, i);
        const name_i = skipComments(tags, i + 1, tags.len);
        if (name_i >= tags.len or tags[name_i] != .ident) continue;
        const name = lexer.sliceOf(source, tokens, name_i);

        var hi = skipComments(tags, name_i + 1, tags.len);
        var p_start: usize = 0;
        var p_end: usize = 0;
        var has_parens = false;
        var ret_type: SlabType = .void_t;
        var ret_is_handle = false;
        var ret_is_vec = false;
        var body_open: ?usize = null;

        while (hi < tags.len and tags[hi] != .eof) : (hi += 1) {
            if (tags[hi] == .l_paren and !has_parens) {
                const rp = findMatching(tags, hi, tags.len, .l_paren, .r_paren) orelse break;
                p_start = hi + 1;
                p_end = rp;
                has_parens = true;
                hi = rp;
            } else if (tags[hi] == .arrow) {
                var rt = skipComments(tags, hi + 1, tags.len);
                if (rt < tags.len and tags[rt] == .question) rt = skipComments(tags, rt + 1, tags.len);
                if (rt < tags.len and isWordTag(tags[rt])) {
                    const rt_name = lexer.sliceOf(source, tokens, rt);
                    ret_type = parseScalarTypeName(rt_name);
                    ret_is_handle = std.mem.eql(u8, rt_name, "Handle");
                    ret_is_vec = isVectorTypeName(rt_name);
                    hi = rt;
                    const after_rt = skipComments(tags, rt + 1, tags.len);
                    if (ret_is_handle and after_rt < tags.len and tags[after_rt] == .l_paren) {
                        if (findMatching(tags, after_rt, tags.len, .l_paren, .r_paren)) |rp| hi = rp;
                    }
                }
            } else if (tags[hi] == .l_brace) {
                body_open = hi;
                break;
            }
        }
        const open_tok = body_open orelse continue;
        const close_tok = findMatching(tags, open_tok, tags.len, .l_brace, .r_brace) orelse continue;

        var pf: ProgFunc = .{
            .name = name,
            .is_action = is_action,
            .is_pub = prefix.is_pub,
            .is_shared = prefix.is_shared,
            .has_vec_sig = ret_is_vec,
            .ret_is_handle = ret_is_handle,
            .wasm_func_idx = @intCast(funcs.items.len),
            .ret_type = ret_type,
            .body_start_tok = @intCast(open_tok),
            .end_tok = @intCast(close_tok + 1),
        };
        errdefer pf.deinit(gpa);

        if (has_parens) {
            try parseFuncParams(gpa, source, tokens, p_start, p_end, ir_mod, &pf);
        }
        try funcs.append(gpa, pf);
        i = close_tok;
    }

    return funcs;
}

fn parseFuncParams(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    ir_mod: *const ir.IrModule,
    pf: *ProgFunc,
) !void {
    const tags = tokens.items(.tag);
    var i = start;
    var pdepth: usize = 0;
    while (i < end) : (i += 1) {
        if (tags[i] == .l_paren or tags[i] == .l_bracket) { pdepth += 1; continue; }
        if (tags[i] == .r_paren or tags[i] == .r_bracket) { pdepth -|= 1; continue; }
        if (pdepth != 0 or !isWordTag(tags[i])) continue;

        const col_i = skipComments(tags, i + 1, end);
        if (col_i >= end or tags[col_i] != .colon) continue;

        var t_i = skipComments(tags, col_i + 1, end);
        var is_mut = false;
        if (t_i < end and tags[t_i] == .kw_mut) {
            is_mut = true;
            t_i = skipComments(tags, t_i + 1, end);
        }
        if (t_i < end and tags[t_i] == .question) {
            t_i = skipComments(tags, t_i + 1, end);
        }
        if (t_i >= end or !isWordTag(tags[t_i])) continue;

        const pname = lexer.sliceOf(source, tokens, i);
        const tname = lexer.sliceOf(source, tokens, t_i);
        var tbl_idx: ?u32 = null;
        for (ir_mod.tables.items, 0..) |*t, ti| {
            if (std.mem.eql(u8, t.name, tname)) {
                tbl_idx = @intCast(ti);
                break;
            }
        }
        const is_handle = tbl_idx == null and std.mem.eql(u8, tname, "Handle");
        if (tbl_idx == null and isVectorTypeName(tname)) pf.has_vec_sig = true;
        const st: SlabType = if (tbl_idx != null) .i32_t else parseScalarTypeName(tname);
        const wp_idx: u32 = if (tbl_idx == null) pf.scalar_param_count else 0;
        if (tbl_idx == null) pf.scalar_param_count += 1;

        try pf.params.append(gpa, .{
            .name = pname,
            .type_name = tname,
            .is_mut = is_mut,
            .is_handle = is_handle,
            .table_idx = tbl_idx,
            .scalar_type = st,
            .wasm_param_idx = wp_idx,
        });
        i = t_i;
        if (is_handle) {
            const after = skipComments(tags, t_i + 1, end);
            if (after < end and tags[after] == .l_paren) {
                if (findMatching(tags, after, end, .l_paren, .r_paren)) |rp| i = rp;
            }
        }
    }
}
