//! Signature and table-reference facts for `@compute fn` declarations.
//! Wasm codegen, WGSL codegen, the prover, and the verifier all resolve the guarded table here,
//! so the `gid >= table._len` guard and the proof that relies on it cannot disagree.
//! Pure Layer 1: imports ONLY `std`, `hull_syntax`, `schema.zig`, `tok_util.zig`, `wgsl_names.zig`.
//!
//! `tables` arguments accept any slice whose items have a `name: []const u8` field.

const std = @import("std");
const syntax = @import("hull_syntax");
const schema = @import("schema.zig");
const tu = @import("tok_util.zig");
const wgsl_names = @import("wgsl_names.zig");
const barrier = @import("compute_barrier.zig");

const lexer = syntax.lexer;

/// One `[@builtin(attr)] name: [mut] Type` header parameter.
pub const Param = struct {
    name_tok: usize,
    /// First token of the type. It is `?` or `[` for optional and array types.
    type_tok: usize,
    is_mut: bool,
    /// Optional `@...` annotation token preceding this parameter.
    builtin_ann_tok: ?usize = null,
    /// Optional identifier inside `@builtin(<attr>)` preceding this parameter.
    builtin_tok: ?usize = null,
};

pub const ParamIter = struct {
    tags: []const lexer.Tag,
    pos: usize,
    end: usize,

    pub fn next(self: *ParamIter) ?Param {
        var pending_ann: ?usize = null;
        var pending_builtin: ?usize = null;
        while (self.pos < self.end) {
            const tok = self.pos;
            if (self.tags[tok] == .comment or self.tags[tok] == .comma) {
                self.pos += 1;
                continue;
            }
            if (self.tags[tok] == .annotation) {
                pending_ann = tok;
                const after_ann = tu.skipComments(self.tags, tok + 1, self.end);
                if (after_ann < self.end and self.tags[after_ann] == .l_paren) {
                    const inner = tu.skipComments(self.tags, after_ann + 1, self.end);
                    const rp = tu.findMatchingParen(self.tags, after_ann, self.end) orelse {
                        self.pos = self.end;
                        return null;
                    };
                    if (inner < rp and tu.isWordTag(self.tags[inner])) pending_builtin = inner;
                    self.pos = rp + 1;
                } else {
                    self.pos = after_ann;
                }
                continue;
            }
            const name_tok = tok;
            self.pos += 1;
            if (!tu.isWordTag(self.tags[name_tok])) {
                pending_ann = null;
                pending_builtin = null;
                continue;
            }
            const colon = tu.skipComments(self.tags, name_tok + 1, self.end);
            if (colon >= self.end or self.tags[colon] != .colon) {
                pending_ann = null;
                pending_builtin = null;
                continue;
            }

            var type_tok = tu.skipComments(self.tags, colon + 1, self.end);
            const is_mut = type_tok < self.end and self.tags[type_tok] == .kw_mut;
            if (is_mut) type_tok = tu.skipComments(self.tags, type_tok + 1, self.end);
            if (type_tok >= self.end) return null;

            self.pos = tu.findPropValueEnd(self.tags, type_tok, self.end);
            return .{ .name_tok = name_tok, .type_tok = type_tok, .is_mut = is_mut, .builtin_ann_tok = pending_ann, .builtin_tok = pending_builtin };
        }
        return null;
    }
};

/// Iterates the header parameters of declaration `decl_idx`.
pub fn params(unit: *const syntax.ParsedUnit, decl_idx: usize) ParamIter {
    const tags = unit.tokens.items(.tag);
    const name_tok: usize = unit.parse.decls.items(.name_tok)[decl_idx];
    const body_start: usize = unit.parse.decls.items(.body_start_tok)[decl_idx];
    const open = tu.skipComments(tags, name_tok + 1, body_start);
    const close = tu.findMatchingParen(tags, open, body_start) orelse return .{ .tags = tags, .pos = 0, .end = 0 };
    return .{ .tags = tags, .pos = open + 1, .end = close };
}

pub fn isGidType(type_name: []const u8) bool {
    return std.mem.eql(u8, type_name, "u32") or std.mem.eql(u8, type_name, "i32");
}

pub fn isComputeBuiltin(name: []const u8) bool {
    const names = [_][]const u8{
        "local_invocation_index", "local_invocation_id", "global_invocation_id",
        "workgroup_id",           "num_workgroups",      "subgroup_invocation_id",
        "subgroup_size",
    };
    for (names) |n| if (std.mem.eql(u8, name, n)) return true;
    return false;
}

pub fn isVec3ComputeBuiltin(name: []const u8) bool {
    return std.mem.eql(u8, name, "workgroup_id") or
        std.mem.eql(u8, name, "local_invocation_id") or
        std.mem.eql(u8, name, "global_invocation_id") or
        std.mem.eql(u8, name, "num_workgroups");
}

pub fn isSubgroupBuiltinParam(name: []const u8) bool {
    return std.mem.eql(u8, name, "subgroup_invocation_id") or std.mem.eql(u8, name, "subgroup_size");
}

pub fn hasComputeBuiltins(unit: *const syntax.ParsedUnit, decl_idx: usize) bool {
    var it = params(unit, decl_idx);
    while (it.next()) |p| if (p.builtin_tok != null) return true;
    return false;
}

/// Global-invocation-id parameters in `x`, `y`, `z` order. Extra parameters only add to `total`.
pub const GidParams = struct {
    axes: [3]Param = undefined,
    total: usize = 0,

    pub fn slice(self: *const GidParams) []const Param {
        return self.axes[0..@min(self.total, self.axes.len)];
    }
};

pub fn gidParams(source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize) GidParams {
    var res: GidParams = .{};
    var it = params(unit, decl_idx);
    while (it.next()) |p| {
        if (p.builtin_tok != null) continue;
        if (!isGidType(lexer.sliceOf(source, &unit.tokens, p.type_tok))) continue;
        if (res.total < res.axes.len) res.axes[res.total] = p;
        res.total += 1;
    }
    return res;
}

pub fn hasBarrierOrWorkgroup(tables: anytype, source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize) bool {
    const T = @TypeOf(tables[0]);
    if (@hasField(T, "is_workgroup")) {
        var pit = params(unit, decl_idx);
        while (pit.next()) |p| if (findTable(tables, lexer.sliceOf(source, &unit.tokens, p.type_tok))) |ti| if (tables[ti].is_workgroup) return true;
        var rit = directRefs(tables, source, unit, decl_idx);
        while (rit.next()) |r| if (tables[r.table_idx].is_workgroup) return true;
    }
    return barrier.callsBarrierTransitively(source, unit, decl_idx);
}

/// Returns the table of the automatic `if (gid >= table._len) { return; }` guard, or null.
/// Only a 1D plain-gid kernel without barriers/workgroup memory has an automatic guard.
pub fn guardTable(
    tables: anytype,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    decl_idx: usize,
) ?usize {
    if (hasComputeBuiltins(unit, decl_idx)) return null;
    if (gidParams(source, unit, decl_idx).total != 1) return null;
    if (tables.len > 0 and hasBarrierOrWorkgroup(tables, source, unit, decl_idx)) return null;
    return primaryTable(tables, source, unit, decl_idx);
}

pub fn findTable(tables: anytype, name: []const u8) ?usize {
    for (tables, 0..) |*t, ti| if (std.mem.eql(u8, t.name, name)) return ti;
    return null;
}

/// One `Table.field` reference in a body that names the table directly, not through a parameter.
pub const DirectRef = struct {
    table_idx: usize,
    name_tok: usize,
    is_write: bool,
};

pub fn DirectRefIter(comptime Tables: type) type {
    return struct {
        tables: Tables,
        source: []const u8,
        unit: *const syntax.ParsedUnit,
        decl_idx: usize,
        pos: usize,
        end: usize,

        pub fn next(self: *@This()) ?DirectRef {
            const tags = self.unit.tokens.items(.tag);
            while (self.pos < self.end) {
                const i = self.pos;
                self.pos += 1;
                if (tags[i] == .dot) {
                    // The next word is a field name, not a table name.
                    self.pos = tu.skipComments(tags, i + 1, self.end) + 1;
                    continue;
                }
                if (!tu.isWordTag(tags[i])) continue;
                const dot = tu.skipComments(tags, i + 1, self.end);
                if (dot >= self.end or tags[dot] != .dot) continue;
                const word = lexer.sliceOf(self.source, &self.unit.tokens, i);
                const table_idx = findTable(self.tables, word) orelse continue;
                if (isParamName(self.source, self.unit, self.decl_idx, word)) continue;
                return .{
                    .table_idx = table_idx,
                    .name_tok = i,
                    .is_write = isWrite(tags, self.unit.tokens.items(.start), dot, self.end) or
                        isAtomicTarget(self.source, self.unit, i),
                };
            }
            return null;
        }
    };
}

pub fn directRefs(
    tables: anytype,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    decl_idx: usize,
) DirectRefIter(@TypeOf(tables)) {
    const decls = &unit.parse.decls;
    return .{
        .tables = tables,
        .source = source,
        .unit = unit,
        .decl_idx = decl_idx,
        .pos = @as(usize, decls.items(.body_start_tok)[decl_idx]) + 1,
        .end = @as(usize, decls.items(.end_tok)[decl_idx]) -| 1,
    };
}

/// Returns the first written table of a kernel.
/// Candidates are table parameters, then direct references, both in source order.
/// The first candidate that the kernel writes wins. If it writes none, the first candidate wins.
pub fn primaryTable(
    tables: anytype,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    decl_idx: usize,
) ?usize {
    if (tables.len == 0) return null;
    const T = @TypeOf(tables[0]);
    var first: ?usize = null;
    var param_it = params(unit, decl_idx);
    while (param_it.next()) |p| {
        const ti = findTable(tables, lexer.sliceOf(source, &unit.tokens, p.type_tok)) orelse continue;
        if (@hasField(T, "is_workgroup") and tables[ti].is_workgroup) continue;
        if (@hasField(T, "is_uniform") and tables[ti].is_uniform) continue;
        if (p.is_mut) return ti;
        if (first == null) first = ti;
    }
    var ref_it = directRefs(tables, source, unit, decl_idx);
    while (ref_it.next()) |r| {
        if (@hasField(T, "is_workgroup") and tables[r.table_idx].is_workgroup) continue;
        if (@hasField(T, "is_uniform") and tables[r.table_idx].is_uniform) continue;
        if (r.is_write) return r.table_idx;
        if (first == null) first = r.table_idx;
    }
    return first;
}

pub fn isParamName(source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize, name: []const u8) bool {
    var it = params(unit, decl_idx);
    while (it.next()) |p| {
        if (std.mem.eql(u8, lexer.sliceOf(source, &unit.tokens, p.name_tok), name)) return true;
    }
    return false;
}

pub fn isWrite(tags: []const lexer.Tag, starts: []const u32, dot: usize, end: usize) bool {
    return writeOpTok(tags, starts, dot, end) != null;
}

/// Returns the assignment operator that follows the `.field`, `[index]`, and `.lane` suffixes from `dot`.
pub fn writeOpTok(tags: []const lexer.Tag, starts: []const u32, dot: usize, end: usize) ?usize {
    var i = dot;
    while (i < end) {
        switch (tags[i]) {
            .dot => i = tu.skipComments(tags, i + 1, end) + 1,
            .l_bracket => i = findCloseBracket(tags, i, end) + 1,
            else => break,
        }
        i = tu.skipComments(tags, i, end);
    }
    return if (tu.assignOpAt(tags, starts, i, end) != null) i else null;
}

fn findCloseBracket(tags: []const lexer.Tag, open: usize, end: usize) usize {
    var depth: usize = 0;
    for (open..end) |i| {
        if (tags[i] == .l_bracket) depth += 1;
        if (tags[i] == .r_bracket) depth -= 1;
        if (depth == 0) return i;
    }
    return end;
}

/// Returns the first column token of table `table_name` whose name WGSL reserves
/// (keyword or §15.3 reserved word). Skips `index`/`derived` entries and nested blocks.
pub fn reservedColumnTokForTable(source: []const u8, unit: *const syntax.ParsedUnit, table_name: []const u8) ?usize {
    const decls = &unit.parse.decls;
    for (decls.items(.kind), decls.items(.name_id), decls.items(.body_start_tok), decls.items(.end_tok)) |kind, name_id, bstart, end| {
        if (kind != .hull or !std.mem.eql(u8, unit.pool.slice(name_id), table_name)) continue;
        return nextReservedColumnTok(source, unit, bstart + 1, end -| 1, bstart + 1);
    }
    return null;
}

/// Scans `from..limit` (within a `hull` body starting at `body_start`) for the next stored column
/// whose name is a WGSL keyword or §15.3 reserved word. Skips `index`/`derived` entries and nested blocks.
pub fn nextReservedColumnTok(
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    body_start: usize,
    limit: usize,
    from: usize,
) ?usize {
    const tags = unit.tokens.items(.tag);
    var depth: usize = 0;
    for (body_start..limit) |i| {
        switch (tags[i]) {
            .l_brace, .l_paren, .l_bracket => {
                depth += 1;
                continue;
            },
            .r_brace, .r_paren, .r_bracket => {
                depth -|= 1;
                continue;
            },
            else => {},
        }
        if (i < from or depth != 0 or !tu.isWordTag(tags[i])) continue;
        const colon = tu.skipComments(tags, i + 1, limit);
        if (colon >= limit or tags[colon] != .colon) continue;
        if (prevToken(tags, i)) |prev| {
            if (tags[prev] == .kw_derived or tags[prev] == .kw_index) continue;
        }
        const name = lexer.sliceOf(source, &unit.tokens, i);
        if (wgsl_names.isKeyword(name) or wgsl_names.isReservedWord(name)) return i;
    }
    return null;
}

/// Returns true if any GPU function (`@shared`, `@gpu_fn`, `@compute`, `@vertex`, `@fragment`) calls `name`.
pub fn isCalledInGpuCode(source: []const u8, unit: *const syntax.ParsedUnit, name: []const u8) bool {
    const tags = unit.tokens.items(.tag);
    const decls = &unit.parse.decls;
    for (
        decls.items(.is_shared),
        decls.items(.is_gpu_fn),
        decls.items(.is_compute),
        decls.items(.is_vertex),
        decls.items(.is_fragment),
        decls.items(.body_start_tok),
        decls.items(.end_tok),
    ) |is_shared, is_gpu_fn, is_compute, is_vertex, is_fragment, start, end| {
        if (!is_shared and !is_gpu_fn and !is_compute and !is_vertex and !is_fragment) continue;
        for (start..end) |i| {
            if (!tu.isWordTag(tags[i])) continue;
            const next = tu.skipComments(tags, i + 1, end);
            if (next >= end or tags[next] != .l_paren) continue;
            if (std.mem.eql(u8, lexer.sliceOf(source, &unit.tokens, i), name)) return true;
        }
    }
    return false;
}

/// Returns true if `ref_tok` starts the first argument of `atomic_add(...)` or `atomic_exchange(...)`.
pub fn isAtomicTarget(source: []const u8, unit: *const syntax.ParsedUnit, ref_tok: usize) bool {
    const tags = unit.tokens.items(.tag);
    const open = prevToken(tags, ref_tok) orelse return false;
    if (tags[open] != .l_paren) return false;
    const callee = prevToken(tags, open) orelse return false;
    if (tags[callee] != .ident) return false;
    const name = lexer.sliceOf(source, &unit.tokens, callee);
    return std.mem.eql(u8, name, "atomic_add") or std.mem.eql(u8, name, "atomic_exchange");
}

fn prevToken(tags: []const lexer.Tag, tok: usize) ?usize {
    var i = tok;
    while (i > 0) {
        i -= 1;
        if (tags[i] != .comment) return i;
    }
    return null;
}

/// Returns true if a `@compute fn` or `@gpu_fn` calls `atomic_add`/`atomic_exchange` on `table_name.column`.
/// WGSL then declares the column as `atomic<T>` for the complete module, and every other access must be atomic.
pub fn isAtomicColumn(source: []const u8, unit: *const syntax.ParsedUnit, table_name: []const u8, column: []const u8) bool {
    const tags = unit.tokens.items(.tag);
    const decls = &unit.parse.decls;
    for (decls.items(.is_compute), decls.items(.is_gpu_fn), decls.items(.body_start_tok), decls.items(.end_tok), 0..) |is_compute, is_gpu_fn, start, end, di| {
        if (!is_compute and !(is_gpu_fn and @import("gpu_only.zig").isComputeReachableGpuFn(source, unit, di))) continue;
        for (start..end) |i| {
            if (!tu.isWordTag(tags[i]) or !isAtomicTarget(source, unit, i)) continue;
            const dot = tu.skipComments(tags, i + 1, end);
            const col = tu.skipComments(tags, dot + 1, end);
            if (col >= end or tags[dot] != .dot) continue;
            if (!std.mem.eql(u8, lexer.sliceOf(source, &unit.tokens, col), column)) continue;
            if (std.mem.eql(u8, tableNameOf(source, unit, di, lexer.sliceOf(source, &unit.tokens, i)), table_name)) return true;
        }
    }
    return false;
}

/// Resolves a body name to the type name of the parameter that it names, else to itself.
fn tableNameOf(source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize, name: []const u8) []const u8 {
    var it = params(unit, decl_idx);
    while (it.next()) |p| {
        if (std.mem.eql(u8, lexer.sliceOf(source, &unit.tokens, p.name_tok), name)) return lexer.sliceOf(source, &unit.tokens, p.type_tok);
    }
    return name;
}

pub const ColumnIssue = struct { message: []const u8, hint: []const u8 };

/// Explains why a `@compute fn` cannot access a column of type `elem_type`, or returns null.
/// WGSL storage has no 8-, 16-, or 64-bit elements. A packed write would need a read-modify-write of
/// a word that other invocations share, which is a data race and does not match Wasm.
pub fn unsupportedColumn(elem_type: schema.ScalarType) ?ColumnIssue {
    return switch (elem_type) {
        .f32_t, .i32_t, .u32_t, .handle_t, .vec2_t, .vec3_t, .vec4_t, .quat_t, .f16_t, .vec2h_t, .vec3h_t, .vec4h_t => null,
        .u8_t, .i8_t, .u16_t, .i16_t, .bool_t, .enum_t => .{ .message = "`@compute fn` cannot access a column that is narrower than 32 bits", .hint = "Declare the column as u32 or i32. Neighboring rows share one GPU word, so parallel writes would race." },
        .u64_t, .i64_t, .f64_t => .{ .message = "`@compute fn` cannot access a 64-bit column", .hint = "Declare the column as f32, i32, or u32. WGSL has no 64-bit types." },
        .mat4_t, .aabb_t => .{ .message = "`@compute fn` cannot access a Mat4 or Aabb column", .hint = "Store the data in Vec4 or f32 columns." },
        .utf8_t, .arena_t, .unit_t => .{ .message = "`@compute fn` cannot access a text, arena, or unit column", .hint = "Read the column in an `action` and pass numbers to the kernel." },
    };
}
