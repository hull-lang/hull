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

const lexer = syntax.lexer;

/// One `name: [mut] Type` header parameter.
pub const Param = struct {
    name_tok: usize,
    /// First token of the type. It is `?` or `[` for optional and array types.
    type_tok: usize,
    is_mut: bool,
};

pub const ParamIter = struct {
    tags: []const lexer.Tag,
    pos: usize,
    end: usize,

    pub fn next(self: *ParamIter) ?Param {
        while (self.pos < self.end) {
            const name_tok = self.pos;
            self.pos += 1;
            if (!tu.isWordTag(self.tags[name_tok])) continue;
            const colon = tu.skipComments(self.tags, name_tok + 1, self.end);
            if (colon >= self.end or self.tags[colon] != .colon) continue;

            var type_tok = tu.skipComments(self.tags, colon + 1, self.end);
            const is_mut = type_tok < self.end and self.tags[type_tok] == .kw_mut;
            if (is_mut) type_tok = tu.skipComments(self.tags, type_tok + 1, self.end);
            if (type_tok >= self.end) return null;

            self.pos = tu.findPropValueEnd(self.tags, type_tok, self.end);
            return .{ .name_tok = name_tok, .type_tok = type_tok, .is_mut = is_mut };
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

/// Returns the global-invocation-id parameter: the first `u32` or `i32` parameter.
pub fn gidParam(source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize) ?Param {
    var it = params(unit, decl_idx);
    while (it.next()) |p| if (isGidType(lexer.sliceOf(source, &unit.tokens, p.type_tok))) return p;
    return null;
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
                    .is_write = isWrite(tags, self.unit.tokens.items(.start), dot, self.end),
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

/// Returns the table whose `len` bounds the invocation id.
/// Candidates are table parameters, then direct references, both in source order.
/// The first candidate that the kernel writes wins. If it writes none, the first candidate wins.
pub fn primaryTable(
    tables: anytype,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    decl_idx: usize,
) ?usize {
    var first: ?usize = null;
    var param_it = params(unit, decl_idx);
    while (param_it.next()) |p| {
        const ti = findTable(tables, lexer.sliceOf(source, &unit.tokens, p.type_tok)) orelse continue;
        if (p.is_mut) return ti;
        if (first == null) first = ti;
    }
    var ref_it = directRefs(tables, source, unit, decl_idx);
    while (ref_it.next()) |r| {
        if (r.is_write) return r.table_idx;
        if (first == null) first = r.table_idx;
    }
    return first;
}

fn isParamName(source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize, name: []const u8) bool {
    var it = params(unit, decl_idx);
    while (it.next()) |p| {
        if (std.mem.eql(u8, lexer.sliceOf(source, &unit.tokens, p.name_tok), name)) return true;
    }
    return false;
}

/// Returns true if `.field`, `[index]`, and `.lane` suffixes from `dot` end at an assignment operator.
pub fn isWrite(tags: []const lexer.Tag, starts: []const u32, dot: usize, end: usize) bool {
    var i = dot;
    while (i < end) {
        switch (tags[i]) {
            .dot => i = tu.skipComments(tags, i + 1, end) + 1,
            .l_bracket => i = findCloseBracket(tags, i, end) + 1,
            else => break,
        }
        i = tu.skipComments(tags, i, end);
    }
    return tu.assignOpAt(tags, starts, i, end) != null;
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

/// Returns the first table column whose name WGSL reserves. Column names become struct members, so one
/// such name makes the complete `compute.wgsl` module invalid.
pub fn reservedColumnTok(source: []const u8, unit: *const syntax.ParsedUnit) ?usize {
    const tags = unit.tokens.items(.tag);
    const decls = &unit.parse.decls;
    for (decls.items(.kind), decls.items(.start_tok), decls.items(.end_tok)) |kind, start, end| {
        if (kind != .hull) continue;
        for (start..end) |i| {
            if (!tu.isWordTag(tags[i])) continue;
            const colon = tu.skipComments(tags, i + 1, end);
            if (colon >= end or tags[colon] != .colon) continue;
            const name = lexer.sliceOf(source, &unit.tokens, i);
            if (wgsl_names.isKeyword(name) or wgsl_names.isReservedWord(name)) return i;
        }
    }
    return null;
}

/// Returns true if a `@shared fn` or `@compute fn` body calls `name`. A kernel with that name would hide
/// the WGSL builtin that the call needs, or WGSL would reject the call because the kernel is an entry point.
pub fn isCalledInGpuCode(source: []const u8, unit: *const syntax.ParsedUnit, name: []const u8) bool {
    const tags = unit.tokens.items(.tag);
    const decls = &unit.parse.decls;
    for (decls.items(.is_shared), decls.items(.is_compute), decls.items(.body_start_tok), decls.items(.end_tok)) |is_shared, is_compute, start, end| {
        if (!is_shared and !is_compute) continue;
        for (start..end) |i| {
            if (!tu.isWordTag(tags[i])) continue;
            const next = tu.skipComments(tags, i + 1, end);
            if (next >= end or tags[next] != .l_paren) continue;
            if (std.mem.eql(u8, lexer.sliceOf(source, &unit.tokens, i), name)) return true;
        }
    }
    return false;
}

pub const ColumnIssue = struct { message: []const u8, hint: []const u8 };

/// Explains why a `@compute fn` cannot access a column of type `elem_type`, or returns null.
/// WGSL storage has no 8-, 16-, or 64-bit elements. A packed write would need a read-modify-write of
/// a word that other invocations share, which is a data race and does not match Wasm.
pub fn unsupportedColumn(elem_type: schema.ScalarType) ?ColumnIssue {
    return switch (elem_type) {
        .f32_t, .i32_t, .u32_t, .handle_t, .vec2_t, .vec3_t, .vec4_t, .quat_t => null,
        .u8_t, .i8_t, .u16_t, .i16_t, .bool_t, .enum_t => .{
            .message = "`@compute fn` cannot access a column that is narrower than 32 bits",
            .hint = "Declare the column as u32 or i32. Neighboring rows share one GPU word, so parallel writes would race.",
        },
        .u64_t, .i64_t, .f64_t => .{
            .message = "`@compute fn` cannot access a 64-bit column",
            .hint = "Declare the column as f32, i32, or u32. WGSL has no 64-bit types.",
        },
        .mat4_t, .aabb_t => .{
            .message = "`@compute fn` cannot access a Mat4 or Aabb column",
            .hint = "Store the data in Vec4 or f32 columns.",
        },
        .utf8_t, .arena_t, .unit_t => .{
            .message = "`@compute fn` cannot access a text, arena, or unit column",
            .hint = "Read the column in an `action` and pass numbers to the kernel.",
        },
    };
}

const TestTable = struct { name: []const u8 };
const test_tables = [_]TestTable{ .{ .name = "Params" }, .{ .name = "Bodies" }, .{ .name = "Grid" } };

fn expectPrimary(expected: ?[]const u8, src: []const u8) !void {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    const tables: []const TestTable = &test_tables;
    const got = primaryTable(tables, src, &unit, 0);
    if (expected) |name| {
        try std.testing.expectEqualStrings(name, tables[got orelse return error.NoPrimaryTable].name);
    } else {
        try std.testing.expectEqual(@as(?usize, null), got);
    }
}

test "primaryTable prefers the first written table across parameters and direct references" {
    try expectPrimary("Bodies", "@compute fn k(i: u32, p: Params, b: mut Bodies) { b.x[i] = p.dt }");
    try expectPrimary("Params", "@compute fn k(i: u32, p: Params, b: Bodies) { let _v = b.x[i] * p.dt }");
    try expectPrimary("Bodies", "@compute fn k(i: u32) { Bodies.x[i] = Params.dt }");
    try expectPrimary("Bodies", "@compute fn k(i: u32) { let d = Params.dt\n Bodies.x[i] = d }");
    try expectPrimary("Bodies", "@compute fn k(i: u32, p: Params) { Bodies.x[i] = p.dt }");
    try expectPrimary("Params", "@compute fn k(i: u32) { let _v = Params.dt + Bodies.x[i] }");
    try expectPrimary(null, "@compute fn k(i: u32) { let _v = i }");
}

test "directRefs reports every compound assignment as a write and skips parameter aliases" {
    const gpa = std.testing.allocator;
    const tables: []const TestTable = &test_tables;
    const ops = [_][]const u8{ "=", "+=", "-=", "*=", "/=", "^=", "|=", "&=", "<<=", ">>=" };
    for (ops) |op| {
        const src = try std.fmt.allocPrint(gpa, "@compute fn k(i: u32) {{ Bodies.pos[Grid.id[i]].x {s} 2 }}", .{op});
        defer gpa.free(src);
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        var it = directRefs(tables, src, &unit, 0);
        const bodies = it.next() orelse return error.MissingRef;
        try std.testing.expectEqualStrings("Bodies", tables[bodies.table_idx].name);
        try std.testing.expect(bodies.is_write);
        const grid = it.next() orelse return error.MissingRef;
        try std.testing.expectEqualStrings("Grid", tables[grid.table_idx].name);
        try std.testing.expect(!grid.is_write);
        try std.testing.expectEqual(@as(?DirectRef, null), it.next());
    }

    const aliased = "@compute fn k(i: u32, Grid: mut Bodies) { Grid.x[i] = 1.0 }";
    var unit = try syntax.parseUnit(gpa, aliased);
    defer unit.deinit(gpa);
    var it = directRefs(tables, aliased, &unit, 0);
    try std.testing.expectEqual(@as(?DirectRef, null), it.next());
}
