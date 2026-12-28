//! `@vertex fn`, `@fragment fn`, and `@varying struct` -> WGSL 3D render shader emitter (`render.wgsl`).
//! Emits:
//!   1. `structs.wgsl` (`struct <T>Slab`, `struct <T>SlabRead`, `struct <U>Uniform`, RNG & `@shared fn`s),
//!   2. `@varying struct` inter-stage structs with `@builtin(...)` / `@location(n)` attributes,
//!   3. `@group(0) @binding(k)` `var<uniform>` / `var<storage, read>` bindings across all render entry points,
//!   4. `@vertex` and `@fragment` entry points lowered through the typed `.hull -> WGSL` lowerer.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const wgsl_structs = @import("wgsl_structs.zig");
const shared_fn = @import("wgsl_shared_fn.zig");
const gpu_fn = @import("wgsl_gpu_fn.zig");
const low_mod = @import("wgsl_lower.zig");
const stmt_mod = @import("wgsl_stmt.zig");
const val = @import("wgsl_value.zig");

const compute_sig = ir.compute_sig;
const lexer = syntax.lexer;
const CompileDiag = ctx_mod.CompileDiag;
const CompileError = low_mod.CompileError;
const Lowerer = low_mod.Lowerer;
const TableAlias = low_mod.TableAlias;
const VaryingField = low_mod.VaryingField;
const VaryingStruct = low_mod.VaryingStruct;
const Ty = val.Ty;

const StageParam = struct {
    name_tok: usize,
    attr: []const u8,
    ty: Ty,
    struct_idx: ?u16 = null,
};

const RenderEntry = struct {
    decl_idx: usize,
    is_vertex: bool,
    stage_params: []const StageParam,
    aliases: []const TableAlias,
    ret_ty: Ty,
    ret_struct: ?u16 = null,
};

pub fn hasRenderShaders(unit: *const syntax.ParsedUnit) bool {
    const decls = &unit.parse.decls;
    return std.mem.indexOfScalar(bool, decls.items(.is_vertex), true) != null or
        std.mem.indexOfScalar(bool, decls.items(.is_fragment), true) != null;
}

/// Emits self-contained `render.wgsl`, or returns null when `unit` declares no `@vertex`/`@fragment fn`.
pub fn emitRenderWgsl(
    gpa: std.mem.Allocator,
    layout: *const pir.SlabLayout,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    diag_out: ?*CompileDiag,
) CompileError!?[]u8 {
    if (!hasRenderShaders(unit)) return null;

    var arena_impl = std.heap.ArenaAllocator.init(gpa);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();

    const shared_sigs = try shared_fn.collectSigs(arena, source, unit, diag_out);

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(gpa);
    var scratch_out: std.ArrayList(u8) = .empty;

    const decls = &unit.parse.decls;
    var varyings: std.ArrayList(VaryingStruct) = .empty;
    for (decls.items(.is_varying), 0..) |is_var, di| {
        if (!is_var) continue;
        var low = shared_fn.lowererFor(arena, arena, &scratch_out, source, unit, di, shared_sigs);
        const v = parseVarying(&low, unit, di) catch |err| return low.report(diag_out, err, declName(unit, di));
        try varyings.append(arena, v);
    }

    var entries: std.ArrayList(RenderEntry) = .empty;
    var entry_decls: std.ArrayList(usize) = .empty;
    var vertex_decls: std.ArrayList(usize) = .empty;
    var bindings: std.ArrayList(*const pir.TableLayout) = .empty;
    for (decls.items(.is_vertex), decls.items(.is_fragment), 0..) |is_v, is_f, di| {
        if (!is_v and !is_f) continue;
        var low = shared_fn.lowererFor(arena, arena, &scratch_out, source, unit, di, shared_sigs);
        low.varyings = varyings.items;
        low.stage = if (is_v) .vertex else .fragment;
        const entry = parseEntry(&low, layout, unit, di, is_v, &bindings) catch |err|
            return low.report(diag_out, err, declName(unit, di));
        try entries.append(arena, entry);
        try entry_decls.append(arena, di);
        if (is_v) try vertex_decls.append(arena, di);
    }

    var gpu_fn_tables: std.ArrayList(gpu_fn.TableUse) = .empty;
    var reachable = try gpu_fn.collectReachable(
        arena,
        layout,
        source,
        unit,
        entry_decls.items,
        vertex_decls.items,
        shared_sigs,
        varyings.items,
        &gpu_fn_tables,
        diag_out,
    );
    for (gpu_fn_tables.items) |u| {
        if (u.is_written) {
            if (diag_out) |d| {
                ctx_mod.populateDiag(d, error.UnsupportedWgsl, source, &unit.tokens, u.table.name, 0);
                d.message = "`@gpu_fn` with `mut` table parameter is valid only in `@compute` shaders";
                d.hint = "Render shaders bind tables read-only; remove `mut` or call this helper only from `@compute fn`.";
            }
            return error.UnsupportedWgsl;
        }
        try bindTable(arena, &bindings, u.table);
    }
    try gpu_fn.checkReferencedTablesReservedCols(source, unit, bindings.items, diag_out);
    for (bindings.items) |tbl| {
        if (!tbl.is_workgroup) continue;
        if (diag_out) |d| {
            ctx_mod.populateDiag(d, error.UnsupportedWgsl, source, &unit.tokens, tbl.name, 0);
            d.message = "`@workgroup hull` cannot be referenced from `@vertex` or `@fragment` shaders";
            d.hint = "Workgroup SRAM (`var<workgroup>`) is valid only in `@compute fn`.";
        }
        return error.UnsupportedWgsl;
    }

    const emitted_shared = try wgsl_structs.appendFilteredStructsWithShared(
        gpa,
        arena,
        &body,
        layout,
        bindings.items,
        source,
        unit,
        diag_out,
    );
    @memcpy(reachable.all_sigs[0..emitted_shared.len], emitted_shared);

    var ext_flags: gpu_fn.ExtFlags = .{};
    for (bindings.items) |tbl| {
        for (tbl.columns.items) |*c| if (c.elem_type.isHalf()) {
            ext_flags.uses_f16 = true;
        };
    }
    for (varyings.items) |v| {
        for (v.fields) |f| if (f.ty.isHalf()) {
            ext_flags.uses_f16 = true;
        };
    }

    for (varyings.items) |v| try emitVaryingStruct(gpa, &body, v);

    if (bindings.items.len > 0) try body.append(gpa, '\n');
    for (bindings.items, 0..) |tbl, i| {
        if (tbl.is_uniform) {
            try body.print(gpa, "@group(0) @binding({d}) var<uniform> {s}{s}: {s}Uniform;\n", .{
                i, ir.wgsl_names.TABLE_BINDING_PREFIX, tbl.name, tbl.name,
            });
        } else {
            const suffix = if (tableHasAtomic(tbl)) "SlabRead" else "Slab";
            try body.print(gpa, "@group(0) @binding({d}) var<storage, read> {s}{s}: {s}{s};\n", .{
                i, ir.wgsl_names.TABLE_BINDING_PREFIX, tbl.name, tbl.name, suffix,
            });
        }
    }

    try gpu_fn.emitGpuFns(gpa, arena, &body, source, unit, varyings.items, &reachable, true, &ext_flags, diag_out);

    for (entries.items) |e| {
        var low = shared_fn.lowererFor(gpa, arena, &body, source, unit, e.decl_idx, reachable.all_sigs);
        low.varyings = varyings.items;
        low.tables = e.aliases;
        low.stage = if (e.is_vertex) .vertex else .fragment;
        low.ret_ty = e.ret_ty;
        low.ret_struct = e.ret_struct;
        emitEntry(&low, unit, e) catch |err| return low.report(diag_out, err, declName(unit, e.decl_idx));
        if (low.uses_f16) ext_flags.uses_f16 = true;
        if (low.uses_subgroups) ext_flags.uses_subgroups = true;
    }

    if (ext_flags.uses_f16) try out.appendSlice(gpa, "enable f16;\n");
    if (ext_flags.uses_subgroups) try out.appendSlice(gpa, "enable subgroups;\n");
    if (ext_flags.uses_f16 or ext_flags.uses_subgroups) try out.append(gpa, '\n');
    try out.appendSlice(gpa, body.items);
    return try out.toOwnedSlice(gpa);
}

fn declName(unit: *const syntax.ParsedUnit, decl_idx: usize) []const u8 {
    return unit.pool.slice(unit.parse.decls.items(.name_id)[decl_idx]);
}

fn tableHasAtomic(tbl: *const pir.TableLayout) bool {
    for (tbl.columns.items) |*c| if (c.is_atomic) return true;
    return false;
}

/// Consumes one or more leading WGSL annotations such as `@builtin(position)` or `@location(0)`.
fn consumeWgslAttrs(low: *Lowerer, pos: *usize, limit: usize) CompileError![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    while (true) {
        pos.* = pir.skipComments(low.tags, pos.*, limit);
        if (pos.* >= limit or low.tags[pos.*] != .annotation) break;
        const ann_tok = pos.*;
        const start_b = low.starts[ann_tok];
        var end_b: usize = lexer.tokenEnd(low.source, .annotation, start_b);
        pos.* = pir.skipComments(low.tags, ann_tok + 1, limit);
        if (pos.* < limit and low.tags[pos.*] == .l_paren) {
            const rp = pir.findMatching(low.tags, pos.*, limit, .l_paren, .r_paren) orelse
                return low.fail(pos.*, error.InvalidSyntax, "unclosed `(` in WGSL attribute");
            end_b = low.starts[rp] + 1;
            pos.* = rp + 1;
        }
        if (buf.items.len > 0) try buf.append(low.arena, ' ');
        try buf.appendSlice(low.arena, low.source[start_b..end_b]);
    }
    return buf.items;
}

fn parseVarying(low: *Lowerer, unit: *const syntax.ParsedUnit, decl_idx: usize) CompileError!VaryingStruct {
    const name_tok: usize = unit.parse.decls.items(.name_tok)[decl_idx];
    try low.checkName(name_tok);
    var fields: std.ArrayList(VaryingField) = .empty;
    var pos: usize = low.pos;
    while (pos < low.limit) {
        pos = pir.skipComments(low.tags, pos, low.limit);
        if (pos >= low.limit) break;
        if (low.tags[pos] == .comma) {
            pos += 1;
            continue;
        }
        const attr = try consumeWgslAttrs(low, &pos, low.limit);
        pos = pir.skipComments(low.tags, pos, low.limit);
        if (pos >= low.limit or !pir.isWordTag(low.tags[pos])) {
            return low.fail(pos, error.InvalidSyntax, "expected field name in `@varying struct`");
        }
        const field_tok = pos;
        try low.checkName(field_tok);
        pos = pir.skipComments(low.tags, pos + 1, low.limit);
        if (pos >= low.limit or low.tags[pos] != .colon) {
            return low.fail(pos, error.InvalidSyntax, "expected `:` after `@varying struct` field name");
        }
        pos = pir.skipComments(low.tags, pos + 1, low.limit);
        if (pos >= low.limit or !pir.isWordTag(low.tags[pos])) {
            return low.fail(pos, error.InvalidSyntax, "expected field type in `@varying struct`");
        }
        const ty = Ty.fromHull(low.sliceAt(pos)) orelse
            return low.unsupported(pos, "field type does not exist in WGSL", "Use f32, i32, u32, bool, Vec2, Vec3, or Vec4.");
        pos += 1;
        try fields.append(low.arena, .{ .name = low.sliceAt(field_tok), .ty = ty, .attr = attr });
    }
    if (fields.items.len == 0) {
        return low.unsupported(name_tok, "`@varying struct` must declare at least one field", "Add `@builtin(position) clip_pos: Vec4`.");
    }
    return .{ .name = low.sliceAt(name_tok), .fields = fields.items };
}

fn emitVaryingStruct(gpa: std.mem.Allocator, out: *std.ArrayList(u8), v: VaryingStruct) std.mem.Allocator.Error!void {
    try out.print(gpa, "\nstruct {s} {{\n", .{v.name});
    for (v.fields) |f| {
        if (f.attr.len > 0) {
            try out.print(gpa, "  {s} {s}: {s},\n", .{ f.attr, f.name, f.ty.wgsl() });
        } else {
            try out.print(gpa, "  {s}: {s},\n", .{ f.name, f.ty.wgsl() });
        }
    }
    try out.appendSlice(gpa, "};\n");
}

fn parseEntry(
    low: *Lowerer,
    layout: *const pir.SlabLayout,
    unit: *const syntax.ParsedUnit,
    decl_idx: usize,
    is_vertex: bool,
    bindings: *std.ArrayList(*const pir.TableLayout),
) CompileError!RenderEntry {
    const name_tok: usize = unit.parse.decls.items(.name_tok)[decl_idx];
    const body_start: usize = unit.parse.decls.items(.body_start_tok)[decl_idx];
    try shared_fn.checkFnName(low, unit, name_tok);

    const tables = layout.tables.items;
    var stage_params: std.ArrayList(StageParam) = .empty;
    var aliases: std.ArrayList(TableAlias) = .empty;

    const lp = pir.skipComments(low.tags, name_tok + 1, body_start);
    const rp = pir.findMatching(low.tags, lp, body_start, .l_paren, .r_paren) orelse
        return low.fail(name_tok, error.InvalidSyntax, "expected `(...)` parameter list on render shader");

    var pos = lp + 1;
    while (pos < rp) {
        pos = pir.skipComments(low.tags, pos, rp);
        if (pos >= rp) break;
        if (low.tags[pos] == .comma) {
            pos += 1;
            continue;
        }
        const attr = try consumeWgslAttrs(low, &pos, rp);
        pos = pir.skipComments(low.tags, pos, rp);
        if (pos >= rp or !pir.isWordTag(low.tags[pos])) {
            return low.fail(pos, error.InvalidSyntax, "expected parameter name in render shader");
        }
        const pname_tok = pos;
        pos = pir.skipComments(low.tags, pos + 1, rp);
        if (pos >= rp or low.tags[pos] != .colon) return low.fail(pos, error.InvalidSyntax, "expected `:` after parameter name");
        pos = pir.skipComments(low.tags, pos + 1, rp);
        if (pos < rp and low.tags[pos] == .kw_mut) {
            return low.unsupported(pos, "render shader parameters cannot be `mut`", "Render shaders bind `var<uniform>` and `var<storage, read>`.");
        }
        if (pos >= rp or !pir.isWordTag(low.tags[pos])) return low.fail(pos, error.InvalidSyntax, "expected parameter type in render shader");
        const ptype_tok = pos;
        const tname = low.sliceAt(ptype_tok);
        pos += 1;

        if (attr.len == 0) {
            if (compute_sig.findTable(tables, tname)) |ti| {
                if (tables[ti].is_workgroup) {
                    return low.unsupported(ptype_tok, "`@workgroup hull` cannot be bound in render shaders", "Workgroup SRAM (`var<workgroup>`) is valid only in `@compute fn`.");
                }
                try bindTable(low.arena, bindings, &tables[ti]);
                try aliases.append(low.arena, .{
                    .name = low.sliceAt(pname_tok),
                    .binding = try low.text("{s}{s}", .{ ir.wgsl_names.TABLE_BINDING_PREFIX, tables[ti].name }),
                    .table = &tables[ti],
                    .is_writable = false,
                });
                continue;
            }
        }
        if (low.findVarying(tname)) |vi| {
            try stage_params.append(low.arena, .{ .name_tok = pname_tok, .attr = attr, .ty = .struct_t, .struct_idx = vi });
        } else if (Ty.fromHull(tname)) |ty| {
            try stage_params.append(low.arena, .{ .name_tok = pname_tok, .attr = attr, .ty = ty });
        } else {
            return low.unsupported(ptype_tok, "unknown render shader parameter type", "Use a `uniform hull`, `hull`, `@varying struct`, or WGSL scalar/vector type.");
        }
    }

    var refs = compute_sig.directRefs(tables, low.source, unit, decl_idx);
    while (refs.next()) |r| {
        const tbl = &tables[r.table_idx];
        try bindTable(low.arena, bindings, tbl);
        const known = for (aliases.items) |a| {
            if (std.mem.eql(u8, a.name, tbl.name)) break true;
        } else false;
        if (!known) try aliases.append(low.arena, .{
            .name = tbl.name,
            .binding = try low.text("{s}{s}", .{ ir.wgsl_names.TABLE_BINDING_PREFIX, tbl.name }),
            .table = tbl,
            .is_writable = false,
        });
    }

    var ret_ty: Ty = .void_t;
    var ret_struct: ?u16 = null;
    if (shared_fn.returnTypeTok(low.tags, rp, body_start)) |rtok| {
        const rname = low.sliceAt(rtok);
        if (std.mem.eql(u8, rname, "unit") or std.mem.eql(u8, rname, "void")) {
            ret_ty = .void_t;
        } else if (low.findVarying(rname)) |vi| {
            ret_ty = .struct_t;
            ret_struct = vi;
        } else if (std.mem.eql(u8, rname, "Vec4")) {
            ret_ty = .vec4_t;
        } else {
            return low.unsupported(rtok, "unsupported render shader return type", "Return a `@varying struct` or `Vec4`.");
        }
    } else if (is_vertex) {
        return low.unsupported(name_tok, "`@vertex fn` must return a `@varying struct` or `Vec4`", "Add `-> VsOut` or `-> Vec4` to the signature.");
    }

    return .{
        .decl_idx = decl_idx,
        .is_vertex = is_vertex,
        .stage_params = stage_params.items,
        .aliases = aliases.items,
        .ret_ty = ret_ty,
        .ret_struct = ret_struct,
    };
}

fn bindTable(arena: std.mem.Allocator, bindings: *std.ArrayList(*const pir.TableLayout), tbl: *const pir.TableLayout) CompileError!void {
    for (bindings.items) |b| if (b == tbl) return;
    try bindings.append(arena, tbl);
}

fn emitEntry(low: *Lowerer, unit: *const syntax.ParsedUnit, e: RenderEntry) CompileError!void {
    try low.write("\n@{s}\nfn {s}(", .{ if (e.is_vertex) "vertex" else "fragment", declName(unit, e.decl_idx) });
    for (e.stage_params, 0..) |p, i| {
        try low.declareLocalStruct(p.name_tok, p.ty, p.struct_idx, false);
        const ty_s = if (p.struct_idx) |vi| low.varyings[vi].name else p.ty.wgsl();
        if (i > 0) try low.write(", ", .{});
        if (p.attr.len > 0) try low.write("{s} ", .{p.attr});
        try low.write("{s}: {s}", .{ low.sliceAt(p.name_tok), ty_s });
    }
    try low.write(")", .{});
    if (e.ret_ty == .struct_t) {
        try low.write(" -> {s}", .{low.varyings[e.ret_struct.?].name});
    } else if (e.ret_ty == .vec4_t) {
        try low.write(" -> {s} vec4<f32>", .{if (e.is_vertex) "@builtin(position)" else "@location(0)"});
    }
    try low.write(" {{\n", .{});
    try stmt_mod.emitBody(low);
    try low.write("}}\n", .{});
}
