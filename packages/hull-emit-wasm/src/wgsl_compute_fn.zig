//! `@compute fn` -> WGSL compute shader emitter. `compute.wgsl` contains:
//!   1. `struct <Table>Slab` / `<Table>Uniform` definitions only for tables referenced by kernels or
//!      reachable `@gpu_fn` helpers, plus `@shared fn` helpers,
//!   2. one `@group(0) @binding(k) var<storage/uniform> _tbl_<Table>` per referenced table,
//!   3. reachable `@gpu_fn` helpers (in callee-first order) and `@compute @workgroup_size(x, y, z)`
//!      entry points (1D kernels get the `gid >= table._len` guard from `hull_ir.compute_sig.guardTable`).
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
const wgsl_tune = @import("wgsl_tune.zig");
const val = @import("wgsl_value.zig");

const compute_sig = ir.compute_sig;
const lexer = syntax.lexer;
const CompileDiag = ctx_mod.CompileDiag;
const CompileError = low_mod.CompileError;
const Lowerer = low_mod.Lowerer;
const TableAlias = low_mod.TableAlias;

const Kernel = struct {
    decl_idx: usize,
    gids: compute_sig.GidParams,
    aliases: []const TableAlias,
};

const Binding = struct {
    table: *const pir.TableLayout,
    is_written: bool,
};

pub const EmitComputeOptions = struct {
    tune_enabled: bool = true,
};

/// Emits `compute.wgsl` with explicit options (`tune_enabled`), or null when no `@compute fn` exists.
pub fn emitComputeWgsl(
    gpa: std.mem.Allocator,
    layout: *const pir.SlabLayout,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    opts: EmitComputeOptions,
    diag_out: ?*CompileDiag,
) CompileError!?[]u8 {
    const is_compute = unit.parse.decls.items(.is_compute);
    if (std.mem.indexOfScalar(bool, is_compute, true) == null) return null;

    var arena_impl = std.heap.ArenaAllocator.init(gpa);
    defer arena_impl.deinit();
    const arena = arena_impl.allocator();

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var scratch_out: std.ArrayList(u8) = .empty;
    const shared_sigs = try shared_fn.collectSigs(arena, source, unit, diag_out);

    var kernels: std.ArrayList(Kernel) = .empty;
    var entry_decls: std.ArrayList(usize) = .empty;
    var bindings: std.ArrayList(Binding) = .empty;
    for (is_compute, 0..) |compute, di| {
        if (!compute) continue;
        var low = shared_fn.lowererFor(arena, arena, &scratch_out, source, unit, di, shared_sigs);
        const kernel = parseKernel(&low, layout, unit, di, &bindings) catch |err| return low.report(diag_out, err, kernelName(unit, di));
        try kernels.append(arena, kernel);
        try entry_decls.append(arena, di);
    }

    var gpu_fn_tables: std.ArrayList(*const pir.TableLayout) = .empty;
    var reachable = try gpu_fn.collectReachable(
        arena,
        layout,
        source,
        unit,
        entry_decls.items,
        entry_decls.items,
        shared_sigs,
        &.{},
        &gpu_fn_tables,
        diag_out,
    );
    for (gpu_fn_tables.items) |tbl| try bind(arena, &bindings, tbl, false);

    const bound_tables = try arena.alloc(*const pir.TableLayout, bindings.items.len);
    for (bindings.items, 0..) |b, i| bound_tables[i] = b.table;
    try gpu_fn.checkReferencedTablesReservedCols(source, unit, bound_tables, diag_out);

    const emitted_shared = try wgsl_structs.appendFilteredStructsWithShared(
        gpa,
        arena,
        &out,
        layout,
        bound_tables,
        source,
        unit,
        diag_out,
    );
    @memcpy(reachable.all_sigs[0..emitted_shared.len], emitted_shared);

    try out.append(gpa, '\n');
    for (bindings.items, 0..) |b, i| {
        if (b.table.is_uniform) {
            try out.print(gpa, "@group(0) @binding({d}) var<uniform> {s}{s}: {s}Uniform;\n", .{
                i, ir.wgsl_names.TABLE_BINDING_PREFIX, b.table.name, b.table.name,
            });
        } else {
            try out.print(gpa, "@group(0) @binding({d}) var<storage, {s}> {s}{s}: {s}Slab;\n", .{
                i, if (b.is_written) "read_write" else "read", ir.wgsl_names.TABLE_BINDING_PREFIX, b.table.name, b.table.name,
            });
        }
    }

    try gpu_fn.emitGpuFns(gpa, arena, &out, source, unit, &.{}, &reachable, false, diag_out);

    const tunes = unit.parse.decls.items(.tune);
    for (kernels.items) |k| {
        if (opts.tune_enabled and tunes[k.decl_idx].has_tune) {
            try wgsl_tune.emitTunedKernel(
                gpa,
                arena,
                &out,
                source,
                unit,
                layout,
                reachable.all_sigs,
                k.decl_idx,
                k.gids,
                k.aliases,
                diag_out,
            );
            continue;
        }
        var low = shared_fn.lowererFor(gpa, arena, &out, source, unit, k.decl_idx, reachable.all_sigs);
        low.stage = .compute;
        low.tables = k.aliases;
        emitKernel(&low, layout, unit, k) catch |err| return low.report(diag_out, err, kernelName(unit, k.decl_idx));
    }
    return try out.toOwnedSlice(gpa);
}

fn kernelName(unit: *const syntax.ParsedUnit, decl_idx: usize) []const u8 {
    return unit.pool.slice(unit.parse.decls.items(.name_id)[decl_idx]);
}

/// Checks the kernel signature, resolves its table names, and registers its bindings.
fn parseKernel(
    low: *Lowerer,
    layout: *const pir.SlabLayout,
    unit: *const syntax.ParsedUnit,
    decl_idx: usize,
    bindings: *std.ArrayList(Binding),
) CompileError!Kernel {
    const name_tok: usize = unit.parse.decls.items(.name_tok)[decl_idx];
    const body_start: usize = unit.parse.decls.items(.body_start_tok)[decl_idx];
    try shared_fn.checkFnName(low, unit, name_tok);
    if (compute_sig.isCalledInGpuCode(low.source, unit, low.sliceAt(name_tok))) {
        return low.unsupported(name_tok, "GPU code calls a function that has the kernel name", "Rename the kernel. A WGSL entry point cannot be called, and it hides a builtin with the same name.");
    }
    if (shared_fn.returnTypeTok(low.tags, name_tok, body_start)) |tok| {
        const ret = low.sliceAt(tok);
        if (!std.mem.eql(u8, ret, "unit") and !std.mem.eql(u8, ret, "void")) {
            return low.unsupported(tok, "`@compute fn` cannot return a value", "Write the result to a column of a `mut` table parameter.");
        }
    }

    const tables = layout.tables.items;
    var aliases: std.ArrayList(TableAlias) = .empty;
    var gid_count: usize = 0;
    var it = compute_sig.params(unit, decl_idx);
    while (it.next()) |p| {
        const type_name = low.sliceAt(p.type_tok);
        if (compute_sig.findTable(tables, type_name)) |ti| {
            try bind(low.arena, bindings, &tables[ti], p.is_mut);
            try aliases.append(low.arena, try tableAlias(low, low.sliceAt(p.name_tok), &tables[ti], p.is_mut));
        } else if (compute_sig.isGidType(type_name) and !p.is_mut) {
            gid_count += 1;
            if (gid_count > 3) return low.unsupported(p.name_tok, "`@compute fn` has more than three invocation-id parameters", "Keep one to three `u32` or `i32` parameters for x, y, and z. Read other numbers from a table.");
        } else {
            return low.unsupported(p.type_tok, "`@compute fn` parameter is not a table or an invocation id", "Use one to three immutable `u32` or `i32` parameters and `hull` table parameters.");
        }
    }

    var refs = compute_sig.directRefs(tables, low.source, unit, decl_idx);
    while (refs.next()) |r| {
        const table = &tables[r.table_idx];
        try bind(low.arena, bindings, table, r.is_write);
        const is_known = for (aliases.items) |a| {
            if (std.mem.eql(u8, a.name, table.name)) break true;
        } else false;
        if (!is_known) try aliases.append(low.arena, try tableAlias(low, table.name, table, true));
    }
    if (gid_count == 0) return low.unsupported(name_tok, "`@compute fn` has no invocation-id parameter", "Add one `u32` or `i32` parameter, for example `fn step(i: u32, b: mut Bodies)`.");
    return .{
        .decl_idx = decl_idx,
        .gids = compute_sig.gidParams(low.source, unit, decl_idx),
        .aliases = aliases.items,
    };
}

fn tableAlias(low: *Lowerer, name: []const u8, table: *const pir.TableLayout, is_writable: bool) CompileError!TableAlias {
    return .{ .name = name, .binding = try bindingName(low, table), .table = table, .is_writable = is_writable };
}

fn bindingName(low: *Lowerer, table: *const pir.TableLayout) CompileError![]const u8 {
    return low.text("{s}{s}", .{ ir.wgsl_names.TABLE_BINDING_PREFIX, table.name });
}

fn bind(arena: std.mem.Allocator, bindings: *std.ArrayList(Binding), table: *const pir.TableLayout, is_mut: bool) CompileError!void {
    // WGSL accepts `atomic<T>` only in `read_write` storage, also when a kernel only loads it.
    const has_atomic = for (table.columns.items) |*c| {
        if (c.is_atomic) break true;
    } else false;
    const is_written = is_mut or has_atomic;
    for (bindings.items) |*b| if (b.table == table) {
        b.is_written = b.is_written or is_written;
        return;
    };
    try bindings.append(arena, .{ .table = table, .is_written = is_written });
}

fn emitKernel(low: *Lowerer, layout: *const pir.SlabLayout, unit: *const syntax.ParsedUnit, k: Kernel) CompileError!void {
    for (k.gids.slice()) |p| try low.declareLocal(p.name_tok, val.Ty.fromHull(low.sliceAt(p.type_tok)).?, false);

    const size = unit.parse.decls.items(.workgroup_size)[k.decl_idx];
    try low.write("\n@compute @workgroup_size({d}", .{size[0]});
    if (size[1] > 1 or size[2] > 1) try low.write(", {d}", .{size[1]});
    if (size[2] > 1) try low.write(", {d}", .{size[2]});
    try low.write(")\nfn {s}(@builtin(global_invocation_id) _hull_gid: vec3<u32>) {{\n", .{kernelName(unit, k.decl_idx)});

    const tables = layout.tables.items;
    if (compute_sig.guardTable(tables, low.source, unit, k.decl_idx)) |ti| {
        try low.write("  if (_hull_gid.x >= {s}._len) {{ return; }}\n", .{try bindingName(low, &tables[ti])});
    }
    for (k.gids.slice(), "xyz"[0..k.gids.total]) |p, axis| {
        const name = low.sliceAt(p.name_tok);
        if (std.mem.eql(u8, low.sliceAt(p.type_tok), "u32")) {
            try low.write("  let {s}: u32 = _hull_gid.{c};\n", .{ name, axis });
        } else {
            try low.write("  let {s}: i32 = i32(_hull_gid.{c});\n", .{ name, axis });
        }
    }
    low.unroll_loops = true;
    try stmt_mod.emitBody(low);
    try low.write("}}\n", .{});
}
