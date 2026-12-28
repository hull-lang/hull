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

const BuiltinParam = struct {
    name_tok: usize,
    attr: []const u8,
    ty: val.Ty,
    is_vec3_extract_x: bool,
};

const Kernel = struct {
    decl_idx: usize,
    gids: compute_sig.GidParams,
    builtins: []const BuiltinParam,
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
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(gpa);
    var scratch_out: std.ArrayList(u8) = .empty;
    const shared_sigs = try shared_fn.collectSigs(arena, source, unit, diag_out);

    var kernels: std.ArrayList(Kernel) = .empty;
    var entry_decls: std.ArrayList(usize) = .empty;
    var bindings: std.ArrayList(Binding) = .empty;
    var wg_tables: std.ArrayList(*const pir.TableLayout) = .empty;
    for (is_compute, 0..) |compute, di| {
        if (!compute) continue;
        var low = shared_fn.lowererFor(arena, arena, &scratch_out, source, unit, di, shared_sigs);
        const kernel = parseKernel(&low, layout, unit, di, &bindings, &wg_tables) catch |err| return low.report(diag_out, err, kernelName(unit, di));
        try kernels.append(arena, kernel);
        try entry_decls.append(arena, di);
    }

    var gpu_fn_tables: std.ArrayList(gpu_fn.TableUse) = .empty;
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
    for (gpu_fn_tables.items) |u| {
        if (u.table.is_workgroup) {
            try gpu_fn.addUniqueTable(arena, &wg_tables, u.table);
        } else {
            try bind(arena, &bindings, u.table, u.is_written);
        }
    }

    const all_ref_tables = try arena.alloc(*const pir.TableLayout, bindings.items.len + wg_tables.items.len);
    for (bindings.items, 0..) |b, i| all_ref_tables[i] = b.table;
    for (wg_tables.items, 0..) |wt, i| all_ref_tables[bindings.items.len + i] = wt;
    try gpu_fn.checkReferencedTablesReservedCols(source, unit, all_ref_tables, diag_out);

    const bound_tables = all_ref_tables[0..bindings.items.len];
    const emitted_shared = try wgsl_structs.appendFilteredStructsWithShared(
        gpa,
        arena,
        &body,
        layout,
        bound_tables,
        source,
        unit,
        diag_out,
    );
    @memcpy(reachable.all_sigs[0..emitted_shared.len], emitted_shared);

    var ext_flags: gpu_fn.ExtFlags = .{};
    for (bound_tables) |tbl| {
        for (tbl.columns.items) |*c| if (c.elem_type.isHalf()) {
            ext_flags.uses_f16 = true;
        };
    }

    try body.append(gpa, '\n');
    for (bindings.items, 0..) |b, i| {
        if (b.table.is_uniform) {
            try body.print(gpa, "@group(0) @binding({d}) var<uniform> {s}{s}: {s}Uniform;\n", .{
                i, ir.wgsl_names.TABLE_BINDING_PREFIX, b.table.name, b.table.name,
            });
        } else {
            try body.print(gpa, "@group(0) @binding({d}) var<storage, {s}> {s}{s}: {s}Slab;\n", .{
                i, if (b.is_written) "read_write" else "read", ir.wgsl_names.TABLE_BINDING_PREFIX, b.table.name, b.table.name,
            });
        }
    }
    try emitWorkgroupVars(gpa, &body, wg_tables.items, &ext_flags);

    try gpu_fn.emitGpuFns(gpa, arena, &body, source, unit, &.{}, &reachable, false, &ext_flags, diag_out);

    const tunes = unit.parse.decls.items(.tune);
    for (kernels.items) |k| {
        if (opts.tune_enabled and tunes[k.decl_idx].has_tune and k.builtins.len == 0) {
            try wgsl_tune.emitTunedKernel(
                gpa,
                arena,
                &body,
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
        var low = shared_fn.lowererFor(gpa, arena, &body, source, unit, k.decl_idx, reachable.all_sigs);
        low.stage = .compute;
        low.tables = k.aliases;
        low.is_gpu_only_compute = ir.gpu_only.isGpuOnlyKernel(layout.tables.items, source, unit, k.decl_idx);
        emitKernel(&low, layout, unit, k) catch |err| return low.report(diag_out, err, kernelName(unit, k.decl_idx));
        if (low.uses_f16) ext_flags.uses_f16 = true;
        if (low.uses_subgroups) ext_flags.uses_subgroups = true;
    }

    if (ext_flags.uses_f16) try out.appendSlice(gpa, "enable f16;\n");
    if (ext_flags.uses_subgroups) try out.appendSlice(gpa, "enable subgroups;\n");
    if (ext_flags.uses_f16 or ext_flags.uses_subgroups) try out.append(gpa, '\n');
    try out.appendSlice(gpa, body.items);
    return try out.toOwnedSlice(gpa);
}

fn emitWorkgroupVars(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    wg_tables: []const *const pir.TableLayout,
    ext_flags: *gpu_fn.ExtFlags,
) std.mem.Allocator.Error!void {
    if (wg_tables.len == 0) return;
    try out.append(gpa, '\n');
    for (wg_tables) |tbl| {
        for (tbl.columns.items) |*c| {
            if (c.byte_size == 0) continue;
            if (c.elem_type.isHalf()) ext_flags.uses_f16 = true;
            const elem_wgsl: []const u8 = if (c.is_atomic)
                (if (c.elem_type == .u32_t) "atomic<u32>" else "atomic<i32>")
            else switch (c.elem_type) {
                .f16_t => "f16",
                .f32_t => "f32",
                .i32_t => "i32",
                .vec2_t => "vec2<f32>",
                .vec3_t => "vec3<f32>",
                .vec4_t, .quat_t => "vec4<f32>",
                .vec2h_t => "vec2<f16>",
                .vec3h_t => "vec3<f16>",
                .vec4h_t => "vec4<f16>",
                .mat4_t => "mat4x4<f32>",
                else => "u32",
            };
            if (c.is_array or c.len > 1) {
                try out.print(gpa, "var<workgroup> _wg_{s}_{s}: array<{s}, {d}>;\n", .{ tbl.name, c.name, elem_wgsl, @max(@as(u32, 1), c.len) });
            } else {
                try out.print(gpa, "var<workgroup> _wg_{s}_{s}: {s};\n", .{ tbl.name, c.name, elem_wgsl });
            }
        }
    }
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
    wg_tables: *std.ArrayList(*const pir.TableLayout),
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
    var builtins_list: std.ArrayList(BuiltinParam) = .empty;
    var gid_count: usize = 0;
    var it = compute_sig.params(unit, decl_idx);
    while (it.next()) |p| {
        const type_name = low.sliceAt(p.type_tok);
        if (p.builtin_ann_tok) |ann_tok| {
            if (!std.mem.eql(u8, low.sliceAt(ann_tok), "@builtin") or p.builtin_tok == null) {
                return low.unsupported(ann_tok, "invalid parameter annotation on `@compute fn`", "Use `@builtin(local_invocation_index)` or another WGSL compute builtin.");
            }
            const bt = p.builtin_tok.?;
            const bname = low.sliceAt(bt);
            const is_vec3 = compute_sig.isVec3ComputeBuiltin(bname);
            const ty = val.Ty.fromHull(type_name) orelse return low.unsupported(p.type_tok, "invalid `@builtin(...)` parameter type", "Use `u32` (or `Vec3u` for vec3 builtins).");
            if (!compute_sig.isComputeBuiltin(bname) or p.is_mut or (ty != .u32_t and !(is_vec3 and ty == .vec3u_t))) {
                return low.unsupported(bt, "invalid `@builtin(...)` parameter on `@compute fn`", "Use `@builtin(local_invocation_index) lid: u32`, `@builtin(workgroup_id) wid: u32` (or `Vec3u`), etc.");
            }
            for (builtins_list.items) |prev| if (std.mem.eql(u8, prev.attr, bname)) {
                return low.unsupported(bt, "duplicate `@builtin(...)` parameter on `@compute fn`", "Declare each compute builtin at most once per kernel.");
            };
            try builtins_list.append(low.arena, .{
                .name_tok = p.name_tok,
                .attr = bname,
                .ty = ty,
                .is_vec3_extract_x = is_vec3 and ty == .u32_t,
            });
            continue;
        }
        if (compute_sig.findTable(tables, type_name)) |ti| {
            if (tables[ti].is_workgroup) {
                try gpu_fn.addUniqueTable(low.arena, wg_tables, &tables[ti]);
            } else {
                try bind(low.arena, bindings, &tables[ti], p.is_mut);
            }
            try aliases.append(low.arena, try tableAlias(low, low.sliceAt(p.name_tok), &tables[ti], p.is_mut));
        } else if (compute_sig.isGidType(type_name) and !p.is_mut) {
            gid_count += 1;
            if (gid_count > 3) return low.unsupported(p.name_tok, "`@compute fn` has more than three invocation-id parameters", "Keep one to three `u32` or `i32` parameters for x, y, and z. Read other numbers from a table.");
        } else {
            return low.unsupported(p.type_tok, "`@compute fn` parameter is not a table or an invocation id", "Use one to three immutable `u32` or `i32` parameters, `@builtin(...)` compute parameters, and `hull` table parameters.");
        }
    }

    var refs = compute_sig.directRefs(tables, low.source, unit, decl_idx);
    while (refs.next()) |r| {
        const table = &tables[r.table_idx];
        if (table.is_workgroup) {
            try gpu_fn.addUniqueTable(low.arena, wg_tables, table);
        } else {
            try bind(low.arena, bindings, table, r.is_write);
        }
        const is_known = for (aliases.items) |a| {
            if (std.mem.eql(u8, a.name, table.name)) break true;
        } else false;
        if (!is_known) try aliases.append(low.arena, try tableAlias(low, table.name, table, true));
    }
    if (gid_count == 0 and builtins_list.items.len == 0) {
        return low.unsupported(name_tok, "`@compute fn` has no invocation-id parameter", "Add an immutable `u32`/`i32` parameter or `@builtin(local_invocation_index)` / `@builtin(workgroup_id)`.");
    }
    if (gid_count > 0 and builtins_list.items.len > 0) {
        return low.unsupported(name_tok, "`@compute fn` cannot mix plain invocation-id parameters with `@builtin(...)` parameters", "Use `@builtin(global_invocation_id)` alongside other `@builtin(...)` parameters.");
    }
    return .{
        .decl_idx = decl_idx,
        .gids = compute_sig.gidParams(low.source, unit, decl_idx),
        .builtins = builtins_list.items,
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
    const size = unit.parse.decls.items(.workgroup_size)[k.decl_idx];
    try low.write("\n@compute @workgroup_size({d}", .{size[0]});
    if (size[1] > 1 or size[2] > 1) try low.write(", {d}", .{size[1]});
    if (size[2] > 1) try low.write(", {d}", .{size[2]});

    if (k.builtins.len > 0) {
        try low.write(")\nfn {s}(", .{kernelName(unit, k.decl_idx)});
        for (k.builtins, 0..) |bp, idx| {
            if (compute_sig.isSubgroupBuiltinParam(bp.attr)) low.uses_subgroups = true;
            try low.declareLocal(bp.name_tok, bp.ty, false);
            if (idx > 0) try low.write(", ", .{});
            if (bp.is_vec3_extract_x) {
                try low.write("@builtin({s}) _hull_{s}: vec3<u32>", .{ bp.attr, bp.attr });
            } else {
                try low.write("@builtin({s}) {s}: {s}", .{ bp.attr, low.sliceAt(bp.name_tok), bp.ty.wgsl() });
            }
        }
        try low.write(") {{\n", .{});
        for (k.builtins) |bp| {
            if (bp.is_vec3_extract_x) {
                try low.write("  let {s}: u32 = _hull_{s}.x;\n", .{ low.sliceAt(bp.name_tok), bp.attr });
            }
        }
    } else {
        for (k.gids.slice()) |p| try low.declareLocal(p.name_tok, val.Ty.fromHull(low.sliceAt(p.type_tok)).?, false);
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
    }
    low.unroll_loops = k.builtins.len == 0;
    try stmt_mod.emitBody(low);
    try low.write("}}\n", .{});
}
