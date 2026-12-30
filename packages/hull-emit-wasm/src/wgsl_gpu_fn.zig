//! `@gpu_fn` -> WGSL shader helper lowerer, reachability collector, and referenced-table
//! reserved-column validator shared by `render.wgsl` and `compute.wgsl`.
//! - Strips `hull` / `gpu hull` / `uniform hull` / `@workgroup hull` parameters (including compute-only
//!   `mut` tables) from emitted WGSL helper signatures and resolves accesses directly to module-scope globals.
//! - Emits only `@gpu_fn` helpers reachable from the target shader's entry points, in callee-first
//!   topological order, rejecting direct or mutual recursion.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const shared_fn = @import("wgsl_shared_fn.zig");
const low_mod = @import("wgsl_lower.zig");
const stmt_mod = @import("wgsl_stmt.zig");
const val = @import("wgsl_value.zig");

const compute_sig = ir.compute_sig;
const CompileDiag = ctx_mod.CompileDiag;
const CompileError = low_mod.CompileError;
const FnParam = low_mod.FnParam;
const FnSig = low_mod.FnSig;
const Lowerer = low_mod.Lowerer;
const TableAlias = low_mod.TableAlias;
const VaryingStruct = low_mod.VaryingStruct;
const Ty = val.Ty;

pub const GpuFnInfo = struct {
    decl_idx: usize,
    sig_idx: usize,
    aliases: []const TableAlias,
    /// True when reachable from a `@vertex` or `@compute` entry point (forbids `dpdx`/`dpdy`/`fwidth`).
    non_frag_reachable: bool = false,
};

pub const ReachableSet = struct {
    fns: []const GpuFnInfo,
    /// `shared_sigs ++ reachable_gpu_fn_sigs` (mutable so emitter updates `inlined_bytes`).
    all_sigs: []FnSig,
};

fn declName(unit: *const syntax.ParsedUnit, decl_idx: usize) []const u8 {
    return unit.pool.slice(unit.parse.decls.items(.name_id)[decl_idx]);
}

pub const TableUse = struct {
    table: *const pir.TableLayout,
    is_written: bool = false,
};

pub fn addUniqueTable(
    arena: std.mem.Allocator,
    list: *std.ArrayList(*const pir.TableLayout),
    tbl: *const pir.TableLayout,
) CompileError!void {
    for (list.items) |existing| if (existing == tbl) return;
    try list.append(arena, tbl);
}

pub fn addTableUse(
    arena: std.mem.Allocator,
    list: *std.ArrayList(TableUse),
    tbl: *const pir.TableLayout,
    is_written: bool,
) CompileError!void {
    for (list.items) |*existing| if (existing.table == tbl) {
        existing.is_written = existing.is_written or is_written;
        return;
    };
    try list.append(arena, .{ .table = tbl, .is_written = is_written });
}

/// Validates that no table in `tables` declares a WGSL keyword or §15.3 reserved word column.
pub fn checkReferencedTablesReservedCols(
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    tables: []const *const pir.TableLayout,
    diag_out: ?*CompileDiag,
) CompileError!void {
    for (tables) |tbl| {
        const tok = compute_sig.reservedColumnTokForTable(source, unit, tbl.name) orelse continue;
        if (diag_out) |d| {
            ctx_mod.populateDiag(d, error.UnsupportedWgsl, source, &unit.tokens, tbl.name, tok);
            d.message = "column name is a WGSL reserved word on a shader-referenced table";
            d.hint = "Rename the column. Tables read by GPU shaders become WGSL structs.";
        }
        return error.UnsupportedWgsl;
    }
}

/// Collects all `@gpu_fn` declarations reachable from `entry_decls` in callee-first topological order,
/// parses their signatures & table aliases, and appends all tables they reference into `tables_out`.
pub fn collectReachable(
    arena: std.mem.Allocator,
    layout: *const pir.SlabLayout,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    entry_decls: []const usize,
    non_frag_entries: []const usize,
    shared_sigs: []const FnSig,
    varyings: []const VaryingStruct,
    tables_out: *std.ArrayList(TableUse),
    diag_out: ?*CompileDiag,
) CompileError!ReachableSet {
    var all_sigs: std.ArrayList(FnSig) = .empty;
    try all_sigs.appendSlice(arena, shared_sigs);

    const decls = &unit.parse.decls;
    var gpu_decls: std.ArrayList(usize) = .empty;
    var gpu_names: std.ArrayList([]const u8) = .empty;
    for (decls.items(.is_gpu_fn), 0..) |is_gf, di| {
        if (!is_gf) continue;
        try gpu_decls.append(arena, di);
        try gpu_names.append(arena, declName(unit, di));
    }
    if (gpu_decls.items.len == 0) {
        return .{ .fns = &.{}, .all_sigs = all_sigs.items };
    }

    const State = enum { unvisited, active, done };
    const state = try arena.alloc(State, gpu_decls.items.len);
    @memset(state, .unvisited);
    const non_frag = try arena.alloc(bool, gpu_decls.items.len);
    @memset(non_frag, false);
    var sorted: std.ArrayList(usize) = .empty;

    const Dfs = struct {
        arena: std.mem.Allocator,
        source: []const u8,
        unit: *const syntax.ParsedUnit,
        gpu_decls: []const usize,
        gpu_names: []const []const u8,
        state: []State,
        non_frag: []bool,
        sorted: *std.ArrayList(usize),

        fn visitCallsInDecl(self: *@This(), di: usize, caller_name: []const u8, from_non_frag: bool, diag: ?*CompileDiag) CompileError!void {
            var unused_out: std.ArrayList(u8) = .empty;
            var low = shared_fn.lowererFor(self.arena, self.arena, &unused_out, self.source, self.unit, di, &.{});
            var prev_dot = false;
            for (low.pos..low.limit) |tok| {
                if (low.tags[tok] == .comment) continue;
                defer prev_dot = low.tags[tok] == .dot;
                if (prev_dot or !pir.isWordTag(low.tags[tok])) continue;
                const next = pir.skipComments(low.tags, tok + 1, low.limit);
                if (next >= low.limit or low.tags[next] != .l_paren) continue;
                const callee = low.sliceAt(tok);
                const target = for (self.gpu_names, 0..) |n, idx| {
                    if (std.mem.eql(u8, n, callee)) break idx;
                } else continue;
                if (self.state[target] == .active) {
                    const err = low.unsupported(tok, "`@gpu_fn` calls itself, directly or through another function", "WGSL has no recursion. Use a bounded `for` loop.");
                    return low.report(diag, err, caller_name);
                }
                if (from_non_frag) self.non_frag[target] = true;
                try self.visit(target, from_non_frag, diag);
            }
        }

        fn visit(self: *@This(), gi: usize, from_non_frag: bool, diag: ?*CompileDiag) CompileError!void {
            if (from_non_frag and !self.non_frag[gi]) self.non_frag[gi] = true;
            if (self.state[gi] == .done) {
                if (from_non_frag) try self.propagateNonFrag(gi, diag);
                return;
            }
            self.state[gi] = .active;
            try self.visitCallsInDecl(self.gpu_decls[gi], self.gpu_names[gi], from_non_frag or self.non_frag[gi], diag);
            self.state[gi] = .done;
            try self.sorted.append(self.arena, gi);
        }

        fn propagateNonFrag(self: *@This(), gi: usize, diag: ?*CompileDiag) CompileError!void {
            var unused_out: std.ArrayList(u8) = .empty;
            var low = shared_fn.lowererFor(self.arena, self.arena, &unused_out, self.source, self.unit, self.gpu_decls[gi], &.{});
            var prev_dot = false;
            for (low.pos..low.limit) |tok| {
                if (low.tags[tok] == .comment) continue;
                defer prev_dot = low.tags[tok] == .dot;
                if (prev_dot or !pir.isWordTag(low.tags[tok])) continue;
                const next = pir.skipComments(low.tags, tok + 1, low.limit);
                if (next >= low.limit or low.tags[next] != .l_paren) continue;
                const callee = low.sliceAt(tok);
                const target = for (self.gpu_names, 0..) |n, idx| {
                    if (std.mem.eql(u8, n, callee)) break idx;
                } else continue;
                if (!self.non_frag[target]) {
                    self.non_frag[target] = true;
                    try self.propagateNonFrag(target, diag);
                }
            }
        }
    };

    var dfs: Dfs = .{
        .arena = arena,
        .source = source,
        .unit = unit,
        .gpu_decls = gpu_decls.items,
        .gpu_names = gpu_names.items,
        .state = state,
        .non_frag = non_frag,
        .sorted = &sorted,
    };
    for (entry_decls) |edi| {
        const is_nf = std.mem.indexOfScalar(usize, non_frag_entries, edi) != null;
        try dfs.visitCallsInDecl(edi, declName(unit, edi), is_nf, diag_out);
    }

    var gpu_fns: std.ArrayList(GpuFnInfo) = .empty;
    var unused_out: std.ArrayList(u8) = .empty;
    for (sorted.items) |gi| {
        const di = gpu_decls.items[gi];
        var low = shared_fn.lowererFor(arena, arena, &unused_out, source, unit, di, all_sigs.items);
        low.varyings = varyings;
        const parsed = parseGpuFn(&low, layout, unit, di, entry_decls, tables_out) catch |err|
            return low.report(diag_out, err, declName(unit, di));
        const sig_idx = all_sigs.items.len;
        try all_sigs.append(arena, parsed.sig);
        try gpu_fns.append(arena, .{
            .decl_idx = di,
            .sig_idx = sig_idx,
            .aliases = parsed.aliases,
            .non_frag_reachable = non_frag[gi],
        });
    }

    return .{ .fns = gpu_fns.items, .all_sigs = all_sigs.items };
}

const ParsedGpuFn = struct {
    sig: FnSig,
    aliases: []const TableAlias,
};

fn parseGpuFn(
    low: *Lowerer,
    layout: *const pir.SlabLayout,
    unit: *const syntax.ParsedUnit,
    decl_idx: usize,
    entry_decls: []const usize,
    tables_out: *std.ArrayList(TableUse),
) CompileError!ParsedGpuFn {
    const name_tok: usize = unit.parse.decls.items(.name_tok)[decl_idx];
    try shared_fn.checkFnName(low, unit, name_tok);
    const fn_name = low.sliceAt(name_tok);
    for (entry_decls) |edi| {
        if (std.mem.eql(u8, declName(unit, edi), fn_name)) {
            return low.fail(name_tok, error.DuplicateFunction, "`@gpu_fn` name collides with a shader entry point");
        }
    }

    const tables = layout.tables.items;
    var params: std.ArrayList(FnParam) = .empty;
    var aliases: std.ArrayList(TableAlias) = .empty;

    const type_hint = if (low.varyings.len > 0)
        "Use a `hull`/`gpu hull`/`uniform hull` table, `@varying struct`, or f32/i32/u32/bool/Vec2/Vec3/Vec4/Quat/Mat4."
    else
        "Use a `hull`/`gpu hull`/`uniform hull` table or f32/i32/u32/bool/Vec2/Vec3/Vec4/Quat/Mat4 (`@varying struct` is render-only).";
    var has_mut_table = false;
    var it = compute_sig.params(unit, decl_idx);
    while (it.next()) |p| {
        const tname = low.sliceAt(p.type_tok);
        if (compute_sig.findTable(tables, tname)) |ti| {
            const tbl = &tables[ti];
            if (p.is_mut and tbl.is_uniform) {
                return low.unsupported(p.type_tok, "`uniform hull` parameters are read-only and cannot be `mut`", "Remove `mut` from the `uniform hull` parameter.");
            }
            if (p.is_mut) has_mut_table = true;
            try addTableUse(low.arena, tables_out, tbl, p.is_mut);
            try aliases.append(low.arena, .{
                .name = low.sliceAt(p.name_tok),
                .binding = try low.text("{s}{s}", .{ ir.wgsl_names.TABLE_BINDING_PREFIX, tbl.name }),
                .table = tbl,
                .is_writable = p.is_mut,
            });
            try params.append(low.arena, .{ .table_name = tbl.name, .table_is_mut = p.is_mut });
        } else if (p.is_mut) {
            return low.unsupported(p.name_tok, "`@gpu_fn` scalar/vector parameters cannot be `mut`", "Copy the parameter into a `let mut` local.");
        } else if (low.findVarying(tname)) |vi| {
            try params.append(low.arena, .{ .ty = .struct_t, .struct_idx = vi });
        } else if (Ty.fromHull(tname)) |ty| {
            try params.append(low.arena, .{ .ty = ty });
        } else {
            return low.unsupported(p.type_tok, "parameter type does not exist in WGSL", type_hint);
        }
    }

    var refs = compute_sig.directRefs(tables, low.source, unit, decl_idx);
    while (refs.next()) |r| {
        if (r.is_write) {
            return low.unsupported(r.name_tok, "`@gpu_fn` cannot write to a table without a `mut` table parameter", "Declare a `mut` table parameter on the `@gpu_fn` (for example `t: mut Table`).");
        }
        const tbl = &tables[r.table_idx];
        try addTableUse(low.arena, tables_out, tbl, false);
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

    const body_start: usize = unit.parse.decls.items(.body_start_tok)[decl_idx];
    var ret_ty: Ty = .void_t;
    var ret_struct: ?u16 = null;
    if (shared_fn.returnTypeTok(low.tags, name_tok, body_start)) |rtok| {
        const rname = low.sliceAt(rtok);
        if (std.mem.eql(u8, rname, "unit") or std.mem.eql(u8, rname, "void")) {
            ret_ty = .void_t;
        } else if (low.findVarying(rname)) |vi| {
            ret_ty = .struct_t;
            ret_struct = vi;
        } else if (Ty.fromHull(rname)) |ty| {
            ret_ty = ty;
        } else {
            return low.unsupported(rtok, "return type does not exist in WGSL", type_hint);
        }
    }

    return .{
        .sig = .{
            .name = low.sliceAt(name_tok),
            .params = params.items,
            .ret = ret_ty,
            .ret_struct = ret_struct,
            .is_gpu_fn = true,
            .has_side_effects = has_mut_table,
        },
        .aliases = aliases.items,
    };
}

pub const ExtFlags = low_mod.ExtFlags;

/// Emits all reachable `@gpu_fn` definitions into `out` in callee-first order,
/// stripping table parameters from each WGSL function signature.
pub fn emitGpuFns(
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    varyings: []const VaryingStruct,
    reachable: *ReachableSet,
    is_render: bool,
    ext_flags: ?*ExtFlags,
    diag_out: ?*CompileDiag,
) CompileError!void {
    for (reachable.fns) |info| {
        const sig = reachable.all_sigs[info.sig_idx];
        const start = out.items.len;
        var low = shared_fn.lowererFor(gpa, arena, out, source, unit, info.decl_idx, reachable.all_sigs);
        low.varyings = varyings;
        low.tables = info.aliases;
        low.stage = if (!is_render) .gpu_fn_compute else if (info.non_frag_reachable) .gpu_fn_vertex else .gpu_fn_fragment;
        low.ret_ty = sig.ret;
        low.ret_struct = sig.ret_struct;
        if (sig.ret.isHalf()) low.uses_f16 = true;
        emitOne(&low, unit, info.decl_idx, sig) catch |err|
            return low.report(diag_out, err, sig.name);
        if (ext_flags) |ef| {
            if (low.uses_f16) ef.uses_f16 = true;
            if (low.uses_subgroups) ef.uses_subgroups = true;
        }
        reachable.all_sigs[info.sig_idx].inlined_bytes = low.inlined_bytes +| (out.items.len - start);
        if (low.atomic_add_count > 0) reachable.all_sigs[info.sig_idx].has_side_effects = true;
        if (low.fn_has_sync) reachable.all_sigs[info.sig_idx].has_sync = true;
    }
}

fn emitOne(low: *Lowerer, unit: *const syntax.ParsedUnit, decl_idx: usize, sig: FnSig) CompileError!void {
    try low.write("\nfn {s}(", .{sig.name});
    var it = compute_sig.params(unit, decl_idx);
    var emitted_count: usize = 0;
    for (sig.params) |param| {
        const p = it.next().?;
        if (param.table_name != null) continue;
        try low.declareLocalStruct(p.name_tok, param.ty, param.struct_idx, false);
        const ty_s = if (param.struct_idx) |vi| low.varyings[vi].name else param.ty.wgsl();
        try low.write("{s}{s}: {s}", .{ if (emitted_count > 0) ", " else "", low.sliceAt(p.name_tok), ty_s });
        emitted_count += 1;
    }
    try low.write(")", .{});
    if (sig.ret == .struct_t) {
        try low.write(" -> {s}", .{low.varyings[sig.ret_struct.?].name});
    } else if (sig.ret != .void_t) {
        try low.write(" -> {s}", .{sig.ret.wgsl()});
    }
    try low.write(" {{\n", .{});
    try stmt_mod.emitBody(low);
    try low.write("}}\n", .{});
}
