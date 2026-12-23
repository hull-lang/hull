//! Shared reachability plan types and option structs for `hull-wasm-shake`.
//! Pure Layer 1: ZERO external dependencies, ZERO `hull_sys`.

const std = @import("std");
const wr = @import("wasm_read.zig");
const wi = @import("wasm_instr.zig");

pub const TracedSlot = struct {
    table_idx: u32,
    slot_idx: u32,
};

pub const ShakeOptions = struct {
    /// Export names to keep as reachability roots. Every requested name must exist in the module.
    keep_exports: []const []const u8,
    /// Preserve exported linear memory automatically when present (default: true).
    keep_memory: bool = true,
    /// Preserve module `start` function when present (default: true).
    keep_start: bool = true,
    /// Strip all custom sections (default: false; `"name"` section is always stripped when reindexed).
    strip_custom: bool = false,
    /// Optional list of live `(table_idx, slot_idx)` indirect-call targets observed during VM tracing.
    /// When set, uncalled constant-offset active element slots are replaced with typed `unreachable`
    /// trap stubs instead of pulling in dead table targets, while keeping slot indices immutable.
    traced_table_slots: ?[]const TracedSlot = null,
};

pub const StubDef = struct {
    old_type_idx: u32,
    new_func_idx: u32,
};

pub const ReachabilityPlan = struct {
    keep_export: []bool,
    keep_func: []bool,
    keep_global: []bool,
    keep_type: []bool,
    type_map: []?u32,
    func_map: []?u32,
    global_map: []?u32,
    stub_for_type: []?u32,
    stubs: []StubDef,
    stubbed_elem_slots: [][]bool,
    /// Functions referenced by `ref.func` in kept bodies that lost their original declaration
    /// (pruned export/global/elem) and require a trailing declarative elem segment (flags=3).
    extra_decl_funcs: []u32,
    new_type_count: u32,
    new_defined_func_count: u32,
    new_defined_global_count: u32,

    pub fn deinit(self: *ReachabilityPlan, gpa: std.mem.Allocator) void {
        gpa.free(self.keep_export);
        gpa.free(self.keep_func);
        gpa.free(self.keep_global);
        gpa.free(self.keep_type);
        gpa.free(self.type_map);
        gpa.free(self.func_map);
        gpa.free(self.global_map);
        gpa.free(self.stub_for_type);
        gpa.free(self.stubs);
        for (self.stubbed_elem_slots) |row| gpa.free(row);
        gpa.free(self.stubbed_elem_slots);
        gpa.free(self.extra_decl_funcs);
    }
};

pub fn extractSingleRefFunc(expr: []const u8) ?u32 {
    var r: wr.Reader = .{ .data = expr };
    const op = r.readByte() catch return null;
    if (op != 0xD2) return null;
    const fi = r.readU32() catch return null;
    const end_b = r.readByte() catch return null;
    if (end_b != 0x0B or r.remaining() != 0) return null;
    return fi;
}

pub fn elemItemCount(el: *const wr.ElemSeg) usize {
    return switch (el.items) {
        .func_indices => |idxs| idxs.len,
        .exprs => |ex| ex.len,
    };
}

pub fn elemIsActive(flags: u32) bool {
    return flags == 0 or flags == 2 or flags == 4 or flags == 6;
}

/// Computes `ref.func` targets used inside kept bodies that lost their original declaration
/// (pruned export, pruned global init, or stubbed elem slot) and need a trailing declarative segment.
pub fn computeExtraRefFuncDecls(
    gpa: std.mem.Allocator,
    mod: *const wr.ParsedModule,
    keep_export: []const bool,
    keep_global: []const bool,
    stubbed_elem_slots: []const []const bool,
    ref_func_used: []const bool,
    expr_deps: *wi.ExprDeps,
) wr.ShakeError![]u32 {
    const declared = try gpa.alloc(bool, mod.totalFuncs());
    defer gpa.free(declared);
    @memset(declared, false);

    for (mod.exports, 0..) |e, ei| {
        if (keep_export[ei] and e.kind == .func) declared[e.index] = true;
    }
    for (mod.globals, 0..) |g, def_g| {
        if (!keep_global[mod.num_imported_globals + @as(u32, @intCast(def_g))]) continue;
        clearExprDeps(expr_deps);
        try wi.scanExprDeps(gpa, g.init_expr, expr_deps);
        for (expr_deps.ref_funcs.items) |fi| declared[fi] = true;
    }
    for (mod.elems, 0..) |*el, ei| {
        switch (el.items) {
            .func_indices => |idxs| for (idxs, 0..) |fi, ii| {
                if (!stubbed_elem_slots[ei][ii]) declared[fi] = true;
            },
            .exprs => |exprs| for (exprs, 0..) |ex, ii| {
                if (stubbed_elem_slots[ei][ii]) continue;
                clearExprDeps(expr_deps);
                try wi.scanExprDeps(gpa, ex, expr_deps);
                for (expr_deps.ref_funcs.items) |fi| declared[fi] = true;
            },
        }
    }

    var extra: std.ArrayList(u32) = .empty;
    errdefer extra.deinit(gpa);
    for (ref_func_used, 0..) |used, fi| {
        if (used and !declared[fi]) try extra.append(gpa, @intCast(fi));
    }
    return extra.toOwnedSlice(gpa);
}

fn nameInSlice(list: []const []const u8, needle: []const u8) bool {
    for (list) |s| if (std.mem.eql(u8, s, needle)) return true;
    return false;
}

/// Returns the first kept export name (function or table) that transitively reaches an unpinned
/// `call_indirect` or `table.*` while absent from `traced_export_names` (so trace mode fails
/// closed instead of silently stubbing targets reachable from untraced entrypoints).
pub fn findUntracedIndirectExport(
    gpa: std.mem.Allocator,
    mod: *const wr.ParsedModule,
    keep_exports: []const []const u8,
    traced_export_names: []const []const u8,
) wr.ShakeError!?[]const u8 {
    const total_funcs = mod.totalFuncs();
    const total_tables = mod.num_imported_tables + @as(u32, @intCast(mod.tables.len));
    const table_pinned = try gpa.alloc(bool, total_tables);
    defer gpa.free(table_pinned);
    @memset(table_pinned, false);
    for (0..mod.num_imported_tables) |ti| table_pinned[ti] = true;
    for (mod.exports) |e| {
        if (e.kind == .table and e.index < total_tables and nameInSlice(keep_exports, e.name)) {
            table_pinned[e.index] = true;
        }
    }

    const visited = try gpa.alloc(bool, total_funcs);
    defer gpa.free(visited);
    var queue: std.ArrayList(u32) = .empty;
    defer queue.deinit(gpa);
    var deps: wi.ExprDeps = .{};
    defer deps.deinit(gpa);

    for (mod.exports) |e| {
        if (!nameInSlice(keep_exports, e.name)) continue;
        @memset(visited, false);
        queue.clearRetainingCapacity();

        switch (e.kind) {
            .func => {
                if (nameInSlice(traced_export_names, e.name)) continue;
                visited[e.index] = true;
                try queue.append(gpa, e.index);
            },
            .table => {
                for (mod.elems) |*el| {
                    if (!elemIsActive(el.flags) or el.table_idx != e.index) continue;
                    switch (el.items) {
                        .func_indices => |idxs| for (idxs) |fi| {
                            if (fi < total_funcs and !visited[fi]) {
                                visited[fi] = true;
                                try queue.append(gpa, fi);
                            }
                        },
                        .exprs => |exprs| for (exprs) |ex| {
                            if (extractSingleRefFunc(ex)) |fi| {
                                if (fi < total_funcs and !visited[fi]) {
                                    visited[fi] = true;
                                    try queue.append(gpa, fi);
                                }
                            }
                        },
                    }
                }
            },
            else => continue,
        }

        var head: usize = 0;
        while (head < queue.items.len) : (head += 1) {
            const fi = queue.items[head];
            if (fi < mod.num_imported_funcs) continue;
            clearExprDeps(&deps);
            try wi.scanExprDeps(gpa, mod.bodies[fi - mod.num_imported_funcs].expr_raw, &deps);
            for (deps.indirect_tables.items) |tbl| {
                if (tbl < total_tables and !table_pinned[tbl]) return e.name;
            }
            for (deps.table_ops.items) |tbl| {
                if (tbl < total_tables and !table_pinned[tbl]) return e.name;
            }
            for (deps.calls.items) |callee| {
                if (callee < total_funcs and !visited[callee]) {
                    visited[callee] = true;
                    try queue.append(gpa, callee);
                }
            }
            for (deps.ref_funcs.items) |callee| {
                if (callee < total_funcs and !visited[callee]) {
                    visited[callee] = true;
                    try queue.append(gpa, callee);
                }
            }
        }
    }
    return null;
}

pub fn clearExprDeps(deps: *wi.ExprDeps) void {
    deps.calls.clearRetainingCapacity();
    deps.ref_funcs.clearRetainingCapacity();
    deps.globals.clearRetainingCapacity();
    deps.types.clearRetainingCapacity();
    deps.indirect_tables.clearRetainingCapacity();
    deps.table_ops.clearRetainingCapacity();
    deps.elem_ops.clearRetainingCapacity();
}

pub fn buildIndexMap(gpa: std.mem.Allocator, keep: []const bool, out_count: *u32) wr.ShakeError![]?u32 {
    const map = try gpa.alloc(?u32, keep.len);
    var next: u32 = 0;
    for (keep, 0..) |k, i| {
        if (k) {
            map[i] = next;
            next += 1;
        } else {
            map[i] = null;
        }
    }
    out_count.* = next;
    return map;
}

/// Stub only slots whose target function did NOT survive reachability; never stub a live function.
pub fn finalizeElemStubs(
    mod: *const wr.ParsedModule,
    keep_func: []const bool,
    keep_type: []bool,
    stub_needed_types: []bool,
    stubbed_elem_slots: [][]bool,
) wr.ShakeError!void {
    const total_funcs = mod.totalFuncs();
    for (mod.elems, 0..) |*el, ei| {
        switch (el.items) {
            .func_indices => |idxs| {
                for (idxs, 0..) |fi, ii| {
                    if (fi >= total_funcs) return error.InvalidIndex;
                    if (!keep_func[fi]) {
                        stubbed_elem_slots[ei][ii] = true;
                        const tidx = try mod.funcTypeIndex(fi);
                        keep_type[tidx] = true;
                        stub_needed_types[tidx] = true;
                    } else {
                        stubbed_elem_slots[ei][ii] = false;
                    }
                }
            },
            .exprs => |exprs| {
                for (exprs, 0..) |ex, ii| {
                    if (extractSingleRefFunc(ex)) |fi| {
                        if (fi >= total_funcs) return error.InvalidIndex;
                        if (!keep_func[fi]) {
                            stubbed_elem_slots[ei][ii] = true;
                            const tidx = try mod.funcTypeIndex(fi);
                            keep_type[tidx] = true;
                            stub_needed_types[tidx] = true;
                        } else {
                            stubbed_elem_slots[ei][ii] = false;
                        }
                    }
                }
            },
        }
    }
}
