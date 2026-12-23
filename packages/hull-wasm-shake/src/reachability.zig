//! Static and trace-guided reachability analysis for Wasm 2.0 + SIMD128 binary tree-shaking.
//! Computes exact surviving exports, functions, globals, types, and per-type `unreachable`
//! trap stubs for pruned `call_indirect` table slots (preserving exact table slot indices!).
//! Pure Layer 1: ZERO external dependencies, ZERO `hull_sys`.

const std = @import("std");
const wr = @import("wasm_read.zig");
const wi = @import("wasm_instr.zig");
const rt = @import("reach_types.zig");

const ShakeError = wr.ShakeError;

pub const TracedSlot = rt.TracedSlot;
pub const ShakeOptions = rt.ShakeOptions;
pub const StubDef = rt.StubDef;
pub const ReachabilityPlan = rt.ReachabilityPlan;
pub const extractSingleRefFunc = rt.extractSingleRefFunc;
pub const findUntracedIndirectExport = rt.findUntracedIndirectExport;
const elemItemCount = rt.elemItemCount;
const elemIsActive = rt.elemIsActive;

fn sliceContains(list: []const []const u8, needle: []const u8) bool {
    for (list) |s| if (std.mem.eql(u8, s, needle)) return true;
    return false;
}

fn isTracedSlot(traced: []const TracedSlot, table_idx: u32, slot_idx: u32) bool {
    for (traced) |ts| {
        if (ts.table_idx == table_idx and ts.slot_idx == slot_idx) return true;
    }
    return false;
}

pub fn computeReachability(
    gpa: std.mem.Allocator,
    mod: *const wr.ParsedModule,
    opts: ShakeOptions,
) ShakeError!ReachabilityPlan {
    // 1. Validate every requested keep_export exists.
    for (opts.keep_exports) |req| {
        var found = false;
        for (mod.exports) |e| {
            if (std.mem.eql(u8, e.name, req)) {
                found = true;
                break;
            }
        }
        if (!found) return error.UnknownKeepExport;
    }

    const total_funcs = mod.totalFuncs();
    const total_globals = mod.totalGlobals();
    const total_tables = mod.num_imported_tables + @as(u32, @intCast(mod.tables.len));

    const keep_export = try gpa.alloc(bool, mod.exports.len);
    errdefer gpa.free(keep_export);
    @memset(keep_export, false);

    const keep_func = try gpa.alloc(bool, total_funcs);
    errdefer gpa.free(keep_func);
    @memset(keep_func, false);

    const keep_global = try gpa.alloc(bool, total_globals);
    errdefer gpa.free(keep_global);
    @memset(keep_global, false);

    const keep_type = try gpa.alloc(bool, mod.types.len);
    errdefer gpa.free(keep_type);
    @memset(keep_type, false);

    const table_indirect_used = try gpa.alloc(bool, total_tables);
    defer gpa.free(table_indirect_used);
    @memset(table_indirect_used, false);

    // Imported tables and kept exported tables may be invoked externally by the host:
    // never stub any of their slots even in trace-guided mode.
    const table_pinned = try gpa.alloc(bool, total_tables);
    defer gpa.free(table_pinned);
    @memset(table_pinned, false);

    const ref_func_used = try gpa.alloc(bool, total_funcs);
    defer gpa.free(ref_func_used);
    @memset(ref_func_used, false);

    const elem_fully_scanned = try gpa.alloc(bool, mod.elems.len);
    defer gpa.free(elem_fully_scanned);
    @memset(elem_fully_scanned, false);

    const stubbed_elem_slots = try gpa.alloc([]bool, mod.elems.len);
    var init_rows: usize = 0;
    errdefer {
        for (stubbed_elem_slots[0..init_rows]) |row| gpa.free(row);
        gpa.free(stubbed_elem_slots);
    }
    for (mod.elems, 0..) |*el, ei| {
        const row = try gpa.alloc(bool, elemItemCount(el));
        @memset(row, false);
        stubbed_elem_slots[ei] = row;
        init_rows += 1;
    }

    var func_queue: std.ArrayList(u32) = .empty;
    defer func_queue.deinit(gpa);
    var global_queue: std.ArrayList(u32) = .empty;
    defer global_queue.deinit(gpa);

    // Keep all imports intact (preserves strict host importObject compatibility).
    {
        var fi: u32 = 0;
        var ti: u32 = 0;
        var gi: u32 = 0;
        for (mod.imports) |imp| {
            switch (imp.desc) {
                .func => |tidx| {
                    keep_func[fi] = true;
                    keep_type[tidx] = true;
                    fi += 1;
                },
                .table => {
                    // Imported table may be called externally; always keep all its slots intact.
                    if (ti < total_tables) {
                        table_indirect_used[ti] = true;
                        table_pinned[ti] = true;
                    }
                    ti += 1;
                },
                .memory => {},
                .global => {
                    keep_global[gi] = true;
                    gi += 1;
                },
            }
        }
    }

    // Seed roots from kept exports + start function.
    for (mod.exports, 0..) |e, ei| {
        const keep = sliceContains(opts.keep_exports, e.name) or (opts.keep_memory and e.kind == .memory);
        keep_export[ei] = keep;
        if (!keep) continue;
        switch (e.kind) {
            .func => {
                if (!keep_func[e.index]) {
                    keep_func[e.index] = true;
                    try func_queue.append(gpa, e.index);
                }
            },
            .global => {
                if (!keep_global[e.index]) {
                    keep_global[e.index] = true;
                    try global_queue.append(gpa, e.index);
                }
            },
            .table => {
                if (e.index < total_tables) {
                    table_indirect_used[e.index] = true;
                    table_pinned[e.index] = true;
                }
            },
            .memory => {},
        }
    }

    if (opts.keep_start) {
        if (mod.start_func) |sf| {
            if (!keep_func[sf]) {
                keep_func[sf] = true;
                try func_queue.append(gpa, sf);
            }
        }
    }

    // Active data segment offset expressions may reference globals.
    var expr_deps: wi.ExprDeps = .{};
    defer expr_deps.deinit(gpa);
    for (mod.datas) |*d| {
        if (d.offset_expr) |ex| {
            try scanIntoQueues(gpa, ex, mod, &expr_deps, keep_func, keep_global, keep_type, table_indirect_used, null, &func_queue, &global_queue);
        }
    }
    // Active elem segment offset expressions (and non-ref.func expr items) may reference globals.
    for (mod.elems) |*el| {
        if (el.offset_expr) |ex| {
            try scanIntoQueues(gpa, ex, mod, &expr_deps, keep_func, keep_global, keep_type, table_indirect_used, null, &func_queue, &global_queue);
        }
        if (el.items == .exprs) {
            for (el.items.exprs) |ex| {
                if (extractSingleRefFunc(ex) == null) {
                    try scanIntoQueues(gpa, ex, mod, &expr_deps, keep_func, keep_global, keep_type, table_indirect_used, null, &func_queue, &global_queue);
                }
            }
        }
    }

    // Fixed-point BFS over functions, globals, and table element segments.
    var f_head: usize = 0;
    var g_head: usize = 0;
    var changed = true;
    while (changed) {
        changed = false;

        while (f_head < func_queue.items.len) : (f_head += 1) {
            changed = true;
            const fidx = func_queue.items[f_head];
            const tidx = try mod.funcTypeIndex(fidx);
            keep_type[tidx] = true;
            if (fidx < mod.num_imported_funcs) continue;
            const def_idx = fidx - mod.num_imported_funcs;
            try scanIntoQueues(gpa, mod.bodies[def_idx].expr_raw, mod, &expr_deps, keep_func, keep_global, keep_type, table_indirect_used, ref_func_used, &func_queue, &global_queue);
            for (expr_deps.elem_ops.items) |eidx| {
                if (eidx < mod.elems.len and !elem_fully_scanned[eidx]) {
                    elem_fully_scanned[eidx] = true;
                    try scanElemItems(gpa, mod, eidx, null, &expr_deps, keep_func, keep_global, keep_type, table_indirect_used, &func_queue, &global_queue, stubbed_elem_slots[eidx]);
                }
            }
        }

        while (g_head < global_queue.items.len) : (g_head += 1) {
            changed = true;
            const gidx = global_queue.items[g_head];
            if (gidx < mod.num_imported_globals) continue;
            const def_g = gidx - mod.num_imported_globals;
            try scanIntoQueues(gpa, mod.globals[def_g].init_expr, mod, &expr_deps, keep_func, keep_global, keep_type, table_indirect_used, null, &func_queue, &global_queue);
        }

        // Process active element segments for any table reached via `call_indirect` or `table.*`.
        for (mod.elems, 0..) |*el, ei| {
            if (elem_fully_scanned[ei]) continue;
            if (elemIsActive(el.flags) and el.table_idx < total_tables and table_indirect_used[el.table_idx]) {
                elem_fully_scanned[ei] = true;
                changed = true;
                const slots_for_seg = if (table_pinned[el.table_idx]) null else opts.traced_table_slots;
                try scanElemItems(gpa, mod, ei, slots_for_seg, &expr_deps, keep_func, keep_global, keep_type, table_indirect_used, &func_queue, &global_queue, stubbed_elem_slots[ei]);
            }
        }
    }

    // Stub only slots whose target function did NOT survive reachability; never stub a live function.
    const stub_needed_types = try gpa.alloc(bool, mod.types.len);
    defer gpa.free(stub_needed_types);
    @memset(stub_needed_types, false);
    try rt.finalizeElemStubs(mod, keep_func, keep_type, stub_needed_types, stubbed_elem_slots);

    const extra_decl_funcs = try rt.computeExtraRefFuncDecls(
        gpa,
        mod,
        keep_export,
        keep_global,
        stubbed_elem_slots,
        ref_func_used,
        &expr_deps,
    );
    errdefer gpa.free(extra_decl_funcs);

    // Build contiguous index maps for surviving types, functions (+ stubs), and globals.
    var next_type: u32 = 0;
    const type_map = try rt.buildIndexMap(gpa, keep_type, &next_type);
    errdefer gpa.free(type_map);

    var next_func: u32 = 0;
    const func_map = try rt.buildIndexMap(gpa, keep_func, &next_func);
    errdefer gpa.free(func_map);

    const stub_for_type = try gpa.alloc(?u32, mod.types.len);
    errdefer gpa.free(stub_for_type);
    @memset(stub_for_type, null);
    var stub_list: std.ArrayList(StubDef) = .empty;
    errdefer stub_list.deinit(gpa);
    for (stub_needed_types, 0..) |need, ti| {
        if (need) {
            stub_for_type[ti] = next_func;
            try stub_list.append(gpa, .{ .old_type_idx = @intCast(ti), .new_func_idx = next_func });
            next_func += 1;
        }
    }
    const stubs = try stub_list.toOwnedSlice(gpa);
    errdefer gpa.free(stubs);

    var next_global: u32 = 0;
    const global_map = try rt.buildIndexMap(gpa, keep_global, &next_global);
    errdefer gpa.free(global_map);

    return .{
        .keep_export = keep_export,
        .keep_func = keep_func,
        .keep_global = keep_global,
        .keep_type = keep_type,
        .type_map = type_map,
        .func_map = func_map,
        .global_map = global_map,
        .stub_for_type = stub_for_type,
        .stubs = stubs,
        .stubbed_elem_slots = stubbed_elem_slots,
        .extra_decl_funcs = extra_decl_funcs,
        .new_type_count = next_type,
        .new_defined_func_count = next_func - mod.num_imported_funcs,
        .new_defined_global_count = next_global - mod.num_imported_globals,
    };
}

fn scanIntoQueues(
    gpa: std.mem.Allocator,
    expr: []const u8,
    mod: *const wr.ParsedModule,
    deps: *wi.ExprDeps,
    keep_func: []bool,
    keep_global: []bool,
    keep_type: []bool,
    table_indirect_used: []bool,
    ref_func_used: ?[]bool,
    func_queue: *std.ArrayList(u32),
    global_queue: *std.ArrayList(u32),
) ShakeError!void {
    rt.clearExprDeps(deps);
    try wi.scanExprDeps(gpa, expr, deps);

    for (deps.calls.items) |fi| {
        if (fi >= mod.totalFuncs()) return error.InvalidIndex;
        if (!keep_func[fi]) {
            keep_func[fi] = true;
            try func_queue.append(gpa, fi);
        }
    }
    for (deps.ref_funcs.items) |fi| {
        if (fi >= mod.totalFuncs()) return error.InvalidIndex;
        if (ref_func_used) |rfu| rfu[fi] = true;
        if (!keep_func[fi]) {
            keep_func[fi] = true;
            try func_queue.append(gpa, fi);
        }
    }
    for (deps.globals.items) |gi| {
        if (gi >= mod.totalGlobals()) return error.InvalidIndex;
        if (!keep_global[gi]) {
            keep_global[gi] = true;
            try global_queue.append(gpa, gi);
        }
    }
    for (deps.types.items) |ti| {
        if (ti >= mod.types.len) return error.InvalidIndex;
        keep_type[ti] = true;
    }
    for (deps.indirect_tables.items) |tbl| {
        if (tbl >= table_indirect_used.len) return error.InvalidIndex;
        table_indirect_used[tbl] = true;
    }
    for (deps.table_ops.items) |tbl| {
        if (tbl >= table_indirect_used.len) return error.InvalidIndex;
        table_indirect_used[tbl] = true;
    }
}

fn scanElemItems(
    gpa: std.mem.Allocator,
    mod: *const wr.ParsedModule,
    elem_idx: usize,
    traced_slots: ?[]const TracedSlot,
    deps: *wi.ExprDeps,
    keep_func: []bool,
    keep_global: []bool,
    keep_type: []bool,
    table_indirect_used: []bool,
    func_queue: *std.ArrayList(u32),
    global_queue: *std.ArrayList(u32),
    stubbed_row: []bool,
) ShakeError!void {
    const el = &mod.elems[elem_idx];
    const base_off: ?u32 = if (el.offset_expr) |ex| wr.evalConstI32Expr(ex) else null;

    switch (el.items) {
        .func_indices => |idxs| {
            for (idxs, 0..) |fi, ii| {
                if (fi >= mod.totalFuncs()) return error.InvalidIndex;
                if (traced_slots) |ts| {
                    if (elemIsActive(el.flags) and base_off != null) {
                        const slot = std.math.add(u32, base_off.?, @intCast(ii)) catch return error.InvalidIndex;
                        if (!isTracedSlot(ts, el.table_idx, slot)) {
                            stubbed_row[ii] = true;
                            continue;
                        }
                    }
                }
                if (!keep_func[fi]) {
                    keep_func[fi] = true;
                    try func_queue.append(gpa, fi);
                }
            }
        },
        .exprs => |exprs| {
            for (exprs, 0..) |ex, ii| {
                if (traced_slots) |ts| {
                    if (elemIsActive(el.flags) and base_off != null) {
                        if (extractSingleRefFunc(ex) != null) {
                            const slot = std.math.add(u32, base_off.?, @intCast(ii)) catch return error.InvalidIndex;
                            if (!isTracedSlot(ts, el.table_idx, slot)) {
                                stubbed_row[ii] = true;
                                continue;
                            }
                        }
                    }
                }
                try scanIntoQueues(gpa, ex, mod, deps, keep_func, keep_global, keep_type, table_indirect_used, null, func_queue, global_queue);
            }
        },
    }
}
