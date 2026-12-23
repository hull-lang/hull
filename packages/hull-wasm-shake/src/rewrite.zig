//! Minimal spec-valid Wasm 2.0 + SIMD128 binary rewriter driven by `ReachabilityPlan`.
//! Pure Layer 1: ZERO external dependencies, ZERO `hull_sys`.

const std = @import("std");
const wr = @import("wasm_read.zig");
const wi = @import("wasm_instr.zig");
const reach = @import("reachability.zig");

const ShakeError = wr.ShakeError;

fn isStaleIndexCustomSection(name: []const u8) bool {
    return std.mem.eql(u8, name, "name") or
        std.mem.eql(u8, name, "linking") or
        std.mem.eql(u8, name, "dylink.0") or
        std.mem.eql(u8, name, "sourceMappingURL") or
        std.mem.eql(u8, name, "external_debug_info") or
        std.mem.startsWith(u8, name, ".debug_") or
        std.mem.startsWith(u8, name, "reloc.") or
        std.mem.startsWith(u8, name, "metadata.code.");
}

fn emitCustomsAtRank(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    mod: *const wr.ParsedModule,
    rank: u8,
    strip_custom: bool,
    indices_changed: bool,
) !void {
    if (strip_custom) return;
    for (mod.customs) |c| {
        if (c.after_rank != rank) continue;
        // Drop stale debug/relocation/name custom sections whenever indices or offsets changed.
        if (indices_changed and isStaleIndexCustomSection(c.name)) continue;
        try wr.writeSection(gpa, out, 0x00, c.raw_payload);
    }
}

pub fn rewriteModule(
    gpa: std.mem.Allocator,
    mod: *const wr.ParsedModule,
    plan: *const reach.ReachabilityPlan,
    opts: reach.ShakeOptions,
) ShakeError![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try out.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });

    const maps: wi.IndexMaps = .{
        .type_map = plan.type_map,
        .func_map = plan.func_map,
        .global_map = plan.global_map,
    };

    // Build Section 10 (Code) upfront so we also detect padded-LEB byte shifts for stale DWARF/reloc dropping.
    var code_sec: std.ArrayList(u8) = .empty;
    defer code_sec.deinit(gpa);
    var code_bytes_changed = false;
    if (plan.new_defined_func_count > 0) {
        try wr.writeU32(gpa, &code_sec, plan.new_defined_func_count);
        var body_buf: std.ArrayList(u8) = .empty;
        defer body_buf.deinit(gpa);
        for (mod.bodies, 0..) |b, def_i| {
            if (!plan.keep_func[mod.num_imported_funcs + @as(u32, @intCast(def_i))]) continue;
            body_buf.clearRetainingCapacity();
            try body_buf.appendSlice(gpa, b.locals_raw);
            try wi.rewriteExpr(gpa, b.expr_raw, maps, &body_buf);
            if (!std.mem.eql(u8, body_buf.items[b.locals_raw.len..], b.expr_raw)) {
                code_bytes_changed = true;
            }
            try wr.writeU32(gpa, &code_sec, @intCast(body_buf.items.len));
            try code_sec.appendSlice(gpa, body_buf.items);
        }
        for (plan.stubs) |_| {
            try code_sec.appendSlice(gpa, &.{ 0x03, 0x00, 0x00, 0x0B });
        }
    }

    var kept_export_count: u32 = 0;
    for (plan.keep_export) |k| if (k) {
        kept_export_count += 1;
    };
    const indices_changed =
        plan.new_type_count != mod.types.len or
        plan.new_defined_func_count != mod.func_type_indices.len or
        plan.new_defined_global_count != mod.globals.len or
        kept_export_count != mod.exports.len or
        plan.extra_decl_funcs.len > 0 or
        plan.stubs.len > 0 or
        code_bytes_changed;

    var sec: std.ArrayList(u8) = .empty;
    defer sec.deinit(gpa);

    try emitCustomsAtRank(gpa, &out, mod, 0, opts.strip_custom, indices_changed);

    // Section 1: Type
    if (plan.new_type_count > 0) {
        sec.clearRetainingCapacity();
        try wr.writeU32(gpa, &sec, plan.new_type_count);
        for (mod.types, 0..) |ft, i| {
            if (!plan.keep_type[i]) continue;
            try sec.append(gpa, 0x60);
            try wr.writeU32(gpa, &sec, @intCast(ft.params.len));
            for (ft.params) |p| try sec.append(gpa, @intFromEnum(p));
            try wr.writeU32(gpa, &sec, @intCast(ft.results.len));
            for (ft.results) |r| try sec.append(gpa, @intFromEnum(r));
        }
        try wr.writeSection(gpa, &out, 0x01, sec.items);
    }
    try emitCustomsAtRank(gpa, &out, mod, 1, opts.strip_custom, indices_changed);

    // Section 2: Import (preserved in order; function type indices remapped)
    if (mod.imports.len > 0) {
        sec.clearRetainingCapacity();
        try wr.writeU32(gpa, &sec, @intCast(mod.imports.len));
        for (mod.imports) |imp| {
            try wr.writeName(gpa, &sec, imp.module);
            try wr.writeName(gpa, &sec, imp.name);
            switch (imp.desc) {
                .func => |old_ti| {
                    try sec.append(gpa, 0x00);
                    try wr.writeU32(gpa, &sec, plan.type_map[old_ti] orelse return error.InvalidIndex);
                },
                .table => |tt| {
                    try sec.append(gpa, 0x01);
                    try sec.append(gpa, @intFromEnum(tt.elem_type));
                    try wr.writeLimits(gpa, &sec, tt.limits);
                },
                .memory => |lim| {
                    try sec.append(gpa, 0x02);
                    try wr.writeLimits(gpa, &sec, lim);
                },
                .global => |gt| {
                    try sec.append(gpa, 0x03);
                    try sec.append(gpa, @intFromEnum(gt.val_type));
                    try sec.append(gpa, @intFromBool(gt.mutable));
                },
            }
        }
        try wr.writeSection(gpa, &out, 0x02, sec.items);
    }
    try emitCustomsAtRank(gpa, &out, mod, 2, opts.strip_custom, indices_changed);

    // Section 3: Function (surviving defined funcs + typed trap stubs)
    if (plan.new_defined_func_count > 0) {
        sec.clearRetainingCapacity();
        try wr.writeU32(gpa, &sec, plan.new_defined_func_count);
        for (mod.func_type_indices, 0..) |old_ti, def_i| {
            if (!plan.keep_func[mod.num_imported_funcs + @as(u32, @intCast(def_i))]) continue;
            try wr.writeU32(gpa, &sec, plan.type_map[old_ti] orelse return error.InvalidIndex);
        }
        for (plan.stubs) |st| {
            try wr.writeU32(gpa, &sec, plan.type_map[st.old_type_idx] orelse return error.InvalidIndex);
        }
        try wr.writeSection(gpa, &out, 0x03, sec.items);
    }
    try emitCustomsAtRank(gpa, &out, mod, 3, opts.strip_custom, indices_changed);

    // Section 4: Table
    if (mod.tables.len > 0) {
        sec.clearRetainingCapacity();
        try wr.writeU32(gpa, &sec, @intCast(mod.tables.len));
        for (mod.tables) |t| {
            try sec.append(gpa, @intFromEnum(t.elem_type));
            try wr.writeLimits(gpa, &sec, t.limits);
        }
        try wr.writeSection(gpa, &out, 0x04, sec.items);
    }
    try emitCustomsAtRank(gpa, &out, mod, 4, opts.strip_custom, indices_changed);

    // Section 5: Memory
    if (mod.memories.len > 0) {
        sec.clearRetainingCapacity();
        try wr.writeU32(gpa, &sec, @intCast(mod.memories.len));
        for (mod.memories) |m| try wr.writeLimits(gpa, &sec, m);
        try wr.writeSection(gpa, &out, 0x05, sec.items);
    }
    try emitCustomsAtRank(gpa, &out, mod, 5, opts.strip_custom, indices_changed);

    // Section 6: Global
    if (plan.new_defined_global_count > 0) {
        sec.clearRetainingCapacity();
        try wr.writeU32(gpa, &sec, plan.new_defined_global_count);
        for (mod.globals, 0..) |g, def_g| {
            if (!plan.keep_global[mod.num_imported_globals + @as(u32, @intCast(def_g))]) continue;
            try sec.append(gpa, @intFromEnum(g.ty.val_type));
            try sec.append(gpa, @intFromBool(g.ty.mutable));
            try wi.rewriteExpr(gpa, g.init_expr, maps, &sec);
        }
        try wr.writeSection(gpa, &out, 0x06, sec.items);
    }
    try emitCustomsAtRank(gpa, &out, mod, 6, opts.strip_custom, indices_changed);

    // Section 7: Export
    if (kept_export_count > 0) {
        sec.clearRetainingCapacity();
        try wr.writeU32(gpa, &sec, kept_export_count);
        for (mod.exports, 0..) |e, ei| {
            if (!plan.keep_export[ei]) continue;
            try wr.writeName(gpa, &sec, e.name);
            try sec.append(gpa, @intFromEnum(e.kind));
            const new_idx: u32 = switch (e.kind) {
                .func => plan.func_map[e.index] orelse return error.InvalidIndex,
                .global => plan.global_map[e.index] orelse return error.InvalidIndex,
                .table, .memory => e.index,
            };
            try wr.writeU32(gpa, &sec, new_idx);
        }
        try wr.writeSection(gpa, &out, 0x07, sec.items);
    }
    try emitCustomsAtRank(gpa, &out, mod, 7, opts.strip_custom, indices_changed);

    // Section 8: Start
    if (opts.keep_start) {
        if (mod.start_func) |sf| {
            sec.clearRetainingCapacity();
            try wr.writeU32(gpa, &sec, plan.func_map[sf] orelse return error.InvalidIndex);
            try wr.writeSection(gpa, &out, 0x08, sec.items);
        }
    }
    try emitCustomsAtRank(gpa, &out, mod, 8, opts.strip_custom, indices_changed);

    // Section 9: Element (including optional trailing declarative segment for surviving `ref.func` targets)
    const extra_seg: usize = if (plan.extra_decl_funcs.len > 0) 1 else 0;
    if (mod.elems.len + extra_seg > 0) {
        sec.clearRetainingCapacity();
        try wr.writeU32(gpa, &sec, @intCast(mod.elems.len + extra_seg));
        for (mod.elems, 0..) |*el, ei| {
            try wr.writeU32(gpa, &sec, el.flags);
            if (el.flags == 2 or el.flags == 6) try wr.writeU32(gpa, &sec, el.table_idx);
            if (el.offset_expr) |ex| try wi.rewriteExpr(gpa, ex, maps, &sec);
            if (el.elem_type_byte) |b| try sec.append(gpa, b);
            switch (el.items) {
                .func_indices => |idxs| {
                    try wr.writeU32(gpa, &sec, @intCast(idxs.len));
                    for (idxs, 0..) |old_fi, ii| {
                        const new_fi = if (plan.stubbed_elem_slots[ei][ii]) blk: {
                            const old_ti = try mod.funcTypeIndex(old_fi);
                            break :blk plan.stub_for_type[old_ti] orelse return error.InvalidIndex;
                        } else plan.func_map[old_fi] orelse return error.InvalidIndex;
                        try wr.writeU32(gpa, &sec, new_fi);
                    }
                },
                .exprs => |exprs| {
                    try wr.writeU32(gpa, &sec, @intCast(exprs.len));
                    for (exprs, 0..) |ex, ii| {
                        if (plan.stubbed_elem_slots[ei][ii]) {
                            const old_fi = reach.extractSingleRefFunc(ex) orelse return error.InvalidIndex;
                            const old_ti = try mod.funcTypeIndex(old_fi);
                            const stub_fi = plan.stub_for_type[old_ti] orelse return error.InvalidIndex;
                            try sec.append(gpa, 0xD2);
                            try wr.writeU32(gpa, &sec, stub_fi);
                            try sec.append(gpa, 0x0B);
                        } else {
                            try wi.rewriteExpr(gpa, ex, maps, &sec);
                        }
                    }
                },
            }
        }
        if (plan.extra_decl_funcs.len > 0) {
            // Declarative segment (flags=3, elemkind=0x00, vec(funcidx)) appended last so elem indices never shift.
            try sec.append(gpa, 0x03);
            try sec.append(gpa, 0x00);
            try wr.writeU32(gpa, &sec, @intCast(plan.extra_decl_funcs.len));
            for (plan.extra_decl_funcs) |old_fi| {
                try wr.writeU32(gpa, &sec, plan.func_map[old_fi] orelse return error.InvalidIndex);
            }
        }
        try wr.writeSection(gpa, &out, 0x09, sec.items);
    }
    try emitCustomsAtRank(gpa, &out, mod, 9, opts.strip_custom, indices_changed);

    // Section 12: DataCount (must precede Code when present)
    if (mod.data_count != null) {
        sec.clearRetainingCapacity();
        try wr.writeU32(gpa, &sec, @intCast(mod.datas.len));
        try wr.writeSection(gpa, &out, 0x0C, sec.items);
    }
    try emitCustomsAtRank(gpa, &out, mod, 10, opts.strip_custom, indices_changed);

    // Section 10: Code (pre-built above for accurate stale-debug detection)
    if (plan.new_defined_func_count > 0) {
        try wr.writeSection(gpa, &out, 0x0A, code_sec.items);
    }
    try emitCustomsAtRank(gpa, &out, mod, 11, opts.strip_custom, indices_changed);

    // Section 11: Data
    if (mod.datas.len > 0) {
        sec.clearRetainingCapacity();
        try wr.writeU32(gpa, &sec, @intCast(mod.datas.len));
        for (mod.datas) |d| {
            try wr.writeU32(gpa, &sec, d.flags);
            if (d.flags == 2) try wr.writeU32(gpa, &sec, d.mem_idx);
            if (d.offset_expr) |ex| try wi.rewriteExpr(gpa, ex, maps, &sec);
            try wr.writeU32(gpa, &sec, @intCast(d.payload.len));
            try sec.appendSlice(gpa, d.payload);
        }
        try wr.writeSection(gpa, &out, 0x0B, sec.items);
    }
    try emitCustomsAtRank(gpa, &out, mod, 12, opts.strip_custom, indices_changed);

    return out.toOwnedSlice(gpa);
}
