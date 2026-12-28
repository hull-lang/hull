//! Linear-memory SoA slab layout builder for `.hull` -> WebAssembly 2.0 programs.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `slab_ir`, and `wasm_prog_ir.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const pir = @import("wasm_prog_ir.zig");

const lexer = syntax.lexer;
const schema = ir.schema;

/// Builds the contiguous 16-byte-aligned linear memory SoA layout for all tables in `ir_mod`.
/// Preserves `ir_mod`'s exact `ColumnSpec.byte_offset` and `table.total_bytes` for canonical
/// `[N]T` tables, and automatically expands per-row shorthand columns (`hull T[256] { pos: Vec3 }`)
/// when indexed with `t.col[i]` inside any function/action body.
/// `gpu hull` tables get column offsets but take no linear memory.
pub fn buildSlabLayout(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir_mod: *const ir.IrModule,
    funcs: []const pir.ProgFunc,
) !pir.SlabLayout {
    var layout: pir.SlabLayout = .{};
    errdefer layout.deinit(gpa);

    var cursor: u32 = pir.SLAB_BASE_OFFSET;
    for (ir_mod.tables.items, 0..) |*tbl, ti| {
        cursor = pir.alignUp(cursor, 16);
        const base: u32 = if (tbl.is_gpu_only) 0 else cursor;
        const cap = @max(@as(u32, 1), tbl.capacity);
        const need_expand = tbl.capacity > 1 and tableHasIndexedScalarCol(source, unit, tbl, @intCast(ti), funcs);

        const compact_gpu = schema.hasCompactGpuHeader(tbl);
        var tlay: pir.TableLayout = .{
            .name = tbl.name,
            .capacity = cap,
            .policy = tbl.policy,
            .base_offset = base,
            .header_bytes = if (tbl.is_uniform or tbl.is_workgroup) 0 else tbl.header_bytes,
            .order_offset = if (tbl.is_uniform or tbl.is_workgroup or compact_gpu) 0 else base + 8,
            .gens_offset = if (tbl.is_uniform or tbl.is_workgroup or compact_gpu) 0 else base + 8 + (2 *| cap),
            .total_bytes = 0,
            .is_gpu_only = tbl.is_gpu_only or tbl.is_uniform or tbl.is_workgroup,
            .is_uniform = tbl.is_uniform,
            .is_workgroup = tbl.is_workgroup,
            .is_ephemeral = tbl.is_ephemeral,
            .layout_kind = tbl.layout_kind,
        };
        errdefer tlay.deinit(gpa);

        if (tbl.layout_kind == .aosoa4) {
            const data_off = pir.alignUp(@max(tbl.header_bytes, 16), 16);
            const stride: u32 = @as(u32, @intCast(tbl.columns.items.len)) *| 16;
            tlay.data_offset = data_off;
            tlay.block_stride = stride;
            for (tbl.columns.items, 0..) |*c, k| {
                const block_off: u32 = @as(u32, @intCast(k)) *| 16;
                const rel_off: u32 = data_off +| block_off;
                try tlay.columns.append(gpa, .{
                    .name = c.name,
                    .elem_type = c.elem_type,
                    .elem_size = 4,
                    .alignment = 16,
                    .len = cap,
                    .rel_offset = rel_off,
                    .abs_offset = base +| rel_off,
                    .block_offset = block_off,
                    .byte_size = cap *| 4,
                    .is_array = true,
                    .handle_target = null,
                    .enum_name = null,
                });
            }
            const data_bytes: u32 = (cap / 4) *| stride;
            tlay.total_bytes = pir.alignUp(@max(tbl.total_bytes, data_off +| data_bytes +| 4), 16);
        } else if (tbl.is_uniform or tbl.is_workgroup) {
            var rel: u32 = 0;
            for (tbl.columns.items) |*c| {
                const is_arr = c.kind == .array;
                const eff_len: u32 = if (is_arr) @max(@as(u32, 1), c.len) else 1;
                const eff_align = if (tbl.is_workgroup) @max(c.alignment, 2) else @max(c.alignment, 4);
                const col_off = pir.alignUp(rel, eff_align);
                const bsize: u32 = if (is_arr) eff_len *| c.elem_size else c.elem_size;
                try tlay.columns.append(gpa, .{
                    .name = c.name,
                    .elem_type = c.elem_type,
                    .elem_size = c.elem_size,
                    .alignment = eff_align,
                    .len = eff_len,
                    .rel_offset = col_off,
                    .abs_offset = col_off,
                    .byte_size = bsize,
                    .is_array = is_arr,
                    .handle_target = c.handle_target,
                    .enum_name = if (c.elem_type == .enum_t) c.type_name else null,
                });
                rel = if (tbl.is_workgroup) col_off +| pir.alignUp(bsize, 16) else col_off +| bsize;
            }
            tlay.total_bytes = pir.alignUp(@max(rel, 16), 16);
        } else if (!need_expand) {
            var rel: u32 = pir.alignUp(tbl.header_bytes, 4);
            for (tbl.columns.items) |*c| {
                const is_arr = c.kind == .array;
                const eff_len: u32 = if (is_arr) @max(@as(u32, 1), c.len) else 1;
                const eff_align = @max(c.alignment, 4);
                const col_off = pir.alignUp(@max(rel, c.byte_offset), eff_align);
                try tlay.columns.append(gpa, .{
                    .name = c.name,
                    .elem_type = c.elem_type,
                    .elem_size = c.elem_size,
                    .alignment = eff_align,
                    .len = eff_len,
                    .rel_offset = col_off,
                    .abs_offset = base + col_off,
                    .byte_size = c.byte_size,
                    .is_array = is_arr,
                    .handle_target = c.handle_target,
                    .enum_name = if (c.elem_type == .enum_t) c.type_name else null,
                });
                const padded_size: u32 = if (c.byte_size == 0) 0 else pir.alignUp(c.byte_size, 4);
                rel = col_off +| padded_size;
            }
            tlay.total_bytes = pir.alignUp(@max(@max(tbl.total_bytes, rel +| 4), 16), 16);
        } else {
            var qual_count: u32 = 0;
            if (!tbl.is_uniform and !tbl.is_gpu_only) {
                for (tbl.columns.items) |*c| {
                    const is_indexed = c.kind == .array or isColIndexed(source, unit, tbl.name, @intCast(ti), c.name, funcs);
                    if (c.kind != .array and !(c.kind == .scalar and is_indexed)) continue;
                    const bsize: u32 = if (c.kind == .array) c.byte_size else tlay.capacity *| c.byte_size;
                    if (schema.isStaggerSize(bsize)) qual_count += 1;
                }
            }
            const stagger = qual_count >= schema.STAGGER_MIN_COLS;
            var placed_qual: u32 = 0;
            var rel: u32 = if (compact_gpu) pir.alignUp(tbl.header_bytes, 4) else pir.alignUp(@max(tbl.header_bytes, 16), 16);
            for (tbl.columns.items) |*c| {
                const is_indexed = c.kind == .array or isColIndexed(source, unit, tbl.name, @intCast(ti), c.name, funcs);
                const eff_len: u32 = if (c.kind == .array) @max(@as(u32, 1), c.len) else if (is_indexed) tlay.capacity else 1;
                const bsize: u32 = if (c.kind == .array) c.byte_size else if (is_indexed) eff_len *| c.byte_size else c.byte_size;
                const is_qual_col = (c.kind == .array or (c.kind == .scalar and is_indexed)) and schema.isStaggerSize(bsize);
                if (stagger and is_qual_col) {
                    if (placed_qual > 0) rel +|= schema.COLUMN_STAGGER_BYTES;
                    placed_qual += 1;
                }
                const col_align = if (compact_gpu) @max(c.alignment, 4) else @max(c.alignment, 16);
                rel = pir.alignUp(rel, col_align);
                try tlay.columns.append(gpa, .{
                    .name = c.name,
                    .elem_type = c.elem_type,
                    .elem_size = c.elem_size,
                    .alignment = col_align,
                    .len = eff_len,
                    .rel_offset = rel,
                    .abs_offset = base + rel,
                    .byte_size = bsize,
                    .is_array = is_indexed,
                    .handle_target = c.handle_target,
                    .enum_name = if (c.elem_type == .enum_t) c.type_name else null,
                });
                rel +|= bsize;
            }
            tlay.total_bytes = pir.alignUp(rel +| 4, 16);
        }

        for (tlay.columns.items) |*c| {
            c.is_atomic = c.is_array and (c.elem_type == .u32_t or c.elem_type == .i32_t) and
                ir.compute_sig.isAtomicColumn(source, unit, tbl.name, c.name);
        }
        if (!tbl.is_gpu_only) cursor = pir.alignUp(base +| tlay.total_bytes, 16);
        try layout.tables.append(gpa, tlay);
    }

    for (ir_mod.enums.items) |*e| {
        const variants = try gpa.dupe([]const u8, e.variants.items);
        errdefer gpa.free(variants);
        try layout.enums.append(gpa, .{ .name = e.name, .variants = variants });
    }

    layout.total_bytes = cursor;
    layout.min_pages = ((cursor + 65535) / 65536) + 1;
    layout.layout_hash = computeLayoutHash(&layout);
    return layout;
}

fn fnvMixByte(h: *u64, b: u8) void {
    h.* ^= b;
    h.* *%= 0x00000100000001B3;
}

fn fnvMixU32(h: *u64, v: u32) void {
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &bytes, v, .little);
    for (bytes) |b| fnvMixByte(h, b);
}

fn fnvMixStr(h: *u64, s: []const u8) void {
    fnvMixU32(h, @intCast(s.len));
    for (s) |b| fnvMixByte(h, b);
}

fn fnvMixOptStr(h: *u64, opt: ?[]const u8) void {
    if (opt) |s| {
        fnvMixByte(h, 1);
        fnvMixStr(h, s);
    } else {
        fnvMixByte(h, 0);
    }
}

/// Deterministic 64-bit FNV-1a hex digest over all table, column, offset, handle, and enum schema metadata.
pub fn computeLayoutHash(layout: *const pir.SlabLayout) [16]u8 {
    var h: u64 = 0xcbf29ce484222325;
    fnvMixU32(&h, layout.total_bytes);
    fnvMixU32(&h, layout.gpuBytes());
    fnvMixU32(&h, layout.min_pages);
    fnvMixU32(&h, @intCast(layout.tables.items.len));
    for (layout.tables.items) |*t| {
        fnvMixStr(&h, t.name);
        fnvMixU32(&h, t.capacity);
        fnvMixStr(&h, pir.policyName(t.policy));
        fnvMixU32(&h, t.base_offset);
        fnvMixU32(&h, t.order_offset);
        fnvMixU32(&h, t.gens_offset);
        fnvMixU32(&h, t.total_bytes);
        fnvMixByte(&h, @intFromBool(t.is_gpu_only));
        fnvMixByte(&h, @intFromBool(t.is_uniform));
        fnvMixByte(&h, @intFromBool(t.is_ephemeral));
        if (t.layout_kind != .soa) {
            fnvMixByte(&h, @intFromEnum(t.layout_kind));
            fnvMixU32(&h, t.data_offset);
            fnvMixU32(&h, t.block_stride);
        }
        fnvMixU32(&h, @intCast(t.columns.items.len));
        for (t.columns.items) |*c| {
            fnvMixStr(&h, c.name);
            fnvMixStr(&h, pir.scalarTypeName(c.elem_type));
            fnvMixU32(&h, c.abs_offset);
            fnvMixU32(&h, c.rel_offset);
            if (t.layout_kind != .soa) fnvMixU32(&h, c.block_offset);
            fnvMixU32(&h, c.byte_size);
            fnvMixU32(&h, c.elem_size);
            fnvMixU32(&h, c.len);
            fnvMixU32(&h, pir.colLanes(c.elem_type));
            fnvMixOptStr(&h, c.handle_target);
            fnvMixOptStr(&h, c.enum_name);
        }
    }
    fnvMixU32(&h, @intCast(layout.enums.items.len));
    for (layout.enums.items) |*e| {
        fnvMixStr(&h, e.name);
        fnvMixU32(&h, @intCast(e.variants.len));
        for (e.variants) |v| fnvMixStr(&h, v);
    }
    var out: [16]u8 = undefined;
    _ = std.fmt.bufPrint(&out, "{x:0>16}", .{h}) catch unreachable;
    return out;
}

fn tableHasIndexedScalarCol(
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    tbl: *const schema.SlabTable,
    tbl_idx: u32,
    funcs: []const pir.ProgFunc,
) bool {
    for (tbl.columns.items) |*c| {
        if (c.kind == .scalar and isColIndexed(source, unit, tbl.name, tbl_idx, c.name, funcs)) return true;
    }
    return false;
}

fn isColIndexed(
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    tbl_name: []const u8,
    tbl_idx: u32,
    col_name: []const u8,
    funcs: []const pir.ProgFunc,
) bool {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    for (funcs) |*f| {
        var i: usize = f.body_start_tok + 1;
        const limit: usize = f.end_tok -| 1;
        while (i + 3 < limit) : (i += 1) {
            if (!pir.isContextualIdentTag(tags[i])) continue;
            const ref_name = lexer.sliceOf(source, tokens, i);
            var matches_tbl = std.mem.eql(u8, ref_name, tbl_name);
            if (!matches_tbl) {
                for (f.params.items) |p| {
                    if (p.table_idx == tbl_idx and std.mem.eql(u8, ref_name, p.name)) {
                        matches_tbl = true;
                        break;
                    }
                }
            }
            if (!matches_tbl) continue;
            const dot_i = pir.skipComments(tags, i + 1, limit);
            if (dot_i >= limit or tags[dot_i] != .dot) continue;
            const col_i = pir.skipComments(tags, dot_i + 1, limit);
            if (col_i >= limit or !pir.isWordTag(tags[col_i])) continue;
            if (!std.mem.eql(u8, lexer.sliceOf(source, tokens, col_i), col_name)) continue;
            const lb_i = pir.skipComments(tags, col_i + 1, limit);
            if (lb_i < limit and tags[lb_i] == .l_bracket) return true;
        }
    }
    const decls = &unit.parse.decls;
    for (decls.items(.is_gpu_fn), decls.items(.is_vertex), decls.items(.is_fragment), decls.items(.body_start_tok), decls.items(.end_tok), 0..) |is_gf, is_v, is_f, bstart, end, di| {
        if (!is_gf and !is_v and !is_f) continue;
        var i: usize = @as(usize, bstart) + 1;
        const limit: usize = @as(usize, end) -| 1;
        while (i + 3 < limit) : (i += 1) {
            if (!pir.isContextualIdentTag(tags[i])) continue;
            const ref_name = lexer.sliceOf(source, tokens, i);
            var matches_tbl = std.mem.eql(u8, ref_name, tbl_name);
            if (!matches_tbl) {
                var pit = ir.compute_sig.params(unit, di);
                while (pit.next()) |p| if (std.mem.eql(u8, lexer.sliceOf(source, tokens, p.name_tok), ref_name) and
                    std.mem.eql(u8, lexer.sliceOf(source, tokens, p.type_tok), tbl_name))
                {
                    matches_tbl = true;
                    break;
                };
            }
            if (!matches_tbl) continue;
            const dot_i = pir.skipComments(tags, i + 1, limit);
            if (dot_i >= limit or tags[dot_i] != .dot) continue;
            const col_i = pir.skipComments(tags, dot_i + 1, limit);
            if (col_i >= limit or !pir.isWordTag(tags[col_i])) continue;
            if (!std.mem.eql(u8, lexer.sliceOf(source, tokens, col_i), col_name)) continue;
            const lb_i = pir.skipComments(tags, col_i + 1, limit);
            if (lb_i < limit and tags[lb_i] == .l_bracket) return true;
        }
    }
    return false;
}
