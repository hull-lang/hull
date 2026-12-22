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

        var tlay: pir.TableLayout = .{
            .name = tbl.name,
            .capacity = cap,
            .policy = tbl.policy,
            .base_offset = base,
            .header_bytes = tbl.header_bytes,
            .order_offset = base + 8,
            .gens_offset = base + 8 + (2 *| cap),
            .total_bytes = 0,
            .is_gpu_only = tbl.is_gpu_only,
        };
        errdefer tlay.deinit(gpa);

        if (!need_expand) {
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
                });
                const padded_size: u32 = if (c.byte_size == 0) 0 else pir.alignUp(c.byte_size, 4);
                rel = col_off +| padded_size;
            }
            tlay.total_bytes = pir.alignUp(@max(@max(tbl.total_bytes, rel +| 4), 16), 16);
        } else {
            var rel: u32 = pir.alignUp(@max(tbl.header_bytes, 16), 16);
            for (tbl.columns.items) |*c| {
                const is_indexed = c.kind == .array or isColIndexed(source, unit, tbl.name, @intCast(ti), c.name, funcs);
                const eff_len: u32 = if (c.kind == .array) @max(@as(u32, 1), c.len) else if (is_indexed) tlay.capacity else 1;
                const bsize: u32 = if (c.kind == .array or is_indexed) eff_len *| c.elem_size else c.byte_size;
                rel = pir.alignUp(rel, @max(c.alignment, 16));
                try tlay.columns.append(gpa, .{
                    .name = c.name,
                    .elem_type = c.elem_type,
                    .elem_size = c.elem_size,
                    .alignment = @max(c.alignment, 16),
                    .len = eff_len,
                    .rel_offset = rel,
                    .abs_offset = base + rel,
                    .byte_size = bsize,
                    .is_array = is_indexed,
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

    layout.total_bytes = cursor;
    layout.min_pages = ((cursor + 65535) / 65536) + 1;
    return layout;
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
    return false;
}
