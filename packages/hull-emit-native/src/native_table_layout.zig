//! Pure Layer 1 16-byte GPU-padded native SoA table layout & C11 struct emitter.
//! Keeps `SLAB_TBL_<T>_TOTAL_BYTES`, `sizeof(Slab_<T>)`, column offsets, and
//! `native-manifest.json` aligned with Wasm/WGSL/Rust `SlabLayout` for canonical
//! `[N]T`, `uniform hull`, `gpu hull`, and sub-32-bit tables (shorthand per-row
//! scalar expansion requires function-body analysis in `hull-emit-wasm`).
//! Pure Layer 1 invariant: imports ONLY `std`, `hull_ir`, and `native_slab_c`.

const std = @import("std");
const ir_mod = @import("hull_ir");
const slab_c = @import("native_slab_c.zig");

const schema = ir_mod.schema;

pub const ColStep = struct {
    byte_offset: u32,
    len: u32,
    byte_size: u32,
    next_rel: u32,
};

pub const TableMetrics = struct {
    header_bytes: u32,
    dirty_offset: u32,
    total_bytes: u32,
};

pub fn alignUp16(bytes: u32) u32 {
    return ir_mod.tok_util.alignUp(@max(bytes, 16), 16);
}

/// Steps one column identically to `wasm_prog_layout.buildSlabLayout` (4-byte minimum
/// scalar alignment and 4-byte padded stride for non-uniform tables; 0-header std140
/// layout for `uniform hull` tables).
pub fn stepTableCol(t: *const schema.SlabTable, rel: u32, c: *const schema.ColumnSpec) ColStep {
    const is_arr = c.kind == .array;
    const eff_len: u32 = if (is_arr) @max(@as(u32, 1), c.len) else 1;
    const eff_align = @max(c.alignment, 4);
    if (t.is_uniform) {
        const col_off = ir_mod.tok_util.alignUp(rel, eff_align);
        const bsize: u32 = if (is_arr) eff_len *| c.elem_size else c.elem_size;
        return .{
            .byte_offset = col_off,
            .len = eff_len,
            .byte_size = bsize,
            .next_rel = col_off +| bsize,
        };
    }
    const col_off = ir_mod.tok_util.alignUp(@max(rel, c.byte_offset), eff_align);
    const padded_size: u32 = if (c.byte_size == 0) 0 else ir_mod.tok_util.alignUp(c.byte_size, 4);
    return .{
        .byte_offset = col_off,
        .len = c.len,
        .byte_size = c.byte_size,
        .next_rel = col_off +| padded_size,
    };
}

pub fn computeMetrics(t: *const schema.SlabTable) TableMetrics {
    if (t.is_uniform) {
        var rel: u32 = 0;
        for (t.columns.items) |*c| rel = stepTableCol(t, rel, c).next_rel;
        return .{ .header_bytes = 0, .dirty_offset = 0, .total_bytes = alignUp16(rel) };
    }
    var rel: u32 = ir_mod.tok_util.alignUp(t.header_bytes, 4);
    for (t.columns.items) |*c| rel = stepTableCol(t, rel, c).next_rel;
    return .{
        .header_bytes = t.header_bytes,
        .dirty_offset = @max(t.dirty_offset, rel),
        .total_bytes = alignUp16(@max(t.total_bytes, rel +| 4)),
    };
}

pub fn tableTotalBytes(t: *const schema.SlabTable) u32 {
    return computeMetrics(t).total_bytes;
}

pub fn emitTables(gpa: std.mem.Allocator, out: *std.ArrayList(u8), tables: []const schema.SlabTable) !void {
    for (tables) |*t| {
        const m = computeMetrics(t);
        const tn = try slab_c.sanitizeIdentAlloc(gpa, t.name);
        defer gpa.free(tn);
        try slab_c.appendFmt(gpa, out, "enum {{\n    SLAB_TBL_{s}_CAP = {d},\n    SLAB_TBL_{s}_HEADER_BYTES = {d},\n    SLAB_TBL_{s}_DIRTY_OFFSET = {d},\n    SLAB_TBL_{s}_TOTAL_BYTES = {d},\n", .{
            tn, t.capacity, tn, m.header_bytes, tn, m.dirty_offset, tn, m.total_bytes,
        });
        var rel: u32 = if (t.is_uniform) 0 else ir_mod.tok_util.alignUp(t.header_bytes, 4);
        for (t.columns.items) |*c| {
            const cn = try slab_c.sanitizeIdentAlloc(gpa, c.name);
            defer gpa.free(cn);
            const st = stepTableCol(t, rel, c);
            rel = st.next_rel;
            try slab_c.appendFmt(gpa, out, "    SLAB_TBL_{s}_COL_{s}_OFFSET = {d},\n    SLAB_TBL_{s}_COL_{s}_LEN = {d},\n    SLAB_TBL_{s}_COL_{s}_BYTES = {d},\n", .{
                tn, cn, st.byte_offset, tn, cn, st.len, tn, cn, st.byte_size,
            });
        }
        try slab_c.appendFmt(gpa, out,
            \\}};
            \\
            \\typedef struct __attribute__((aligned(16))) {{
            \\    uint8_t bytes[SLAB_TBL_{s}_TOTAL_BYTES];
            \\}} Slab_{s};
            \\_Static_assert(sizeof(Slab_{s}) == (size_t)SLAB_TBL_{s}_TOTAL_BYTES, "Slab_{s} must be 16-byte aligned");
            \\
            \\
        , .{ tn, tn, tn, tn, tn });
        if (!t.is_uniform) {
            try slab_c.appendFmt(gpa, out, "SLAB_UNUSED static inline uint32_t* slab_{s}_count_ptr(Slab_{s}* s) {{ return (uint32_t*)(void*)(s->bytes + 0); }}\n", .{ tn, tn });
            try slab_c.appendFmt(gpa, out, "SLAB_UNUSED static inline uint32_t* slab_{s}_head_ptr(Slab_{s}* s) {{ return (uint32_t*)(void*)(s->bytes + 4); }}\n", .{ tn, tn });
            try slab_c.appendFmt(gpa, out, "SLAB_UNUSED static inline uint32_t* slab_{s}_dirty_ptr(Slab_{s}* s) {{ return (uint32_t*)(void*)(s->bytes + SLAB_TBL_{s}_DIRTY_OFFSET); }}\n", .{ tn, tn, tn });
        }
        for (t.columns.items) |*c| {
            const cty = slab_c.cTypeForScalar(c.elem_type);
            const cn = try slab_c.sanitizeIdentAlloc(gpa, c.name);
            defer gpa.free(cn);
            try slab_c.appendFmt(gpa, out, "SLAB_UNUSED static inline {s}* slab_{s}_col_{s}(Slab_{s}* s) {{ return ({s}*)(void*)(s->bytes + SLAB_TBL_{s}_COL_{s}_OFFSET); }}\n", .{
                cty, tn, cn, tn, cty, tn, cn,
            });
        }
        try out.append(gpa, '\n');
    }
}
