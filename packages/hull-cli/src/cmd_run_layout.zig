//! Owned linear-memory slab layout map for `hull run` determinism diagnostics.
//! Resolves a first-differing linear-memory byte offset to `Table.column[row]`
//! or `Table.header/<field>` using the exact same `SlabLayout` emitted into Wasm.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const emit_wasm = @import("hull_emit_wasm");
const json_out = @import("json_out.zig");

const pir = emit_wasm.wasm_prog_ir;
const prune = emit_wasm.wasm_prog_prune;

pub const DiffLoc = struct {
    table: []const u8,
    column: []const u8,
    row: ?u32 = null,
};

const MemCol = struct {
    name: []u8,
    abs_offset: u32,
    byte_size: u32,
    elem_size: u32,
    is_array: bool,
};

const MemTable = struct {
    name: []u8,
    capacity: u32,
    policy: syntax.ast.OverflowPolicy,
    base_offset: u32,
    header_bytes: u32,
    order_offset: u32,
    gens_offset: u32,
    total_bytes: u32,
    layout_kind: syntax.ast.LayoutKind = .soa,
    data_offset: u32 = 0,
    block_stride: u32 = 0,
    cols: std.ArrayList(MemCol) = .empty,

    fn deinit(self: *MemTable, gpa: std.mem.Allocator) void {
        gpa.free(self.name);
        for (self.cols.items) |c| gpa.free(c.name);
        self.cols.deinit(gpa);
    }
};

pub const MemLayout = struct {
    tables: std.ArrayList(MemTable) = .empty,

    pub fn deinit(self: *MemLayout, gpa: std.mem.Allocator) void {
        for (self.tables.items) |*t| t.deinit(gpa);
        self.tables.deinit(gpa);
    }

    /// Builds an owned snapshot of the Wasm linear-memory slab layout matching
    /// `compileProgramWasmWithDiag` byte-for-byte.
    pub fn build(
        gpa: std.mem.Allocator,
        source: []const u8,
        unit: *const syntax.ParsedUnit,
        ir: *const ir_mod.IrModule,
    ) !MemLayout {
        var funcs = try pir.collectFunctions(gpa, source, unit, ir);
        defer {
            for (funcs.items) |*f| f.deinit(gpa);
            funcs.deinit(gpa);
        }
        var wi: usize = 0;
        for (funcs.items) |*f| {
            if (f.is_shared and f.has_vec_sig) {
                f.deinit(gpa);
            } else {
                f.wasm_func_idx = @intCast(wi);
                funcs.items[wi] = f.*;
                wi += 1;
            }
        }
        funcs.shrinkRetainingCapacity(wi);
        try prune.pruneDeadFunctions(gpa, source, unit, &funcs);

        var slab = try pir.buildSlabLayout(gpa, source, unit, ir, funcs.items);
        defer slab.deinit(gpa);

        var out: MemLayout = .{};
        errdefer out.deinit(gpa);

        for (slab.tables.items) |*t| {
            if (t.is_gpu_only or t.is_uniform) continue;
            var mt: MemTable = .{
                .name = try gpa.dupe(u8, t.name),
                .capacity = t.capacity,
                .policy = t.policy,
                .base_offset = t.base_offset,
                .header_bytes = t.header_bytes,
                .order_offset = t.order_offset,
                .gens_offset = t.gens_offset,
                .total_bytes = t.total_bytes,
                .layout_kind = t.layout_kind,
                .data_offset = t.data_offset,
                .block_stride = t.block_stride,
            };
            errdefer mt.deinit(gpa);
            for (t.columns.items) |*c| {
                const cname = try gpa.dupe(u8, c.name);
                errdefer gpa.free(cname);
                try mt.cols.append(gpa, .{
                    .name = cname,
                    .abs_offset = c.abs_offset,
                    .byte_size = c.byte_size,
                    .elem_size = c.elem_size,
                    .is_array = c.is_array,
                });
            }
            try out.tables.append(gpa, mt);
        }
        return out;
    }

    pub fn resolveOffset(self: *const MemLayout, offset: usize) ?DiffLoc {
        for (self.tables.items) |*t| {
            const base: usize = t.base_offset;
            const end: usize = base + t.total_bytes;
            if (offset < base or offset >= end) continue;

            if (t.layout_kind == .aosoa4) {
                const ds: usize = base + t.data_offset;
                const de: usize = ds + (@as(usize, t.capacity / 4) * t.block_stride);
                if (offset >= ds and offset < de and t.block_stride >= 16) {
                    const rel_d = offset - ds;
                    const blk = rel_d / t.block_stride;
                    const in_blk = rel_d % t.block_stride;
                    const col_k = in_blk / 16;
                    const lane = (in_blk % 16) / 4;
                    if (col_k < t.cols.items.len) {
                        return .{ .table = t.name, .column = t.cols.items[col_k].name, .row = @intCast(blk * 4 + lane) };
                    }
                }
            } else {
                for (t.cols.items) |*c| {
                    const cs: usize = c.abs_offset;
                    const ce: usize = cs + c.byte_size;
                    if (offset >= cs and offset < ce) {
                        const row: ?u32 = if (c.is_array and c.elem_size > 0)
                            @intCast((offset - cs) / c.elem_size)
                        else
                            null;
                        return .{ .table = t.name, .column = c.name, .row = row };
                    }
                }
            }

            const hdr_end: usize = base + t.header_bytes;
            if (offset < hdr_end) {
                const rel = offset - base;
                if (rel < 4) return .{ .table = t.name, .column = "header/len", .row = null };
                if (rel < 8) {
                    const col = if (t.policy == .ring)
                        "header/ring_cursor"
                    else if (rel < 6)
                        "header/high_water"
                    else
                        "header/free_count";
                    return .{ .table = t.name, .column = col, .row = null };
                }
                const ord_s: usize = t.order_offset;
                const ord_e: usize = ord_s + (@as(usize, t.capacity) * 2);
                if (offset >= ord_s and offset < ord_e) {
                    return .{ .table = t.name, .column = "header/order", .row = @intCast((offset - ord_s) / 2) };
                }
                const gen_s: usize = t.gens_offset;
                const gen_e: usize = gen_s + (@as(usize, t.capacity) * 2);
                if (offset >= gen_s and offset < gen_e) {
                    return .{ .table = t.name, .column = "header/gen", .row = @intCast((offset - gen_s) / 2) };
                }
                return .{ .table = t.name, .column = "header", .row = null };
            }
            return .{ .table = t.name, .column = "padding", .row = null };
        }
        return null;
    }
};

pub fn writeHumanLoc(w: anytype, loc: DiffLoc) !void {
    if (loc.row) |r| {
        try w.print(" ({s}.{s}[{d}])", .{ loc.table, loc.column, r });
    } else {
        try w.print(" ({s}.{s})", .{ loc.table, loc.column });
    }
}

pub fn writeJsonLoc(w: anytype, loc: ?DiffLoc) !void {
    const l = loc orelse return;
    try json_out.writeJsonKv(w, ",\"diff_table\":", l.table);
    try json_out.writeJsonKv(w, ",\"diff_column\":", l.column);
    if (l.row) |r| {
        try w.print(",\"diff_row\":{d}", .{r});
    } else {
        try w.writeAll(",\"diff_row\":null");
    }
}
