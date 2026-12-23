//! Wasm 2.0 + SIMD128 module parser (sections 0..12) built on `wasm_read.zig` & `wasm_instr.zig`.
//! Pure Layer 1: ZERO external dependencies, ZERO `hull_sys`.

const std = @import("std");
const wr = @import("wasm_read.zig");
const wi = @import("wasm_instr.zig");

const Reader = wr.Reader;
const ShakeError = wr.ShakeError;

fn readValTypes(a: std.mem.Allocator, r: *Reader) ShakeError![]wr.ValType {
    const out = try a.alloc(wr.ValType, try r.readCount());
    for (out) |*t| t.* = try wr.ValType.fromByte(try r.readByte());
    return out;
}

fn parseFuncBody(r: *Reader) ShakeError!wr.FuncBody {
    const body_len = try r.readU32();
    const body_slice = try r.readBytes(body_len);
    var br: Reader = .{ .data = body_slice };
    const local_groups = try br.readCount();
    for (0..local_groups) |_| {
        _ = try br.readU32();
        _ = try wr.ValType.fromByte(try br.readByte());
    }
    const locals_end = br.pos;
    const expr_slice = try wi.readExprSlice(&br);
    if (br.remaining() != 0) return error.SectionLengthMismatch;
    return .{
        .locals_raw = body_slice[0..locals_end],
        .expr_raw = expr_slice,
    };
}

fn parseElemSeg(a: std.mem.Allocator, r: *Reader) ShakeError!wr.ElemSeg {
    const flags = try r.readU32();
    if (flags > 7) return error.InvalidElemFlags;

    var table_idx: u32 = 0;
    var offset_expr: ?[]const u8 = null;
    var elem_type_byte: ?u8 = null;

    if (flags == 0 or flags == 4) {
        offset_expr = try wi.readExprSlice(r);
    } else if (flags == 2 or flags == 6) {
        table_idx = try r.readU32();
        offset_expr = try wi.readExprSlice(r);
    }

    if (flags == 1 or flags == 2 or flags == 3) {
        const ek = try r.readByte();
        if (ek != 0x00) return error.InvalidElemFlags;
        elem_type_byte = ek;
    } else if (flags == 5 or flags == 6 or flags == 7) {
        const rt = try r.readByte();
        const vt = try wr.ValType.fromByte(rt);
        if (vt != .funcref and vt != .externref) return error.InvalidValType;
        elem_type_byte = rt;
    }

    const items: wr.ElemItems = if (flags <= 3) blk: {
        const cnt = try r.readCount();
        const idxs = try a.alloc(u32, cnt);
        for (idxs) |*fi| fi.* = try r.readU32();
        break :blk .{ .func_indices = idxs };
    } else blk: {
        const cnt = try r.readCount();
        const exprs = try a.alloc([]const u8, cnt);
        for (exprs) |*ex| ex.* = try wi.readExprSlice(r);
        break :blk .{ .exprs = exprs };
    };

    return .{
        .flags = flags,
        .table_idx = table_idx,
        .offset_expr = offset_expr,
        .elem_type_byte = elem_type_byte,
        .items = items,
    };
}

fn parseDataSeg(r: *Reader) ShakeError!wr.DataSeg {
    const flags = try r.readU32();
    if (flags > 2) return error.InvalidDataFlags;
    var mem_idx: u32 = 0;
    var offset_expr: ?[]const u8 = null;
    if (flags == 0) {
        offset_expr = try wi.readExprSlice(r);
    } else if (flags == 2) {
        mem_idx = try r.readU32();
        offset_expr = try wi.readExprSlice(r);
    }
    const payload = try r.readBytes(try r.readU32());
    return .{
        .flags = flags,
        .mem_idx = mem_idx,
        .offset_expr = offset_expr,
        .payload = payload,
    };
}

/// Parses any spec-valid Wasm 2.0 + SIMD128 binary into a `ParsedModule`.
/// Note: string/body/payload slices borrow from `wasm_bytes`, which must outlive `ParsedModule`.
pub fn parseModule(gpa: std.mem.Allocator, wasm_bytes: []const u8) ShakeError!wr.ParsedModule {
    var r: Reader = .{ .data = wasm_bytes };
    const hdr = try r.readBytes(8);
    if (!std.mem.eql(u8, hdr[0..4], &.{ 0x00, 0x61, 0x73, 0x6D })) return error.InvalidWasmMagic;
    if (!std.mem.eql(u8, hdr[4..8], &.{ 0x01, 0x00, 0x00, 0x00 })) return error.UnsupportedWasmVersion;

    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();

    var mod: wr.ParsedModule = .{};
    var customs: std.ArrayList(wr.CustomSec) = .empty;
    defer customs.deinit(gpa);

    var last_rank: u8 = 0;
    while (r.remaining() > 0) {
        const sec_id = try r.readByte();
        const sec_len = try r.readU32();
        const sec_bytes = try r.readBytes(sec_len);
        var sr: Reader = .{ .data = sec_bytes };

        if (sec_id == 0x00) {
            const cname = try sr.readName();
            try customs.append(gpa, .{
                .name = cname,
                .raw_payload = sec_bytes,
                .after_rank = last_rank,
            });
            continue;
        }

        const rank = try wr.sectionRank(sec_id);
        if (rank <= last_rank) return error.InvalidSectionId;
        last_rank = rank;

        switch (sec_id) {
            0x01 => { // Type
                mod.types = try a.alloc(wr.FuncType, try sr.readCount());
                for (mod.types) |*ft| {
                    if ((try sr.readByte()) != 0x60) return error.InvalidFuncType;
                    ft.params = try readValTypes(a, &sr);
                    ft.results = try readValTypes(a, &sr);
                }
            },
            0x02 => { // Import
                mod.imports = try a.alloc(wr.ImportDef, try sr.readCount());
                for (mod.imports) |*imp| {
                    imp.module = try sr.readName();
                    imp.name = try sr.readName();
                    const kind = try sr.readByte();
                    imp.desc = switch (kind) {
                        0x00 => blk: {
                            const tidx = try sr.readU32();
                            if (tidx >= mod.types.len) return error.InvalidIndex;
                            mod.num_imported_funcs += 1;
                            break :blk .{ .func = tidx };
                        },
                        0x01 => blk: {
                            mod.num_imported_tables += 1;
                            break :blk .{ .table = try wr.readTableType(&sr) };
                        },
                        0x02 => blk: {
                            mod.num_imported_mems += 1;
                            break :blk .{ .memory = try wr.readLimits(&sr) };
                        },
                        0x03 => blk: {
                            mod.num_imported_globals += 1;
                            break :blk .{ .global = try wr.readGlobalType(&sr) };
                        },
                        else => return error.InvalidImportKind,
                    };
                }
            },
            0x03 => { // Function
                mod.func_type_indices = try a.alloc(u32, try sr.readCount());
                for (mod.func_type_indices) |*ti| {
                    ti.* = try sr.readU32();
                    if (ti.* >= mod.types.len) return error.InvalidIndex;
                }
            },
            0x04 => { // Table
                mod.tables = try a.alloc(wr.TableType, try sr.readCount());
                for (mod.tables) |*t| t.* = try wr.readTableType(&sr);
            },
            0x05 => { // Memory
                mod.memories = try a.alloc(wr.Limits, try sr.readCount());
                for (mod.memories) |*m| m.* = try wr.readLimits(&sr);
            },
            0x06 => { // Global
                mod.globals = try a.alloc(wr.GlobalDef, try sr.readCount());
                for (mod.globals) |*g| {
                    g.ty = try wr.readGlobalType(&sr);
                    g.init_expr = try wi.readExprSlice(&sr);
                }
            },
            0x07 => { // Export
                mod.exports = try a.alloc(wr.ExportDef, try sr.readCount());
                for (mod.exports) |*e| {
                    e.name = try sr.readName();
                    e.kind = std.enums.fromInt(wr.ExportKind, try sr.readByte()) orelse return error.InvalidExportKind;
                    e.index = try sr.readU32();
                }
            },
            0x08 => { // Start
                mod.start_func = try sr.readU32();
            },
            0x09 => { // Element
                mod.elems = try a.alloc(wr.ElemSeg, try sr.readCount());
                for (mod.elems) |*el| el.* = try parseElemSeg(a, &sr);
            },
            0x0C => { // DataCount
                mod.data_count = try sr.readU32();
            },
            0x0A => { // Code
                const count = try sr.readCount();
                if (count != mod.func_type_indices.len) return error.SectionLengthMismatch;
                mod.bodies = try a.alloc(wr.FuncBody, count);
                for (mod.bodies) |*b| b.* = try parseFuncBody(&sr);
            },
            0x0B => { // Data
                mod.datas = try a.alloc(wr.DataSeg, try sr.readCount());
                for (mod.datas) |*d| d.* = try parseDataSeg(&sr);
            },
            else => return error.InvalidSectionId,
        }
        if (sr.remaining() != 0) return error.SectionLengthMismatch;
    }

    if (mod.bodies.len != mod.func_type_indices.len) return error.SectionLengthMismatch;
    if (mod.data_count) |dc| if (dc != mod.datas.len) return error.SectionLengthMismatch;
    if (mod.start_func) |sf| if (sf >= mod.totalFuncs()) return error.InvalidIndex;
    for (mod.exports) |e| {
        const limit: u32 = switch (e.kind) {
            .func => mod.totalFuncs(),
            .table => mod.num_imported_tables + @as(u32, @intCast(mod.tables.len)),
            .memory => mod.num_imported_mems + @as(u32, @intCast(mod.memories.len)),
            .global => mod.totalGlobals(),
        };
        if (e.index >= limit) return error.InvalidIndex;
    }

    mod.customs = try a.dupe(wr.CustomSec, customs.items);
    mod.arena = arena.state;
    return mod;
}
