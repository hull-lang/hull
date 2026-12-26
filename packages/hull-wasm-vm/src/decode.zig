//! Pure Layer 1 WebAssembly 2.0 binary module & section parser.
//! Parses magic/version and sections (`type`, `import`, `function`, `memory`,
//! `global`, `export`, `code`, `data`; safely skips `custom`/`table`/`elem`/`data_count`).

const std = @import("std");
const ir = @import("ir.zig");
const decode_body = @import("decode_body.zig");
const decode_names = @import("decode_names.zig");
const lower = @import("lower.zig");

const VmError = ir.VmError;

pub const Reader = struct {
    data: []const u8,
    pos: usize = 0,

    pub fn remaining(self: *const Reader) usize {
        return self.data.len - self.pos;
    }

    pub fn readByte(self: *Reader) VmError!u8 {
        if (self.pos >= self.data.len) return error.UnexpectedEof;
        const b = self.data[self.pos];
        self.pos += 1;
        return b;
    }

    pub fn readBytes(self: *Reader, n: usize) VmError![]const u8 {
        if (n > self.remaining()) return error.UnexpectedEof;
        const slice = self.data[self.pos .. self.pos + n];
        self.pos += n;
        return slice;
    }

    pub fn readU32(self: *Reader) VmError!u32 {
        var result: u32 = 0;
        var shift: u6 = 0;
        var count: u8 = 0;
        while (count < 5) : (count += 1) {
            const b = try self.readByte();
            if (count == 4 and (b & 0xF0) != 0) return error.InvalidLeb128;
            result |= @as(u32, b & 0x7F) << @intCast(shift);
            if ((b & 0x80) == 0) return result;
            shift += 7;
        }
        return error.InvalidLeb128;
    }

    pub fn readI32(self: *Reader) VmError!i32 {
        var result: i32 = 0;
        var shift: u6 = 0;
        var count: u8 = 0;
        while (count < 5) : (count += 1) {
            const b = try self.readByte();
            if (count == 4) {
                const upper = b & 0x78;
                const sign = (b & 0x08) != 0;
                if ((b & 0x80) != 0) return error.InvalidLeb128;
                if (sign and upper != 0x78) return error.InvalidLeb128;
                if (!sign and upper != 0x00) return error.InvalidLeb128;
            }
            const chunk: u32 = @as(u32, b & 0x7F) << @intCast(shift);
            result |= @bitCast(chunk);
            shift += 7;
            if ((b & 0x80) == 0) {
                if (shift < 32 and (b & 0x40) != 0) {
                    const mask: u32 = (~@as(u32, 0)) << @intCast(shift);
                    result |= @bitCast(mask);
                }
                return result;
            }
        }
        return error.InvalidLeb128;
    }

    pub fn readI64(self: *Reader) VmError!i64 {
        var result: i64 = 0;
        var shift: u7 = 0;
        var count: u8 = 0;
        while (count < 10) : (count += 1) {
            const b = try self.readByte();
            if (count == 9) {
                if ((b & 0x80) != 0) return error.InvalidLeb128;
                const sign = (b & 0x01) != 0;
                const upper = b & 0x7E;
                if (sign and upper != 0x7E) return error.InvalidLeb128;
                if (!sign and upper != 0x00) return error.InvalidLeb128;
            }
            const chunk: u64 = @as(u64, b & 0x7F) << @intCast(shift);
            result |= @bitCast(chunk);
            shift += 7;
            if ((b & 0x80) == 0) {
                if (shift < 64 and (b & 0x40) != 0) {
                    const mask: u64 = (~@as(u64, 0)) << @intCast(shift);
                    result |= @bitCast(mask);
                }
                return result;
            }
        }
        return error.InvalidLeb128;
    }

    pub fn readF32Bits(self: *Reader) VmError!u32 {
        const bs = try self.readBytes(4);
        return std.mem.readInt(u32, bs[0..4], .little);
    }

    pub fn readF64Bits(self: *Reader) VmError!u64 {
        const bs = try self.readBytes(8);
        return std.mem.readInt(u64, bs[0..8], .little);
    }

    pub fn readName(self: *Reader) VmError![]const u8 {
        const len = try self.readU32();
        const name = try self.readBytes(len);
        if (!std.unicode.utf8ValidateSlice(name)) return error.InvalidName;
        return name;
    }
};

fn readLimits(r: *Reader) VmError!struct { min: u32, max: ?u32 } {
    const flags = try r.readByte();
    const min = try r.readU32();
    return switch (flags) {
        0x00 => .{ .min = min, .max = null },
        0x01 => blk: {
            const max = try r.readU32();
            if (max < min) return error.InvalidLimits;
            break :blk .{ .min = min, .max = max };
        },
        else => error.InvalidLimits,
    };
}

fn readConstExpr(r: *Reader, expected: ir.ValType) VmError![16]u8 {
    const op = try r.readByte();
    const want: u8 = switch (expected) {
        .i32 => 0x41,
        .i64 => 0x42,
        .f32 => 0x43,
        .f64 => 0x44,
        .v128 => 0xFD,
    };
    if (op != want) return error.InvalidInitExpr;
    var bytes: [16]u8 = .{0} ** 16;
    switch (expected) {
        .i32 => std.mem.writeInt(i32, bytes[0..4], try r.readI32(), .little),
        .i64 => std.mem.writeInt(i64, bytes[0..8], try r.readI64(), .little),
        .f32 => std.mem.writeInt(u32, bytes[0..4], try r.readF32Bits(), .little),
        .f64 => std.mem.writeInt(u64, bytes[0..8], try r.readF64Bits(), .little),
        .v128 => {
            if (try r.readU32() != 0x0C) return error.InvalidInitExpr;
            bytes = (try r.readBytes(16))[0..16].*;
        },
    }
    if ((try r.readByte()) != 0x0B) return error.InvalidInitExpr;
    return bytes;
}

/// Reads a vector length. Every element takes at least one byte, so a count beyond
/// the remaining input is malformed and must not size an allocation.
fn readCount(r: *Reader) VmError!u32 {
    const n = try r.readU32();
    if (n > r.remaining()) return error.UnexpectedEof;
    return n;
}

fn readValTypes(a: std.mem.Allocator, r: *Reader) VmError![]ir.ValType {
    const out = try a.alloc(ir.ValType, try readCount(r));
    for (out) |*t| t.* = try ir.ValType.fromByte(try r.readByte());
    return out;
}

/// Position of a non-custom section in the mandatory order (`data_count` sits
/// between `element` and `code`). Unsupported ids are rejected.
fn sectionRank(id: u8) VmError!u8 {
    return switch (id) {
        0x01...0x07 => id,
        0x09 => 8,
        0x0C => 9,
        0x0A => 10,
        0x0B => 11,
        else => error.InvalidSectionId,
    };
}

pub fn decodeModule(gpa: std.mem.Allocator, wasm_bytes: []const u8) VmError!ir.Module {
    var r: Reader = .{ .data = wasm_bytes };
    const hdr = try r.readBytes(8);
    if (!std.mem.eql(u8, hdr[0..4], &.{ 0x00, 0x61, 0x73, 0x6D })) return error.InvalidWasmMagic;
    if (!std.mem.eql(u8, hdr[4..8], &.{ 0x01, 0x00, 0x00, 0x00 })) return error.UnsupportedWasmVersion;

    var arena = std.heap.ArenaAllocator.init(gpa);
    errdefer arena.deinit();
    const a = arena.allocator();
    var mod: ir.Module = .{};
    var func_types: []u32 = &.{};
    var raw_names: std.ArrayList(decode_names.NameEntry) = .empty;
    defer raw_names.deinit(gpa);
    var table0_is_funcref = false;
    var table0_min: u32 = 0;

    var last_rank: u8 = 0;
    while (r.remaining() > 0) {
        const sec_id = try r.readByte();
        const sec_len = try r.readU32();
        var sr: Reader = .{ .data = try r.readBytes(sec_len) };
        if (sec_id == 0x00) { decode_names.tryDecodeNameSection(gpa, a, &sr, &raw_names); continue; }
        const rank = try sectionRank(sec_id);
        if (rank <= last_rank) return error.InvalidSectionId;
        last_rank = rank;

        switch (sec_id) {
            0x0C => continue, // data_count
            0x04 => { // table section: support table 0 funcref table for call_indirect
                const count = try readCount(&sr);
                for (0..count) |ti| {
                    const elem_ty = try sr.readByte();
                    const lim = try readLimits(&sr);
                    if (ti == 0) {
                        table0_min = lim.min;
                        if (elem_ty == 0x70) {
                            table0_is_funcref = true;
                            if (lim.min > 65536) {
                                mod.table_unsupported = true;
                            } else {
                                const entries = try a.alloc(?u32, lim.min);
                                @memset(entries, null);
                                mod.table_entries = entries;
                            }
                        }
                    }
                }
            },
            0x09 => try decodeElemSection(&sr, &mod, table0_is_funcref, table0_min),
            0x01 => {
                mod.types = try a.alloc(ir.FuncType, try readCount(&sr));
                for (mod.types) |*t| {
                    if ((try sr.readByte()) != 0x60) return error.InvalidFuncType;
                    t.params = try readValTypes(a, &sr);
                    t.results = try readValTypes(a, &sr);
                }
            },
            0x02 => { // only a memory import is supported in the pure Layer 1 VM
                for (0..try sr.readU32()) |_| {
                    _ = try sr.readName();
                    _ = try sr.readName();
                    if ((try sr.readByte()) != 0x02 or mod.has_memory) return error.UnsupportedImport;
                    try readMemoryType(&sr, &mod);
                }
            },
            0x03 => {
                func_types = try a.alloc(u32, try readCount(&sr));
                for (func_types) |*ti| {
                    ti.* = try sr.readU32();
                    if (ti.* >= mod.types.len) return error.InvalidTypeIndex;
                }
            },
            0x05 => {
                const count = try sr.readU32();
                if (count > 1 or (count == 1 and mod.has_memory)) return error.InvalidMemoryIndex;
                if (count == 1) try readMemoryType(&sr, &mod);
            },
            0x06 => {
                mod.globals = try a.alloc(ir.GlobalDef, try readCount(&sr));
                for (mod.globals) |*g| {
                    g.val_type = try ir.ValType.fromByte(try sr.readByte());
                    const mut_byte = try sr.readByte();
                    if (mut_byte > 1) return error.InvalidValType;
                    g.mutable = mut_byte == 1;
                    g.init = try readConstExpr(&sr, g.val_type);
                }
            },
            0x07 => {
                mod.exports = try a.alloc(ir.Export, try readCount(&sr));
                for (mod.exports) |*e| {
                    e.name = try a.dupe(u8, try sr.readName());
                    e.kind = std.enums.fromInt(ir.ExportKind, try sr.readByte()) orelse return error.InvalidExportKind;
                    e.index = try sr.readU32();
                }
            },
            0x0A => try decodeCode(gpa, a, &sr, &mod, func_types),
            0x0B => {
                const segs = try a.alloc(ir.DataSeg, try readCount(&sr));
                var active: usize = 0;
                for (segs) |_| {
                    const mode = try sr.readU32();
                    if (mode > 1) return error.InvalidInitExpr;
                    const offset = if (mode == 0) try readConstExpr(&sr, .i32) else null;
                    const payload = try sr.readBytes(try sr.readU32());
                    const at = offset orelse continue; // passive segments are never applied
                    segs[active] = .{ .offset = std.mem.readInt(u32, at[0..4], .little), .bytes = try a.dupe(u8, payload) };
                    active += 1;
                }
                mod.data_segs = segs[0..active];
            },
            else => unreachable,
        }
        if (sr.remaining() != 0) return error.SectionLengthMismatch;
    }

    if (mod.funcs.len != func_types.len) return error.SectionLengthMismatch;
    for (mod.table_entries) |opt_fi| if (opt_fi) |fi| if (fi >= mod.funcs.len) return error.InvalidFunctionIndex;
    for (mod.exports) |e| switch (e.kind) {
        .func => if (e.index >= mod.funcs.len) return error.InvalidFunctionIndex,
        .memory => if (e.index != 0 or !mod.has_memory) return error.InvalidMemoryIndex,
        .global => if (e.index >= mod.globals.len) return error.InvalidGlobalIndex,
        .table => {}, // tables are skipped, never used
    };
    mod.func_names = try decode_names.buildFuncNameTable(a, raw_names.items, mod.funcs.len);
    mod.arena = arena.state;
    return mod;
}

fn skipConstExprToEnd(r: *Reader) VmError!void {
    while (true) {
        const op = try r.readByte();
        switch (op) {
            0x0B => return,
            0x41 => _ = try r.readI32(),
            0x42 => _ = try r.readI64(),
            0x43 => _ = try r.readBytes(4),
            0x44 => _ = try r.readBytes(8),
            0x23, 0xD2 => _ = try r.readU32(),
            0xD0 => _ = try r.readByte(),
            0xFD => {
                if (try r.readU32() != 0x0C) return error.InvalidInitExpr;
                _ = try r.readBytes(16);
            },
            0x6A, 0x6B, 0x6C, 0x7C, 0x7D, 0x7E => {}, // extended-const add/sub/mul
            else => return error.InvalidInitExpr,
        }
    }
}

fn readOptionalI32Offset(r: *Reader) VmError!?u32 {
    const start = r.pos;
    if (readConstExpr(r, .i32)) |bytes| {
        return std.mem.readInt(u32, bytes[0..4], .little);
    } else |_| {
        r.pos = start;
        try skipConstExprToEnd(r);
        return null;
    }
}

fn decodeElemRefExpr(r: *Reader) VmError!union(enum) { func: u32, null_ref: void, unsupported: void } {
    const op = try r.readByte();
    if (op == 0xD2) {
        const fi = try r.readU32();
        if ((try r.readByte()) == 0x0B) return .{ .func = fi };
        return error.InvalidInitExpr;
    }
    if (op == 0xD0) {
        _ = try r.readByte();
        if ((try r.readByte()) == 0x0B) return .{ .null_ref = {} };
        return error.InvalidInitExpr;
    }
    r.pos -= 1;
    try skipConstExprToEnd(r);
    return .{ .unsupported = {} };
}

fn decodeElemSection(sr: *Reader, mod: *ir.Module, table0_is_funcref: bool, table0_min: u32) VmError!void {
    const count = try readCount(sr);
    for (0..count) |_| {
        const flags = try sr.readU32();
        if (flags > 7) return error.InvalidInitExpr;
        const is_active = flags == 0 or flags == 2 or flags == 4 or flags == 6;
        const tbl_idx: u32 = if (flags == 2 or flags == 6) try sr.readU32() else 0;
        const opt_offset: ?u32 = if (is_active) try readOptionalI32Offset(sr) else null;
        if (flags == 1 or flags == 2 or flags == 3 or flags == 5 or flags == 6 or flags == 7) {
            _ = try sr.readByte(); // elemkind or reftype
        }
        const n = try readCount(sr);
        if (flags <= 3) {
            for (0..n) |i| {
                const fidx = try sr.readU32();
                if (is_active and tbl_idx == 0) {
                    const off = opt_offset orelse {
                        mod.table_unsupported = true;
                        continue;
                    };
                    if (mod.table_unsupported) continue;
                    const slot = std.math.add(usize, off, i) catch {
                        mod.table_oob = true;
                        continue;
                    };
                    if (slot >= table0_min) {
                        mod.table_oob = true;
                    } else if (table0_is_funcref) {
                        mod.table_entries[slot] = fidx;
                    }
                }
            }
        } else {
            for (0..n) |i| {
                const item = try decodeElemRefExpr(sr);
                if (is_active and tbl_idx == 0) {
                    const off = opt_offset orelse {
                        mod.table_unsupported = true;
                        continue;
                    };
                    if (mod.table_unsupported) continue;
                    const slot = std.math.add(usize, off, i) catch {
                        mod.table_oob = true;
                        continue;
                    };
                    if (slot >= table0_min) {
                        mod.table_oob = true;
                    } else if (table0_is_funcref) switch (item) {
                        .func => |fi| mod.table_entries[slot] = fi,
                        .null_ref => mod.table_entries[slot] = null,
                        .unsupported => mod.table_unsupported = true,
                    };
                }
            }
        }
    }
}

fn readMemoryType(r: *Reader, mod: *ir.Module) VmError!void {
    const lim = try readLimits(r);
    mod.has_memory = true;
    mod.memory_min_pages = lim.min;
    mod.memory_max_pages = lim.max;
}

fn decodeCode(gpa: std.mem.Allocator, arena: std.mem.Allocator, r: *Reader, mod: *ir.Module, func_types: []const u32) VmError!void {
    if (try r.readU32() != func_types.len) return error.SectionLengthMismatch;
    var lw: lower.Lower = .{ .gpa = gpa, .env = .{
        .types = mod.types,
        .func_types = func_types,
        .globals = mod.globals,
        .has_memory = mod.has_memory,
        .min_memory_bytes = @as(u64, mod.memory_min_pages) * ir.page_size,
        .table_unsupported = mod.table_unsupported,
    } };
    defer lw.deinit();
    const funcs = try arena.alloc(ir.FuncDef, func_types.len);
    for (funcs, func_types) |*f, type_idx| {
        const body = try r.readBytes(try r.readU32());
        f.* = try decode_body.decodeFuncBody(&lw, arena, body, type_idx);
    }
    mod.funcs = funcs;
    mod.consts128 = try arena.dupe([16]u8, lw.consts128.items);
}
