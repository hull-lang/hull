//! Pure Layer 1 Wasm 2.0 + SIMD128 binary reader, LEB128 codec, and module AST.
//! ZERO external dependencies, ZERO `hull_sys`.

const std = @import("std");

pub const ShakeError = error{
    InvalidWasmMagic,
    UnsupportedWasmVersion,
    UnexpectedEof,
    InvalidLeb128,
    InvalidSectionId,
    SectionLengthMismatch,
    InvalidValType,
    InvalidFuncType,
    InvalidLimits,
    InvalidImportKind,
    InvalidExportKind,
    InvalidName,
    InvalidIndex,
    InvalidElemFlags,
    InvalidDataFlags,
    UnsupportedOpcode,
    UnknownKeepExport,
    OutOfMemory,
};

pub const ValType = enum(u8) {
    i32 = 0x7F,
    i64 = 0x7E,
    f32 = 0x7D,
    f64 = 0x7C,
    v128 = 0x7B,
    funcref = 0x70,
    externref = 0x6F,

    pub fn fromByte(b: u8) ShakeError!ValType {
        return switch (b) {
            0x7F => .i32,
            0x7E => .i64,
            0x7D => .f32,
            0x7C => .f64,
            0x7B => .v128,
            0x70 => .funcref,
            0x6F => .externref,
            else => error.InvalidValType,
        };
    }
};

pub const Limits = struct {
    min: u32,
    max: ?u32,
};

pub const FuncType = struct {
    params: []ValType,
    results: []ValType,
};

pub const TableType = struct {
    elem_type: ValType,
    limits: Limits,
};

pub const GlobalType = struct {
    val_type: ValType,
    mutable: bool,
};

pub const ImportDesc = union(enum) {
    func: u32, // typeidx
    table: TableType,
    memory: Limits,
    global: GlobalType,
};

pub const ImportDef = struct {
    module: []const u8,
    name: []const u8,
    desc: ImportDesc,
};

pub const GlobalDef = struct {
    ty: GlobalType,
    init_expr: []const u8, // includes trailing 0x0B
};

pub const ExportKind = enum(u8) {
    func = 0x00,
    table = 0x01,
    memory = 0x02,
    global = 0x03,
};

pub const ExportDef = struct {
    name: []const u8,
    kind: ExportKind,
    index: u32,
};

pub const ElemItems = union(enum) {
    func_indices: []u32,
    exprs: [][]const u8, // each includes trailing 0x0B
};

pub const ElemSeg = struct {
    flags: u32,
    table_idx: u32, // valid for active segments (flags 0,2,4,6)
    offset_expr: ?[]const u8, // valid for active segments (includes trailing 0x0B)
    elem_type_byte: ?u8, // elemkind (0x00) for flags 1,2,3 or reftype for flags 5,6,7
    items: ElemItems,
};

pub const DataSeg = struct {
    flags: u32,
    mem_idx: u32, // valid for active segments (flags 0,2)
    offset_expr: ?[]const u8, // includes trailing 0x0B
    payload: []const u8,
};

pub const FuncBody = struct {
    locals_raw: []const u8, // local decl count + (count, valtype)* bytes
    expr_raw: []const u8, // instruction bytes including final 0x0B
};

pub const CustomSec = struct {
    name: []const u8,
    raw_payload: []const u8,
    /// Placement rank of the preceding non-custom section (0 = before first section).
    after_rank: u8,
};

pub const ParsedModule = struct {
    arena: std.heap.ArenaAllocator.State = .init,
    types: []FuncType = &.{},
    imports: []ImportDef = &.{},
    num_imported_funcs: u32 = 0,
    num_imported_tables: u32 = 0,
    num_imported_mems: u32 = 0,
    num_imported_globals: u32 = 0,
    func_type_indices: []u32 = &.{},
    tables: []TableType = &.{},
    memories: []Limits = &.{},
    globals: []GlobalDef = &.{},
    exports: []ExportDef = &.{},
    start_func: ?u32 = null,
    elems: []ElemSeg = &.{},
    data_count: ?u32 = null,
    bodies: []FuncBody = &.{},
    datas: []DataSeg = &.{},
    customs: []CustomSec = &.{},

    pub fn deinit(self: *ParsedModule, gpa: std.mem.Allocator) void {
        self.arena.promote(gpa).deinit();
        self.* = undefined;
    }

    pub fn totalFuncs(self: *const ParsedModule) u32 {
        return self.num_imported_funcs + @as(u32, @intCast(self.func_type_indices.len));
    }

    pub fn totalGlobals(self: *const ParsedModule) u32 {
        return self.num_imported_globals + @as(u32, @intCast(self.globals.len));
    }

    pub fn funcTypeIndex(self: *const ParsedModule, func_idx: u32) ShakeError!u32 {
        if (func_idx < self.num_imported_funcs) {
            var fi: u32 = 0;
            for (self.imports) |imp| {
                if (imp.desc == .func) {
                    if (fi == func_idx) return imp.desc.func;
                    fi += 1;
                }
            }
            return error.InvalidIndex;
        }
        const def = func_idx - self.num_imported_funcs;
        if (def >= self.func_type_indices.len) return error.InvalidIndex;
        return self.func_type_indices[def];
    }
};

pub const Reader = struct {
    data: []const u8,
    pos: usize = 0,

    pub fn remaining(self: *const Reader) usize {
        return self.data.len - self.pos;
    }

    pub fn readByte(self: *Reader) ShakeError!u8 {
        if (self.pos >= self.data.len) return error.UnexpectedEof;
        const b = self.data[self.pos];
        self.pos += 1;
        return b;
    }

    pub fn readBytes(self: *Reader, n: usize) ShakeError![]const u8 {
        if (n > self.remaining()) return error.UnexpectedEof;
        const s = self.data[self.pos .. self.pos + n];
        self.pos += n;
        return s;
    }

    pub fn readU32(self: *Reader) ShakeError!u32 {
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

    pub fn readI32(self: *Reader) ShakeError!i32 {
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

    pub fn readI64(self: *Reader) ShakeError!i64 {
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

    /// Reads a signed 33-bit LEB128 used for Wasm blocktype type indices.
    pub fn readS33(self: *Reader) ShakeError!i64 {
        var result: i64 = 0;
        var shift: u7 = 0;
        var count: u8 = 0;
        while (count < 5) : (count += 1) {
            const b = try self.readByte();
            if (count == 4) {
                if ((b & 0x80) != 0) return error.InvalidLeb128;
                const sign = (b & 0x10) != 0;
                const upper = b & 0x70;
                if (sign and upper != 0x70) return error.InvalidLeb128;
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

    pub fn readCount(self: *Reader) ShakeError!u32 {
        const n = try self.readU32();
        if (n > self.remaining()) return error.UnexpectedEof;
        return n;
    }

    pub fn readName(self: *Reader) ShakeError![]const u8 {
        const len = try self.readU32();
        const bytes = try self.readBytes(len);
        if (!std.unicode.utf8ValidateSlice(bytes)) return error.InvalidName;
        return bytes;
    }
};

pub fn writeU32(gpa: std.mem.Allocator, out: *std.ArrayList(u8), value: u32) !void {
    var v = value;
    while (true) {
        var b: u8 = @truncate(v & 0x7F);
        v >>= 7;
        if (v != 0) b |= 0x80;
        try out.append(gpa, b);
        if (v == 0) break;
    }
}

pub fn writeS33(gpa: std.mem.Allocator, out: *std.ArrayList(u8), value: i64) !void {
    var v = value;
    while (true) {
        var b: u8 = @truncate(@as(u64, @bitCast(v)) & 0x7F);
        v >>= 7;
        const done = (v == 0 and (b & 0x40) == 0) or (v == -1 and (b & 0x40) != 0);
        if (!done) b |= 0x80;
        try out.append(gpa, b);
        if (done) break;
    }
}

pub fn writeName(gpa: std.mem.Allocator, out: *std.ArrayList(u8), name: []const u8) !void {
    try writeU32(gpa, out, @intCast(name.len));
    try out.appendSlice(gpa, name);
}

pub fn writeLimits(gpa: std.mem.Allocator, out: *std.ArrayList(u8), lim: Limits) !void {
    if (lim.max) |m| {
        try out.append(gpa, 0x01);
        try writeU32(gpa, out, lim.min);
        try writeU32(gpa, out, m);
    } else {
        try out.append(gpa, 0x00);
        try writeU32(gpa, out, lim.min);
    }
}

pub fn writeSection(gpa: std.mem.Allocator, out: *std.ArrayList(u8), sec_id: u8, payload: []const u8) !void {
    try out.append(gpa, sec_id);
    try writeU32(gpa, out, @intCast(payload.len));
    try out.appendSlice(gpa, payload);
}

pub fn readLimits(r: *Reader) ShakeError!Limits {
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

pub fn readTableType(r: *Reader) ShakeError!TableType {
    const et = try ValType.fromByte(try r.readByte());
    if (et != .funcref and et != .externref) return error.InvalidValType;
    return .{ .elem_type = et, .limits = try readLimits(r) };
}

pub fn readGlobalType(r: *Reader) ShakeError!GlobalType {
    const vt = try ValType.fromByte(try r.readByte());
    const m = try r.readByte();
    if (m > 1) return error.InvalidValType;
    return .{ .val_type = vt, .mutable = m == 1 };
}

pub fn sectionRank(id: u8) ShakeError!u8 {
    return switch (id) {
        0x01...0x09 => id,
        0x0C => 10, // DataCount sits between Element (9) and Code (10)
        0x0A => 11,
        0x0B => 12,
        else => error.InvalidSectionId,
    };
}

/// Evaluates a simple `i32.const N; end` expression, returning `N` as `u32` (or null if non-constant).
pub fn evalConstI32Expr(expr: []const u8) ?u32 {
    var r: Reader = .{ .data = expr };
    const op = r.readByte() catch return null;
    if (op != 0x41) return null;
    const val = r.readI32() catch return null;
    const end_b = r.readByte() catch return null;
    if (end_b != 0x0B or r.remaining() != 0) return null;
    return @bitCast(val);
}
