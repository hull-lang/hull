//! Complete Wasm 2.0 + SIMD128 instruction decoder, dependency collector, and index rewriter.
//! Pure Layer 1: ZERO external dependencies, ZERO `hull_sys`.

const std = @import("std");
const wr = @import("wasm_read.zig");

const Reader = wr.Reader;
const ShakeError = wr.ShakeError;

pub const ExprDeps = struct {
    calls: std.ArrayList(u32) = .empty,
    ref_funcs: std.ArrayList(u32) = .empty,
    globals: std.ArrayList(u32) = .empty,
    types: std.ArrayList(u32) = .empty,
    indirect_tables: std.ArrayList(u32) = .empty,
    table_ops: std.ArrayList(u32) = .empty,
    elem_ops: std.ArrayList(u32) = .empty,

    pub fn deinit(self: *ExprDeps, gpa: std.mem.Allocator) void {
        self.calls.deinit(gpa);
        self.ref_funcs.deinit(gpa);
        self.globals.deinit(gpa);
        self.types.deinit(gpa);
        self.indirect_tables.deinit(gpa);
        self.table_ops.deinit(gpa);
        self.elem_ops.deinit(gpa);
    }
};

pub const IndexMaps = struct {
    type_map: []const ?u32,
    func_map: []const ?u32,
    global_map: []const ?u32,
};

fn isSimpleBlockValType(b: u8) bool {
    return b == 0x40 or b == 0x7F or b == 0x7E or b == 0x7D or b == 0x7C or b == 0x7B or b == 0x70 or b == 0x6F;
}

/// Scans an expression starting at `r.pos` through its matching top-level `0x0B` (`end`),
/// returning the exact slice (including the terminating `0x0B`).
pub fn readExprSlice(r: *Reader) ShakeError![]const u8 {
    const start = r.pos;
    var depth: u32 = 1;
    while (depth > 0) {
        const op = try r.readByte();
        try stepInstruction(null, null, r, op, &depth, null, null);
    }
    return r.data[start..r.pos];
}

/// Walks an expression (including trailing `0x0B`) and appends all referenced indices to `deps`.
pub fn scanExprDeps(gpa: std.mem.Allocator, expr: []const u8, deps: *ExprDeps) ShakeError!void {
    var r: Reader = .{ .data = expr };
    var depth: u32 = 1;
    while (depth > 0) {
        const op = try r.readByte();
        try stepInstruction(gpa, deps, &r, op, &depth, null, null);
    }
    if (r.remaining() != 0) return error.SectionLengthMismatch;
}

/// Rewrites an expression (including trailing `0x0B`) into `out`, remapping type, func, and global indices.
pub fn rewriteExpr(
    gpa: std.mem.Allocator,
    expr: []const u8,
    maps: IndexMaps,
    out: *std.ArrayList(u8),
) ShakeError!void {
    var r: Reader = .{ .data = expr };
    var depth: u32 = 1;
    while (depth > 0) {
        const op = try r.readByte();
        try stepInstruction(gpa, null, &r, op, &depth, maps, out);
    }
    if (r.remaining() != 0) return error.SectionLengthMismatch;
}

fn mapIdx(table: []const ?u32, old: u32) ShakeError!u32 {
    if (old >= table.len) return error.InvalidIndex;
    return table[old] orelse error.InvalidIndex;
}

fn copyRawRange(gpa: ?std.mem.Allocator, out: ?*std.ArrayList(u8), data: []const u8, start: usize, end: usize) ShakeError!void {
    if (out) |o| {
        try o.appendSlice(gpa.?, data[start..end]);
    }
}

fn stepInstruction(
    gpa: ?std.mem.Allocator,
    deps: ?*ExprDeps,
    r: *Reader,
    op: u8,
    depth: *u32,
    maps: ?IndexMaps,
    out: ?*std.ArrayList(u8),
) ShakeError!void {
    const op_start = r.pos - 1;
    switch (op) {
        0x00, 0x01, 0x05, 0x0F, 0x1A, 0x1B, 0xD1 => {
            try copyRawRange(gpa, out, r.data, op_start, r.pos);
        },
        0x0B => {
            depth.* -= 1;
            try copyRawRange(gpa, out, r.data, op_start, r.pos);
        },
        0x02, 0x03, 0x04 => {
            depth.* += 1;
            if (r.remaining() == 0) return error.UnexpectedEof;
            if (isSimpleBlockValType(r.data[r.pos])) {
                _ = try r.readByte();
                try copyRawRange(gpa, out, r.data, op_start, r.pos);
            } else {
                const raw_s33 = try r.readS33();
                if (raw_s33 < 0 or raw_s33 > std.math.maxInt(u32)) return error.InvalidIndex;
                const tidx: u32 = @intCast(raw_s33);
                if (deps) |d| try d.types.append(gpa.?, tidx);
                if (out) |o| {
                    try o.append(gpa.?, op);
                    const mapped = try mapIdx(maps.?.type_map, tidx);
                    try wr.writeS33(gpa.?, o, @intCast(mapped));
                }
            }
        },
        0x0C, 0x0D => {
            _ = try r.readU32();
            try copyRawRange(gpa, out, r.data, op_start, r.pos);
        },
        0x0E => { // br_table
            const n = try r.readCount();
            for (0..n) |_| _ = try r.readU32();
            _ = try r.readU32();
            try copyRawRange(gpa, out, r.data, op_start, r.pos);
        },
        0x10 => { // call funcidx
            const fidx = try r.readU32();
            if (deps) |d| try d.calls.append(gpa.?, fidx);
            if (out) |o| {
                try o.append(gpa.?, op);
                try wr.writeU32(gpa.?, o, try mapIdx(maps.?.func_map, fidx));
            }
        },
        0x11 => { // call_indirect typeidx tableidx
            const tidx = try r.readU32();
            const tbl_idx = try r.readU32();
            if (deps) |d| {
                try d.types.append(gpa.?, tidx);
                try d.indirect_tables.append(gpa.?, tbl_idx);
            }
            if (out) |o| {
                try o.append(gpa.?, op);
                try wr.writeU32(gpa.?, o, try mapIdx(maps.?.type_map, tidx));
                try wr.writeU32(gpa.?, o, tbl_idx);
            }
        },
        0x1C => { // select t*
            const n = try r.readCount();
            for (0..n) |_| _ = try wr.ValType.fromByte(try r.readByte());
            try copyRawRange(gpa, out, r.data, op_start, r.pos);
        },
        0x20, 0x21, 0x22 => { // local.get/set/tee
            _ = try r.readU32();
            try copyRawRange(gpa, out, r.data, op_start, r.pos);
        },
        0x23, 0x24 => { // global.get/set
            const gidx = try r.readU32();
            if (deps) |d| try d.globals.append(gpa.?, gidx);
            if (out) |o| {
                try o.append(gpa.?, op);
                try wr.writeU32(gpa.?, o, try mapIdx(maps.?.global_map, gidx));
            }
        },
        0x25, 0x26 => { // table.get/set
            const tbl_idx = try r.readU32();
            if (deps) |d| try d.table_ops.append(gpa.?, tbl_idx);
            try copyRawRange(gpa, out, r.data, op_start, r.pos);
        },
        0x28...0x3E => { // memory load/store: align, offset
            _ = try r.readU32();
            _ = try r.readU32();
            try copyRawRange(gpa, out, r.data, op_start, r.pos);
        },
        0x3F, 0x40 => { // memory.size / memory.grow
            _ = try r.readU32();
            try copyRawRange(gpa, out, r.data, op_start, r.pos);
        },
        0x41 => {
            _ = try r.readI32();
            try copyRawRange(gpa, out, r.data, op_start, r.pos);
        },
        0x42 => {
            _ = try r.readI64();
            try copyRawRange(gpa, out, r.data, op_start, r.pos);
        },
        0x43 => {
            _ = try r.readBytes(4);
            try copyRawRange(gpa, out, r.data, op_start, r.pos);
        },
        0x44 => {
            _ = try r.readBytes(8);
            try copyRawRange(gpa, out, r.data, op_start, r.pos);
        },
        0x45...0xC4 => {
            try copyRawRange(gpa, out, r.data, op_start, r.pos);
        },
        0xD0 => { // ref.null ht
            const rt = try wr.ValType.fromByte(try r.readByte());
            if (rt != .funcref and rt != .externref) return error.InvalidValType;
            try copyRawRange(gpa, out, r.data, op_start, r.pos);
        },
        0xD2 => { // ref.func funcidx
            const fidx = try r.readU32();
            if (deps) |d| try d.ref_funcs.append(gpa.?, fidx);
            if (out) |o| {
                try o.append(gpa.?, op);
                try wr.writeU32(gpa.?, o, try mapIdx(maps.?.func_map, fidx));
            }
        },
        0xFC => try stepPrefixedFc(gpa, deps, r, op_start, out),
        0xFD => try stepPrefixedFd(gpa, r, op_start, out),
        else => return error.UnsupportedOpcode,
    }
}

fn stepPrefixedFc(
    gpa: ?std.mem.Allocator,
    deps: ?*ExprDeps,
    r: *Reader,
    op_start: usize,
    out: ?*std.ArrayList(u8),
) ShakeError!void {
    const sub = try r.readU32();
    switch (sub) {
        0...7 => {}, // saturating float-to-int truncations
        8 => { // memory.init dataidx memidx
            _ = try r.readU32();
            _ = try r.readByte();
        },
        9 => { // data.drop dataidx
            _ = try r.readU32();
        },
        10 => { // memory.copy dst src
            _ = try r.readByte();
            _ = try r.readByte();
        },
        11 => { // memory.fill memidx
            _ = try r.readByte();
        },
        12 => { // table.init elemidx tableidx
            const eidx = try r.readU32();
            const tidx = try r.readU32();
            if (deps) |d| {
                try d.elem_ops.append(gpa.?, eidx);
                try d.table_ops.append(gpa.?, tidx);
            }
        },
        13 => { // elem.drop elemidx
            const eidx = try r.readU32();
            if (deps) |d| try d.elem_ops.append(gpa.?, eidx);
        },
        14 => { // table.copy dst src
            const dst = try r.readU32();
            const src = try r.readU32();
            if (deps) |d| {
                try d.table_ops.append(gpa.?, dst);
                try d.table_ops.append(gpa.?, src);
            }
        },
        15, 16, 17 => { // table.grow/size/fill
            const tidx = try r.readU32();
            if (deps) |d| try d.table_ops.append(gpa.?, tidx);
        },
        else => return error.UnsupportedOpcode,
    }
    try copyRawRange(gpa, out, r.data, op_start, r.pos);
}

fn stepPrefixedFd(
    gpa: ?std.mem.Allocator,
    r: *Reader,
    op_start: usize,
    out: ?*std.ArrayList(u8),
) ShakeError!void {
    const sub = try r.readU32();
    switch (sub) {
        0...11, 92, 93 => { // v128.load*/store* memarg
            _ = try r.readU32();
            _ = try r.readU32();
        },
        12, 13 => { // v128.const / i8x16.shuffle (16 bytes)
            _ = try r.readBytes(16);
        },
        21...34 => { // extract_lane / replace_lane (1 byte laneidx)
            _ = try r.readByte();
        },
        84...91 => { // v128.load*_lane / v128.store*_lane (memarg + 1 byte laneidx)
            _ = try r.readU32();
            _ = try r.readU32();
            _ = try r.readByte();
        },
        14...20, 35...83, 94...255 => {}, // all remaining standard SIMD128 vector ops have zero immediates
        else => return error.UnsupportedOpcode,
    }
    try copyRawRange(gpa, out, r.data, op_start, r.pos);
}
