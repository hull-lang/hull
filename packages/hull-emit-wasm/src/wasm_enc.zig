//! Pure Layer 1 WebAssembly 2.0 + SIMD128 binary section & bytecode encoder.
//! Emits spec-valid `.wasm` binary bytecode directly from Zig with ZERO
//! external dependencies, ZERO LLVM/clang/binaryen, and ZERO `slab_sys`.

const std = @import("std");

pub const WASM_MAGIC_VERSION = [8]u8{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 };

pub const ValType = enum(u8) { i32 = 0x7F, i64 = 0x7E, f32 = 0x7D, f64 = 0x7C, v128 = 0x7B };
pub const BlockType = enum(u8) { void = 0x40, i32 = 0x7F, i64 = 0x7E, f32 = 0x7D, f64 = 0x7C, v128 = 0x7B };
pub const ExportKind = enum(u8) { func = 0x00, memory = 0x02 };
pub const SectionId = enum(u8) {
    type_sec = 0x01,
    import_sec = 0x02,
    function_sec = 0x03,
    memory_sec = 0x05,
    global_sec = 0x06,
    export_sec = 0x07,
    code_sec = 0x0A,
};

pub const LocalGroup = struct { count: u32, val_type: ValType };
pub const FuncType = struct { params: []const ValType, results: []const ValType };

pub fn writeUleb128(gpa: std.mem.Allocator, out: *std.ArrayList(u8), val: u32) !void {
    var v = val;
    while (true) {
        var byte: u8 = @truncate(v & 0x7F);
        v >>= 7;
        if (v != 0) {
            byte |= 0x80;
            try out.append(gpa, byte);
        } else {
            try out.append(gpa, byte);
            break;
        }
    }
}

pub fn writeSleb128(gpa: std.mem.Allocator, out: *std.ArrayList(u8), val: i32) !void {
    var v = val;
    while (true) {
        const byte_raw: u8 = @truncate(@as(u32, @bitCast(v)) & 0x7F);
        v >>= 7;
        const sign_bit = (byte_raw & 0x40) != 0;
        if ((v == 0 and !sign_bit) or (v == -1 and sign_bit)) {
            try out.append(gpa, byte_raw);
            break;
        }
        try out.append(gpa, byte_raw | 0x80);
    }
}

pub fn writeSleb128_64(gpa: std.mem.Allocator, out: *std.ArrayList(u8), val: i64) !void {
    var v = val;
    while (true) {
        const byte_raw: u8 = @truncate(@as(u64, @bitCast(v)) & 0x7F);
        v >>= 7;
        const sign_bit = (byte_raw & 0x40) != 0;
        if ((v == 0 and !sign_bit) or (v == -1 and sign_bit)) {
            try out.append(gpa, byte_raw);
            break;
        }
        try out.append(gpa, byte_raw | 0x80);
    }
}

pub fn writeName(gpa: std.mem.Allocator, out: *std.ArrayList(u8), name: []const u8) !void {
    try writeUleb128(gpa, out, @intCast(name.len));
    try out.appendSlice(gpa, name);
}

pub fn writeF32(gpa: std.mem.Allocator, out: *std.ArrayList(u8), val: f32) !void {
    var bytes: [4]u8 = undefined;
    std.mem.writeInt(u32, &bytes, @bitCast(val), .little);
    try out.appendSlice(gpa, &bytes);
}

pub fn writeF64(gpa: std.mem.Allocator, out: *std.ArrayList(u8), val: f64) !void {
    var bytes: [8]u8 = undefined;
    std.mem.writeInt(u64, &bytes, @bitCast(val), .little);
    try out.appendSlice(gpa, &bytes);
}

/// Encodes a single WebAssembly function body (instruction sequence + locals).
pub const FuncBuilder = struct {
    gpa: std.mem.Allocator,
    code: std.ArrayList(u8) = .empty,
    last_set_pos: usize = 0,
    last_set_end: usize = 0,
    last_set_idx: u32 = 0,
    has_last_set: bool = false,

    pub fn init(gpa: std.mem.Allocator) FuncBuilder {
        return .{ .gpa = gpa, .code = .empty };
    }

    pub fn deinit(self: *FuncBuilder) void {
        self.code.deinit(self.gpa);
    }

    fn op(self: *FuncBuilder, opcode: u8) !void {
        self.has_last_set = false;
        try self.code.append(self.gpa, opcode);
    }

    fn opU32(self: *FuncBuilder, opcode: u8, imm: u32) !void {
        self.has_last_set = false;
        try self.code.append(self.gpa, opcode);
        try writeUleb128(self.gpa, &self.code, imm);
    }

    fn opMem(self: *FuncBuilder, opcode: u8, align_log2: u32, offset: u32) !void {
        self.has_last_set = false;
        try self.code.append(self.gpa, opcode);
        try writeUleb128(self.gpa, &self.code, align_log2);
        try writeUleb128(self.gpa, &self.code, offset);
    }

    fn simdOp(self: *FuncBuilder, sub_opcode: u32) !void {
        self.has_last_set = false;
        try self.code.append(self.gpa, 0xFD);
        try writeUleb128(self.gpa, &self.code, sub_opcode);
    }

    // --- Control flow ---
    pub fn block(self: *FuncBuilder, bt: BlockType) !void { try self.op(0x02); try self.op(@intFromEnum(bt)); }
    pub fn loop(self: *FuncBuilder, bt: BlockType) !void { try self.op(0x03); try self.op(@intFromEnum(bt)); }
    pub fn ifBlock(self: *FuncBuilder, bt: BlockType) !void { try self.op(0x04); try self.op(@intFromEnum(bt)); }
    pub fn elseBlock(self: *FuncBuilder) !void { try self.op(0x05); }
    pub fn end(self: *FuncBuilder) !void { try self.op(0x0B); }
    pub fn br(self: *FuncBuilder, label: u32) !void { try self.opU32(0x0C, label); }
    pub fn brIf(self: *FuncBuilder, label: u32) !void { try self.opU32(0x0D, label); }
    pub fn ret(self: *FuncBuilder) !void { try self.op(0x0F); }
    pub fn select(self: *FuncBuilder) !void { try self.op(0x1B); }

    // --- Locals (with `local.set X; local.get X` -> `local.tee X` peephole) ---
    pub fn localGet(self: *FuncBuilder, idx: u32) !void {
        if (self.has_last_set and self.last_set_end == self.code.items.len and self.last_set_idx == idx) {
            self.code.items[self.last_set_pos] = 0x22; // local.tee
            self.has_last_set = false;
            return;
        }
        try self.opU32(0x20, idx);
    }
    pub fn localSet(self: *FuncBuilder, idx: u32) !void {
        const pos = self.code.items.len;
        try self.opU32(0x21, idx);
        self.last_set_pos = pos;
        self.last_set_end = self.code.items.len;
        self.last_set_idx = idx;
        self.has_last_set = true;
    }
    pub fn localTee(self: *FuncBuilder, idx: u32) !void { try self.opU32(0x22, idx); }

    // --- Linear memory loads & stores ---
    pub fn i32Load(self: *FuncBuilder, align_log2: u32, offset: u32) !void { try self.opMem(0x28, align_log2, offset); }
    pub fn f32Load(self: *FuncBuilder, align_log2: u32, offset: u32) !void { try self.opMem(0x2A, align_log2, offset); }
    pub fn i32Load8U(self: *FuncBuilder, align_log2: u32, offset: u32) !void { try self.opMem(0x2D, align_log2, offset); }
    pub fn i32Load16U(self: *FuncBuilder, align_log2: u32, offset: u32) !void { try self.opMem(0x2F, align_log2, offset); }
    pub fn i32Store(self: *FuncBuilder, align_log2: u32, offset: u32) !void { try self.opMem(0x36, align_log2, offset); }
    pub fn f32Store(self: *FuncBuilder, align_log2: u32, offset: u32) !void { try self.opMem(0x38, align_log2, offset); }

    // --- Constants & scalar numeric ---
    pub fn i32Const(self: *FuncBuilder, val: i32) !void {
        try self.op(0x41);
        try writeSleb128(self.gpa, &self.code, val);
    }

    pub fn f32Const(self: *FuncBuilder, val: f32) !void {
        try self.op(0x43);
        try writeF32(self.gpa, &self.code, val);
    }

    pub fn i32Eqz(self: *FuncBuilder) !void { try self.op(0x45); }
    pub fn i32Eq(self: *FuncBuilder) !void { try self.op(0x46); }
    pub fn i32Ne(self: *FuncBuilder) !void { try self.op(0x47); }
    pub fn i32LtS(self: *FuncBuilder) !void { try self.op(0x48); }
    pub fn i32LtU(self: *FuncBuilder) !void { try self.op(0x49); }
    pub fn i32GtS(self: *FuncBuilder) !void { try self.op(0x4A); }
    pub fn i32GtU(self: *FuncBuilder) !void { try self.op(0x4B); }
    pub fn i32LeS(self: *FuncBuilder) !void { try self.op(0x4C); }
    pub fn i32LeU(self: *FuncBuilder) !void { try self.op(0x4D); }
    pub fn i32GeS(self: *FuncBuilder) !void { try self.op(0x4E); }
    pub fn i32GeU(self: *FuncBuilder) !void { try self.op(0x4F); }

    pub fn i32Ctz(self: *FuncBuilder) !void { try self.op(0x68); }
    pub fn i32Popcnt(self: *FuncBuilder) !void { try self.op(0x69); }
    pub fn i32Add(self: *FuncBuilder) !void { try self.op(0x6A); }
    pub fn i32Sub(self: *FuncBuilder) !void { try self.op(0x6B); }
    pub fn i32And(self: *FuncBuilder) !void { try self.op(0x71); }
    pub fn i32Shl(self: *FuncBuilder) !void { try self.op(0x74); }
    pub fn i32ShrU(self: *FuncBuilder) !void { try self.op(0x76); }
    pub fn f32Lt(self: *FuncBuilder) !void { try self.op(0x5D); }
    pub fn f32Gt(self: *FuncBuilder) !void { try self.op(0x5E); }
    pub fn f32Le(self: *FuncBuilder) !void { try self.op(0x5F); }
    pub fn f32Add(self: *FuncBuilder) !void { try self.op(0x92); }
    pub fn f32Sub(self: *FuncBuilder) !void { try self.op(0x93); }
    pub fn f32Mul(self: *FuncBuilder) !void { try self.op(0x94); }
    pub fn f32Min(self: *FuncBuilder) !void { try self.op(0x96); }
    pub fn f32Max(self: *FuncBuilder) !void { try self.op(0x97); }

    // --- WebAssembly 2.0 SIMD128 (0xFD prefix) ---
    pub fn v128Load(self: *FuncBuilder, align_log2: u32, offset: u32) !void {
        try self.simdOp(0x00);
        try writeUleb128(self.gpa, &self.code, align_log2);
        try writeUleb128(self.gpa, &self.code, offset);
    }

    pub fn v128Store(self: *FuncBuilder, align_log2: u32, offset: u32) !void {
        try self.simdOp(0x0B);
        try writeUleb128(self.gpa, &self.code, align_log2);
        try writeUleb128(self.gpa, &self.code, offset);
    }

    pub fn v128Const(self: *FuncBuilder, lanes: [16]u8) !void {
        try self.simdOp(0x0C);
        try self.code.appendSlice(self.gpa, &lanes);
    }

    pub fn i8x16Splat(self: *FuncBuilder) !void { try self.simdOp(0x0F); }
    pub fn i16x8Splat(self: *FuncBuilder) !void { try self.simdOp(0x10); }
    pub fn i32x4Splat(self: *FuncBuilder) !void { try self.simdOp(0x11); }
    pub fn f32x4Splat(self: *FuncBuilder) !void { try self.simdOp(0x13); }

    pub fn f32x4ExtractLane(self: *FuncBuilder, lane: u8) !void {
        std.debug.assert(lane < 4);
        try self.simdOp(0x1F);
        try self.code.append(self.gpa, lane);
    }

    pub fn i8x16Eq(self: *FuncBuilder) !void { try self.simdOp(0x23); }
    pub fn i16x8LeU(self: *FuncBuilder) !void { try self.simdOp(0x34); }
    pub fn i32x4Eq(self: *FuncBuilder) !void { try self.simdOp(0x37); }
    pub fn f32x4Le(self: *FuncBuilder) !void { try self.simdOp(0x45); }
    pub fn v128AnyTrue(self: *FuncBuilder) !void { try self.simdOp(0x53); }
    pub fn i8x16Bitmask(self: *FuncBuilder) !void { try self.simdOp(0x64); }
    pub fn i16x8Bitmask(self: *FuncBuilder) !void { try self.simdOp(0x84); }
    pub fn i32x4Bitmask(self: *FuncBuilder) !void { try self.simdOp(0xA4); }
    pub fn f32x4Add(self: *FuncBuilder) !void { try self.simdOp(0xE4); }
    pub fn f32x4Sub(self: *FuncBuilder) !void { try self.simdOp(0xE5); }
    pub fn f32x4Mul(self: *FuncBuilder) !void { try self.simdOp(0xE6); }
    pub fn f32x4Min(self: *FuncBuilder) !void { try self.simdOp(0xE8); }
    pub fn f32x4Max(self: *FuncBuilder) !void { try self.simdOp(0xE9); }
    pub fn f32x4Pmin(self: *FuncBuilder) !void { try self.simdOp(0xEA); }
    pub fn f32x4Pmax(self: *FuncBuilder) !void { try self.simdOp(0xEB); }

    /// Serializes `locals + expr + end` into an owned slice (without outer body size prefix).
    pub fn finishBody(self: *FuncBuilder, locals: []const LocalGroup) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.gpa);
        try writeUleb128(self.gpa, &out, @intCast(locals.len));
        for (locals) |lg| {
            try writeUleb128(self.gpa, &out, lg.count);
            try out.append(self.gpa, @intFromEnum(lg.val_type));
        }
        try out.appendSlice(self.gpa, self.code.items);
        try out.append(self.gpa, 0x0B);
        return out.toOwnedSlice(self.gpa);
    }
};

const TypeSpan = struct { start: u32, len: u32 };

/// Encodes a complete WebAssembly 2.0 binary module in canonical section order.
pub const ModuleBuilder = struct {
    gpa: std.mem.Allocator,
    types: std.ArrayList(u8) = .empty,
    type_spans: std.ArrayList(TypeSpan) = .empty,
    type_count: u32 = 0,
    imports: std.ArrayList(u8) = .empty,
    import_count: u32 = 0,
    funcs: std.ArrayList(u32) = .empty,
    memories: std.ArrayList(u8) = .empty,
    memory_count: u32 = 0,
    globals: std.ArrayList(u8) = .empty,
    global_count: u32 = 0,
    exports: std.ArrayList(u8) = .empty,
    export_count: u32 = 0,
    bodies: std.ArrayList([]u8) = .empty,

    pub fn init(gpa: std.mem.Allocator) ModuleBuilder {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *ModuleBuilder) void {
        self.types.deinit(self.gpa);
        self.type_spans.deinit(self.gpa);
        self.imports.deinit(self.gpa);
        self.funcs.deinit(self.gpa);
        self.memories.deinit(self.gpa);
        self.globals.deinit(self.gpa);
        self.exports.deinit(self.gpa);
        for (self.bodies.items) |body| self.gpa.free(body);
        self.bodies.deinit(self.gpa);
    }

    /// Interns `ft` in the type section: identical signatures reuse the same type index.
    pub fn addType(self: *ModuleBuilder, ft: FuncType) !u32 {
        const start = self.types.items.len;
        errdefer self.types.shrinkRetainingCapacity(start);
        try self.types.append(self.gpa, 0x60);
        try writeUleb128(self.gpa, &self.types, @intCast(ft.params.len));
        for (ft.params) |p| try self.types.append(self.gpa, @intFromEnum(p));
        try writeUleb128(self.gpa, &self.types, @intCast(ft.results.len));
        for (ft.results) |r| try self.types.append(self.gpa, @intFromEnum(r));

        const cand = self.types.items[start..];
        for (self.type_spans.items, 0..) |sp, idx| {
            const existing = self.types.items[sp.start..][0..sp.len];
            if (std.mem.eql(u8, existing, cand)) {
                self.types.shrinkRetainingCapacity(start);
                return @intCast(idx);
            }
        }
        const idx = self.type_count;
        try self.type_spans.append(self.gpa, .{
            .start = @intCast(start),
            .len = @intCast(cand.len),
        });
        self.type_count += 1;
        return idx;
    }

    fn writeLimits(gpa: std.mem.Allocator, out: *std.ArrayList(u8), min_pages: u32, max_pages: ?u32) !void {
        if (max_pages) |max_p| {
            try out.append(gpa, 0x01);
            try writeUleb128(gpa, out, min_pages);
            try writeUleb128(gpa, out, max_p);
        } else {
            try out.append(gpa, 0x00);
            try writeUleb128(gpa, out, min_pages);
        }
    }

    pub fn importMemory(self: *ModuleBuilder, module_name: []const u8, field_name: []const u8, min_pages: u32, max_pages: ?u32) !void {
        try writeName(self.gpa, &self.imports, module_name);
        try writeName(self.gpa, &self.imports, field_name);
        try self.imports.append(self.gpa, 0x02);
        try writeLimits(self.gpa, &self.imports, min_pages, max_pages);
        self.import_count += 1;
    }

    pub fn addMemory(self: *ModuleBuilder, min_pages: u32, max_pages: ?u32) !void {
        try writeLimits(self.gpa, &self.memories, min_pages, max_pages);
        self.memory_count += 1;
    }

    pub fn addGlobalI32(self: *ModuleBuilder, mutable: bool, init_val: i32) !u32 {
        const idx = self.global_count;
        try self.globals.append(self.gpa, @intFromEnum(ValType.i32));
        try self.globals.append(self.gpa, if (mutable) 1 else 0);
        try self.globals.append(self.gpa, 0x41);
        try writeSleb128(self.gpa, &self.globals, init_val);
        try self.globals.append(self.gpa, 0x0B);
        self.global_count += 1;
        return idx;
    }

    pub fn addFunction(self: *ModuleBuilder, type_idx: u32, body: []u8) !u32 {
        errdefer self.gpa.free(body);
        const func_idx: u32 = @intCast(self.funcs.items.len);
        try self.funcs.append(self.gpa, type_idx);
        try self.bodies.append(self.gpa, body);
        return func_idx;
    }

    pub fn addExport(self: *ModuleBuilder, name: []const u8, kind: ExportKind, idx: u32) !void {
        try writeName(self.gpa, &self.exports, name);
        try self.exports.append(self.gpa, @intFromEnum(kind));
        try writeUleb128(self.gpa, &self.exports, idx);
        self.export_count += 1;
    }

    fn emitSection(gpa: std.mem.Allocator, out: *std.ArrayList(u8), id: SectionId, payload: []const u8) !void {
        try out.append(gpa, @intFromEnum(id));
        try writeUleb128(gpa, out, @intCast(payload.len));
        try out.appendSlice(gpa, payload);
    }

    fn emitCountedSection(gpa: std.mem.Allocator, out: *std.ArrayList(u8), id: SectionId, count: u32, items: []const u8) !void {
        if (count == 0) return;
        var sec: std.ArrayList(u8) = .empty;
        defer sec.deinit(gpa);
        try writeUleb128(gpa, &sec, count);
        try sec.appendSlice(gpa, items);
        try emitSection(gpa, out, id, sec.items);
    }

    pub fn finish(self: *const ModuleBuilder) ![]u8 {
        var out: std.ArrayList(u8) = .empty;
        errdefer out.deinit(self.gpa);

        try out.appendSlice(self.gpa, &WASM_MAGIC_VERSION);
        try emitCountedSection(self.gpa, &out, .type_sec, self.type_count, self.types.items);
        try emitCountedSection(self.gpa, &out, .import_sec, self.import_count, self.imports.items);

        if (self.funcs.items.len > 0) {
            var fn_sec: std.ArrayList(u8) = .empty;
            defer fn_sec.deinit(self.gpa);
            try writeUleb128(self.gpa, &fn_sec, @intCast(self.funcs.items.len));
            for (self.funcs.items) |ti| try writeUleb128(self.gpa, &fn_sec, ti);
            try emitSection(self.gpa, &out, .function_sec, fn_sec.items);
        }

        try emitCountedSection(self.gpa, &out, .memory_sec, self.memory_count, self.memories.items);
        try emitCountedSection(self.gpa, &out, .global_sec, self.global_count, self.globals.items);
        try emitCountedSection(self.gpa, &out, .export_sec, self.export_count, self.exports.items);

        if (self.bodies.items.len > 0) {
            var code_sec: std.ArrayList(u8) = .empty;
            defer code_sec.deinit(self.gpa);
            try writeUleb128(self.gpa, &code_sec, @intCast(self.bodies.items.len));
            for (self.bodies.items) |body| {
                try writeUleb128(self.gpa, &code_sec, @intCast(body.len));
                try code_sec.appendSlice(self.gpa, body);
            }
            try emitSection(self.gpa, &out, .code_sec, code_sec.items);
        }

        return out.toOwnedSlice(self.gpa);
    }
};
