//! Pure Layer 1 WebAssembly 2.0 + SIMD128 VM register IR.
//! Wasm stack code is lowered once into 16-byte three-address instructions whose
//! operands are byte offsets into the call frame. Zero OS I/O (`hull_sys` forbidden).

const std = @import("std");

pub const page_size: usize = 65536;
pub const max_memory_pages: u32 = 16384; // 1 GiB safety cap
pub const max_call_depth: usize = 1024;
pub const max_locals_per_func: u32 = 4096;
/// Operands are `u16` byte offsets, so one call frame spans at most 64 KiB.
pub const max_frame_bytes: u32 = 65536;
pub const initial_stack_bytes: usize = 32 * 1024;
pub const max_stack_bytes: usize = 4 * 1024 * 1024;

pub const VmError = error{
    InvalidWasmMagic,
    UnsupportedWasmVersion,
    UnexpectedEof,
    InvalidLeb128,
    InvalidSectionId,
    SectionLengthMismatch,
    InvalidValType,
    InvalidBlockType,
    InvalidFuncType,
    InvalidLimits,
    InvalidImportKind,
    UnsupportedImport,
    InvalidExportKind,
    InvalidName,
    InvalidFunctionIndex,
    InvalidTypeIndex,
    InvalidLocalIndex,
    InvalidGlobalIndex,
    InvalidMemoryIndex,
    InvalidTableIndex,
    InvalidBranchDepth,
    InvalidAlignment,
    InvalidLaneIndex,
    InvalidControlFlow,
    InvalidInitExpr,
    UnsupportedOpcode,
    StackUnderflow,
    StackOverflow,
    CallStackExhausted,
    MemoryOutOfBounds,
    UnreachableExecuted,
    UndefinedTableElement,
    IndirectCallTypeMismatch,
    IntegerDivideByZero,
    IntegerOverflow,
    InvalidConversionToInteger,
    ExportNotFound,
    ExportNotFunction,
    ArityMismatch,
    TypeMismatch,
    ImmutableGlobal,
    OutOfMemory,
};

pub const ValType = enum(u8) {
    i32 = 0x7F,
    i64 = 0x7E,
    f32 = 0x7D,
    f64 = 0x7C,
    v128 = 0x7B,

    pub fn fromByte(b: u8) VmError!ValType {
        return switch (b) {
            0x7F => .i32,
            0x7E => .i64,
            0x7D => .f32,
            0x7C => .f64,
            0x7B => .v128,
            else => error.InvalidValType,
        };
    }

    /// Frame bytes taken by one value: 8 for scalars, 16 for `v128`.
    pub fn slotBytes(self: ValType) u32 {
        return if (self == .v128) 16 else 8;
    }
};

pub const Value = union(enum) {
    i32: i32,
    i64: i64,
    f32: f32,
    f64: f64,
    v128: [16]u8,

    pub fn valType(self: Value) ValType {
        return switch (self) {
            .i32 => .i32,
            .i64 => .i64,
            .f32 => .f32,
            .f64 => .f64,
            .v128 => .v128,
        };
    }
};

/// Scalar Wasm opcodes; the tag value is the binary opcode byte.
pub const W = enum(u8) {
    // Memory
    i32_load = 0x28, i64_load, f32_load, f64_load,
    i32_load8_s, i32_load8_u, i32_load16_s, i32_load16_u,
    i64_load8_s, i64_load8_u, i64_load16_s, i64_load16_u, i64_load32_s, i64_load32_u,
    i32_store, i64_store, f32_store, f64_store,
    i32_store8, i32_store16, i64_store8, i64_store16, i64_store32,
    /// `v128` memory ops are 0xFD-prefixed; they borrow the two free bytes here.
    v128_load, v128_store,
    // Comparisons
    i32_eqz = 0x45, i32_eq, i32_ne, i32_lt_s, i32_lt_u, i32_gt_s, i32_gt_u, i32_le_s, i32_le_u, i32_ge_s, i32_ge_u,
    i64_eqz, i64_eq, i64_ne, i64_lt_s, i64_lt_u, i64_gt_s, i64_gt_u, i64_le_s, i64_le_u, i64_ge_s, i64_ge_u,
    f32_eq, f32_ne, f32_lt, f32_gt, f32_le, f32_ge,
    f64_eq, f64_ne, f64_lt, f64_gt, f64_le, f64_ge,
    // Integer arithmetic
    i32_clz, i32_ctz, i32_popcnt, i32_add, i32_sub, i32_mul, i32_div_s, i32_div_u, i32_rem_s, i32_rem_u,
    i32_and, i32_or, i32_xor, i32_shl, i32_shr_s, i32_shr_u, i32_rotl, i32_rotr,
    i64_clz, i64_ctz, i64_popcnt, i64_add, i64_sub, i64_mul, i64_div_s, i64_div_u, i64_rem_s, i64_rem_u,
    i64_and, i64_or, i64_xor, i64_shl, i64_shr_s, i64_shr_u, i64_rotl, i64_rotr,
    // Float arithmetic
    f32_abs, f32_neg, f32_ceil, f32_floor, f32_trunc, f32_nearest, f32_sqrt,
    f32_add, f32_sub, f32_mul, f32_div, f32_min, f32_max, f32_copysign,
    f64_abs, f64_neg, f64_ceil, f64_floor, f64_trunc, f64_nearest, f64_sqrt,
    f64_add, f64_sub, f64_mul, f64_div, f64_min, f64_max, f64_copysign,
    // Conversions
    i32_wrap_i64, i32_trunc_f32_s, i32_trunc_f32_u, i32_trunc_f64_s, i32_trunc_f64_u,
    i64_extend_i32_s, i64_extend_i32_u, i64_trunc_f32_s, i64_trunc_f32_u, i64_trunc_f64_s, i64_trunc_f64_u,
    f32_convert_i32_s, f32_convert_i32_u, f32_convert_i64_s, f32_convert_i64_u, f32_demote_f64,
    f64_convert_i32_s, f64_convert_i32_u, f64_convert_i64_s, f64_convert_i64_u, f64_promote_f32,
    i32_reinterpret_f32, i64_reinterpret_f64, f32_reinterpret_i32, f64_reinterpret_i64,
    i32_extend8_s, i32_extend16_s, i64_extend8_s, i64_extend16_s, i64_extend32_s,
};

comptime {
    std.debug.assert(@intFromEnum(W.i32_eqz) == 0x45 and @intFromEnum(W.i64_extend32_s) == 0xC4);
}

/// SIMD128 opcodes; the tag value is the LEB128 sub-opcode after the 0xFD prefix.
pub const S = enum(u8) {
    i8x16_splat = 0x0F, i16x8_splat = 0x10, i32x4_splat = 0x11, f32x4_splat = 0x13,
    f32x4_extract_lane = 0x1F,
    i8x16_eq = 0x23, i16x8_le_u = 0x34, i32x4_eq = 0x37,
    f32x4_eq = 0x41, f32x4_ne = 0x42, f32x4_lt = 0x43, f32x4_gt = 0x44, f32x4_le = 0x45, f32x4_ge = 0x46,
    v128_not = 0x4D, v128_and = 0x4E, v128_or = 0x50, v128_xor = 0x51, v128_bitselect = 0x52, v128_any_true = 0x53,
    i8x16_bitmask = 0x64, i16x8_bitmask = 0x84, i32x4_bitmask = 0xA4,
    f32x4_ceil = 0x67, f32x4_floor = 0x68, f32x4_trunc = 0x69, f32x4_nearest = 0x6A,
    i32x4_abs = 0xA0, i32x4_neg = 0xA1, i32x4_shl = 0xAB, i32x4_shr_s = 0xAC, i32x4_shr_u = 0xAD,
    i32x4_add = 0xAE, i32x4_sub = 0xB1, i32x4_mul = 0xB5,
    i32x4_min_s = 0xB6, i32x4_min_u = 0xB7, i32x4_max_s = 0xB8, i32x4_max_u = 0xB9,
    f32x4_abs = 0xE0, f32x4_neg = 0xE1, f32x4_sqrt = 0xE3,
    f32x4_add = 0xE4, f32x4_sub = 0xE5, f32x4_mul = 0xE6, f32x4_div = 0xE7,
    f32x4_min = 0xE8, f32x4_max = 0xE9, f32x4_pmin = 0xEA, f32x4_pmax = 0xEB,
    f32x4_convert_i32x4_s = 0xFA, f32x4_convert_i32x4_u = 0xFB,
};

/// Operand modes of a binary op: register/register, register/immediate, immediate/register.
pub const Mode = enum(u2) { rr, ri, ir };

/// Effective address modes. `idx` = `(slot << c) + off`. `chk` = `T = X; trap unless
/// T < N; [T * size + off]`, emitted only when N proves the access is in bounds.
pub const Addr = enum(u2) { reg, abs, idx, chk };

/// What a compare-and-act instruction does. Bit 0 flips the condition.
pub const Act = enum(u2) { br_if, br_unless, trap_if, trap_unless };

pub const Misc = enum(u8) {
    halt, unreachable_op, jmp, call, call_indirect, enter_slow,
    ret, ret32, ret64, ret_imm,
    br_nz, br_z, trap_nz, trap_z,
    mov32, mov64, mov128, imm64, imm128,
    args2, args3, args4, args5, args6,
    select32, select64, select128,
    global_get32, global_get64, global_get128,
    global_set32, global_set64, global_set128,
    memory_size, memory_grow,
    /// `T = X; trap unless T < N; dst = T << k`
    chk_shl,
    // Two-rounding f32 multiply/add chains (never contracted into an FMA).
    f32_mul_add, f32_mul_sub, f32_acc_add_mul, f32_acc_sub_mul, f32_mul_add_mul, f32_mul_sub_mul,
    /// `dst = (b * c + h0 * h1) + h2 * h3`
    f32_dot3,
    /// `dst = b - c; h0 = h1 - h2`, in that order
    f32_sub2,
};

/// Handler-table index of every register instruction.
pub const code = struct {
    pub const un_base = 256 * 3;
    pub const mem_base = un_base + 256;
    pub const simd_base = mem_base + 25 * 4;
    pub const br_base = simd_base + 256;
    pub const misc_base = br_base + 33 * 8;
    pub const count = misc_base + @typeInfo(Misc).@"enum".fields.len;

    pub fn bin(w: W, m: Mode) u16 {
        return @as(u16, @intFromEnum(w)) * 3 + @intFromEnum(m);
    }
    pub fn un(w: W) u16 {
        return un_base + @as(u16, @intFromEnum(w));
    }
    pub fn mem(w: W, a: Addr) u16 {
        return mem_base + (@as(u16, @intFromEnum(w)) - 0x28) * 4 + @intFromEnum(a);
    }
    pub fn simd(s: S) u16 {
        return simd_base + @as(u16, @intFromEnum(s));
    }
    /// `w` must be one of the binary comparisons `i32_eq ... f64_ge`.
    pub fn br(w: W, imm: bool, act: Act) u16 {
        return br_base + ((@as(u16, @intFromEnum(w)) - 0x46) * 2 + @intFromBool(imm)) * 4 + @intFromEnum(act);
    }
    pub fn misc(m: Misc) u16 {
        return misc_base + @as(u16, @intFromEnum(m));
    }
};

pub const Ext = extern union {
    u64: u64,
    w: extern struct { lo: u32, hi: u32 },
    h: [4]u16,
};

/// 16-byte three-address instruction. `a` is the destination slot; `b`/`c` are
/// source slots; `x` holds an immediate, branch displacement, or extra slots.
pub const Inst = extern struct {
    op: u16,
    a: u16 = 0,
    b: u16 = 0,
    c: u16 = 0,
    x: Ext = .{ .u64 = 0 },
};

comptime {
    std.debug.assert(@sizeOf(Inst) == 16);
}

pub const Sig = struct { in: ValType, n: u8, out: ValType };

/// Operand/result types of numeric opcode byte `b`, or null if `b` is not numeric.
pub fn numericSig(b: u8) ?Sig {
    return switch (b) {
        0x45 => .{ .in = .i32, .n = 1, .out = .i32 },
        0x46...0x4F => .{ .in = .i32, .n = 2, .out = .i32 },
        0x50 => .{ .in = .i64, .n = 1, .out = .i32 },
        0x51...0x5A => .{ .in = .i64, .n = 2, .out = .i32 },
        0x5B...0x60 => .{ .in = .f32, .n = 2, .out = .i32 },
        0x61...0x66 => .{ .in = .f64, .n = 2, .out = .i32 },
        0x67...0x69, 0xC0, 0xC1 => .{ .in = .i32, .n = 1, .out = .i32 },
        0x6A...0x78 => .{ .in = .i32, .n = 2, .out = .i32 },
        0x79...0x7B, 0xC2...0xC4 => .{ .in = .i64, .n = 1, .out = .i64 },
        0x7C...0x8A => .{ .in = .i64, .n = 2, .out = .i64 },
        0x8B...0x91 => .{ .in = .f32, .n = 1, .out = .f32 },
        0x92...0x98 => .{ .in = .f32, .n = 2, .out = .f32 },
        0x99...0x9F => .{ .in = .f64, .n = 1, .out = .f64 },
        0xA0...0xA6 => .{ .in = .f64, .n = 2, .out = .f64 },
        0xA7 => .{ .in = .i64, .n = 1, .out = .i32 },
        0xA8, 0xA9, 0xBC => .{ .in = .f32, .n = 1, .out = .i32 },
        0xAA, 0xAB => .{ .in = .f64, .n = 1, .out = .i32 },
        0xAC, 0xAD => .{ .in = .i32, .n = 1, .out = .i64 },
        0xAE, 0xAF => .{ .in = .f32, .n = 1, .out = .i64 },
        0xB0, 0xB1, 0xBD => .{ .in = .f64, .n = 1, .out = .i64 },
        0xB2, 0xB3, 0xBE => .{ .in = .i32, .n = 1, .out = .f32 },
        0xB4, 0xB5 => .{ .in = .i64, .n = 1, .out = .f32 },
        0xB6 => .{ .in = .f64, .n = 1, .out = .f32 },
        0xB7, 0xB8 => .{ .in = .i32, .n = 1, .out = .f64 },
        0xB9, 0xBA, 0xBF => .{ .in = .i64, .n = 1, .out = .f64 },
        0xBB => .{ .in = .f32, .n = 1, .out = .f64 },
        else => null,
    };
}

/// True for the binary comparisons, whose result is an i32 truth value.
pub fn isCompare(w: W) bool {
    return switch (@intFromEnum(w)) {
        0x46...0x4F, 0x51...0x66 => true,
        else => false,
    };
}

pub const MemSig = struct { ty: ValType, bytes: u8, store: bool };

pub fn memSig(w: W) MemSig {
    return switch (w) {
        .i32_load => .{ .ty = .i32, .bytes = 4, .store = false },
        .i64_load => .{ .ty = .i64, .bytes = 8, .store = false },
        .f32_load => .{ .ty = .f32, .bytes = 4, .store = false },
        .f64_load => .{ .ty = .f64, .bytes = 8, .store = false },
        .i32_load8_s, .i32_load8_u => .{ .ty = .i32, .bytes = 1, .store = false },
        .i32_load16_s, .i32_load16_u => .{ .ty = .i32, .bytes = 2, .store = false },
        .i64_load8_s, .i64_load8_u => .{ .ty = .i64, .bytes = 1, .store = false },
        .i64_load16_s, .i64_load16_u => .{ .ty = .i64, .bytes = 2, .store = false },
        .i64_load32_s, .i64_load32_u => .{ .ty = .i64, .bytes = 4, .store = false },
        .i32_store => .{ .ty = .i32, .bytes = 4, .store = true },
        .i64_store => .{ .ty = .i64, .bytes = 8, .store = true },
        .f32_store => .{ .ty = .f32, .bytes = 4, .store = true },
        .f64_store => .{ .ty = .f64, .bytes = 8, .store = true },
        .i32_store8 => .{ .ty = .i32, .bytes = 1, .store = true },
        .i32_store16 => .{ .ty = .i32, .bytes = 2, .store = true },
        .i64_store8 => .{ .ty = .i64, .bytes = 1, .store = true },
        .i64_store16 => .{ .ty = .i64, .bytes = 2, .store = true },
        .i64_store32 => .{ .ty = .i64, .bytes = 4, .store = true },
        .v128_load => .{ .ty = .v128, .bytes = 16, .store = false },
        .v128_store => .{ .ty = .v128, .bytes = 16, .store = true },
        else => unreachable,
    };
}

pub fn simdSig(s: S) Sig {
    return switch (s) {
        .i8x16_splat, .i16x8_splat, .i32x4_splat => .{ .in = .i32, .n = 1, .out = .v128 },
        .f32x4_splat => .{ .in = .f32, .n = 1, .out = .v128 },
        .f32x4_extract_lane => .{ .in = .v128, .n = 1, .out = .f32 },
        .v128_not, .i32x4_abs, .i32x4_neg, .f32x4_abs, .f32x4_neg, .f32x4_sqrt => .{ .in = .v128, .n = 1, .out = .v128 },
        .f32x4_ceil, .f32x4_floor, .f32x4_trunc, .f32x4_nearest => .{ .in = .v128, .n = 1, .out = .v128 },
        .f32x4_convert_i32x4_s, .f32x4_convert_i32x4_u => .{ .in = .v128, .n = 1, .out = .v128 },
        .v128_any_true, .i8x16_bitmask, .i16x8_bitmask, .i32x4_bitmask => .{ .in = .v128, .n = 1, .out = .i32 },
        .v128_bitselect => .{ .in = .v128, .n = 3, .out = .v128 },
        else => .{ .in = .v128, .n = 2, .out = .v128 },
    };
}

/// Shifts take a scalar `i32` count as their second operand.
pub fn isSimdShift(s: S) bool {
    return s == .i32x4_shl or s == .i32x4_shr_s or s == .i32x4_shr_u;
}

pub const FuncType = struct {
    params: []ValType,
    results: []ValType,
};

pub const FuncDef = struct {
    insts: []Inst,
    type_idx: u32,
    /// Locals plus the deepest operand stack, in bytes.
    frame_bytes: u32,
    /// Span of locals that may be read before they are written; zeroed on call.
    zero_off: u32,
    zero_len: u32,
};

pub const ExportKind = enum(u8) {
    func = 0x00,
    table = 0x01,
    memory = 0x02,
    global = 0x03,
};

pub const Export = struct {
    name: []u8,
    kind: ExportKind,
    index: u32,
};

pub const GlobalDef = struct {
    val_type: ValType,
    mutable: bool,
    init: [16]u8,
};

pub const DataSeg = struct {
    offset: u32,
    bytes: []u8,
};

pub const IndirectTraceFn = *const fn (ctx: *anyopaque, table_idx: u32, slot_idx: u32) void;

pub const IndirectTraceHook = struct {
    ctx: *anyopaque,
    callback: IndirectTraceFn,
};

/// A decoded module. Every slice lives in one arena, so a failed parse frees
/// everything at once and `deinit` cannot miss an allocation.
pub const Module = struct {
    arena: std.heap.ArenaAllocator.State = .init,
    types: []FuncType = &.{},
    funcs: []FuncDef = &.{},
    func_names: []?[]u8 = &.{},
    exports: []Export = &.{},
    globals: []GlobalDef = &.{},
    data_segs: []DataSeg = &.{},
    table_entries: []?u32 = &.{},
    table_unsupported: bool = false,
    table_oob: bool = false,
    consts128: [][16]u8 = &.{},
    has_memory: bool = false,
    memory_min_pages: u32 = 0,
    memory_max_pages: ?u32 = null,

    pub fn deinit(self: *Module, gpa: std.mem.Allocator) void {
        self.arena.promote(gpa).deinit();
        self.* = undefined;
    }

    pub fn findExportFunc(self: *const Module, name: []const u8) VmError!u32 {
        for (self.exports) |e| {
            if (std.mem.eql(u8, e.name, name)) {
                if (e.kind != .func) return error.ExportNotFunction;
                return e.index;
            }
        }
        return error.ExportNotFound;
    }

    /// Returns the decoded `name`-section or exported name for `func_idx`, if any.
    pub fn funcName(self: *const Module, func_idx: u32) ?[]const u8 {
        if (func_idx < self.func_names.len) {
            if (self.func_names[func_idx]) |n| return n;
        }
        for (self.exports) |e| {
            if (e.kind == .func and e.index == func_idx) return e.name;
        }
        return null;
    }
};
