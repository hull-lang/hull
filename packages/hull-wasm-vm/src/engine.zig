//! Execution core shared by every instruction handler: machine state, slot access,
//! and dispatch.
//!
//! Handlers tail-call the next handler, so the machine state stays in argument
//! registers for the whole run. Zig's self-hosted x86_64 backend cannot emit tail
//! calls; there handlers return `.yield` to a plain dispatch loop instead.

const std = @import("std");
const builtin = @import("builtin");
const ir = @import("ir.zig");

const VmError = ir.VmError;

pub const threaded = builtin.zig_backend == .stage2_llvm;

pub const Ip = [*]const ir.Inst;
pub const Fp = [*]align(8) u8;
/// Handler addresses, type-erased because `Handler` takes the table itself.
pub const Table = [*]const *const anyopaque;
pub const Handler = *const fn (Ip, Fp, [*]u8, usize, *Machine, Table) Exit;

pub const TrapKind = enum {
    unreachable_executed,
    undefined_table_element,
    indirect_call_type_mismatch,
    memory_out_of_bounds,
    integer_divide_by_zero,
    integer_overflow,
    invalid_conversion_to_integer,
    call_stack_exhausted,
    stack_overflow,

    pub fn name(self: TrapKind) []const u8 {
        return switch (self) {
            .unreachable_executed => "UnreachableExecuted",
            .undefined_table_element => "UndefinedTableElement",
            .indirect_call_type_mismatch => "IndirectCallTypeMismatch",
            .memory_out_of_bounds => "MemoryOutOfBounds",
            .integer_divide_by_zero => "IntegerDivideByZero",
            .integer_overflow => "IntegerOverflow",
            .invalid_conversion_to_integer => "InvalidConversionToInteger",
            .call_stack_exhausted => "CallStackExhausted",
            .stack_overflow => "StackOverflow",
        };
    }

    pub fn description(self: TrapKind) []const u8 {
        return switch (self) {
            .unreachable_executed => "unreachable instruction executed (assertion or runtime bounds check failed)",
            .undefined_table_element => "indirect call target table element is uninitialized or out of range",
            .indirect_call_type_mismatch => "indirect call target function signature does not match expected type",
            .memory_out_of_bounds => "linear memory access out of bounds",
            .integer_divide_by_zero => "integer division or remainder by zero",
            .integer_overflow => "integer arithmetic overflow (e.g. INT_MIN / -1 or float-to-int out of range)",
            .invalid_conversion_to_integer => "invalid float-to-integer conversion (NaN)",
            .call_stack_exhausted => "call stack depth limit exceeded (recursion overflow)",
            .stack_overflow => "VM operand/frame stack memory limit exceeded",
        };
    }
};

pub const TrapInfo = struct {
    kind: TrapKind,
    func_idx: u32,
    func_name: ?[]const u8 = null,
    pc: u32,
};

pub const Exit = enum(u8) {
    done,
    yield,
    unreachable_executed,
    undefined_table_element,
    indirect_call_type_mismatch,
    memory_out_of_bounds,
    divide_by_zero,
    integer_overflow,
    invalid_conversion,
    call_stack_exhausted,
    stack_overflow,
    out_of_memory,

    pub fn toTrapKind(self: Exit) ?TrapKind {
        return switch (self) {
            .unreachable_executed => .unreachable_executed,
            .undefined_table_element => .undefined_table_element,
            .indirect_call_type_mismatch => .indirect_call_type_mismatch,
            .memory_out_of_bounds => .memory_out_of_bounds,
            .divide_by_zero => .integer_divide_by_zero,
            .integer_overflow => .integer_overflow,
            .invalid_conversion => .invalid_conversion_to_integer,
            .call_stack_exhausted => .call_stack_exhausted,
            .stack_overflow => .stack_overflow,
            .done, .yield, .out_of_memory => null,
        };
    }

    pub fn toError(self: Exit) VmError!void {
        return switch (self) {
            .done => {},
            .yield => unreachable,
            .unreachable_executed => error.UnreachableExecuted,
            .undefined_table_element => error.UndefinedTableElement,
            .indirect_call_type_mismatch => error.IndirectCallTypeMismatch,
            .memory_out_of_bounds => error.MemoryOutOfBounds,
            .divide_by_zero => error.IntegerDivideByZero,
            .integer_overflow => error.IntegerOverflow,
            .invalid_conversion => error.InvalidConversionToInteger,
            .call_stack_exhausted => error.CallStackExhausted,
            .stack_overflow => error.StackOverflow,
            .out_of_memory => error.OutOfMemory,
        };
    }
};

pub const CallFrame = struct { ip: Ip, fp_delta: usize };

/// State that handlers touch rarely enough to keep out of registers.
pub const Machine = struct {
    gpa: std.mem.Allocator,
    mod: *const ir.Module,
    memory: []u8,
    globals: [][16]u8,
    stack: []align(8) u8,
    depth: usize = 0,
    /// Resume point for the non-tail-call dispatch loop.
    ip: Ip = undefined,
    fp: Fp = undefined,
    /// Instruction pointer recorded on the cold trap exit path.
    trap_ip: ?Ip = null,
    indirect_trace: ?ir.IndirectTraceHook = null,
    global_read_mask: ?[]bool = null,
    frames: [ir.max_call_depth]CallFrame = undefined,

    /// Ensures `end` bytes of stack, returning false past the cap. May move the stack.
    pub fn growStack(self: *Machine, end: usize) VmError!void {
        if (end > ir.max_stack_bytes) return error.StackOverflow;
        var cap = self.stack.len;
        while (cap < end) cap *= 2;
        self.stack = try self.gpa.realloc(self.stack, cap);
    }

    pub fn growMemory(self: *Machine, delta: u32) i32 {
        const cur: u32 = @intCast(self.memory.len / ir.page_size);
        const limit = @min(self.mod.memory_max_pages orelse ir.max_memory_pages, ir.max_memory_pages);
        const pages = std.math.add(u32, cur, delta) catch return -1;
        if (pages > limit) return -1;
        const old_len = self.memory.len;
        self.memory = self.gpa.realloc(self.memory, @as(usize, pages) * ir.page_size) catch return -1;
        @memset(self.memory[old_len..], 0);
        return @intCast(cur);
    }
};

pub inline fn trap(m: *Machine, ip: Ip, code: Exit) Exit {
    m.trap_ip = ip;
    return code;
}

pub inline fn next(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
    if (comptime threaded) {
        const handler: Handler = @ptrCast(@alignCast(table[ip[0].op]));
        return @call(.always_tail, handler, .{ ip, fp, mem, len, m, table });
    }
    m.ip = ip;
    m.fp = fp;
    return .yield;
}

pub fn run(m: *Machine, entry: Ip, table: Table) Exit {
    var exit: Exit = .yield;
    m.ip = entry;
    m.fp = m.stack.ptr;
    while (exit == .yield) {
        const handler: Handler = @ptrCast(@alignCast(table[m.ip[0].op]));
        exit = handler(m.ip, m.fp, m.memory.ptr, m.memory.len, m, table);
    }
    return exit;
}

pub fn NativeOf(comptime ty: ir.ValType) type {
    return switch (ty) {
        .i32 => u32,
        .i64 => u64,
        .f32 => f32,
        .f64 => f64,
        .v128 => @Vector(16, u8),
    };
}

/// Slots are 8-byte aligned; `v128` occupies two of them.
pub inline fn get(comptime T: type, fp: Fp, off: u16) T {
    return @as(*align(8) const T, @ptrCast(@alignCast(fp + off))).*;
}

pub inline fn set(comptime T: type, fp: Fp, off: u16, v: T) void {
    @as(*align(8) T, @ptrCast(@alignCast(fp + off))).* = v;
}

pub inline fn immOf(comptime T: type, bits: u64) T {
    return switch (T) {
        u32 => @truncate(bits),
        u64 => bits,
        f32 => @bitCast(@as(u32, @truncate(bits))),
        f64 => @bitCast(bits),
        else => comptime unreachable,
    };
}

/// Maps an arithmetic trap raised by `exec_math` to an exit code.
pub fn exitOf(err: VmError) Exit {
    return switch (err) {
        error.IntegerDivideByZero => .divide_by_zero,
        error.IntegerOverflow => .integer_overflow,
        error.InvalidConversionToInteger => .invalid_conversion,
        error.StackOverflow => .stack_overflow,
        error.OutOfMemory => .out_of_memory,
        else => unreachable,
    };
}

/// Relative jump by the signed instruction count in `x.w.lo`.
pub inline fn jump(ip: Ip) Ip {
    const disp: i32 = @bitCast(ip[0].x.w.lo);
    const bytes = @as(isize, disp) * @sizeOf(ir.Inst);
    return @ptrFromInt(@intFromPtr(ip) +% @as(usize, @bitCast(bytes)));
}
