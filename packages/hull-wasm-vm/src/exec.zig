//! Module instances: linear memory, globals, the value stack, and entry calls.
//! Instructions run through the handler table built here at compile time.

const std = @import("std");
const ir = @import("ir.zig");
const eng = @import("engine.zig");
const ctrl = @import("ops_ctrl.zig");
const mem_ops = @import("ops_mem.zig");
const num = @import("ops_num.zig");
const simd = @import("ops_simd.zig");

const Value = ir.Value;
const VmError = ir.VmError;
const code = ir.code;

/// One handler per `ir.code` index; indices the decoder never emits trap.
const handlers: [code.count]*const anyopaque = blk: {
    @setEvalBranchQuota(100_000);
    var t = [_]*const anyopaque{@ptrCast(&ctrl.trapUnreachable)} ** code.count;
    for (std.enums.values(ir.W)) |w| {
        const byte = @intFromEnum(w);
        const sig = ir.numericSig(byte) orelse {
            for (std.enums.values(ir.Addr)) |a| t[code.mem(w, a)] = @ptrCast(mem_ops.access(w, a));
            continue;
        };
        if (sig.n == 1) {
            t[code.un(w)] = @ptrCast(num.unary(w));
            continue;
        }
        for (std.enums.values(ir.Mode)) |mode| t[code.bin(w, mode)] = @ptrCast(num.binary(w, mode));
        if (byte > @intFromEnum(ir.W.f64_ge)) continue;
        for ([_]bool{ false, true }) |imm| {
            for (std.enums.values(ir.Act)) |act| t[code.br(w, imm, act)] = @ptrCast(num.compareAct(w, imm, act));
        }
    }
    for (std.enums.values(ir.S)) |s| t[code.simd(s)] = @ptrCast(simd.simd(s));
    for (std.enums.values(ir.Misc)) |m| t[code.misc(m)] = @ptrCast(miscHandler(m));
    break :blk t;
};

fn miscHandler(comptime m: ir.Misc) eng.Handler {
    const V128 = eng.NativeOf(.v128);
    return switch (m) {
        .halt => &ctrl.halt,
        .unreachable_op => &ctrl.trapUnreachable,
        .jmp => &ctrl.jmp,
        .call => &ctrl.call,
        .call_indirect => &ctrl.callIndirect,
        .enter_slow => &ctrl.enterSlow,
        .ret => &ctrl.ret,
        .ret32 => ctrl.retValue(u32),
        .ret64 => ctrl.retValue(u64),
        .ret_imm => &ctrl.retImm,
        .br_nz => ctrl.truth(true, false),
        .br_z => ctrl.truth(false, false),
        .trap_nz => ctrl.truth(true, true),
        .trap_z => ctrl.truth(false, true),
        .mov32 => ctrl.mov(u32),
        .mov64 => ctrl.mov(u64),
        .mov128 => ctrl.mov(V128),
        .imm64 => &ctrl.imm64,
        .imm128 => &ctrl.imm128,
        .args2 => ctrl.args(2),
        .args3 => ctrl.args(3),
        .args4 => ctrl.args(4),
        .args5 => ctrl.args(5),
        .args6 => ctrl.args(6),
        .select32 => ctrl.select(u32),
        .select64 => ctrl.select(u64),
        .select128 => ctrl.select(V128),
        .global_get32 => ctrl.globalGet(u32),
        .global_get64 => ctrl.globalGet(u64),
        .global_get128 => ctrl.globalGet(V128),
        .global_set32 => ctrl.globalSet(u32),
        .global_set64 => ctrl.globalSet(u64),
        .global_set128 => ctrl.globalSet(V128),
        .memory_size => &mem_ops.memorySize,
        .memory_grow => &mem_ops.memoryGrow,
        .chk_shl => &mem_ops.chkShl,
        .f32_mul_add => num.fusedF32(.mul_add),
        .f32_mul_sub => num.fusedF32(.mul_sub),
        .f32_acc_add_mul => num.fusedF32(.acc_add_mul),
        .f32_acc_sub_mul => num.fusedF32(.acc_sub_mul),
        .f32_mul_add_mul => num.fusedF32(.mul_add_mul),
        .f32_mul_sub_mul => num.fusedF32(.mul_sub_mul),
        .f32_dot3 => num.fusedF32(.dot3),
        .f32_sub2 => &num.sub2,
    };
}

pub const Instance = struct {
    gpa: std.mem.Allocator,
    mod: *const ir.Module,
    initial_pages: u32,
    memory: []u8,
    globals: [][16]u8,
    stack: []align(8) u8,
    indirect_trace: ?ir.IndirectTraceHook = null,
    global_read_mask: ?[]bool = null,
    last_trap: ?eng.TrapInfo = null,

    pub fn init(gpa: std.mem.Allocator, mod: *const ir.Module) VmError!Instance {
        return initWithMinPages(gpa, mod, mod.memory_min_pages);
    }

    pub fn initWithMinPages(gpa: std.mem.Allocator, mod: *const ir.Module, min_pages_override: u32) VmError!Instance {
        if (mod.table_oob) return error.InvalidTableIndex;
        const pages: u32 = if (mod.has_memory) @max(mod.memory_min_pages, min_pages_override) else 0;
        if (pages > ir.max_memory_pages) return error.MemoryOutOfBounds;
        const memory = try gpa.alloc(u8, @as(usize, pages) * ir.page_size);
        errdefer gpa.free(memory);
        const globals = try gpa.alloc([16]u8, mod.globals.len);
        errdefer gpa.free(globals);
        const stack = try gpa.alignedAlloc(u8, .@"8", ir.initial_stack_bytes);
        errdefer gpa.free(stack);

        var inst: Instance = .{
            .gpa = gpa,
            .mod = mod,
            .initial_pages = pages,
            .memory = memory,
            .globals = globals,
            .stack = stack,
        };
        try inst.resetState();
        return inst;
    }

    pub fn deinit(self: *Instance) void {
        self.gpa.free(self.memory);
        self.gpa.free(self.globals);
        self.gpa.free(self.stack);
        self.* = undefined;
    }

    pub fn resetState(self: *Instance) VmError!void {
        self.last_trap = null;
        const target_len = @as(usize, self.initial_pages) * ir.page_size;
        // `realloc` leaves `memory` valid when it fails, so `deinit` stays safe.
        if (self.memory.len != target_len) self.memory = try self.gpa.realloc(self.memory, target_len);
        @memset(self.memory, 0);
        for (self.mod.data_segs) |seg| {
            const end = @as(usize, seg.offset) + seg.bytes.len;
            if (end > self.memory.len) return error.MemoryOutOfBounds;
            @memcpy(self.memory[seg.offset..end], seg.bytes);
        }
        for (self.mod.globals, self.globals) |g, *cell| cell.* = g.init;
    }

    pub fn call(self: *Instance, name: []const u8, args: []const Value) VmError!?Value {
        return self.callFuncIndex(try self.mod.findExportFunc(name), args);
    }

    pub fn callFuncIndex(self: *Instance, entry_idx: u32, args: []const Value) VmError!?Value {
        self.last_trap = null;
        if (entry_idx >= self.mod.funcs.len) return error.InvalidFunctionIndex;
        const f = &self.mod.funcs[entry_idx];
        const ft = self.mod.types[f.type_idx];
        if (args.len != ft.params.len) return error.ArityMismatch;
        for (args, ft.params) |arg, expected| {
            if (arg.valType() != expected) return error.TypeMismatch;
        }

        var m: eng.Machine = .{
            .gpa = self.gpa,
            .mod = self.mod,
            .memory = self.memory,
            .globals = self.globals,
            .stack = self.stack,
            .indirect_trace = self.indirect_trace,
            .global_read_mask = self.global_read_mask,
        };
        // The run may move the stack or memory, including on a trap.
        defer {
            self.memory = m.memory;
            self.stack = m.stack;
        }
        if (f.frame_bytes > m.stack.len) {
            m.growStack(f.frame_bytes) catch |err| {
                if (err == error.StackOverflow) {
                    self.last_trap = .{
                        .kind = .stack_overflow,
                        .func_idx = entry_idx,
                        .func_name = self.mod.funcName(entry_idx),
                        .pc = 0,
                    };
                }
                return err;
            };
        }
        var off: usize = 0;
        for (args) |arg| {
            writeValue(m.stack[off..], arg);
            off += arg.valType().slotBytes();
        }
        @memset(m.stack[f.zero_off..][0..f.zero_len], 0);
        const exit = eng.run(&m, f.insts.ptr, &handlers);
        if (exit != .done) {
            if (exit.toTrapKind()) |kind| {
                self.last_trap = resolveTrapInfo(self.mod, entry_idx, m.trap_ip, kind);
            }
            try exit.toError();
        }
        if (ft.results.len == 0) return null;
        return readValue(m.stack, ft.results[0]);
    }
};

fn resolveTrapInfo(mod: *const ir.Module, entry_idx: u32, trap_ip: ?eng.Ip, kind: eng.TrapKind) eng.TrapInfo {
    if (trap_ip) |ip| {
        const addr = @intFromPtr(ip);
        for (mod.funcs, 0..) |*func, fi| {
            if (func.insts.len == 0) continue;
            const start = @intFromPtr(func.insts.ptr);
            const end = start + func.insts.len * @sizeOf(ir.Inst);
            if (addr >= start and addr < end) {
                const idx: u32 = @intCast(fi);
                const pc: u32 = @intCast((addr - start) / @sizeOf(ir.Inst));
                return .{
                    .kind = kind,
                    .func_idx = idx,
                    .func_name = mod.funcName(idx),
                    .pc = pc,
                };
            }
        }
    }
    return .{
        .kind = kind,
        .func_idx = entry_idx,
        .func_name = mod.funcName(entry_idx),
        .pc = 0,
    };
}

fn writeValue(dst: []u8, v: Value) void {
    switch (v) {
        .v128 => |x| dst[0..16].* = x,
        inline .i32, .f32 => |x| dst[0..4].* = @bitCast(x),
        inline .i64, .f64 => |x| dst[0..8].* = @bitCast(x),
    }
}

fn readValue(src: []const u8, ty: ir.ValType) Value {
    return switch (ty) {
        .i32 => .{ .i32 = @bitCast(src[0..4].*) },
        .i64 => .{ .i64 = @bitCast(src[0..8].*) },
        .f32 => .{ .f32 = @bitCast(src[0..4].*) },
        .f64 => .{ .f64 = @bitCast(src[0..8].*) },
        .v128 => .{ .v128 = src[0..16].* },
    };
}
