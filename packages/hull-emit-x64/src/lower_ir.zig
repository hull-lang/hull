//! Pure Layer 1 Slab IR -> Linux x86-64 (AMD64) machine-code lowering.
//! Compiles:
//! 1. `slab_ir.machine_ir.MachineSpec` -> x86-64 2D transition-table stepper
//!    (`MOVZX` byte-table loop + dynamic state-name lookup + Linux `SYSCALL` stdout write).
//! 2. Arithmetic/loop kernel `sum_loop(N)` (64-bit register loop) + SoA `count_zero_u8(ptr, len)`.
//! 3. Inline unsigned decimal `u64` formatter using `DIV r64` on a 32-byte stack buffer.
//! Zero LLVM, zero C compiler, zero linker, zero external dependencies.

const std = @import("std");
const slab_ir = @import("hull_ir");
const enc = @import("x64_enc.zig");
const elf64 = @import("elf64_enc.zig");

const Assembler = enc.Assembler;
const MachineSpec = slab_ir.machine_ir.MachineSpec;

pub const SYS_WRITE: i32 = 1;
pub const SYS_EXIT: i32 = 60;

pub const DEFAULT_SOA_FLAGS = [_]u8{
    0, 1, 0, 0, 2, 0, 3, 0, 0, 4, 0, 5, 0, 0, 6, 0,
    7, 0, 0, 8, 0, 9, 0, 0, 1, 0, 2, 0, 0, 3, 0, 0,
};

pub const EmitOptions = struct {
    /// Optional machine name to compile (defaults to `ir.machines.items[0]` when present).
    machine_name: ?[]const u8 = null,
    /// Optional explicit event names to feed into the compiled x86-64 state-machine stepper.
    /// When null, synthesizes a deterministic walk starting from `initial_idx`.
    machine_events: ?[]const []const u8 = null,
    /// Loop count for the compiled x86-64 `sum_loop(N)` kernel.
    sum_n: u64 = 1_000_000,
    /// Byte column for the compiled x86-64 SoA `count_zero_u8` kernel.
    soa_flags: []const u8 = &DEFAULT_SOA_FLAGS,
};

pub const LowerError = enc.EncodeError || elf64.EmitError || error{
    UnknownMachine,
    UnknownEvent,
    EmptyMachine,
};

const ConstPool = struct {
    gpa: std.mem.Allocator,
    bytes: std.ArrayList(u8) = .empty,

    fn deinit(self: *ConstPool) void { self.bytes.deinit(self.gpa); }
    fn alignTo(self: *ConstPool, alignment: usize) !void {
        const rem = self.bytes.items.len % alignment;
        if (rem != 0) try self.bytes.appendNTimes(self.gpa, 0, alignment - rem);
    }
    fn addBytes(self: *ConstPool, data: []const u8) !u32 {
        const off: u32 = @intCast(self.bytes.items.len);
        try self.bytes.appendSlice(self.gpa, data);
        return off;
    }
    fn addU32(self: *ConstPool, v: u32) !void {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, v, .little);
        try self.bytes.appendSlice(self.gpa, &b);
    }
};

const MachineLayout = struct {
    header_off: u32, header_len: u32, arrow_off: u32, nl_off: u32,
    table_off: u32, events_off: u32, events_len: u32,
    state_meta_off: u32, initial_idx: u8, num_events: u32,
};

fn buildMachineRodata(
    gpa: std.mem.Allocator,
    pool: *ConstPool,
    spec: *const MachineSpec,
    opt_events: ?[]const []const u8,
) LowerError!MachineLayout {
    if (spec.states.items.len == 0) return error.EmptyMachine;

    const num_states = spec.states.items.len;
    const num_events: usize = @max(spec.events.items.len, 1);

    // Header string: "machine <Name>: "
    const header_off: u32 = @intCast(pool.bytes.items.len);
    try pool.bytes.appendSlice(gpa, "machine ");
    try pool.bytes.appendSlice(gpa, spec.name);
    try pool.bytes.appendSlice(gpa, ": ");
    const header_len: u32 = @intCast(pool.bytes.items.len - header_off);

    const arrow_off = try pool.addBytes(" -> ");
    const nl_off = try pool.addBytes("\n");

    // Dense 2D transition byte table: table[state * num_events + event] = next_state
    const table_off: u32 = @intCast(pool.bytes.items.len);
    try pool.bytes.ensureUnusedCapacity(gpa, num_states * num_events);
    for (0..num_states) |s| for (0..num_events) |_| pool.bytes.appendAssumeCapacity(@intCast(s));
    for (spec.transitions.items) |tr| if (tr.to_state) |dst| {
        if (tr.from_state < num_states and tr.event_idx < num_events)
            pool.bytes.items[table_off + @as(usize, tr.from_state) * num_events + tr.event_idx] = dst;
    };

    // Event sequence to execute in the compiled x86-64 stepper loop
    var ev_seq: std.ArrayList(u8) = .empty;
    defer ev_seq.deinit(gpa);
    if (opt_events) |ev_names| {
        for (ev_names) |ev_name| {
            const idx = spec.findEvent(ev_name) orelse return error.UnknownEvent;
            try ev_seq.append(gpa, idx);
        }
    } else {
        try synthesizeEventWalk(gpa, spec, &ev_seq);
    }
    const events_off = try pool.addBytes(ev_seq.items);

    // State name UTF-8 strings + 8-byte aligned metadata table [(u32 off, u32 len), ...]
    var name_offs = try gpa.alloc(u32, num_states);
    defer gpa.free(name_offs);
    for (spec.states.items, 0..) |st, i| name_offs[i] = try pool.addBytes(st.name);
    try pool.alignTo(8);
    const state_meta_off: u32 = @intCast(pool.bytes.items.len);
    for (spec.states.items, 0..) |st, i| {
        try pool.addU32(name_offs[i]);
        try pool.addU32(@intCast(st.name.len));
    }

    return .{
        .header_off = header_off, .header_len = header_len, .arrow_off = arrow_off, .nl_off = nl_off,
        .table_off = table_off, .events_off = events_off, .events_len = @intCast(ev_seq.items.len),
        .state_meta_off = state_meta_off, .initial_idx = spec.initial_idx, .num_events = @intCast(num_events),
    };
}

fn synthesizeEventWalk(gpa: std.mem.Allocator, spec: *const MachineSpec, out: *std.ArrayList(u8)) !void {
    if (spec.states.items.len == 0 or spec.transitions.items.len == 0) return;
    var visited = [_]bool{false} ** 256;
    var used_edge = [_]bool{false} ** 256;
    var cur: u8 = spec.initial_idx;
    visited[cur] = true;

    for (0..16) |_| {
        if (cur < spec.states.items.len and spec.states.items[cur].is_terminal) break;
        var chosen: ?usize = null;
        for (spec.transitions.items, 0..) |tr, ti| {
            if (ti >= 256 or tr.from_state != cur) continue;
            const dst = tr.to_state orelse continue;
            if (!visited[dst]) { chosen = ti; break; }
            if (chosen == null and !used_edge[ti]) chosen = ti;
        }
        const ti = chosen orelse break;
        used_edge[ti] = true;
        const tr = spec.transitions.items[ti];
        try out.append(gpa, tr.event_idx);
        cur = tr.to_state.?;
        visited[cur] = true;
    }
}

fn emitWriteConst(a: *Assembler, fn_write: enc.Label, rodata_off: u32, len: u32) !void {
    try a.leaRodata(.rsi, rodata_off);
    try a.movConst64(.rdx, len);
    try a.call(fn_write);
}

/// Lowers `ir` (machine spec + arithmetic & SoA kernels) directly into a standalone
/// Linux x86-64 static ELF64 executable buffer. Caller owns the returned bytes.
pub fn lowerIrToX64Elf64(
    gpa: std.mem.Allocator,
    ir: *const slab_ir.IrModule,
    opts: EmitOptions,
) LowerError![]u8 {
    var pool: ConstPool = .{ .gpa = gpa };
    defer pool.deinit();

    const maybe_machine: ?*const MachineSpec = if (opts.machine_name) |mname|
        (ir.findMachine(mname) orelse return error.UnknownMachine)
    else if (ir.machines.items.len > 0) &ir.machines.items[0] else null;

    const m_layout: ?MachineLayout = if (maybe_machine) |spec|
        try buildMachineRodata(gpa, &pool, spec, opts.machine_events)
    else null;

    const sum_prefix_off = try pool.addBytes("sum_loop(");
    const eq_sep_off = try pool.addBytes(") = ");
    const cz_prefix_off = try pool.addBytes("count_zero_u8(");
    const nl_off = try pool.addBytes("\n");
    const soa_off = try pool.addBytes(opts.soa_flags);

    var a = Assembler.init(gpa);
    defer a.deinit();

    const fn_write = try a.newLabel();
    const fn_step_machine = try a.newLabel();
    const fn_write_state = try a.newLabel();
    const fn_sum_loop = try a.newLabel();
    const fn_count_zero_u8 = try a.newLabel();
    const fn_write_u64 = try a.newLabel();

    // --- Entry Point (`_start`, offset 0 in .text) ---
    // 1. Run compiled Slab state-machine stepper (if IR contains a machine)
    if (m_layout) |ml| {
        // Callee-saved regs across helpers & SYSCALL:
        // rbx = rodata_base, r12 = state_meta_ptr, r13 = cur_state,
        // r14 = ev_idx, r15 = events_ptr, rbp = table_ptr
        try a.leaRodata(.rbx, 0);
        try a.leaRodata(.r12, ml.state_meta_off);
        try a.movConst64(.r13, ml.initial_idx);
        try a.xorReg32(.r14, .r14);
        try a.leaRodata(.r15, ml.events_off);
        try a.leaRodata(.rbp, ml.table_off);

        try emitWriteConst(&a, fn_write, ml.header_off, ml.header_len);
        try a.movReg(.rdi, .r13);
        try a.call(fn_write_state);

        if (ml.events_len > 0) {
            const l_step = try a.newLabel();
            a.bind(l_step);
            try a.movzxByteIdx(.rsi, .r15, .r14);
            try a.movReg(.rdi, .r13);
            try a.movConst64(.rdx, ml.num_events);
            try a.movReg(.rcx, .rbp);
            try a.call(fn_step_machine);
            try a.movReg(.r13, .rax);

            try emitWriteConst(&a, fn_write, ml.arrow_off, 4);
            try a.movReg(.rdi, .r13);
            try a.call(fn_write_state);

            try a.incReg(.r14);
            try a.cmpImm32(.r14, @intCast(ml.events_len));
            try a.jb(l_step);
        }
        try emitWriteConst(&a, fn_write, ml.nl_off, 1);
    }

    // 2. Run compiled `sum_loop(sum_n)` kernel
    try emitWriteConst(&a, fn_write, sum_prefix_off, 9);
    try a.movConst64(.rdi, opts.sum_n);
    try a.call(fn_write_u64);
    try emitWriteConst(&a, fn_write, eq_sep_off, 4);
    try a.movConst64(.rdi, opts.sum_n);
    try a.call(fn_sum_loop);
    try a.movReg(.rdi, .rax);
    try a.call(fn_write_u64);
    try emitWriteConst(&a, fn_write, nl_off, 1);

    // 3. Run compiled SoA `count_zero_u8(soa_flags, len)` kernel
    try emitWriteConst(&a, fn_write, cz_prefix_off, 14);
    try a.movConst64(.rdi, opts.soa_flags.len);
    try a.call(fn_write_u64);
    try emitWriteConst(&a, fn_write, eq_sep_off, 4);
    try a.leaRodata(.rdi, soa_off);
    try a.movConst64(.rsi, opts.soa_flags.len);
    try a.call(fn_count_zero_u8);
    try a.movReg(.rdi, .rax);
    try a.call(fn_write_u64);
    try emitWriteConst(&a, fn_write, nl_off, 1);

    // Linux SYS_exit(0): rax=60, rdi=0, syscall
    try a.movImm32(.rax, SYS_EXIT);
    try a.xorReg32(.rdi, .rdi);
    try a.syscall();

    // --- Helper: fn_write(rsi = ptr, rdx = len) via Linux SYS_write (1) ---
    a.bind(fn_write);
    try a.movImm32(.rax, SYS_WRITE);
    try a.movImm32(.rdi, 1); // stdout fd = 1
    try a.syscall();
    try a.ret();

    // --- Kernel: fn_step_machine(rdi=state, rsi=ev, rdx=num_ev, rcx=table) -> rax ---
    a.bind(fn_step_machine);
    try a.movReg(.rax, .rdi);
    try a.imulReg(.rax, .rdx);
    try a.addReg(.rax, .rsi);
    try a.movzxByteIdx(.rax, .rcx, .rax);
    try a.ret();

    // --- Helper: fn_write_state(rdi = state_idx) [rbx=rodata_base, r12=state_meta] ---
    a.bind(fn_write_state);
    try a.movReg(.rax, .rdi);
    try a.movImm32(.rcx, 8);
    try a.imulReg(.rax, .rcx);
    try a.addReg(.rax, .r12);
    try a.movLoad32Disp8(.rsi, .rax, 0);
    try a.movLoad32Disp8(.rdx, .rax, 4);
    try a.addReg(.rsi, .rbx);
    try a.call(fn_write);
    try a.ret();

    // --- Kernel: fn_sum_loop(rdi = n) -> rax = sum(1..=n) ---
    a.bind(fn_sum_loop);
    const l_sum_loop = try a.newLabel();
    const l_sum_done = try a.newLabel();
    try a.xorReg32(.rax, .rax);
    try a.cmpImm32(.rdi, 0);
    try a.je(l_sum_done);
    try a.movImm32(.rcx, 1);
    a.bind(l_sum_loop);
    try a.addReg(.rax, .rcx);
    try a.incReg(.rcx);
    try a.cmpReg(.rcx, .rdi);
    try a.jbe(l_sum_loop);
    a.bind(l_sum_done);
    try a.ret();

    // --- Kernel: fn_count_zero_u8(rdi = ptr, rsi = len) -> rax = count ---
    a.bind(fn_count_zero_u8);
    const l_cz_loop = try a.newLabel();
    const l_cz_next = try a.newLabel();
    const l_cz_done = try a.newLabel();
    try a.xorReg32(.rax, .rax);
    try a.xorReg32(.rcx, .rcx);
    try a.cmpImm32(.rsi, 0);
    try a.je(l_cz_done);
    a.bind(l_cz_loop);
    try a.movzxByteIdx(.rdx, .rdi, .rcx);
    try a.cmpImm32(.rdx, 0);
    try a.jne(l_cz_next);
    try a.incReg(.rax);
    a.bind(l_cz_next);
    try a.incReg(.rcx);
    try a.cmpReg(.rcx, .rsi);
    try a.jb(l_cz_loop);
    a.bind(l_cz_done);
    try a.ret();

    // --- Helper: fn_write_u64(rdi = val) formats unsigned decimal on stack and writes ---
    a.bind(fn_write_u64);
    const l_dec_loop = try a.newLabel();
    try a.pushReg(.rbp);
    try a.movReg(.rbp, .rsp);
    try a.subRsp(32);
    try a.movReg(.rsi, .rbp);
    try a.xorReg32(.r8, .r8);
    try a.movImm32(.r9, 10);
    try a.movReg(.rax, .rdi);
    a.bind(l_dec_loop);
    try a.xorReg32(.rdx, .rdx);
    try a.divReg(.r9);
    try a.addImm32(.rdx, 48);
    try a.decReg(.rsi);
    try a.movStoreByteDisp8(.rsi, 0, .rdx);
    try a.incReg(.r8);
    try a.cmpImm32(.rax, 0);
    try a.jne(l_dec_loop);
    try a.movReg(.rdx, .r8);
    try a.call(fn_write);
    try a.addRsp(32);
    try a.popReg(.rbp);
    try a.ret();

    // Patch all rel32 branch/call targets & RIP-relative .rodata LEA offsets
    try a.patchBranches();
    const layout = try elf64.computeLayout(a.code.items.len, pool.bytes.items.len, 0);
    try a.patchRodataRefs(layout.text_vaddr, layout.rodata_vaddr);

    return elf64.emitElf64Executable(gpa, a.code.items, pool.bytes.items, 0);
}
