//! Pure Layer 1 Slab IR -> AArch64 (ARM64) machine-code lowering.
//! Compiles:
//! 1. `slab_ir.machine_ir.MachineSpec` -> ARM64 byte-table state-machine stepper
//!    (`LDRB` transition-table loop + dynamic state-name lookup + Darwin `SVC #0x80` stdout write).
//! 2. Arithmetic/loop kernel `sum_loop(N)` (64-bit register loop) + SoA `count_zero_u8(ptr, len)`.
//! Zero LLVM, zero C compiler, zero external dependencies.

const std = @import("std");
const slab_ir = @import("hull_ir");
const enc = @import("arm64_enc.zig");
const macho = @import("macho_enc.zig");

const Reg = enc.Reg;
const Assembler = enc.Assembler;
const MachineSpec = slab_ir.machine_ir.MachineSpec;

pub const DEFAULT_SOA_FLAGS = [_]u8{
    0, 1, 0, 0, 2, 0, 3, 0, 0, 4, 0, 5, 0, 0, 6, 0,
    7, 0, 0, 8, 0, 9, 0, 0, 1, 0, 2, 0, 0, 3, 0, 0,
};

pub const EmitOptions = struct {
    /// Optional machine name to compile (defaults to `ir.machines.items[0]` when present).
    machine_name: ?[]const u8 = null,
    /// Optional explicit event names to feed into the compiled ARM64 state-machine stepper.
    /// When null, synthesizes a deterministic walk starting from `initial_idx`.
    machine_events: ?[]const []const u8 = null,
    /// Loop count for the compiled ARM64 `sum_loop(N)` kernel.
    sum_n: u64 = 1_000_000,
    /// Byte column for the compiled ARM64 SoA `count_zero_u8` kernel.
    soa_flags: []const u8 = &DEFAULT_SOA_FLAGS,
};

pub const LowerError = enc.EncodeError || macho.EmitError || error{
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

    // Event sequence to execute in the compiled ARM64 stepper loop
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
    for (spec.states.items, 0..) |st, i| {
        name_offs[i] = try pool.addBytes(st.name);
    }
    try pool.alignTo(8);
    const state_meta_off: u32 = @intCast(pool.bytes.items.len);
    for (spec.states.items, 0..) |st, i| {
        try pool.addU32(name_offs[i]);
        try pool.addU32(@intCast(st.name.len));
    }

    return .{
        .header_off = header_off,
        .header_len = header_len,
        .arrow_off = arrow_off,
        .nl_off = nl_off,
        .table_off = table_off,
        .events_off = events_off,
        .events_len = @intCast(ev_seq.items.len),
        .state_meta_off = state_meta_off,
        .initial_idx = spec.initial_idx,
        .num_events = @intCast(num_events),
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
            if (!visited[dst]) {
                chosen = ti;
                break;
            }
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

fn emitWriteConst(a: *Assembler, fn_write: enc.Label, const_off: u32, len: u32) !void {
    try a.adrConst(.x1, const_off);
    try a.movImm64(.x2, len);
    try a.bl(fn_write);
}

/// Lowers `ir` (machine spec + arithmetic & SoA kernels) directly into an executable
/// macOS ARM64 Mach-O binary buffer. Caller owns the returned bytes.
pub fn lowerIrToArm64MachO(
    gpa: std.mem.Allocator,
    ir: *const slab_ir.IrModule,
    opts: EmitOptions,
) LowerError![]u8 {
    var pool: ConstPool = .{ .gpa = gpa };
    defer pool.deinit();

    const maybe_machine: ?*const MachineSpec = if (opts.machine_name) |mname|
        (ir.findMachine(mname) orelse return error.UnknownMachine)
    else if (ir.machines.items.len > 0)
        &ir.machines.items[0]
    else
        null;

    const m_layout: ?MachineLayout = if (maybe_machine) |spec|
        try buildMachineRodata(gpa, &pool, spec, opts.machine_events)
    else
        null;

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

    // --- Entry Point (`_start`, offset 0 in __text) ---
    try a.stpPre64(.fp, .lr, .sp_zr, -16);
    try a.addImm(.fp, .sp_zr, 0);

    // 1. Run compiled Slab state-machine stepper (if IR contains a machine)
    if (m_layout) |ml| {
        try a.adrConst(.x19, 0);
        try a.adrConst(.x20, ml.state_meta_off);
        try a.movImm64(.x21, ml.initial_idx);
        try a.movz(.x22, 0, 0);
        try a.adrConst(.x23, ml.events_off);
        try a.movImm64(.x24, ml.events_len);
        try a.adrConst(.x25, ml.table_off);
        try a.movImm64(.x26, ml.num_events);

        try emitWriteConst(&a, fn_write, ml.header_off, ml.header_len);
        try a.movReg(.x0, .x21);
        try a.bl(fn_write_state);

        if (ml.events_len > 0) {
            const l_step = try a.newLabel();
            a.bind(l_step);
            try a.ldrbReg(.x1, .x23, .x22);
            try a.movReg(.x0, .x21);
            try a.movReg(.x2, .x26);
            try a.movReg(.x3, .x25);
            try a.bl(fn_step_machine);
            try a.movReg(.x21, .x0);

            try emitWriteConst(&a, fn_write, ml.arrow_off, 4);
            try a.movReg(.x0, .x21);
            try a.bl(fn_write_state);

            try a.addImm(.x22, .x22, 1);
            try a.cmpReg(.x22, .x24);
            try a.bCond(.lt, l_step);
        }
        try emitWriteConst(&a, fn_write, ml.nl_off, 1);
    }

    // 2. Run compiled `sum_loop(sum_n)` kernel
    try emitWriteConst(&a, fn_write, sum_prefix_off, 9);
    try a.movImm64(.x0, opts.sum_n);
    try a.bl(fn_write_u64);
    try emitWriteConst(&a, fn_write, eq_sep_off, 4);
    try a.movImm64(.x0, opts.sum_n);
    try a.bl(fn_sum_loop);
    try a.bl(fn_write_u64);
    try emitWriteConst(&a, fn_write, nl_off, 1);

    // 3. Run compiled SoA `count_zero_u8(soa_flags, len)` kernel
    try emitWriteConst(&a, fn_write, cz_prefix_off, 14);
    try a.movImm64(.x0, opts.soa_flags.len);
    try a.bl(fn_write_u64);
    try emitWriteConst(&a, fn_write, eq_sep_off, 4);
    try a.adrConst(.x0, soa_off);
    try a.movImm64(.x1, opts.soa_flags.len);
    try a.bl(fn_count_zero_u8);
    try a.bl(fn_write_u64);
    try emitWriteConst(&a, fn_write, nl_off, 1);

    // Darwin SYS_exit(0) via SVC #0x80
    try a.movz(.x0, 0, 0);
    try a.movz(.x16, 1, 0);
    try a.svcDarwin();
    try a.ldpPost64(.fp, .lr, .sp_zr, 16);
    try a.ret();

    // --- Helper: fn_write(x1 = ptr, x2 = len) via Darwin SYS_write (4) ---
    a.bind(fn_write);
    try a.movz(.x0, 1, 0);
    try a.movz(.x16, 4, 0);
    try a.svcDarwin();
    try a.ret();

    // --- Kernel: fn_step_machine(x0=state, x1=ev, x2=num_ev, x3=table) -> x0 ---
    a.bind(fn_step_machine);
    try a.mul(.x4, .x0, .x2);
    try a.addReg(.x4, .x4, .x1);
    try a.ldrbReg(.x0, .x3, .x4);
    try a.ret();

    // --- Helper: fn_write_state(x0 = state_idx) [x19=const_base, x20=meta_ptr] ---
    a.bind(fn_write_state);
    try a.stpPre64(.fp, .lr, .sp_zr, -16);
    try a.movz(.x3, 8, 0);
    try a.mul(.x4, .x0, .x3);
    try a.addReg(.x4, .x20, .x4);
    try a.ldr32(.x1, .x4, 0);
    try a.ldr32(.x2, .x4, 4);
    try a.addReg(.x1, .x19, .x1);
    try a.bl(fn_write);
    try a.ldpPost64(.fp, .lr, .sp_zr, 16);
    try a.ret();

    // --- Kernel: fn_sum_loop(x0 = n) -> x0 = sum(1..=n) ---
    a.bind(fn_sum_loop);
    const l_sum_loop = try a.newLabel();
    const l_sum_done = try a.newLabel();
    try a.movz(.x1, 0, 0);
    try a.movz(.x2, 1, 0);
    try a.cbz(true, .x0, l_sum_done);
    a.bind(l_sum_loop);
    try a.addReg(.x1, .x1, .x2);
    try a.addImm(.x2, .x2, 1);
    try a.cmpReg(.x2, .x0);
    try a.bCond(.le, l_sum_loop);
    a.bind(l_sum_done);
    try a.movReg(.x0, .x1);
    try a.ret();

    // --- Kernel: fn_count_zero_u8(x0 = ptr, x1 = len) -> x0 = count ---
    a.bind(fn_count_zero_u8);
    const l_cz_loop = try a.newLabel();
    const l_cz_next = try a.newLabel();
    const l_cz_done = try a.newLabel();
    try a.movz(.x2, 0, 0);
    try a.movz(.x3, 0, 0);
    try a.cbz(true, .x1, l_cz_done);
    a.bind(l_cz_loop);
    try a.ldrbReg(.x4, .x0, .x3);
    try a.cbnz(false, .x4, l_cz_next);
    try a.addImm(.x2, .x2, 1);
    a.bind(l_cz_next);
    try a.addImm(.x3, .x3, 1);
    try a.cmpReg(.x3, .x1);
    try a.bCond(.lt, l_cz_loop);
    a.bind(l_cz_done);
    try a.movReg(.x0, .x2);
    try a.ret();

    // --- Helper: fn_write_u64(x0 = val) formats decimal on stack and writes ---
    a.bind(fn_write_u64);
    const l_dec_loop = try a.newLabel();
    try a.stpPre64(.fp, .lr, .sp_zr, -16);
    try a.subImm(.sp_zr, .sp_zr, 32);
    try a.addImm(.x1, .sp_zr, 32);
    try a.movz(.x2, 0, 0);
    try a.movz(.x3, 10, 0);
    a.bind(l_dec_loop);
    try a.udiv(.x4, .x0, .x3);
    try a.msub(.x5, .x4, .x3, .x0);
    try a.addImm(.x5, .x5, 48);
    try a.subImm(.x1, .x1, 1);
    try a.strb(.x5, .x1, 0);
    try a.addImm(.x2, .x2, 1);
    try a.movReg(.x0, .x4);
    try a.cbnz(true, .x0, l_dec_loop);
    try a.bl(fn_write);
    try a.addImm(.sp_zr, .sp_zr, 32);
    try a.ldpPost64(.fp, .lr, .sp_zr, 16);
    try a.ret();

    // Patch all branch & PC-relative __const ADR offsets in one pass
    try a.patchBranches();
    const const_rel_from_text: u32 = @intCast(macho.alignUp(a.code.items.len, 8));
    try a.patchConstRefs(const_rel_from_text);

    return macho.emitMachOExecutable(gpa, a.code.items, pool.bytes.items, 0);
}
