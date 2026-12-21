//! Pure Layer 1 Linux x86-64 runtime helpers & `_start` call harness for Slab Core.
//! Emits minimal Linux syscall stubs on demand:
//! - `SYS_mmap` (9) anonymous RW buffer allocation (`PROT_READ|PROT_WRITE`, `MAP_PRIVATE|MAP_ANON`)
//! - `SYS_open` (2) / `SYS_read` (0) / `SYS_close` (3) CLI `argv[1]` file loader (`read_cli_file`)
//! - `SYS_write` (1) short-write-safe raw stdout buffer loop (`print_out_buf`)
//! - `SYS_write` (1) signed 64-bit decimal + `\n` formatter
//! Zero LLVM, zero clang, zero external linker, zero `slab_sys`.

const std = @import("std");
const enc = @import("x64_enc.zig");
const elf64 = @import("elf64_enc.zig");
const core_x64 = @import("core_x64.zig");

const Reg = enc.Reg;
const Label = enc.Label;
const Assembler = enc.Assembler;

pub const SYS_READ: i32 = 0;
pub const SYS_WRITE: i32 = 1;
pub const SYS_OPEN: i32 = 2;
pub const SYS_CLOSE: i32 = 3;
pub const SYS_MMAP: i32 = 9;
pub const SYS_EXIT: i32 = 60;
pub const PROT_READ_WRITE: i32 = 3;
pub const MAP_PRIVATE_ANON: i32 = 0x22;
pub const DEFAULT_CLI_IN_BUF_SIZE: usize = 262_144;

pub const ARG_REGS = [_]Reg{ .rdi, .rsi, .rdx, .rcx, .r8, .r9 };

pub const RuntimeLabels = struct {
    write_i64: ?Label = null,
    mmap: ?Label = null,
    write_buf: ?Label = null,
    read_cli_file: ?Label = null,
};

pub fn emitImmI64(a: *Assembler, dst: Reg, val: i64) enc.EncodeError!void {
    if (val == 0) return a.xorReg32(dst, dst);
    if (val >= std.math.minInt(i32) and val <= std.math.maxInt(i32)) return a.movImm32(dst, @intCast(val));
    return a.movImm64(dst, @bitCast(val));
}

/// Emits one `_start` call sequence: optional CLI file load (`argv[1]` via Linux `SYS_open`/
/// `SYS_read`/`SYS_close`), optional `SYS_mmap` writable output buffer allocation, SysV AMD64
/// argument setup (`(in_ptr, in_len, out_ptr, ...args)`), function `CALL`, and stdout output
/// (raw `out_buf[0..out_len]` or signed decimal `i64` + `\n`).
pub fn emitEntryCall(
    a: *Assembler,
    cs: core_x64.CoreCall,
    fn_label: Label,
    slice_off: ?u32,
    rt: RuntimeLabels,
) (enc.EncodeError || elf64.EmitError)!void {
    if (cs.read_cli_file) {
        const raw_in = if (cs.in_buf_size > 0) cs.in_buf_size else DEFAULT_CLI_IN_BUF_SIZE;
        const in_mmap_len = try elf64.alignUpChecked(raw_in, elf64.PAGE_SIZE);
        try a.movReg(.rdi, .r14); // argc
        try a.movReg(.rsi, .r15); // argv[1]
        try a.movConst64(.rdx, in_mmap_len);
        try a.call(rt.read_cli_file.?);
        try a.movReg(.r12, .rax); // in_ptr
        try a.movReg(.r13, .rdx); // total_bytes_read
    }

    if (cs.out_buf_size > 0) {
        const mmap_len = try elf64.alignUpChecked(cs.out_buf_size, elf64.PAGE_SIZE);
        try a.movConst64(.rdi, mmap_len);
        try a.call(rt.mmap.?);
        try a.movReg(.rbx, .rax);
    }

    var arg_base: usize = 0;
    if (cs.read_cli_file) {
        try a.movReg(.rdi, .r12);
        try a.movReg(.rsi, .r13);
        arg_base = 2;
    } else if (slice_off) |off| {
        try a.leaRodata(.rdi, off);
        try a.movConst64(.rsi, cs.const_slice.?.len);
        arg_base = 2;
    }
    if (cs.out_buf_size > 0) {
        try a.movReg(ARG_REGS[arg_base], .rbx);
        arg_base += 1;
    }
    for (cs.args, 0..) |val, ai| {
        try emitImmI64(a, ARG_REGS[arg_base + ai], val);
    }

    try a.call(fn_label);
    if (cs.print_out_buf) {
        try a.movReg(.rdi, .rbx);
        try a.movReg(.rsi, .rax);
        try a.call(rt.write_buf.?);
    } else {
        try a.movReg(.rdi, .rax);
        try a.call(rt.write_i64.?);
    }
}

/// Emits all requested Linux x86-64 runtime helper subroutines.
pub fn emitHelpers(a: *Assembler, rt: RuntimeLabels) enc.EncodeError!void {
    if (rt.write_i64) |lbl| try emitWriteI64Ln(a, lbl);
    if (rt.mmap) |lbl| try emitMmapHelper(a, lbl);
    if (rt.write_buf) |lbl| try emitWriteBufHelper(a, lbl);
    if (rt.read_cli_file) |lbl| try emitReadCliFileHelper(a, lbl, rt.mmap.?);
}

/// fn_mmap(rdi = size) -> rax = writable anonymous RW buffer via Linux SYS_mmap (9).
/// Exits immediately with status 1 if the kernel returns `-errno` (`rax >= -4095` unsigned).
fn emitMmapHelper(a: *Assembler, label: Label) enc.EncodeError!void {
    a.bind(label);
    const l_ok = try a.newLabel();
    try a.movReg(.rsi, .rdi); // length = size
    try a.xorReg32(.rdi, .rdi); // addr = NULL
    try a.movImm32(.rdx, PROT_READ_WRITE); // PROT_READ | PROT_WRITE (3)
    try a.movImm32(.r10, MAP_PRIVATE_ANON); // MAP_PRIVATE | MAP_ANON (0x22)
    try a.movImm32(.r8, -1); // fd = -1
    try a.xorReg32(.r9, .r9); // offset = 0
    try a.movImm32(.rax, SYS_MMAP); // Linux SYS_mmap = 9
    try a.syscall();
    try a.cmpImm32(.rax, -4095);
    try a.jb(l_ok);
    try a.movImm32(.rax, SYS_EXIT);
    try a.movImm32(.rdi, 1);
    try a.syscall();
    a.bind(l_ok);
    try a.ret();
}

/// fn_write_buf(rdi = ptr, rsi = len): writes exact `len` bytes to stdout (fd 1) via
/// Linux SYS_write (1), looping cleanly across short writes and handling `len <= 0`.
fn emitWriteBufHelper(a: *Assembler, label: Label) enc.EncodeError!void {
    a.bind(label);
    const l_loop = try a.newLabel();
    const l_done = try a.newLabel();
    try a.pushReg(.r12);
    try a.pushReg(.r13);
    try a.movReg(.r12, .rdi);
    try a.movReg(.r13, .rsi);
    try a.cmpImm32(.r13, 0);
    try a.jle(l_done);
    a.bind(l_loop);
    try a.movImm32(.rax, SYS_WRITE);
    try a.movImm32(.rdi, 1); // stdout fd = 1
    try a.movReg(.rsi, .r12);
    try a.movReg(.rdx, .r13);
    try a.syscall();
    try a.cmpImm32(.rax, 0);
    try a.jle(l_done);
    try a.addReg(.r12, .rax);
    try a.subReg(.r13, .rax);
    try a.cmpImm32(.r13, 0);
    try a.jg(l_loop);
    a.bind(l_done);
    try a.popReg(.r13);
    try a.popReg(.r12);
    try a.ret();
}

/// fn_write_i64(rdi = val): formats signed 64-bit decimal + `\n` on stack and writes via SYS_write.
fn emitWriteI64Ln(a: *Assembler, label: Label) enc.EncodeError!void {
    a.bind(label);
    const l_pos = try a.newLabel();
    const l_loop = try a.newLabel();
    const l_write = try a.newLabel();
    try a.pushReg(.rbp);
    try a.movReg(.rbp, .rsp);
    try a.subRsp(32);
    try a.movReg(.rsi, .rbp);
    try a.decReg(.rsi);
    try a.movImm32(.rdx, '\n');
    try a.movStoreByteDisp8(.rsi, 0, .rdx);
    try a.movImm32(.r8, 1);
    try a.xorReg32(.r10, .r10);
    try a.movReg(.rax, .rdi);
    try a.cmpImm32(.rax, 0);
    try a.jge(l_pos);
    try a.movImm32(.r10, 1);
    try a.negReg(.rax);
    a.bind(l_pos);
    try a.movImm32(.r9, 10);
    a.bind(l_loop);
    try a.xorReg32(.rdx, .rdx);
    try a.divReg(.r9);
    try a.addImm32(.rdx, '0');
    try a.decReg(.rsi);
    try a.movStoreByteDisp8(.rsi, 0, .rdx);
    try a.incReg(.r8);
    try a.cmpImm32(.rax, 0);
    try a.jne(l_loop);
    try a.cmpImm32(.r10, 0);
    try a.je(l_write);
    try a.decReg(.rsi);
    try a.movImm32(.rdx, '-');
    try a.movStoreByteDisp8(.rsi, 0, .rdx);
    try a.incReg(.r8);
    a.bind(l_write);
    try a.movReg(.rdx, .r8);
    try a.movImm32(.rax, SYS_WRITE);
    try a.movImm32(.rdi, 1);
    try a.syscall();
    try a.addRsp(32);
    try a.popReg(.rbp);
    try a.ret();
}

/// fn_read_cli_file(rdi = argc, rsi = argv[1], rdx = in_buf_cap) -> (rax = in_ptr, rdx = total_bytes_read).
/// Validates `argc >= 2` (exits 2 otherwise), opens `argv[1]` O_RDONLY via Linux `SYS_open` (2;
/// exits 3 on `rax >= -4095` unsigned), maps `in_buf_cap` via `mmap_lbl`, loops `SYS_read` (0)
/// until EOF or buffer full (closes fd + exits 4 on `-errno`), and closes fd via `SYS_close` (3).
fn emitReadCliFileHelper(a: *Assembler, label: Label, mmap_lbl: Label) enc.EncodeError!void {
    a.bind(label);
    const l_has_arg = try a.newLabel();
    const l_open_fail = try a.newLabel();
    const l_read_loop = try a.newLabel();
    const l_read_err = try a.newLabel();
    const l_read_done = try a.newLabel();

    try a.cmpImm32(.rdi, 2);
    try a.jge(l_has_arg);
    try a.movImm32(.rax, SYS_EXIT);
    try a.movImm32(.rdi, 2); // exit(2): missing input file argument
    try a.syscall();

    a.bind(l_has_arg);
    try a.pushReg(.rbp);
    try a.pushReg(.r12);
    try a.pushReg(.r13);
    try a.pushReg(.r14);
    try a.pushReg(.r15);
    try a.movReg(.r12, .rdx); // r12 = in_buf_cap

    try a.movReg(.rdi, .rsi); // filename = argv[1]
    try a.xorReg32(.rsi, .rsi); // flags = O_RDONLY (0)
    try a.xorReg32(.rdx, .rdx); // mode = 0
    try a.movImm32(.rax, SYS_OPEN); // Linux SYS_open = 2
    try a.syscall();
    try a.cmpImm32(.rax, -4095);
    try a.jae(l_open_fail);

    try a.movReg(.r13, .rax); // r13 = fd
    try a.movReg(.rdi, .r12); // len = in_buf_cap
    try a.call(mmap_lbl);
    try a.movReg(.r14, .rax); // r14 = in_buf_base
    try a.xorReg32(.r15, .r15); // r15 = total_bytes_read

    a.bind(l_read_loop);
    try a.movReg(.rdx, .r12);
    try a.subReg(.rdx, .r15); // rem = in_buf_cap - total_bytes_read
    try a.cmpImm32(.rdx, 0);
    try a.jle(l_read_done);
    try a.movReg(.rdi, .r13); // fd
    try a.movReg(.rsi, .r14);
    try a.addReg(.rsi, .r15); // cur = in_buf_base + total_bytes_read
    try a.movImm32(.rax, SYS_READ); // Linux SYS_read = 0
    try a.syscall();
    try a.cmpImm32(.rax, -4095);
    try a.jae(l_read_err);
    try a.cmpImm32(.rax, 0);
    try a.je(l_read_done); // EOF
    try a.addReg(.r15, .rax);
    try a.jmp(l_read_loop);

    a.bind(l_open_fail);
    try a.movImm32(.rax, SYS_EXIT);
    try a.movImm32(.rdi, 3); // exit(3): open failed
    try a.syscall();

    a.bind(l_read_err);
    try a.movReg(.rdi, .r13);
    try a.movImm32(.rax, SYS_CLOSE); // Linux SYS_close = 3
    try a.syscall();
    try a.movImm32(.rax, SYS_EXIT);
    try a.movImm32(.rdi, 4); // exit(4): read failed
    try a.syscall();

    a.bind(l_read_done);
    try a.movReg(.rdi, .r13);
    try a.movImm32(.rax, SYS_CLOSE); // Linux SYS_close = 3
    try a.syscall();
    try a.movReg(.rax, .r14); // return in_ptr
    try a.movReg(.rdx, .r15); // return total_bytes_read
    try a.popReg(.r15);
    try a.popReg(.r14);
    try a.popReg(.r13);
    try a.popReg(.r12);
    try a.popReg(.rbp);
    try a.ret();
}
