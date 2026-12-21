//! Pure Layer 1 x86-64 128-bit SSE2 + POPCNT machine-code encoder & standalone ELF64 kernel emitter.
//! Encodes XMM0..XMM15 SIMD instructions (MOVDQU, PXOR, PCMPEQB, PMOVMSKB, POPCNT,
//! MOVUPS, MOVSS, SHUFPS, MULPS, ADDPS) and emits `< 2 KB` Linux x86-64 static ELF64 binaries
//! containing `sse_count_zero_u8` (16 bytes/iter) and `sse_integrate_pos_f32` (4-wide f32).

const std = @import("std");
const enc = @import("x64_enc.zig");
const elf64 = @import("elf64_enc.zig");
const lower_ir = @import("lower_ir.zig");

const Reg = enc.Reg;
const Label = enc.Label;
const Assembler = enc.Assembler;

pub const EmitError = enc.EncodeError || elf64.EmitError;

pub const Xmm = enum(u4) {
    xmm0 = 0, xmm1 = 1, xmm2 = 2, xmm3 = 3, xmm4 = 4, xmm5 = 5, xmm6 = 6, xmm7 = 7,
    xmm8 = 8, xmm9 = 9, xmm10 = 10, xmm11 = 11, xmm12 = 12, xmm13 = 13, xmm14 = 14, xmm15 = 15,

    pub inline fn low3(self: Xmm) u3 { return @truncate(@intFromEnum(self)); }
    pub inline fn hi(self: Xmm) bool { return (@intFromEnum(self) & 8) != 0; }
};

pub const SseEmitter = struct {
    a: *Assembler,

    fn rexOpt(self: SseEmitter, r: bool, b: bool) enc.EncodeError!void {
        if (r or b) try self.a.emitByte(enc.rexByte(false, r, false, b));
    }

    fn xmmMem(self: SseEmitter, prefix: ?u8, op2: u8, reg: Xmm, base: Reg, disp: i32) enc.EncodeError!void {
        if (prefix) |p| try self.a.emitByte(p);
        try self.rexOpt(reg.hi(), base.hi());
        try self.a.emitBytes(&.{ 0x0F, op2 });
        try self.a.emitMemDisp(reg.low3(), base, disp);
    }

    fn xmmReg(self: SseEmitter, prefix: ?u8, op2: u8, dst: Xmm, src: Xmm) enc.EncodeError!void {
        if (prefix) |p| try self.a.emitByte(p);
        try self.rexOpt(dst.hi(), src.hi());
        try self.a.emitBytes(&.{ 0x0F, op2, enc.modrm(3, dst.low3(), src.low3()) });
    }

    /// MOVDQU xmm, [base + disp] (F3 [REX] 0F 6F /r) & MOVDQU [base + disp], xmm (F3 [REX] 0F 7F /r)
    pub fn movdquLoad(self: SseEmitter, dst: Xmm, base: Reg, disp: i32) enc.EncodeError!void { return self.xmmMem(0xF3, 0x6F, dst, base, disp); }
    pub fn movdquStore(self: SseEmitter, base: Reg, disp: i32, src: Xmm) enc.EncodeError!void { return self.xmmMem(0xF3, 0x7F, src, base, disp); }

    /// PXOR xmm, xmm (66 [REX] 0F EF /r) & PCMPEQB xmm, xmm (66 [REX] 0F 74 /r)
    pub fn pxor(self: SseEmitter, dst: Xmm, src: Xmm) enc.EncodeError!void { return self.xmmReg(0x66, 0xEF, dst, src); }
    pub fn pcmpeqb(self: SseEmitter, dst: Xmm, src: Xmm) enc.EncodeError!void { return self.xmmReg(0x66, 0x74, dst, src); }

    /// PMOVMSKB r32, xmm (66 [REX] 0F D7 /r — extracts 16-bit byte mask, zero-extended to r64)
    pub fn pmovmskb(self: SseEmitter, dst: Reg, src: Xmm) enc.EncodeError!void {
        try self.a.emitByte(0x66);
        try self.rexOpt(dst.hi(), src.hi());
        try self.a.emitBytes(&.{ 0x0F, 0xD7, enc.modrm(3, dst.low3(), src.low3()) });
    }

    /// POPCNT r32, r32 (F3 [REX] 0F B8 /r — hardware popcount, zero-extended to r64)
    pub fn popcnt32(self: SseEmitter, dst: Reg, src: Reg) enc.EncodeError!void {
        try self.a.emitByte(0xF3);
        try self.rexOpt(dst.hi(), src.hi());
        try self.a.emitBytes(&.{ 0x0F, 0xB8, enc.modrm(3, dst.low3(), src.low3()) });
    }

    /// MOVUPS / MOVSS loads & stores (0F 10/11 and F3 0F 10/11)
    pub fn movupsLoad(self: SseEmitter, dst: Xmm, base: Reg, disp: i32) enc.EncodeError!void { return self.xmmMem(null, 0x10, dst, base, disp); }
    pub fn movupsStore(self: SseEmitter, base: Reg, disp: i32, src: Xmm) enc.EncodeError!void { return self.xmmMem(null, 0x11, src, base, disp); }
    pub fn movssLoad(self: SseEmitter, dst: Xmm, base: Reg, disp: i32) enc.EncodeError!void { return self.xmmMem(0xF3, 0x10, dst, base, disp); }
    pub fn movssStore(self: SseEmitter, base: Reg, disp: i32, src: Xmm) enc.EncodeError!void { return self.xmmMem(0xF3, 0x11, src, base, disp); }

    /// SHUFPS xmm, xmm, imm8 ([REX] 0F C6 /r ib — imm8=0x00 broadcasts lane 0 to 4 f32 lanes)
    pub fn shufps(self: SseEmitter, dst: Xmm, src: Xmm, imm8: u8) enc.EncodeError!void {
        try self.xmmReg(null, 0xC6, dst, src);
        try self.a.emitByte(imm8);
    }

    /// Packed 4-wide & scalar f32 multiply/add (0F 59/58 and F3 0F 59/58)
    pub fn mulps(self: SseEmitter, dst: Xmm, src: Xmm) enc.EncodeError!void { return self.xmmReg(null, 0x59, dst, src); }
    pub fn addps(self: SseEmitter, dst: Xmm, src: Xmm) enc.EncodeError!void { return self.xmmReg(null, 0x58, dst, src); }
    pub fn mulss(self: SseEmitter, dst: Xmm, src: Xmm) enc.EncodeError!void { return self.xmmReg(0xF3, 0x59, dst, src); }
    pub fn addss(self: SseEmitter, dst: Xmm, src: Xmm) enc.EncodeError!void { return self.xmmReg(0xF3, 0x58, dst, src); }
};

pub const SseKernelOptions = struct {
    flags: []const u8 = &lower_ir.DEFAULT_SOA_FLAGS,
    pos: [4]f32 = .{ 1.0, 2.0, 3.0, 4.0 },
    vel: [4]f32 = .{ 10.0, 20.0, 30.0, 40.0 },
    dt: f32 = 0.016,
};

/// Emits `sse_count_zero_u8(rdi = ptr, rsi = len) -> rax = zero_count`
/// 16 bytes/iter via MOVDQU + PCMPEQB + PMOVMSKB + POPCNT, plus scalar byte tail.
pub fn emitSseCountZeroU8(s: SseEmitter, label: Label) enc.EncodeError!void {
    const a = s.a;
    a.bind(label);
    const l_vec = try a.newLabel();
    const l_tail_check = try a.newLabel();
    const l_tail = try a.newLabel();
    const l_tail_next = try a.newLabel();
    const l_done = try a.newLabel();

    try a.xorReg32(.rax, .rax);
    try s.pxor(.xmm1, .xmm1);

    a.bind(l_vec);
    try a.cmpImm32(.rsi, 16);
    try a.jb(l_tail_check);
    try s.movdquLoad(.xmm0, .rdi, 0);
    try s.pcmpeqb(.xmm0, .xmm1);
    try s.pmovmskb(.rcx, .xmm0);
    try s.popcnt32(.rcx, .rcx);
    try a.addReg(.rax, .rcx);
    try a.addImm32(.rdi, 16);
    try a.subImm32(.rsi, 16);
    try a.jmp(l_vec);

    a.bind(l_tail_check);
    try a.cmpImm32(.rsi, 0);
    try a.je(l_done);
    try a.xorReg32(.rcx, .rcx);
    a.bind(l_tail);
    try a.movzxByteIdx(.rdx, .rdi, .rcx);
    try a.cmpImm32(.rdx, 0);
    try a.jne(l_tail_next);
    try a.incReg(.rax);
    a.bind(l_tail_next);
    try a.incReg(.rcx);
    try a.cmpReg(.rcx, .rsi);
    try a.jb(l_tail);

    a.bind(l_done);
    try a.ret();
}

/// Emits `sse_integrate_pos_f32(rdi = pos_ptr, rsi = vel_ptr, rdx = count, rcx = dt_ptr)`
/// Broadcasts `dt` via MOVSS + SHUFPS(0x00), then integrates 4 f32 lanes/iter via
/// MOVUPS + MULPS + ADDPS + MOVUPS, with a scalar f32 tail.
pub fn emitSseIntegratePosF32(s: SseEmitter, label: Label) enc.EncodeError!void {
    const a = s.a;
    a.bind(label);
    const l_vec4 = try a.newLabel();
    const l_tail_check = try a.newLabel();
    const l_tail = try a.newLabel();
    const l_done = try a.newLabel();

    try s.movssLoad(.xmm2, .rcx, 0);
    try s.shufps(.xmm2, .xmm2, 0x00);

    a.bind(l_vec4);
    try a.cmpImm32(.rdx, 4);
    try a.jb(l_tail_check);
    try s.movupsLoad(.xmm0, .rdi, 0);
    try s.movupsLoad(.xmm1, .rsi, 0);
    try s.mulps(.xmm1, .xmm2);
    try s.addps(.xmm0, .xmm1);
    try s.movupsStore(.rdi, 0, .xmm0);
    try a.addImm32(.rdi, 16);
    try a.addImm32(.rsi, 16);
    try a.subImm32(.rdx, 4);
    try a.jmp(l_vec4);

    a.bind(l_tail_check);
    try a.cmpImm32(.rdx, 0);
    try a.je(l_done);
    a.bind(l_tail);
    try s.movssLoad(.xmm0, .rdi, 0);
    try s.movssLoad(.xmm1, .rsi, 0);
    try s.mulss(.xmm1, .xmm2);
    try s.addss(.xmm0, .xmm1);
    try s.movssStore(.rdi, 0, .xmm0);
    try a.addImm32(.rdi, 4);
    try a.addImm32(.rsi, 4);
    try a.decReg(.rdx);
    try a.jne(l_tail);

    a.bind(l_done);
    try a.ret();
}

/// Emits a `< 2 KB` standalone Linux x86-64 ELF64 binary containing both
/// `sse_count_zero_u8` and `sse_integrate_pos_f32`, executed from `_start`
/// with Linux `SYS_write` decimal output and `SYS_exit(0)`.
pub fn emitX64SseKernelsElf(gpa: std.mem.Allocator, opts: SseKernelOptions) EmitError![]u8 {
    var rodata: std.ArrayList(u8) = .empty;
    defer rodata.deinit(gpa);

    const flags_off: u32 = @intCast(rodata.items.len);
    try rodata.appendSlice(gpa, opts.flags);
    while (rodata.items.len % 16 != 0) try rodata.append(gpa, 0);
    const pos_off: u32 = @intCast(rodata.items.len);
    for (opts.pos) |v| try rodata.appendSlice(gpa, std.mem.asBytes(&v));
    const vel_off: u32 = @intCast(rodata.items.len);
    for (opts.vel) |v| try rodata.appendSlice(gpa, std.mem.asBytes(&v));
    const dt_off: u32 = @intCast(rodata.items.len);
    try rodata.appendSlice(gpa, std.mem.asBytes(&opts.dt));

    var a = Assembler.init(gpa);
    defer a.deinit();
    const s: SseEmitter = .{ .a = &a };

    const fn_count_zero = try a.newLabel();
    const fn_integrate = try a.newLabel();
    const fn_write_u64 = try a.newLabel();

    // --- Entry Point (`_start`, offset 0 in .text) ---
    try a.pushReg(.rbp);
    try a.movReg(.rbp, .rsp);
    try a.subRsp(40); // 16-byte aligned RSP before CALLs: [rsp..+16] = pos[4], [+16..+32] = vel[4]

    try a.leaRodata(.rax, pos_off);
    try s.movupsLoad(.xmm0, .rax, 0);
    try s.movupsStore(.rsp, 0, .xmm0);
    try a.leaRodata(.rax, vel_off);
    try s.movupsLoad(.xmm1, .rax, 0);
    try s.movupsStore(.rsp, 16, .xmm1);

    try a.movReg(.rdi, .rsp);
    try a.movReg(.rsi, .rsp);
    try a.addImm32(.rsi, 16);
    try a.movImm32(.rdx, 4);
    try a.leaRodata(.rcx, dt_off);
    try a.call(fn_integrate);

    try a.leaRodata(.rdi, flags_off);
    try a.movConst64(.rsi, opts.flags.len);
    try a.call(fn_count_zero);
    try a.movReg(.rdi, .rax);
    try a.call(fn_write_u64);

    try a.addRsp(40);
    try a.popReg(.rbp);
    try a.movImm32(.rax, lower_ir.SYS_EXIT);
    try a.xorReg32(.rdi, .rdi);
    try a.syscall();

    try emitSseCountZeroU8(s, fn_count_zero);
    try emitSseIntegratePosF32(s, fn_integrate);
    try emitWriteU64Ln(&a, fn_write_u64);

    try a.patchBranches();
    const layout = try elf64.computeLayout(a.code.items.len, rodata.items.len, 0);
    try a.patchRodataRefs(layout.text_vaddr, layout.rodata_vaddr);
    return elf64.emitElf64Executable(gpa, a.code.items, rodata.items, 0);
}

fn emitWriteU64Ln(a: *Assembler, label: Label) enc.EncodeError!void {
    a.bind(label);
    const l_loop = try a.newLabel();
    try a.pushReg(.rbp);
    try a.movReg(.rbp, .rsp);
    try a.subRsp(32);
    try a.movReg(.rsi, .rbp);
    try a.decReg(.rsi);
    try a.movImm32(.rdx, '\n');
    try a.movStoreByteDisp8(.rsi, 0, .rdx);
    try a.movImm32(.r8, 1);
    try a.movImm32(.r9, 10);
    try a.movReg(.rax, .rdi);
    a.bind(l_loop);
    try a.xorReg32(.rdx, .rdx);
    try a.divReg(.r9);
    try a.addImm32(.rdx, '0');
    try a.decReg(.rsi);
    try a.movStoreByteDisp8(.rsi, 0, .rdx);
    try a.incReg(.r8);
    try a.cmpImm32(.rax, 0);
    try a.jne(l_loop);
    try a.movReg(.rdx, .r8);
    try a.movImm32(.rax, lower_ir.SYS_WRITE);
    try a.movImm32(.rdi, 1);
    try a.syscall();
    try a.addRsp(32);
    try a.popReg(.rbp);
    try a.ret();
}
