//! Pure Layer 1 x86-64 (AMD64) machine-code encoder.
//! Zero external dependencies, zero LLVM, zero C compiler, zero linker.
//! Encodes REX.W/R/X/B prefixes, ModR/M + SIB addressing, RIP-relative LEA,
//! Linux SYSCALL, and single-pass forward/backward rel32 branch & call patching.

const std = @import("std");

pub const Reg = enum(u4) {
    rax = 0, rcx = 1, rdx = 2, rbx = 3, rsp = 4, rbp = 5, rsi = 6, rdi = 7,
    r8 = 8, r9 = 9, r10 = 10, r11 = 11, r12 = 12, r13 = 13, r14 = 14, r15 = 15,

    pub inline fn low3(self: Reg) u3 { return @truncate(@intFromEnum(self)); }
    pub inline fn hi(self: Reg) bool { return (@intFromEnum(self) & 8) != 0; }
};

pub const Cond = enum(u4) {
    jb = 0x2, jae = 0x3, je = 0x4, jne = 0x5, jbe = 0x6, ja = 0x7,
    jl = 0xC, jge = 0xD, jle = 0xE, jg = 0xF,

    pub inline fn invert(self: Cond) Cond { return @enumFromInt(@intFromEnum(self) ^ 1); }
};

pub const Label = struct { id: u32 };
pub const FixupKind = enum { call_rel32, jmp_rel32, jcc_rel32 };
const Fixup = struct { instr_off: u32, label_id: u32, kind: FixupKind };
pub const RodataFixup = struct { instr_off: u32, rodata_off: u32 };

pub const EncodeError = error{
    OutOfMemory,
    UnboundLabel,
    BranchOutOfRange,
    OffsetOutOfRange,
    InvalidIndexRegister,
};

pub inline fn rexByte(w: bool, r: bool, x: bool, b: bool) u8 {
    return 0x40 |
        (@as(u8, @intFromBool(w)) << 3) |
        (@as(u8, @intFromBool(r)) << 2) |
        (@as(u8, @intFromBool(x)) << 1) |
        @as(u8, @intFromBool(b));
}

pub inline fn modrm(mod: u2, reg: u3, rm: u3) u8 {
    return (@as(u8, mod) << 6) | (@as(u8, reg) << 3) | rm;
}

pub inline fn sib(scale: u2, index: u3, base: u3) u8 {
    return (@as(u8, scale) << 6) | (@as(u8, index) << 3) | base;
}

pub const Assembler = struct {
    gpa: std.mem.Allocator,
    code: std.ArrayList(u8) = .empty,
    labels: std.ArrayList(?u32) = .empty,
    fixups: std.ArrayList(Fixup) = .empty,
    rodata_fixups: std.ArrayList(RodataFixup) = .empty,

    pub fn init(gpa: std.mem.Allocator) Assembler { return .{ .gpa = gpa }; }

    pub fn deinit(self: *Assembler) void {
        self.code.deinit(self.gpa);
        self.labels.deinit(self.gpa);
        self.fixups.deinit(self.gpa);
        self.rodata_fixups.deinit(self.gpa);
    }

    pub fn offset(self: *const Assembler) u32 { return @intCast(self.code.items.len); }
    pub fn emitByte(self: *Assembler, b: u8) EncodeError!void { try self.code.append(self.gpa, b); }
    pub fn emitBytes(self: *Assembler, bytes: []const u8) EncodeError!void { try self.code.appendSlice(self.gpa, bytes); }

    pub fn emitI32(self: *Assembler, v: i32) EncodeError!void {
        var b: [4]u8 = undefined;
        std.mem.writeInt(i32, &b, v, .little);
        try self.code.appendSlice(self.gpa, &b);
    }

    pub fn emitU32(self: *Assembler, v: u32) EncodeError!void {
        var b: [4]u8 = undefined;
        std.mem.writeInt(u32, &b, v, .little);
        try self.code.appendSlice(self.gpa, &b);
    }

    pub fn emitU64(self: *Assembler, v: u64) EncodeError!void {
        var b: [8]u8 = undefined;
        std.mem.writeInt(u64, &b, v, .little);
        try self.code.appendSlice(self.gpa, &b);
    }

    pub fn newLabel(self: *Assembler) EncodeError!Label {
        const id: u32 = @intCast(self.labels.items.len);
        try self.labels.append(self.gpa, null);
        return .{ .id = id };
    }

    pub fn bind(self: *Assembler, label: Label) void {
        self.labels.items[label.id] = self.offset();
    }

    pub fn emitMemDisp(self: *Assembler, reg_low3: u3, base: Reg, disp: i32) EncodeError!void {
        const use_disp0 = (disp == 0) and (base.low3() != 5);
        const use_disp8 = !use_disp0 and (disp >= -128 and disp <= 127);
        const mod: u2 = if (use_disp0) 0 else if (use_disp8) 1 else 2;
        if (base.low3() == 4) {
            try self.emitByte(modrm(mod, reg_low3, 4));
            try self.emitByte(sib(0, 4, 4));
        } else {
            try self.emitByte(modrm(mod, reg_low3, base.low3()));
        }
        if (use_disp8) {
            try self.emitByte(@bitCast(@as(i8, @intCast(disp))));
        } else if (!use_disp0) {
            try self.emitI32(disp);
        }
    }

    fn emitMemDisp8(self: *Assembler, reg_field: Reg, base: Reg, disp: i8) EncodeError!void {
        return self.emitMemDisp(reg_field.low3(), base, disp);
    }

    fn emitSibScaleIdx(self: *Assembler, scale: u2, reg_low3: u3, base: Reg, idx: Reg) EncodeError!void {
        const needs_disp0 = (base.low3() == 5);
        try self.emitByte(modrm(if (needs_disp0) 1 else 0, reg_low3, 4));
        try self.emitByte(sib(scale, idx.low3(), base.low3()));
        if (needs_disp0) try self.emitByte(0);
    }

    fn emitSibIdx(self: *Assembler, reg_low3: u3, base: Reg, idx: Reg) EncodeError!void {
        return self.emitSibScaleIdx(0, reg_low3, base, idx);
    }

    fn emitAluRR(self: *Assembler, op: u8, dst: Reg, src: Reg) EncodeError!void {
        try self.emitBytes(&.{ rexByte(true, src.hi(), false, dst.hi()), op, modrm(3, src.low3(), dst.low3()) });
    }

    fn emitAluImm32(self: *Assembler, op: u8, ext: u3, dst: Reg, imm: i32) EncodeError!void {
        try self.emitBytes(&.{ rexByte(true, false, false, dst.hi()), op, modrm(3, ext, dst.low3()) });
        try self.emitI32(imm);
    }

    fn emitAluImm8(self: *Assembler, ext: u3, dst: Reg, imm: i8) EncodeError!void {
        try self.emitBytes(&.{ rexByte(true, false, false, dst.hi()), 0x83, modrm(3, ext, dst.low3()), @bitCast(imm) });
    }

    fn emitAluImm(self: *Assembler, ext: u3, dst: Reg, imm: i32) EncodeError!void {
        if (imm >= std.math.minInt(i8) and imm <= std.math.maxInt(i8)) {
            return self.emitAluImm8(ext, dst, @intCast(imm));
        }
        return self.emitAluImm32(0x81, ext, dst, imm);
    }

    fn emitUnary64(self: *Assembler, op: u8, ext: u3, r: Reg) EncodeError!void {
        try self.emitBytes(&.{ rexByte(true, false, false, r.hi()), op, modrm(3, ext, r.low3()) });
    }

    // --- Moves & Immediate Loads ---

    /// MOV r64, imm64 (REX.W + B8+rd id/iq)
    pub fn movImm64(self: *Assembler, dst: Reg, imm: u64) EncodeError!void {
        try self.emitBytes(&.{ rexByte(true, false, false, dst.hi()), 0xB8 + @as(u8, dst.low3()) });
        try self.emitU64(imm);
    }

    /// MOV r64, imm32 (sign-extended: REX.W C7 /0 imm32)
    pub fn movImm32(self: *Assembler, dst: Reg, imm: i32) EncodeError!void {
        return self.emitAluImm32(0xC7, 0, dst, imm);
    }

    /// Compact 64-bit constant load: XOR r32,r32 for 0, MOV r64,imm32 if signed 32-bit, else MOV r64,imm64.
    pub fn movConst64(self: *Assembler, dst: Reg, val: u64) EncodeError!void {
        if (val == 0) return self.xorReg32(dst, dst);
        if (val <= std.math.maxInt(i32)) return self.movImm32(dst, @intCast(val));
        return self.movImm64(dst, val);
    }

    /// MOV r64, r64 (REX.W 89 /r)
    pub fn movReg(self: *Assembler, dst: Reg, src: Reg) EncodeError!void { return self.emitAluRR(0x89, dst, src); }

    // --- ALU & Comparison ---

    /// XOR r32, r32 (31 /r, zero-extends to 64-bit; canonical zero-idiom when dst == src)
    pub fn xorReg32(self: *Assembler, dst: Reg, src: Reg) EncodeError!void {
        if (src.hi() or dst.hi()) try self.emitByte(rexByte(false, src.hi(), false, dst.hi()));
        try self.emitBytes(&.{ 0x31, modrm(3, src.low3(), dst.low3()) });
    }

    pub fn addReg(self: *Assembler, dst: Reg, src: Reg) EncodeError!void { return self.emitAluRR(0x01, dst, src); }
    pub fn subReg(self: *Assembler, dst: Reg, src: Reg) EncodeError!void { return self.emitAluRR(0x29, dst, src); }
    pub fn cmpReg(self: *Assembler, lhs: Reg, rhs: Reg) EncodeError!void { return self.emitAluRR(0x39, lhs, rhs); }
    pub fn andReg(self: *Assembler, dst: Reg, src: Reg) EncodeError!void { return self.emitAluRR(0x21, dst, src); }
    pub fn orReg(self: *Assembler, dst: Reg, src: Reg) EncodeError!void { return self.emitAluRR(0x09, dst, src); }
    pub fn xorReg64(self: *Assembler, dst: Reg, src: Reg) EncodeError!void { return self.emitAluRR(0x31, dst, src); }

    pub fn addImm32(self: *Assembler, dst: Reg, imm: i32) EncodeError!void { return self.emitAluImm32(0x81, 0, dst, imm); }
    pub fn subImm32(self: *Assembler, dst: Reg, imm: i32) EncodeError!void { return self.emitAluImm32(0x81, 5, dst, imm); }
    pub fn cmpImm32(self: *Assembler, lhs: Reg, imm: i32) EncodeError!void { return self.emitAluImm32(0x81, 7, lhs, imm); }
    pub fn addImm(self: *Assembler, dst: Reg, imm: i32) EncodeError!void { return self.emitAluImm(0, dst, imm); }
    pub fn subImm(self: *Assembler, dst: Reg, imm: i32) EncodeError!void { return self.emitAluImm(5, dst, imm); }
    pub fn cmpImm(self: *Assembler, lhs: Reg, imm: i32) EncodeError!void { return self.emitAluImm(7, lhs, imm); }

    /// Stack adjustment `SUB RSP, bytes`: no-op for 0, imm8 (`0x83`) for `1..=127`,
    /// imm32 (`0x81`) for `128..=maxInt(i32)`, rejects `> maxInt(i32)` to avoid sign-extension wrap.
    pub fn subRsp(self: *Assembler, bytes: u64) EncodeError!void {
        if (bytes == 0) return;
        if (bytes > std.math.maxInt(i32)) return error.OffsetOutOfRange;
        return self.subImm(.rsp, @intCast(bytes));
    }

    /// Stack adjustment `ADD RSP, bytes`: no-op for 0, imm8 (`0x83`) for `1..=127`,
    /// imm32 (`0x81`) for `128..=maxInt(i32)`, rejects `> maxInt(i32)` to avoid sign-extension wrap.
    pub fn addRsp(self: *Assembler, bytes: u64) EncodeError!void {
        if (bytes == 0) return;
        if (bytes > std.math.maxInt(i32)) return error.OffsetOutOfRange;
        return self.addImm(.rsp, @intCast(bytes));
    }

    /// IMUL r64, r64 (REX.W 0F AF /r)
    pub fn imulReg(self: *Assembler, dst: Reg, src: Reg) EncodeError!void {
        try self.emitBytes(&.{ rexByte(true, dst.hi(), false, src.hi()), 0x0F, 0xAF, modrm(3, dst.low3(), src.low3()) });
    }

    /// CQO (REX.W 99: sign-extend RAX into RDX:RAX prior to IDIV)
    pub fn cqo(self: *Assembler) EncodeError!void { try self.emitBytes(&.{ 0x48, 0x99 }); }
    pub fn divReg(self: *Assembler, divisor: Reg) EncodeError!void { return self.emitUnary64(0xF7, 6, divisor); }
    pub fn idivReg(self: *Assembler, divisor: Reg) EncodeError!void { return self.emitUnary64(0xF7, 7, divisor); }
    pub fn negReg(self: *Assembler, dst: Reg) EncodeError!void { return self.emitUnary64(0xF7, 3, dst); }
    pub fn shlCl(self: *Assembler, dst: Reg) EncodeError!void { return self.emitUnary64(0xD3, 4, dst); }
    pub fn sarCl(self: *Assembler, dst: Reg) EncodeError!void { return self.emitUnary64(0xD3, 7, dst); }
    pub fn incReg(self: *Assembler, dst: Reg) EncodeError!void { return self.emitUnary64(0xFF, 0, dst); }
    pub fn decReg(self: *Assembler, dst: Reg) EncodeError!void { return self.emitUnary64(0xFF, 1, dst); }

    /// SETcc r8 (0F 90+cc /0) + MOVZX r32, r8 (0F B6 /r, zero-extends to 64-bit)
    pub fn setcc(self: *Assembler, cond: Cond, dst: Reg) EncodeError!void {
        if (dst.hi() or @intFromEnum(dst) >= 4) try self.emitByte(rexByte(false, false, false, dst.hi()));
        try self.emitBytes(&.{ 0x0F, 0x90 + @as(u8, @intFromEnum(cond)), modrm(3, 0, dst.low3()) });
    }

    pub fn movzxByteReg(self: *Assembler, dst: Reg, src: Reg) EncodeError!void {
        if (dst.hi() or src.hi() or @intFromEnum(src) >= 4) try self.emitByte(rexByte(false, dst.hi(), false, src.hi()));
        try self.emitBytes(&.{ 0x0F, 0xB6, modrm(3, dst.low3(), src.low3()) });
    }

    // --- Memory & PC-Relative Addressing ---

    /// MOVZX r32, byte ptr [base + idx] (zero-extends byte to full 64-bit reg via 0F B6)
    pub fn movzxByteIdx(self: *Assembler, dst: Reg, base: Reg, idx: Reg) EncodeError!void {
        if (idx == .rsp) return error.InvalidIndexRegister;
        if (dst.hi() or idx.hi() or base.hi()) {
            try self.emitByte(rexByte(false, dst.hi(), idx.hi(), base.hi()));
        }
        try self.emitBytes(&.{ 0x0F, 0xB6 });
        try self.emitSibIdx(dst.low3(), base, idx);
    }

    /// MOV byte ptr [base + idx], r8 (88 /r; emits REX for SPL/BPL/SIL/DIL, R8B..R15B, or high idx/base)
    pub fn movStoreByteIdx(self: *Assembler, base: Reg, idx: Reg, src: Reg) EncodeError!void {
        if (idx == .rsp) return error.InvalidIndexRegister;
        if (src.hi() or idx.hi() or base.hi() or @intFromEnum(src) >= 4) {
            try self.emitByte(rexByte(false, src.hi(), idx.hi(), base.hi()));
        }
        try self.emitByte(0x88);
        try self.emitSibIdx(src.low3(), base, idx);
    }

    /// MOV r64, QWORD PTR [base + idx*8] (REX.W 8B /r with SIB scale=3)
    pub fn movLoadQwordIdx8(self: *Assembler, dst: Reg, base: Reg, idx: Reg) EncodeError!void {
        if (idx == .rsp) return error.InvalidIndexRegister;
        try self.emitByte(rexByte(true, dst.hi(), idx.hi(), base.hi()));
        try self.emitByte(0x8B);
        try self.emitSibScaleIdx(3, dst.low3(), base, idx);
    }

    /// MOV QWORD PTR [base + idx*8], r64 (REX.W 89 /r with SIB scale=3)
    pub fn movStoreQwordIdx8(self: *Assembler, base: Reg, idx: Reg, src: Reg) EncodeError!void {
        if (idx == .rsp) return error.InvalidIndexRegister;
        try self.emitByte(rexByte(true, src.hi(), idx.hi(), base.hi()));
        try self.emitByte(0x89);
        try self.emitSibScaleIdx(3, src.low3(), base, idx);
    }

    /// MOV byte ptr [base + disp8], r8 (88 /r; emits REX for SPL/BPL/SIL/DIL and R8B..R15B)
    pub fn movStoreByteDisp8(self: *Assembler, base: Reg, disp: i8, src: Reg) EncodeError!void {
        if (src.hi() or base.hi() or @intFromEnum(src) >= 4) {
            try self.emitByte(rexByte(false, src.hi(), false, base.hi()));
        }
        try self.emitByte(0x88);
        try self.emitMemDisp8(src, base, disp);
    }

    /// MOV r32, [base + disp8] (8B /r; zero-extends 32-bit load into full 64-bit dst)
    pub fn movLoad32Disp8(self: *Assembler, dst: Reg, base: Reg, disp: i8) EncodeError!void {
        if (dst.hi() or base.hi()) try self.emitByte(rexByte(false, dst.hi(), false, base.hi()));
        try self.emitByte(0x8B);
        try self.emitMemDisp8(dst, base, disp);
    }

    /// MOV r64, [base + disp32/8] (REX.W 8B /r)
    pub fn movLoadDisp(self: *Assembler, dst: Reg, base: Reg, disp: i32) EncodeError!void {
        try self.emitByte(rexByte(true, dst.hi(), false, base.hi()));
        try self.emitByte(0x8B);
        try self.emitMemDisp(dst.low3(), base, disp);
    }

    /// MOV [base + disp32/8], r64 (REX.W 89 /r)
    pub fn movStoreDisp(self: *Assembler, base: Reg, disp: i32, src: Reg) EncodeError!void {
        try self.emitByte(rexByte(true, src.hi(), false, base.hi()));
        try self.emitByte(0x89);
        try self.emitMemDisp(src.low3(), base, disp);
    }

    /// MOV r64, [base + disp8] (REX.W 8B /r)
    pub fn movLoadDisp8(self: *Assembler, dst: Reg, base: Reg, disp: i8) EncodeError!void {
        return self.movLoadDisp(dst, base, disp);
    }

    /// MOV [base + disp8], r64 (REX.W 89 /r)
    pub fn movStoreDisp8(self: *Assembler, base: Reg, disp: i8, src: Reg) EncodeError!void {
        return self.movStoreDisp(base, disp, src);
    }

    /// LEA r64, [rip + disp32] (always 7 bytes: REX.W 8D modrm(0,dst,5) disp32)
    pub fn leaRipDisp32(self: *Assembler, dst: Reg, disp: i32) EncodeError!void {
        try self.emitByte(rexByte(true, dst.hi(), false, false));
        try self.emitByte(0x8D);
        try self.emitByte(modrm(0, dst.low3(), 5));
        try self.emitI32(disp);
    }

    /// Records a `.rodata` PC-relative LEA fixup patched once `.text`/`.rodata` vaddrs are known.
    pub fn leaRodata(self: *Assembler, dst: Reg, rodata_off: u32) EncodeError!void {
        try self.rodata_fixups.append(self.gpa, .{ .instr_off = self.offset(), .rodata_off = rodata_off });
        try self.leaRipDisp32(dst, 0);
    }

    // --- Stack, Branches, Calls, Return, Syscall ---

    pub fn pushReg(self: *Assembler, r: Reg) EncodeError!void {
        if (r.hi()) try self.emitByte(rexByte(false, false, false, true));
        try self.emitByte(0x50 + @as(u8, r.low3()));
    }

    pub fn popReg(self: *Assembler, r: Reg) EncodeError!void {
        if (r.hi()) try self.emitByte(rexByte(false, false, false, true));
        try self.emitByte(0x58 + @as(u8, r.low3()));
    }

    pub fn call(self: *Assembler, target: Label) EncodeError!void {
        try self.fixups.append(self.gpa, .{ .instr_off = self.offset(), .label_id = target.id, .kind = .call_rel32 });
        try self.emitByte(0xE8);
        try self.emitI32(0);
    }

    pub fn jmp(self: *Assembler, target: Label) EncodeError!void {
        try self.fixups.append(self.gpa, .{ .instr_off = self.offset(), .label_id = target.id, .kind = .jmp_rel32 });
        try self.emitByte(0xE9);
        try self.emitI32(0);
    }

    pub fn jcc(self: *Assembler, cond: Cond, target: Label) EncodeError!void {
        try self.fixups.append(self.gpa, .{ .instr_off = self.offset(), .label_id = target.id, .kind = .jcc_rel32 });
        try self.emitBytes(&.{ 0x0F, 0x80 + @as(u8, @intFromEnum(cond)) });
        try self.emitI32(0);
    }

    pub fn je(self: *Assembler, t: Label) EncodeError!void { return self.jcc(.je, t); }
    pub fn jne(self: *Assembler, t: Label) EncodeError!void { return self.jcc(.jne, t); }
    pub fn jl(self: *Assembler, t: Label) EncodeError!void { return self.jcc(.jl, t); }
    pub fn jle(self: *Assembler, t: Label) EncodeError!void { return self.jcc(.jle, t); }
    pub fn jg(self: *Assembler, t: Label) EncodeError!void { return self.jcc(.jg, t); }
    pub fn jge(self: *Assembler, t: Label) EncodeError!void { return self.jcc(.jge, t); }
    pub fn jb(self: *Assembler, t: Label) EncodeError!void { return self.jcc(.jb, t); }
    pub fn jbe(self: *Assembler, t: Label) EncodeError!void { return self.jcc(.jbe, t); }
    pub fn ja(self: *Assembler, t: Label) EncodeError!void { return self.jcc(.ja, t); }
    pub fn jae(self: *Assembler, t: Label) EncodeError!void { return self.jcc(.jae, t); }

    pub fn ret(self: *Assembler) EncodeError!void { try self.emitByte(0xC3); }
    pub fn syscall(self: *Assembler) EncodeError!void { try self.emitBytes(&.{ 0x0F, 0x05 }); }

    // --- Single-Pass Relocation Patching ---

    pub fn patchBranches(self: *Assembler) EncodeError!void {
        for (self.fixups.items) |fx| {
            if (fx.label_id >= self.labels.items.len) return error.UnboundLabel;
            const target_off = self.labels.items[fx.label_id] orelse return error.UnboundLabel;
            const instr_len: u32 = if (fx.kind == .jcc_rel32) 6 else 5;
            const disp_off: usize = @as(usize, fx.instr_off) + (instr_len - 4);
            if (disp_off + 4 > self.code.items.len) return error.OffsetOutOfRange;
            const next_ip: i64 = @as(i64, fx.instr_off) + instr_len;
            const delta: i64 = @as(i64, target_off) - next_ip;
            if (delta < std.math.minInt(i32) or delta > std.math.maxInt(i32)) return error.BranchOutOfRange;
            std.mem.writeInt(i32, self.code.items[disp_off..][0..4], @intCast(delta), .little);
        }
    }

    pub fn patchRodataRefs(self: *Assembler, text_vaddr: u64, rodata_vaddr: u64) EncodeError!void {
        for (self.rodata_fixups.items) |fx| {
            const patch_off: usize = @as(usize, fx.instr_off) + 3;
            if (patch_off + 4 > self.code.items.len) return error.OffsetOutOfRange;
            const next_ip: i128 = @as(i128, text_vaddr) + @as(i128, fx.instr_off) + 7;
            const target: i128 = @as(i128, rodata_vaddr) + @as(i128, fx.rodata_off);
            const delta: i128 = target - next_ip;
            if (delta < std.math.minInt(i32) or delta > std.math.maxInt(i32)) return error.OffsetOutOfRange;
            std.mem.writeInt(i32, self.code.items[patch_off..][0..4], @intCast(delta), .little);
        }
    }
};
