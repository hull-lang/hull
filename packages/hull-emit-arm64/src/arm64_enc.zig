//! Pure Layer 1 AArch64 (ARM64) 32-bit little-endian instruction encoder.
//! Zero external dependencies, zero LLVM, zero C compiler.
//! Encodes exact ARMv8-A machine instructions with single-pass label & branch patching.

const std = @import("std");
const alu = @import("arm64_alu.zig");

pub const encSdiv = alu.encSdiv;
pub const encAndReg = alu.encAndReg;
pub const encOrrReg = alu.encOrrReg;
pub const encEorReg = alu.encEorReg;
pub const encLslv = alu.encLslv;
pub const encLsrv = alu.encLsrv;
pub const encAsrv = alu.encAsrv;
pub const encNeg = alu.encNeg;
pub const encMovn = alu.encMovn;
pub const encCset = alu.encCset;
pub const encLdur64 = alu.encLdur64;
pub const encStur64 = alu.encStur64;
pub const encStpOff64 = alu.encStpOff64;
pub const encLdpOff64 = alu.encLdpOff64;

pub const Reg = enum(u5) {
    x0 = 0, x1 = 1, x2 = 2, x3 = 3, x4 = 4, x5 = 5, x6 = 6, x7 = 7,
    x8 = 8, x9 = 9, x10 = 10, x11 = 11, x12 = 12, x13 = 13, x14 = 14, x15 = 15,
    x16 = 16, x17 = 17, x18 = 18, x19 = 19, x20 = 20, x21 = 21, x22 = 22, x23 = 23,
    x24 = 24, x25 = 25, x26 = 26, x27 = 27, x28 = 28, fp = 29, lr = 30, sp_zr = 31,

    pub inline fn enc(self: Reg) u32 {
        return @intFromEnum(self);
    }
};

pub const x29: Reg = .fp;
pub const x30: Reg = .lr;
pub const sp: Reg = .sp_zr;
pub const xzr: Reg = .sp_zr;

pub const Cond = enum(u4) {
    eq = 0x0, ne = 0x1, hs = 0x2, lo = 0x3, mi = 0x4, pl = 0x5, vs = 0x6, vc = 0x7,
    hi = 0x8, ls = 0x9, ge = 0xA, lt = 0xB, gt = 0xC, le = 0xD, al = 0xE,

    pub const cs: Cond = .hs;
    pub const cc: Cond = .lo;

    pub inline fn invert(self: Cond) Cond {
        return @enumFromInt(@intFromEnum(self) ^ 1);
    }
};

pub const Label = struct { id: u32 };
pub const FixupKind = enum { b26, bl26, b_cond19, cbz19, cbnz19, adr21 };

const Fixup = struct {
    byte_off: u32,
    label_id: u32,
    kind: FixupKind,
    cond: Cond = .al,
    reg: Reg = .x0,
    is_64: bool = true,
};

pub const ConstFixup = struct { byte_off: u32, const_off: u32, reg: Reg };

pub const EncodeError = error{
    OutOfMemory,
    UnboundLabel,
    BranchOutOfRange,
    OffsetOutOfRange,
    UnalignedOffset,
};

// --- Pure 32-bit instruction encoders ---

inline fn sfBit(is_64: bool) u32 {
    return if (is_64) 0x8000_0000 else 0;
}

pub fn encMovz(is_64: bool, rd: Reg, imm16: u16, hw: u2) u32 { return sfBit(is_64) | 0x5280_0000 | (@as(u32, hw) << 21) | (@as(u32, imm16) << 5) | rd.enc(); }
pub fn encMovk(is_64: bool, rd: Reg, imm16: u16, hw: u2) u32 { return sfBit(is_64) | 0x7280_0000 | (@as(u32, hw) << 21) | (@as(u32, imm16) << 5) | rd.enc(); }
pub fn encMovReg(is_64: bool, rd: Reg, rm: Reg) u32 { return sfBit(is_64) | 0x2A00_03E0 | (rm.enc() << 16) | rd.enc(); }
pub fn encAddReg(is_64: bool, rd: Reg, rn: Reg, rm: Reg) u32 { return sfBit(is_64) | 0x0B00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc(); }
pub fn encSubReg(is_64: bool, rd: Reg, rn: Reg, rm: Reg) u32 { return sfBit(is_64) | 0x4B00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc(); }
pub fn encAddSpExt(rm: Reg) u32 { return 0x8B20_63FF | (rm.enc() << 16); }
pub fn encSubSpExt(rm: Reg) u32 { return 0xCB20_63FF | (rm.enc() << 16); }
pub fn encMul(is_64: bool, rd: Reg, rn: Reg, rm: Reg) u32 { return sfBit(is_64) | 0x1B00_7C00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc(); }
pub fn encUdiv(is_64: bool, rd: Reg, rn: Reg, rm: Reg) u32 { return sfBit(is_64) | 0x1AC0_0800 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc(); }
pub fn encMsub(is_64: bool, rd: Reg, rn: Reg, rm: Reg, ra: Reg) u32 { return sfBit(is_64) | 0x1B00_8000 | (rm.enc() << 16) | (ra.enc() << 10) | (rn.enc() << 5) | rd.enc(); }
pub fn encCmpImm(is_64: bool, rn: Reg, imm12: u12) u32 { return sfBit(is_64) | 0x7100_001F | (@as(u32, imm12) << 10) | (rn.enc() << 5); }
pub fn encCmpReg(is_64: bool, rn: Reg, rm: Reg) u32 { return sfBit(is_64) | 0x6B00_001F | (rm.enc() << 16) | (rn.enc() << 5); }

pub fn encAddImm(is_64: bool, rd: Reg, rn: Reg, imm12: u12, shift12: bool) u32 {
    const sh: u32 = if (shift12) 1 << 22 else 0;
    return sfBit(is_64) | 0x1100_0000 | sh | (@as(u32, imm12) << 10) | (rn.enc() << 5) | rd.enc();
}

pub fn encSubImm(is_64: bool, rd: Reg, rn: Reg, imm12: u12, shift12: bool) u32 {
    const sh: u32 = if (shift12) 1 << 22 else 0;
    return sfBit(is_64) | 0x5100_0000 | sh | (@as(u32, imm12) << 10) | (rn.enc() << 5) | rd.enc();
}

pub fn encB(imm26: i26) u32 {
    return 0x1400_0000 | @as(u32, @as(u26, @bitCast(imm26)));
}

pub fn encBl(imm26: i26) u32 {
    return 0x9400_0000 | @as(u32, @as(u26, @bitCast(imm26)));
}

pub fn encBCond(cond: Cond, imm19: i19) u32 {
    return 0x5400_0000 | (@as(u32, @as(u19, @bitCast(imm19))) << 5) | @intFromEnum(cond);
}

pub fn encCbz(is_64: bool, rt: Reg, imm19: i19) u32 {
    return sfBit(is_64) | 0x3400_0000 | (@as(u32, @as(u19, @bitCast(imm19))) << 5) | rt.enc();
}

pub fn encCbnz(is_64: bool, rt: Reg, imm19: i19) u32 {
    return sfBit(is_64) | 0x3500_0000 | (@as(u32, @as(u19, @bitCast(imm19))) << 5) | rt.enc();
}

pub fn encLdrUoff64(rt: Reg, rn: Reg, byte_off: u15) EncodeError!u32 {
    if ((byte_off & 7) != 0) return error.UnalignedOffset;
    return 0xF940_0000 | (@as(u32, byte_off >> 3) << 10) | (rn.enc() << 5) | rt.enc();
}

pub fn encStrUoff64(rt: Reg, rn: Reg, byte_off: u15) EncodeError!u32 {
    if ((byte_off & 7) != 0) return error.UnalignedOffset;
    return 0xF900_0000 | (@as(u32, byte_off >> 3) << 10) | (rn.enc() << 5) | rt.enc();
}

pub fn encLdrUoff32(rt: Reg, rn: Reg, byte_off: u14) EncodeError!u32 {
    if ((byte_off & 3) != 0) return error.UnalignedOffset;
    return 0xB940_0000 | (@as(u32, byte_off >> 2) << 10) | (rn.enc() << 5) | rt.enc();
}

pub fn encStrUoff32(rt: Reg, rn: Reg, byte_off: u14) EncodeError!u32 {
    if ((byte_off & 3) != 0) return error.UnalignedOffset;
    return 0xB900_0000 | (@as(u32, byte_off >> 2) << 10) | (rn.enc() << 5) | rt.enc();
}

pub fn encLdrbUoff(rt: Reg, rn: Reg, byte_off: u12) u32 {
    return 0x3940_0000 | (@as(u32, byte_off) << 10) | (rn.enc() << 5) | rt.enc();
}

pub fn encStrbUoff(rt: Reg, rn: Reg, byte_off: u12) u32 {
    return 0x3900_0000 | (@as(u32, byte_off) << 10) | (rn.enc() << 5) | rt.enc();
}

pub fn encLdrbReg(rt: Reg, rn: Reg, rm: Reg) u32 {
    return 0x3860_6800 | (rm.enc() << 16) | (rn.enc() << 5) | rt.enc();
}

pub fn encStrbReg(rt: Reg, rn: Reg, rm: Reg) u32 {
    return 0x3820_6800 | (rm.enc() << 16) | (rn.enc() << 5) | rt.enc();
}

pub fn encLdrXRegLsl3(rt: Reg, rn: Reg, rm: Reg) u32 {
    return 0xF860_7800 | (rm.enc() << 16) | (rn.enc() << 5) | rt.enc();
}

pub fn encStrXRegLsl3(rt: Reg, rn: Reg, rm: Reg) u32 {
    return 0xF820_7800 | (rm.enc() << 16) | (rn.enc() << 5) | rt.enc();
}

fn encodePairImm7(byte_off: i10) EncodeError!u32 {
    if (@mod(byte_off, 8) != 0) return error.UnalignedOffset;
    const scaled = @divExact(byte_off, 8);
    if (scaled < -64 or scaled > 63) return error.OffsetOutOfRange;
    return @as(u32, @as(u7, @bitCast(@as(i7, @intCast(scaled))))) << 15;
}

pub fn encStpPre64(rt1: Reg, rt2: Reg, rn: Reg, byte_off: i10) EncodeError!u32 {
    return 0xA980_0000 | (try encodePairImm7(byte_off)) | (rt2.enc() << 10) | (rn.enc() << 5) | rt1.enc();
}

pub fn encLdpPost64(rt1: Reg, rt2: Reg, rn: Reg, byte_off: i10) EncodeError!u32 {
    return 0xA8C0_0000 | (try encodePairImm7(byte_off)) | (rt2.enc() << 10) | (rn.enc() << 5) | rt1.enc();
}

pub fn encAdr(rd: Reg, byte_delta: i21) u32 {
    const raw: u21 = @bitCast(byte_delta);
    return 0x1000_0000 | ((@as(u32, raw & 0x3)) << 29) | ((@as(u32, (raw >> 2) & 0x7FFFF)) << 5) | rd.enc();
}

pub fn encSvc(imm16: u16) u32 {
    return 0xD400_0001 | (@as(u32, imm16) << 5);
}

pub fn encRet(rn: Reg) u32 {
    return 0xD65F_0000 | (rn.enc() << 5);
}

// --- Stateful Assembler with 1-Pass Label & Branch Patching ---

pub const Assembler = struct {
    gpa: std.mem.Allocator,
    code: std.ArrayList(u8) = .empty,
    labels: std.ArrayList(?u32) = .empty,
    fixups: std.ArrayList(Fixup) = .empty,
    const_fixups: std.ArrayList(ConstFixup) = .empty,

    pub fn init(gpa: std.mem.Allocator) Assembler {
        return .{ .gpa = gpa };
    }

    pub fn deinit(self: *Assembler) void {
        self.code.deinit(self.gpa);
        self.labels.deinit(self.gpa);
        self.fixups.deinit(self.gpa);
        self.const_fixups.deinit(self.gpa);
    }

    pub fn offset(self: *const Assembler) u32 {
        return @intCast(self.code.items.len);
    }

    pub fn emit(self: *Assembler, inst: u32) EncodeError!void {
        var bytes: [4]u8 = undefined;
        std.mem.writeInt(u32, &bytes, inst, .little);
        try self.code.appendSlice(self.gpa, &bytes);
    }

    pub fn newLabel(self: *Assembler) EncodeError!Label {
        const id: u32 = @intCast(self.labels.items.len);
        try self.labels.append(self.gpa, null);
        return .{ .id = id };
    }

    pub fn bind(self: *Assembler, label: Label) void {
        self.labels.items[label.id] = self.offset();
    }

    pub fn movz(self: *Assembler, rd: Reg, imm16: u16, hw: u2) EncodeError!void { try self.emit(encMovz(true, rd, imm16, hw)); }
    pub fn movk(self: *Assembler, rd: Reg, imm16: u16, hw: u2) EncodeError!void { try self.emit(encMovk(true, rd, imm16, hw)); }
    pub fn movn(self: *Assembler, rd: Reg, imm16: u16, hw: u2) EncodeError!void { try self.emit(encMovn(true, rd, imm16, hw)); }
    pub fn movReg(self: *Assembler, rd: Reg, rm: Reg) EncodeError!void { try self.emit(encMovReg(true, rd, rm)); }
    pub fn addImm(self: *Assembler, rd: Reg, rn: Reg, imm12: u12) EncodeError!void { try self.emit(encAddImm(true, rd, rn, imm12, false)); }
    pub fn subImm(self: *Assembler, rd: Reg, rn: Reg, imm12: u12) EncodeError!void { try self.emit(encSubImm(true, rd, rn, imm12, false)); }
    pub fn addReg(self: *Assembler, rd: Reg, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encAddReg(true, rd, rn, rm)); }
    pub fn subReg(self: *Assembler, rd: Reg, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encSubReg(true, rd, rn, rm)); }
    pub fn addSpExt(self: *Assembler, rm: Reg) EncodeError!void { try self.emit(encAddSpExt(rm)); }
    pub fn subSpExt(self: *Assembler, rm: Reg) EncodeError!void { try self.emit(encSubSpExt(rm)); }
    pub fn mul(self: *Assembler, rd: Reg, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encMul(true, rd, rn, rm)); }
    pub fn udiv(self: *Assembler, rd: Reg, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encUdiv(true, rd, rn, rm)); }
    pub fn sdiv(self: *Assembler, rd: Reg, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encSdiv(true, rd, rn, rm)); }
    pub fn msub(self: *Assembler, rd: Reg, rn: Reg, rm: Reg, ra: Reg) EncodeError!void { try self.emit(encMsub(true, rd, rn, rm, ra)); }
    pub fn andReg(self: *Assembler, rd: Reg, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encAndReg(true, rd, rn, rm)); }
    pub fn orrReg(self: *Assembler, rd: Reg, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encOrrReg(true, rd, rn, rm)); }
    pub fn eorReg(self: *Assembler, rd: Reg, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encEorReg(true, rd, rn, rm)); }
    pub fn lslv(self: *Assembler, rd: Reg, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encLslv(true, rd, rn, rm)); }
    pub fn lsrv(self: *Assembler, rd: Reg, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encLsrv(true, rd, rn, rm)); }
    pub fn asrv(self: *Assembler, rd: Reg, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encAsrv(true, rd, rn, rm)); }
    pub fn neg(self: *Assembler, rd: Reg, rm: Reg) EncodeError!void { try self.emit(encNeg(true, rd, rm)); }
    pub fn cset(self: *Assembler, rd: Reg, cond: Cond) EncodeError!void { try self.emit(encCset(true, rd, cond)); }
    pub fn cmpImm(self: *Assembler, rn: Reg, imm12: u12) EncodeError!void { try self.emit(encCmpImm(true, rn, imm12)); }
    pub fn cmpReg(self: *Assembler, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encCmpReg(true, rn, rm)); }
    pub fn ldr64(self: *Assembler, rt: Reg, rn: Reg, off: u15) EncodeError!void { try self.emit(try encLdrUoff64(rt, rn, off)); }
    pub fn str64(self: *Assembler, rt: Reg, rn: Reg, off: u15) EncodeError!void { try self.emit(try encStrUoff64(rt, rn, off)); }
    pub fn ldur64(self: *Assembler, rt: Reg, rn: Reg, simm9: i9) EncodeError!void { try self.emit(encLdur64(rt, rn, simm9)); }
    pub fn stur64(self: *Assembler, rt: Reg, rn: Reg, simm9: i9) EncodeError!void { try self.emit(encStur64(rt, rn, simm9)); }
    pub fn ldr32(self: *Assembler, rt: Reg, rn: Reg, off: u14) EncodeError!void { try self.emit(try encLdrUoff32(rt, rn, off)); }
    pub fn str32(self: *Assembler, rt: Reg, rn: Reg, off: u14) EncodeError!void { try self.emit(try encStrUoff32(rt, rn, off)); }
    pub fn ldrb(self: *Assembler, rt: Reg, rn: Reg, off: u12) EncodeError!void { try self.emit(encLdrbUoff(rt, rn, off)); }
    pub fn strb(self: *Assembler, rt: Reg, rn: Reg, off: u12) EncodeError!void { try self.emit(encStrbUoff(rt, rn, off)); }
    pub fn ldrbReg(self: *Assembler, rt: Reg, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encLdrbReg(rt, rn, rm)); }
    pub fn strbReg(self: *Assembler, rt: Reg, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encStrbReg(rt, rn, rm)); }
    pub fn ldrXRegLsl3(self: *Assembler, rt: Reg, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encLdrXRegLsl3(rt, rn, rm)); }
    pub fn strXRegLsl3(self: *Assembler, rt: Reg, rn: Reg, rm: Reg) EncodeError!void { try self.emit(encStrXRegLsl3(rt, rn, rm)); }
    pub fn stpPre64(self: *Assembler, rt1: Reg, rt2: Reg, rn: Reg, off: i10) EncodeError!void { try self.emit(try encStpPre64(rt1, rt2, rn, off)); }
    pub fn ldpPost64(self: *Assembler, rt1: Reg, rt2: Reg, rn: Reg, off: i10) EncodeError!void { try self.emit(try encLdpPost64(rt1, rt2, rn, off)); }
    pub fn stpOff64(self: *Assembler, rt1: Reg, rt2: Reg, rn: Reg, off: i10) EncodeError!void { try self.emit(try encStpOff64(rt1, rt2, rn, off)); }
    pub fn ldpOff64(self: *Assembler, rt1: Reg, rt2: Reg, rn: Reg, off: i10) EncodeError!void { try self.emit(try encLdpOff64(rt1, rt2, rn, off)); }
    pub fn svcDarwin(self: *Assembler) EncodeError!void { try self.emit(encSvc(0x80)); }
    pub fn ret(self: *Assembler) EncodeError!void { try self.emit(encRet(.lr)); }

    pub fn movImm64(self: *Assembler, rd: Reg, val: u64) EncodeError!void {
        if (val == 0) return self.movz(rd, 0, 0);
        if ((~val) <= 0xFFFF) return self.movn(rd, @truncate(~val), 0);
        var emitted = false;
        inline for (0..4) |chunk_i| {
            const part: u16 = @truncate(val >> @intCast(chunk_i * 16));
            if (part != 0) {
                if (!emitted) {
                    try self.movz(rd, part, @intCast(chunk_i));
                    emitted = true;
                } else try self.movk(rd, part, @intCast(chunk_i));
            }
        }
    }

    pub fn b(self: *Assembler, target: Label) EncodeError!void {
        try self.fixups.append(self.gpa, .{ .byte_off = self.offset(), .label_id = target.id, .kind = .b26 });
        try self.emit(encB(0));
    }
    pub fn bl(self: *Assembler, target: Label) EncodeError!void {
        try self.fixups.append(self.gpa, .{ .byte_off = self.offset(), .label_id = target.id, .kind = .bl26 });
        try self.emit(encBl(0));
    }
    pub fn bCond(self: *Assembler, cond: Cond, target: Label) EncodeError!void {
        try self.fixups.append(self.gpa, .{ .byte_off = self.offset(), .label_id = target.id, .kind = .b_cond19, .cond = cond });
        try self.emit(encBCond(cond, 0));
    }
    pub fn cbz(self: *Assembler, is_64: bool, rt: Reg, target: Label) EncodeError!void {
        try self.fixups.append(self.gpa, .{ .byte_off = self.offset(), .label_id = target.id, .kind = .cbz19, .reg = rt, .is_64 = is_64 });
        try self.emit(encCbz(is_64, rt, 0));
    }
    pub fn cbnz(self: *Assembler, is_64: bool, rt: Reg, target: Label) EncodeError!void {
        try self.fixups.append(self.gpa, .{ .byte_off = self.offset(), .label_id = target.id, .kind = .cbnz19, .reg = rt, .is_64 = is_64 });
        try self.emit(encCbnz(is_64, rt, 0));
    }
    pub fn adrConst(self: *Assembler, rd: Reg, const_off: u32) EncodeError!void {
        try self.const_fixups.append(self.gpa, .{ .byte_off = self.offset(), .const_off = const_off, .reg = rd });
        try self.emit(encAdr(rd, 0));
    }

    pub fn patchBranches(self: *Assembler) EncodeError!void {
        for (self.fixups.items) |fx| {
            const target_off = self.labels.items[fx.label_id] orelse return error.UnboundLabel;
            const byte_delta: i64 = @as(i64, target_off) - @as(i64, fx.byte_off);
            const inst: u32 = switch (fx.kind) {
                .b26, .bl26 => blk: {
                    const wd = @divExact(byte_delta, 4);
                    if (wd < -(1 << 25) or wd >= (1 << 25)) return error.BranchOutOfRange;
                    const imm26: i26 = @intCast(wd);
                    break :blk if (fx.kind == .b26) encB(imm26) else encBl(imm26);
                },
                .b_cond19, .cbz19, .cbnz19 => blk: {
                    const wd = @divExact(byte_delta, 4);
                    if (wd < -(1 << 18) or wd >= (1 << 18)) return error.BranchOutOfRange;
                    const imm19: i19 = @intCast(wd);
                    break :blk switch (fx.kind) {
                        .b_cond19 => encBCond(fx.cond, imm19),
                        .cbz19 => encCbz(fx.is_64, fx.reg, imm19),
                        .cbnz19 => encCbnz(fx.is_64, fx.reg, imm19),
                        else => unreachable,
                    };
                },
                .adr21 => blk: {
                    if (byte_delta < -(1 << 20) or byte_delta >= (1 << 20)) return error.OffsetOutOfRange;
                    break :blk encAdr(fx.reg, @intCast(byte_delta));
                },
            };
            std.mem.writeInt(u32, self.code.items[fx.byte_off..][0..4], inst, .little);
        }
    }

    pub fn patchConstRefs(self: *Assembler, const_base_from_text: u32) EncodeError!void {
        for (self.const_fixups.items) |fx| {
            const delta: i64 = @as(i64, const_base_from_text) + @as(i64, fx.const_off) - @as(i64, fx.byte_off);
            if (delta < -(1 << 20) or delta >= (1 << 20)) return error.OffsetOutOfRange;
            std.mem.writeInt(u32, self.code.items[fx.byte_off..][0..4], encAdr(fx.reg, @intCast(delta)), .little);
        }
    }
};
