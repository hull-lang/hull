//! Pure Layer 1 ARMv8-A Advanced SIMD (NEON 128-bit V0..V31 / Q0..Q31 & scalar S0..S31)
//! 32-bit little-endian instruction encoders + Apple Silicon virtual counter (`CNTVCT_EL0`).
//! Zero external dependencies, zero LLVM, zero C compiler.

const std = @import("std");
const enc = @import("arm64_enc.zig");

pub const Reg = enc.Reg;
pub const Assembler = enc.Assembler;
pub const EncodeError = enc.EncodeError;

pub const VReg = enum(u5) {
    v0 = 0, v1 = 1, v2 = 2, v3 = 3, v4 = 4, v5 = 5, v6 = 6, v7 = 7,
    v8 = 8, v9 = 9, v10 = 10, v11 = 11, v12 = 12, v13 = 13, v14 = 14, v15 = 15,
    v16 = 16, v17 = 17, v18 = 18, v19 = 19, v20 = 20, v21 = 21, v22 = 22, v23 = 23,
    v24 = 24, v25 = 25, v26 = 26, v27 = 27, v28 = 28, v29 = 29, v30 = 30, v31 = 31,

    pub inline fn enc(self: VReg) u32 {
        return @intFromEnum(self);
    }
};

// --- 128-bit Vector (Q) & 32-bit Scalar Float (S) Loads / Stores ---

pub fn encLdrQ(vt: VReg, rn: Reg, byte_off: u16) EncodeError!u32 {
    if ((byte_off & 15) != 0) return error.UnalignedOffset;
    return 0x3DC0_0000 | (@as(u32, byte_off >> 4) << 10) | (rn.enc() << 5) | vt.enc();
}

pub fn encStrQ(vt: VReg, rn: Reg, byte_off: u16) EncodeError!u32 {
    if ((byte_off & 15) != 0) return error.UnalignedOffset;
    return 0x3D80_0000 | (@as(u32, byte_off >> 4) << 10) | (rn.enc() << 5) | vt.enc();
}

pub fn encLdrQPost(vt: VReg, rn: Reg, simm9: i9) u32 {
    return 0x3CC0_0400 | (@as(u32, @as(u9, @bitCast(simm9))) << 12) | (rn.enc() << 5) | vt.enc();
}

pub fn encStrQPost(vt: VReg, rn: Reg, simm9: i9) u32 {
    return 0x3C80_0400 | (@as(u32, @as(u9, @bitCast(simm9))) << 12) | (rn.enc() << 5) | vt.enc();
}

pub fn encLdrS(vt: VReg, rn: Reg, byte_off: u14) EncodeError!u32 {
    if ((byte_off & 3) != 0) return error.UnalignedOffset;
    return 0xBD40_0000 | (@as(u32, byte_off >> 2) << 10) | (rn.enc() << 5) | vt.enc();
}

pub fn encStrS(vt: VReg, rn: Reg, byte_off: u14) EncodeError!u32 {
    if ((byte_off & 3) != 0) return error.UnalignedOffset;
    return 0xBD00_0000 | (@as(u32, byte_off >> 2) << 10) | (rn.enc() << 5) | vt.enc();
}

pub fn encLdrSPost(vt: VReg, rn: Reg, simm9: i9) u32 {
    return 0xBC40_0400 | (@as(u32, @as(u9, @bitCast(simm9))) << 12) | (rn.enc() << 5) | vt.enc();
}

pub fn encStrSPost(vt: VReg, rn: Reg, simm9: i9) u32 {
    return 0xBC00_0400 | (@as(u32, @as(u9, @bitCast(simm9))) << 12) | (rn.enc() << 5) | vt.enc();
}

// --- Vector Constant, Broadcast, Extract ---

pub fn encMovi16B(vd: VReg, imm8: u8) u32 {
    const abc: u32 = (imm8 >> 5) & 0x7;
    const defgh: u32 = imm8 & 0x1F;
    return 0x4F00_E400 | (abc << 16) | (defgh << 5) | vd.enc();
}

pub fn encDup4SLane(vd: VReg, vn: VReg, lane: u2) u32 { return 0x4E04_0400 | (@as(u32, lane) << 19) | (vn.enc() << 5) | vd.enc(); }
pub fn encDup16BGpr(vd: VReg, rn: Reg) u32 { return 0x4E01_0C00 | (rn.enc() << 5) | vd.enc(); }
pub fn encUmovH(rd: Reg, vn: VReg, lane: u3) u32 { return 0x0E02_3C00 | (@as(u32, lane) << 18) | (vn.enc() << 5) | rd.enc(); }
pub fn encUmovB(rd: Reg, vn: VReg, lane: u4) u32 { return 0x0E01_3C00 | (@as(u32, lane) << 17) | (vn.enc() << 5) | rd.enc(); }

// --- Integer Vector Compare, Shift, Arithmetic & Horizontal Reductions ---

pub fn encCmeq16BZero(vd: VReg, vn: VReg) u32 { return 0x4E20_9800 | (vn.enc() << 5) | vd.enc(); }
pub fn encAdd16B(vd: VReg, vn: VReg, vm: VReg) u32 { return 0x4E20_8400 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc(); }
pub fn encSub16B(vd: VReg, vn: VReg, vm: VReg) u32 { return 0x6E20_8400 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc(); }
pub fn encAnd16B(vd: VReg, vn: VReg, vm: VReg) u32 { return 0x4E20_1C00 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc(); }
pub fn encNeg16B(vd: VReg, vn: VReg) u32 { return 0x6E20_B800 | (vn.enc() << 5) | vd.enc(); }
pub fn encAddv16B(vd: VReg, vn: VReg) u32 { return 0x4E31_B800 | (vn.enc() << 5) | vd.enc(); }
pub fn encUaddlv16B(vd: VReg, vn: VReg) u32 { return 0x6E30_3800 | (vn.enc() << 5) | vd.enc(); }

pub fn encUshr16B(vd: VReg, vn: VReg, shift: u4) EncodeError!u32 {
    if (shift < 1 or shift > 8) return error.OffsetOutOfRange;
    return 0x6F00_0400 | ((@as(u32, 16) - @as(u32, shift)) << 16) | (vn.enc() << 5) | vd.enc();
}

// --- 4-Wide Floating-Point Vector (`4S`), Scalar Float (`S`), & Architectural Counter ---

pub fn encFadd4S(vd: VReg, vn: VReg, vm: VReg) u32 { return 0x4E20_D400 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc(); }
pub fn encFmul4S(vd: VReg, vn: VReg, vm: VReg) u32 { return 0x6E20_DC00 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc(); }
pub fn encFmla4S(vd: VReg, vn: VReg, vm: VReg) u32 { return 0x4E20_CC00 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc(); }
pub fn encFmovFromW(vd: VReg, rn: Reg) u32 { return 0x1E27_0000 | (rn.enc() << 5) | vd.enc(); }
pub fn encFmovToW(rd: Reg, vn: VReg) u32 { return 0x1E26_0000 | (vn.enc() << 5) | rd.enc(); }
pub fn encFaddS(vd: VReg, vn: VReg, vm: VReg) u32 { return 0x1E20_2800 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc(); }
pub fn encFmulS(vd: VReg, vn: VReg, vm: VReg) u32 { return 0x1E20_0800 | (vm.enc() << 16) | (vn.enc() << 5) | vd.enc(); }
pub fn encFmaddS(vd: VReg, vn: VReg, vm: VReg, va: VReg) u32 { return 0x1F00_0000 | (vm.enc() << 16) | (va.enc() << 10) | (vn.enc() << 5) | vd.enc(); }
pub fn encUcvtfSX(vd: VReg, rn: Reg) u32 { return 0x9E23_0000 | (rn.enc() << 5) | vd.enc(); }
pub fn encMrsCntvct(rt: Reg) u32 { return 0xD53B_E040 | rt.enc(); }
pub fn encMrsCntfrq(rt: Reg) u32 { return 0xD53B_E000 | rt.enc(); }
pub fn encIsb() u32 { return 0xD503_3FDF; }

// --- Convenience Assembler Emitter Wrapper ---

pub const NeonEmitter = struct {
    a: *Assembler,

    pub fn ldrQ(self: NeonEmitter, vt: VReg, rn: Reg, off: u16) EncodeError!void { try self.a.emit(try encLdrQ(vt, rn, off)); }
    pub fn strQ(self: NeonEmitter, vt: VReg, rn: Reg, off: u16) EncodeError!void { try self.a.emit(try encStrQ(vt, rn, off)); }
    pub fn ldrQPost(self: NeonEmitter, vt: VReg, rn: Reg, simm9: i9) EncodeError!void { try self.a.emit(encLdrQPost(vt, rn, simm9)); }
    pub fn strQPost(self: NeonEmitter, vt: VReg, rn: Reg, simm9: i9) EncodeError!void { try self.a.emit(encStrQPost(vt, rn, simm9)); }
    pub fn ldrS(self: NeonEmitter, vt: VReg, rn: Reg, off: u14) EncodeError!void { try self.a.emit(try encLdrS(vt, rn, off)); }
    pub fn strS(self: NeonEmitter, vt: VReg, rn: Reg, off: u14) EncodeError!void { try self.a.emit(try encStrS(vt, rn, off)); }
    pub fn ldrSPost(self: NeonEmitter, vt: VReg, rn: Reg, simm9: i9) EncodeError!void { try self.a.emit(encLdrSPost(vt, rn, simm9)); }
    pub fn strSPost(self: NeonEmitter, vt: VReg, rn: Reg, simm9: i9) EncodeError!void { try self.a.emit(encStrSPost(vt, rn, simm9)); }
    pub fn movi16B(self: NeonEmitter, vd: VReg, imm8: u8) EncodeError!void { try self.a.emit(encMovi16B(vd, imm8)); }
    pub fn dup4SLane(self: NeonEmitter, vd: VReg, vn: VReg, lane: u2) EncodeError!void { try self.a.emit(encDup4SLane(vd, vn, lane)); }
    pub fn dup16BGpr(self: NeonEmitter, vd: VReg, rn: Reg) EncodeError!void { try self.a.emit(encDup16BGpr(vd, rn)); }
    pub fn umovH(self: NeonEmitter, rd: Reg, vn: VReg, lane: u3) EncodeError!void { try self.a.emit(encUmovH(rd, vn, lane)); }
    pub fn cmeq16BZero(self: NeonEmitter, vd: VReg, vn: VReg) EncodeError!void { try self.a.emit(encCmeq16BZero(vd, vn)); }
    pub fn ushr16B(self: NeonEmitter, vd: VReg, vn: VReg, shift: u4) EncodeError!void { try self.a.emit(try encUshr16B(vd, vn, shift)); }
    pub fn add16B(self: NeonEmitter, vd: VReg, vn: VReg, vm: VReg) EncodeError!void { try self.a.emit(encAdd16B(vd, vn, vm)); }
    pub fn sub16B(self: NeonEmitter, vd: VReg, vn: VReg, vm: VReg) EncodeError!void { try self.a.emit(encSub16B(vd, vn, vm)); }
    pub fn uaddlv16B(self: NeonEmitter, vd: VReg, vn: VReg) EncodeError!void { try self.a.emit(encUaddlv16B(vd, vn)); }
    pub fn fadd4S(self: NeonEmitter, vd: VReg, vn: VReg, vm: VReg) EncodeError!void { try self.a.emit(encFadd4S(vd, vn, vm)); }
    pub fn fmul4S(self: NeonEmitter, vd: VReg, vn: VReg, vm: VReg) EncodeError!void { try self.a.emit(encFmul4S(vd, vn, vm)); }
    pub fn fmla4S(self: NeonEmitter, vd: VReg, vn: VReg, vm: VReg) EncodeError!void { try self.a.emit(encFmla4S(vd, vn, vm)); }
    pub fn fmovFromW(self: NeonEmitter, vd: VReg, rn: Reg) EncodeError!void { try self.a.emit(encFmovFromW(vd, rn)); }
    pub fn fmovToW(self: NeonEmitter, rd: Reg, vn: VReg) EncodeError!void { try self.a.emit(encFmovToW(rd, vn)); }
    pub fn faddS(self: NeonEmitter, vd: VReg, vn: VReg, vm: VReg) EncodeError!void { try self.a.emit(encFaddS(vd, vn, vm)); }
    pub fn fmulS(self: NeonEmitter, vd: VReg, vn: VReg, vm: VReg) EncodeError!void { try self.a.emit(encFmulS(vd, vn, vm)); }
    pub fn fmaddS(self: NeonEmitter, vd: VReg, vn: VReg, vm: VReg, va: VReg) EncodeError!void { try self.a.emit(encFmaddS(vd, vn, vm, va)); }
    pub fn ucvtfSX(self: NeonEmitter, vd: VReg, rn: Reg) EncodeError!void { try self.a.emit(encUcvtfSX(vd, rn)); }
    pub fn mrsCntvct(self: NeonEmitter, rt: Reg) EncodeError!void { try self.a.emit(encMrsCntvct(rt)); }
    pub fn mrsCntfrq(self: NeonEmitter, rt: Reg) EncodeError!void { try self.a.emit(encMrsCntfrq(rt)); }
    pub fn isb(self: NeonEmitter) EncodeError!void { try self.a.emit(encIsb()); }
};

test "arm64_neon exact 32-bit ARMv8-A NEON & scalar float instruction bit patterns" {
    try std.testing.expectEqual(@as(u32, 0x3DC0_0420), try encLdrQ(.v0, .x1, 16));
    try std.testing.expectEqual(@as(u32, 0x3D80_0862), try encStrQ(.v2, .x3, 32));
    try std.testing.expectEqual(@as(u32, 0x3CC1_0420), encLdrQPost(.v0, .x1, 16));
    try std.testing.expectEqual(@as(u32, 0x3C81_0462), encStrQPost(.v2, .x3, 16));
    try std.testing.expectEqual(@as(u32, 0xBD40_0420), try encLdrS(.v0, .x1, 4));
    try std.testing.expectEqual(@as(u32, 0xBD00_0862), try encStrS(.v2, .x3, 8));
    try std.testing.expectEqual(@as(u32, 0xBC40_4420), encLdrSPost(.v0, .x1, 4));
    try std.testing.expectEqual(@as(u32, 0xBC00_4462), encStrSPost(.v2, .x3, 4));

    try std.testing.expectEqual(@as(u32, 0x4F00_E400), encMovi16B(.v0, 0));
    try std.testing.expectEqual(@as(u32, 0x4F05_E563), encMovi16B(.v3, 0xAB));
    try std.testing.expectEqual(@as(u32, 0x4E04_0424), encDup4SLane(.v4, .v1, 0));
    try std.testing.expectEqual(@as(u32, 0x4E1C_0424), encDup4SLane(.v4, .v1, 3));
    try std.testing.expectEqual(@as(u32, 0x4E01_0C45), encDup16BGpr(.v5, .x2));
    try std.testing.expectEqual(@as(u32, 0x0E02_3C40), encUmovH(.x0, .v2, 0));
    try std.testing.expectEqual(@as(u32, 0x0E1E_3C40), encUmovH(.x0, .v2, 7));
    try std.testing.expectEqual(@as(u32, 0x0E01_3C40), encUmovB(.x0, .v2, 0));
    try std.testing.expectEqual(@as(u32, 0x0E1F_3C40), encUmovB(.x0, .v2, 15));

    try std.testing.expectEqual(@as(u32, 0x4E20_9801), encCmeq16BZero(.v1, .v0));
    try std.testing.expectEqual(@as(u32, 0x6F09_0421), try encUshr16B(.v1, .v1, 7));
    try std.testing.expectEqual(@as(u32, 0x6F0F_0421), try encUshr16B(.v1, .v1, 1));
    try std.testing.expectEqual(@as(u32, 0x6F08_0421), try encUshr16B(.v1, .v1, 8));
    try std.testing.expectEqual(@as(u32, 0x6E30_3822), encUaddlv16B(.v2, .v1));
    try std.testing.expectEqual(@as(u32, 0x4E31_B822), encAddv16B(.v2, .v1));
    try std.testing.expectEqual(@as(u32, 0x4E21_8442), encAdd16B(.v2, .v2, .v1));
    try std.testing.expectEqual(@as(u32, 0x6E21_8442), encSub16B(.v2, .v2, .v1));
    try std.testing.expectEqual(@as(u32, 0x4E21_1C02), encAnd16B(.v2, .v0, .v1));
    try std.testing.expectEqual(@as(u32, 0x6E20_B822), encNeg16B(.v2, .v1));

    try std.testing.expectEqual(@as(u32, 0x4E22_D420), encFadd4S(.v0, .v1, .v2));
    try std.testing.expectEqual(@as(u32, 0x6E22_DC20), encFmul4S(.v0, .v1, .v2));
    try std.testing.expectEqual(@as(u32, 0x4E22_CC20), encFmla4S(.v0, .v1, .v2));
    try std.testing.expectEqual(@as(u32, 0x1E27_0020), encFmovFromW(.v0, .x1));
    try std.testing.expectEqual(@as(u32, 0x1E26_0020), encFmovToW(.x0, .v1));
    try std.testing.expectEqual(@as(u32, 0x1E22_2820), encFaddS(.v0, .v1, .v2));
    try std.testing.expectEqual(@as(u32, 0x1E22_0820), encFmulS(.v0, .v1, .v2));
    try std.testing.expectEqual(@as(u32, 0x1F02_0C20), encFmaddS(.v0, .v1, .v2, .v3));
    try std.testing.expectEqual(@as(u32, 0x9E23_0020), encUcvtfSX(.v0, .x1));
    try std.testing.expectEqual(@as(u32, 0xD53B_E040), encMrsCntvct(.x0));
    try std.testing.expectEqual(@as(u32, 0xD53B_E001), encMrsCntfrq(.x1));
    try std.testing.expectEqual(@as(u32, 0xD503_3FDF), encIsb());

    try std.testing.expectError(error.UnalignedOffset, encLdrQ(.v0, .x1, 8));
    try std.testing.expectError(error.UnalignedOffset, encStrQ(.v0, .x1, 4));
    try std.testing.expectError(error.UnalignedOffset, encLdrS(.v0, .x1, 2));
    try std.testing.expectError(error.OffsetOutOfRange, encUshr16B(.v0, .v1, 0));
    try std.testing.expectError(error.OffsetOutOfRange, encUshr16B(.v0, .v1, 9));
}
