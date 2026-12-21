//! Pure Layer 1 AArch64 (ARM64) extended ALU, bitwise, shift, conditional-set,
//! and signed-offset stack-frame load/store instruction encoders.
//! Companion module to `arm64_enc.zig` — zero external dependencies.

const enc = @import("arm64_enc.zig");

pub const Reg = enc.Reg;
pub const Cond = enc.Cond;
pub const EncodeError = enc.EncodeError;

inline fn sfBit(is_64: bool) u32 {
    return if (is_64) 0x8000_0000 else 0;
}

/// `SDIV Xd, Xn, Xm` (signed integer division).
pub fn encSdiv(is_64: bool, rd: Reg, rn: Reg, rm: Reg) u32 {
    return sfBit(is_64) | 0x1AC0_0C00 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc();
}

/// `AND Xd, Xn, Xm` (bitwise AND).
pub fn encAndReg(is_64: bool, rd: Reg, rn: Reg, rm: Reg) u32 {
    return sfBit(is_64) | 0x0A00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc();
}

/// `ORR Xd, Xn, Xm` (bitwise OR).
pub fn encOrrReg(is_64: bool, rd: Reg, rn: Reg, rm: Reg) u32 {
    return sfBit(is_64) | 0x2A00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc();
}

/// `EOR Xd, Xn, Xm` (bitwise XOR).
pub fn encEorReg(is_64: bool, rd: Reg, rn: Reg, rm: Reg) u32 {
    return sfBit(is_64) | 0x4A00_0000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc();
}

/// `LSLV Xd, Xn, Xm` (variable logical shift left).
pub fn encLslv(is_64: bool, rd: Reg, rn: Reg, rm: Reg) u32 {
    return sfBit(is_64) | 0x1AC0_2000 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc();
}

/// `LSRV Xd, Xn, Xm` (variable logical shift right).
pub fn encLsrv(is_64: bool, rd: Reg, rn: Reg, rm: Reg) u32 {
    return sfBit(is_64) | 0x1AC0_2400 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc();
}

/// `ASRV Xd, Xn, Xm` (variable arithmetic shift right).
pub fn encAsrv(is_64: bool, rd: Reg, rn: Reg, rm: Reg) u32 {
    return sfBit(is_64) | 0x1AC0_2800 | (rm.enc() << 16) | (rn.enc() << 5) | rd.enc();
}

/// `NEG Xd, Xm` (alias of `SUB Xd, XZR, Xm`).
pub fn encNeg(is_64: bool, rd: Reg, rm: Reg) u32 {
    return sfBit(is_64) | 0x4B00_03E0 | (rm.enc() << 16) | rd.enc();
}

/// `MOVN Xd, #imm16, LSL #(hw*16)` (move wide with NOT).
pub fn encMovn(is_64: bool, rd: Reg, imm16: u16, hw: u2) u32 {
    return sfBit(is_64) | 0x1280_0000 | (@as(u32, hw) << 21) | (@as(u32, imm16) << 5) | rd.enc();
}

/// `CSET Xd, cond` (alias of `CSINC Xd, XZR, XZR, invert(cond)`).
pub fn encCset(is_64: bool, rd: Reg, cond: Cond) u32 {
    const inv: u32 = @as(u32, @intFromEnum(cond)) ^ 1;
    return sfBit(is_64) | 0x1A9F_07E0 | (inv << 12) | rd.enc();
}

/// `LDUR Xt, [Xn, #simm9]` (64-bit load with signed 9-bit byte offset `-256..+255`, ideal for FP-relative locals).
pub fn encLdur64(rt: Reg, rn: Reg, simm9: i9) u32 {
    return 0xF840_0000 | (@as(u32, @as(u9, @bitCast(simm9))) << 12) | (rn.enc() << 5) | rt.enc();
}

/// `STUR Xt, [Xn, #simm9]` (64-bit store with signed 9-bit byte offset `-256..+255`, ideal for FP-relative locals).
pub fn encStur64(rt: Reg, rn: Reg, simm9: i9) u32 {
    return 0xF800_0000 | (@as(u32, @as(u9, @bitCast(simm9))) << 12) | (rn.enc() << 5) | rt.enc();
}

fn encodePairImm7(byte_off: i10) EncodeError!u32 {
    if (@mod(byte_off, 8) != 0) return error.UnalignedOffset;
    const scaled = @divExact(byte_off, 8);
    if (scaled < -64 or scaled > 63) return error.OffsetOutOfRange;
    return @as(u32, @as(u7, @bitCast(@as(i7, @intCast(scaled))))) << 15;
}

/// `STP Xt1, Xt2, [Xn, #byte_off]` (64-bit signed-offset pair store, non-indexing).
pub fn encStpOff64(rt1: Reg, rt2: Reg, rn: Reg, byte_off: i10) EncodeError!u32 {
    return 0xA900_0000 | (try encodePairImm7(byte_off)) | (rt2.enc() << 10) | (rn.enc() << 5) | rt1.enc();
}

/// `LDP Xt1, Xt2, [Xn, #byte_off]` (64-bit signed-offset pair load, non-indexing).
pub fn encLdpOff64(rt1: Reg, rt2: Reg, rn: Reg, byte_off: i10) EncodeError!u32 {
    return 0xA940_0000 | (try encodePairImm7(byte_off)) | (rt2.enc() << 10) | (rn.enc() << 5) | rt1.enc();
}
