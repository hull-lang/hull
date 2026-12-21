//! Pure Layer 1 Darwin ARM64 runtime helpers emitted into standalone NEON/Scalar Mach-O
//! binaries: SYS_write, u64 decimal print, SYS_mmap RW anonymous buffer allocation,
//! CNTVCT_EL0 -> ns conversion, deterministic SoA buffer initializers, and f32 checksum.

const std = @import("std");
const enc = @import("arm64_enc.zig");
const neon = @import("arm64_neon.zig");

const Assembler = enc.Assembler;
const NeonEmitter = neon.NeonEmitter;

pub const ConstPool = struct {
    gpa: std.mem.Allocator,
    bytes: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *ConstPool) void { self.bytes.deinit(self.gpa); }
    pub fn add(self: *ConstPool, s: []const u8) !u32 {
        const off: u32 = @intCast(self.bytes.items.len);
        try self.bytes.appendSlice(self.gpa, s);
        return off;
    }
};

pub fn emitWriteStr(a: *Assembler, fn_write: enc.Label, off: u32, len: u32) !void {
    try a.adrConst(.x1, off);
    try a.movImm64(.x2, len);
    try a.bl(fn_write);
}

pub fn emitKeyU64(a: *Assembler, lbl: RuntimeLabels, key_off: u32, key_len: u32, nl_off: u32, val_reg: enc.Reg) !void {
    std.debug.assert(val_reg != .x0 and val_reg != .x1 and val_reg != .x2 and val_reg != .x16);
    try emitWriteStr(a, lbl.write, key_off, key_len);
    try a.movReg(.x0, val_reg);
    try a.bl(lbl.write_u64);
    try emitWriteStr(a, lbl.write, nl_off, 1);
}

pub fn emitKeyU64Imm(a: *Assembler, lbl: RuntimeLabels, key_off: u32, key_len: u32, nl_off: u32, val: u64) !void {
    try emitWriteStr(a, lbl.write, key_off, key_len);
    try a.movImm64(.x0, val);
    try a.bl(lbl.write_u64);
    try emitWriteStr(a, lbl.write, nl_off, 1);
}

pub const RuntimeLabels = struct {
    write: enc.Label,
    write_u64: enc.Label,
    mmap: enc.Label,
    ticks_ns: enc.Label,
    init_flags: enc.Label,
    init_phys: enc.Label,
    checksum: enc.Label,

    pub fn create(a: *Assembler) enc.EncodeError!RuntimeLabels {
        return .{
            .write = try a.newLabel(),
            .write_u64 = try a.newLabel(),
            .mmap = try a.newLabel(),
            .ticks_ns = try a.newLabel(),
            .init_flags = try a.newLabel(),
            .init_phys = try a.newLabel(),
            .checksum = try a.newLabel(),
        };
    }
};

pub fn emitAll(a: *Assembler, n: NeonEmitter, lbl: RuntimeLabels) enc.EncodeError!void {
    // fn_write(x1=ptr, x2=len) via Darwin SYS_write (4)
    a.bind(lbl.write);
    try a.movz(.x0, 1, 0);
    try a.movz(.x16, 4, 0);
    try a.svcDarwin();
    try a.ret();

    // fn_write_u64(x0=val)
    a.bind(lbl.write_u64);
    const l_dec = try a.newLabel();
    try a.stpPre64(.fp, .lr, .sp_zr, -16);
    try a.subImm(.sp_zr, .sp_zr, 32);
    try a.addImm(.x1, .sp_zr, 32);
    try a.movz(.x2, 0, 0);
    try a.movz(.x3, 10, 0);
    a.bind(l_dec);
    try a.udiv(.x4, .x0, .x3);
    try a.msub(.x5, .x4, .x3, .x0);
    try a.addImm(.x5, .x5, 48);
    try a.subImm(.x1, .x1, 1);
    try a.strb(.x5, .x1, 0);
    try a.addImm(.x2, .x2, 1);
    try a.movReg(.x0, .x4);
    try a.cbnz(true, .x0, l_dec);
    try a.bl(lbl.write);
    try a.addImm(.sp_zr, .sp_zr, 32);
    try a.ldpPost64(.fp, .lr, .sp_zr, 16);
    try a.ret();

    // fn_mmap(x0=len) -> x0=ptr via Darwin SYS_mmap (197), RW anonymous private
    a.bind(lbl.mmap);
    try a.movReg(.x1, .x0);
    try a.movz(.x0, 0, 0);
    try a.movz(.x2, 3, 0);
    try a.movz(.x3, 0x1002, 0);
    try a.movn(.x4, 0, 0);
    try a.movz(.x5, 0, 0);
    try a.movz(.x16, 197, 0);
    try a.svcDarwin();
    try a.ret();

    // fn_ticks_ns(x0=ticks) -> x0 = (ticks * 1e9) / CNTFRQ_EL0
    a.bind(lbl.ticks_ns);
    try a.movImm64(.x1, 1_000_000_000);
    try a.mul(.x0, .x0, .x1);
    try n.mrsCntfrq(.x2);
    try a.udiv(.x0, .x0, .x2);
    try a.ret();

    // fn_init_flags(x0=ptr, x1=len): ptr[i] = ((i * 13 + 7) ^ (i >> 4)) & 3
    a.bind(lbl.init_flags);
    const l_if_loop = try a.newLabel();
    const l_if_done = try a.newLabel();
    try a.cbz(true, .x1, l_if_done);
    try a.movz(.x2, 0, 0);
    try a.movz(.x3, 13, 0);
    try a.movz(.x4, 4, 0);
    try a.movz(.x5, 3, 0);
    a.bind(l_if_loop);
    try a.mul(.x6, .x2, .x3);
    try a.addImm(.x6, .x6, 7);
    try a.lsrv(.x7, .x2, .x4);
    try a.eorReg(.x6, .x6, .x7);
    try a.andReg(.x6, .x6, .x5);
    try a.strbReg(.x6, .x0, .x2);
    try a.addImm(.x2, .x2, 1);
    try a.cmpReg(.x2, .x1);
    try a.bCond(.lo, l_if_loop);
    a.bind(l_if_done);
    try a.ret();

    // fn_init_phys(x0=base, x1=stride, x2=len)
    a.bind(lbl.init_phys);
    const l_ip_loop = try a.newLabel();
    const l_ip_done = try a.newLabel();
    try a.cbz(true, .x2, l_ip_done);
    try a.addReg(.x3, .x0, .x1);
    try a.addReg(.x4, .x3, .x1);
    try a.addReg(.x5, .x4, .x1);
    try a.movImm64(.x6, 0x3A80_0000); // 1/1024.0f
    try n.fmovFromW(.v4, .x6);
    try a.movImm64(.x6, 0x3B80_0000); // 1/256.0f
    try n.fmovFromW(.v5, .x6);
    try a.movz(.x6, 0, 0);
    try a.movz(.x7, 1023, 0);
    try a.movz(.x8, 255, 0);
    try a.movz(.x9, 3, 0);
    try a.movz(.x10, 7, 0);
    try a.movz(.x11, 11, 0);
    a.bind(l_ip_loop);
    try a.andReg(.x12, .x6, .x7);
    try n.ucvtfSX(.v0, .x12);
    try n.fmulS(.v0, .v0, .v4);
    try n.strSPost(.v0, .x0, 4);
    try a.mul(.x12, .x6, .x9);
    try a.addImm(.x12, .x12, 7);
    try a.andReg(.x12, .x12, .x7);
    try n.ucvtfSX(.v0, .x12);
    try n.fmulS(.v0, .v0, .v4);
    try n.strSPost(.v0, .x3, 4);
    try a.mul(.x12, .x6, .x10);
    try a.addImm(.x12, .x12, 11);
    try a.andReg(.x12, .x12, .x8);
    try a.addImm(.x12, .x12, 1);
    try n.ucvtfSX(.v0, .x12);
    try n.fmulS(.v0, .v0, .v5);
    try n.strSPost(.v0, .x4, 4);
    try a.mul(.x12, .x6, .x11);
    try a.addImm(.x12, .x12, 5);
    try a.andReg(.x12, .x12, .x8);
    try a.addImm(.x12, .x12, 1);
    try n.ucvtfSX(.v0, .x12);
    try n.fmulS(.v0, .v0, .v5);
    try n.strSPost(.v0, .x5, 4);
    try a.addImm(.x6, .x6, 1);
    try a.cmpReg(.x6, .x2);
    try a.bCond(.lo, l_ip_loop);
    a.bind(l_ip_done);
    try a.ret();

    // fn_checksum(x0=x, x1=y, x2=len) -> x0 = rolling 64-bit IEEE-754 bit checksum
    a.bind(lbl.checksum);
    const l_ck_loop = try a.newLabel();
    const l_ck_done = try a.newLabel();
    try a.movz(.x3, 0, 0);
    try a.movz(.x4, 31, 0);
    try a.cbz(true, .x2, l_ck_done);
    a.bind(l_ck_loop);
    try a.ldr32(.x5, .x0, 0);
    try a.ldr32(.x6, .x1, 0);
    try a.addImm(.x0, .x0, 4);
    try a.addImm(.x1, .x1, 4);
    try a.mul(.x3, .x3, .x4);
    try a.addReg(.x3, .x3, .x5);
    try a.mul(.x3, .x3, .x4);
    try a.addReg(.x3, .x3, .x6);
    try a.subImm(.x2, .x2, 1);
    try a.cbnz(true, .x2, l_ck_loop);
    a.bind(l_ck_done);
    try a.movReg(.x0, .x3);
    try a.ret();
}
