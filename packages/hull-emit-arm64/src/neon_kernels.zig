//! Pure Layer 1 Apple Silicon ARM64 NEON 128-bit SIMD SoA kernel & Mach-O emitter.
//! Emits standalone macOS ARM64 Mach-O binaries (zero LLVM, zero clang, zero zig cc,
//! pure Darwin SVC #0x80 syscalls + CNTVCT_EL0 hardware counter) for two Slab SoA workloads:
//!   1. `count_zero_u8(ptr, len)`: 128-bit NEON (`LDR Q`, `CMEQ.16B #0`, `SUB.16B`, `USHR.16B #7`,
//!      `UADDLV.16B`, `UMOV.H`) vs scalar byte loop.
//!   2. `integrate_pos_f32(x, y, vx, vy, len, dt)`: 4-wide NEON `FMLA.4S` (`x += vx*dt`, `y += vy*dt`)
//!      vs scalar `FMADD S`, with bit-exact IEEE-754 FMA parity and rolling 64-bit checksum.

const std = @import("std");
const enc = @import("arm64_enc.zig");
const neon = @import("arm64_neon.zig");
const rt = @import("neon_runtime.zig");
const macho = @import("macho_enc.zig");

const Assembler = enc.Assembler;
const NeonEmitter = neon.NeonEmitter;

pub const EmitError = enc.EncodeError || macho.EmitError;
pub const KernelMode = enum { neon, scalar };

pub const NeonBenchOptions = struct {
    mode: KernelMode = .neon,
    count_zero_len: u64 = 250_000,
    count_zero_iters: u64 = 1,
    physics_len: u64 = 250_000,
    physics_ticks: u64 = 200,
    dt: f32 = 0.016,
    /// Optional explicit byte slice embedded in `__const` for `count_zero_u8`.
    /// When null, allocates `count_zero_len` bytes via Darwin `SYS_mmap` and fills deterministically.
    custom_flags: ?[]const u8 = null,
};

/// Emits a standalone macOS ARM64 Mach-O executable that runs `count_zero_u8` and
/// `integrate_pos_f32` in either NEON 128-bit or Scalar mode, measures pure in-process
/// compute nanoseconds via `CNTVCT_EL0`, and writes `key=value` metrics to stdout.
pub fn emitNeonBenchMachO(gpa: std.mem.Allocator, opts: NeonBenchOptions) EmitError![]u8 {
    var pool: rt.ConstPool = .{ .gpa = gpa };
    defer pool.deinit();

    const mode_line = if (opts.mode == .neon) "mode=neon\n" else "mode=scalar\n";
    const s_mode = try pool.add(mode_line);
    const s_cz_len = try pool.add("count_zero_len=");
    const s_cz_it = try pool.add("count_zero_iters=");
    const s_cz_res = try pool.add("count_zero_result=");
    const s_cz_tot = try pool.add("count_zero_total=");
    const s_cz_ns = try pool.add("count_zero_ns=");
    const s_ph_len = try pool.add("physics_len=");
    const s_ph_tk = try pool.add("physics_ticks=");
    const s_ph_chk = try pool.add("physics_checksum=");
    const s_ph_ns = try pool.add("physics_ns=");
    const s_nl = try pool.add("\n");
    const custom_off: u32 = if (opts.custom_flags) |cf| try pool.add(cf) else 0;
    const eff_cz_len: u64 = if (opts.custom_flags) |cf| cf.len else opts.count_zero_len;

    var a = Assembler.init(gpa);
    defer a.deinit();
    const n: NeonEmitter = .{ .a = &a };

    const lbl = try rt.RuntimeLabels.create(&a);
    const fn_count_zero = try a.newLabel();
    const fn_integrate = try a.newLabel();

    // --- Entry Point (`_start`, offset 0 in __text) ---
    try a.stpPre64(.fp, .lr, .sp_zr, -16);
    try a.addImm(.fp, .sp_zr, 0);

    // 1. Prepare count_zero_u8 buffer -> x19
    if (opts.custom_flags != null) {
        try a.adrConst(.x19, custom_off);
    } else if (eff_cz_len > 0) {
        try a.movImm64(.x0, macho.alignUp(eff_cz_len, macho.PAGE_SIZE));
        try a.bl(lbl.mmap);
        try a.movReg(.x19, .x0);
        try a.movImm64(.x1, eff_cz_len);
        try a.bl(lbl.init_flags);
    } else {
        try a.movz(.x19, 0, 0);
    }

    // 2. Time count_zero_u8 across count_zero_iters
    try a.movz(.x25, 0, 0);
    try a.movz(.x26, 0, 0);
    try a.movz(.x24, 0, 0);
    if (opts.count_zero_iters > 0) {
        const l_cz_iter = try a.newLabel();
        try a.movImm64(.x22, opts.count_zero_iters);
        try n.isb();
        try n.mrsCntvct(.x23);
        a.bind(l_cz_iter);
        try a.movReg(.x0, .x19);
        try a.movImm64(.x1, eff_cz_len);
        try a.bl(fn_count_zero);
        try a.movReg(.x25, .x0);
        try a.addReg(.x26, .x26, .x0);
        try a.subImm(.x22, .x22, 1);
        try a.cbnz(true, .x22, l_cz_iter);
        try n.isb();
        try n.mrsCntvct(.x24);
        try a.subReg(.x0, .x24, .x23);
        try a.bl(lbl.ticks_ns);
        try a.movReg(.x24, .x0);
    }

    try rt.emitWriteStr(&a, lbl.write, s_mode, @intCast(mode_line.len));
    try rt.emitKeyU64Imm(&a, lbl, s_cz_len, 15, s_nl, eff_cz_len);
    try rt.emitKeyU64Imm(&a, lbl, s_cz_it, 17, s_nl, opts.count_zero_iters);
    try rt.emitKeyU64(&a, lbl, s_cz_res, 18, s_nl, .x25);
    try rt.emitKeyU64(&a, lbl, s_cz_tot, 17, s_nl, .x26);
    try rt.emitKeyU64(&a, lbl, s_cz_ns, 14, s_nl, .x24);

    // 3. Prepare physics SoA arrays (x, y, vx, vy) -> x20 = base, x21 = col stride
    const col_stride: u64 = if (opts.physics_len > 0) macho.alignUp(opts.physics_len * 4, 64) else 0;
    try a.movImm64(.x21, col_stride);
    if (opts.physics_len > 0) {
        try a.movImm64(.x0, macho.alignUp(col_stride * 4, macho.PAGE_SIZE));
        try a.bl(lbl.mmap);
        try a.movReg(.x20, .x0);
        try a.movReg(.x1, .x21);
        try a.movImm64(.x2, opts.physics_len);
        try a.bl(lbl.init_phys);
    } else {
        try a.movz(.x20, 0, 0);
    }

    // 4. Time integrate_pos_f32 across physics_ticks
    const dt_bits: u32 = @bitCast(opts.dt);
    try a.movImm64(.x27, dt_bits);
    try a.movz(.x24, 0, 0);
    if (opts.physics_ticks > 0 and opts.physics_len > 0) {
        const l_ph_tick = try a.newLabel();
        try a.movImm64(.x22, opts.physics_ticks);
        try n.isb();
        try n.mrsCntvct(.x23);
        a.bind(l_ph_tick);
        try a.movReg(.x0, .x20);
        try a.addReg(.x1, .x20, .x21);
        try a.addReg(.x2, .x1, .x21);
        try a.addReg(.x3, .x2, .x21);
        try a.movImm64(.x4, opts.physics_len);
        try n.fmovFromW(.v0, .x27);
        try a.bl(fn_integrate);
        try a.subImm(.x22, .x22, 1);
        try a.cbnz(true, .x22, l_ph_tick);
        try n.isb();
        try n.mrsCntvct(.x24);
        try a.subReg(.x0, .x24, .x23);
        try a.bl(lbl.ticks_ns);
        try a.movReg(.x24, .x0);
    }

    try a.movReg(.x0, .x20);
    try a.addReg(.x1, .x20, .x21);
    try a.movImm64(.x2, opts.physics_len);
    try a.bl(lbl.checksum);
    try a.movReg(.x25, .x0);

    try rt.emitKeyU64Imm(&a, lbl, s_ph_len, 12, s_nl, opts.physics_len);
    try rt.emitKeyU64Imm(&a, lbl, s_ph_tk, 14, s_nl, opts.physics_ticks);
    try rt.emitKeyU64(&a, lbl, s_ph_chk, 17, s_nl, .x25);
    try rt.emitKeyU64(&a, lbl, s_ph_ns, 11, s_nl, .x24);

    // Darwin SYS_exit(0)
    try a.movz(.x0, 0, 0);
    try a.movz(.x16, 1, 0);
    try a.svcDarwin();
    try a.ldpPost64(.fp, .lr, .sp_zr, 16);
    try a.ret();

    try rt.emitAll(&a, n, lbl);
    try emitCountZeroKernel(&a, n, fn_count_zero, opts.mode);
    try emitIntegrateKernel(&a, n, fn_integrate, opts.mode);

    try a.patchBranches();
    const const_rel: u32 = @intCast(macho.alignUp(a.code.items.len, 8));
    try a.patchConstRefs(const_rel);
    return macho.emitMachOExecutable(gpa, a.code.items, pool.bytes.items, 0);
}

fn emitCountZeroKernel(a: *Assembler, n: NeonEmitter, label: enc.Label, mode: KernelMode) EmitError!void {
    a.bind(label);
    try a.movz(.x2, 0, 0);
    if (mode == .scalar) {
        const l_sc = try a.newLabel();
        const l_next = try a.newLabel();
        const l_done = try a.newLabel();
        try a.cbz(true, .x1, l_done);
        a.bind(l_sc);
        try a.ldrb(.x6, .x0, 0);
        try a.addImm(.x0, .x0, 1);
        try a.cbnz(false, .x6, l_next);
        try a.addImm(.x2, .x2, 1);
        a.bind(l_next);
        try a.subImm(.x1, .x1, 1);
        try a.cbnz(true, .x1, l_sc);
        a.bind(l_done);
        try a.movReg(.x0, .x2);
        try a.ret();
        return;
    }

    // NEON 128-bit: 4x16 (64B/iter) batched accumulator + 16B NEON tail + scalar tail
    const l_outer64 = try a.newLabel();
    const l_batch_ok = try a.newLabel();
    const l_inner64 = try a.newLabel();
    const l_vec16 = try a.newLabel();
    const l_scalar = try a.newLabel();
    const l_done = try a.newLabel();
    try a.movz(.x7, 6, 0);

    a.bind(l_outer64);
    try a.cmpImm(.x1, 64);
    try a.bCond(.lo, l_vec16);
    try a.lsrv(.x3, .x1, .x7);
    try a.cmpImm(.x3, 240);
    try a.bCond(.ls, l_batch_ok);
    try a.movz(.x3, 240, 0);
    a.bind(l_batch_ok);
    try a.lslv(.x4, .x3, .x7);
    try a.subReg(.x1, .x1, .x4);
    try n.movi16B(.v4, 0);
    try n.movi16B(.v5, 0);
    try n.movi16B(.v6, 0);
    try n.movi16B(.v7, 0);

    a.bind(l_inner64);
    inline for (.{ .{ neon.VReg.v0, 0 }, .{ neon.VReg.v1, 16 }, .{ neon.VReg.v2, 32 }, .{ neon.VReg.v3, 48 } }) |p|
        try n.ldrQ(p[0], .x0, p[1]);
    try a.addImm(.x0, .x0, 64);
    inline for (.{ neon.VReg.v0, neon.VReg.v1, neon.VReg.v2, neon.VReg.v3 }) |v|
        try n.cmeq16BZero(v, v);
    inline for (.{ .{ neon.VReg.v4, neon.VReg.v0 }, .{ neon.VReg.v5, neon.VReg.v1 }, .{ neon.VReg.v6, neon.VReg.v2 }, .{ neon.VReg.v7, neon.VReg.v3 } }) |p|
        try n.sub16B(p[0], p[0], p[1]);
    try a.subImm(.x3, .x3, 1);
    try a.cbnz(true, .x3, l_inner64);

    inline for (.{ neon.VReg.v4, neon.VReg.v5, neon.VReg.v6, neon.VReg.v7 }) |acc| {
        try n.uaddlv16B(.v0, acc);
        try n.umovH(.x6, .v0, 0);
        try a.addReg(.x2, .x2, .x6);
    }
    try a.b(l_outer64);

    a.bind(l_vec16);
    try a.cmpImm(.x1, 16);
    try a.bCond(.lo, l_scalar);
    try n.ldrQPost(.v0, .x0, 16);
    try a.subImm(.x1, .x1, 16);
    try n.cmeq16BZero(.v0, .v0);
    try n.ushr16B(.v0, .v0, 7);
    try n.uaddlv16B(.v0, .v0);
    try n.umovH(.x6, .v0, 0);
    try a.addReg(.x2, .x2, .x6);
    try a.b(l_vec16);

    a.bind(l_scalar);
    try a.cbz(true, .x1, l_done);
    try a.ldrb(.x6, .x0, 0);
    try a.addImm(.x0, .x0, 1);
    try a.subImm(.x1, .x1, 1);
    try a.cbnz(false, .x6, l_scalar);
    try a.addImm(.x2, .x2, 1);
    try a.b(l_scalar);

    a.bind(l_done);
    try a.movReg(.x0, .x2);
    try a.ret();
}

fn emitIntegrateKernel(a: *Assembler, n: NeonEmitter, label: enc.Label, mode: KernelMode) EmitError!void {
    a.bind(label);
    const l_done = try a.newLabel();
    if (mode == .scalar) {
        const l_sc = try a.newLabel();
        try a.cbz(true, .x4, l_done);
        a.bind(l_sc);
        try n.ldrS(.v1, .x0, 0);
        try n.ldrSPost(.v2, .x2, 4);
        try n.fmaddS(.v1, .v2, .v0, .v1);
        try n.strSPost(.v1, .x0, 4);
        try n.ldrS(.v3, .x1, 0);
        try n.ldrSPost(.v4, .x3, 4);
        try n.fmaddS(.v3, .v4, .v0, .v3);
        try n.strSPost(.v3, .x1, 4);
        try a.subImm(.x4, .x4, 1);
        try a.cbnz(true, .x4, l_sc);
        a.bind(l_done);
        try a.ret();
        return;
    }

    // NEON 4-wide FMLA.4S (2x unrolled = 8 entities/iter) + 4-wide tail + scalar FMADD tail
    const l_loop8 = try a.newLabel();
    const l_vec4 = try a.newLabel();
    const l_tail = try a.newLabel();
    const l_tail_loop = try a.newLabel();

    try n.dup4SLane(.v7, .v0, 0);
    try a.movz(.x6, 3, 0);
    try a.lsrv(.x5, .x4, .x6);
    try a.cbz(true, .x5, l_vec4);
    try a.movz(.x7, 7, 0);
    try a.andReg(.x4, .x4, .x7);

    a.bind(l_loop8);
    inline for (.{
        .{ @as(u16, 0), neon.VReg.v0, neon.VReg.v1, neon.VReg.v2, neon.VReg.v3 },
        .{ @as(u16, 16), neon.VReg.v4, neon.VReg.v5, neon.VReg.v6, neon.VReg.v16 },
    }) |g| {
        try n.ldrQ(g[1], .x0, g[0]);
        try n.ldrQ(g[2], .x2, g[0]);
        try n.ldrQ(g[3], .x1, g[0]);
        try n.ldrQ(g[4], .x3, g[0]);
        try n.fmla4S(g[1], g[2], .v7);
        try n.fmla4S(g[3], g[4], .v7);
        try n.strQ(g[1], .x0, g[0]);
        try n.strQ(g[3], .x1, g[0]);
    }
    inline for (.{ enc.Reg.x0, enc.Reg.x1, enc.Reg.x2, enc.Reg.x3 }) |r| try a.addImm(r, r, 32);
    try a.subImm(.x5, .x5, 1);
    try a.cbnz(true, .x5, l_loop8);

    a.bind(l_vec4);
    try a.cmpImm(.x4, 4);
    try a.bCond(.lo, l_tail);
    try n.ldrQ(.v0, .x0, 0);
    try n.ldrQPost(.v1, .x2, 16);
    try n.fmla4S(.v0, .v1, .v7);
    try n.strQPost(.v0, .x0, 16);
    try n.ldrQ(.v2, .x1, 0);
    try n.ldrQPost(.v3, .x3, 16);
    try n.fmla4S(.v2, .v3, .v7);
    try n.strQPost(.v2, .x1, 16);
    try a.subImm(.x4, .x4, 4);

    a.bind(l_tail);
    try a.cbz(true, .x4, l_done);
    a.bind(l_tail_loop);
    try n.ldrS(.v0, .x0, 0);
    try n.ldrSPost(.v1, .x2, 4);
    try n.fmaddS(.v0, .v1, .v7, .v0);
    try n.strSPost(.v0, .x0, 4);
    try n.ldrS(.v2, .x1, 0);
    try n.ldrSPost(.v3, .x3, 4);
    try n.fmaddS(.v2, .v3, .v7, .v2);
    try n.strSPost(.v2, .x1, 4);
    try a.subImm(.x4, .x4, 1);
    try a.cbnz(true, .x4, l_tail_loop);

    a.bind(l_done);
    try a.ret();
}
