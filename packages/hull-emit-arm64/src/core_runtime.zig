//! Pure Layer 1 Darwin ARM64 runtime helpers & `_start` call harness for Slab Core.
//! Emits minimal syscall stubs (`SYS_write` i64 decimal, `SYS_write` raw byte buffer loop,
//! `SYS_mmap` anonymous RW buffer allocation, CLI `SYS_open`/`SYS_read`/`SYS_close` file
//! loader) and `CNTVCT_EL0` timed call loops on demand.

const enc = @import("arm64_enc.zig");
const neon = @import("arm64_neon.zig");
const macho = @import("macho_enc.zig");
const cg_mod = @import("core_codegen.zig");

const Label = enc.Label;
const Assembler = enc.Assembler;

pub const DEFAULT_CLI_IN_BUF_SIZE: usize = 262_144;

pub const RuntimeLabels = struct {
    write_i64: ?Label = null,
    mmap: ?Label = null,
    write_buf: ?Label = null,
    read_cli_file: ?Label = null,
};

/// Emits one `_start` call sequence: optional CLI file load (`argv[1]` via `SYS_open`/`SYS_read`/
/// `SYS_close`), optional `SYS_mmap` writable output buffer allocation, argument setup
/// (`(in_ptr, in_len, out_ptr, ...args)`), single call or `CNTVCT_EL0` loop, and stdout output.
pub fn emitEntryCall(
    a: *Assembler,
    c: cg_mod.CoreCall,
    fn_lbl: Label,
    slice_off: ?u32,
    rt: RuntimeLabels,
) enc.EncodeError!void {
    if (c.read_cli_file) {
        const raw_in = if (c.in_buf_size > 0) c.in_buf_size else DEFAULT_CLI_IN_BUF_SIZE;
        const in_mmap_len = macho.alignUp(raw_in, macho.PAGE_SIZE);
        try a.movReg(.x0, .x26); // argc
        try a.movReg(.x1, .x27); // argv
        try a.movImm64(.x2, in_mmap_len);
        try a.bl(rt.read_cli_file.?);
        try a.movReg(.x19, .x0); // in_ptr
        try a.movReg(.x20, .x1); // bytes_read
    }

    if (c.out_buf_size > 0) {
        const mmap_len = macho.alignUp(c.out_buf_size, macho.PAGE_SIZE);
        try a.movImm64(.x0, mmap_len);
        try a.bl(rt.mmap.?);
        try a.movReg(.x25, .x0);
    }

    const has_in_slice = c.read_cli_file or slice_off != null;

    if (c.bench_iters > 1) {
        if (slice_off) |off| {
            try a.adrConst(.x19, off);
            try a.movImm64(.x20, c.const_slice.?.len);
        }
        try a.movImm64(.x21, c.bench_iters);
        try a.movz(.x23, 0, 0);
        try a.emit(neon.encIsb());
        try a.emit(neon.encMrsCntvct(.x22));
        const l_bench = try a.newLabel();
        a.bind(l_bench);
        var arg_base: usize = 0;
        if (has_in_slice) {
            try a.movReg(.x0, .x19);
            try a.movReg(.x1, .x20);
            arg_base = 2;
        }
        if (c.out_buf_size > 0) {
            try a.movReg(@enumFromInt(arg_base), .x25);
            arg_base += 1;
        }
        for (c.args, 0..) |arg_val, ai| {
            try a.movImm64(@enumFromInt(arg_base + ai), @bitCast(arg_val));
        }
        try a.bl(fn_lbl);
        try a.movReg(.x23, .x0);
        try a.subImm(.x21, .x21, 1);
        try a.cbnz(true, .x21, l_bench);
        try a.emit(neon.encIsb());
        try a.emit(neon.encMrsCntvct(.x24));
        try a.subReg(.x24, .x24, .x22);
        try a.movImm64(.x1, 1_000_000_000);
        try a.mul(.x24, .x24, .x1);
        try a.emit(neon.encMrsCntfrq(.x2));
        try a.udiv(.x24, .x24, .x2);
        try a.movReg(.x0, .x23);
        try a.bl(rt.write_i64.?);
        try a.movReg(.x0, .x24);
        try a.bl(rt.write_i64.?);
        return;
    }

    var arg_base: usize = 0;
    if (c.read_cli_file) {
        try a.movReg(.x0, .x19);
        try a.movReg(.x1, .x20);
        arg_base = 2;
    } else if (slice_off) |off| {
        try a.adrConst(.x0, off);
        try a.movImm64(.x1, c.const_slice.?.len);
        arg_base = 2;
    }
    if (c.out_buf_size > 0) {
        try a.movReg(@enumFromInt(arg_base), .x25);
        arg_base += 1;
    }
    for (c.args, 0..) |arg_val, ai| {
        try a.movImm64(@enumFromInt(arg_base + ai), @bitCast(arg_val));
    }
    try a.bl(fn_lbl);
    if (c.print_out_buf) {
        if (c.exit_code_from_sign) {
            const l_ok = try a.newLabel();
            try a.movz(.x24, 0, 0);
            try a.cmpImm(.x0, 0);
            try a.bCond(.ge, l_ok);
            try a.movz(.x24, 1, 0);
            try a.neg(.x0, .x0);
            a.bind(l_ok);
            try a.movReg(.x2, .x0);
            try a.movReg(.x1, .x25);
            try a.bl(rt.write_buf.?);
            try a.movReg(.x0, .x24);
            try a.movz(.x16, 1, 0); // Darwin SYS_exit(0 or 1)
            try a.svcDarwin();
        } else {
            try a.movReg(.x2, .x0);
            try a.movReg(.x1, .x25);
            try a.bl(rt.write_buf.?);
        }
    } else {
        try a.bl(rt.write_i64.?);
    }
}

/// Emits any requested Darwin runtime helper subroutines.
pub fn emitHelpers(a: *Assembler, rt: RuntimeLabels) enc.EncodeError!void {
    if (rt.write_i64) |lbl| try emitWriteI64Helper(a, lbl);
    if (rt.mmap) |lbl| try emitMmapHelper(a, lbl);
    if (rt.write_buf) |lbl| try emitWriteBufHelper(a, lbl);
    if (rt.read_cli_file) |lbl| try emitReadCliFileHelper(a, lbl, rt.mmap.?);
}

fn emitWriteI64Helper(a: *Assembler, lbl: Label) enc.EncodeError!void {
    a.bind(lbl);
    const l_pos = try a.newLabel();
    const l_loop = try a.newLabel();
    const l_write = try a.newLabel();

    try a.stpPre64(.fp, .lr, .sp_zr, -16);
    try a.subImm(.sp_zr, .sp_zr, 32);
    try a.addImm(.x1, .sp_zr, 32);
    try a.movz(.x2, 1, 0);
    try a.subImm(.x1, .x1, 1);
    try a.movz(.x5, '\n', 0);
    try a.strb(.x5, .x1, 0);

    try a.movz(.x6, 0, 0);
    try a.cmpImm(.x0, 0);
    try a.bCond(.ge, l_pos);
    try a.movz(.x6, 1, 0);
    try a.neg(.x0, .x0);

    a.bind(l_pos);
    try a.movz(.x3, 10, 0);
    a.bind(l_loop);
    try a.udiv(.x4, .x0, .x3);
    try a.msub(.x5, .x4, .x3, .x0);
    try a.addImm(.x5, .x5, '0');
    try a.subImm(.x1, .x1, 1);
    try a.strb(.x5, .x1, 0);
    try a.addImm(.x2, .x2, 1);
    try a.movReg(.x0, .x4);
    try a.cbnz(true, .x0, l_loop);

    try a.cbz(true, .x6, l_write);
    try a.subImm(.x1, .x1, 1);
    try a.movz(.x5, '-', 0);
    try a.strb(.x5, .x1, 0);
    try a.addImm(.x2, .x2, 1);

    a.bind(l_write);
    try a.movz(.x0, 1, 0); // fd = stdout
    try a.movz(.x16, 4, 0); // Darwin SYS_write
    try a.svcDarwin();
    try a.addImm(.sp_zr, .sp_zr, 32);
    try a.ldpPost64(.fp, .lr, .sp_zr, 16);
    try a.ret();
}

/// fn_mmap(x0 = len) -> x0 = writable RW anonymous memory pointer via Darwin SYS_mmap (197).
/// Exits with code 1 immediately if the kernel reports a carry-flag syscall failure.
fn emitMmapHelper(a: *Assembler, lbl: Label) enc.EncodeError!void {
    a.bind(lbl);
    const l_ok = try a.newLabel();
    try a.movReg(.x1, .x0); // len
    try a.movz(.x0, 0, 0); // addr = NULL
    try a.movz(.x2, 3, 0); // PROT_READ | PROT_WRITE
    try a.movz(.x3, 0x1002, 0); // MAP_PRIVATE | MAP_ANON
    try a.movn(.x4, 0, 0); // fd = -1
    try a.movz(.x5, 0, 0); // offset = 0
    try a.movz(.x16, 197, 0); // Darwin SYS_mmap
    try a.svcDarwin();
    try a.bCond(.cc, l_ok); // carry clear -> success
    try a.movz(.x0, 1, 0);
    try a.movz(.x16, 1, 0); // Darwin SYS_exit(1)
    try a.svcDarwin();
    a.bind(l_ok);
    try a.ret();
}

/// fn_write_buf(x1 = ptr, x2 = len): writes exact `len` bytes to stdout via Darwin SYS_write (4),
/// looping cleanly across short pipe writes and handling `len <= 0`.
fn emitWriteBufHelper(a: *Assembler, lbl: Label) enc.EncodeError!void {
    a.bind(lbl);
    const l_loop = try a.newLabel();
    const l_done = try a.newLabel();
    try a.stpPre64(.x19, .x20, .sp_zr, -16);
    try a.movReg(.x19, .x1);
    try a.movReg(.x20, .x2);
    try a.cmpImm(.x20, 0);
    try a.bCond(.le, l_done);
    a.bind(l_loop);
    try a.movz(.x0, 1, 0); // fd = stdout
    try a.movReg(.x1, .x19);
    try a.movReg(.x2, .x20);
    try a.movz(.x16, 4, 0); // Darwin SYS_write
    try a.svcDarwin();
    try a.bCond(.cs, l_done);
    try a.cmpImm(.x0, 0);
    try a.bCond(.le, l_done);
    try a.addReg(.x19, .x19, .x0);
    try a.subReg(.x20, .x20, .x0);
    try a.cmpImm(.x20, 0);
    try a.bCond(.gt, l_loop);
    a.bind(l_done);
    try a.ldpPost64(.x19, .x20, .sp_zr, 16);
    try a.ret();
}

/// fn_read_cli_file(x0 = argc, x1 = argv, x2 = in_buf_cap) -> (x0 = in_ptr, x1 = total_bytes_read).
/// Validates `argc >= 2` (exits 2 otherwise), opens `argv[1]` O_RDONLY via Darwin `SYS_open` (5;
/// exits 3 on carry-set failure), maps `in_buf_cap` via `mmap_lbl`, loops `SYS_read` (3) until EOF
/// or buffer full (exits 4 after closing fd on read error), and closes fd via `SYS_close` (6).
fn emitReadCliFileHelper(a: *Assembler, lbl: Label, mmap_lbl: Label) enc.EncodeError!void {
    a.bind(lbl);
    const l_has_arg = try a.newLabel();
    const l_open_ok = try a.newLabel();
    const l_read_loop = try a.newLabel();
    const l_read_err = try a.newLabel();
    const l_read_done = try a.newLabel();

    try a.cmpImm(.x0, 2);
    try a.bCond(.ge, l_has_arg);
    try a.movz(.x0, 2, 0);
    try a.movz(.x16, 1, 0); // Darwin SYS_exit(2): missing input file argument
    try a.svcDarwin();

    a.bind(l_has_arg);
    try a.stpPre64(.fp, .lr, .sp_zr, -16);
    try a.stpPre64(.x19, .x20, .sp_zr, -16);
    try a.stpPre64(.x21, .x22, .sp_zr, -16);
    try a.movReg(.x19, .x2); // x19 = in_buf_cap
    try a.ldr64(.x0, .x1, 8); // x0 = argv[1]
    try a.movz(.x1, 0, 0); // flags = O_RDONLY
    try a.movz(.x2, 0, 0); // mode = 0
    try a.movz(.x16, 5, 0); // Darwin SYS_open
    try a.svcDarwin();
    try a.bCond(.cc, l_open_ok); // carry clear -> success
    try a.movz(.x0, 3, 0);
    try a.movz(.x16, 1, 0); // Darwin SYS_exit(3): open failed
    try a.svcDarwin();

    a.bind(l_open_ok);
    try a.movReg(.x20, .x0); // x20 = fd
    try a.movReg(.x0, .x19); // len = in_buf_cap
    try a.bl(mmap_lbl);
    try a.movReg(.x21, .x0); // x21 = in_buf_base
    try a.movz(.x22, 0, 0); // x22 = total_bytes_read

    a.bind(l_read_loop);
    try a.subReg(.x2, .x19, .x22); // rem = in_buf_cap - total_bytes_read
    try a.cbz(true, .x2, l_read_done);
    try a.movReg(.x0, .x20); // fd
    try a.addReg(.x1, .x21, .x22); // cur_ptr = in_buf_base + total_bytes_read
    try a.movz(.x16, 3, 0); // Darwin SYS_read
    try a.svcDarwin();
    try a.bCond(.cs, l_read_err);
    try a.cbz(true, .x0, l_read_done); // EOF
    try a.addReg(.x22, .x22, .x0);
    try a.b(l_read_loop);

    a.bind(l_read_err);
    try a.movReg(.x0, .x20);
    try a.movz(.x16, 6, 0); // Darwin SYS_close
    try a.svcDarwin();
    try a.movz(.x0, 4, 0);
    try a.movz(.x16, 1, 0); // Darwin SYS_exit(4): read failed
    try a.svcDarwin();

    a.bind(l_read_done);
    try a.movReg(.x0, .x20);
    try a.movz(.x16, 6, 0); // Darwin SYS_close
    try a.svcDarwin();
    try a.movReg(.x0, .x21); // return in_ptr
    try a.movReg(.x1, .x22); // return total_bytes_read
    try a.ldpPost64(.x21, .x22, .sp_zr, 16);
    try a.ldpPost64(.x19, .x20, .sp_zr, 16);
    try a.ldpPost64(.fp, .lr, .sp_zr, 16);
    try a.ret();
}
