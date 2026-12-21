//! Pure Layer 1 M89 Cross-Architecture Zero-Dylib Apple Silicon ARM64 CLI Compiler
//! Directly Emitting Statically Linked Zero-Libc Linux x86-64 ELF64 Executables
//! (`slab-arm64-elf64`).
//! Compiles `core_elf64_emit_src.SLAB_ELF64_CORE_SOURCE` into a standalone zero-dylib
//! ARM64 Mach-O CLI binary that reads ANY Slab Core source file from `argv[1]` and emits
//! a ready-to-run statically linked 64-bit Linux x86-64 ELF64 executable directly to stdout.

const std = @import("std");
const cg = @import("core_codegen.zig");
const emit_src = @import("core_elf64_emit_src.zig");
const mp = @import("core_macho_proof.zig");

pub const SLAB_ELF64_CORE_SOURCE = emit_src.SLAB_ELF64_CORE_SOURCE;
pub const DEFAULT_CLI_IN_BUF: usize = 65_536;
pub const DEFAULT_CLI_OUT_BUF: usize = 262_144;

pub const SUM_100_SOURCE = mp.SUM_100_SOURCE;
pub const FIB_30_SOURCE = mp.FIB_30_SOURCE;
pub const GCD_BRANCH_SOURCE = mp.GCD_BRANCH_SOURCE;

/// Exercises `imul`, `idiv` + `cqo`, `movabs` (>32-bit imm), unary `neg`, `else if`,
/// `+=`, `-=`, parenthesized precedence, and >5 locals (`[rbp - off]` stack spill).
pub const EXPR_EDGE_SOURCE =
    \\fn main() -> i64 {
    \\  let base: i64 = 5000000000
    \\  mut x: i64 = (7 - 3) * 12 + 30 / 6
    \\  let mut sign: i64 = -1
    \\  let mut extra1: i64 = 10
    \\  let mut extra2: i64 = 20
    \\  let mut spilled: i64 = extra1 + extra2
    \\  if x == 53 {
    \\    x += base + spilled
    \\  } else if x >= 100 {
    \\    x = 0
    \\  } else {
    \\    x -= 1
    \\  }
    \\  return sign * x
    \\}
;

pub const ELF_MAGIC = [4]u8{ 0x7F, 'E', 'L', 'F' };
pub const ELFCLASS64: u8 = 2;
pub const ELFDATA2LSB: u8 = 1;
pub const EV_CURRENT: u8 = 1;
pub const ELFOSABI_NONE: u8 = 0;
pub const ET_EXEC: u16 = 2;
pub const EM_X86_64: u16 = 62;
pub const PT_LOAD: u32 = 1;
pub const PF_RX: u32 = 5;
pub const VADDR_BASE: u64 = 0x0040_0000;
pub const TEXT_OFFSET: u64 = 0x80;
pub const ENTRY_VADDR: u64 = VADDR_BASE + TEXT_OFFSET;
pub const SHT_PROGBITS: u32 = 1;
pub const SHT_STRTAB: u32 = 3;
pub const SHF_ALLOC_EXEC: u64 = 0x6;

/// Compiles `SLAB_ELF64_CORE_SOURCE` into ONE standalone general-purpose zero-dylib
/// Apple Silicon ARM64 Mach-O cross-compiler CLI (`./slab-arm64-elf64 <file.hull>`).
pub fn compileNativeElf64CliMachO(
    gpa: std.mem.Allocator,
    in_buf_size: usize,
    out_buf_size: usize,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_ELF64_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "compile_slab_to_elf64",
            .read_cli_file = true,
            .in_buf_size = in_buf_size,
            .out_buf_size = out_buf_size,
            .print_out_buf = true,
        }},
        .force_stack_locals = force_stack_locals,
    });
}

/// Compiles `SLAB_ELF64_CORE_SOURCE` into an in-process `CNTVCT_EL0`-timed benchmark
/// binary compiling `source_to_compile` -> Linux x86-64 ELF64 for `bench_iters` iterations
/// (printing `<elf_len>\n<elapsed_ns>\n`).
pub fn compileNativeElf64BenchMachO(
    gpa: std.mem.Allocator,
    source_to_compile: []const u8,
    bench_iters: u64,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_ELF64_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "compile_slab_to_elf64",
            .const_slice = source_to_compile,
            .out_buf_size = DEFAULT_CLI_OUT_BUF,
            .print_out_buf = false,
            .bench_iters = bench_iters,
        }},
        .force_stack_locals = force_stack_locals,
    });
}

pub const Elf64Inspect = struct {
    class: u8,
    data: u8,
    version: u8,
    osabi: u8,
    e_type: u16,
    e_machine: u16,
    e_entry: u64,
    e_phoff: u64,
    e_shoff: u64,
    e_phnum: u16,
    e_shnum: u16,
    e_shstrndx: u16,
    p_type: u32,
    p_flags: u32,
    p_offset: u64,
    p_vaddr: u64,
    p_filesz: u64,
    p_memsz: u64,
    p_align: u64,
    text_offset: u64,
    text_vaddr: u64,
    text_size: u64,
    text_flags: u64,
    has_interp_or_dynamic: bool,
};

/// Parses and structurally validates a raw 64-bit Linux x86-64 ELF64 executable.
pub fn inspectElf64(bytes: []const u8) !Elf64Inspect {
    if (bytes.len < 128) return error.TruncatedElf64;
    if (!std.mem.eql(u8, bytes[0..4], &ELF_MAGIC)) return error.InvalidElfMagic;

    const e_phoff = std.mem.readInt(u64, bytes[32..40], .little);
    const e_shoff = std.mem.readInt(u64, bytes[40..48], .little);
    const e_ehsize = std.mem.readInt(u16, bytes[52..54], .little);
    const e_phentsize = std.mem.readInt(u16, bytes[54..56], .little);
    const e_phnum = std.mem.readInt(u16, bytes[56..58], .little);
    const e_shentsize = std.mem.readInt(u16, bytes[58..60], .little);
    const e_shnum = std.mem.readInt(u16, bytes[60..62], .little);
    const e_shstrndx = std.mem.readInt(u16, bytes[62..64], .little);

    if (e_ehsize != 64 or e_phentsize != 56 or e_phnum < 1) return error.InvalidElfHeader;
    if (e_phoff + @as(u64, e_phnum) * 56 > bytes.len) return error.InvalidProgramHeaders;
    if (e_shentsize != 64 or e_shnum < 3) return error.InvalidSectionHeaders;
    if (e_shoff + @as(u64, e_shnum) * 64 > bytes.len) return error.InvalidSectionHeaders;

    var has_interp_or_dynamic = false;
    var pi: u16 = 0;
    while (pi < e_phnum) : (pi += 1) {
        const po: usize = @intCast(e_phoff + @as(u64, pi) * 56);
        const pt = std.mem.readInt(u32, bytes[po..][0..4], .little);
        if (pt == 2 or pt == 3) has_interp_or_dynamic = true;
    }

    const p0: usize = @intCast(e_phoff);
    const s1: usize = @intCast(e_shoff + 64);

    return .{
        .class = bytes[4],
        .data = bytes[5],
        .version = bytes[6],
        .osabi = bytes[7],
        .e_type = std.mem.readInt(u16, bytes[16..18], .little),
        .e_machine = std.mem.readInt(u16, bytes[18..20], .little),
        .e_entry = std.mem.readInt(u64, bytes[24..32], .little),
        .e_phoff = e_phoff,
        .e_shoff = e_shoff,
        .e_phnum = e_phnum,
        .e_shnum = e_shnum,
        .e_shstrndx = e_shstrndx,
        .p_type = std.mem.readInt(u32, bytes[p0..][0..4], .little),
        .p_flags = std.mem.readInt(u32, bytes[p0 + 4 ..][0..4], .little),
        .p_offset = std.mem.readInt(u64, bytes[p0 + 8 ..][0..8], .little),
        .p_vaddr = std.mem.readInt(u64, bytes[p0 + 16 ..][0..8], .little),
        .p_filesz = std.mem.readInt(u64, bytes[p0 + 32 ..][0..8], .little),
        .p_memsz = std.mem.readInt(u64, bytes[p0 + 40 ..][0..8], .little),
        .p_align = std.mem.readInt(u64, bytes[p0 + 48 ..][0..8], .little),
        .text_flags = std.mem.readInt(u64, bytes[s1 + 8 ..][0..8], .little),
        .text_vaddr = std.mem.readInt(u64, bytes[s1 + 16 ..][0..8], .little),
        .text_offset = std.mem.readInt(u64, bytes[s1 + 24 ..][0..8], .little),
        .text_size = std.mem.readInt(u64, bytes[s1 + 32 ..][0..8], .little),
        .has_interp_or_dynamic = has_interp_or_dynamic,
    };
}

pub const DisasmStats = struct {
    decoded_insts: usize,
    unknown_count: usize,
    bad_count: usize,
    syscall_count: usize,
    branch_count: usize,
    has_sys_write_1: bool,
    has_sys_exit_60: bool,
    has_arith: bool,
    has_cmp: bool,
    has_movabs: bool,
    has_imul: bool,
    has_idiv: bool,
    has_neg: bool,
};

/// Parses Apple LLVM `objdump -d` disassembly output for an emitted Linux x86-64 ELF64 binary.
pub fn analyzeX64Disasm(disasm: []const u8) DisasmStats {
    var st: DisasmStats = .{
        .decoded_insts = 0,
        .unknown_count = 0,
        .bad_count = 0,
        .syscall_count = 0,
        .branch_count = 0,
        .has_sys_write_1 = false,
        .has_sys_exit_60 = false,
        .has_arith = false,
        .has_cmp = false,
        .has_movabs = false,
        .has_imul = false,
        .has_idiv = false,
        .has_neg = false,
    };
    var lines = std.mem.splitScalar(u8, disasm, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trim(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        if (std.mem.indexOf(u8, line, "<unknown>") != null) st.unknown_count += 1;
        if (std.mem.indexOf(u8, line, "(bad)") != null) st.bad_count += 1;
        // Instruction lines look like: "400080: 48 89 e5   movq %rsp, %rbp"
        if (std.mem.startsWith(u8, line, "400") and std.mem.indexOfScalar(u8, line, ':') != null) {
            st.decoded_insts += 1;
            if (std.mem.indexOf(u8, line, "syscall") != null) st.syscall_count += 1;
            if (std.mem.indexOf(u8, line, "$0x1, %rax") != null) st.has_sys_write_1 = true;
            if (std.mem.indexOf(u8, line, "$0x3c, %rax") != null) st.has_sys_exit_60 = true;
            if (std.mem.indexOf(u8, line, "addq") != null or std.mem.indexOf(u8, line, "subq") != null) st.has_arith = true;
            if (std.mem.indexOf(u8, line, "cmpq") != null) st.has_cmp = true;
            if (std.mem.indexOf(u8, line, "movabsq") != null) st.has_movabs = true;
            if (std.mem.indexOf(u8, line, "imulq") != null) st.has_imul = true;
            if (std.mem.indexOf(u8, line, "idivq") != null) st.has_idiv = true;
            if (std.mem.indexOf(u8, line, "negq") != null) st.has_neg = true;
            if (std.mem.indexOf(u8, line, "\tj") != null or std.mem.indexOf(u8, line, " j") != null) {
                st.branch_count += 1;
            }
        }
    }
    return st;
}
