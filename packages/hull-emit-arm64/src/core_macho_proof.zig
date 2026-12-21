//! Pure Layer 1 M85 Native-to-Native Zero-Dylib Apple Silicon ARM64 Mach-O Compiler Proof
//! (`slab-arm64-macho`).
//! Compiles `core_macho_emit_src.SLAB_MACHO_CORE_SOURCE` into a standalone zero-dylib
//! ARM64 Mach-O CLI binary that reads a Slab Core source file from `argv[1]` and emits
//! a brand-new executable 16,400-byte Apple Silicon ARM64 Mach-O binary directly to stdout.

const std = @import("std");
const cg = @import("core_codegen.zig");
const macho = @import("macho_enc.zig");
const emit_src = @import("core_macho_emit_src.zig");

pub const SLAB_MACHO_CORE_SOURCE = emit_src.SLAB_MACHO_CORE_SOURCE;
pub const DEFAULT_CLI_IN_BUF: usize = 65_536;
pub const DEFAULT_CLI_OUT_BUF: usize = 262_144;
pub const CHILD_MACHO_SIZE: usize = 16_400;

pub const SUM_100_SOURCE =
    \\// Sum 1..100 -> 5050
    \\fn main() -> i64 {
    \\  let mut acc: i64 = 0
    \\  let mut i: i64 = 1
    \\  while i <= 100 { acc = acc + i; i = i + 1 }
    \\  return acc
    \\}
;

pub const FIB_30_SOURCE =
    \\// Iterative Fibonacci F(30) -> 832040
    \\fn main() -> i64 {
    \\  let mut a: i64 = 0
    \\  let mut b: i64 = 1
    \\  let mut i: i64 = 0
    \\  let mut t: i64 = 0
    \\  while i < 30 { t = a + b; a = b; b = t; i = i + 1 }
    \\  return a
    \\}
;

pub const GCD_BRANCH_SOURCE =
    \\// Euclidean subtraction GCD(1071, 462) -> 21
    \\fn main() -> i64 {
    \\  let mut a: i64 = 1071
    \\  let mut b: i64 = 462
    \\  while a != b {
    \\    if a > b { a = a - b } else { b = b - a }
    \\  }
    \\  return a
    \\}
;

pub const EXPR_EDGE_SOURCE =
    \\// Exercises MUL, precedence, parens, MOVZ+MOVK (>16-bit imm), unary -, else-if, +=/-=
    \\fn main() -> i64 {
    \\  let base: i64 = 100000
    \\  mut x: i64 = (7 - 3) * 12 + 5 * 6
    \\  let mut sign: i64 = -1
    \\  if x == 78 {
    \\    x += base
    \\  } else if x >= 100 {
    \\    x = 0
    \\  } else {
    \\    x -= 1
    \\  }
    \\  return sign * x
    \\}
;

/// Compiles `SLAB_MACHO_CORE_SOURCE` into ONE standalone general-purpose zero-dylib native
/// ARM64 Mach-O compiler CLI (`./slab-arm64-macho <file.hull>`) with ZERO embedded source.
pub fn compileNativeMachoCliMachO(
    gpa: std.mem.Allocator,
    in_buf_size: usize,
    out_buf_size: usize,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_MACHO_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "compile_slab_to_macho",
            .read_cli_file = true,
            .in_buf_size = in_buf_size,
            .out_buf_size = out_buf_size,
            .print_out_buf = true,
        }},
        .force_stack_locals = force_stack_locals,
    });
}

/// Compiles `SLAB_MACHO_CORE_SOURCE` into an in-process `CNTVCT_EL0`-timed benchmark binary
/// compiling `source_to_compile` -> 16,400 B ARM64 Mach-O for `bench_iters` iterations
/// (printing `<macho_len>\n<elapsed_ns>\n`).
pub fn compileNativeMachoBenchMachO(
    gpa: std.mem.Allocator,
    source_to_compile: []const u8,
    bench_iters: u64,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_MACHO_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "compile_slab_to_macho",
            .const_slice = source_to_compile,
            .out_buf_size = DEFAULT_CLI_OUT_BUF,
            .print_out_buf = false,
            .bench_iters = bench_iters,
        }},
        .force_stack_locals = force_stack_locals,
    });
}

pub const MachOInspect = struct {
    magic: u32,
    cputype: u32,
    filetype: u32,
    ncmds: u32,
    sizeofcmds: u32,
    text_offset: u32,
    text_size: u64,
    text_instructions: u64,
    entry_off: u64,
    dylib_cmds: u32,
};

/// Parses a raw 64-bit Mach-O buffer, validating header, all load commands, `__text` section,
/// `LC_MAIN`, and counting `LC_LOAD_DYLIB` commands (expected 0).
pub fn inspectMachO(bytes: []const u8) !MachOInspect {
    if (bytes.len < 512) return error.TruncatedMachO;
    const magic = std.mem.readInt(u32, bytes[0..4], .little);
    const cputype = std.mem.readInt(u32, bytes[4..8], .little);
    const filetype = std.mem.readInt(u32, bytes[12..16], .little);
    const ncmds = std.mem.readInt(u32, bytes[16..20], .little);
    const sizeofcmds = std.mem.readInt(u32, bytes[20..24], .little);
    if (32 + sizeofcmds > bytes.len) return error.InvalidLoadCommands;

    var text_offset: u32 = 0;
    var text_size: u64 = 0;
    var entry_off: u64 = 0;
    var dylib_cmds: u32 = 0;

    var off: usize = 32;
    var ci: u32 = 0;
    while (ci < ncmds) : (ci += 1) {
        const cmd = std.mem.readInt(u32, bytes[off..][0..4], .little);
        const cmdsize = std.mem.readInt(u32, bytes[off + 4 ..][0..4], .little);
        if (cmdsize < 8 or off + cmdsize > 32 + sizeofcmds) return error.InvalidLoadCommands;
        if (cmd == 0x0C or cmd == 0x8000_0018) {
            dylib_cmds += 1;
        } else if (cmd == macho.LC_MAIN and cmdsize >= 24) {
            entry_off = std.mem.readInt(u64, bytes[off + 8 ..][0..8], .little);
        } else if (cmd == macho.LC_SEGMENT_64 and cmdsize >= 72) {
            const nsects = std.mem.readInt(u32, bytes[off + 64 ..][0..4], .little);
            if (std.mem.startsWith(u8, bytes[off + 8 ..][0..16], "__TEXT") and nsects >= 1) {
                const s0 = off + 72;
                text_size = std.mem.readInt(u64, bytes[s0 + 40 ..][0..8], .little);
                text_offset = std.mem.readInt(u32, bytes[s0 + 48 ..][0..4], .little);
            }
        }
        off += cmdsize;
    }

    return .{
        .magic = magic,
        .cputype = cputype,
        .filetype = filetype,
        .ncmds = ncmds,
        .sizeofcmds = sizeofcmds,
        .text_offset = text_offset,
        .text_size = text_size,
        .text_instructions = text_size / 4,
        .entry_off = entry_off,
        .dylib_cmds = dylib_cmds,
    };
}

pub const SelfCompileMetrics = struct {
    source_bytes: usize,
    macho_bytes: usize,
    iters: u64,
    elapsed_ns: u64,
    us_per_compile: f64,
    compiles_per_sec: f64,
    out_mb_per_sec: f64,
};

pub fn computeSelfCompileThroughput(
    source_bytes: usize,
    macho_bytes: usize,
    iters: u64,
    elapsed_ns: u64,
) SelfCompileMetrics {
    const elapsed_s: f64 = @as(f64, @floatFromInt(@max(elapsed_ns, 1))) / 1_000_000_000.0;
    const f_iters: f64 = @floatFromInt(iters);
    const total_out: f64 = @as(f64, @floatFromInt(macho_bytes)) * f_iters;
    return .{
        .source_bytes = source_bytes,
        .macho_bytes = macho_bytes,
        .iters = iters,
        .elapsed_ns = elapsed_ns,
        .us_per_compile = (@as(f64, @floatFromInt(elapsed_ns)) / f_iters) / 1_000.0,
        .compiles_per_sec = f_iters / elapsed_s,
        .out_mb_per_sec = (total_out / 1_000_000.0) / elapsed_s,
    };
}
