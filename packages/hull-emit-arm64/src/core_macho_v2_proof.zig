//! Pure Layer 1 M93 Native-to-Native Multi-Function ARM64 Mach-O Compiler v2 Proof
//! (`slab-arm64-macho-v2`).
//! Compiles `core_macho_v2_emit_src.SLAB_MACHO_V2_CORE_SOURCE` into a standalone zero-dylib
//! ARM64 Mach-O CLI binary that compiles multi-function recursive Slab Core programs into
//! executable 16,400-byte Apple Silicon ARM64 Mach-O binaries with full AAPCS64 frames,
//! `BL`/`RET` recursion, and callee-saved `X19..X28`.

const std = @import("std");
const cg = @import("core_codegen.zig");
const mp = @import("core_macho_proof.zig");
const emit_src = @import("core_macho_v2_emit_src.zig");

pub const SLAB_MACHO_V2_CORE_SOURCE = emit_src.SLAB_MACHO_V2_CORE_SOURCE;
pub const DEFAULT_CLI_IN_BUF: usize = 65_536;
pub const DEFAULT_CLI_OUT_BUF: usize = 262_144;
pub const CHILD_MACHO_SIZE: usize = 16_400;

pub const inspectMachO = mp.inspectMachO;
pub const computeSelfCompileThroughput = mp.computeSelfCompileThroughput;

pub const FIB_REC_20_SOURCE =
    \\// Recursive Fibonacci fib(20) -> 6765
    \\fn fib(n: i64) -> i64 {
    \\  if n <= 1 { return n }
    \\  return fib(n - 1) + fib(n - 2)
    \\}
    \\fn main() -> i64 {
    \\  return fib(20)
    \\}
;

pub const ACK_3_4_SOURCE =
    \\// Recursive Ackermann ack(3, 4) -> 125
    \\fn ack(m: i64, n: i64) -> i64 {
    \\  if m == 0 { return n + 1 }
    \\  if n == 0 { return ack(m - 1, 1) }
    \\  return ack(m - 1, ack(m, n - 1))
    \\}
    \\fn main() -> i64 {
    \\  return ack(3, 4)
    \\}
;

pub const SUM_SQUARES_100_SOURCE =
    \\// Multi-function square(x) + recursive sum_squares(100) -> 338350
    \\fn main() -> i64 {
    \\  return sum_squares(100)
    \\}
    \\fn sum_squares(n: i64) -> i64 {
    \\  if n <= 0 { return 0 }
    \\  let sq: i64 = square(n)
    \\  return sq + sum_squares(n - 1)
    \\}
    \\fn square(x: i64) -> i64 {
    \\  return x * x
    \\}
;

/// Compiles `SLAB_MACHO_V2_CORE_SOURCE` into ONE standalone general-purpose zero-dylib
/// native ARM64 Mach-O compiler CLI (`./slab-arm64-macho-v2 <file.hull>`).
pub fn compileNativeMachoV2CliMachO(
    gpa: std.mem.Allocator,
    in_buf_size: usize,
    out_buf_size: usize,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_MACHO_V2_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "compile_slab_v2_to_macho",
            .read_cli_file = true,
            .in_buf_size = in_buf_size,
            .out_buf_size = out_buf_size,
            .print_out_buf = true,
        }},
        .force_stack_locals = force_stack_locals,
    });
}

/// Compiles `SLAB_MACHO_V2_CORE_SOURCE` into an in-process `CNTVCT_EL0`-timed benchmark
/// binary compiling `source_to_compile` -> 16,400 B ARM64 Mach-O for `bench_iters` iterations.
pub fn compileNativeMachoV2BenchMachO(
    gpa: std.mem.Allocator,
    source_to_compile: []const u8,
    bench_iters: u64,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_MACHO_V2_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "compile_slab_v2_to_macho",
            .const_slice = source_to_compile,
            .out_buf_size = DEFAULT_CLI_OUT_BUF,
            .print_out_buf = false,
            .bench_iters = bench_iters,
        }},
        .force_stack_locals = force_stack_locals,
    });
}

pub const OtoolDisasmStats = struct {
    total_insts: usize = 0,
    bl_count: usize = 0,
    ret_count: usize = 0,
    stp_frame_count: usize = 0,
    ldp_frame_count: usize = 0,
    svc_count: usize = 0,
    bad_count: usize = 0,
};

/// Parses `otool -tv` disassembly of a child ARM64 Mach-O binary, verifying real
/// `bl`, `ret`, 96-byte AAPCS64 frame `stp`/`ldp`, `svc #0x80`, and zero invalid words.
pub fn parseOtoolDisasm(disasm: []const u8) OtoolDisasmStats {
    var stats: OtoolDisasmStats = .{};
    var lines = std.mem.splitScalar(u8, disasm, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len < 18) continue;
        // Instruction lines start with 16 hex digits followed by a tab: "0000000100000400\t..."
        if (line[16] != '\t') continue;
        stats.total_insts += 1;
        const body = line[17..];
        if (std.mem.startsWith(u8, body, "bl\t")) stats.bl_count += 1;
        if (std.mem.eql(u8, body, "ret")) stats.ret_count += 1;
        if (std.mem.indexOf(u8, body, "stp\tx29, x30, [sp, #-0x60]!") != null) stats.stp_frame_count += 1;
        if (std.mem.indexOf(u8, body, "ldp\tx29, x30, [sp], #0x60") != null) stats.ldp_frame_count += 1;
        if (std.mem.indexOf(u8, body, "svc\t#0x80") != null) stats.svc_count += 1;
        if (std.mem.startsWith(u8, body, ".long") or std.mem.startsWith(u8, body, "udf")) {
            stats.bad_count += 1;
        }
    }
    return stats;
}
