//! Pure Layer 1 M77 Direct Zero-Dylib ARM64 Mach-O Static Verifier CLI Proof (`slab-arm64-check`).
//! Compiles `core_check_src.SLAB_CHECK_CORE_SOURCE` directly into standalone Apple Silicon
//! ARM64 Mach-O executables with real UNIX exit-code semantics (`0` valid, `1` syntax error)
//! and structured JSON verification reports on stdout.

const std = @import("std");
const cg = @import("core_codegen.zig");
const check_src = @import("core_check_src.zig");
const ep = @import("core_e2e_proof.zig");

pub const SLAB_CHECK_CORE_SOURCE = check_src.SLAB_CHECK_CORE_SOURCE;
pub const DEFAULT_CLI_IN_BUF: usize = 262_144;
pub const DEFAULT_CLI_OUT_BUF: usize = 8 * 1024 * 1024;

/// Compiles `SLAB_CHECK_CORE_SOURCE` into ONE standalone general-purpose zero-dylib native
/// ARM64 CLI verifier (`./slab-arm64-check <any-file.hull>`) with ZERO embedded source.
pub fn compileNativeCheckCliMachO(
    gpa: std.mem.Allocator,
    in_buf_size: usize,
    out_buf_size: usize,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_CHECK_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "check_slab_file",
            .read_cli_file = true,
            .in_buf_size = in_buf_size,
            .out_buf_size = out_buf_size,
            .print_out_buf = true,
            .exit_code_from_sign = true,
        }},
        .force_stack_locals = force_stack_locals,
    });
}

/// Compiles `SLAB_CHECK_CORE_SOURCE` into an in-process `CNTVCT_EL0`-timed benchmark binary
/// verifying `source_to_check` for `bench_iters` iterations (printing `<json_len>\n<elapsed_ns>\n`).
pub fn compileNativeCheckBenchMachO(
    gpa: std.mem.Allocator,
    source_to_check: []const u8,
    bench_iters: u64,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_CHECK_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "check_slab_file",
            .const_slice = source_to_check,
            .out_buf_size = ep.slabBytesForSource(source_to_check.len),
            .print_out_buf = false,
            .bench_iters = bench_iters,
        }},
        .force_stack_locals = force_stack_locals,
    });
}

pub const CheckReport = struct {
    ok: bool,
    tokens: u64,
    tables: u64,
    columns: u64,
    actions: u64,
    hull_bytes: u64,
    errors: u64,
    first_err_byte: ?u64 = null,
    code: ?[]const u8 = null,
};

pub fn parseCheckJson(gpa: std.mem.Allocator, raw_stdout: []const u8) !std.json.Parsed(CheckReport) {
    const trimmed = std.mem.trimEnd(u8, raw_stdout, "\r\n");
    return std.json.parseFromSlice(CheckReport, gpa, trimmed, .{});
}

pub const CheckThroughputMetrics = struct {
    source_bytes: usize,
    iters: u64,
    elapsed_ns: u64,
    us_per_check: f64,
    files_per_sec: f64,
    mb_per_sec: f64,
};

pub fn computeCheckThroughput(
    source_bytes: usize,
    iters: u64,
    elapsed_ns: u64,
) CheckThroughputMetrics {
    const elapsed_s: f64 = @as(f64, @floatFromInt(@max(elapsed_ns, 1))) / 1_000_000_000.0;
    const f_iters: f64 = @floatFromInt(iters);
    const total_in: f64 = @as(f64, @floatFromInt(source_bytes)) * f_iters;
    return .{
        .source_bytes = source_bytes,
        .iters = iters,
        .elapsed_ns = elapsed_ns,
        .us_per_check = (@as(f64, @floatFromInt(elapsed_ns)) / f_iters) / 1_000.0,
        .files_per_sec = f_iters / elapsed_s,
        .mb_per_sec = (total_in / 1_000_000.0) / elapsed_s,
    };
}
