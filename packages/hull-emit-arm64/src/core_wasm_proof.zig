//! Pure Layer 1 M82 Direct Zero-Dylib ARM64 Mach-O -> WebAssembly 2.0 CLI Compiler Proof
//! (`slab-arm64-wasm`).
//! Compiles `core_wasm_emit_src.SLAB_WASM_CORE_SOURCE` directly into standalone Apple Silicon
//! ARM64 Mach-O executables that read any `.hull` source from `argv[1]` and emit a spec-valid
//! WebAssembly 2.0 `.wasm` binary directly to stdout via Darwin `SYS_write`.

const std = @import("std");
const slab_syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");
const cg = @import("core_codegen.zig");
const wasm_src = @import("core_wasm_emit_src.zig");
const ep = @import("core_e2e_proof.zig");

pub const SLAB_WASM_CORE_SOURCE = wasm_src.SLAB_WASM_CORE_SOURCE;
pub const DEFAULT_CLI_IN_BUF: usize = 262_144;
pub const DEFAULT_CLI_OUT_BUF: usize = 8 * 1024 * 1024;

/// Compiles `SLAB_WASM_CORE_SOURCE` into ONE standalone general-purpose zero-dylib native
/// ARM64 CLI compiler (`./slab-arm64-wasm <any-file.hull>`) with ZERO embedded source.
pub fn compileNativeWasmCliMachO(
    gpa: std.mem.Allocator,
    in_buf_size: usize,
    out_buf_size: usize,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_WASM_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "compile_slab_to_wasm",
            .read_cli_file = true,
            .in_buf_size = in_buf_size,
            .out_buf_size = out_buf_size,
            .print_out_buf = true,
        }},
        .force_stack_locals = force_stack_locals,
    });
}

/// Compiles `SLAB_WASM_CORE_SOURCE` into an in-process `CNTVCT_EL0`-timed benchmark binary
/// compiling `source_to_compile` to `.wasm` for `bench_iters` iterations
/// (printing `<wasm_len>\n<elapsed_ns>\n`).
pub fn compileNativeWasmBenchMachO(
    gpa: std.mem.Allocator,
    source_to_compile: []const u8,
    bench_iters: u64,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_WASM_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "compile_slab_to_wasm",
            .const_slice = source_to_compile,
            .out_buf_size = ep.slabBytesForSource(source_to_compile.len),
            .print_out_buf = false,
            .bench_iters = bench_iters,
        }},
        .force_stack_locals = force_stack_locals,
    });
}

pub const Stage0WasmCheck = struct {
    script: []u8,
    table_count: usize,
    column_count: usize,
    action_count: usize,
    expected_hull_bytes: usize,
    expected_pages: usize,
};

/// Builds a self-contained Node verification script that reads `wasm_rel_path`, runs
/// `WebAssembly.validate(buf)` and `await WebAssembly.instantiate(buf)`, and asserts 100%
/// parity against Stage 0 `slab_ir.lower` (`table_count`, `column_count`, `action_count`,
/// `total_hull_bytes`, every `table_capacity(i)` + OOB `-1`, every `table_stride_bytes(i)`
/// + OOB `0`, plus live linear `memory` sizing and RW access).
pub fn buildWasmStage0VerifyNodeScript(
    gpa: std.mem.Allocator,
    source: []const u8,
    wasm_rel_path: []const u8,
) !Stage0WasmCheck {
    var unit = try slab_syntax.parseUnit(gpa, source);
    defer unit.deinit(gpa);
    var ir = try slab_ir.lower(gpa, source, &unit);
    defer ir.deinit(gpa);

    var total_cols: usize = 0;
    var expected_hull_bytes: usize = 0;
    var caps: std.ArrayList(usize) = .empty;
    defer caps.deinit(gpa);
    var strides: std.ArrayList(usize) = .empty;
    defer strides.deinit(gpa);

    for (ir.tables.items) |t| {
        const cap: usize = if (t.capacity == 0) 1 else t.capacity;
        try caps.append(gpa, cap);
        var stride: usize = 0;
        for (t.columns.items) |c| {
            total_cols += 1;
            const arr_len: usize = if (c.kind == .array) c.len else cap;
            const eb = ep.expectedElemBytes(c.elem_type);
            stride += eb;
            expected_hull_bytes += arr_len * eb;
        }
        try strides.append(gpa, stride);
    }
    const expected_pages: usize = @max(@as(usize, 1), (expected_hull_bytes + 65535) / 65536);

    var js: std.ArrayList(u8) = .empty;
    errdefer js.deinit(gpa);

    try js.print(
        gpa,
        \\import assert from "node:assert/strict";
        \\import fs from "node:fs";
        \\const buf = fs.readFileSync("{s}");
        \\assert.strictEqual(buf[0], 0x00);
        \\assert.strictEqual(buf[1], 0x61);
        \\assert.strictEqual(buf[2], 0x73);
        \\assert.strictEqual(buf[3], 0x6d);
        \\assert.strictEqual(buf[4], 0x01);
        \\assert.strictEqual(buf[5], 0x00);
        \\assert.strictEqual(buf[6], 0x00);
        \\assert.strictEqual(buf[7], 0x00);
        \\assert.strictEqual(WebAssembly.validate(buf), true);
        \\const {{ instance }} = await WebAssembly.instantiate(buf);
        \\const ex = instance.exports;
        \\assert.strictEqual(ex.table_count(), {d});
        \\assert.strictEqual(ex.column_count(), {d});
        \\assert.strictEqual(ex.action_count(), {d});
        \\assert.strictEqual(ex.total_hull_bytes(), {d});
        \\assert.strictEqual(ex.table_capacity(-1), -1);
        \\assert.strictEqual(ex.table_capacity({d}), -1);
        \\assert.strictEqual(ex.table_stride_bytes(-1), 0);
        \\assert.strictEqual(ex.table_stride_bytes({d}), 0);
        \\
    , .{
        wasm_rel_path,
        ir.tables.items.len,
        total_cols,
        ir.actions.items.len,
        expected_hull_bytes,
        ir.tables.items.len,
        ir.tables.items.len,
    });

    for (caps.items, strides.items, 0..) |cap, stride, i| {
        try js.print(
            gpa,
            \\assert.strictEqual(ex.table_capacity({d}), {d});
            \\assert.strictEqual(ex.table_stride_bytes({d}), {d});
            \\
        , .{ i, cap, i, stride });
    }

    try js.print(
        gpa,
        \\assert.ok(ex.memory instanceof WebAssembly.Memory);
        \\assert.strictEqual(ex.memory.buffer.byteLength, {d});
        \\assert.ok(ex.memory.buffer.byteLength >= {d});
        \\const view = new Uint32Array(ex.memory.buffer);
        \\view[0] = 0xdeadbeef;
        \\assert.strictEqual(view[0], 0xdeadbeef);
        \\console.log(JSON.stringify({{
        \\  validated: true,
        \\  wasmBytes: buf.length,
        \\  tables: ex.table_count(),
        \\  columns: ex.column_count(),
        \\  actions: ex.action_count(),
        \\  slabBytes: ex.total_hull_bytes(),
        \\  memBytes: ex.memory.buffer.byteLength,
        \\  pages: ex.memory.buffer.byteLength / 65536
        \\}}));
        \\
    , .{ expected_pages * 65536, @max(@as(usize, 65536), expected_hull_bytes) });

    return .{
        .script = try js.toOwnedSlice(gpa),
        .table_count = ir.tables.items.len,
        .column_count = total_cols,
        .action_count = ir.actions.items.len,
        .expected_hull_bytes = expected_hull_bytes,
        .expected_pages = expected_pages,
    };
}

pub const WasmThroughputMetrics = struct {
    source_bytes: usize,
    wasm_bytes: usize,
    iters: u64,
    elapsed_ns: u64,
    us_per_compile: f64,
    files_per_sec: f64,
    mb_per_sec: f64,
};

pub fn computeWasmThroughput(
    source_bytes: usize,
    wasm_bytes: usize,
    iters: u64,
    elapsed_ns: u64,
) WasmThroughputMetrics {
    const elapsed_s: f64 = @as(f64, @floatFromInt(@max(elapsed_ns, 1))) / 1_000_000_000.0;
    const f_iters: f64 = @floatFromInt(iters);
    const total_in: f64 = @as(f64, @floatFromInt(source_bytes)) * f_iters;
    return .{
        .source_bytes = source_bytes,
        .wasm_bytes = wasm_bytes,
        .iters = iters,
        .elapsed_ns = elapsed_ns,
        .us_per_compile = (@as(f64, @floatFromInt(elapsed_ns)) / f_iters) / 1_000.0,
        .files_per_sec = f_iters / elapsed_s,
        .mb_per_sec = (total_in / 1_000_000.0) / elapsed_s,
    };
}
