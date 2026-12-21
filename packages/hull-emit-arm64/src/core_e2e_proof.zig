//! Pure Layer 1 M62 Direct Zero-C-Compiler ARM64 Mach-O End-to-End 3-Pass Slab-to-JS Compiler Proof.
//! Compiles `core_e2e_src.SLAB_E2E_CORE_SOURCE` directly into standalone Apple Silicon ARM64 Mach-O
//! binaries that take raw `.hull` source and emit executable ES module JS SoA stores to stdout.

const std = @import("std");
const slab_syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");
const cg = @import("core_codegen.zig");

pub const SLAB_E2E_CORE_SOURCE = @import("core_e2e_src.zig").SLAB_E2E_CORE_SOURCE;
pub const DEFAULT_SLAB_BYTES: usize = 768 * 1024;
pub const DEFAULT_CLI_IN_BUF: usize = 262_144;
pub const DEFAULT_CLI_OUT_BUF: usize = 524_288;
pub const OUT_BUF_RESERVE: usize = 64 * 1024;
pub const META_RESERVE: usize = 64 * 1024;

pub fn slabBytesForSource(source_len: usize) usize {
    return @max(DEFAULT_SLAB_BYTES, OUT_BUF_RESERVE + META_RESERVE + (source_len + 16) * 24);
}

/// Compiles `SLAB_E2E_CORE_SOURCE` into a single standalone general-purpose native ARM64 CLI
/// compiler executable (`./slab-arm64-js <any-file.hull>`) with ZERO embedded `.hull` source.
pub fn compileNativeCliMachO(
    gpa: std.mem.Allocator,
    in_buf_size: usize,
    out_buf_size: usize,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_E2E_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "compile_slab_to_js",
            .read_cli_file = true,
            .in_buf_size = in_buf_size,
            .out_buf_size = out_buf_size,
            .print_out_buf = true,
        }},
        .force_stack_locals = force_stack_locals,
    });
}

/// Compiles `SLAB_E2E_CORE_SOURCE` directly into a standalone ARM64 Mach-O executable
/// with `source_to_compile` embedded in `__TEXT,__const` and a partitioned `SYS_mmap` RW slab.
/// When `print_out_buf` is true (`bench_iters <= 1`), stdout receives the exact emitted ES module JS.
/// When `bench_iters > 1`, runs an in-process `CNTVCT_EL0`-timed 3-pass compile loop.
pub fn compileNativeE2eMachO(
    gpa: std.mem.Allocator,
    source_to_compile: []const u8,
    print_out_buf: bool,
    bench_iters: u64,
    force_stack_locals: bool,
) cg.CodegenError![]u8 {
    return cg.compileCoreToMachO(gpa, SLAB_E2E_CORE_SOURCE, .{
        .calls = &.{.{
            .fn_name = "compile_slab_to_js",
            .const_slice = source_to_compile,
            .out_buf_size = slabBytesForSource(source_to_compile.len),
            .print_out_buf = print_out_buf,
            .bench_iters = bench_iters,
        }},
        .force_stack_locals = force_stack_locals,
    });
}

pub fn expectedTypedArrayName(scalar: slab_ir.schema.ScalarType) []const u8 {
    return switch (scalar) {
        .i32_t => "Int32Array",
        .u32_t => "Uint32Array",
        .f32_t => "Float32Array",
        .f64_t => "Float64Array",
        .u8_t, .bool_t => "Uint8Array",
        .i8_t => "Int8Array",
        .i16_t => "Int16Array",
        .u16_t => "Uint16Array",
        .i64_t => "BigInt64Array",
        .u64_t => "BigUint64Array",
        else => "Uint32Array",
    };
}

pub fn expectedElemBytes(scalar: slab_ir.schema.ScalarType) usize {
    return switch (scalar) {
        .u8_t, .i8_t, .bool_t => 1,
        .u16_t, .i16_t => 2,
        .u32_t, .i32_t, .f32_t => 4,
        .u64_t, .i64_t, .f64_t => 8,
        else => 4,
    };
}

/// Builds a self-contained ES module verification script that imports `module_rel_path`
/// and asserts 100% parity against Stage 0 `slab_ir.lower` (every table name, capacity,
/// column name, TypedArray constructor, column length, totalSlabBytes, ACTION_NAMES, plus
/// live state mutation & `resetSlabs()` zeroing across every column).
pub fn buildStage0ParityNodeScript(
    gpa: std.mem.Allocator,
    source: []const u8,
    module_import_url: []const u8,
) !struct {
    script: []u8,
    table_count: usize,
    column_count: usize,
    action_count: usize,
    expected_hull_bytes: usize,
} {
    var unit = try slab_syntax.parseUnit(gpa, source);
    defer unit.deinit(gpa);
    var ir = try slab_ir.lower(gpa, source, &unit);
    defer ir.deinit(gpa);

    var js: std.ArrayList(u8) = .empty;
    errdefer js.deinit(gpa);

    try js.print(
        gpa,
        \\import assert from "node:assert/strict";
        \\import * as m from "{s}";
        \\
    , .{module_import_url});

    // TABLE_NAMES check
    try js.appendSlice(gpa, "assert.deepStrictEqual(m.TABLE_NAMES, [");
    for (ir.tables.items, 0..) |t, i| {
        if (i > 0) try js.appendSlice(gpa, ", ");
        try js.print(gpa, "\"{s}\"", .{t.name});
    }
    try js.appendSlice(gpa, "]);\n");

    // ACTION_NAMES check
    try js.appendSlice(gpa, "assert.deepStrictEqual(m.ACTION_NAMES, [");
    for (ir.actions.items, 0..) |a, i| {
        if (i > 0) try js.appendSlice(gpa, ", ");
        try js.print(gpa, "\"{s}\"", .{a.name});
    }
    try js.appendSlice(gpa, "]);\n");

    var total_cols: usize = 0;
    var expected_hull_bytes: usize = 0;

    for (ir.tables.items) |t| {
        const cap: usize = if (t.capacity == 0) 1 else t.capacity;
        try js.print(
            gpa,
            \\assert.strictEqual(m.TABLES.{s}.capacity, {d});
            \\assert.strictEqual(m.TABLES.{s}.count, 0);
            \\
        , .{ t.name, cap, t.name });

        for (t.columns.items) |c| {
            total_cols += 1;
            const arr_len: usize = if (c.kind == .array) c.len else cap;
            const ctor = expectedTypedArrayName(c.elem_type);
            const elem_b = expectedElemBytes(c.elem_type);
            expected_hull_bytes += arr_len * elem_b;
            const is_bigint = c.elem_type == .i64_t or c.elem_type == .u64_t;
            const mut_val = if (is_bigint) "42n" else "42";

            try js.print(
                gpa,
                \\assert.ok(m.TABLES.{s}.{s} instanceof {s});
                \\assert.strictEqual(m.TABLES.{s}.{s}.length, {d});
                \\m.TABLES.{s}.{s}[0] = {s};
                \\assert.strictEqual(m.TABLES.{s}.{s}[0], {s});
                \\
            , .{
                t.name, c.name, ctor,
                t.name, c.name, arr_len,
                t.name, c.name, mut_val,
                t.name, c.name, mut_val,
            });
        }
        try js.print(gpa, "m.TABLES.{s}.count = 1;\n", .{t.name});
    }

    try js.print(
        gpa,
        \\assert.strictEqual(m.totalSlabBytes(), {d});
        \\m.resetSlabs();
        \\
    , .{expected_hull_bytes});

    for (ir.tables.items) |t| {
        try js.print(gpa, "assert.strictEqual(m.TABLES.{s}.count, 0);\n", .{t.name});
        for (t.columns.items) |c| {
            const is_bigint = c.elem_type == .i64_t or c.elem_type == .u64_t;
            const zero_val = if (is_bigint) "0n" else "0";
            try js.print(gpa, "assert.strictEqual(m.TABLES.{s}.{s}[0], {s});\n", .{ t.name, c.name, zero_val });
        }
    }

    try js.appendSlice(
        gpa,
        \\console.log(JSON.stringify({
        \\  ok: true,
        \\  tables: m.TABLE_NAMES.length,
        \\  actions: m.ACTION_NAMES.length,
        \\  slabBytes: m.totalSlabBytes()
        \\}));
        \\
    );

    return .{
        .script = try js.toOwnedSlice(gpa),
        .table_count = ir.tables.items.len,
        .column_count = total_cols,
        .action_count = ir.actions.items.len,
        .expected_hull_bytes = expected_hull_bytes,
    };
}

pub const E2eThroughputMetrics = struct {
    source_bytes: usize,
    emitted_js_bytes: usize,
    iters: u64,
    elapsed_ns: u64,
    us_per_compile: f64,
    files_per_sec: f64,
    in_mb_per_sec: f64,
    out_mb_per_sec: f64,
    total_rw_mb_per_sec: f64,
};

pub fn computeE2eThroughput(
    source_bytes: usize,
    emitted_js_bytes: usize,
    iters: u64,
    elapsed_ns: u64,
) E2eThroughputMetrics {
    const elapsed_s: f64 = @as(f64, @floatFromInt(@max(elapsed_ns, 1))) / 1_000_000_000.0;
    const f_iters: f64 = @floatFromInt(iters);
    const total_in: f64 = @as(f64, @floatFromInt(source_bytes)) * f_iters;
    const total_out: f64 = @as(f64, @floatFromInt(emitted_js_bytes)) * f_iters;
    return .{
        .source_bytes = source_bytes,
        .emitted_js_bytes = emitted_js_bytes,
        .iters = iters,
        .elapsed_ns = elapsed_ns,
        .us_per_compile = (@as(f64, @floatFromInt(elapsed_ns)) / f_iters) / 1_000.0,
        .files_per_sec = f_iters / elapsed_s,
        .in_mb_per_sec = (total_in / 1_000_000.0) / elapsed_s,
        .out_mb_per_sec = (total_out / 1_000_000.0) / elapsed_s,
        .total_rw_mb_per_sec = ((total_in + total_out) / 1_000_000.0) / elapsed_s,
    };
}
