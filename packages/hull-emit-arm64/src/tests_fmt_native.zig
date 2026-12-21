//! Live Apple Silicon ARM64 Mach-O tests for M56:
//! 1. `STRB Wt, [Xn, Xm]` encoder bit-exactness, `byte_set(ptr, idx, val)` 1-instruction
//!    disassembly (`ldrb` + `strb` verified via `otool -tv`), deterministic emission & error paths.
//! 2. Edge-case corpus + >64 KiB `SYS_mmap` output buffer + forced FP/SP stack-spill parity
//!    vs independent Zig reference normalizer (`referenceNormalizeSlab`).
//! 3. Live Apple M4 Max `print_out_buf: true` byte-for-byte identity & Stage 0 token-stream
//!    parity on `tests/fixtures/counter.hull` & `tests/fixtures/gpu_compute_flow.hull` + 10,000-iteration
//!    `CNTVCT_EL0` read+write throughput benchmark.

const std = @import("std");
const root = @import("root.zig");
const enc = @import("arm64_enc.zig");
const lp = @import("core_lexer_proof.zig");
const fp = @import("core_fmt_proof.zig");

test "M56: STRB Wt, [Xn, Xm] encoding, byte_set(ptr, idx, val) disassembly, and error checks" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;

    // Exact ARMv8-A encoding: STRB W5, [X3, X4] -> 0x38206800 | (4 << 16) | (3 << 5) | 5 = 0x38246865
    try std.testing.expectEqual(@as(u32, 0x3824_6865), enc.encStrbReg(.x5, .x3, .x4));
    try std.testing.expectEqual(@as(u32, 0x3821_6840), enc.encStrbReg(.x0, .x2, .x1));

    // Minimal copy+uppercase kernel exercising both byte_at (LDRB) and byte_set (STRB)
    const copy_upper =
        \\fn to_upper(in_ptr: i64, in_len: i64, out_ptr: i64) -> i64 {
        \\  let mut i: i64 = 0
        \\  let mut c: i64 = 0
        \\  while (i < in_len) {
        \\    c = byte_at(in_ptr, i)
        \\    if (c >= 97 and c <= 122) {
        \\      c -= 32
        \\    }
        \\    byte_set(out_ptr, i, c)
        \\    i += 1
        \\  }
        \\  return in_len
        \\}
    ;
    const macho_a = try root.compileCoreToMachO(gpa, copy_upper, .{
        .calls = &.{.{
            .fn_name = "to_upper",
            .const_slice = "slab-arm64!",
            .out_buf_size = 64 * 1024,
            .print_out_buf = true,
        }},
    });
    defer gpa.free(macho_a);
    const macho_b = try root.compileCoreToMachO(gpa, copy_upper, .{
        .calls = &.{.{
            .fn_name = "to_upper",
            .const_slice = "slab-arm64!",
            .out_buf_size = 64 * 1024,
            .print_out_buf = true,
        }},
    });
    defer gpa.free(macho_b);
    try std.testing.expectEqualSlices(u8, macho_a, macho_b);

    const out = try root.writeSignAndRun(gpa, ".hull/arm64-fmt-proof", "byte_set_upper", macho_a);
    defer gpa.free(out);
    try std.testing.expectEqualStrings("SLAB-ARM64!", out);

    // Confirm real `ldrb` AND `strb` register-offset instructions via `otool -tv`
    const dis = try root.runCapture(gpa, &.{ "otool", "-tv", ".hull/arm64-fmt-proof/byte_set_upper" });
    defer gpa.free(dis.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "ldrb\tw") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "strb\tw") != null);

    // Error paths: bad byte_set arity, print_out_buf without out_buf_size, bench + print_out_buf
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToMachO(gpa,
        \\fn bad(p: i64, i: i64) -> i64 { byte_set(p, i) return 0 }
    , .{ .calls = &.{.{ .fn_name = "bad", .args = &.{ 0, 0 } }} }));
    try std.testing.expectError(error.MissingOutputBuffer, root.compileCoreToMachO(gpa, copy_upper, .{
        .calls = &.{.{ .fn_name = "to_upper", .const_slice = "x", .print_out_buf = true }},
    }));
    try std.testing.expectError(error.InvalidBenchPrintMode, root.compileCoreToMachO(gpa, copy_upper, .{
        .calls = &.{.{
            .fn_name = "to_upper",
            .const_slice = "x",
            .out_buf_size = 4096,
            .print_out_buf = true,
            .bench_iters = 10,
        }},
    }));
}

test "M56: normalize_slab edge-case & forced stack-spill byte parity + >64 KiB SYS_mmap buffer" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const edge_src =
        "// leading comment 1\r\n" ++
        "   // indented leading comment 2\r\n" ++
        "\r\n" ++
        "\r\n" ++
        "budget   {   // trailing comment after brace\r\n" ++
        "  \t  cold_bytes:    4KB   \t  \r\n" ++
        "  // comment-only line inside block\r\n" ++
        "  ratio:  10 / 2   // division must survive!\r\n" ++
        "}\r\n" ++
        "\r\n" ++
        "\r\n" ++
        "\r\n" ++
        "test   \"keep  //  spaces\\t\\\"escaped\\\"  \\\\  verbatim\"   {\r\n" ++
        "  let   s  =  \"http://slab.dev   a   b\"   // inline comment\r\n" ++
        "  let   u  =  \"unterminated   string\r\n" ++
        "  assert  1 == 1   \r\n" ++
        "}\r\n" ++
        "\r\n" ++
        "// trailing comment at EOF without newline";

    const expected = try fp.referenceNormalizeSlab(gpa, edge_src);
    defer gpa.free(expected);

    // Register-allocated native execution
    const bin_reg = try fp.compileNativeFmtMachO(gpa, edge_src, fp.DEFAULT_OUT_BUF_SIZE, true, 0);
    defer gpa.free(bin_reg);
    const out_reg = try root.writeSignAndRun(gpa, ".hull/arm64-fmt-proof", "fmt_edges_reg", bin_reg);
    defer gpa.free(out_reg);
    try std.testing.expectEqualSlices(u8, expected, out_reg);

    // Forced FP/SP stack-spill native execution
    const bin_stk = try fp.compileNativeFmtForceStackMachO(gpa, edge_src, fp.DEFAULT_OUT_BUF_SIZE);
    defer gpa.free(bin_stk);
    const out_stk = try root.writeSignAndRun(gpa, ".hull/arm64-fmt-proof", "fmt_edges_stk", bin_stk);
    defer gpa.free(out_stk);
    try std.testing.expectEqualSlices(u8, expected, out_stk);

    // Empty & comment-only inputs must emit 0 bytes cleanly
    const comment_only = "// nothing but comments\n   // and spaces\n\n  \t  ";
    const bin_empty = try fp.compileNativeFmtMachO(gpa, comment_only, fp.DEFAULT_OUT_BUF_SIZE, true, 0);
    defer gpa.free(bin_empty);
    const out_empty = try root.writeSignAndRun(gpa, ".hull/arm64-fmt-proof", "fmt_comment_only", bin_empty);
    defer gpa.free(out_empty);
    try std.testing.expectEqual(@as(usize, 0), out_empty.len);

    // >64 KiB payload (80 KiB) proves SYS_mmap multi-page RW buffer + short-write-safe stdout loop
    var large_buf: std.ArrayList(u8) = .empty;
    defer large_buf.deinit(gpa);
    const chunk = "  x  =  \"a // b\"  // strip\n";
    while (large_buf.items.len < 80 * 1024) {
        try large_buf.appendSlice(gpa, chunk);
    }
    const expected_large = try fp.referenceNormalizeSlab(gpa, large_buf.items);
    defer gpa.free(expected_large);
    const bin_large = try fp.compileNativeFmtMachO(gpa, large_buf.items, 128 * 1024, true, 0);
    defer gpa.free(bin_large);
    const out_large = try root.writeSignAndRun(gpa, ".hull/arm64-fmt-proof", "fmt_large_80k", bin_large);
    defer gpa.free(out_large);
    try std.testing.expectEqualSlices(u8, expected_large, out_large);
}

test "M56 live Apple Silicon: byte-for-byte parity on counter.hull & gpu_compute_flow.hull + 10k bench" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    const counter_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/counter.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(counter_src);
    const flow_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/gpu_compute_flow.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(flow_src);

    const ref_counter = try fp.referenceNormalizeSlab(gpa, counter_src);
    defer gpa.free(ref_counter);
    const ref_flow = try fp.referenceNormalizeSlab(gpa, flow_src);
    defer gpa.free(ref_flow);

    // 1. Live native execution with `print_out_buf: true` on counter.hull
    const counter_macho = try fp.compileNativeFmtMachO(gpa, counter_src, fp.DEFAULT_OUT_BUF_SIZE, true, 0);
    defer gpa.free(counter_macho);
    const counter_out = try root.writeSignAndRun(gpa, ".hull/arm64-fmt-proof", "fmt_counter", counter_macho);
    defer gpa.free(counter_out);
    try std.testing.expectEqualSlices(u8, ref_counter, counter_out);
    const counter_toks = try fp.verifyTokenStreamParity(gpa, counter_src, counter_out);

    // 2. Live native execution with `print_out_buf: true` on gpu_compute_flow.hull
    const flow_print_macho = try fp.compileNativeFmtMachO(gpa, flow_src, fp.DEFAULT_OUT_BUF_SIZE, true, 0);
    defer gpa.free(flow_print_macho);
    const flow_out = try root.writeSignAndRun(gpa, ".hull/arm64-fmt-proof", "fmt_flow", flow_print_macho);
    defer gpa.free(flow_out);
    try std.testing.expectEqualSlices(u8, ref_flow, flow_out);
    const flow_toks = try fp.verifyTokenStreamParity(gpa, flow_src, flow_out);

    // Confirm real `ldrb` AND `strb` register-offset instructions in compiled `normalize_slab`
    const dis = try root.runCapture(gpa, &.{ "otool", "-tv", ".hull/arm64-fmt-proof/fmt_flow" });
    defer gpa.free(dis.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "ldrb\tw") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "strb\tw") != null);

    // 3. 10,000-iteration CNTVCT_EL0 native throughput benchmark on gpu_compute_flow.hull
    const iters: u64 = 10_000;
    const flow_bench_macho = try fp.compileNativeFmtMachO(gpa, flow_src, fp.DEFAULT_OUT_BUF_SIZE, false, iters);
    defer gpa.free(flow_bench_macho);
    const bench_stdout = try root.writeSignAndRun(gpa, ".hull/arm64-fmt-proof", "fmt_flow_10k", flow_bench_macho);
    defer gpa.free(bench_stdout);
    const bench = try lp.parseBenchStdout(bench_stdout);
    try std.testing.expectEqual(@as(i64, @intCast(ref_flow.len)), bench.token_count);
    try std.testing.expect(bench.elapsed_ns > 0);
    const m = fp.computeFmtThroughput(flow_src.len, ref_flow.len, iters, bench.elapsed_ns);

    // 4. Steady-state 100-iteration Arena compile latency
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const bench_compiles: usize = 100;
    var samples_ns: [bench_compiles]i128 = undefined;
    for (0..bench_compiles) |si| {
        _ = arena.reset(.retain_capacity);
        const ct0 = std.Io.Clock.now(.awake, std.testing.io);
        const bin = try fp.compileNativeFmtMachO(arena.allocator(), flow_src, fp.DEFAULT_OUT_BUF_SIZE, false, iters);
        samples_ns[si] = ct0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds;
        std.mem.doNotOptimizeAway(bin.ptr);
    }
    std.mem.sort(i128, &samples_ns, {}, std.sort.asc(i128));
    var sum_ns: i128 = 0;
    for (samples_ns) |s| sum_ns += s;
    const p50_us: f64 = @as(f64, @floatFromInt(samples_ns[bench_compiles / 2])) / 1000.0;
    const min_us: f64 = @as(f64, @floatFromInt(samples_ns[0])) / 1000.0;
    const mean_us: f64 = (@as(f64, @floatFromInt(sum_ns)) / @as(f64, bench_compiles)) / 1000.0;

    std.debug.print(
        "\n[M56 Native ARM64 Slab Normalizer] counter.hull: {d} B -> {d} B ({d} tokens verbatim, Mach-O {d} B)\n" ++
            "[M56 Native ARM64 Slab Normalizer] gpu_compute_flow.hull: {d} B -> {d} B ({d} tokens verbatim, Mach-O {d} B)\n" ++
            "[M56 Compile 100-iter Arena] p50={d:.2} us | mean={d:.2} us | min={d:.2} us\n" ++
            "[M56 10,000-iter CNTVCT_EL0] {d:.2} ms -> in={d:.1} MB/s | out={d:.1} MB/s | total_rw={d:.1} MB/s\n",
        .{
            counter_src.len,
            counter_out.len,
            counter_toks,
            counter_macho.len,
            flow_src.len,
            flow_out.len,
            flow_toks,
            flow_bench_macho.len,
            p50_us,
            mean_us,
            min_us,
            @as(f64, @floatFromInt(bench.elapsed_ns)) / 1_000_000.0,
            m.in_mb_per_sec,
            m.out_mb_per_sec,
            m.total_rw_mb_per_sec,
        },
    );
}
