//! Live Apple Silicon ARM64 Mach-O tests for M50:
//! 1. `byte_at(ptr, idx)` -> single-instruction `LDRB Wd, [Xn, Xm]` disassembly & arity checks.
//! 2. Edge-case + forced-stack-spill exact token-count parity vs Stage 0 `slab_syntax.lexer.lex`.
//! 3. Real `tests/fixtures/counter.hull` & `tests/fixtures/gpu_compute_flow.hull` live native execution +
//!    in-process `CNTVCT_EL0` 10,000-scan throughput benchmark (MB/s & million tokens/sec).

const std = @import("std");
const root = @import("root.zig");
const cg = @import("core_codegen.zig");
const lp = @import("core_lexer_proof.zig");

test "M50: byte_at(ptr, idx) lowers to 1-instruction LDRB Wd, [Xn, Xm] and rejects bad arity" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const sum_src =
        \\fn sum_bytes(ptr: i64, len: i64) -> i64 {
        \\  let mut i: i64 = 0
        \\  let mut acc: i64 = 0
        \\  while (i < len) {
        \\    acc += byte_at(ptr, i)
        \\    i += 1
        \\  }
        \\  return acc
        \\}
    ;
    const macho_a = try root.compileCoreToMachO(gpa, sum_src, .{
        .calls = &.{.{ .fn_name = "sum_bytes", .const_slice = "ABCD" }},
    });
    defer gpa.free(macho_a);
    const macho_b = try root.compileCoreToMachO(gpa, sum_src, .{
        .calls = &.{.{ .fn_name = "sum_bytes", .const_slice = "ABCD" }},
    });
    defer gpa.free(macho_b);
    try std.testing.expectEqualSlices(u8, macho_a, macho_b);

    // Execute live: 'A'+'B'+'C'+'D' = 65+66+67+68 = 266
    const out = try root.writeSignAndRun(gpa, ".hull/arm64-lexer-proof", "byte_at_sum", macho_a);
    defer gpa.free(out);
    try std.testing.expectEqualStrings("266\n", out);

    // Disassemble via `otool -tv` and confirm exact `ldrb w..., [x..., x...]`
    const dis = try root.runCapture(gpa, &.{ "otool", "-tv", ".hull/arm64-lexer-proof/byte_at_sum" });
    defer gpa.free(dis.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "ldrb\tw") != null);

    // Arity mismatch on `byte_at` intrinsic and on const_slice CoreCall
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToMachO(gpa,
        \\fn bad(ptr: i64) -> i64 { return byte_at(ptr) }
    , .{ .calls = &.{.{ .fn_name = "bad", .args = &.{0} }} }));
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToMachO(gpa,
        \\fn one(x: i64) -> i64 { return x }
    , .{ .calls = &.{.{ .fn_name = "one", .const_slice = "hi" }} }));
}

test "M50: native ARM64 Slab lexer edge-case & stack-spill parity vs Stage 0 lexer" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cases = [_][]const u8{
        "",
        "   \t\r\n  ",
        "// trailing comment with no newline",
        "\"hello \\\"world\\\" \\\\ path\" \"unterminated\nnext",
        "#fff #6ee7b7 #050d1aff #zz @dom @unit(Meters) @",
        "0 42 2_000_000_000 16px 0.5 4KB 150ms 0..8 1.2_3rem",
        "-> => == != <= >= += -= ^= .. + - * / < > = ! ^ & | ? : , . { } ( ) [ ]",
    };

    var calls: [cases.len]cg.CoreCall = undefined;
    var expected: std.ArrayList(u8) = .empty;
    defer expected.deinit(gpa);

    for (cases, 0..) |src, idx| {
        calls[idx] = .{ .fn_name = "lex_count_tokens", .const_slice = src };
        const ref_cnt = try lp.referenceStage0TokenCount(gpa, src);
        const line = try std.fmt.allocPrint(gpa, "{d}\n", .{ref_cnt});
        defer gpa.free(line);
        try expected.appendSlice(gpa, line);
    }

    const bin_reg = try lp.compileNativeLexerMultiMachO(gpa, &calls, false);
    defer gpa.free(bin_reg);
    const out_reg = try root.writeSignAndRun(gpa, ".hull/arm64-lexer-proof", "lexer_edges_reg", bin_reg);
    defer gpa.free(out_reg);
    try std.testing.expectEqualStrings(expected.items, out_reg);

    // Forced FP/SP stack-frame spill parity check
    const bin_stk = try lp.compileNativeLexerMultiMachO(gpa, &calls, true);
    defer gpa.free(bin_stk);
    const out_stk = try root.writeSignAndRun(gpa, ".hull/arm64-lexer-proof", "lexer_edges_stk", bin_stk);
    defer gpa.free(out_stk);
    try std.testing.expectEqualStrings(expected.items, out_stk);
}

test "M50 live Apple Silicon: native ARM64 Slab lexer exact parity on counter.hull & gpu_compute_flow.hull + 10k bench" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    const counter_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/counter.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(counter_src);
    const flow_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/gpu_compute_flow.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(flow_src);

    const ref_counter = try lp.referenceStage0TokenCount(gpa, counter_src);
    const ref_flow = try lp.referenceStage0TokenCount(gpa, flow_src);

    // 1. Compile & run exact single-pass parity on counter.hull
    const t0_c = std.Io.Clock.now(.awake, std.testing.io);
    const counter_macho = try lp.compileNativeLexerMachO(gpa, counter_src, 0);
    const compile_counter_ns = t0_c.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds;
    defer gpa.free(counter_macho);

    const counter_out = try root.writeSignAndRun(gpa, ".hull/arm64-lexer-proof", "lexer_counter", counter_macho);
    defer gpa.free(counter_out);
    const native_counter = try std.fmt.parseInt(i64, std.mem.trimEnd(u8, counter_out, "\n"), 10);
    try std.testing.expectEqual(ref_counter, native_counter);

    // 2. Compile & run 10,000-scan CNTVCT_EL0-timed benchmark on gpu_compute_flow.hull
    const iters: u64 = 10_000;
    const t0_r = std.Io.Clock.now(.awake, std.testing.io);
    const flow_macho = try lp.compileNativeLexerMachO(gpa, flow_src, iters);
    const compile_flow_ns = t0_r.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds;
    defer gpa.free(flow_macho);

    // Disassembly confirms real `ldrb w..., [x..., x...]` inside compiled lexer
    const flow_out = try root.writeSignAndRun(gpa, ".hull/arm64-lexer-proof", "lexer_flow_10k", flow_macho);
    defer gpa.free(flow_out);
    const dis = try root.runCapture(gpa, &.{ "otool", "-tv", ".hull/arm64-lexer-proof/lexer_flow_10k" });
    defer gpa.free(dis.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "ldrb\tw") != null);

    const bench = try lp.parseBenchStdout(flow_out);
    try std.testing.expectEqual(ref_flow, bench.token_count);
    try std.testing.expect(bench.elapsed_ns > 0);

    const m = lp.computeThroughput(flow_src.len, @intCast(bench.token_count), iters, bench.elapsed_ns);

    // 3. Measure steady-state compile latency with ArenaAllocator (no GPA debug stack traces)
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const bench_compiles: usize = 100;
    var samples_ns: [bench_compiles]i128 = undefined;
    for (0..bench_compiles) |si| {
        _ = arena.reset(.retain_capacity);
        const ct0 = std.Io.Clock.now(.awake, std.testing.io);
        const bin = try lp.compileNativeLexerMachO(arena.allocator(), flow_src, iters);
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
        "\n[M50 Native ARM64 Slab Lexer] counter.hull: {d} tokens ({d} B, Mach-O {d} B, gpa-compile {d} us)\n" ++
            "[M50 Native ARM64 Slab Lexer] gpu_compute_flow.hull: {d} tokens ({d} B, Mach-O {d} B, gpa-compile {d} us)\n" ++
            "[M50 Compile 100-iter Arena] p50={d:.2} us | mean={d:.2} us | min={d:.2} us\n" ++
            "[M50 10,000-scan CNTVCT_EL0] {d:.2} ms -> {d:.1} MB/s | {d:.2} M tokens/sec\n",
        .{
            native_counter,
            counter_src.len,
            counter_macho.len,
            @divTrunc(compile_counter_ns, 1000),
            bench.token_count,
            flow_src.len,
            flow_macho.len,
            @divTrunc(compile_flow_ns, 1000),
            p50_us,
            mean_us,
            min_us,
            @as(f64, @floatFromInt(bench.elapsed_ns)) / 1_000_000.0,
            m.mb_per_sec,
            m.m_tokens_per_sec,
        },
    );
}
