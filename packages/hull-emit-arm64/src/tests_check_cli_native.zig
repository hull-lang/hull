//! Live Apple Silicon ARM64 Mach-O tests for M77:
//! Direct Zero-Dylib Apple Silicon ARM64 Static Verifier CLI (`./slab-arm64-check <file.hull>`)
//! compiled straight from Pure Layer 1 Slab Core (zero LLVM, zero C compiler, zero linker,
//! zero `.dylib`), with real UNIX exit codes (`0` valid, `1` syntax error) and structured JSON output.

const std = @import("std");
const root = @import("root.zig");
const cp = @import("core_check_proof.zig");
const lp = @import("core_lexer_proof.zig");

const CHECK_DIR = ".hull/arm64-check-proof";

fn writeAndSign(gpa: std.mem.Allocator, dir_rel: []const u8, bin_name: []const u8, macho_bytes: []const u8) ![]u8 {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, dir_rel);
    var dir = try cwd.openDir(std.testing.io, dir_rel, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = bin_name, .data = macho_bytes });

    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir_rel, bin_name });
    defer gpa.free(full_path);

    const ch = try root.runCapture(gpa, &.{ "chmod", "+x", full_path });
    defer gpa.free(ch.stdout);
    try std.testing.expectEqual(@as(u8, 0), ch.exit_code);

    const cs = try root.runCapture(gpa, &.{ "codesign", "-f", "-s", "-", full_path });
    defer gpa.free(cs.stdout);
    try std.testing.expectEqual(@as(u8, 0), cs.exit_code);

    return std.fmt.allocPrint(gpa, "./{s}", .{full_path});
}

fn writeFixture(sub_path: []const u8, data: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, CHECK_DIR);
    var dir = try cwd.openDir(std.testing.io, CHECK_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = sub_path, .data = data });
}

test "M77 live Apple Silicon: ONE zero-dylib CLI (slab-arm64-check) across 5 real cases + edge cases" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    // Validation: exit_code_from_sign requires print_out_buf and bench_iters <= 1
    try std.testing.expectError(
        error.InvalidBenchPrintMode,
        root.compileCoreToMachO(gpa, "fn f(p: i64) -> i64 { return p }", .{
            .calls = &.{.{
                .fn_name = "f",
                .out_buf_size = 16384,
                .print_out_buf = false,
                .exit_code_from_sign = true,
            }},
        }),
    );
    try std.testing.expectError(
        error.InvalidBenchPrintMode,
        root.compileCoreToMachO(gpa, "fn f(p: i64) -> i64 { return p }", .{
            .calls = &.{.{
                .fn_name = "f",
                .out_buf_size = 16384,
                .print_out_buf = true,
                .exit_code_from_sign = true,
                .bench_iters = 10,
            }},
        }),
    );

    // 1. Compile ONE standalone zero-dylib ARM64 Mach-O CLI binary deterministically
    const cli_bin_a = try cp.compileNativeCheckCliMachO(gpa, cp.DEFAULT_CLI_IN_BUF, cp.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_bin_a);
    const cli_bin_b = try cp.compileNativeCheckCliMachO(gpa, cp.DEFAULT_CLI_IN_BUF, cp.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_bin_b);
    try std.testing.expectEqualSlices(u8, cli_bin_a, cli_bin_b);

    // Raw Mach-O must stay compact (16,400–32,784 B) with ZERO embedded .hull source or libSystem
    try std.testing.expect(cli_bin_a.len >= 16_400 and cli_bin_a.len <= 32_784);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "Counter") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "ControlsState") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "Particles") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "libSystem") == null);

    const exec_path = try writeAndSign(gpa, CHECK_DIR, "slab-arm64-check", cli_bin_a);
    defer gpa.free(exec_path);
    const signed_stat = try cwd.statFile(std.testing.io, CHECK_DIR ++ "/slab-arm64-check", .{});

    // Prove ZERO dynamic library dependencies via `otool -L`
    const otool_l = try root.runCapture(gpa, &.{ "otool", "-L", CHECK_DIR ++ "/slab-arm64-check" });
    defer gpa.free(otool_l.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_l.exit_code);
    const trimmed_otool = std.mem.trimEnd(u8, otool_l.stdout, "\r\n");
    try std.testing.expectEqualStrings(CHECK_DIR ++ "/slab-arm64-check:", trimmed_otool);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, ".dylib") == null);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, "libSystem") == null);

    // CLI runtime error codes: missing arg -> exit 2, missing file -> exit 3
    const r_noarg = try root.runCapture(gpa, &.{exec_path});
    defer gpa.free(r_noarg.stdout);
    try std.testing.expectEqual(@as(u8, 2), r_noarg.exit_code);
    const r_nofile = try root.runCapture(gpa, &.{ exec_path, "/nonexistent/m77_missing.hull" });
    defer gpa.free(r_nofile.stdout);
    try std.testing.expectEqual(@as(u8, 3), r_nofile.exit_code);

    // Case 1: tests/fixtures/counter.hull -> exit 0
    const c1 = try root.runCapture(gpa, &.{ exec_path, "tests/fixtures/counter.hull" });
    defer gpa.free(c1.stdout);
    try std.testing.expectEqual(@as(u8, 0), c1.exit_code);
    try std.testing.expectEqualStrings(
        "{\"ok\":true,\"tokens\":278,\"tables\":1,\"columns\":2,\"actions\":2,\"hull_bytes\":8,\"errors\":0}\n",
        c1.stdout,
    );
    const p1 = try cp.parseCheckJson(gpa, c1.stdout);
    defer p1.deinit();
    try std.testing.expect(p1.value.ok);
    try std.testing.expectEqual(@as(u64, 278), p1.value.tokens);
    try std.testing.expectEqual(@as(u64, 8), p1.value.hull_bytes);

    // Case 2: tests/fixtures/styled_controls.hull -> exit 0
    const c2 = try root.runCapture(gpa, &.{ exec_path, "tests/fixtures/styled_controls.hull" });
    defer gpa.free(c2.stdout);
    try std.testing.expectEqual(@as(u8, 0), c2.exit_code);
    try std.testing.expectEqualStrings(
        "{\"ok\":true,\"tokens\":995,\"tables\":1,\"columns\":4,\"actions\":5,\"hull_bytes\":7,\"errors\":0}\n",
        c2.stdout,
    );
    const p2 = try cp.parseCheckJson(gpa, c2.stdout);
    defer p2.deinit();
    try std.testing.expect(p2.value.ok);
    try std.testing.expectEqual(@as(u64, 7), p2.value.hull_bytes);

    // Case 3: tests/fixtures/gpu_compute_flow.hull -> exit 0
    const c3 = try root.runCapture(gpa, &.{ exec_path, "tests/fixtures/gpu_compute_flow.hull" });
    defer gpa.free(c3.stdout);
    try std.testing.expectEqual(@as(u8, 0), c3.exit_code);
    try std.testing.expectEqualStrings(
        "{\"ok\":true,\"tokens\":1936,\"tables\":3,\"columns\":14,\"actions\":5,\"hull_bytes\":1572882,\"errors\":0}\n",
        c3.stdout,
    );
    const p3 = try cp.parseCheckJson(gpa, c3.stdout);
    defer p3.deinit();
    try std.testing.expect(p3.value.ok);
    try std.testing.expectEqual(@as(u64, 1572882), p3.value.hull_bytes);

    // Case 4: Broken semicolon fixture -> exit 1, E_SYNTAX_SEMICOLON
    try writeFixture("bad_semicolon.hull", "hull Bad { x: i32; }");
    const c4 = try root.runCapture(gpa, &.{ exec_path, CHECK_DIR ++ "/bad_semicolon.hull" });
    defer gpa.free(c4.stdout);
    try std.testing.expectEqual(@as(u8, 1), c4.exit_code);
    const p4 = try cp.parseCheckJson(gpa, c4.stdout);
    defer p4.deinit();
    try std.testing.expect(!p4.value.ok);
    try std.testing.expectEqual(@as(u64, 1), p4.value.errors);
    try std.testing.expectEqual(@as(?u64, 17), p4.value.first_err_byte);
    try std.testing.expectEqualStrings("E_SYNTAX_SEMICOLON", p4.value.code.?);

    // Case 5: Unclosed brace fixture -> exit 1, E_SYNTAX_UNCLOSED
    try writeFixture("bad_unclosed.hull", "hull Bad { x: i32");
    const c5 = try root.runCapture(gpa, &.{ exec_path, CHECK_DIR ++ "/bad_unclosed.hull" });
    defer gpa.free(c5.stdout);
    try std.testing.expectEqual(@as(u8, 1), c5.exit_code);
    const p5 = try cp.parseCheckJson(gpa, c5.stdout);
    defer p5.deinit();
    try std.testing.expect(!p5.value.ok);
    try std.testing.expectEqual(@as(u64, 1), p5.value.errors);
    try std.testing.expectEqual(@as(?u64, 9), p5.value.first_err_byte);
    try std.testing.expectEqualStrings("E_SYNTAX_UNCLOSED", p5.value.code.?);

    // Extra edge cases: delimiter mismatch, unmatched close, strings/comments with `;`/`{`, empty file
    try writeFixture("bad_mismatch.hull", "hull Bad { x: i32 )");
    const c_mis = try root.runCapture(gpa, &.{ exec_path, CHECK_DIR ++ "/bad_mismatch.hull" });
    defer gpa.free(c_mis.stdout);
    try std.testing.expectEqual(@as(u8, 1), c_mis.exit_code);
    const p_mis = try cp.parseCheckJson(gpa, c_mis.stdout);
    defer p_mis.deinit();
    try std.testing.expectEqualStrings("E_SYNTAX_MISMATCH", p_mis.value.code.?);

    try writeFixture("bad_unmatched.hull", "hull Bad { x: i32 } }");
    const c_unm = try root.runCapture(gpa, &.{ exec_path, CHECK_DIR ++ "/bad_unmatched.hull" });
    defer gpa.free(c_unm.stdout);
    try std.testing.expectEqual(@as(u8, 1), c_unm.exit_code);
    const p_unm = try cp.parseCheckJson(gpa, c_unm.stdout);
    defer p_unm.deinit();
    try std.testing.expectEqualStrings("E_SYNTAX_UNMATCHED_CLOSE", p_unm.value.code.?);

    try writeFixture("ok_strings_comments.hull",
        \\// semicolon; and unclosed { ( [ in comment are ignored
        \\hull Ok { x: i32 }
        \\action noop(s: mut Ok) effects pure {
        \\  let msg = "semi; { ( [ inside string are ignored"
        \\  s.x += 1
        \\}
    );
    const c_str = try root.runCapture(gpa, &.{ exec_path, CHECK_DIR ++ "/ok_strings_comments.hull" });
    defer gpa.free(c_str.stdout);
    try std.testing.expectEqual(@as(u8, 0), c_str.exit_code);
    const p_str = try cp.parseCheckJson(gpa, c_str.stdout);
    defer p_str.deinit();
    try std.testing.expect(p_str.value.ok);
    try std.testing.expectEqual(@as(u64, 0), p_str.value.errors);

    try writeFixture("empty.hull", "");
    const c_emp = try root.runCapture(gpa, &.{ exec_path, CHECK_DIR ++ "/empty.hull" });
    defer gpa.free(c_emp.stdout);
    try std.testing.expectEqual(@as(u8, 0), c_emp.exit_code);
    try std.testing.expectEqualStrings(
        "{\"ok\":true,\"tokens\":0,\"tables\":0,\"columns\":0,\"actions\":0,\"hull_bytes\":0,\"errors\":0}\n",
        c_emp.stdout,
    );

    // Forced stack-spill binary must produce byte-exact identical output & exit codes
    const cli_stk = try cp.compileNativeCheckCliMachO(gpa, cp.DEFAULT_CLI_IN_BUF, cp.DEFAULT_CLI_OUT_BUF, true);
    defer gpa.free(cli_stk);
    const stk_path = try writeAndSign(gpa, CHECK_DIR, "slab-arm64-check-stk", cli_stk);
    defer gpa.free(stk_path);

    const c3_stk = try root.runCapture(gpa, &.{ stk_path, "tests/fixtures/gpu_compute_flow.hull" });
    defer gpa.free(c3_stk.stdout);
    try std.testing.expectEqual(@as(u8, 0), c3_stk.exit_code);
    try std.testing.expectEqualSlices(u8, c3.stdout, c3_stk.stdout);

    const c4_stk = try root.runCapture(gpa, &.{ stk_path, CHECK_DIR ++ "/bad_semicolon.hull" });
    defer gpa.free(c4_stk.stdout);
    try std.testing.expectEqual(@as(u8, 1), c4_stk.exit_code);
    try std.testing.expectEqualSlices(u8, c4.stdout, c4_stk.stdout);

    std.debug.print(
        "\n[M77 Standalone ARM64 Check CLI] raw={d} B | signed={d} B | otool -L=\"{s}\" (0 dylibs)" ++
            "\n[M77 Case 1] exit=0 | {s}" ++
            "[M77 Case 2] exit=0 | {s}" ++
            "[M77 Case 3] exit=0 | {s}" ++
            "[M77 Case 4] exit=1 | {s}" ++
            "[M77 Case 5] exit=1 | {s}",
        .{ cli_bin_a.len, signed_stat.size, trimmed_otool, c1.stdout, c2.stdout, c3.stdout, c4.stdout, c5.stdout },
    );
}

test "M77 live Apple Silicon: 5,000-iter CNTVCT_EL0 check benchmark + 20 cold CLI runs on gpu_compute_flow.hull" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();
    const iters: u64 = 5_000;

    const flow_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/gpu_compute_flow.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(flow_src);

    // 1. 5,000-iteration in-process CNTVCT_EL0 verification benchmark on gpu_compute_flow.hull
    const bench_bin = try cp.compileNativeCheckBenchMachO(gpa, flow_src, iters, false);
    defer gpa.free(bench_bin);
    const bench_out = try root.writeSignAndRun(gpa, CHECK_DIR, "slab_check_flow_5k", bench_bin);
    defer gpa.free(bench_out);
    const bench = try lp.parseBenchStdout(bench_out);
    const expected_json = "{\"ok\":true,\"tokens\":1936,\"tables\":3,\"columns\":14,\"actions\":5,\"hull_bytes\":1572882,\"errors\":0}\n";
    try std.testing.expectEqual(@as(i64, @intCast(expected_json.len)), bench.token_count);
    try std.testing.expect(bench.elapsed_ns > 0);
    const m = cp.computeCheckThroughput(flow_src.len, iters, bench.elapsed_ns);

    // 2. 20 cold CLI subprocess invocations of `./slab-arm64-check tests/fixtures/gpu_compute_flow.hull`
    const cli_bin = try cp.compileNativeCheckCliMachO(gpa, cp.DEFAULT_CLI_IN_BUF, cp.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_bin);
    const exec_path = try writeAndSign(gpa, CHECK_DIR, "slab-arm64-check", cli_bin);
    defer gpa.free(exec_path);

    const n_cold: usize = 20;
    var cold_ns: [n_cold]i128 = undefined;
    for (0..n_cold) |i| {
        const t0 = std.Io.Clock.now(.awake, std.testing.io);
        const r = try root.runCapture(gpa, &.{ exec_path, "tests/fixtures/gpu_compute_flow.hull" });
        cold_ns[i] = t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds;
        defer gpa.free(r.stdout);
        try std.testing.expectEqual(@as(u8, 0), r.exit_code);
        try std.testing.expectEqualStrings(expected_json, r.stdout);
    }
    std.mem.sort(i128, &cold_ns, {}, std.sort.asc(i128));
    var cold_sum: i128 = 0;
    for (cold_ns) |v| cold_sum += v;
    const cold_p50_ms: f64 = @as(f64, @floatFromInt(cold_ns[n_cold / 2])) / 1_000_000.0;
    const cold_mean_ms: f64 = (@as(f64, @floatFromInt(cold_sum)) / @as(f64, n_cold)) / 1_000_000.0;
    const cold_min_ms: f64 = @as(f64, @floatFromInt(cold_ns[0])) / 1_000_000.0;
    const cold_max_ms: f64 = @as(f64, @floatFromInt(cold_ns[n_cold - 1])) / 1_000_000.0;

    // 3. 100-iteration Arena compile latency (Slab Core static verifier -> ARM64 Mach-O CLI)
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const n_compiles: usize = 100;
    var comp_ns: [n_compiles]i128 = undefined;
    for (0..n_compiles) |si| {
        _ = arena.reset(.retain_capacity);
        const ct0 = std.Io.Clock.now(.awake, std.testing.io);
        const b = try cp.compileNativeCheckCliMachO(arena.allocator(), cp.DEFAULT_CLI_IN_BUF, cp.DEFAULT_CLI_OUT_BUF, false);
        comp_ns[si] = ct0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds;
        std.mem.doNotOptimizeAway(b.ptr);
    }
    std.mem.sort(i128, &comp_ns, {}, std.sort.asc(i128));
    var comp_sum: i128 = 0;
    for (comp_ns) |s| comp_sum += s;
    const comp_p50_us: f64 = @as(f64, @floatFromInt(comp_ns[n_compiles / 2])) / 1000.0;
    const comp_mean_us: f64 = (@as(f64, @floatFromInt(comp_sum)) / @as(f64, n_compiles)) / 1000.0;
    const comp_min_us: f64 = @as(f64, @floatFromInt(comp_ns[0])) / 1000.0;

    std.debug.print(
        "\n[M77 5k CNTVCT_EL0 Check] gpu_compute_flow.hull ({d} B, bench Mach-O {d} B): {d:.3} ms | {d:.3} us/check | {d:.0} files/s | {d:.2} MB/s" ++
            "\n[M77 Cold CLI 20x] gpu_compute_flow.hull (CLI Mach-O {d} B): p50={d:.3} ms | mean={d:.3} ms | min={d:.3} ms | max={d:.3} ms" ++
            "\n[M77 Compile 100x Arena] p50={d:.2} us | mean={d:.2} us | min={d:.2} us\n",
        .{
            flow_src.len,
            bench_bin.len,
            @as(f64, @floatFromInt(bench.elapsed_ns)) / 1_000_000.0,
            m.us_per_check,
            m.files_per_sec,
            m.mb_per_sec,
            cli_bin.len,
            cold_p50_ms,
            cold_mean_ms,
            cold_min_ms,
            cold_max_ms,
            comp_p50_us,
            comp_mean_us,
            comp_min_us,
        },
    );
}
