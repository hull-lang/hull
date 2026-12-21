//! Live Apple Silicon ARM64 Mach-O tests for M82:
//! Direct Zero-Dylib Apple Silicon ARM64 CLI Binary Directly Emitting Valid WebAssembly 2.0
//! Modules (`./slab-arm64-wasm <file.hull>`) compiled straight from Pure Layer 1 Slab Core
//! (zero LLVM, zero C compiler, zero linker, zero `.dylib`), validated & executed live in V8/Node.

const std = @import("std");
const root = @import("root.zig");
const wp = @import("core_wasm_proof.zig");
const lp = @import("core_lexer_proof.zig");

const WASM_DIR = ".hull/arm64-wasm-proof";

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

fn writeWasmAndVerifyNode(
    gpa: std.mem.Allocator,
    wasm_filename: []const u8,
    wasm_bytes: []const u8,
    verify_script: []const u8,
) ![]u8 {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, WASM_DIR);
    var dir = try cwd.openDir(std.testing.io, WASM_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = wasm_filename, .data = wasm_bytes });

    const run = try root.runCapture(gpa, &.{ "node", "--input-type=module", "-e", verify_script });
    errdefer gpa.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    return run.stdout;
}

fn writeFixture(sub_path: []const u8, data: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, WASM_DIR);
    var dir = try cwd.openDir(std.testing.io, WASM_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = sub_path, .data = data });
}

test "M82 live Apple Silicon: ONE zero-dylib ARM64 CLI (slab-arm64-wasm) emitting live V8-validated Wasm 2.0 modules" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    // 1. Compile ONE standalone zero-dylib ARM64 Mach-O CLI binary deterministically
    const cli_bin_a = try wp.compileNativeWasmCliMachO(gpa, wp.DEFAULT_CLI_IN_BUF, wp.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_bin_a);
    const cli_bin_b = try wp.compileNativeWasmCliMachO(gpa, wp.DEFAULT_CLI_IN_BUF, wp.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_bin_b);
    try std.testing.expectEqualSlices(u8, cli_bin_a, cli_bin_b);

    // Compact raw Mach-O (16,400-32,784 B) with ZERO embedded .hull source or libSystem
    try std.testing.expect(cli_bin_a.len >= 16_400 and cli_bin_a.len <= 32_784);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "Counter") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "ControlsState") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "Particles") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "FlowHud") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "libSystem") == null);

    const exec_path = try writeAndSign(gpa, WASM_DIR, "slab-arm64-wasm", cli_bin_a);
    defer gpa.free(exec_path);
    const signed_stat = try cwd.statFile(std.testing.io, WASM_DIR ++ "/slab-arm64-wasm", .{});

    // Prove ZERO dynamic library dependencies via `otool -L`
    const otool_l = try root.runCapture(gpa, &.{ "otool", "-L", WASM_DIR ++ "/slab-arm64-wasm" });
    defer gpa.free(otool_l.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_l.exit_code);
    const trimmed_otool = std.mem.trimEnd(u8, otool_l.stdout, "\r\n");
    try std.testing.expectEqualStrings(WASM_DIR ++ "/slab-arm64-wasm:", trimmed_otool);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, ".dylib") == null);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, "libSystem") == null);

    // CLI runtime error codes: missing arg -> exit 2, missing file -> exit 3
    const r_noarg = try root.runCapture(gpa, &.{exec_path});
    defer gpa.free(r_noarg.stdout);
    try std.testing.expectEqual(@as(u8, 2), r_noarg.exit_code);
    const r_nofile = try root.runCapture(gpa, &.{ exec_path, "/nonexistent/m82_missing.hull" });
    defer gpa.free(r_nofile.stdout);
    try std.testing.expectEqual(@as(u8, 3), r_nofile.exit_code);

    // 2. Invocation 1: `./slab-arm64-wasm tests/fixtures/counter.hull` -> counter.wasm
    const t1 = std.Io.Clock.now(.awake, std.testing.io);
    const w1 = try root.runCapture(gpa, &.{ exec_path, "tests/fixtures/counter.hull" });
    const ms1: f64 = @as(f64, @floatFromInt(t1.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(w1.stdout);
    try std.testing.expectEqual(@as(u8, 0), w1.exit_code);
    try std.testing.expect(w1.stdout.len >= 8);
    try std.testing.expectEqualSlices(u8, "\x00asm\x01\x00\x00\x00", w1.stdout[0..8]);

    const counter_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/counter.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(counter_src);
    const chk1 = try wp.buildWasmStage0VerifyNodeScript(gpa, counter_src, WASM_DIR ++ "/counter.wasm");
    defer gpa.free(chk1.script);
    try std.testing.expectEqual(@as(usize, 1), chk1.table_count);
    try std.testing.expectEqual(@as(usize, 2), chk1.column_count);
    try std.testing.expectEqual(@as(usize, 2), chk1.action_count);
    try std.testing.expectEqual(@as(usize, 8), chk1.expected_hull_bytes);
    try std.testing.expectEqual(@as(usize, 1), chk1.expected_pages);
    const node1 = try writeWasmAndVerifyNode(gpa, "counter.wasm", w1.stdout, chk1.script);
    defer gpa.free(node1);
    try std.testing.expect(std.mem.indexOf(u8, node1, "\"validated\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, node1, "\"tables\":1,\"columns\":2,\"actions\":2,\"slabBytes\":8,\"memBytes\":65536,\"pages\":1") != null);

    // 3. Invocation 2: `./slab-arm64-wasm tests/fixtures/gpu_chart.hull` -> gpu_chart.wasm
    const t2 = std.Io.Clock.now(.awake, std.testing.io);
    const w2 = try root.runCapture(gpa, &.{ exec_path, "tests/fixtures/gpu_chart.hull" });
    const ms2: f64 = @as(f64, @floatFromInt(t2.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(w2.stdout);
    try std.testing.expectEqual(@as(u8, 0), w2.exit_code);
    try std.testing.expectEqualSlices(u8, "\x00asm\x01\x00\x00\x00", w2.stdout[0..8]);

    const chart_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/gpu_chart.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(chart_src);
    const chk2 = try wp.buildWasmStage0VerifyNodeScript(gpa, chart_src, WASM_DIR ++ "/gpu_chart.wasm");
    defer gpa.free(chk2.script);
    try std.testing.expectEqual(@as(usize, 1), chk2.table_count);
    try std.testing.expectEqual(@as(usize, 2), chk2.column_count);
    try std.testing.expectEqual(@as(usize, 1), chk2.action_count);
    try std.testing.expectEqual(@as(usize, 524288), chk2.expected_hull_bytes);
    try std.testing.expectEqual(@as(usize, 8), chk2.expected_pages);
    const node2 = try writeWasmAndVerifyNode(gpa, "gpu_chart.wasm", w2.stdout, chk2.script);
    defer gpa.free(node2);
    try std.testing.expect(std.mem.indexOf(u8, node2, "\"validated\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, node2, "\"tables\":1,\"columns\":2,\"actions\":1,\"slabBytes\":524288,\"memBytes\":524288,\"pages\":8") != null);

    // 4. Invocation 3: `./slab-arm64-wasm tests/fixtures/gpu_compute_flow.hull` -> flow.wasm
    const t3 = std.Io.Clock.now(.awake, std.testing.io);
    const w3 = try root.runCapture(gpa, &.{ exec_path, "tests/fixtures/gpu_compute_flow.hull" });
    const ms3: f64 = @as(f64, @floatFromInt(t3.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(w3.stdout);
    try std.testing.expectEqual(@as(u8, 0), w3.exit_code);
    try std.testing.expectEqualSlices(u8, "\x00asm\x01\x00\x00\x00", w3.stdout[0..8]);

    const flow_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/gpu_compute_flow.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(flow_src);
    const chk3 = try wp.buildWasmStage0VerifyNodeScript(gpa, flow_src, WASM_DIR ++ "/flow.wasm");
    defer gpa.free(chk3.script);
    try std.testing.expectEqual(@as(usize, 3), chk3.table_count);
    try std.testing.expectEqual(@as(usize, 14), chk3.column_count);
    try std.testing.expectEqual(@as(usize, 5), chk3.action_count);
    try std.testing.expectEqual(@as(usize, 1572882), chk3.expected_hull_bytes);
    try std.testing.expectEqual(@as(usize, 25), chk3.expected_pages);
    const node3 = try writeWasmAndVerifyNode(gpa, "flow.wasm", w3.stdout, chk3.script);
    defer gpa.free(node3);
    try std.testing.expect(std.mem.indexOf(u8, node3, "\"validated\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, node3, "\"tables\":3,\"columns\":14,\"actions\":5,\"slabBytes\":1572882,\"memBytes\":1638400,\"pages\":25") != null);

    // 5. Edge cases: empty file (0 tables -> min 1 memory page) & SLEB128/ULEB128 boundary capacities
    try writeFixture("empty.hull", "");
    const w_emp = try root.runCapture(gpa, &.{ exec_path, WASM_DIR ++ "/empty.hull" });
    defer gpa.free(w_emp.stdout);
    try std.testing.expectEqual(@as(u8, 0), w_emp.exit_code);
    const chk_emp = try wp.buildWasmStage0VerifyNodeScript(gpa, "", WASM_DIR ++ "/empty.wasm");
    defer gpa.free(chk_emp.script);
    const node_emp = try writeWasmAndVerifyNode(gpa, "empty.wasm", w_emp.stdout, chk_emp.script);
    defer gpa.free(node_emp);
    try std.testing.expect(std.mem.indexOf(u8, node_emp, "\"tables\":0,\"columns\":0,\"actions\":0,\"slabBytes\":0,\"memBytes\":65536,\"pages\":1") != null);

    const leb_src =
        \\hull Cap63[63] { a: u8, b: i16 }
        \\hull Cap64[64] { a: f64, b: u64 }
        \\hull Cap127[127] { a: i8 }
        \\hull Cap128[128] { a: u16, b: i64 }
        \\hull Cap16384[16384] { x: f32 }
        \\action tick(c: mut Cap63) effects pure { c.a += 1 }
    ;
    try writeFixture("leb_edges.hull", leb_src);
    const w_leb = try root.runCapture(gpa, &.{ exec_path, WASM_DIR ++ "/leb_edges.hull" });
    defer gpa.free(w_leb.stdout);
    try std.testing.expectEqual(@as(u8, 0), w_leb.exit_code);
    const chk_leb = try wp.buildWasmStage0VerifyNodeScript(gpa, leb_src, WASM_DIR ++ "/leb_edges.wasm");
    defer gpa.free(chk_leb.script);
    const node_leb = try writeWasmAndVerifyNode(gpa, "leb_edges.wasm", w_leb.stdout, chk_leb.script);
    defer gpa.free(node_leb);
    try std.testing.expect(std.mem.indexOf(u8, node_leb, "\"validated\":true") != null);

    // 6. Forced FP/SP stack-spill CLI binary must emit byte-for-byte identical .wasm binaries
    const cli_stk = try wp.compileNativeWasmCliMachO(gpa, wp.DEFAULT_CLI_IN_BUF, wp.DEFAULT_CLI_OUT_BUF, true);
    defer gpa.free(cli_stk);
    const stk_path = try writeAndSign(gpa, WASM_DIR, "slab-arm64-wasm-stk", cli_stk);
    defer gpa.free(stk_path);

    const w1_stk = try root.runCapture(gpa, &.{ stk_path, "tests/fixtures/counter.hull" });
    defer gpa.free(w1_stk.stdout);
    try std.testing.expectEqual(@as(u8, 0), w1_stk.exit_code);
    try std.testing.expectEqualSlices(u8, w1.stdout, w1_stk.stdout);

    const w2_stk = try root.runCapture(gpa, &.{ stk_path, "tests/fixtures/gpu_chart.hull" });
    defer gpa.free(w2_stk.stdout);
    try std.testing.expectEqual(@as(u8, 0), w2_stk.exit_code);
    try std.testing.expectEqualSlices(u8, w2.stdout, w2_stk.stdout);

    const w3_stk = try root.runCapture(gpa, &.{ stk_path, "tests/fixtures/gpu_compute_flow.hull" });
    defer gpa.free(w3_stk.stdout);
    try std.testing.expectEqual(@as(u8, 0), w3_stk.exit_code);
    try std.testing.expectEqualSlices(u8, w3.stdout, w3_stk.stdout);

    std.debug.print(
        "\n[M82 Standalone ARM64 Wasm CLI] raw={d} B | signed={d} B | otool -L=\"{s}\" (0 dylibs)" ++
            "\n[M82 1/3 counter.wasm] {d} B .hull -> {d} B .wasm | cold={d:.2} ms | {s}" ++
            "[M82 2/3 gpu_chart.wasm] {d} B .hull -> {d} B .wasm | cold={d:.2} ms | {s}" ++
            "[M82 3/3 flow.wasm]    {d} B .hull -> {d} B .wasm | cold={d:.2} ms | {s}",
        .{
            cli_bin_a.len,
            signed_stat.size,
            trimmed_otool,
            counter_src.len,
            w1.stdout.len,
            ms1,
            node1,
            chart_src.len,
            w2.stdout.len,
            ms2,
            node2,
            flow_src.len,
            w3.stdout.len,
            ms3,
            node3,
        },
    );
}

test "M82 live Apple Silicon: 5,000-iter CNTVCT_EL0 .hull -> .wasm benchmark on gpu_compute_flow.hull" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();
    const iters: u64 = 5_000;

    const flow_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/gpu_compute_flow.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(flow_src);

    const bench_bin = try wp.compileNativeWasmBenchMachO(gpa, flow_src, iters, false);
    defer gpa.free(bench_bin);
    const bench_out = try root.writeSignAndRun(gpa, WASM_DIR, "slab_wasm_flow_5k", bench_bin);
    defer gpa.free(bench_out);
    const bench = try lp.parseBenchStdout(bench_out);
    try std.testing.expect(bench.token_count >= 200 and bench.token_count <= 2048);
    try std.testing.expect(bench.elapsed_ns > 0);
    const m = wp.computeWasmThroughput(flow_src.len, @intCast(bench.token_count), iters, bench.elapsed_ns);

    std.debug.print(
        "\n[M82 5k CNTVCT_EL0 .hull->.wasm] gpu_compute_flow.hull ({d} B -> {d} B .wasm, bench Mach-O {d} B): {d:.3} ms | {d:.3} us/compile | {d:.0} files/s | {d:.2} MB/s\n",
        .{
            flow_src.len,
            bench.token_count,
            bench_bin.len,
            @as(f64, @floatFromInt(bench.elapsed_ns)) / 1_000_000.0,
            m.us_per_compile,
            m.files_per_sec,
            m.mb_per_sec,
        },
    );
}
