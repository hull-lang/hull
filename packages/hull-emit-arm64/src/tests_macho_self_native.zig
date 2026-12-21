//! Live Apple Silicon ARM64 Mach-O tests for M85:
//! Native-to-Native Zero-Dylib Apple Silicon ARM64 Compiler (`./slab-arm64-macho <file.hull>`):
//! Pure Slab Core binary directly emitting executable 16,400-byte Apple Silicon ARM64 Mach-O
//! binaries (zero Zig, zero LLVM, zero C compiler, zero libc, zero linker, zero `.dylib`),
//! codesigned and executed LIVE on Apple M4 Max.

const std = @import("std");
const root = @import("root.zig");
const macho = @import("macho_enc.zig");
const mp = @import("core_macho_proof.zig");
const lp = @import("core_lexer_proof.zig");

const MACHO_DIR = ".hull/arm64-self-proof";

fn writeFile(sub_path: []const u8, data: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, MACHO_DIR);
    var dir = try cwd.openDir(std.testing.io, MACHO_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = sub_path, .data = data });
}

fn writeAndSign(gpa: std.mem.Allocator, bin_name: []const u8, macho_bytes: []const u8) ![]u8 {
    try writeFile(bin_name, macho_bytes);
    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ MACHO_DIR, bin_name });
    defer gpa.free(full_path);

    const ch = try root.runCapture(gpa, &.{ "chmod", "+x", full_path });
    defer gpa.free(ch.stdout);
    try std.testing.expectEqual(@as(u8, 0), ch.exit_code);

    const cs = try root.runCapture(gpa, &.{ "codesign", "-f", "-s", "-", full_path });
    defer gpa.free(cs.stdout);
    try std.testing.expectEqual(@as(u8, 0), cs.exit_code);

    return std.fmt.allocPrint(gpa, "./{s}", .{full_path});
}

fn verifyZeroDylibOtool(gpa: std.mem.Allocator, rel_path: []const u8) ![]u8 {
    const otool = try root.runCapture(gpa, &.{ "otool", "-L", rel_path });
    errdefer gpa.free(otool.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool.exit_code);
    const expected_line = try std.fmt.allocPrint(gpa, "{s}:", .{rel_path});
    defer gpa.free(expected_line);
    const trimmed = std.mem.trimEnd(u8, otool.stdout, "\r\n");
    try std.testing.expectEqualStrings(expected_line, trimmed);
    try std.testing.expect(std.mem.indexOf(u8, otool.stdout, ".dylib") == null);
    try std.testing.expect(std.mem.indexOf(u8, otool.stdout, "libSystem") == null);
    return otool.stdout;
}

const ChildProofResult = struct {
    macho_bytes: []u8,
    text_bytes: u64,
    text_insts: u64,
    signed_bytes: u64,
    compile_ms: f64,
};

fn compileSignAndRunChild(
    gpa: std.mem.Allocator,
    compiler_exec: []const u8,
    src_name: []const u8,
    src_text: []const u8,
    child_bin_name: []const u8,
    expected_stdout: []const u8,
) !ChildProofResult {
    try writeFile(src_name, src_text);
    const src_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ MACHO_DIR, src_name });
    defer gpa.free(src_path);

    const t0 = std.Io.Clock.now(.awake, std.testing.io);
    const emitted = try root.runCapture(gpa, &.{ compiler_exec, src_path });
    const compile_ms: f64 = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    errdefer gpa.free(emitted.stdout);
    try std.testing.expectEqual(@as(u8, 0), emitted.exit_code);
    try std.testing.expectEqual(@as(usize, mp.CHILD_MACHO_SIZE), emitted.stdout.len);

    // Structural Mach-O proof + byte-for-byte parity against reference macho_enc
    const hdr = try mp.inspectMachO(emitted.stdout);
    try std.testing.expectEqual(macho.MH_MAGIC_64, hdr.magic);
    try std.testing.expectEqual(macho.CPU_TYPE_ARM64, hdr.cputype);
    try std.testing.expectEqual(macho.MH_EXECUTE, hdr.filetype);
    try std.testing.expectEqual(@as(u32, 8), hdr.ncmds);
    try std.testing.expectEqual(@as(u32, 480), hdr.sizeofcmds);
    try std.testing.expectEqual(@as(u32, macho.TEXT_FILE_OFFSET), hdr.text_offset);
    try std.testing.expectEqual(@as(u64, macho.TEXT_FILE_OFFSET), hdr.entry_off);
    try std.testing.expectEqual(@as(u32, 0), hdr.dylib_cmds);
    try std.testing.expect(hdr.text_size > 124 and (hdr.text_size & 3) == 0);

    const ref_macho = try macho.emitMachOExecutable(
        gpa,
        emitted.stdout[macho.TEXT_FILE_OFFSET..][0..@intCast(hdr.text_size)],
        &.{},
        0,
    );
    defer gpa.free(ref_macho);
    try std.testing.expectEqualSlices(u8, ref_macho, emitted.stdout);

    // Sign child binary emitted by slab-arm64-macho, prove otool -L = 0 .dylib, execute LIVE
    const child_exec = try writeAndSign(gpa, child_bin_name, emitted.stdout);
    defer gpa.free(child_exec);
    const child_rel = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ MACHO_DIR, child_bin_name });
    defer gpa.free(child_rel);
    const child_stat = try std.Io.Dir.cwd().statFile(std.testing.io, child_rel, .{});

    const child_otool = try verifyZeroDylibOtool(gpa, child_rel);
    defer gpa.free(child_otool);

    const run = try root.runCapture(gpa, &.{child_exec});
    defer gpa.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    try std.testing.expectEqualStrings(expected_stdout, run.stdout);

    return .{
        .macho_bytes = emitted.stdout,
        .text_bytes = hdr.text_size,
        .text_insts = hdr.text_instructions,
        .signed_bytes = child_stat.size,
        .compile_ms = compile_ms,
    };
}

test "M85 live Apple Silicon: zero-dylib slab-arm64-macho emitting live zero-dylib ARM64 Mach-O child binaries" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    // 1. Compile ONE standalone zero-dylib ARM64 Mach-O compiler deterministically
    const cli_a = try mp.compileNativeMachoCliMachO(gpa, mp.DEFAULT_CLI_IN_BUF, mp.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_a);
    const cli_b = try mp.compileNativeMachoCliMachO(gpa, mp.DEFAULT_CLI_IN_BUF, mp.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_b);
    try std.testing.expectEqualSlices(u8, cli_a, cli_b);

    try std.testing.expect(cli_a.len >= 16_400 and cli_a.len <= 32_784);
    try std.testing.expect(std.mem.indexOf(u8, cli_a, "1071") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_a, "832040") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_a, "5050") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_a, "libSystem") == null);

    const parent_hdr = try mp.inspectMachO(cli_a);
    try std.testing.expectEqual(@as(u32, 8), parent_hdr.ncmds);
    try std.testing.expectEqual(@as(u32, 0), parent_hdr.dylib_cmds);

    const exec_path = try writeAndSign(gpa, "slab-arm64-macho", cli_a);
    defer gpa.free(exec_path);
    const parent_stat = try cwd.statFile(std.testing.io, MACHO_DIR ++ "/slab-arm64-macho", .{});
    const parent_otool = try verifyZeroDylibOtool(gpa, MACHO_DIR ++ "/slab-arm64-macho");
    defer gpa.free(parent_otool);

    // CLI error codes: missing arg -> exit 2, missing file -> exit 3
    const r_noarg = try root.runCapture(gpa, &.{exec_path});
    defer gpa.free(r_noarg.stdout);
    try std.testing.expectEqual(@as(u8, 2), r_noarg.exit_code);
    const r_nofile = try root.runCapture(gpa, &.{ exec_path, "/nonexistent/m85_missing.hull" });
    defer gpa.free(r_nofile.stdout);
    try std.testing.expectEqual(@as(u8, 3), r_nofile.exit_code);

    // 2. Native-to-Native compilation & LIVE Apple M4 Max execution of 3 core programs + edge suite
    const c_sum = try compileSignAndRunChild(gpa, exec_path, "sum_100.hull", mp.SUM_100_SOURCE, "child_sum_100", "5050\n");
    defer gpa.free(c_sum.macho_bytes);

    const c_fib = try compileSignAndRunChild(gpa, exec_path, "fib_30.hull", mp.FIB_30_SOURCE, "child_fib_30", "832040\n");
    defer gpa.free(c_fib.macho_bytes);

    const c_gcd = try compileSignAndRunChild(gpa, exec_path, "gcd_branch.hull", mp.GCD_BRANCH_SOURCE, "child_gcd_branch", "21\n");
    defer gpa.free(c_gcd.macho_bytes);

    const c_edge = try compileSignAndRunChild(gpa, exec_path, "expr_edge.hull", mp.EXPR_EDGE_SOURCE, "child_expr_edge", "-100078\n");
    defer gpa.free(c_edge.macho_bytes);

    // 3. Forced FP/SP stack-spill parent must emit byte-for-byte identical 16,400 B child Mach-Os
    const cli_stk = try mp.compileNativeMachoCliMachO(gpa, mp.DEFAULT_CLI_IN_BUF, mp.DEFAULT_CLI_OUT_BUF, true);
    defer gpa.free(cli_stk);
    const stk_exec = try writeAndSign(gpa, "slab-arm64-macho-stk", cli_stk);
    defer gpa.free(stk_exec);

    const s_sum = try root.runCapture(gpa, &.{ stk_exec, MACHO_DIR ++ "/sum_100.hull" });
    defer gpa.free(s_sum.stdout);
    try std.testing.expectEqual(@as(u8, 0), s_sum.exit_code);
    try std.testing.expectEqualSlices(u8, c_sum.macho_bytes, s_sum.stdout);

    const s_fib = try root.runCapture(gpa, &.{ stk_exec, MACHO_DIR ++ "/fib_30.hull" });
    defer gpa.free(s_fib.stdout);
    try std.testing.expectEqual(@as(u8, 0), s_fib.exit_code);
    try std.testing.expectEqualSlices(u8, c_fib.macho_bytes, s_fib.stdout);

    const s_gcd = try root.runCapture(gpa, &.{ stk_exec, MACHO_DIR ++ "/gcd_branch.hull" });
    defer gpa.free(s_gcd.stdout);
    try std.testing.expectEqual(@as(u8, 0), s_gcd.exit_code);
    try std.testing.expectEqualSlices(u8, c_gcd.macho_bytes, s_gcd.stdout);

    std.debug.print(
        "\n[M85 Parent slab-arm64-macho] raw={d} B | signed={d} B | __text={d} B ({d} insts) | otool -L=\"{s}\" (0 dylibs)" ++
            "\n[M85 Child 1/4 sum_100]    raw={d} B | signed={d} B | __text={d} B ({d} insts) | 0 dylibs | cold={d:.2} ms | stdout=5050" ++
            "\n[M85 Child 2/4 fib_30]     raw={d} B | signed={d} B | __text={d} B ({d} insts) | 0 dylibs | cold={d:.2} ms | stdout=832040" ++
            "\n[M85 Child 3/4 gcd_branch] raw={d} B | signed={d} B | __text={d} B ({d} insts) | 0 dylibs | cold={d:.2} ms | stdout=21" ++
            "\n[M85 Child 4/4 expr_edge]  raw={d} B | signed={d} B | __text={d} B ({d} insts) | 0 dylibs | cold={d:.2} ms | stdout=-100078\n",
        .{
            cli_a.len,                 parent_stat.size,        parent_hdr.text_size, parent_hdr.text_instructions,
            std.mem.trimEnd(u8, parent_otool, "\r\n"),
            c_sum.macho_bytes.len,     c_sum.signed_bytes,      c_sum.text_bytes,     c_sum.text_insts,     c_sum.compile_ms,
            c_fib.macho_bytes.len,     c_fib.signed_bytes,      c_fib.text_bytes,     c_fib.text_insts,     c_fib.compile_ms,
            c_gcd.macho_bytes.len,     c_gcd.signed_bytes,      c_gcd.text_bytes,     c_gcd.text_insts,     c_gcd.compile_ms,
            c_edge.macho_bytes.len,    c_edge.signed_bytes,     c_edge.text_bytes,    c_edge.text_insts,    c_edge.compile_ms,
        },
    );
}

test "M85 live Apple Silicon: 5,000-iter CNTVCT_EL0 & 20x cold CLI fib_30 -> 16,400 B ARM64 Mach-O benchmark" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const iters: u64 = 5_000;

    const bench_bin = try mp.compileNativeMachoBenchMachO(gpa, mp.FIB_30_SOURCE, iters, false);
    defer gpa.free(bench_bin);
    const bench_hdr = try mp.inspectMachO(bench_bin);
    const bench_out = try root.writeSignAndRun(gpa, MACHO_DIR, "slab_macho_fib30_5k", bench_bin);
    defer gpa.free(bench_out);
    const bench = try lp.parseBenchStdout(bench_out);
    try std.testing.expectEqual(@as(i64, mp.CHILD_MACHO_SIZE), bench.token_count);
    try std.testing.expect(bench.elapsed_ns > 0);
    const m = mp.computeSelfCompileThroughput(mp.FIB_30_SOURCE.len, @intCast(bench.token_count), iters, bench.elapsed_ns);

    // 20x cold CLI subprocess compilations of fib_30.hull
    const cli_bin = try mp.compileNativeMachoCliMachO(gpa, mp.DEFAULT_CLI_IN_BUF, mp.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_bin);
    const exec_path = try writeAndSign(gpa, "slab-arm64-macho", cli_bin);
    defer gpa.free(exec_path);
    try writeFile("fib_30.hull", mp.FIB_30_SOURCE);

    var cold_ns: [20]u64 = undefined;
    for (0..20) |i| {
        const t0 = std.Io.Clock.now(.awake, std.testing.io);
        const res = try root.runCapture(gpa, &.{ exec_path, MACHO_DIR ++ "/fib_30.hull" });
        cold_ns[i] = @intCast(t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds);
        defer gpa.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqual(@as(usize, mp.CHILD_MACHO_SIZE), res.stdout.len);
    }
    std.mem.sort(u64, &cold_ns, {}, std.sort.asc(u64));
    var cold_sum: u64 = 0;
    for (cold_ns) |v| cold_sum += v;

    // 100x Arena compilation of slab-arm64-macho itself
    var arena_ns: [100]u64 = undefined;
    for (0..100) |i| {
        var arena = std.heap.ArenaAllocator.init(gpa);
        defer arena.deinit();
        const t0 = std.Io.Clock.now(.awake, std.testing.io);
        const b = try mp.compileNativeMachoCliMachO(arena.allocator(), mp.DEFAULT_CLI_IN_BUF, mp.DEFAULT_CLI_OUT_BUF, false);
        arena_ns[i] = @intCast(t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds);
        try std.testing.expect(b.len >= 16_400);
    }
    std.mem.sort(u64, &arena_ns, {}, std.sort.asc(u64));
    var arena_sum: u64 = 0;
    for (arena_ns) |v| arena_sum += v;

    std.debug.print(
        "\n[M85 5k CNTVCT_EL0 Native->Native] fib_30.hull ({d} B -> {d} B Mach-O, bench {d} B / __text {d} B): {d:.3} ms | {d:.3} us/compile | {d:.0} binaries/s | {d:.2} MB/s out" ++
            "\n[M85 Cold CLI 20x fib_30] p50={d:.3} ms | mean={d:.3} ms | min={d:.3} ms | max={d:.3} ms" ++
            "\n[M85 Compile 100x Arena]  p50={d:.2} us | mean={d:.2} us | min={d:.2} us\n",
        .{
            mp.FIB_30_SOURCE.len,
            bench.token_count,
            bench_bin.len,
            bench_hdr.text_size,
            @as(f64, @floatFromInt(bench.elapsed_ns)) / 1_000_000.0,
            m.us_per_compile,
            m.compiles_per_sec,
            m.out_mb_per_sec,
            @as(f64, @floatFromInt(cold_ns[10])) / 1_000_000.0,
            (@as(f64, @floatFromInt(cold_sum)) / 20.0) / 1_000_000.0,
            @as(f64, @floatFromInt(cold_ns[0])) / 1_000_000.0,
            @as(f64, @floatFromInt(cold_ns[19])) / 1_000_000.0,
            @as(f64, @floatFromInt(arena_ns[50])) / 1_000.0,
            (@as(f64, @floatFromInt(arena_sum)) / 100.0) / 1_000.0,
            @as(f64, @floatFromInt(arena_ns[0])) / 1_000.0,
        },
    );
}
