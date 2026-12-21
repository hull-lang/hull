//! Live Apple Silicon ARM64 Mach-O tests for M93:
//! Native-to-Native Multi-Function Zero-Dylib Apple Silicon ARM64 Compiler v2
//! (`./slab-arm64-macho-v2 <file.hull>`): compiles multi-function recursive Slab Core
//! programs (with full AAPCS64 96-byte callee-saved frames, `X19..X28`, `BL`/`RET`
//! backpatching) into standalone executable 16,400-byte zero-dylib Mach-O binaries,
//! verified with `otool -L`, `otool -tv`, and executed LIVE on Apple M4 Max.

const std = @import("std");
const root = @import("root.zig");
const macho = @import("macho_enc.zig");
const mp2 = @import("core_macho_v2_proof.zig");
const lp = @import("core_lexer_proof.zig");

const MACHO_V2_DIR = ".hull/arm64-v2-proof";

fn writeFile(sub_path: []const u8, data: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, MACHO_V2_DIR);
    var dir = try cwd.openDir(std.testing.io, MACHO_V2_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = sub_path, .data = data });
}

fn writeAndSign(gpa: std.mem.Allocator, bin_name: []const u8, macho_bytes: []const u8) ![]u8 {
    try writeFile(bin_name, macho_bytes);
    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ MACHO_V2_DIR, bin_name });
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

const ChildV2ProofResult = struct {
    macho_bytes: []u8,
    text_bytes: u64,
    text_insts: u64,
    signed_bytes: u64,
    compile_ms: f64,
    disasm: mp2.OtoolDisasmStats,
};

fn compileSignDisasmAndRunChild(
    gpa: std.mem.Allocator,
    compiler_exec: []const u8,
    src_name: []const u8,
    src_text: []const u8,
    child_bin_name: []const u8,
    expected_stdout: []const u8,
    expected_bl: usize,
    expected_fns: usize,
) !ChildV2ProofResult {
    try writeFile(src_name, src_text);
    const src_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ MACHO_V2_DIR, src_name });
    defer gpa.free(src_path);

    const t0 = std.Io.Clock.now(.awake, std.testing.io);
    const emitted = try root.runCapture(gpa, &.{ compiler_exec, src_path });
    const compile_ms: f64 = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    errdefer gpa.free(emitted.stdout);
    try std.testing.expectEqual(@as(u8, 0), emitted.exit_code);
    try std.testing.expectEqual(@as(usize, mp2.CHILD_MACHO_SIZE), emitted.stdout.len);

    // Structural Mach-O proof + byte-for-byte parity against reference macho_enc
    const hdr = try mp2.inspectMachO(emitted.stdout);
    try std.testing.expectEqual(macho.MH_MAGIC_64, hdr.magic);
    try std.testing.expectEqual(macho.CPU_TYPE_ARM64, hdr.cputype);
    try std.testing.expectEqual(macho.MH_EXECUTE, hdr.filetype);
    try std.testing.expectEqual(@as(u32, 8), hdr.ncmds);
    try std.testing.expectEqual(@as(u32, 480), hdr.sizeofcmds);
    try std.testing.expectEqual(@as(u32, macho.TEXT_FILE_OFFSET), hdr.text_offset);
    try std.testing.expectEqual(@as(u64, macho.TEXT_FILE_OFFSET), hdr.entry_off);
    try std.testing.expectEqual(@as(u32, 0), hdr.dylib_cmds);
    try std.testing.expect(hdr.text_size > 140 and (hdr.text_size & 3) == 0);

    const ref_macho = try macho.emitMachOExecutable(
        gpa,
        emitted.stdout[macho.TEXT_FILE_OFFSET..][0..@intCast(hdr.text_size)],
        &.{},
        0,
    );
    defer gpa.free(ref_macho);
    try std.testing.expectEqualSlices(u8, ref_macho, emitted.stdout);

    // Sign child binary, assert otool -L = 0 .dylib AND otool -tv confirms BL/RET/AAPCS64 frames
    const child_exec = try writeAndSign(gpa, child_bin_name, emitted.stdout);
    defer gpa.free(child_exec);
    const child_rel = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ MACHO_V2_DIR, child_bin_name });
    defer gpa.free(child_rel);
    const child_stat = try std.Io.Dir.cwd().statFile(std.testing.io, child_rel, .{});

    const child_otool_l = try verifyZeroDylibOtool(gpa, child_rel);
    defer gpa.free(child_otool_l);

    const otool_tv = try root.runCapture(gpa, &.{ "otool", "-tv", child_rel });
    defer gpa.free(otool_tv.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_tv.exit_code);
    const stats = mp2.parseOtoolDisasm(otool_tv.stdout);
    try std.testing.expectEqual(@as(usize, @intCast(hdr.text_instructions)), stats.total_insts);
    try std.testing.expectEqual(@as(usize, 0), stats.bad_count);
    try std.testing.expectEqual(expected_bl, stats.bl_count);
    try std.testing.expectEqual(expected_fns, stats.ret_count);
    try std.testing.expectEqual(expected_fns, stats.stp_frame_count);
    try std.testing.expectEqual(expected_fns, stats.ldp_frame_count);
    try std.testing.expectEqual(@as(usize, 2), stats.svc_count);

    // Execute recursive child Mach-O LIVE on Apple M4 Max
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
        .disasm = stats,
    };
}

test "M93 live Apple Silicon: zero-dylib slab-arm64-macho-v2 multi-fn BL/RET recursion & AAPCS64 frames" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    // 1. Compile ONE standalone zero-dylib multi-function ARM64 Mach-O compiler deterministically
    const cli_a = try mp2.compileNativeMachoV2CliMachO(gpa, mp2.DEFAULT_CLI_IN_BUF, mp2.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_a);
    const cli_b = try mp2.compileNativeMachoV2CliMachO(gpa, mp2.DEFAULT_CLI_IN_BUF, mp2.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_b);
    try std.testing.expectEqualSlices(u8, cli_a, cli_b);

    try std.testing.expect(cli_a.len >= 16_400 and cli_a.len <= 32_784);
    try std.testing.expect(std.mem.indexOf(u8, cli_a, "6765") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_a, "338350") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_a, "libSystem") == null);

    const parent_hdr = try mp2.inspectMachO(cli_a);
    try std.testing.expectEqual(@as(u32, 8), parent_hdr.ncmds);
    try std.testing.expectEqual(@as(u32, 0), parent_hdr.dylib_cmds);

    const exec_path = try writeAndSign(gpa, "slab-arm64-macho-v2", cli_a);
    defer gpa.free(exec_path);
    const parent_stat = try cwd.statFile(std.testing.io, MACHO_V2_DIR ++ "/slab-arm64-macho-v2", .{});
    const parent_otool = try verifyZeroDylibOtool(gpa, MACHO_V2_DIR ++ "/slab-arm64-macho-v2");
    defer gpa.free(parent_otool);

    // CLI error codes: missing arg -> exit 2, missing file -> exit 3
    const r_noarg = try root.runCapture(gpa, &.{exec_path});
    defer gpa.free(r_noarg.stdout);
    try std.testing.expectEqual(@as(u8, 2), r_noarg.exit_code);
    const r_nofile = try root.runCapture(gpa, &.{ exec_path, "/nonexistent/m93_missing.hull" });
    defer gpa.free(r_nofile.stdout);
    try std.testing.expectEqual(@as(u8, 3), r_nofile.exit_code);

    // 2. Compile, sign, disassemble (otool -L + otool -tv), and execute 3 recursive child binaries LIVE
    const c_fib = try compileSignDisasmAndRunChild(
        gpa,
        exec_path,
        "fib_rec_20.hull",
        mp2.FIB_REC_20_SOURCE,
        "child_fib_rec_20",
        "6765\n",
        4, // _start->main, main->fib, fib->fib (x2)
        2, // fib, main
    );
    defer gpa.free(c_fib.macho_bytes);

    const c_ack = try compileSignDisasmAndRunChild(
        gpa,
        exec_path,
        "ack_3_4.hull",
        mp2.ACK_3_4_SOURCE,
        "child_ack_3_4",
        "125\n",
        5, // _start->main, main->ack, ack->ack (x3)
        2, // ack, main
    );
    defer gpa.free(c_ack.macho_bytes);

    const c_sq = try compileSignDisasmAndRunChild(
        gpa,
        exec_path,
        "sum_squares_100.hull",
        mp2.SUM_SQUARES_100_SOURCE,
        "child_sum_squares_100",
        "338350\n",
        4, // _start->main, main->sum_squares, sum_squares->square, sum_squares->sum_squares
        3, // main, sum_squares, square
    );
    defer gpa.free(c_sq.macho_bytes);

    // 3. Forced FP/SP stack-spill parent must emit byte-for-byte identical 16,400 B child Mach-Os
    const cli_stk = try mp2.compileNativeMachoV2CliMachO(gpa, mp2.DEFAULT_CLI_IN_BUF, mp2.DEFAULT_CLI_OUT_BUF, true);
    defer gpa.free(cli_stk);
    const stk_exec = try writeAndSign(gpa, "slab-arm64-macho-v2-stk", cli_stk);
    defer gpa.free(stk_exec);

    const s_fib = try root.runCapture(gpa, &.{ stk_exec, MACHO_V2_DIR ++ "/fib_rec_20.hull" });
    defer gpa.free(s_fib.stdout);
    try std.testing.expectEqual(@as(u8, 0), s_fib.exit_code);
    try std.testing.expectEqualSlices(u8, c_fib.macho_bytes, s_fib.stdout);

    const s_ack = try root.runCapture(gpa, &.{ stk_exec, MACHO_V2_DIR ++ "/ack_3_4.hull" });
    defer gpa.free(s_ack.stdout);
    try std.testing.expectEqual(@as(u8, 0), s_ack.exit_code);
    try std.testing.expectEqualSlices(u8, c_ack.macho_bytes, s_ack.stdout);

    const s_sq = try root.runCapture(gpa, &.{ stk_exec, MACHO_V2_DIR ++ "/sum_squares_100.hull" });
    defer gpa.free(s_sq.stdout);
    try std.testing.expectEqual(@as(u8, 0), s_sq.exit_code);
    try std.testing.expectEqualSlices(u8, c_sq.macho_bytes, s_sq.stdout);

    std.debug.print(
        "\n[M93 Parent slab-arm64-macho-v2] raw={d} B | signed={d} B | __text={d} B ({d} insts) | otool -L=\"{s}\" (0 dylibs)" ++
            "\n[M93 Child 1/3 fib(20)]          raw={d} B | signed={d} B | __text={d} B ({d} insts, {d} BL, {d} RET, {d} frames) | 0 dylibs | cold={d:.2} ms | stdout=6765" ++
            "\n[M93 Child 2/3 ack(3,4)]         raw={d} B | signed={d} B | __text={d} B ({d} insts, {d} BL, {d} RET, {d} frames) | 0 dylibs | cold={d:.2} ms | stdout=125" ++
            "\n[M93 Child 3/3 sum_squares(100)] raw={d} B | signed={d} B | __text={d} B ({d} insts, {d} BL, {d} RET, {d} frames) | 0 dylibs | cold={d:.2} ms | stdout=338350\n",
        .{
            cli_a.len,                                parent_stat.size,     parent_hdr.text_size, parent_hdr.text_instructions,
            std.mem.trimEnd(u8, parent_otool, "\r\n"),
            c_fib.macho_bytes.len,                    c_fib.signed_bytes,   c_fib.text_bytes,     c_fib.text_insts,
            c_fib.disasm.bl_count,                    c_fib.disasm.ret_count, c_fib.disasm.stp_frame_count, c_fib.compile_ms,
            c_ack.macho_bytes.len,                    c_ack.signed_bytes,   c_ack.text_bytes,     c_ack.text_insts,
            c_ack.disasm.bl_count,                    c_ack.disasm.ret_count, c_ack.disasm.stp_frame_count, c_ack.compile_ms,
            c_sq.macho_bytes.len,                     c_sq.signed_bytes,    c_sq.text_bytes,      c_sq.text_insts,
            c_sq.disasm.bl_count,                     c_sq.disasm.ret_count, c_sq.disasm.stp_frame_count,  c_sq.compile_ms,
        },
    );
}

test "M93 live Apple Silicon: 5,000-iter CNTVCT_EL0 multi-fn recursive fib(20) -> 16,400 B Mach-O benchmark" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const iters: u64 = 5_000;

    const bench_bin = try mp2.compileNativeMachoV2BenchMachO(gpa, mp2.FIB_REC_20_SOURCE, iters, false);
    defer gpa.free(bench_bin);
    const bench_hdr = try mp2.inspectMachO(bench_bin);
    const bench_out = try root.writeSignAndRun(gpa, MACHO_V2_DIR, "slab_macho_v2_fib20_5k", bench_bin);
    defer gpa.free(bench_out);
    const bench = try lp.parseBenchStdout(bench_out);
    try std.testing.expectEqual(@as(i64, mp2.CHILD_MACHO_SIZE), bench.token_count);
    try std.testing.expect(bench.elapsed_ns > 0);
    const m = mp2.computeSelfCompileThroughput(mp2.FIB_REC_20_SOURCE.len, @intCast(bench.token_count), iters, bench.elapsed_ns);

    std.debug.print(
        "\n[M93 5k CNTVCT_EL0 Native->Native v2] fib_rec_20.hull ({d} B -> {d} B Mach-O, bench {d} B / __text {d} B): {d:.3} ms | {d:.3} us/compile | {d:.0} binaries/s | {d:.2} MB/s out\n",
        .{
            mp2.FIB_REC_20_SOURCE.len,
            bench.token_count,
            bench_bin.len,
            bench_hdr.text_size,
            @as(f64, @floatFromInt(bench.elapsed_ns)) / 1_000_000.0,
            m.us_per_compile,
            m.compiles_per_sec,
            m.out_mb_per_sec,
        },
    );
}
