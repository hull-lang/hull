//! Live Apple Silicon ARM64 Mach-O tests for M96:
//! TRUE BARE-METAL APPLE SILICON SELF-HOSTING FIXED POINT
//! (`gen1` -> `gen2` -> `gen3`, `sha256(gen2) === sha256(gen3)`, ZERO C Compiler /
//! ZERO LLVM / ZERO Zig / ZERO Linker / ZERO `.dylib`).

const std = @import("std");
const root = @import("root.zig");
const macho = @import("macho_enc.zig");
const mp3 = @import("core_macho_v3_proof.zig");

const MACHO_V3_DIR = ".hull/arm64-v3-fixedpoint";

fn writeFile(sub_path: []const u8, data: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, MACHO_V3_DIR);
    var dir = try cwd.openDir(std.testing.io, MACHO_V3_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = sub_path, .data = data });
}

fn writeAndSign(gpa: std.mem.Allocator, bin_name: []const u8, macho_bytes: []const u8) ![]u8 {
    try writeFile(bin_name, macho_bytes);
    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ MACHO_V3_DIR, bin_name });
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

fn verifyMachOParity(gpa: std.mem.Allocator, raw_macho: []const u8) !@import("core_macho_proof.zig").MachOInspect {
    const hdr = try mp3.inspectMachO(raw_macho);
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
        raw_macho[macho.TEXT_FILE_OFFSET..][0..@intCast(hdr.text_size)],
        &.{},
        0,
    );
    defer gpa.free(ref_macho);
    try std.testing.expectEqualSlices(u8, ref_macho, raw_macho);
    return hdr;
}

const ChildV3Result = struct {
    raw_bytes: usize,
    signed_bytes: u64,
    text_bytes: u64,
    text_insts: u64,
    compile_ms: f64,
    bl_count: usize,
    ret_count: usize,
    frame_count: usize,
};

fn compileSignDisasmAndRunChild(
    gpa: std.mem.Allocator,
    gen3_exec: []const u8,
    src_name: []const u8,
    src_text: []const u8,
    child_bin_name: []const u8,
    expected_stdout: []const u8,
    expected_bl: usize,
    expected_fns: usize,
) !ChildV3Result {
    try writeFile(src_name, src_text);
    const src_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ MACHO_V3_DIR, src_name });
    defer gpa.free(src_path);

    const t0 = std.Io.Clock.now(.awake, std.testing.io);
    const emitted = try root.runCapture(gpa, &.{ gen3_exec, src_path });
    const compile_ms: f64 = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(emitted.stdout);
    try std.testing.expectEqual(@as(u8, 0), emitted.exit_code);
    try std.testing.expectEqual(@as(usize, mp3.CHILD_MACHO_SIZE), emitted.stdout.len);

    const hdr = try verifyMachOParity(gpa, emitted.stdout);
    const child_exec = try writeAndSign(gpa, child_bin_name, emitted.stdout);
    defer gpa.free(child_exec);
    const child_rel = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ MACHO_V3_DIR, child_bin_name });
    defer gpa.free(child_rel);
    const child_stat = try std.Io.Dir.cwd().statFile(std.testing.io, child_rel, .{});

    const child_otool_l = try verifyZeroDylibOtool(gpa, child_rel);
    defer gpa.free(child_otool_l);

    const otool_tv = try root.runCapture(gpa, &.{ "otool", "-tv", child_rel });
    defer gpa.free(otool_tv.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_tv.exit_code);
    const stats = mp3.parseOtoolDisasm(otool_tv.stdout);
    try std.testing.expectEqual(@as(usize, @intCast(hdr.text_instructions)), stats.total_insts);
    try std.testing.expectEqual(@as(usize, 0), stats.bad_count);
    try std.testing.expectEqual(expected_bl, stats.bl_count);
    try std.testing.expectEqual(expected_fns, stats.ret_count);
    try std.testing.expectEqual(expected_fns, stats.stp_frame_count);
    try std.testing.expectEqual(expected_fns, stats.ldp_frame_count);
    try std.testing.expectEqual(@as(usize, 2), stats.svc_count);

    const run = try root.runCapture(gpa, &.{child_exec});
    defer gpa.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    try std.testing.expectEqualStrings(expected_stdout, run.stdout);

    return .{
        .raw_bytes = emitted.stdout.len,
        .signed_bytes = child_stat.size,
        .text_bytes = hdr.text_size,
        .text_insts = hdr.text_instructions,
        .compile_ms = compile_ms,
        .bl_count = stats.bl_count,
        .ret_count = stats.ret_count,
        .frame_count = stats.stp_frame_count,
    };
}

test "M96 bare-metal Apple Silicon self-hosting fixed point: gen1 -> gen2 -> gen3 (sha256 exact, 0 .dylib)" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    // 0. Audit every function in SLAB_MACHO_V3_CORE_SOURCE fits strictly in <= 9 register locals
    const audit = try mp3.auditMaxLocalsPerFn(gpa, mp3.SLAB_MACHO_V3_CORE_SOURCE, 9);
    try std.testing.expect(audit.fn_count >= 50 and audit.max_locals <= 9);

    try writeFile("v3_source.hull", mp3.SLAB_MACHO_V3_CORE_SOURCE);
    const v3_src_path = MACHO_V3_DIR ++ "/v3_source.hull";

    // 1. Stage 0 -> gen1 (deterministic, 0 .dylib, CLI error codes 2 & 3)
    const gen1_raw = try mp3.compileNativeMachoV3CliMachO(gpa, mp3.DEFAULT_CLI_IN_BUF, mp3.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(gen1_raw);
    const gen1_hdr = try mp3.inspectMachO(gen1_raw);
    try std.testing.expectEqual(@as(u32, 8), gen1_hdr.ncmds);
    try std.testing.expectEqual(@as(u32, 0), gen1_hdr.dylib_cmds);
    const gen1_sha = mp3.sha256Hex(gen1_raw);

    const gen1_exec = try writeAndSign(gpa, "gen1", gen1_raw);
    defer gpa.free(gen1_exec);
    const gen1_stat = try cwd.statFile(std.testing.io, MACHO_V3_DIR ++ "/gen1", .{});
    const gen1_otool = try verifyZeroDylibOtool(gpa, MACHO_V3_DIR ++ "/gen1");
    defer gpa.free(gen1_otool);

    // 2. gen1 compiles v3_source.hull -> gen2_raw (0 .dylib, exact macho_enc parity)
    const t_g2 = std.Io.Clock.now(.awake, std.testing.io);
    const g2_run = try root.runCapture(gpa, &.{ gen1_exec, v3_src_path });
    const g2_ms: f64 = @as(f64, @floatFromInt(t_g2.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(g2_run.stdout);
    try std.testing.expectEqual(@as(u8, 0), g2_run.exit_code);
    const gen2_raw = g2_run.stdout;
    const gen2_hdr = try verifyMachOParity(gpa, gen2_raw);
    const gen2_sha = mp3.sha256Hex(gen2_raw);

    const gen2_exec = try writeAndSign(gpa, "gen2", gen2_raw);
    defer gpa.free(gen2_exec);
    const gen2_stat = try cwd.statFile(std.testing.io, MACHO_V3_DIR ++ "/gen2", .{});
    const gen2_otool = try verifyZeroDylibOtool(gpa, MACHO_V3_DIR ++ "/gen2");
    defer gpa.free(gen2_otool);

    const gen2_tv = try root.runCapture(gpa, &.{ "otool", "-tv", MACHO_V3_DIR ++ "/gen2" });
    defer gpa.free(gen2_tv.stdout);
    try std.testing.expectEqual(@as(u8, 0), gen2_tv.exit_code);
    const gen2_dis = mp3.parseOtoolDisasm(gen2_tv.stdout);
    try std.testing.expectEqual(@as(usize, @intCast(gen2_hdr.text_instructions)), gen2_dis.total_insts);
    try std.testing.expectEqual(@as(usize, 0), gen2_dis.bad_count);

    // 3. gen2 compiles v3_source.hull -> gen3_raw: ASSERT EXACT BYTE-FOR-BYTE FIXED POINT!
    const t_g3 = std.Io.Clock.now(.awake, std.testing.io);
    const g3_run = try root.runCapture(gpa, &.{ gen2_exec, v3_src_path });
    const g3_ms: f64 = @as(f64, @floatFromInt(t_g3.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(g3_run.stdout);
    try std.testing.expectEqual(@as(u8, 0), g3_run.exit_code);
    const gen3_raw = g3_run.stdout;
    const gen3_sha = mp3.sha256Hex(gen3_raw);

    try std.testing.expectEqual(gen2_raw.len, gen3_raw.len);
    try std.testing.expectEqualSlices(u8, gen2_raw, gen3_raw);
    try std.testing.expectEqualStrings(&gen2_sha, &gen3_sha);

    const gen3_exec = try writeAndSign(gpa, "gen3", gen3_raw);
    defer gpa.free(gen3_exec);
    const gen3_stat = try cwd.statFile(std.testing.io, MACHO_V3_DIR ++ "/gen3", .{});
    const gen3_otool = try verifyZeroDylibOtool(gpa, MACHO_V3_DIR ++ "/gen3");
    defer gpa.free(gen3_otool);

    // Verify gen3 CLI error handling (missing arg -> exit 2, missing file -> exit 3)
    const r_noarg = try root.runCapture(gpa, &.{gen3_exec});
    defer gpa.free(r_noarg.stdout);
    try std.testing.expectEqual(@as(u8, 2), r_noarg.exit_code);
    const r_nofile = try root.runCapture(gpa, &.{ gen3_exec, "/nonexistent/m96_missing.hull" });
    defer gpa.free(r_nofile.stdout);
    try std.testing.expectEqual(@as(u8, 3), r_nofile.exit_code);

    // 4. Execute ./gen3 LIVE on fib(20), ack(3, 4), sum_squares(100)
    const c_fib = try compileSignDisasmAndRunChild(gpa, gen3_exec, "fib_rec_20.hull", mp3.FIB_REC_20_SOURCE, "child_fib_rec_20", "6765\n", 4, 2);
    const c_ack = try compileSignDisasmAndRunChild(gpa, gen3_exec, "ack_3_4.hull", mp3.ACK_3_4_SOURCE, "child_ack_3_4", "125\n", 5, 2);
    const c_sq = try compileSignDisasmAndRunChild(gpa, gen3_exec, "sum_squares_100.hull", mp3.SUM_SQUARES_100_SOURCE, "child_sum_squares_100", "338350\n", 4, 3);

    // 5. Benchmark 20 cold CLI self-compilations: ./gen3 v3_source.hull -> gen4 (exact parity!)
    var samples: [20]f64 = undefined;
    for (&samples) |*slot| {
        const tb = std.Io.Clock.now(.awake, std.testing.io);
        const br = try root.runCapture(gpa, &.{ gen3_exec, v3_src_path });
        slot.* = @as(f64, @floatFromInt(tb.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
        defer gpa.free(br.stdout);
        try std.testing.expectEqual(@as(u8, 0), br.exit_code);
        try std.testing.expectEqualSlices(u8, gen3_raw, br.stdout);
    }
    const bench = mp3.computeLatencyStats(&samples);

    std.debug.print(
        "\n[M96 Audit]  v3_source={d} B | {d} fns | max_locals={d} ({s})" ++
            "\n[M96 gen1]   raw={d} B | signed={d} B | __text={d} B ({d} insts) | sha256={s} | otool -L=\"{s}\" (0 dylibs)" ++
            "\n[M96 gen2]   raw={d} B | signed={d} B | __text={d} B ({d} insts, {d} BL, {d} RET, {d} frames) | sha256={s} | compile={d:.2} ms | 0 dylibs" ++
            "\n[M96 gen3]   raw={d} B | signed={d} B | sha256={s} | gen2===gen3 EXACT! | compile={d:.2} ms | 0 dylibs\n",
        .{
            mp3.SLAB_MACHO_V3_CORE_SOURCE.len, audit.fn_count, audit.max_locals, audit.max_locals_fn,
            gen1_raw.len, gen1_stat.size, gen1_hdr.text_size, gen1_hdr.text_instructions, gen1_sha, std.mem.trimEnd(u8, gen1_otool, "\r\n"),
            gen2_raw.len, gen2_stat.size, gen2_hdr.text_size, gen2_hdr.text_instructions, gen2_dis.bl_count, gen2_dis.ret_count, gen2_dis.stp_frame_count, gen2_sha, g2_ms,
            gen3_raw.len, gen3_stat.size, gen3_sha, g3_ms,
        },
    );
    std.debug.print(
        "[M96 Child 1/3 fib(20)]          raw={d} B | signed={d} B | __text={d} B ({d} insts, {d} BL, {d} RET, {d} frames) | cold={d:.2} ms | stdout=6765" ++
            "\n[M96 Child 2/3 ack(3,4)]         raw={d} B | signed={d} B | __text={d} B ({d} insts, {d} BL, {d} RET, {d} frames) | cold={d:.2} ms | stdout=125" ++
            "\n[M96 Child 3/3 sum_squares(100)] raw={d} B | signed={d} B | __text={d} B ({d} insts, {d} BL, {d} RET, {d} frames) | cold={d:.2} ms | stdout=338350" ++
            "\n[M96 Cold Self-Compile 20x ./gen3 v3_source.hull] p50={d:.3} ms | mean={d:.3} ms | min={d:.3} ms | max={d:.3} ms\n",
        .{
            c_fib.raw_bytes, c_fib.signed_bytes, c_fib.text_bytes, c_fib.text_insts, c_fib.bl_count, c_fib.ret_count, c_fib.frame_count, c_fib.compile_ms,
            c_ack.raw_bytes, c_ack.signed_bytes, c_ack.text_bytes, c_ack.text_insts, c_ack.bl_count, c_ack.ret_count, c_ack.frame_count, c_ack.compile_ms,
            c_sq.raw_bytes, c_sq.signed_bytes, c_sq.text_bytes, c_sq.text_insts, c_sq.bl_count, c_sq.ret_count, c_sq.frame_count, c_sq.compile_ms,
            bench.p50_ms, bench.mean_ms, bench.min_ms, bench.max_ms,
        },
    );
}
