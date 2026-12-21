//! Live Apple Silicon ARM64 Mach-O tests for M118:
//! Unmodified bare-metal `gen3` (M96 fixed-point binary, `sha256 === 2449e287...`, 0 `.dylib`)
//! compiles a 5th distinct real zero-dylib native tool — `check_from_gen3` (a standalone
//! native static verifier CLI for `.hull` files) — directly into an executable Apple Silicon
//! ARM64 Mach-O with ZERO Zig, ZERO LLVM, ZERO C compiler, ZERO linker, and executes
//! `./check_from_gen3` LIVE across negative CLI cases, 3 real flagship `.hull` examples,
//! and broken `.hull` fixtures triggering distinct `E_*` static diagnostics.

const std = @import("std");
const root = @import("root.zig");
const macho = @import("macho_enc.zig");
const mp3 = @import("core_macho_v3_proof.zig");
const check_v3_src = @import("core_gen3_check_src.zig");

const M118_DIR = ".hull/arm64-m118-check-from-gen3";
const GEN3_EXPECTED_SHA256 = "e04d81c1b1d85d0c4b88061223f848aabf05155be297b92725160b94ef624e9b";

const CheckDisasmCounts = struct {
    total_insts: usize = 0,
    ldrb_count: usize = 0,
    strb_count: usize = 0,
    ldr_count: usize = 0,
    str_count: usize = 0,
    bl_count: usize = 0,
    ret_count: usize = 0,
    svc_count: usize = 0,
    stp_frame_count: usize = 0,
    ldp_frame_count: usize = 0,
    bad_count: usize = 0,
};

fn countDisasm(disasm: []const u8) CheckDisasmCounts {
    var c: CheckDisasmCounts = .{};
    var lines = std.mem.splitScalar(u8, disasm, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len < 18 or line[16] != '\t') continue;
        c.total_insts += 1;
        const body = line[17..];
        if (std.mem.startsWith(u8, body, "ldrb\t")) c.ldrb_count += 1;
        if (std.mem.startsWith(u8, body, "strb\t")) c.strb_count += 1;
        if (std.mem.startsWith(u8, body, "ldr\t")) c.ldr_count += 1;
        if (std.mem.startsWith(u8, body, "str\t")) c.str_count += 1;
        if (std.mem.startsWith(u8, body, "bl\t")) c.bl_count += 1;
        if (std.mem.eql(u8, body, "ret")) c.ret_count += 1;
        if (std.mem.indexOf(u8, body, "svc\t#0x80") != null) c.svc_count += 1;
        if (std.mem.indexOf(u8, body, "stp\tx29, x30, [sp, #-0x60]!") != null) c.stp_frame_count += 1;
        if (std.mem.indexOf(u8, body, "ldp\tx29, x30, [sp], #0x60") != null) c.ldp_frame_count += 1;
        if (std.mem.startsWith(u8, body, ".long") or std.mem.startsWith(u8, body, "udf")) c.bad_count += 1;
    }
    return c;
}

fn writeFile(sub_path: []const u8, data: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, M118_DIR);
    var dir = try cwd.openDir(std.testing.io, M118_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = sub_path, .data = data });
}

fn writeAndSign(gpa: std.mem.Allocator, bin_name: []const u8, macho_bytes: []const u8) ![]u8 {
    try writeFile(bin_name, macho_bytes);
    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ M118_DIR, bin_name });
    defer gpa.free(full_path);
    const ch = try root.runCapture(gpa, &.{ "chmod", "+x", full_path });
    defer gpa.free(ch.stdout);
    try std.testing.expectEqual(@as(u8, 0), ch.exit_code);
    const cs = try root.runCapture(gpa, &.{ "codesign", "-f", "-s", "-", full_path });
    defer gpa.free(cs.stdout);
    try std.testing.expectEqual(@as(u8, 0), cs.exit_code);
    return std.fmt.allocPrint(gpa, "./{s}", .{full_path});
}

const CheckCaseResult = struct {
    cold_ms: f64,
    stdout: []u8,
};

fn runCheckCase(
    gpa: std.mem.Allocator,
    check_exec: []const u8,
    slab_path: []const u8,
    expected_stdout: []const u8,
) !CheckCaseResult {
    const t0 = std.Io.Clock.now(.awake, std.testing.io);
    const run = try root.runCapture(gpa, &.{ check_exec, slab_path });
    const cold_ms: f64 = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    errdefer gpa.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    try std.testing.expectEqualStrings(expected_stdout, run.stdout);
    return .{ .cold_ms = cold_ms, .stdout = run.stdout };
}

test "M118 bare-metal gen3 compiles Slab static verifier CLI (check_from_gen3, 0 dylib, live diagnostics)" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    // 1. Audit static verifier source: every function <= 8 locals (fits X19..X28 cleanly)
    const audit = try mp3.auditMaxLocalsPerFn(gpa, check_v3_src.SLAB_GEN3_CHECK_SOURCE, 8);
    try std.testing.expectEqual(@as(usize, 51), audit.fn_count);
    try std.testing.expect(audit.max_locals <= 8);

    // 2. Reproduce unmodified M96 fixed-point gen3 binary (gen1 -> gen2 -> gen3, exact SHA-256)
    try writeFile("v3_source.hull", mp3.SLAB_MACHO_V3_CORE_SOURCE);
    const v3_src_path = M118_DIR ++ "/v3_source.hull";

    const gen1_raw = try mp3.compileNativeMachoV3CliMachO(gpa, mp3.DEFAULT_CLI_IN_BUF, mp3.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(gen1_raw);
    const gen1_exec = try writeAndSign(gpa, "gen1", gen1_raw);
    defer gpa.free(gen1_exec);

    const g2 = try root.runCapture(gpa, &.{ gen1_exec, v3_src_path });
    defer gpa.free(g2.stdout);
    try std.testing.expectEqual(@as(u8, 0), g2.exit_code);
    const gen2_exec = try writeAndSign(gpa, "gen2", g2.stdout);
    defer gpa.free(gen2_exec);

    const g3 = try root.runCapture(gpa, &.{ gen2_exec, v3_src_path });
    defer gpa.free(g3.stdout);
    try std.testing.expectEqual(@as(u8, 0), g3.exit_code);
    try std.testing.expectEqualSlices(u8, g2.stdout, g3.stdout);
    const gen3_sha = mp3.sha256Hex(g3.stdout);
    try std.testing.expectEqualStrings(GEN3_EXPECTED_SHA256, &gen3_sha);
    const gen3_exec = try writeAndSign(gpa, "gen3", g3.stdout);
    defer gpa.free(gen3_exec);

    // 3. Compile check_compiler_v3.hull directly with unmodified bare-metal ./gen3 -> check_from_gen3
    try writeFile("check_compiler_v3.hull", check_v3_src.SLAB_GEN3_CHECK_SOURCE);
    const check_src_path = M118_DIR ++ "/check_compiler_v3.hull";

    const t_comp = std.Io.Clock.now(.awake, std.testing.io);
    const comp = try root.runCapture(gpa, &.{ gen3_exec, check_src_path });
    const compile_ms: f64 = @as(f64, @floatFromInt(t_comp.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(comp.stdout);
    try std.testing.expectEqual(@as(u8, 0), comp.exit_code);
    const check_raw = comp.stdout;
    const check_sha = mp3.sha256Hex(check_raw);
    try std.testing.expect(check_raw.len >= 16_400 and check_raw.len <= 65_552);

    // Verify Mach-O header, exact macho_enc parity, and zero libSystem/source embedding
    const hdr = try mp3.inspectMachO(check_raw);
    try std.testing.expectEqual(macho.MH_MAGIC_64, hdr.magic);
    try std.testing.expectEqual(macho.CPU_TYPE_ARM64, hdr.cputype);
    try std.testing.expectEqual(macho.MH_EXECUTE, hdr.filetype);
    try std.testing.expectEqual(@as(u32, 8), hdr.ncmds);
    try std.testing.expectEqual(@as(u32, 0), hdr.dylib_cmds);
    const ref_macho = try macho.emitMachOExecutable(gpa, check_raw[macho.TEXT_FILE_OFFSET..][0..@intCast(hdr.text_size)], &.{}, 0);
    defer gpa.free(ref_macho);
    try std.testing.expectEqualSlices(u8, ref_macho, check_raw);
    try std.testing.expect(std.mem.indexOf(u8, check_raw, "libSystem") == null);
    try std.testing.expect(std.mem.indexOf(u8, check_raw, "Counter") == null);
    try std.testing.expect(std.mem.indexOf(u8, check_raw, "ControlsState") == null);
    try std.testing.expect(std.mem.indexOf(u8, check_raw, "Particles") == null);
    try std.testing.expect(std.mem.indexOf(u8, check_raw, "FlowHud") == null);

    // 4. Sign check_from_gen3 and verify otool -L (0 .dylib) + otool -tv disassembly (0 bad)
    const check_exec = try writeAndSign(gpa, "check_from_gen3", check_raw);
    defer gpa.free(check_exec);
    const check_rel = M118_DIR ++ "/check_from_gen3";
    const check_stat = try cwd.statFile(std.testing.io, check_rel, .{});

    const otool_l = try root.runCapture(gpa, &.{ "otool", "-L", check_rel });
    defer gpa.free(otool_l.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_l.exit_code);
    const trimmed_otool_l = std.mem.trimEnd(u8, otool_l.stdout, "\r\n");
    try std.testing.expectEqualStrings(check_rel ++ ":", trimmed_otool_l);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, ".dylib") == null);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, "libSystem") == null);

    const otool_tv = try root.runCapture(gpa, &.{ "otool", "-tv", check_rel });
    defer gpa.free(otool_tv.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_tv.exit_code);
    const dis = countDisasm(otool_tv.stdout);
    try std.testing.expectEqual(@as(usize, @intCast(hdr.text_instructions)), dis.total_insts);
    try std.testing.expectEqual(@as(usize, 0), dis.bad_count);
    try std.testing.expect(dis.ldrb_count > 0 and dis.strb_count > 0 and dis.ldr_count > 0 and dis.str_count > 0 and dis.bl_count > 0 and dis.svc_count >= 6);
    try std.testing.expectEqual(@as(usize, 51), dis.ret_count);
    try std.testing.expectEqual(@as(usize, 51), dis.stp_frame_count);
    try std.testing.expectEqual(@as(usize, 51), dis.ldp_frame_count);

    // 5. Negative CLI cases: no args -> exit 2, nonexistent file -> exit 3
    const c_noarg = try root.runCapture(gpa, &.{check_exec});
    defer gpa.free(c_noarg.stdout);
    try std.testing.expectEqual(@as(u8, 2), c_noarg.exit_code);
    try std.testing.expectEqual(@as(usize, 0), c_noarg.stdout.len);

    const c_nofile = try root.runCapture(gpa, &.{ check_exec, "/nonexistent/file.hull" });
    defer gpa.free(c_nofile.stdout);
    try std.testing.expectEqual(@as(u8, 3), c_nofile.exit_code);
    try std.testing.expectEqual(@as(usize, 0), c_nofile.stdout.len);

    // 6. Positive flagship examples
    const r_cnt = try runCheckCase(gpa, check_exec, "tests/fixtures/counter.hull", "OK tables=1 columns=2 actions=2 slab=8\n");
    defer gpa.free(r_cnt.stdout);
    const r_ctl = try runCheckCase(gpa, check_exec, "tests/fixtures/styled_controls.hull", "OK tables=1 columns=4 actions=5 slab=7\n");
    defer gpa.free(r_ctl.stdout);
    const r_flow = try runCheckCase(gpa, check_exec, "tests/fixtures/gpu_compute_flow.hull", "OK tables=3 columns=14 actions=5 slab=1572882\n");
    defer gpa.free(r_flow.stdout);

    // 7. Intentionally broken .hull fixtures triggering distinct E_* diagnostics
    try writeFile("bad_dup_table.hull", "hull DupTbl { x: i32 }\nhull DupTbl { y: i32 }\n");
    const b1 = try runCheckCase(gpa, check_exec, M118_DIR ++ "/bad_dup_table.hull", "FAIL errors=1 tables=2 columns=2 actions=0 slab=8\nE_DUP_TABLE DupTbl\n");
    defer gpa.free(b1.stdout);

    try writeFile("bad_dup_col.hull", "hull DupCol {\n  x: i32\n  x: f32\n}\n");
    const b2 = try runCheckCase(gpa, check_exec, M118_DIR ++ "/bad_dup_col.hull", "FAIL errors=1 tables=1 columns=2 actions=0 slab=8\nE_DUP_COLUMN DupCol.x\n");
    defer gpa.free(b2.stdout);

    try writeFile("bad_dup_action.hull", "hull State { n: i32 }\naction tick(s: mut State) { s.n += 1 }\naction tick(s: mut State) { s.n += 2 }\n");
    const b3 = try runCheckCase(gpa, check_exec, M118_DIR ++ "/bad_dup_action.hull", "FAIL errors=1 tables=1 columns=1 actions=2 slab=4\nE_DUP_ACTION tick\n");
    defer gpa.free(b3.stdout);

    try writeFile("bad_zero_cap.hull", "hull ZeroCap[0] { x: i32 }\n");
    const b4 = try runCheckCase(gpa, check_exec, M118_DIR ++ "/bad_zero_cap.hull", "FAIL errors=1 tables=1 columns=1 actions=0 slab=4\nE_BAD_CAPACITY ZeroCap\n");
    defer gpa.free(b4.stdout);

    try writeFile("bad_ring_empty_budget.hull", "budget { hull_bytes: 16B }\nhull OddRing[10, ring] { x: [10]f32 }\nhull EmptyTbl[4] {}\n");
    const b5 = try runCheckCase(
        gpa, check_exec, M118_DIR ++ "/bad_ring_empty_budget.hull",
        "FAIL errors=3 tables=2 columns=1 actions=0 slab=40\nE_RING_NOT_POW2 OddRing\nE_EMPTY_TABLE EmptyTbl\nE_HULL_BUDGET 40/16\n",
    );
    defer gpa.free(b5.stdout);

    try writeFile("bad_syntax_semi.hull", "hull BadSemi { x: i32; }\n");
    const b6 = try runCheckCase(gpa, check_exec, M118_DIR ++ "/bad_syntax_semi.hull", "FAIL errors=1 tables=1 columns=1 actions=0 slab=4\nE_SYNTAX_SEMICOLON\n");
    defer gpa.free(b6.stdout);

    std.debug.print(
        "\n[M118 Audit]  check_compiler_v3={d} B | {d} fns | max_locals={d} ({s}) | gen3_sha256={s}" ++
            "\n[M118 Output] check_from_gen3 raw={d} B | signed={d} B | sha256={s} | __text={d} B ({d} insts) | compile={d:.2} ms" ++
            "\n[M118 otool]  -L=\"{s}\" (0 dylibs) | -tv: ldrb={d} strb={d} ldr={d} str={d} bl={d} ret={d} frames={d} svc={d} bad={d}" ++
            "\n[M118 CLI Neg] no args -> exit 2 | /nonexistent/file.hull -> exit 3",
        .{
            check_v3_src.SLAB_GEN3_CHECK_SOURCE.len, audit.fn_count, audit.max_locals, audit.max_locals_fn, gen3_sha,
            check_raw.len, check_stat.size, check_sha, hdr.text_size, hdr.text_instructions, compile_ms,
            trimmed_otool_l, dis.ldrb_count, dis.strb_count, dis.ldr_count, dis.str_count, dis.bl_count, dis.ret_count, dis.stp_frame_count, dis.svc_count, dis.bad_count,
        },
    );
    std.debug.print(
        "\n[M118 Pos 1/3] tests/fixtures/counter.hull ({d:.2} ms) -> {s}" ++
            "[M118 Pos 2/3] tests/fixtures/styled_controls.hull ({d:.2} ms) -> {s}" ++
            "[M118 Pos 3/3] tests/fixtures/gpu_compute_flow.hull ({d:.2} ms) -> {s}" ++
            "[M118 Bad 1/6] bad_dup_table ({d:.2} ms) -> {s}" ++
            "[M118 Bad 2/6] bad_dup_col ({d:.2} ms) -> {s}" ++
            "[M118 Bad 3/6] bad_dup_action ({d:.2} ms) -> {s}" ++
            "[M118 Bad 4/6] bad_zero_cap ({d:.2} ms) -> {s}" ++
            "[M118 Bad 5/6] bad_ring_empty_budget ({d:.2} ms) -> {s}" ++
            "[M118 Bad 6/6] bad_syntax_semi ({d:.2} ms) -> {s}",
        .{
            r_cnt.cold_ms, r_cnt.stdout,
            r_ctl.cold_ms, r_ctl.stdout,
            r_flow.cold_ms, r_flow.stdout,
            b1.cold_ms, b1.stdout,
            b2.cold_ms, b2.stdout,
            b3.cold_ms, b3.stdout,
            b4.cold_ms, b4.stdout,
            b5.cold_ms, b5.stdout,
            b6.cold_ms, b6.stdout,
        },
    );
}
