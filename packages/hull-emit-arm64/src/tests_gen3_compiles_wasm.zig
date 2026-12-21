//! Live Apple Silicon ARM64 Mach-O tests for M104:
//! Bare-metal `gen3` (M96 fixed-point binary, `sha256 === 2449e287...`, 0 `.dylib`)
//! compiles a real Slab-to-WebAssembly 2.0 binary cross-compiler (`wasm_from_gen3`)
//! directly into an executable zero-dylib Apple Silicon ARM64 Mach-O — ZERO Zig,
//! ZERO LLVM, ZERO C compiler, ZERO linker — and executes `./wasm_from_gen3` LIVE
//! on Apple Silicon across 5 CLI cases, validating & running every emitted `.wasm`
//! module live in Node V8 with 100% Stage 0 `slab_ir.lower` parity.

const std = @import("std");
const root = @import("root.zig");
const macho = @import("macho_enc.zig");
const wp = @import("core_wasm_proof.zig");
const mp3 = @import("core_macho_v3_proof.zig");
const wasm_v3_src = @import("core_gen3_wasm_src.zig");

const M104_DIR = ".hull/arm64-m104-wasm-from-gen3";
const GEN3_EXPECTED_SHA256 = "e04d81c1b1d85d0c4b88061223f848aabf05155be297b92725160b94ef624e9b";

const WasmDisasmCounts = struct {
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

fn countWasmDisasm(disasm: []const u8) WasmDisasmCounts {
    var c: WasmDisasmCounts = .{};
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
    try cwd.createDirPath(std.testing.io, M104_DIR);
    var dir = try cwd.openDir(std.testing.io, M104_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = sub_path, .data = data });
}

fn writeAndSign(gpa: std.mem.Allocator, bin_name: []const u8, macho_bytes: []const u8) ![]u8 {
    try writeFile(bin_name, macho_bytes);
    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ M104_DIR, bin_name });
    defer gpa.free(full_path);
    const ch = try root.runCapture(gpa, &.{ "chmod", "+x", full_path });
    defer gpa.free(ch.stdout);
    try std.testing.expectEqual(@as(u8, 0), ch.exit_code);
    const cs = try root.runCapture(gpa, &.{ "codesign", "-f", "-s", "-", full_path });
    defer gpa.free(cs.stdout);
    try std.testing.expectEqual(@as(u8, 0), cs.exit_code);
    return std.fmt.allocPrint(gpa, "./{s}", .{full_path});
}

const WasmCaseResult = struct {
    wasm_bytes: usize,
    cold_ms: f64,
    node_json: []u8,
};

fn runWasmCaseAndVerifyV8(
    gpa: std.mem.Allocator,
    wasm_exec: []const u8,
    slab_path: []const u8,
    wasm_name: []const u8,
    exp_tables: usize,
    exp_cols: usize,
    exp_actions: usize,
    exp_slab: usize,
    exp_pages: usize,
    extra_script_checks: []const []const u8,
    expected_json_sub: []const u8,
) !WasmCaseResult {
    const t0 = std.Io.Clock.now(.awake, std.testing.io);
    const run = try root.runCapture(gpa, &.{ wasm_exec, slab_path });
    const cold_ms: f64 = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    try std.testing.expect(run.stdout.len >= 8);
    try std.testing.expectEqualSlices(u8, "\x00asm\x01\x00\x00\x00", run.stdout[0..8]);

    try writeFile(wasm_name, run.stdout);
    const wasm_rel = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ M104_DIR, wasm_name });
    defer gpa.free(wasm_rel);

    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, slab_path, gpa, .limited(1024 * 1024));
    defer gpa.free(src);
    const chk = try wp.buildWasmStage0VerifyNodeScript(gpa, src, wasm_rel);
    defer gpa.free(chk.script);
    try std.testing.expectEqual(exp_tables, chk.table_count);
    try std.testing.expectEqual(exp_cols, chk.column_count);
    try std.testing.expectEqual(exp_actions, chk.action_count);
    try std.testing.expectEqual(exp_slab, chk.expected_hull_bytes);
    try std.testing.expectEqual(exp_pages, chk.expected_pages);
    for (extra_script_checks) |needle| {
        try std.testing.expect(std.mem.indexOf(u8, chk.script, needle) != null);
    }

    const v8 = try root.runCapture(gpa, &.{ "node", "--input-type=module", "-e", chk.script });
    errdefer gpa.free(v8.stdout);
    try std.testing.expectEqual(@as(u8, 0), v8.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, v8.stdout, "\"validated\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, v8.stdout, expected_json_sub) != null);

    return .{
        .wasm_bytes = run.stdout.len,
        .cold_ms = cold_ms,
        .node_json = v8.stdout,
    };
}

test "M104 bare-metal gen3 compiles Slab-to-WebAssembly 2.0 cross-compiler (wasm_from_gen3, 0 dylib, live V8)" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    // 1. Audit Wasm cross-compiler source: every function <= 8 locals (fits X19..X28 cleanly)
    const audit = try mp3.auditMaxLocalsPerFn(gpa, wasm_v3_src.SLAB_GEN3_WASM_SOURCE, 8);
    try std.testing.expectEqual(@as(usize, 42), audit.fn_count);
    try std.testing.expect(audit.max_locals <= 8);

    // 2. Reproduce unmodified M96 fixed-point gen3 binary (gen1 -> gen2 -> gen3, exact SHA-256)
    try writeFile("v3_source.hull", mp3.SLAB_MACHO_V3_CORE_SOURCE);
    const v3_src_path = M104_DIR ++ "/v3_source.hull";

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

    // 3. Compile wasm_compiler_v3.hull directly with bare-metal ./gen3 -> wasm_from_gen3
    try writeFile("wasm_compiler_v3.hull", wasm_v3_src.SLAB_GEN3_WASM_SOURCE);
    const wasm_src_path = M104_DIR ++ "/wasm_compiler_v3.hull";

    const t_comp = std.Io.Clock.now(.awake, std.testing.io);
    const comp = try root.runCapture(gpa, &.{ gen3_exec, wasm_src_path });
    const compile_ms: f64 = @as(f64, @floatFromInt(t_comp.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(comp.stdout);
    try std.testing.expectEqual(@as(u8, 0), comp.exit_code);
    const wasm_raw = comp.stdout;
    try std.testing.expect(wasm_raw.len >= 16_400 and wasm_raw.len <= 65_552);

    // Verify Mach-O header, exact macho_enc parity, and zero libSystem/source embedding
    const hdr = try mp3.inspectMachO(wasm_raw);
    try std.testing.expectEqual(macho.MH_MAGIC_64, hdr.magic);
    try std.testing.expectEqual(macho.CPU_TYPE_ARM64, hdr.cputype);
    try std.testing.expectEqual(macho.MH_EXECUTE, hdr.filetype);
    try std.testing.expectEqual(@as(u32, 8), hdr.ncmds);
    try std.testing.expectEqual(@as(u32, 0), hdr.dylib_cmds);
    const ref_macho = try macho.emitMachOExecutable(gpa, wasm_raw[macho.TEXT_FILE_OFFSET..][0..@intCast(hdr.text_size)], &.{}, 0);
    defer gpa.free(ref_macho);
    try std.testing.expectEqualSlices(u8, ref_macho, wasm_raw);
    try std.testing.expect(std.mem.indexOf(u8, wasm_raw, "libSystem") == null);

    // 4. Sign wasm_from_gen3 and verify otool -L (0 .dylib) + otool -tv disassembly (0 bad)
    const wasm_exec = try writeAndSign(gpa, "wasm_from_gen3", wasm_raw);
    defer gpa.free(wasm_exec);
    const wasm_rel = M104_DIR ++ "/wasm_from_gen3";
    const wasm_stat = try cwd.statFile(std.testing.io, wasm_rel, .{});

    const otool_l = try root.runCapture(gpa, &.{ "otool", "-L", wasm_rel });
    defer gpa.free(otool_l.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_l.exit_code);
    const trimmed_otool_l = std.mem.trimEnd(u8, otool_l.stdout, "\r\n");
    try std.testing.expectEqualStrings(wasm_rel ++ ":", trimmed_otool_l);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, ".dylib") == null);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, "libSystem") == null);

    const otool_tv = try root.runCapture(gpa, &.{ "otool", "-tv", wasm_rel });
    defer gpa.free(otool_tv.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_tv.exit_code);
    const dis = countWasmDisasm(otool_tv.stdout);
    try std.testing.expectEqual(@as(usize, @intCast(hdr.text_instructions)), dis.total_insts);
    try std.testing.expectEqual(@as(usize, 0), dis.bad_count);
    try std.testing.expect(dis.ldrb_count > 0 and dis.strb_count > 0 and dis.ldr_count > 0 and dis.str_count > 0 and dis.bl_count > 0 and dis.svc_count >= 6);
    try std.testing.expectEqual(@as(usize, 42), dis.ret_count);
    try std.testing.expectEqual(@as(usize, 42), dis.stp_frame_count);
    try std.testing.expectEqual(@as(usize, 42), dis.ldp_frame_count);

    // 5. Execute ./wasm_from_gen3 LIVE across all 5 CLI cases + Node V8 validation & execution
    const c1 = try root.runCapture(gpa, &.{wasm_exec});
    defer gpa.free(c1.stdout);
    try std.testing.expectEqual(@as(u8, 2), c1.exit_code);
    try std.testing.expectEqual(@as(usize, 0), c1.stdout.len);

    const c2 = try root.runCapture(gpa, &.{ wasm_exec, "/nonexistent/file.hull" });
    defer gpa.free(c2.stdout);
    try std.testing.expectEqual(@as(u8, 3), c2.exit_code);
    try std.testing.expectEqual(@as(usize, 0), c2.stdout.len);

    const r3 = try runWasmCaseAndVerifyV8(
        gpa, wasm_exec, "tests/fixtures/counter.hull", "counter.wasm",
        1, 2, 2, 8, 1,
        &.{ "table_capacity(0), 1", "table_stride_bytes(0), 8" },
        "\"tables\":1,\"columns\":2,\"actions\":2,\"slabBytes\":8,\"memBytes\":65536,\"pages\":1",
    );
    defer gpa.free(r3.node_json);

    const r4 = try runWasmCaseAndVerifyV8(
        gpa, wasm_exec, "tests/fixtures/gpu_chart.hull", "gpu_chart.wasm",
        1, 2, 1, 524288, 8,
        &.{ "table_capacity(0), 65536", "table_stride_bytes(0), 8" },
        "\"tables\":1,\"columns\":2,\"actions\":1,\"slabBytes\":524288,\"memBytes\":524288,\"pages\":8",
    );
    defer gpa.free(r4.node_json);

    const r5 = try runWasmCaseAndVerifyV8(
        gpa, wasm_exec, "tests/fixtures/gpu_compute_flow.hull", "flow.wasm",
        3, 14, 5, 1572882, 25,
        &.{
            "table_capacity(0), 65536",
            "table_capacity(1), 32768",
            "table_capacity(2), 1",
        },
        "\"tables\":3,\"columns\":14,\"actions\":5,\"slabBytes\":1572882,\"memBytes\":1638400,\"pages\":25",
    );
    defer gpa.free(r5.node_json);

    std.debug.print(
        "\n[M104 Audit]  wasm_compiler_v3={d} B | {d} fns | max_locals={d} ({s}) | gen3_sha256={s}" ++
            "\n[M104 Output] wasm_from_gen3 raw={d} B | signed={d} B | __text={d} B ({d} insts) | compile={d:.2} ms" ++
            "\n[M104 otool]  -L=\"{s}\" (0 dylibs) | -tv: ldrb={d} strb={d} ldr={d} str={d} bl={d} ret={d} frames={d} svc={d} bad={d}" ++
            "\n[M104 CLI 1/5] no args -> exit 2" ++
            "\n[M104 CLI 2/5] /nonexistent/file.hull -> exit 3" ++
            "\n[M104 CLI 3/5] tests/fixtures/counter.hull -> {d} B .wasm ({d:.2} ms) | V8: {s}" ++
            "[M104 CLI 4/5] tests/fixtures/gpu_chart.hull -> {d} B .wasm ({d:.2} ms) | V8: {s}" ++
            "[M104 CLI 5/5] tests/fixtures/gpu_compute_flow.hull -> {d} B .wasm ({d:.2} ms) | V8: {s}",
        .{
            wasm_v3_src.SLAB_GEN3_WASM_SOURCE.len, audit.fn_count, audit.max_locals, audit.max_locals_fn, gen3_sha,
            wasm_raw.len, wasm_stat.size, hdr.text_size, hdr.text_instructions, compile_ms,
            trimmed_otool_l, dis.ldrb_count, dis.strb_count, dis.ldr_count, dis.str_count, dis.bl_count, dis.ret_count, dis.stp_frame_count, dis.svc_count, dis.bad_count,
            r3.wasm_bytes, r3.cold_ms, r3.node_json,
            r4.wasm_bytes, r4.cold_ms, r4.node_json,
            r5.wasm_bytes, r5.cold_ms, r5.node_json,
        },
    );
}
