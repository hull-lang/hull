//! Live Apple Silicon ARM64 Mach-O + Headless Chrome tests for M113:
//! Unmodified bare-metal `gen3` (M96 fixed-point binary, `sha256 === 2449e287...`, 0 `.dylib`)
//! compiles a 4th distinct real zero-dylib native tool — `html_from_gen3` (a complete
//! Slab-to-standalone-HTML5 interactive app compiler) — directly into an executable
//! Apple Silicon ARM64 Mach-O with ZERO Zig, ZERO LLVM, ZERO C compiler, ZERO linker,
//! and executes `./html_from_gen3` LIVE across CLI cases, validating every inline
//! `<script type="module">` with `node --check` AND verifying live DOM clicks (`0 -> 1 -> 0`,
//! `0` console/JS errors) in headless Chrome (`--headless=new`).

const std = @import("std");
const root = @import("root.zig");
const macho = @import("macho_enc.zig");
const wp = @import("core_web_proof.zig");
const mp3 = @import("core_macho_v3_proof.zig");
const html_v3_src = @import("core_gen3_html_src.zig");

const M113_DIR = ".hull/arm64-m113-html-from-gen3";
const GEN3_EXPECTED_SHA256 = "e04d81c1b1d85d0c4b88061223f848aabf05155be297b92725160b94ef624e9b";
const HTML_PROVENANCE = "<!DOCTYPE html>\n<!-- Compiled by html_from_gen3 (bare-metal ARM64, 0 dylib) -->\n";

const HtmlDisasmCounts = struct {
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

fn countDisasm(disasm: []const u8) HtmlDisasmCounts {
    var c: HtmlDisasmCounts = .{};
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
    try cwd.createDirPath(std.testing.io, M113_DIR);
    var dir = try cwd.openDir(std.testing.io, M113_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = sub_path, .data = data });
}

fn writeAndSign(gpa: std.mem.Allocator, bin_name: []const u8, macho_bytes: []const u8) ![]u8 {
    try writeFile(bin_name, macho_bytes);
    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ M113_DIR, bin_name });
    defer gpa.free(full_path);
    const ch = try root.runCapture(gpa, &.{ "chmod", "+x", full_path });
    defer gpa.free(ch.stdout);
    try std.testing.expectEqual(@as(u8, 0), ch.exit_code);
    const cs = try root.runCapture(gpa, &.{ "codesign", "-f", "-s", "-", full_path });
    defer gpa.free(cs.stdout);
    try std.testing.expectEqual(@as(u8, 0), cs.exit_code);
    return std.fmt.allocPrint(gpa, "./{s}", .{full_path});
}

fn checkEmbeddedModuleSyntax(gpa: std.mem.Allocator, mjs_name: []const u8, html: []const u8) !void {
    const script = wp.extractModuleScript(html) orelse return error.MissingModuleScript;
    try writeFile(mjs_name, script);
    const mjs_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ M113_DIR, mjs_name });
    defer gpa.free(mjs_path);
    const chk = try root.runCapture(gpa, &.{ "node", "--check", mjs_path });
    defer gpa.free(chk.stdout);
    try std.testing.expectEqual(@as(u8, 0), chk.exit_code);
}

const HtmlCaseResult = struct {
    html_bytes: usize,
    cold_ms: f64,
};

fn runHtmlCaseAndCheckSyntax(
    gpa: std.mem.Allocator,
    html_exec: []const u8,
    slab_path: []const u8,
    html_name: []const u8,
    mjs_name: []const u8,
    required_needles: []const []const u8,
) !HtmlCaseResult {
    const t0 = std.Io.Clock.now(.awake, std.testing.io);
    const run = try root.runCapture(gpa, &.{ html_exec, slab_path });
    const cold_ms: f64 = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    try std.testing.expect(std.mem.startsWith(u8, run.stdout, HTML_PROVENANCE));
    for (required_needles) |needle| {
        try std.testing.expect(std.mem.indexOf(u8, run.stdout, needle) != null);
    }
    try writeFile(html_name, run.stdout);
    try checkEmbeddedModuleSyntax(gpa, mjs_name, run.stdout);
    return .{ .html_bytes = run.stdout.len, .cold_ms = cold_ms };
}

test "M113 bare-metal gen3 compiles Slab-to-HTML5 app compiler (html_from_gen3, 0 dylib, live Chrome)" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    // 1. Audit HTML5 compiler source: every function <= 8 locals (fits X19..X28 cleanly)
    const audit = try mp3.auditMaxLocalsPerFn(gpa, html_v3_src.SLAB_GEN3_HTML_SOURCE, 8);
    try std.testing.expectEqual(@as(usize, 47), audit.fn_count);
    try std.testing.expect(audit.max_locals <= 8);

    // 2. Reproduce unmodified M96 fixed-point gen3 binary (gen1 -> gen2 -> gen3, exact SHA-256)
    try writeFile("v3_source.hull", mp3.SLAB_MACHO_V3_CORE_SOURCE);
    const v3_src_path = M113_DIR ++ "/v3_source.hull";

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

    // 3. Compile html_compiler_v3.hull directly with unmodified bare-metal ./gen3 -> html_from_gen3
    try writeFile("html_compiler_v3.hull", html_v3_src.SLAB_GEN3_HTML_SOURCE);
    const html_src_path = M113_DIR ++ "/html_compiler_v3.hull";

    const t_comp = std.Io.Clock.now(.awake, std.testing.io);
    const comp = try root.runCapture(gpa, &.{ gen3_exec, html_src_path });
    const compile_ms: f64 = @as(f64, @floatFromInt(t_comp.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(comp.stdout);
    try std.testing.expectEqual(@as(u8, 0), comp.exit_code);
    const html_raw = comp.stdout;
    try std.testing.expect(html_raw.len >= 16_400 and html_raw.len <= 81_936);

    // Verify Mach-O header, exact macho_enc parity, and zero libSystem/source embedding
    const hdr = try mp3.inspectMachO(html_raw);
    try std.testing.expectEqual(macho.MH_MAGIC_64, hdr.magic);
    try std.testing.expectEqual(macho.CPU_TYPE_ARM64, hdr.cputype);
    try std.testing.expectEqual(macho.MH_EXECUTE, hdr.filetype);
    try std.testing.expectEqual(@as(u32, 8), hdr.ncmds);
    try std.testing.expectEqual(@as(u32, 0), hdr.dylib_cmds);
    const ref_macho = try macho.emitMachOExecutable(gpa, html_raw[macho.TEXT_FILE_OFFSET..][0..@intCast(hdr.text_size)], &.{}, 0);
    defer gpa.free(ref_macho);
    try std.testing.expectEqualSlices(u8, ref_macho, html_raw);
    try std.testing.expect(std.mem.indexOf(u8, html_raw, "libSystem") == null);
    try std.testing.expect(std.mem.indexOf(u8, html_raw, "Counter") == null);
    try std.testing.expect(std.mem.indexOf(u8, html_raw, "ControlsState") == null);
    try std.testing.expect(std.mem.indexOf(u8, html_raw, "FieldGrid") == null);
    try std.testing.expect(std.mem.indexOf(u8, html_raw, "Particles") == null);
    try std.testing.expect(std.mem.indexOf(u8, html_raw, "FlowHud") == null);

    // 4. Sign html_from_gen3 and verify otool -L (0 .dylib) + otool -tv disassembly (0 bad)
    const html_exec = try writeAndSign(gpa, "html_from_gen3", html_raw);
    defer gpa.free(html_exec);
    const html_rel = M113_DIR ++ "/html_from_gen3";
    const html_stat = try cwd.statFile(std.testing.io, html_rel, .{});

    const otool_l = try root.runCapture(gpa, &.{ "otool", "-L", html_rel });
    defer gpa.free(otool_l.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_l.exit_code);
    const trimmed_otool_l = std.mem.trimEnd(u8, otool_l.stdout, "\r\n");
    try std.testing.expectEqualStrings(html_rel ++ ":", trimmed_otool_l);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, ".dylib") == null);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, "libSystem") == null);

    const otool_tv = try root.runCapture(gpa, &.{ "otool", "-tv", html_rel });
    defer gpa.free(otool_tv.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_tv.exit_code);
    const dis = countDisasm(otool_tv.stdout);
    try std.testing.expectEqual(@as(usize, @intCast(hdr.text_instructions)), dis.total_insts);
    try std.testing.expectEqual(@as(usize, 0), dis.bad_count);
    try std.testing.expect(dis.ldrb_count > 0 and dis.strb_count > 0 and dis.ldr_count > 0 and dis.str_count > 0 and dis.bl_count > 0 and dis.svc_count >= 6);
    try std.testing.expectEqual(@as(usize, 47), dis.ret_count);
    try std.testing.expectEqual(@as(usize, 47), dis.stp_frame_count);
    try std.testing.expectEqual(@as(usize, 47), dis.ldp_frame_count);

    // 5. Execute ./html_from_gen3 LIVE across negative & positive CLI cases + `node --check`
    const c1 = try root.runCapture(gpa, &.{html_exec});
    defer gpa.free(c1.stdout);
    try std.testing.expectEqual(@as(u8, 2), c1.exit_code);
    try std.testing.expectEqual(@as(usize, 0), c1.stdout.len);

    const c2 = try root.runCapture(gpa, &.{ html_exec, "/nonexistent/file.hull" });
    defer gpa.free(c2.stdout);
    try std.testing.expectEqual(@as(u8, 3), c2.exit_code);
    try std.testing.expectEqual(@as(usize, 0), c2.stdout.len);

    try writeFile("empty.hull", "// empty\n");
    const r_empty = try runHtmlCaseAndCheckSyntax(
        gpa, html_exec, M113_DIR ++ "/empty.hull", "empty.html", "empty_script.mjs",
        &.{ "const TABLE_NAMES = [];", "const ACTION_NAMES = [];", "return 0;" },
    );

    const r_cnt = try runHtmlCaseAndCheckSyntax(
        gpa, html_exec, "tests/fixtures/counter.hull", "counter.html", "counter_script.mjs",
        &.{ "--bg:#0b0f17", "<main id=\"slab-app\">", "data-action=\"increment\"", "data-action=\"reset\"", "data-cell=\"Counter.value\"", "window.__SLAB__" },
    );

    const r_ctl = try runHtmlCaseAndCheckSyntax(
        gpa, html_exec, "tests/fixtures/styled_controls.hull", "controls.html", "controls_script.mjs",
        &.{ "data-table=\"ControlsState\"", "data-action=\"open_dialog\"", "data-action=\"confirm_delete\"" },
    );

    const r_flow = try runHtmlCaseAndCheckSyntax(
        gpa, html_exec, "tests/fixtures/gpu_compute_flow.hull", "flow.html", "flow_script.mjs",
        &.{ "data-table=\"Particles\"", "data-table=\"FieldGrid\"", "data-table=\"FlowHud\"", "window.__SLAB__" },
    );

    // 6. LIVE Headless Chrome (`--headless=new`) CDP Verification on counter.html & flow.html
    const t_chr = std.Io.Clock.now(.awake, std.testing.io);
    const chrome_run = try root.runCapture(gpa, &.{ "node", "--input-type=module", "-e", wp.CHROME_VERIFY_SCRIPT, M113_DIR });
    const ms_chr: f64 = @as(f64, @floatFromInt(t_chr.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(chrome_run.stdout);
    try std.testing.expectEqual(@as(u8, 0), chrome_run.exit_code);

    const expected_chrome_json =
        "{\"ok\":true,\"counter\":{\"capacity\":1,\"before\":0,\"afterInc\":1,\"afterReset\":0,\"slabBytes\":8,\"consoleErrors\":0,\"jsErrors\":0}," ++
        "\"flow\":{\"tables\":3,\"actions\":5,\"slabBytes\":1572882,\"afterSet\":1,\"afterReset\":0,\"consoleErrors\":0,\"jsErrors\":0}}\n";
    try std.testing.expectEqualStrings(expected_chrome_json, chrome_run.stdout);

    std.debug.print(
        "\n[M113 Audit]  html_compiler_v3={d} B | {d} fns | max_locals={d} ({s}) | gen3_sha256={s}" ++
            "\n[M113 Output] html_from_gen3 raw={d} B | signed={d} B | __text={d} B ({d} insts) | compile={d:.2} ms" ++
            "\n[M113 otool]  -L=\"{s}\" (0 dylibs) | -tv: ldrb={d} strb={d} ldr={d} str={d} bl={d} ret={d} frames={d} svc={d} bad={d}" ++
            "\n[M113 CLI 1/6] no args -> exit 2" ++
            "\n[M113 CLI 2/6] /nonexistent/file.hull -> exit 3" ++
            "\n[M113 CLI 3/6] empty.hull -> {d} B .html ({d:.2} ms) | node --check OK" ++
            "\n[M113 CLI 4/6] tests/fixtures/counter.hull -> {d} B .html ({d:.2} ms) | node --check OK" ++
            "\n[M113 CLI 5/6] tests/fixtures/styled_controls.hull -> {d} B .html ({d:.2} ms) | node --check OK" ++
            "\n[M113 CLI 6/6] tests/fixtures/gpu_compute_flow.hull -> {d} B .html ({d:.2} ms) | node --check OK" ++
            "\n[M113 Headless Chrome (--headless=new)] {d:.1} ms | {s}",
        .{
            html_v3_src.SLAB_GEN3_HTML_SOURCE.len, audit.fn_count, audit.max_locals, audit.max_locals_fn, gen3_sha,
            html_raw.len, html_stat.size, hdr.text_size, hdr.text_instructions, compile_ms,
            trimmed_otool_l, dis.ldrb_count, dis.strb_count, dis.ldr_count, dis.str_count, dis.bl_count, dis.ret_count, dis.stp_frame_count, dis.svc_count, dis.bad_count,
            r_empty.html_bytes, r_empty.cold_ms,
            r_cnt.html_bytes, r_cnt.cold_ms,
            r_ctl.html_bytes, r_ctl.cold_ms,
            r_flow.html_bytes, r_flow.cold_ms,
            ms_chr, chrome_run.stdout,
        },
    );
}
