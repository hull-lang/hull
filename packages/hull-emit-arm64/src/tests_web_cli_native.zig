//! Live Apple Silicon ARM64 Mach-O + Headless Chrome tests for M73:
//! Direct ARM64 Mach-O Zero-Dylib Standalone Full-Stack HTML+CSS+JS App Compiler CLI
//! (`./slab-arm64-web <any-file.hull>`) with ZERO LLVM, ZERO C compiler, ZERO linker,
//! ZERO dylib dependencies, and live `--headless=new` Chrome CDP DOM + SoA verification.

const std = @import("std");
const root = @import("root.zig");
const wp = @import("core_web_proof.zig");

const WEB_DIR = ".hull/arm64-web-proof";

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

fn checkEmbeddedModuleSyntax(gpa: std.mem.Allocator, mjs_name: []const u8, html: []const u8) !void {
    const script = wp.extractModuleScript(html) orelse return error.MissingModuleScript;
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, WEB_DIR);
    var dir = try cwd.openDir(std.testing.io, WEB_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = mjs_name, .data = script });

    const mjs_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ WEB_DIR, mjs_name });
    defer gpa.free(mjs_path);
    const chk = try root.runCapture(gpa, &.{ "node", "--check", mjs_path });
    defer gpa.free(chk.stdout);
    try std.testing.expectEqual(@as(u8, 0), chk.exit_code);
}

test "M73 live Apple Silicon + Headless Chrome: ONE zero-dylib CLI (slab-arm64-web) on counter & gpu_compute_flow" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    // 1. Compile ONE standalone zero-dylib ARM64 Mach-O CLI binary deterministically
    const cli_bin_a = try wp.compileNativeWebCliMachO(gpa, wp.DEFAULT_CLI_IN_BUF, wp.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_bin_a);
    const cli_bin_b = try wp.compileNativeWebCliMachO(gpa, wp.DEFAULT_CLI_IN_BUF, wp.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_bin_b);
    try std.testing.expectEqualSlices(u8, cli_bin_a, cli_bin_b);

    // Raw Mach-O must stay compact (16,400–32,784 B) with ZERO embedded .hull source or libSystem
    try std.testing.expect(cli_bin_a.len >= 16_400 and cli_bin_a.len <= 32_784);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "Counter") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "Particles") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "FlowHud") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "libSystem") == null);

    const exec_path = try writeAndSign(gpa, WEB_DIR, "slab-arm64-web", cli_bin_a);
    defer gpa.free(exec_path);
    const signed_stat = try cwd.statFile(std.testing.io, WEB_DIR ++ "/slab-arm64-web", .{});

    // Prove ZERO dynamic library dependencies via `otool -L`
    const otool_l = try root.runCapture(gpa, &.{ "otool", "-L", WEB_DIR ++ "/slab-arm64-web" });
    defer gpa.free(otool_l.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_l.exit_code);
    const trimmed_otool = std.mem.trimEnd(u8, otool_l.stdout, "\r\n");
    try std.testing.expectEqualStrings(WEB_DIR ++ "/slab-arm64-web:", trimmed_otool);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, ".dylib") == null);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, "libSystem") == null);

    // CLI error handling: no args -> exit 2, missing file -> exit 3
    const r_noarg = try root.runCapture(gpa, &.{exec_path});
    defer gpa.free(r_noarg.stdout);
    try std.testing.expectEqual(@as(u8, 2), r_noarg.exit_code);
    const r_nofile = try root.runCapture(gpa, &.{ exec_path, "/nonexistent/m73_missing.hull" });
    defer gpa.free(r_nofile.stdout);
    try std.testing.expectEqual(@as(u8, 3), r_nofile.exit_code);

    // Empty .hull edge case -> valid HTML5 + empty tables/actions + 0 slab bytes
    {
        var dir = try cwd.openDir(std.testing.io, WEB_DIR, .{});
        defer dir.close(std.testing.io);
        try dir.writeFile(std.testing.io, .{ .sub_path = "empty.hull", .data = "// empty\n" });
    }
    const r_empty = try root.runCapture(gpa, &.{ exec_path, WEB_DIR ++ "/empty.hull" });
    defer gpa.free(r_empty.stdout);
    try std.testing.expectEqual(@as(u8, 0), r_empty.exit_code);
    try std.testing.expect(std.mem.startsWith(u8, r_empty.stdout, "<!DOCTYPE html>\n"));
    try std.testing.expect(std.mem.indexOf(u8, r_empty.stdout, "const TABLE_NAMES = [];") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_empty.stdout, "const ACTION_NAMES = [];") != null);
    try checkEmbeddedModuleSyntax(gpa, "empty_script.mjs", r_empty.stdout);

    // 2. Run `./slab-arm64-web tests/fixtures/counter.hull` -> write .hull/arm64-web-proof/counter.html
    const t_cnt = std.Io.Clock.now(.awake, std.testing.io);
    const r_cnt = try root.runCapture(gpa, &.{ exec_path, "tests/fixtures/counter.hull" });
    const ms_cnt: f64 = @as(f64, @floatFromInt(t_cnt.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(r_cnt.stdout);
    try std.testing.expectEqual(@as(u8, 0), r_cnt.exit_code);
    try std.testing.expect(std.mem.startsWith(u8, r_cnt.stdout, "<!DOCTYPE html>\n"));
    try std.testing.expect(std.mem.indexOf(u8, r_cnt.stdout, "--bg:#0b0f17") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_cnt.stdout, "<main id=\"slab-app\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_cnt.stdout, "data-action=\"increment\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_cnt.stdout, "data-action=\"reset\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_cnt.stdout, "window.__SLAB__") != null);
    try checkEmbeddedModuleSyntax(gpa, "counter_script.mjs", r_cnt.stdout);

    // 3. Run `./slab-arm64-web tests/fixtures/gpu_compute_flow.hull` -> write .hull/arm64-web-proof/flow.html
    const t_flow = std.Io.Clock.now(.awake, std.testing.io);
    const r_flow = try root.runCapture(gpa, &.{ exec_path, "tests/fixtures/gpu_compute_flow.hull" });
    const ms_flow: f64 = @as(f64, @floatFromInt(t_flow.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(r_flow.stdout);
    try std.testing.expectEqual(@as(u8, 0), r_flow.exit_code);
    try std.testing.expect(std.mem.startsWith(u8, r_flow.stdout, "<!DOCTYPE html>\n"));
    try std.testing.expect(std.mem.indexOf(u8, r_flow.stdout, "data-table=\"Particles\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_flow.stdout, "data-table=\"FieldGrid\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_flow.stdout, "data-table=\"FlowHud\"") != null);
    try checkEmbeddedModuleSyntax(gpa, "flow_script.mjs", r_flow.stdout);

    {
        var dir = try cwd.openDir(std.testing.io, WEB_DIR, .{});
        defer dir.close(std.testing.io);
        try dir.writeFile(std.testing.io, .{ .sub_path = "counter.html", .data = r_cnt.stdout });
        try dir.writeFile(std.testing.io, .{ .sub_path = "flow.html", .data = r_flow.stdout });
    }

    // 4. Forced stack-spill binary must emit byte-exact identical HTML on both files
    const cli_stk = try wp.compileNativeWebCliMachO(gpa, wp.DEFAULT_CLI_IN_BUF, wp.DEFAULT_CLI_OUT_BUF, true);
    defer gpa.free(cli_stk);
    const stk_path = try writeAndSign(gpa, WEB_DIR, "slab-arm64-web-stk", cli_stk);
    defer gpa.free(stk_path);
    const r_cnt_stk = try root.runCapture(gpa, &.{ stk_path, "tests/fixtures/counter.hull" });
    defer gpa.free(r_cnt_stk.stdout);
    try std.testing.expectEqual(@as(u8, 0), r_cnt_stk.exit_code);
    try std.testing.expectEqualSlices(u8, r_cnt.stdout, r_cnt_stk.stdout);
    const r_flow_stk = try root.runCapture(gpa, &.{ stk_path, "tests/fixtures/gpu_compute_flow.hull" });
    defer gpa.free(r_flow_stk.stdout);
    try std.testing.expectEqual(@as(u8, 0), r_flow_stk.exit_code);
    try std.testing.expectEqualSlices(u8, r_flow.stdout, r_flow_stk.stdout);

    // 5. LIVE Headless Chrome (`--headless=new`) CDP Verification on BOTH counter.html & flow.html
    const t_chr = std.Io.Clock.now(.awake, std.testing.io);
    const chrome_run = try root.runCapture(gpa, &.{ "node", "--input-type=module", "-e", wp.CHROME_VERIFY_SCRIPT, WEB_DIR });
    const ms_chr: f64 = @as(f64, @floatFromInt(t_chr.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(chrome_run.stdout);
    try std.testing.expectEqual(@as(u8, 0), chrome_run.exit_code);

    const expected_chrome_json =
        "{\"ok\":true,\"counter\":{\"capacity\":1,\"before\":0,\"afterInc\":1,\"afterReset\":0,\"slabBytes\":8,\"consoleErrors\":0,\"jsErrors\":0}," ++
        "\"flow\":{\"tables\":3,\"actions\":5,\"slabBytes\":1572882,\"afterSet\":1,\"afterReset\":0,\"consoleErrors\":0,\"jsErrors\":0}}\n";
    try std.testing.expectEqualStrings(expected_chrome_json, chrome_run.stdout);

    const counter_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/counter.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(counter_src);
    const flow_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/gpu_compute_flow.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(flow_src);

    std.debug.print(
        "\n[M73 Standalone ARM64 Web CLI Binary] raw={d} B | signed={d} B | otool -L=\"{s}\" (0 dylibs)" ++
            "\n[M73 CLI counter.hull] {d} B -> {d} B HTML5 app | cold={d:.2} ms" ++
            "\n[M73 CLI gpu_compute_flow.hull] {d} B -> {d} B HTML5 app | cold={d:.2} ms" ++
            "\n[M73 Headless Chrome (--headless=new)] {d:.1} ms | {s}",
        .{
            cli_bin_a.len,
            signed_stat.size,
            trimmed_otool,
            counter_src.len,
            r_cnt.stdout.len,
            ms_cnt,
            flow_src.len,
            r_flow.stdout.len,
            ms_flow,
            ms_chr,
            chrome_run.stdout,
        },
    );
}
