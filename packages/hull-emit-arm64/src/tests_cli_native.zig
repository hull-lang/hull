//! Live Apple Silicon ARM64 Mach-O tests for M69:
//! Direct ARM64 Mach-O Darwin CLI File-I/O Runtime (`argc`/`argv` + `SYS_open`/`SYS_read`/
//! `SYS_close`) & Real Standalone General-Purpose Native ARM64 CLI Compiler Binary
//! (`./slab-arm64-js <any-file.hull>`) with ZERO embedded source and ZERO dylib dependencies.

const std = @import("std");
const root = @import("root.zig");
const ep = @import("core_e2e_proof.zig");

const CLI_DIR = ".hull/arm64-cli-proof";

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

fn writeJsAndVerifyNode(
    gpa: std.mem.Allocator,
    js_filename: []const u8,
    js_bytes: []const u8,
    verify_script: []const u8,
) ![]u8 {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, CLI_DIR);
    var dir = try cwd.openDir(std.testing.io, CLI_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = js_filename, .data = js_bytes });

    const js_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ CLI_DIR, js_filename });
    defer gpa.free(js_path);

    const chk = try root.runCapture(gpa, &.{ "node", "--check", js_path });
    defer gpa.free(chk.stdout);
    try std.testing.expectEqual(@as(u8, 0), chk.exit_code);

    const run = try root.runCapture(gpa, &.{ "node", "--input-type=module", "-e", verify_script });
    errdefer gpa.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    return run.stdout;
}

test "M69: Darwin ARM64 CLI argc/argv + SYS_open/SYS_read/SYS_close runtime & validation checks" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    const probe_src =
        \\fn checksum_file(ptr: i64, len: i64) -> i64 {
        \\  let mut i: i64 = 0
        \\  let mut acc: i64 = len * 1000000
        \\  while (i < len) {
        \\    acc += byte_at(ptr, i)
        \\    i += 1
        \\  }
        \\  return acc
        \\}
    ;

    // Validation: `read_cli_file` + `const_slice` must be rejected; arity mismatch rejected
    try std.testing.expectError(
        error.ConflictingInputMode,
        root.compileCoreToMachO(gpa, probe_src, .{
            .calls = &.{.{
                .fn_name = "checksum_file",
                .const_slice = "abc",
                .read_cli_file = true,
            }},
        }),
    );
    try std.testing.expectError(
        error.ArityMismatch,
        root.compileCoreToMachO(gpa, "fn bad(x: i64) -> i64 { return x }", .{
            .calls = &.{.{ .fn_name = "bad", .read_cli_file = true }},
        }),
    );

    // Compile CLI checksum probe with default in_buf_size (0 -> 262,144 B)
    const probe_bin = try root.compileCoreToMachO(gpa, probe_src, .{
        .calls = &.{.{ .fn_name = "checksum_file", .read_cli_file = true }},
    });
    defer gpa.free(probe_bin);

    const exec_path = try writeAndSign(gpa, CLI_DIR, "cli_checksum_probe", probe_bin);
    defer gpa.free(exec_path);

    // 1. Missing CLI arg -> exit code 2
    const r_noarg = try root.runCapture(gpa, &.{exec_path});
    defer gpa.free(r_noarg.stdout);
    try std.testing.expectEqual(@as(u8, 2), r_noarg.exit_code);
    try std.testing.expectEqual(@as(usize, 0), r_noarg.stdout.len);

    // 2. Nonexistent file -> SYS_open fails -> exit code 3
    const r_nofile = try root.runCapture(gpa, &.{ exec_path, "/nonexistent/m69_missing.hull" });
    defer gpa.free(r_nofile.stdout);
    try std.testing.expectEqual(@as(u8, 3), r_nofile.exit_code);
    try std.testing.expectEqual(@as(usize, 0), r_nofile.stdout.len);

    // 3. Directory path -> SYS_open succeeds, SYS_read EISDIR -> clean SYS_close + exit code 4
    const r_dir = try root.runCapture(gpa, &.{ exec_path, CLI_DIR });
    defer gpa.free(r_dir.stdout);
    try std.testing.expectEqual(@as(u8, 4), r_dir.exit_code);

    // 4. Empty 0-byte file -> exit code 0, checksum == 0
    {
        var dir = try cwd.openDir(std.testing.io, CLI_DIR, .{});
        defer dir.close(std.testing.io);
        try dir.writeFile(std.testing.io, .{ .sub_path = "empty_input.hull", .data = "" });
    }
    const r_empty = try root.runCapture(gpa, &.{ exec_path, CLI_DIR ++ "/empty_input.hull" });
    defer gpa.free(r_empty.stdout);
    try std.testing.expectEqual(@as(u8, 0), r_empty.exit_code);
    try std.testing.expectEqualStrings("0\n", r_empty.stdout);

    // 5. Real file: tests/fixtures/counter.hull -> exact len*1e6 + sum(bytes)
    const counter_bytes = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/counter.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(counter_bytes);
    var expected_sum: i64 = @as(i64, @intCast(counter_bytes.len)) * 1_000_000;
    for (counter_bytes) |b| expected_sum += b;
    const expected_str = try std.fmt.allocPrint(gpa, "{d}\n", .{expected_sum});
    defer gpa.free(expected_str);

    const r_ok = try root.runCapture(gpa, &.{ exec_path, "tests/fixtures/counter.hull" });
    defer gpa.free(r_ok.stdout);
    try std.testing.expectEqual(@as(u8, 0), r_ok.exit_code);
    try std.testing.expectEqualStrings(expected_str, r_ok.stdout);
}

test "M69 live Apple Silicon: ONE standalone native ARM64 CLI compiler (slab-arm64-js) across 5 real CLI invocations" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    // Compile ONE standalone general-purpose native ARM64 CLI compiler binary (ZERO embedded source!)
    const cli_bin_a = try ep.compileNativeCliMachO(gpa, ep.DEFAULT_CLI_IN_BUF, ep.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_bin_a);
    const cli_bin_b = try ep.compileNativeCliMachO(gpa, ep.DEFAULT_CLI_IN_BUF, ep.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_bin_b);
    try std.testing.expectEqualSlices(u8, cli_bin_a, cli_bin_b);

    // Prove ZERO embedded .hull source strings exist inside the Mach-O binary
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "Counter") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "ControlsState") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "Particles") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "FlowHud") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_bin_a, "libSystem") == null);

    const exec_path = try writeAndSign(gpa, CLI_DIR, "slab-arm64-js", cli_bin_a);
    defer gpa.free(exec_path);

    const signed_stat = try cwd.statFile(std.testing.io, CLI_DIR ++ "/slab-arm64-js", .{});

    // Prove ZERO dynamic library dependencies via `otool -L` (not even libSystem.B.dylib!)
    const otool_l = try root.runCapture(gpa, &.{ "otool", "-L", CLI_DIR ++ "/slab-arm64-js" });
    defer gpa.free(otool_l.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_l.exit_code);
    const trimmed_otool = std.mem.trimEnd(u8, otool_l.stdout, "\r\n");
    try std.testing.expectEqualStrings(CLI_DIR ++ "/slab-arm64-js:", trimmed_otool);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, ".dylib") == null);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, "libSystem") == null);

    // Invocation 1: `./slab-arm64-js` (no args) -> exit code 2
    const inv1 = try root.runCapture(gpa, &.{exec_path});
    defer gpa.free(inv1.stdout);
    try std.testing.expectEqual(@as(u8, 2), inv1.exit_code);
    try std.testing.expectEqual(@as(usize, 0), inv1.stdout.len);

    // Invocation 2: `./slab-arm64-js /nonexistent/file.hull` -> exit code 3
    const inv2 = try root.runCapture(gpa, &.{ exec_path, "/nonexistent/file.hull" });
    defer gpa.free(inv2.stdout);
    try std.testing.expectEqual(@as(u8, 3), inv2.exit_code);
    try std.testing.expectEqual(@as(usize, 0), inv2.stdout.len);

    // Invocation 3: `./slab-arm64-js tests/fixtures/counter.hull` -> exit 0 + node --check + ESM parity
    const t3 = std.Io.Clock.now(.awake, std.testing.io);
    const inv3 = try root.runCapture(gpa, &.{ exec_path, "tests/fixtures/counter.hull" });
    const ms3: f64 = @as(f64, @floatFromInt(t3.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(inv3.stdout);
    try std.testing.expectEqual(@as(u8, 0), inv3.exit_code);
    try std.testing.expect(std.mem.startsWith(u8, inv3.stdout, "// Compiled directly by Slab Native ARM64 Compiler\n"));

    const counter_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/counter.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(counter_src);
    const counter_check = try ep.buildStage0ParityNodeScript(gpa, counter_src, "./" ++ CLI_DIR ++ "/cli_counter.mjs");
    defer gpa.free(counter_check.script);
    try std.testing.expectEqual(@as(usize, 1), counter_check.table_count);
    try std.testing.expectEqual(@as(usize, 2), counter_check.column_count);
    try std.testing.expectEqual(@as(usize, 2), counter_check.action_count);
    try std.testing.expectEqual(@as(usize, 8), counter_check.expected_hull_bytes);
    const counter_node = try writeJsAndVerifyNode(gpa, "cli_counter.mjs", inv3.stdout, counter_check.script);
    defer gpa.free(counter_node);
    try std.testing.expectEqualStrings("{\"ok\":true,\"tables\":1,\"actions\":2,\"slabBytes\":8}\n", counter_node);

    // Invocation 4: `./slab-arm64-js tests/fixtures/styled_controls.hull` -> exit 0 + node --check + ESM parity
    const t4 = std.Io.Clock.now(.awake, std.testing.io);
    const inv4 = try root.runCapture(gpa, &.{ exec_path, "tests/fixtures/styled_controls.hull" });
    const ms4: f64 = @as(f64, @floatFromInt(t4.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(inv4.stdout);
    try std.testing.expectEqual(@as(u8, 0), inv4.exit_code);

    const controls_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/styled_controls.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(controls_src);
    const controls_check = try ep.buildStage0ParityNodeScript(gpa, controls_src, "./" ++ CLI_DIR ++ "/cli_controls.mjs");
    defer gpa.free(controls_check.script);
    try std.testing.expectEqual(@as(usize, 1), controls_check.table_count);
    try std.testing.expectEqual(@as(usize, 4), controls_check.column_count);
    try std.testing.expectEqual(@as(usize, 5), controls_check.action_count);
    try std.testing.expectEqual(@as(usize, 7), controls_check.expected_hull_bytes);
    const controls_node = try writeJsAndVerifyNode(gpa, "cli_controls.mjs", inv4.stdout, controls_check.script);
    defer gpa.free(controls_node);
    try std.testing.expectEqualStrings("{\"ok\":true,\"tables\":1,\"actions\":5,\"slabBytes\":7}\n", controls_node);

    // Invocation 5: `./slab-arm64-js tests/fixtures/gpu_compute_flow.hull` -> exit 0 + node --check + ESM parity
    const t5 = std.Io.Clock.now(.awake, std.testing.io);
    const inv5 = try root.runCapture(gpa, &.{ exec_path, "tests/fixtures/gpu_compute_flow.hull" });
    const ms5: f64 = @as(f64, @floatFromInt(t5.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(inv5.stdout);
    try std.testing.expectEqual(@as(u8, 0), inv5.exit_code);

    const gpu_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/gpu_compute_flow.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(gpu_src);
    const gpu_check = try ep.buildStage0ParityNodeScript(gpa, gpu_src, "./" ++ CLI_DIR ++ "/cli_gpu_compute_flow.mjs");
    defer gpa.free(gpu_check.script);
    try std.testing.expectEqual(@as(usize, 3), gpu_check.table_count);
    try std.testing.expectEqual(@as(usize, 14), gpu_check.column_count);
    try std.testing.expectEqual(@as(usize, 5), gpu_check.action_count);
    try std.testing.expectEqual(@as(usize, 1572882), gpu_check.expected_hull_bytes);
    const gpu_node = try writeJsAndVerifyNode(gpa, "cli_gpu_compute_flow.mjs", inv5.stdout, gpu_check.script);
    defer gpa.free(gpu_node);
    try std.testing.expectEqualStrings("{\"ok\":true,\"tables\":3,\"actions\":5,\"slabBytes\":1572882}\n", gpu_node);

    // Forced stack-spill CLI binary must emit byte-exact identical JS for gpu_compute_flow.hull
    const cli_stk = try ep.compileNativeCliMachO(gpa, ep.DEFAULT_CLI_IN_BUF, ep.DEFAULT_CLI_OUT_BUF, true);
    defer gpa.free(cli_stk);
    const stk_path = try writeAndSign(gpa, CLI_DIR, "slab-arm64-js-stk", cli_stk);
    defer gpa.free(stk_path);
    const inv5_stk = try root.runCapture(gpa, &.{ stk_path, "tests/fixtures/gpu_compute_flow.hull" });
    defer gpa.free(inv5_stk.stdout);
    try std.testing.expectEqual(@as(u8, 0), inv5_stk.exit_code);
    try std.testing.expectEqualSlices(u8, inv5.stdout, inv5_stk.stdout);

    std.debug.print(
        "\n[M69 Standalone ARM64 CLI Binary] raw={d} B | signed={d} B | otool -L=\"{s}\" (0 dylibs)" ++
            "\n[M69 CLI 1/5] no args -> exit 2" ++
            "\n[M69 CLI 2/5] /nonexistent/file.hull -> exit 3" ++
            "\n[M69 CLI 3/5] tests/fixtures/counter.hull ({d} B -> {d} B JS, 1 tbl/2 col/2 act/8 B slab) cold={d:.2} ms" ++
            "\n[M69 CLI 4/5] tests/fixtures/styled_controls.hull ({d} B -> {d} B JS, 1 tbl/4 col/5 act/7 B slab) cold={d:.2} ms" ++
            "\n[M69 CLI 5/5] tests/fixtures/gpu_compute_flow.hull ({d} B -> {d} B JS, 3 tbl/14 col/5 act/1572882 B slab) cold={d:.2} ms\n",
        .{
            cli_bin_a.len,
            signed_stat.size,
            trimmed_otool,
            counter_src.len,
            inv3.stdout.len,
            ms3,
            controls_src.len,
            inv4.stdout.len,
            ms4,
            gpu_src.len,
            inv5.stdout.len,
            ms5,
        },
    );
}
