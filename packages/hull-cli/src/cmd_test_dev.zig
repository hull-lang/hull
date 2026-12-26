//! CLI subcommands: `test` (inline simulator + optimistic rebasing fuzzer)
//! and `dev` (zero-dep HTTP/1.1 + WebSocket HMR dev server).

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const trace = @import("hull_trace");
const syntax = @import("hull_syntax");
const verify_mod = @import("hull_verify");
const sim_mod = @import("hull_sim");
const slab_dev = @import("hull_dev");
const headless = @import("hull_headless");
const cli = @import("main.zig");
const cli_args = @import("cli_args.zig");
const config_loader = @import("config_loader.zig");
const module_loader = @import("module_loader.zig");
const json_out = @import("json_out.zig");

fn loadDevSource(io: Io, gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    var linked = try module_loader.loadLinkedSource(io, gpa, path, null);
    defer linked.deinitMeta(gpa);
    return linked.source;
}

fn loadDevSourceDiag(io: Io, gpa: std.mem.Allocator, path: []const u8, out_diag: *slab_dev.LoadDiag) ![]u8 {
    var load_err: module_loader.LoadErrorInfo = .{};
    defer load_err.deinit(gpa);
    var linked = module_loader.loadLinkedSource(io, gpa, path, &load_err) catch |err| {
        const meta = json_out.resolveLoadError(err, &load_err);
        out_diag.code = gpa.dupe(u8, meta.code) catch null;
        out_diag.file = gpa.dupe(u8, meta.file orelse path) catch null;
        out_diag.line = meta.line;
        out_diag.col = meta.col;
        out_diag.message = gpa.dupe(u8, meta.message) catch null;
        out_diag.tip = gpa.dupe(u8, meta.tip) catch null;
        return err;
    };
    defer linked.deinitMeta(gpa);
    return linked.source;
}

fn loadDevVerifyOptions(io: Io, gpa: std.mem.Allocator, path: []const u8) !verify_mod.VerifyOptions {
    var cfg = try config_loader.loadNearestConfig(io, gpa, path);
    defer cfg.deinit(gpa);
    var opts = cfg.toVerifyOptions();
    if (sys.realPathAlloc(io, gpa, path)) |canon| {
        defer gpa.free(canon);
        opts.entry_is_external = verify_mod.lint_file_size.isExternalDepPath(canon);
    } else |_| {}
    return opts;
}

fn hasOptimisticAction(unit: *const syntax.ParsedUnit) bool {
    const kinds = unit.parse.decls.items(.kind);
    const optimistic = unit.parse.decls.items(.is_optimistic);
    for (kinds, optimistic) |k, is_opt| {
        if (k == .action and is_opt) return true;
    }
    return false;
}

pub fn runTest(io: Io, gpa: std.mem.Allocator, raw_args: []const []const u8, stdout: anytype, tracer: ?*trace.Tracer) !u8 {
    if (cli_args.hasHelpFlag(raw_args)) {
        try cli_args.printSubcommandHelp(stdout, .@"test");
        return 0;
    }
    const json_mode = json_out.hasFlag(raw_args, "--json");
    var norm = switch (try cli_args.normalizeArgs(gpa, raw_args, &.{})) {
        .ok => |n| n,
        .missing_value => |flag| {
            try cli_args.writeMissingValueError(stdout, json_mode, flag, "test");
            return 1;
        },
    };
    defer norm.deinit(gpa);
    const args = norm.items;
    var headless_mode = false;
    var parallel_mode = false;
    var files: std.ArrayList([]const u8) = .empty;
    defer files.deinit(gpa);

    for (args) |a| {
        if (cli.isGlobalFlag(a) or std.mem.eql(u8, a, "--json")) continue;
        if (std.mem.eql(u8, a, "--headless")) {
            headless_mode = true;
        } else if (std.mem.eql(u8, a, "--parallel")) {
            parallel_mode = true;
        } else if (std.mem.startsWith(u8, a, "-")) {
            try json_out.writeCliError(stdout, json_mode, "E_CLI_ARGS", "", 1, 1, "unknown flag for `hull test`", "Use `--headless`, `--parallel`, `--json`, or `--debug`.");
            return 1;
        } else {
            try files.append(gpa, a);
        }
    }
    if (files.items.len == 0) {
        try json_out.writeCliError(stdout, json_mode, "E_CLI_ARGS", "", 1, 1, "`hull test` requires at least one `.hull` file", "Pass one or more `.hull` paths: `hull test --headless --parallel app.hull`.");
        return 1;
    }

    if (headless_mode) {
        const tok = if (tracer) |tr| tr.begin("headless_suite", "headless") else undefined;
        var rep = try headless.parallel_runner.runSuite(gpa, io, files.items, .{
            .parallel = parallel_mode,
            .load_source = &loadDevSource,
        });
        defer rep.deinit(gpa);
        if (tracer) |tr| try tr.end(gpa, tok);

        if (json_mode) {
            try headless.parallel_runner.writeSuiteJson(&rep, stdout);
        } else {
            try headless.parallel_runner.writeSuiteHuman(&rep, stdout);
        }
        return if (rep.failed > 0) 1 else 0;
    }

    var any_fail = false;
    const multi_json = json_mode and files.items.len > 1;
    if (multi_json) try stdout.writeAll("[\n");
    for (files.items, 0..) |path, file_idx| {
        const t0 = sys.nowMonotonic(io);
        var load_err: module_loader.LoadErrorInfo = .{};
        defer load_err.deinit(gpa);
        var linked = module_loader.loadLinkedSource(io, gpa, path, &load_err) catch |err| {
            const meta = json_out.resolveLoadError(err, &load_err);
            if (json_mode) {
                if (file_idx > 0) try stdout.writeAll(",\n");
                if (multi_json) try stdout.writeAll("  ");
                try json_out.writeJsonKv(stdout, "{\"ok\":false,\"file\":", path);
                try json_out.writeJsonKv(stdout, ",\"passed\":0,\"failed\":1,\"code\":", meta.code);
                try stdout.print(",\"line\":{d},\"col\":{d},\"error\":", .{ meta.line, meta.col });
                try json_out.writeJsonStr(stdout, meta.message);
                try json_out.writeJsonKv(stdout, ",\"tip\":", meta.tip);
                try stdout.writeByte('}');
                if (!multi_json) try stdout.writeByte('\n');
            } else {
                try stdout.print("error[{s}] {s}:{d}:{d}: {s}\n  tip: {s}\n", .{ meta.code, path, meta.line, meta.col, meta.message, meta.tip });
            }
            any_fail = true;
            continue;
        };
        defer linked.deinit(gpa);
        const src = linked.source;
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);

        const sim_tok = if (tracer) |tr| tr.begin("sim_test", "sim") else undefined;
        const rep = try sim_mod.sim_soa.runInlineTests(gpa, src, &unit);
        if (tracer) |tr| try tr.end(gpa, sim_tok);
        if (rep.failed > 0) any_fail = true;

        var opt_rep: ?sim_mod.net_sim.FuzzReport = null;
        var opt_err: ?anyerror = null;
        if (hasOptimisticAction(&unit)) {
            const net_tok = if (tracer) |tr| tr.begin("net_sim_fuzz", "sim") else undefined;
            if (sim_mod.net_sim.fuzzOptimisticRebasing(gpa, 0x5eedcafe, 500)) |frep| {
                opt_rep = frep;
            } else |err| {
                opt_err = err;
                any_fail = true;
            }
            if (tracer) |tr| try tr.end(gpa, net_tok);
        }

        const elapsed_us = sys.elapsedUs(io, t0);
        if (json_mode) {
            if (file_idx > 0) try stdout.writeAll(",\n");
            if (multi_json) try stdout.writeAll("  ");
            try stdout.print("{{\"ok\":{s},\"file\":", .{if (rep.failed == 0 and opt_err == null) "true" else "false"});
            try json_out.writeJsonStr(stdout, path);
            try stdout.print(
                ",\"passed\":{d},\"failed\":{d},\"first_fail_line\":{d},\"elapsed_us\":{d}",
                .{ rep.passed, rep.failed, rep.first_fail_line, elapsed_us },
            );
            if (opt_rep) |frep| {
                try stdout.print(
                    ",\"optimistic_rebasing\":{{\"ok\":true,\"iterations\":{d},\"ops\":{d},\"committed\":{d},\"rolled_back\":{d},\"timed_out\":{d}}}",
                    .{ frep.iterations, frep.ops_issued, frep.committed, frep.rolled_back, frep.timed_out },
                );
            } else if (opt_err) |err| {
                try json_out.writeJsonKv(stdout, ",\"optimistic_rebasing\":{\"ok\":false,\"error\":", @errorName(err));
                try stdout.writeByte('}');
            }
            try stdout.writeByte('}');
            if (!multi_json) try stdout.writeByte('\n');
        } else {
            try stdout.print(
                "test {s}: {d} passed, {d} failed (fail_line={d}, lhs={d}, rhs={d}, {d} us)\n",
                .{ path, rep.passed, rep.failed, rep.first_fail_line, rep.fail_lhs, rep.fail_rhs, elapsed_us },
            );
            if (opt_rep) |frep| {
                try stdout.print(
                    "  optimistic rebasing verified: {d} permutations ({d} ops, {d} committed, {d} rolled_back, {d} timed_out, 0 drift)\n",
                    .{ frep.iterations, frep.ops_issued, frep.committed, frep.rolled_back, frep.timed_out },
                );
            } else if (opt_err) |err| {
                try stdout.print("  error[E_OPTIMISTIC_FUZZ]: optimistic rebasing failed: {s}\n", .{@errorName(err)});
            }
        }
    }
    if (multi_json) try stdout.writeAll("\n]\n");
    return if (any_fail) 1 else 0;
}

pub fn runDev(io: Io, gpa: std.mem.Allocator, raw_args: []const []const u8, stdout: anytype) !u8 {
    if (cli_args.hasHelpFlag(raw_args)) {
        try cli_args.printSubcommandHelp(stdout, .dev);
        return 0;
    }
    var norm = switch (try cli_args.normalizeArgs(gpa, raw_args, &.{ "--port", "--host" })) {
        .ok => |n| n,
        .missing_value => |flag| {
            try cli_args.writeMissingValueError(stdout, false, flag, "dev");
            return 1;
        },
    };
    defer norm.deinit(gpa);
    const args = norm.items;
    var entry_path: ?[]const u8 = null;
    var port: u16 = 4173;
    var host: []const u8 = "127.0.0.1";

    for (args) |a| {
        if (cli.isGlobalFlag(a)) continue;
        if (std.mem.startsWith(u8, a, "--port=")) {
            const val = a["--port=".len..];
            port = std.fmt.parseInt(u16, val, 10) catch {
                try stdout.print("error[E_CLI_ARGS]: invalid --port=`{s}` (expected 0..65535)\n", .{val});
                return 1;
            };
        } else if (std.mem.startsWith(u8, a, "--host=")) {
            host = a["--host=".len..];
        } else {
            entry_path = a;
        }
    }

    const path = entry_path orelse {
        try stdout.writeAll("error[E_CLI_ARGS]: `hull dev` requires a `.hull` entry file\n");
        return 1;
    };

    var load_err: module_loader.LoadErrorInfo = .{};
    defer load_err.deinit(gpa);
    var initial = module_loader.loadLinkedSource(io, gpa, path, &load_err) catch |err| {
        const detail = load_err.message orelse @errorName(err);
        try stdout.print("error[E_MODULE_LOAD] {s}: {s}\n", .{ path, detail });
        return 1;
    };
    initial.deinit(gpa);

    try stdout.print(
        "slab dev: serving {s} at http://{s}:{d}/ (HMR ws://{s}:{d}/__hull_hmr)\n",
        .{ path, host, port, host, port },
    );
    try stdout.flush();

    try slab_dev.serve(io, gpa, .{
        .entry_path = path,
        .port = port,
        .host = host,
        .load_source = &loadDevSource,
        .load_source_diag = &loadDevSourceDiag,
        .load_verify_options = &loadDevVerifyOptions,
    });
    return 0;
}

pub fn runRender(io: Io, gpa: std.mem.Allocator, raw_args: []const []const u8, stdout: anytype, tracer: ?*trace.Tracer) !u8 {
    if (cli_args.hasHelpFlag(raw_args)) {
        try cli_args.printSubcommandHelp(stdout, .render);
        return 0;
    }
    var norm = switch (try cli_args.normalizeArgs(gpa, raw_args, &.{ "--width", "--height" })) {
        .ok => |n| n,
        .missing_value => |flag| {
            try cli_args.writeMissingValueError(stdout, json_out.hasFlag(raw_args, "--json") or json_out.hasFlag(raw_args, "--a11y-json"), flag, "render");
            return 1;
        },
    };
    defer norm.deinit(gpa);
    const args = norm.items;
    var entry_path: ?[]const u8 = null;
    var svg_out: ?[]const u8 = null;
    var svg_stdout = false;
    var a11y_json = false;
    var is_dark = false;
    var vp: headless.Viewport = .{ .w = 1280, .h = 800 };

    for (args) |a| {
        if (cli.isGlobalFlag(a)) continue;
        if (std.mem.eql(u8, a, "--svg")) {
            svg_stdout = true;
        } else if (std.mem.startsWith(u8, a, "--svg=")) {
            svg_out = a["--svg=".len..];
        } else if (std.mem.eql(u8, a, "--a11y-json") or std.mem.eql(u8, a, "--json")) {
            a11y_json = true;
        } else if (std.mem.eql(u8, a, "--dark")) {
            is_dark = true;
        } else if (std.mem.startsWith(u8, a, "--width=")) {
            vp.w = std.fmt.parseFloat(f32, a["--width=".len..]) catch vp.w;
        } else if (std.mem.startsWith(u8, a, "--height=")) {
            vp.h = std.fmt.parseFloat(f32, a["--height=".len..]) catch vp.h;
        } else {
            entry_path = a;
        }
    }

    const path = entry_path orelse {
        try stdout.writeAll("error[E_CLI_ARGS]: `hull render` requires a `.hull` file\n");
        return 1;
    };

    const t0 = sys.nowMonotonic(io);
    var load_err: module_loader.LoadErrorInfo = .{};
    defer load_err.deinit(gpa);
    var linked = module_loader.loadLinkedSource(io, gpa, path, &load_err) catch |err| {
        const detail = load_err.message orelse @errorName(err);
        try stdout.print("error[E_MODULE_LOAD] {s}: {s}\n", .{ path, detail });
        return 1;
    };
    defer linked.deinit(gpa);

    var unit = try syntax.parseUnit(gpa, linked.source);
    defer unit.deinit(gpa);
    if (unit.parse.diagnostics.items.len > 0) {
        try stdout.print("error[E_PARSE] {s}: {d} syntax error(s)\n", .{ path, unit.parse.diagnostics.items.len });
        return 1;
    }

    var cfg_err: config_loader.ConfigErrorInfo = .{};
    defer cfg_err.deinit(gpa);
    var cfg = config_loader.loadNearestConfigWithError(io, gpa, path, &cfg_err) catch |err| {
        if (err == error.InvalidConfig) {
            try stdout.print("error[E_CONFIG] {s}:{d}:{d}: {s}\n", .{ cfg_err.path orelse ".config.hull", cfg_err.line, cfg_err.col, cfg_err.message orelse "invalid .config.hull" });
            return 1;
        }
        return err;
    };
    defer cfg.deinit(gpa);
    var verify_opts = cfg.toVerifyOptions();
    linked.applyToVerifyOptions(&verify_opts);
    var vrep = try verify_mod.verifyWithOptions(gpa, linked.source, &unit, verify_opts);
    defer vrep.deinit(gpa);
    var verify_errs: usize = 0;
    for (vrep.diagnostics.items) |d| if (!d.isWarning()) { verify_errs += 1; };
    if (verify_errs > 0) {
        for (vrep.diagnostics.items) |d| {
            const loc = linked.mapLine(path, d.line);
            const sev: []const u8 = if (d.isWarning()) "warning" else "error";
            try stdout.print("{s}[{s}] {s}:{d}:{d}: {s}\n  tip: {s}\n", .{ sev, d.code, loc.file, loc.line, d.col, d.message, d.tip });
        }
        return 1;
    }

    const rtok = if (tracer) |tr| tr.begin("headless_render", "headless") else undefined;
    var res = try headless.renderHeadlessWithOptions(gpa, linked.source, &unit, .{
        .viewport = vp,
        .is_dark = is_dark,
    });
    defer res.deinit(gpa);
    if (tracer) |tr| try tr.end(gpa, rtok);

    if (svg_out) |out_path| {
        const svg = try res.toSvgAlloc(gpa);
        defer gpa.free(svg);
        if (std.fs.path.dirname(out_path)) |dir| {
            if (dir.len > 0) try sys.ensureDir(io, dir);
        }
        try sys.writeFile(io, out_path, svg);
    } else if (svg_stdout or !a11y_json) {
        const svg = try res.toSvgAlloc(gpa);
        defer gpa.free(svg);
        try stdout.writeAll(svg);
    }

    if (a11y_json) {
        const json = try res.toA11yJsonAlloc(gpa);
        defer gpa.free(json);
        try stdout.writeAll(json);
        try stdout.writeAll("\n");
    } else if (svg_out) |out_path| {
        const elapsed_us = sys.elapsedUs(io, t0);
        try stdout.print(
            "rendered {s} -> {s} ({d} nodes, {d} visible, {d} us)\n",
            .{ path, out_path, res.dom.nodes.items.len, res.audit.visible_nodes, elapsed_us },
        );
    }
    return 0;
}

test "hull render verifies source and rejects removed @gpu annotation" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-render-verify" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const bad = dir ++ "/old.hull";
    try sys.writeFile(io, bad, "hull S[4, ring] { v: [4]f32 }\nview V(s: S) { @gpu Canvas(label: \"C\", role: Img) { Path(data: s.v) } }\n");
    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 1), try runRender(io, gpa, &.{ bad, "--a11y-json" }, &aw.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "E_UNKNOWN_ANNOTATION") != null);
}

test "loadDevSource frees the link metadata that `hull dev` does not use" {
    const io = std.testing.io;
    const dir = ".hull/test-dev-source";
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    try sys.writeFile(io, dir ++ "/lib.hull", "hull S { x: u32 }\n");
    try sys.writeFile(io, dir ++ "/a.hull", "use ./lib\nview V(s: S) { @dom Stack(role: Main) {} }\n");
    std.testing.allocator.free(try loadDevSource(io, std.testing.allocator, dir ++ "/a.hull"));
}
