//! CLI subcommands: `fmt`, `check`, `verify`, and `trace diff`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const trace = @import("hull_trace");
const cas = @import("hull_cas");
const syntax = @import("hull_syntax");
const fmt_mod = @import("hull_fmt");
const verify_mod = @import("hull_verify");
const sim_mod = @import("hull_sim");
const headless = @import("hull_headless");
const cli = @import("main.zig");
const cmd_test_dev = @import("cmd_test_dev.zig");
const config_loader = @import("config_loader.zig");
const module_loader = @import("module_loader.zig");
const cmd_budget = @import("cmd_budget.zig");
const cmd_wgsl = @import("cmd_wgsl.zig");
const prover_hook = @import("prover_hook.zig");
const check_fix = @import("check_fix.zig");
const json_out = @import("json_out.zig");

pub const writeJsonStr = json_out.writeJsonStr;

pub fn runFmt(io: Io, gpa: std.mem.Allocator, args: []const []const u8, stdout: anytype, tracer: ?*trace.Tracer) !u8 {
    var check_only = false;
    var write_in_place = false;
    const json_mode = json_out.hasFlag(args, "--json");
    var files: std.ArrayList([]const u8) = .empty;
    defer files.deinit(gpa);

    for (args) |a| {
        if (cli.isGlobalFlag(a) or std.mem.eql(u8, a, "--json")) continue;
        if (std.mem.eql(u8, a, "--check")) {
            check_only = true;
        } else if (std.mem.eql(u8, a, "--write") or std.mem.eql(u8, a, "-w")) {
            write_in_place = true;
        } else if (std.mem.startsWith(u8, a, "-")) {
            try json_out.writeCliError(stdout, json_mode, "E_CLI_ARGS", "", 1, 1, "unknown flag for `hull fmt`", "Use `--check`, `--write`, `--json`, or `--debug`.");
            return 1;
        } else {
            try files.append(gpa, a);
        }
    }
    if (files.items.len == 0) {
        try json_out.writeCliError(stdout, json_mode, "E_CLI_ARGS", "", 1, 1, "`hull fmt` requires at least one `.hull` file", "Pass one or more `.hull` paths: `hull fmt --check app.hull`.");
        return 1;
    }

    var dirty = false;
    const multi_json = json_mode and files.items.len > 1;
    if (multi_json) try stdout.writeAll("[\n");
    for (files.items, 0..) |path, file_idx| {
        const t0 = sys.nowMonotonic(io);
        const read_tok = if (tracer) |tr| tr.begin("read_file", "io") else undefined;
        const src = sys.readFileAlloc(io, gpa, path) catch |err| {
            if (tracer) |tr| try tr.end(gpa, read_tok);
            if (json_mode) {
                if (file_idx > 0) try stdout.writeAll(",\n");
                if (multi_json) try stdout.writeAll("  ");
                try json_out.writeJsonKv(stdout, "{\"ok\":false,\"file\":", path);
                try json_out.writeJsonKv(stdout, ",\"code\":\"E_IO\",\"line\":1,\"col\":1,\"message\":", @errorName(err));
                try stdout.writeAll(",\"tip\":\"Verify the file exists and is readable.\"}");
                if (!multi_json) try stdout.writeByte('\n');
            } else {
                try stdout.print("error[E_IO] {s}: {s}\n", .{ path, @errorName(err) });
            }
            dirty = true;
            continue;
        };
        defer gpa.free(src);
        if (tracer) |tr| try tr.end(gpa, read_tok);

        const lex_tok = if (tracer) |tr| tr.begin("lex", "fe") else undefined;
        var tokens = try syntax.lexer.lex(gpa, src);
        defer tokens.deinit(gpa);
        if (tracer) |tr| {
            try tr.end(gpa, lex_tok);
            tr.tokens_lexed += tokens.len;
        }

        const fmt_tok = if (tracer) |tr| tr.begin("fmt", "fe") else undefined;
        const formatted = try fmt_mod.format(gpa, src, &tokens);
        defer gpa.free(formatted);
        if (tracer) |tr| try tr.end(gpa, fmt_tok);

        const elapsed_us = sys.elapsedUs(io, t0);
        const changed = !std.mem.eql(u8, src, formatted);
        if (check_only) {
            if (changed) dirty = true;
            if (json_mode) {
                if (file_idx > 0) try stdout.writeAll(",\n");
                if (multi_json) try stdout.writeAll("  ");
                try stdout.print("{{\"ok\":{s},\"file\":", .{if (!changed) "true" else "false"});
                try writeJsonStr(stdout, path);
                try stdout.print(",\"needs_format\":{s},\"elapsed_us\":{d}}}", .{ if (changed) "true" else "false", elapsed_us });
                if (!multi_json) try stdout.writeByte('\n');
            } else if (changed) {
                try stdout.print("needs format: {s} ({d} us)\n", .{ path, elapsed_us });
            } else {
                try stdout.print("ok: {s} ({d} us)\n", .{ path, elapsed_us });
            }
        } else if (write_in_place) {
            if (changed) try sys.writeFile(io, path, formatted);
            if (json_mode) {
                if (file_idx > 0) try stdout.writeAll(",\n");
                if (multi_json) try stdout.writeAll("  ");
                try json_out.writeJsonKv(stdout, "{\"ok\":true,\"file\":", path);
                try stdout.print(",\"formatted\":{s},\"elapsed_us\":{d}}}", .{ if (changed) "true" else "false", elapsed_us });
                if (!multi_json) try stdout.writeByte('\n');
            } else {
                try stdout.print("formatted: {s} ({d} us)\n", .{ path, elapsed_us });
            }
        } else {
            try stdout.writeAll(formatted);
        }
    }
    if (multi_json) try stdout.writeAll("\n]\n");
    return if (dirty) 1 else 0;
}

pub fn runCheck(io: Io, gpa: std.mem.Allocator, args: []const []const u8, stdout: anytype, tracer: ?*trace.Tracer) !u8 {
    for (args) |a| if (std.mem.eql(u8, a, "--wgsl") or std.mem.startsWith(u8, a, "--wgsl=")) {
        return cmd_wgsl.runWgslCheck(io, gpa, args, stdout, tracer);
    };
    const json_mode = json_out.hasFlag(args, "--json");
    var apply_fix = false;
    var layout_mode = false;
    var budget_mode = false;
    var cap_cfg: ?[]const u8 = null;
    var files: std.ArrayList([]const u8) = .empty;
    defer files.deinit(gpa);

    for (args) |a| {
        if (cli.isGlobalFlag(a) or std.mem.eql(u8, a, "--json")) continue;
        if (std.mem.eql(u8, a, "--fix")) apply_fix = true else if (std.mem.eql(u8, a, "--layout")) layout_mode = true else if (std.mem.eql(u8, a, "--budget")) budget_mode = true else if (std.mem.startsWith(u8, a, "--capacities-from=")) {
            cap_cfg = a["--capacities-from=".len..];
            if (cap_cfg.?.len == 0) {
                try json_out.writeCliError(stdout, json_mode, "E_CLI_ARGS", "", 1, 1, "`--capacities-from=` requires a non-empty `.config.hull` path", "Pass `--capacities-from=/path/to/.config.hull`.");
                return 1;
            }
        } else if (std.mem.startsWith(u8, a, "-")) {
            try json_out.writeCliError(stdout, json_mode, "E_CLI_ARGS", "", 1, 1, "unknown flag for `hull check`", "Use `--json`, `--fix`, `--layout`, `--budget`, `--wgsl`, `--capacities-from=<path>`, or `--debug`.");
            return 1;
        } else try files.append(gpa, a);
    }
    if (files.items.len == 0) {
        try json_out.writeCliError(stdout, json_mode, "E_CLI_ARGS", "", 1, 1, "`hull check` requires at least one `.hull` file", "Pass one or more `.hull` paths: `hull check --json app.hull`.");
        return 1;
    }

    const store: cas.Cas = .{};
    const cas_open_tok = if (tracer) |tr| tr.begin("cas_open", "io") else undefined;
    var session = try store.openSession(io, gpa);
    defer session.deinit();
    if (tracer) |tr| try tr.end(gpa, cas_open_tok);

    var any_err = false;
    const multi_json = json_mode and files.items.len > 1;
    if (multi_json) try stdout.writeAll("[\n");

    for (files.items, 0..) |path, file_idx| {
        const t0 = sys.nowMonotonic(io);
        const read_tok = if (tracer) |tr| tr.begin("read_file", "io") else undefined;
        var load_err: module_loader.LoadErrorInfo = .{};
        defer load_err.deinit(gpa);
        var linked = module_loader.loadLinkedSourceWithCaps(io, gpa, path, cap_cfg, &load_err) catch |err| {
            if (tracer) |tr| try tr.end(gpa, read_tok);
            const meta = json_out.resolveLoadError(err, &load_err);
            const err_file = meta.file orelse path;
            if (json_mode) {
                if (file_idx > 0) try stdout.writeAll(",\n");
                if (multi_json) try stdout.writeAll("  ");
                try json_out.writeJsonKv(stdout, "{\"ok\":false,\"file\":", err_file);
                try json_out.writeJsonKv(stdout, ",\"diagnostics\":[{\"code\":", meta.code);
                try json_out.writeJsonKv(stdout, ",\"file\":", err_file);
                try stdout.print(",\"line\":{d},\"col\":{d},\"message\":", .{ meta.line, meta.col });
                try writeJsonStr(stdout, meta.message);
                try json_out.writeJsonKv(stdout, ",\"tip\":", meta.tip);
                try stdout.writeAll(",\"fix\":null}]}");
                if (!multi_json) try stdout.writeByte('\n');
            } else {
                try stdout.print("error[{s}] {s}:{d}:{d}: {s}\n  tip: {s}\n", .{ meta.code, err_file, meta.line, meta.col, meta.message, meta.tip });
            }
            any_err = true;
            continue;
        };
        var src = linked.source;
        defer gpa.free(src);
        defer linked.deinitMeta(gpa);
        const can_fix_in_place = linked.module_count == 1 and linked.embedded_files.len == 0 and linked.capacity_overrides_applied == 0;
        if (tracer) |tr| try tr.end(gpa, read_tok);

        var cfg_err: config_loader.ConfigErrorInfo = .{};
        defer cfg_err.deinit(gpa);
        var cfg = config_loader.loadNearestConfigWithError(io, gpa, path, &cfg_err) catch |err| {
            if (err == error.InvalidConfig) {
                try json_out.writeCliError(stdout, json_mode, "E_CONFIG", cfg_err.path orelse ".config.hull", cfg_err.line, cfg_err.col, cfg_err.message orelse "invalid .config.hull", "Fix the syntax or value in `.config.hull`.");
                any_err = true;
                continue;
            }
            return err;
        };
        defer cfg.deinit(gpa);
        const verify_opts = cfg.toVerifyOptions();

        const parse_tok = if (tracer) |tr| tr.begin("parse", "fe") else undefined;
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        if (tracer) |tr| {
            try tr.end(gpa, parse_tok);
            tr.tokens_lexed += unit.tokens.len;
            tr.parse_nodes += unit.parse.nodes.items.len;
            tr.intern_count += unit.pool.count();
            if (unit.pool.max_probe > tr.intern_max_probe) tr.intern_max_probe = unit.pool.max_probe;
        }

        const verify_tok = if (tracer) |tr| tr.begin("verify", "fe") else undefined;
        var vrep = try verify_mod.verifyWithOptions(gpa, src, &unit, verify_opts);
        defer vrep.deinit(gpa);
        if (tracer) |tr| try tr.end(gpa, verify_tok);

        var all_diags: std.ArrayList(syntax.ast.Diagnostic) = .empty;
        defer all_diags.deinit(gpa);
        try all_diags.appendSlice(gpa, unit.parse.diagnostics.items);
        try all_diags.appendSlice(gpa, vrep.diagnostics.items);

        var applied_patches: std.ArrayList(check_fix.AppliedPatch) = .empty;
        defer check_fix.deinitPatches(gpa, &applied_patches);
        if (apply_fix and can_fix_in_place and all_diags.items.len > 0) {
            try check_fix.applyFixesInPlace(io, gpa, path, &src, &unit, &vrep, &all_diags, verify_opts, &applied_patches);
        }

        const prover_tok = if (tracer) |tr| tr.begin("prover", "fe") else undefined;
        var proof_rep = try prover_hook.runProver(gpa, src, &unit, null, &all_diags);
        defer if (proof_rep) |*pr| pr.deinit(gpa);
        if (tracer) |tr| try tr.end(gpa, prover_tok);

        var err_count: usize = 0;
        for (all_diags.items) |d| if (!d.isWarning()) { err_count += 1; };

        const cas_tok = if (tracer) |tr| tr.begin("cas", "io") else undefined;
        const cached = try session.get(unit.parse.file_body_hash);
        const cas_hit = cached != null;
        if (cached) |buf| gpa.free(buf);
        if (!cas_hit and err_count == 0) {
            var cert: [64]u8 = undefined;
            @memcpy(cert[0..32], &unit.parse.file_sig_hash);
            @memcpy(cert[32..64], &unit.parse.file_body_hash);
            try session.put(unit.parse.file_body_hash, &cert);
        }
        if (tracer) |tr| {
            try tr.end(gpa, cas_tok);
            if (cas_hit) tr.cas_hits += 1 else tr.cas_misses += 1;
        }

        var layout_rep: ?headless.ResponsiveReport = null;
        defer if (layout_rep) |*lr| lr.deinit(gpa);
        if (layout_mode and unit.parse.diagnostics.items.len == 0) {
            const layout_tok = if (tracer) |tr| tr.begin("layout_proof", "headless") else undefined;
            layout_rep = try headless.proveResponsiveTimed(io, gpa, src, &unit);
            if (tracer) |tr| try tr.end(gpa, layout_tok);
        }

        var budget_rep: ?cmd_budget.BudgetReport = null;
        if ((budget_mode or json_mode) and unit.parse.diagnostics.items.len == 0) {
            budget_rep = try cmd_budget.computeReport(gpa, src, &unit, &vrep, verify_opts.budget);
        }

        const elapsed_us = sys.elapsedUs(io, t0);
        const layout_ok = if (layout_rep) |*lr| lr.ok() else true;
        const ok = err_count == 0 and layout_ok;
        if (!ok) any_err = true;

        const sig_hex = std.fmt.bytesToHex(unit.parse.file_sig_hash, .lower);
        const body_hex = std.fmt.bytesToHex(unit.parse.file_body_hash, .lower);

        if (json_mode) {
            if (file_idx > 0) try stdout.writeAll(",\n");
            if (multi_json) try stdout.writeAll("  ");
            try stdout.print("{{\"ok\":{s},\"file\":", .{if (ok) "true" else "false"});
            try writeJsonStr(stdout, path);
            try stdout.print(
                ",\"decls\":{d},\"tokens\":{d},\"nodes\":{d},\"hull_bytes\":{d},\"sig_hash\":\"{s}\",\"body_hash\":\"{s}\",\"cas_hit\":{s},\"elapsed_us\":{d},\"diagnostics\":[",
                .{ unit.parse.decls.len, unit.tokens.len, unit.parse.nodes.items.len, vrep.total_hull_bytes, sig_hex[0..16], body_hex[0..16], if (cas_hit) "true" else "false", elapsed_us },
            );
            for (all_diags.items, 0..) |d, di| {
                if (di > 0) try stdout.writeAll(",");
                const loc = linked.mapLine(path, d.line);
                try json_out.writeDiagJsonAt(stdout, d, if (linked.module_count > 1) loc.file else null, loc.line);
            }
            try stdout.writeByte(']');
            if (apply_fix) {
                try stdout.writeByte(',');
                try check_fix.writeJsonField(applied_patches.items, stdout);
            }
            if (budget_rep) |*br| {
                try stdout.writeByte(',');
                try cmd_budget.writeJsonField(br, stdout);
            }
            if (layout_rep) |*lr| {
                try stdout.writeByte(',');
                try headless.responsive_proof.writeJsonField(lr, stdout);
            }
            try stdout.writeByte('}');
            if (!multi_json) try stdout.writeByte('\n');
        } else {
            if (applied_patches.items.len > 0) {
                try check_fix.writeHumanPatches(applied_patches.items, path, stdout);
            }
            if (err_count == 0) {
                try stdout.print(
                    "ok {s}: {d} decls, {d} tokens, slab={d}B, sig={s}, cas={s} ({d} us)\n",
                    .{ path, unit.parse.decls.len, unit.tokens.len, vrep.total_hull_bytes, sig_hex[0..12], if (cas_hit) "hit" else "miss", elapsed_us },
                );
            }
            for (all_diags.items) |d| {
                const loc = linked.mapLine(path, d.line);
                const sev: []const u8 = if (d.isWarning()) "warning" else "error";
                try stdout.print("{s}[{s}] {s}:{d}:{d}: {s}\n  tip: {s}\n", .{ sev, d.code, loc.file, loc.line, d.col, d.message, d.tip });
                if (d.counterexample.len > 0) try stdout.print("  counterexample: {s}\n", .{d.counterexample});
            }
            if (budget_mode) if (budget_rep) |*br| try cmd_budget.writeHuman(br, path, stdout);
            if (layout_rep) |*lr| try headless.responsive_proof.writeHuman(lr, path, stdout);
        }
    }
    const cas_commit_tok = if (tracer) |tr| tr.begin("cas_commit", "io") else undefined;
    try session.commit();
    if (tracer) |tr| try tr.end(gpa, cas_commit_tok);

    if (multi_json) try stdout.writeAll("\n]\n");
    return if (any_err) 1 else 0;
}

pub fn runVerify(io: Io, gpa: std.mem.Allocator, args: []const []const u8, stdout: anytype, tracer: ?*trace.Tracer) !u8 {
    const check_rc = try runCheck(io, gpa, args, stdout, tracer);
    if (check_rc != 0) return check_rc;
    const test_rc = try cmd_test_dev.runTest(io, gpa, args, stdout, tracer);
    if (test_rc != 0) return test_rc;
    const diff_tok = if (tracer) |tr| tr.begin("oracle2_diff", "verify") else undefined;
    try sim_mod.ref_eval.runDifferentialSuite(gpa, 1000);
    if (tracer) |tr| try tr.end(gpa, diff_tok);
    try stdout.writeAll("verify: Oracle 1 (SoA) == Oracle 2 (Naive Ref) 1,000-step differential check PASSED\n");
    return 0;
}

pub fn runTrace(io: Io, gpa: std.mem.Allocator, args: []const []const u8, stdout: anytype) !u8 {
    if (args.len < 3 or !std.mem.eql(u8, args[0], "diff")) {
        try stdout.writeAll("usage: slab trace diff <baseline.json> <current.json>\n");
        return 1;
    }
    const base_bytes = try sys.readFileAlloc(io, gpa, args[1]);
    defer gpa.free(base_bytes);
    const cur_bytes = try sys.readFileAlloc(io, gpa, args[2]);
    defer gpa.free(cur_bytes);

    var base_map = try trace.summarizeTraceJson(gpa, base_bytes);
    defer base_map.deinit(gpa);
    var cur_map = try trace.summarizeTraceJson(gpa, cur_bytes);
    defer cur_map.deinit(gpa);

    var regressed = false;
    try stdout.writeAll("pass            base_us   cur_us   delta_us   alloc_delta\n");
    var it = cur_map.iterator();
    while (it.next()) |e| {
        const cur = e.value_ptr.*;
        const base = base_map.get(cur.name) orelse trace.TraceSummaryEntry{ .name = cur.name, .dur_us = 0, .allocs = 0 };
        const d_us: i64 = @as(i64, @intCast(cur.dur_us)) - @as(i64, @intCast(base.dur_us));
        const d_alloc: i64 = @as(i64, @intCast(cur.allocs)) - @as(i64, @intCast(base.allocs));
        if (base.dur_us > 100 and cur.dur_us * 10 > base.dur_us * 11) regressed = true;
        try stdout.print("{s:<14}  {d:>7}  {d:>7}  {d:>9}  {d:>12}\n", .{ cur.name, base.dur_us, cur.dur_us, d_us, d_alloc });
    }
    return if (regressed) 1 else 0;
}

test "runCheck --json escapes strings, emits fix, honors .config.hull, and --fix repairs contrast" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-check-json" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/bad.hull";
    try sys.writeFile(io, fpath, "theme Bad {\n  bg: #ffffff\n  fg: #a1a1aa\n}\n");

    var aw1: Io.Writer.Allocating = .init(gpa);
    defer aw1.deinit();
    const rc1 = try runCheck(io, gpa, &.{ "--json", fpath }, &aw1.writer, null);
    try std.testing.expectEqual(@as(u8, 1), rc1);
    const j1 = aw1.written();
    try std.testing.expect(std.mem.indexOf(u8, j1, "\"ok\":false") != null);
    try std.testing.expect(std.mem.indexOf(u8, j1, "\"code\":\"E_A11Y_CONTRAST\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, j1, "\"replacement\":\"#000000\"") != null);

    // .config.hull contrast: "off" disables contrast check
    try sys.writeFile(io, dir ++ "/.config.hull", "config {\n  a11y { contrast: \"off\" }\n}\n");
    var aw2: Io.Writer.Allocating = .init(gpa);
    defer aw2.deinit();
    const rc2 = try runCheck(io, gpa, &.{ "--json", fpath }, &aw2.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc2);
    try std.testing.expect(std.mem.indexOf(u8, aw2.written(), "\"ok\":true") != null);

    // Re-enable AA and verify --fix repairs the file cleanly
    try sys.writeFile(io, dir ++ "/.config.hull", "config {\n  a11y { contrast: \"aa\" }\n}\n");
    var aw3: Io.Writer.Allocating = .init(gpa);
    defer aw3.deinit();
    const rc3 = try runCheck(io, gpa, &.{ "--json", "--fix", fpath }, &aw3.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc3);
    try std.testing.expect(std.mem.indexOf(u8, aw3.written(), "\"ok\":true") != null);
}

test "runCheck --layout proves 375/768/1280 geometry and returns exit 1 on layout violations" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-check-layout" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const good_path = dir ++ "/good.hull";
    try sys.writeFile(io, good_path,
        \\view GoodApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 8px, role: Main) {
        \\    Button(id: "ok", label: "Continue", type: Submit)
        \\  }
        \\}
    );
    var aw_ok: Io.Writer.Allocating = .init(gpa);
    defer aw_ok.deinit();
    const rc_ok = try runCheck(io, gpa, &.{ "--layout", good_path }, &aw_ok.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_ok);
    try std.testing.expect(std.mem.indexOf(u8, aw_ok.written(), "layout[PASS]") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_ok.written(), "mobile") != null);

    const bad_path = dir ++ "/bad.hull";
    try sys.writeFile(io, bad_path,
        \\view BadApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 8px, role: Main) {
        \\    Button(id: "wide", label: "Wide", w: 600px)
        \\    Button(id: "tiny", label: "x", w: 12px, h: 12px)
        \\  }
        \\}
    );
    var aw_bad: Io.Writer.Allocating = .init(gpa);
    defer aw_bad.deinit();
    const rc_bad = try runCheck(io, gpa, &.{ "--layout", "--json", bad_path }, &aw_bad.writer, null);
    try std.testing.expectEqual(@as(u8, 1), rc_bad);
    const out = aw_bad.written();
    try std.testing.expect(std.mem.indexOf(u8, out, "\"ok\":false") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "E_LAYOUT_OVERFLOW") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "E_LAYOUT_TAP_TARGET") != null);
}
