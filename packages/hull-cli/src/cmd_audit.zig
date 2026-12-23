//! CLI subcommand: `hull audit <entry.hull...> [--json] [--fix] [--seal=pure|ui|charts|full]`.
//! Single-command 5-gate compile-time proof pipeline:
//! 1. `fmt`: canonical `slab_fmt` formatting check on `<entry.hull>`
//! 2. `verify`: all 15 verification passes honoring `.config.hull`
//! 3. `budget`: compiled slab/tables/gpu/views/machines vs ceilings
//! 4. `layout`: zero-browser responsive proof across 375x812, 768x1024, 1280x800
//! 5. `caps`: 6-bit capability audit across the transitive module graph + optional `--seal`

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const trace = @import("hull_trace");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const fmt_mod = @import("hull_fmt");
const verify_mod = @import("hull_verify");
const lock_mod = @import("hull_lock");
const headless = @import("hull_headless");

const cli = @import("main.zig");
const config_loader = @import("config_loader.zig");
const module_loader = @import("module_loader.zig");
const cmd_budget = @import("cmd_budget.zig");
const cmd_lock = @import("cmd_lock.zig");
const prover_hook = @import("prover_hook.zig");
const check_fix = @import("check_fix.zig");
const json_out = @import("json_out.zig");
const writeJsonStr = json_out.writeJsonStr;

const FmtResult = struct { ok: bool, diff_line: ?u32 = null, diff_byte: ?usize = null, byte_diff: i64 = 0 };
const LayoutTotals = struct {
    overflow: u32 = 0, tap: u32 = 0, zero_box: u32 = 0, a11y: u32 = 0,
    fn fromReport(rep: *const headless.ResponsiveReport) LayoutTotals {
        var t: LayoutTotals = .{};
        for (rep.breakpoints) |bp| {
            t.overflow += bp.overflow_count;
            t.tap += bp.tap_violations;
            t.zero_box += bp.zero_box_count;
            t.a11y += bp.a11y_errors;
        }
        return t;
    }
};

const AuditOpts = struct { json_mode: bool = false, apply_fix: bool = false, multi_json: bool = false, seal_name: []const u8 = "full", seal_ceiling: lock_mod.Capabilities = cmd_lock.SEAL_FULL };

const AuditResult = struct {
    path: []const u8, linked: *const module_loader.LinkedSource, module_count: usize, elapsed_us: u64,
    all_ok: bool, fix_mode: bool, formatted_in_place: bool, fixes_applied: []const check_fix.AppliedPatch,
    fmt: FmtResult, diags: []const syntax.ast.Diagnostic, budget: ?cmd_budget.BudgetReport,
    layout: ?*const headless.ResponsiveReport, caps: lock_mod.ModuleAudit, seal_name: []const u8, escalation: ?lock_mod.EscalationDetail,
};

pub fn runAudit(io: Io, gpa: std.mem.Allocator, args: []const []const u8, stdout: anytype, tracer: ?*trace.Tracer) !u8 {
    var opts: AuditOpts = .{ .json_mode = json_out.hasFlag(args, "--json") };
    var files: std.ArrayList([]const u8) = .empty;
    defer files.deinit(gpa);

    for (args) |a| {
        if (cli.isGlobalFlag(a) or std.mem.eql(u8, a, "--json")) continue;
        if (std.mem.eql(u8, a, "--fix")) {
            opts.apply_fix = true;
        } else if (std.mem.startsWith(u8, a, "--seal=")) {
            opts.seal_name = a["--seal=".len..];
            opts.seal_ceiling = cmd_lock.parseSeal(opts.seal_name) orelse {
                try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", "", 1, 1, "unknown --seal value", "Use --seal=pure, --seal=ui, --seal=charts, or --seal=full.");
                return 1;
            };
        } else if (std.mem.startsWith(u8, a, "-")) {
            try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", "", 1, 1, "unknown flag for `hull audit`", "Use `--json`, `--fix`, `--seal=pure|ui|charts|full`, or `--debug`.");
            return 1;
        } else try files.append(gpa, a);
    }
    if (files.items.len == 0) {
        try json_out.writeCliError(stdout, opts.json_mode, "E_CLI_ARGS", "", 1, 1, "`hull audit` requires at least one `.hull` file", "Pass one or more `.hull` paths: `hull audit --json app.hull`.");
        return 1;
    }

    var any_fail = false;
    opts.multi_json = opts.json_mode and files.items.len > 1;
    if (opts.multi_json) try stdout.writeAll("[\n");
    for (files.items, 0..) |path, idx| {
        if (opts.multi_json and idx > 0) try stdout.writeAll(",\n");
        if (!try auditEntry(io, gpa, path, opts, stdout, tracer)) any_fail = true;
    }
    if (opts.multi_json) try stdout.writeAll("\n]\n");
    return if (any_fail) 1 else 0;
}

fn auditEntry(io: Io, gpa: std.mem.Allocator, path: []const u8, opts: AuditOpts, stdout: anytype, tracer: ?*trace.Tracer) !bool {
    const t0 = sys.nowMonotonic(io);
    const load_tok = if (tracer) |tr| tr.begin("load_modules", "io") else undefined;
    var load_err: module_loader.LoadErrorInfo = .{};
    defer load_err.deinit(gpa);
    var linked = module_loader.loadLinkedSource(io, gpa, path, &load_err) catch |err| {
        if (tracer) |tr| try tr.end(gpa, load_tok);
        const meta = json_out.resolveLoadError(err, &load_err);
        const err_file = meta.file orelse path;
        if (opts.json_mode) {
            if (opts.multi_json) try stdout.writeAll("  ");
            try json_out.writeJsonKv(stdout, "{\"ok\":false,\"file\":", err_file);
            try stdout.print(",\"elapsed_us\":{d},\"error\":{{\"code\":", .{sys.elapsedUs(io, t0)});
            try writeJsonStr(stdout, meta.code);
            try stdout.print(",\"line\":{d},\"col\":{d},\"message\":", .{ meta.line, meta.col });
            try writeJsonStr(stdout, meta.message);
            try json_out.writeJsonKv(stdout, ",\"tip\":", meta.tip);
            try stdout.writeAll("}}");
            if (!opts.multi_json) try stdout.writeByte('\n');
        } else try stdout.print("audit[FAIL] {s} ({d} us): error[{s}] {s}:{d}:{d}: {s}\n  tip: {s}\n", .{ path, sys.elapsedUs(io, t0), meta.code, err_file, meta.line, meta.col, meta.message, meta.tip });
        return false;
    };
    var src = linked.source;
    defer gpa.free(src);
    defer linked.deinitMeta(gpa);
    const module_count = linked.module_count;
    const can_fix_in_place = linked.canFixInPlace();
    if (tracer) |tr| try tr.end(gpa, load_tok);

    var cfg_err: config_loader.ConfigErrorInfo = .{};
    defer cfg_err.deinit(gpa);
    var cfg = config_loader.loadNearestConfigWithError(io, gpa, path, &cfg_err) catch |err| {
        if (err == error.InvalidConfig) {
            try json_out.writeCliError(stdout, opts.json_mode, "E_CONFIG", cfg_err.path orelse ".config.hull", cfg_err.line, cfg_err.col, cfg_err.message orelse "invalid .config.hull", "Fix invalid keys, types, or syntax in `.config.hull`.");
            return false;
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

    // Gate 2: all 15 verification passes (run before `--fix` so safe patches apply to fixpoint)
    const ver_tok = if (tracer) |tr| tr.begin("gate_verify", "fe") else undefined;
    var vrep = try verify_mod.verifyWithOptions(gpa, src, &unit, verify_opts);
    defer vrep.deinit(gpa);
    if (tracer) |tr| try tr.end(gpa, ver_tok);

    var all_diags: std.ArrayList(syntax.ast.Diagnostic) = .empty;
    defer all_diags.deinit(gpa);
    try all_diags.appendSlice(gpa, unit.parse.diagnostics.items);
    try all_diags.appendSlice(gpa, vrep.diagnostics.items);

    var applied_patches: std.ArrayList(check_fix.AppliedPatch) = .empty;
    defer check_fix.deinitPatches(gpa, &applied_patches);
    var formatted_in_place = false;
    if (opts.apply_fix and can_fix_in_place) {
        if (all_diags.items.len > 0) {
            try check_fix.applyFixesInPlace(io, gpa, path, &src, &unit, &vrep, &all_diags, verify_opts, &applied_patches);
        }
        if (unit.parse.diagnostics.items.len == 0) {
            formatted_in_place = try formatInPlace(io, gpa, path, &src, &unit, &vrep, &all_diags, verify_opts);
        }
    }

    // Gate 1: canonical formatting check on <entry.hull>
    const fmt_tok = if (tracer) |tr| tr.begin("gate_fmt", "fe") else undefined;
    const raw_entry_owned: ?[]u8 = if (module_count > 1) try sys.readFileAlloc(io, gpa, path) else null;
    defer if (raw_entry_owned) |buf| gpa.free(buf);
    const fmt_res = try checkFmt(gpa, raw_entry_owned orelse src, if (module_count == 1) &unit.tokens else null);
    if (tracer) |tr| try tr.end(gpa, fmt_tok);

    // Gate 3 & Gate 4: single IR lowering -> prover + budget + 3-viewport layout proof
    var budget_rep: ?cmd_budget.BudgetReport = null;
    var layout_rep: ?headless.ResponsiveReport = null;
    defer if (layout_rep) |*lr| lr.deinit(gpa);
    var proof_rep: ?@import("hull_prover").ProofReport = null;
    defer if (proof_rep) |*pr| pr.deinit(gpa);
    if (unit.parse.diagnostics.items.len == 0) {
        const ir_tok = if (tracer) |tr| tr.begin("lower_ir", "fe") else undefined;
        var ir = try ir_mod.lower(gpa, src, &unit);
        defer ir.deinit(gpa);
        if (tracer) |tr| try tr.end(gpa, ir_tok);

        proof_rep = try prover_hook.runProver(gpa, src, &unit, &ir, &all_diags);
        budget_rep = cmd_budget.computeReportIr(src, &unit, &ir, &vrep, verify_opts.budget);
        const lay_tok = if (tracer) |tr| tr.begin("gate_layout", "headless") else undefined;
        layout_rep = try headless.responsive_proof.proveResponsiveIr(gpa, io, src, &unit, &ir);
        if (tracer) |tr| try tr.end(gpa, lay_tok);
    }

    // Gate 5: 6-bit capability audit across loaded module graph + seal enforcement
    const cap_tok = if (tracer) |tr| tr.begin("gate_caps", "fe") else undefined;
    const cap_audit = lock_mod.auditUnit(path, src, &unit);
    const escalation = lock_mod.verifyCeiling(&cap_audit, opts.seal_ceiling);
    if (tracer) |tr| try tr.end(gpa, cap_tok);

    var err_count: usize = 0;
    for (all_diags.items) |d| if (!d.isWarning()) { err_count += 1; };

    const res: AuditResult = .{
        .path = path,
        .linked = &linked,
        .module_count = module_count,
        .elapsed_us = sys.elapsedUs(io, t0),
        .all_ok = fmt_res.ok and err_count == 0 and (if (budget_rep) |br| br.ok() else false) and (if (layout_rep) |*lr| lr.ok() else false) and escalation == null,
        .fix_mode = opts.apply_fix,
        .formatted_in_place = formatted_in_place,
        .fixes_applied = applied_patches.items,
        .fmt = fmt_res,
        .diags = all_diags.items,
        .budget = budget_rep,
        .layout = if (layout_rep) |*lr| lr else null,
        .caps = cap_audit,
        .seal_name = opts.seal_name,
        .escalation = escalation,
    };

    if (opts.json_mode) {
        if (opts.multi_json) try stdout.writeAll("  ");
        try writeAuditJson(stdout, &res);
        if (!opts.multi_json) try stdout.writeByte('\n');
    } else try writeAuditHuman(stdout, &res);
    return res.all_ok;
}

fn formatInPlace(
    io: Io,
    gpa: std.mem.Allocator,
    path: []const u8,
    src_ptr: *[]u8,
    unit_ptr: *syntax.ParsedUnit,
    vrep_ptr: *verify_mod.VerifyReport,
    all_diags: *std.ArrayList(syntax.ast.Diagnostic),
    verify_opts: verify_mod.VerifyOptions,
) !bool {
    const formatted = try fmt_mod.format(gpa, src_ptr.*, &unit_ptr.tokens);
    if (std.mem.eql(u8, src_ptr.*, formatted)) {
        gpa.free(formatted);
        return false;
    }
    var owned = true;
    errdefer if (owned) gpa.free(formatted);
    try sys.writeFile(io, path, formatted);
    var new_unit = try syntax.parseUnit(gpa, formatted);
    errdefer if (owned) new_unit.deinit(gpa);
    var new_vrep = try verify_mod.verifyWithOptions(gpa, formatted, &new_unit, verify_opts);
    errdefer if (owned) new_vrep.deinit(gpa);
    try all_diags.ensureTotalCapacity(gpa, new_unit.parse.diagnostics.items.len + new_vrep.diagnostics.items.len);
    owned = false;
    gpa.free(src_ptr.*);
    unit_ptr.deinit(gpa);
    vrep_ptr.deinit(gpa);
    src_ptr.* = formatted;
    unit_ptr.* = new_unit;
    vrep_ptr.* = new_vrep;
    all_diags.clearRetainingCapacity();
    all_diags.appendSliceAssumeCapacity(unit_ptr.parse.diagnostics.items);
    all_diags.appendSliceAssumeCapacity(vrep_ptr.diagnostics.items);
    return true;
}

fn checkFmt(gpa: std.mem.Allocator, raw: []const u8, prelexed: ?*const syntax.lexer.TokenList) !FmtResult {
    var owned_tokens: ?syntax.lexer.TokenList = null;
    defer if (owned_tokens) |*t| t.deinit(gpa);
    const tokens = prelexed orelse blk: {
        owned_tokens = try syntax.lexer.lex(gpa, raw);
        break :blk &owned_tokens.?;
    };
    const formatted = try fmt_mod.format(gpa, raw, tokens);
    defer gpa.free(formatted);
    if (std.mem.eql(u8, raw, formatted)) return .{ .ok = true };

    const min_len = @min(raw.len, formatted.len);
    var first_diff: usize = min_len;
    for (0..min_len) |i| if (raw[i] != formatted[i]) { first_diff = i; break; };
    var line: u32 = 1;
    for (raw[0..first_diff]) |c| if (c == '\n') { line += 1; };
    return .{ .ok = false, .diff_line = line, .diff_byte = first_diff, .byte_diff = @as(i64, @intCast(formatted.len)) - @as(i64, @intCast(raw.len)) };
}

fn writeCapList(w: anytype, caps: lock_mod.Capabilities, quoted: bool) !void {
    var buf: [6][]const u8 = undefined;
    for (caps.toNames(&buf), 0..) |name, i| {
        if (i > 0) try w.writeByte(',');
        if (quoted) try writeJsonStr(w, name) else try w.writeAll(name);
    }
}

fn writeAuditHuman(w: anytype, r: *const AuditResult) !void {
    if (r.fixes_applied.len > 0) try check_fix.writeHumanPatches(r.fixes_applied, r.path, w);
    if (r.formatted_in_place) try w.print("formatted {s}\n", .{r.path});
    try w.print("audit[{s}] {s} ({d} us): ", .{ if (r.all_ok) "PASS" else "FAIL", r.path, r.elapsed_us });
    if (r.fmt.ok) try w.writeAll("fmt=PASS ") else {
        const sign: []const u8 = if (r.fmt.byte_diff > 0) "+" else "";
        try w.print("fmt=FAIL(line={d},bytes={s}{d}) ", .{ r.fmt.diff_line orelse 1, sign, r.fmt.byte_diff });
    }
    var err_count: usize = 0;
    for (r.diags) |d| if (!d.isWarning()) { err_count += 1; };
    if (err_count == 0) try w.writeAll("verify=PASS(0) ") else try w.print("verify=FAIL({d}) ", .{err_count});
    if (r.budget) |br| {
        const btag = if (br.ok()) "PASS" else "FAIL";
        if (br.limits.hull_bytes) |lim| {
            try w.print("budget={s}(slab={d}B/{d}B,{d:.1}%) ", .{ btag, br.metrics.hull_bytes, lim, cmd_budget.headroomPct(br.metrics.hull_bytes, lim) });
        } else try w.print("budget={s}(slab={d}B) ", .{ btag, br.metrics.hull_bytes });
    } else try w.writeAll("budget=FAIL(skipped) ");
    if (r.layout) |lr| {
        if (lr.ok()) try w.writeAll("layout=PASS(375/768/1280) ") else {
            const lt = LayoutTotals.fromReport(lr);
            try w.print("layout=FAIL(overflow={d},tap={d},zero_box={d},a11y={d}) ", .{ lt.overflow, lt.tap, lt.zero_box, lt.a11y });
        }
    } else try w.writeAll("layout=FAIL(skipped) ");
    try w.writeAll(if (r.escalation == null) "caps=[" else "caps=FAIL([");
    try writeCapList(w, r.caps.caps, false);
    if (r.escalation == null) try w.writeAll("]\n") else try w.print("],seal={s})\n", .{r.seal_name});

    if (r.all_ok) {
        for (r.diags) |d| {
            const loc = r.linked.mapLine(r.path, d.line);
            try w.print("  warning[{s}] {s}:{d}:{d}: {s}\n", .{ d.code, loc.file, loc.line, d.col, d.message });
        }
        return;
    }
    if (!r.fmt.ok) try w.print("  fmt[FAIL] {s}:{d}: unformatted (byte_offset={d}, byte_delta={d})\n", .{
        r.path, r.fmt.diff_line orelse 1, r.fmt.diff_byte orelse 0, r.fmt.byte_diff,
    });
    for (r.diags) |d| {
        const loc = r.linked.mapLine(r.path, d.line);
        const sev: []const u8 = if (d.isWarning()) "warning" else "error";
        try w.print("  {s}[{s}] {s}:{d}:{d}: {s}\n", .{ sev, d.code, loc.file, loc.line, d.col, d.message });
    }
    if (r.budget) |br| if (!br.ok()) try cmd_budget.writeHuman(&br, r.path, w);
    if (r.layout) |lr| if (!lr.ok()) try headless.responsive_proof.writeHuman(lr, r.path, w);
    if (r.escalation) |esc| {
        try w.print("  error[{s}] {s}: escalated=[", .{ esc.code, r.path });
        try writeCapList(w, esc.escalated, false);
        try w.print("] exceeds --seal={s}\n", .{r.seal_name});
    }
}

fn writeAuditJson(w: anytype, r: *const AuditResult) !void {
    try w.print("{{\"ok\":{s},\"file\":", .{if (r.all_ok) "true" else "false"});
    try writeJsonStr(w, r.path);
    try w.print(",\"modules\":{d},\"elapsed_us\":{d},\"gates\":{{\"fmt\":{{\"ok\":{s},\"diff_line\":", .{
        r.module_count, r.elapsed_us, if (r.fmt.ok) "true" else "false",
    });
    if (r.fmt.diff_line) |l| try w.print("{d}", .{l}) else try w.writeAll("null");
    try w.writeAll(",\"diff_byte\":");
    if (r.fmt.diff_byte) |b| try w.print("{d}", .{b}) else try w.writeAll("null");
    var err_count: usize = 0;
    for (r.diags) |d| if (!d.isWarning()) { err_count += 1; };
    try w.print(",\"byte_diff\":{d}}},\"verify\":{{\"ok\":{s},\"error_count\":{d},\"codes\":[", .{
        r.fmt.byte_diff, if (err_count == 0) "true" else "false", err_count,
    });
    for (r.diags, 0..) |d, i| { if (i > 0) try w.writeByte(','); try writeJsonStr(w, d.code); }
    try w.writeAll("],\"diagnostics\":[");
    for (r.diags, 0..) |d, i| {
        if (i > 0) try w.writeByte(',');
        const loc = r.linked.mapLine(r.path, d.line);
        const mapped_d = r.linked.mapDiagToOriginal(d);
        try json_out.writeDiagJsonAt(w, mapped_d, if (r.module_count > 1) loc.file else null, loc.line);
    }
    try w.writeAll("]},");
    if (r.budget) |br| try cmd_budget.writeJsonField(&br, w) else try w.writeAll("\"budget\":{\"ok\":false,\"skipped\":true}");
    try w.writeByte(',');
    if (r.layout) |lr| {
        const lt = LayoutTotals.fromReport(lr);
        try w.print("\"layout\":{{\"ok\":{s},\"violations\":{d},\"overflow\":{d},\"tap\":{d},\"zero_box\":{d},\"a11y\":{d},\"breakpoints\":[", .{
            if (lr.ok()) "true" else "false", lr.totalViolations(), lt.overflow, lt.tap, lt.zero_box, lt.a11y,
        });
        for (lr.breakpoints, 0..) |bp, idx| {
            if (idx > 0) try w.writeByte(',');
            try w.print("{{\"name\":\"{s}\",\"width\":{d},\"height\":{d},\"ok\":{s},\"overflow\":{d},\"tap\":{d},\"zero_box\":{d},\"a11y\":{d}}}", .{
                bp.name, bp.width, bp.height, if (bp.ok()) "true" else "false", bp.overflow_count, bp.tap_violations, bp.zero_box_count, bp.a11y_errors,
            });
        }
        try w.writeAll("]},");
    } else try w.writeAll("\"layout\":{\"ok\":false,\"skipped\":true,\"violations\":0,\"overflow\":0,\"tap\":0,\"zero_box\":0,\"a11y\":0,\"breakpoints\":[]},");

    try w.print("\"caps\":{{\"ok\":{s},\"seal\":", .{if (r.escalation == null) "true" else "false"});
    try writeJsonStr(w, r.seal_name);
    try w.writeAll(",\"capabilities\":[");
    try writeCapList(w, r.caps.caps, true);
    try w.writeAll("],\"escalated\":[");
    if (r.escalation) |esc| {
        try writeCapList(w, esc.escalated, true);
        try w.print("],\"code\":\"{s}\"}}", .{esc.code});
    } else try w.writeAll("]}");
    try w.writeByte('}');
    if (r.fix_mode) {
        try w.writeByte(',');
        try check_fix.writeJsonField(r.fixes_applied, w);
        try w.print(",\"formatted_in_place\":{s}", .{if (r.formatted_in_place) "true" else "false"});
    }
    try w.writeByte('}');
}

test "slab audit passes all 5 gates on tests/fixtures/counter.hull and tests/fixtures/gpu_compute_flow.hull (human + valid JSON)" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    for ([_][]const u8{ "tests/fixtures/counter.hull", "tests/fixtures/gpu_compute_flow.hull" }) |target| {
        var aw_h: Io.Writer.Allocating = .init(gpa);
        defer aw_h.deinit();
        try std.testing.expectEqual(@as(u8, 0), try runAudit(io, gpa, &.{target}, &aw_h.writer, null));
        try std.testing.expect(std.mem.indexOf(u8, aw_h.written(), "audit[PASS]") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw_h.written(), "fmt=PASS verify=PASS(0) budget=PASS(") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw_h.written(), "layout=PASS(375/768/1280)") != null);

        var aw_j: Io.Writer.Allocating = .init(gpa);
        defer aw_j.deinit();
        try std.testing.expectEqual(@as(u8, 0), try runAudit(io, gpa, &.{ "--json", target }, &aw_j.writer, null));
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw_j.written(), .{});
        defer parsed.deinit();
        const root = parsed.value.object;
        const gates = root.get("gates").?.object;
        try std.testing.expect(root.get("ok").?.bool and std.mem.eql(u8, target, root.get("file").?.string));
        try std.testing.expect(gates.get("fmt").?.object.get("ok").?.bool);
        try std.testing.expect(gates.get("verify").?.object.get("ok").?.bool and gates.get("verify").?.object.get("error_count").?.integer == 0);
        try std.testing.expect(gates.get("budget").?.object.get("ok").?.bool and gates.get("layout").?.object.get("ok").?.bool and gates.get("caps").?.object.get("ok").?.bool);
    }
}

test "slab audit fails fmt gate on unformatted source with exit 1 and valid JSON" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-audit-fmt" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/ugly.hull";
    try sys.writeFile(io, fpath, "hull   Ugly   {   x:i32   }\n");

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 1), try runAudit(io, gpa, &.{ "--json", fpath }, &aw.writer, null));
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    const fmt_gate = parsed.value.object.get("gates").?.object.get("fmt").?.object;
    try std.testing.expect(!parsed.value.object.get("ok").?.bool and !fmt_gate.get("ok").?.bool and fmt_gate.get("diff_line").?.integer >= 1);
}

test "slab audit fails caps gate when --seal=pure is violated by @dom or @canvas module" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 1), try runAudit(io, gpa, &.{ "--json", "--seal=pure", "tests/fixtures/gpu_compute_flow.hull" }, &aw.writer, null));
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    const caps = parsed.value.object.get("gates").?.object.get("caps").?.object;
    try std.testing.expect(!parsed.value.object.get("ok").?.bool and !caps.get("ok").?.bool);
    try std.testing.expectEqualStrings("E_CAP_ESCALATION", caps.get("code").?.string);
    try std.testing.expect(caps.get("escalated").?.array.items.len >= 2);
}
