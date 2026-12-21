//! CLI budget reporting (`hull check --budget` & `--json` budget metrics).
//! Computes exact compiled `hull_bytes`, `tables`, `gpu_canvases`, `view_nodes`,
//! and `machines` vs effective ceilings (`@budget(...)`, `budget { ... }`, `.config.hull`).

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const verify_mod = @import("hull_verify");
const lsp = @import("hull_lsp");
const config_loader = @import("config_loader.zig");
const cmd_fmt_check = @import("cmd_fmt_check.zig");
const cmd_build = @import("cmd_build.zig");

const lexer = syntax.lexer;

pub const BudgetMetrics = struct {
    hull_bytes: u64 = 0,
    tables: u32 = 0,
    gpu_canvases: u32 = 0,
    view_nodes: u32 = 0,
    machines: u32 = 0,
};

pub const BudgetLimits = struct {
    hull_bytes: ?u64 = null,
    tables: ?u32 = null,
    gpu_canvases: ?u32 = null,
    view_nodes: ?u32 = null,
    machines: ?u32 = null,
};

pub const BudgetReport = struct {
    metrics: BudgetMetrics = .{},
    limits: BudgetLimits = .{},

    pub fn ok(self: BudgetReport) bool {
        if (self.limits.hull_bytes) |l| if (self.metrics.hull_bytes > l) return false;
        if (self.limits.tables) |l| if (self.metrics.tables > l) return false;
        if (self.limits.gpu_canvases) |l| if (self.metrics.gpu_canvases > l) return false;
        if (self.limits.view_nodes) |l| if (self.metrics.view_nodes > l) return false;
        if (self.limits.machines) |l| if (self.metrics.machines > l) return false;
        return true;
    }
};

pub fn computeReport(
    gpa: std.mem.Allocator,
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    vrep: *const verify_mod.VerifyReport,
    cfg_budget: verify_mod.budget_proof.BudgetConfig,
) !BudgetReport {
    var ir = try ir_mod.lower(gpa, src, unit);
    defer ir.deinit(gpa);
    return computeReportIr(src, unit, &ir, vrep, cfg_budget);
}

pub fn computeReportIr(
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    ir: *const ir_mod.IrModule,
    vrep: *const verify_mod.VerifyReport,
    cfg_budget: verify_mod.budget_proof.BudgetConfig,
) BudgetReport {
    var limits: BudgetLimits = .{
        .hull_bytes = cfg_budget.hull_bytes,
        .tables = cfg_budget.tables,
        .gpu_canvases = cfg_budget.gpu_canvases,
        .view_nodes = cfg_budget.view_nodes,
        .machines = cfg_budget.machines,
    };
    if (vrep.budget.hull_bytes) |sb| setMinU64(&limits.hull_bytes, sb);
    mergeAnnotationLimits(src, unit, &limits);

    return .{
        .metrics = .{
            .hull_bytes = vrep.total_hull_bytes,
            .tables = @intCast(ir.tables.items.len),
            .gpu_canvases = @intCast(ir.gpu_canvases.items.len),
            .view_nodes = @intCast(ir.views.nodes.items.len),
            .machines = @intCast(ir.machines.items.len),
        },
        .limits = limits,
    };
}

pub fn headroomPct(measured: u64, limit: u64) f64 {
    if (limit == 0 or measured >= limit) return 0.0;
    return (@as(f64, @floatFromInt(limit - measured)) * 100.0) / @as(f64, @floatFromInt(limit));
}

pub fn writeHuman(rep: *const BudgetReport, path: []const u8, w: anytype) !void {
    const tag = if (rep.ok()) "PASS" else "FAIL";
    try w.print("budget[{s}] {s}:\n", .{ tag, path });
    try writeMetricLine(w, "hull_bytes", rep.metrics.hull_bytes, rep.limits.hull_bytes, "B");
    try writeMetricLine(w, "tables", rep.metrics.tables, optU64(rep.limits.tables), "");
    try writeMetricLine(w, "gpu_canvases", rep.metrics.gpu_canvases, optU64(rep.limits.gpu_canvases), "");
    try writeMetricLine(w, "view_nodes", rep.metrics.view_nodes, optU64(rep.limits.view_nodes), "");
    try writeMetricLine(w, "machines", rep.metrics.machines, optU64(rep.limits.machines), "");
}

fn writeMetricLine(w: anytype, name: []const u8, measured: u64, limit_opt: ?u64, unit_sfx: []const u8) !void {
    if (limit_opt) |lim| {
        if (measured > lim) {
            try w.print("  {s:<12}: {d}{s} / {d}{s} (OVER by {d}{s}, 0.0% headroom)\n", .{
                name, measured, unit_sfx, lim, unit_sfx, measured - lim, unit_sfx,
            });
        } else {
            try w.print("  {s:<12}: {d}{s} / {d}{s} ({d:.1}% headroom)\n", .{
                name, measured, unit_sfx, lim, unit_sfx, headroomPct(measured, lim),
            });
        }
    } else {
        try w.print("  {s:<12}: {d}{s} (no ceiling)\n", .{ name, measured, unit_sfx });
    }
}

pub fn writeJsonField(rep: *const BudgetReport, w: anytype) !void {
    try w.print("\"budget\":{{\"ok\":{s},\"hull_bytes\":", .{if (rep.ok()) "true" else "false"});
    try writeMetricJson(w, rep.metrics.hull_bytes, rep.limits.hull_bytes);
    try w.writeAll(",\"tables\":");
    try writeMetricJson(w, rep.metrics.tables, optU64(rep.limits.tables));
    try w.writeAll(",\"gpu_canvases\":");
    try writeMetricJson(w, rep.metrics.gpu_canvases, optU64(rep.limits.gpu_canvases));
    try w.writeAll(",\"view_nodes\":");
    try writeMetricJson(w, rep.metrics.view_nodes, optU64(rep.limits.view_nodes));
    try w.writeAll(",\"machines\":");
    try writeMetricJson(w, rep.metrics.machines, optU64(rep.limits.machines));
    try w.writeByte('}');
}

fn writeMetricJson(w: anytype, measured: u64, limit_opt: ?u64) !void {
    if (limit_opt) |lim| {
        const within = measured <= lim;
        try w.print("{{\"measured\":{d},\"limit\":{d},\"headroom_pct\":{d:.1},\"ok\":{s}}}", .{
            measured, lim, headroomPct(measured, lim), if (within) "true" else "false",
        });
    } else {
        try w.print("{{\"measured\":{d},\"limit\":null,\"headroom_pct\":null,\"ok\":true}}", .{measured});
    }
}

fn optU64(v: ?u32) ?u64 {
    return if (v) |n| n else null;
}

fn setMinU64(slot: *?u64, v: u64) void {
    if (slot.*) |cur| {
        if (v < cur) slot.* = v;
    } else {
        slot.* = v;
    }
}

fn setMinU32(slot: *?u32, v: u32) void {
    if (slot.*) |cur| {
        if (v < cur) slot.* = v;
    } else {
        slot.* = v;
    }
}

fn isInsideDecl(unit: *const syntax.ParsedUnit, tok_idx: usize) bool {
    for (unit.parse.decls.items(.start_tok), unit.parse.decls.items(.end_tok)) |s, e| {
        if (tok_idx >= s and tok_idx < e) return true;
    }
    return false;
}

fn skipComments(tags: []const lexer.Tag, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit and tags[i] == .comment) : (i += 1) {}
    return i;
}

fn findCloseParen(tags: []const lexer.Tag, lp: usize, limit: usize) ?usize {
    var d: usize = 0;
    for (lp..limit) |i| {
        if (tags[i] == .l_paren) d += 1 else if (tags[i] == .r_paren) {
            d -= 1;
            if (d == 0) return i;
        }
    }
    return null;
}

fn parseStrictUint(text: []const u8) ?u64 {
    var val: u64 = 0;
    var digits: usize = 0;
    for (text) |c| {
        if (c == '_') continue;
        if (c < '0' or c > '9') return null;
        val = std.math.add(u64, std.math.mul(u64, val, 10) catch return null, c - '0') catch return null;
        digits += 1;
    }
    return if (digits > 0) val else null;
}

fn mergeAnnotationLimits(src: []const u8, unit: *const syntax.ParsedUnit, out: *BudgetLimits) void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    var depth: usize = 0;
    var i: usize = 0;
    while (i < tags.len) : (i += 1) {
        if (tags[i] == .l_brace) { depth += 1; continue; }
        if (tags[i] == .r_brace) { depth -|= 1; continue; }
        if (depth != 0 or tags[i] != .annotation or isInsideDecl(unit, i)) continue;
        if (!std.mem.eql(u8, lexer.sliceOf(src, tokens, i), "@budget")) continue;

        const lp = skipComments(tags, i + 1, tags.len);
        if (lp >= tags.len or tags[lp] != .l_paren) continue;
        const rp = findCloseParen(tags, lp, tags.len) orelse return;
        var k = skipComments(tags, lp + 1, rp);
        while (k < rp) {
            if (tags[k] == .comma) { k = skipComments(tags, k + 1, rp); continue; }
            const col = skipComments(tags, k + 1, rp);
            if (col < rp and tags[col] == .colon) {
                const key = lexer.sliceOf(src, tokens, k);
                const val_tok = skipComments(tags, col + 1, rp);
                if (val_tok < rp and tags[val_tok] == .number) {
                    const raw = lexer.sliceOf(src, tokens, val_tok);
                    if (std.mem.eql(u8, key, "hull_bytes")) {
                        if (verify_mod.layout.parseByteSize(raw)) |v| setMinU64(&out.hull_bytes, v);
                    } else if (std.mem.eql(u8, key, "hull_kb")) {
                        if (parseStrictUint(raw)) |kb| {
                            if (std.math.mul(u64, kb, 1024) catch null) |v| setMinU64(&out.hull_bytes, v);
                        }
                    } else if (std.mem.eql(u8, key, "tables")) {
                        if (parseStrictUint(raw)) |v| if (v <= std.math.maxInt(u32)) setMinU32(&out.tables, @intCast(v));
                    } else if (std.mem.eql(u8, key, "gpu_canvases")) {
                        if (parseStrictUint(raw)) |v| if (v <= std.math.maxInt(u32)) setMinU32(&out.gpu_canvases, @intCast(v));
                    } else if (std.mem.eql(u8, key, "view_nodes")) {
                        if (parseStrictUint(raw)) |v| if (v <= std.math.maxInt(u32)) setMinU32(&out.view_nodes, @intCast(v));
                    } else if (std.mem.eql(u8, key, "machines")) {
                        if (parseStrictUint(raw)) |v| if (v <= std.math.maxInt(u32)) setMinU32(&out.machines, @intCast(v));
                    }
                    k = skipComments(tags, val_tok + 1, rp);
                    continue;
                }
            }
            k += 1;
        }
        i = rp;
    }
}

test ".config.hull budget section enforces Pass 15 ceilings in slab check and slab build" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-cfg-budget" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const app_path = dir ++ "/app.hull";
    try sys.writeFile(io, app_path,
        \\machine Flow { initial: Idle state Idle { on GO -> Done } @terminal state Done {} }
        \\hull A[64, ring] { vals: [64]u64 }
        \\hull B[8, ring] { flags: [8]u8 }
        \\view App(a: A, b: B) { @dom Stack(dir: Col, role: Main, data_hull_machine: "Flow") { Heading(label: "Hi") Badge(label: "Ok") } }
    );

    // 1. Tight .config.hull budget triggers E_BUDGET_* in check AND build
    try sys.writeFile(io, dir ++ "/.config.hull",
        \\config {
        \\  budget {
        \\    hull_bytes: 64
        \\    tables: 1
        \\    view_nodes: 2
        \\    machines: 0
        \\  }
        \\}
    );
    var aw_bad: Io.Writer.Allocating = .init(gpa);
    defer aw_bad.deinit();
    const rc_bad = try cmd_fmt_check.runCheck(io, gpa, &.{ "--budget", "--json", app_path }, &aw_bad.writer, null);
    try std.testing.expectEqual(@as(u8, 1), rc_bad);
    const j_bad = aw_bad.written();
    try std.testing.expect(std.mem.indexOf(u8, j_bad, "E_BUDGET_HULL_EXCEEDED") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_bad, "E_BUDGET_TABLES_EXCEEDED") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_bad, "E_BUDGET_NODES_EXCEEDED") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_bad, "E_BUDGET_MACHINES_EXCEEDED") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_bad, "\"budget\":{\"ok\":false") != null);

    var aw_build_bad: Io.Writer.Allocating = .init(gpa);
    defer aw_build_bad.deinit();
    const b_bad = try cmd_build.runBuild(io, gpa, &.{ app_path, "--out=" ++ dir ++ "/dist" }, &aw_build_bad.writer, null);
    try std.testing.expectEqual(@as(u8, 1), b_bad);
    try std.testing.expect(std.mem.indexOf(u8, aw_build_bad.written(), "E_BUDGET_HULL_EXCEEDED") != null);

    // 2. Generous .config.hull budget passes check and build with headroom %
    try sys.writeFile(io, dir ++ "/.config.hull",
        \\config {
        \\  budget {
        \\    hull_kb: 16
        \\    tables: 4
        \\    gpu_canvases: 1
        \\    view_nodes: 16
        \\    machines: 2
        \\  }
        \\}
    );
    var aw_ok: Io.Writer.Allocating = .init(gpa);
    defer aw_ok.deinit();
    const rc_ok = try cmd_fmt_check.runCheck(io, gpa, &.{ "--budget", app_path }, &aw_ok.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_ok);
    try std.testing.expect(std.mem.indexOf(u8, aw_ok.written(), "budget[PASS]") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_ok.written(), "% headroom)") != null);

    // 3. Also verify config_loader -> lsp.Server integration roundtrip
    var cfg = try config_loader.loadNearestConfig(io, gpa, app_path);
    defer cfg.deinit(gpa);
    var srv: lsp.Server = .{ .verify_options = cfg.toVerifyOptions() };
    defer srv.deinit(gpa);
    const diag_ok = (try srv.handleMessage(gpa, "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{\"textDocument\":{\"uri\":\"file:///app.hull\",\"text\":\"hull A[8, ring] { x: [8]u8 }\"}}}")).?;
    defer gpa.free(diag_ok);
    try std.testing.expect(std.mem.indexOf(u8, diag_ok, "E_BUDGET_") == null);
}

test "slab check --budget reports accurate metrics on tests/fixtures/counter.hull and tests/fixtures/gpu_compute_flow.hull" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };

    var aw_c: Io.Writer.Allocating = .init(gpa);
    defer aw_c.deinit();
    const rc_c = try cmd_fmt_check.runCheck(io, gpa, &.{ "--budget", "tests/fixtures/counter.hull" }, &aw_c.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_c);
    const out_c = aw_c.written();
    try std.testing.expect(std.mem.indexOf(u8, out_c, "budget[PASS] tests/fixtures/counter.hull:") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_c, "hull_bytes") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_c, "/ 64B") != null);
    try std.testing.expect(std.mem.indexOf(u8, out_c, "headroom") != null);

    var aw_cj: Io.Writer.Allocating = .init(gpa);
    defer aw_cj.deinit();
    const rc_cj = try cmd_fmt_check.runCheck(io, gpa, &.{ "--budget", "--json", "tests/fixtures/counter.hull" }, &aw_cj.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_cj);
    var pc = try std.json.parseFromSlice(std.json.Value, gpa, aw_cj.written(), .{});
    defer pc.deinit();
    const bc = pc.value.object.get("budget").?.object;
    try std.testing.expect(bc.get("ok").?.bool);
    try std.testing.expectEqual(@as(i64, 1), bc.get("tables").?.object.get("measured").?.integer);
    try std.testing.expectEqual(@as(i64, 0), bc.get("gpu_canvases").?.object.get("measured").?.integer);
    try std.testing.expectEqual(@as(i64, 4), bc.get("view_nodes").?.object.get("measured").?.integer);
    try std.testing.expectEqual(@as(i64, 0), bc.get("machines").?.object.get("measured").?.integer);
    try std.testing.expectEqual(@as(i64, 64), bc.get("hull_bytes").?.object.get("limit").?.integer);

    var aw_r: Io.Writer.Allocating = .init(gpa);
    defer aw_r.deinit();
    const rc_r = try cmd_fmt_check.runCheck(io, gpa, &.{ "--budget", "--json", "tests/fixtures/gpu_compute_flow.hull" }, &aw_r.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_r);
    var pr = try std.json.parseFromSlice(std.json.Value, gpa, aw_r.written(), .{});
    defer pr.deinit();
    const br = pr.value.object.get("budget").?.object;
    try std.testing.expect(br.get("ok").?.bool);
    try std.testing.expectEqual(@as(i64, 3), br.get("tables").?.object.get("measured").?.integer);
    try std.testing.expectEqual(@as(i64, 1), br.get("gpu_canvases").?.object.get("measured").?.integer);
    try std.testing.expect(br.get("view_nodes").?.object.get("measured").?.integer >= 20);
    try std.testing.expectEqual(@as(i64, 1), br.get("machines").?.object.get("measured").?.integer);
    try std.testing.expect(br.get("hull_bytes").?.object.get("measured").?.integer > 65536);
    try std.testing.expectEqual(@as(i64, 2 * 1024 * 1024), br.get("hull_bytes").?.object.get("limit").?.integer);
}
