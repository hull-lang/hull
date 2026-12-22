//! Pass 15: Unified Compile-Time Memory & Render-Frame Budget Proof (`@budget(...)` + `budget { ... }` + `VerifyOptions`).
//! Unifies `@budget(...)`, `budget { ... }` block, and `VerifyOptions.budget` into one
//! `BudgetConfig` ceiling model so `hull_bytes`, `cold_bytes`, `tables`, `gpu_canvases`,
//! `view_nodes`, and `machines` are enforced identically from every declaration surface.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `slab_ir`, `layout`, `scan`, `suggest`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const layout = @import("layout.zig");
const scan = @import("scan.zig");
const suggest = @import("suggest.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;

pub const INVALID_TIP = "Use @budget(hull_bytes: N, hull_kb: N, cold_bytes: N, tables: N, gpu_canvases: N, view_nodes: N, machines: N) with non-negative integer values.";

pub const BudgetConfig = struct {
    hull_bytes: ?u64 = null,
    cold_bytes: ?u64 = null,
    tables: ?u32 = null,
    gpu_canvases: ?u32 = null,
    view_nodes: ?u32 = null,
    machines: ?u32 = null,
    max_dom_nodes: ?u32 = null,
    max_dirty_ops: ?u32 = null,
    measured_cold_bytes: ?u64 = null,

    pub fn hasAny(self: BudgetConfig) bool {
        return self.hull_bytes != null or self.cold_bytes != null or self.tables != null or
            self.gpu_canvases != null or self.view_nodes != null or self.machines != null or
            self.measured_cold_bytes != null;
    }
};

const Key = enum {
    hull_bytes,
    hull_kb,
    cold_bytes,
    tables,
    gpu_canvases,
    view_nodes,
    machines,
    max_dom_nodes,
    max_dirty_ops,
};

const key_map = std.StaticStringMap(Key).initComptime(.{
    .{ "hull_bytes", .hull_bytes },
    .{ "hull_kb", .hull_kb },
    .{ "cold_bytes", .cold_bytes },
    .{ "tables", .tables },
    .{ "gpu_canvases", .gpu_canvases },
    .{ "view_nodes", .view_nodes },
    .{ "machines", .machines },
    .{ "max_dom_nodes", .max_dom_nodes },
    .{ "max_dirty_ops", .max_dirty_ops },
});

const Span = struct { start: u32 = 0, end: u32 = 0 };
const Limit = struct { value: u64, span: Span, from_block_only: bool = false };
const ParsedBudget = struct {
    // 0:slab, 1:tables, 2:canvases, 3:nodes, 4:machines, 5:cold_bytes
    limits: [6]?Limit = .{ null, null, null, null, null, null },
    default_span: Span = .{},
    fn needsIr(self: ParsedBudget) bool {
        return self.limits[1] != null or self.limits[2] != null or self.limits[3] != null or self.limits[4] != null;
    }
};

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, slabs: []const layout.SlabLayout, total_hull_bytes: u64, options: BudgetConfig, sink: DiagSink) !void {
    return runCheck(gpa, source, unit, slabs, total_hull_bytes, null, options, sink);
}

pub fn checkWithIr(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, slabs: []const layout.SlabLayout, total_hull_bytes: u64, ir: *const ir_mod.IrModule, options: BudgetConfig, sink: DiagSink) !void {
    return runCheck(gpa, source, unit, slabs, total_hull_bytes, ir, options, sink);
}

/// Checks measured cold/bundle bytes against a declared `cold_bytes` budget ceiling.
pub fn checkColdBytes(
    gpa: std.mem.Allocator,
    source: []const u8,
    measured_cold_bytes: u64,
    cold_limit: u64,
    span_start: u32,
    span_end: u32,
    sink: DiagSink,
) !void {
    if (measured_cold_bytes <= cold_limit) return;
    const ce = try sink.allocPrint(gpa, "measured cold_bytes = {d}B > budget.cold_bytes = {d}B (over by {d}B)", .{
        measured_cold_bytes,
        cold_limit,
        measured_cold_bytes - cold_limit,
    });
    const tip = try sink.allocPrint(gpa, "Reduce emitted bundle/cold size or raise cold_bytes to at least {d}B.", .{measured_cold_bytes});
    try sink.emit(gpa, source, span_start, span_end, "E_BUDGET_COLD_EXCEEDED", "measured cold bundle size exceeds declared cold_bytes budget ceiling", ce, tip, null);
}

fn runCheck(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, slabs: []const layout.SlabLayout, total_hull_bytes: u64, ir_opt: ?*const ir_mod.IrModule, options: BudgetConfig, sink: DiagSink) !void {
    const has_ann = hasModuleBudget(source, unit);
    const has_blk = hasBudgetBlock(unit);
    if (!has_ann and !has_blk and !options.hasAny()) return;

    var parsed: ParsedBudget = .{};
    if (has_ann) try parseModuleBudgets(gpa, source, unit, &parsed, sink);
    if (has_blk) try parseBudgetBlocks(gpa, source, unit, &parsed, sink);

    const opt_vals = [6]?u64{
        options.hull_bytes,
        optU64(options.tables),
        optU64(options.gpu_canvases),
        optU64(options.view_nodes),
        optU64(options.machines),
        options.cold_bytes,
    };
    for (opt_vals, 0..) |ov, idx| if (ov) |v| {
        const sp = if (parsed.limits[idx]) |c| c.span else parsed.default_span;
        setMin(&parsed.limits[idx], v, sp, false);
    };

    if (parsed.limits[0]) |lim| {
        // Avoid duplicating `E_BUDGET_HULL_EXCEEDED` when only a `budget { hull_bytes: ... }` block
        // triggered `preventer`'s `E_BUDGET_EXCEEDED`, while still firing whenever `@budget` or options apply.
        if (!lim.from_block_only) try checkSlabLimit(gpa, source, slabs, total_hull_bytes, lim, sink);
    }
    if (options.measured_cold_bytes) |measured| {
        if (parsed.limits[5]) |lim| {
            try checkColdBytes(gpa, source, measured, lim.value, lim.span.start, lim.span.end, sink);
        }
    }
    if (!parsed.needsIr()) return;
    if (ir_opt) |ir| return checkIrLimits(gpa, source, ir, parsed, sink);
    var ir = try ir_mod.lower(gpa, source, unit);
    defer ir.deinit(gpa);
    try checkIrLimits(gpa, source, &ir, parsed, sink);
}

fn hasBudgetBlock(unit: *const syntax.ParsedUnit) bool {
    for (unit.parse.decls.items(.kind)) |k| if (k == .budget) return true;
    return false;
}

fn hasModuleBudget(source: []const u8, unit: *const syntax.ParsedUnit) bool {
    var depth: usize = 0;
    for (unit.tokens.items(.tag), 0..) |tag, i| {
        if (tag == .l_brace) { depth += 1; continue; }
        if (tag == .r_brace) { depth -|= 1; continue; }
        if (depth == 0 and tag == .annotation and !isInsideDecl(unit, i) and
            std.mem.eql(u8, lexer.sliceOf(source, &unit.tokens, i), "@budget")) return true;
    }
    return false;
}

fn isInsideDecl(unit: *const syntax.ParsedUnit, tok_idx: usize) bool {
    for (unit.parse.decls.items(.start_tok), unit.parse.decls.items(.end_tok)) |s, e| if (tok_idx >= s and tok_idx < e) return true;
    return false;
}

fn tokSpan(source: []const u8, tokens: *const TokenList, idx: usize) Span {
    const bs = tokens.items(.start)[idx];
    return .{ .start = bs, .end = @intCast(lexer.tokenEnd(source, tokens.items(.tag)[idx], bs)) };
}

fn emitInvalid(gpa: std.mem.Allocator, source: []const u8, sp: Span, msg: []const u8, ce: []const u8, sink: DiagSink) !void {
    try sink.emit(gpa, source, sp.start, sp.end, "E_BUDGET_INVALID", msg, ce, INVALID_TIP, null);
}

fn parseBudgetBlocks(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, out: *ParsedBudget, sink: DiagSink) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const start_toks = decls.items(.start_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);

    for (kinds, 0..) |k, di| {
        if (k != .budget) continue;
        const bs: usize = body_starts[di] + 1;
        const limit: usize = end_toks[di] -| 1;
        if (out.default_span.end == 0 and start_toks[di] < tags.len) {
            out.default_span = tokSpan(source, tokens, start_toks[di]);
        }
        var cur = scan.skipComments(tags, bs, limit);
        while (cur < limit) {
            if (tags[cur] == .comma) {
                cur = scan.skipComments(tags, cur + 1, limit);
                continue;
            }
            const next_sep = findBlockItemEnd(source, tokens, cur, limit);
            try parseBudgetItem(gpa, source, tokens, cur, next_sep, true, out, sink);
            cur = if (next_sep < limit and tags[next_sep] == .comma)
                scan.skipComments(tags, next_sep + 1, limit)
            else
                scan.skipComments(tags, next_sep, limit);
        }
    }
}

fn findBlockItemEnd(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) usize {
    const tags = tokens.items(.tag);
    var i = start;
    var depth: usize = 0;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_paren or tags[i] == .l_bracket) {
            depth += 1;
        } else if (tags[i] == .r_paren or tags[i] == .r_bracket) {
            depth -|= 1;
        } else if (depth == 0) {
            if (tags[i] == .comma) return i;
            if (i > start and tags[i] != .comment and lexer.hasNewlineBetween(source, tokens, i - 1, i)) return i;
        }
    }
    return limit;
}

fn parseModuleBudgets(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, out: *ParsedBudget, sink: DiagSink) !void {
    const tokens, const tags = .{ &unit.tokens, unit.tokens.items(.tag) };
    var depth: usize = 0;
    var i: usize = 0;
    while (i < tags.len) : (i += 1) {
        if (tags[i] == .l_brace) { depth += 1; continue; }
        if (tags[i] == .r_brace) { depth -|= 1; continue; }
        if (depth != 0 or tags[i] != .annotation or isInsideDecl(unit, i)) continue;
        if (!std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "@budget")) continue;

        const lp = scan.skipComments(tags, i + 1, tags.len);
        if (lp >= tags.len or tags[lp] != .l_paren) {
            try emitInvalid(gpa, source, tokSpan(source, tokens, i), "malformed @budget(...) declaration", "missing '(' after @budget", sink);
            continue;
        }
        const rp = scan.findMatchingParen(tags, lp, tags.len) orelse {
            try emitInvalid(gpa, source, tokSpan(source, tokens, lp), "malformed @budget(...) declaration", "unclosed '(' in @budget(...)", sink);
            return;
        };
        const full_sp: Span = .{ .start = tokens.items(.start)[i], .end = tokSpan(source, tokens, rp).end };
        if (out.default_span.end == 0) out.default_span = full_sp;

        var k = scan.skipComments(tags, lp + 1, rp);
        if (k >= rp) {
            try emitInvalid(gpa, source, full_sp, "malformed @budget(...) declaration", "empty @budget(...) declaration", sink);
        }
        while (k < rp) {
            if (tags[k] == .comma) { k = scan.skipComments(tags, k + 1, rp); continue; }
            const next_sep = scan.findPropValueEnd(tags, k, rp);
            try parseBudgetItem(gpa, source, tokens, k, next_sep, false, out, sink);
            k = if (next_sep < rp) scan.skipComments(tags, next_sep + 1, rp) else rp;
        }
        i = rp;
    }
}

fn parseBudgetItem(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, k: usize, next_sep: usize, from_block: bool, out: *ParsedBudget, sink: DiagSink) !void {
    const tags = tokens.items(.tag);
    if (!scan.isWordTag(tags[k])) {
        const ce = try sink.allocPrint(gpa, "expected key: value pair inside @budget(...), got '{s}'", .{lexer.sliceOf(source, tokens, k)});
        return emitInvalid(gpa, source, tokSpan(source, tokens, k), "malformed @budget(...) declaration", ce, sink);
    }
    const key = lexer.sliceOf(source, tokens, k);
    const colon = scan.skipComments(tags, k + 1, next_sep);
    if (colon >= next_sep or tags[colon] != .colon) {
        const ce = try sink.allocPrint(gpa, "missing ':' after @budget key '{s}'", .{key});
        return emitInvalid(gpa, source, tokSpan(source, tokens, k), "malformed @budget(...) declaration", ce, sink);
    }
    const val_tok = scan.skipComments(tags, colon + 1, next_sep);
    if (val_tok >= next_sep) {
        const ce = try sink.allocPrint(gpa, "missing value for @budget key '{s}'", .{key});
        return emitInvalid(gpa, source, tokSpan(source, tokens, colon), "non-numeric budget value inside @budget(...)", ce, sink);
    }
    const kind = key_map.get(key) orelse {
        const sp = tokSpan(source, tokens, k);
        const budget_keys = [_][]const u8{ "hull_bytes", "hull_kb", "cold_bytes", "tables", "gpu_canvases", "view_nodes", "machines", "max_dom_nodes", "max_dirty_ops" };
        const m = suggest.findClosest(key, &budget_keys);
        const fix = try suggest.makeFix(gpa, sink, sp.start, sp.end, m);
        const ce = try sink.allocPrint(gpa, "unknown @budget key '{s}'", .{key});
        const tip = try suggest.tipWithSuggestion(gpa, sink, "", INVALID_TIP, m);
        return sink.emit(gpa, source, sp.start, sp.end, "E_BUDGET_INVALID", "unknown key inside @budget(...)", ce, tip, fix);
    };

    if (tags[val_tok] == .number and scan.skipComments(tags, val_tok + 1, next_sep) == next_sep) {
        const raw = lexer.sliceOf(source, tokens, val_tok);
        const parsed_val: ?u64 = switch (kind) {
            .hull_bytes, .cold_bytes => layout.parseByteSize(raw),
            .hull_kb => if (parseStrictUint(raw)) |kb| std.math.mul(u64, kb, 1024) catch null else null,
            else => if (parseStrictUint(raw)) |v| (if (v <= std.math.maxInt(u32)) v else null) else null,
        };
        if (parsed_val) |v| {
            const slot_opt: ?usize = switch (kind) {
                .hull_bytes, .hull_kb => 0,
                .tables => 1,
                .gpu_canvases => 2,
                .view_nodes => 3,
                .machines => 4,
                .cold_bytes => 5,
                .max_dom_nodes, .max_dirty_ops => null,
            };
            if (slot_opt) |slot_idx| {
                setMin(&out.limits[slot_idx], v, .{ .start = tokens.items(.start)[k], .end = tokSpan(source, tokens, val_tok).end }, from_block);
            }
            return;
        }
    }
    const last_tok = scan.prevNonComment(tags, next_sep, val_tok) orelse val_tok;
    const vsp: Span = .{ .start = tokens.items(.start)[val_tok], .end = tokSpan(source, tokens, last_tok).end };
    const ce = try sink.allocPrint(gpa, "@budget key '{s}' expects a non-negative integer, got '{s}'", .{ key, source[vsp.start..vsp.end] });
    try emitInvalid(gpa, source, vsp, "non-numeric budget value inside @budget(...)", ce, sink);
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

fn optU64(v: ?u32) ?u64 {
    return if (v) |n| n else null;
}

fn setMin(slot: *?Limit, value: u64, span: Span, from_block: bool) void {
    if (slot.*) |*cur| {
        if (!from_block) cur.from_block_only = false;
        if (value < cur.value) {
            cur.value = value;
            cur.span = span;
        }
    } else {
        slot.* = .{ .value = value, .span = span, .from_block_only = from_block };
    }
}

fn checkSlabLimit(gpa: std.mem.Allocator, source: []const u8, slabs: []const layout.SlabLayout, total: u64, l: Limit, sink: DiagSink) !void {
    if (total <= l.value) return;
    var largest: ?*const layout.SlabLayout = null;
    for (slabs) |*s| if (!s.is_gpu_only and (largest == null or s.hull_bytes > largest.?.hull_bytes)) { largest = s; };
    const need_kb = (total / 1024) + @intFromBool((total % 1024) != 0);
    const ce = if (largest) |b| try sink.allocPrint(gpa, "measured total_hull_bytes = {d}B > budget = {d}B (over by {d}B; largest table '{s}' uses {d}B)", .{ total, l.value, total - l.value, b.name, b.hull_bytes })
        else try sink.allocPrint(gpa, "measured total_hull_bytes = {d}B > budget = {d}B (over by {d}B)", .{ total, l.value, total - l.value });
    const tip = if (largest) |b| try sink.allocPrint(gpa, "Reduce '{s}' capacity/arena size or raise @budget(hull_bytes: {d}) (hull_kb: {d}).", .{ b.name, total, need_kb })
        else try sink.allocPrint(gpa, "Raise @budget(hull_bytes: {d}) (hull_kb: {d}) or reduce slab table capacities.", .{ total, need_kb });
    try sink.emit(gpa, source, l.span.start, l.span.end, "E_BUDGET_HULL_EXCEEDED", "measured SoA slab memory exceeds declared @budget ceiling", ce, tip, null);
}

fn checkIrLimits(gpa: std.mem.Allocator, source: []const u8, ir: *const ir_mod.IrModule, p: ParsedBudget, sink: DiagSink) !void {
    const specs = [_]struct { idx: usize, measured: usize, code: []const u8, key: []const u8, msg: []const u8, advice: []const u8 }{
        .{ .idx = 1, .measured = ir.tables.items.len, .code = "E_BUDGET_TABLES_EXCEEDED", .key = "tables", .msg = "slab table count exceeds declared @budget(tables) ceiling", .advice = "Merge or remove unused slab tables" },
        .{ .idx = 2, .measured = ir.gpu_canvases.items.len, .code = "E_BUDGET_CANVASES_EXCEEDED", .key = "gpu_canvases", .msg = "@canvas count exceeds declared @budget(gpu_canvases) ceiling", .advice = "Consolidate @canvas Canvas layers" },
        .{ .idx = 3, .measured = ir.views.nodes.items.len, .code = "E_BUDGET_NODES_EXCEEDED", .key = "view_nodes", .msg = "static view node count exceeds declared @budget(view_nodes) ceiling", .advice = "Simplify view tree or virtualize lists with @window(...)" },
        .{ .idx = 4, .measured = ir.machines.items.len, .code = "E_BUDGET_MACHINES_EXCEEDED", .key = "machines", .msg = "state machine count exceeds declared @budget(machines) ceiling", .advice = "Consolidate state machines" },
    };
    for (specs) |s| {
        const l = p.limits[s.idx] orelse continue;
        if (s.measured <= l.value) continue;
        const ce = try sink.allocPrint(gpa, "measured {s} = {d} > budget.{s} = {d} (over by {d})", .{ s.key, s.measured, s.key, l.value, s.measured - l.value });
        const tip = try sink.allocPrint(gpa, "{s} or raise @budget({s}: {d}).", .{ s.advice, s.key, s.measured });
        try sink.emit(gpa, source, l.span.start, l.span.end, s.code, s.msg, ce, tip, null);
    }
}

test "Pass 15 positive proof: @budget within all ceilings and route @budget ignored" {
    const root = @import("root.zig");
    const gpa = std.testing.allocator;
    const src =
        \\@budget(hull_kb: 16, tables: 2, gpu_canvases: 1, view_nodes: 32, machines: 1)
        \\machine Flow { initial: Idle state Idle { on GO -> Done } @terminal state Done {} }
        \\hull Candles[16, ring] { close: [16]f32 }
        \\hull Meta[8, ring] { flags: [8]u8 }
        \\view Dash(candles: Candles) { @dom Stack(dir: Col, role: Main) { Heading(label: "Dash") @canvas Canvas(label: "Candles", role: Img, width: 320px, height: 180px) { each c in candles.close { Circle(x: c.x, y: c.y, r: 3px) } } } }
        \\route "/dash" { @budget(8KB), view: Dash }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var rep = try root.verify(gpa, src, &unit);
    defer rep.deinit(gpa);
    for ([_][]const u8{ "E_BUDGET_HULL_EXCEEDED", "E_BUDGET_TABLES_EXCEEDED", "E_BUDGET_CANVASES_EXCEEDED", "E_BUDGET_NODES_EXCEEDED", "E_BUDGET_MACHINES_EXCEEDED", "E_BUDGET_INVALID" }) |code| {
        try std.testing.expect(!rep.hasCode(code));
    }
}

test "Pass 15 negative oracles: all E_BUDGET_* diagnostics + unified budget block & cold_bytes" {
    const root = @import("root.zig");
    const gpa = std.testing.allocator;
    const cases = [_]struct { src: []const u8, code: []const u8, line: u32, col: u32, needle: []const u8 }{
        .{ .src = "@budget(hull_bytes: 64)\nhull Big[64, ring] { payload: [64]u64 }", .code = "E_BUDGET_HULL_EXCEEDED", .line = 1, .col = 9, .needle = "largest table 'Big'" },
        .{ .src = "@budget(tables: 1)\nhull A[8, ring] { x: [8]u8 }\nhull B[8, ring] { y: [8]u8 }", .code = "E_BUDGET_TABLES_EXCEEDED", .line = 1, .col = 9, .needle = "measured tables = 2" },
        .{ .src = "budget { tables: 0 }\nhull A[8, ring] { x: [8]u8 }", .code = "E_BUDGET_TABLES_EXCEEDED", .line = 1, .col = 10, .needle = "measured tables = 1" },
        .{
            .src = "@budget(gpu_canvases: 1)\nhull Pts[8, ring] { x: [8]f32 }\n" ++
                "view V(pts: Pts) { @dom Stack(dir: Col) { " ++
                "@canvas Canvas(label: \"A\", role: Img) { each p in pts.x { Circle(x: p.x, y: p.y, r: 2px) } } " ++
                "@canvas Canvas(label: \"B\", role: Img) { each p in pts.x { Circle(x: p.x, y: p.y, r: 2px) } } } }",
            .code = "E_BUDGET_CANVASES_EXCEEDED",
            .line = 1,
            .col = 9,
            .needle = "measured gpu_canvases = 2",
        },
        .{ .src = "@budget(view_nodes: 2)\nview V() { @dom Stack(dir: Col) { Heading(label: \"A\") Badge(label: \"B\") } }", .code = "E_BUDGET_NODES_EXCEEDED", .line = 1, .col = 9, .needle = "measured view_nodes = 3" },
        .{ .src = "@budget(machines: 1)\nmachine M1 { initial: A state A { on GO -> B } @terminal state B {} }\nmachine M2 { initial: X state X { on GO -> Y } @terminal state Y {} }", .code = "E_BUDGET_MACHINES_EXCEEDED", .line = 1, .col = 9, .needle = "measured machines = 2" },
        .{ .src = "@budget(bogus: 4)\nhull A[8, ring] { x: [8]u8 }", .code = "E_BUDGET_INVALID", .line = 1, .col = 9, .needle = "unknown @budget key 'bogus'" },
        .{ .src = "@budget(\n  tables: \"two\"\n)\nhull A[8, ring] { x: [8]u8 }", .code = "E_BUDGET_INVALID", .line = 2, .col = 11, .needle = "expects a non-negative integer" },
        .{ .src = "@budget(hull_kb: -4)\nhull A[8, ring] { x: [8]u8 }", .code = "E_BUDGET_INVALID", .line = 1, .col = 18, .needle = "got '-4'" },
    };
    for (cases) |c| {
        var unit = try syntax.parseUnit(gpa, c.src);
        defer unit.deinit(gpa);
        var rep = try root.verify(gpa, c.src, &unit);
        defer rep.deinit(gpa);
        var found = false;
        for (rep.diagnostics.items) |d| {
            if (!std.mem.eql(u8, d.code, c.code)) continue;
            found = true;
            try std.testing.expectEqual(c.line, d.line);
            try std.testing.expectEqual(c.col, d.col);
            try std.testing.expect(d.tip.len > 0);
            try std.testing.expect(std.mem.indexOf(u8, d.counterexample, c.needle) != null);
        }
        try std.testing.expect(found);
    }

    // Unified cold_bytes ceiling check
    const cold_src = "budget { cold_bytes: 16KB }\nhull A[8, ring] { x: [8]u8 }";
    var u_cold = try syntax.parseUnit(gpa, cold_src);
    defer u_cold.deinit(gpa);
    var r_cold = try root.verifyWithOptions(gpa, cold_src, &u_cold, .{ .budget = .{ .measured_cold_bytes = 20 * 1024 } });
    defer r_cold.deinit(gpa);
    try std.testing.expect(r_cold.hasCode("E_BUDGET_COLD_EXCEEDED"));
}

test "Pass 15 VerifyOptions ceilings work without @budget annotation" {
    const root = @import("root.zig");
    const gpa = std.testing.allocator;
    const src = "hull A[16, ring] { x: [16]u64 }\nhull B[8, ring] { y: [8]u8 }";
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var rep = try root.verifyWithOptions(gpa, src, &unit, .{ .budget = .{ .hull_bytes = 64, .tables = 1 } });
    defer rep.deinit(gpa);
    try std.testing.expect(rep.hasCode("E_BUDGET_HULL_EXCEEDED"));
    try std.testing.expect(rep.hasCode("E_BUDGET_TABLES_EXCEEDED"));
}
