//! Pass 15 `@budget(...)` LSP hover intelligence and `E_BUDGET_*` quick-fix synthesizer.
//! Pure over `slab_syntax` and `slab_verify` (zero OS I/O).

const std = @import("std");
const syntax = @import("hull_syntax");
const verify_mod = @import("hull_verify");

const lexer = syntax.lexer;
const ast = syntax.ast;
const Tag = lexer.Tag;

pub const JsonEscapeFn = fn (std.mem.Allocator, *std.ArrayList(u8), []const u8) anyerror!void;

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

pub fn measureMetrics(
    gpa: std.mem.Allocator,
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    vrep: *const verify_mod.VerifyReport,
) !BudgetMetrics {
    var metrics: BudgetMetrics = .{ .hull_bytes = vrep.total_hull_bytes };
    var probe_diags: std.ArrayList(ast.Diagnostic) = .empty;
    defer probe_diags.deinit(gpa);
    var probe_owned: std.ArrayList([]u8) = .empty;
    defer {
        for (probe_owned.items) |buf| gpa.free(buf);
        probe_owned.deinit(gpa);
    }
    const sink: verify_mod.layout.DiagSink = .{ .list = &probe_diags, .owned = &probe_owned };
    try verify_mod.budget_proof.check(
        gpa,
        src,
        unit,
        vrep.slabs.items,
        vrep.total_hull_bytes,
        .{ .tables = 0, .gpu_canvases = 0, .view_nodes = 0, .machines = 0 },
        sink,
    );
    for (probe_diags.items) |d| {
        if (std.mem.eql(u8, d.code, "E_BUDGET_TABLES_EXCEEDED")) {
            if (extractMeasuredValue(d.counterexample)) |v| metrics.tables = @intCast(v);
        } else if (std.mem.eql(u8, d.code, "E_BUDGET_CANVASES_EXCEEDED")) {
            if (extractMeasuredValue(d.counterexample)) |v| metrics.gpu_canvases = @intCast(v);
        } else if (std.mem.eql(u8, d.code, "E_BUDGET_NODES_EXCEEDED")) {
            if (extractMeasuredValue(d.counterexample)) |v| metrics.view_nodes = @intCast(v);
        } else if (std.mem.eql(u8, d.code, "E_BUDGET_MACHINES_EXCEEDED")) {
            if (extractMeasuredValue(d.counterexample)) |v| metrics.machines = @intCast(v);
        }
    }
    return metrics;
}

pub fn tryBudgetHover(
    gpa: std.mem.Allocator,
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    vrep: *const verify_mod.VerifyReport,
    cfg_budget: verify_mod.budget_proof.BudgetConfig,
    tok_idx: usize,
) !?[]u8 {
    if (!isBudgetHoverTarget(src, unit, tok_idx)) return null;
    const metrics = try measureMetrics(gpa, src, unit, vrep);
    const limits = collectEffectiveLimits(src, unit, vrep, cfg_budget);

    const all_ok = withinLimit(metrics.hull_bytes, limits.hull_bytes) and
        withinLimit(metrics.tables, optU64(limits.tables)) and
        withinLimit(metrics.gpu_canvases, optU64(limits.gpu_canvases)) and
        withinLimit(metrics.view_nodes, optU64(limits.view_nodes)) and
        withinLimit(metrics.machines, optU64(limits.machines));

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.print(gpa, "**Compile-Time Budget** (`@budget`) — {s}", .{if (all_ok) "PASS" else "EXCEEDED"});
    try appendHoverMetric(gpa, &out, "hull_bytes", metrics.hull_bytes, limits.hull_bytes, "B");
    try appendHoverMetric(gpa, &out, "tables", metrics.tables, optU64(limits.tables), "");
    try appendHoverMetric(gpa, &out, "gpu_canvases", metrics.gpu_canvases, optU64(limits.gpu_canvases), "");
    try appendHoverMetric(gpa, &out, "view_nodes", metrics.view_nodes, optU64(limits.view_nodes), "");
    try appendHoverMetric(gpa, &out, "machines", metrics.machines, optU64(limits.machines), "");

    var largest: ?*const verify_mod.layout.SlabLayout = null;
    for (vrep.slabs.items) |*s| if (largest == null or s.hull_bytes > largest.?.hull_bytes) {
        largest = s;
    };
    if (largest) |b| {
        try out.print(gpa, "\n- Largest slab: `{s}[{d}, {s}]` (`{d}B`)", .{
            b.name, b.capacity, @tagName(b.policy), b.hull_bytes,
        });
    }
    return try out.toOwnedSlice(gpa);
}

fn appendHoverMetric(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    name: []const u8,
    measured: u64,
    limit_opt: ?u64,
    unit_sfx: []const u8,
) !void {
    if (limit_opt) |lim| {
        if (measured > lim) {
            try out.print(gpa, "\n- `{s}`: `{d}{s}` / `{d}{s}` (**OVER by {d}{s}**, 0.0% headroom)", .{
                name, measured, unit_sfx, lim, unit_sfx, measured - lim, unit_sfx,
            });
        } else {
            const pct = headroomPct(measured, lim);
            try out.print(gpa, "\n- `{s}`: `{d}{s}` / `{d}{s}` ({d:.1}% headroom)", .{
                name, measured, unit_sfx, lim, unit_sfx, pct,
            });
        }
    } else {
        try out.print(gpa, "\n- `{s}`: `{d}{s}` (no ceiling)", .{ name, measured, unit_sfx });
    }
}

pub fn appendBudgetCodeActions(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    count: *usize,
    doc_uri: []const u8,
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    vrep: *const verify_mod.VerifyReport,
    diag: ast.Diagnostic,
    sline: u32,
    eline: u32,
    appendJsonEscaped: JsonEscapeFn,
) !bool {
    const key_info = budgetKeyForDiag(diag.code) orelse return false;
    const diag_line0 = diag.line -| 1;
    if (diag_line0 < sline or diag_line0 > eline) return true;

    const measured = extractMeasuredValue(diag.counterexample) orelse return true;
    const bs: usize = @min(diag.byte_start, src.len);
    const be: usize = @min(diag.byte_end, src.len);

    // Quick-fix 1: Raise the specific @budget(...) limit to the actual compiled value.
    if (bs < be and matchesBudgetKeySpan(src[bs..be], key_info.key, key_info.alt_key)) {
        const use_kb = key_info.alt_key != null and startsWithKey(src[bs..be], key_info.alt_key.?);
        const title = if (use_kb)
            try std.fmt.allocPrint(gpa, "Raise @budget(hull_kb) to {d} ({d}B compiled)", .{ (measured + 1023) / 1024, measured })
        else
            try std.fmt.allocPrint(gpa, "Raise @budget({s}) to {d}", .{ key_info.key, measured });
        defer gpa.free(title);

        const repl = if (use_kb)
            try std.fmt.allocPrint(gpa, "hull_kb: {d}", .{(measured + 1023) / 1024})
        else
            try std.fmt.allocPrint(gpa, "{s}: {d}", .{ key_info.key, measured });
        defer gpa.free(repl);

        const single = [_]TextSpanEdit{.{ .bs = bs, .be = be, .text = repl }};
        try emitMultiEditAction(gpa, out, count, doc_uri, src, title, true, &single, appendJsonEscaped);
    }

    // Quick-fix 2 (for E_BUDGET_HULL_EXCEEDED): Tighten largest table capacity with ring overflow.
    if (std.mem.eql(u8, diag.code, "E_BUDGET_HULL_EXCEEDED")) {
        try emitTightenLargestTableAction(gpa, out, count, doc_uri, src, unit, vrep, appendJsonEscaped);
    }
    return true;
}

const TextSpanEdit = struct { bs: usize, be: usize, text: []const u8 };

fn emitTightenLargestTableAction(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    count: *usize,
    doc_uri: []const u8,
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    vrep: *const verify_mod.VerifyReport,
    appendJsonEscaped: JsonEscapeFn,
) !void {
    var largest: ?*const verify_mod.layout.SlabLayout = null;
    for (vrep.slabs.items) |*s| if (largest == null or s.hull_bytes > largest.?.hull_bytes) {
        largest = s;
    };
    const slab = largest orelse return;
    if (slab.capacity < 2) return;
    if (slab.decl_idx >= unit.parse.decls.len) return;

    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const decls = &unit.parse.decls;
    const name_tok: usize = decls.items(.name_tok)[slab.decl_idx];
    const body_start: usize = decls.items(.body_start_tok)[slab.decl_idx];
    const end_tok: usize = decls.items(.end_tok)[slab.decl_idx];

    var lb_opt: ?usize = null;
    for (name_tok + 1..body_start) |i| {
        if (tags[i] == .l_bracket) { lb_opt = i; break; }
    }
    const lb = lb_opt orelse return;
    const rb = findCloseDelim(tags, lb, body_start, .l_bracket, .r_bracket) orelse return;

    const new_cap = std.math.floorPowerOfTwo(u32, @max(@as(u32, 1), slab.capacity / 2));
    const hdr_repl = try std.fmt.allocPrint(gpa, "[{d}, ring]", .{new_cap});
    defer gpa.free(hdr_repl);
    const col_repl = try std.fmt.allocPrint(gpa, "[{d}]", .{new_cap});
    defer gpa.free(col_repl);
    const title = try std.fmt.allocPrint(gpa, "Tighten table '{s}' to [{d}, ring] overflow", .{ slab.name, new_cap });
    defer gpa.free(title);

    var edits: std.ArrayList(TextSpanEdit) = .empty;
    defer edits.deinit(gpa);
    try edits.append(gpa, .{
        .bs = starts[lb],
        .be = lexer.tokenEnd(src, .r_bracket, starts[rb]),
        .text = hdr_repl,
    });

    // Update fixed-length `[Cap]T` columns in this table body that match the old capacity.
    var ti: usize = body_start + 1;
    const lim: usize = end_tok -| 1;
    while (ti + 2 < lim) : (ti += 1) {
        if (tags[ti] == .l_bracket and tags[ti + 1] == .number and tags[ti + 2] == .r_bracket) {
            if (parseStrictUint(lexer.sliceOf(src, tokens, ti + 1))) |n| {
                if (n == slab.capacity) {
                    try edits.append(gpa, .{
                        .bs = starts[ti],
                        .be = lexer.tokenEnd(src, .r_bracket, starts[ti + 2]),
                        .text = col_repl,
                    });
                    ti += 2;
                }
            }
        }
    }

    try emitMultiEditAction(gpa, out, count, doc_uri, src, title, false, edits.items, appendJsonEscaped);
}

fn emitMultiEditAction(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    count: *usize,
    doc_uri: []const u8,
    src: []const u8,
    title: []const u8,
    is_preferred: bool,
    edits: []const TextSpanEdit,
    appendJsonEscaped: JsonEscapeFn,
) !void {
    if (count.* > 0) try out.append(gpa, ',');
    count.* += 1;
    try out.appendSlice(gpa, "{\"title\":");
    try appendJsonEscaped(gpa, out, title);
    try out.print(gpa, ",\"kind\":\"quickfix\",\"isPreferred\":{s},\"edit\":{{\"changes\":{{", .{
        if (is_preferred) "true" else "false",
    });
    try appendJsonEscaped(gpa, out, doc_uri);
    try out.appendSlice(gpa, ":[");
    for (edits, 0..) |ed, idx| {
        if (idx > 0) try out.append(gpa, ',');
        const slc = lexer.lineCol(src, @intCast(ed.bs));
        const elc = lexer.lineCol(src, @intCast(ed.be));
        try out.print(gpa, "{{\"range\":{{\"start\":{{\"line\":{d},\"character\":{d}}},\"end\":{{\"line\":{d},\"character\":{d}}}}},\"newText\":", .{
            slc.line -| 1, slc.col -| 1, elc.line -| 1, elc.col -| 1,
        });
        try appendJsonEscaped(gpa, out, ed.text);
        try out.append(gpa, '}');
    }
    try out.appendSlice(gpa, "]}}}");
}

fn budgetKeyForDiag(code: []const u8) ?struct { key: []const u8, alt_key: ?[]const u8 = null } {
    if (std.mem.eql(u8, code, "E_BUDGET_HULL_EXCEEDED")) return .{ .key = "hull_bytes", .alt_key = "hull_kb" };
    if (std.mem.eql(u8, code, "E_BUDGET_TABLES_EXCEEDED")) return .{ .key = "tables" };
    if (std.mem.eql(u8, code, "E_BUDGET_CANVASES_EXCEEDED")) return .{ .key = "gpu_canvases" };
    if (std.mem.eql(u8, code, "E_BUDGET_NODES_EXCEEDED")) return .{ .key = "view_nodes" };
    if (std.mem.eql(u8, code, "E_BUDGET_MACHINES_EXCEEDED")) return .{ .key = "machines" };
    return null;
}

fn startsWithKey(slice: []const u8, key: []const u8) bool {
    if (!std.mem.startsWith(u8, slice, key)) return false;
    var i = key.len;
    while (i < slice.len and (slice[i] == ' ' or slice[i] == '\t')) : (i += 1) {}
    return i < slice.len and slice[i] == ':';
}

fn matchesBudgetKeySpan(slice: []const u8, key: []const u8, alt_key: ?[]const u8) bool {
    if (startsWithKey(slice, key)) return true;
    if (alt_key) |ak| if (startsWithKey(slice, ak)) return true;
    return false;
}

pub fn extractMeasuredValue(ce: []const u8) ?u64 {
    const eq = std.mem.indexOf(u8, ce, " = ") orelse return null;
    const after = ce[eq + 3 ..];
    var end: usize = 0;
    while (end < after.len and ((after[end] >= '0' and after[end] <= '9') or after[end] == '_')) : (end += 1) {}
    return parseStrictUint(after[0..end]);
}

fn isBudgetHoverTarget(src: []const u8, unit: *const syntax.ParsedUnit, tok_idx: usize) bool {
    const decls = &unit.parse.decls;
    for (decls.items(.kind), decls.items(.start_tok), decls.items(.end_tok)) |k, st, et| {
        if (k == .budget and tok_idx >= st and tok_idx < et) return true;
    }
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
        const end_tok = if (lp < tags.len and tags[lp] == .l_paren) (findCloseDelim(tags, lp, tags.len, .l_paren, .r_paren) orelse i) else i;
        if (tok_idx >= i and tok_idx <= end_tok) return true;
        i = end_tok;
    }
    return false;
}

pub fn collectEffectiveLimits(src: []const u8, unit: *const syntax.ParsedUnit, vrep: *const verify_mod.VerifyReport, cfg_budget: verify_mod.budget_proof.BudgetConfig) BudgetLimits {
    var out: BudgetLimits = .{
        .hull_bytes = cfg_budget.hull_bytes, .tables = cfg_budget.tables,
        .gpu_canvases = cfg_budget.gpu_canvases, .view_nodes = cfg_budget.view_nodes, .machines = cfg_budget.machines,
    };
    if (vrep.budget.hull_bytes) |sb| setMin(u64, &out.hull_bytes, sb);
    const tokens, const tags = .{ &unit.tokens, unit.tokens.items(.tag) };
    var depth: usize, var i: usize = .{ 0, 0 };
    while (i < tags.len) : (i += 1) {
        if (tags[i] == .l_brace) { depth += 1; continue; }
        if (tags[i] == .r_brace) { depth -|= 1; continue; }
        if (depth != 0 or tags[i] != .annotation or isInsideDecl(unit, i)) continue;
        if (!std.mem.eql(u8, lexer.sliceOf(src, tokens, i), "@budget")) continue;
        const lp = skipComments(tags, i + 1, tags.len);
        if (lp >= tags.len or tags[lp] != .l_paren) continue;
        const rp = findCloseDelim(tags, lp, tags.len, .l_paren, .r_paren) orelse break;
        var k = skipComments(tags, lp + 1, rp);
        while (k < rp) {
            if (tags[k] == .comma) { k = skipComments(tags, k + 1, rp); continue; }
            const col = skipComments(tags, k + 1, rp);
            const vt = if (col < rp and tags[col] == .colon) skipComments(tags, col + 1, rp) else rp;
            if (vt < rp and tags[vt] == .number) {
                applyBudgetEntry(lexer.sliceOf(src, tokens, k), lexer.sliceOf(src, tokens, vt), &out);
                k = skipComments(tags, vt + 1, rp);
                continue;
            }
            k += 1;
        }
        i = rp;
    }
    return out;
}

fn applyBudgetEntry(key: []const u8, raw: []const u8, out: *BudgetLimits) void {
    if (std.mem.eql(u8, key, "hull_bytes")) { if (verify_mod.layout.parseByteSize(raw)) |v| setMin(u64, &out.hull_bytes, v); return; }
    if (std.mem.eql(u8, key, "hull_kb")) { if (parseStrictUint(raw)) |kb| if (std.math.mul(u64, kb, 1024) catch null) |v| setMin(u64, &out.hull_bytes, v); return; }
    const v = parseStrictUint(raw) orelse return;
    if (v > std.math.maxInt(u32)) return;
    const n: u32 = @intCast(v);
    if (std.mem.eql(u8, key, "tables")) setMin(u32, &out.tables, n)
    else if (std.mem.eql(u8, key, "gpu_canvases")) setMin(u32, &out.gpu_canvases, n)
    else if (std.mem.eql(u8, key, "view_nodes")) setMin(u32, &out.view_nodes, n)
    else if (std.mem.eql(u8, key, "machines")) setMin(u32, &out.machines, n);
}

pub fn withinLimit(measured: u64, limit_opt: ?u64) bool { return if (limit_opt) |lim| measured <= lim else true; }
pub fn headroomPct(measured: u64, limit: u64) f64 {
    return if (limit == 0 or measured >= limit) 0.0 else (@as(f64, @floatFromInt(limit - measured)) * 100.0) / @as(f64, @floatFromInt(limit));
}
pub fn optU64(v: ?u32) ?u64 { return if (v) |n| n else null; }
fn setMin(comptime T: type, slot: *?T, v: T) void { if (slot.*) |c| { if (v < c) slot.* = v; } else slot.* = v; }
fn isInsideDecl(unit: *const syntax.ParsedUnit, tok_idx: usize) bool {
    for (unit.parse.decls.items(.start_tok), unit.parse.decls.items(.end_tok)) |s, e| if (tok_idx >= s and tok_idx < e) return true;
    return false;
}
fn skipComments(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit and tags[i] == .comment) : (i += 1) {}
    return i;
}
fn findCloseDelim(tags: []const Tag, open_idx: usize, limit: usize, open_tag: Tag, close_tag: Tag) ?usize {
    var d: usize = 0;
    for (open_idx..limit) |i| if (tags[i] == open_tag) { d += 1; } else if (tags[i] == close_tag) { d -= 1; if (d == 0) return i; };
    return null;
}
fn parseStrictUint(text: []const u8) ?u64 {
    var val: u64, var digits: usize = .{ 0, 0 };
    for (text) |c| {
        if (c == '_') continue;
        if (c < '0' or c > '9') return null;
        val = std.math.add(u64, std.math.mul(u64, val, 10) catch return null, c - '0') catch return null;
        digits += 1;
    }
    return if (digits > 0) val else null;
}
