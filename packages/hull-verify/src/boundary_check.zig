//! Compile-time UI error/pending boundary & bounded offline queue verifier (Pass 11):
//! - `E_UNHANDLED_VIEW_ERROR`: view renders a `query`/`stream` table without
//!   `@boundary(...)`, `when ... Loading/Err/error/phase`, or optimistic `on_err:`
//!   (active when `strict_boundaries` is enabled or `@strict` is declared)
//! - `E_BOUNDARY_INCOMPLETE`: `@boundary(...)` missing `on_err:` or `pending:` handler
//! - `E_OFFLINE_UNBOUNDED_CAP`: `@offline_queue(...)` on `action`/`wire` lacks positive `cap:`
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `layout`, and `scan`.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const scan = @import("scan.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;
const FallibleTable = struct { name: []const u8, strict: bool };

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, strict_boundaries: bool, sink: DiagSink) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_toks = decls.items(.name_tok);
    const start_toks = decls.items(.start_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);

    var file_strict = strict_boundaries;
    var fallible: std.ArrayList(FallibleTable) = .empty;
    defer fallible.deinit(gpa);
    var opt_err_tables: std.ArrayList([]const u8) = .empty;
    defer opt_err_tables.deinit(gpa);

    try checkBoundaryAnnotations(gpa, source, tokens, &file_strict, sink);

    for (kinds, 0..) |k, di| {
        const s = start_toks[di];
        const e = end_toks[di];
        switch (k) {
            .query, .stream => {
                const is_s = hasAnnotation(source, tokens, s, e, "@strict");
                if (is_s) file_strict = true;
                try collectTargetTables(gpa, source, tokens, name_toks[di] + 1, e, is_s, &fallible);
            },
            .action => {
                try checkOfflineQueues(gpa, source, tokens, s, e, sink);
                if (decls.items(.is_optimistic)[di] and findNamedArg(source, tokens, s, body_starts[di], "on_err", false) != null) try collectParamTypes(gpa, source, tokens, name_toks[di] + 1, body_starts[di], &opt_err_tables);
            },
            .wire => try checkOfflineQueues(gpa, source, tokens, s, e, sink),
            else => {},
        }
    }
    if (fallible.items.len == 0) return;

    for (kinds, 0..) |k, di| {
        if (k != .view) continue;
        const view_strict = file_strict or hasAnnotation(source, tokens, start_toks[di], end_toks[di], "@strict");
        var rendered: std.ArrayList([]const u8) = .empty;
        defer rendered.deinit(gpa);
        try collectParamTypes(gpa, source, tokens, name_toks[di] + 1, body_starts[di], &rendered);
        try collectBodyTables(gpa, source, tokens, body_starts[di], end_toks[di], &rendered);
        var matched: ?FallibleTable = null;
        for (rendered.items) |tname| {
            for (fallible.items) |ft| if (std.mem.eql(u8, tname, ft.name)) { if (view_strict or ft.strict) matched = ft; break; };
            if (matched != null) break;
        }
        const ft = matched orelse continue;
        var opt_ok = false;
        for (opt_err_tables.items) |t| if (std.mem.eql(u8, t, ft.name)) { opt_ok = true; break; };
        if (opt_ok or hasAnnotation(source, tokens, start_toks[di], end_toks[di], "@boundary") or hasFallibleWhen(source, tokens, body_starts[di], end_toks[di])) continue;
        const nt = name_toks[di];
        const bs = starts[nt];
        const ce = try sink.allocPrint(gpa, "view '{s}' renders fallible table '{s}' without error/pending handling", .{ unit.pool.slice(decls.items(.name_id)[di]), ft.name });
        try sink.emit(gpa, source, bs, @intCast(lexer.tokenEnd(source, tags[nt], bs)), "E_UNHANDLED_VIEW_ERROR", "view renders fallible query/stream table without `@boundary` or `when` handling", ce, "Add `@boundary(on_err: ErrView, pending: PendingView)`, handle `when ... Loading/Err`, or add `on_err:` on optimistic actions.", null);
    }
}

fn checkBoundaryAnnotations(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, file_strict: *bool, sink: DiagSink) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    for (tags, 0..) |tag, i| {
        if (tag != .annotation or !std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "@boundary")) continue;
        const lp = scan.skipComments(tags, i + 1, tags.len);
        if (lp >= tags.len or tags[lp] != .l_paren) {
            const bs = starts[i];
            try sink.emit(gpa, source, bs, @intCast(lexer.tokenEnd(source, tag, bs)), "E_BOUNDARY_INCOMPLETE", "`@boundary` requires both `on_err:` and `pending:` handlers", "`@boundary` missing `(on_err: ..., pending: ...)`", "Write `@boundary(on_err: ErrView, pending: LoadingView)`.", null);
            continue;
        }
        const rp = scan.findMatchingParen(tags, lp, tags.len) orelse tags.len;
        if (hasAnnotation(source, tokens, lp + 1, rp, "@strict")) file_strict.* = true;
        const has_err = findNamedArg(source, tokens, lp + 1, rp, "on_err", true) != null;
        const has_pend = findNamedArg(source, tokens, lp + 1, rp, "pending", true) != null;
        if (!has_err or !has_pend) {
            const missing = if (!has_err and !has_pend) "both `on_err:` and `pending:`" else if (!has_err) "`on_err:`" else "`pending:`";
            const bs = starts[i];
            const be: u32 = if (rp < starts.len) @intCast(lexer.tokenEnd(source, tags[rp], starts[rp])) else @intCast(lexer.tokenEnd(source, tag, bs));
            const ce = try sink.allocPrint(gpa, "`@boundary(...)` is missing {s}", .{missing});
            try sink.emit(gpa, source, bs, be, "E_BOUNDARY_INCOMPLETE", "`@boundary` must specify both `on_err:` and `pending:` handlers", ce, "Provide both `on_err:` and `pending:`, e.g. `@boundary(on_err: ErrView, pending: Skeleton)`.", null);
        }
    }
}

fn checkOfflineQueues(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, sink: DiagSink) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const lim = @min(end, tags.len);
    for (start..lim) |i| {
        if (tags[i] != .annotation or !std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "@offline_queue")) continue;
        const lp = scan.skipComments(tags, i + 1, lim);
        var valid_cap = false;
        var be: u32 = @intCast(lexer.tokenEnd(source, .annotation, starts[i]));
        if (lp < lim and tags[lp] == .l_paren) if (scan.findMatchingParen(tags, lp, lim)) |rp| {
            be = @intCast(lexer.tokenEnd(source, .r_paren, starts[rp]));
            if (findNamedArg(source, tokens, lp + 1, rp, "cap", true)) |v| if (tags[v] == .number and (syntax.ast.parseUnsignedStripUnderscore(lexer.sliceOf(source, tokens, v)) orelse 0) > 0) { valid_cap = true; };
        };
        if (!valid_cap) try sink.emit(gpa, source, starts[i], be, "E_OFFLINE_UNBOUNDED_CAP", "`@offline_queue` requires a bounded positive `cap:`", "`@offline_queue` missing positive integer `cap:`", "Bound the queue capacity explicitly, e.g. `@offline_queue(cap: 64)`.", null);
    }
}

fn collectTargetTables(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, is_strict: bool, out: *std.ArrayList(FallibleTable)) !void {
    const tags = tokens.items(.tag);
    const lim = @min(end, tags.len);
    var i = scan.skipComments(tags, start, lim);
    if (i < lim and tags[i] == .l_paren) i = scan.skipBalancedParens(tags, i, lim);
    while (i < lim) : (i += 1) {
        const is_tbl = tags[i] == .arrow or tags[i] == .kw_hull or (tags[i] == .ident and (std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "target") or std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "into")));
        if (!is_tbl) continue;
        var t = scan.skipComments(tags, i + 1, lim);
        if (t < lim and tags[t] == .colon) t = scan.skipComments(tags, t + 1, lim);
        if (t < lim and tags[t] == .l_bracket) {
            while (t < lim and tags[t] != .r_bracket) : (t += 1) {}
            if (t < lim) t = scan.skipComments(tags, t + 1, lim);
        }
        if (t < lim and tags[t] == .ident) { try out.append(gpa, .{ .name = lexer.sliceOf(source, tokens, t), .strict = is_strict }); i = t; }
    }
}

fn collectParamTypes(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, out: *std.ArrayList([]const u8)) !void {
    const tags = tokens.items(.tag);
    const lim = @min(end, tags.len);
    const lp = scan.skipComments(tags, start, lim);
    if (lp >= lim or tags[lp] != .l_paren) return;
    const rp = scan.findMatchingParen(tags, lp, lim) orelse lim;
    for (lp + 1..rp) |i| {
        if (tags[i] != .colon) continue;
        var t = scan.skipComments(tags, i + 1, rp);
        if (t < rp and (tags[t] == .kw_mut or tags[t] == .kw_borrow or tags[t] == .kw_consume)) t = scan.skipComments(tags, t + 1, rp);
        if (t < rp and tags[t] == .ident) try out.append(gpa, lexer.sliceOf(source, tokens, t));
    }
}

fn collectBodyTables(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, out: *std.ArrayList([]const u8)) !void {
    const tags = tokens.items(.tag);
    const lim = @min(end, tags.len);
    for (start..lim) |i| {
        if (tags[i] != .ident or !std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "table")) continue;
        const c = scan.skipComments(tags, i + 1, lim);
        const v = if (c < lim and tags[c] == .colon) scan.skipComments(tags, c + 1, lim) else lim;
        if (v < lim and tags[v] == .ident) try out.append(gpa, lexer.sliceOf(source, tokens, v));
    }
}

fn hasFallibleWhen(source: []const u8, tokens: *const TokenList, start: usize, end: usize) bool {
    const tags = tokens.items(.tag);
    const lim = @min(end, tags.len);
    for (start..lim) |i| {
        if (tags[i] != .kw_when and tags[i] != .kw_match) continue;
        var k = i + 1;
        while (k < lim and tags[k] != .l_brace) : (k += 1) {
            if (!scan.isWordTag(tags[k])) continue;
            const w = lexer.sliceOf(source, tokens, k);
            for ([_][]const u8{ "loading", "pending", "err", "error", "phase", "failed" }) |kw| if (std.ascii.eqlIgnoreCase(w, kw)) return true;
        }
    }
    return false;
}

fn findNamedArg(source: []const u8, tokens: *const TokenList, start: usize, end: usize, key: []const u8, depth0_only: bool) ?usize {
    const tags = tokens.items(.tag);
    const lim = @min(end, tags.len);
    var depth: usize = 0;
    for (start..lim) |i| switch (tags[i]) {
        .l_paren, .l_brace, .l_bracket => depth += 1,
        .r_paren, .r_brace, .r_bracket => depth -|= 1,
        .ident => if ((!depth0_only or depth == 0) and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), key)) {
            const c = scan.skipComments(tags, i + 1, lim);
            const v = if (c < lim and tags[c] == .colon) scan.skipComments(tags, c + 1, lim) else lim;
            if (v < lim and tags[v] != .comma and tags[v] != .r_paren) return v;
        },
        else => {},
    };
    return null;
}

fn hasAnnotation(source: []const u8, tokens: *const TokenList, start: usize, end: usize, name: []const u8) bool {
    const tags = tokens.items(.tag);
    for (start..@min(end, tags.len)) |i| if (tags[i] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), name)) return true;
    return false;
}

test "boundary_check catches E_UNHANDLED_VIEW_ERROR, E_BOUNDARY_INCOMPLETE, E_OFFLINE_UNBOUNDED_CAP" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");
    const unhandled = "hull Tasks[64] { n: u32 }\nwire Api { get list \"/tasks\" -> Tasks }\nquery AllTasks from Api.list -> Tasks { key_by: id }\nview TaskView(t: Tasks) { @dom Stack(role: Main) { Text(label: \"N\", value: t.n) } }";
    var unit_a = try syntax.parseUnit(gpa, unhandled);
    defer unit_a.deinit(gpa);
    var r_def = try root.verify(gpa, unhandled, &unit_a);
    defer r_def.deinit(gpa);
    try std.testing.expect(!r_def.hasCode("E_UNHANDLED_VIEW_ERROR"));
    var r_strict = try root.verifyWithOptions(gpa, unhandled, &unit_a, .{ .strict_boundaries = true });
    defer r_strict.deinit(gpa);
    try std.testing.expect(r_strict.hasCode("E_UNHANDLED_VIEW_ERROR"));

    const strict_q = "hull Tasks[64] { n: u32 }\nwire Api { get list \"/tasks\" -> Tasks }\nquery AllTasks from Api.list -> Tasks @strict { key_by: id }\nview TaskView(t: Tasks) { @dom Stack(role: Main) { Text(label: \"N\", value: t.n) } }";
    var unit_sq = try syntax.parseUnit(gpa, strict_q);
    defer unit_sq.deinit(gpa);
    var r_sq = try root.verify(gpa, strict_q, &unit_sq);
    defer r_sq.deinit(gpa);
    try std.testing.expect(r_sq.hasCode("E_UNHANDLED_VIEW_ERROR"));

    const bad = "hull Tasks[64] { n: u32 }\nwire Api { post save \"/tasks\" -> unit @offline_queue(retry: 3) }\naction push(t: mut Tasks) effects Api.save @offline_queue { t.n += 1 }\nview TaskView(t: Tasks) { @boundary(on_err: ErrBanner) @dom Stack(role: Main) {} }";
    var unit_b = try syntax.parseUnit(gpa, bad);
    defer unit_b.deinit(gpa);
    var r_bad = try root.verify(gpa, bad, &unit_b);
    defer r_bad.deinit(gpa);
    try std.testing.expect(r_bad.hasCode("E_BOUNDARY_INCOMPLETE"));
    try std.testing.expect(r_bad.hasCode("E_OFFLINE_UNBOUNDED_CAP"));
}

test "boundary_check passes @boundary, @offline_queue(cap:), when Loading, and optimistic on_err" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");
    const ok_src =
        \\hull Tasks[64] { n: u32 }
        \\hull Feed[64] { phase: u8 }
        \\hull OptTbl[64] { v: u32 }
        \\wire Api { get list "/tasks" -> Tasks, post save "/tasks" -> unit @offline_queue(cap: 32), ws ev "/ws" -> Feed, get opt "/opt" -> OptTbl }
        \\query AllTasks from Api.list -> Tasks @strict { key_by: id }
        \\stream LiveFeed from Api.ev -> Feed { decode: Event }
        \\query OptQ from Api.opt -> OptTbl { key_by: id }
        \\action mut_opt(o: mut OptTbl) optimistic effects Api.save on_err: rollback_opt { o.v += 1 }
        \\view TaskView(t: Tasks) { @boundary(on_err: ErrView, pending: Spin) @dom Stack(role: Main) { Text(label: "N", value: t.n) } }
        \\view FeedView(f: Feed) { when f.phase == Loading { @dom Stack(role: Status) {} } @dom Stack(role: Main) { Text(label: "P", value: f.phase) } }
        \\view OptView(o: OptTbl) { @dom Stack(role: Main) { Text(label: "V", value: o.v) Button(action: mut_opt, label: "Save") } }
    ;
    var u_ok = try syntax.parseUnit(gpa, ok_src);
    defer u_ok.deinit(gpa);
    var r_ok = try root.verifyWithOptions(gpa, ok_src, &u_ok, .{ .strict_boundaries = true });
    defer r_ok.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r_ok.diagnostics.items.len);
}
