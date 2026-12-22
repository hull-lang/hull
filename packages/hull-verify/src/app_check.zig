//! App-layer static verifier (`app_check`) for routes, wires, queries, and optimistic actions:
//! - Duplicate route paths (`E_ROUTE_DUP`)
//! - Route referencing unknown `view` or `preload` query (`E_ROUTE_UNKNOWN_TARGET`)
//! - `optimistic` action missing a non-pure `effects` clause (`E_OPTIMISTIC_NO_EFFECT`)
//! - `query` referencing unknown `slab` table or `wire` endpoint (`E_QUERY_UNKNOWN_TARGET`)

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const suggest = @import("suggest.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;

const WireEndpoint = struct { wire_name: []const u8, endpoint_name: []const u8 };
const SeenRoute = struct { norm_path: []u8, raw_path: []const u8 };

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, sink: DiagSink) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const name_toks = decls.items(.name_tok);
    const start_toks = decls.items(.start_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);
    const is_opt = decls.items(.is_optimistic);

    var slabs: std.ArrayList([]const u8) = .empty;
    defer slabs.deinit(gpa);
    var views: std.ArrayList([]const u8) = .empty;
    defer views.deinit(gpa);
    var queries: std.ArrayList([]const u8) = .empty;
    defer queries.deinit(gpa);
    var wires: std.ArrayList([]const u8) = .empty;
    defer wires.deinit(gpa);
    var endpoints: std.ArrayList(WireEndpoint) = .empty;
    defer endpoints.deinit(gpa);

    for (kinds, 0..) |k, di| {
        const dname = unit.pool.slice(name_ids[di]);
        switch (k) {
            .hull => try slabs.append(gpa, dname),
            .view => try views.append(gpa, dname),
            .query => try queries.append(gpa, dname),
            .wire => {
                try wires.append(gpa, dname);
                if (body_starts[di] < end_toks[di]) {
                    try collectWireEndpoints(gpa, source, tokens, dname, body_starts[di] + 1, end_toks[di] -| 1, &endpoints);
                }
            },
            else => {},
        }
    }

    var seen_routes: std.ArrayList(SeenRoute) = .empty;
    defer {
        for (seen_routes.items) |r| gpa.free(r.norm_path);
        seen_routes.deinit(gpa);
    }

    for (kinds, 0..) |k, di| {
        switch (k) {
            .route => try checkRouteDecl(gpa, source, tokens, start_toks[di], name_toks[di], end_toks[di], views.items, queries.items, &seen_routes, sink),
            .query, .stream => try checkQueryDecl(gpa, source, tokens, unit.pool.slice(name_ids[di]), name_toks[di] + 1, end_toks[di], slabs.items, wires.items, endpoints.items, sink),
            .action => if (is_opt[di]) {
                var has_effects = false;
                var is_pure = false;
                var opt_tok: u32 = name_toks[di];
                for (start_toks[di]..body_starts[di]) |ti| {
                    if (tags[ti] == .kw_optimistic) opt_tok = @intCast(ti);
                    if (tags[ti] == .kw_effects) {
                        has_effects = true;
                        const nxt = skipComments(tags, ti + 1, body_starts[di]);
                        if (nxt < body_starts[di] and tags[nxt] == .kw_pure) is_pure = true;
                    }
                }
                if (!has_effects or is_pure) {
                    const bs = starts[opt_tok];
                    const be: u32 = @intCast(lexer.tokenEnd(source, tags[opt_tok], bs));
                    const ce = try sink.allocPrint(gpa, "optimistic action '{s}' has no non-pure `effects` clause", .{unit.pool.slice(name_ids[di])});
                    try sink.emit(gpa, source, bs, be, "E_OPTIMISTIC_NO_EFFECT", "`optimistic` action must declare a non-pure `effects` clause", ce, "Add `effects <Wire.endpoint> ... on_err: <rollback_action>` or remove `optimistic`.", null);
                }
            },
            else => {},
        }
    }
}

fn checkRouteDecl(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start_tok: u32, name_tok: u32, end_tok: u32, views: []const []const u8, queries: []const []const u8, seen: *std.ArrayList(SeenRoute), sink: DiagSink) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const path_tok = findRoutePathTok(source, tokens, start_tok, name_tok, end_tok);
    if (path_tok) |pt| {
        const raw = unquote(lexer.sliceOf(source, tokens, pt));
        const norm = try normalizeRoutePath(gpa, raw);
        errdefer gpa.free(norm);
        var is_dup = false;
        for (seen.items) |prev| {
            if (std.mem.eql(u8, prev.norm_path, norm)) {
                is_dup = true;
                const bs = starts[pt];
                const be: u32 = @intCast(lexer.tokenEnd(source, .string, bs));
                const ce = try sink.allocPrint(gpa, "route path '{s}' collides with earlier route '{s}'", .{ raw, prev.raw_path });
                try sink.emit(gpa, source, bs, be, "E_ROUTE_DUP", "duplicate or ambiguous route path", ce, "Make each route path structurally unique.", null);
                break;
            }
        }
        if (is_dup) gpa.free(norm) else try seen.append(gpa, .{ .norm_path = norm, .raw_path = raw });
    }

    var i: usize = name_tok + 1;
    while (i < end_tok) : (i += 1) {
        if (tags[i] == .kw_view or tags[i] == .arrow) {
            var v = skipComments(tags, i + 1, end_tok);
            if (v < end_tok and tags[v] == .colon) v = skipComments(tags, v + 1, end_tok);
            if (v < end_tok and tags[v] == .ident) {
                const target = lexer.sliceOf(source, tokens, v);
                if (!containsStr(views, target)) {
                    const bs = starts[v];
                    const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
                    const m = suggest.findClosest(target, views);
                    const fix = try suggest.makeFix(gpa, sink, bs, be, m);
                    const ce = try sink.allocPrint(gpa, "route references unknown view '{s}'", .{target});
                    const tip = try suggest.tipWithSuggestion(gpa, sink, "", "Declare `view <Name>(...) { ... }` or fix the view name.", m);
                    try sink.emit(gpa, source, bs, be, "E_ROUTE_UNKNOWN_TARGET", "route references undeclared `view`", ce, tip, fix);
                }
            }
        } else if (tags[i] == .kw_preload) {
            var p = skipComments(tags, i + 1, end_tok);
            if (p < end_tok and tags[p] == .colon) p = skipComments(tags, p + 1, end_tok);
            if (p < end_tok and tags[p] == .l_bracket) {
                var k = p + 1;
                while (k < end_tok and tags[k] != .r_bracket) : (k += 1) {
                    if (tags[k] == .ident) try checkPreloadIdent(gpa, source, tokens, k, queries, sink);
                }
                i = k;
            } else if (p < end_tok and tags[p] == .ident) {
                try checkPreloadIdent(gpa, source, tokens, p, queries, sink);
            }
        } else if (tags[i] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "layout")) {
            var l = skipComments(tags, i + 1, end_tok);
            if (l < end_tok and tags[l] == .colon) l = skipComments(tags, l + 1, end_tok);
            if (l < end_tok and tags[l] == .ident) {
                const target = lexer.sliceOf(source, tokens, l);
                if (!containsStr(views, target)) {
                    const bs = starts[l];
                    const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
                    const m = suggest.findClosest(target, views);
                    const fix = try suggest.makeFix(gpa, sink, bs, be, m);
                    const ce = try sink.allocPrint(gpa, "route layout references unknown view '{s}'", .{target});
                    const tip = try suggest.tipWithSuggestion(gpa, sink, "", "Declare `view <Name>(...) { ... }` or fix the layout view name.", m);
                    try sink.emit(gpa, source, bs, be, "E_ROUTE_UNKNOWN_TARGET", "route `layout` references undeclared `view`", ce, tip, fix);
                }
                i = l;
            }
        }
    }
}

fn checkPreloadIdent(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, idx: usize, queries: []const []const u8, sink: DiagSink) !void {
    const target = lexer.sliceOf(source, tokens, idx);
    if (containsStr(queries, target)) return;
    const bs = tokens.items(.start)[idx];
    const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
    const m = suggest.findClosest(target, queries);
    const fix = try suggest.makeFix(gpa, sink, bs, be, m);
    const ce = try sink.allocPrint(gpa, "route preload references unknown query '{s}'", .{target});
    const tip = try suggest.tipWithSuggestion(gpa, sink, "", "Declare `query <Name> ...` or fix the preload query name.", m);
    try sink.emit(gpa, source, bs, be, "E_ROUTE_UNKNOWN_TARGET", "route `preload` references undeclared `query`", ce, tip, fix);
}

fn findRoutePathTok(source: []const u8, tokens: *const TokenList, start_tok: u32, name_tok: u32, end_tok: u32) ?usize {
    const tags = tokens.items(.tag);
    if (tags[name_tok] == .string) return name_tok;
    for (name_tok + 1..end_tok) |i| {
        if (tags[i] == .string) return i;
        if (tags[i] == .l_brace) break;
    }
    for (start_tok..end_tok) |j| {
        if (tags[j] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, j), "path")) {
            const c = skipComments(tags, j + 1, end_tok);
            const v = if (c < end_tok and tags[c] == .colon) skipComments(tags, c + 1, end_tok) else c;
            if (v < end_tok and tags[v] == .string) return v;
        }
    }
    return null;
}

fn checkQueryDecl(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, qname: []const u8, start: usize, end: usize, slabs: []const []const u8, wires: []const []const u8, endpoints: []const WireEndpoint, sink: DiagSink) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    var i = skipComments(tags, start, end);
    if (i < end and tags[i] == .l_paren) i = skipBalancedParens(tags, i, end);

    while (i < end) : (i += 1) {
        if (tags[i] == .kw_from or tags[i] == .kw_wire) {
            var w = skipComments(tags, i + 1, end);
            if (w < end and tags[w] == .colon) w = skipComments(tags, w + 1, end);
            if (w < end and tags[w] == .ident) {
                const wname = lexer.sliceOf(source, tokens, w);
                const dot_i = skipComments(tags, w + 1, end);
                if (dot_i < end and tags[dot_i] == .dot) {
                    const ep_i = skipComments(tags, dot_i + 1, end);
                    if (ep_i < end and tags[ep_i] == .ident) {
                        const ep_name = lexer.sliceOf(source, tokens, ep_i);
                        if (!hasWireEndpoint(endpoints, wname, ep_name)) {
                            var ep_cands: std.ArrayList([]const u8) = .empty;
                            defer ep_cands.deinit(gpa);
                            for (endpoints) |e| if (std.mem.eql(u8, e.wire_name, wname)) try ep_cands.append(gpa, e.endpoint_name);
                            const m = suggest.findClosest(ep_name, ep_cands.items);
                            const ep_bs = starts[ep_i];
                            const ep_be: u32 = @intCast(lexer.tokenEnd(source, .ident, ep_bs));
                            const fix = try suggest.makeFix(gpa, sink, ep_bs, ep_be, m);
                            const prefix = try sink.allocPrint(gpa, "{s}.", .{wname});
                            const ce = try sink.allocPrint(gpa, "query '{s}' references unknown wire endpoint '{s}.{s}'", .{ qname, wname, ep_name });
                            const tip = try suggest.tipWithSuggestion(gpa, sink, prefix, "Declare the endpoint inside `wire <Name> { ... }` or fix the `from` reference.", m);
                            try sink.emit(gpa, source, starts[w], ep_be, "E_QUERY_UNKNOWN_TARGET", "query references undeclared `wire` endpoint", ce, tip, fix);
                        }
                        i = ep_i;
                        continue;
                    }
                } else if (!containsStr(wires, wname)) {
                    const bs = starts[w];
                    const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
                    const m = suggest.findClosest(wname, wires);
                    const fix = try suggest.makeFix(gpa, sink, bs, be, m);
                    const ce = try sink.allocPrint(gpa, "query '{s}' references unknown wire '{s}'", .{ qname, wname });
                    const tip = try suggest.tipWithSuggestion(gpa, sink, "", "Declare `wire <Name> { ... }` or fix the `from` reference.", m);
                    try sink.emit(gpa, source, bs, be, "E_QUERY_UNKNOWN_TARGET", "query references undeclared `wire`", ce, tip, fix);
                }
            }
        }
        const is_tbl = tags[i] == .arrow or tags[i] == .kw_hull or (tags[i] == .ident and (std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "target") or std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "into")));
        if (is_tbl) {
            var t = skipComments(tags, i + 1, end);
            if (t < end and tags[t] == .colon) t = skipComments(tags, t + 1, end);
            if (t < end and tags[t] == .l_bracket) {
                while (t < end and tags[t] != .r_bracket) : (t += 1) {}
                if (t < end) t = skipComments(tags, t + 1, end);
            }
            if (t < end and tags[t] == .ident) {
                const tname = lexer.sliceOf(source, tokens, t);
                if (!containsStr(slabs, tname)) {
                    const bs = starts[t];
                    const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
                    const m = suggest.findClosest(tname, slabs);
                    const fix = try suggest.makeFix(gpa, sink, bs, be, m);
                    const ce = try sink.allocPrint(gpa, "query '{s}' targets unknown slab table '{s}'", .{ qname, tname });
                    const tip = try suggest.tipWithSuggestion(gpa, sink, "", "Declare `hull <Name>[Cap] { ... }` or fix the target table name.", m);
                    try sink.emit(gpa, source, bs, be, "E_QUERY_UNKNOWN_TARGET", "query targets undeclared `slab` table", ce, tip, fix);
                }
                i = t;
            }
        }
    }
}

fn collectWireEndpoints(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, wire_name: []const u8, start: usize, end: usize, out: *std.ArrayList(WireEndpoint)) !void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] != .ident or !isHttpVerb(lexer.sliceOf(source, tokens, i))) continue;
        const next = skipComments(tags, i + 1, end);
        if (next < end and tags[next] == .ident) {
            try out.append(gpa, .{ .wire_name = wire_name, .endpoint_name = lexer.sliceOf(source, tokens, next) });
            i = next;
        } else if (next < end and tags[next] == .string) {
            const after = skipComments(tags, next + 1, end);
            if (after < end and tags[after] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, after), "as")) {
                const alias = skipComments(tags, after + 1, end);
                if (alias < end and tags[alias] == .ident) {
                    try out.append(gpa, .{ .wire_name = wire_name, .endpoint_name = lexer.sliceOf(source, tokens, alias) });
                    i = alias;
                    continue;
                }
            }
            try out.append(gpa, .{ .wire_name = wire_name, .endpoint_name = unquote(lexer.sliceOf(source, tokens, next)) });
            i = next;
        }
    }
}

fn normalizeRoutePath(gpa: std.mem.Allocator, raw: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    const trimmed = std.mem.trim(u8, raw, "/");
    if (trimmed.len == 0) {
        try out.append(gpa, '/');
        return out.toOwnedSlice(gpa);
    }
    var it = std.mem.splitScalar(u8, trimmed, '/');
    while (it.next()) |seg| {
        if (seg.len == 0) continue;
        try out.append(gpa, '/');
        if (seg[0] == ':') try out.append(gpa, ':') else if (seg[0] == '*') try out.append(gpa, '*') else try out.appendSlice(gpa, seg);
    }
    return out.toOwnedSlice(gpa);
}

fn isHttpVerb(w: []const u8) bool {
    return std.mem.eql(u8, w, "get") or std.mem.eql(u8, w, "post") or std.mem.eql(u8, w, "put") or std.mem.eql(u8, w, "delete") or std.mem.eql(u8, w, "ws") or std.mem.eql(u8, w, "sse");
}
fn containsStr(haystack: []const []const u8, needle: []const u8) bool {
    for (haystack) |item| if (std.mem.eql(u8, item, needle)) return true;
    return false;
}
fn hasWireEndpoint(list: []const WireEndpoint, w: []const u8, ep: []const u8) bool {
    for (list) |e| if (std.mem.eql(u8, e.wire_name, w) and std.mem.eql(u8, e.endpoint_name, ep)) return true;
    return false;
}
fn unquote(raw: []const u8) []const u8 {
    return if (raw.len >= 2 and raw[0] == '"' and raw[raw.len - 1] == '"') raw[1 .. raw.len - 1] else raw;
}
fn skipComments(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit and tags[i] == .comment) : (i += 1) {}
    return i;
}
fn skipBalancedParens(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    var depth: usize = 0;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_paren) depth += 1 else if (tags[i] == .r_paren) {
            if (depth <= 1) return i + 1;
            depth -= 1;
        }
    }
    return limit;
}

test "app_check catches E_ROUTE_DUP, E_ROUTE_UNKNOWN_TARGET, E_OPTIMISTIC_NO_EFFECT, E_QUERY_UNKNOWN_TARGET" {
    const gpa = std.testing.allocator;
    const verify_mod = @import("root.zig");

    const clean =
        \\hull Tasks[64] persist { done: [64]u8 }
        \\wire Api {
        \\  get list "/api/tasks" -> Tasks @idempotent
        \\  post toggle "/api/tasks/toggle" -> unit
        \\}
        \\query AllTasks from Api.list -> Tasks { key_by: id }
        \\view TaskView(t: Tasks) { @dom Stack(role: Main) { Text(label: "N", value: t.count) Button(action: toggle_all, label: "Toggle") } }
        \\route "/tasks/:id" { params { id: u32 } preload: AllTasks view: TaskView }
        \\action toggle_all(t: mut Tasks, n: u16) optimistic effects Api.toggle {
        \\  for i in 0..n { t.done[i] ^= 1 }
        \\}
    ;
    var u_clean = try syntax.parseUnit(gpa, clean);
    defer u_clean.deinit(gpa);
    var rep_clean = try verify_mod.verify(gpa, clean, &u_clean);
    defer rep_clean.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), rep_clean.diagnostics.items.len);

    const cases = [_]struct { src: []const u8, code: []const u8, count: usize }{
        .{ .src = "view Home() { @dom Stack(role: Main) {} }\nroute \"/tasks/:id\" { view: Home }\nroute \"/tasks/:slug\" { view: Home }", .code = "E_ROUTE_DUP", .count = 1 },
        .{ .src = "route \"/bad\" { preload: MissingQuery\n view: MissingView }", .code = "E_ROUTE_UNKNOWN_TARGET", .count = 2 },
        .{ .src = "view Home() { @dom Stack(role: Main) { Text(value: \"Hi\") } }\nroute \"/\" { view: Home, layout: MissingShell }", .code = "E_ROUTE_UNKNOWN_TARGET", .count = 1 },
        .{ .src = "hull S { v: u32 }\naction nope(s: mut S) optimistic { s.v += 1 }", .code = "E_OPTIMISTIC_NO_EFFECT", .count = 1 },
        .{ .src = "wire Api { get ping \"/ping\" -> unit }\nquery Bad from Api.missing -> MissingTable { key_by: id }", .code = "E_QUERY_UNKNOWN_TARGET", .count = 2 },
    };
    for (cases) |c| {
        var u = try syntax.parseUnit(gpa, c.src);
        defer u.deinit(gpa);
        var rep = try verify_mod.verify(gpa, c.src, &u);
        defer rep.deinit(gpa);
        try std.testing.expect(rep.hasCode(c.code));
        try std.testing.expectEqual(c.count, rep.diagnostics.items.len);
    }

    const outlet_src =
        \\theme DocsTheme { bg: #ffffff, fg: #09090b, surface: #f4f4f5, fg_muted: #52525b, primary: #18181b, primary_fg: #fafafa, border: #e4e4e7, ring: #18181b }
        \\hull DocsState { page_hits: u32 }
        \\machine SidebarMachine { initial: Closed, state Closed { on OPEN -> Open }, state Open { on CLOSE -> Closed } }
        \\style NavItem uses DocsTheme { cursor: Pointer, h: 32px, fg: DocsTheme.fg, hover { bg: DocsTheme.surface }, focus_visible { outline: None, ring: 2px DocsTheme.ring } }
        \\view DocsShell(s: DocsState) uses DocsTheme {
        \\  @dom Stack(dir: Row, title: "Docs") {
        \\    Aside(data_hull_machine: "SidebarMachine", label: "Sidebar") {
        \\      Nav(label: "Docs nav") { Link(to: "/", style: NavItem, label: "Home") Link(to: "/api", style: NavItem, label: "API") }
        \\    }
        \\    Main { Outlet() }
        \\    Dialog(id: "cmd-palette", label: "Command palette") { Text(value: "Search") }
        \\  }
        \\}
        \\view HomePage(s: DocsState) uses DocsTheme { @dom Section(label: "Home") { Heading(level: 1, label: "Home") Text(value: s.page_hits) } }
        \\view ApiPage(s: DocsState) uses DocsTheme { @dom Section(label: "API") { Heading(level: 1, label: "API") } }
        \\route "/" { view: HomePage, layout: DocsShell }
        \\route "/api" { view: ApiPage, layout: DocsShell }
    ;
    var u_out = try syntax.parseUnit(gpa, outlet_src);
    defer u_out.deinit(gpa);
    var rep_out = try verify_mod.verify(gpa, outlet_src, &u_out);
    defer rep_out.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), rep_out.diagnostics.items.len);
}
