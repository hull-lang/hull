//! Static radix route graph lowering for `route` declarations.
//! Produces a deterministically sorted route table (static < param < wildcard)
//! with typed `params`, `search`, `preload_query`, `view_name`, `chunk_name`, and `chunk_budget_bytes`.
//! Pure Layer 1 module: imports ONLY `std` and `slab_syntax`.

const std = @import("std");
const syntax = @import("hull_syntax");
const tu = @import("tok_util.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;

pub const SegmentKind = enum(u8) {
    static = 0,
    param = 1,
    wildcard = 2,
};

pub const RouteSegment = struct {
    kind: SegmentKind,
    text: []const u8,
};

pub const RouteSpec = struct {
    name: []const u8,
    path: []const u8,
    segments: std.ArrayList(RouteSegment) = .empty,
    params: std.ArrayList(tu.ParamSpec) = .empty,
    search: std.ArrayList(tu.ParamSpec) = .empty,
    preload_query: []const u8 = "",
    view_name: []const u8 = "",
    layout_name: []const u8 = "",
    chunk_name: []const u8 = "",
    chunk_budget_bytes: u32 = 0,

    pub fn deinit(self: *RouteSpec, gpa: std.mem.Allocator) void {
        self.segments.deinit(gpa);
        self.params.deinit(gpa);
        self.search.deinit(gpa);
    }
};

pub fn lowerRoutes(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    out_routes: *std.ArrayList(RouteSpec),
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const name_toks = decls.items(.name_tok);
    const end_toks = decls.items(.end_tok);

    for (kinds, 0..) |k, di| {
        if (k != .route) continue;
        const name_tok = name_toks[di];
        const end_tok = end_toks[di];
        const raw_name = unit.pool.slice(name_ids[di]);

        var route: RouteSpec = .{
            .name = if (tags[name_tok] == .string) tu.unquote(raw_name) else raw_name,
            .path = if (tags[name_tok] == .string) tu.unquote(raw_name) else "",
        };
        errdefer route.deinit(gpa);

        var i: usize = name_tok + 1;
        while (i < end_tok) : (i += 1) {
            const tag = tags[i];
            if (tag == .comment) continue;

            if (tag == .string and route.path.len == 0) {
                route.path = tu.unquote(lexer.sliceOf(source, tokens, i));
                continue;
            }
            if (tag == .kw_params) {
                i = try parseTypedBlock(gpa, source, tokens, i + 1, end_tok, &route.params);
                continue;
            }
            if (tag == .kw_search) {
                i = try parseTypedBlock(gpa, source, tokens, i + 1, end_tok, &route.search);
                continue;
            }
            if (tag == .kw_preload) {
                var p = tu.skipComments(tags, i + 1, end_tok);
                if (p < end_tok and tags[p] == .colon) p = tu.skipComments(tags, p + 1, end_tok);
                if (p < end_tok and tags[p] == .l_bracket) p = tu.skipComments(tags, p + 1, end_tok);
                if (p < end_tok and tags[p] == .ident) {
                    route.preload_query = lexer.sliceOf(source, tokens, p);
                    i = p;
                }
                continue;
            }
            if (tag == .kw_view or tag == .arrow) {
                var v = tu.skipComments(tags, i + 1, end_tok);
                if (v < end_tok and tags[v] == .colon) v = tu.skipComments(tags, v + 1, end_tok);
                if (v < end_tok and tags[v] == .ident) {
                    route.view_name = lexer.sliceOf(source, tokens, v);
                    i = v;
                }
                continue;
            }
            if (tag == .kw_budget or (tag == .ident and (std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "chunk_budget") or std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "budget_bytes")))) {
                var b = tu.skipComments(tags, i + 1, end_tok);
                if (b < end_tok and tags[b] == .colon) b = tu.skipComments(tags, b + 1, end_tok);
                if (b < end_tok and tags[b] == .l_brace) {
                    const rb = tu.findMatchingBrace(tags, b, end_tok) orelse end_tok;
                    var bi = b + 1;
                    while (bi < rb) : (bi += 1) {
                        if (tags[bi] == .number) {
                            route.chunk_budget_bytes = @intCast(@min(tu.parseByteSize(lexer.sliceOf(source, tokens, bi)) orelse 0, std.math.maxInt(u32)));
                            break;
                        }
                    }
                    i = rb;
                } else if (b < end_tok and tags[b] == .number) {
                    route.chunk_budget_bytes = @intCast(@min(tu.parseByteSize(lexer.sliceOf(source, tokens, b)) orelse 0, std.math.maxInt(u32)));
                    i = b;
                }
                continue;
            }
            if (tag == .ident) {
                const w = lexer.sliceOf(source, tokens, i);
                if (std.mem.eql(u8, w, "path") and route.path.len == 0) {
                    var p = tu.skipComments(tags, i + 1, end_tok);
                    if (p < end_tok and tags[p] == .colon) p = tu.skipComments(tags, p + 1, end_tok);
                    if (p < end_tok and tags[p] == .string) {
                        route.path = tu.unquote(lexer.sliceOf(source, tokens, p));
                        i = p;
                    }
                } else if (std.mem.eql(u8, w, "chunk")) {
                    var c = tu.skipComments(tags, i + 1, end_tok);
                    if (c < end_tok and tags[c] == .colon) c = tu.skipComments(tags, c + 1, end_tok);
                    if (c < end_tok and (tags[c] == .string or tags[c] == .ident)) {
                        route.chunk_name = tu.unquote(lexer.sliceOf(source, tokens, c));
                        i = c;
                    }
                } else if (std.mem.eql(u8, w, "layout")) {
                    var l = tu.skipComments(tags, i + 1, end_tok);
                    if (l < end_tok and tags[l] == .colon) l = tu.skipComments(tags, l + 1, end_tok);
                    if (l < end_tok and tags[l] == .ident) {
                        route.layout_name = lexer.sliceOf(source, tokens, l);
                        i = l;
                    }
                }
            } else if (tag == .annotation) {
                const ann = lexer.sliceOf(source, tokens, i);
                const lp = tu.skipComments(tags, i + 1, end_tok);
                if (lp < end_tok and tags[lp] == .l_paren) {
                    const arg = tu.skipComments(tags, lp + 1, end_tok);
                    if (arg < end_tok) {
                        if (std.mem.eql(u8, ann, "@chunk")) {
                            route.chunk_name = tu.unquote(lexer.sliceOf(source, tokens, arg));
                        } else if (std.mem.eql(u8, ann, "@budget")) {
                            route.chunk_budget_bytes = @intCast(@min(tu.parseByteSize(lexer.sliceOf(source, tokens, arg)) orelse 0, std.math.maxInt(u32)));
                        }
                    }
                }
            }
        }

        if (route.chunk_name.len == 0) route.chunk_name = route.view_name;
        try parsePathSegments(gpa, route.path, &route.segments);
        try out_routes.append(gpa, route);
    }

    std.mem.sort(RouteSpec, out_routes.items, {}, routeRadixLess);
}

fn parseTypedBlock(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, out: *std.ArrayList(tu.ParamSpec)) !usize {
    const tags = tokens.items(.tag);
    var cur = tu.skipComments(tags, start, end);
    if (cur < end and tags[cur] == .colon) cur = tu.skipComments(tags, cur + 1, end);
    if (cur < end and tags[cur] == .l_brace) {
        const rb = tu.findMatchingBrace(tags, cur, end) orelse end;
        try tu.parseParams(gpa, source, tokens, cur + 1, rb, out);
        return rb;
    }
    if (cur < end and tags[cur] == .l_paren) {
        const rp = tu.findMatchingParen(tags, cur, end) orelse end;
        try tu.parseParams(gpa, source, tokens, cur + 1, rp, out);
        return rp;
    }
    return start;
}

fn parsePathSegments(gpa: std.mem.Allocator, path: []const u8, out: *std.ArrayList(RouteSegment)) !void {
    const trimmed = std.mem.trim(u8, path, "/");
    if (trimmed.len == 0) return;
    var it = std.mem.splitScalar(u8, trimmed, '/');
    while (it.next()) |seg| {
        if (seg.len == 0) continue;
        if (seg[0] == ':') {
            try out.append(gpa, .{ .kind = .param, .text = seg[1..] });
        } else if (seg[0] == '*') {
            try out.append(gpa, .{ .kind = .wildcard, .text = seg[1..] });
        } else {
            try out.append(gpa, .{ .kind = .static, .text = seg });
        }
    }
}

/// Deterministic static radix ordering: static segments < `:param` < `*wildcard`.
/// Compares segment kinds across the shared prefix before breaking ties on text so
/// `/p/:z/edit` always beats `/p/:a/:tab` regardless of parameter names.
pub fn routeRadixLess(_: void, a: RouteSpec, b: RouteSpec) bool {
    const as = a.segments.items;
    const bs = b.segments.items;
    const n = @min(as.len, bs.len);
    for (0..n) |idx| {
        if (as[idx].kind != bs[idx].kind) {
            return @intFromEnum(as[idx].kind) < @intFromEnum(bs[idx].kind);
        }
    }
    if (as.len != bs.len) return as.len < bs.len;
    for (0..n) |idx| {
        if (as[idx].kind == .static) {
            const ord = std.mem.order(u8, as[idx].text, bs[idx].text);
            if (ord != .eq) return ord == .lt;
        }
    }
    for (0..n) |idx| {
        const ord = std.mem.order(u8, as[idx].text, bs[idx].text);
        if (ord != .eq) return ord == .lt;
    }
    return false;
}

/// Pure radix matcher over a sorted `routes` slice; returns first matching route index.
pub fn matchPath(routes: []const RouteSpec, url_path: []const u8) ?usize {
    const trimmed = std.mem.trim(u8, url_path, "/");
    for (routes, 0..) |r, ridx| {
        if (segmentsMatch(r.segments.items, trimmed)) return ridx;
    }
    return null;
}

fn segmentsMatch(segs: []const RouteSegment, trimmed_url: []const u8) bool {
    if (trimmed_url.len == 0) return segs.len == 0;
    var it = std.mem.splitScalar(u8, trimmed_url, '/');
    var si: usize = 0;
    while (it.next()) |part| {
        if (part.len == 0) continue;
        if (si >= segs.len) return false;
        switch (segs[si].kind) {
            .wildcard => return true,
            .param => si += 1,
            .static => {
                if (!std.mem.eql(u8, segs[si].text, part)) return false;
                si += 1;
            },
        }
    }
    return si == segs.len;
}

test "routeRadixLess prioritizes static segments over dynamic params regardless of param name" {
    const gpa = std.testing.allocator;
    const src =
        \\view TabView() { @dom Section { Text(value: "Tab") } }
        \\view EditView() { @dom Section { Text(value: "Edit") } }
        \\route "/p/:a/:tab" { view: TabView }
        \\route "/p/:z/edit" { view: EditView }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var routes: std.ArrayList(RouteSpec) = .empty;
    defer {
        for (routes.items) |*r| r.deinit(gpa);
        routes.deinit(gpa);
    }
    try lowerRoutes(gpa, src, &unit, &routes);
    try std.testing.expectEqual(@as(usize, 2), routes.items.len);
    try std.testing.expectEqualStrings("/p/:z/edit", routes.items[0].path);
    try std.testing.expectEqualStrings("/p/:a/:tab", routes.items[1].path);
    try std.testing.expectEqual(@as(?usize, 0), matchPath(routes.items, "/p/42/edit"));
    try std.testing.expectEqual(@as(?usize, 1), matchPath(routes.items, "/p/42/overview"));
}
