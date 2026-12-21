//! Network/reactive schema IR extraction: `wire`, `query`, and `stream`.
//! Pure Layer 1 module: imports ONLY `std` and `slab_syntax`.

const std = @import("std");
const syntax = @import("hull_syntax");
const tu = @import("tok_util.zig");

const lexer = syntax.lexer;
const ast = syntax.ast;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

pub const HttpMethod = enum(u8) { get, post, put, delete, ws, sse };

pub const EndpointSpec = struct {
    method: HttpMethod,
    name: []const u8,
    path: []const u8,
    params: std.ArrayList(tu.ParamSpec) = .empty,
    return_type: []const u8 = "unit",
    idempotent: bool = false,

    pub fn deinit(self: *EndpointSpec, gpa: std.mem.Allocator) void {
        self.params.deinit(gpa);
    }
};

pub const WireSpec = struct {
    name: []const u8,
    base_url: []const u8 = "",
    endpoints: std.ArrayList(EndpointSpec) = .empty,

    pub fn deinit(self: *WireSpec, gpa: std.mem.Allocator) void {
        for (self.endpoints.items) |*ep| ep.deinit(gpa);
        self.endpoints.deinit(gpa);
    }
};

pub const QuerySpec = struct {
    name: []const u8,
    params: std.ArrayList(tu.ParamSpec) = .empty,
    target_table: []const u8 = "",
    wire_name: []const u8 = "",
    endpoint_name: []const u8 = "",
    key_by: []const u8 = "",
    stale_ms: u32 = 0,
    gc_ms: u32 = 0,
    dedupe: bool = false,
    retry_count: u8 = 0,
    revalidate_on_focus: bool = false,
    cursor_field: []const u8 = "",

    pub fn deinit(self: *QuerySpec, gpa: std.mem.Allocator) void {
        self.params.deinit(gpa);
    }
};

pub const StreamSpec = struct {
    name: []const u8,
    target_table: []const u8 = "",
    wire_name: []const u8 = "",
    endpoint_name: []const u8 = "",
    decode_type: []const u8 = "",
    batch_frames: u16 = 0,
    reconnect: bool = false,
    reconnect_backoff_ms: u32 = 0,
};

pub fn extractWire(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    name: []const u8,
    body_start: u32,
    end_tok: u32,
) !WireSpec {
    const tags = tokens.items(.tag);
    var wire: WireSpec = .{ .name = name };
    errdefer wire.deinit(gpa);
    var i: usize = body_start + 1;
    const limit: usize = end_tok -| 1;
    var pending_idem = false;

    while (i < limit) {
        if (tags[i] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "@idempotent")) {
            pending_idem = true;
            i += 1;
            continue;
        }
        if (tags[i] == .ident) {
            const word = lexer.sliceOf(source, tokens, i);
            if (std.mem.eql(u8, word, "base") or std.mem.eql(u8, word, "base_url")) {
                const c = tu.skipComments(tags, i + 1, limit);
                const v = if (c < limit and tags[c] == .colon) tu.skipComments(tags, c + 1, limit) else c;
                if (v < limit and tags[v] == .string) {
                    wire.base_url = tu.unquote(lexer.sliceOf(source, tokens, v));
                    i = v + 1;
                    continue;
                }
            }
            if (parseHttpMethod(word)) |method| {
                var ep: EndpointSpec = .{ .method = method, .name = "", .path = "", .idempotent = pending_idem };
                errdefer ep.deinit(gpa);
                pending_idem = false;
                var j = i + 1;
                while (j < limit) : (j += 1) {
                    if (j > i + 1 and lexer.hasNewlineBetween(source, tokens, j - 1, j)) break;
                    if (tags[j] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, j), "@idempotent")) {
                        ep.idempotent = true;
                    } else if (tags[j] == .l_paren) {
                        const rp = tu.findMatchingParen(tags, j, limit) orelse limit;
                        try tu.parseParams(gpa, source, tokens, j + 1, rp, &ep.params);
                        j = rp;
                    } else if (tags[j] == .arrow) {
                        const rt = tu.skipComments(tags, j + 1, limit);
                        const rt_end = endOfTypeExpr(tags, rt, limit);
                        ep.return_type = tu.sliceRange(source, tokens, rt, rt_end);
                        j = rt_end -| 1;
                    } else if (tags[j] == .string and ep.path.len == 0) {
                        ep.path = tu.unquote(lexer.sliceOf(source, tokens, j));
                    } else if (tags[j] == .ident and ep.name.len == 0 and !std.mem.eql(u8, lexer.sliceOf(source, tokens, j), "as")) {
                        ep.name = lexer.sliceOf(source, tokens, j);
                    }
                }
                if (ep.name.len == 0) ep.name = ep.path;
                try wire.endpoints.append(gpa, ep);
                i = j;
                continue;
            }
        }
        i += 1;
    }
    return wire;
}

pub fn extractQuery(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    name: []const u8,
    start: usize,
    end: usize,
) !QuerySpec {
    const tags = tokens.items(.tag);
    var q: QuerySpec = .{ .name = name };
    errdefer q.deinit(gpa);
    var i = tu.skipComments(tags, start, end);
    if (i < end and tags[i] == .l_paren) {
        const rp = tu.findMatchingParen(tags, i, end) orelse end;
        try tu.parseParams(gpa, source, tokens, i + 1, rp, &q.params);
        i = rp + 1;
    }
    while (i < end) : (i += 1) {
        if (tags[i] == .kw_from or tags[i] == .kw_wire) {
            i = parseWireRef(source, tokens, i + 1, end, &q.wire_name, &q.endpoint_name);
        } else if (tags[i] == .kw_key_by) {
            var k = tu.skipComments(tags, i + 1, end);
            if (k < end and tags[k] == .colon) k = tu.skipComments(tags, k + 1, end);
            if (k < end and tu.isWordTag(tags[k])) q.key_by = lexer.sliceOf(source, tokens, k);
        } else if (isTableTargetTok(source, tokens, i)) {
            q.target_table = parseTableTarget(source, tokens, i + 1, end);
        } else if (tags[i] == .annotation) {
            const ann = lexer.sliceOf(source, tokens, i);
            const arg = firstAnnArg(source, tokens, i + 1, end);
            if (std.mem.eql(u8, ann, "@stale")) q.stale_ms = tu.parseDurationMs(arg) orelse 0 else if (std.mem.eql(u8, ann, "@gc")) q.gc_ms = tu.parseDurationMs(arg) orelse 0 else if (std.mem.eql(u8, ann, "@dedupe")) q.dedupe = true else if (std.mem.eql(u8, ann, "@retry")) q.retry_count = @intCast(@min(ast.parseUnsignedStripUnderscore(arg) orelse 1, 255)) else if (std.mem.eql(u8, ann, "@revalidate")) q.revalidate_on_focus = true else if (std.mem.eql(u8, ann, "@cursor")) q.cursor_field = arg;
        }
    }
    return q;
}

pub fn extractStream(source: []const u8, tokens: *const TokenList, name: []const u8, start: usize, end: usize) StreamSpec {
    const tags = tokens.items(.tag);
    var s: StreamSpec = .{ .name = name };
    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] == .kw_from or tags[i] == .kw_wire) {
            i = parseWireRef(source, tokens, i + 1, end, &s.wire_name, &s.endpoint_name);
        } else if (tags[i] == .kw_decode) {
            var d = tu.skipComments(tags, i + 1, end);
            if (d < end and tags[d] == .colon) d = tu.skipComments(tags, d + 1, end);
            if (d < end and tags[d] == .ident) s.decode_type = lexer.sliceOf(source, tokens, d);
        } else if (isTableTargetTok(source, tokens, i)) {
            s.target_table = parseTableTarget(source, tokens, i + 1, end);
        } else if (tags[i] == .annotation) {
            const ann = lexer.sliceOf(source, tokens, i);
            const arg = firstAnnArg(source, tokens, i + 1, end);
            if (std.mem.eql(u8, ann, "@batch")) s.batch_frames = @intCast(@min(ast.parseUnsignedStripUnderscore(arg) orelse 1, std.math.maxInt(u16))) else if (std.mem.eql(u8, ann, "@reconnect")) {
                s.reconnect = true;
                s.reconnect_backoff_ms = tu.parseDurationMs(arg) orelse 1000;
            }
        }
    }
    return s;
}

fn isTableTargetTok(source: []const u8, tokens: *const TokenList, i: usize) bool {
    const t = tokens.items(.tag)[i];
    return t == .arrow or t == .kw_hull or (t == .ident and (std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "target") or std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "into")));
}

fn parseTableTarget(source: []const u8, tokens: *const TokenList, start: usize, end: usize) []const u8 {
    const tags = tokens.items(.tag);
    var t = tu.skipComments(tags, start, end);
    if (t < end and tags[t] == .colon) t = tu.skipComments(tags, t + 1, end);
    if (t < end and tags[t] == .l_bracket) {
        while (t < end and tags[t] != .r_bracket) : (t += 1) {}
        if (t < end) t = tu.skipComments(tags, t + 1, end);
    }
    return if (t < end and tags[t] == .ident) lexer.sliceOf(source, tokens, t) else "";
}

fn parseWireRef(source: []const u8, tokens: *const TokenList, start: usize, end: usize, wire_out: *[]const u8, ep_out: *[]const u8) usize {
    const tags = tokens.items(.tag);
    var w = tu.skipComments(tags, start, end);
    if (w < end and tags[w] == .colon) w = tu.skipComments(tags, w + 1, end);
    if (w < end and tags[w] == .ident) {
        wire_out.* = lexer.sliceOf(source, tokens, w);
        const dot_i = tu.skipComments(tags, w + 1, end);
        if (dot_i < end and tags[dot_i] == .dot) {
            const ep_i = tu.skipComments(tags, dot_i + 1, end);
            if (ep_i < end and tags[ep_i] == .ident) {
                ep_out.* = lexer.sliceOf(source, tokens, ep_i);
                return ep_i;
            }
        }
        return w;
    }
    return start;
}

fn firstAnnArg(source: []const u8, tokens: *const TokenList, start: usize, end: usize) []const u8 {
    const tags = tokens.items(.tag);
    const lp = tu.skipComments(tags, start, end);
    if (lp >= end or tags[lp] != .l_paren) return "";
    const arg = tu.skipComments(tags, lp + 1, end);
    return if (arg < end and tags[arg] != .r_paren) lexer.sliceOf(source, tokens, arg) else "";
}

fn parseHttpMethod(w: []const u8) ?HttpMethod {
    if (std.mem.eql(u8, w, "get")) return .get;
    if (std.mem.eql(u8, w, "post")) return .post;
    if (std.mem.eql(u8, w, "put")) return .put;
    if (std.mem.eql(u8, w, "delete")) return .delete;
    if (std.mem.eql(u8, w, "ws")) return .ws;
    if (std.mem.eql(u8, w, "sse")) return .sse;
    return null;
}

fn endOfTypeExpr(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    if (i < limit and tags[i] == .question) i += 1;
    if (i < limit and tags[i] == .l_bracket) {
        while (i < limit and tags[i] != .r_bracket) : (i += 1) {}
        if (i < limit) i += 1;
    }
    if (i < limit and tu.isWordTag(tags[i])) i += 1;
    if (i < limit and tags[i] == .l_paren) i = tu.skipBalancedParens(tags, i, limit);
    return i;
}
