//! Zero-Dep HTTP/1.1 Request Parser, In-Memory Asset Router & Response Formatter.
//! Serves `index.html` (HMR-injected), `app.css`, `app.js`, content-hashed route chunks,
//! `manifest.json`, and extensionless SPA fallback routes with `Cache-Control: no-store`.

const std = @import("std");
const hmr_client = @import("hmr_client.zig");

pub const ParseError = error{
    IncompleteRequest,
    MalformedRequestLine,
};

pub const Method = enum {
    GET,
    HEAD,
    POST,
    OPTIONS,
    OTHER,

    pub fn parse(token: []const u8) Method {
        if (std.mem.eql(u8, token, "GET")) return .GET;
        if (std.mem.eql(u8, token, "HEAD")) return .HEAD;
        if (std.mem.eql(u8, token, "POST")) return .POST;
        if (std.mem.eql(u8, token, "OPTIONS")) return .OPTIONS;
        return .OTHER;
    }
};

pub const Request = struct {
    method: Method,
    target: []const u8,
    path: []const u8,
    query: []const u8,
    host: ?[]const u8 = null,
    origin: ?[]const u8 = null,
    upgrade: ?[]const u8 = null,
    connection: ?[]const u8 = null,
    ws_key: ?[]const u8 = null,

    pub fn isWebSocketUpgrade(self: Request) bool {
        if (self.method != .GET) return false;
        if (!std.mem.eql(u8, self.path, hmr_client.WS_PATH)) return false;
        const upg = self.upgrade orelse return false;
        if (!std.ascii.eqlIgnoreCase(upg, "websocket")) return false;
        const conn = self.connection orelse return false;
        if (!headerHasToken(conn, "upgrade")) return false;
        const key = self.ws_key orelse return false;
        return key.len > 0;
    }
};

fn headerHasToken(header: []const u8, token: []const u8) bool {
    var it = std.mem.splitScalar(u8, header, ',');
    while (it.next()) |part| {
        if (std.ascii.eqlIgnoreCase(std.mem.trim(u8, part, " \t"), token)) return true;
    }
    return false;
}

pub const OwnedChunk = struct {
    path: []u8,
    body: []u8,

    pub fn deinit(self: *OwnedChunk, gpa: std.mem.Allocator) void {
        gpa.free(self.path);
        gpa.free(self.body);
    }
};

pub const AssetBundle = struct {
    index_html: []u8,
    app_css: []u8,
    app_js: []u8,
    manifest_json: []u8,
    gpu_wgsl: []u8 = &.{},
    chunks: std.ArrayList(OwnedChunk) = .empty,
    sig_hash: [32]u8 = [_]u8{0} ** 32,
    html_hash: [32]u8 = [_]u8{0} ** 32,
    css_hash: [32]u8 = [_]u8{0} ** 32,
    gpu_hash: [32]u8 = [_]u8{0} ** 32,
    js_hash: [32]u8 = [_]u8{0} ** 32,
    rev: u64 = 0,

    pub fn deinit(self: *AssetBundle, gpa: std.mem.Allocator) void {
        gpa.free(self.index_html);
        gpa.free(self.app_css);
        gpa.free(self.app_js);
        gpa.free(self.manifest_json);
        if (self.gpu_wgsl.len > 0) gpa.free(self.gpu_wgsl);
        for (self.chunks.items) |*c| c.deinit(gpa);
        self.chunks.deinit(gpa);
    }
};

pub const ResolvedAsset = struct {
    status: u16,
    reason: []const u8,
    content_type: []const u8,
    body: []const u8,
};

/// Parses a raw HTTP/1.1 request head (`METHOD TARGET HTTP/1.x\r\nHeader: Value\r\n\r\n`).
pub fn parseRequest(raw: []const u8) ParseError!Request {
    const header_end = std.mem.indexOf(u8, raw, "\r\n\r\n") orelse return error.IncompleteRequest;
    const head = raw[0..header_end];
    var lines = std.mem.splitSequence(u8, head, "\r\n");
    const req_line = lines.next() orelse return error.MalformedRequestLine;

    var parts = std.mem.splitScalar(u8, req_line, ' ');
    const method_tok = parts.next() orelse return error.MalformedRequestLine;
    const target_tok = parts.next() orelse return error.MalformedRequestLine;
    const version_tok = parts.next() orelse return error.MalformedRequestLine;
    if (parts.next() != null) return error.MalformedRequestLine;
    if (method_tok.len == 0 or target_tok.len == 0) return error.MalformedRequestLine;
    if (!std.mem.eql(u8, version_tok, "HTTP/1.1") and !std.mem.eql(u8, version_tok, "HTTP/1.0")) {
        return error.MalformedRequestLine;
    }
    for (target_tok) |c| {
        if (c < 0x20 or c == 0x7f) return error.MalformedRequestLine;
    }

    const q_pos = std.mem.indexOfScalar(u8, target_tok, '?');
    const path = if (q_pos) |idx| target_tok[0..idx] else target_tok;
    const query = if (q_pos) |idx| target_tok[idx + 1 ..] else "";
    if (path.len == 0 or path[0] != '/') return error.MalformedRequestLine;

    var req: Request = .{
        .method = Method.parse(method_tok),
        .target = target_tok,
        .path = path,
        .query = query,
    };

    while (lines.next()) |line| {
        const colon = std.mem.indexOfScalar(u8, line, ':') orelse continue;
        const name = std.mem.trim(u8, line[0..colon], " \t");
        const val = std.mem.trim(u8, line[colon + 1 ..], " \t");
        if (std.ascii.eqlIgnoreCase(name, "Host")) {
            if (req.host != null) return error.MalformedRequestLine;
            req.host = val;
        } else if (std.ascii.eqlIgnoreCase(name, "Origin")) {
            if (req.origin != null) return error.MalformedRequestLine;
            req.origin = val;
        } else if (std.ascii.eqlIgnoreCase(name, "Upgrade")) {
            req.upgrade = val;
        } else if (std.ascii.eqlIgnoreCase(name, "Connection")) {
            req.connection = val;
        } else if (std.ascii.eqlIgnoreCase(name, "Sec-WebSocket-Key")) {
            req.ws_key = val;
        }
    }

    return req;
}

fn isValidPort(port: []const u8) bool {
    if (port.len == 0 or port.len > 5) return false;
    for (port) |c| {
        if (c < '0' or c > '9') return false;
    }
    const parsed = std.fmt.parseInt(u16, port, 10) catch return false;
    return parsed > 0;
}

/// Validates HTTP `Host` header against local loopback allowlist (`localhost`, `127.0.0.1`, `[::1]`, optional `:port`).
pub fn isLoopbackHost(host_opt: ?[]const u8) bool {
    const h = host_opt orelse return false;
    if (h.len == 0) return false;
    if (std.mem.startsWith(u8, h, "[::1]")) {
        const rest = h[5..];
        if (rest.len == 0) return true;
        return rest[0] == ':' and isValidPort(rest[1..]);
    }
    const colon = std.mem.indexOfScalar(u8, h, ':');
    const name = if (colon) |idx| h[0..idx] else h;
    if (colon) |idx| {
        if (!isValidPort(h[idx + 1 ..])) return false;
    }
    return std.ascii.eqlIgnoreCase(name, "localhost") or std.mem.eql(u8, name, "127.0.0.1");
}

/// Validates WebSocket `Origin` header: allows missing `Origin` (non-browser CLI/tests) or loopback `http://` origins.
pub fn isAllowedWsOrigin(origin_opt: ?[]const u8) bool {
    const origin = origin_opt orelse return true;
    if (origin.len <= 7 or !std.ascii.eqlIgnoreCase(origin[0..7], "http://")) return false;
    return isLoopbackHost(origin[7..]);
}

pub fn mimeType(path: []const u8) []const u8 {
    if (std.mem.endsWith(u8, path, ".html")) return "text/html; charset=utf-8";
    if (std.mem.endsWith(u8, path, ".css")) return "text/css; charset=utf-8";
    if (std.mem.endsWith(u8, path, ".js") or std.mem.endsWith(u8, path, ".mjs")) return "application/javascript; charset=utf-8";
    if (std.mem.endsWith(u8, path, ".json")) return "application/json; charset=utf-8";
    if (std.mem.endsWith(u8, path, ".svg")) return "image/svg+xml";
    if (std.mem.endsWith(u8, path, ".wasm")) return "application/wasm";
    return "application/octet-stream";
}

/// Resolves an HTTP path against compiled in-memory assets, with SPA fallback to `index.html`.
pub fn resolvePath(assets: *const AssetBundle, path: []const u8) ResolvedAsset {
    if (isUnsafePath(path)) {
        return .{ .status = 400, .reason = "Bad Request", .content_type = "text/plain; charset=utf-8", .body = "bad request\n" };
    }
    if (std.mem.eql(u8, path, "/") or std.mem.eql(u8, path, "/index.html")) {
        return .{ .status = 200, .reason = "OK", .content_type = mimeType(".html"), .body = assets.index_html };
    }
    if (std.mem.eql(u8, path, "/app.css")) {
        return .{ .status = 200, .reason = "OK", .content_type = mimeType(".css"), .body = assets.app_css };
    }
    if (std.mem.eql(u8, path, "/app.js")) {
        return .{ .status = 200, .reason = "OK", .content_type = mimeType(".js"), .body = assets.app_js };
    }
    if (std.mem.eql(u8, path, "/manifest.json")) {
        return .{ .status = 200, .reason = "OK", .content_type = mimeType(".json"), .body = assets.manifest_json };
    }
    if (std.mem.eql(u8, path, "/canvas.wgsl") and assets.gpu_wgsl.len > 0) {
        return .{ .status = 200, .reason = "OK", .content_type = "text/plain; charset=utf-8", .body = assets.gpu_wgsl };
    }
    for (assets.chunks.items) |chunk| {
        if (std.mem.eql(u8, path, chunk.path)) {
            return .{ .status = 200, .reason = "OK", .content_type = mimeType(chunk.path), .body = chunk.body };
        }
    }
    // Missing explicit asset file (has a dot in the final path segment) -> 404
    if (hasFileExtension(path)) {
        return .{ .status = 404, .reason = "Not Found", .content_type = "text/plain; charset=utf-8", .body = "not found\n" };
    }
    // Extensionless SPA route fallback -> index.html
    return .{ .status = 200, .reason = "OK", .content_type = mimeType(".html"), .body = assets.index_html };
}

fn isUnsafePath(path: []const u8) bool {
    if (path.len == 0 or path[0] != '/') return true;
    var i: usize = 0;
    while (i < path.len) : (i += 1) {
        const c = path[i];
        if (c < 0x20 or c == 0x7f or c == '\\') return true;
        if (c == '%' and i + 2 < path.len) {
            if (hexByte(path[i + 1], path[i + 2])) |dec| {
                if (dec == 0 or dec == '/' or dec == '\\') return true;
            }
        }
    }
    var segs = std.mem.splitScalar(u8, path[1..], '/');
    while (segs.next()) |seg| {
        if (isDotDotSegment(seg)) return true;
    }
    return false;
}

fn hexByte(hi: u8, lo: u8) ?u8 {
    const h = std.fmt.charToDigit(hi, 16) catch return null;
    const l = std.fmt.charToDigit(lo, 16) catch return null;
    return (h << 4) | l;
}

fn isDotDotSegment(seg: []const u8) bool {
    var dots: u8 = 0;
    var i: usize = 0;
    while (i < seg.len) {
        if (seg[i] == '.') {
            dots += 1;
            i += 1;
        } else if (seg[i] == '%' and i + 2 < seg.len and hexByte(seg[i + 1], seg[i + 2]) == '.') {
            dots += 1;
            i += 3;
        } else {
            return false;
        }
        if (dots > 2) return false;
    }
    return dots == 2;
}

fn hasFileExtension(path: []const u8) bool {
    const seg = if (std.mem.lastIndexOfScalar(u8, path, '/')) |idx| path[idx + 1 ..] else path;
    const dot = std.mem.lastIndexOfScalar(u8, seg, '.') orelse return false;
    return dot > 0 and dot + 1 < seg.len;
}

pub fn writeResponse(
    writer: anytype,
    status: u16,
    reason: []const u8,
    content_type: []const u8,
    body: []const u8,
    head_only: bool,
) !void {
    try writer.print(
        "HTTP/1.1 {d} {s}\r\n" ++
            "Content-Type: {s}\r\n" ++
            "Content-Length: {d}\r\n" ++
            "Cache-Control: no-store\r\n" ++
            "Connection: close\r\n\r\n",
        .{ status, reason, content_type, body.len },
    );
    if (!head_only) try writer.writeAll(body);
}

pub fn formatResponse(
    gpa: std.mem.Allocator,
    status: u16,
    reason: []const u8,
    content_type: []const u8,
    body: []const u8,
    head_only: bool,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.print(
        gpa,
        "HTTP/1.1 {d} {s}\r\n" ++
            "Content-Type: {s}\r\n" ++
            "Content-Length: {d}\r\n" ++
            "Cache-Control: no-store\r\n" ++
            "Connection: close\r\n\r\n",
        .{ status, reason, content_type, body.len },
    );
    if (!head_only) try out.appendSlice(gpa, body);
    return out.toOwnedSlice(gpa);
}

test "parseRequest parses HTTP/1.1 paths, queries, and WebSocket upgrade headers" {
    const raw_get = "GET /app.js?t=42 HTTP/1.1\r\nHost: 127.0.0.1:4173\r\n\r\n";
    const req = try parseRequest(raw_get);
    try std.testing.expectEqual(Method.GET, req.method);
    try std.testing.expectEqualStrings("/app.js", req.path);
    try std.testing.expectEqualStrings("t=42", req.query);
    try std.testing.expectEqualStrings("127.0.0.1:4173", req.host.?);
    try std.testing.expect(!req.isWebSocketUpgrade());

    const raw_ws =
        "GET /__hull_hmr HTTP/1.1\r\n" ++
        "Host: localhost:4173\r\n" ++
        "Upgrade: WebSocket\r\n" ++
        "Connection: Upgrade\r\n" ++
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n";
    const ws_req = try parseRequest(raw_ws);
    try std.testing.expect(ws_req.isWebSocketUpgrade());
    try std.testing.expectEqualStrings("dGhlIHNhbXBsZSBub25jZQ==", ws_req.ws_key.?);
}

test "resolvePath serves assets, chunks, manifest.json, SPA fallback, and 404 on missing files" {
    const gpa = std.testing.allocator;
    var bundle: AssetBundle = .{
        .index_html = try gpa.dupe(u8, "<!DOCTYPE html><html></html>"),
        .app_css = try gpa.dupe(u8, ":root{}"),
        .app_js = try gpa.dupe(u8, "export const v=1;"),
        .manifest_json = try gpa.dupe(u8, "{\"rev\":1}"),
    };
    defer bundle.deinit(gpa);
    try bundle.chunks.append(gpa, .{
        .path = try gpa.dupe(u8, "/chunks/detail-a1b2c3d4.js"),
        .body = try gpa.dupe(u8, "export const route='/tasks/:id';"),
    });

    const r_root = resolvePath(&bundle, "/");
    try std.testing.expectEqual(@as(u16, 200), r_root.status);
    try std.testing.expectEqualStrings("text/html; charset=utf-8", r_root.content_type);

    const r_css = resolvePath(&bundle, "/app.css");
    try std.testing.expectEqualStrings("text/css; charset=utf-8", r_css.content_type);
    try std.testing.expectEqualStrings(":root{}", r_css.body);

    const r_js = resolvePath(&bundle, "/app.js");
    try std.testing.expectEqualStrings("application/javascript; charset=utf-8", r_js.content_type);

    const r_chunk = resolvePath(&bundle, "/chunks/detail-a1b2c3d4.js");
    try std.testing.expectEqual(@as(u16, 200), r_chunk.status);
    try std.testing.expectEqualStrings("application/javascript; charset=utf-8", r_chunk.content_type);

    const r_manifest = resolvePath(&bundle, "/manifest.json");
    try std.testing.expectEqualStrings("application/json; charset=utf-8", r_manifest.content_type);

    // Extensionless SPA route falls back to index.html
    const r_spa = resolvePath(&bundle, "/tasks/42/settings");
    try std.testing.expectEqual(@as(u16, 200), r_spa.status);
    try std.testing.expectEqualStrings(bundle.index_html, r_spa.body);

    // Missing file with extension returns 404
    const r_404 = resolvePath(&bundle, "/missing.js");
    try std.testing.expectEqual(@as(u16, 404), r_404.status);

    // Response writer includes Cache-Control: no-store
    const resp = try formatResponse(gpa, r_js.status, r_js.reason, r_js.content_type, r_js.body, false);
    defer gpa.free(resp);
    try std.testing.expect(std.mem.indexOf(u8, resp, "Cache-Control: no-store\r\n") != null);
    try std.testing.expect(std.mem.endsWith(u8, resp, "export const v=1;"));
}

test "isLoopbackHost and isAllowedWsOrigin block DNS rebinding and CSWSH" {
    for ([_][]const u8{ "localhost", "LOCALHOST:4173", "127.0.0.1", "127.0.0.1:4173", "[::1]", "[::1]:4173" }) |ok_h| {
        try std.testing.expect(isLoopbackHost(ok_h));
    }
    try std.testing.expect(!isLoopbackHost(null));
    for ([_][]const u8{ "", "evil.com", "localhost.evil.com", "127.0.0.1.evil.com:4173", "127.0.0.1:", "127.0.0.1:99999", "[::1]x", "localhost:0" }) |bad_h| {
        try std.testing.expect(!isLoopbackHost(bad_h));
    }
    try std.testing.expect(isAllowedWsOrigin(null));
    for ([_][]const u8{ "http://localhost", "http://localhost:4173", "http://127.0.0.1:4173", "http://[::1]:4173" }) |ok_o| {
        try std.testing.expect(isAllowedWsOrigin(ok_o));
    }
    for ([_][]const u8{ "", "null", "https://evil.example", "https://evil.com", "http://evil.com", "http://localhost.evil.com:4173", "http://127.0.0.1:4173/x" }) |bad_o| {
        try std.testing.expect(!isAllowedWsOrigin(bad_o));
    }
}
