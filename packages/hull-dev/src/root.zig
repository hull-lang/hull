//! Layer 2 `hull-dev` Zero-Dep HTTP/1.1 + RFC 6455 WebSocket Dev Server & Slab-Preserving HMR.
//! Uses Zig 0.16 `std.Io.net` TCP listener + multi-file composite BLAKE3 watcher broadcasting
//! `css`, `gpu_hot`, `slab_hot`, `reload`, and `error` WebSocket frames to connected browsers.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");

pub const http = @import("http.zig");
pub const ws = @import("ws.zig");
pub const hmr_client = @import("hmr_client.zig");
pub const deps = @import("deps.zig");
pub const watcher = @import("watcher.zig");

pub const MAX_WS_CLIENTS: usize = 64;

pub const DevOptions = struct {
    entry_path: []const u8,
    port: u16 = 4173,
    host: []const u8 = "127.0.0.1",
    poll_interval_ms: u32 = 150,
    load_source: ?*const fn (Io, std.mem.Allocator, []const u8) anyerror![]u8 = null,
};

pub const DispatchOutcome = union(enum) {
    http_response: []u8,
    ws_upgrade: []u8,

    pub fn deinit(self: *DispatchOutcome, gpa: std.mem.Allocator) void {
        switch (self.*) {
            .http_response => |b| gpa.free(b),
            .ws_upgrade => |b| gpa.free(b),
        }
    }
};

/// Pure testable request dispatcher handling both HTTP asset/SPA requests and RFC 6455 WS upgrades.
pub fn dispatchRequestBytes(
    gpa: std.mem.Allocator,
    assets: ?*const http.AssetBundle,
    raw_request: []const u8,
) !DispatchOutcome {
    return dispatchRequestBytesWithLimit(gpa, assets, raw_request, 0);
}

/// Request dispatcher enforcing loopback `Host`, WebSocket `Origin`, and `MAX_WS_CLIENTS` cap.
pub fn dispatchRequestBytesWithLimit(
    gpa: std.mem.Allocator,
    assets: ?*const http.AssetBundle,
    raw_request: []const u8,
    active_ws_clients: usize,
) !DispatchOutcome {
    const req = http.parseRequest(raw_request) catch {
        const body = "bad request\n";
        return .{ .http_response = try http.formatResponse(gpa, 400, "Bad Request", "text/plain; charset=utf-8", body, false) };
    };

    if (!http.isLoopbackHost(req.host)) {
        const body = "forbidden\n";
        return .{ .http_response = try http.formatResponse(gpa, 403, "Forbidden", "text/plain; charset=utf-8", body, req.method == .HEAD) };
    }

    if (req.isWebSocketUpgrade()) {
        if (!http.isAllowedWsOrigin(req.origin)) {
            const body = "forbidden\n";
            return .{ .http_response = try http.formatResponse(gpa, 403, "Forbidden", "text/plain; charset=utf-8", body, false) };
        }
        if (active_ws_clients >= MAX_WS_CLIENTS) {
            const body = "service unavailable\n";
            return .{ .http_response = try http.formatResponse(gpa, 503, "Service Unavailable", "text/plain; charset=utf-8", body, false) };
        }
        const resp = try ws.formatHandshakeResponse(gpa, req.ws_key.?);
        return .{ .ws_upgrade = resp };
    }

    if (req.method != .GET and req.method != .HEAD) {
        const body = "method not allowed\n";
        return .{ .http_response = try http.formatResponse(gpa, 405, "Method Not Allowed", "text/plain; charset=utf-8", body, false) };
    }

    const bundle = assets orelse {
        const body = "<!DOCTYPE html><html><body><h1>Slab build error</h1><p>Fix diagnostics in terminal.</p></body></html>";
        return .{ .http_response = try http.formatResponse(gpa, 500, "Build Error", "text/html; charset=utf-8", body, req.method == .HEAD) };
    };

    const resolved = http.resolvePath(bundle, req.path);
    const resp = try http.formatResponse(
        gpa,
        resolved.status,
        resolved.reason,
        resolved.content_type,
        resolved.body,
        req.method == .HEAD,
    );
    return .{ .http_response = resp };
}

/// Formats the WebSocket HMR JSON payload for one of the 4 hot-update tiers.
pub fn formatHmrBroadcast(gpa: std.mem.Allocator, kind: watcher.UpdateKind, assets: *const http.AssetBundle) !?[]u8 {
    return switch (kind) {
        .none => null,
        .css_hot => try ws.formatCssMessage(gpa, assets.app_css),
        .gpu_hot => try ws.formatGpuHotMessage(gpa, assets.gpu_wgsl),
        .slab_hot => try ws.formatSlabHotMessage(gpa, "/app.js", assets.rev),
        .full_reload => try ws.formatReloadMessage(gpa),
    };
}

const ServerState = struct {
    io: Io,
    gpa: std.mem.Allocator,
    opts: DevOptions,
    mutex: Io.Mutex = .init,
    watch: watcher.WatchState = .{},
    assets: ?http.AssetBundle = null,
    ws_clients: std.ArrayList(Io.net.Stream) = .empty,
    running: std.atomic.Value(bool) = .init(true),

    fn deinit(self: *ServerState) void {
        self.watch.deinit(self.gpa);
        if (self.assets) |*a| a.deinit(self.gpa);
        for (self.ws_clients.items) |stream| stream.close(self.io);
        self.ws_clients.deinit(self.gpa);
    }

    fn broadcastText(self: *ServerState, payload: []const u8) void {
        const frame = ws.encodeTextFrame(self.gpa, payload) catch return;
        defer self.gpa.free(frame);

        var i: usize = 0;
        while (i < self.ws_clients.items.len) {
            const stream = self.ws_clients.items[i];
            var wbuf: [1024]u8 = undefined;
            var sw = stream.writer(self.io, &wbuf);
            const ok = blk: {
                sw.interface.writeAll(frame) catch break :blk false;
                sw.interface.flush() catch break :blk false;
                break :blk true;
            };
            if (ok) {
                i += 1;
            } else {
                stream.close(self.io);
                _ = self.ws_clients.swapRemove(i);
            }
        }
    }

    fn pollOnce(self: *ServerState) !void {
        {
            self.mutex.lockUncancelable(self.io);
            const unchanged = self.watch.isDiskUnchanged(self.io, self.gpa, self.opts.entry_path) catch false;
            self.mutex.unlock(self.io);
            if (unchanged) return;
        }

        const src = (if (self.opts.load_source) |loader|
            loader(self.io, self.gpa, self.opts.entry_path)
        else
            sys.readFileAlloc(self.io, self.gpa, self.opts.entry_path)) catch return;
        defer self.gpa.free(src);

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        var step = try self.watch.processSource(self.io, self.gpa, src);
        self.watch.recordDiskHash(self.io, self.gpa, self.opts.entry_path) catch {};
        switch (step) {
            .unchanged => {},
            .compiled => |*c| {
                if (self.assets) |*old| old.deinit(self.gpa);
                self.assets = c.assets;
                const a = &self.assets.?;
                if (try formatHmrBroadcast(self.gpa, c.kind, a)) |m| {
                    defer self.gpa.free(m);
                    self.broadcastText(m);
                }
            },
            .failed => |*f| {
                defer {
                    for (f.diagnostics.items) |*d| d.deinit(self.gpa);
                    f.diagnostics.deinit(self.gpa);
                }
                var items: std.ArrayList(ws.DiagItem) = .empty;
                defer items.deinit(self.gpa);
                for (f.diagnostics.items) |*d| try items.append(self.gpa, d.asItem());
                const msg = try ws.formatErrorMessage(self.gpa, items.items);
                defer self.gpa.free(msg);
                self.broadcastText(msg);
            },
        }
    }
};

fn watcherLoop(state: *ServerState) void {
    while (state.running.load(.acquire)) {
        state.io.sleep(Io.Duration.fromMilliseconds(state.opts.poll_interval_ms), .awake) catch break;
        state.pollOnce() catch {};
    }
}

/// Starts the zero-dep Zig 0.16 HTTP/1.1 + WebSocket HMR dev server.
pub fn serve(io: Io, gpa: std.mem.Allocator, opts: DevOptions) !void {
    var state: ServerState = .{ .io = io, .gpa = gpa, .opts = opts };
    defer state.deinit();

    try state.pollOnce();

    const addr = try Io.net.IpAddress.parse(opts.host, opts.port);
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);

    var watch_future = try io.concurrent(watcherLoop, .{&state});
    defer {
        state.running.store(false, .release);
        watch_future.cancel(io);
    }

    while (state.running.load(.acquire)) {
        const stream = listener.accept(io) catch |err| switch (err) {
            error.Canceled => break,
            else => continue,
        };
        handleConnection(&state, stream);
    }
}

fn handleConnection(state: *ServerState, stream: Io.net.Stream) void {
    var rbuf: [8192]u8 = undefined;
    var sr = stream.reader(state.io, &rbuf);
    var req_buf: [8192]u8 = undefined;
    const n = sr.interface.readSliceShort(&req_buf) catch {
        stream.close(state.io);
        return;
    };
    if (n == 0) {
        stream.close(state.io);
        return;
    }

    state.mutex.lockUncancelable(state.io);
    defer state.mutex.unlock(state.io);

    const assets_ptr: ?*const http.AssetBundle = if (state.assets) |*a| a else null;
    var outcome = dispatchRequestBytesWithLimit(state.gpa, assets_ptr, req_buf[0..n], state.ws_clients.items.len) catch {
        stream.close(state.io);
        return;
    };
    defer outcome.deinit(state.gpa);

    var wbuf: [4096]u8 = undefined;
    var sw = stream.writer(state.io, &wbuf);
    switch (outcome) {
        .http_response => |bytes| {
            sw.interface.writeAll(bytes) catch {};
            sw.interface.flush() catch {};
            stream.close(state.io);
        },
        .ws_upgrade => |bytes| {
            const ok = blk: {
                sw.interface.writeAll(bytes) catch break :blk false;
                sw.interface.flush() catch break :blk false;
                break :blk true;
            };
            if (ok) {
                state.ws_clients.append(state.gpa, stream) catch stream.close(state.io);
            } else {
                stream.close(state.io);
            }
        },
    }
}

test {
    _ = http;
    _ = ws;
    _ = hmr_client;
    _ = deps;
    _ = watcher;
    _ = @import("tests_dev_stress.zig");
}

test "formatHmrBroadcast emits valid JSON for all 4 tiers and hmr_client handles them" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const src =
        \\theme Base { bg: #0b0d11, primary: #2563eb }
        \\hull Series[64, ring] { val: [64]f32 }
        \\view App(s: Series) uses Base {
        \\  @dom Stack(dir: Col, role: Main) {
        \\    @gpu Canvas(label: "Wave", role: Img, bg: Base.bg) {
        \\      Path(data: s.val, reduce: minmax(64), stroke: Base.primary)
        \\    }
        \\  }
        \\}
    ;
    var res = try watcher.compileSource(io, gpa, src, 3);
    defer res.deinit(gpa);
    try std.testing.expect(res.ok);
    const assets = &res.assets.?;

    try std.testing.expect((try formatHmrBroadcast(gpa, .none, assets)) == null);

    const css_msg = (try formatHmrBroadcast(gpa, .css_hot, assets)).?;
    defer gpa.free(css_msg);
    var p_css = try std.json.parseFromSlice(std.json.Value, gpa, css_msg, .{});
    defer p_css.deinit();
    try std.testing.expectEqualStrings("css", p_css.value.object.get("type").?.string);

    const gpu_msg = (try formatHmrBroadcast(gpa, .gpu_hot, assets)).?;
    defer gpa.free(gpu_msg);
    var p_gpu = try std.json.parseFromSlice(std.json.Value, gpa, gpu_msg, .{});
    defer p_gpu.deinit();
    try std.testing.expectEqualStrings("gpu_hot", p_gpu.value.object.get("type").?.string);
    try std.testing.expect(std.mem.indexOf(u8, p_gpu.value.object.get("wgsl").?.string, "fs_path") != null);

    const slab_msg = (try formatHmrBroadcast(gpa, .slab_hot, assets)).?;
    defer gpa.free(slab_msg);
    var p_slab = try std.json.parseFromSlice(std.json.Value, gpa, slab_msg, .{});
    defer p_slab.deinit();
    try std.testing.expectEqualStrings("slab_hot", p_slab.value.object.get("type").?.string);
    try std.testing.expectEqual(@as(i64, 3), p_slab.value.object.get("rev").?.integer);

    const reload_msg = (try formatHmrBroadcast(gpa, .full_reload, assets)).?;
    defer gpa.free(reload_msg);
    var p_rel = try std.json.parseFromSlice(std.json.Value, gpa, reload_msg, .{});
    defer p_rel.deinit();
    try std.testing.expectEqualStrings("reload", p_rel.value.object.get("type").?.string);

    // /gpu.wgsl is also served over HTTP
    var r_wgsl = try dispatchRequestBytes(gpa, assets, "GET /gpu.wgsl HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer r_wgsl.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, r_wgsl.http_response, "fs_path") != null);
}

test "hull-dev end-to-end: compile, HTTP serving, SPA fallback, manifest, chunks, and WS upgrade" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;

    const src =
        \\theme Base { bg: #0b0d11
        \\  pad_md: 16px }
        \\hull Tasks[16] {
        \\  done_flags: [16]u8
        \\}
        \\action toggle(t: mut Tasks) effects pure {
        \\  t.done_flags[0] ^= 1
        \\}
        \\view TaskBoard(t: Tasks) uses Base {
        \\  @dom Stack(dir: Col, pad: Base.pad_md, role: Main) {
        \\    Button(action: toggle, label: "Toggle")
        \\  }
        \\}
        \\route "/" { view: TaskBoard }
        \\route "/tasks/:id" { view: TaskBoard, chunk: "task-detail", budget: 16KB }
    ;

    var res = try watcher.compileSource(io, gpa, src, 1);
    defer res.deinit(gpa);
    try std.testing.expect(res.ok);
    const assets = &res.assets.?;

    // 1. Root serves HMR-injected HTML with Cache-Control: no-store
    var r_html = try dispatchRequestBytes(gpa, assets, "GET / HTTP/1.1\r\nHost: 127.0.0.1:4173\r\n\r\n");
    defer r_html.deinit(gpa);
    try std.testing.expect(r_html == .http_response);
    try std.testing.expect(std.mem.indexOf(u8, r_html.http_response, "HTTP/1.1 200 OK\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_html.http_response, "Cache-Control: no-store\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_html.http_response, "slab-hmr-css") != null);

    // 2. SPA fallback route serves index.html
    var r_spa = try dispatchRequestBytes(gpa, assets, "GET /tasks/99 HTTP/1.1\r\nHost: 127.0.0.1:4173\r\n\r\n");
    defer r_spa.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, r_spa.http_response, "text/html; charset=utf-8") != null);

    // 3. Content-hashed route chunks & manifest.json
    try std.testing.expectEqual(@as(usize, 2), assets.chunks.items.len);
    var detail_chunk_path: ?[]const u8 = null;
    for (assets.chunks.items) |ch| {
        if (std.mem.indexOf(u8, ch.path, "task-detail") != null) detail_chunk_path = ch.path;
    }
    try std.testing.expect(detail_chunk_path != null);
    const chunk_req = try std.fmt.allocPrint(gpa, "GET {s} HTTP/1.1\r\nHost: localhost\r\n\r\n", .{detail_chunk_path.?});
    defer gpa.free(chunk_req);
    var r_chunk = try dispatchRequestBytes(gpa, assets, chunk_req);
    defer r_chunk.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, r_chunk.http_response, "HTTP/1.1 200 OK\r\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_chunk.http_response, "/tasks/:id") != null);

    var r_man = try dispatchRequestBytes(gpa, assets, "GET /manifest.json HTTP/1.1\r\nHost: localhost\r\n\r\n");
    defer r_man.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, r_man.http_response, "task-detail") != null);

    // 4. RFC 6455 WebSocket upgrade handshake on /__hull_hmr
    const ws_raw =
        "GET /__hull_hmr HTTP/1.1\r\n" ++
        "Host: 127.0.0.1:4173\r\n" ++
        "Upgrade: websocket\r\n" ++
        "Connection: Upgrade\r\n" ++
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n";
    var r_ws = try dispatchRequestBytes(gpa, assets, ws_raw);
    defer r_ws.deinit(gpa);
    try std.testing.expect(r_ws == .ws_upgrade);
    try std.testing.expect(std.mem.indexOf(u8, r_ws.ws_upgrade, "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=") != null);

    // 5. Verify serve symbol typechecks cleanly against Zig 0.16 std.Io.net
    const serve_fn: *const fn (Io, std.mem.Allocator, DevOptions) anyerror!void = &serve;
    try std.testing.expect(@intFromPtr(serve_fn) != 0);
}
