//! Dev server connection loop: one accept loop, one watcher task, and one task per
//! connection. Each connection task owns its socket and is the only code that closes it.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const root = @import("root.zig");
const http = @import("http.zig");
const watcher = @import("watcher.zig");
const ws = @import("ws.zig");

const ServerState = struct {
    io: Io,
    gpa: std.mem.Allocator,
    opts: root.DevOptions,
    mutex: Io.Mutex = .init,
    watch: watcher.WatchState = .{},
    last_failed: bool = false,
    last_load_err_hash: ?[32]u8 = null,
    assets: ?http.AssetBundle = null,
    ws_clients: std.ArrayList(Io.net.Stream) = .empty,
    running: std.atomic.Value(bool) = .init(true),

    fn deinit(self: *ServerState) void {
        self.watch.deinit(self.gpa);
        if (self.assets) |*a| a.deinit(self.gpa);
        self.ws_clients.deinit(self.gpa);
    }

    fn broadcastText(self: *ServerState, payload: []const u8) void {
        const frame = ws.encodeTextFrame(self.gpa, payload) catch return;
        defer self.gpa.free(frame);

        for (self.ws_clients.items) |stream| {
            var wbuf: [1024]u8 = undefined;
            var sw = stream.writer(self.io, &wbuf);
            const sent = blk: {
                sw.interface.writeAll(frame) catch break :blk false;
                sw.interface.flush() catch break :blk false;
                break :blk true;
            };
            // The connection task owns the descriptor. A shutdown wakes its read,
            // and the task then drops and closes the stream.
            if (!sent) stream.shutdown(self.io, .both) catch {};
        }
    }

    fn dropClient(self: *ServerState, stream: Io.net.Stream) void {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        for (self.ws_clients.items, 0..) |s, i| {
            if (s.socket.handle != stream.socket.handle) continue;
            _ = self.ws_clients.swapRemove(i);
            return;
        }
    }

    /// Builds the response under the lock. A WebSocket client is upgraded and registered
    /// in the same critical section, so the client cap holds and no broadcast comes
    /// before the handshake.
    fn dispatch(self: *ServerState, stream: Io.net.Stream, head: []const u8) !root.DispatchOutcome {
        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);

        const assets: ?*const http.AssetBundle = if (self.assets) |*a| a else null;
        var outcome = try root.dispatchRequestBytesWithLimit(self.gpa, assets, head, self.ws_clients.items.len);
        errdefer outcome.deinit(self.gpa);
        switch (outcome) {
            .http_response => {},
            .ws_upgrade => |bytes| {
                try self.ws_clients.ensureUnusedCapacity(self.gpa, 1);
                try writeAll(self.io, stream, bytes);
                self.ws_clients.appendAssumeCapacity(stream);
            },
        }
        return outcome;
    }

    fn reportLoadError(self: *ServerState, diag: *const root.LoadDiag, err: anyerror) void {
        const code = diag.code orelse "E_MODULE_LOAD";
        const file = diag.file orelse self.opts.entry_path;
        const line: u32 = if (diag.line == 0) 1 else diag.line;
        const col: u32 = if (diag.col == 0) 1 else diag.col;
        const msg = diag.message orelse @errorName(err);
        const tip = diag.tip orelse "Fix the module import, syntax, or `.config.hull` error.";

        var h = std.crypto.hash.Blake3.init(.{});
        for ([_][]const u8{ code, file, msg, tip }) |part| {
            h.update(part);
            h.update(&.{0});
        }
        h.update(std.mem.asBytes(&line));
        h.update(std.mem.asBytes(&col));
        var digest: [32]u8 = undefined;
        h.final(&digest);

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.last_load_err_hash) |prev| if (std.mem.eql(u8, &prev, &digest)) return;
        self.last_load_err_hash = digest;
        self.last_failed = true;

        var err_buf: [1024]u8 = undefined;
        var ew: Io.File.Writer = .initStreaming(.stderr(), self.io, &err_buf);
        ew.interface.print("error[{s}] {s}:{d}:{d}: {s}\n  tip: {s}\n", .{ code, file, line, col, msg, tip }) catch {};
        ew.interface.flush() catch {};
        const payload = ws.formatErrorMessage(self.gpa, &.{.{
            .code = code,
            .file = file,
            .line = line,
            .col = col,
            .message = msg,
            .tip = tip,
        }}) catch return;
        defer self.gpa.free(payload);
        self.broadcastText(payload);
    }

    fn pollOnce(self: *ServerState) !void {
        {
            self.mutex.lockUncancelable(self.io);
            const unchanged = self.last_load_err_hash == null and (self.watch.isDiskUnchanged(self.io, self.gpa, self.opts.entry_path) catch false);
            self.mutex.unlock(self.io);
            if (unchanged) return;
        }

        var load_diag: root.LoadDiag = .{};
        defer load_diag.deinit(self.gpa);
        const src = (if (self.opts.load_source_diag) |loader|
            loader(self.io, self.gpa, self.opts.entry_path, &load_diag)
        else if (self.opts.load_source) |loader|
            loader(self.io, self.gpa, self.opts.entry_path)
        else
            sys.readFileAlloc(self.io, self.gpa, self.opts.entry_path)) catch |err| {
            self.reportLoadError(&load_diag, err);
            return;
        };
        defer self.gpa.free(src);

        const vopts: @import("hull_verify").VerifyOptions = if (self.opts.load_verify_options) |fn_opts|
            fn_opts(self.io, self.gpa, self.opts.entry_path) catch .{}
        else
            .{};

        self.mutex.lockUncancelable(self.io);
        defer self.mutex.unlock(self.io);
        if (self.last_load_err_hash != null) {
            self.last_load_err_hash = null;
            self.watch.invalidateSourceCache();
        }

        var step = try self.watch.processSourceWithOptions(self.io, self.gpa, src, vopts);
        self.watch.recordDiskHash(self.io, self.gpa, self.opts.entry_path) catch {};
        switch (step) {
            .unchanged => {},
            .compiled => |*c| {
                defer {
                    for (c.warnings.items) |*w| w.deinit(self.gpa);
                    c.warnings.deinit(self.gpa);
                }
                if (c.warnings.items.len > 0) {
                    var err_buf: [1024]u8 = undefined;
                    var ew: Io.File.Writer = .initStreaming(.stderr(), self.io, &err_buf);
                    for (c.warnings.items) |*w| {
                        const loc = watcher.mapLinkedLine(src, self.opts.entry_path, w.line);
                        ew.interface.print("warning[{s}] {s}:{d}:{d}: {s}\n  tip: {s}\n", .{ w.code, loc.file, loc.line, w.col, w.message, w.tip }) catch {};
                    }
                    ew.interface.flush() catch {};
                }
                if (self.assets) |*old| old.deinit(self.gpa);
                self.assets = c.assets;
                const a = &self.assets.?;
                const effective_kind: watcher.UpdateKind = if (self.last_failed and c.kind == .none) .css_hot else c.kind;
                self.last_failed = false;
                if (try root.formatHmrBroadcast(self.gpa, effective_kind, a)) |m| {
                    defer self.gpa.free(m);
                    self.broadcastText(m);
                }
            },
            .failed => |*f| {
                self.last_failed = true;
                defer {
                    for (f.diagnostics.items) |*d| d.deinit(self.gpa);
                    f.diagnostics.deinit(self.gpa);
                }
                var err_buf: [1024]u8 = undefined;
                var ew: Io.File.Writer = .initStreaming(.stderr(), self.io, &err_buf);
                var items: std.ArrayList(ws.DiagItem) = .empty;
                defer items.deinit(self.gpa);
                for (f.diagnostics.items) |*d| {
                    const loc = watcher.mapLinkedLine(src, self.opts.entry_path, d.line);
                    ew.interface.print("error[{s}] {s}:{d}:{d}: {s}\n  tip: {s}\n", .{ d.code, loc.file, loc.line, d.col, d.message, d.tip }) catch {};
                    try items.append(self.gpa, .{
                        .code = d.code,
                        .file = loc.file,
                        .line = loc.line,
                        .col = d.col,
                        .message = d.message,
                        .tip = d.tip,
                    });
                }
                ew.interface.flush() catch {};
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
pub fn serve(io: Io, gpa: std.mem.Allocator, opts: root.DevOptions) !void {
    const addr = try Io.net.IpAddress.parse(opts.host, opts.port);
    var listener = try addr.listen(io, .{ .reuse_address = true });
    defer listener.deinit(io);
    return serveListener(io, gpa, opts, &listener);
}

/// Serves `listener` until the task is canceled or `accept` fails.
pub fn serveListener(io: Io, gpa: std.mem.Allocator, opts: root.DevOptions, listener: *Io.net.Server) !void {
    var state: ServerState = .{ .io = io, .gpa = gpa, .opts = opts };
    defer state.deinit();

    try state.pollOnce();

    var watch_future = try io.concurrent(watcherLoop, .{&state});
    defer {
        state.running.store(false, .release);
        watch_future.cancel(io);
    }

    var connections: Io.Group = .init;
    defer connections.cancel(io);

    while (true) {
        const stream = listener.accept(io) catch |err| switch (err) {
            error.Canceled => return,
            // These errors belong to one incoming connection. The listener is still good.
            error.ConnectionAborted, error.ProtocolFailure, error.BlockedByFirewall => continue,
            else => return err,
        };
        connections.concurrent(io, handleConnection, .{ &state, stream }) catch |err| {
            stream.close(io);
            return err;
        };
    }
}

fn handleConnection(state: *ServerState, stream: Io.net.Stream) void {
    defer stream.close(state.io);

    var rbuf: [8192]u8 = undefined;
    var sr = stream.reader(state.io, &rbuf);
    const head = readRequestHead(&sr.interface) catch return;
    if (head.len == 0) return;

    var outcome = state.dispatch(stream, head) catch return;
    defer outcome.deinit(state.gpa);

    switch (outcome) {
        .http_response => |bytes| writeAll(state.io, stream, bytes) catch return,
        .ws_upgrade => {
            defer state.dropClient(stream);
            sr.interface.toss(head.len);
            discardClientFrames(&sr.interface);
        },
    }
}

fn writeAll(io: Io, stream: Io.net.Stream, bytes: []const u8) !void {
    var wbuf: [4096]u8 = undefined;
    var sw = stream.writer(io, &wbuf);
    try sw.interface.writeAll(bytes);
    try sw.interface.flush();
}

/// Returns the buffered request head. The head ends at the blank line, at the end
/// of the stream, or when the buffer is full.
fn readRequestHead(r: *Io.Reader) Io.Reader.Error![]const u8 {
    while (true) {
        const got = r.buffered();
        if (std.mem.indexOf(u8, got, "\r\n\r\n")) |end| return got[0 .. end + 4];
        if (got.len == r.buffer.len) return got;
        r.fillMore() catch |err| switch (err) {
            error.EndOfStream => return r.buffered(),
            error.ReadFailed => return err,
        };
    }
}

/// The HMR protocol has no client messages. Read frames only to detect the close.
fn discardClientFrames(r: *Io.Reader) void {
    while (true) {
        const hdr = r.takeArray(2) catch return;
        if (hdr[0] & 0x0f == 0x8) return;
        const mask_len: u64 = if (hdr[1] & 0x80 != 0) 4 else 0;
        const payload_len: u64 = switch (hdr[1] & 0x7f) {
            126 => r.takeInt(u16, .big) catch return,
            127 => r.takeInt(u64, .big) catch return,
            else => |short| short,
        };
        r.discardAll64(payload_len +| mask_len) catch return;
    }
}
