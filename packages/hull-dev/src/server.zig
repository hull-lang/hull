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
                if (try root.formatHmrBroadcast(self.gpa, c.kind, a)) |m| {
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
