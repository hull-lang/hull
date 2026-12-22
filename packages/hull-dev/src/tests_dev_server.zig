//! Socket-level tests: the real accept loop on an ephemeral loopback port.

const std = @import("std");
const Io = std.Io;
const root = @import("root.zig");
const server = @import("server.zig");

fn staticSource(_: Io, gpa: std.mem.Allocator, _: []const u8) anyerror![]u8 {
    return gpa.dupe(u8,
        \\hull Counter { value: u32 }
        \\view App(c: Counter) {
        \\  @dom Stack(dir: Col, role: Main, label: "App") { Text("hi") }
        \\}
    );
}

const Harness = struct {
    listener: Io.net.Server,
    task: Io.Future(anyerror!void) = undefined,

    fn start(h: *Harness) !void {
        const io = std.testing.io;
        const addr = try Io.net.IpAddress.parse("127.0.0.1", 0);
        h.* = .{ .listener = try addr.listen(io, .{}) };
        errdefer h.listener.deinit(io);
        const opts: root.DevOptions = .{ .entry_path = "static.hull", .load_source = staticSource };
        h.task = try io.concurrent(serveAny, .{ opts, &h.listener });
    }

    fn serveAny(opts: root.DevOptions, listener: *Io.net.Server) anyerror!void {
        return server.serveListener(std.testing.io, std.testing.allocator, opts, listener);
    }

    fn stop(h: *Harness) !void {
        const res = h.task.cancel(std.testing.io);
        h.listener.deinit(std.testing.io);
        try res;
    }

    fn connect(h: *Harness) !Io.net.Stream {
        return h.listener.socket.address.connect(std.testing.io, .{ .mode = .stream });
    }
};

fn send(stream: Io.net.Stream, bytes: []const u8) !void {
    var wbuf: [512]u8 = undefined;
    var sw = stream.writer(std.testing.io, &wbuf);
    try sw.interface.writeAll(bytes);
    try sw.interface.flush();
}

const UPGRADE = "GET /__hull_hmr HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\n" ++
    "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n";

test "dev server answers a client that keeps its socket open, while another client is idle" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    var h: Harness = undefined;
    try h.start();

    const idle = try h.connect();
    const client = try h.connect();
    try send(client, "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n");
    var rbuf: [1024]u8 = undefined;
    var sr = client.reader(io, &rbuf);
    const resp = try sr.interface.allocRemaining(gpa, .unlimited);
    defer gpa.free(resp);

    client.close(io);
    idle.close(io);
    try h.stop();
    try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 200 OK\r\n"));
}

test "dev server releases closed WebSocket clients, so the client cap counts live tabs only" {
    const io = std.testing.io;
    var h: Harness = undefined;
    try h.start();

    var refused: usize = 0;
    for (0..root.MAX_WS_CLIENTS + 8) |_| {
        const tab = try h.connect();
        defer tab.close(io);
        // One masked text frame, then a masked close frame, in the same write as the upgrade.
        try send(tab, UPGRADE ++ "\x81\x82\x00\x00\x00\x00hi" ++ "\x88\x80\x00\x00\x00\x00");
        var rbuf: [1024]u8 = undefined;
        var sr = tab.reader(io, &rbuf);
        // End of stream proves that the server closed its side.
        const resp = try sr.interface.allocRemaining(std.testing.allocator, .unlimited);
        defer std.testing.allocator.free(resp);
        if (!std.mem.startsWith(u8, resp, "HTTP/1.1 101 ")) refused += 1;
    }
    try h.stop();
    try std.testing.expectEqual(@as(usize, 0), refused);
}
