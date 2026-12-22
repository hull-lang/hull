//! Memory tests for the `hull-lsp` server: the document store shrinks on close, and
//! each allocation failure frees all that the request allocated before it.

const std = @import("std");
const root = @import("root.zig");

const URI = "file:///ws/a.hull";
const DOC = "{\"textDocument\":{\"uri\":\"" ++ URI ++ "\"";
const DID_CLOSE = "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didClose\",\"params\":" ++ DOC ++ "}}}";
const CODE_ACTION = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"textDocument/codeAction\",\"params\":" ++ DOC ++
    "},\"range\":{\"start\":{\"line\":0,\"character\":0},\"end\":{\"line\":99,\"character\":0}}}}";

fn didOpen(comptime source: []const u8) []const u8 {
    return "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":" ++ DOC ++ ",\"text\":\"" ++ source ++ "\"}}}";
}

fn send(srv: *root.Server, gpa: std.mem.Allocator, msg: []const u8) !void {
    if (try srv.handleMessage(gpa, msg)) |resp| gpa.free(resp);
}

fn openAndFix(gpa: std.mem.Allocator, open_msg: []const u8) !void {
    var srv: root.Server = .{};
    defer srv.deinit(gpa);
    try send(&srv, gpa, open_msg);
    try send(&srv, gpa, CODE_ACTION);
}

test "didClose releases the document" {
    const gpa = std.testing.allocator;
    var srv: root.Server = .{};
    defer srv.deinit(gpa);
    try send(&srv, gpa, didOpen("hull S { x: u32 }"));
    try std.testing.expectEqual(@as(usize, 1), srv.docs.count());
    try send(&srv, gpa, DID_CLOSE);
    try std.testing.expectEqual(@as(usize, 0), srv.docs.count());
    try send(&srv, gpa, DID_CLOSE);
}

test "didOpen and codeAction free documents and quick fixes on each allocation failure" {
    const cases = [_][]const u8{
        didOpen("view V() { @dom Stack(role: Main) { Link(href: \\\"#\\\", label: \\\"A\\\") } }"),
        didOpen("view V() { @dom Stack(role: Main) { Link(label: \\\"A\\\") } }"),
        didOpen("view V() { @dom Stack(role: Main) { Button(label: \\\"A\\\") } }"),
        didOpen("view V() { @dom Stack(role: Main) { Button(disabled: false, label: \\\"A\\\") } }"),
        didOpen("style C { w: 480px }\\nview V() { @dom Stack(role: Main, style: C) {} }"),
    };
    for (cases) |open_msg| {
        try std.testing.checkAllAllocationFailures(std.testing.allocator, openAndFix, .{open_msg});
    }
}
