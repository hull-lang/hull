//! Strict JSON-RPC 2.0 Content-Length framing for `hull-lsp`.
//! Enforces DoS bounds on Content-Length (16 MiB), header line length (8 KiB),
//! header count (64), and rejects duplicate/malformed Content-Length headers.

const std = @import("std");

pub const MAX_CONTENT_LENGTH: usize = 16 * 1024 * 1024;
pub const MAX_HEADER_LINE_BYTES: usize = 8 * 1024;
pub const MAX_HEADER_LINES: usize = 64;

pub const FramingError = error{
    MessageTooLarge,
    InvalidContentLength,
    MissingContentLength,
    DuplicateContentLength,
    HeaderTooLong,
    TooManyHeaders,
    InvalidHeader,
    UnexpectedEof,
};

pub fn sendLspMessage(stdout: anytype, body: []const u8) !void {
    try stdout.print("Content-Length: {d}\r\n\r\n{s}", .{ body.len, body });
    try stdout.flush();
}

/// Reads one Content-Length-framed JSON-RPC 2.0 message.
/// Returns `null` only on clean EOF before any header bytes are read.
pub fn readLspMessage(gpa: std.mem.Allocator, stdin: anytype) (FramingError || std.mem.Allocator.Error)!?[]u8 {
    var content_len: ?usize = null;
    var header_count: usize = 0;
    var any_byte_read = false;

    var header_line: std.ArrayList(u8) = .empty;
    defer header_line.deinit(gpa);

    while (true) {
        header_line.clearRetainingCapacity();
        var saw_cr = false;
        while (true) {
            const b = stdin.takeByte() catch {
                if (!any_byte_read) return null;
                return error.UnexpectedEof;
            };
            any_byte_read = true;
            if (b == 0) return error.InvalidHeader;
            if (b == '\n') break;
            if (b == '\r') {
                if (saw_cr) return error.InvalidHeader;
                saw_cr = true;
                continue;
            }
            if (saw_cr) return error.InvalidHeader;
            if (header_line.items.len >= MAX_HEADER_LINE_BYTES) return error.HeaderTooLong;
            try header_line.append(gpa, b);
        }

        if (header_line.items.len == 0) break;

        header_count += 1;
        if (header_count > MAX_HEADER_LINES) return error.TooManyHeaders;

        const colon = std.mem.indexOfScalar(u8, header_line.items, ':') orelse return error.InvalidHeader;
        const name = std.mem.trim(u8, header_line.items[0..colon], " \t");
        if (name.len == 0) return error.InvalidHeader;
        const val = std.mem.trim(u8, header_line.items[colon + 1 ..], " \t");

        if (std.ascii.eqlIgnoreCase(name, "content-length")) {
            if (content_len != null) return error.DuplicateContentLength;
            content_len = try parseContentLength(val);
        }
    }

    const len = content_len orelse return error.MissingContentLength;
    if (len == 0) return error.InvalidContentLength;
    if (len > MAX_CONTENT_LENGTH) return error.MessageTooLarge;

    const body = try gpa.alloc(u8, len);
    errdefer gpa.free(body);
    stdin.readSliceAll(body) catch return error.UnexpectedEof;
    return body;
}

fn parseContentLength(val: []const u8) FramingError!usize {
    if (val.len == 0) return error.InvalidContentLength;
    for (val) |c| {
        if (c < '0' or c > '9') return error.InvalidContentLength;
    }
    const parsed = std.fmt.parseInt(usize, val, 10) catch |err| switch (err) {
        error.Overflow => return error.MessageTooLarge,
        error.InvalidCharacter => return error.InvalidContentLength,
    };
    if (parsed == 0) return error.InvalidContentLength;
    if (parsed > MAX_CONTENT_LENGTH) return error.MessageTooLarge;
    return parsed;
}
