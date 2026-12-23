//! Zero-Dep RFC 6455 WebSocket Handshake, Frame Encoder & HMR Message Formatter.
//! Pure cryptographic handshake (`Sha1` + Base64) and unmasked server-to-client framing.

const std = @import("std");

pub const MAGIC_GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

pub const DiagItem = struct {
    code: []const u8,
    file: []const u8 = "",
    line: u32,
    col: u32,
    message: []const u8,
    tip: []const u8,
};

/// Computes the 28-byte Base64 `Sec-WebSocket-Accept` value per RFC 6455 Section 1.3.
pub fn computeAcceptKey(client_key: []const u8, out: *[28]u8) []const u8 {
    const trimmed = std.mem.trim(u8, client_key, " \t\r\n");
    var hasher = std.crypto.hash.Sha1.init(.{});
    hasher.update(trimmed);
    hasher.update(MAGIC_GUID);
    var digest: [std.crypto.hash.Sha1.digest_length]u8 = undefined;
    hasher.final(&digest);
    return std.base64.standard.Encoder.encode(out, &digest);
}

/// Formats an HTTP/1.1 101 Switching Protocols WebSocket upgrade response.
pub fn formatHandshakeResponse(gpa: std.mem.Allocator, client_key: []const u8) ![]u8 {
    var accept_buf: [28]u8 = undefined;
    const accept = computeAcceptKey(client_key, &accept_buf);
    return std.fmt.allocPrint(
        gpa,
        "HTTP/1.1 101 Switching Protocols\r\n" ++
            "Upgrade: websocket\r\n" ++
            "Connection: Upgrade\r\n" ++
            "Sec-WebSocket-Accept: {s}\r\n\r\n",
        .{accept},
    );
}

/// Writes an HTTP/1.1 101 Switching Protocols WebSocket upgrade response to `writer`.
pub fn writeHandshakeResponse(writer: anytype, client_key: []const u8) !void {
    var accept_buf: [28]u8 = undefined;
    const accept = computeAcceptKey(client_key, &accept_buf);
    try writer.print(
        "HTTP/1.1 101 Switching Protocols\r\n" ++
            "Upgrade: websocket\r\n" ++
            "Connection: Upgrade\r\n" ++
            "Sec-WebSocket-Accept: {s}\r\n\r\n",
        .{accept},
    );
}

/// Encodes an unmasked server-to-client RFC 6455 text frame (FIN=1, opcode=0x1).
/// Supports 7-bit (< 126), 16-bit extended (126..65535), and 64-bit extended lengths.
pub fn encodeTextFrame(gpa: std.mem.Allocator, payload: []const u8) ![]u8 {
    return encodeFrame(gpa, 0x81, payload);
}

/// Encodes an unmasked server-to-client RFC 6455 pong frame (FIN=1, opcode=0xA).
pub fn encodePongFrame(gpa: std.mem.Allocator, payload: []const u8) ![]u8 {
    return encodeFrame(gpa, 0x8A, payload);
}

/// Returns a 2-byte server-to-client RFC 6455 close frame (FIN=1, opcode=0x8, len=0).
pub fn encodeCloseFrame() [2]u8 {
    return .{ 0x88, 0x00 };
}

fn encodeFrame(gpa: std.mem.Allocator, first_byte: u8, payload: []const u8) ![]u8 {
    const header_len: usize = if (payload.len < 126) 2 else if (payload.len <= 65535) 4 else 10;
    const out = try gpa.alloc(u8, header_len + payload.len);
    out[0] = first_byte;
    if (payload.len < 126) {
        out[1] = @intCast(payload.len);
    } else if (payload.len <= 65535) {
        out[1] = 126;
        std.mem.writeInt(u16, out[2..4], @intCast(payload.len), .big);
    } else {
        out[1] = 127;
        std.mem.writeInt(u64, out[2..10], @intCast(payload.len), .big);
    }
    @memcpy(out[header_len..], payload);
    return out;
}

/// Writes an unmasked server-to-client RFC 6455 text frame directly to `writer`.
pub fn writeTextFrame(writer: anytype, payload: []const u8) !void {
    if (payload.len < 126) {
        const hdr = [2]u8{ 0x81, @intCast(payload.len) };
        try writer.writeAll(&hdr);
    } else if (payload.len <= 65535) {
        var hdr: [4]u8 = .{ 0x81, 126, 0, 0 };
        std.mem.writeInt(u16, hdr[2..4], @intCast(payload.len), .big);
        try writer.writeAll(&hdr);
    } else {
        var hdr: [10]u8 = .{ 0x81, 127, 0, 0, 0, 0, 0, 0, 0, 0 };
        std.mem.writeInt(u64, hdr[2..10], @intCast(payload.len), .big);
        try writer.writeAll(&hdr);
    }
    try writer.writeAll(payload);
}

pub fn formatCssMessage(gpa: std.mem.Allocator, css: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "{\"type\":\"css\",\"css\":");
    try appendJsonString(gpa, &out, css);
    try out.append(gpa, '}');
    return out.toOwnedSlice(gpa);
}

pub fn formatGpuHotMessage(gpa: std.mem.Allocator, wgsl: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "{\"type\":\"gpu_hot\",\"wgsl\":");
    try appendJsonString(gpa, &out, wgsl);
    try out.append(gpa, '}');
    return out.toOwnedSlice(gpa);
}

pub fn formatSlabHotMessage(gpa: std.mem.Allocator, url: []const u8, rev: u64) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "{\"type\":\"slab_hot\",\"url\":");
    try appendJsonString(gpa, &out, url);
    try out.print(gpa, ",\"rev\":{d}}}", .{rev});
    return out.toOwnedSlice(gpa);
}

pub fn formatSlabSwapMessage(gpa: std.mem.Allocator, url: []const u8, rev: u64) ![]u8 {
    return formatSlabHotMessage(gpa, url, rev);
}

pub fn formatReloadMessage(gpa: std.mem.Allocator) ![]u8 {
    return gpa.dupe(u8, "{\"type\":\"reload\"}");
}

pub fn formatErrorMessage(gpa: std.mem.Allocator, diags: []const DiagItem) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, "{\"type\":\"error\",\"diagnostics\":[");
    for (diags, 0..) |d, i| {
        if (i > 0) try out.append(gpa, ',');
        try out.appendSlice(gpa, "{\"code\":");
        try appendJsonString(gpa, &out, d.code);
        if (d.file.len > 0) {
            try out.appendSlice(gpa, ",\"file\":");
            try appendJsonString(gpa, &out, d.file);
        }
        try out.print(gpa, ",\"line\":{d},\"col\":{d},\"message\":", .{ d.line, d.col });
        try appendJsonString(gpa, &out, d.message);
        try out.appendSlice(gpa, ",\"tip\":");
        try appendJsonString(gpa, &out, d.tip);
        try out.append(gpa, '}');
    }
    try out.appendSlice(gpa, "]}");
    return out.toOwnedSlice(gpa);
}

fn appendJsonString(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(gpa, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            else => if (c < 0x20) {
                try out.print(gpa, "\\u{x:0>4}", .{c});
            } else {
                try out.append(gpa, c);
            },
        }
    }
    try out.append(gpa, '"');
}

test "RFC 6455 Section 1.3 official Sec-WebSocket-Accept test vector" {
    var accept_buf: [28]u8 = undefined;
    const accept = computeAcceptKey("dGhlIHNhbXBsZSBub25jZQ==", &accept_buf);
    try std.testing.expectEqualStrings("s3pPLMBiTxaQ9kYGzzhZRbK+xOo=", accept);

    const gpa = std.testing.allocator;
    const resp = try formatHandshakeResponse(gpa, "dGhlIHNhbXBsZSBub25jZQ==");
    defer gpa.free(resp);
    try std.testing.expect(std.mem.startsWith(u8, resp, "HTTP/1.1 101 Switching Protocols\r\n"));
    try std.testing.expect(std.mem.indexOf(u8, resp, "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n") != null);
}

test "encodeTextFrame handles short (<126) and 16-bit extended (126..65535) payloads" {
    const gpa = std.testing.allocator;

    // Short frame
    const short_payload = "{\"type\":\"reload\"}";
    const short_frame = try encodeTextFrame(gpa, short_payload);
    defer gpa.free(short_frame);
    try std.testing.expectEqual(@as(u8, 0x81), short_frame[0]);
    try std.testing.expectEqual(@as(u8, @intCast(short_payload.len)), short_frame[1]);
    try std.testing.expectEqualStrings(short_payload, short_frame[2..]);

    // 16-bit extended frame (300 bytes)
    const med_payload = try gpa.alloc(u8, 300);
    defer gpa.free(med_payload);
    @memset(med_payload, 'a');
    const med_frame = try encodeTextFrame(gpa, med_payload);
    defer gpa.free(med_frame);
    try std.testing.expectEqual(@as(u8, 0x81), med_frame[0]);
    try std.testing.expectEqual(@as(u8, 126), med_frame[1]);
    try std.testing.expectEqual(@as(u16, 300), std.mem.readInt(u16, med_frame[2..4], .big));
    try std.testing.expectEqualStrings(med_payload, med_frame[4..]);
}

test "HMR JSON message formatters produce valid parseable JSON" {
    const gpa = std.testing.allocator;

    const css_msg = try formatCssMessage(gpa, ":root{--bg:\"#000\";}\n");
    defer gpa.free(css_msg);
    var p1 = try std.json.parseFromSlice(std.json.Value, gpa, css_msg, .{});
    defer p1.deinit();
    try std.testing.expectEqualStrings("css", p1.value.object.get("type").?.string);

    const gpu_msg = try formatGpuHotMessage(gpa, "@fragment fn fs_path() {}\n");
    defer gpa.free(gpu_msg);
    var p_gpu = try std.json.parseFromSlice(std.json.Value, gpa, gpu_msg, .{});
    defer p_gpu.deinit();
    try std.testing.expectEqualStrings("gpu_hot", p_gpu.value.object.get("type").?.string);
    try std.testing.expect(std.mem.indexOf(u8, p_gpu.value.object.get("wgsl").?.string, "fs_path") != null);

    const swap_msg = try formatSlabHotMessage(gpa, "/app.js", 7);
    defer gpa.free(swap_msg);
    var p2 = try std.json.parseFromSlice(std.json.Value, gpa, swap_msg, .{});
    defer p2.deinit();
    try std.testing.expectEqualStrings("slab_hot", p2.value.object.get("type").?.string);
    try std.testing.expectEqual(@as(i64, 7), p2.value.object.get("rev").?.integer);

    const err_msg = try formatErrorMessage(gpa, &.{.{
        .code = "E_UNIT_MISMATCH",
        .line = 12,
        .col = 5,
        .message = "cannot add Px and Ms",
        .tip = "convert units explicitly",
    }});
    defer gpa.free(err_msg);
    var p3 = try std.json.parseFromSlice(std.json.Value, gpa, err_msg, .{});
    defer p3.deinit();
    try std.testing.expectEqualStrings("error", p3.value.object.get("type").?.string);
    try std.testing.expectEqual(@as(usize, 1), p3.value.object.get("diagnostics").?.array.items.len);
}
