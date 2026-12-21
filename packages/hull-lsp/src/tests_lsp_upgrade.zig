//! Unit tests for `hull-lsp` upgrades:
//! - Strict JSON-RPC framing & 16 MiB Content-Length DoS cap
//! - URI traversal rejection & RFC 8259 control-char JSON escaping
//! - `E_A11Y_CONTRAST` quick-fix code actions (direct, synthesized `fix == null`, and `context.diagnostics`)
//! - Hover WCAG contrast & resolved theme token / `#rrggbb` hex literal preview

const std = @import("std");
const syntax = @import("hull_syntax");
const verify_mod = @import("hull_verify");
const root = @import("root.zig");
const features = @import("lsp_features.zig");
const framing = @import("lsp_framing.zig");
const a11y_color = @import("lsp_a11y_color.zig");

const SliceReader = struct {
    data: []const u8,
    pos: usize = 0,

    pub fn takeByte(self: *SliceReader) error{EndOfStream}!u8 {
        if (self.pos >= self.data.len) return error.EndOfStream;
        const b = self.data[self.pos];
        self.pos += 1;
        return b;
    }

    pub fn readSliceAll(self: *SliceReader, dest: []u8) error{EndOfStream}!void {
        if (self.pos + dest.len > self.data.len) return error.EndOfStream;
        @memcpy(dest, self.data[self.pos .. self.pos + dest.len]);
        self.pos += dest.len;
    }
};

const ListWriter = struct {
    gpa: std.mem.Allocator,
    buf: std.ArrayList(u8) = .empty,

    pub fn deinit(self: *ListWriter) void {
        self.buf.deinit(self.gpa);
    }

    pub fn print(self: *ListWriter, comptime fmt: []const u8, args: anytype) !void {
        try self.buf.print(self.gpa, fmt, args);
    }

    pub fn flush(_: *ListWriter) !void {}
};

fn sendDocSync(srv: *root.Server, gpa: std.mem.Allocator, uri: []const u8, text: []const u8, is_open: bool) ![]u8 {
    var req: std.ArrayList(u8) = .empty;
    defer req.deinit(gpa);
    if (is_open) {
        try req.appendSlice(gpa, "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{\"textDocument\":{\"uri\":");
        try features.appendJsonEscaped(gpa, &req, uri);
        try req.appendSlice(gpa, ",\"text\":");
        try features.appendJsonEscaped(gpa, &req, text);
        try req.appendSlice(gpa, "}}}");
    } else {
        try req.appendSlice(gpa, "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didChange\",\"params\":{\"textDocument\":{\"uri\":");
        try features.appendJsonEscaped(gpa, &req, uri);
        try req.appendSlice(gpa, "},\"contentChanges\":[{\"text\":");
        try features.appendJsonEscaped(gpa, &req, text);
        try req.appendSlice(gpa, "}]}}");
    }
    return (try srv.handleMessage(gpa, req.items)).?;
}

fn sendHover(srv: *root.Server, gpa: std.mem.Allocator, id: u32, uri: []const u8, line: u32, ch: u32) ![]u8 {
    const req = try std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"textDocument/hover\",\"params\":{{\"textDocument\":{{\"uri\":\"{s}\"}},\"position\":{{\"line\":{d},\"character\":{d}}}}}}}", .{ id, uri, line, ch });
    defer gpa.free(req);
    const resp = (try srv.handleMessage(gpa, req)).?;
    defer gpa.free(resp);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, resp, .{});
    defer parsed.deinit();
    return try gpa.dupe(u8, parsed.value.object.get("result").?.object.get("contents").?.object.get("value").?.string);
}

fn applyFirstEdit(gpa: std.mem.Allocator, src: []const u8, uri: []const u8, act: std.json.ObjectMap) ![]u8 {
    const ed = act.get("edit").?.object.get("changes").?.object.get(uri).?.array.items[0].object;
    const st, const en = .{ ed.get("range").?.object.get("start").?.object, ed.get("range").?.object.get("end").?.object };
    const bs = features.lineColToByte(src, @intCast(st.get("line").?.integer), @intCast(st.get("character").?.integer));
    const be = features.lineColToByte(src, @intCast(en.get("line").?.integer), @intCast(en.get("character").?.integer));
    return std.mem.concat(gpa, u8, &.{ src[0..bs], ed.get("newText").?.string, src[be..] });
}

test "lsp_framing: valid round-trip, 16 MiB Content-Length DoS cap, and strict header validation" {
    const gpa = std.testing.allocator;

    // 1. Valid send + read round-trip
    var lw: ListWriter = .{ .gpa = gpa };
    defer lw.deinit();
    const payload = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"shutdown\"}";
    try framing.sendLspMessage(&lw, payload);
    var r_ok: SliceReader = .{ .data = lw.buf.items };
    const got = (try framing.readLspMessage(gpa, &r_ok)).?;
    defer gpa.free(got);
    try std.testing.expectEqualStrings(payload, got);
    try std.testing.expectEqual(@as(?[]u8, null), try framing.readLspMessage(gpa, &r_ok));

    // 2. Case-insensitive Content-Length + extra Content-Type header
    var r_ci: SliceReader = .{ .data = "Content-Type: application/vscode-jsonrpc; charset=utf-8\r\ncontent-length: 2\r\n\r\n{}" };
    const got_ci = (try framing.readLspMessage(gpa, &r_ci)).?;
    defer gpa.free(got_ci);
    try std.testing.expectEqualStrings("{}", got_ci);

    // 3. Content-Length DoS cap: MAX_CONTENT_LENGTH + 1 rejected without allocating
    const over_cap = try std.fmt.allocPrint(gpa, "Content-Length: {d}\r\n\r\n", .{framing.MAX_CONTENT_LENGTH + 1});
    defer gpa.free(over_cap);
    var r_over: SliceReader = .{ .data = over_cap };
    try std.testing.expectError(error.MessageTooLarge, framing.readLspMessage(gpa, &r_over));

    // 4. Integer overflow Content-Length -> MessageTooLarge
    var r_ovf: SliceReader = .{ .data = "Content-Length: 99999999999999999999999999999\r\n\r\n" };
    try std.testing.expectError(error.MessageTooLarge, framing.readLspMessage(gpa, &r_ovf));

    // 5. Invalid Content-Length values (0, negative, non-numeric, empty)
    for ([_][]const u8{
        "Content-Length: 0\r\n\r\n",
        "Content-Length: -5\r\n\r\n",
        "Content-Length: 12abc\r\n\r\n",
        "Content-Length: \r\n\r\n",
    }) |raw| {
        var r: SliceReader = .{ .data = raw };
        try std.testing.expectError(error.InvalidContentLength, framing.readLspMessage(gpa, &r));
    }

    // 6. Duplicate Content-Length smuggling rejected
    var r_dup: SliceReader = .{ .data = "Content-Length: 2\r\nContent-Length: 4\r\n\r\n{}" };
    try std.testing.expectError(error.DuplicateContentLength, framing.readLspMessage(gpa, &r_dup));

    // 7. Missing Content-Length rejected
    var r_miss: SliceReader = .{ .data = "Content-Type: text/plain\r\n\r\n{}" };
    try std.testing.expectError(error.MissingContentLength, framing.readLspMessage(gpa, &r_miss));

    // 8. Oversized header line (> 8 KiB) rejected
    const long_hdr = try gpa.alloc(u8, framing.MAX_HEADER_LINE_BYTES + 16);
    defer gpa.free(long_hdr);
    @memset(long_hdr, 'A');
    var r_long: SliceReader = .{ .data = long_hdr };
    try std.testing.expectError(error.HeaderTooLong, framing.readLspMessage(gpa, &r_long));

    // 9. Too many headers (> 64) rejected
    var many: std.ArrayList(u8) = .empty;
    defer many.deinit(gpa);
    for (0..framing.MAX_HEADER_LINES + 2) |_| try many.appendSlice(gpa, "X-Pad: 1\r\n");
    try many.appendSlice(gpa, "\r\n");
    var r_many: SliceReader = .{ .data = many.items };
    try std.testing.expectError(error.TooManyHeaders, framing.readLspMessage(gpa, &r_many));

    // 10. Malformed headers (missing colon, NUL byte, lone CR) & truncated body
    for ([_][]const u8{
        "GarbageHeaderWithoutColon\r\n\r\n",
        "Content-Length: 2\x00\r\n\r\n{}",
        "Content-Length: 2\rX\n\r\n{}",
    }) |bad| {
        var r: SliceReader = .{ .data = bad };
        try std.testing.expectError(error.InvalidHeader, framing.readLspMessage(gpa, &r));
    }
    var r_eof: SliceReader = .{ .data = "Content-Length: 10\r\n\r\n{}" };
    try std.testing.expectError(error.UnexpectedEof, framing.readLspMessage(gpa, &r_eof));
}

test "lsp security: URI traversal blocked in definition & RFC 8259 control chars escaped in JSON" {
    const gpa = std.testing.allocator;
    var srv: root.Server = .{};
    defer srv.deinit(gpa);

    const uri = "file:///ws/app/main.hull";
    for ([_][]const u8{
        "use \"../../etc/passwd\"\n",
        "use \"/etc/passwd\"\n",
        "use \"./%2e%2e/secret\"\n",
        "use \"foo\\\\bar\"\n",
    }) |bad_src| {
        const d = try sendDocSync(&srv, gpa, uri, bad_src, true);
        defer gpa.free(d);
        const req = "{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"textDocument/definition\",\"params\":{\"textDocument\":{\"uri\":\"" ++ uri ++ "\"},\"position\":{\"line\":0,\"character\":6}}}";
        const resp = (try srv.handleMessage(gpa, req)).?;
        defer gpa.free(resp);
        var p = try std.json.parseFromSlice(std.json.Value, gpa, resp, .{});
        defer p.deinit();
        try std.testing.expect(p.value.object.get("result").? == .null);
    }

    var esc: std.ArrayList(u8) = .empty;
    defer esc.deinit(gpa);
    try features.appendJsonEscaped(gpa, &esc, "a\x00b\x08c\x1bd");
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, esc.items, .{});
    defer parsed.deinit();
    try std.testing.expectEqualStrings("a\x00b\x08c\x1bd", parsed.value.string);
}

test "E_A11Y_CONTRAST quick-fix: light/dark live clear, dedup, fix==null synthesis, and context.diagnostics" {
    const gpa = std.testing.allocator;
    var srv: root.Server = .{};
    defer srv.deinit(gpa);
    const uri = "file:///ws/app/theme.hull";

    // 1. Light + dark contrast failure + surface dedup (fg fails against both bg & surface -> single quickfix for fg!)
    const src_multi =
        \\theme Bad {
        \\  bg: #ffffff
        \\  surface: #f4f4f5
        \\  fg: #a1a1aa
        \\  dark {
        \\    destructive: #ef4444
        \\    destructive_fg: #fafafa
        \\  }
        \\}
        \\
    ;
    const d1 = try sendDocSync(&srv, gpa, uri, src_multi, true);
    defer gpa.free(d1);
    try std.testing.expect(std.mem.indexOf(u8, d1, "E_A11Y_CONTRAST") != null);

    const ca_req = "{\"jsonrpc\":\"2.0\",\"id\":10,\"method\":\"textDocument/codeAction\",\"params\":{\"textDocument\":{\"uri\":\"" ++ uri ++ "\"},\"range\":{\"start\":{\"line\":0,\"character\":0},\"end\":{\"line\":9,\"character\":0}}}}";
    const ca_resp = (try srv.handleMessage(gpa, ca_req)).?;
    defer gpa.free(ca_resp);
    var p_ca = try std.json.parseFromSlice(std.json.Value, gpa, ca_resp, .{});
    defer p_ca.deinit();
    const actions = p_ca.value.object.get("result").?.array.items;
    // Exactly 2 unique quick-fixes: one for `#a1a1aa` (deduped across bg & surface) and one for `#fafafa`!
    try std.testing.expectEqual(@as(usize, 2), actions.len);
    for (actions) |av| {
        const act = av.object;
        try std.testing.expectEqualStrings("quickfix", act.get("kind").?.string);
        try std.testing.expect(std.mem.indexOf(u8, act.get("title").?.string, "E_A11Y_CONTRAST") != null);
        try std.testing.expect(std.mem.indexOf(u8, act.get("title").?.string, "#000000") != null);
    }

    // Apply first edit then re-query and apply second edit -> 0 diagnostics
    const step1 = try applyFirstEdit(gpa, src_multi, uri, actions[0].object);
    defer gpa.free(step1);
    const d_mid = try sendDocSync(&srv, gpa, uri, step1, false);
    defer gpa.free(d_mid);
    const ca_resp2 = (try srv.handleMessage(gpa, ca_req)).?;
    defer gpa.free(ca_resp2);
    var p_ca2 = try std.json.parseFromSlice(std.json.Value, gpa, ca_resp2, .{});
    defer p_ca2.deinit();
    try std.testing.expectEqual(@as(usize, 1), p_ca2.value.object.get("result").?.array.items.len);
    const step2 = try applyFirstEdit(gpa, step1, uri, p_ca2.value.object.get("result").?.array.items[0].object);
    defer gpa.free(step2);
    const d_clean = try sendDocSync(&srv, gpa, uri, step2, false);
    defer gpa.free(d_clean);
    try std.testing.expect(std.mem.indexOf(u8, d_clean, "\"diagnostics\":[]") != null);

    // 2. Synthesized E_A11Y_CONTRAST when `diag.fix == null` (custom hint hex `#1e293b` on failing line)
    const synth_src = "theme T {\n  bg: #ffffff\n  muted: #94a3b8\n}\n";
    var unit = try syntax.parseUnit(gpa, synth_src);
    defer unit.deinit(gpa);
    var vrep: verify_mod.VerifyReport = .{};
    defer vrep.deinit(gpa);
    try vrep.diagnostics.append(gpa, .{
        .code = "E_A11Y_CONTRAST",
        .message = "WCAG AA contrast 2.56:1 < 4.50:1 for T.muted on T.bg",
        .tip = "Change `muted` to `#1e293b` to meet WCAG AA (4.5:1).",
        .line = 3,
        .col = 3,
        .byte_start = @intCast(std.mem.indexOf(u8, synth_src, "muted").?),
        .byte_end = @intCast(std.mem.indexOf(u8, synth_src, "muted").? + 5),
        .fix = null,
    });
    const synth_json = try features.buildCodeActionsJson(gpa, uri, synth_src, &unit, &vrep, 0, 5);
    defer gpa.free(synth_json);
    var p_syn = try std.json.parseFromSlice(std.json.Value, gpa, synth_json, .{});
    defer p_syn.deinit();
    try std.testing.expectEqual(@as(usize, 1), p_syn.value.array.items.len);
    const fixed_synth = try applyFirstEdit(gpa, synth_src, uri, p_syn.value.array.items[0].object);
    defer gpa.free(fixed_synth);
    try std.testing.expect(std.mem.indexOf(u8, fixed_synth, "muted: #1e293b") != null);

    // 3. Client-supplied `context.diagnostics` E_A11Y_CONTRAST over JSON-RPC (no dupes on existing fixes)
    const ctx_src = "theme Custom {\n  bg: #ffffff\n  hint: #94a3b8\n}\n";
    const d_ctx = try sendDocSync(&srv, gpa, uri, ctx_src, false);
    defer gpa.free(d_ctx);
    const ctx_req =
        "{\"jsonrpc\":\"2.0\",\"id\":11,\"method\":\"textDocument/codeAction\",\"params\":{" ++
        "\"textDocument\":{\"uri\":\"" ++ uri ++ "\"}," ++
        "\"range\":{\"start\":{\"line\":2,\"character\":0},\"end\":{\"line\":2,\"character\":16}}," ++
        "\"context\":{\"diagnostics\":[{\"code\":\"E_A11Y_CONTRAST\",\"range\":{\"start\":{\"line\":2,\"character\":2},\"end\":{\"line\":2,\"character\":15}},\"message\":\"Contrast fail on #94a3b8 — try #0f172a for WCAG AA\"}]}}}";
    const ctx_resp = (try srv.handleMessage(gpa, ctx_req)).?;
    defer gpa.free(ctx_resp);
    var p_ctx = try std.json.parseFromSlice(std.json.Value, gpa, ctx_resp, .{});
    defer p_ctx.deinit();
    const ctx_acts = p_ctx.value.object.get("result").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), ctx_acts.len);
    const fixed_ctx = try applyFirstEdit(gpa, ctx_src, uri, ctx_acts[0].object);
    defer gpa.free(fixed_ctx);
    try std.testing.expect(std.mem.indexOf(u8, fixed_ctx, "hint: #0f172a") != null);
}

test "hover WCAG contrast & resolved theme token preview for #rrggbb literals and theme tokens" {
    const gpa = std.testing.allocator;
    var srv: root.Server = .{};
    defer srv.deinit(gpa);
    const uri = "file:///ws/app/colors.hull";
    const src =
        \\theme Palette {
        \\  bg: #ffffff
        \\  surface: #f4f4f5
        \\  primary: #2563eb
        \\  shorthand: #FFF
        \\  dark {
        \\    bg: #09090b
        \\    primary: #60a5fa
        \\  }
        \\}
        \\style Chip uses Palette {
        \\  bg: #a1a1aa
        \\  fg: Palette.primary
        \\}
        \\
    ;
    const d = try sendDocSync(&srv, gpa, uri, src, true);
    defer gpa.free(d);

    // 1. Hover on standalone `#a1a1aa` hex literal in `style Chip` (line 11, col 8)
    const h_hex = try sendHover(&srv, gpa, 1, uri, 11, 8);
    defer gpa.free(h_hex);
    for ([_][]const u8{
        "Resolved hex: `#a1a1aa`",
        "Relative luminance:",
        "Contrast vs `#ffffff`:",
        "Contrast vs `#09090b`:",
        "WCAG FAIL",
        "WCAG AAA",
    }) |needle| {
        try std.testing.expect(std.mem.indexOf(u8, h_hex, needle) != null);
    }

    // 2. Hover on 3-digit `#FFF` inside `theme Palette` (line 4, col 14) -> resolves to `#ffffff`, L = 1.0000
    const h_fff = try sendHover(&srv, gpa, 2, uri, 4, 14);
    defer gpa.free(h_fff);
    try std.testing.expect(std.mem.indexOf(u8, h_fff, "Palette.shorthand") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_fff, "Resolved hex: `#ffffff`") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_fff, "Relative luminance: `1.0000`") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_fff, "Contrast vs `#ffffff`: `1.00:1`") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_fff, "Contrast vs `#09090b`: `19.90:1` (WCAG AAA") != null);

    // 3. Hover on `Palette.primary` theme token reference (line 12, col 15) -> light + dark hex, luminance, AA/AAA vs #ffffff & #09090b
    const h_tok = try sendHover(&srv, gpa, 3, uri, 12, 15);
    defer gpa.free(h_tok);
    for ([_][]const u8{
        "**Theme Token** `Palette.primary`",
        "Light: `#2563eb`",
        "Dark: `#60a5fa`",
        "Relative luminance:",
        "Contrast vs `#ffffff`: `5.17:1` (WCAG AA",
        "Contrast vs `#09090b`:",
        "WCAG FAIL",
        "WCAG AAA",
    }) |needle| {
        try std.testing.expect(std.mem.indexOf(u8, h_tok, needle) != null);
    }

    // 4. Verify pure math helper accuracy for `#ffffff`, `#000000`, and `#2563eb`
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), a11y_color.relativeLuminanceHex("#ffffff").?, 0.0001);
    try std.testing.expectApproxEqAbs(@as(f32, 0.0), a11y_color.relativeLuminanceHex("#000000").?, 0.0001);
    try std.testing.expectApproxEqAbs(@as(f32, 0.1532), a11y_color.relativeLuminanceHex("#2563eb").?, 0.0005);
    try std.testing.expect(std.mem.indexOf(u8, h_tok, "Relative luminance: `0.1532`") != null);
}
