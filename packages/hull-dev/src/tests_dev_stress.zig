//! M130 adversarial `hull-dev` stress suite:
//! 1. 4-tier HMR classification stress (50 transitions: css_hot, gpu_hot, slab_hot, full_reload, noop, error->recovery).
//! 2. 20-module DAG composite BLAKE3 invalidation, unchanged no-op scans, and cyclic/malformed header safety.
//! 3. 40-input HTTP/WS/HMR protocol edge-case & RFC 6455 framing fuzz (0..65536 B, traversal & truncation rejection).
//! 4. 10x fresh-DebugAllocator multi-file HMR rebuild & patch generation 32-byte BLAKE3 determinism.

const std = @import("std");
const sys = @import("hull_sys");
const dev = @import("root.zig");
const http = dev.http;
const ws = dev.ws;
const watcher = dev.watcher;
const deps = dev.deps;

const AppCfg = struct {
    bg: []const u8 = "#0b0d11", pad_px: u32 = 16, cap: u32 = 64, extra: []const u8 = "",
    inc_rhs: []const u8 = "c.step", btn_label: []const u8 = "Inc",
    gpu: []const u8 = "Path(data: c.samples, reduce: minmax(64), stroke: Base.primary)",
    comment: ?u32 = null, header: []const u8 = "", routes: []const u8 = "",
};
const Hashes = struct { sig: [32]u8, html: [32]u8, css: [32]u8, gpu: [32]u8, js: [32]u8 };

fn buildAppSource(gpa: std.mem.Allocator, c: AppCfg) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    if (c.header.len > 0) try out.appendSlice(gpa, c.header);
    try out.print(gpa,
        \\theme Base {{ bg: {s}, primary: #2563eb, accent: #10b981, pad_md: {d}px }}
        \\hull Counter[{d}, ring] {{ step: i32, value: i32,{s} samples: [{d}]f32 }}
        \\action inc(c: mut Counter) effects pure {{ c.value += {s} }}
        \\view App(c: Counter) uses Base {{ @dom Stack(dir: Row, pad: Base.pad_md, role: Main) {{
        \\  Text(label: "Count", role: Status, value: c.value)
        \\  Button(action: inc, label: "{s}")
        \\  @canvas Canvas(label: "Wave", role: Img, bg: Base.bg) {{ {s} }}
        \\}} }}
        \\{s}
    , .{ c.bg, c.pad_px, c.cap, c.extra, c.cap, c.inc_rhs, c.btn_label, c.gpu, c.routes });
    if (c.comment) |id| try out.print(gpa, "// noop comment {d}\n", .{id});
    return out.toOwnedSlice(gpa);
}

fn hexEncode32(digest: [32]u8) [64]u8 {
    const a = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (digest, 0..) |b, i| { out[i * 2] = a[b >> 4]; out[i * 2 + 1] = a[b & 0x0f]; }
    return out;
}

fn stepAndVerify(io: std.Io, gpa: std.mem.Allocator, st: *watcher.WatchState, cfg: AppCfg, exp: watcher.UpdateKind, prev: ?Hashes) !Hashes {
    const src = try buildAppSource(gpa, cfg);
    defer gpa.free(src);
    var res = try st.processSource(io, gpa, src);
    defer res.deinit(gpa);
    try std.testing.expect(res == .compiled and res.compiled.kind == exp);
    const a = &res.compiled.assets;
    const next: Hashes = .{ .sig = a.sig_hash, .html = a.html_hash, .css = a.css_hash, .gpu = a.gpu_hash, .js = a.js_hash };
    const maybe = try dev.formatHmrBroadcast(gpa, exp, a);
    const exp_type: ?[]const u8 = switch (exp) { .none => null, .css_hot => "css", .gpu_hot => "gpu_hot", .slab_hot => "slab_hot", .full_reload => "reload" };
    if (exp_type) |t| {
        const msg = maybe.?;
        defer gpa.free(msg);
        var p = try std.json.parseFromSlice(std.json.Value, gpa, msg, .{});
        defer p.deinit();
        try std.testing.expectEqualStrings(t, p.value.object.get("type").?.string);
        if (exp == .slab_hot) try std.testing.expectEqual(@as(i64, @intCast(a.rev)), p.value.object.get("rev").?.integer);
    } else try std.testing.expect(maybe == null);
    if (prev) |p| {
        const sig_eq = std.mem.eql(u8, &p.sig, &next.sig);
        const html_eq = std.mem.eql(u8, &p.html, &next.html);
        const css_eq = std.mem.eql(u8, &p.css, &next.css);
        const gpu_eq = std.mem.eql(u8, &p.gpu, &next.gpu);
        const js_eq = std.mem.eql(u8, &p.js, &next.js);
        switch (exp) {
            .css_hot => try std.testing.expect(sig_eq and html_eq and gpu_eq and js_eq and !css_eq),
            .gpu_hot => try std.testing.expect(sig_eq and html_eq and js_eq and !gpu_eq),
            .slab_hot => try std.testing.expect(sig_eq and (!js_eq or !html_eq)),
            .full_reload => try std.testing.expect(!sig_eq),
            .none => try std.testing.expect(sig_eq and html_eq and css_eq and gpu_eq and js_eq),
        }
    }
    return next;
}

fn decodeServerFrame(raw: []const u8) error{ Truncated, InvalidFrame }!struct { opcode: u4, payload: []const u8 } {
    if (raw.len < 2) return error.Truncated;
    if ((raw[0] & 0xF0) != 0x80 or (raw[1] & 0x80) != 0) return error.InvalidFrame;
    const len7: u7 = @truncate(raw[1] & 0x7F);
    var off: usize = 2;
    const plen: u64 = if (len7 <= 125) len7 else if (len7 == 126) blk: {
        if (raw.len < 4) return error.Truncated;
        off = 4;
        const n = std.mem.readInt(u16, raw[2..4], .big);
        break :blk if (n < 126) return error.InvalidFrame else n;
    } else blk: {
        if (raw.len < 10) return error.Truncated;
        off = 10;
        const n = std.mem.readInt(u64, raw[2..10], .big);
        break :blk if (n <= 65535 or (n >> 63) != 0) return error.InvalidFrame else n;
    };
    if (plen > raw.len - off or off + @as(usize, @intCast(plen)) != raw.len) return error.Truncated;
    return .{ .opcode = @truncate(raw[0] & 0x0F), .payload = raw[off..] };
}

test "M130 stress 1: 4-tier HMR classification, 50 transitions, slab preservation & error recovery" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    var state: watcher.WatchState = .{};
    defer state.deinit(gpa);
    var cfg: AppCfg = .{};

    var prev = try stepAndVerify(io, gpa, &state, cfg, .full_reload, null);
    { const ds = try buildAppSource(gpa, cfg); defer gpa.free(ds); var d = try state.processSource(io, gpa, ds); defer d.deinit(gpa); try std.testing.expect(d == .unchanged); }
    for ([_][]const u8{ "#111827", "#1e293b", "#0f172a", "#18181b", "#171717", "#1c1917", "#0c0a09", "#09090b" }, 0..) |bg, i| {
        cfg.bg = bg; cfg.pad_px = @intCast(12 + (i % 4) * 4);
        prev = try stepAndVerify(io, gpa, &state, cfg, .css_hot, prev);
    }
    for ([_][]const u8{
        "Path(data: c.samples, reduce: bin(32), stroke: Base.accent)",
        "Path(data: c.samples, reduce: minmax(32), stroke: Base.primary)",
        "Path(data: c.samples, reduce: bin(16), stroke: Base.accent)\n  Circle(x: 10, y: 10, r: raw(4px), fill: Base.primary)",
        "Path(data: c.samples, reduce: minmax(64), stroke: Base.primary)\n  Circle(x: 20, y: 12, r: raw(6px), fill: Base.accent)",
        "Path(data: c.samples, reduce: bin(32), stroke: Base.primary)\n  Segment(x0: 0, y0: 0, x1: 64, y1: 32, stroke: Base.accent)",
        "Path(data: c.samples, reduce: minmax(16), stroke: Base.accent)\n  Segment(x0: 4, y0: 8, x1: 60, y1: 24, stroke: Base.primary)",
        "Path(data: c.samples, reduce: bin(64), stroke: Base.primary)\n  Circle(x: 8, y: 8, r: raw(3px), fill: Base.accent)",
        "Path(data: c.samples, reduce: minmax(64), stroke: Base.accent)",
    }) |g| { cfg.gpu = g; prev = try stepAndVerify(io, gpa, &state, cfg, .gpu_hot, prev); }
    for ([_][]const u8{ "2", "3", "4", "c.step + 1" }) |rhs| { cfg.inc_rhs = rhs; prev = try stepAndVerify(io, gpa, &state, cfg, .slab_hot, prev); }
    for ([_][]const u8{ "Bump", "Tick", "Step", "Add" }) |lbl| { cfg.btn_label = lbl; prev = try stepAndVerify(io, gpa, &state, cfg, .slab_hot, prev); }
    for ([_]struct { cap: u32, extra: []const u8 }{
        .{ .cap = 128, .extra = "" }, .{ .cap = 128, .extra = " extra: u32," }, .{ .cap = 256, .extra = " extra: u32," },
        .{ .cap = 256, .extra = " extra: u32, flag: u8," }, .{ .cap = 64, .extra = " extra: u32, flag: u8," }, .{ .cap = 64, .extra = " extra: i64," },
    }) |sc| { cfg.cap = sc.cap; cfg.extra = sc.extra; prev = try stepAndVerify(io, gpa, &state, cfg, .full_reload, prev); }
    for (1..7) |i| { cfg.comment = @intCast(i); prev = try stepAndVerify(io, gpa, &state, cfg, .none, prev); }
    const broken = [_][]const u8{
        "theme Base { bg: ", "hull Broken[ { v: i32 }", "action bad(c: mut Counter) { @@@ }",
        "view App( { @dom Stack {} }", "hull BadRing[100, ring] { s: [100]f32 }", "hull BadRing2[300, ring] { s: [300]u16 }",
    };
    const rec_kinds = [_]watcher.UpdateKind{ .none, .css_hot, .gpu_hot, .slab_hot, .css_hot, .none };
    for (broken, 0..) |bad, i| {
        var f = try state.processSource(io, gpa, bad);
        defer f.deinit(gpa);
        try std.testing.expect(f == .failed and f.failed.diagnostics.items.len > 0);
        var items: std.ArrayList(ws.DiagItem) = .empty;
        defer items.deinit(gpa);
        for (f.failed.diagnostics.items) |*d| try items.append(gpa, d.asItem());
        const ej = try ws.formatErrorMessage(gpa, items.items);
        defer gpa.free(ej);
        var pe = try std.json.parseFromSlice(std.json.Value, gpa, ej, .{});
        defer pe.deinit();
        try std.testing.expectEqualStrings("error", pe.value.object.get("type").?.string);
        if (i == 1) cfg.bg = "#27272a" else if (i == 2) cfg.gpu = "Path(data: c.samples, reduce: bin(32), stroke: Base.primary)" else if (i == 3) cfg.inc_rhs = "9" else if (i == 4) cfg.bg = "#3f3f46";
        prev = try stepAndVerify(io, gpa, &state, cfg, rec_kinds[i], prev);
    }
}

test "gpu hull table fails the web dev build with E_GPU_ONLY_TABLE at the table name" {
    const gpa = std.testing.allocator;
    const src = "gpu hull Cells[64] { d: [64]f32 }\n@compute(64)\nfn fill(i: u32, c: mut Cells) { c.d[i] = 1.0 }\n";
    var res = try watcher.compileSource(std.testing.io, gpa, src, 1);
    defer res.deinit(gpa);
    try std.testing.expect(!res.ok);
    try std.testing.expectEqual(@as(usize, 1), res.diagnostics.items.len);
    const d = res.diagnostics.items[0].asItem();
    try std.testing.expectEqualStrings("E_GPU_ONLY_TABLE", d.code);
    try std.testing.expectEqual(@as(u32, 1), d.line);
    try std.testing.expectEqual(@as(u32, 10), d.col);
}

test "M130 stress 2: 20-module DAG composite BLAKE3 invalidation & cycle/malformed safety" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/tmp-m130-dag" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir ++ "/a");
    try sys.ensureDir(io, dir ++ "/b");
    try sys.writeFile(io, dir ++ "/.config.hull", "config { packages { \"a\": \"./a\", \"b\": \"./b\" } }\n");
    try sys.writeFile(io, dir ++ "/entry_all.hull", "hull All { v: i32 }\n");
    try sys.writeFile(io, dir ++ "/a/entry.hull", "hull A { v: i32 }\n");
    try sys.writeFile(io, dir ++ "/b/entry.hull", "hull B { v: i32 }\n");

    var l_all: std.ArrayList(u8) = .empty; defer l_all.deinit(gpa);
    var l_a: std.ArrayList(u8) = .empty; defer l_a.deinit(gpa);
    var l_b: std.ArrayList(u8) = .empty; defer l_b.deinit(gpa);
    var pbuf: [128]u8 = undefined;
    var cbuf: [128]u8 = undefined;
    for (0..20) |i| {
        const path = try std.fmt.bufPrint(&pbuf, "{s}/{s}/m{d:0>2}.hull", .{ dir, if (i < 10) "a" else "b", i });
        try sys.writeFile(io, path, try std.fmt.bufPrint(&cbuf, "// leaf {d}\nhull M{d} {{ x: i32 }}\n", .{ i, i }));
        try l_all.print(gpa, "// @module {s}\n", .{path});
        if (i % 4 == 0) try l_all.print(gpa, "// @module {s}\n", .{path});
        if (i < 10) try l_a.print(gpa, "// @module {s}\n", .{path}) else try l_b.print(gpa, "// @module {s}\n", .{path});
    }
    try l_all.appendSlice(gpa, "hull Root { x: i32 }\n");
    var p_all = try deps.extractModulePaths(gpa, l_all.items); defer deps.freePaths(gpa, &p_all);
    var p_a = try deps.extractModulePaths(gpa, l_a.items); defer deps.freePaths(gpa, &p_a);
    var p_b = try deps.extractModulePaths(gpa, l_b.items); defer deps.freePaths(gpa, &p_b);
    try std.testing.expect(p_all.items.len == 20 and p_a.items.len == 10 and p_b.items.len == 10);

    const h_all_0 = (try deps.computeCompositeHash(io, gpa, dir ++ "/entry_all.hull", p_all.items)).?;
    const h_a_0 = (try deps.computeCompositeHash(io, gpa, dir ++ "/a/entry.hull", p_a.items)).?;
    const h_b_0 = (try deps.computeCompositeHash(io, gpa, dir ++ "/b/entry.hull", p_b.items)).?;
    var st: watcher.WatchState = .{};
    defer st.deinit(gpa);
    var init_s = try st.processSource(io, gpa, l_all.items);
    defer init_s.deinit(gpa);
    try st.recordDiskHash(io, gpa, dir ++ "/entry_all.hull");
    for (0..5) |_| try std.testing.expect(try st.isDiskUnchanged(io, gpa, dir ++ "/entry_all.hull"));

    try sys.writeFile(io, dir ++ "/a/m09.hull", "// leaf 9 edited\nhull M9 { x: i32 }\n");
    try std.testing.expect(!(try st.isDiskUnchanged(io, gpa, dir ++ "/entry_all.hull")));
    const h_all_1 = (try deps.computeCompositeHash(io, gpa, dir ++ "/entry_all.hull", p_all.items)).?;
    const h_a_1 = (try deps.computeCompositeHash(io, gpa, dir ++ "/a/entry.hull", p_a.items)).?;
    try std.testing.expect(!std.mem.eql(u8, &h_all_0, &h_all_1) and !std.mem.eql(u8, &h_a_0, &h_a_1));
    try std.testing.expectEqualSlices(u8, &h_b_0, &(try deps.computeCompositeHash(io, gpa, dir ++ "/b/entry.hull", p_b.items)).?);
    try st.recordDiskHash(io, gpa, dir ++ "/entry_all.hull");
    try std.testing.expect(try st.isDiskUnchanged(io, gpa, dir ++ "/entry_all.hull"));

    try sys.writeFile(io, dir ++ "/b/m19.hull", "// leaf 19 edited\nhull M19 { x: i32 }\n");
    const h_all_2 = (try deps.computeCompositeHash(io, gpa, dir ++ "/entry_all.hull", p_all.items)).?;
    const h_b_2 = (try deps.computeCompositeHash(io, gpa, dir ++ "/b/entry.hull", p_b.items)).?;
    try std.testing.expect(!std.mem.eql(u8, &h_all_1, &h_all_2) and !std.mem.eql(u8, &h_b_0, &h_b_2));
    try std.testing.expectEqualSlices(u8, &h_a_1, &(try deps.computeCompositeHash(io, gpa, dir ++ "/a/entry.hull", p_a.items)).?);
    try sys.writeFile(io, dir ++ "/.config.hull", "config { packages { \"a\": \"./a\", \"b\": \"./b\", \"c\": \"./c\" } }\n");
    try std.testing.expect(!std.mem.eql(u8, &h_all_2, &(try deps.computeCompositeHash(io, gpa, dir ++ "/entry_all.hull", p_all.items)).?));
    try std.testing.expect(!std.mem.eql(u8, &h_b_2, &(try deps.computeCompositeHash(io, gpa, dir ++ "/b/entry.hull", p_b.items)).?));

    var cyc: std.ArrayList(u8) = .empty;
    defer cyc.deinit(gpa);
    for (0..3) |_| for (p_all.items) |p| try cyc.print(gpa, "// @module {s}\n", .{p});
    try cyc.appendSlice(gpa, "// @module\n// @module   \r\n// @module\tignored\n//@module ns\n// @module_x y\n// @module ../../../ghost\n// @module bad\x00p\n");
    var p_cyc = try deps.extractModulePaths(gpa, cyc.items);
    defer deps.freePaths(gpa, &p_cyc);
    try std.testing.expectEqual(@as(usize, 22), p_cyc.items.len);
    try std.testing.expect((try deps.computeCompositeHash(io, gpa, dir ++ "/entry_all.hull", p_cyc.items)) != null);
    try std.testing.expectEqual(@as(?[32]u8, null), try deps.computeCompositeHash(io, gpa, "/nonexistent/m130/e.hull", &.{"/nonexistent/m130/a.hull"}));
}

test "M130 stress 3: 40-input HTTP/WS/HMR protocol edge-case & RFC 6455 framing fuzz" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const src = try buildAppSource(gpa, .{});
    defer gpa.free(src);
    var comp = try watcher.compileSource(io, gpa, src, 5);
    defer comp.deinit(gpa);
    const assets = &comp.assets.?;

    const bad400 = [_][]const u8{
        "", "\r\n", "\r\n\r\n", "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n", "GET / HTTP/1.1\n\n", "   \r\n\r\n",
        "GET\r\n\r\n", "GET /\r\n\r\n", "GET / HTTP/2.0\r\n\r\n", "GET / HTTP/1.99\r\n\r\n",
        "GET / HTTP/1.1 EXTRA\r\n\r\n", "GET ?x=1 HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "GET foo.js HTTP/1.1\r\n\r\n",
        "GET ../etc/passwd HTTP/1.1\r\n\r\n", "GET /../etc/passwd HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "GET /../../secret HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        "GET /chunks/../../etc/passwd HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "GET /foo/.. HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "GET /.. HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        "GET /%2e%2e/etc/passwd HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "GET /%2E%2E/secret HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "GET /.%2e/secret HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        "GET /%2e./secret HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "GET /a%2f..%2fb HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "GET /a\\..\\b HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        "GET /index.html%00.js HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "GET /a\x00b HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
    };
    const m405 = [_][]const u8{
        "POST / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "OPTIONS / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "PUT /app.js HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
        "POST /__hull_hmr HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
    };
    const s404 = [_][]const u8{ "GET /missing.js HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "GET /missing.wasm HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n" };
    const no_ws = [_][]const u8{
        "GET /__hull_hmr HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        "GET /ws HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        "GET /__hull_hmr HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: h2c\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
        "GET /__hull_hmr HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key:    \r\n\r\n",
    };
    try std.testing.expectEqual(@as(usize, 40), bad400.len + m405.len + s404.len + no_ws.len + 3);
    for (bad400) |r| { var o = try dev.dispatchRequestBytes(gpa, assets, r); defer o.deinit(gpa); try std.testing.expect(o == .http_response and std.mem.startsWith(u8, o.http_response, "HTTP/1.1 400 ")); }
    for (m405) |r| { var o = try dev.dispatchRequestBytes(gpa, assets, r); defer o.deinit(gpa); try std.testing.expect(o == .http_response and std.mem.startsWith(u8, o.http_response, "HTTP/1.1 405 ")); }
    for (s404) |r| { var o = try dev.dispatchRequestBytes(gpa, assets, r); defer o.deinit(gpa); try std.testing.expect(o == .http_response and std.mem.startsWith(u8, o.http_response, "HTTP/1.1 404 ")); }
    for (no_ws) |r| { var o = try dev.dispatchRequestBytes(gpa, assets, r); defer o.deinit(gpa); try std.testing.expect(o == .http_response and std.mem.startsWith(u8, o.http_response, "HTTP/1.1 200 ")); }
    { var o = try dev.dispatchRequestBytes(gpa, assets, "HEAD /app.js HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"); defer o.deinit(gpa); try std.testing.expect(o == .http_response and std.mem.endsWith(u8, o.http_response, "\r\n\r\n")); }
    { var o = try dev.dispatchRequestBytes(gpa, assets, "GET /__hull_hmr HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n"); defer o.deinit(gpa); try std.testing.expect(o == .ws_upgrade and std.mem.indexOf(u8, o.ws_upgrade, "Sec-WebSocket-Accept: s3pPLMBiTxaQ9kYGzzhZRbK+xOo=\r\n") != null); }
    { var o = try dev.dispatchRequestBytes(gpa, assets, "GET /__hull_hmr HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: WebSocket\r\nConnection: keep-alive, Upgrade\r\nSec-WebSocket-Key: MDEyMzQ1Njc4OWFiY2RlZg==\r\n\r\n"); defer o.deinit(gpa); try std.testing.expect(o == .ws_upgrade and std.mem.startsWith(u8, o.ws_upgrade, "HTTP/1.1 101 ")); }
    { var o = try dev.dispatchRequestBytes(gpa, null, "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"); defer o.deinit(gpa); try std.testing.expect(o == .http_response and std.mem.startsWith(u8, o.http_response, "HTTP/1.1 500 ")); }
    for ([_][]const u8{ "", "a.js", "../x", "/../x", "/%2e%2e/x", "/a%5cb" }) |p| try std.testing.expectEqual(@as(u16, 400), http.resolvePath(assets, p).status);

    for ([_]usize{ 0, 1, 125, 126, 65535, 65536 }) |sz| {
        const payload = try gpa.alloc(u8, sz);
        defer gpa.free(payload);
        for (payload, 0..) |*b, i| b.* = @intCast('a' + (i % 26));
        const frame = try ws.encodeTextFrame(gpa, payload);
        defer gpa.free(frame);
        const dec = try decodeServerFrame(frame);
        try std.testing.expect(dec.opcode == 0x1 and std.mem.eql(u8, payload, dec.payload));
        if (sz <= 126) { const pong = try ws.encodePongFrame(gpa, payload); defer gpa.free(pong); try std.testing.expectEqualSlices(u8, payload, (try decodeServerFrame(pong)).payload); }
    }
    const cf = ws.encodeCloseFrame();
    try std.testing.expectEqual(@as(u4, 0x8), (try decodeServerFrame(&cf)).opcode);
    for ([_][]const u8{
        &.{}, &.{0x81}, &.{ 0x81, 0x05, 'a', 'b' }, &.{ 0x81, 126, 0x00 }, &.{ 0x81, 126, 0x00, 125 }, &.{ 0x81, 126, 0x01, 0x00, 'x' },
        &.{ 0x81, 127, 0, 0, 0, 0, 0, 0, 1 }, &.{ 0x81, 127, 0, 0, 0, 0, 0, 0, 0, 10 }, &.{ 0x81, 127, 0x80, 0, 0, 0, 0, 0, 0, 1 }, &.{ 0x81, 0x80 }, &.{ 0xC1, 0x00 }, &.{ 0x81, 0x01, 'a', 'b' },
    }) |bf| try std.testing.expect(if (decodeServerFrame(bf)) |_| false else |_| true);
    const ctrl = try ws.formatCssMessage(gpa, "a\"b\\c\n\r\t\x00\x01\x1f");
    defer gpa.free(ctrl);
    var pj = try std.json.parseFromSlice(std.json.Value, gpa, ctrl, .{});
    defer pj.deinit();
    try std.testing.expectEqualStrings("a\"b\\c\n\r\t\x00\x01\x1f", pj.value.object.get("css").?.string);
}

test "M130 stress 4: 10x fresh-allocator 32-byte BLAKE3 HMR determinism" {
    const io, const dir = .{ std.testing.io, ".hull/tmp-m130-det" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    const hdr = "// @module " ++ dir ++ "/ui/tokens.hull\n// @module " ++ dir ++ "/ui/wave.hull\n";
    const rts = "route \"/\" { view: App }\nroute \"/wave/:id\" { view: App, chunk: \"wave-detail\", budget: 16KB }\n";
    const g2 = "Path(data: c.samples, reduce: bin(32), stroke: Base.accent)";
    const det_steps = [_]struct { cfg: AppCfg, exp: watcher.UpdateKind }{
        .{ .cfg = .{ .header = hdr, .routes = rts }, .exp = .full_reload },
        .{ .cfg = .{ .header = hdr, .routes = rts, .bg = "#1e293b" }, .exp = .css_hot },
        .{ .cfg = .{ .header = hdr, .routes = rts, .bg = "#1e293b", .gpu = g2 }, .exp = .gpu_hot },
        .{ .cfg = .{ .header = hdr, .routes = rts, .bg = "#1e293b", .gpu = g2, .inc_rhs = "3" }, .exp = .slab_hot },
        .{ .cfg = .{ .header = hdr, .routes = rts, .bg = "#1e293b", .gpu = g2, .inc_rhs = "3", .cap = 128 }, .exp = .full_reload },
    };
    var baseline: [32]u8 = undefined;
    for (0..10) |run| {
        sys.deleteTreeBestEffort(io, dir);
        try sys.ensureDir(io, dir ++ "/ui");
        try sys.writeFile(io, dir ++ "/.config.hull", "config { packages { \"ui\": \"./ui\" } }\n");
        try sys.writeFile(io, dir ++ "/ui/tokens.hull", "theme Base { bg: #0b0d11 }\n");
        try sys.writeFile(io, dir ++ "/ui/wave.hull", "// wave module\n");
        try sys.writeFile(io, dir ++ "/app.hull", "// entry\n");
        var iter_dbg: std.heap.DebugAllocator(.{}) = .init;
        errdefer _ = iter_dbg.deinit();
        {
            const gpa = iter_dbg.allocator();
            var h = std.crypto.hash.Blake3.init(.{});
            var st: watcher.WatchState = .{};
            defer st.deinit(gpa);
            for (det_steps, 0..) |sp, idx| {
                const src = try buildAppSource(gpa, sp.cfg); defer gpa.free(src);
                var step = try st.processSource(io, gpa, src); defer step.deinit(gpa);
                try std.testing.expect(step == .compiled and step.compiled.kind == sp.exp);
                try st.recordDiskHash(io, gpa, dir ++ "/app.hull");
                h.update(&st.last_composite_hash.?);
                const a = &step.compiled.assets;
                for ([_][]const u8{ &a.sig_hash, &a.html_hash, &a.css_hash, &a.gpu_hash, &a.js_hash, a.index_html, a.app_css, a.app_js, a.gpu_wgsl, a.manifest_json }) |s| h.update(s);
                for (a.chunks.items) |ch| { h.update(ch.path); h.update(ch.body); }
                const msg = (try dev.formatHmrBroadcast(gpa, step.compiled.kind, a)).?; defer gpa.free(msg);
                const frame = try ws.encodeTextFrame(gpa, msg); defer gpa.free(frame);
                h.update(frame);
                if (idx == 4) for ([_][]const u8{
                    "GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "GET /app.css HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "GET /app.js HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
                    "GET /canvas.wgsl HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n", "GET /manifest.json HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
                    "GET /__hull_hmr HTTP/1.1\r\nHost: 127.0.0.1\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
                }) |req| {
                    var resp = try dev.dispatchRequestBytes(gpa, a, req); defer resp.deinit(gpa);
                    h.update(switch (resp) { .http_response => |b| b, .ws_upgrade => |b| b });
                };
            }
            var digest: [32]u8 = undefined;
            h.final(&digest);
            if (run == 0) baseline = digest else try std.testing.expectEqualSlices(u8, &baseline, &digest);
        }
        try std.testing.expectEqual(std.heap.Check.ok, iter_dbg.deinit());
        sys.deleteTreeBestEffort(io, dir);
    }
    try std.testing.expectEqualStrings("e1ec526f08f8806e89ec607260712f7f197e15b7787190b8fe5be36164d2fa0f", &hexEncode32(baseline));
}

test "security H-4: DNS rebinding Host 403, CSWSH Origin 403, and WS client cap 503" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const src = try buildAppSource(gpa, .{});
    defer gpa.free(src);
    var comp = try watcher.compileSource(io, gpa, src, 1);
    defer comp.deinit(gpa);
    const assets = &comp.assets.?;

    // 1. DNS rebinding: non-loopback or missing Host rejected with 403 Forbidden
    for ([_][]const u8{
        "GET / HTTP/1.1\r\nHost: evil.com\r\n\r\n",
        "GET /app.js HTTP/1.1\r\nHost: localhost.evil.com:4173\r\n\r\n",
        "GET /canvas.wgsl HTTP/1.1\r\nHost: 127.0.0.1.evil.com\r\n\r\n",
        "GET / HTTP/1.1\r\n\r\n",
        "GET /__hull_hmr HTTP/1.1\r\nHost: evil.com\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n",
    }) |raw| {
        var o = try dev.dispatchRequestBytes(gpa, assets, raw);
        defer o.deinit(gpa);
        try std.testing.expect(o == .http_response and std.mem.startsWith(u8, o.http_response, "HTTP/1.1 403 "));
    }
    for ([_][]const u8{ "localhost", "localhost:4173", "127.0.0.1:4173", "[::1]:4173" }) |host| {
        const raw = try std.fmt.allocPrint(gpa, "GET /app.js HTTP/1.1\r\nHost: {s}\r\n\r\n", .{host});
        defer gpa.free(raw);
        var o = try dev.dispatchRequestBytes(gpa, assets, raw);
        defer o.deinit(gpa);
        try std.testing.expect(o == .http_response and std.mem.startsWith(u8, o.http_response, "HTTP/1.1 200 "));
    }

    // 2. CSWSH: cross-origin WebSocket upgrades rejected with 403 Forbidden; loopback/missing allowed
    for ([_][]const u8{ "https://evil.example", "https://evil.com", "http://evil.com", "http://localhost.evil.com:4173", "null" }) |origin| {
        const raw = try std.fmt.allocPrint(gpa, "GET /__hull_hmr HTTP/1.1\r\nHost: 127.0.0.1:4173\r\nOrigin: {s}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n", .{origin});
        defer gpa.free(raw);
        var o = try dev.dispatchRequestBytes(gpa, assets, raw);
        defer o.deinit(gpa);
        try std.testing.expect(o == .http_response and std.mem.startsWith(u8, o.http_response, "HTTP/1.1 403 "));
    }
    for ([_][]const u8{ "http://localhost:4173", "http://127.0.0.1:4173", "http://[::1]:4173" }) |origin| {
        const raw = try std.fmt.allocPrint(gpa, "GET /__hull_hmr HTTP/1.1\r\nHost: 127.0.0.1:4173\r\nOrigin: {s}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n", .{origin});
        defer gpa.free(raw);
        var o = try dev.dispatchRequestBytes(gpa, assets, raw);
        defer o.deinit(gpa);
        try std.testing.expect(o == .ws_upgrade and std.mem.startsWith(u8, o.ws_upgrade, "HTTP/1.1 101 "));
    }

    // 3. Active WebSocket client cap (MAX_WS_CLIENTS = 64) rejects excess upgrades with 503 Service Unavailable
    const ws_req = "GET /__hull_hmr HTTP/1.1\r\nHost: 127.0.0.1:4173\r\nOrigin: http://127.0.0.1:4173\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n\r\n";
    {
        var ok_at_cap = try dev.dispatchRequestBytesWithLimit(gpa, assets, ws_req, dev.MAX_WS_CLIENTS - 1);
        defer ok_at_cap.deinit(gpa);
        try std.testing.expect(ok_at_cap == .ws_upgrade and std.mem.startsWith(u8, ok_at_cap.ws_upgrade, "HTTP/1.1 101 "));
    }
    {
        var full_503 = try dev.dispatchRequestBytesWithLimit(gpa, assets, ws_req, dev.MAX_WS_CLIENTS);
        defer full_503.deinit(gpa);
        try std.testing.expect(full_503 == .http_response and std.mem.startsWith(u8, full_503.http_response, "HTTP/1.1 503 "));
    }
}
