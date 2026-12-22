//! Security regression tests for `hull-emit-web`:
//! - C-1: HTML-escaped `role:` values & contiguous/sanitized `data-*`/`aria-*` prop names
//! - C-2: `<a href>` scheme allowlist blocking `javascript:`, `vbscript:`, `data:text/html`, `data:image/svg+xml`
//! - H-1: Router & wire JS/JSON string escaping + `chunk:` path traversal sanitization
//! Pure Layer 1 test suite using `std.testing.allocator` (zero memory leaks).

const std = @import("std");
const syntax = @import("hull_syntax");
const web = @import("root.zig");
const u = web.emit_util;
const router_js = web.router_js;

fn compileWeb(gpa: std.mem.Allocator, src: []const u8) !web.WebBundle {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    return web.emitWebBundle(gpa, src, &unit);
}

test "C-1: fallback role values are HTML-escaped on every element kind" {
    const gpa = std.testing.allocator;
    const src =
        \\hull State { count: u32 }
        \\view App(s: State) {
        \\  @dom Stack(role: "region\" onclick=\"alert(1)") {
        \\    Button(role: "btn\" onmouseover=\"xss()", label: "Go")
        \\    Text(role: "note\" autofocus=\"1", value: "hi")
        \\    Dialog(role: "dlg\" open=\"1") {
        \\      Text(value: "inside")
        \\    }
        \\    Link(href: "/ok", role: "lnk\" onclick=\"evil()", label: "Docs")
        \\    Nav(role: "nav\" data-pwn=\"1") {
        \\      Text(value: "menu")
        \\    }
        \\    Hitch(name: "w", role: "htc\" onclick=\"2")
        \\    @canvas Canvas(role: "img\" onerror=\"3", label: "Plot")
        \\  }
        \\}
    ;
    var bundle = try compileWeb(gpa, src);
    defer bundle.deinit(gpa);

    // Raw attribute breakout sequences must never appear unescaped in HTML
    for ([_][]const u8{
        "onclick=\"alert(1)",
        "onmouseover=\"xss()",
        "autofocus=\"1",
        "open=\"1",
        "onclick=\"evil()",
        "data-pwn=\"1",
        "onclick=\"2",
        "onerror=\"3",
    }) |bad| {
        try std.testing.expect(std.mem.indexOf(u8, bundle.html, bad) == null);
    }

    // Escaped quotes must be unescaped from Slab literals then HTML-escaped safely inside role="..."
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "\\&quot;") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "role=\"region&quot; onclick=&quot;alert(1)\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "role=\"btn&quot; onmouseover=&quot;xss()\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "role=\"img&quot; onerror=&quot;3\"") != null);
}

test "C-1: comment-spanning data-*/aria-* prop names never inject raw markup into HTML tags" {
    const gpa = std.testing.allocator;
    const src =
        \\hull State { count: u32 }
        \\view App(s: State) {
        \\  @dom Stack(
        \\    data-a // "><script>alert(1)</script>
        \\    -b: "1",
        \\    aria-x // "><img src=x onerror=alert(2)>
        \\    -y: "2",
        \\    data-safe-key: "ok",
        \\    aria-label: "Safe region"
        \\  ) {
        \\    Text(value: "hello")
        \\  }
        \\}
    ;
    var bundle = try compileWeb(gpa, src);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<script>alert(1)</script>") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<img src=x onerror=alert(2)>") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "onerror=alert") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-safe-key=\"ok\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "aria-label=\"Safe region\"") != null);
}

test "C-2: isSafeHref blocks unsafe schemes and Link replaces them with #" {
    // Direct unit checks including ASCII control/whitespace bypass tricks
    for ([_][]const u8{
        "javascript:alert(1)",
        "JAVASCRIPT:void(0)",
        "  java\tscript\n:alert(1)",
        "\r\x0bjavascript:alert(1)",
        "vbscript:msgbox(1)",
        "data:text/html,<script>alert(1)</script>",
        "data:image/svg+xml,<svg onload=alert(1)>",
        "data:application/xhtml+xml,foo",
        "file:///etc/passwd",
        "blob:https://example.com/123",
    }) |bad| {
        try std.testing.expect(!u.isSafeHref(bad));
    }

    for ([_][]const u8{
        "https://slab.dev/docs",
        "http://localhost:4173/app",
        "mailto:hi@slab.dev",
        "tel:+15551234567",
        "/docs/intro",
        "./local",
        "../up",
        "#anchor",
        "?q=foo:bar",
        "/path/with:colon",
        "",
    }) |good| {
        try std.testing.expect(u.isSafeHref(good));
    }

    const gpa = std.testing.allocator;
    const src =
        \\hull State { count: u32 }
        \\view SafeLink(u: Str, lbl: Str) {
        \\  Link(href: u, label: lbl)
        \\}
        \\view App(s: State) {
        \\  @dom Stack {
        \\    Link(href: "javascript:alert(1)", label: "Js")
        \\    Link(to: "  java\tscript:alert(2)", label: "TabJs")
        \\    Link(href: "vbscript:msgbox(1)", label: "Vbs")
        \\    Link(href: "data:text/html,<script>1</script>", label: "DataHtml")
        \\    Link(href: "data:image/svg+xml,<svg/>", label: "DataSvg")
        \\    SafeLink(u: "javascript:alert(3)", lbl: "ComposedJs")
        \\    Link(href: "https://slab.dev/ok", label: "HttpsOk")
        \\    Link(to: "/docs", label: "RelOk")
        \\  }
        \\}
    ;
    var bundle = try compileWeb(gpa, src);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "href=\"javascript:") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "href=\"vbscript:") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "href=\"data:") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "href=\"https://slab.dev/ok\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "href=\"/docs\"") != null);
    // All 6 unsafe links fell back to href="#"
    var hash_hrefs: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, bundle.html, pos, "href=\"#\"")) |idx| {
        hash_hrefs += 1;
        pos = idx + 8;
    }
    try std.testing.expectEqual(@as(usize, 6), hash_hrefs);
}

test "H-1: router_js sanitizes chunk path traversal and escapes JS/JSON route strings" {
    try std.testing.expectEqualStrings("home", router_js.sanitizeChunkBase("home"));
    try std.testing.expectEqualStrings("user-detail_2", router_js.sanitizeChunkBase("user-detail_2"));
    for ([_][]const u8{
        "../../evil",
        "../outside",
        "foo/bar",
        "foo\\bar",
        "a..b",
        "bad\"name",
        "bad\nname",
        "",
    }) |bad| {
        try std.testing.expectEqualStrings("chunk", router_js.sanitizeChunkBase(bad));
    }

    const gpa = std.testing.allocator;
    const src =
        \\hull State { count: u32 }
        \\view Home(s: State) { @dom Stack { Text(value: "Home") } }
        \\view Evil(s: State) { @dom Stack { Text(value: "Evil") } }
        \\route "/" -> Home { chunk: "home" }
        \\route "/a\"+alert(1)+\"/b" -> Evil { chunk: "../../evil" }
    ;
    var bundle = try compileWeb(gpa, src);
    defer bundle.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 2), bundle.chunks.len);
    // Chunk 0 keeps safe base name
    try std.testing.expect(std.mem.startsWith(u8, bundle.chunks[0].name, "route-home."));
    // Chunk 1 rejects traversal and falls back to route-chunk.<hash>.js
    try std.testing.expect(std.mem.startsWith(u8, bundle.chunks[1].name, "route-chunk."));
    try std.testing.expect(std.mem.indexOf(u8, bundle.chunks[1].name, "..") == null);
    try std.testing.expect(std.mem.indexOfScalar(u8, bundle.chunks[1].name, '/') == null);
    try std.testing.expect(std.mem.indexOfScalar(u8, bundle.chunks[1].name, '\\') == null);

    // Route strings in app.js & route chunk are properly JS-escaped (no unescaped quote breakout)
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "path:\"/a\\\\\\\"+alert(1)+\\\\\\\"/b\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.chunks[1].content, "path:\"/a\\\\\\\"+alert(1)+\\\\\\\"/b\"") != null);

    // Manifest JSON parses cleanly with std.json (zero JSON injection / syntax error)
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, bundle.manifest_json, .{});
    defer parsed.deinit();
    const routes_arr = parsed.value.object.get("routes").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), routes_arr.len);
    try std.testing.expectEqualStrings(bundle.chunks[1].name, routes_arr[1].object.get("chunk").?.string);
}
