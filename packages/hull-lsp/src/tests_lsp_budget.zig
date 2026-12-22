//! M55 LSP JSON-RPC tests for Pass 15 `@budget(...)`:
//! - Hover on `@budget(...)` shows live compiled metrics (`hull_bytes`, `tables`,
//!   `gpu_canvases`, `view_nodes`, `machines`), headroom %, and largest slab.
//! - Workspace `verify_options.budget` / `load_options` enforces `.config.hull` ceilings.
//! - `textDocument/codeAction` emits actionable `WorkspaceEdit` quick-fixes for all 5
//!   `E_BUDGET_*_EXCEEDED` diagnostics + table-tightening `[Cap, ring]` quick-fix.

const std = @import("std");
const verify_mod = @import("hull_verify");
const root = @import("root.zig");
const features = @import("lsp_features.zig");

fn sendDidOpen(srv: *root.Server, gpa: std.mem.Allocator, uri: []const u8, text: []const u8) ![]u8 {
    var req: std.ArrayList(u8) = .empty;
    defer req.deinit(gpa);
    try req.appendSlice(gpa, "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{\"textDocument\":{\"uri\":");
    try features.appendJsonEscaped(gpa, &req, uri);
    try req.appendSlice(gpa, ",\"text\":");
    try features.appendJsonEscaped(gpa, &req, text);
    try req.appendSlice(gpa, "}}}");
    return (try srv.handleMessage(gpa, req.items)).?;
}

fn sendDidChange(srv: *root.Server, gpa: std.mem.Allocator, uri: []const u8, text: []const u8) ![]u8 {
    var req: std.ArrayList(u8) = .empty;
    defer req.deinit(gpa);
    try req.appendSlice(gpa, "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didChange\",\"params\":{\"textDocument\":{\"uri\":");
    try features.appendJsonEscaped(gpa, &req, uri);
    try req.appendSlice(gpa, "},\"contentChanges\":[{\"text\":");
    try features.appendJsonEscaped(gpa, &req, text);
    try req.appendSlice(gpa, "}]}}");
    return (try srv.handleMessage(gpa, req.items)).?;
}

fn sendHover(srv: *root.Server, gpa: std.mem.Allocator, id: u32, uri: []const u8, line: u32, ch: u32) ![]u8 {
    const req = try std.fmt.allocPrint(
        gpa,
        "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"textDocument/hover\",\"params\":{{\"textDocument\":{{\"uri\":\"{s}\"}},\"position\":{{\"line\":{d},\"character\":{d}}}}}}}",
        .{ id, uri, line, ch },
    );
    defer gpa.free(req);
    const resp = (try srv.handleMessage(gpa, req)).?;
    defer gpa.free(resp);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, resp, .{});
    defer parsed.deinit();
    return try gpa.dupe(u8, parsed.value.object.get("result").?.object.get("contents").?.object.get("value").?.string);
}

fn sendCodeActions(srv: *root.Server, gpa: std.mem.Allocator, id: u32, uri: []const u8, sl: u32, el: u32) ![]u8 {
    const req = try std.fmt.allocPrint(
        gpa,
        "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"textDocument/codeAction\",\"params\":{{\"textDocument\":{{\"uri\":\"{s}\"}},\"range\":{{\"start\":{{\"line\":{d},\"character\":0}},\"end\":{{\"line\":{d},\"character\":0}}}}}}}}",
        .{ id, uri, sl, el },
    );
    defer gpa.free(req);
    return (try srv.handleMessage(gpa, req)).?;
}

fn applyEdits(gpa: std.mem.Allocator, src: []const u8, edits: []const std.json.Value) ![]u8 {
    // Apply edits from last byte offset to first so earlier offsets remain valid.
    const SpanEdit = struct { bs: usize, be: usize, text: []const u8 };
    var list: std.ArrayList(SpanEdit) = .empty;
    defer list.deinit(gpa);
    for (edits) |ev| {
        const eo = ev.object;
        const rng = eo.get("range").?.object;
        const st = rng.get("start").?.object;
        const en = rng.get("end").?.object;
        try list.append(gpa, .{
            .bs = features.lineColToByte(src, @intCast(st.get("line").?.integer), @intCast(st.get("character").?.integer)),
            .be = features.lineColToByte(src, @intCast(en.get("line").?.integer), @intCast(en.get("character").?.integer)),
            .text = eo.get("newText").?.string,
        });
    }
    std.mem.sort(SpanEdit, list.items, {}, struct {
        fn cmp(_: void, a: SpanEdit, b: SpanEdit) bool {
            return a.bs > b.bs;
        }
    }.cmp);

    var cur = try gpa.dupe(u8, src);
    errdefer gpa.free(cur);
    for (list.items) |ed| {
        var next: std.ArrayList(u8) = .empty;
        errdefer next.deinit(gpa);
        try next.appendSlice(gpa, cur[0..ed.bs]);
        try next.appendSlice(gpa, ed.text);
        try next.appendSlice(gpa, cur[ed.be..]);
        gpa.free(cur);
        cur = try next.toOwnedSlice(gpa);
    }
    return cur;
}

test "M55 LSP hover on @budget(...) shows live metrics, headroom %, and config ceilings" {
    const gpa = std.testing.allocator;
    var srv: root.Server = .{
        .verify_options = .{ .budget = .{ .machines = 4 } },
    };
    defer srv.deinit(gpa);

    const uri = "file:///ws/app/dash.hull";
    const src =
        \\@budget(hull_kb: 16, tables: 4, gpu_canvases: 2, view_nodes: 32)
        \\machine Flow { initial: Idle state Idle { on GO -> Done } @terminal state Done {} }
        \\hull Candles[16, ring] { close: [16]f32 }
        \\hull Meta[8, ring] { flags: [8]u8 }
        \\view Dash(candles: Candles) {
        \\  @dom Stack(dir: Col, role: Main) {
        \\    Heading(label: "Dash")
        \\    @canvas Canvas(label: "Candles", role: Img, width: 320px, height: 180px) {
        \\      each c in candles.close { Circle(x: c.x, y: c.y, r: 3px) }
        \\    }
        \\  }
        \\}
    ;
    const diag = try sendDidOpen(&srv, gpa, uri, src);
    defer gpa.free(diag);
    try std.testing.expect(std.mem.indexOf(u8, diag, "E_BUDGET_") == null);

    // Hover on `@budget` (line 0, col 2) and inside its args (line 0, col 25)
    const h1 = try sendHover(&srv, gpa, 1, uri, 0, 2);
    defer gpa.free(h1);
    try std.testing.expect(std.mem.indexOf(u8, h1, "Compile-Time Budget") != null);
    try std.testing.expect(std.mem.indexOf(u8, h1, "PASS") != null);
    try std.testing.expect(std.mem.indexOf(u8, h1, "`hull_bytes`:") != null);
    try std.testing.expect(std.mem.indexOf(u8, h1, "`16384B`") != null);
    try std.testing.expect(std.mem.indexOf(u8, h1, "`tables`: `2` / `4` (50.0% headroom)") != null);
    try std.testing.expect(std.mem.indexOf(u8, h1, "`gpu_canvases`: `1` / `2` (50.0% headroom)") != null);
    try std.testing.expect(std.mem.indexOf(u8, h1, "`view_nodes`: `3` / `32`") != null);
    try std.testing.expect(std.mem.indexOf(u8, h1, "`machines`: `1` / `4` (75.0% headroom)") != null);
    try std.testing.expect(std.mem.indexOf(u8, h1, "Largest slab: `Candles[16, ring]`") != null);

    const h2 = try sendHover(&srv, gpa, 2, uri, 0, 25);
    defer gpa.free(h2);
    try std.testing.expectEqualStrings(h1, h2);
}

test "M55 LSP codeAction quick-fixes all 5 E_BUDGET_*_EXCEEDED diagnostics and clears live" {
    const gpa = std.testing.allocator;
    var srv: root.Server = .{};
    defer srv.deinit(gpa);

    const uri = "file:///ws/app/over.hull";
    const cases = [_]struct { src: []const u8, code: []const u8, title_needle: []const u8 }{
        .{
            .src = "@budget(hull_bytes: 64)\nhull Big[64, ring] { payload: [64]u64 }",
            .code = "E_BUDGET_HULL_EXCEEDED",
            .title_needle = "Raise @budget(hull_bytes)",
        },
        .{
            .src = "@budget(hull_kb: 0)\nhull Big[64, ring] { payload: [64]u64 }",
            .code = "E_BUDGET_HULL_EXCEEDED",
            .title_needle = "Raise @budget(hull_kb) to 1",
        },
        .{
            .src = "@budget(tables: 1)\nhull A[8, ring] { x: [8]u8 }\nhull B[8, ring] { y: [8]u8 }",
            .code = "E_BUDGET_TABLES_EXCEEDED",
            .title_needle = "Raise @budget(tables) to 2",
        },
        .{
            .src = "@budget(gpu_canvases: 1)\nhull Pts[8, ring] { x: [8]f32 }\nview V(pts: Pts) { @dom Stack(dir: Col) { @canvas Canvas(label: \"A\", role: Img) { each p in pts.x { Circle(x: p.x, y: p.y, r: 2px) } } @canvas Canvas(label: \"B\", role: Img) { each p in pts.x { Circle(x: p.x, y: p.y, r: 2px) } } } }",
            .code = "E_BUDGET_CANVASES_EXCEEDED",
            .title_needle = "Raise @budget(gpu_canvases) to 2",
        },
        .{
            .src = "@budget(view_nodes: 2)\nview V() { @dom Stack(dir: Col) { Heading(label: \"A\") Badge(label: \"B\") } }",
            .code = "E_BUDGET_NODES_EXCEEDED",
            .title_needle = "Raise @budget(view_nodes) to 3",
        },
        .{
            .src = "@budget(machines: 1)\nmachine M1 { initial: A state A { on GO -> B } @terminal state B {} }\nmachine M2 { initial: X state X { on GO -> Y } @terminal state Y {} }",
            .code = "E_BUDGET_MACHINES_EXCEEDED",
            .title_needle = "Raise @budget(machines) to 2",
        },
    };

    for (cases, 0..) |c, idx| {
        const d1 = try sendDidOpen(&srv, gpa, uri, c.src);
        defer gpa.free(d1);
        try std.testing.expect(std.mem.indexOf(u8, d1, c.code) != null);

        const ca = try sendCodeActions(&srv, gpa, @intCast(10 + idx), uri, 0, 1);
        defer gpa.free(ca);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, ca, .{});
        defer parsed.deinit();
        const actions = parsed.value.object.get("result").?.array.items;

        var applied: ?[]u8 = null;
        defer if (applied) |a| gpa.free(a);
        for (actions) |act| {
            const title = act.object.get("title").?.string;
            if (std.mem.indexOf(u8, title, c.title_needle) != null) {
                try std.testing.expectEqualStrings("quickfix", act.object.get("kind").?.string);
                const edits = act.object.get("edit").?.object.get("changes").?.object.get(uri).?.array.items;
                applied = try applyEdits(gpa, c.src, edits);
                break;
            }
        }
        try std.testing.expect(applied != null);
        const d2 = try sendDidChange(&srv, gpa, uri, applied.?);
        defer gpa.free(d2);
        try std.testing.expect(std.mem.indexOf(u8, d2, c.code) == null);
    }
}

test "M55 LSP E_BUDGET_HULL_EXCEEDED offers table tightening [Cap, ring] quick-fix and honors load_options" {
    const gpa = std.testing.allocator;
    const loader = struct {
        fn load(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8) verify_mod.VerifyOptions {
            return .{ .budget = .{ .hull_bytes = 512 } };
        }
    }.load;
    var srv: root.Server = .{ .load_options = &loader };
    defer srv.deinit(gpa);

    const uri = "file:///ws/app/slab.hull";
    const src = "hull Big[64] {\n  payload: [64]u64\n}\n";
    const d1 = try sendDidOpen(&srv, gpa, uri, src);
    defer gpa.free(d1);
    try std.testing.expect(std.mem.indexOf(u8, d1, "E_BUDGET_HULL_EXCEEDED") != null);

    const ca = try sendCodeActions(&srv, gpa, 42, uri, 0, 1);
    defer gpa.free(ca);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, ca, .{});
    defer parsed.deinit();
    const actions = parsed.value.object.get("result").?.array.items;

    var tightened: ?[]u8 = null;
    defer if (tightened) |t| gpa.free(t);
    for (actions) |act| {
        const title = act.object.get("title").?.string;
        if (std.mem.indexOf(u8, title, "Tighten table 'Big' to [32, ring]") != null) {
            const edits = act.object.get("edit").?.object.get("changes").?.object.get(uri).?.array.items;
            try std.testing.expectEqual(@as(usize, 2), edits.len);
            tightened = try applyEdits(gpa, src, edits);
            break;
        }
    }
    try std.testing.expect(tightened != null);
    try std.testing.expect(std.mem.indexOf(u8, tightened.?, "hull Big[32, ring]") != null);
    try std.testing.expect(std.mem.indexOf(u8, tightened.?, "[32]u64") != null);

    const d2 = try sendDidChange(&srv, gpa, uri, tightened.?);
    defer gpa.free(d2);
    try std.testing.expect(std.mem.indexOf(u8, d2, "E_BUDGET_HULL_EXCEEDED") == null);
}
