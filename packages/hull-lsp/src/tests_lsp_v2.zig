//! M40 LSP JSON-RPC v2 unit tests:
//! - Dimensional `@unit(...)` column hover (unit + type + SoA byte offset + zero-cost erasure)
//! - `machine` & state hover (initial, `on EVENT -> Target` transitions, `@terminal`, `@never(...)`)
//! - `@crdt(lww)` sync-mode guidance hover
//! - Live `publishDiagnostics` for `E_UNIT_MISMATCH` & `E_SYNC_CRDT_INVARIANT`
//! - `textDocument/codeAction` concrete `WorkspaceEdit` quick-fixes (CRDT removal, unit conversion, WCAG contrast)
//! - Completions for `@unit(...)`, `ShaderPass`, `ComputePass`, `Camera2D`, `@never`, `@boundary`, `@offline_queue`

const std = @import("std");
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

fn applySingleEdit(gpa: std.mem.Allocator, src: []const u8, edit_obj: std.json.ObjectMap) ![]u8 {
    const rng = edit_obj.get("range").?.object;
    const st = rng.get("start").?.object;
    const en = rng.get("end").?.object;
    const bs = features.lineColToByte(src, @intCast(st.get("line").?.integer), @intCast(st.get("character").?.integer));
    const be = features.lineColToByte(src, @intCast(en.get("line").?.integer), @intCast(en.get("character").?.integer));
    const new_text = edit_obj.get("newText").?.string;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, src[0..bs]);
    try out.appendSlice(gpa, new_text);
    try out.appendSlice(gpa, src[be..]);
    return out.toOwnedSlice(gpa);
}

test "M40 LSP hover: @unit(Knots) SoA column offset/erasure and @crdt(lww) sync guidance" {
    const gpa = std.testing.allocator;
    var srv: root.Server = .{};
    defer srv.deinit(gpa);

    const uri = "file:///ws/sailing/fleet.hull";
    const src =
        \\hull Fleet[8, ring] {
        \\  speed: [8]f32 @unit(Knots)
        \\  @unit(Rad) heading: [8]f32
        \\  dist: @unit(Meters) [8]f32
        \\}
        \\hull Cursors[16, ring] @crdt(lww) { x: [16]f32, y: [16]f32 }
        \\action trim(f: mut Fleet) effects pure { f.speed[0] = f.speed[0] * 1.0 }
    ;
    const diag = try sendDidOpen(&srv, gpa, uri, src);
    defer gpa.free(diag);

    // 1. Hover on `speed` declaration inside `hull Fleet` (line 1, col 3)
    const h_decl = try sendHover(&srv, gpa, 1, uri, 1, 3);
    defer gpa.free(h_decl);
    try std.testing.expect(std.mem.indexOf(u8, h_decl, "Fleet.speed") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_decl, "@unit(Knots)") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_decl, "[8]f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_decl, "Offset: `") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_decl, "Zero-cost erased") != null);

    // 2. Hover on `f.speed` member access in `action trim` (line 6, col 44)
    const h_use = try sendHover(&srv, gpa, 2, uri, 6, 44);
    defer gpa.free(h_use);
    try std.testing.expect(std.mem.indexOf(u8, h_use, "Fleet.speed") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_use, "@unit(Knots)") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_use, "Offset: `") != null);

    // 3. Hover directly on `@unit(Knots)` annotation (line 1, col 18)
    const h_ann = try sendHover(&srv, gpa, 3, uri, 1, 18);
    defer gpa.free(h_ann);
    try std.testing.expect(std.mem.indexOf(u8, h_ann, "@unit(Knots)") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_ann, "Offset: `") != null);

    // 4. Hover on prefix `@unit(Rad)` and post-colon `@unit(Meters)` columns
    const h_rad = try sendHover(&srv, gpa, 4, uri, 2, 15);
    defer gpa.free(h_rad);
    try std.testing.expect(std.mem.indexOf(u8, h_rad, "@unit(Rad)") != null);
    const h_m = try sendHover(&srv, gpa, 5, uri, 3, 4);
    defer gpa.free(h_m);
    try std.testing.expect(std.mem.indexOf(u8, h_m, "@unit(Meters)") != null);

    // 5. Hover on `@crdt(lww)` (line 5, col 26 on `@crdt`, col 31 on `lww`)
    const h_crdt = try sendHover(&srv, gpa, 6, uri, 5, 26);
    defer gpa.free(h_crdt);
    try std.testing.expect(std.mem.indexOf(u8, h_crdt, "@crdt(lww)") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_crdt, "ephemeral presence") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_crdt, "Mode 1 authoritative rebase") != null);
    const h_lww = try sendHover(&srv, gpa, 7, uri, 5, 31);
    defer gpa.free(h_lww);
    try std.testing.expect(std.mem.indexOf(u8, h_lww, "Mode 1 authoritative rebase") != null);
}

test "M40 LSP hover: SailingPhase machine & InIrons state show transitions, terminal states, and @never" {
    const gpa = std.testing.allocator;
    var srv: root.Server = .{};
    defer srv.deinit(gpa);

    const uri = "file:///ws/sailing/phase.hull";
    const src =
        \\machine SailingPhase {
        \\  initial: Moored
        \\  @never(InIrons, TACK -> Beating)
        \\  state Moored {
        \\    on CAST_OFF -> Beating do set_sails
        \\  }
        \\  state Beating {
        \\    on LUFF -> InIrons
        \\    on DOCK -> Docked
        \\  }
        \\  state InIrons {
        \\    on BEAR_OFF -> Beating
        \\  }
        \\  @terminal state Docked {}
        \\}
    ;
    const diag = try sendDidOpen(&srv, gpa, uri, src);
    defer gpa.free(diag);

    // Hover on `SailingPhase` machine name (line 0, col 10)
    const h_mac = try sendHover(&srv, gpa, 10, uri, 0, 10);
    defer gpa.free(h_mac);
    try std.testing.expect(std.mem.indexOf(u8, h_mac, "Initial: `Moored`") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_mac, "on CAST_OFF -> Beating") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_mac, "on LUFF -> InIrons") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_mac, "on BEAR_OFF -> Beating") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_mac, "Terminal states: `Docked`") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_mac, "@never(InIrons, TACK -> Beating)") != null);

    // Hover on `InIrons` state name (line 10, col 10)
    const h_st = try sendHover(&srv, gpa, 11, uri, 10, 10);
    defer gpa.free(h_st);
    try std.testing.expect(std.mem.indexOf(u8, h_st, "SailingPhase.InIrons") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_st, "Initial: `Moored`") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_st, "on BEAR_OFF -> Beating") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_st, "Terminal states: `Docked`") != null);
    try std.testing.expect(std.mem.indexOf(u8, h_st, "@never(InIrons, TACK -> Beating)") != null);
}

test "M40 LSP diagnostics + codeAction: E_UNIT_MISMATCH, E_SYNC_CRDT_INVARIANT, and E_A11Y_CONTRAST" {
    const gpa = std.testing.allocator;
    var srv: root.Server = .{};
    defer srv.deinit(gpa);

    const uri = "file:///ws/sailing/broken.hull";
    const src =
        \\theme Bad { bg: #ffffff, fg: #a1a1aa }
        \\machine OrderState { initial: Draft, state Draft { on OPEN -> Open }, @terminal state Open {} }
        \\hull Orders[64, ring] @crdt(lww) { status: OrderState, amount: u32 }
        \\hull Fleet[4] { speed: [4]f32 @unit(Knots), heading: [4]f32 @unit(Rad) }
        \\action steer(f: mut Fleet, wind_deg: f32 @unit(Deg)) effects pure {
        \\  f.heading[0] = wind_deg
        \\}
    ;
    const diag_resp = try sendDidOpen(&srv, gpa, uri, src);
    defer gpa.free(diag_resp);
    try std.testing.expect(std.mem.indexOf(u8, diag_resp, "E_A11Y_CONTRAST") != null);
    try std.testing.expect(std.mem.indexOf(u8, diag_resp, "E_SYNC_CRDT_INVARIANT") != null);
    try std.testing.expect(std.mem.indexOf(u8, diag_resp, "E_UNIT_MISMATCH") != null);

    const ca_req = "{\"jsonrpc\":\"2.0\",\"id\":20,\"method\":\"textDocument/codeAction\",\"params\":{\"textDocument\":{\"uri\":\"" ++ uri ++ "\"},\"range\":{\"start\":{\"line\":0,\"character\":0},\"end\":{\"line\":6,\"character\":0}}}}";
    const ca_resp = (try srv.handleMessage(gpa, ca_req)).?;
    defer gpa.free(ca_resp);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, ca_resp, .{});
    defer parsed.deinit();
    const actions = parsed.value.object.get("result").?.array.items;

    var crdt_edit: ?std.json.ObjectMap = null;
    var unit_edit: ?std.json.ObjectMap = null;
    var has_a11y_hex = false;
    for (actions) |act| {
        const title = act.object.get("title").?.string;
        try std.testing.expectEqualStrings("quickfix", act.object.get("kind").?.string);
        const edits = act.object.get("edit").?.object.get("changes").?.object.get(uri).?.array.items;
        try std.testing.expectEqual(@as(usize, 1), edits.len);
        const edit = edits[0].object;
        if (std.mem.eql(u8, title, "Remove @crdt(lww) to use Mode 1 authoritative rebase")) {
            try std.testing.expectEqualStrings("", edit.get("newText").?.string);
            crdt_edit = edit;
        } else if (std.mem.indexOf(u8, title, "E_A11Y_CONTRAST") != null) {
            try std.testing.expect(std.mem.startsWith(u8, edit.get("newText").?.string, "#"));
            has_a11y_hex = true;
        } else if (std.mem.indexOf(u8, title, "Convert Deg operand to Rad") != null) {
            try std.testing.expectEqualStrings("to_rad(wind_deg)", edit.get("newText").?.string);
            unit_edit = edit;
        }
    }
    try std.testing.expect(crdt_edit != null and unit_edit != null and has_a11y_hex);

    // Apply CRDT quick-fix WorkspaceEdit and confirm E_SYNC_CRDT_INVARIANT clears live!
    const after_crdt = try applySingleEdit(gpa, src, crdt_edit.?);
    defer gpa.free(after_crdt);
    try std.testing.expect(std.mem.indexOf(u8, after_crdt, "@crdt(lww)") == null);
    const diag2 = try sendDidChange(&srv, gpa, uri, after_crdt);
    defer gpa.free(diag2);
    try std.testing.expect(std.mem.indexOf(u8, diag2, "E_SYNC_CRDT_INVARIANT") == null);

    // Apply unit quick-fix WorkspaceEdit on original src and confirm E_UNIT_MISMATCH clears live!
    const after_unit = try applySingleEdit(gpa, src, unit_edit.?);
    defer gpa.free(after_unit);
    const diag3 = try sendDidChange(&srv, gpa, uri, after_unit);
    defer gpa.free(diag3);
    try std.testing.expect(std.mem.indexOf(u8, diag3, "E_UNIT_MISMATCH") == null);
}

test "M40 LSP completion: @unit(...), ShaderPass, ComputePass, Camera2D, @never, @boundary, @offline_queue" {
    const gpa = std.testing.allocator;
    var srv: root.Server = .{};
    defer srv.deinit(gpa);

    const uri = "file:///ws/sailing/comp.hull";
    const diag = try sendDidOpen(&srv, gpa, uri, "hull S[4] { x: [4]f32 }\n");
    defer gpa.free(diag);

    const req = "{\"jsonrpc\":\"2.0\",\"id\":30,\"method\":\"textDocument/completion\",\"params\":{\"textDocument\":{\"uri\":\"" ++ uri ++ "\"},\"position\":{\"line\":1,\"character\":0}}}";
    const resp = (try srv.handleMessage(gpa, req)).?;
    defer gpa.free(resp);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, resp, .{});
    defer parsed.deinit();
    const items = parsed.value.object.get("result").?.array.items;

    const required = [_][]const u8{
        "@unit(Knots)", "@unit(Meters)", "@unit(Rad)", "@unit(Deg)", "@unit(Seconds)", "@unit(Ms)",
        "ShaderPass", "ComputePass", "Camera2D", "@never", "@boundary", "@offline_queue",
    };
    for (required) |want| {
        var found = false;
        for (items) |it| if (std.mem.eql(u8, it.object.get("label").?.string, want)) {
            found = true;
            break;
        };
        try std.testing.expect(found);
    }
}
