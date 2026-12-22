//! M94 LSP JSON-RPC tests for `slab/audit` (5-gate in-memory proof) and `use "..."` capability hover.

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

fn sendAudit(srv: *root.Server, gpa: std.mem.Allocator, id: u32, uri: []const u8, seal: ?[]const u8) ![]u8 {
    var req: std.ArrayList(u8) = .empty;
    defer req.deinit(gpa);
    try req.print(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"slab/audit\",\"params\":{{\"textDocument\":{{\"uri\":", .{id});
    try features.appendJsonEscaped(gpa, &req, uri);
    try req.append(gpa, '}');
    if (seal) |s| { try req.appendSlice(gpa, ",\"seal\":"); try features.appendJsonEscaped(gpa, &req, s); }
    try req.appendSlice(gpa, "}}");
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

fn jsonArrayHasStr(arr: []const std.json.Value, want: []const u8) bool {
    for (arr) |v| if (v == .string and std.mem.eql(u8, v.string, want)) return true;
    return false;
}

const CANONICAL_APP =
    \\@budget(hull_kb: 4, tables: 2, gpu_canvases: 1, view_nodes: 16)
    \\hull Series[16, ring] {
    \\  vals: [16]f32
    \\}
    \\
    \\action bump(s: mut Series)
    \\  effects pure
    \\{
    \\  s.vals[0] = 1.0
    \\}
    \\
    \\view ChartApp(s: Series) {
    \\  @dom Stack(dir: Col, pad: 16px, role: Main) {
    \\    Heading(label: "Telemetry")
    \\    Button(action: bump, label: "Refresh")
    \\    @canvas Canvas(label: "Plot", role: Img, width: 320px, height: 180px) {
    \\      each v in s.vals {
    \\        Circle(x: v.x, y: v.y, r: 2px)
    \\      }
    \\    }
    \\  }
    \\}
    \\
;

test "M94 slab/audit PASS on canonical source passes all 5 gates with valid JSON-RPC payload" {
    const gpa = std.testing.allocator;
    var srv: root.Server = .{};
    defer srv.deinit(gpa);

    const uri = "file:///ws/app/clean.hull";
    const diag = try sendDidOpen(&srv, gpa, uri, CANONICAL_APP);
    defer gpa.free(diag);

    const resp = try sendAudit(&srv, gpa, 1, uri, null);
    defer gpa.free(resp);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, resp, .{});
    defer parsed.deinit();

    const res = parsed.value.object.get("result").?.object;
    try std.testing.expect(res.get("ok").?.bool);
    try std.testing.expectEqualStrings(uri, res.get("uri").?.string);

    const gates = res.get("gates").?.object;
    try std.testing.expect(gates.get("fmt").?.object.get("ok").?.bool);
    try std.testing.expect(gates.get("verify").?.object.get("ok").?.bool);
    try std.testing.expectEqual(@as(i64, 0), gates.get("verify").?.object.get("error_count").?.integer);

    const budget = gates.get("budget").?.object;
    try std.testing.expect(budget.get("ok").?.bool);
    try std.testing.expectEqual(@as(i64, 1), budget.get("tables").?.object.get("measured").?.integer);
    try std.testing.expectEqual(@as(i64, 1), budget.get("gpu_canvases").?.object.get("measured").?.integer);

    const layout = gates.get("layout").?.object;
    try std.testing.expect(layout.get("ok").?.bool);
    try std.testing.expectEqual(@as(i64, 0), layout.get("violations").?.integer);
    const bps = layout.get("breakpoints").?.array.items;
    try std.testing.expectEqual(@as(usize, 3), bps.len);
    try std.testing.expectEqual(@as(i64, 375), bps[0].object.get("width").?.integer);
    try std.testing.expectEqual(@as(i64, 768), bps[1].object.get("width").?.integer);
    try std.testing.expectEqual(@as(i64, 1280), bps[2].object.get("width").?.integer);

    const caps = gates.get("caps").?.object;
    try std.testing.expect(caps.get("ok").?.bool);
    try std.testing.expectEqualStrings("full", caps.get("seal").?.string);
    const cap_list = caps.get("capabilities").?.array.items;
    try std.testing.expect(jsonArrayHasStr(cap_list, "pure") and jsonArrayHasStr(cap_list, "dom") and jsonArrayHasStr(cap_list, "gpu"));
}

test "M94 slab/audit FAIL on unformatted source reports fmt.ok=false with diff location" {
    const gpa = std.testing.allocator;
    var srv: root.Server = .{};
    defer srv.deinit(gpa);

    const uri = "file:///ws/app/ugly.hull";
    const diag = try sendDidOpen(&srv, gpa, uri, "hull   Ugly[8, ring]   {   x: [8]u8   }\n");
    defer gpa.free(diag);

    const resp = try sendAudit(&srv, gpa, 2, uri, null);
    defer gpa.free(resp);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, resp, .{});
    defer parsed.deinit();

    const res = parsed.value.object.get("result").?.object;
    const fmt_gate = res.get("gates").?.object.get("fmt").?.object;
    try std.testing.expect(!res.get("ok").?.bool and !fmt_gate.get("ok").?.bool);
    try std.testing.expect(fmt_gate.get("diff_line").?.integer >= 1 and fmt_gate.get("diff_byte").? == .integer);
}

test "M94 slab/audit FAIL on seal=pure escalation and PASS on seal=charts" {
    const gpa = std.testing.allocator;
    var srv: root.Server = .{};
    defer srv.deinit(gpa);

    const uri = "file:///ws/app/chart.hull";
    const diag = try sendDidOpen(&srv, gpa, uri, CANONICAL_APP);
    defer gpa.free(diag);

    const bad_resp = try sendAudit(&srv, gpa, 3, uri, "pure");
    defer gpa.free(bad_resp);
    var p_bad = try std.json.parseFromSlice(std.json.Value, gpa, bad_resp, .{});
    defer p_bad.deinit();

    const res_bad = p_bad.value.object.get("result").?.object;
    const caps_bad = res_bad.get("gates").?.object.get("caps").?.object;
    try std.testing.expect(!res_bad.get("ok").?.bool and !caps_bad.get("ok").?.bool);
    try std.testing.expectEqualStrings("E_CAP_ESCALATION", caps_bad.get("code").?.string);
    const esc = caps_bad.get("escalated").?.array.items;
    try std.testing.expect(jsonArrayHasStr(esc, "dom") and jsonArrayHasStr(esc, "gpu"));

    const ok_resp = try sendAudit(&srv, gpa, 4, uri, "charts");
    defer gpa.free(ok_resp);
    var p_ok = try std.json.parseFromSlice(std.json.Value, gpa, ok_resp, .{});
    defer p_ok.deinit();
    try std.testing.expect(p_ok.value.object.get("result").?.object.get("ok").?.bool);
}

test "M94 slab/audit FAIL on @budget violation, honors load_options, and catches mobile layout overflow" {
    const gpa = std.testing.allocator;
    const loader = struct {
        fn load(_: ?*anyopaque, _: std.mem.Allocator, _: []const u8) verify_mod.VerifyOptions {
            return .{ .budget = .{ .tables = 4 } };
        }
    }.load;
    var srv: root.Server = .{ .load_options = &loader };
    defer srv.deinit(gpa);

    const uri_b = "file:///ws/app/over_budget.hull";
    const d1 = try sendDidOpen(&srv, gpa, uri_b, "@budget(hull_bytes: 64)\nhull Big[64, ring] {\n  payload: [64]u64\n}\n");
    defer gpa.free(d1);

    const r1 = try sendAudit(&srv, gpa, 5, uri_b, null);
    defer gpa.free(r1);
    var p1 = try std.json.parseFromSlice(std.json.Value, gpa, r1, .{});
    defer p1.deinit();
    const res1 = p1.value.object.get("result").?.object;
    const g1 = res1.get("gates").?.object;
    try std.testing.expect(!res1.get("ok").?.bool and !g1.get("verify").?.object.get("ok").?.bool and !g1.get("budget").?.object.get("ok").?.bool);
    try std.testing.expect(jsonArrayHasStr(g1.get("verify").?.object.get("codes").?.array.items, "E_BUDGET_HULL_EXCEEDED"));
    try std.testing.expectEqual(@as(i64, 4), g1.get("budget").?.object.get("tables").?.object.get("limit").?.integer);

    const uri_l = "file:///ws/app/overflow.hull";
    const d2 = try sendDidOpen(&srv, gpa, uri_l, "view WideApp() {\n  @dom Stack(dir: Col, pad: 16px, role: Main) {\n    Button(label: \"Wide\", w: 600px)\n  }\n}\n");
    defer gpa.free(d2);
    const r2 = try sendAudit(&srv, gpa, 6, uri_l, null);
    defer gpa.free(r2);
    var p2 = try std.json.parseFromSlice(std.json.Value, gpa, r2, .{});
    defer p2.deinit();
    const lay = p2.value.object.get("result").?.object.get("gates").?.object.get("layout").?.object;
    try std.testing.expect(!lay.get("ok").?.bool and lay.get("overflow").?.integer == 1);
    try std.testing.expect(!lay.get("breakpoints").?.array.items[0].object.get("ok").?.bool);
    try std.testing.expect(lay.get("breakpoints").?.array.items[1].object.get("ok").?.bool);

    const err_resp = try sendAudit(&srv, gpa, 7, uri_l, "bogus");
    defer gpa.free(err_resp);
    var pe = try std.json.parseFromSlice(std.json.Value, gpa, err_resp, .{});
    defer pe.deinit();
    try std.testing.expectEqual(@as(i64, -32602), pe.value.object.get("error").?.object.get("code").?.integer);
}

test "M94 textDocument/hover on use import returns 6-bit capability fingerprint and boundary summary" {
    const gpa = std.testing.allocator;
    var srv: root.Server = .{};
    defer srv.deinit(gpa);

    const uri = "file:///ws/app/cap_hover.hull";
    const src =
        \\use "./tokens"
        \\hull Cache[8, ring] persist {
        \\  flags: [8]u8
        \\}
        \\view App(c: Cache) {
        \\  @dom Stack(dir: Col, role: Main) {
        \\    Heading(label: "App")
        \\  }
        \\}
        \\
    ;
    const diag = try sendDidOpen(&srv, gpa, uri, src);
    defer gpa.free(diag);

    const h_kw = try sendHover(&srv, gpa, 10, uri, 0, 1);
    defer gpa.free(h_kw);
    const h_str = try sendHover(&srv, gpa, 11, uri, 0, 6);
    defer gpa.free(h_str);
    try std.testing.expectEqualStrings(h_kw, h_str);

    for ([_][]const u8{
        "Capability Boundary", "use \"./tokens\"", "`pure:on`", "`dom:on`", "`gpu:off`",
        "`net:off`", "`persist:on`", "`hitch:off`", "--seal=full", "E_CAP_ESCALATION",
    }) |needle| {
        try std.testing.expect(std.mem.indexOf(u8, h_kw, needle) != null);
    }
}
