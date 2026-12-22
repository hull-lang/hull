//! Tests for `E_UNKNOWN_STYLE` Levenshtein fuzzy-match quick-fixes (LSP `codeAction` + `synthesizeSafeFix`)
//! and `@embed("...")` compile-time file embedding hover documentation over JSON-RPC.

const std = @import("std");
const syntax = @import("hull_syntax");
const verify_mod = @import("hull_verify");
const root = @import("root.zig");
const features = @import("lsp_features.zig");
const lint_fixes = @import("lsp_lint_fixes.zig");
const style_fixes = @import("lsp_style_fixes.zig");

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

fn sendCodeAction(srv: *root.Server, gpa: std.mem.Allocator, id: u32, uri: []const u8) ![]u8 {
    const req = try std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"textDocument/codeAction\",\"params\":{{\"textDocument\":{{\"uri\":\"{s}\"}},\"range\":{{\"start\":{{\"line\":0,\"character\":0}},\"end\":{{\"line\":30,\"character\":0}}}}}}}}", .{ id, uri });
    defer gpa.free(req);
    return (try srv.handleMessage(gpa, req)).?;
}

fn applyActionEdit(gpa: std.mem.Allocator, src: []const u8, uri: []const u8, act: std.json.ObjectMap) ![]u8 {
    const ed = act.get("edit").?.object.get("changes").?.object.get(uri).?.array.items[0].object;
    const st, const en = .{ ed.get("range").?.object.get("start").?.object, ed.get("range").?.object.get("end").?.object };
    const bs = features.lineColToByte(src, @intCast(st.get("line").?.integer), @intCast(st.get("character").?.integer));
    const be = features.lineColToByte(src, @intCast(en.get("line").?.integer), @intCast(en.get("character").?.integer));
    return std.mem.concat(gpa, u8, &.{ src[0..bs], ed.get("newText").?.string, src[be..] });
}

test "lsp_style_fixes: stack Levenshtein edit distance bounds and accuracy" {
    try std.testing.expectEqual(@as(?u16, 0), style_fixes.levenshtein("CardStyle", "CardStyle"));
    try std.testing.expectEqual(@as(?u16, 1), style_fixes.levenshtein("CardStyl", "CardStyle"));
    try std.testing.expectEqual(@as(?u16, 2), style_fixes.levenshtein("CardStlye", "CardStyle"));
    try std.testing.expectEqual(@as(?u16, 5), style_fixes.levenshtein("SwitchBtnStyle", "SwitchTrackStyle"));
    try std.testing.expectEqual(@as(?u16, 4), style_fixes.levenshtein("SliderTrackStyle", "SliderTrackWrapStyle"));
    try std.testing.expectEqual(@as(?u16, 4), style_fixes.levenshtein("", "Card"));
    const over64 = "A" ** 65;
    try std.testing.expectEqual(@as(?u16, null), style_fixes.levenshtein(over64, "Card"));
    try std.testing.expectEqual(@as(?u16, null), style_fixes.levenshtein("Card", over64));
}

test "lsp_style_fixes: E_UNKNOWN_STYLE fuzzy match and scaffold codeActions over JSON-RPC" {
    const gpa = std.testing.allocator;
    const uri = "file:///ws/app/styles.hull";
    var srv: root.Server = .{};
    defer srv.deinit(gpa);

    // 1. SwitchBtnStyle -> SwitchTrackStyle (preferred) + Scaffold (secondary)
    const src1 = "style SwitchTrackStyle { gap: 8px }\nview V() {\n  @dom Stack(role: Main) {\n    Text(style: SwitchBtnStyle, value: \"Toggle\")\n  }\n}\n";
    const d1 = try sendDocSync(&srv, gpa, uri, src1, true);
    defer gpa.free(d1);
    try std.testing.expect(std.mem.indexOf(u8, d1, "E_UNKNOWN_STYLE") != null);

    const ca1 = try sendCodeAction(&srv, gpa, 1, uri);
    defer gpa.free(ca1);
    var p1 = try std.json.parseFromSlice(std.json.Value, gpa, ca1, .{});
    defer p1.deinit();

    var repl1: ?[]u8 = null;
    defer if (repl1) |r| gpa.free(r);
    var scaf1: ?[]u8 = null;
    defer if (scaf1) |s| gpa.free(s);
    for (p1.value.object.get("result").?.array.items) |act_v| {
        const act = act_v.object;
        const title = act.get("title").?.string;
        if (std.mem.eql(u8, title, "Replace unknown style 'SwitchBtnStyle' with 'SwitchTrackStyle'")) {
            try std.testing.expect(act.get("isPreferred").?.bool);
            repl1 = try applyActionEdit(gpa, src1, uri, act);
        } else if (std.mem.eql(u8, title, "Scaffold missing style 'SwitchBtnStyle'")) {
            try std.testing.expect(!act.get("isPreferred").?.bool);
            scaf1 = try applyActionEdit(gpa, src1, uri, act);
        }
    }
    try std.testing.expect(repl1 != null and scaf1 != null);
    try std.testing.expect(std.mem.indexOf(u8, repl1.?, "style: SwitchTrackStyle,") != null);
    const d1_repl = try sendDocSync(&srv, gpa, uri, repl1.?, false);
    defer gpa.free(d1_repl);
    try std.testing.expect(std.mem.indexOf(u8, d1_repl, "\"diagnostics\":[]") != null);

    try std.testing.expect(std.mem.indexOf(u8, scaf1.?, "style SwitchBtnStyle {\n  pad: 0px\n}\n\nview V()") != null);
    const d1_scaf = try sendDocSync(&srv, gpa, uri, scaf1.?, false);
    defer gpa.free(d1_scaf);
    try std.testing.expect(std.mem.indexOf(u8, d1_scaf, "E_UNKNOWN_STYLE") == null);
    try std.testing.expect(std.mem.indexOf(u8, d1_scaf, "E_EMPTY_BLOCK") == null);

    // 2. SliderTrackStyle -> SliderTrackWrapStyle (exact identifier replacement)
    const src2 = "style SliderTrackWrapStyle { pad: 4px }\nview V() { @dom Stack(role: Main) { Text(style: SliderTrackStyle, value: \"Slide\") } }\n";
    const d2 = try sendDocSync(&srv, gpa, uri, src2, false);
    defer gpa.free(d2);
    try std.testing.expect(std.mem.indexOf(u8, d2, "E_UNKNOWN_STYLE") != null);

    const ca2 = try sendCodeAction(&srv, gpa, 2, uri);
    defer gpa.free(ca2);
    var p2 = try std.json.parseFromSlice(std.json.Value, gpa, ca2, .{});
    defer p2.deinit();
    var repl2: ?[]u8 = null;
    defer if (repl2) |r| gpa.free(r);
    for (p2.value.object.get("result").?.array.items) |act_v| {
        const act = act_v.object;
        if (std.mem.eql(u8, act.get("title").?.string, "Replace unknown style 'SliderTrackStyle' with 'SliderTrackWrapStyle'")) {
            try std.testing.expect(act.get("isPreferred").?.bool);
            repl2 = try applyActionEdit(gpa, src2, uri, act);
        }
    }
    try std.testing.expect(repl2 != null);
    const d2_repl = try sendDocSync(&srv, gpa, uri, repl2.?, false);
    defer gpa.free(d2_repl);
    try std.testing.expect(std.mem.indexOf(u8, d2_repl, "\"diagnostics\":[]") != null);

    // 3. Completely unrelated name -> scaffold stub ONLY (zero unsafe fuzzy guesses!)
    const src3 = "style CardStyle { pad: 8px }\nview V() { @dom Stack(role: Main, style: CardStyle) { Text(style: QuantumFlux, value: \"X\") } }\n";
    const d3 = try sendDocSync(&srv, gpa, uri, src3, false);
    defer gpa.free(d3);
    try std.testing.expect(std.mem.indexOf(u8, d3, "E_UNKNOWN_STYLE") != null);

    const ca3 = try sendCodeAction(&srv, gpa, 3, uri);
    defer gpa.free(ca3);
    var p3 = try std.json.parseFromSlice(std.json.Value, gpa, ca3, .{});
    defer p3.deinit();
    var saw_replace = false;
    var scaf3: ?[]u8 = null;
    defer if (scaf3) |s| gpa.free(s);
    for (p3.value.object.get("result").?.array.items) |act_v| {
        const act = act_v.object;
        const title = act.get("title").?.string;
        if (std.mem.indexOf(u8, title, "Replace unknown style") != null) saw_replace = true;
        if (std.mem.eql(u8, title, "Scaffold missing style 'QuantumFlux'")) {
            try std.testing.expect(act.get("isPreferred").?.bool);
            scaf3 = try applyActionEdit(gpa, src3, uri, act);
        }
    }
    try std.testing.expect(!saw_replace and scaf3 != null);
    const d3_scaf = try sendDocSync(&srv, gpa, uri, scaf3.?, false);
    defer gpa.free(d3_scaf);
    try std.testing.expect(std.mem.indexOf(u8, d3_scaf, "\"diagnostics\":[]") != null);
}

test "lsp_style_fixes: synthesizeSafeFix only auto-fixes unambiguous matches with distance <= 2" {
    const gpa = std.testing.allocator;

    for ([_][]const u8{
        "style CardStyle { pad: 8px }\nview V() { @dom Stack(role: Main, style: CardStyl) { Text(value: \"A\") } }\n",
        "style CardStyle { pad: 8px }\nview V() { @dom Stack(role: Main, style: CardStlye) { Text(value: \"A\") } }\n",
    }) |src| {
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        var vrep = try verify_mod.verify(gpa, src, &unit);
        defer vrep.deinit(gpa);
        var patch: ?lint_fixes.LintPatch = null;
        for (vrep.diagnostics.items) |d| if (std.mem.eql(u8, d.code, "E_UNKNOWN_STYLE")) {
            patch = try lint_fixes.synthesizeSafeFix(gpa, src, &unit, d);
        };
        try std.testing.expect(patch != null);
        var p = patch.?;
        defer p.deinit(gpa);
        try std.testing.expectEqualStrings("CardStyle", p.replacement);
    }

    for ([_][]const u8{
        "style SwitchTrackStyle { gap: 8px }\nview V() { @dom Stack(role: Main) { Text(style: SwitchBtnStyle, value: \"A\") } }\n",
        "style BtnA { pad: 4px }\nstyle BtnB { pad: 8px }\nview V() { @dom Stack(role: Main) { Text(style: BtnC, value: \"A\") } }\n",
        "style CardStyle { pad: 8px }\nview V() { @dom Stack(role: Main, style: CardStyle) { Text(style: QuantumFlux, value: \"A\") } }\n",
    }) |src| {
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        var vrep = try verify_mod.verify(gpa, src, &unit);
        defer vrep.deinit(gpa);
        var saw_diag = false;
        for (vrep.diagnostics.items) |d| if (std.mem.eql(u8, d.code, "E_UNKNOWN_STYLE")) {
            saw_diag = true;
            try std.testing.expectEqual(@as(?lint_fixes.LintPatch, null), try lint_fixes.synthesizeSafeFix(gpa, src, &unit, d));
        };
        try std.testing.expect(saw_diag);
    }
}

test "lsp_hover_extra: @embed(...) JSON-RPC hover documents compile-time embedding, relative path, and security" {
    const gpa = std.testing.allocator;
    const uri = "file:///ws/app/shader.hull";
    const src =
        \\hull P[8, ring] { v: [8]f32 }
        \\view ShaderView(p: P) {
        \\  @canvas Canvas(label: "Ocean", role: Img) {
        \\    ShaderPass(mode: "procedural", camera: Camera2D, source: p, wgsl: @embed("./shaders/ocean.wgsl"))
        \\  }
        \\}
        \\
    ;
    var srv: root.Server = .{};
    defer srv.deinit(gpa);
    const d1 = try sendDocSync(&srv, gpa, uri, src, true);
    defer gpa.free(d1);

    for ([_]u32{ 72, 82 }) |col| {
        const req = try std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"textDocument/hover\",\"params\":{{\"textDocument\":{{\"uri\":\"{s}\"}},\"position\":{{\"line\":3,\"character\":{d}}}}}}}", .{ col, uri, col });
        defer gpa.free(req);
        const resp = (try srv.handleMessage(gpa, req)).?;
        defer gpa.free(resp);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, resp, .{});
        defer parsed.deinit();
        const md = parsed.value.object.get("result").?.object.get("contents").?.object.get("value").?.string;
        try std.testing.expect(std.mem.indexOf(u8, md, "@embed(\"./shaders/ocean.wgsl\")") != null);
        try std.testing.expect(std.mem.indexOf(u8, md, "Compile-time file embedding") != null);
        try std.testing.expect(std.mem.indexOf(u8, md, "Relative path resolution") != null);
        try std.testing.expect(std.mem.indexOf(u8, md, "Path-traversal security") != null);
        try std.testing.expect(std.mem.indexOf(u8, md, "E_EMBED_PATH") != null);
    }

    const out_req = "{\"jsonrpc\":\"2.0\",\"id\":99,\"method\":\"textDocument/hover\",\"params\":{\"textDocument\":{\"uri\":\"" ++ uri ++ "\"},\"position\":{\"line\":1,\"character\":6}}}";
    const out_resp = (try srv.handleMessage(gpa, out_req)).?;
    defer gpa.free(out_resp);
    try std.testing.expect(std.mem.indexOf(u8, out_resp, "Compile-Time Embed") == null);
    try std.testing.expect(std.mem.indexOf(u8, out_resp, "ShaderView") != null);
}
