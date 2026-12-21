//! Tests for Pass 17f (`E_EMPTY_ENUM`, `E_DUPLICATE_ENUM_VARIANT`, `E_UNUSED_MACHINE`, `E_UNUSED_TABLE`)
//! and `E_A11Y_FOCUS_RING` LSP `textDocument/codeAction` + `synthesizeSafeFix` (`check/audit --fix`) quick-fixes.

const std = @import("std");
const syntax = @import("hull_syntax");
const verify_mod = @import("hull_verify");
const root = @import("root.zig");
const features = @import("lsp_features.zig");
const lint_fixes = @import("lsp_lint_fixes.zig");

const Case = struct {
    src: []const u8,
    code: []const u8,
    needle: []const u8,
    expect_sub: []const u8,
    expect_absent: ?[]const u8 = null,
    expect_pref: bool = true,
};

fn runCases(cases: []const Case) !void {
    const gpa = std.testing.allocator;
    const uri = "file:///ws/app/data_lint.hull";
    var srv: root.Server = .{};
    defer srv.deinit(gpa);

    for (cases, 0..) |c, idx| {
        var req: std.ArrayList(u8) = .empty;
        defer req.deinit(gpa);
        try req.appendSlice(gpa, "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{\"textDocument\":{\"uri\":\"" ++ uri ++ "\",\"text\":");
        try features.appendJsonEscaped(gpa, &req, c.src);
        try req.appendSlice(gpa, "}}}");
        const d1 = (try srv.handleMessage(gpa, req.items)).?;
        defer gpa.free(d1);
        try std.testing.expect(std.mem.indexOf(u8, d1, c.code) != null);

        const ca_req = try std.fmt.allocPrint(gpa, "{{\"jsonrpc\":\"2.0\",\"id\":{d},\"method\":\"textDocument/codeAction\",\"params\":{{\"textDocument\":{{\"uri\":\"{s}\"}},\"range\":{{\"start\":{{\"line\":0,\"character\":0}},\"end\":{{\"line\":30,\"character\":0}}}}}}}}", .{ idx + 1, uri });
        defer gpa.free(ca_req);
        const ca_resp = (try srv.handleMessage(gpa, ca_req)).?;
        defer gpa.free(ca_resp);
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, ca_resp, .{});
        defer parsed.deinit();

        var applied: ?[]u8 = null;
        defer if (applied) |a| gpa.free(a);
        for (parsed.value.object.get("result").?.array.items) |act| {
            if (std.mem.indexOf(u8, act.object.get("title").?.string, c.needle) == null) continue;
            try std.testing.expectEqual(c.expect_pref, act.object.get("isPreferred").?.bool);
            const ed = act.object.get("edit").?.object.get("changes").?.object.get(uri).?.array.items[0].object;
            const st, const en = .{ ed.get("range").?.object.get("start").?.object, ed.get("range").?.object.get("end").?.object };
            const bs = features.lineColToByte(c.src, @intCast(st.get("line").?.integer), @intCast(st.get("character").?.integer));
            const be = features.lineColToByte(c.src, @intCast(en.get("line").?.integer), @intCast(en.get("character").?.integer));
            applied = try std.mem.concat(gpa, u8, &.{ c.src[0..bs], ed.get("newText").?.string, c.src[be..] });
            break;
        }
        try std.testing.expect(applied != null);
        try std.testing.expect(std.mem.indexOf(u8, applied.?, c.expect_sub) != null);
        if (c.expect_absent) |abs| try std.testing.expect(std.mem.indexOf(u8, applied.?, abs) == null);

        req.clearRetainingCapacity();
        try req.appendSlice(gpa, "{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didChange\",\"params\":{\"textDocument\":{\"uri\":\"" ++ uri ++ "\"},\"contentChanges\":[{\"text\":");
        try features.appendJsonEscaped(gpa, &req, applied.?);
        try req.appendSlice(gpa, "}]}}");
        const d2 = (try srv.handleMessage(gpa, req.items)).?;
        defer gpa.free(d2);
        try std.testing.expect(std.mem.indexOf(u8, d2, "\"diagnostics\":[]") != null);
    }
}

test "lsp_data_fixes: E_EMPTY_ENUM and E_DUPLICATE_ENUM_VARIANT codeActions clear cleanly" {
    try runCases(&.{
        // E_EMPTY_ENUM: inline, spaced, pub, multi-line, comment-only
        .{ .src = "enum Empty {}\n", .code = "E_EMPTY_ENUM", .needle = "Default", .expect_sub = "enum Empty { Default }\n" },
        .{ .src = "enum Spaced {   }\n", .code = "E_EMPTY_ENUM", .needle = "Default", .expect_sub = "enum Spaced { Default }\n" },
        .{ .src = "pub enum PubEmpty {}\n", .code = "E_EMPTY_ENUM", .needle = "Default", .expect_sub = "pub enum PubEmpty { Default }\n" },
        .{ .src = "enum Multi {\n}\n", .code = "E_EMPTY_ENUM", .needle = "Default", .expect_sub = "enum Multi {\n  Default\n}\n" },
        .{ .src = "enum OnlyComment { // nothing here\n }\n", .code = "E_EMPTY_ENUM", .needle = "Default", .expect_sub = "  Default\n" },
        .{ .src = "enum WithComment {\n  // todo\n}\n", .code = "E_EMPTY_ENUM", .needle = "Default", .expect_sub = "enum WithComment {\n  // todo\n  Default\n}\n" },
        // E_DUPLICATE_ENUM_VARIANT: single-line, trailing comma, multi-line, comment, payloads, discriminants
        .{ .src = "enum Mode { A, B, A }\n", .code = "E_DUPLICATE_ENUM_VARIANT", .needle = "Remove duplicate variant `A`", .expect_sub = "enum Mode { A, B }\n" },
        .{ .src = "enum Mode { A, A, B }\n", .code = "E_DUPLICATE_ENUM_VARIANT", .needle = "Remove duplicate variant `A`", .expect_sub = "enum Mode { A, B }\n" },
        .{ .src = "enum Mode { A, B, A, }\n", .code = "E_DUPLICATE_ENUM_VARIANT", .needle = "Remove duplicate variant `A`", .expect_sub = "enum Mode { A, B }\n" },
        .{ .src = "enum Mode {\n  Idle\n  Active\n  Idle\n}\n", .code = "E_DUPLICATE_ENUM_VARIANT", .needle = "Remove duplicate variant `Idle`", .expect_sub = "enum Mode {\n  Idle\n  Active\n}\n" },
        .{ .src = "enum Mode {\n  Idle,\n  Active,\n  Idle,\n}\n", .code = "E_DUPLICATE_ENUM_VARIANT", .needle = "Remove duplicate variant `Idle`", .expect_sub = "enum Mode {\n  Idle,\n  Active,\n}\n" },
        .{ .src = "enum Mode {\n  Idle,\n  Active,\n  Idle\n}\n", .code = "E_DUPLICATE_ENUM_VARIANT", .needle = "Remove duplicate variant `Idle`", .expect_sub = "enum Mode {\n  Idle,\n  Active\n}\n" },
        .{ .src = "enum Mode {\n  Idle\n  Idle // duplicate\n}\n", .code = "E_DUPLICATE_ENUM_VARIANT", .needle = "Remove duplicate variant `Idle`", .expect_sub = "enum Mode {\n  Idle\n}\n" },
        .{ .src = "enum Msg { Ping(u32), Pong(u32), Ping(u32) }\n", .code = "E_DUPLICATE_ENUM_VARIANT", .needle = "Remove duplicate variant `Ping`", .expect_sub = "enum Msg { Ping(u32), Pong(u32) }\n" },
        .{ .src = "enum Ev { Click { x: i32 }, Click { x: i32 } }\n", .code = "E_DUPLICATE_ENUM_VARIANT", .needle = "Remove duplicate variant `Click`", .expect_sub = "enum Ev { Click { x: i32 } }\n" },
        .{ .src = "enum Code { Ok = 0, Err = 1, Ok = 2 }\n", .code = "E_DUPLICATE_ENUM_VARIANT", .needle = "Remove duplicate variant `Ok`", .expect_sub = "enum Code { Ok = 0, Err = 1 }\n" },
        .{ .src = "enum Code {\n  Ok = 0\n  Err = 1\n  Ok = 2\n}\n", .code = "E_DUPLICATE_ENUM_VARIANT", .needle = "Remove duplicate variant `Ok`", .expect_sub = "enum Code {\n  Ok = 0\n  Err = 1\n}\n" },
    });
}

test "lsp_data_fixes: E_UNUSED_MACHINE and E_UNUSED_TABLE remove or make pub cleanly" {
    const multi_machine =
        "machine Ghost {\n  initial: Idle\n  state Idle { on GO -> Done }\n  @terminal state Done {}\n}\n" ++
        "view V() { @dom Stack(role: Main) { Text(value: \"Hi\") } }\n";
    const multi_table =
        "hull DeadTbl[16, ring] persist {\n  x: [16]u32\n}\n" ++
        "view V() { @dom Stack(role: Main) { Text(value: \"Hi\") } }\n";
    const eof_table = "view V() { @dom Stack(role: Main) { Text(value: \"Hi\") } }\nhull TailDead[4] { x: [4]u32 }";

    try runCases(&.{
        .{ .src = "machine Ghost { initial: A, @terminal state A {} }\nview V() { @dom Stack(role: Main) { Text(value: \"Hi\") } }\n", .code = "E_UNUSED_MACHINE", .needle = "Remove unused machine 'Ghost'", .expect_sub = "view V()", .expect_absent = "machine Ghost" },
        .{ .src = "machine Ghost { initial: A, @terminal state A {} }\nview V() { @dom Stack(role: Main) { Text(value: \"Hi\") } }\n", .code = "E_UNUSED_MACHINE", .needle = "Make machine 'Ghost' pub", .expect_sub = "pub machine Ghost", .expect_pref = false },
        .{ .src = multi_machine, .code = "E_UNUSED_MACHINE", .needle = "Remove unused machine 'Ghost'", .expect_sub = "view V()", .expect_absent = "Ghost" },
        .{ .src = multi_machine, .code = "E_UNUSED_MACHINE", .needle = "Make machine 'Ghost' pub", .expect_sub = "pub machine Ghost", .expect_pref = false },
        .{ .src = "hull DeadTbl[16, ring] { x: [16]u32 }\nview V() { @dom Stack(role: Main) { Text(value: \"Hi\") } }\n", .code = "E_UNUSED_TABLE", .needle = "Remove unused slab 'DeadTbl'", .expect_sub = "view V()", .expect_absent = "DeadTbl" },
        .{ .src = "hull DeadTbl[16, ring] { x: [16]u32 }\nview V() { @dom Stack(role: Main) { Text(value: \"Hi\") } }\n", .code = "E_UNUSED_TABLE", .needle = "Make slab 'DeadTbl' pub", .expect_sub = "pub hull DeadTbl", .expect_pref = false },
        .{ .src = multi_table, .code = "E_UNUSED_TABLE", .needle = "Remove unused slab 'DeadTbl'", .expect_sub = "view V()", .expect_absent = "DeadTbl" },
        .{ .src = multi_table, .code = "E_UNUSED_TABLE", .needle = "Make slab 'DeadTbl' pub", .expect_sub = "pub hull DeadTbl", .expect_pref = false },
        .{ .src = eof_table, .code = "E_UNUSED_TABLE", .needle = "Remove unused slab 'TailDead'", .expect_sub = "view V()", .expect_absent = "TailDead" },
    });
}

test "lsp_data_fixes: E_A11Y_FOCUS_RING inserts focus_visible with var(--ring) or ThemeName.ring" {
    try runCases(&.{
        // Single-line hover without uses -> var(--ring)
        .{ .src = "theme T { surface: #f4f4f5, ring: #18181b }\nstyle HoverOnly { cursor: Pointer, h: 32px, hover { bg: T.surface } }\n", .code = "E_A11Y_FOCUS_RING", .needle = "var(--ring)", .expect_sub = "hover { bg: T.surface }, focus_visible { outline: None, ring: 2px var(--ring) }" },
        // Single-line hover with uses Deck -> Deck.ring
        .{ .src = "theme Deck { surface: #f4f4f5, ring: #18181b }\nstyle HoverDeck uses Deck { cursor: Pointer, h: 32px, hover { bg: Deck.surface } }\n", .code = "E_A11Y_FOCUS_RING", .needle = "Deck.ring", .expect_sub = "hover { bg: Deck.surface }, focus_visible { outline: None, ring: 2px Deck.ring }" },
        // Multi-line hover without uses -> indented var(--ring) before closing brace
        .{ .src = "theme T { surface: #f4f4f5 }\nstyle CardBtn {\n  cursor: Pointer\n  h: 32px\n  hover { bg: T.surface }\n}\n", .code = "E_A11Y_FOCUS_RING", .needle = "var(--ring)", .expect_sub = "  hover { bg: T.surface }\n  focus_visible { outline: None, ring: 2px var(--ring) }\n}\n" },
        // Multi-line hover with uses AppTheme -> indented AppTheme.ring before closing brace
        .{ .src = "theme AppTheme { surface: #f4f4f5, ring: #18181b }\nstyle ActionBtn uses AppTheme {\n  cursor: Pointer\n  h: 32px\n  hover { bg: AppTheme.surface }\n}\n", .code = "E_A11Y_FOCUS_RING", .needle = "AppTheme.ring", .expect_sub = "  hover { bg: AppTheme.surface }\n  focus_visible { outline: None, ring: 2px AppTheme.ring }\n}\n" },
        // outline: None without focus_visible (with uses Deck)
        .{ .src = "theme Deck { ring: #18181b }\nstyle FlatBtn uses Deck {\n  cursor: Pointer\n  h: 32px\n  outline: None\n}\n", .code = "E_A11Y_FOCUS_RING", .needle = "Deck.ring", .expect_sub = "  outline: None\n  focus_visible { outline: None, ring: 2px Deck.ring }\n}\n" },
        // Parameterized style with uses Deck
        .{ .src = "theme Deck { surface: #f4f4f5, ring: #18181b }\nenum Tone { Ok }\nstyle Badge(t: Tone) uses Deck { cursor: Pointer, h: 32px, hover { bg: Deck.surface } }\n", .code = "E_A11Y_FOCUS_RING", .needle = "Deck.ring", .expect_sub = "focus_visible { outline: None, ring: 2px Deck.ring }" },
        // Empty focus_visible block -> populated in place without duplicating focus_visible
        .{ .src = "theme T { surface: #f4f4f5, ring: #18181b }\nstyle EmptyFv { cursor: Pointer, h: 32px, hover { bg: T.surface }, focus_visible {\n  // empty\n} }\n", .code = "E_A11Y_FOCUS_RING", .needle = "Populate `focus_visible`", .expect_sub = "hover { bg: T.surface }, focus_visible { outline: None, ring: 2px var(--ring) } }\n" },
        // Non-empty focus_visible lacking ring/border -> inserts ring inside focus_visible
        .{ .src = "theme Deck { surface: #f4f4f5, ring: #18181b }\nstyle NoRing uses Deck { cursor: Pointer, h: 32px, outline: None, focus_visible { bg: Deck.surface } }\n", .code = "E_A11Y_FOCUS_RING", .needle = "ring: 2px Deck.ring", .expect_sub = "focus_visible { bg: Deck.surface, ring: 2px Deck.ring }" },
    });
}

test "lsp_data_fixes: synthesizeSafeFix (slab check/audit --fix path) repairs to 0 diagnostics and leaves E_UNUSED_* interactive" {
    const gpa = std.testing.allocator;
    var cur = try gpa.dupe(u8,
        \\theme Deck { surface: #f4f4f5, ring: #18181b }
        \\enum Empty {}
        \\enum Tri { A, A, A }
        \\style HoverPlain { cursor: Pointer, h: 32px, hover { bg: Deck.surface } }
        \\style HoverThemed uses Deck {
        \\  cursor: Pointer
        \\  h: 32px
        \\  hover { bg: Deck.surface }
        \\}
        \\
    );
    defer gpa.free(cur);

    var applied_count: usize = 0;
    var pass: usize = 0;
    while (pass < 8) : (pass += 1) {
        var unit = try syntax.parseUnit(gpa, cur);
        defer unit.deinit(gpa);
        var vrep = try verify_mod.verify(gpa, cur, &unit);
        defer vrep.deinit(gpa);
        if (vrep.diagnostics.items.len == 0) break;

        var patch_opt: ?lint_fixes.LintPatch = null;
        for (vrep.diagnostics.items) |d| {
            if (try lint_fixes.synthesizeSafeFix(gpa, cur, &unit, d)) |p| { patch_opt = p; break; }
        }
        var p = patch_opt orelse break;
        defer p.deinit(gpa);
        const next = try std.mem.concat(gpa, u8, &.{ cur[0..p.bs], p.replacement, cur[p.be..] });
        gpa.free(cur);
        cur = next;
        applied_count += 1;
    }

    try std.testing.expectEqual(@as(usize, 5), applied_count);
    try std.testing.expect(std.mem.indexOf(u8, cur, "enum Empty { Default }") != null);
    try std.testing.expect(std.mem.indexOf(u8, cur, "enum Tri { A }") != null);
    try std.testing.expect(std.mem.indexOf(u8, cur, "focus_visible { outline: None, ring: 2px var(--ring) }") != null);
    try std.testing.expect(std.mem.indexOf(u8, cur, "focus_visible { outline: None, ring: 2px Deck.ring }") != null);

    var final_unit = try syntax.parseUnit(gpa, cur);
    defer final_unit.deinit(gpa);
    var final_vrep = try verify_mod.verify(gpa, cur, &final_unit);
    defer final_vrep.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), final_unit.parse.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 0), final_vrep.diagnostics.items.len);

    // E_UNUSED_MACHINE / E_UNUSED_TABLE stay interactive-only in synthesizeSafeFix (matching E_UNUSED_STYLE / E_UNUSED_ACTION).
    const unused_src =
        "machine Ghost { initial: A, @terminal state A {} }\n" ++
        "hull DeadTbl[4] { x: [4]u32 }\n" ++
        "view V() { @dom Stack(role: Main) { Text(value: \"Hi\") } }\n";
    var unused_unit = try syntax.parseUnit(gpa, unused_src);
    defer unused_unit.deinit(gpa);
    var unused_vrep = try verify_mod.verify(gpa, unused_src, &unused_unit);
    defer unused_vrep.deinit(gpa);
    try std.testing.expect(unused_vrep.hasCode("E_UNUSED_MACHINE") and unused_vrep.hasCode("E_UNUSED_TABLE"));
    for (unused_vrep.diagnostics.items) |d| try std.testing.expectEqual(@as(?lint_fixes.LintPatch, null), try lint_fixes.synthesizeSafeFix(gpa, unused_src, &unused_unit, d));
}
