//! End-to-end tests for `hull audit --fix` and `hull audit --json --fix`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const cmd_audit = @import("cmd_audit.zig");

const BROKEN_UNFORMATTED =
    \\style   Card   {
    \\    w: 360px
    \\    display: Grid
    \\    dir: Row
    \\    gap: 8px
    \\}
    \\view   App()   {
    \\    @dom   Stack(dir: Col, pad: 16px, gap: 8px, role: Main, style: Card)   {
    \\        Button(label: "Save")
    \\        Input(placeholder: "Email", type: "email")
    \\        Stack(tabindex: 5) { Text(value: "Focus") }
    \\        Img(src: "/hero.png")
    \\    }
    \\}
    \\
;

const EXPECTED_CODES = [_][]const u8{
    "E_FIXED_MOBILE_WIDTH",
    "E_CONFLICTING_LAYOUT",
    "E_DEAD_CONTROL",
    "E_MISSING_LABEL",
    "E_POSITIVE_TABINDEX",
    "E_IMG_ALT",
};

test "slab audit --fix repairs unformatted broken file to 5/5 PASS and subsequent audit passes" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-audit-fix-human" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/broken.hull";
    try sys.writeFile(io, fpath, BROKEN_UNFORMATTED);

    var aw_before: Io.Writer.Allocating = .init(gpa);
    defer aw_before.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_audit.runAudit(io, gpa, &.{fpath}, &aw_before.writer, null));
    const before = aw_before.written();
    try std.testing.expect(std.mem.indexOf(u8, before, "audit[FAIL]") != null);
    try std.testing.expect(std.mem.indexOf(u8, before, "fmt=FAIL") != null);
    for (EXPECTED_CODES) |code| try std.testing.expect(std.mem.indexOf(u8, before, code) != null);

    var aw_fix: Io.Writer.Allocating = .init(gpa);
    defer aw_fix.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_audit.runAudit(io, gpa, &.{ "--fix", fpath }, &aw_fix.writer, null));
    const fix_out = aw_fix.written();
    try std.testing.expect(std.mem.indexOf(u8, fix_out, "fixed ") != null);
    try std.testing.expect(std.mem.indexOf(u8, fix_out, "formatted ") != null);
    try std.testing.expect(std.mem.indexOf(u8, fix_out, "audit[PASS]") != null);
    try std.testing.expect(std.mem.indexOf(u8, fix_out, "fmt=PASS verify=PASS(0) budget=PASS(") != null);
    try std.testing.expect(std.mem.indexOf(u8, fix_out, "layout=PASS(375/768/1280)") != null);
    for (EXPECTED_CODES) |code| try std.testing.expect(std.mem.indexOf(u8, fix_out, code) != null);

    var aw_after: Io.Writer.Allocating = .init(gpa);
    defer aw_after.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_audit.runAudit(io, gpa, &.{fpath}, &aw_after.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_after.written(), "audit[PASS]") != null);
}

test "slab audit --json --fix emits valid JSON with ok:true, formatted_in_place:true, fixes_applied, and 5/5 gates" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-audit-fix-json" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/broken_json.hull";
    try sys.writeFile(io, fpath, BROKEN_UNFORMATTED);

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_audit.runAudit(io, gpa, &.{ "--json", "--fix", fpath }, &aw.writer, null));

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    const gates = root.get("gates").?.object;
    try std.testing.expect(root.get("ok").?.bool);
    try std.testing.expect(root.get("formatted_in_place").?.bool);
    const fixes = root.get("fixes_applied").?.array.items;
    try std.testing.expect(fixes.len >= EXPECTED_CODES.len);
    for (EXPECTED_CODES) |code| {
        var found = false;
        for (fixes) |f| if (std.mem.eql(u8, f.object.get("code").?.string, code)) {
            found = true;
            break;
        };
        try std.testing.expect(found);
    }
    for ([_][]const u8{ "fmt", "verify", "budget", "layout", "caps" }) |g| {
        try std.testing.expect(gates.get(g).?.object.get("ok").?.bool);
    }

    // Re-running `--json --fix` on the now-clean file is idempotent.
    var aw2: Io.Writer.Allocating = .init(gpa);
    defer aw2.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_audit.runAudit(io, gpa, &.{ "--json", "--fix", fpath }, &aw2.writer, null));
    var p2 = try std.json.parseFromSlice(std.json.Value, gpa, aw2.written(), .{});
    defer p2.deinit();
    try std.testing.expect(p2.value.object.get("ok").?.bool);
    try std.testing.expect(!p2.value.object.get("formatted_in_place").?.bool);
    try std.testing.expectEqual(@as(usize, 0), p2.value.object.get("fixes_applied").?.array.items.len);
}

test "slab audit --fix --seal=pure never weakens capability seals on @dom file" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-audit-fix-seal" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/dom_seal.hull";
    try sys.writeFile(io, fpath, "view   SealApp()   {\n    @dom   Stack(dir: Col, pad: 16px, role: Main)   {\n        Button(label: \"Click\")\n    }\n}\n");

    var aw_h: Io.Writer.Allocating = .init(gpa);
    defer aw_h.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_audit.runAudit(io, gpa, &.{ "--fix", "--seal=pure", fpath }, &aw_h.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_h.written(), "audit[FAIL]") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_h.written(), "caps=FAIL(") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_h.written(), "E_CAP_ESCALATION") != null);

    var aw_j: Io.Writer.Allocating = .init(gpa);
    defer aw_j.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_audit.runAudit(io, gpa, &.{ "--json", "--fix", "--seal=pure", fpath }, &aw_j.writer, null));
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw_j.written(), .{});
    defer parsed.deinit();
    const root = parsed.value.object;
    const gates = root.get("gates").?.object;
    try std.testing.expect(!root.get("ok").?.bool);
    try std.testing.expect(gates.get("fmt").?.object.get("ok").?.bool);
    try std.testing.expect(gates.get("verify").?.object.get("ok").?.bool);
    try std.testing.expect(!gates.get("caps").?.object.get("ok").?.bool);
    try std.testing.expectEqualStrings("E_CAP_ESCALATION", gates.get("caps").?.object.get("code").?.string);
}

test "slab audit fails layout gate on overflowing fixed-width mobile widget" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-audit-layout" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/overflow.hull";
    try sys.writeFile(io, fpath, "view OverflowApp() {\n  @dom Stack(dir: Col, pad: 16px, gap: 8px, role: Main) {\n    Button(id: \"wide\", label: \"Wide Button\", w: 600px)\n  }\n}\n");

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_audit.runAudit(io, gpa, &.{ "--json", fpath }, &aw.writer, null));
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    const lay = parsed.value.object.get("gates").?.object.get("layout").?.object;
    try std.testing.expect(!parsed.value.object.get("ok").?.bool and !lay.get("ok").?.bool and lay.get("overflow").?.integer > 0);
}

test "slab audit passes all 5 gates on tests/fixtures/counter.hull and tests/fixtures/gpu_compute_flow.hull (human + valid JSON)" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    for ([_][]const u8{ "tests/fixtures/counter.hull", "tests/fixtures/gpu_compute_flow.hull" }) |target| {
        var aw_h: Io.Writer.Allocating = .init(gpa);
        defer aw_h.deinit();
        try std.testing.expectEqual(@as(u8, 0), try cmd_audit.runAudit(io, gpa, &.{target}, &aw_h.writer, null));
        try std.testing.expect(std.mem.indexOf(u8, aw_h.written(), "audit[PASS]") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw_h.written(), "fmt=PASS verify=PASS(0) budget=PASS(") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw_h.written(), "layout=PASS(375/768/1280)") != null);

        var aw_j: Io.Writer.Allocating = .init(gpa);
        defer aw_j.deinit();
        try std.testing.expectEqual(@as(u8, 0), try cmd_audit.runAudit(io, gpa, &.{ "--json", target }, &aw_j.writer, null));
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw_j.written(), .{});
        defer parsed.deinit();
        const root = parsed.value.object;
        const gates = root.get("gates").?.object;
        try std.testing.expect(root.get("ok").?.bool and std.mem.eql(u8, target, root.get("file").?.string));
        try std.testing.expect(gates.get("fmt").?.object.get("ok").?.bool);
        try std.testing.expect(gates.get("verify").?.object.get("ok").?.bool and gates.get("verify").?.object.get("error_count").?.integer == 0);
        try std.testing.expect(gates.get("budget").?.object.get("ok").?.bool and gates.get("layout").?.object.get("ok").?.bool and gates.get("caps").?.object.get("ok").?.bool);
    }
}

test "slab audit fails fmt gate on unformatted source with exit 1 and valid JSON" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-audit-fmt" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/ugly.hull";
    try sys.writeFile(io, fpath, "hull   Ugly   {   x:i32   }\n");

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_audit.runAudit(io, gpa, &.{ "--json", fpath }, &aw.writer, null));
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    const fmt_gate = parsed.value.object.get("gates").?.object.get("fmt").?.object;
    try std.testing.expect(!parsed.value.object.get("ok").?.bool and !fmt_gate.get("ok").?.bool and fmt_gate.get("diff_line").?.integer >= 1);
}

test "slab audit fails caps gate when --seal=pure is violated by @dom or @canvas module" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_audit.runAudit(io, gpa, &.{ "--json", "--seal=pure", "tests/fixtures/gpu_compute_flow.hull" }, &aw.writer, null));
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    const caps = parsed.value.object.get("gates").?.object.get("caps").?.object;
    try std.testing.expect(!parsed.value.object.get("ok").?.bool and !caps.get("ok").?.bool);
    try std.testing.expectEqualStrings("E_CAP_ESCALATION", caps.get("code").?.string);
    try std.testing.expect(caps.get("escalated").?.array.items.len >= 2);
}
