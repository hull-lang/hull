//! Unit tests for `cmd_fmt_check.zig` (`hull check --json`, `--fix`, `--layout`).

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const cmd_fmt_check = @import("cmd_fmt_check.zig");

test "runCheck --json escapes strings, emits fix, honors .config.hull, and --fix repairs contrast" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-check-json" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/bad.hull";
    try sys.writeFile(io, fpath, "theme Bad {\n  bg: #ffffff\n  fg: #a1a1aa\n}\n");

    var aw1: Io.Writer.Allocating = .init(gpa);
    defer aw1.deinit();
    const rc1 = try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", fpath }, &aw1.writer, null);
    try std.testing.expectEqual(@as(u8, 1), rc1);
    const j1 = aw1.written();
    try std.testing.expect(std.mem.indexOf(u8, j1, "\"ok\":false") != null);
    try std.testing.expect(std.mem.indexOf(u8, j1, "\"code\":\"E_A11Y_CONTRAST\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, j1, "\"replacement\":\"#000000\"") != null);

    // .config.hull contrast: "off" disables contrast check
    try sys.writeFile(io, dir ++ "/.config.hull", "config {\n  a11y { contrast: \"off\" }\n}\n");
    var aw2: Io.Writer.Allocating = .init(gpa);
    defer aw2.deinit();
    const rc2 = try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", fpath }, &aw2.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc2);
    try std.testing.expect(std.mem.indexOf(u8, aw2.written(), "\"ok\":true") != null);

    // Re-enable AA and verify --fix repairs the file cleanly
    try sys.writeFile(io, dir ++ "/.config.hull", "config {\n  a11y { contrast: \"aa\" }\n}\n");
    var aw3: Io.Writer.Allocating = .init(gpa);
    defer aw3.deinit();
    const rc3 = try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", "--fix", fpath }, &aw3.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc3);
    try std.testing.expect(std.mem.indexOf(u8, aw3.written(), "\"ok\":true") != null);
}

test "runCheck --layout proves 375/768/1280 geometry and returns exit 1 on layout violations" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-check-layout" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const good_path = dir ++ "/good.hull";
    try sys.writeFile(io, good_path,
        \\view GoodApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 8px, role: Main) {
        \\    Button(id: "ok", label: "Continue", type: Submit)
        \\  }
        \\}
    );
    var aw_ok: Io.Writer.Allocating = .init(gpa);
    defer aw_ok.deinit();
    const rc_ok = try cmd_fmt_check.runCheck(io, gpa, &.{ "--layout", good_path }, &aw_ok.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_ok);
    try std.testing.expect(std.mem.indexOf(u8, aw_ok.written(), "layout[PASS]") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_ok.written(), "mobile") != null);

    const bad_path = dir ++ "/bad.hull";
    try sys.writeFile(io, bad_path,
        \\view BadApp() {
        \\  @dom Stack(dir: Col, pad: 16px, gap: 8px, role: Main) {
        \\    Button(id: "wide", label: "Wide", w: 600px)
        \\    Button(id: "tiny", label: "x", w: 12px, h: 12px)
        \\  }
        \\}
    );
    var aw_bad: Io.Writer.Allocating = .init(gpa);
    defer aw_bad.deinit();
    const rc_bad = try cmd_fmt_check.runCheck(io, gpa, &.{ "--layout", "--json", bad_path }, &aw_bad.writer, null);
    try std.testing.expectEqual(@as(u8, 1), rc_bad);
    const out = aw_bad.written();
    try std.testing.expect(std.mem.indexOf(u8, out, "\"ok\":false") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "E_LAYOUT_OVERFLOW") != null);
    try std.testing.expect(std.mem.indexOf(u8, out, "E_LAYOUT_TAP_TARGET") != null);
}
