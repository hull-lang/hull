//! CLI `--fix` / `--json --fix` end-to-end tests for Pass 17e (`E_CONFLICTING_LAYOUT`, `E_INVALID_WINDOW`).

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const cmd_fmt_check = @import("cmd_fmt_check.zig");

test "slab check --json --fix repairs Pass 17e E_CONFLICTING_LAYOUT and E_INVALID_WINDOW to ok:true" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-check-fix-perf-json" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/perf_broken.hull";
    try sys.writeFile(io, fpath,
        \\hull R[8, ring] { x: [8]u32 }
        \\style GridCard {
        \\  display: Grid
        \\  dir: Row
        \\  gap: 8px
        \\}
        \\style ZeroBox {
        \\  w: 0px
        \\  h: 24px
        \\}
        \\style ZeroTall {
        \\  w: 24px
        \\  h: 0px
        \\}
        \\style SubGrid {
        \\  display: Grid
        \\  hover { dir: Col }
        \\}
        \\view App(r: R) {
        \\  @dom Stack(role: Main, style: GridCard) {
        \\    Stack(style: ZeroBox) { Text(value: "A") }
        \\    Stack(style: ZeroTall) { Text(value: "B") }
        \\    Stack(style: SubGrid) {
        \\      each row in r @window(slots: 0, row_height: 0px) { Text(value: r.x[row.slot]) }
        \\      each row2 in r @window(slots: -2, row_height: 0) { Text(value: r.x[row2.slot]) }
        \\    }
        \\  }
        \\}
        \\
    );

    var aw_before: Io.Writer.Allocating = .init(gpa);
    defer aw_before.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", fpath }, &aw_before.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_before.written(), "E_CONFLICTING_LAYOUT") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_before.written(), "E_INVALID_WINDOW") != null);

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", "--fix", fpath }, &aw.writer, null));

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expect(obj.get("ok").?.bool);
    try std.testing.expectEqual(@as(usize, 0), obj.get("diagnostics").?.array.items.len);
    const fixes = obj.get("fixes_applied").?.array.items;
    try std.testing.expectEqual(@as(usize, 8), fixes.len);
    for ([_][]const u8{ "E_CONFLICTING_LAYOUT", "E_INVALID_WINDOW" }) |code| {
        var found = false;
        for (fixes) |f| if (std.mem.eql(u8, f.object.get("code").?.string, code)) { found = true; break; };
        try std.testing.expect(found);
    }

    const patched = try sys.readFileAlloc(io, gpa, fpath);
    defer gpa.free(patched);
    try std.testing.expect(std.mem.indexOf(u8, patched, "dir: Row") == null);
    try std.testing.expect(std.mem.indexOf(u8, patched, "dir: Col") == null);
    try std.testing.expect(std.mem.indexOf(u8, patched, "w: 0px") == null);
    try std.testing.expect(std.mem.indexOf(u8, patched, "h: 0px") == null);
    for ([_][]const u8{
        "style GridCard {\n  display: Grid\n  gap: 8px\n}",
        "style ZeroBox {\n  h: 24px\n}",
        "style ZeroTall {\n  w: 24px\n}",
        "hover { }",
        "@window(slots: 16, row_height: 36px)",
    }) |sub| try std.testing.expect(std.mem.indexOf(u8, patched, sub) != null);

    var aw2: Io.Writer.Allocating = .init(gpa);
    defer aw2.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", fpath }, &aw2.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw2.written(), "\"ok\":true") != null and std.mem.indexOf(u8, aw2.written(), "\"diagnostics\":[]") != null);
}

test "slab check --fix human mode repairs Pass 17e E_CONFLICTING_LAYOUT and E_INVALID_WINDOW and exits 0" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-check-fix-perf-human" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/perf_human.hull";
    try sys.writeFile(io, fpath,
        \\hull R[8, ring] { x: [8]u32 }
        \\style GridS { display: Grid, dir: Row }
        \\view App(r: R) {
        \\  @dom Stack(role: Main, style: GridS) {
        \\    each row in r @window(slots: 0, row_height: 36px) { Text(value: r.x[row.slot]) }
        \\  }
        \\}
        \\
    );

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--fix", fpath }, &aw.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "applied 2 patch(es)") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "fix[E_CONFLICTING_LAYOUT]") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "fix[E_INVALID_WINDOW]") != null);

    var aw2: Io.Writer.Allocating = .init(gpa);
    defer aw2.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{fpath}, &aw2.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw2.written(), "ok ") != null);
}

test "slab check --json --fix repairs Pass 17d E_IMG_ALT, E_UNSAFE_HREF, E_HEADING_SKIP to ok:true" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-check-fix-a11y" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/a11y_broken.hull";
    try sys.writeFile(io, fpath,
        "view App() {\n  @dom Stack(role: Main) {\n" ++
            "    Heading(level: 0, label: \"Zero\")\n    Heading(level: 4, label: \"Mid\")\n    Heading(level: 7, label: \"High\")\n" ++
            "    Img(src: \"/hero.png\")\n    Image(src: \"/icon.png\", alt: \"\")\n" ++
            "    Link(href: \"javascript:alert(1)\", label: \"Docs\")\n    Card(href: \" DATA:TEXT/HTML,<script>x</script>\")\n  }\n}\n",
    );

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", "--fix", fpath }, &aw.writer, null));
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expect(obj.get("ok").?.bool);
    try std.testing.expectEqual(@as(usize, 0), obj.get("diagnostics").?.array.items.len);
    const fixes = obj.get("fixes_applied").?.array.items;
    for ([_][]const u8{ "E_IMG_ALT", "E_UNSAFE_HREF", "E_HEADING_SKIP" }) |code| {
        var found = false;
        for (fixes) |f| if (std.mem.eql(u8, f.object.get("code").?.string, code)) { found = true; break; };
        try std.testing.expect(found);
    }

    const patched = try sys.readFileAlloc(io, gpa, fpath);
    defer gpa.free(patched);
    for ([_][]const u8{
        "Heading(level: 1, label: \"Zero\")", "Heading(level: 2, label: \"Mid\")", "Heading(level: 3, label: \"High\")",
        "Img(src: \"/hero.png\", alt: \"Image\")", "Image(src: \"/icon.png\", alt: \"Image\")",
        "Link(href: \"/\", label: \"Docs\")", "Card(href: \"/\")",
    }) |sub| try std.testing.expect(std.mem.indexOf(u8, patched, sub) != null);

    var aw2: Io.Writer.Allocating = .init(gpa);
    defer aw2.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", fpath }, &aw2.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw2.written(), "\"ok\":true") != null and std.mem.indexOf(u8, aw2.written(), "\"diagnostics\":[]") != null);
}

test "slab check --json --fix repairs E_RAW_STYLE_TOKEN hex colors cleanly" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-check-fix-raw-token" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/raw_hex.hull";
    try sys.writeFile(io, fpath,
        \\theme Palette {
        \\  bg: #ffffff
        \\  fg: #09090b
        \\  surface: #f4f4f5
        \\  primary: #2563eb
        \\}
        \\style RawBox uses Palette {
        \\  bg: #ff0000
        \\}
        \\view App() {
        \\  @dom Stack(role: Main, style: RawBox) { Text(value: "Hi") }
        \\}
        \\
    );

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", "--fix", fpath }, &aw.writer, null));
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    try std.testing.expect(parsed.value.object.get("ok").?.bool);
    const fixes = parsed.value.object.get("fixes_applied").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), fixes.len);
    try std.testing.expectEqualStrings("E_RAW_STYLE_TOKEN", fixes[0].object.get("code").?.string);
}
