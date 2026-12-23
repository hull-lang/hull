//! CLI integration tests for `W_FILE_TOO_LARGE` and `.config.hull` `lint.max_file_lines`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const cmd_fmt_check = @import("cmd_fmt_check.zig");
const cmd_build = @import("cmd_build.zig");

fn writePaddedHull(io: Io, gpa: std.mem.Allocator, path: []const u8, header: []const u8, total_lines: usize) !void {
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    try buf.appendSlice(gpa, header);
    var lines: usize = 0;
    for (header) |c| if (c == '\n') { lines += 1; };
    while (lines < total_lines) : (lines += 1) {
        try buf.appendSlice(gpa, "// pad\n");
    }
    try sys.writeFile(io, path, buf.items);
}

test "W_FILE_TOO_LARGE: default 500-line warning is non-blocking in check & build and configurable via .config.hull" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-file-size-cli" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    // 1. Single file <= 500 lines: 0 warnings.
    const f_ok = dir ++ "/ok500.hull";
    try writePaddedHull(io, gpa, f_ok, "hull Ok500 {\n  x: u32\n}\n", 500);
    var aw_ok: Io.Writer.Allocating = .init(gpa);
    defer aw_ok.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", f_ok }, &aw_ok.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_ok.written(), "\"ok\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_ok.written(), "\"diagnostics\":[]") != null);

    // 2. Single file > 500 lines: emits W_FILE_TOO_LARGE warning, exit 0 (non-blocking), actionable tip, and `hull build` still succeeds.
    const f_big = dir ++ "/big600.hull";
    try writePaddedHull(io, gpa, f_big, "hull Big600 {\n  x: u32\n}\npub action bump() effects pure {\n  Big600.x += 1\n}\n", 600);
    var aw_big: Io.Writer.Allocating = .init(gpa);
    defer aw_big.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", f_big }, &aw_big.writer, null));
    const j_big = aw_big.written();
    try std.testing.expect(std.mem.indexOf(u8, j_big, "\"ok\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_big, "\"code\":\"W_FILE_TOO_LARGE\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_big, "\"severity\":\"warning\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_big, "\"line\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_big, "schema.hull") != null);

    var aw_bld: Io.Writer.Allocating = .init(gpa);
    defer aw_bld.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ f_big, "--target=wasm", "--out=" ++ dir ++ "/out" }, &aw_bld.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bld.written(), "warning[W_FILE_TOO_LARGE]") != null);

    // 3. `.config.hull` with `lint { max_file_lines: 0 }`: disables W_FILE_TOO_LARGE completely on 600-line file.
    try sys.writeFile(io, dir ++ "/.config.hull", "config {\n  lint {\n    max_file_lines: 0\n  }\n}\n");
    var aw_off: Io.Writer.Allocating = .init(gpa);
    defer aw_off.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", f_big }, &aw_off.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_off.written(), "W_FILE_TOO_LARGE") == null);
    try std.testing.expect(std.mem.indexOf(u8, aw_off.written(), "\"diagnostics\":[]") != null);

    // 4. `.config.hull` with `lint { max_file_lines: 100 }`: warns on 120-line file, clean on 80-line file.
    try sys.writeFile(io, dir ++ "/.config.hull", "config {\n  lint {\n    max_file_lines: 100\n  }\n}\n");
    const f_120 = dir ++ "/mid120.hull";
    const f_80 = dir ++ "/small80.hull";
    try writePaddedHull(io, gpa, f_120, "hull Mid120 {\n  x: u32\n}\n", 120);
    try writePaddedHull(io, gpa, f_80, "hull Small80 {\n  x: u32\n}\n", 80);

    var aw_120: Io.Writer.Allocating = .init(gpa);
    defer aw_120.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", f_120 }, &aw_120.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_120.written(), "\"code\":\"W_FILE_TOO_LARGE\"") != null);

    var aw_80: Io.Writer.Allocating = .init(gpa);
    defer aw_80.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", f_80 }, &aw_80.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_80.written(), "W_FILE_TOO_LARGE") == null);
}

test "W_FILE_TOO_LARGE: per-module counting across `use` imports maps warning to offending module line 1" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-file-size-multi" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    // 3 files x 300 lines = 900 total lines -> 0 W_FILE_TOO_LARGE warnings!
    try writePaddedHull(io, gpa, dir ++ "/schema.hull", "hull Schema {\n  a: u32\n}\n", 300);
    try writePaddedHull(io, gpa, dir ++ "/physics.hull", "use \"./schema.hull\"\nhull Phys {\n  b: u32\n}\n", 300);
    try writePaddedHull(io, gpa, dir ++ "/main.hull", "use \"./physics.hull\"\nhull App {\n  c: u32\n}\n", 300);

    var aw_multi_ok: Io.Writer.Allocating = .init(gpa);
    defer aw_multi_ok.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", dir ++ "/main.hull" }, &aw_multi_ok.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_multi_ok.written(), "W_FILE_TOO_LARGE") == null);

    // Imported module `heavy.hull` exceeds 500 lines while `entry.hull` is tiny -> warning maps to heavy.hull:1:1!
    try writePaddedHull(io, gpa, dir ++ "/heavy.hull", "hull Heavy {\n  h: u32\n}\n", 520);
    try sys.writeFile(io, dir ++ "/entry.hull", "use \"./heavy.hull\"\nhull Entry {\n  e: u32\n}\n");

    var aw_heavy: Io.Writer.Allocating = .init(gpa);
    defer aw_heavy.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", dir ++ "/entry.hull" }, &aw_heavy.writer, null));
    const j_heavy = aw_heavy.written();
    try std.testing.expect(std.mem.indexOf(u8, j_heavy, "\"ok\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_heavy, "\"code\":\"W_FILE_TOO_LARGE\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_heavy, "heavy.hull") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_heavy, "\"line\":1,\"col\":1") != null);
}

test "W_FILE_TOO_LARGE skips canonical node_modules entries and load-error JSON emits severity" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-file-size-ext" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir ++ "/node_modules/ext");
    try sys.ensureDir(io, dir ++ "/src/core");

    // 1. Single-file entry inside node_modules/ with 600 lines is skipped via canonical path.
    const ext_big = dir ++ "/node_modules/ext/big.hull";
    try writePaddedHull(io, gpa, ext_big, "hull ExtBig {\n  x: u32\n}\n", 600);
    var aw_ext: Io.Writer.Allocating = .init(gpa);
    defer aw_ext.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", ext_big }, &aw_ext.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_ext.written(), "W_FILE_TOO_LARGE") == null);

    // 2. Load error (E_LAYER_IMPORT) includes "severity":"error" in JSON output.
    try sys.writeFile(io, dir ++ "/.config.hull", "config {\n  layers {\n    layer core { dir: \"src/core\", allow: [\"self\"] }\n    layer app { dir: \"src\", allow: [\"core\", \"self\"] }\n  }\n}\n");
    try sys.writeFile(io, dir ++ "/src/app.hull", "hull App {\n  x: u32\n}\n");
    try sys.writeFile(io, dir ++ "/src/core/bad.hull", "use \"../app.hull\"\nhull Core {\n  y: u32\n}\n");
    var aw_layer: Io.Writer.Allocating = .init(gpa);
    defer aw_layer.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", dir ++ "/src/core/bad.hull" }, &aw_layer.writer, null));
    const j_layer = aw_layer.written();
    try std.testing.expect(std.mem.indexOf(u8, j_layer, "\"code\":\"E_LAYER_IMPORT\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, j_layer, "\"severity\":\"error\"") != null);
}
