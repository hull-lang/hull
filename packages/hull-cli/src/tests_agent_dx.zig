//! Regression tests for Agent-DX CLI contracts:
//! - Structured `E_EMBED_PATH` line/col/tip in `check --json` and `audit --json`
//! - Full diagnostic `tip`/`byte_span`/`fix` parity in `audit --json`
//! - `audit --fix` mobile-width (`w: 600px`) 5/5 gate pass & syntax-error non-mutation
//! - `@embed(...)` preservation under `--fix`
//! - `fmt --check --json` and `test --json` multi-file JSON array + arg errors

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const cmd_fmt_check = @import("cmd_fmt_check.zig");
const cmd_audit = @import("cmd_audit.zig");
const cmd_build = @import("cmd_build.zig");
const cmd_test_dev = @import("cmd_test_dev.zig");

test "agent-dx: @embed traversal reports E_EMBED_PATH with exact line/col/tip in check and audit JSON" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-dx-embed" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir ++ "/sub");
    try sys.writeFile(io, dir ++ "/sub/.config.hull", "config {}\n");
    const fpath = dir ++ "/sub/app.hull";
    try sys.writeFile(io, fpath, "hull S {\n  src: Str\n}\naction load(s: mut S) effects pure {\n  s.src = @embed(\"../secret.txt\")\n}\n");

    var aw_c: Io.Writer.Allocating = .init(gpa);
    defer aw_c.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", fpath }, &aw_c.writer, null));
    var pc = try std.json.parseFromSlice(std.json.Value, gpa, aw_c.written(), .{});
    defer pc.deinit();
    const dc = pc.value.object.get("diagnostics").?.array.items[0].object;
    try std.testing.expectEqualStrings("E_EMBED_PATH", dc.get("code").?.string);
    try std.testing.expectEqual(@as(i64, 5), dc.get("line").?.integer);
    try std.testing.expect(dc.get("col").?.integer >= 1);
    try std.testing.expect(dc.get("tip").?.string.len > 0);

    var aw_a: Io.Writer.Allocating = .init(gpa);
    defer aw_a.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_audit.runAudit(io, gpa, &.{ "--json", fpath }, &aw_a.writer, null));
    var pa = try std.json.parseFromSlice(std.json.Value, gpa, aw_a.written(), .{});
    defer pa.deinit();
    const ea = pa.value.object.get("error").?.object;
    try std.testing.expectEqualStrings("E_EMBED_PATH", ea.get("code").?.string);
    try std.testing.expectEqual(@as(i64, 5), ea.get("line").?.integer);
    try std.testing.expect(ea.get("tip").?.string.len > 0);
}

test "agent-dx: audit --json emits tip/byte_span, --fix repairs w:600px to 5/5 pass, and never mutates broken syntax" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-dx-audit" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const wide = dir ++ "/wide.hull";
    try sys.writeFile(io, wide, "style Wide {\n  w: 600px\n}\nview App() {\n  @dom Stack(dir: Col, pad: 16px, role: Main, style: Wide) {\n    Text(value: \"Hi\")\n  }\n}\n");
    var aw_b: Io.Writer.Allocating = .init(gpa);
    defer aw_b.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_audit.runAudit(io, gpa, &.{ "--json", wide }, &aw_b.writer, null));
    var pb = try std.json.parseFromSlice(std.json.Value, gpa, aw_b.written(), .{});
    defer pb.deinit();
    const d0 = pb.value.object.get("gates").?.object.get("verify").?.object.get("diagnostics").?.array.items[0].object;
    try std.testing.expect(d0.get("tip").?.string.len > 0);
    try std.testing.expect(d0.get("byte_span") != null);

    var aw_f: Io.Writer.Allocating = .init(gpa);
    defer aw_f.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_audit.runAudit(io, gpa, &.{ "--json", "--fix", wide }, &aw_f.writer, null));
    var pf = try std.json.parseFromSlice(std.json.Value, gpa, aw_f.written(), .{});
    defer pf.deinit();
    try std.testing.expect(pf.value.object.get("ok").?.bool);

    const broken = dir ++ "/broken.hull";
    const broken_src = "hull   Broken   {   x:i32\n";
    try sys.writeFile(io, broken, broken_src);
    var aw_s: Io.Writer.Allocating = .init(gpa);
    defer aw_s.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_audit.runAudit(io, gpa, &.{ "--json", "--fix", broken }, &aw_s.writer, null));
    const after = try sys.readFileAlloc(io, gpa, broken);
    defer gpa.free(after);
    try std.testing.expectEqualStrings(broken_src, after);
}

test "agent-dx: fmt --json and test --json multi-file emit strict valid JSON" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-dx-fmt-test" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const f1 = dir ++ "/a.hull";
    const f2 = dir ++ "/b.hull";
    try sys.writeFile(io, f1, "hull   A   {   x:i32   }\n");
    try sys.writeFile(io, f2, "hull B {\n  y: i32\n}\n");

    var aw_fmt: Io.Writer.Allocating = .init(gpa);
    defer aw_fmt.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runFmt(io, gpa, &.{ "--check", "--json", f1 }, &aw_fmt.writer, null));
    var pfmt = try std.json.parseFromSlice(std.json.Value, gpa, aw_fmt.written(), .{});
    defer pfmt.deinit();
    try std.testing.expect(!pfmt.value.object.get("ok").?.bool);
    try std.testing.expect(pfmt.value.object.get("needs_format").?.bool);

    var aw_t: Io.Writer.Allocating = .init(gpa);
    defer aw_t.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_test_dev.runTest(io, gpa, &.{ "--json", f1, f2 }, &aw_t.writer, null));
    var pt = try std.json.parseFromSlice(std.json.Value, gpa, aw_t.written(), .{});
    defer pt.deinit();
    try std.testing.expectEqual(@as(usize, 2), pt.value.array.items.len);
}

test "agent-dx: fmt --write preserves shifts/effects/parens for wasm build, E_WASM_COMPILE has location, and check keeps CAS in cwd" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-dx-wasm-cas" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir ++ "/src");

    // 1. fmt --write -> build --target=wasm roundtrip with << >> <<= >>= = ( (i+1)..8 and effects pure {
    const fpath = dir ++ "/src/sim.hull";
    try sys.writeFile(io, fpath,
        \\hull Sim[8] {
        \\  x: [8]u32
        \\  vortex_on: u32
        \\}
        \\
        \\pub action set_vortex(s: mut Sim, on: u32) effects pure {
        \\  s.vortex_on = on
        \\}
        \\
        \\pub action shift_step(s: mut Sim, a: u32, b: u32) effects pure {
        \\  let mut h: u32 = ((a & 0xFF) ^ (b & 0xFF))
        \\  h = ((h & 0xFF) ^ ((h & 0xFF) << 4)) ^ (h >> 2)
        \\  h <<= 2
        \\  h >>= 1
        \\  for i in 0..8 {
        \\    for j in (i + 1)..8 {
        \\      s.x[j] = if s.vortex_on != 0 { h } else { 0 }
        \\    }
        \\  }
        \\}
        \\
    );
    var aw_f: Io.Writer.Allocating = .init(gpa);
    defer aw_f.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runFmt(io, gpa, &.{ "--write", fpath }, &aw_f.writer, null));

    var aw_b: Io.Writer.Allocating = .init(gpa);
    defer aw_b.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--out=" ++ dir ++ "/dist" }, &aw_b.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_b.written(), "program.wasm=") != null);

    // 2. hull check src/sim.hull MUST NOT create src/.hull/cas/ (writes under cwd .hull/cas/)
    var aw_c: Io.Writer.Allocating = .init(gpa);
    defer aw_c.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{fpath}, &aw_c.writer, null));
    try std.testing.expectError(error.FileNotFound, Io.Dir.cwd().openDir(io, dir ++ "/src/.hull", .{}));

    // 3. Broken Wasm build emits structured error[E_WASM_COMPILE] with file:line:col + token + fn (never bare error: InvalidSyntax)
    const bad_path = dir ++ "/src/bad_wasm.hull";
    try sys.writeFile(io, bad_path, "pub fn bad_target() -> i32 {\n  return missing_symbol\n}\n");
    var aw_err: Io.Writer.Allocating = .init(gpa);
    defer aw_err.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ bad_path, "--target=wasm", "--out=" ++ dir ++ "/dist_bad" }, &aw_err.writer, null));
    const err_out = aw_err.written();
    try std.testing.expect(std.mem.indexOf(u8, err_out, "error[E_WASM_COMPILE]") != null);
    try std.testing.expect(std.mem.indexOf(u8, err_out, "bad_wasm.hull:2:") != null);
    try std.testing.expect(std.mem.indexOf(u8, err_out, "near 'missing_symbol' in 'bad_target'") != null);
    try std.testing.expect(std.mem.indexOf(u8, err_out, "\n  tip: ") != null);
}
