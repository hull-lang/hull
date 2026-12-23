//! Unit and end-to-end tests for `.config.hull` `capacities { TableName: N }`
//! and `--capacities-from=<.config.hull>` table capacity overrides.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const cl = @import("config_loader.zig");
const ml = @import("module_loader.zig");
const cmd_build = @import("cmd_build.zig");
const cmd_fmt_check = @import("cmd_fmt_check.zig");
const cmd_audit = @import("cmd_audit.zig");
const cmd_test_dev = @import("cmd_test_dev.zig");
const cmd_run = @import("cmd_run.zig");

test "parseConfig parses capacities section and strictly rejects invalid names, duplicates, zero, negatives, and overflow" {
    const gpa = std.testing.allocator;
    const ok_src =
        \\config {
        \\  capacities {
        \\    SurfaceMaterials: 256
        \\    Transforms: 8_192
        \\    _Private: 1
        \\  }
        \\}
    ;
    var cfg = try cl.parseConfig(gpa, ok_src, "/ws/game");
    defer cfg.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 256), cfg.capacities.get("SurfaceMaterials").?);
    try std.testing.expectEqual(@as(u32, 8192), cfg.capacities.get("Transforms").?);
    try std.testing.expectEqual(@as(u32, 1), cfg.capacities.get("_Private").?);

    const bad_cases = [_][]const u8{
        "config { capacities { SurfaceMaterials: 0 } }",
        "config { capacities { SurfaceMaterials: -16 } }",
        "config { capacities { SurfaceMaterials: 16KB } }",
        "config { capacities { SurfaceMaterials: 999999999999 } }",
        "config { capacities { \"bad-name\": 16 } }",
        "config { capacities { 123Bad: 16 } }",
        "config { capacities { Foo: 16, Foo: 32 } }",
    };
    for (bad_cases) |src| {
        var ei: cl.ConfigErrorInfo = .{};
        defer ei.deinit(gpa);
        try std.testing.expectError(error.InvalidConfig, cl.parseConfigWithError(gpa, src, "/ws", ".config.hull", &ei));
        try std.testing.expect(ei.message != null and ei.message.?.len > 0);
    }
}

test "capacities rewrites multi-file package tables, columns, ring/gpu/ephemeral/implicit-cap, and preserves lines" {
    const io, const gpa, const root = .{ std.testing.io, std.testing.allocator, ".hull/test-cap-rewrite" };
    sys.deleteTreeBestEffort(io, root);
    defer sys.deleteTreeBestEffort(io, root);
    try sys.ensureDir(io, root ++ "/engine/core");
    try sys.ensureDir(io, root ++ "/game/src");

    try sys.writeFile(io, root ++ "/engine/core/surface.hull",
        \\hull SurfaceMaterials[16] {
        \\  friction: [16]f32
        \\  tag: ?[16]u32
        \\  raw: Untrusted([16]u32)
        \\  fixed_meta: [4]f32
        \\  index by_friction on (friction)
        \\  derived total: u32 = count(friction)
        \\}
        \\@ephemeral hull Contacts[64, ring] {
        \\  a_idx: [64]i32
        \\}
        \\gpu hull Particles[128] {
        \\  px: [128]f32
        \\}
        \\hull Single {
        \\  val: f32
        \\}
    );
    try sys.writeFile(io, root ++ "/game/.config.hull",
        \\config {
        \\  packages { "@test/engine": "../engine" }
        \\  capacities {
        \\    SurfaceMaterials: 256
        \\    Contacts: 512
        \\    Particles: 4096
        \\    Single: 8
        \\    UnusedTable: 1024
        \\  }
        \\}
    );
    try sys.writeFile(io, root ++ "/game/src/sim.hull",
        \\use "@test/engine/core/surface.hull"
        \\fn get_caps() -> i32 {
        \\  return i32(SurfaceMaterials.cap) + i32(Contacts.cap) + i32(Single.cap)
        \\}
    );

    var linked = try ml.loadLinkedSource(io, gpa, root ++ "/game/src/sim.hull", null);
    defer linked.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 4), linked.capacity_overrides_applied);
    try std.testing.expect(std.mem.indexOf(u8, linked.source, "hull SurfaceMaterials[256] {") != null);
    try std.testing.expect(std.mem.indexOf(u8, linked.source, "friction: [256]f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, linked.source, "tag: ?[256]u32") != null);
    try std.testing.expect(std.mem.indexOf(u8, linked.source, "raw: Untrusted([256]u32)") != null);
    // Explicit non-matching fixed array length stays untouched
    try std.testing.expect(std.mem.indexOf(u8, linked.source, "fixed_meta: [4]f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, linked.source, "@ephemeral hull Contacts[512, ring] {") != null);
    try std.testing.expect(std.mem.indexOf(u8, linked.source, "a_idx: [512]i32") != null);
    try std.testing.expect(std.mem.indexOf(u8, linked.source, "gpu hull Particles[4096] {") != null);
    try std.testing.expect(std.mem.indexOf(u8, linked.source, "px: [4096]f32") != null);
    try std.testing.expect(std.mem.indexOf(u8, linked.source, "hull Single[8] {") != null);

    // Line-number preservation: `get_caps` is still line 2 in sim.hull
    const fn_off = std.mem.indexOf(u8, linked.source, "fn get_caps()").?;
    var line_no: u32 = 1;
    for (linked.source[0..fn_off]) |c| if (c == '\n') {
        line_no += 1;
    };
    const mapped = linked.mapLine(root ++ "/game/src/sim.hull", line_no);
    try std.testing.expectEqual(@as(u32, 2), mapped.line);
}

test "capacities rejects uniform hull override != 1 with E_CONFIG_CAPACITY and allows uniform == 1" {
    const io, const gpa, const root = .{ std.testing.io, std.testing.allocator, ".hull/test-cap-uniform" };
    sys.deleteTreeBestEffort(io, root);
    defer sys.deleteTreeBestEffort(io, root);
    try sys.ensureDir(io, root);

    try sys.writeFile(io, root ++ "/shader.hull",
        \\uniform hull SkyUniforms[1] {
        \\  time: f32
        \\}
    );
    try sys.writeFile(io, root ++ "/.config.hull", "config { capacities { SkyUniforms: 4 } }\n");

    var ei: ml.LoadErrorInfo = .{};
    defer ei.deinit(gpa);
    try std.testing.expectError(error.CapacityOverrideInvalid, ml.loadLinkedSource(io, gpa, root ++ "/shader.hull", &ei));
    try std.testing.expectEqualStrings("E_CONFIG_CAPACITY", ei.code.?);
    try std.testing.expectEqual(@as(u32, 1), ei.line);

    // Setting uniform hull capacity to 1 is a clean no-op
    try sys.writeFile(io, root ++ "/.config.hull", "config { capacities { SkyUniforms: 1 } }\n");
    var ok_l = try ml.loadLinkedSource(io, gpa, root ++ "/shader.hull", null);
    defer ok_l.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 0), ok_l.capacity_overrides_applied);
}

test "end-to-end build --target=wasm, hull run, hull check --budget, and --capacities-from reflect overridden capacities" {
    const io, const gpa, const root = .{ std.testing.io, std.testing.allocator, ".hull/test-cap-e2e" };
    sys.deleteTreeBestEffort(io, root);
    defer sys.deleteTreeBestEffort(io, root);
    try sys.ensureDir(io, root ++ "/pkg/core");
    try sys.ensureDir(io, root ++ "/app/src");

    // Package has its own .config.hull with default capacities
    try sys.writeFile(io, root ++ "/pkg/.config.hull", "config {\n  strict: true\n  capacities { SurfaceMaterials: 32 }\n}\n");
    try sys.writeFile(io, root ++ "/pkg/core/surface.hull",
        \\hull SurfaceMaterials[16] {
        \\  friction: [16]f32
        \\}
        \\fn init_materials() -> i32 {
        \\  let n = i32(SurfaceMaterials.cap)
        \\  SurfaceMaterials.len = u32(n)
        \\  for i in 0..n {
        \\    SurfaceMaterials.friction[i] = f32(i)
        \\  }
        \\  return n
        \\}
        \\fn read_last() -> f32 {
        \\  let last = i32(SurfaceMaterials.cap) - 1
        \\  return SurfaceMaterials.friction[last]
        \\}
    );

    // App overrides SurfaceMaterials to 256 and sets a tight budget that passes at 16/32 but fails at 256
    try sys.writeFile(io, root ++ "/app/.config.hull",
        \\config {
        \\  packages { "@test/engine": "../pkg" }
        \\  capacities { SurfaceMaterials: 256 }
        \\  budget { hull_bytes: 512B }
        \\}
    );
    try sys.writeFile(io, root ++ "/app/src/sim.hull",
        \\use "@test/engine/core/surface.hull"
        \\action boot() {
        \\  let _ = init_materials()
        \\}
    );

    // 1. Tight budget (512B) must FAIL because overridden SurfaceMaterials[256] exceeds 512B
    var aw_bud: Io.Writer.Allocating = .init(gpa);
    defer aw_bud.deinit();
    const rc_bud = try cmd_fmt_check.runCheck(io, gpa, &.{ "--budget", root ++ "/app/src/sim.hull" }, &aw_bud.writer, null);
    try std.testing.expectEqual(@as(u8, 1), rc_bud);
    try std.testing.expect(std.mem.indexOf(u8, aw_bud.written(), "E_BUDGET_HULL_EXCEEDED") != null);

    // 2. Relax budget and verify hull build --target=wasm emits HULL_LAYOUT & structs.wgsl with capacity 256
    try sys.writeFile(io, root ++ "/app/.config.hull",
        \\config {
        \\  packages { "@test/engine": "../pkg" }
        \\  capacities { SurfaceMaterials: 256 }
        \\  budget { hull_bytes: 16KB }
        \\}
    );
    var aw_build: Io.Writer.Allocating = .init(gpa);
    defer aw_build.deinit();
    const rc_build = try cmd_build.runBuild(io, gpa, &.{ root ++ "/app/src/sim.hull", "--target=wasm", "--format=esm", "--out=" ++ root ++ "/dist" }, &aw_build.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_build);

    const prog_js = try sys.readFileAlloc(io, gpa, root ++ "/dist/program.js");
    defer gpa.free(prog_js);
    try std.testing.expect(std.mem.indexOf(u8, prog_js, "capacity: 256") != null);

    const structs_wgsl = try sys.readFileAlloc(io, gpa, root ++ "/dist/structs.wgsl");
    defer gpa.free(structs_wgsl);
    try std.testing.expect(std.mem.indexOf(u8, structs_wgsl, "array<f32, 256>") != null);

    // 3. Execute in Wasm VM (`hull run`) and prove SurfaceMaterials.cap == 256 and index 255 works!
    var aw_run: Io.Writer.Allocating = .init(gpa);
    defer aw_run.deinit();
    const rc_run = try cmd_run.runWasm(io, gpa, &.{ root ++ "/app/src/sim.hull", "--call=init_materials", "--call=read_last", "--json" }, &aw_run.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_run);
    const run_json = aw_run.written();
    try std.testing.expect(std.mem.indexOf(u8, run_json, "\"result\":256") != null);
    try std.testing.expect(std.mem.indexOf(u8, run_json, "\"result\":255") != null);

    // 4. Direct package entry with `--capacities-from` overrides package-local capacity (32 -> 256)
    var aw_pkg: Io.Writer.Allocating = .init(gpa);
    defer aw_pkg.deinit();
    const rc_pkg = try cmd_run.runWasm(io, gpa, &.{ root ++ "/pkg/core/surface.hull", "--capacities-from=" ++ root ++ "/app/.config.hull", "--call=init_materials", "--json" }, &aw_pkg.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_pkg);
    try std.testing.expect(std.mem.indexOf(u8, aw_pkg.written(), "\"result\":256") != null);

    // 5. Missing `--capacities-from` fails closed with E_CONFIG
    var aw_miss: Io.Writer.Allocating = .init(gpa);
    defer aw_miss.deinit();
    const rc_miss = try cmd_fmt_check.runCheck(io, gpa, &.{ "--capacities-from=" ++ root ++ "/nope.hull", root ++ "/pkg/core/surface.hull" }, &aw_miss.writer, null);
    try std.testing.expectEqual(@as(u8, 1), rc_miss);
    try std.testing.expect(std.mem.indexOf(u8, aw_miss.written(), "E_CONFIG") != null);
}

test "hull check --fix and hull audit --fix do not overwrite source file when capacity overrides are active" {
    const io, const gpa, const root = .{ std.testing.io, std.testing.allocator, ".hull/test-cap-nofix" };
    sys.deleteTreeBestEffort(io, root);
    defer sys.deleteTreeBestEffort(io, root);
    try sys.ensureDir(io, root);

    const orig =
        \\hull Items[16] {
        \\  x: [16]f32
        \\}
        \\fn   bad_spacing() -> i32 {
        \\  return 1
        \\}
    ;
    try sys.writeFile(io, root ++ "/.config.hull", "config { capacities { Items: 64 } }\n");
    try sys.writeFile(io, root ++ "/items.hull", orig);

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const rc = try cmd_fmt_check.runCheck(io, gpa, &.{ "--fix", root ++ "/items.hull" }, &aw.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc);

    var aw_aud: Io.Writer.Allocating = .init(gpa);
    defer aw_aud.deinit();
    _ = try cmd_audit.runAudit(io, gpa, &.{ "--fix", root ++ "/items.hull" }, &aw_aud.writer, null);

    const after = try sys.readFileAlloc(io, gpa, root ++ "/items.hull");
    defer gpa.free(after);
    try std.testing.expectEqualStrings(orig, after);
}

test "hull check --json maps byte_span and fix offsets back to original disk source when digit length shifts" {
    const io, const gpa, const root = .{ std.testing.io, std.testing.allocator, ".hull/test-cap-span-map" };
    sys.deleteTreeBestEffort(io, root);
    defer sys.deleteTreeBestEffort(io, root);
    try sys.ensureDir(io, root);

    const orig =
        \\hull Items[8] {
        \\  x: [8]f32
        \\}
        \\hull Log[100, ring] {
        \\  y: [100]f32
        \\}
    ;
    try sys.writeFile(io, root ++ "/.config.hull", "config { capacities { Items: 100000 } }\n");
    try sys.writeFile(io, root ++ "/span.hull", orig);

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const rc = try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", root ++ "/span.hull" }, &aw.writer, null);
    try std.testing.expectEqual(@as(u8, 1), rc);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    const diags = parsed.value.object.get("diagnostics").?.array.items;
    try std.testing.expect(diags.len >= 1);
    const fix_obj = diags[0].object.get("fix").?.object;
    const sb: usize = @intCast(fix_obj.get("start_byte").?.integer);
    const eb: usize = @intCast(fix_obj.get("end_byte").?.integer);
    const repl = fix_obj.get("replacement").?.string;
    // Applying the returned fix to the original disk bytes must replace "100" cleanly with "128"
    try std.testing.expectEqualStrings("100", orig[sb..eb]);
    try std.testing.expectEqualStrings("128", repl);

    // Same-line col mapping: override earlier on the same line must still report original column 38
    const one_line = "hull Items[8] { x: [8]f32 } hull Log[100, ring] { y: [100]f32 }\n";
    try sys.writeFile(io, root ++ "/one.hull", one_line);
    var aw_one: Io.Writer.Allocating = .init(gpa);
    defer aw_one.deinit();
    const rc_one = try cmd_fmt_check.runCheck(io, gpa, &.{ "--json", root ++ "/one.hull" }, &aw_one.writer, null);
    try std.testing.expectEqual(@as(u8, 1), rc_one);
    var p_one = try std.json.parseFromSlice(std.json.Value, gpa, aw_one.written(), .{});
    defer p_one.deinit();
    try std.testing.expectEqual(@as(i64, 38), p_one.value.object.get("diagnostics").?.array.items[0].object.get("col").?.integer);

    // Audit fmt diff_byte matches raw disk bytes (not rewritten capacity bytes)
    const unfmt = "hull Items[8] {\n  x: [8]f32\n}\nfn   bad() -> i32 {\n  return 1\n}\n";
    try sys.writeFile(io, root ++ "/unfmt.hull", unfmt);
    var aw_aud: Io.Writer.Allocating = .init(gpa);
    defer aw_aud.deinit();
    _ = try cmd_audit.runAudit(io, gpa, &.{ "--json", root ++ "/unfmt.hull" }, &aw_aud.writer, null);
    var p_aud = try std.json.parseFromSlice(std.json.Value, gpa, aw_aud.written(), .{});
    defer p_aud.deinit();
    const diff_with_override = p_aud.value.object.get("gates").?.object.get("fmt").?.object.get("diff_byte").?.integer;
    try std.testing.expectEqual(@as(i64, @intCast(std.mem.indexOf(u8, unfmt, "   ").? + 1)), diff_with_override);
}

test "capacities rejects non-power-of-2 ring override with E_CONFIG_CAPACITY and hull test --headless honors capacities" {
    const io, const gpa, const root = .{ std.testing.io, std.testing.allocator, ".hull/test-cap-ring-headless" };
    sys.deleteTreeBestEffort(io, root);
    defer sys.deleteTreeBestEffort(io, root);
    try sys.ensureDir(io, root);

    try sys.writeFile(io, root ++ "/ring.hull",
        \\hull Log[64, ring] {
        \\  y: [64]f32
        \\}
    );
    try sys.writeFile(io, root ++ "/.config.hull", "config { capacities { Log: 100 } }\n");

    var ei: ml.LoadErrorInfo = .{};
    defer ei.deinit(gpa);
    try std.testing.expectError(error.CapacityOverrideInvalid, ml.loadLinkedSource(io, gpa, root ++ "/ring.hull", &ei));
    try std.testing.expectEqualStrings("E_CONFIG_CAPACITY", ei.code.?);

    var aw_bad: Io.Writer.Allocating = .init(gpa);
    defer aw_bad.deinit();
    const rc_bad = try cmd_test_dev.runTest(io, gpa, &.{ "--headless", root ++ "/ring.hull" }, &aw_bad.writer, null);
    try std.testing.expectEqual(@as(u8, 1), rc_bad);

    try sys.writeFile(io, root ++ "/.config.hull", "config { capacities { Log: 128 } }\n");
    var aw_ok: Io.Writer.Allocating = .init(gpa);
    defer aw_ok.deinit();
    const rc_ok = try cmd_test_dev.runTest(io, gpa, &.{ "--headless", root ++ "/ring.hull" }, &aw_ok.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc_ok);
}
