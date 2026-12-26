//! End-to-end CLI tests for:
//! 1. Native `// @hull-structs "..."` expansion in `hull check --wgsl`, line preservation,
//!    `--no-expand`, `E_WGSL_STRUCTS_NOT_FOUND`, and `peak_line`/`peak_live_vars` attribution.
//! 2. Subcommand `--help`/`-h` and space-separated `--flag val` normalization + missing-value errors.
//! 3. Exact `E_RUN_TRAP` diagnostics (`UnreachableExecuted`, `IntegerDivideByZero`, `MemoryOutOfBounds`)
//!    with function name, `func_idx`, `pc`, and cause in human and `--json` modes.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const cmd_wgsl = @import("cmd_wgsl.zig");
const cmd_build = @import("cmd_build.zig");
const cmd_fmt_check = @import("cmd_fmt_check.zig");
const cmd_run = @import("cmd_run.zig");
const cmd_audit = @import("cmd_audit.zig");
const cmd_test_dev = @import("cmd_test_dev.zig");
const cmd_lock = @import("cmd_lock.zig");
const cmd_shake = @import("cmd_shake.zig");
const cmd_vqa = @import("cmd_vqa.zig");
const cmd_guide = @import("cmd_guide.zig");

test "hull check --wgsl expands @hull-structs, detects post-inject reg pressure with peak_line/peak_live_vars, honors --no-expand, preserves user line numbers, and reports E_WGSL_STRUCTS_NOT_FOUND" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const dir = ".hull/test-wgsl-expand-cli";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir ++ "/pkg");

    try sys.writeFile(io, dir ++ "/.config.hull",
        \\config {
        \\  packages {
        \\    "mathpkg": "./pkg"
        \\  }
        \\}
    );
    // Injected @shared fn introduces high live scalar pressure (8x vec4 = 32+ scalars)
    // which pushes caller `cs_eval` (already holding 3x mat4 = 48 scalars) well over 64!
    try sys.writeFile(io, dir ++ "/pkg/sim.hull",
        \\hull World[64] {
        \\  pos: [64]Vec4
        \\}
        \\@shared
        \\fn heavy_shared(p: Vec4) -> Vec4 {
        \\  let a0 = p + Vec4(1.0, 2.0, 3.0, 4.0)
        \\  let a1 = a0 * 2.0
        \\  let a2 = a1 + a0
        \\  let a3 = a2 * 0.5
        \\  let a4 = a3 + a1
        \\  let a5 = a4 + a2
        \\  return a5 + a4 + a3 + a2 + a1 + a0
        \\}
        \\pub action noop(w: mut World) effects pure {
        \\  w.pos[0] = Vec4(0.0, 0.0, 0.0, 1.0)
        \\}
    );

    const shader_path = dir ++ "/shader.wgsl";
    try sys.writeFile(io, shader_path,
        \\// @hull-structs "mathpkg/sim.hull"
        \\@group(0) @binding(0) var<storage, read_write> world: WorldSlab;
        \\@compute @workgroup_size(64)
        \\fn cs_eval(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  let i = gid.x;
        \\  let m0: mat4x4<f32> = mat4x4<f32>(world.pos[i], world.pos[i + 1u], world.pos[i + 2u], world.pos[i + 3u]);
        \\  let m1: mat4x4<f32> = m0 * 2.0;
        \\  let m2: mat4x4<f32> = m1 + m0;
        \\  let h = heavy_shared(m2[0]);
        \\  world.pos[i] = h + m2[0] + m1[0] + m0[0];
        \\}
    );

    // 1. Default mode: expands @hull-structs, detects post-inject W_WGSL_COMPUTE_REG_PRESSURE!
    var aw_exp: Io.Writer.Allocating = .init(gpa);
    defer aw_exp.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", shader_path }, &aw_exp.writer, null));
    var p_exp = try std.json.parseFromSlice(std.json.Value, gpa, aw_exp.written(), .{});
    defer p_exp.deinit();
    const obj = p_exp.value.object;
    try std.testing.expect(obj.get("ok").?.bool);
    try std.testing.expect(obj.get("structs").?.integer >= 1);
    const cc = obj.get("compute_costs").?.array.items[0].object;
    const peak_post = cc.get("peak_live_scalars").?.integer;
    try std.testing.expect(peak_post > 64);
    try std.testing.expect(cc.get("peak_line").?.integer >= 1);
    const pvars = cc.get("peak_live_vars").?.array.items;
    try std.testing.expect(pvars.len >= 4);
    var saw_m0 = false;
    for (pvars) |v| if (std.mem.eql(u8, v.string, "m0")) {
        saw_m0 = true;
    };
    try std.testing.expect(saw_m0);

    // Warning diagnostic anchored at user line 4 (`fn cs_eval`), NOT shifted by injected lines!
    const diags = obj.get("diagnostics").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), diags.len);
    const wd = diags[0].object;
    try std.testing.expectEqualStrings("W_WGSL_COMPUTE_REG_PRESSURE", wd.get("code").?.string);
    try std.testing.expectEqual(@as(i64, 4), wd.get("line").?.integer);
    try std.testing.expect(std.mem.indexOf(u8, wd.get("message").?.string, "top live vars:") != null);

    // 2. `--no-expand`: skips @hull-structs expansion -> does not see WorldSlab or heavy_shared body!
    var aw_raw: Io.Writer.Allocating = .init(gpa);
    defer aw_raw.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--no-expand", "--json", shader_path }, &aw_raw.writer, null));
    var p_raw = try std.json.parseFromSlice(std.json.Value, gpa, aw_raw.written(), .{});
    defer p_raw.deinit();
    const raw_obj = p_raw.value.object;
    try std.testing.expectEqual(@as(i64, 0), raw_obj.get("structs").?.integer);
    const peak_pre = raw_obj.get("compute_costs").?.array.items[0].object.get("peak_live_scalars").?.integer;
    try std.testing.expect(peak_pre < peak_post);
    try std.testing.expectEqual(@as(usize, 0), raw_obj.get("diagnostics").?.array.items.len);

    // 3. Original line numbers preserved for errors AFTER an expanded @hull-structs block!
    const err_shader = dir ++ "/err_line.wgsl";
    try sys.writeFile(io, err_shader,
        \\// @hull-structs "mathpkg/sim.hull"
        \\// line 2
        \\// line 3
        \\@group(0) @binding(0) var<storage, read> a: WorldSlab;
        \\@group(0) @binding(0) var<storage, read> b: WorldSlab;
        \\@compute @workgroup_size(64)
        \\fn main() { let _x = a._len + b._len; }
    );
    var aw_err: Io.Writer.Allocating = .init(gpa);
    defer aw_err.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", err_shader }, &aw_err.writer, null));
    var p_err = try std.json.parseFromSlice(std.json.Value, gpa, aw_err.written(), .{});
    defer p_err.deinit();
    const ed = p_err.value.object.get("diagnostics").?.array.items[0].object;
    try std.testing.expectEqualStrings("E_WGSL_DUPLICATE_BINDING", ed.get("code").?.string);
    try std.testing.expectEqual(@as(i64, 5), ed.get("line").?.integer);

    // 4. Negative test: missing @hull-structs target -> E_WGSL_STRUCTS_NOT_FOUND at exact directive line!
    const missing_shader = dir ++ "/missing.wgsl";
    try sys.writeFile(io, missing_shader,
        \\// header
        \\// @hull-structs "./no_such_module.hull"
        \\@compute @workgroup_size(1) fn main() {}
    );
    var aw_miss: Io.Writer.Allocating = .init(gpa);
    defer aw_miss.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", missing_shader }, &aw_miss.writer, null));
    var p_miss = try std.json.parseFromSlice(std.json.Value, gpa, aw_miss.written(), .{});
    defer p_miss.deinit();
    try std.testing.expect(!p_miss.value.object.get("ok").?.bool);
    const md = p_miss.value.object.get("diagnostics").?.array.items[0].object;
    try std.testing.expectEqualStrings("E_WGSL_STRUCTS_NOT_FOUND", md.get("code").?.string);
    try std.testing.expectEqual(@as(i64, 2), md.get("line").?.integer);
}

test "CLI ergonomics: --help/-h exits 0 across subcommands and space-separated value flags match --flag=val" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const dir = ".hull/test-cli-ergonomics";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    // 1. `--help` and `-h` exit 0 with Usage across subcommands
    for ([_][]const u8{ "--help", "-h" }) |hflag| {
        var aw: Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{hflag}, &aw.writer, null));
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "Usage: hull build") != null);

        aw.clearRetainingCapacity();
        try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{hflag}, &aw.writer, null));
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "Usage: hull check") != null);

        aw.clearRetainingCapacity();
        try std.testing.expectEqual(@as(u8, 0), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", hflag }, &aw.writer, null));
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "Usage: hull check") != null);

        aw.clearRetainingCapacity();
        try std.testing.expectEqual(@as(u8, 0), try cmd_run.runWasm(io, gpa, &.{hflag}, &aw.writer, null));
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "Usage: hull run") != null);

        aw.clearRetainingCapacity();
        try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runFmt(io, gpa, &.{hflag}, &aw.writer, null));
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "Usage: hull fmt") != null);

        aw.clearRetainingCapacity();
        try std.testing.expectEqual(@as(u8, 0), try cmd_audit.runAudit(io, gpa, &.{hflag}, &aw.writer, null));
        try std.testing.expect(std.mem.indexOf(u8, aw.written(), "Usage: hull audit") != null);

        aw.clearRetainingCapacity();
        try std.testing.expectEqual(@as(u8, 0), try cmd_test_dev.runTest(io, gpa, &.{hflag}, &aw.writer, null));
        try std.testing.expectEqual(@as(u8, 0), try cmd_test_dev.runRender(io, gpa, &.{hflag}, &aw.writer, null));
        try std.testing.expectEqual(@as(u8, 0), try cmd_test_dev.runDev(io, gpa, &.{hflag}, &aw.writer));
        try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runVerify(io, gpa, &.{hflag}, &aw.writer, null));
        try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runTrace(io, gpa, &.{hflag}, &aw.writer));
        try std.testing.expectEqual(@as(u8, 0), try cmd_lock.runLock(io, gpa, &.{hflag}, &aw.writer, null));
        try std.testing.expectEqual(@as(u8, 0), try cmd_shake.runShake(io, gpa, &.{hflag}, &aw.writer, null));
        try std.testing.expectEqual(@as(u8, 0), try cmd_vqa.runVqa(io, gpa, &.{hflag}, &aw.writer, null));
        try std.testing.expectEqual(@as(u8, 0), try cmd_guide.runGuide(gpa, &.{hflag}, &aw.writer));
    }

    // 2. Space-separated value flags work identically to `--flag=val`
    const fpath = dir ++ "/counter.hull";
    try sys.writeFile(io, fpath,
        \\hull Counter[4] {
        \\  val: i32
        \\}
        \\pub action bump(delta: i32) -> i32 {
        \\  Counter.val[0] = Counter.val[0] + delta
        \\  return Counter.val[0]
        \\}
    );

    const out_dir = dir ++ "/dist";
    var aw_b: Io.Writer.Allocating = .init(gpa);
    defer aw_b.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{
        fpath, "--out", out_dir, "--target", "wasm", "--format", "esm",
    }, &aw_b.writer, null));
    const wasm_built = try sys.readFileAlloc(io, gpa, out_dir ++ "/program.wasm");
    defer gpa.free(wasm_built);
    try std.testing.expect(wasm_built.len > 8);

    const dump_path = dir ++ "/mem.bin";
    var aw_r: Io.Writer.Allocating = .init(gpa);
    defer aw_r.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_run.runWasm(io, gpa, &.{
        fpath, "--call", "bump(7)", "--repeat", "2", "--bench", "2", "--dump", "0:64", "--out", dump_path, "--json",
    }, &aw_r.writer, null));
    var pr = try std.json.parseFromSlice(std.json.Value, gpa, aw_r.written(), .{});
    defer pr.deinit();
    try std.testing.expect(pr.value.object.get("ok").?.bool);
    try std.testing.expectEqual(@as(i64, 14), pr.value.object.get("calls").?.array.items[0].object.get("result").?.integer);

    const wgsl_path = dir ++ "/ok.wgsl";
    const rs_path = dir ++ "/bindings.rs";
    try sys.writeFile(io, wgsl_path,
        \\@group(0) @binding(0) var<storage, read> buf: array<f32>;
        \\@compute @workgroup_size(1) fn main() { let _x = buf[0]; }
    );
    var aw_w: Io.Writer.Allocating = .init(gpa);
    defer aw_w.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{
        "--wgsl", wgsl_path, "--rust-out", rs_path,
    }, &aw_w.writer, null));
    const rs_out = try sys.readFileAlloc(io, gpa, rs_path);
    defer gpa.free(rs_out);
    try std.testing.expect(rs_out.len > 0);

    // 3. Missing space-separated values fail cleanly with E_CLI_ARGS
    var aw_m1: Io.Writer.Allocating = .init(gpa);
    defer aw_m1.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ fpath, "--out" }, &aw_m1.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_m1.written(), "E_CLI_ARGS") != null);

    var aw_m2: Io.Writer.Allocating = .init(gpa);
    defer aw_m2.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ fpath, "--out", "--target", "wasm" }, &aw_m2.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_m2.written(), "E_CLI_ARGS") != null);

    var aw_m3: Io.Writer.Allocating = .init(gpa);
    defer aw_m3.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_run.runWasm(io, gpa, &.{ fpath, "--call", "--json" }, &aw_m3.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_m3.written(), "E_CLI_ARGS") != null);
}

test "hull run reports exact E_RUN_TRAP function name, pc, and cause for Unreachable, DivByZero, and MemoryOOB" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const dir = ".hull/test-cli-run-traps";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    // 1. Minimal Wasm module with 3 exported trapping functions:
    //    unr_boom (func 0): unreachable
    //    div_boom (func 1): (i32, i32) -> i32: a / b
    //    oob_boom (func 2): (i32) -> i32: i32.load(addr)
    const trap_wasm = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        // Type section (3 types: 1 + 3 + 6 + 5 = 15 bytes)
        0x01, 15, 3,
        0x60, 0, 0, // t0: () -> ()
        0x60, 2, 0x7F, 0x7F, 1, 0x7F, // t1: (i32, i32) -> i32
        0x60, 1, 0x7F, 1, 0x7F, // t2: (i32) -> i32
        // Function section: f0:t0, f1:t1, f2:t2
        0x03, 4, 3, 0, 1, 2,
        // Memory section: 1 page
        0x05, 3, 1, 0x00, 1,
        // Export section: unr_boom(0), div_boom(1), oob_boom(2)
        0x07, 34, 3,
        8, 'u', 'n', 'r', '_', 'b', 'o', 'o', 'm', 0x00, 0,
        8, 'd', 'i', 'v', '_', 'b', 'o', 'o', 'm', 0x00, 1,
        8, 'o', 'o', 'b', '_', 'b', 'o', 'o', 'm', 0x00, 2,
        // Code section (1 + 4 + 8 + 8 = 21 bytes)
        0x0A, 21, 3,
        3, 0, 0x00, 0x0B, // f0: unreachable
        7, 0, 0x20, 0, 0x20, 1, 0x6D, 0x0B, // f1: i32.div_s
        7, 0, 0x20, 0, 0x28, 2, 0, 0x0B, // f2: i32.load align=2 off=0
    };
    const wpath = dir ++ "/traps.wasm";
    try sys.writeFile(io, wpath, &trap_wasm);

    const Case = struct { call: []const u8, func: []const u8, kind: []const u8, idx: i64 };
    const cases = [_]Case{
        .{ .call = "unr_boom", .func = "unr_boom", .kind = "UnreachableExecuted", .idx = 0 },
        .{ .call = "div_boom(10,0)", .func = "div_boom", .kind = "IntegerDivideByZero", .idx = 1 },
        .{ .call = "oob_boom(65536)", .func = "oob_boom", .kind = "MemoryOutOfBounds", .idx = 2 },
    };

    for (cases) |c| {
        // Human output
        var aw_h: Io.Writer.Allocating = .init(gpa);
        defer aw_h.deinit();
        try std.testing.expectEqual(@as(u8, 1), try cmd_run.runWasm(io, gpa, &.{ wpath, "--call", c.call }, &aw_h.writer, null));
        try std.testing.expect(std.mem.indexOf(u8, aw_h.written(), "E_RUN_TRAP") != null);
        try std.testing.expect(std.mem.indexOf(u8, aw_h.written(), c.kind) != null);
        try std.testing.expect(std.mem.indexOf(u8, aw_h.written(), c.func) != null);
        try std.testing.expect(std.mem.indexOf(u8, aw_h.written(), "pc=") != null);

        // JSON output
        var aw_j: Io.Writer.Allocating = .init(gpa);
        defer aw_j.deinit();
        try std.testing.expectEqual(@as(u8, 1), try cmd_run.runWasm(io, gpa, &.{ wpath, "--call", c.call, "--json" }, &aw_j.writer, null));
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw_j.written(), .{});
        defer parsed.deinit();
        const obj = parsed.value.object;
        try std.testing.expect(!obj.get("ok").?.bool);
        try std.testing.expectEqualStrings("E_RUN_TRAP", obj.get("code").?.string);
        const trap_obj = obj.get("trap").?.object;
        try std.testing.expectEqualStrings(c.kind, trap_obj.get("kind").?.string);
        try std.testing.expectEqualStrings(c.func, trap_obj.get("func").?.string);
        try std.testing.expectEqual(c.idx, trap_obj.get("func_idx").?.integer);
        try std.testing.expect(trap_obj.get("pc").?.integer >= 0);
        try std.testing.expect(trap_obj.get("cause").?.string.len > 0);
    }

    // 2. Real `.hull` program trapping on division by zero reports exact exported action name
    const hpath = dir ++ "/div_hull.hull";
    try sys.writeFile(io, hpath,
        \\hull Box[4] { val: i32 }
        \\pub action divide_action(a: i32, b: i32) -> i32 {
        \\  return a / b
        \\}
    );
    var aw_hull: Io.Writer.Allocating = .init(gpa);
    defer aw_hull.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_run.runWasm(io, gpa, &.{ hpath, "--call", "divide_action(5,0)", "--json" }, &aw_hull.writer, null));
    var p_hull = try std.json.parseFromSlice(std.json.Value, gpa, aw_hull.written(), .{});
    defer p_hull.deinit();
    const htrap = p_hull.value.object.get("trap").?.object;
    try std.testing.expectEqualStrings("IntegerDivideByZero", htrap.get("kind").?.string);
    try std.testing.expectEqualStrings("divide_action", htrap.get("func").?.string);

    // 3. Long (>300-char) trapping Wasm export name truncates safely without dropping func#, pc=, or cause!
    const long_name = "long_trap_" ++ ("a" ** 310);
    comptime std.debug.assert(long_name.len == 320);
    var long_wasm: std.ArrayList(u8) = .empty;
    defer long_wasm.deinit(gpa);
    try long_wasm.appendSlice(gpa, &.{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        0x01, 0x07, 0x01, 0x60, 0x02, 0x7F, 0x7F, 0x01, 0x7F, // t0: (i32, i32) -> i32
        0x03, 0x02, 0x01, 0x00, // f0: t0
    });
    // Export section: 1 export of 320-byte name (320 = 0xC0 0x02 in uleb128; payload = 1 + 2 + 320 + 2 = 325 = 0xC5 0x02)
    try long_wasm.appendSlice(gpa, &.{ 0x07, 0xC5, 0x02, 0x01, 0xC0, 0x02 });
    try long_wasm.appendSlice(gpa, long_name);
    try long_wasm.appendSlice(gpa, &.{ 0x00, 0x00 });
    try long_wasm.appendSlice(gpa, &.{ 0x0A, 0x09, 0x01, 0x07, 0x00, 0x20, 0x00, 0x20, 0x01, 0x6D, 0x0B });
    const long_wpath = dir ++ "/long_trap.wasm";
    try sys.writeFile(io, long_wpath, long_wasm.items);

    const call_arg = long_name ++ "(7,0)";
    var aw_lh: Io.Writer.Allocating = .init(gpa);
    defer aw_lh.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_run.runWasm(io, gpa, &.{ long_wpath, "--call", call_arg }, &aw_lh.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_lh.written(), "IntegerDivideByZero") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_lh.written(), "func#0, pc=") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_lh.written(), "division or remainder by zero") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_lh.written(), "...`") != null);

    var aw_lj: Io.Writer.Allocating = .init(gpa);
    defer aw_lj.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_run.runWasm(io, gpa, &.{ long_wpath, "--call", call_arg, "--json" }, &aw_lj.writer, null));
    var p_long = try std.json.parseFromSlice(std.json.Value, gpa, aw_lj.written(), .{});
    defer p_long.deinit();
    const lobj = p_long.value.object;
    const lmsg = lobj.get("message").?.string;
    try std.testing.expect(std.mem.indexOf(u8, lmsg, "func#0, pc=") != null);
    try std.testing.expect(std.mem.indexOf(u8, lmsg, "division or remainder by zero") != null);
    try std.testing.expectEqualStrings(long_name, lobj.get("trap").?.object.get("func").?.string);
}
