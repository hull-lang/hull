//! End-to-end CLI tests for `@compute fn`:
//! - `hull fmt --check` + `hull check` + `hull build --target=wasm` + `hull build --target=rust`
//! - Emitted `compute.wgsl` passes `hull_emit_gpu.wgsl_check.check` AND `hull check --wgsl`
//!   with 0 errors, 0 warnings, and exact `entry_point_bindings` reflection!
//! - Tree-shaking: `.hull` without `@compute` does NOT write `compute.wgsl`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const emit_gpu = @import("hull_emit_gpu");
const cmd_build = @import("cmd_build.zig");
const cmd_fmt_check = @import("cmd_fmt_check.zig");
const cmd_wgsl = @import("cmd_wgsl.zig");

test "@compute fn end-to-end: hull build --target=wasm and --target=rust emit compute.wgsl passing wgsl_check with 0 diagnostics" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const dir = ".hull/test-compute-fn-cli";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const src =
        \\hull Params[1] {
        \\  dt: f32
        \\  damping: f32
        \\}
        \\
        \\hull Bodies[64] {
        \\  x: [64]f32
        \\  vx: [64]f32
        \\}
        \\
        \\@shared
        \\fn damp(v: f32, k: f32) -> f32 {
        \\  return v * k
        \\}
        \\
        \\@compute(64)
        \\fn integrate(i: u32, b: mut Bodies, p: Params) {
        \\  let v = damp(b.vx[i], p.damping)
        \\  b.vx[i] = v
        \\  b.x[i] += v * p.dt
        \\}
        \\
    ;
    const fpath = dir ++ "/sim.hull";
    try sys.writeFile(io, fpath, src);

    // 1. `hull fmt --check` & `hull check` pass cleanly
    var aw_fmt: Io.Writer.Allocating = .init(gpa);
    defer aw_fmt.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runFmt(io, gpa, &.{ "--check", fpath }, &aw_fmt.writer, null));

    var aw_chk: Io.Writer.Allocating = .init(gpa);
    defer aw_chk.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{fpath}, &aw_chk.writer, null));

    // 2. `hull build --target=wasm` writes `compute.wgsl`
    const wasm_out = dir ++ "/out-wasm";
    var aw_wasm: Io.Writer.Allocating = .init(gpa);
    defer aw_wasm.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=wasm", "--out=" ++ wasm_out }, &aw_wasm.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_wasm.written(), "compute.wgsl=") != null);

    const compute_path = wasm_out ++ "/compute.wgsl";
    const compute_wgsl = try sys.readFileAlloc(io, gpa, compute_path);
    defer gpa.free(compute_wgsl);

    // 3. Direct `wgsl_check.check` on `compute.wgsl`: 0 errors, 0 warnings, 1 compute EP, 2 bindings
    var rep = try emit_gpu.wgsl_check.check(gpa, compute_wgsl);
    defer rep.deinit(gpa);
    try std.testing.expect(rep.isOk());
    try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);
    try std.testing.expectEqual(@as(u32, 1), rep.compute_eps);
    try std.testing.expectEqual(@as(usize, 2), rep.entry_point_bindings.items.len);
    try std.testing.expectEqualStrings("integrate", rep.entry_point_bindings.items[0].entry_point);
    try std.testing.expectEqualStrings("_tbl_Bodies", rep.entry_point_bindings.items[0].name);
    try std.testing.expectEqual(@as(u32, 0), rep.entry_point_bindings.items[0].binding);
    try std.testing.expectEqualStrings("_tbl_Params", rep.entry_point_bindings.items[1].name);
    try std.testing.expectEqual(@as(u32, 1), rep.entry_point_bindings.items[1].binding);

    // 4. `hull check --wgsl compute.wgsl` passes
    var aw_wgsl: Io.Writer.Allocating = .init(gpa);
    defer aw_wgsl.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", compute_path }, &aw_wgsl.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_wgsl.written(), "wgsl valid") != null);

    // 5. `hull build --target=rust` ALSO writes identical `compute.wgsl`
    const rust_out = dir ++ "/out-rust";
    var aw_rust: Io.Writer.Allocating = .init(gpa);
    defer aw_rust.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=rust", "--out=" ++ rust_out }, &aw_rust.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_rust.written(), "compute.wgsl=") != null);
    const rust_compute = try sys.readFileAlloc(io, gpa, rust_out ++ "/compute.wgsl");
    defer gpa.free(rust_compute);
    try std.testing.expectEqualStrings(compute_wgsl, rust_compute);

    // 6. Tree-shaking: file without `@compute` does NOT emit `compute.wgsl`
    const plain_path = dir ++ "/plain.hull";
    try sys.writeFile(io, plain_path, "hull S[1] { v: i32 }\npub action bump(s: mut S) effects pure { s.v += 1 }\n");
    const plain_out = dir ++ "/out-plain";
    var aw_plain: Io.Writer.Allocating = .init(gpa);
    defer aw_plain.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ plain_path, "--target=wasm", "--out=" ++ plain_out }, &aw_plain.writer, null));
    try std.testing.expectError(error.FileNotFound, sys.openFileRead(io, plain_out ++ "/compute.wgsl"));
}

test "rebuild without @compute removes the stale compute.wgsl from wasm and rust outputs" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const dir = ".hull/test-compute-stale";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const fpath = dir ++ "/sim.hull";
    const table = "hull S[4] { v: [4]f32 }\npub action bump(s: mut S) effects pure { s.v[0] += 1.0 }\n";
    const kernel = "@compute fn step(i: u32, s: mut S) { s.v[i] += 1.0 }\n";
    inline for (.{ "wasm", "rust" }) |target| {
        const out_dir = dir ++ "/out-" ++ target;
        const args = [_][]const u8{ fpath, "--target=" ++ target, "--out=" ++ out_dir };
        var aw: Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        errdefer std.debug.print("build: {s}\n", .{aw.written()});

        try sys.writeFile(io, fpath, table ++ kernel);
        try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &args, &aw.writer, null));
        const first = try sys.readFileAlloc(io, gpa, out_dir ++ "/compute.wgsl");
        gpa.free(first);

        try sys.writeFile(io, fpath, table);
        try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &args, &aw.writer, null));
        try std.testing.expectError(error.FileNotFound, sys.openFileRead(io, out_dir ++ "/compute.wgsl"));
    }
}

test "hull check and hull build both reject invalid @compute kernels and write no compute.wgsl" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const dir = ".hull/test-compute-reject";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const table = "hull S[4] {\n  v: [4]f32\n  b: [4]u8\n}\n";
    const cases = [_]struct { check_code: []const u8, kernel: []const u8 }{
        .{ .check_code = "E_COMPUTE_FN_NAME", .kernel = "@compute fn move(i: u32, s: mut S) { s.v[i] = 1.0 }\n" },
        .{ .check_code = "E_COMPUTE_FN_NAME", .kernel = "@compute fn step(i: u32, s: mut S) { let target = 1.0\n s.v[i] = target }\n" },
        .{ .check_code = "E_COMPUTE_FN_SIGNATURE", .kernel = "@compute fn step(s: mut S) { s.v[0] = 1.0 }\n" },
        .{ .check_code = "E_COMPUTE_FN_SIGNATURE", .kernel = "@compute fn step(i: u32, k: f32, s: mut S) { s.v[i] = k }\n" },
        .{ .check_code = "E_COMPUTE_FN_CALL", .kernel = "fn cpu(x: f32) -> f32 { return x }\n@compute fn step(i: u32, s: mut S) { s.v[i] = cpu(1.0) }\n" },
        .{ .check_code = "E_COMPUTE_FN_COLUMN_TYPE", .kernel = "@compute fn step(i: u32, s: mut S) { s.b[i] = 1 }\n" },
    };
    const fpath = dir ++ "/bad.hull";
    for (cases) |case| {
        const source = try std.mem.concat(gpa, u8, &.{ table, case.kernel });
        defer gpa.free(source);
        errdefer std.debug.print("kernel: {s}\n", .{case.kernel});
        try sys.writeFile(io, fpath, source);

        var aw_check: Io.Writer.Allocating = .init(gpa);
        defer aw_check.deinit();
        try std.testing.expectEqual(@as(u8, 1), try cmd_fmt_check.runCheck(io, gpa, &.{fpath}, &aw_check.writer, null));
        errdefer std.debug.print("check: {s}\n", .{aw_check.written()});
        try std.testing.expect(std.mem.indexOf(u8, aw_check.written(), case.check_code) != null);

        inline for (.{ "wasm", "rust" }) |target| {
            const out_dir = dir ++ "/out-" ++ target;
            var aw: Io.Writer.Allocating = .init(gpa);
            defer aw.deinit();
            try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{ fpath, "--target=" ++ target, "--out=" ++ out_dir }, &aw.writer, null));
            errdefer std.debug.print("build: {s}\n", .{aw.written()});
            try std.testing.expect(std.mem.indexOf(u8, aw.written(), case.check_code) != null);
            try std.testing.expect(std.mem.indexOf(u8, aw.written(), "bad.hull:") != null);
            try std.testing.expect(std.mem.indexOf(u8, aw.written(), "\n  tip: ") != null);
            try std.testing.expectError(error.FileNotFound, sys.openFileRead(io, out_dir ++ "/compute.wgsl"));
        }
    }
}

test "hull check --wgsl --json reports compute_costs + W_WGSL_COMPUTE_REG_PRESSURE, and hull check reports advisory W_PROVER_COMPUTE_RACE" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const dir = ".hull/test-compute-cli-050";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const heavy_wgsl = dir ++ "/heavy.wgsl";
    try sys.writeFile(io, heavy_wgsl,
        \\@group(0) @binding(0) var<storage, read_write> data: array<vec4<f32>>;
        \\@compute @workgroup_size(64)
        \\fn cs_heavy(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  let i = gid.x;
        \\  let m0: mat4x4<f32> = mat4x4<f32>(data[i], data[i + 1u], data[i + 2u], data[i + 3u]);
        \\  let m1: mat4x4<f32> = m0 * 2.0;
        \\  let m2: mat4x4<f32> = m1 + m0;
        \\  let m3: mat4x4<f32> = m2 * 0.5;
        \\  let m4: mat4x4<f32> = m3 + m2 + m1 + m0;
        \\  data[i] = m4[0] + m3[0] + m2[0] + m1[0] + m0[0];
        \\}
    );
    var aw_json: Io.Writer.Allocating = .init(gpa);
    defer aw_json.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", heavy_wgsl }, &aw_json.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_json.written(), "\"compute_costs\":[{\"name\":\"cs_heavy\",\"peak_live_scalars\":") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_json.written(), "\"peak_fn\":\"cs_heavy\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_json.written(), "\"code\":\"W_WGSL_COMPUTE_REG_PRESSURE\",\"severity\":\"warning\"") != null);

    // Track D: non-blocking W_WGSL_SPIN_WAIT warning exits 0 with ok:true.
    const spin_wgsl = dir ++ "/spin.wgsl";
    try sys.writeFile(io, spin_wgsl,
        \\@group(0) @binding(0) var<storage, read_write> flags: array<atomic<u32>>;
        \\@compute @workgroup_size(64)
        \\fn cs_spin(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  while (atomicLoad(&flags[gid.x]) == 0u) {}
        \\}
    );
    var aw_spin: Io.Writer.Allocating = .init(gpa);
    defer aw_spin.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_wgsl.runWgslCheck(io, gpa, &.{ "--wgsl", "--json", spin_wgsl }, &aw_spin.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_spin.written(), "\"ok\":true,") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw_spin.written(), "\"code\":\"W_WGSL_SPIN_WAIT\",\"severity\":\"warning\",\"line\":4,\"col\":3") != null);

    // P0-2: advisory warning exits 0 (non-blocking) and prints `warning[W_PROVER_COMPUTE_RACE]`.
    const racy_hull = dir ++ "/racy.hull";
    try sys.writeFile(io, racy_hull,
        \\hull Bodies[64] { x: [64]f32 }
        \\@compute(64)
        \\fn bad(i: u32, b: mut Bodies) {
        \\  b.x[0] = 1.0
        \\}
        \\
    );
    var aw_race: Io.Writer.Allocating = .init(gpa);
    defer aw_race.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{racy_hull}, &aw_race.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_race.written(), "warning[W_PROVER_COMPUTE_RACE]") != null);

    // P1-9: scalar-only `@compute fn` without brackets/arithmetic still runs prover and warns.
    const scalar_hull = dir ++ "/scalar.hull";
    try sys.writeFile(io, scalar_hull,
        \\hull Stats[1] { total: f32 }
        \\@compute(64)
        \\fn bad_scalar(i: u32, s: mut Stats) {
        \\  s.total = 1.0
        \\}
        \\
    );
    var aw_scalar: Io.Writer.Allocating = .init(gpa);
    defer aw_scalar.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{scalar_hull}, &aw_scalar.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_scalar.written(), "warning[W_PROVER_COMPUTE_RACE]") != null);

    // P1-8: single-lane guard `if i == 0` suppresses the advisory warning cleanly.
    const lane0_hull = dir ++ "/lane0.hull";
    try sys.writeFile(io, lane0_hull,
        \\hull Stats[1] { total: f32 }
        \\@compute(64)
        \\fn ok_lane0(i: u32, s: mut Stats) {
        \\  if i == 0 {
        \\    s.total = 1.0
        \\  }
        \\}
        \\
    );
    var aw_lane0: Io.Writer.Allocating = .init(gpa);
    defer aw_lane0.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_fmt_check.runCheck(io, gpa, &.{lane0_hull}, &aw_lane0.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_lane0.written(), "W_PROVER_COMPUTE_RACE") == null);
}
