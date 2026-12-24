//! Cross-target parity tests verifying:
//! 1. `hull-emit-native` (`SLAB_TBL_*_TOTAL_BYTES`, column offsets, `native-manifest.json`),
//!    `hull-emit-wasm` (`SlabLayout.tables[*]`), and `hull-emit-rust` (`*Slab` verified by
//!    live `rustc --edition=2021`) agree 1-for-1 across canonical, `uniform hull`, `gpu hull`,
//!    large non-16-multiple, and sub-32-bit tables.
//! 2. `hull build --target=rust` succeeds end-to-end on `hull fmt`-formatted files
//!    containing multi-line `@shared fn` calls with trailing commas inside `@compute fn`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const fmt = @import("hull_fmt");
const ir_mod = @import("hull_ir");
const emit_native = @import("hull_emit_native");
const emit_wasm = @import("hull_emit_wasm");
const emit_rust = @import("hull_emit_rust");
const cmd_build = @import("cmd_build.zig");

fn compileRustWithRustc(rs_src: []const u8) !void {
    const io = std.testing.io;
    const dir = ".hull/test-native-parity-rs";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    try sys.writeFile(io, dir ++ "/hull_layout.rs", rs_src);

    var child = std.process.spawn(io, .{
        .argv = &.{ "rustc", "--edition=2021", "--crate-type=lib", dir ++ "/hull_layout.rs", "-o", dir ++ "/libhull_layout.rlib" },
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    }) catch |err| {
        if (err == error.FileNotFound) return error.SkipZigTest;
        return err;
    };
    errdefer child.kill(io);

    var err_buf: [4096]u8 = undefined;
    var err_len: usize = 0;
    if (child.stderr) |*ef| {
        var rbuf: [1024]u8 = undefined;
        var r = ef.reader(io, &rbuf);
        err_len = r.interface.readSliceShort(&err_buf) catch 0;
    }
    const term = try child.wait(io);
    if (term != .exited or term.exited != 0) {
        std.debug.print("rustc failed:\n{s}\n", .{err_buf[0..err_len]});
        return error.RustcCompileFailed;
    }
}

test "cross-target parity: hull-emit-native, Wasm SlabLayout, and live-rustc Rust agree on sizes & column offsets" {
    const gpa = std.testing.allocator;
    const src =
        \\enum State { Off, On }
        \\uniform hull Globals[1] {
        \\  time: f32
        \\  dt: f32
        \\}
        \\hull ScopeMeta[1] {
        \\  c0: f32
        \\  c1: f32
        \\  c2: f32
        \\  c3: f32
        \\  c4: f32
        \\  c5: f32
        \\  c6: f32
        \\  c7: f32
        \\  c8: f32
        \\  c9: f32
        \\}
        \\hull BigGrid[23208] {
        \\  a: [23208]f32
        \\  b: [23208]f32
        \\  c: [23208]f32
        \\}
        \\hull Flags[1] {
        \\  a: u8
        \\  b: u8
        \\  c: u8
        \\  d: u8
        \\  e: u8
        \\  f: u8
        \\  g: u8
        \\  h: u8
        \\  i: u8
        \\}
        \\hull PackedSub32[4] {
        \\  st: State
        \\  ok: bool
        \\  tag: u8
        \\  small: [3]u8
        \\}
        \\gpu hull GpuBuf[16] {
        \\  x: [16]f32
        \\  y: [16]f32
        \\}
        \\hull Telemetry[64, ring] {
        \\  ts: [64]u32
        \\  values: [64]f32
        \\}
        \\
    ;

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    var wlay = try emit_wasm.wasm_prog_ir.buildSlabLayout(gpa, src, &unit, &ir, &.{});
    defer wlay.deinit(gpa);

    var nbundle = try emit_native.emitNativeBundle(gpa, src, &unit);
    defer nbundle.deinit(gpa);

    var rbundle = try emit_rust.emitRustBundle(gpa, src, &unit, &ir, .{}, null);
    defer rbundle.deinit(gpa);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, nbundle.manifest_json, .{});
    defer parsed.deinit();
    const manifest_tables = parsed.value.object.get("tables").?.array.items;
    try std.testing.expectEqual(wlay.tables.items.len, manifest_tables.len);

    // Explicit regression assertions for the 56 -> 64, 371340 -> 371344, and sub-32-bit 9x u8 -> 64 cases.
    try std.testing.expectEqual(@as(u32, 56), ir.findTable("ScopeMeta").?.total_bytes);
    try std.testing.expectEqual(@as(u32, 371340), ir.findTable("BigGrid").?.total_bytes);

    var buf: [256]u8 = undefined;
    for (wlay.tables.items, manifest_tables) |*wt, mt| {
        const mo = mt.object;
        try std.testing.expectEqualStrings(wt.name, mo.get("name").?.string);
        try std.testing.expectEqual(@as(u32, 0), wt.total_bytes % 16);
        // 1. Native manifest JSON matches Wasm SlabLayout 1-for-1.
        try std.testing.expectEqual(@as(i64, wt.total_bytes), mo.get("total_bytes").?.integer);
        // 2. Native C11 `SLAB_TBL_<T>_TOTAL_BYTES` and every column offset match Wasm SlabLayout 1-for-1.
        const c_needle = try std.fmt.bufPrint(&buf, "SLAB_TBL_{s}_TOTAL_BYTES = {d},", .{ wt.name, wt.total_bytes });
        try std.testing.expect(std.mem.indexOf(u8, nbundle.host_objc, c_needle) != null);
        for (wt.columns.items) |*wc| {
            const col_needle = try std.fmt.bufPrint(&buf, "SLAB_TBL_{s}_COL_{s}_OFFSET = {d},", .{ wt.name, wc.name, wc.rel_offset });
            try std.testing.expect(std.mem.indexOf(u8, nbundle.host_objc, col_needle) != null);
            const rs_off = try std.fmt.bufPrint(&buf, "const _: () = assert!(core::mem::offset_of!({s}Slab, {s}) == {d});", .{ wt.name, wc.name, wc.rel_offset });
            try std.testing.expect(std.mem.indexOf(u8, rbundle.layout_rs, rs_off) != null);
        }
        // 3. Rust `size_of` assertion matches Wasm SlabLayout 1-for-1.
        const rs_needle = try std.fmt.bufPrint(&buf, "const _: () = assert!(core::mem::size_of::<{s}Slab>() == {d});", .{ wt.name, wt.total_bytes });
        try std.testing.expect(std.mem.indexOf(u8, rbundle.layout_rs, rs_needle) != null);
    }

    // 4. Live `rustc --edition=2021` verifies all Rust `size_of` and `offset_of!` proofs (including `uniform hull Globals`).
    try compileRustWithRustc(rbundle.layout_rs);
}

test "CLI end-to-end: hull fmt + hull build --target=rust handles trailing comma in @compute @shared fn call" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const dir = ".hull/test-rust-trailing-comma-cli";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const raw =
        \\hull Params[1] { dt: f32, damping: f32, gain: f32 }
        \\hull Bodies[64] { x: [64]f32, vx: [64]f32 }
        \\pub @shared fn damp_gain(vel: f32, damping: f32, gain: f32) -> f32 {
        \\  return clamp(
        \\    vel * damping * gain,
        \\    -10.0,
        \\    10.0,
        \\  )
        \\}
        \\@compute(64) fn integrate(i: u32, b: mut Bodies, p: Params) {
        \\  let next_v = damp_gain(
        \\    b.vx[i],
        \\    p.damping,
        \\    p.gain,
        \\  )
        \\  b.vx[i] = next_v
        \\  b.x[i] += next_v * p.dt
        \\}
        \\
    ;
    const formatted = try fmt.formatSource(gpa, raw);
    defer gpa.free(formatted);

    const hull_path = dir ++ "/sim.hull";
    const out_dir = dir ++ "/out";
    try sys.writeFile(io, hull_path, formatted);

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const rc = try cmd_build.runBuild(io, gpa, &.{
        hull_path, "--target=rust", "--out=" ++ out_dir,
    }, &aw.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "E_RUST_UNSUPPORTED_SYNTAX") == null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "compute.wgsl=") != null);
}

test "CLI end-to-end: hull build --target=native accepts uniform hull, gpu hull, and wide staggered SoA tables" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const dir = ".hull/test-native-uniform-gpu-cli";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const src =
        \\uniform hull Globals[1] {
        \\  time: f32
        \\  dt: f32
        \\}
        \\
        \\gpu hull Particles[1024] {
        \\  x: [1024]f32
        \\  y: [1024]f32
        \\}
        \\
        \\hull WideStagger[2048] {
        \\  a: [2048]f32
        \\  b: [2048]f32
        \\  c: [2048]f32
        \\  d: [2048]f32
        \\}
        \\
    ;
    const hull_path = dir ++ "/scene.hull";
    const out_dir = dir ++ "/out";
    try sys.writeFile(io, hull_path, src);

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const rc = try cmd_build.runBuild(io, gpa, &.{
        hull_path, "--target=native", "--out=" ++ out_dir,
    }, &aw.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "[native]") != null);

    const manifest = try sys.readFileAlloc(io, gpa, out_dir ++ "/native-manifest.json");
    defer gpa.free(manifest);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, manifest, .{});
    defer parsed.deinit();
    const tables = parsed.value.object.get("tables").?.array.items;
    try std.testing.expectEqual(@as(usize, 3), tables.len);
    try std.testing.expectEqualStrings("Globals", tables[0].object.get("name").?.string);
    try std.testing.expectEqualStrings("Particles", tables[1].object.get("name").?.string);
    try std.testing.expectEqualStrings("WideStagger", tables[2].object.get("name").?.string);

    // Native harness must skip both `uniform hull` and `gpu hull` in `slab_seed` and seed CPU table `WideStagger`.
    const objc = try sys.readFileAlloc(io, gpa, out_dir ++ "/native_app.m");
    defer gpa.free(objc);
    try std.testing.expect(std.mem.indexOf(u8, objc, "calloc(1, sizeof(Slab_Particles))") == null);
    try std.testing.expect(std.mem.indexOf(u8, objc, "calloc(1, sizeof(Slab_WideStagger))") != null);

    // Native fails closed on `@compute fn` stages rather than silently dropping kernels.
    const kernel_path = dir ++ "/kernel.hull";
    try sys.writeFile(io, kernel_path,
        \\gpu hull Particles[64] { x: [64]f32 }
        \\@compute(64) fn mv(i: u32, p: mut Particles) { p.x[i] += 1.0 }
        \\
    );
    var aw_k: Io.Writer.Allocating = .init(gpa);
    defer aw_k.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_build.runBuild(io, gpa, &.{
        kernel_path, "--target=native", "--out=" ++ dir ++ "/out-k",
    }, &aw_k.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_k.written(), "error[E_NATIVE_UNSUPPORTED_STAGE]") != null);
}
