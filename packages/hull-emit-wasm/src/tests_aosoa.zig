//! Differential, SIMD128, `@tune`, OOB trap, and bridge/WGSL contract tests for `@layout(aosoa4)`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const vm = @import("hull_wasm_vm");
const root = @import("root.zig");

const gpa = std.testing.allocator;

fn compile(src: []const u8, opts: root.CompileOptions, diag_out: ?*root.CompileDiag) !root.ProgramWasmBundle {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    return root.compileProgramWasmWithOptions(gpa, src, &unit, &ir, opts, diag_out);
}

fn runJsRuntime(argv: []const []const u8, stdin_data: []const u8) !void {
    var child = try std.process.spawn(std.testing.io, .{ .argv = argv, .stdin = .pipe, .stdout = .pipe, .stderr = .pipe });
    errdefer child.kill(std.testing.io);
    if (child.stdin) |*sf| {
        var wbuf: [4096]u8 = undefined;
        var w = sf.writer(std.testing.io, &wbuf);
        try w.interface.writeAll(stdin_data);
        try w.interface.flush();
        sf.close(std.testing.io);
        child.stdin = null;
    }
    var err_buf: [4096]u8 = undefined;
    var err_len: usize = 0;
    if (child.stderr) |*ef| {
        var rbuf: [1024]u8 = undefined;
        var r = ef.reader(std.testing.io, &rbuf);
        err_len = r.interface.readSliceShort(&err_buf) catch 0;
    }
    const term = try child.wait(std.testing.io);
    if (term != .exited or term.exited != 0) {
        std.debug.print("js stderr ({s}): {s}\n", .{ argv[0], err_buf[0..err_len] });
        return error.JsExecutionFailed;
    }
}

fn hasBytes(haystack: []const u8, needle: []const u8) bool {
    return std.mem.indexOf(u8, haystack, needle) != null;
}

const physics12_src =
    \\hull Soa[1024] {
    \\  x: [1024]f32  y: [1024]f32  z: [1024]f32
    \\  vx: [1024]f32  vy: [1024]f32  vz: [1024]f32
    \\  ax: [1024]f32  ay: [1024]f32  az: [1024]f32
    \\  mass: [1024]f32  drag: [1024]f32  energy: [1024]f32
    \\}
    \\@layout(aosoa4)
    \\hull Aosoa[1024] {
    \\  x: [1024]f32  y: [1024]f32  z: [1024]f32
    \\  vx: [1024]f32  vy: [1024]f32  vz: [1024]f32
    \\  ax: [1024]f32  ay: [1024]f32  az: [1024]f32
    \\  mass: [1024]f32  drag: [1024]f32  energy: [1024]f32
    \\}
    \\pub action seed(n: u32) {
    \\  let mut i: u32 = 0
    \\  while i < n {
    \\    let fi = f32(i)
    \\    let x0 = fi * 0.25 - 12.5
    \\    let y0 = fi * 0.125 + 3.0
    \\    let z0 = fi * 0.0625 - 1.5
    \\    let vx0 = f32((i * 13) & 63) * 0.05 - 1.25
    \\    let vy0 = f32((i * 17) & 63) * 0.04 - 1.0
    \\    let vz0 = f32((i * 23) & 31) * 0.03 - 0.5
    \\    let ax0 = f32(((i * 7) & 31) - 15) * 0.01
    \\    let ay0 = f32(((i * 11) & 31) - 15) * 0.01 - 0.098
    \\    let az0 = f32(((i * 5) & 15) - 7) * 0.005
    \\    let m0 = 1.0 + f32(i & 7) * 0.25
    \\    let d0 = 0.995 - f32(i & 3) * 0.001
    \\    Soa.x[i] = x0
    \\    Soa.y[i] = y0
    \\    Soa.z[i] = z0
    \\    Soa.vx[i] = vx0
    \\    Soa.vy[i] = vy0
    \\    Soa.vz[i] = vz0
    \\    Soa.ax[i] = ax0
    \\    Soa.ay[i] = ay0
    \\    Soa.az[i] = az0
    \\    Soa.mass[i] = m0
    \\    Soa.drag[i] = d0
    \\    Soa.energy[i] = 0.0
    \\    Aosoa.x[i] = x0
    \\    Aosoa.y[i] = y0
    \\    Aosoa.z[i] = z0
    \\    Aosoa.vx[i] = vx0
    \\    Aosoa.vy[i] = vy0
    \\    Aosoa.vz[i] = vz0
    \\    Aosoa.ax[i] = ax0
    \\    Aosoa.ay[i] = ay0
    \\    Aosoa.az[i] = az0
    \\    Aosoa.mass[i] = m0
    \\    Aosoa.drag[i] = d0
    \\    Aosoa.energy[i] = 0.0
    \\    i += 1
    \\  }
    \\}
    \\
    \\pub action step_soa(n: u32, dt: f32) {
    \\  for i in 0..n {
    \\    let nvx = (Soa.vx[i] + Soa.ax[i] * dt) * Soa.drag[i]
    \\    let nvy = (Soa.vy[i] + Soa.ay[i] * dt) * Soa.drag[i]
    \\    let nvz = (Soa.vz[i] + Soa.az[i] * dt) * Soa.drag[i]
    \\    Soa.vx[i] = nvx
    \\    Soa.vy[i] = nvy
    \\    Soa.vz[i] = nvz
    \\    Soa.x[i] += nvx * dt
    \\    Soa.y[i] += nvy * dt
    \\    Soa.z[i] += nvz * dt
    \\    Soa.energy[i] = 0.5 * Soa.mass[i] * (nvx * nvx + nvy * nvy + nvz * nvz)
    \\  }
    \\}
    \\
    \\pub action step_aosoa(n: u32, dt: f32) {
    \\  for i in 0..n {
    \\    let nvx = (Aosoa.vx[i] + Aosoa.ax[i] * dt) * Aosoa.drag[i]
    \\    let nvy = (Aosoa.vy[i] + Aosoa.ay[i] * dt) * Aosoa.drag[i]
    \\    let nvz = (Aosoa.vz[i] + Aosoa.az[i] * dt) * Aosoa.drag[i]
    \\    Aosoa.vx[i] = nvx
    \\    Aosoa.vy[i] = nvy
    \\    Aosoa.vz[i] = nvz
    \\    Aosoa.x[i] += nvx * dt
    \\    Aosoa.y[i] += nvy * dt
    \\    Aosoa.z[i] += nvz * dt
    \\    Aosoa.energy[i] = 0.5 * Aosoa.mass[i] * (nvx * nvx + nvy * nvy + nvz * nvz)
    \\  }
    \\}
    \\
    \\@tune(tile: [17, 64, 256, 0], unroll: [1, 2, 4])
    \\pub action step_aosoa_tuned(n: u32, dt: f32) {
    \\  for i in 0..n {
    \\    let nvx = (Aosoa.vx[i] + Aosoa.ax[i] * dt) * Aosoa.drag[i]
    \\    let nvy = (Aosoa.vy[i] + Aosoa.ay[i] * dt) * Aosoa.drag[i]
    \\    let nvz = (Aosoa.vz[i] + Aosoa.az[i] * dt) * Aosoa.drag[i]
    \\    Aosoa.vx[i] = nvx
    \\    Aosoa.vy[i] = nvy
    \\    Aosoa.vz[i] = nvz
    \\    Aosoa.x[i] += nvx * dt
    \\    Aosoa.y[i] += nvy * dt
    \\    Aosoa.z[i] += nvz * dt
    \\    Aosoa.energy[i] = 0.5 * Aosoa.mass[i] * (nvx * nvx + nvy * nvy + nvz * nvz)
    \\  }
    \\}
    \\
    \\@tune(tile: [19, 128, 0], unroll: [1, 2, 4])
    \\pub action step_aosoa_temporal(steps: u32, lo: u32, hi: u32, dt: f32) {
    \\  for s in 0..steps {
    \\    for i in lo..hi {
    \\      let nvx = (Aosoa.vx[i] + Aosoa.ax[i] * dt) * Aosoa.drag[i]
    \\      let nvy = (Aosoa.vy[i] + Aosoa.ay[i] * dt) * Aosoa.drag[i]
    \\      let nvz = (Aosoa.vz[i] + Aosoa.az[i] * dt) * Aosoa.drag[i]
    \\      Aosoa.vx[i] = nvx
    \\      Aosoa.vy[i] = nvy
    \\      Aosoa.vz[i] = nvz
    \\      Aosoa.x[i] += nvx * dt
    \\      Aosoa.y[i] += nvy * dt
    \\      Aosoa.z[i] += nvz * dt
    \\      Aosoa.energy[i] = 0.5 * Aosoa.mass[i] * (nvx * nvx + nvy * nvy + nvz * nvz)
    \\    }
    \\  }
    \\}
    \\
    \\pub action step_soa_range(steps: u32, lo: u32, hi: u32, dt: f32) {
    \\  let mut s: u32 = 0
    \\  while s < steps {
    \\    let mut i: u32 = lo
    \\    while i < hi {
    \\      let nvx = (Soa.vx[i] + Soa.ax[i] * dt) * Soa.drag[i]
    \\      let nvy = (Soa.vy[i] + Soa.ay[i] * dt) * Soa.drag[i]
    \\      let nvz = (Soa.vz[i] + Soa.az[i] * dt) * Soa.drag[i]
    \\      Soa.vx[i] = nvx
    \\      Soa.vy[i] = nvy
    \\      Soa.vz[i] = nvz
    \\      Soa.x[i] += nvx * dt
    \\      Soa.y[i] += nvy * dt
    \\      Soa.z[i] += nvz * dt
    \\      Soa.energy[i] = 0.5 * Soa.mass[i] * (nvx * nvx + nvy * nvy + nvz * nvz)
    \\      i += 1
    \\    }
    \\    s += 1
    \\  }
    \\}
    \\
    \\pub fn sum_soa_energy(n: u32) -> f32 {
    \\  let mut acc: f32 = 0.0
    \\  for i in 0..n { acc += Soa.energy[i] }
    \\  return acc
    \\}
    \\
    \\pub fn sum_aosoa_energy(n: u32) -> f32 {
    \\  let mut acc: f32 = 0.0
    \\  for i in 0..n { acc += Aosoa.energy[i] }
    \\  return acc
    \\}
    \\
    \\pub fn diff_bits(n: u32) -> u32 {
    \\  let mut bad: u32 = 0
    \\  let mut i: u32 = 0
    \\  while i < n {
    \\    if Soa.x[i] != Aosoa.x[i] { bad += 1 }
    \\    if Soa.y[i] != Aosoa.y[i] { bad += 1 }
    \\    if Soa.z[i] != Aosoa.z[i] { bad += 1 }
    \\    if Soa.vx[i] != Aosoa.vx[i] { bad += 1 }
    \\    if Soa.vy[i] != Aosoa.vy[i] { bad += 1 }
    \\    if Soa.vz[i] != Aosoa.vz[i] { bad += 1 }
    \\    if Soa.energy[i] != Aosoa.energy[i] { bad += 1 }
    \\    i += 1
    \\  }
    \\  return bad
    \\}
    \\
    \\pub fn read_soa_x(row: i32) -> f32 { return Soa.x[row] }
    \\pub fn read_aosoa_x(row: i32) -> f32 { return Aosoa.x[row] }
    \\pub fn write_soa_x(row: i32, v: f32) { Soa.x[row] = v }
    \\pub fn write_aosoa_x(row: i32, v: f32) { Aosoa.x[row] = v }
;

test "12-column physics differential parity (plain, @tune standalone, @tune temporal, reductions, OOB) in VM, Node V8, and Bun JSC" {
    var bundle = try compile(physics12_src, .{}, null);
    defer bundle.deinit(gpa);

    // 1. Verify real SIMD128 instructions were emitted (v128.load, v128.store, f32x4.add, f32x4.mul).
    try std.testing.expect(hasBytes(bundle.wasm_bytes, &.{ 0xFD, 0x00 })); // v128.load
    try std.testing.expect(hasBytes(bundle.wasm_bytes, &.{ 0xFD, 0x0B })); // v128.store
    try std.testing.expect(hasBytes(bundle.wasm_bytes, &.{ 0xFD, 0xE4, 0x01 })); // f32x4.add
    try std.testing.expect(hasBytes(bundle.wasm_bytes, &.{ 0xFD, 0xE6, 0x01 })); // f32x4.mul

    // 2. Verify structs.wgsl omits @layout(aosoa4) table with exact comment and program.d.ts is strict zero-any.
    try std.testing.expect(hasBytes(bundle.wgsl_structs, "// Table Aosoa omitted: CPU-only @layout(aosoa4)"));
    try std.testing.expect(!hasBytes(bundle.wgsl_structs, "struct AosoaSlab"));
    try std.testing.expect(hasBytes(bundle.wgsl_structs, "struct SoaSlab"));
    try std.testing.expect(!hasBytes(bundle.dts, "any"));
    try std.testing.expect(hasBytes(bundle.dts, "readonly layout: \"aosoa4\";"));
    try std.testing.expect(hasBytes(bundle.dts, "readonly blockStride: number;"));
    try std.testing.expect(hasBytes(bundle.dts, "readonly dataOffset: number;"));
    try std.testing.expect(hasBytes(bundle.dts, "readonly bytes: Uint8Array;"));
    try std.testing.expect(hasBytes(bundle.dts, "get_x(row: number): number;"));
    try std.testing.expect(hasBytes(bundle.dts, "set_x(row: number, value: number): void;"));

    // 3. Verify in hull-wasm-vm across odd lengths, all @tune configs, unaligned start, reductions, and OOB traps.
    var mod = try vm.Module.parse(gpa, bundle.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    const lengths = [_]i32{ 1, 3, 4, 5, 17, 67, 1024 };
    for (lengths) |n| {
        try inst.resetState();
        _ = try inst.call("seed", &.{.{ .i32 = 1024 }});
        _ = try inst.call("step_soa", &.{ .{ .i32 = n }, .{ .f32 = 0.016 } });
        _ = try inst.call("step_aosoa", &.{ .{ .i32 = n }, .{ .f32 = 0.016 } });
        try std.testing.expectEqual(@as(i32, 0), (try inst.call("diff_bits", &.{.{ .i32 = 1024 }})).?.i32);

        const s_soa = (try inst.call("sum_soa_energy", &.{.{ .i32 = n }})).?.f32;
        const s_aosoa = (try inst.call("sum_aosoa_energy", &.{.{ .i32 = n }})).?.f32;
        try std.testing.expectEqual(@as(u32, @bitCast(s_soa)), @as(u32, @bitCast(s_aosoa)));
    }

    // @tune standalone across ALL (tile, unroll) on odd length n=67 and full n=1024
    for ([_]i32{ 67, 1024 }) |n| {
        for ([_]u32{ 17, 64, 256, 0 }) |tile| {
            for ([_]u8{ 1, 2, 4 }) |u| {
                try inst.resetState();
                _ = try inst.call("__hull_set_tune_tile_step_aosoa_tuned", &.{.{ .i32 = @bitCast(tile) }});
                _ = try inst.call("__hull_set_tune_unroll_step_aosoa_tuned", &.{.{ .i32 = @intCast(u) }});
                _ = try inst.call("seed", &.{.{ .i32 = 1024 }});
                _ = try inst.call("step_soa", &.{ .{ .i32 = n }, .{ .f32 = 0.016 } });
                _ = try inst.call("step_aosoa_tuned", &.{ .{ .i32 = n }, .{ .f32 = 0.016 } });
                try std.testing.expectEqual(@as(i32, 0), (try inst.call("diff_bits", &.{.{ .i32 = 1024 }})).?.i32);
            }
        }
    }

    // @tune temporal with unaligned start (lo=1, 3, 5) and odd hi (67, 1023) across ALL (tile, unroll)
    for ([_]struct { lo: i32, hi: i32 }{ .{ .lo = 0, .hi = 67 }, .{ .lo = 1, .hi = 67 }, .{ .lo = 3, .hi = 5 }, .{ .lo = 5, .hi = 1023 } }) |rng| {
        for ([_]u32{ 19, 128, 0 }) |tile| {
            for ([_]u8{ 1, 2, 4 }) |u| {
                try inst.resetState();
                _ = try inst.call("__hull_set_tune_tile_step_aosoa_temporal", &.{.{ .i32 = @bitCast(tile) }});
                _ = try inst.call("__hull_set_tune_unroll_step_aosoa_temporal", &.{.{ .i32 = @intCast(u) }});
                _ = try inst.call("seed", &.{.{ .i32 = 1024 }});
                _ = try inst.call("step_soa_range", &.{ .{ .i32 = 4 }, .{ .i32 = rng.lo }, .{ .i32 = rng.hi }, .{ .f32 = 0.016 } });
                _ = try inst.call("step_aosoa_temporal", &.{ .{ .i32 = 4 }, .{ .i32 = rng.lo }, .{ .i32 = rng.hi }, .{ .f32 = 0.016 } });
                try std.testing.expectEqual(@as(i32, 0), (try inst.call("diff_bits", &.{.{ .i32 = 1024 }})).?.i32);
            }
        }
    }

    // OOB trap parity: row = -1 and row = 1024 trap on both SoA and AoSoA-4
    for ([_]i32{ -1, 1024 }) |bad_row| {
        try std.testing.expectError(error.UnreachableExecuted, inst.call("read_soa_x", &.{.{ .i32 = bad_row }}));
        try std.testing.expectError(error.UnreachableExecuted, inst.call("read_aosoa_x", &.{.{ .i32 = bad_row }}));
        try std.testing.expectError(error.UnreachableExecuted, inst.call("write_soa_x", &.{ .{ .i32 = bad_row }, .{ .f32 = 1.0 } }));
        try std.testing.expectError(error.UnreachableExecuted, inst.call("write_aosoa_x", &.{ .{ .i32 = bad_row }, .{ .f32 = 1.0 } }));
    }
    try std.testing.expectError(error.UnreachableExecuted, inst.call("step_aosoa", &.{ .{ .i32 = 1025 }, .{ .f32 = 0.016 } }));
    try std.testing.expectError(error.UnreachableExecuted, inst.call("step_aosoa_tuned", &.{ .{ .i32 = 1025 }, .{ .f32 = 0.016 } }));

    // 4. Verify in Node V8 AND Bun JSC via generated `program.js` bridge!
    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, bundle.bridge_js);
    try script.appendSlice(gpa,
        \\
        \\import assert from "node:assert/strict";
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\assert.equal(HULL_LAYOUT.tables.Aosoa.layout, "aosoa4");
        \\assert.equal(HULL_LAYOUT.tables.Aosoa.blockStride, 192);
        \\assert.equal(HULL_LAYOUT.tables.Aosoa.dataOffset, 4112);
        \\assert.equal(Object.keys(HULL_LAYOUT.tables.Aosoa.columns).length, 0);
        \\assert.equal(HULL_LAYOUT.tables.Aosoa.blockColumns.ax.blockOffset, 0);
        \\assert.equal(HULL_LAYOUT.tables.Aosoa.blockColumns.ay.blockOffset, 16);
        \\assert.equal(HULL_LAYOUT.tables.Aosoa.blockColumns.z.blockOffset, 176);
        \\
        \\const prog = createProgram();
        \\// Safety: NO flat typed-array column slices on @layout(aosoa4) table!
        \\assert.equal(prog.tables.Aosoa.x, undefined);
        \\assert.equal(prog.tables.Aosoa.vx, undefined);
        \\assert.equal(prog.tables.Aosoa.layout, "aosoa4");
        \\assert.equal(prog.tables.Aosoa.blockStride, 192);
        \\assert.equal(prog.tables.Aosoa.dataOffset, 4112);
        \\assert.equal(prog.tables.Aosoa.bytes instanceof Uint8Array, true);
        \\assert.equal(prog.tables.Aosoa.bytes.byteLength, (1024 / 4) * 192);
        \\
        \\for (const n of [1, 3, 4, 5, 17, 67, 1024]) {
        \\  prog.actions.hull_reset_authoritative();
        \\  prog.actions.seed(1024);
        \\  prog.actions.step_soa(n, 0.016);
        \\  prog.actions.step_aosoa(n, 0.016);
        \\  assert.equal(prog.actions.diff_bits(1024), 0, `diff_bits != 0 at n=${n}`);
        \\  for (let i = 0; i < 1024; i++) {
        \\    assert.equal(prog.tables.Aosoa.get_x(i), prog.tables.Soa.x[i]);
        \\    assert.equal(prog.tables.Aosoa.get_energy(i), prog.tables.Soa.energy[i]);
        \\  }
        \\}
        \\
        \\// Verify set_<col> / get_<col> roundtrip and strict OOB / disposed errors
        \\prog.tables.Aosoa.set_x(5, 123.5);
        \\assert.equal(prog.tables.Aosoa.get_x(5), 123.5);
        \\assert.equal(prog.actions.read_aosoa_x(5), 123.5);
        \\assert.throws(() => prog.tables.Aosoa.get_x(-1), RangeError);
        \\assert.throws(() => prog.tables.Aosoa.get_x(1024), RangeError);
        \\assert.throws(() => prog.tables.Aosoa.set_x(1.5, 0), RangeError);
        \\
        \\// Verify hull_slab_hash changes when AoSoA-4 data changes
        \\const h1 = prog.actions.hull_slab_hash();
        \\prog.tables.Aosoa.set_z(1023, 99.25);
        \\const h2 = prog.actions.hull_slab_hash();
        \\assert.notEqual(h1, h2);
        \\
        \\const getX = prog.tables.Aosoa.get_x;
        \\const setX = prog.tables.Aosoa.set_x;
        \\prog.dispose();
        \\assert.throws(() => getX(0), /disposed/);
        \\assert.throws(() => setX(0, 1.0), /disposed/);
    );

    try runJsRuntime(&.{ "node", "--input-type=module" }, script.items);
    runJsRuntime(&.{ "bun", "-" }, script.items) catch |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    };
}

test "@layout(aosoa4) supports mixed-table scalar fallback, shifted base+i fallback, shorthand cols, i32/u32, const indices, and order" {
    const src =
        \\hull Flat[32] {
        \\  v: [32]f32
        \\}
        \\@layout(aosoa4)
        \\hull Packed[32] {
        \\  v: f32
        \\  tag: i32
        \\  mask: u32
        \\}
        \\pub action fill_and_mix(n: u32, base: i32) {
        \\  for i in 0..n {
        \\    Flat.v[i] = f32(i) * 2.0 + 1.0
        \\    Packed.tag[i] = i32(i) * -3
        \\    Packed.mask[i] = u32(i) * u32(5)
        \\  }
        \\  // Mixed SoA + AoSoA-4 loop: safely falls back to scalar without miscompiling!
        \\  for i in 0..n {
        \\    Packed.v[i] = Flat.v[i] + f32(Packed.tag[i])
        \\  }
        \\  // Shifted base + i on AoSoA-4: safely falls back to scalar!
        \\  for i in 0..4 {
        \\    Packed.v[base + i] += 10.0
        \\  }
        \\  // Constant index + order header access
        \\  Packed.v[7] += 0.5
        \\  Packed.order[3] = 17
        \\}
        \\pub fn get_v(i: u32) -> f32 { return Packed.v[i] }
        \\pub fn get_tag(i: u32) -> i32 { return Packed.tag[i] }
        \\pub fn get_mask(i: u32) -> u32 { return Packed.mask[i] }
        \\pub fn get_ord3() -> u32 { return Packed.order[3] }
    ;
    var bundle = try compile(src, .{}, null);
    defer bundle.deinit(gpa);

    var mod = try vm.Module.parse(gpa, bundle.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    _ = try inst.call("fill_and_mix", &.{ .{ .i32 = 25 }, .{ .i32 = 3 } });
    for (0..25) |row| {
        const i: i32 = @intCast(row);
        const tag: i32 = i * -3;
        const mask: u32 = @as(u32, @intCast(row)) * 5;
        var want: f32 = @as(f32, @floatFromInt(row)) * 2.0 + 1.0 + @as(f32, @floatFromInt(tag));
        if (row >= 3 and row < 7) want += 10.0;
        if (row == 7) want += 0.5;
        try std.testing.expectEqual(@as(u32, @bitCast(want)), @as(u32, @bitCast((try inst.call("get_v", &.{.{ .i32 = i }})).?.f32)));
        try std.testing.expectEqual(tag, (try inst.call("get_tag", &.{.{ .i32 = i }})).?.i32);
        try std.testing.expectEqual(@as(i32, @bitCast(mask)), (try inst.call("get_mask", &.{.{ .i32 = i }})).?.i32);
    }
    try std.testing.expectEqual(@as(i32, 17), (try inst.call("get_ord3", &.{})).?.i32);
}

fn compileAosoaOnce(alloc: std.mem.Allocator, src: []const u8) !void {
    var unit = try syntax.parseUnit(alloc, src);
    defer unit.deinit(alloc);
    var ir = try ir_mod.lower(alloc, src, &unit);
    defer ir.deinit(alloc);
    var bundle = try root.compileProgramWasmWithOptions(alloc, src, &unit, &ir, .{}, null);
    bundle.deinit(alloc);
}

test "compileProgramWasmWithOptions frees everything on every allocation failure for @layout(aosoa4)" {
    const src =
        \\@layout(aosoa4)
        \\hull B[64] { x: [64]f32  vx: [64]f32  ax: [64]f32 }
        \\@tune(tile: [32, 0], unroll: [1, 2, 4])
        \\pub action step(steps: u32, n: u32, dt: f32) {
        \\  for s in 0..steps { for i in 0..n { B.vx[i] += B.ax[i] * dt
        \\    B.x[i] += B.vx[i] * dt } }
        \\}
    ;
    try std.testing.checkAllAllocationFailures(gpa, compileAosoaOnce, .{src});
}
