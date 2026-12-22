//! Tests for 2D/3D `@compute fn` grids, `atomic_add`, and `gpu hull` tables: WGSL text, live Wasm
//! results in Node, `HULL_LAYOUT` metadata, and failures that do not depend on `hull check`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const root = @import("root.zig");
const harness = @import("tests_compute_fn.zig");

const TABLES =
    \\hull Hist[64] { bins: [64]u32, net: [64]i32, w: [64]f32 }
    \\hull Grid[4096] { cell: [4096]u32 }
    \\gpu hull Volume[4096] { density: [4096]f32, hits: [4096]u32 }
    \\
;

fn expectContains(text: []const u8, snippets: []const []const u8) !void {
    for (snippets) |snippet| if (std.mem.indexOf(u8, text, snippet) == null) {
        std.debug.print("missing `{s}` in:\n{s}\n", .{ snippet, text });
        return error.MissingSnippet;
    };
}

fn expectFailure(src: []const u8, want: anyerror, near: []const u8) !void {
    const gpa = std.testing.allocator;
    const full = try std.mem.concat(gpa, u8, &.{ TABLES, src });
    defer gpa.free(full);
    var unit = try syntax.parseUnit(gpa, full);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var ir = try ir_mod.lower(gpa, full, &unit);
    defer ir.deinit(gpa);
    var diag: root.CompileDiag = .{};
    if (root.compileProgramWasmWithDiag(gpa, full, &unit, &ir, &diag)) |ok| {
        var prog = ok;
        prog.deinit(gpa);
        std.debug.print("compiled, but must fail:\n{s}\n", .{src});
        return error.UnexpectedSuccess;
    } else |err| if (err != want) {
        std.debug.print("got {s}: {s}\n{s}\n", .{ @errorName(err), diag.message, src });
        return error.WrongError;
    }
    try std.testing.expectEqualStrings(near, full[diag.byte_offset..][0..near.len]);
    try std.testing.expect(diag.message.len > 0 and diag.hint.len > 0);
}

test "1D, 2D, and 3D kernels bind one invocation-id axis per parameter and run in Wasm" {
    const gpa = std.testing.allocator;
    var prog = try harness.compileSrc(gpa, TABLES ++
        \\@compute(4, 4, 4) fn fill(x: u32, y: u32, z: i32, g: mut Grid) {
        \\  let c = x + y * 16 + u32(z) * 256
        \\  if c < 4096 { g.cell[c] = x | (y << 8) | (u32(z) << 16) }
        \\}
        \\@compute(8, 8) fn plane(x: i32, y: i32, h: mut Hist) { h.w[(x + y * 8) & 63] = f32(x - y) }
        \\@compute(16, 1, 1) fn line(i: u32, h: mut Hist) { h.w[i] = 1.0 }
    );
    defer prog.deinit(gpa);
    const wgsl = prog.compute_wgsl.?;
    try expectContains(wgsl, &.{
        "@compute @workgroup_size(4, 4, 4)\nfn fill(@builtin(global_invocation_id) _hull_gid: vec3<u32>) {\n  let x: u32 = _hull_gid.x;\n  let y: u32 = _hull_gid.y;\n  let z: i32 = i32(_hull_gid.z);\n",
        "@compute @workgroup_size(8, 8)\nfn plane(@builtin(global_invocation_id) _hull_gid: vec3<u32>) {\n  let x: i32 = i32(_hull_gid.x);\n",
        "@compute @workgroup_size(16)\nfn line(@builtin(global_invocation_id) _hull_gid: vec3<u32>) {\n  if (_hull_gid.x >= _tbl_Hist._len) { return; }\n",
    });
    try expectContains(prog.dts, &.{"readonly fill: (x: number, y: number, z: number) => void;"});
    // Table lengths stay 0: only the 1D kernel has a length guard.
    try harness.runNodeTest(gpa, prog.bridge_js,
        \\const { actions: a, tables: t } = createProgram();
        \\for (let z = 0; z < 16; z++) for (let y = 0; y < 16; y++) for (let x = 0; x < 16; x++) a.fill(x, y, z);
        \\for (let c = 0; c < 4096; c++) assert.equal(t.Grid.cell[c], (c & 15) | (((c >> 4) & 15) << 8) | ((c >> 8) << 16));
        \\a.plane(3, 5);
        \\assert.equal(t.Hist.w[43], -2);
        \\a.line(2);
        \\assert.equal(t.Hist.w[2], 0);
        \\t.Hist.len = 3;
        \\a.line(2);
        \\assert.equal(t.Hist.w[2], 1);
    );
}

test "atomic_add returns the old value and turns every access to its column into an atomic operation" {
    const gpa = std.testing.allocator;
    var prog = try harness.compileSrc(gpa, TABLES ++
        \\@compute(8, 8) fn count(x: u32, y: u32, h: mut Hist) {
        \\  let old = atomic_add(h.bins[x], y)
        \\  h.w[x] = f32(old)
        \\  atomic_add(Hist.net[atomic_add(h.bins[x], 1) & 63], -2)
        \\}
        \\@compute fn mix_ops(i: u32, h: mut Hist) {
        \\  h.bins[i] = h.bins[i] + 1
        \\  h.bins[i] += 5
        \\  h.bins[i] -= 2
        \\  h.bins[i] &= 255
        \\  h.bins[i] |= 256
        \\  h.bins[i] ^= 1
        \\}
        \\@compute fn read_only(i: u32, h: Hist, g: mut Grid) { g.cell[i] = h.bins[i & 63] }
    );
    defer prog.deinit(gpa);
    const wgsl = prog.compute_wgsl.?;
    try expectContains(wgsl, &.{
        "  bins: array<atomic<u32>, 64>,",
        "  net: array<atomic<i32>, 64>,",
        "  w: array<f32, 64>,",
        "struct HistSlabRead {",
        "  bins: array<u32, 64>,",
        "var<storage, read_write> _tbl_Hist: HistSlab;",
        "let old = atomicAdd(&_tbl_Hist.bins[x], y);",
        "_ = atomicAdd(&_tbl_Hist.net[atomicAdd(&_tbl_Hist.bins[x], 1u) & 63u], -2);",
        "atomicStore(&_tbl_Hist.bins[i], atomicLoad(&_tbl_Hist.bins[i]) + 1u);",
        "_ = atomicAdd(&_tbl_Hist.bins[i], 5u);",
        "_ = atomicSub(&_tbl_Hist.bins[i], 2u);",
        "_ = atomicAnd(&_tbl_Hist.bins[i], 255u);",
        "_ = atomicOr(&_tbl_Hist.bins[i], 256u);",
        "_ = atomicXor(&_tbl_Hist.bins[i], 1u);",
        "_tbl_Grid.cell[i] = atomicLoad(&_tbl_Hist.bins[i & 63u]);",
    });
    try harness.runNodeTest(gpa, prog.bridge_js,
        \\const { actions: a, tables: t } = createProgram();
        \\t.Hist.bins[2] = 0xfffffffe;
        \\a.count(2, 5);
        \\assert.equal(t.Hist.w[2], Math.fround(0xfffffffe));
        \\assert.equal(t.Hist.bins[2], 4);
        \\assert.equal(t.Hist.net[3], -2);
        \\t.Hist.len = 64;
        \\t.Hist.bins[7] = 10;
        \\a.mix_ops(7);
        \\assert.equal(t.Hist.bins[7], (((10 + 1 + 5 - 2) & 255) | 256) ^ 1);
        \\assert.throws(() => a.count(64, 1), WebAssembly.RuntimeError);
    );
}

test "a table without atomic_add keeps plain columns and has no SlabRead twin" {
    const gpa = std.testing.allocator;
    var prog = try harness.compileSrc(gpa, TABLES ++ "@compute fn k(i: u32, h: mut Hist) { h.bins[i] += 1 }");
    defer prog.deinit(gpa);
    try expectContains(prog.compute_wgsl.?, &.{ "  bins: array<u32, 64>,", "_tbl_Hist.bins[i] += 1u;" });
    try std.testing.expect(std.mem.indexOf(u8, prog.compute_wgsl.?, "atomic") == null);
    try std.testing.expect(std.mem.indexOf(u8, prog.compute_wgsl.?, "SlabRead") == null);
}

test "gpu hull tables use no linear memory, export layout metadata, and have no Wasm kernel" {
    const gpa = std.testing.allocator;
    const cpu_tables = "hull A[4] { x: [4]f32 }\n";
    const code =
        \\action touch() { A.x[1] = 2.0 }
        \\action last() { B.y[3] = 7.0 }
    ;
    var plain = try harness.compileSrc(gpa, cpu_tables ++ "hull B[4] { y: [4]f32 }\n" ++ code);
    defer plain.deinit(gpa);
    var prog = try harness.compileSrc(gpa, cpu_tables ++
        \\gpu hull Volume[4096] { density: [4096]f32, vel: [4096]Vec4, hits: [4096]u32 }
        \\hull B[4] { y: [4]f32 }
        \\@compute fn decay(i: u32, v: mut Volume, a: A) { v.density[i] *= a.x[1] }
        \\@compute(4, 4, 4) fn splat(x: u32, y: u32, z: u32) { Volume.hits[x & 4095] = y + z }
        \\
    ++ code);
    defer prog.deinit(gpa);
    // The CPU program is byte-identical with and without the GPU-only table.
    try std.testing.expectEqualSlices(u8, plain.wasm_bytes, prog.wasm_bytes);
    try expectContains(prog.compute_wgsl.?, &.{ "struct VolumeSlab {", "capacity=4096, gpuOnly, totalBytes=", "fn decay(", "fn splat(" });
    try expectContains(prog.dts, &.{ "  readonly gpuOnly: true;\n  readonly byteLength: number;\n", "readonly gpuBytes: number;" });
    try std.testing.expect(std.mem.indexOf(u8, prog.dts, "VolumeTableView") == null);
    try std.testing.expect(std.mem.indexOf(u8, prog.dts, "decay") == null);
    try harness.runNodeTest(gpa, prog.bridge_js,
        \\const p = createProgram();
        \\const v = HULL_LAYOUT.tables.Volume;
        \\assert.deepEqual(Object.keys(p.tables), ["A", "B"]);
        \\assert.deepEqual(Object.keys(p.actions).sort(), ["hull_reset_authoritative", "hull_slab_hash", "last", "touch"]);
        \\assert.equal(v.gpuOnly, true);
        \\assert.equal(v.byteLength, v.totalBytes);
        \\assert.equal(HULL_LAYOUT.gpuBytes, v.byteLength);
        \\assert.ok(HULL_LAYOUT.totalBytes < 256);
        \\assert.equal(HULL_LAYOUT.tables.A.gpuOnly, undefined);
        \\for (const c of Object.values(v.columns)) {
        \\  assert.equal(c.offset, c.relOffset);
        \\  assert.ok(c.offset + c.bytes <= v.byteLength);
        \\}
        \\p.actions.touch();
        \\p.actions.last();
        \\assert.equal(p.tables.A.x[1], 2);
        \\assert.equal(p.tables.B.y[3], 7);
    );
}

test "CPU access to gpu hull tables and invalid atomics fail when `hull check` did not run" {
    const K = "@compute fn k(i: u32, v: mut Volume, h: mut Hist) { v.density[i] = 1.0 }\n";
    try expectFailure("action a() { Volume.density[0] = 1.0 }", error.GpuOnlyTable, "Volume.density[0]");
    try expectFailure("action a(v: mut Volume) { Hist.len = 1 }", error.GpuOnlyTable, "Volume) {");
    try expectFailure(K ++ "action a() { k(1) }", error.GpuOnlyTable, "k(1)");
    try expectFailure(K ++ "action b() { Hist.len = 1 }\naction a() { Hist.len = Volume.len }", error.GpuOnlyTable, "Volume.len");
    try expectFailure("action a() { atomic_add(Hist.bins[0], 1) }", error.AtomicTarget, "Hist.bins[0], 1");
    try expectFailure("@compute fn a(i: u32, h: mut Hist) { atomic_add(h.w[i], 1.0) }", error.AtomicTarget, "h.w[i]");
    try expectFailure("@compute fn a(i: u32, h: mut Hist) { atomic_add(h.bins[i], 1)\n h.bins[i] *= 2 }", error.UnsupportedWgsl, "*= 2");
    try expectFailure("@compute fn a(i: u32, h: Hist) { atomic_add(h.bins[i], 1) }", error.InvalidAssignTarget, "h.bins[i], 1");
    try expectFailure("@compute fn a(i: u32, h: mut Hist) { let x = if i > 2 { atomic_add(h.bins[i], 1) } else { 0 }\n h.w[i] = f32(x) }", error.UnsupportedWgsl, "if i > 2");
    try expectFailure("@compute fn a(i: u32, h: mut Hist) { h.bins[i] += atomic_add(h.bins[i], 1) }", error.UnsupportedWgsl, "+= atomic");
}
