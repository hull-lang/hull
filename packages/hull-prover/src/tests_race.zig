//! Positive and negative unit tests for `race_check.zig` (advisory GPU write-injectivity warnings).

const std = @import("std");
const root = @import("root.zig");

test "race_check: allows gid, affine stride*gid+offset, 3D gid, indirect gid, single-lane guards, multi-arg helpers, and atomic_add" {
    const gpa = std.testing.allocator;
    const safe_kernels = [_][]const u8{
        // 1. Direct gid index
        \\hull Bodies[64] { x: [64]f32, vx: [64]f32 }
        \\@compute(64)
        \\fn direct(i: u32, b: mut Bodies) {
        \\  b.x[i] += b.vx[i]
        \\}
        ,
        // 2. Affine `stride * gid + offset`
        \\hull Grid[128] { v: [128]f32 }
        \\@compute(64)
        \\fn affine(gid: u32, g: mut Grid) {
        \\  let base = gid * 2
        \\  if base + 1 < 128 {
        \\    g.v[base] = 1.0
        \\    g.v[base + 1] = 2.0
        \\  }
        \\}
        ,
        // 3. 3D grid index `x + y * 16 + z * 256`
        \\hull Vol[4096] { d: [4096]f32 }
        \\@compute(4, 4, 4)
        \\fn grid3d(x: u32, y: u32, z: u32, v: mut Vol) {
        \\  let c = x + y * 16 + z * 256
        \\  if c < 4096 { v.d[c] = 1.0 }
        \\}
        ,
        // 4. Unmasked indirect index array `slot = map.idx[gid]`
        \\hull Map[64] { idx: [64]u32 }
        \\hull Out[64] { val: [64]f32 }
        \\@compute(64)
        \\fn indirect(gid: u32, m: Map, o: mut Out) {
        \\  let slot = m.idx[gid]
        \\  if slot < 64 {
        \\    o.val[slot] = 3.0
        \\  }
        \\}
        ,
        // 5. Constant index with `atomic_add`
        \\hull Hist[64] { bins: [64]u32 }
        \\@compute(64)
        \\fn atomic_const(gid: u32, h: mut Hist) {
        \\  atomic_add(h.bins[0], 1)
        \\}
        ,
        // 6. P1-8: single-lane guard `if gid == 0`
        \\hull Stats[1] { total: f32 }
        \\@compute(64)
        \\fn lane_zero(gid: u32, s: mut Stats) {
        \\  if gid == 0 {
        \\    s.total = 1.0
        \\  }
        \\}
        ,
        // 7. P1-8: 2D single-lane guard `if x == 0 and y == 0`
        \\hull Stats[1] { total: f32 }
        \\@compute(8, 8)
        \\fn lane_zero_2d(x: u32, y: u32, s: mut Stats) {
        \\  if x == 0 and y == 0 {
        \\    s.total = 1.0
        \\  }
        \\}
        ,
        // 8. P1-8: multi-argument index helper combining all 2D axes
        \\hull Grid[256] { v: [256]f32 }
        \\@shared fn idx2d(x: u32, y: u32, w: u32) -> u32 requires x < 16 and y < 16 and w <= 16 { return x + y * w }
        \\@compute(8, 8)
        \\fn helper_2d(x: u32, y: u32, g: mut Grid) {
        \\  let c = idx2d(x, y, 16)
        \\  if c >= 0 and c < 256 { g.v[c] = 1.0 }
        \\}
        ,
    };
    for (safe_kernels, 0..) |src, idx| {
        var rep = try root.verifySource(gpa, src);
        defer rep.deinit(gpa);
        errdefer for (rep.diagnostics.items) |d| std.debug.print("safe[{d}] {s}: {s} ({s})\n", .{ idx, d.code, d.message, d.counterexample });
        try std.testing.expect(!rep.hasCode("W_PROVER_COMPUTE_RACE"));
        try std.testing.expect(rep.isAllSafe());
    }
}

test "race_check: emits advisory W_PROVER_COMPUTE_RACE for constant, scalar, mod, mask, abs, collapsed, and non-injective 2D writes" {
    const gpa = std.testing.allocator;
    const racy_kernels = [_][]const u8{
        // 1. Constant index write
        \\hull Bodies[64] { x: [64]f32 }
        \\@compute(64)
        \\fn const_write(i: u32, b: mut Bodies) {
        \\  b.x[0] = 1.0
        \\}
        ,
        // 2. Non-atomic scalar write (no brackets or arithmetic)
        \\hull Stats[1] { total: f32 }
        \\@compute(64)
        \\fn scalar_only(i: u32, s: mut Stats) {
        \\  s.total = 1.0
        \\}
        ,
        // 3. Loop variable independent of gid
        \\hull Bodies[64] { x: [64]f32 }
        \\@compute(64)
        \\fn loop_only(gid: u32, b: mut Bodies) {
        \\  for k in 0..8 {
        \\    b.x[k] = 2.0
        \\  }
        \\}
        ,
        // 4. Degenerate zeroed gid expression `gid - gid`
        \\hull Bodies[64] { x: [64]f32 }
        \\@compute(64)
        \\fn zeroed_gid(gid: u32, b: mut Bodies) {
        \\  let z = gid - gid
        \\  if z >= 0 and z < 64 { b.x[z] = 1.0 }
        \\}
        ,
        // 5. Collapsed division `gid / 2`
        \\hull Bodies[64] { x: [64]f32 }
        \\@compute(64)
        \\fn collapsed_div(gid: u32, b: mut Bodies) {
        \\  b.x[gid / 2] = 1.0
        \\}
        ,
        // 6. P0-2: modulo `gid % 4`
        \\hull Bodies[64] { x: [64]f32 }
        \\@compute(64)
        \\fn collapsed_mod(gid: u32, b: mut Bodies) {
        \\  b.x[gid % 4] = 1.0
        \\}
        ,
        // 7. P0-2: bitwise mask `gid & 1`
        \\hull Bodies[64] { x: [64]f32 }
        \\@compute(64)
        \\fn masked_gid(gid: u32, b: mut Bodies) {
        \\  b.x[gid & 1] = 1.0
        \\}
        ,
        // 8. P0-2: `abs(gid - 5)`
        \\hull Bodies[64] { x: [64]f32 }
        \\@compute(64)
        \\fn abs_gid(gid: u32, b: mut Bodies) {
        \\  let idx = abs(gid - 5)
        \\  if idx >= 0 and idx < 64 { b.x[idx] = 1.0 }
        \\}
        ,
        // 9. P0-2: 2D unscaled `x + y`
        \\hull Grid[128] { v: [128]f32 }
        \\@compute(8, 8)
        \\fn sum_2d(x: u32, y: u32, g: mut Grid) {
        \\  let c = x + y
        \\  if c < 128 { g.v[c] = 1.0 }
        \\}
        ,
        // 10. P0-2: 2D `x`-only write (collides across all y)
        \\hull Grid[128] { v: [128]f32 }
        \\@compute(8, 8)
        \\fn x_only_2d(x: u32, y: u32, g: mut Grid) {
        \\  if x < 128 { g.v[x] = 1.0 }
        \\}
        ,
    };
    for (racy_kernels, 0..) |src, idx| {
        var rep = try root.verifySource(gpa, src);
        defer rep.deinit(gpa);
        errdefer for (rep.diagnostics.items) |d| std.debug.print("racy[{d}] {s}: {s} ({s})\n", .{ idx, d.code, d.message, d.counterexample });
        // Advisory warning only: does not set isAllSafe() to false.
        try std.testing.expect(rep.isAllSafe());
        try std.testing.expect(rep.hasCode("W_PROVER_COMPUTE_RACE"));
        for (rep.diagnostics.items) |d| {
            if (std.mem.eql(u8, d.code, "W_PROVER_COMPUTE_RACE")) try std.testing.expect(d.isWarning());
        }
    }
}

test "compute @builtin bounds: local_invocation_index proves workgroup SRAM bounds and catches OOB" {
    const gpa = std.testing.allocator;
    const safe_src =
        \\gpu hull Out[128] { v: [128]f32 }
        \\@workgroup hull Scratch { tile: [128]Vec4h, part: [32]f32 }
        \\@compute(128)
        \\fn tiled_safe(
        \\  @builtin(local_invocation_index) lid: u32,
        \\  @builtin(workgroup_id) wid: u32,
        \\  o: mut Out,
        \\  wg: mut Scratch,
        \\) {
        \\  if wid >= 1u { return }
        \\  let sid = lid >> 2u
        \\  wg.tile[lid] = Vec4h(f16(1.0))
        \\  wg.part[sid] = f32(wg.tile[lid].x)
        \\  o.v[lid] = wg.part[sid]
        \\}
    ;
    var safe_rep = try root.verifySource(gpa, safe_src);
    defer safe_rep.deinit(gpa);
    try std.testing.expect(safe_rep.isAllSafe());
    try std.testing.expectEqual(@as(usize, 0), safe_rep.diagnostics.items.len);

    const oob_src =
        \\gpu hull Out[128] { v: [128]f32 }
        \\@workgroup hull Scratch { tile: [128]f32 }
        \\@compute(128)
        \\fn tiled_oob(
        \\  @builtin(local_invocation_index) lid: u32,
        \\  o: mut Out,
        \\  wg: mut Scratch,
        \\) {
        \\  wg.tile[lid + 1u] = 1.0
        \\  o.v[lid] = wg.tile[lid]
        \\}
    ;
    var oob_rep = try root.verifySource(gpa, oob_src);
    defer oob_rep.deinit(gpa);
    try std.testing.expect(!oob_rep.isAllSafe());
    try std.testing.expect(oob_rep.hasCode("E_PROVER_OOB"));

    // `@builtin(global_invocation_id)` (scalar, Vec3u, or with unused local_invocation_index) still runs race detection.
    const gid_racy_cases = [_][]const u8{
        \\gpu hull Out[16] { v: [16]f32 }
        \\@compute(16) fn racy_gid(@builtin(global_invocation_id) i: u32, o: mut Out) { o.v[0] = f32(i) }
        ,
        \\gpu hull Out[16] { v: [16]f32 }
        \\@compute(16) fn racy_gid_lid(@builtin(global_invocation_id) i: u32, @builtin(local_invocation_index) lid: u32, o: mut Out) { o.v[0] = f32(i) }
        ,
        \\gpu hull Out[16] { v: [16]f32 }
        \\@compute(16) fn racy_gid_vec(@builtin(global_invocation_id) id: Vec3u, o: mut Out) { o.v[0] = f32(id.x) }
        ,
    };
    for (gid_racy_cases) |src| {
        var gid_rep = try root.verifySource(gpa, src);
        defer gid_rep.deinit(gpa);
        try std.testing.expect(gid_rep.hasCode("W_PROVER_COMPUTE_RACE"));
    }
}
