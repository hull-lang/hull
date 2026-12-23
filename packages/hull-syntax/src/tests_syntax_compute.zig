//! Unit tests for `@compute`, `@compute(N)`, and `@compute(workgroup: N)` syntax parsing.

const std = @import("std");
const root = @import("root.zig");
const ast = root.ast;

test "parses @compute, @compute(N), @compute(workgroup: N) with pub and multiline forms" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Bodies[64] { x: [64]f32 }
        \\@compute fn k0(i: u32, b: mut Bodies) { b.x[i] += 1.0 }
        \\@compute(32) fn k1(i: u32, b: mut Bodies) { b.x[i] += 1.0 }
        \\@compute(workgroup: 128)
        \\fn k2(i: u32, b: mut Bodies) { b.x[i] += 1.0 }
        \\pub @compute(256) fn k3(i: u32, b: mut Bodies) { b.x[i] += 1.0 }
        \\@compute(1) pub fn k4(i: u32, b: mut Bodies) { b.x[i] += 1.0 }
    ;
    var unit = try root.parseUnit(gpa, src);
    defer unit.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 6), unit.parse.decls.len);

    const is_comp = unit.parse.decls.items(.is_compute);
    const wg = unit.parse.decls.items(.workgroup_size);
    const pubs = unit.parse.decls.items(.is_pub);

    try std.testing.expect(!is_comp[0]);
    try std.testing.expect(is_comp[1]);
    try std.testing.expectEqual([3]u32{ 64, 1, 1 }, wg[1]);
    try std.testing.expect(is_comp[2]);
    try std.testing.expectEqual([3]u32{ 32, 1, 1 }, wg[2]);
    try std.testing.expect(is_comp[3]);
    try std.testing.expectEqual([3]u32{ 128, 1, 1 }, wg[3]);
    try std.testing.expect(is_comp[4]);
    try std.testing.expect(pubs[4]);
    try std.testing.expectEqual([3]u32{ 256, 1, 1 }, wg[4]);
    try std.testing.expect(is_comp[5]);
    try std.testing.expect(pubs[5]);
    try std.testing.expectEqual([3]u32{ 1, 1, 1 }, wg[5]);
}

test "negative oracle: invalid @compute workgroup sizes and invalid targets emit E_SYNTAX_COMPUTE" {
    const gpa = std.testing.allocator;
    const cases = [_][]const u8{
        "@compute(0) fn bad(i: u32) {}",
        "@compute(257) fn bad(i: u32) {}",
        "@compute(workgroup: 0) fn bad(i: u32) {}",
        "@compute(workgroup: 512) fn bad(i: u32) {}",
        "@compute(other: 64) fn bad(i: u32) {}",
        "@compute() fn bad(i: u32) {}",
        "@compute(257, 1) fn bad(i: u32) {}",
        "@compute(1, 257) fn bad(i: u32) {}",
        "@compute(1, 1, 65) fn bad(i: u32) {}",
        "@compute(8, 0, 1) fn bad(i: u32) {}",
        "@compute(16, 32) fn bad(i: u32) {}",
        "@compute(8, 8, 8) fn bad(i: u32) {}",
        "@compute(4, 4, 4, 1) fn bad(i: u32) {}",
        "@compute(4 4) fn bad(i: u32) {}",
        "@compute(,) fn bad(i: u32) {}",
        "@compute(0x8) fn bad(i: u32) {}",
        "@compute hull Foo { x: f32 }",
        "@compute @shared fn bad(x: f32) -> f32 { return x }",
        "@compute",
    };
    for (cases) |c| {
        var unit = try root.parseUnit(gpa, c);
        defer unit.deinit(gpa);
        try std.testing.expect(unit.parse.diagnostics.items.len > 0);
        try std.testing.expectEqualStrings("E_SYNTAX_COMPUTE", unit.parse.diagnostics.items[0].code);
    }
}

test "parses 2D and 3D @compute workgroups up to the WebGPU Core limits" {
    const gpa = std.testing.allocator;
    const cases = [_]struct { src: []const u8, size: [3]u32 }{
        .{ .src = "@compute(8, 8) fn k(x: u32, y: u32) {}", .size = .{ 8, 8, 1 } },
        .{ .src = "@compute(4, 4, 4) fn k(x: u32, y: u32, z: u32) {}", .size = .{ 4, 4, 4 } },
        .{ .src = "@compute(workgroup: 8, 8, 4) fn k(x: u32) {}", .size = .{ 8, 8, 4 } },
        .{ .src = "@compute(1, 256) fn k(x: u32) {}", .size = .{ 1, 256, 1 } },
        .{ .src = "@compute(2, 2, 64,) fn k(x: u32) {}", .size = .{ 2, 2, 64 } },
    };
    for (cases) |c| {
        var unit = try root.parseUnit(gpa, c.src);
        defer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
        try std.testing.expectEqual(c.size, unit.parse.decls.items(.workgroup_size)[0]);
    }
}

test "parses gpu hull as a contextual prefix and rejects CPU-only table features" {
    const gpa = std.testing.allocator;
    const src =
        \\gpu hull Grid[4096] { rho: [4096]f32 }
        \\pub gpu hull Shared[4] { x: [4]f32 }
        \\hull Cpu[4] { gpu: [4]f32 }
        \\action f(gpu: u32) { let g = gpu }
    ;
    var unit = try root.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    try std.testing.expectEqualSlices(bool, &.{ true, true, false, false }, unit.parse.decls.items(.is_gpu_only));
    try std.testing.expectEqualSlices(bool, &.{ false, true, false, false }, unit.parse.decls.items(.is_pub));
    try std.testing.expectEqual(@as(u32, 4096), unit.parse.decls.items(.capacity)[0]);

    for ([_][]const u8{ "gpu hull Log[8, ring] { x: [8]u32 }", "gpu hull Save[8] persist { x: [8]u32 }" }) |bad| {
        var bad_unit = try root.parseUnit(gpa, bad);
        defer bad_unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 1), bad_unit.parse.diagnostics.items.len);
        try std.testing.expectEqualStrings("E_SYNTAX_GPU_HULL", bad_unit.parse.diagnostics.items[0].code);
    }
}

test "parses uniform hull, @ephemeral hull, @varying struct, @vertex fn, and @fragment fn" {
    const gpa = std.testing.allocator;
    const src =
        \\uniform hull Frame[1] { view_proj: Mat4, time: f32 }
        \\@ephemeral hull Particles[64] { pos: [64]Vec3 }
        \\@varying struct VsOut {
        \\  @builtin(position) clip_pos: Vec4
        \\  @location(0) wp: Vec3
        \\}
        \\@vertex fn vs_main(@builtin(vertex_index) vi: u32, u: Frame) -> VsOut {
        \\  return VsOut(Vec4(0.0), Vec3(0.0))
        \\}
        \\@fragment fn fs_main(fin: VsOut, @builtin(front_facing) front: bool, u: Frame) -> Vec4 {
        \\  return Vec4(1.0)
        \\}
    ;
    var unit = try root.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 5), unit.parse.decls.len);
    try std.testing.expect(unit.parse.decls.items(.is_uniform)[0]);
    try std.testing.expect(unit.parse.decls.items(.is_gpu_only)[0]);
    try std.testing.expect(unit.parse.decls.items(.is_ephemeral)[1]);
    try std.testing.expect(!unit.parse.decls.items(.is_gpu_only)[1]);
    try std.testing.expect(unit.parse.decls.items(.is_varying)[2]);
    try std.testing.expect(unit.parse.decls.items(.is_vertex)[3]);
    try std.testing.expect(unit.parse.decls.items(.is_fragment)[4]);

    const bads = [_]struct { src: []const u8, code: []const u8 }{
        .{ .src = "@ephemeral fn f() {}", .code = "E_SYNTAX_EPHEMERAL" },
        .{ .src = "@varying hull Foo { x: f32 }", .code = "E_SYNTAX_VARYING" },
        .{ .src = "@vertex hull Foo { x: f32 }", .code = "E_SYNTAX_RENDER" },
        .{ .src = "@vertex @fragment fn bad() {}", .code = "E_SYNTAX_RENDER" },
    };
    for (bads) |b| {
        var bu = try root.parseUnit(gpa, b.src);
        defer bu.deinit(gpa);
        try std.testing.expect(bu.parse.diagnostics.items.len > 0);
        try std.testing.expectEqualStrings(b.code, bu.parse.diagnostics.items[0].code);
    }
}

test "parses @gpu_fn inline, multiline, and with pub; rejects invalid targets and combinations" {
    const gpa = std.testing.allocator;
    const src =
        \\gpu hull Occ[1024] { mat: [1024]u32 }
        \\@gpu_fn
        \\fn march(p: Vec2, dir: Vec2, occ: Occ) -> Vec3 {
        \\  return Vec3(p.x, dir.y, f32(occ.mat[0]))
        \\}
        \\@gpu_fn fn helper(x: f32) -> f32 { return x }
        \\pub @gpu_fn fn pub_helper(x: f32) -> f32 { return x }
        \\@gpu_fn pub fn pub_helper2(x: f32) -> f32 { return x }
    ;
    var unit = try root.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 5), unit.parse.decls.len);
    try std.testing.expectEqualSlices(bool, &.{ false, true, true, true, true }, unit.parse.decls.items(.is_gpu_fn));
    try std.testing.expectEqualSlices(bool, &.{ false, false, false, true, true }, unit.parse.decls.items(.is_pub));

    const bads = [_]struct { src: []const u8, code: []const u8 }{
        .{ .src = "@gpu_fn", .code = "E_SYNTAX_GPU_FN" },
        .{ .src = "@gpu_fn hull Foo { x: f32 }", .code = "E_SYNTAX_GPU_FN" },
        .{ .src = "@gpu_fn @shared fn bad(x: f32) -> f32 { return x }", .code = "E_SYNTAX_GPU_FN" },
        .{ .src = "@gpu_fn @compute fn bad(i: u32) {}", .code = "E_SYNTAX_GPU_FN" },
        .{ .src = "@gpu_fn @fragment fn bad() -> Vec4 { return Vec4(1.0) }", .code = "E_SYNTAX_RENDER" },
    };
    for (bads) |b| {
        var bu = try root.parseUnit(gpa, b.src);
        defer bu.deinit(gpa);
        try std.testing.expect(bu.parse.diagnostics.items.len > 0);
        try std.testing.expectEqualStrings(b.code, bu.parse.diagnostics.items[0].code);
    }
}
