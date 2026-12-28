//! Unit and negative-oracle tests for Pass 22 (`@layout(aosoa4)` verification & layout parity).

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const root = @import("root.zig");

const gpa = std.testing.allocator;

test "@layout(aosoa4) geometry matches between hull-verify and hull-ir with zero SoA stagger" {
    const src =
        \\@layout(aosoa4)
        \\hull Bodies[1024] {
        \\  x: [1024]f32
        \\  y: [1024]f32
        \\  z: [1024]f32
        \\  vx: [1024]f32
        \\  vy: [1024]f32
        \\  vz: [1024]f32
        \\  ax: [1024]f32
        \\  ay: [1024]f32
        \\  az: [1024]f32
        \\  mass: [1024]f32
        \\  drag: [1024]f32
        \\  energy: [1024]f32
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var rep = try root.verify(gpa, src, &unit);
    defer rep.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 1), rep.slabs.items.len);

    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    const tbl = ir.findTable("Bodies").?;
    const s = &rep.slabs.items[0];

    // Header: 8 + 4*1024 = 4104B -> aligned up to 16B = 4112B.
    // 12 cols -> block_stride = 12 * 16 = 192B.
    // Data bytes: (1024 / 4) * 192 = 49152B (NO +384B SoA stagger!).
    // Total: alignUp(4112 + 49152 + 4, 16) = 53280B.
    try std.testing.expectEqual(syntax.ast.LayoutKind.aosoa4, tbl.layout_kind);
    try std.testing.expectEqual(@as(u32, 4112), tbl.data_offset);
    try std.testing.expectEqual(@as(u32, 192), tbl.block_stride);
    try std.testing.expectEqual(@as(u32, 53280), tbl.total_bytes);
    try std.testing.expectEqual(@as(u64, tbl.total_bytes), s.hull_bytes);

    for (s.fields.items, tbl.columns.items, 0..) |f, c, k| {
        try std.testing.expectEqualStrings(f.name, c.name);
        try std.testing.expectEqual(@as(u32, @intCast(k * 16)), c.block_offset);
        try std.testing.expectEqual(@as(u32, 4112 + @as(u32, @intCast(k * 16))), c.byte_offset);
        try std.testing.expectEqual(@as(u64, c.byte_offset), f.offset);
        try std.testing.expectEqual(@as(u64, 4096), f.byte_size);
    }
}

test "@layout(aosoa4) accepts shorthand f32/i32/u32 and @ephemeral" {
    const src =
        \\@layout(aosoa4) @ephemeral
        \\hull Short[16] {
        \\  x: f32
        \\  id: i32
        \\  flags: u32
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var rep = try root.verify(gpa, src, &unit);
    defer rep.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);
}

test "negative oracles: E_LAYOUT_INVALID for disallowed modifiers, capacities, columns, and GPU refs" {
    const bad_cases = [_][]const u8{
        // gpu hull / uniform hull / persist
        "@layout(aosoa4) gpu hull G[16] { x: [16]f32 }",
        "@layout(aosoa4) uniform hull U[4] { x: [4]f32 }",
        "@layout(aosoa4) hull P[16] persist { x: [16]f32 }",
        // capacity < 4 or % 4 != 0
        "@layout(aosoa4) hull C1 { x: f32 }",
        "@layout(aosoa4) hull C3[3] { x: [3]f32 }",
        "@layout(aosoa4) hull C5[5] { x: [5]f32 }",
        "@layout(aosoa4) hull C10[10] { x: [10]f32 }",
        "@layout(aosoa4) hull CMax[4294967295] { x: f32 }",
        // index / derived / empty
        "@layout(aosoa4) hull Ix[16] { x: [16]f32\n  index by_x on (x) }",
        "@layout(aosoa4) hull Dr[16] { x: [16]f32\n  derived n: u32 = count(x) }",
        "@layout(aosoa4) hull Empty[16] {}",
        // disallowed column types & mismatched lengths
        "@layout(aosoa4) hull BadF64[16] { x: [16]f64 }",
        "@layout(aosoa4) hull BadU8[16] { x: [16]u8 }",
        "@layout(aosoa4) hull BadU16[16] { x: [16]u16 }",
        "@layout(aosoa4) hull BadBool[16] { x: [16]bool }",
        "@layout(aosoa4) hull BadVec3[16] { x: [16]Vec3 }",
        "@layout(aosoa4) hull BadArena[16] { x: Arena(256) }",
        "@layout(aosoa4) hull BadUtf8[16] { x: Utf8(32) }",
        "@layout(aosoa4) hull BadHandle[16] { h: [16]Handle(BadHandle) }",
        "@layout(aosoa4) hull BadOpt[16] { x: [16]?f32 }",
        "@layout(aosoa4) hull BadOpt2[16] { x: ?f32 }",
        "@layout(aosoa4) hull BadLen[16] { x: [8]f32 }",
        "@layout(aosoa4) hull BadNest[16] { x: [16][4]f32 }",
        "enum Kind { A, B }\n@layout(aosoa4) hull BadEnum[16] { k: [16]Kind }",
        // GPU shader references
        "@layout(aosoa4) hull Hot[16] { x: [16]f32 }\n@compute(64) fn k(gid: u32, h: mut Hot) { h.x[gid] += 1.0 }",
        "@layout(aosoa4) hull Hot[16] { x: [16]f32 }\n@compute(64) fn k(gid: u32) { Hot.x[gid] += 1.0 }",
        "@layout(aosoa4) hull Hot[16] { x: [16]f32 }\n@gpu_fn fn read_x(i: u32, h: Hot) -> f32 { return h.x[i] }",
        "@layout(aosoa4) hull Hot[16] { x: [16]f32 }\n@varying struct V { @builtin(position) p: Vec4 }\n@vertex fn vs(@builtin(vertex_index) vid: u32) -> V { let v = Hot.x[vid]\n  return V(Vec4(v, 0.0, 0.0, 1.0)) }",
        "@layout(aosoa4) hull Hot[16] { x: [16]f32 }\n@varying struct V { @builtin(position) p: Vec4 }\n@fragment fn fs(inp: V) -> Vec4 { let v = Hot.x[0]\n  return Vec4(v, 0.0, 0.0, 1.0) }",
    };

    for (bad_cases) |src| {
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
        var rep = try root.verifyWithOptions(gpa, src, &unit, .{ .strict_lint = false });
        defer rep.deinit(gpa);
        try std.testing.expect(rep.hasCode("E_LAYOUT_INVALID"));
    }
}

test "gpu hull without Handle columns uses compact 8B header across verify and ir; Handle/CPU hulls keep gens" {
    const src =
        \\gpu hull Compact[256] {
        \\  val: [256]f32
        \\}
        \\gpu hull WithHandle[16] {
        \\  ref: [16]Handle(CpuTbl)
        \\  val: [16]f32
        \\}
        \\hull CpuTbl[16] {
        \\  val: [16]f32
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var rep = try root.verify(gpa, src, &unit);
    defer rep.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);

    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    // Compact gpu hull: 8B header (`_len` + `_gen`), zero `_pad0`, first column at offset 8
    const c_ir = ir.findTable("Compact").?;
    const c_v = &rep.slabs.items[0];
    try std.testing.expect(ir_mod.schema.hasCompactGpuHeader(c_ir));
    try std.testing.expectEqual(@as(u32, 8), c_ir.columns.items[0].byte_offset);
    try std.testing.expectEqual(@as(u64, 8), c_v.fields.items[0].offset);
    try std.testing.expectEqual(@as(u64, c_ir.total_bytes), c_v.hull_bytes);

    // gpu hull with Handle column: keeps 8 + 4*16 = 72B header
    const h_ir = ir.findTable("WithHandle").?;
    const h_v = &rep.slabs.items[1];
    try std.testing.expect(!ir_mod.schema.hasCompactGpuHeader(h_ir));
    try std.testing.expectEqual(@as(u32, 72), h_ir.columns.items[0].byte_offset);
    try std.testing.expectEqual(@as(u64, 72), h_v.fields.items[0].offset);
    try std.testing.expectEqual(@as(u64, h_ir.total_bytes), h_v.hull_bytes);

    // CPU hull: keeps 8 + 4*16 = 72B header (order + gens)
    const u_ir = ir.findTable("CpuTbl").?;
    const u_v = &rep.slabs.items[2];
    try std.testing.expect(!ir_mod.schema.hasCompactGpuHeader(u_ir));
    try std.testing.expectEqual(@as(u32, 72), u_ir.columns.items[0].byte_offset);
    try std.testing.expectEqual(@as(u64, 72), u_v.fields.items[0].offset);
    try std.testing.expectEqual(@as(u64, u_ir.total_bytes), u_v.hull_bytes);
}
