//! Unit tests for Step 0 Primitive #3 — Layer-1 value math types
//! (`Vec2`, `Vec3`, `Vec4`, `Quat`, `Mat4`, `Aabb`) in `hull-ir`.

const std = @import("std");
const syntax = @import("hull_syntax");
const root = @import("root.zig");
const schema = root.schema;

test "ScalarType value math ABI sizes, WGSL/SIMD128 alignments, and f32 lanes" {
    const cases = [_]struct { st: schema.ScalarType, sz: u32, al: u32, lanes: u32 }{
        .{ .st = .vec2_t, .sz = 8, .al = 8, .lanes = 2 },
        .{ .st = .vec3_t, .sz = 16, .al = 16, .lanes = 4 },
        .{ .st = .vec4_t, .sz = 16, .al = 16, .lanes = 4 },
        .{ .st = .quat_t, .sz = 16, .al = 16, .lanes = 4 },
        .{ .st = .mat4_t, .sz = 64, .al = 16, .lanes = 16 },
        .{ .st = .aabb_t, .sz = 32, .al = 16, .lanes = 8 },
    };
    for (cases) |c| {
        try std.testing.expectEqual(c.sz, c.st.elemSize());
        try std.testing.expectEqual(c.al, c.st.elemAlign());
        try std.testing.expectEqual(c.lanes, c.st.f32Lanes());
    }
}

test "lower packs scalar math fields alignment-descending with 16-byte WGSL/SIMD128 alignment" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Transform[4] {
        \\  pos: Vec3
        \\  vel: Vec2
        \\  rot: Quat
        \\  color: Vec4
        \\  xform: Mat4
        \\  bounds: Aabb
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var ir = try root.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    const tbl = ir.findTable("Transform").?;
    // Header: 8 + 4 * 4 = 24B. First 16B-aligned column starts at alignUp(24, 16) = 32.
    try std.testing.expectEqual(@as(u32, 24), tbl.header_bytes);
    try std.testing.expectEqual(@as(usize, 6), tbl.columns.items.len);

    // Alignment DESC (16B cols alphabetically, then 8B `vel`):
    // bounds (32..64), color (64..80), pos (80..96), rot (96..112), xform (112..176), vel (176..184)
    const expected = [_]struct {
        name: []const u8,
        st: schema.ScalarType,
        sz: u32,
        al: u32,
        off: u32,
    }{
        .{ .name = "bounds", .st = .aabb_t, .sz = 32, .al = 16, .off = 32 },
        .{ .name = "color", .st = .vec4_t, .sz = 16, .al = 16, .off = 64 },
        .{ .name = "pos", .st = .vec3_t, .sz = 16, .al = 16, .off = 80 },
        .{ .name = "rot", .st = .quat_t, .sz = 16, .al = 16, .off = 96 },
        .{ .name = "xform", .st = .mat4_t, .sz = 64, .al = 16, .off = 112 },
        .{ .name = "vel", .st = .vec2_t, .sz = 8, .al = 8, .off = 176 },
    };
    for (expected, 0..) |e, idx| {
        const col = &tbl.columns.items[idx];
        try std.testing.expectEqualStrings(e.name, col.name);
        try std.testing.expectEqual(schema.ColumnKind.scalar, col.kind);
        try std.testing.expectEqual(e.st, col.elem_type);
        try std.testing.expectEqual(e.sz, col.elem_size);
        try std.testing.expectEqual(e.al, col.alignment);
        try std.testing.expectEqual(e.sz, col.byte_size);
        try std.testing.expectEqual(e.off, col.byte_offset);
        try std.testing.expectEqual(@as(u32, 0), col.byte_offset % col.alignment);
    }
    // dirty_offset = 184, +4 = 188, aligned to max_align(16) = 192
    try std.testing.expectEqual(@as(u32, 184), tbl.dirty_offset);
    try std.testing.expectEqual(@as(u32, 192), tbl.total_bytes);
}

test "lower packs SoA math array columns with exact strides, 16-byte offsets, and slab totals" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Bodies[16] {
        \\  pos: [16]Vec3
        \\  vel: [16]Vec2
        \\  rot: [16]Quat
        \\  color: [16]Vec4
        \\  xform: [16]Mat4
        \\  bounds: [16]Aabb
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var ir = try root.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    const tbl = ir.findTable("Bodies").?;
    // Header: 8 + 4 * 16 = 72B -> alignUp(72, 16) = 80
    try std.testing.expectEqual(@as(u32, 72), tbl.header_bytes);
    const expected = [_]struct {
        name: []const u8,
        st: schema.ScalarType,
        elem_sz: u32,
        al: u32,
        bytes: u32,
        off: u32,
    }{
        .{ .name = "bounds", .st = .aabb_t, .elem_sz = 32, .al = 16, .bytes = 512, .off = 80 },
        .{ .name = "color", .st = .vec4_t, .elem_sz = 16, .al = 16, .bytes = 256, .off = 592 },
        .{ .name = "pos", .st = .vec3_t, .elem_sz = 16, .al = 16, .bytes = 256, .off = 848 },
        .{ .name = "rot", .st = .quat_t, .elem_sz = 16, .al = 16, .bytes = 256, .off = 1104 },
        .{ .name = "xform", .st = .mat4_t, .elem_sz = 64, .al = 16, .bytes = 1024, .off = 1360 },
        .{ .name = "vel", .st = .vec2_t, .elem_sz = 8, .al = 8, .bytes = 128, .off = 2384 },
    };
    for (expected, 0..) |e, idx| {
        const col = &tbl.columns.items[idx];
        try std.testing.expectEqualStrings(e.name, col.name);
        try std.testing.expectEqual(schema.ColumnKind.array, col.kind);
        try std.testing.expectEqual(@as(u32, 16), col.len);
        try std.testing.expectEqual(e.st, col.elem_type);
        try std.testing.expectEqual(e.elem_sz, col.elem_size);
        try std.testing.expectEqual(e.al, col.alignment);
        try std.testing.expectEqual(e.bytes, col.byte_size);
        try std.testing.expectEqual(e.off, col.byte_offset);
        try std.testing.expectEqual(@as(u32, 0), col.byte_offset % col.alignment);
    }
    // dirty_offset = 2512, +4 = 2516, aligned to max_align(16) = 2528
    try std.testing.expectEqual(@as(u32, 2512), tbl.dirty_offset);
    try std.testing.expectEqual(@as(u32, 2528), tbl.total_bytes);
}

test "lower aligns optional and derived math types to 16 bytes" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Spatial[4] {
        \\  anchor: ?Vec3
        \\  derived total_bounds: Aabb = bounds(anchor)
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try root.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    const tbl = ir.findTable("Spatial").?;
    const anchor = tbl.findColumn("anchor").?;
    try std.testing.expect(anchor.is_optional);
    try std.testing.expectEqual(schema.ScalarType.vec3_t, anchor.elem_type);
    try std.testing.expectEqual(@as(u32, 16), anchor.alignment);
    // Optional tag (1B) + 15B pad + 16B Vec3 = 32B
    try std.testing.expectEqual(@as(u32, 32), anchor.byte_size);
    try std.testing.expectEqual(@as(u32, 32), anchor.byte_offset);

    const d = &tbl.derived.items[0];
    try std.testing.expectEqual(@as(u32, 32), d.byte_size);
    try std.testing.expectEqual(@as(u32, 16), d.alignment);
    try std.testing.expectEqual(@as(u32, 64), d.byte_offset);
    try std.testing.expectEqual(@as(u32, 0), tbl.total_bytes % 16);
}
