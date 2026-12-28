//! Deterministic C-ABI alignment-descending Struct-of-Arrays (SoA) slab layout solver.
//! Pure, zero-I/O pass over `slab_syntax.ParsedUnit`.
//!
//! Computes exact byte offsets for:
//! - Header: `state_rev` (4B), `count` (2B), `free_head` (2B), `order` (2*Cap), `gen` (2*Cap)
//! - Overflow policy metadata: `ring` (+4B `write_head`, enforces power-of-2 Cap), `lru` (+(4*Cap + 4)B)
//! - Maintained indexes: `+(2*Cap + 2)B` each
//! - Derived scalars, typed scalars/columns (packed by alignment descending), tail `Arena(N)` buffers
//! - Dirty bitmask words (`u32` per 32 fields) and total `hull_bytes`.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout_slab = @import("layout_slab.zig");
const lexer = syntax.lexer;
const ast = syntax.ast;

/// Shared unmanaged diagnostic collector with owned formatted string tracking.
pub const DiagSink = struct {
    list: *std.ArrayList(ast.Diagnostic),
    owned: *std.ArrayList([]u8),

    pub fn allocPrint(self: DiagSink, gpa: std.mem.Allocator, comptime fmt: []const u8, args: anytype) ![]const u8 {
        const buf = try std.fmt.allocPrint(gpa, fmt, args);
        errdefer gpa.free(buf);
        try self.owned.append(gpa, buf);
        return buf;
    }

    pub fn emit(
        self: DiagSink,
        gpa: std.mem.Allocator,
        source: []const u8,
        byte_start: u32,
        byte_end: u32,
        code: []const u8,
        message: []const u8,
        counterexample: []const u8,
        tip: []const u8,
        fix: ?ast.Fix,
    ) !void {
        const src_len: u32 = @intCast(source.len);
        const bs = @min(byte_start, src_len);
        const be = @min(@max(bs, byte_end), src_len);
        const lc = lexer.lineCol(source, bs);
        try self.list.append(gpa, .{
            .code = code,
            .message = message,
            .counterexample = counterexample,
            .tip = tip,
            .byte_start = bs,
            .byte_end = be,
            .line = lc.line,
            .col = lc.col,
            .fix = fix,
        });
    }
};

pub const FieldKind = enum {
    scalar,
    column,
    arena,
    index_slot,
    derived,
};

pub const FieldLayout = struct {
    name: []const u8,
    kind: FieldKind,
    offset: u64 = 0,
    byte_size: u64,
    alignment: u32,
    dirty_bit: u32 = 0,
    is_untrusted: bool = false,
    is_ring_arena: bool = false,
    elem_count: u32 = 1,
    type_name: []const u8 = "",
};

pub const HeaderLayout = struct {
    state_rev_off: u64 = 0,
    count_off: u64 = 4,
    free_head_off: u64 = 6,
    order_off: u64 = 8,
    gen_off: u64 = 0,
    header_bytes: u64 = 0,
    policy_off: u64 = 0,
    policy_bytes: u64 = 0,
};

pub const SlabLayout = struct {
    name: []const u8,
    decl_idx: u32,
    capacity: u32,
    policy: ast.OverflowPolicy,
    /// `gpu hull`: `hull_bytes` is GPU buffer memory and does not count toward `total_hull_bytes`.
    is_gpu_only: bool = false,
    is_workgroup: bool = false,
    layout_kind: ast.LayoutKind = .soa,
    header: HeaderLayout,
    fields: std.ArrayList(FieldLayout) = .empty,
    dirty_words: u32 = 1,
    dirty_offset: u64 = 0,
    hull_bytes: u64 = 0,

    pub fn deinit(self: *SlabLayout, gpa: std.mem.Allocator) void {
        self.fields.deinit(gpa);
    }

    pub fn findField(self: *const SlabLayout, field_name: []const u8) ?*const FieldLayout {
        for (self.fields.items) |*f| {
            if (std.mem.eql(u8, f.name, field_name)) return f;
        }
        return null;
    }
};

pub const TypeInfo = struct {
    byte_size: u64,
    alignment: u32,
    kind: FieldKind = .scalar,
    is_untrusted: bool = false,
    is_ring_arena: bool = false,
    arena_capacity: u64 = 0,
    arena_cap_tok: u32 = 0,
    elem_count: u32 = 1,
    type_name: []const u8 = "",
    overflowed: bool = false,
};

/// Parses numeric byte size literals (`64B`, `4KB`, `96KB`, `5MB`, `1GB`, or plain `65536`).
pub fn parseByteSize(text: []const u8) ?u64 {
    if (text.len == 0) return null;
    var val: u64 = 0;
    var digits: usize = 0;
    var i: usize = 0;
    while (i < text.len) : (i += 1) {
        const c = text[i];
        if (c == '_') continue;
        if (c >= '0' and c <= '9') {
            val = std.math.mul(u64, val, 10) catch return null;
            val = std.math.add(u64, val, c - '0') catch return null;
            digits += 1;
        } else {
            break;
        }
    }
    if (digits == 0) return null;
    const suffix = text[i..];
    const mult: u64 = if (suffix.len == 0 or std.mem.eql(u8, suffix, "B"))
        1
    else if (std.mem.eql(u8, suffix, "KB"))
        1024
    else if (std.mem.eql(u8, suffix, "MB"))
        1024 * 1024
    else if (std.mem.eql(u8, suffix, "GB"))
        1024 * 1024 * 1024
    else
        return null;
    return std.math.mul(u64, val, mult) catch null;
}

pub fn checkedAlignUp(offset: u64, alignment: u32) ?u64 {
    const a: u64 = if (alignment == 0) 1 else alignment;
    const bumped = std.math.add(u64, offset, a - 1) catch return null;
    return bumped & ~(a - 1);
}

pub fn alignUp(offset: u64, alignment: u32) u64 {
    return checkedAlignUp(offset, alignment) orelse std.math.maxInt(u64);
}

pub fn isPowerOfTwo(n: u64) bool {
    return n > 0 and (n & (n - 1)) == 0;
}

pub fn nextPowerOfTwo(n: u64) u64 {
    if (n <= 1) return 1;
    var p: u64 = 1;
    while (p < n and p < (@as(u64, 1) << 62)) : (p <<= 1) {}
    return p;
}

pub const solveLayouts = layout_slab.solveLayouts;

test "layout packs columns alignment-descending and enforces ring power-of-2" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Mixed[4] {
        \\  tiny: [4]u8
        \\  wide: [4]u64
        \\  mid: [4]u16
        \\  word: [4]u32
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);

    var diags: std.ArrayList(ast.Diagnostic) = .empty;
    defer diags.deinit(gpa);
    var owned: std.ArrayList([]u8) = .empty;
    defer {
        for (owned.items) |b| gpa.free(b);
        owned.deinit(gpa);
    }
    var slabs: std.ArrayList(SlabLayout) = .empty;
    defer {
        for (slabs.items) |*s| s.deinit(gpa);
        slabs.deinit(gpa);
    }

    const total = try solveLayouts(gpa, src, &unit, .{ .list = &diags, .owned = &owned }, &slabs);
    try std.testing.expectEqual(@as(usize, 0), diags.items.len);
    try std.testing.expectEqual(@as(usize, 1), slabs.items.len);

    const s = &slabs.items[0];
    // Header: 8 + 4*4 = 24B (already 8B aligned)
    try std.testing.expectEqual(@as(u64, 24), s.header.header_bytes);
    try std.testing.expectEqualStrings("wide", s.fields.items[0].name);
    try std.testing.expectEqual(@as(u64, 24), s.fields.items[0].offset);
    try std.testing.expectEqualStrings("word", s.fields.items[1].name);
    try std.testing.expectEqual(@as(u64, 56), s.fields.items[1].offset);
    try std.testing.expectEqualStrings("mid", s.fields.items[2].name);
    try std.testing.expectEqual(@as(u64, 72), s.fields.items[2].offset);
    try std.testing.expectEqualStrings("tiny", s.fields.items[3].name);
    try std.testing.expectEqual(@as(u64, 80), s.fields.items[3].offset);
    // dirty0 at 84..88, aligned to max_align=8 -> 88
    try std.testing.expectEqual(@as(u64, 88), total);
}

test "layout packs Layer-1 value math types with exact 16-byte WGSL/SIMD128 offsets and matches hull-ir" {
    const gpa = std.testing.allocator;
    const ir_mod = @import("hull_ir");
    const root = @import("root.zig");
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

    var rep = try root.verify(gpa, src, &unit);
    defer rep.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 1), rep.slabs.items.len);

    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    const tbl = ir.findTable("Bodies").?;
    const s = &rep.slabs.items[0];

    // Header: 8 + 4*16 = 72B -> aligned to 16B at 80B
    try std.testing.expectEqual(@as(u64, 72), s.header.header_bytes);
    const expected = [_]struct { name: []const u8, bytes: u64, al: u32, off: u64 }{
        .{ .name = "bounds", .bytes = 512, .al = 16, .off = 80 },
        .{ .name = "color", .bytes = 256, .al = 16, .off = 592 },
        .{ .name = "pos", .bytes = 256, .al = 16, .off = 848 },
        .{ .name = "rot", .bytes = 256, .al = 16, .off = 1104 },
        .{ .name = "xform", .bytes = 1024, .al = 16, .off = 1360 },
        .{ .name = "vel", .bytes = 128, .al = 8, .off = 2384 },
    };
    try std.testing.expectEqual(expected.len, s.fields.items.len);
    for (expected, 0..) |e, idx| {
        const f = &s.fields.items[idx];
        const col = &tbl.columns.items[idx];
        try std.testing.expectEqualStrings(e.name, f.name);
        try std.testing.expectEqual(e.bytes, f.byte_size);
        try std.testing.expectEqual(e.al, f.alignment);
        try std.testing.expectEqual(e.off, f.offset);
        try std.testing.expectEqual(@as(u64, 0), f.offset % f.alignment);
        // Byte-exact parity between hull-verify layout and hull-ir schema
        try std.testing.expectEqualStrings(f.name, col.name);
        try std.testing.expectEqual(f.offset, col.byte_offset);
        try std.testing.expectEqual(f.byte_size, col.byte_size);
        try std.testing.expectEqual(f.alignment, col.alignment);
    }
    // dirty_offset = 2512, +4 = 2516, aligned to max_align(16) = 2528
    try std.testing.expectEqual(@as(u64, 2512), s.dirty_offset);
    try std.testing.expectEqual(@as(u64, 2528), rep.total_hull_bytes);
    try std.testing.expectEqual(@as(u64, tbl.total_bytes), rep.total_hull_bytes);
}

test "verify accepts all 6 math types in slab columns and action params with zero false E_UNKNOWN_TABLE" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");
    // Include table `Vecs` (edit distance 1 from Vec2/Vec3/Vec4) to prove typo_check skips builtin math types.
    const src =
        \\@budget(hull_bytes: 256)
        \\hull Vecs[4] {
        \\  pos: Vec3
        \\  vel: Vec2
        \\  rot: Quat
        \\  color: Vec4
        \\  xform: Mat4
        \\  bounds: Aabb
        \\}
        \\action update_body(v: mut Vecs, p: Vec3, d: Vec2, q: Quat, c: Vec4, m: Mat4, b: Aabb) effects pure {
        \\  v.pos = p
        \\  v.vel = d
        \\  v.rot = q
        \\  v.color = c
        \\  v.xform = m
        \\  v.bounds = b
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var rep = try root.verify(gpa, src, &unit);
    defer rep.deinit(gpa);

    try std.testing.expect(!rep.hasCode("E_UNKNOWN_TABLE"));
    try std.testing.expect(!rep.hasCode("E_UNKNOWN_COLUMN"));
    try std.testing.expect(!rep.hasCode("E_BUDGET_HULL_EXCEEDED"));
    try std.testing.expectEqual(@as(u64, 192), rep.total_hull_bytes);
    try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);
}

test "@budget(hull_bytes) catches overflow when Mat4 slab exceeds byte budget" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");
    // 64 * 64B Mat4 = 4096B + header (8 + 256 = 264 -> aligned 16 = 272B) + dirty (4B) -> 4384B
    const src =
        \\@budget(hull_bytes: 4096)
        \\hull Transforms[64] {
        \\  xform: [64]Mat4
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var rep = try root.verify(gpa, src, &unit);
    defer rep.deinit(gpa);

    try std.testing.expectEqual(@as(u64, 4384), rep.total_hull_bytes);
    try std.testing.expect(rep.hasCode("E_BUDGET_HULL_EXCEEDED"));
}

test "layout emits E_LAYOUT_OVERFLOW on dim*elem_size overflow and expands indexed shorthand SoA columns" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");

    // 1. Nested array overflow (`4000000000 * 4000000000 * 8` overflows u64) -> E_LAYOUT_OVERFLOW (never panics or wraps!)
    const ovf_src =
        \\@budget(hull_bytes: 1024)
        \\hull Huge[4] {
        \\  boom: [4000000000][4000000000]u64
        \\}
    ;
    var unit_ovf = try syntax.parseUnit(gpa, ovf_src);
    defer unit_ovf.deinit(gpa);
    var r1 = try root.verify(gpa, ovf_src, &unit_ovf);
    defer r1.deinit(gpa);
    try std.testing.expect(r1.hasCode("E_LAYOUT_OVERFLOW"));
    try std.testing.expect(r1.hasCode("E_BUDGET_HULL_EXCEEDED"));

    // 2. Indexed shorthand SoA table (`hull Bodies[256] { pos: Vec3 }` indexed as `b.pos[0]`)
    //    expands to 256 * 16B = 4096B + 16B-aligned header -> caught by `@budget(hull_bytes: 512)`!
    const soa_src =
        \\@budget(hull_bytes: 512)
        \\hull Bodies[256] {
        \\  pos: Vec3
        \\}
        \\action step(b: mut Bodies) effects pure {
        \\  b.pos[0] = b.pos[0]
        \\}
    ;
    var unit_soa = try syntax.parseUnit(gpa, soa_src);
    defer unit_soa.deinit(gpa);
    var r2 = try root.verify(gpa, soa_src, &unit_soa);
    defer r2.deinit(gpa);
    try std.testing.expect(r2.total_hull_bytes >= 4096);
    try std.testing.expect(r2.hasCode("E_BUDGET_HULL_EXCEEDED"));
}

test "layout stagger (+384B) matches hull-ir on canonical, optional-array, gpu, and shorthand tables" {
    const gpa = std.testing.allocator;
    const ir_mod = @import("hull_ir");
    const root = @import("root.zig");
    const src =
        \\hull Particles[1024] {
        \\  x: [1024]f32
        \\  y: [1024]f32
        \\  vx: [1024]f32
        \\  vy: [1024]f32
        \\}
        \\gpu hull GpuOnly[1024] {
        \\  x: [1024]f32
        \\  y: [1024]f32
        \\  vx: [1024]f32
        \\  vy: [1024]f32
        \\}
        \\hull OptArr[512] {
        \\  a: [512]?f32
        \\  b: [512]?f32
        \\  c: [512]?f32
        \\  d: [512]?f32
        \\}
        \\hull Short[2048] {
        \\  x: f32
        \\  y: f32
        \\  vx: f32
        \\  vy: f32
        \\}
        \\action step(dt: f32) effects pure {
        \\  Short.x[0] += Short.vx[0] * dt
        \\  Short.y[0] += Short.vy[0] * dt
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var rep = try root.verify(gpa, src, &unit);
    defer rep.deinit(gpa);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    // Canonical, gpu hull, and optional-array ([512]?f32 -> 4096B each) match hull-ir byte-for-byte.
    for (0..3) |si| {
        const s = &rep.slabs.items[si];
        const tbl = &ir.tables.items[si];
        try std.testing.expectEqual(tbl.total_bytes, @as(u32, @intCast(s.hull_bytes)));
        for (s.fields.items, tbl.columns.items) |f, c| {
            try std.testing.expectEqual(@as(u64, c.byte_offset), f.offset);
            try std.testing.expectEqual(@as(u64, c.byte_size), f.byte_size);
        }
    }
    const p = &rep.slabs.items[0];
    try std.testing.expectEqual(p.fields.items[0].offset + 4096 + 384, p.fields.items[1].offset);
    const g = &rep.slabs.items[1];
    try std.testing.expectEqual(g.fields.items[0].offset + 4096, g.fields.items[1].offset);
    const o = &rep.slabs.items[2];
    try std.testing.expectEqual(o.fields.items[0].offset + 4096 + 384, o.fields.items[1].offset);
    // Indexed shorthand Short[2048] expands to 8192B cols and staggers by +384B (16B aligned).
    const sh = &rep.slabs.items[3];
    for (sh.fields.items[1..], sh.fields.items[0 .. sh.fields.items.len - 1]) |cur, prev| {
        try std.testing.expectEqual(prev.offset + 8192 + 384, cur.offset);
        try std.testing.expectEqual(@as(u64, 0), cur.offset % 16);
    }
}
