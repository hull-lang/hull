//! Multi-file `// @module` dependency tracker, composite BLAKE3 poller, and `@canvas` WGSL builder.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const ir_mod = @import("hull_ir");

pub const MODULE_MARKER = "// @module ";

/// Extracts deduplicated module paths from linked source lines starting with `// @module <path>`.
pub fn extractModulePaths(gpa: std.mem.Allocator, source: []const u8) !std.ArrayList([]u8) {
    var out: std.ArrayList([]u8) = .empty;
    errdefer freePaths(gpa, &out);

    var pos: usize = 0;
    while (pos < source.len) {
        const nl = std.mem.indexOfScalarPos(u8, source, pos, '\n');
        const line = source[pos..(nl orelse source.len)];
        pos = if (nl) |n| n + 1 else source.len;

        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (!std.mem.startsWith(u8, trimmed, MODULE_MARKER)) continue;
        const path = std.mem.trim(u8, trimmed[MODULE_MARKER.len..], " \t\r");
        if (path.len == 0) continue;

        var dup = false;
        for (out.items) |existing| {
            if (std.mem.eql(u8, existing, path)) {
                dup = true;
                break;
            }
        }
        if (dup) continue;
        try out.ensureUnusedCapacity(gpa, 1);
        out.appendAssumeCapacity(try gpa.dupe(u8, path));
    }
    return out;
}

pub fn freePaths(gpa: std.mem.Allocator, list: *std.ArrayList([]u8)) void {
    for (list.items) |p| gpa.free(p);
    list.deinit(gpa);
}

fn startsWithParentDir(p: []const u8) bool {
    return std.mem.eql(u8, p, "..") or std.mem.startsWith(u8, p, "../") or std.mem.startsWith(u8, p, "..\\");
}

/// Walks parent directories from `entry_path` to locate the nearest `.config.hull`.
/// Preserves relative paths within cwd for portable hashing; resolves canonical paths
/// when `entry_path` traverses `..` or walks above cwd.
pub fn findNearestConfig(io: Io, gpa: std.mem.Allocator, entry_path: []const u8) !?[]u8 {
    const start_dir = std.fs.path.dirname(entry_path) orelse ".";
    var cur = if (startsWithParentDir(start_dir)) blk: {
        if (sys.realPathAlloc(io, gpa, entry_path)) |c| {
            defer gpa.free(c);
            break :blk try gpa.dupe(u8, std.fs.path.dirname(c) orelse c);
        } else |_| {}
        break :blk sys.realPathAlloc(io, gpa, start_dir) catch try gpa.dupe(u8, start_dir);
    } else try gpa.dupe(u8, start_dir);
    defer gpa.free(cur);

    var depth: usize = 0;
    while (depth < 16) : (depth += 1) {
        const cand = if (std.mem.eql(u8, cur, "."))
            try gpa.dupe(u8, ".config.hull")
        else
            try std.fs.path.join(gpa, &.{ cur, ".config.hull" });
        if (sys.readFileAlloc(io, gpa, cand)) |bytes| {
            gpa.free(bytes);
            return cand;
        } else |_| {
            gpa.free(cand);
        }
        if (std.fs.path.dirname(cur)) |parent| {
            if (std.mem.eql(u8, parent, cur)) break;
            const next = try gpa.dupe(u8, parent);
            gpa.free(cur);
            cur = next;
        } else if (!std.fs.path.isAbsolute(cur) and !std.mem.eql(u8, cur, ".")) {
            const next = try gpa.dupe(u8, ".");
            gpa.free(cur);
            cur = next;
        } else if (!std.fs.path.isAbsolute(cur)) {
            const cwd_canon = sys.realPathAlloc(io, gpa, ".") catch break;
            defer gpa.free(cwd_canon);
            const parent = std.fs.path.dirname(cwd_canon) orelse break;
            if (std.mem.eql(u8, parent, cwd_canon)) break;
            const next = try gpa.dupe(u8, parent);
            gpa.free(cur);
            cur = next;
        } else break;
    }
    return null;
}

/// Computes a fast composite BLAKE3 hash over `entry_path`, all tracked module paths,
/// and the nearest `.config.hull`. Returns `null` if none of the paths exist on disk.
pub fn computeCompositeHash(
    io: Io,
    gpa: std.mem.Allocator,
    entry_path: []const u8,
    dep_paths: []const []const u8,
) !?[32]u8 {
    var hasher = std.crypto.hash.Blake3.init(.{});
    var hashed_any = false;
    const entry_dir = std.fs.path.dirname(entry_path) orelse ".";

    if (try hashOneFile(io, gpa, &hasher, entry_path, null)) hashed_any = true;
    for (dep_paths) |p| {
        if (std.mem.eql(u8, p, entry_path)) continue;
        if (try hashOneFile(io, gpa, &hasher, p, entry_dir)) hashed_any = true;
    }
    if (try findNearestConfig(io, gpa, entry_path)) |cfg_path| {
        defer gpa.free(cfg_path);
        if (try hashOneFile(io, gpa, &hasher, cfg_path, null)) hashed_any = true;
    }

    if (!hashed_any) return null;
    var digest: [32]u8 = undefined;
    hasher.final(&digest);
    return digest;
}

fn hashOneFile(
    io: Io,
    gpa: std.mem.Allocator,
    hasher: *std.crypto.hash.Blake3,
    raw_path: []const u8,
    fallback_dir: ?[]const u8,
) !bool {
    if (readWithExt(io, gpa, raw_path)) |bytes| {
        defer gpa.free(bytes);
        hasher.update("FILE:");
        hasher.update(raw_path);
        hasher.update("\n");
        hasher.update(bytes);
        hasher.update("\x00");
        return true;
    }
    if (fallback_dir) |dir| {
        if (!std.fs.path.isAbsolute(raw_path)) {
            const joined = try std.fs.path.resolve(gpa, &.{ dir, raw_path });
            defer gpa.free(joined);
            if (readWithExt(io, gpa, joined)) |bytes| {
                defer gpa.free(bytes);
                hasher.update("FILE:");
                hasher.update(joined);
                hasher.update("\n");
                hasher.update(bytes);
                hasher.update("\x00");
                return true;
            }
        }
    }
    return false;
}

fn readWithExt(io: Io, gpa: std.mem.Allocator, path: []const u8) ?[]u8 {
    if (sys.readFileAlloc(io, gpa, path)) |b| return b else |_| {}
    if (!std.mem.endsWith(u8, path, ".hull")) {
        const with_ext = std.fmt.allocPrint(gpa, "{s}.hull", .{path}) catch return null;
        defer gpa.free(with_ext);
        if (sys.readFileAlloc(io, gpa, with_ext)) |b| return b else |_| {}
    }
    return null;
}

pub const GpuShaderArtifact = struct {
    wgsl: []u8,
    hash: [32]u8,

    pub fn deinit(self: *GpuShaderArtifact, gpa: std.mem.Allocator) void {
        gpa.free(self.wgsl);
    }
};

/// Builds a deterministic WGSL shader artifact & BLAKE3 hash from lowered `@canvas Canvas` IR.
/// Theme hex value edits alone do NOT alter `hash` (preserving `css_hot`), while any `@canvas Canvas`
/// mark, prop, feature, or layout change updates `wgsl` + `hash` to trigger `gpu_hot`.
pub fn buildGpuWgsl(gpa: std.mem.Allocator, ir: *const ir_mod.IrModule) !GpuShaderArtifact {
    if (ir.gpu_canvases.items.len == 0) {
        var digest: [32]u8 = undefined;
        std.crypto.hash.Blake3.hash("", &digest, .{});
        return .{ .wgsl = try gpa.dupe(u8, ""), .hash = digest };
    }

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    const f = ir.gpu_features;
    try out.print(gpa, "// slab gpu_hot wgsl (canvases={d}, feats={d}{d}{d}{d}{d}{d}{d}{d})\n", .{
        ir.gpu_canvases.items.len,
        @intFromBool(f.uses_path),
        @intFromBool(f.uses_rect),
        @intFromBool(f.uses_segment),
        @intFromBool(f.uses_circle),
        @intFromBool(f.uses_arc),
        @intFromBool(f.uses_media_quad),
        @intFromBool(f.uses_compute_minmax),
        @intFromBool(f.uses_compute_bin),
    });
    try out.appendSlice(gpa, "struct SlabSceneUniform { viewport: vec4<f32>, time: f32, dark: u32, _p0: u32, _p1: u32 };\n");
    try out.appendSlice(gpa, "@group(0) @binding(0) var<uniform> slab_scene: SlabSceneUniform;\n");

    for (ir.gpu_canvases.items) |*cv| {
        try out.print(gpa, "// canvas#{d} table={s} label={s} w={d:.1} h={d:.1} pad={d:.1},{d:.1},{d:.1},{d:.1} bg={s} border={s} primary={s}\n", .{
            cv.id,            cv.table_name,      cv.aria_label,      cv.width_px,
            cv.height_px,     cv.padding_px[0],   cv.padding_px[1],   cv.padding_px[2],
            cv.padding_px[3], cv.bg_token.token_ref, cv.border_token.token_ref, cv.primary_token.token_ref,
        });
        for (cv.marks.items) |m| switch (m) {
            .path => |p| try out.print(gpa, "// mark:path table={s}.{s} reduce={s}({d}) stroke={s} w={d:.1} hover={s}\n", .{
                p.data_table, p.data_col, @tagName(p.reduce_mode), p.reduce_buckets, p.stroke_expr, p.stroke_width_px, p.hover_expr,
            }),
            .rect => |r| try out.print(gpa, "// mark:rect table={s} x={s} y={s} w={s} h={s} fill={s} hover={s} cond={s}\n", .{
                r.table, r.x_expr, r.y_expr, r.w_expr, r.h_expr, r.fill_expr, r.hover_fill_expr, r.cond_expr,
            }),
            .segment => |s| try out.print(gpa, "// mark:segment table={s} ({s},{s})->({s},{s}) stroke={s}\n", .{
                s.table, s.x0_expr, s.y0_expr, s.x1_expr, s.y1_expr, s.stroke_expr,
            }),
            .circle => |c| try out.print(gpa, "// mark:circle table={s} ({s},{s}) r={s} fill={s}\n", .{
                c.table, c.x_expr, c.y_expr, c.r_expr, c.fill_expr,
            }),
            .arc => |a| try out.print(gpa, "// mark:arc ({s},{s}) r={s}..{s} a={s}..{s} fill={s}\n", .{
                a.cx_expr, a.cy_expr, a.r_inner_expr, a.r_outer_expr, a.start_expr, a.end_expr, a.fill_expr,
            }),
            .media_quad => |q| try out.print(gpa, "// mark:media_quad table={s} radius={s} glow={s} dim={s}\n", .{
                q.table, q.radius_expr, q.glow_expr, q.dim_expr,
            }),
        };
    }

    if (f.uses_compute_minmax) try out.appendSlice(gpa, "@compute @workgroup_size(64) fn decimate_minmax(@builtin(global_invocation_id) id: vec3<u32>) {}\n");
    if (f.uses_compute_bin) try out.appendSlice(gpa, "@compute @workgroup_size(64) fn decimate_bin(@builtin(global_invocation_id) id: vec3<u32>) {}\n");
    if (f.uses_path) try out.appendSlice(gpa, "@fragment fn fs_path() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n");
    if (f.uses_rect) try out.appendSlice(gpa, "@fragment fn fs_rect() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n");
    if (f.uses_segment) try out.appendSlice(gpa, "@fragment fn fs_segment() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n");
    if (f.uses_circle) try out.appendSlice(gpa, "@fragment fn fs_circle() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n");
    if (f.uses_arc) try out.appendSlice(gpa, "@fragment fn fs_arc() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n");
    if (f.uses_media_quad) try out.appendSlice(gpa, "@fragment fn fs_media_quad() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }\n");

    const wgsl = try out.toOwnedSlice(gpa);
    var digest: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(wgsl, &digest, .{});
    return .{ .wgsl = wgsl, .hash = digest };
}

fn extractOnce(gpa: std.mem.Allocator) !void {
    var paths = try extractModulePaths(gpa, MODULE_MARKER ++ "a.hull\n" ++ MODULE_MARKER ++ "b.hull\n");
    freePaths(gpa, &paths);
}

test "extractModulePaths frees collected paths on each allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, extractOnce, .{});
}
