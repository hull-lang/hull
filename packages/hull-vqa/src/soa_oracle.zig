//! SoA-to-Pixel Projection Oracle (`soa_oracle.zig`).
//! Proves every visible on-screen entity from Slab's ground-truth SoA slab actually rendered
//! non-background pixels inside its projected screen rect (catches invisible meshes, detached
//! geometry, clipped overlays, wrong projection matrix, or off-screen drift at zero tokens).
//! Pure Layer 1: ZERO `slab_sys`, ZERO external deps, ZERO heap allocation.

const std = @import("std");
const frame_mod = @import("frame.zig");

const FrameView = frame_mod.FrameView;
const Rect = frame_mod.Rect;
const Rgba8 = frame_mod.Rgba8;

/// Ground-truth projected screen rectangle for an entity from Slab's SoA slab.
pub const SoaEntityRect = struct {
    entity_id: u32,
    rect: Rect,
    bg_rgba: Rgba8,
    bg_tolerance: u8 = 12,
    min_coverage_pct: f32 = 1.0,
};

pub const SoaEntityCheck = struct {
    entity_id: u32,
    clamped_rect: Rect,
    total_pixels: u32,
    non_bg_pixels: u32,
    coverage_pct: f32,
    clipped_offscreen: bool,
    passed: bool,
};

pub const SoaProjectionReport = struct {
    total_entities: u32,
    passed_entities: u32,
    failed_entities: u32,
    first_failed_entity_id: ?u32,
    all_passed: bool,
};

inline fn absDiffU8(a: u8, b: u8) u8 {
    return if (a >= b) a - b else b - a;
}

/// Verifies every visible SoA entity rendered non-background pixels inside its projected screen rect.
pub fn verifySoaProjection(
    frame: FrameView,
    entities: []const SoaEntityRect,
    out_checks: ?[]SoaEntityCheck,
) SoaProjectionReport {
    var passed_count: u32 = 0;
    var failed_count: u32 = 0;
    var first_failed: ?u32 = null;

    for (entities, 0..) |ent, idx| {
        const orig_area = ent.rect.area();
        const clamped = ent.rect.clampTo(frame.width, frame.height);
        const clipped = ent.rect.isEmpty() or !clamped.eql(ent.rect);

        var non_bg: u32 = 0;
        if (!clamped.isEmpty() and frame.isValid()) {
            const tol = ent.bg_tolerance;
            const bg = ent.bg_rgba;
            for (clamped.y..clamped.bottom()) |y_usize| {
                const row = frame.rowPtr(@intCast(y_usize));
                for (clamped.x..clamped.right()) |x_usize| {
                    const off = x_usize * 4;
                    const dr = absDiffU8(row[off], bg[0]);
                    const dg = absDiffU8(row[off + 1], bg[1]);
                    const db = absDiffU8(row[off + 2], bg[2]);
                    const da = if (bg[3] == 0) absDiffU8(row[off + 3], 0) else 0;
                    if (dr > tol or dg > tol or db > tol or da > tol) non_bg += 1;
                }
            }
        }

        const cov_pct: f32 = if (orig_area > 0)
            @floatCast(100.0 * @as(f64, @floatFromInt(non_bg)) / @as(f64, @floatFromInt(orig_area)))
        else
            0.0;
        const ok = !clipped and cov_pct >= ent.min_coverage_pct;

        if (ok) {
            passed_count += 1;
        } else {
            failed_count += 1;
            if (first_failed == null) first_failed = ent.entity_id;
        }

        if (out_checks) |checks| {
            if (idx < checks.len) {
                checks[idx] = .{
                    .entity_id = ent.entity_id,
                    .clamped_rect = clamped,
                    .total_pixels = @intCast(@min(orig_area, std.math.maxInt(u32))),
                    .non_bg_pixels = non_bg,
                    .coverage_pct = cov_pct,
                    .clipped_offscreen = clipped,
                    .passed = ok,
                };
            }
        }
    }

    return .{
        .total_entities = @intCast(entities.len),
        .passed_entities = passed_count,
        .failed_entities = failed_count,
        .first_failed_entity_id = first_failed,
        .all_passed = failed_count == 0,
    };
}
