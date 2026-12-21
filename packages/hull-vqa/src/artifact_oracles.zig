//! Layer-1 Generic Visual-Artifact Oracles (`artifact_oracles.zig`).
//! 1. Chroma-aware temporal second-difference flicker / shimmer / sudden-pop oracle
//!    (`checkTemporalFlicker` / `checkTemporalFlickerWithConfig`), wiring `has_sudden_pop`
//!    directly into `flicker_failed`.
//! 2. Spatial checkerboard / 1px striping / Nyquist aliasing oracle (`checkSpatialAliasing`).
//! Pure Layer 1: ZERO `slab_sys`, ZERO external deps, ZERO heap allocation.

const std = @import("std");
const frame_mod = @import("frame.zig");
const tier0 = @import("tier0_oracles.zig");

const FrameView = frame_mod.FrameView;
const MutFrameView = frame_mod.MutFrameView;
pub const OracleError = tier0.OracleError;
pub const TILE_SIZE: u32 = tier0.TILE_SIZE;

/// Minimum sign-reversing RGB/luma oscillation (in `[0, 255]`) counted as flicker.
pub const FLICKER_OSC_THRESHOLD: u32 = 6;
/// Multiplier for 1-frame snap/pop detection: `|d2| > 3.5 * max(|d1|, 1.0)`.
pub const SUDDEN_POP_MULT: f64 = 3.5;
/// Fraction of tiles exceeding the snap threshold that flags a frame-wide sudden pop.
pub const SUDDEN_POP_TILE_RATIO: f32 = 0.15;
/// Default maximum tolerated flicker pixel percentage before `flicker_failed` triggers.
pub const DEFAULT_MAX_FLICKER_PCT: f32 = 1.0;
/// Default maximum tolerated single-tile mean oscillation before `flicker_failed` triggers.
pub const DEFAULT_MAX_TILE_OSC: f32 = 12.0;
/// Minimum alternating-sign & 1px-striping luma swing counted as spatial aliasing.
pub const ALIASING_ALT_THRESHOLD: u32 = 6;
/// Minimum `4 * C(x,y)` Laplacian sum (`C(x,y) >= 3.0`) required alongside alternating sign flips.
pub const ALIASING_LAP4_THRESHOLD: u32 = 12;

pub const FlickerConfig = struct {
    max_flicker_pct: f32 = DEFAULT_MAX_FLICKER_PCT,
    max_tile_osc: f32 = DEFAULT_MAX_TILE_OSC,

    pub fn validate(self: FlickerConfig) OracleError!void {
        if (!tier0.isFiniteInRange(self.max_flicker_pct, 0.0, 100.0)) return error.InvalidConfig;
        if (!tier0.isFiniteInRange(self.max_tile_osc, 0.0, 255.0)) return error.InvalidConfig;
    }
};

pub const TemporalFlickerReport = struct {
    mean_osc: f32,
    flicker_pct: f32,
    flicker_pixels: u64,
    total_pixels: u64,
    max_tile_osc: f32,
    worst_tile_x: u32,
    worst_tile_y: u32,
    sudden_pop_ratio: f32,
    popped_tiles: u32,
    tile_count: u32,
    has_sudden_pop: bool,
    /// True whenever `has_sudden_pop` is true OR oscillation exceeds configured limits.
    flicker_failed: bool,

    pub fn isFailed(self: TemporalFlickerReport, max_flicker_pct: f32, max_tile_osc_limit: f32) OracleError!bool {
        try (FlickerConfig{ .max_flicker_pct = max_flicker_pct, .max_tile_osc = max_tile_osc_limit }).validate();
        return self.has_sudden_pop or self.flicker_pct > max_flicker_pct or self.max_tile_osc > max_tile_osc_limit;
    }
};

pub const SpatialAliasingReport = struct {
    mean_checker: f32,
    aliasing_pct: f32,
    aliasing_pixels: u64,
    total_pixels: u64,
    max_tile_checker: f32,
    worst_tile_x: u32,
    worst_tile_y: u32,
    aliased_tiles: u32,
    tile_count: u32,
};

inline fn lumaAt(frame: FrameView, x: u32, y: u32) i32 {
    const row = frame.rowPtr(y);
    const off = @as(usize, x) * 4;
    return @intCast(frame_mod.srgbLumaU8(row[off], row[off + 1], row[off + 2]));
}

inline fn chanOsc(c0: u8, c1: u8, c2: u8) u32 {
    const d1: i32 = @as(i32, c1) - @as(i32, c0);
    const d2: i32 = @as(i32, c2) - @as(i32, c1);
    return if (d1 * d2 < 0) @min(@abs(d1), @abs(d2)) else 0;
}

/// Detects chroma-aware temporal sign-reversing RGB oscillation (shimmer, Moire strobing,
/// isoluminant red/green strobe) and 1-frame snap/pop discontinuities across `(f0, f1, f2)`.
pub fn checkTemporalFlicker(
    f0: FrameView,
    f1: FrameView,
    f2: FrameView,
) OracleError!TemporalFlickerReport {
    return checkTemporalFlickerWithConfig(f0, f1, f2, .{});
}

/// Detects chroma-aware temporal flicker and evaluates `flicker_failed` against `cfg`
/// (always wiring `has_sudden_pop` directly into `flicker_failed`).
pub fn checkTemporalFlickerWithConfig(
    f0: FrameView,
    f1: FrameView,
    f2: FrameView,
    cfg: FlickerConfig,
) OracleError!TemporalFlickerReport {
    try cfg.validate();
    if (!f0.isValid() or !f1.isValid() or !f2.isValid()) return error.InvalidFrame;
    if (f0.width != f1.width or f0.height != f1.height or
        f0.width != f2.width or f0.height != f2.height)
    {
        return error.DimensionMismatch;
    }

    var iter = f0.tileIter(TILE_SIZE);
    var total_osc_sum: u64 = 0;
    var total_flicker_px: u64 = 0;
    var max_tile_osc: f32 = 0.0;
    var worst_tile_x: u32 = 0;
    var worst_tile_y: u32 = 0;
    var popped_tiles: u32 = 0;
    var tile_count: u32 = 0;

    while (iter.next()) |tile| {
        const r = tile.rect;
        var tile_osc_sum: u64 = 0;
        var tile_flicker_px: u64 = 0;
        var tile_abs_d1_sum: u64 = 0;
        var tile_abs_d2_sum: u64 = 0;

        for (r.y..r.bottom()) |y_usize| {
            const y: u32 = @intCast(y_usize);
            const p0 = f0.rowPtr(y);
            const p1 = f1.rowPtr(y);
            const p2 = f2.rowPtr(y);
            for (r.x..r.right()) |x_usize| {
                const off = x_usize * 4;
                const dr1: u32 = @abs(@as(i32, p1[off]) - @as(i32, p0[off]));
                const dg1: u32 = @abs(@as(i32, p1[off + 1]) - @as(i32, p0[off + 1]));
                const db1: u32 = @abs(@as(i32, p1[off + 2]) - @as(i32, p0[off + 2]));
                const dr2: u32 = @abs(@as(i32, p2[off]) - @as(i32, p1[off]));
                const dg2: u32 = @abs(@as(i32, p2[off + 1]) - @as(i32, p1[off + 1]));
                const db2: u32 = @abs(@as(i32, p2[off + 2]) - @as(i32, p1[off + 2]));

                tile_abs_d1_sum += @max(dr1, @max(dg1, db1));
                tile_abs_d2_sum += @max(dr2, @max(dg2, db2));

                const osc = @max(
                    chanOsc(p0[off], p1[off], p2[off]),
                    @max(chanOsc(p0[off + 1], p1[off + 1], p2[off + 1]), chanOsc(p0[off + 2], p1[off + 2], p2[off + 2])),
                );
                if (osc > 0) {
                    tile_osc_sum += osc;
                    if (osc >= FLICKER_OSC_THRESHOLD) tile_flicker_px += 1;
                }
            }
        }

        const n_f: f64 = @floatFromInt(r.area());
        const tile_mean_osc: f32 = @floatCast(@as(f64, @floatFromInt(tile_osc_sum)) / n_f);
        if (tile_mean_osc > max_tile_osc) {
            max_tile_osc = tile_mean_osc;
            worst_tile_x = r.x;
            worst_tile_y = r.y;
        }
        const mean_d1 = @as(f64, @floatFromInt(tile_abs_d1_sum)) / n_f;
        const mean_d2 = @as(f64, @floatFromInt(tile_abs_d2_sum)) / n_f;
        if (mean_d2 > SUDDEN_POP_MULT * @max(mean_d1, 1.0)) popped_tiles += 1;

        total_osc_sum += tile_osc_sum;
        total_flicker_px += tile_flicker_px;
        tile_count += 1;
    }

    const total_pixels = f0.pixelCount();
    const total_f: f64 = @floatFromInt(total_pixels);
    const flicker_pct: f32 = @floatCast(@as(f64, @floatFromInt(total_flicker_px)) * 100.0 / total_f);
    const sudden_pop_ratio: f32 = if (tile_count > 0)
        @floatCast(@as(f64, @floatFromInt(popped_tiles)) / @as(f64, @floatFromInt(tile_count)))
    else
        0.0;
    const has_sudden_pop = sudden_pop_ratio > SUDDEN_POP_TILE_RATIO;

    return .{
        .mean_osc = @floatCast(@as(f64, @floatFromInt(total_osc_sum)) / total_f),
        .flicker_pct = flicker_pct,
        .flicker_pixels = total_flicker_px,
        .total_pixels = total_pixels,
        .max_tile_osc = max_tile_osc,
        .worst_tile_x = worst_tile_x,
        .worst_tile_y = worst_tile_y,
        .sudden_pop_ratio = sudden_pop_ratio,
        .popped_tiles = popped_tiles,
        .tile_count = tile_count,
        .has_sudden_pop = has_sudden_pop,
        .flicker_failed = has_sudden_pop or flicker_pct > cfg.max_flicker_pct or max_tile_osc > cfg.max_tile_osc,
    };
}

/// Detects spatial checkerboard / Nyquist aliasing / 1px row-or-column striping per 16x16 tile.
pub fn checkSpatialAliasing(frame: FrameView) OracleError!SpatialAliasingReport {
    if (!frame.isValid()) return error.InvalidFrame;

    var iter = frame.tileIter(TILE_SIZE);
    const total_pixels = frame.pixelCount();
    if (frame.width < 3 or frame.height < 3) {
        return .{
            .mean_checker = 0.0,
            .aliasing_pct = 0.0,
            .aliasing_pixels = 0,
            .total_pixels = total_pixels,
            .max_tile_checker = 0.0,
            .worst_tile_x = 0,
            .worst_tile_y = 0,
            .aliased_tiles = 0,
            .tile_count = iter.totalTiles(),
        };
    }

    var total_checker_sum: f64 = 0.0;
    var total_aliasing_px: u64 = 0;
    var max_tile_checker: f32 = 0.0;
    var worst_tile_x: u32 = 0;
    var worst_tile_y: u32 = 0;
    var aliased_tiles: u32 = 0;
    var tile_count: u32 = 0;

    while (iter.next()) |tile| {
        const r = tile.rect;
        const y_start = @max(r.y, 1);
        const y_end = @min(r.bottom(), frame.height - 1);
        const x_start = @max(r.x, 1);
        const x_end = @min(r.right(), frame.width - 1);

        var tile_checker_sum: f64 = 0.0;
        var tile_alt_pixels: u64 = 0;

        if (y_start < y_end and x_start < x_end) {
            for (y_start..y_end) |y_usize| {
                const y: u32 = @intCast(y_usize);
                for (x_start..x_end) |x_usize| {
                    const x: u32 = @intCast(x_usize);
                    const c = lumaAt(frame, x, y);
                    const l = lumaAt(frame, x - 1, y);
                    const ri = lumaAt(frame, x + 1, y);
                    const u = lumaAt(frame, x, y - 1);
                    const d = lumaAt(frame, x, y + 1);

                    const dx1 = c - l;
                    const dx2 = ri - c;
                    const flip_x: u32 = if (dx1 * dx2 < 0) @min(@abs(dx1), @abs(dx2)) else 0;
                    var col_stripe: u32 = 0;
                    if (x >= 2) {
                        const d1x: u32 = @abs(dx1);
                        const d2x: u32 = @abs(c - lumaAt(frame, x - 2, y));
                        if (d1x > d2x) col_stripe = d1x - d2x;
                    }
                    const alt_x: u32 = @min(flip_x, col_stripe);

                    const dy1 = c - u;
                    const dy2 = d - c;
                    const flip_y: u32 = if (dy1 * dy2 < 0) @min(@abs(dy1), @abs(dy2)) else 0;
                    var row_stripe: u32 = 0;
                    if (y >= 2) {
                        const d1y: u32 = @abs(dy1);
                        const d2y: u32 = @abs(c - lumaAt(frame, x, y - 2));
                        if (d1y > d2y) row_stripe = d1y - d2y;
                    }
                    const alt_y: u32 = @min(flip_y, row_stripe);

                    const alt = @max(alt_x, alt_y);
                    if (alt > 0) {
                        const lap4: u32 = @abs(4 * c - l - ri - u - d);
                        tile_checker_sum += @as(f64, @floatFromInt(lap4)) * 0.25;
                        if (alt >= ALIASING_ALT_THRESHOLD and lap4 >= ALIASING_LAP4_THRESHOLD) {
                            tile_alt_pixels += 1;
                        }
                    }
                }
            }
        }

        const tile_area = r.area();
        if (tile_alt_pixels >= 4 and tile_alt_pixels * 16 >= tile_area) {
            aliased_tiles += 1;
            total_aliasing_px += tile_alt_pixels;
            total_checker_sum += tile_checker_sum;
            const tile_mean_checker: f32 = @floatCast(tile_checker_sum / @as(f64, @floatFromInt(tile_area)));
            if (tile_mean_checker > max_tile_checker) {
                max_tile_checker = tile_mean_checker;
                worst_tile_x = r.x;
                worst_tile_y = r.y;
            }
        }
        tile_count += 1;
    }

    const total_f: f64 = @floatFromInt(total_pixels);
    return .{
        .mean_checker = @floatCast(total_checker_sum / total_f),
        .aliasing_pct = @floatCast(@as(f64, @floatFromInt(total_aliasing_px)) * 100.0 / total_f),
        .aliasing_pixels = total_aliasing_px,
        .total_pixels = total_pixels,
        .max_tile_checker = max_tile_checker,
        .worst_tile_x = worst_tile_x,
        .worst_tile_y = worst_tile_y,
        .aliased_tiles = aliased_tiles,
        .tile_count = tile_count,
    };
}

fn fillTranslatingGradient(buf: []u8, w: u32, h: u32, shift: u32) MutFrameView {
    const view = MutFrameView.init(w, h, buf);
    for (0..h) |y_u| {
        const y: u32 = @intCast(y_u);
        for (0..w) |x_u| {
            const x: u32 = @intCast(x_u);
            const v: u8 = @intCast(40 + ((x + shift) * 120) / @max(w + 16, 1) + (y * 50) / @max(h, 1));
            view.setPixel(x, y, .{ v, v, v, 255 });
        }
    }
    return view;
}

test "smoothly translating gradient passes flicker and aliasing oracles at 0.0" {
    const gpa = std.testing.allocator;
    const w: u32 = 128;
    const h: u32 = 96;
    const n: usize = w * h * 4;
    const b0 = try gpa.alloc(u8, n);
    defer gpa.free(b0);
    const b1 = try gpa.alloc(u8, n);
    defer gpa.free(b1);
    const b2 = try gpa.alloc(u8, n);
    defer gpa.free(b2);

    const c0 = fillTranslatingGradient(b0, w, h, 0);
    const c1 = fillTranslatingGradient(b1, w, h, 4);
    const c2 = fillTranslatingGradient(b2, w, h, 8);
    c0.fillRect(.{ .x = 8, .y = 8, .w = 32, .h = 16 }, .{ 230, 235, 240, 255 });
    c1.fillRect(.{ .x = 8, .y = 8, .w = 32, .h = 16 }, .{ 230, 235, 240, 255 });
    c2.fillRect(.{ .x = 8, .y = 8, .w = 32, .h = 16 }, .{ 230, 235, 240, 255 });
    for (10..38) |x| {
        c0.setPixel(@intCast(x), 14, .{ 20, 20, 20, 255 });
        c1.setPixel(@intCast(x), 14, .{ 20, 20, 20, 255 });
        c2.setPixel(@intCast(x), 14, .{ 20, 20, 20, 255 });
    }

    const flk = try checkTemporalFlicker(c0.asConst(), c1.asConst(), c2.asConst());
    try std.testing.expectEqual(@as(f32, 0.0), flk.flicker_pct);
    try std.testing.expect(!flk.has_sudden_pop);
    try std.testing.expect(!flk.flicker_failed);

    const ali = try checkSpatialAliasing(c0.asConst());
    try std.testing.expectEqual(@as(f32, 0.0), ali.aliasing_pct);
}

test "temporal flicker catches +20/-20/+20 shimmer, sudden pop -> flicker_failed, and spatial aliasing" {
    const gpa = std.testing.allocator;
    const w: u32 = 128;
    const h: u32 = 96;
    const n: usize = w * h * 4;
    const b0 = try gpa.alloc(u8, n);
    defer gpa.free(b0);
    const b1 = try gpa.alloc(u8, n);
    defer gpa.free(b1);
    const b2 = try gpa.alloc(u8, n);
    defer gpa.free(b2);

    const c0 = fillTranslatingGradient(b0, w, h, 0);
    const c1 = fillTranslatingGradient(b1, w, h, 2);
    const c2 = fillTranslatingGradient(b2, w, h, 4);
    for (32..48) |y| for (48..64) |x| {
        c0.setPixel(@intCast(x), @intCast(y), .{ 140, 140, 140, 255 });
        c1.setPixel(@intCast(x), @intCast(y), .{ 100, 100, 100, 255 });
        c2.setPixel(@intCast(x), @intCast(y), .{ 140, 140, 140, 255 });
    };
    const flk = try checkTemporalFlicker(c0.asConst(), c1.asConst(), c2.asConst());
    try std.testing.expect(flk.flicker_pct > 2.0 and flk.max_tile_osc >= 39.0 and flk.flicker_failed);
    try std.testing.expectEqual(@as(u32, 48), flk.worst_tile_x);
    try std.testing.expectEqual(@as(u32, 32), flk.worst_tile_y);

    // Sudden 1-frame snap/pop wires directly into flicker_failed!
    _ = fillTranslatingGradient(b0, w, h, 0);
    _ = fillTranslatingGradient(b1, w, h, 1);
    const pop2 = fillTranslatingGradient(b2, w, h, 1);
    pop2.fillRect(.{ .x = 0, .y = 0, .w = w, .h = h / 2 }, .{ 220, 220, 220, 255 });
    const pop_rep = try checkTemporalFlicker(c0.asConst(), c1.asConst(), pop2.asConst());
    try std.testing.expect(pop_rep.has_sudden_pop and pop_rep.flicker_failed);
    try std.testing.expect(try pop_rep.isFailed(100.0, 255.0));

    // Checkerboard aliasing
    for (48..64) |y| for (64..80) |x| {
        const v: u8 = if ((x + y) % 2 == 0) 200 else 60;
        c0.setPixel(@intCast(x), @intCast(y), .{ v, v, v, 255 });
    };
    const chk = try checkSpatialAliasing(c0.asConst());
    try std.testing.expect(chk.aliasing_pct > 2.0 and chk.worst_tile_x == 64 and chk.worst_tile_y == 48);
}
