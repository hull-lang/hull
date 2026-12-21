//! RefGlitch Pair Scorer (`ref_glitch.zig`).
//! Compares `(clean_ref, test_frame)` with per-entity masked regions so intentional dynamic
//! motion (animated ocean, luffing sail) is separated from HUD/geometry regressions.
//! Pure Layer 1: ZERO `slab_sys`, ZERO external deps, ZERO heap allocation.

const frame_mod = @import("frame.zig");
const oracles = @import("tier0_oracles.zig");

const FrameView = frame_mod.FrameView;
const Rect = frame_mod.Rect;

pub const RegionRole = enum {
    static_critical,
    dynamic_allowed,
};

pub const MaskedRegion = struct {
    entity_id: u32,
    rect: Rect,
    role: RegionRole,
    max_allowed_diff: f32 = 4.0,
};

pub const RefPairConfig = struct {
    unmasked_diff_threshold: f32 = 4.0,
    static_diff_threshold: f32 = 4.0,

    pub fn validate(self: RefPairConfig) oracles.OracleError!void {
        if (!oracles.isFiniteInRange(self.unmasked_diff_threshold, 0.0, 255.0)) return error.InvalidConfig;
        if (!oracles.isFiniteInRange(self.static_diff_threshold, 0.0, 255.0)) return error.InvalidConfig;
    }
};

pub const RefPairScore = struct {
    static_mean_abs_diff: f32,
    static_max_abs_diff: f32,
    static_pixels: u64,
    dynamic_mean_abs_diff: f32,
    dynamic_pixels: u64,
    unmasked_mean_abs_diff: f32,
    unmasked_pixels: u64,
    static_regression_count: u32,
    first_regressed_entity_id: ?u32,
    passed: bool,
};

fn meanRectAbsDiff(prev: FrameView, curr: FrameView, rect: Rect) f32 {
    var sum_abs: u64 = 0;
    for (rect.y..rect.bottom()) |y_usize| {
        const y: u32 = @intCast(y_usize);
        const pa = prev.rowPtr(y);
        const pb = curr.rowPtr(y);
        for (rect.x..rect.right()) |x_usize| {
            const off = x_usize * 4;
            const dr: u64 = if (pa[off] >= pb[off]) pa[off] - pb[off] else pb[off] - pa[off];
            const dg: u64 = if (pa[off + 1] >= pb[off + 1]) pa[off + 1] - pb[off + 1] else pb[off + 1] - pa[off + 1];
            const db: u64 = if (pa[off + 2] >= pb[off + 2]) pa[off + 2] - pb[off + 2] else pb[off + 2] - pa[off + 2];
            sum_abs += dr + dg + db;
        }
    }
    const denom = 3.0 * @as(f64, @floatFromInt(rect.area()));
    return if (denom > 0.0) @floatCast(@as(f64, @floatFromInt(sum_abs)) / denom) else 0.0;
}

/// Compares `(clean_ref, test_frame)` with per-entity masked regions.
/// `static_critical` regions (HUD/geometry) take precedence over overlapping `dynamic_allowed`
/// regions (ocean/sail) so HUD regressions drawn over dynamic backgrounds are caught.
pub fn scoreRefPair(
    clean_ref: FrameView,
    test_frame: FrameView,
    regions: []const MaskedRegion,
    cfg: RefPairConfig,
) oracles.OracleError!RefPairScore {
    try cfg.validate();
    for (regions) |reg| {
        if (!oracles.isFiniteInRange(reg.max_allowed_diff, 0.0, 255.0)) return error.InvalidConfig;
    }
    if (!clean_ref.isValid() or !test_frame.isValid()) return error.InvalidFrame;
    if (clean_ref.width != test_frame.width or clean_ref.height != test_frame.height) return error.DimensionMismatch;

    var static_reg_count: u32 = 0;
    var first_reg_id: ?u32 = null;
    var static_max: f32 = 0.0;

    for (regions) |reg| {
        if (reg.role != .static_critical) continue;
        const c = reg.rect.clampTo(clean_ref.width, clean_ref.height);
        if (c.isEmpty()) continue;
        const diff = meanRectAbsDiff(clean_ref, test_frame, c);
        if (diff > static_max) static_max = diff;
        const limit = @min(reg.max_allowed_diff, cfg.static_diff_threshold);
        if (diff > limit) {
            static_reg_count += 1;
            if (first_reg_id == null) first_reg_id = reg.entity_id;
        }
    }

    var static_sum: u64 = 0;
    var static_px: u64 = 0;
    var dyn_sum: u64 = 0;
    var dyn_px: u64 = 0;
    var unm_sum: u64 = 0;
    var unm_px: u64 = 0;

    for (0..clean_ref.height) |y_usize| {
        const y: u32 = @intCast(y_usize);
        const pa = clean_ref.rowPtr(y);
        const pb = test_frame.rowPtr(y);
        for (0..clean_ref.width) |x_usize| {
            const x: u32 = @intCast(x_usize);
            const off = x_usize * 4;
            const dr: u64 = if (pa[off] >= pb[off]) pa[off] - pb[off] else pb[off] - pa[off];
            const dg: u64 = if (pa[off + 1] >= pb[off + 1]) pa[off + 1] - pb[off + 1] else pb[off + 1] - pa[off + 1];
            const db: u64 = if (pa[off + 2] >= pb[off + 2]) pa[off + 2] - pb[off + 2] else pb[off + 2] - pa[off + 2];
            const sum3 = dr + dg + db;

            var is_static = false;
            var is_dynamic = false;
            for (regions) |reg| {
                if (reg.rect.containsPoint(x, y)) {
                    if (reg.role == .static_critical) {
                        is_static = true;
                        break;
                    } else {
                        is_dynamic = true;
                    }
                }
            }
            if (is_static) {
                static_sum += sum3;
                static_px += 1;
            } else if (is_dynamic) {
                dyn_sum += sum3;
                dyn_px += 1;
            } else {
                unm_sum += sum3;
                unm_px += 1;
            }
        }
    }

    const static_mean: f32 = if (static_px > 0) @floatCast(@as(f64, @floatFromInt(static_sum)) / (3.0 * @as(f64, @floatFromInt(static_px)))) else 0.0;
    const dyn_mean: f32 = if (dyn_px > 0) @floatCast(@as(f64, @floatFromInt(dyn_sum)) / (3.0 * @as(f64, @floatFromInt(dyn_px)))) else 0.0;
    const unm_mean: f32 = if (unm_px > 0) @floatCast(@as(f64, @floatFromInt(unm_sum)) / (3.0 * @as(f64, @floatFromInt(unm_px)))) else 0.0;

    return .{
        .static_mean_abs_diff = static_mean,
        .static_max_abs_diff = static_max,
        .static_pixels = static_px,
        .dynamic_mean_abs_diff = dyn_mean,
        .dynamic_pixels = dyn_px,
        .unmasked_mean_abs_diff = unm_mean,
        .unmasked_pixels = unm_px,
        .static_regression_count = static_reg_count,
        .first_regressed_entity_id = first_reg_id,
        .passed = static_reg_count == 0 and unm_mean <= cfg.unmasked_diff_threshold,
    };
}
