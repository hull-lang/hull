//! Tier-0 Deterministic Framebuffer Oracles (`tier0_oracles.zig`).
//! 1. Single-pass NaN/Inf/Flat/Black/White framebuffer health detector (`checkFramebufferHealth`).
//! 2. SIMD 16x16 tiled chroma-aware SSIM (area-weighted global SSIM + worst_tile_ssim) + PSNR +
//!    temporal spike & frozen detector (`compareFrames`).
//! 3. Strict finite/range option validators (`HealthConfig.validate`, `CompareConfig.validate`).
//! 4. Re-exports `verifySoaProjection` and SoA projection types from `soa_oracle.zig`.
//! Pure Layer 1: ZERO `slab_sys`, ZERO external deps, ZERO heap allocation.

const std = @import("std");
const frame_mod = @import("frame.zig");
pub const soa_oracle = @import("soa_oracle.zig");

const FrameView = frame_mod.FrameView;
const HdrFrameView = frame_mod.HdrFrameView;
const Rect = frame_mod.Rect;

pub const SoaEntityRect = soa_oracle.SoaEntityRect;
pub const SoaEntityCheck = soa_oracle.SoaEntityCheck;
pub const SoaProjectionReport = soa_oracle.SoaProjectionReport;
pub const verifySoaProjection = soa_oracle.verifySoaProjection;

pub const TILE_SIZE: u32 = 16;

/// Wang et al. (2004) SSIM stability constants for L = 255:
/// C1 = (0.01 * 255)^2 = 6.5025, C2 = (0.03 * 255)^2 = 58.5225.
pub const SSIM_C1: f64 = 6.5025;
pub const SSIM_C2: f64 = 58.5225;

pub const OracleError = error{
    InvalidFrame,
    DimensionMismatch,
    InvalidConfig,
};

pub inline fn isFiniteInRange(v: f32, lo: f32, hi: f32) bool {
    return std.math.isFinite(v) and v >= lo and v <= hi;
}

pub const HealthConfig = struct {
    black_max_luma: f32 = 2.0,
    white_min_luma: f32 = 253.0,
    flat_variance_eps: f32 = 1.0e-3,
    /// HDR luminance scale mapping `[0.0, 1.0]` linear/HDR to `[0.0, 255.0]`.
    hdr_luma_scale: f32 = 255.0,

    pub fn validate(self: HealthConfig) OracleError!void {
        if (!isFiniteInRange(self.black_max_luma, 0.0, 255.0)) return error.InvalidConfig;
        if (!isFiniteInRange(self.white_min_luma, 0.0, 255.0)) return error.InvalidConfig;
        if (!std.math.isFinite(self.flat_variance_eps) or self.flat_variance_eps < 0.0) return error.InvalidConfig;
        if (!std.math.isFinite(self.hdr_luma_scale) or self.hdr_luma_scale <= 0.0) return error.InvalidConfig;
    }
};

pub const FrameHealthReport = struct {
    pixel_count: u64 = 0,
    nan_pixels: u64 = 0,
    inf_pixels: u64 = 0,
    min_luma: f32 = 0.0,
    max_luma: f32 = 0.0,
    mean_luma: f32 = 0.0,
    luma_variance: f32 = 0.0,
    has_nan: bool = false,
    has_inf: bool = false,
    is_all_black: bool = false,
    is_all_white: bool = false,
    is_flat_color: bool = false,
    is_healthy: bool = false,
    first_bad_x: u32 = 0,
    first_bad_y: u32 = 0,
};

/// Checked single-pass framebuffer health check rejecting NaN/Inf/out-of-range thresholds.
pub fn checkFramebufferHealthChecked(frame: anytype, cfg: HealthConfig) OracleError!FrameHealthReport {
    try cfg.validate();
    if (!frame.isValid()) return error.InvalidFrame;
    return checkFramebufferHealth(frame, cfg);
}

/// Single-pass framebuffer health check accepting `FrameView` (RGBA8) or `HdrFrameView` (RGBA32F).
/// Fails closed (`is_healthy = false`) if `cfg` contains NaN/Inf/out-of-range thresholds.
pub fn checkFramebufferHealth(frame: anytype, cfg: HealthConfig) FrameHealthReport {
    cfg.validate() catch return .{ .is_healthy = false };
    const T = @TypeOf(frame);
    if (T == FrameView) return checkRgba8Health(frame, cfg);
    if (T == HdrFrameView) return checkHdrHealth(frame, cfg);
    @compileError("checkFramebufferHealth expects FrameView or HdrFrameView");
}

fn checkRgba8Health(frame: FrameView, cfg: HealthConfig) FrameHealthReport {
    if (!frame.isValid()) return .{};

    var min_v: @Vector(16, u8) = @splat(255);
    var max_v: @Vector(16, u8) = @splat(0);
    var min_scalar: u8, var max_scalar: u8 = .{ 255, 0 };
    var sum_luma: u64, var sum_sq: u64 = .{ 0, 0 };
    const chunks = frame.width / 16;
    const simd_w = chunks * 16;

    for (0..frame.height) |y_usize| {
        const row = frame.rowPtr(@intCast(y_usize));
        var row_sum: @Vector(16, u32) = @splat(0);
        var row_sq: @Vector(16, u32) = @splat(0);
        var c: u32 = 0;
        while (c < chunks) : (c += 1) {
            const ptr: *const [64]u8 = @ptrCast(row + @as(usize, c) * 64);
            const luma = frame_mod.srgbLumaVec16(frame_mod.loadRgb16(ptr));
            const luma8: @Vector(16, u8) = @intCast(luma);
            min_v = @min(min_v, luma8);
            max_v = @max(max_v, luma8);
            row_sum += @as(@Vector(16, u32), luma);
            row_sq += @as(@Vector(16, u32), luma * luma);
        }
        if (chunks > 0) { sum_luma += @reduce(.Add, row_sum); sum_sq += @reduce(.Add, row_sq); }
        var x = simd_w;
        while (x < frame.width) : (x += 1) {
            const off = @as(usize, x) * 4;
            const y_val = frame_mod.srgbLumaU8(row[off], row[off + 1], row[off + 2]);
            min_scalar = @min(min_scalar, y_val);
            max_scalar = @max(max_scalar, y_val);
            sum_luma += y_val;
            sum_sq += @as(u64, y_val) * @as(u64, y_val);
        }
    }

    const min_u8 = if (chunks > 0) @min(@reduce(.Min, min_v), min_scalar) else min_scalar;
    const max_u8 = if (chunks > 0) @max(@reduce(.Max, max_v), max_scalar) else max_scalar;
    const n = frame.pixelCount();
    const n_f: f64 = @floatFromInt(n);
    const mean = @as(f64, @floatFromInt(sum_luma)) / n_f;
    const variance = @max(0.0, @as(f64, @floatFromInt(sum_sq)) / n_f - mean * mean);
    const min_f: f32, const max_f: f32, const var_f: f32 = .{ @floatFromInt(min_u8), @floatFromInt(max_u8), @floatCast(variance) };
    const is_black, const is_white, const is_flat = .{ max_f < cfg.black_max_luma, min_f > cfg.white_min_luma, var_f < cfg.flat_variance_eps };

    return .{
        .pixel_count = n, .min_luma = min_f, .max_luma = max_f, .mean_luma = @floatCast(mean),
        .luma_variance = var_f, .is_all_black = is_black, .is_all_white = is_white,
        .is_flat_color = is_flat, .is_healthy = !(is_black or is_white or is_flat),
    };
}

fn checkHdrHealth(frame: HdrFrameView, cfg: HealthConfig) FrameHealthReport {
    if (!frame.isValid()) return .{};

    var nan_pixels: u64 = 0;
    var inf_pixels: u64 = 0;
    var finite_pixels: u64 = 0;
    var min_luma: f64 = std.math.inf(f64);
    var max_luma: f64 = -std.math.inf(f64);
    var sum_luma: f64 = 0.0;
    var sum_sq: f64 = 0.0;
    var bad_recorded = false;
    var first_bad_x: u32 = 0;
    var first_bad_y: u32 = 0;

    const scale: f64 = cfg.hdr_luma_scale;
    for (0..frame.height) |y_usize| {
        const y: u32 = @intCast(y_usize);
        const row_off = y_usize * @as(usize, frame.stride);
        for (0..frame.width) |x_usize| {
            const p = frame.pixels[row_off + x_usize * 4 ..][0..4];
            var px_nan = false;
            var px_inf = false;
            inline for (0..4) |ch| {
                if (std.math.isNan(p[ch])) {
                    px_nan = true;
                } else if (std.math.isInf(p[ch])) {
                    px_inf = true;
                }
            }
            if (px_nan or px_inf) {
                if (px_nan) nan_pixels += 1;
                if (px_inf) inf_pixels += 1;
                if (!bad_recorded) {
                    bad_recorded = true;
                    first_bad_x = @intCast(x_usize);
                    first_bad_y = y;
                }
                continue;
            }
            const luma = @as(f64, frame_mod.srgbLumaF32(p[0], p[1], p[2])) * scale;
            min_luma = @min(min_luma, luma);
            max_luma = @max(max_luma, luma);
            sum_luma += luma;
            sum_sq += luma * luma;
            finite_pixels += 1;
        }
    }

    const mean = if (finite_pixels > 0) sum_luma / @as(f64, @floatFromInt(finite_pixels)) else 0.0;
    const variance = if (finite_pixels > 0) @max(0.0, sum_sq / @as(f64, @floatFromInt(finite_pixels)) - mean * mean) else 0.0;

    const min_f: f32 = if (finite_pixels > 0) @floatCast(min_luma) else 0.0;
    const max_f: f32 = if (finite_pixels > 0) @floatCast(max_luma) else 0.0;
    const var_f: f32 = @floatCast(variance);

    const has_nan, const has_inf = .{ nan_pixels > 0, inf_pixels > 0 };
    const is_black = finite_pixels > 0 and max_f < cfg.black_max_luma;
    const is_white = finite_pixels > 0 and min_f > cfg.white_min_luma;
    const is_flat = finite_pixels > 0 and var_f < cfg.flat_variance_eps;
    return .{
        .pixel_count = frame.pixelCount(), .nan_pixels = nan_pixels, .inf_pixels = inf_pixels,
        .min_luma = min_f, .max_luma = max_f, .mean_luma = @floatCast(mean), .luma_variance = var_f,
        .has_nan = has_nan, .has_inf = has_inf, .is_all_black = is_black, .is_all_white = is_white,
        .is_flat_color = is_flat, .is_healthy = !(has_nan or has_inf or is_black or is_white or is_flat),
        .first_bad_x = first_bad_x, .first_bad_y = first_bad_y,
    };
}

pub const CompareConfig = struct {
    ssim_spike_threshold: f32 = 0.85,

    pub fn validate(self: CompareConfig) OracleError!void {
        if (!isFiniteInRange(self.ssim_spike_threshold, -1.0, 1.0)) return error.InvalidConfig;
    }
};

pub const FrameCompareReport = struct {
    global_ssim: f32,
    min_tile_ssim: f32,
    worst_tile_ssim: f32,
    psnr_db: f32,
    max_tile_diff: f32,
    mean_abs_diff: f32,
    identical_pixels: u64,
    total_pixels: u64,
    tile_count: u32,
    is_frozen: bool,
    temporal_spike: bool,
    worst_tile_ssim_rect: Rect,
    worst_tile_diff_rect: Rect,
};

const TileStats = struct {
    sum_x: u32,
    sum_y: u32,
    sum_xx: u32,
    sum_yy: u32,
    sum_xy: u32,
    sum_abs_rgb: u32,
    sum_sq_rgb: u64,
    sum_chroma_sq: u64,
    identical: u32,
};

inline fn isTile16x16Identical(prev: FrameView, curr: FrameView, x0: u32, y0: u32) bool {
    const x_byte_off = @as(usize, x0) * 4;
    var diff_or: @Vector(4, u32) = @splat(0);
    for (0..16) |dy| {
        const y: u32 = y0 + @as(u32, @intCast(dy));
        const pa = prev.rowPtr(y) + x_byte_off;
        const pb = curr.rowPtr(y) + x_byte_off;
        inline for (0..4) |q| {
            diff_or |= frame_mod.loadRgba4(@ptrCast(pa + q * 16)) ^ frame_mod.loadRgba4(@ptrCast(pb + q * 16));
        }
    }
    return @reduce(.Or, diff_or) == 0;
}

inline fn measureTile16x16(prev: FrameView, curr: FrameView, x0: u32, y0: u32) TileStats {
    var vx: @Vector(4, u32) = @splat(0);
    var vy: @Vector(4, u32) = @splat(0);
    var vxx: @Vector(4, u32) = @splat(0);
    var vyy: @Vector(4, u32) = @splat(0);
    var vxy: @Vector(4, u32) = @splat(0);
    var v_abs: @Vector(4, u32) = @splat(0);
    var v_sq: @Vector(4, u32) = @splat(0);
    var v_chr: @Vector(4, u32) = @splat(0);
    var v_eq: @Vector(4, u32) = @splat(0);

    const x_byte_off = @as(usize, x0) * 4;
    for (0..16) |dy| {
        const y: u32 = y0 + @as(u32, @intCast(dy));
        const pa = prev.rowPtr(y) + x_byte_off;
        const pb = curr.rowPtr(y) + x_byte_off;

        inline for (0..4) |q| {
            const wa = frame_mod.loadRgba4(@ptrCast(pa + q * 16));
            const wb = frame_mod.loadRgba4(@ptrCast(pb + q * 16));
            const eq_mask: @Vector(4, u1) = @bitCast(wa == wb);
            v_eq += @as(@Vector(4, u32), eq_mask);

            const a = frame_mod.unpackRgb4(wa);
            const b = frame_mod.unpackRgb4(wb);
            const lx = frame_mod.srgbLumaVec4(a);
            const ly = frame_mod.srgbLumaVec4(b);

            vx += lx;
            vy += ly;
            vxx += lx * lx;
            vyy += ly * ly;
            vxy += lx * ly;

            const dr = @max(a.r, b.r) - @min(a.r, b.r);
            const dg = @max(a.g, b.g) - @min(a.g, b.g);
            const db = @max(a.b, b.b) - @min(a.b, b.b);
            v_abs += dr + dg + db;
            v_sq += dr * dr + dg * dg + db * db;

            // YCoCg chroma delta (Co = (R-B)/2, Cg = (2G-R-B)/4): 0 on pure grayscale, large on isoluminant hue swaps.
            const ar: @Vector(4, i32) = @intCast(a.r);
            const ag: @Vector(4, i32) = @intCast(a.g);
            const ab: @Vector(4, i32) = @intCast(a.b);
            const br: @Vector(4, i32) = @intCast(b.r);
            const bg: @Vector(4, i32) = @intCast(b.g);
            const bb: @Vector(4, i32) = @intCast(b.b);
            const dco = ((ar - ab) - (br - bb)) >> @splat(1);
            const dcg = ((ag + ag - ar - ab) - (bg + bg - br - bb)) >> @splat(2);
            v_chr += @as(@Vector(4, u32), @intCast(dco * dco + dcg * dcg));
        }
    }

    return .{
        .sum_x = @reduce(.Add, vx),
        .sum_y = @reduce(.Add, vy),
        .sum_xx = @reduce(.Add, vxx),
        .sum_yy = @reduce(.Add, vyy),
        .sum_xy = @reduce(.Add, vxy),
        .sum_abs_rgb = @reduce(.Add, v_abs),
        .sum_sq_rgb = @reduce(.Add, v_sq),
        .sum_chroma_sq = @reduce(.Add, v_chr),
        .identical = @reduce(.Add, v_eq),
    };
}

fn measureTileScalar(prev: FrameView, curr: FrameView, rect: Rect) TileStats {
    var st: TileStats = .{ .sum_x = 0, .sum_y = 0, .sum_xx = 0, .sum_yy = 0, .sum_xy = 0, .sum_abs_rgb = 0, .sum_sq_rgb = 0, .sum_chroma_sq = 0, .identical = 0 };
    for (rect.y..rect.bottom()) |y_usize| {
        const y: u32 = @intCast(y_usize);
        const pa = prev.rowPtr(y);
        const pb = curr.rowPtr(y);
        for (rect.x..rect.right()) |x_usize| {
            const off = x_usize * 4;
            const ar, const ag, const ab = .{ pa[off], pa[off + 1], pa[off + 2] };
            const br, const bg, const bb = .{ pb[off], pb[off + 1], pb[off + 2] };
            if (ar == br and ag == bg and ab == bb and pa[off + 3] == pb[off + 3]) st.identical += 1;
            const lx: u32 = frame_mod.srgbLumaU8(ar, ag, ab);
            const ly: u32 = frame_mod.srgbLumaU8(br, bg, bb);
            st.sum_x += lx;
            st.sum_y += ly;
            st.sum_xx += lx * lx;
            st.sum_yy += ly * ly;
            st.sum_xy += lx * ly;
            const dr: u32 = if (ar >= br) ar - br else br - ar;
            const dg: u32 = if (ag >= bg) ag - bg else bg - ag;
            const db: u32 = if (ab >= bb) ab - bb else bb - ab;
            st.sum_abs_rgb += dr + dg + db;
            st.sum_sq_rgb += dr * dr + dg * dg + db * db;
            const dco: i32 = ((@as(i32, ar) - @as(i32, ab)) - (@as(i32, br) - @as(i32, bb))) >> 1;
            const dcg: i32 = ((2 * @as(i32, ag) - @as(i32, ar) - @as(i32, ab)) - (2 * @as(i32, bg) - @as(i32, br) - @as(i32, bb))) >> 2;
            st.sum_chroma_sq += @intCast(dco * dco + dcg * dcg);
        }
    }
    return st;
}

/// Computes per-tile (16x16) and pixel-area-weighted global chroma-aware SSIM, PSNR,
/// max tile diff, frozen-buffer detection, and temporal spike detection.
pub fn compareFrames(
    prev: FrameView,
    curr: FrameView,
    cfg: CompareConfig,
    tile_ssim_out: ?[]f32,
) OracleError!FrameCompareReport {
    try cfg.validate();
    if (!prev.isValid() or !curr.isValid()) return error.InvalidFrame;
    if (prev.width != curr.width or prev.height != curr.height) return error.DimensionMismatch;

    var iter = prev.tileIter(TILE_SIZE);
    var ssim_weighted_sum: f64 = 0.0;
    var min_ssim: f32 = 2.0;
    var max_tile_diff: f32 = -1.0;
    var worst_ssim_rect: Rect = .{ .x = 0, .y = 0, .w = 0, .h = 0 };
    var worst_diff_rect: Rect = .{ .x = 0, .y = 0, .w = 0, .h = 0 };
    var total_sq_rgb: u64 = 0;
    var total_abs_rgb: u64 = 0;
    var total_identical: u64 = 0;
    var tile_idx: u32 = 0;

    while (iter.next()) |tile| {
        const r = tile.rect;
        const area_f: f64 = @floatFromInt(r.area());
        if (r.w == TILE_SIZE and r.h == TILE_SIZE and isTile16x16Identical(prev, curr, r.x, r.y)) {
            if (tile_ssim_out) |buf| if (tile_idx < buf.len) { buf[tile_idx] = 1.0; };
            ssim_weighted_sum += area_f;
            if (1.0 < min_ssim) { min_ssim = 1.0; worst_ssim_rect = r; }
            if (0.0 > max_tile_diff) { max_tile_diff = 0.0; worst_diff_rect = r; }
            total_identical += 256;
            tile_idx += 1;
            continue;
        }
        const st = if (r.w == TILE_SIZE and r.h == TILE_SIZE)
            measureTile16x16(prev, curr, r.x, r.y)
        else
            measureTileScalar(prev, curr, r);

        const inv_n = 1.0 / area_f;
        const mu_x = @as(f64, @floatFromInt(st.sum_x)) * inv_n;
        const mu_y = @as(f64, @floatFromInt(st.sum_y)) * inv_n;
        const var_x = @max(0.0, @as(f64, @floatFromInt(st.sum_xx)) * inv_n - mu_x * mu_x);
        const var_y = @max(0.0, @as(f64, @floatFromInt(st.sum_yy)) * inv_n - mu_y * mu_y);
        const cov_xy = @as(f64, @floatFromInt(st.sum_xy)) * inv_n - mu_x * mu_y;

        const num = (2.0 * mu_x * mu_y + SSIM_C1) * (2.0 * cov_xy + SSIM_C2);
        const den = (mu_x * mu_x + mu_y * mu_y + SSIM_C1) * (var_x + var_y + SSIM_C2);
        const luma_ssim = num / den;
        const mean_chr_sq = @as(f64, @floatFromInt(st.sum_chroma_sq)) * inv_n;
        const chroma_factor = SSIM_C2 / (mean_chr_sq + SSIM_C2);
        const tile_ssim: f32 = @floatCast(luma_ssim * chroma_factor);
        const tile_diff: f32 = @floatCast(@as(f64, @floatFromInt(st.sum_abs_rgb)) / (3.0 * area_f));

        if (tile_ssim_out) |buf| if (tile_idx < buf.len) { buf[tile_idx] = tile_ssim; };
        ssim_weighted_sum += @as(f64, tile_ssim) * area_f;
        if (tile_ssim < min_ssim) { min_ssim = tile_ssim; worst_ssim_rect = r; }
        if (tile_diff > max_tile_diff) { max_tile_diff = tile_diff; worst_diff_rect = r; }

        total_sq_rgb += st.sum_sq_rgb;
        total_abs_rgb += st.sum_abs_rgb;
        total_identical += st.identical;
        tile_idx += 1;
    }

    const total_pixels = prev.pixelCount();
    const global_ssim: f32 = if (total_pixels > 0) @floatCast(ssim_weighted_sum / @as(f64, @floatFromInt(total_pixels))) else 1.0;
    const worst_ssim: f32 = if (tile_idx > 0) min_ssim else 1.0;
    const mse: f64 = @as(f64, @floatFromInt(total_sq_rgb)) / (3.0 * @as(f64, @floatFromInt(total_pixels)));
    const psnr_db: f32 = if (mse == 0.0) std.math.inf(f32) else @floatCast(10.0 * std.math.log10(65025.0 / mse));

    return .{
        .global_ssim = global_ssim,
        .min_tile_ssim = worst_ssim,
        .worst_tile_ssim = worst_ssim,
        .psnr_db = psnr_db,
        .max_tile_diff = if (max_tile_diff >= 0.0) max_tile_diff else 0.0,
        .mean_abs_diff = @floatCast(@as(f64, @floatFromInt(total_abs_rgb)) / (3.0 * @as(f64, @floatFromInt(total_pixels)))),
        .identical_pixels = total_identical,
        .total_pixels = total_pixels,
        .tile_count = tile_idx,
        .is_frozen = total_identical == total_pixels,
        .temporal_spike = global_ssim < cfg.ssim_spike_threshold,
        .worst_tile_ssim_rect = worst_ssim_rect,
        .worst_tile_diff_rect = worst_diff_rect,
    };
}
