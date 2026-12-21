//! Layer-1 Generic Tier-0 Region, Seam & Tiling-Periodicity Oracles (`region_oracles.zig`).
//! 1. `checkRegionVariance(frame, x, y, w, h, min_var)`: fails closed if a viewport region
//!    collapses into flat/smooth color (e.g. washed-out bottom strip or far-field band).
//! 2. `checkSeamStep(frame, max_step_ratio)`: scans interior horizontal & vertical row/column
//!    mean transitions to detect sharp linear clipping, horizon, or refraction-cutoff seams.
//! 3. `checkTilingPeriodicity(frame, max_corr)`: computes detrended normalized 2D spatial
//!    autocorrelation over shift lags `16..160 px` to catch wallpaper-repeating textures
//!    deterministically in `< 15 ms` with 0 VLM tokens.
//! Pure Layer 1: ZERO `slab_sys`, ZERO external deps, ZERO heap allocation.

const std = @import("std");
const frame_mod = @import("frame.zig");
const tier0 = @import("tier0_oracles.zig");

const FrameView = frame_mod.FrameView;
const Rect = frame_mod.Rect;
pub const OracleError = tier0.OracleError;

pub const TILING_MIN_LAG: u32 = 16;
pub const TILING_MAX_LAG: u32 = 160;
const SEAM_MIN_ABS_STEP: f64 = 6.0;
const SEAM_BASELINE_FLOOR: f64 = 1.0;

pub const RegionVarianceReport = struct {
    rect: Rect,
    pixel_count: u64,
    mean_luma: f32,
    luma_variance: f32,
    max_channel_variance: f32,
    effective_variance: f32,
    min_required_var: f32,
    passed: bool,
};

pub const SeamAxis = enum { none, horizontal, vertical };

pub const SeamStepReport = struct {
    max_h_step: f32,
    max_h_ratio: f32,
    worst_h_row: u32,
    max_v_step: f32,
    max_v_ratio: f32,
    worst_v_col: u32,
    worst_ratio: f32,
    worst_axis: SeamAxis,
    worst_pos: u32,
    max_allowed_ratio: f32,
    passed: bool,
};

pub const TilingPeriodicityReport = struct {
    max_corr: f32,
    max_h_corr: f32,
    best_lag_x: u32,
    max_v_corr: f32,
    best_lag_y: u32,
    max_allowed_corr: f32,
    passed: bool,
};

/// Fails closed if the specified viewport region `(x, y, w, h)` collapses below `min_var`.
/// Uses `max(luma_variance, max(var_r, var_g, var_b))` so colorful isoluminant detail is
/// respected while flat/washed-out strips fail immediately.
pub fn checkRegionVariance(
    frame: FrameView,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    min_var: f32,
) OracleError!RegionVarianceReport {
    if (!frame.isValid()) return error.InvalidFrame;
    if (!std.math.isFinite(min_var) or min_var < 0.0) return error.InvalidConfig;
    const raw_rect: Rect = .{ .x = x, .y = y, .w = w, .h = h };
    const r = raw_rect.clampTo(frame.width, frame.height);
    if (r.isEmpty()) return error.InvalidConfig;

    var sum_y: u64 = 0;
    var sum_yy: u64 = 0;
    var sum_r: u64 = 0;
    var sum_rr: u64 = 0;
    var sum_g: u64 = 0;
    var sum_gg: u64 = 0;
    var sum_b: u64 = 0;
    var sum_bb: u64 = 0;

    for (r.y..r.bottom()) |yy| {
        const row = frame.rowPtr(@intCast(yy));
        for (r.x..r.right()) |xx| {
            const off = xx * 4;
            const cr: u64 = row[off];
            const cg: u64 = row[off + 1];
            const cb: u64 = row[off + 2];
            const ly: u64 = frame_mod.srgbLumaU8(row[off], row[off + 1], row[off + 2]);
            sum_y += ly;
            sum_yy += ly * ly;
            sum_r += cr;
            sum_rr += cr * cr;
            sum_g += cg;
            sum_gg += cg * cg;
            sum_b += cb;
            sum_bb += cb * cb;
        }
    }

    const n = r.area();
    const nf: f64 = @floatFromInt(n);
    const mean_y = @as(f64, @floatFromInt(sum_y)) / nf;
    const var_y = @max(0.0, @as(f64, @floatFromInt(sum_yy)) / nf - mean_y * mean_y);
    const mr = @as(f64, @floatFromInt(sum_r)) / nf;
    const mg = @as(f64, @floatFromInt(sum_g)) / nf;
    const mb = @as(f64, @floatFromInt(sum_b)) / nf;
    const vr = @max(0.0, @as(f64, @floatFromInt(sum_rr)) / nf - mr * mr);
    const vg = @max(0.0, @as(f64, @floatFromInt(sum_gg)) / nf - mg * mg);
    const vb = @max(0.0, @as(f64, @floatFromInt(sum_bb)) / nf - mb * mb);
    const max_ch_var = @max(vr, @max(vg, vb));
    const eff_var: f32 = @floatCast(@max(var_y, max_ch_var));

    return .{
        .rect = r,
        .pixel_count = n,
        .mean_luma = @floatCast(mean_y),
        .luma_variance = @floatCast(var_y),
        .max_channel_variance = @floatCast(max_ch_var),
        .effective_variance = eff_var,
        .min_required_var = min_var,
        .passed = eff_var >= min_var,
    };
}

const RgbMean = struct { r: f64, g: f64, b: f64 };

fn rowMean(frame: FrameView, y: u32) RgbMean {
    const row = frame.rowPtr(y);
    var sr: u64 = 0;
    var sg: u64 = 0;
    var sb: u64 = 0;
    for (0..frame.width) |x| {
        const off = x * 4;
        sr += row[off];
        sg += row[off + 1];
        sb += row[off + 2];
    }
    const wf: f64 = @floatFromInt(frame.width);
    return .{ .r = @as(f64, @floatFromInt(sr)) / wf, .g = @as(f64, @floatFromInt(sg)) / wf, .b = @as(f64, @floatFromInt(sb)) / wf };
}

fn meanStep(a: RgbMean, b: RgbMean) f64 {
    return @max(@abs(a.r - b.r), @max(@abs(a.g - b.g), @abs(a.b - b.b)));
}

fn evalAxisSteps(steps: []const f64, count: usize, start_offset: u32) struct { max_step: f32, max_ratio: f32, worst_pos: u32 } {
    var max_step: f64 = 0.0;
    var max_ratio: f64 = 0.0;
    var worst_pos: u32 = 0;
    if (count < 5) return .{ .max_step = 0, .max_ratio = 0, .worst_pos = 0 };

    // Skip 2-pixel border margins at both ends.
    for (2..count - 2) |i| {
        const s = steps[i];
        if (s < SEAM_MIN_ABS_STEP) continue;
        var sum_nbr: f64 = 0.0;
        var cnt_nbr: usize = 0;
        const lo = i -| 4;
        const hi = @min(count, i + 5);
        for (lo..hi) |j| {
            if (j == i) continue;
            sum_nbr += steps[j];
            cnt_nbr += 1;
        }
        const baseline = @max(if (cnt_nbr > 0) sum_nbr / @as(f64, @floatFromInt(cnt_nbr)) else 0.0, SEAM_BASELINE_FLOOR);
        const ratio = s / baseline;
        if (ratio > max_ratio or (ratio == max_ratio and s > max_step)) {
            max_ratio = ratio;
            max_step = s;
            worst_pos = start_offset + @as(u32, @intCast(i));
        }
    }
    return .{ .max_step = @floatCast(max_step), .max_ratio = @floatCast(max_ratio), .worst_pos = worst_pos };
}

/// Scans interior horizontal & vertical row/column mean transitions to detect sharp linear
/// clipping, horizon, or refraction-cutoff seams (`step / local_baseline > max_step_ratio`).
pub fn checkSeamStep(frame: FrameView, max_step_ratio: f32) OracleError!SeamStepReport {
    if (!frame.isValid()) return error.InvalidFrame;
    if (!std.math.isFinite(max_step_ratio) or max_step_ratio <= 0.0) return error.InvalidConfig;

    var max_h_step: f32 = 0.0;
    var max_h_ratio: f32 = 0.0;
    var worst_h_row: u32 = 0;

    // Horizontal seams (row-to-row transitions), streamed in 256-row tiles with 8-row overlap (zero heap).
    if (frame.height >= 6) {
        var step_buf: [256]f64 = undefined;
        var base_y: u32 = 1;
        while (base_y < frame.height) {
            const win_start: u32 = if (base_y > 4) base_y - 4 else 1;
            const win_end: u32 = @min(frame.height, win_start + 256);
            const count = win_end - win_start;
            var prev_m = rowMean(frame, win_start - 1);
            for (0..count) |k| {
                const cur_m = rowMean(frame, win_start + @as(u32, @intCast(k)));
                step_buf[k] = meanStep(cur_m, prev_m);
                prev_m = cur_m;
            }
            const res = evalAxisSteps(step_buf[0..count], count, win_start);
            if (res.max_ratio > max_h_ratio) {
                max_h_ratio = res.max_ratio;
                max_h_step = res.max_step;
                worst_h_row = res.worst_pos;
            }
            if (win_end >= frame.height) break;
            base_y = win_end - 4;
        }
    }

    var max_v_step: f32 = 0.0;
    var max_v_ratio: f32 = 0.0;
    var worst_v_col: u32 = 0;

    // Vertical seams (column-to-column transitions), streamed in 128-column stripes (zero heap).
    if (frame.width >= 6) {
        var col_r: [129]u64 = undefined;
        var col_g: [129]u64 = undefined;
        var col_b: [129]u64 = undefined;
        var step_buf: [128]f64 = undefined;
        const hf: f64 = @floatFromInt(frame.height);
        var base_x: u32 = 1;
        while (base_x < frame.width) {
            const win_start: u32 = if (base_x > 4) base_x - 4 else 1;
            const win_end: u32 = @min(frame.width, win_start + 128);
            const count = win_end - win_start;
            const col_start = win_start - 1;
            const num_cols = count + 1;
            @memset(col_r[0..num_cols], 0);
            @memset(col_g[0..num_cols], 0);
            @memset(col_b[0..num_cols], 0);
            for (0..frame.height) |yy| {
                const row = frame.rowPtr(@intCast(yy));
                for (0..num_cols) |k| {
                    const off = (@as(usize, col_start) + k) * 4;
                    col_r[k] += row[off];
                    col_g[k] += row[off + 1];
                    col_b[k] += row[off + 2];
                }
            }
            var prev_m: RgbMean = .{
                .r = @as(f64, @floatFromInt(col_r[0])) / hf,
                .g = @as(f64, @floatFromInt(col_g[0])) / hf,
                .b = @as(f64, @floatFromInt(col_b[0])) / hf,
            };
            for (0..count) |k| {
                const cur_m: RgbMean = .{
                    .r = @as(f64, @floatFromInt(col_r[k + 1])) / hf,
                    .g = @as(f64, @floatFromInt(col_g[k + 1])) / hf,
                    .b = @as(f64, @floatFromInt(col_b[k + 1])) / hf,
                };
                step_buf[k] = meanStep(cur_m, prev_m);
                prev_m = cur_m;
            }
            const res = evalAxisSteps(step_buf[0..count], count, win_start);
            if (res.max_ratio > max_v_ratio) {
                max_v_ratio = res.max_ratio;
                max_v_step = res.max_step;
                worst_v_col = res.worst_pos;
            }
            if (win_end >= frame.width) break;
            base_x = win_end - 4;
        }
    }

    const worst_ratio = @max(max_h_ratio, max_v_ratio);
    const worst_axis: SeamAxis = if (worst_ratio == 0.0) .none else if (max_h_ratio >= max_v_ratio) .horizontal else .vertical;
    const worst_pos = if (worst_axis == .horizontal) worst_h_row else if (worst_axis == .vertical) worst_v_col else 0;

    return .{
        .max_h_step = max_h_step,
        .max_h_ratio = max_h_ratio,
        .worst_h_row = worst_h_row,
        .max_v_step = max_v_step,
        .max_v_ratio = max_v_ratio,
        .worst_v_col = worst_v_col,
        .worst_ratio = worst_ratio,
        .worst_axis = worst_axis,
        .worst_pos = worst_pos,
        .max_allowed_ratio = max_step_ratio,
        .passed = worst_ratio <= max_step_ratio,
    };
}

inline fn highPassLuma(frame: FrameView, x: u32, y: u32) f32 {
    const r0 = frame.rowPtr(y);
    const ru = frame.rowPtr(y - 2);
    const rd = frame.rowPtr(y + 2);
    const c: f32 = @floatFromInt(frame_mod.srgbLumaU8(r0[x * 4], r0[x * 4 + 1], r0[x * 4 + 2]));
    const l: f32 = @floatFromInt(frame_mod.srgbLumaU8(r0[(x - 2) * 4], r0[(x - 2) * 4 + 1], r0[(x - 2) * 4 + 2]));
    const ri: f32 = @floatFromInt(frame_mod.srgbLumaU8(r0[(x + 2) * 4], r0[(x + 2) * 4 + 1], r0[(x + 2) * 4 + 2]));
    const u: f32 = @floatFromInt(frame_mod.srgbLumaU8(ru[x * 4], ru[x * 4 + 1], ru[x * 4 + 2]));
    const d: f32 = @floatFromInt(frame_mod.srgbLumaU8(rd[x * 4], rd[x * 4 + 1], rd[x * 4 + 2]));
    return c - 0.25 * (l + ri + u + d);
}

/// Computes normalized 2D spatial autocorrelation over shift lags `16..160 px` using
/// high-pass row/column-centered texture residuals (zero false positives on smooth
/// gradients or straight horizons; catches repeating wallpaper textures in `< 15 ms`).
pub fn checkTilingPeriodicity(frame: FrameView, max_corr: f32) OracleError!TilingPeriodicityReport {
    if (!frame.isValid()) return error.InvalidFrame;
    if (!tier0.isFiniteInRange(max_corr, 0.0, 1.0) or max_corr == 0.0) return error.InvalidConfig;

    var max_h_corr: f32 = 0.0;
    var best_lag_x: u32 = 0;
    var max_v_corr: f32 = 0.0;
    var best_lag_y: u32 = 0;

    if (frame.width < 40 or frame.height < 12) {
        return .{ .max_corr = 0, .max_h_corr = 0, .best_lag_x = 0, .max_v_corr = 0, .best_lag_y = 0, .max_allowed_corr = max_corr, .passed = true };
    }

    const NUM_LINES: usize = 32;
    const MAX_WIN: usize = 512;

    // 1. Horizontal shift lags `16..min(160, win_w / 2)` across 32 evenly spaced interior rows.
    const avail_w = frame.width - 4;
    const win_w: usize = @min(avail_w, MAX_WIN);
    const x_off: u32 = 2 + (avail_w - @as(u32, @intCast(win_w))) / 2;
    const max_lag_x: usize = @min(TILING_MAX_LAG, win_w / 2);
    if (max_lag_x >= TILING_MIN_LAG) {
        var acc_num = [_]f64{0.0} ** (TILING_MAX_LAG + 1);
        var acc_da = [_]f64{0.0} ** (TILING_MAX_LAG + 1);
        var acc_db = [_]f64{0.0} ** (TILING_MAX_LAG + 1);
        var line: [MAX_WIN]f32 = undefined;
        const inner_h = frame.height - 4;
        const n_rows = @min(NUM_LINES, inner_h);
        for (0..n_rows) |ri| {
            const y: u32 = 2 + @as(u32, @intCast((ri * inner_h + n_rows / 2) / n_rows));
            var mean: f64 = 0.0;
            for (0..win_w) |k| {
                const v = highPassLuma(frame, x_off + @as(u32, @intCast(k)), y);
                line[k] = v;
                mean += v;
            }
            const m32: f32 = @floatCast(mean / @as(f64, @floatFromInt(win_w)));
            var energy: f64 = 0.0;
            for (0..win_w) |k| {
                line[k] -= m32;
                energy += @as(f64, line[k]) * @as(f64, line[k]);
            }
            if (energy < @as(f64, @floatFromInt(win_w)) * 1.0) continue;
            for (TILING_MIN_LAG..max_lag_x + 1) |lag| {
                var num: f64 = 0.0;
                var da: f64 = 0.0;
                var db: f64 = 0.0;
                for (0..win_w - lag) |k| {
                    const a: f64 = line[k];
                    const b: f64 = line[k + lag];
                    num += a * b;
                    da += a * a;
                    db += b * b;
                }
                acc_num[lag] += num;
                acc_da[lag] += da;
                acc_db[lag] += db;
            }
        }
        for (TILING_MIN_LAG..max_lag_x + 1) |lag| {
            const denom = @sqrt(acc_da[lag] * acc_db[lag]);
            if (denom > 1.0) {
                const c: f32 = @floatCast(acc_num[lag] / denom);
                if (c > max_h_corr) {
                    max_h_corr = c;
                    best_lag_x = @intCast(lag);
                }
            }
        }
    }

    // 2. Vertical shift lags `16..min(160, win_h / 2)` across 32 evenly spaced interior columns.
    if (frame.height >= 40) {
        const avail_h = frame.height - 4;
        const win_h: usize = @min(avail_h, MAX_WIN);
        const y_off: u32 = 2 + (avail_h - @as(u32, @intCast(win_h))) / 2;
        const max_lag_y: usize = @min(TILING_MAX_LAG, win_h / 2);
        if (max_lag_y >= TILING_MIN_LAG) {
            var acc_num = [_]f64{0.0} ** (TILING_MAX_LAG + 1);
            var acc_da = [_]f64{0.0} ** (TILING_MAX_LAG + 1);
            var acc_db = [_]f64{0.0} ** (TILING_MAX_LAG + 1);
            var line: [MAX_WIN]f32 = undefined;
            const inner_w = frame.width - 4;
            const n_cols = @min(NUM_LINES, inner_w);
            for (0..n_cols) |ci| {
                const x: u32 = 2 + @as(u32, @intCast((ci * inner_w + n_cols / 2) / n_cols));
                var mean: f64 = 0.0;
                for (0..win_h) |k| {
                    const v = highPassLuma(frame, x, y_off + @as(u32, @intCast(k)));
                    line[k] = v;
                    mean += v;
                }
                const m32: f32 = @floatCast(mean / @as(f64, @floatFromInt(win_h)));
                var energy: f64 = 0.0;
                for (0..win_h) |k| {
                    line[k] -= m32;
                    energy += @as(f64, line[k]) * @as(f64, line[k]);
                }
                if (energy < @as(f64, @floatFromInt(win_h)) * 1.0) continue;
                for (TILING_MIN_LAG..max_lag_y + 1) |lag| {
                    var num: f64 = 0.0;
                    var da: f64 = 0.0;
                    var db: f64 = 0.0;
                    for (0..win_h - lag) |k| {
                        const a: f64 = line[k];
                        const b: f64 = line[k + lag];
                        num += a * b;
                        da += a * a;
                        db += b * b;
                    }
                    acc_num[lag] += num;
                    acc_da[lag] += da;
                    acc_db[lag] += db;
                }
            }
            for (TILING_MIN_LAG..max_lag_y + 1) |lag| {
                const denom = @sqrt(acc_da[lag] * acc_db[lag]);
                if (denom > 1.0) {
                    const c: f32 = @floatCast(acc_num[lag] / denom);
                    if (c > max_v_corr) {
                        max_v_corr = c;
                        best_lag_y = @intCast(lag);
                    }
                }
            }
        }
    }

    const peak = @max(max_h_corr, max_v_corr);
    return .{
        .max_corr = peak,
        .max_h_corr = max_h_corr,
        .best_lag_x = best_lag_x,
        .max_v_corr = max_v_corr,
        .best_lag_y = best_lag_y,
        .max_allowed_corr = max_corr,
        .passed = peak <= max_corr,
    };
}
