//! JSON and human-readable report formatting for `hull vqa` (`vqa_json.zig`).
//! Keeps `cmd_vqa.zig` compact and strictly < 450 lines.

const std = @import("std");
const vqa = @import("hull_vqa");
const json_out = @import("json_out.zig");

pub const LoadedFrame = struct { path: []const u8, frame: vqa.DecodedFrame };
pub const SoaSpecItem = struct { frame_index: ?u32, entity: vqa.SoaEntityRect };
pub const SoaResult = struct { frame_index: u32, check: vqa.SoaEntityCheck };

pub const PairResult = struct {
    prev_frame: u32,
    curr_frame: u32,
    dimension_mismatch: bool = false,
    report: ?vqa.FrameCompareReport = null,
    frozen_failed: bool = false,
    spike_failed: bool = false,
};

pub const FlickerResult = struct {
    f0: u32,
    f1: u32,
    f2: u32,
    dimension_mismatch: bool = false,
    report: ?vqa.TemporalFlickerReport = null,
    flicker_failed: bool = false,
};

pub const AliasingResult = struct {
    frame: u32,
    report: vqa.SpatialAliasingReport,
    aliasing_failed: bool = false,
};

pub const RegionVarResult = struct {
    frame: u32,
    report: vqa.RegionVarianceReport,
};

pub const SeamStepResult = struct {
    frame: u32,
    report: vqa.SeamStepReport,
};

pub const TilingResult = struct {
    frame: u32,
    report: vqa.TilingPeriodicityReport,
};

pub const ContactSheetSummary = struct {
    path: []const u8,
    width: u32,
    height: u32,
    dirty_crops: usize,
    pixel_reduction_pct: f64,
    bytes: usize,
};

pub const HeatmapSummary = struct {
    path: []const u8,
    pair_index: u32,
    width: u32,
    height: u32,
    bytes: usize,
};

pub const ReportData = struct {
    ok: bool,
    frames: []const LoadedFrame,
    health: []const vqa.FrameHealthReport,
    pairs: []const PairResult,
    flicker: []const FlickerResult,
    aliasing: []const AliasingResult,
    region_variance: []const RegionVarResult = &.{},
    seam_step: []const SeamStepResult = &.{},
    tiling: []const TilingResult = &.{},
    soa_results: []const SoaResult,
    sheet_summary: ?ContactSheetSummary,
    heatmap_summary: ?HeatmapSummary,
    failures: []const []const u8,
    elapsed_us: u64,
};

pub fn writeJsonReport(w: anytype, data: ReportData) !void {
    try w.print("{{\"ok\":{},\"frames\":[", .{data.ok});
    for (data.frames, 0..) |f, i| {
        if (i > 0) try w.writeByte(',');
        try w.print("{{\"index\":{d},\"path\":", .{i});
        try json_out.writeJsonStr(w, f.path);
        try w.print(",\"width\":{d},\"height\":{d}}}", .{ f.frame.width, f.frame.height });
    }
    try w.writeAll("],\"health\":[");
    for (data.health, 0..) |h, i| {
        if (i > 0) try w.writeByte(',');
        try w.print(
            "{{\"frame\":{d},\"is_healthy\":{},\"is_all_black\":{},\"is_all_white\":{},\"is_flat_color\":{}," ++
                "\"min_luma\":{d:.2},\"max_luma\":{d:.2},\"mean_luma\":{d:.2},\"luma_variance\":{d:.2}}}",
            .{ i, h.is_healthy, h.is_all_black, h.is_all_white, h.is_flat_color, h.min_luma, h.max_luma, h.mean_luma, h.luma_variance },
        );
    }
    try w.writeAll("],\"pairs\":[");
    for (data.pairs, 0..) |p, i| {
        if (i > 0) try w.writeByte(',');
        if (p.report) |r| {
            try w.print(
                "{{\"prev_frame\":{d},\"curr_frame\":{d},\"dimension_mismatch\":false,\"global_ssim\":{d:.4},\"min_tile_ssim\":{d:.4},\"psnr_db\":",
                .{ p.prev_frame, p.curr_frame, r.global_ssim, r.min_tile_ssim },
            );
            if (std.math.isFinite(r.psnr_db)) try w.print("{d:.2}", .{r.psnr_db}) else try w.writeAll("null");
            try w.print(
                ",\"max_tile_diff\":{d:.2},\"mean_abs_diff\":{d:.2},\"is_frozen\":{},\"temporal_spike\":{},\"frozen_failed\":{},\"spike_failed\":{}}}",
                .{ r.max_tile_diff, r.mean_abs_diff, r.is_frozen, r.temporal_spike, p.frozen_failed, p.spike_failed },
            );
        } else {
            try w.print("{{\"prev_frame\":{d},\"curr_frame\":{d},\"dimension_mismatch\":true,\"frozen_failed\":false,\"spike_failed\":false}}", .{ p.prev_frame, p.curr_frame });
        }
    }
    try w.writeAll("],\"flicker\":[");
    for (data.flicker, 0..) |fl, i| {
        if (i > 0) try w.writeByte(',');
        if (fl.report) |r| {
            try w.print(
                "{{\"frames\":[{d},{d},{d}],\"dimension_mismatch\":false,\"mean_osc\":{d:.2},\"flicker_pct\":{d:.2}," ++
                    "\"max_tile_osc\":{d:.2},\"worst_tile_x\":{d},\"worst_tile_y\":{d},\"sudden_pop_ratio\":{d:.4}," ++
                    "\"has_sudden_pop\":{},\"flicker_failed\":{}}}",
                .{ fl.f0, fl.f1, fl.f2, r.mean_osc, r.flicker_pct, r.max_tile_osc, r.worst_tile_x, r.worst_tile_y, r.sudden_pop_ratio, r.has_sudden_pop, fl.flicker_failed },
            );
        } else {
            try w.print("{{\"frames\":[{d},{d},{d}],\"dimension_mismatch\":true,\"flicker_failed\":false}}", .{ fl.f0, fl.f1, fl.f2 });
        }
    }
    try w.writeAll("],\"aliasing\":[");
    for (data.aliasing, 0..) |al, i| {
        if (i > 0) try w.writeByte(',');
        const r = al.report;
        try w.print(
            "{{\"frame\":{d},\"mean_checker\":{d:.2},\"aliasing_pct\":{d:.2},\"max_tile_checker\":{d:.2}," ++
                "\"worst_tile_x\":{d},\"worst_tile_y\":{d},\"aliasing_failed\":{}}}",
            .{ al.frame, r.mean_checker, r.aliasing_pct, r.max_tile_checker, r.worst_tile_x, r.worst_tile_y, al.aliasing_failed },
        );
    }
    try w.writeAll("],\"region_variance\":[");
    for (data.region_variance, 0..) |rv, i| {
        if (i > 0) try w.writeByte(',');
        const r = rv.report;
        try w.print(
            "{{\"frame\":{d},\"rect\":[{d},{d},{d},{d}],\"effective_variance\":{d:.4},\"luma_variance\":{d:.4},\"min_required_var\":{d:.4},\"passed\":{}}}",
            .{ rv.frame, r.rect.x, r.rect.y, r.rect.w, r.rect.h, r.effective_variance, r.luma_variance, r.min_required_var, r.passed },
        );
    }
    try w.writeAll("],\"seam_step\":[");
    for (data.seam_step, 0..) |ss, i| {
        if (i > 0) try w.writeByte(',');
        const r = ss.report;
        try w.print(
            "{{\"frame\":{d},\"worst_ratio\":{d:.4},\"worst_axis\":\"{s}\",\"worst_pos\":{d},\"max_allowed_ratio\":{d:.4},\"passed\":{}}}",
            .{ ss.frame, r.worst_ratio, @tagName(r.worst_axis), r.worst_pos, r.max_allowed_ratio, r.passed },
        );
    }
    try w.writeAll("],\"tiling\":[");
    for (data.tiling, 0..) |tl, i| {
        if (i > 0) try w.writeByte(',');
        const r = tl.report;
        try w.print(
            "{{\"frame\":{d},\"max_corr\":{d:.4},\"best_lag_x\":{d},\"best_lag_y\":{d},\"max_allowed_corr\":{d:.4},\"passed\":{}}}",
            .{ tl.frame, r.max_corr, r.best_lag_x, r.best_lag_y, r.max_allowed_corr, r.passed },
        );
    }
    try w.writeAll("],\"soa\":[");
    for (data.soa_results, 0..) |s, i| {
        if (i > 0) try w.writeByte(',');
        try w.print(
            "{{\"frame\":{d},\"entity_id\":{d},\"coverage_pct\":{d:.2},\"non_bg_pixels\":{d},\"total_pixels\":{d},\"clipped_offscreen\":{},\"passed\":{}}}",
            .{ s.frame_index, s.check.entity_id, s.check.coverage_pct, s.check.non_bg_pixels, s.check.total_pixels, s.check.clipped_offscreen, s.check.passed },
        );
    }
    try w.writeAll("],\"contact_sheet\":");
    if (data.sheet_summary) |cs| {
        try w.writeAll("{\"path\":");
        try json_out.writeJsonStr(w, cs.path);
        try w.print(",\"width\":{d},\"height\":{d},\"dirty_crops\":{d},\"pixel_reduction_pct\":{d:.2},\"bytes\":{d}}}", .{ cs.width, cs.height, cs.dirty_crops, cs.pixel_reduction_pct, cs.bytes });
    } else try w.writeAll("null");
    try w.writeAll(",\"heatmap\":");
    if (data.heatmap_summary) |hm| {
        try w.writeAll("{\"path\":");
        try json_out.writeJsonStr(w, hm.path);
        try w.print(",\"pair_index\":{d},\"width\":{d},\"height\":{d},\"bytes\":{d}}}", .{ hm.pair_index, hm.width, hm.height, hm.bytes });
    } else try w.writeAll("null");
    try w.writeAll(",\"failures\":[");
    for (data.failures, 0..) |msg, i| {
        if (i > 0) try w.writeByte(',');
        try json_out.writeJsonStr(w, msg);
    }
    try w.print("],\"elapsed_us\":{d}}}\n", .{data.elapsed_us});
}

pub fn writeHumanReport(w: anytype, data: ReportData) !void {
    try w.print("vqa {s}: {d} frame(s), {d} pair(s), {d} soa check(s), {d} failure(s) ({d} us)\n", .{
        if (data.ok) "PASS" else "FAIL", data.frames.len, data.pairs.len, data.soa_results.len, data.failures.len, data.elapsed_us,
    });
    for (data.pairs) |p| if (p.report) |r| {
        try w.print("  pair {d}->{d}: ssim={d:.4} min_tile={d:.4} max_diff={d:.2} frozen={}\n", .{ p.prev_frame, p.curr_frame, r.global_ssim, r.min_tile_ssim, r.max_tile_diff, r.is_frozen });
    };
    for (data.flicker) |fl| if (fl.report) |r| {
        try w.print("  flicker {d}->{d}->{d}: pct={d:.2}% mean_osc={d:.2} max_tile={d:.2}@{d},{d} pop={d:.2} has_pop={}\n", .{ fl.f0, fl.f1, fl.f2, r.flicker_pct, r.mean_osc, r.max_tile_osc, r.worst_tile_x, r.worst_tile_y, r.sudden_pop_ratio, r.has_sudden_pop });
    };
    for (data.aliasing) |al| if (al.aliasing_failed or al.report.aliasing_pct > 0.0) {
        const r = al.report;
        try w.print("  aliasing frame {d}: pct={d:.2}% mean_chk={d:.2} max_tile={d:.2}@{d},{d}\n", .{ al.frame, r.aliasing_pct, r.mean_checker, r.max_tile_checker, r.worst_tile_x, r.worst_tile_y });
    };
    for (data.region_variance) |rv| {
        const r = rv.report;
        try w.print("  region-var frame {d} [{d},{d},{d},{d}]: eff_var={d:.2} min={d:.2} passed={}\n", .{ rv.frame, r.rect.x, r.rect.y, r.rect.w, r.rect.h, r.effective_variance, r.min_required_var, r.passed });
    }
    for (data.seam_step) |ss| {
        const r = ss.report;
        try w.print("  seam-step frame {d}: ratio={d:.2} ({s}@{d}) max={d:.2} passed={}\n", .{ ss.frame, r.worst_ratio, @tagName(r.worst_axis), r.worst_pos, r.max_allowed_ratio, r.passed });
    }
    for (data.tiling) |tl| {
        const r = tl.report;
        try w.print("  tiling frame {d}: corr={d:.3} (lag={d},{d}) max={d:.3} passed={}\n", .{ tl.frame, r.max_corr, r.best_lag_x, r.best_lag_y, r.max_allowed_corr, r.passed });
    }
    if (data.sheet_summary) |cs| try w.print("  contact-sheet {s}: {d}x{d}, dirty_crops={d}, pixel_reduction={d:.2}% ({d}B)\n", .{ cs.path, cs.width, cs.height, cs.dirty_crops, cs.pixel_reduction_pct, cs.bytes });
    if (data.heatmap_summary) |hm| try w.print("  heatmap {s}: pair={d}, {d}x{d} ({d}B)\n", .{ hm.path, hm.pair_index, hm.width, hm.height, hm.bytes });
    for (data.failures) |msg| try w.print("  FAIL: {s}\n", .{msg});
}
