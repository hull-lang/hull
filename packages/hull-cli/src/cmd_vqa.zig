//! CLI subcommand: `hull vqa` — generic Tier-0 framebuffer/delta/SoA + Layer-1 artifact
//! (temporal flicker/pop, spatial aliasing, region variance, seam step, tiling periodicity)
//! + Tier-1 compact inspection-sheet & diff-heatmap visual verification powered by `hull-vqa`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const trace = @import("hull_trace");
const vqa = @import("hull_vqa");
const json_out = @import("json_out.zig");
const cli_args = @import("cli_args.zig");
const vqa_args = @import("vqa_args.zig");
const vqa_json = @import("vqa_json.zig");

const LoadedFrame = vqa_json.LoadedFrame;
const SoaSpecItem = vqa_json.SoaSpecItem;
const SoaResult = vqa_json.SoaResult;
const PairResult = vqa_json.PairResult;
const FlickerResult = vqa_json.FlickerResult;
const AliasingResult = vqa_json.AliasingResult;
const RegionVarResult = vqa_json.RegionVarResult;
const SeamStepResult = vqa_json.SeamStepResult;
const TilingResult = vqa_json.TilingResult;
const ContactSheetSummary = vqa_json.ContactSheetSummary;
const HeatmapSummary = vqa_json.HeatmapSummary;

const MAX_TILE_OSC_LIMIT: f32 = 20.0;

fn writeParentDirAndFile(io: Io, path: []const u8, data: []const u8) !void {
    if (std.fs.path.dirname(path)) |dir| if (dir.len > 0) try sys.ensureDir(io, dir);
    try sys.writeFile(io, path, data);
}

fn parseJsonInt(comptime T: type, val: std.json.Value) !T {
    return switch (val) {
        .integer => |n| if (n >= 0 and n <= std.math.maxInt(T)) @intCast(n) else error.InvalidSoaSpec,
        else => error.InvalidSoaSpec,
    };
}

fn parseJsonF32(val: std.json.Value) !f32 {
    return switch (val) {
        .float => |f| if (std.math.isFinite(f)) @floatCast(f) else error.InvalidSoaSpec,
        .integer => |n| @floatFromInt(n),
        else => error.InvalidSoaSpec,
    };
}

fn loadSoaSpec(io: Io, gpa: std.mem.Allocator, path: []const u8) ![]SoaSpecItem {
    const raw = try sys.readFileAlloc(io, gpa, path);
    defer gpa.free(raw);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, raw, .{});
    defer parsed.deinit();
    const arr = switch (parsed.value) {
        .array => |a| a.items,
        else => return error.InvalidSoaSpec,
    };

    var out: std.ArrayList(SoaSpecItem) = .empty;
    errdefer out.deinit(gpa);
    for (arr) |item| {
        const obj = switch (item) {
            .object => |o| o,
            else => return error.InvalidSoaSpec,
        };
        const bg_arr = switch (obj.get("bg") orelse return error.InvalidSoaSpec) {
            .array => |a| a.items,
            else => return error.InvalidSoaSpec,
        };
        if (bg_arr.len != 3 and bg_arr.len != 4) return error.InvalidSoaSpec;
        try out.append(gpa, .{
            .frame_index = if (obj.get("frame")) |v| try parseJsonInt(u32, v) else null,
            .entity = .{
                .entity_id = try parseJsonInt(u32, obj.get("id") orelse return error.InvalidSoaSpec),
                .rect = .{
                    .x = try parseJsonInt(u32, obj.get("x") orelse return error.InvalidSoaSpec),
                    .y = try parseJsonInt(u32, obj.get("y") orelse return error.InvalidSoaSpec),
                    .w = try parseJsonInt(u32, obj.get("w") orelse return error.InvalidSoaSpec),
                    .h = try parseJsonInt(u32, obj.get("h") orelse return error.InvalidSoaSpec),
                },
                .bg_rgba = .{
                    try parseJsonInt(u8, bg_arr[0]),
                    try parseJsonInt(u8, bg_arr[1]),
                    try parseJsonInt(u8, bg_arr[2]),
                    if (bg_arr.len == 4) try parseJsonInt(u8, bg_arr[3]) else 255,
                },
                .bg_tolerance = if (obj.get("tol")) |v| try parseJsonInt(u8, v) else 12,
                .min_coverage_pct = if (obj.get("min_pct")) |v| try parseJsonF32(v) else 1.0,
            },
        });
    }
    return out.toOwnedSlice(gpa);
}

fn decodeFrameFile(io: Io, gpa: std.mem.Allocator, path: []const u8, raw_dims: ?vqa.Dimensions) !vqa.DecodedFrame {
    const bytes = try sys.readFileAlloc(io, gpa, path);
    defer gpa.free(bytes);
    if (vqa.isPng(bytes)) return vqa.decodePng(gpa, bytes);
    if (std.mem.endsWith(u8, path, ".rgba") or raw_dims != null) {
        const dims = raw_dims orelse vqa.parseDimensionsFromPath(path) orelse return error.InvalidRawDimensions;
        return vqa.decodeRawRgba(gpa, dims.width, dims.height, bytes);
    }
    return error.InvalidSignature;
}

fn appendFailure(gpa: std.mem.Allocator, list: *std.ArrayList([]u8), comptime fmt: []const u8, args: anytype) !void {
    const msg = try std.fmt.allocPrint(gpa, fmt, args);
    errdefer gpa.free(msg);
    try list.append(gpa, msg);
}

fn emitContactSheet(
    io: Io,
    gpa: std.mem.Allocator,
    cs_path: []const u8,
    frames: []const LoadedFrame,
    soa_specs: []const SoaSpecItem,
    sheet_max_width: u32,
    keyframes: bool,
) !ContactSheetSummary {
    var crops: std.ArrayList(vqa.InspectionCrop) = .empty;
    defer crops.deinit(gpa);
    var frame_ents: std.ArrayList(vqa.SoaEntityRect) = .empty;
    defer frame_ents.deinit(gpa);

    // Deltas between sparse frames mean nothing, so a keyframe sheet shows each frame in full.
    if (keyframes) for (frames, 0..) |f, i| try crops.append(gpa, .{
        .frame_index = @intCast(i),
        .frame = f.frame.view(),
        .rect = .{ .x = 0, .y = 0, .w = f.frame.width, .h = f.frame.height },
    });
    if (!keyframes) for (1..frames.len) |i| {
        const prev = frames[i - 1].frame.view();
        const curr = frames[i].frame.view();
        if (prev.width != curr.width or prev.height != curr.height) continue;
        frame_ents.clearRetainingCapacity();
        for (soa_specs) |s| if (s.frame_index == null or s.frame_index.? == @as(u32, @intCast(i))) try frame_ents.append(gpa, s.entity);
        const dirty = try vqa.extractDirtyRects(gpa, prev, curr, frame_ents.items, .{});
        defer gpa.free(dirty);
        for (dirty) |dr| try crops.append(gpa, .{
            .frame_index = @intCast(i),
            .frame = curr,
            .rect = dr.rect,
            .mean_abs_diff = dr.mean_abs_diff,
            .entity_ids = dr.entity_ids,
            .entity_count = dr.entity_count,
        });
    };

    var compact = try vqa.buildCompactInspectionSheetPng(gpa, crops.items, .{ .max_width = sheet_max_width });
    defer compact.deinit(gpa);
    try writeParentDirAndFile(io, cs_path, compact.png_bytes);

    return .{
        .path = cs_path,
        .width = compact.sheet.width,
        .height = compact.sheet.height,
        .dirty_crops = compact.sheet.crops.len,
        .pixel_reduction_pct = vqa.computePixelReductionPct(.{
            .frames_in = @intCast(frames.len),
            .i_frames = if (keyframes) 0 else 1,
            .frame_width = frames[0].frame.width,
            .frame_height = frames[0].frame.height,
            .sheet_width = compact.sheet.width,
            .sheet_height = compact.sheet.height,
            .tier0_flags = .{},
            .soa_deltas = &.{},
            .crops = compact.sheet.crops,
        }),
        .bytes = compact.png_bytes.len,
    };
}

pub fn runVqa(
    io: Io,
    gpa: std.mem.Allocator,
    args: []const []const u8,
    stdout: anytype,
    tracer: ?*trace.Tracer,
) !u8 {
    if (cli_args.hasHelpFlag(args)) {
        try cli_args.printSubcommandHelp(stdout, .vqa);
        return 0;
    }
    var opts: vqa_args.Options = .{};
    defer opts.deinit(gpa);
    var paths: std.ArrayList([]const u8) = .empty;
    defer paths.deinit(gpa);
    if (!try vqa_args.parseArgs(gpa, args, stdout, &opts, &paths)) return 1;

    const t0 = sys.nowMonotonic(io);
    const dec_tok = if (tracer) |tr| tr.begin("vqa_decode", "vqa") else undefined;
    var frames: std.ArrayList(LoadedFrame) = .empty;
    defer {
        for (frames.items) |*f| f.frame.deinit(gpa);
        frames.deinit(gpa);
    }
    try frames.ensureTotalCapacity(gpa, paths.items.len);
    for (paths.items) |p| {
        const decoded = decodeFrameFile(io, gpa, p, opts.raw_dims) catch |err| {
            try json_out.writeCliError(stdout, opts.json_mode, "E_VQA_DECODE", p, 1, 1, @errorName(err), "Ensure input is a valid 8-bit PNG or a .rgba file with --raw=<w>x<h>.");
            return 1;
        };
        frames.appendAssumeCapacity(.{ .path = p, .frame = decoded });
    }
    if (tracer) |tr| try tr.end(gpa, dec_tok);

    var soa_specs: []SoaSpecItem = &.{};
    defer if (soa_specs.len > 0) gpa.free(soa_specs);
    if (opts.soa_path) |sp| {
        soa_specs = loadSoaSpec(io, gpa, sp) catch |err| {
            try json_out.writeCliError(stdout, opts.json_mode, "E_VQA_SOA_SPEC", sp, 1, 1, @errorName(err), "Provide a JSON array of {id,x,y,w,h,bg:[r,g,b,a],tol,min_pct} entries.");
            return 1;
        };
    }

    const t0_tok = if (tracer) |tr| tr.begin("vqa_tier0", "vqa") else undefined;
    var failures: std.ArrayList([]u8) = .empty;
    defer {
        for (failures.items) |m| gpa.free(m);
        failures.deinit(gpa);
    }

    const health_reports = try gpa.alloc(vqa.FrameHealthReport, frames.items.len);
    defer gpa.free(health_reports);
    const aliasing_results = try gpa.alloc(AliasingResult, frames.items.len);
    defer gpa.free(aliasing_results);
    var region_var_results: std.ArrayList(RegionVarResult) = .empty;
    defer region_var_results.deinit(gpa);
    var seam_results: std.ArrayList(SeamStepResult) = .empty;
    defer seam_results.deinit(gpa);
    var tiling_results: std.ArrayList(TilingResult) = .empty;
    defer tiling_results.deinit(gpa);

    for (frames.items, 0..) |f, i| {
        const view = f.frame.view();
        const h = vqa.checkFramebufferHealth(view, .{});
        health_reports[i] = h;
        if (!h.is_healthy) {
            const reason = if (h.is_all_black) "all-black" else if (h.is_all_white) "all-white" else if (h.is_flat_color) "flat-color" else "unhealthy";
            try appendFailure(gpa, &failures, "frame {d} ({s}): {s} framebuffer (mean={d:.2}, var={d:.4})", .{ i, f.path, reason, h.mean_luma, h.luma_variance });
        }
        const ali = try vqa.checkSpatialAliasing(view);
        const ali_failed = if (opts.max_aliasing) |ma| ali.aliasing_pct > ma else false;
        if (ali_failed) {
            try appendFailure(gpa, &failures, "frame {d} ({s}): spatial aliasing {d:.2}% > max_aliasing {d:.2}% (max_tile_checker={d:.2} at tile {d},{d})", .{
                i, f.path, ali.aliasing_pct, opts.max_aliasing.?, ali.max_tile_checker, ali.worst_tile_x, ali.worst_tile_y,
            });
        }
        aliasing_results[i] = .{ .frame = @intCast(i), .report = ali, .aliasing_failed = ali_failed };

        for (opts.region_vars.items) |rv| {
            const rep = vqa.checkRegionVariance(view, rv.x, rv.y, rv.w, rv.h, rv.min_var) catch {
                try appendFailure(gpa, &failures, "frame {d} ({s}): region [{d},{d},{d},{d}] out of bounds for {d}x{d}", .{ i, f.path, rv.x, rv.y, rv.w, rv.h, view.width, view.height });
                continue;
            };
            try region_var_results.append(gpa, .{ .frame = @intCast(i), .report = rep });
            if (!rep.passed) try appendFailure(gpa, &failures, "frame {d} ({s}): region [{d},{d},{d},{d}] variance {d:.2} < min_var {d:.2}", .{ i, f.path, rep.rect.x, rep.rect.y, rep.rect.w, rep.rect.h, rep.effective_variance, rep.min_required_var });
        }
        if (opts.max_seam_step) |mss| {
            const sr = try vqa.checkSeamStep(view, mss);
            try seam_results.append(gpa, .{ .frame = @intCast(i), .report = sr });
            if (!sr.passed) try appendFailure(gpa, &failures, "frame {d} ({s}): seam step ratio {d:.2} > max_seam_step {d:.2} ({s} at {d})", .{ i, f.path, sr.worst_ratio, mss, @tagName(sr.worst_axis), sr.worst_pos });
        }
        if (opts.max_tiling) |mt| {
            const tr_rep = try vqa.checkTilingPeriodicity(view, mt);
            try tiling_results.append(gpa, .{ .frame = @intCast(i), .report = tr_rep });
            if (!tr_rep.passed) try appendFailure(gpa, &failures, "frame {d} ({s}): tiling periodicity corr {d:.3} > max_tiling {d:.3} (lag_x={d}, lag_y={d})", .{ i, f.path, tr_rep.max_corr, mt, tr_rep.best_lag_x, tr_rep.best_lag_y });
        }
    }

    const ssim_limit = opts.ssimSpikeLimit();
    var pairs: std.ArrayList(PairResult) = .empty;
    defer pairs.deinit(gpa);
    for (1..frames.items.len) |i| {
        const prev = frames.items[i - 1].frame.view();
        const curr = frames.items[i].frame.view();
        if (prev.width != curr.width or prev.height != curr.height) {
            try pairs.append(gpa, .{ .prev_frame = @intCast(i - 1), .curr_frame = @intCast(i), .dimension_mismatch = true });
            try appendFailure(gpa, &failures, "pair {d}->{d}: dimension mismatch ({d}x{d} vs {d}x{d})", .{ i - 1, i, prev.width, prev.height, curr.width, curr.height });
            continue;
        }
        const cmp = try vqa.compareFrames(prev, curr, .{ .ssim_spike_threshold = ssim_limit orelse 0.0 }, null);
        const frozen_failed = (opts.expect_motion and cmp.is_frozen) or
            (if (opts.max_frozen_ssim) |mfs| (cmp.is_frozen or cmp.global_ssim >= mfs) else false);
        const spike_failed = ssim_limit != null and cmp.temporal_spike;
        if (frozen_failed) try appendFailure(gpa, &failures, "pair {d}->{d}: frozen frame detected (ssim={d:.4})", .{ i - 1, i, cmp.global_ssim });
        if (spike_failed) try appendFailure(gpa, &failures, "pair {d}->{d}: temporal spike ssim={d:.4} < min_ssim={d:.4}", .{ i - 1, i, cmp.global_ssim, ssim_limit.? });
        try pairs.append(gpa, .{ .prev_frame = @intCast(i - 1), .curr_frame = @intCast(i), .report = cmp, .frozen_failed = frozen_failed, .spike_failed = spike_failed });
    }

    var flicker_results: std.ArrayList(FlickerResult) = .empty;
    defer flicker_results.deinit(gpa);
    if (frames.items.len >= 3) {
        for (2..frames.items.len) |i| {
            const v0 = frames.items[i - 2].frame.view();
            const v1 = frames.items[i - 1].frame.view();
            const v2 = frames.items[i].frame.view();
            if (v0.width != v1.width or v0.height != v1.height or v0.width != v2.width or v0.height != v2.height) {
                try flicker_results.append(gpa, .{ .f0 = @intCast(i - 2), .f1 = @intCast(i - 1), .f2 = @intCast(i), .dimension_mismatch = true });
                continue;
            }
            const flk = try vqa.checkTemporalFlicker(v0, v1, v2);
            const thresh_failed = if (opts.max_flicker) |mf| (flk.flicker_pct > mf or flk.max_tile_osc > MAX_TILE_OSC_LIMIT) else false;
            const pop_failed = flk.has_sudden_pop and !opts.keyframes;
            const flk_failed = pop_failed or thresh_failed;
            if (pop_failed) {
                try appendFailure(gpa, &failures, "triple {d}->{d}->{d}: sudden pop detected (ratio={d:.2}, max_tile_osc={d:.2} at tile {d},{d})", .{
                    i - 2, i - 1, i, flk.sudden_pop_ratio, flk.max_tile_osc, flk.worst_tile_x, flk.worst_tile_y,
                });
            }
            if (thresh_failed) {
                try appendFailure(gpa, &failures, "triple {d}->{d}->{d}: temporal flicker {d:.2}% (limit {d:.2}%) max_tile_osc={d:.2} at tile {d},{d}", .{
                    i - 2, i - 1, i, flk.flicker_pct, opts.max_flicker.?, flk.max_tile_osc, flk.worst_tile_x, flk.worst_tile_y,
                });
            }
            try flicker_results.append(gpa, .{ .f0 = @intCast(i - 2), .f1 = @intCast(i - 1), .f2 = @intCast(i), .report = flk, .flicker_failed = flk_failed });
        }
    }

    var soa_results: std.ArrayList(SoaResult) = .empty;
    defer soa_results.deinit(gpa);
    if (soa_specs.len > 0) {
        var frame_ents: std.ArrayList(vqa.SoaEntityRect) = .empty;
        defer frame_ents.deinit(gpa);
        for (soa_specs) |s| if (s.frame_index) |fi| if (fi >= frames.items.len) {
            try appendFailure(gpa, &failures, "soa entity {d}: targets out-of-range frame {d}", .{ s.entity.entity_id, fi });
        };
        for (frames.items, 0..) |f, fi_u| {
            const fi: u32 = @intCast(fi_u);
            frame_ents.clearRetainingCapacity();
            for (soa_specs) |s| if (s.frame_index == null or s.frame_index.? == fi) try frame_ents.append(gpa, s.entity);
            if (frame_ents.items.len == 0) continue;
            const checks = try gpa.alloc(vqa.SoaEntityCheck, frame_ents.items.len);
            defer gpa.free(checks);
            _ = vqa.verifySoaProjection(f.frame.view(), frame_ents.items, checks);
            for (checks) |c| {
                try soa_results.append(gpa, .{ .frame_index = fi, .check = c });
                if (!c.passed) try appendFailure(gpa, &failures, "frame {d}: soa entity {d} failed (coverage={d:.2}%, clipped={})", .{ fi, c.entity_id, c.coverage_pct, c.clipped_offscreen });
            }
        }
    }
    if (tracer) |tr| try tr.end(gpa, t0_tok);

    var sheet_summary: ?ContactSheetSummary = null;
    if (opts.contact_sheet_path) |cs_path| if (frames.items.len >= 2) {
        const cs_tok = if (tracer) |tr| tr.begin("vqa_contact_sheet", "vqa") else undefined;
        sheet_summary = try emitContactSheet(io, gpa, cs_path, frames.items, soa_specs, opts.sheet_max_width, opts.keyframes);
        if (tracer) |tr| try tr.end(gpa, cs_tok);
    };

    var heatmap_summary: ?HeatmapSummary = null;
    if (opts.heatmap_path) |hm_path| {
        var best_pair: ?usize = null;
        var best_diff: f32 = -1.0;
        for (pairs.items, 0..) |p, idx| if (p.report) |r| if (best_pair == null or r.max_tile_diff > best_diff) {
            best_diff = r.max_tile_diff;
            best_pair = idx;
        };
        if (best_pair) |pidx| {
            var hm = try vqa.buildDiffHeatmap(gpa, frames.items[pidx].frame.view(), frames.items[pidx + 1].frame.view(), 6);
            defer hm.deinit(gpa);
            const png_bytes = try vqa.encodeRgba8(gpa, hm.view());
            defer gpa.free(png_bytes);
            try writeParentDirAndFile(io, hm_path, png_bytes);
            heatmap_summary = .{ .path = hm_path, .pair_index = @intCast(pidx), .width = hm.width, .height = hm.height, .bytes = png_bytes.len };
        }
    }

    const ok = failures.items.len == 0;
    const report: vqa_json.ReportData = .{
        .ok = ok,
        .frames = frames.items,
        .health = health_reports,
        .pairs = pairs.items,
        .flicker = flicker_results.items,
        .aliasing = aliasing_results,
        .region_variance = region_var_results.items,
        .seam_step = seam_results.items,
        .tiling = tiling_results.items,
        .soa_results = soa_results.items,
        .sheet_summary = sheet_summary,
        .heatmap_summary = heatmap_summary,
        .failures = failures.items,
        .elapsed_us = sys.elapsedUs(io, t0),
    };
    if (opts.json_mode) try vqa_json.writeJsonReport(stdout, report) else try vqa_json.writeHumanReport(stdout, report);
    return if (ok) 0 else 1;
}
