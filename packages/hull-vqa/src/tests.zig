//! Deterministic Unit, Fault-Injection & Performance Tests for `hull-vqa`.
//! Pure Layer 1: ZERO `slab_sys`, ZERO external deps.

const std = @import("std");
const builtin = @import("builtin");
const vqa = @import("root.zig");

const Rect = vqa.Rect;
const Rgba8 = vqa.Rgba8;
const FrameView = vqa.FrameView;
const MutFrameView = vqa.MutFrameView;
const HdrFrameView = vqa.HdrFrameView;

fn fillOceanGradient(buf: []u8, w: u32, h: u32) MutFrameView {
    const view = MutFrameView.init(w, h, buf);
    for (0..h) |y_u| {
        const y: u32 = @intCast(y_u);
        const sky = y < h / 3;
        for (0..w) |x_u| {
            const x: u32 = @intCast(x_u);
            const r: u8 = if (sky) @intCast(110 + (y * 60) / @max(h / 3, 1)) else @intCast(14 + (x % 16));
            const g: u8 = if (sky) @intCast(155 + (y * 50) / @max(h / 3, 1)) else @intCast(52 + ((y * 40) / @max(h, 1)));
            const b: u8 = if (sky) 230 else @intCast(108 + ((y * 50) / @max(h, 1)));
            view.setPixel(x, y, .{ r, g, b, 255 });
        }
    }
    return view;
}

test "Tier-0 framebuffer health catches NaN, Inf, black, white, and flat frames" {
    const gpa = std.testing.allocator;
    const w: u32 = 64;
    const h: u32 = 48;

    // 1. Healthy RGBA8 gradient passes
    const rgba_buf = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(rgba_buf);
    const canvas = fillOceanGradient(rgba_buf, w, h);
    const healthy = vqa.checkFramebufferHealth(canvas.asConst(), .{});
    try std.testing.expect(healthy.is_healthy);
    try std.testing.expect(!healthy.is_all_black);
    try std.testing.expect(!healthy.is_all_white);
    try std.testing.expect(!healthy.is_flat_color);
    try std.testing.expect(healthy.luma_variance > 10.0);

    // 2. All-black frame caught (max_luma < 2)
    canvas.fill(.{ 1, 0, 1, 255 });
    const black = vqa.checkFramebufferHealth(canvas.asConst(), .{});
    try std.testing.expect(!black.is_healthy);
    try std.testing.expect(black.is_all_black);

    // 3. All-white frame caught (min_luma > 253)
    canvas.fill(.{ 255, 255, 254, 255 });
    const white = vqa.checkFramebufferHealth(canvas.asConst(), .{});
    try std.testing.expect(!white.is_healthy);
    try std.testing.expect(white.is_all_white);

    // 4. Flat mid-gray frame caught (variance < eps)
    canvas.fill(.{ 96, 112, 128, 255 });
    const flat = vqa.checkFramebufferHealth(canvas.asConst(), .{});
    try std.testing.expect(!flat.is_healthy);
    try std.testing.expect(!flat.is_all_black);
    try std.testing.expect(!flat.is_all_white);
    try std.testing.expect(flat.is_flat_color);

    // 5. HDR RGBA32F healthy + injected NaN + injected Inf caught with exact coords
    const hdr_buf = try gpa.alloc(f32, w * h * 4);
    defer gpa.free(hdr_buf);
    for (0..h) |y| {
        for (0..w) |x| {
            const off = (y * w + x) * 4;
            hdr_buf[off] = @as(f32, @floatFromInt(x)) / @as(f32, @floatFromInt(w));
            hdr_buf[off + 1] = @as(f32, @floatFromInt(y)) / @as(f32, @floatFromInt(h));
            hdr_buf[off + 2] = 0.4;
            hdr_buf[off + 3] = 1.0;
        }
    }
    const hdr_view = HdrFrameView.init(w, h, hdr_buf);
    try std.testing.expect(vqa.checkFramebufferHealth(hdr_view, .{}).is_healthy);

    // Inject NaN at (19, 11)
    hdr_buf[(11 * w + 19) * 4 + 1] = std.math.nan(f32);
    const nan_rep = vqa.checkFramebufferHealth(hdr_view, .{});
    try std.testing.expect(!nan_rep.is_healthy);
    try std.testing.expect(nan_rep.has_nan);
    try std.testing.expect(!nan_rep.has_inf);
    try std.testing.expectEqual(@as(u64, 1), nan_rep.nan_pixels);
    try std.testing.expectEqual(@as(u32, 19), nan_rep.first_bad_x);
    try std.testing.expectEqual(@as(u32, 11), nan_rep.first_bad_y);

    // Replace with +Inf at (41, 27)
    hdr_buf[(11 * w + 19) * 4 + 1] = 0.25;
    hdr_buf[(27 * w + 41) * 4 + 0] = std.math.inf(f32);
    const inf_rep = vqa.checkFramebufferHealth(hdr_view, .{});
    try std.testing.expect(!inf_rep.is_healthy);
    try std.testing.expect(!inf_rep.has_nan);
    try std.testing.expect(inf_rep.has_inf);
    try std.testing.expectEqual(@as(u64, 1), inf_rep.inf_pixels);
    try std.testing.expectEqual(@as(u32, 41), inf_rep.first_bad_x);
    try std.testing.expectEqual(@as(u32, 27), inf_rep.first_bad_y);
}

test "Tier-0 tiled SSIM, PSNR, frozen detection, and temporal spike localization" {
    const gpa = std.testing.allocator;
    const w: u32 = 128;
    const h: u32 = 96;

    const buf_a = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(buf_a);
    const buf_b = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(buf_b);

    _ = fillOceanGradient(buf_a, w, h);
    @memcpy(buf_b, buf_a);

    const fa = FrameView.init(w, h, buf_a);
    const fb = FrameView.init(w, h, buf_b);

    // 1. Frozen identical frames
    const frozen = try vqa.compareFrames(fa, fb, .{}, null);
    try std.testing.expect(frozen.is_frozen);
    try std.testing.expect(!frozen.temporal_spike);
    try std.testing.expectApproxEqAbs(@as(f32, 1.0), frozen.global_ssim, 1e-5);
    try std.testing.expect(std.math.isInf(frozen.psnr_db));

    // 2. Small single-tile localized glitch -> high global SSIM, exact worst tile caught
    const mut_b = MutFrameView.init(w, h, buf_b);
    mut_b.fillRect(.{ .x = 48, .y = 32, .w = 16, .h = 16 }, .{ 250, 20, 220, 255 });
    const local_cmp = try vqa.compareFrames(fa, fb, .{}, null);
    try std.testing.expect(!local_cmp.is_frozen);
    try std.testing.expect(!local_cmp.temporal_spike);
    try std.testing.expectEqual(Rect{ .x = 48, .y = 32, .w = 16, .h = 16 }, local_cmp.worst_tile_diff_rect);
    try std.testing.expectEqual(Rect{ .x = 48, .y = 32, .w = 16, .h = 16 }, local_cmp.worst_tile_ssim_rect);
    try std.testing.expect(local_cmp.max_tile_diff > 50.0);

    // 3. Sudden temporal SSIM drop (flash/corruption across majority of frame)
    mut_b.fillRect(.{ .x = 0, .y = 0, .w = w, .h = h }, .{ 240, 240, 240, 255 });
    const spike = try vqa.compareFrames(fa, fb, .{ .ssim_spike_threshold = 0.85 }, null);
    try std.testing.expect(!spike.is_frozen);
    try std.testing.expect(spike.temporal_spike);
    try std.testing.expect(spike.global_ssim < 0.85);
    try std.testing.expect(spike.psnr_db < 20.0);
}

test "SoA-to-pixel projection oracle passes 16 entities and catches missing entity or clipped HUD" {
    const gpa = std.testing.allocator;
    const w: u32 = 320;
    const h: u32 = 240;
    const bg: Rgba8 = .{ 18, 64, 128, 255 };

    const buf = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(buf);
    const canvas = MutFrameView.init(w, h, buf);
    canvas.fill(bg);

    var entities: [16]vqa.SoaEntityRect = undefined;
    for (0..16) |i| {
        const col: u32 = @intCast(i % 4);
        const row: u32 = @intCast(i / 4);
        const r: Rect = .{ .x = 20 + col * 72, .y = 18 + row * 52, .w = 32, .h = 24 };
        entities[i] = .{ .entity_id = @intCast(100 + i), .rect = r, .bg_rgba = bg, .bg_tolerance = 10, .min_coverage_pct = 25.0 };
        canvas.fillRect(.{ .x = r.x + 4, .y = r.y + 4, .w = 24, .h = 16 }, .{ 235, 220, 200, 255 });
    }

    var checks: [16]vqa.SoaEntityCheck = undefined;
    const ok_rep = vqa.verifySoaProjection(canvas.asConst(), &entities, &checks);
    try std.testing.expect(ok_rep.all_passed);
    try std.testing.expectEqual(@as(u32, 16), ok_rep.passed_entities);
    try std.testing.expectEqual(@as(u32, 0), ok_rep.failed_entities);

    // Fault injection 1: detach/erase entity #7 (entity_id = 107)
    canvas.fillRect(entities[7].rect, bg);
    const miss_rep = vqa.verifySoaProjection(canvas.asConst(), &entities, &checks);
    try std.testing.expect(!miss_rep.all_passed);
    try std.testing.expectEqual(@as(u32, 1), miss_rep.failed_entities);
    try std.testing.expectEqual(@as(?u32, 107), miss_rep.first_failed_entity_id);
    try std.testing.expect(!checks[7].passed);
    try std.testing.expectEqual(@as(u32, 0), checks[7].non_bg_pixels);

    // Restore entity #7 and fault-inject a clipped HUD rect extending past frame width
    canvas.fillRect(.{ .x = entities[7].rect.x + 4, .y = entities[7].rect.y + 4, .w = 24, .h = 16 }, .{ 235, 220, 200, 255 });
    var hud_entities: [17]vqa.SoaEntityRect = undefined;
    @memcpy(hud_entities[0..16], &entities);
    hud_entities[16] = .{ .entity_id = 999, .rect = .{ .x = 290, .y = 8, .w = 48, .h = 20 }, .bg_rgba = bg, .bg_tolerance = 10, .min_coverage_pct = 20.0 };
    canvas.fillRect(.{ .x = 290, .y = 8, .w = 30, .h = 20 }, .{ 255, 200, 40, 255 });

    var hud_checks: [17]vqa.SoaEntityCheck = undefined;
    const clip_rep = vqa.verifySoaProjection(canvas.asConst(), &hud_entities, &hud_checks);
    try std.testing.expect(!clip_rep.all_passed);
    try std.testing.expectEqual(@as(?u32, 999), clip_rep.first_failed_entity_id);
    try std.testing.expect(hud_checks[16].clipped_offscreen);
    try std.testing.expect(!hud_checks[16].passed);
}

test "RefGlitch pair scorer separates dynamic ocean/sail motion from HUD regressions" {
    const gpa = std.testing.allocator;
    const w: u32 = 160;
    const h: u32 = 120;

    const ref_buf = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(ref_buf);
    const test_buf = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(test_buf);

    const ref_c = fillOceanGradient(ref_buf, w, h);
    const hud_rect: Rect = .{ .x = 12, .y = 12, .w = 40, .h = 18 };
    const ocean_rect: Rect = .{ .x = 0, .y = 40, .w = 160, .h = 80 };
    const sail_rect: Rect = .{ .x = 64, .y = 20, .w = 24, .h = 36 };
    ref_c.fillRect(hud_rect, .{ 250, 250, 255, 255 });
    ref_c.fillRect(sail_rect, .{ 240, 240, 235, 255 });
    @memcpy(test_buf, ref_buf);

    const test_c = MutFrameView.init(w, h, test_buf);
    // Intentional animation inside dynamic regions (ocean waves + luffing sail)
    test_c.fillRect(.{ .x = 10, .y = 60, .w = 120, .h = 40 }, .{ 40, 130, 190, 255 });
    test_c.fillRect(sail_rect, .{ 210, 215, 225, 255 });

    const masks = [_]vqa.MaskedRegion{
        .{ .entity_id = 1, .rect = hud_rect, .role = .static_critical, .max_allowed_diff = 3.0 },
        .{ .entity_id = 2, .rect = ocean_rect, .role = .dynamic_allowed },
        .{ .entity_id = 3, .rect = sail_rect, .role = .dynamic_allowed },
    };

    const clean_score = try vqa.scoreRefPair(ref_c.asConst(), test_c.asConst(), &masks, .{});
    try std.testing.expect(clean_score.passed);
    try std.testing.expect(clean_score.dynamic_mean_abs_diff > 10.0);
    try std.testing.expectEqual(@as(u32, 0), clean_score.static_regression_count);

    // Now inject an unintended HUD glitch inside static_critical region
    test_c.fillRect(.{ .x = 16, .y = 14, .w = 20, .h = 12 }, .{ 220, 20, 20, 255 });
    const bad_score = try vqa.scoreRefPair(ref_c.asConst(), test_c.asConst(), &masks, .{});
    try std.testing.expect(!bad_score.passed);
    try std.testing.expectEqual(@as(u32, 1), bad_score.static_regression_count);
    try std.testing.expectEqual(@as(?u32, 1), bad_score.first_regressed_entity_id);
}

test "30-frame moving boat contact sheet compacts >85% pixels with valid PNGs and deterministic JSON" {
    const gpa = std.testing.allocator;
    const w: u32 = 320;
    const h: u32 = 180;
    const frame_count: u32 = 30;
    const frame_bytes: usize = w * h * 4;

    const frames_mem = try gpa.alloc(u8, frame_bytes * frame_count);
    defer gpa.free(frames_mem);

    var crop_inputs: std.ArrayList(vqa.ContactCropInput) = .empty;
    defer crop_inputs.deinit(gpa);
    var soa_deltas: std.ArrayList(vqa.SoaDeltaEntry) = .empty;
    defer soa_deltas.deinit(gpa);

    var flags: vqa.Tier0SummaryFlags = .{};
    const hud_rect: Rect = .{ .x = 8, .y = 8, .w = 64, .h = 16 };
    const boat_entity_id: u32 = 42;
    const hud_entity_id: u32 = 7;

    var prev_boat_x: i32 = 24;
    for (0..frame_count) |fi_usize| {
        const fi: u32 = @intCast(fi_usize);
        const slice = frames_mem[fi_usize * frame_bytes ..][0..frame_bytes];
        const canvas = fillOceanGradient(slice, w, h);
        canvas.fillRect(hud_rect, .{ 240, 244, 248, 255 });

        const bx: u32 = 24 + fi * 6;
        const by: u32 = 96;
        const boat_rect: Rect = .{ .x = bx, .y = by, .w = 28, .h = 16 };
        // Draw hull + sail
        canvas.fillRect(boat_rect, .{ 215, 70, 40, 255 });
        canvas.fillRect(.{ .x = bx + 8, .y = by - 14, .w = 10, .h = 14 }, .{ 248, 248, 240, 255 });

        const health = vqa.checkFramebufferHealth(canvas.asConst(), .{});
        if (health.is_all_black) flags.all_black_frames += 1;
        if (health.is_all_white) flags.all_white_frames += 1;
        if (health.is_flat_color) flags.flat_frames += 1;
        try std.testing.expect(health.is_healthy);

        const full_boat_rect: Rect = .{ .x = bx, .y = by - 14, .w = 28, .h = 30 };
        const entities = [_]vqa.SoaEntityRect{
            .{ .entity_id = boat_entity_id, .rect = full_boat_rect, .bg_rgba = .{ 20, 74, 134, 255 }, .bg_tolerance = 25, .min_coverage_pct = 30.0 },
            .{ .entity_id = hud_entity_id, .rect = hud_rect, .bg_rgba = .{ 125, 165, 230, 255 }, .bg_tolerance = 25, .min_coverage_pct = 80.0 },
        };
        const soa_rep = vqa.verifySoaProjection(canvas.asConst(), &entities, null);
        flags.soa_failures += soa_rep.failed_entities;
        try std.testing.expect(soa_rep.all_passed);

        if (fi > 0) {
            const prev_slice = frames_mem[(fi_usize - 1) * frame_bytes ..][0..frame_bytes];
            const prev_view = FrameView.init(w, h, prev_slice);
            const curr_view = canvas.asConst();

            const cmp = try vqa.compareFrames(prev_view, curr_view, .{}, null);
            if (cmp.is_frozen) flags.frozen_frames += 1;
            if (cmp.temporal_spike) flags.temporal_spikes += 1;
            try std.testing.expect(!cmp.is_frozen);
            try std.testing.expect(!cmp.temporal_spike);

            const dirty = try vqa.extractDirtyRects(gpa, prev_view, curr_view, &entities, .{ .tile_diff_threshold = 2.0, .max_rects = 8 });
            defer gpa.free(dirty);
            try std.testing.expect(dirty.len >= 1);
            try std.testing.expect(std.mem.indexOfScalar(u32, dirty[0].entitySlice(), boat_entity_id) != null);

            for (dirty) |dr| try crop_inputs.append(gpa, .{ .frame_index = fi, .frame = curr_view, .dirty = dr });
            try soa_deltas.append(gpa, .{ .frame_index = fi, .entity_id = boat_entity_id, .dx = @as(i32, @intCast(bx)) - prev_boat_x, .dy = 0, .rect = full_boat_rect });
            prev_boat_x = @intCast(bx);
        }
    }

    var sheet = try vqa.buildContactSheet(gpa, crop_inputs.items, 384, .{ 0, 220, 255, 255 });
    defer sheet.deinit(gpa);

    const manifest_in: vqa.ManifestInput = .{
        .frames_in = frame_count,
        .i_frames = 1,
        .frame_width = w,
        .frame_height = h,
        .sheet_width = sheet.width,
        .sheet_height = sheet.height,
        .tier0_flags = flags,
        .soa_deltas = soa_deltas.items,
        .crops = sheet.crops,
    };
    const reduction_pct = vqa.computePixelReductionPct(manifest_in);
    try std.testing.expect(reduction_pct > 85.0);

    const iframe_view = FrameView.init(w, h, frames_mem[0..frame_bytes]);
    const last_view = FrameView.init(w, h, frames_mem[(frame_count - 1) * frame_bytes ..][0..frame_bytes]);
    var heatmap = try vqa.buildDiffHeatmap(gpa, iframe_view, last_view, 4);
    defer heatmap.deinit(gpa);

    const iframe_png = try vqa.encodeRgba8(gpa, iframe_view);
    defer gpa.free(iframe_png);
    const sheet_png = try vqa.encodeRgba8(gpa, sheet.view());
    defer gpa.free(sheet_png);
    const heat_png = try vqa.encodeRgba8(gpa, heatmap.view());
    defer gpa.free(heat_png);

    try std.testing.expectEqualSlices(u8, &vqa.PNG_SIGNATURE, iframe_png[0..8]);
    const iframe_info = try vqa.verifyPngBytes(iframe_png);
    try std.testing.expect(iframe_info.width == w and iframe_info.height == h);
    const sheet_info = try vqa.verifyPngBytes(sheet_png);
    try std.testing.expect(sheet_info.width == sheet.width and sheet_info.height == sheet.height);
    try std.testing.expectEqual(w, (try vqa.verifyPngBytes(heat_png)).width);

    const json_a = try vqa.buildManifestJson(gpa, manifest_in);
    defer gpa.free(json_a);
    const json_b = try vqa.buildManifestJson(gpa, manifest_in);
    defer gpa.free(json_b);
    try std.testing.expectEqualStrings(json_a, json_b);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_a, .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expectEqual(@as(i64, frame_count), obj.get("frames_in").?.integer);
    try std.testing.expectEqual(@as(i64, 1), obj.get("i_frames").?.integer);
    try std.testing.expect(obj.get("dirty_crops").?.integer >= 29);
    try std.testing.expect(obj.get("pixel_reduction_pct").?.float > 85.0);
    try std.testing.expect(obj.get("tier0_flags") != null);
    try std.testing.expectEqual(@as(usize, 29), obj.get("soa_deltas").?.array.items.len);
    try std.testing.expectEqual(sheet.crops.len, obj.get("crops").?.array.items.len);

    if (builtin.mode == .ReleaseFast) {
        std.debug.print("\n[hull-vqa compaction] 30 frames ({d}x{d}) -> 1 I-frame + {d}x{d} sheet ({d} crops): {d:.2}% pixel reduction\n", .{ w, h, sheet.width, sheet.height, sheet.crops.len, reduction_pct });
    }
}

test "1280x720 RGBA8 Tier-0 health + tiled SSIM + SoA projection benchmark (< 1 ms in ReleaseFast)" {
    const gpa = std.testing.allocator;
    const w: u32 = 1280;
    const h: u32 = 720;
    const n_bytes: usize = w * h * 4;

    const buf_a = try gpa.alloc(u8, n_bytes);
    defer gpa.free(buf_a);
    const buf_b = try gpa.alloc(u8, n_bytes);
    defer gpa.free(buf_b);

    const canvas_a = fillOceanGradient(buf_a, w, h);
    var entities: [16]vqa.SoaEntityRect = undefined;
    for (0..16) |i| {
        const col: u32 = @intCast(i % 4);
        const row: u32 = @intCast(i / 4);
        const r: Rect = .{ .x = 80 + col * 280, .y = 100 + row * 140, .w = 48, .h = 36 };
        entities[i] = .{ .entity_id = @intCast(i + 1), .rect = r, .bg_rgba = .{ 20, 74, 134, 255 }, .bg_tolerance = 30, .min_coverage_pct = 20.0 };
        canvas_a.fillRect(.{ .x = r.x + 6, .y = r.y + 6, .w = 36, .h = 24 }, .{ 240, 210, 180, 255 });
    }
    @memcpy(buf_b, buf_a);
    const canvas_b = MutFrameView.init(w, h, buf_b);
    canvas_b.fillRect(.{ .x = 600, .y = 320, .w = 64, .h = 48 }, .{ 220, 80, 50, 255 });

    const fa = canvas_a.asConst();
    const fb = canvas_b.asConst();

    // Warmup
    _ = vqa.checkFramebufferHealth(fb, .{});
    _ = try vqa.compareFrames(fa, fb, .{}, null);
    _ = vqa.verifySoaProjection(fb, &entities, null);

    const iters: usize = if (builtin.mode == .ReleaseFast) 25 else 2;
    var samples_us: [25]f64 = undefined;
    var sum_health_us: f64 = 0.0;
    var sum_cmp_us: f64 = 0.0;
    var sum_soa_us: f64 = 0.0;

    for (0..iters) |k| {
        const t0 = std.Io.Clock.now(.awake, std.testing.io);
        const h_rep = vqa.checkFramebufferHealth(fb, .{});
        std.mem.doNotOptimizeAway(&h_rep);
        const t1 = std.Io.Clock.now(.awake, std.testing.io);
        const c_rep = try vqa.compareFrames(fa, fb, .{}, null);
        std.mem.doNotOptimizeAway(&c_rep);
        const t2 = std.Io.Clock.now(.awake, std.testing.io);
        const s_rep = vqa.verifySoaProjection(fb, &entities, null);
        std.mem.doNotOptimizeAway(&s_rep);
        const t3 = std.Io.Clock.now(.awake, std.testing.io);

        const h_us = @as(f64, @floatFromInt(t0.durationTo(t1).nanoseconds)) / 1_000.0;
        const c_us = @as(f64, @floatFromInt(t1.durationTo(t2).nanoseconds)) / 1_000.0;
        const s_us = @as(f64, @floatFromInt(t2.durationTo(t3).nanoseconds)) / 1_000.0;
        sum_health_us += h_us;
        sum_cmp_us += c_us;
        sum_soa_us += s_us;
        samples_us[k] = h_us + c_us + s_us;
    }

    const slice = samples_us[0..iters];
    std.mem.sort(f64, slice, {}, std.sort.asc(f64));
    const median_us = slice[iters / 2];
    const f_iters: f64 = @floatFromInt(iters);
    const mean_us = (sum_health_us + sum_cmp_us + sum_soa_us) / f_iters;

    if (builtin.mode == .ReleaseFast) {
        std.debug.print(
            "[hull-vqa bench 1280x720 ReleaseFast] median = {d:.1} us/frame, mean = {d:.1} us/frame (health={d:.1} us, ssim={d:.1} us, soa={d:.1} us; {d} iters)\n",
            .{ median_us, mean_us, sum_health_us / f_iters, sum_cmp_us / f_iters, sum_soa_us / f_iters, iters },
        );
        try std.testing.expect(median_us < 1000.0);
    }
}
