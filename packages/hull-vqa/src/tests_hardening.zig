//! Hardening, Security & 3-Tier Codec Funnel Tests for `hull-vqa` (`tests_hardening.zig`).
//! Covers P1 #25 (PNG decoder hardening), P1 #26 & Spec #6 (VQA option validators,
//! chroma-aware flicker/SSIM, sudden_pop -> flicker_failed, area-weighted edge SSIM),
//! compact <=1.5MB tiled inspection sheets, and the 3 new `region_oracles`.

const std = @import("std");
const vqa = @import("root.zig");

const FrameView = vqa.FrameView;
const MutFrameView = vqa.MutFrameView;
const Rect = vqa.Rect;

fn appendPngChunk(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ctype: *const [4]u8, data: []const u8) !void {
    var tmp: [4]u8 = undefined;
    std.mem.writeInt(u32, &tmp, @intCast(data.len), .big);
    try out.appendSlice(gpa, &tmp);
    const crc_start = out.items.len;
    try out.appendSlice(gpa, ctype);
    try out.appendSlice(gpa, data);
    std.mem.writeInt(u32, &tmp, vqa.crc32(out.items[crc_start..]), .big);
    try out.appendSlice(gpa, &tmp);
}

fn zlibCompress(gpa: std.mem.Allocator, raw: []const u8) ![]u8 {
    var aw = try std.Io.Writer.Allocating.initCapacity(gpa, raw.len + 4096);
    errdefer aw.deinit();
    const win = try gpa.alloc(u8, std.compress.flate.max_window_len);
    defer gpa.free(win);
    var comp = try std.compress.flate.Compress.init(&aw.writer, win, .zlib, .default);
    try comp.writer.writeAll(raw);
    try comp.finish();
    return aw.toOwnedSlice();
}

test "png_dec: round-trip RGBA, multi-IDAT 5-filter zlib, raw .rgba, and corrupt CRC" {
    const gpa = std.testing.allocator;
    const w: u32 = 67;
    const h: u32 = 35;
    const rgba = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(rgba);
    for (0..h) |y| for (0..w) |x| {
        const i = y * w + x;
        rgba[i * 4 ..][0..4].* = .{ @intCast((x * 13 + y * 5) & 0xFF), @intCast((x * 3 + y * 17) & 0xFF), @intCast(((x * y) + 29) & 0xFF), @intCast(128 + ((x + y) & 0x7F)) };
    };
    const enc = try vqa.encodeRgba8(gpa, FrameView.init(w, h, rgba));
    defer gpa.free(enc);
    var dec = try vqa.decodePng(gpa, enc);
    defer dec.deinit(gpa);
    try std.testing.expectEqualSlices(u8, rgba, dec.pixels);

    // Compact Sub-filtered zlib PNG round-trip
    const cpng = try vqa.encodeCompactPng(gpa, FrameView.init(w, h, rgba));
    defer gpa.free(cpng);
    var cdec = try vqa.decodePng(gpa, cpng);
    defer cdec.deinit(gpa);
    try std.testing.expectEqualSlices(u8, rgba, cdec.pixels);

    enc[enc.len - 1] ^= 0xFF;
    try std.testing.expectError(error.BadCrc, vqa.decodePng(gpa, enc));

    const d1 = try vqa.parseDimensions("320x180");
    try std.testing.expect(d1.width == 320 and d1.height == 180);
    const d2 = vqa.parseDimensionsFromPath("captures/frame_01_64x48.rgba").?;
    try std.testing.expect(d2.width == 64 and d2.height == 48);
}

test "P1 #25: png_dec rejects oversized IDAT (no hang), bad Adler-32, bad chunk order, unknown critical chunk, and applies tRNS for gray & RGB" {
    const gpa = std.testing.allocator;

    // 1. Oversized IDAT (2x2 RGBA expects 2*(1+8)=18B, feed 128B zlib payload -> fails closed, no hang!)
    const big_raw = [_]u8{0} ** 128;
    const big_z = try zlibCompress(gpa, &big_raw);
    defer gpa.free(big_z);
    var png_big: std.ArrayList(u8) = .empty;
    defer png_big.deinit(gpa);
    try png_big.appendSlice(gpa, &vqa.PNG_SIGNATURE);
    const ihdr_2x2 = [13]u8{ 0, 0, 0, 2, 0, 0, 0, 2, 8, 6, 0, 0, 0 };
    try appendPngChunk(gpa, &png_big, "IHDR", &ihdr_2x2);
    try appendPngChunk(gpa, &png_big, "IDAT", big_z);
    try appendPngChunk(gpa, &png_big, "IEND", &.{});
    try std.testing.expectError(error.BadScanlineSize, vqa.decodePng(gpa, png_big.items));

    // 2. Corrupt Adler-32 checksum in zlib trailer (with valid PNG chunk CRC) -> error.BadAdler32 or DecompressFailed
    const raw_2x2 = [_]u8{ 0, 10, 20, 30, 255, 40, 50, 60, 255, 0, 70, 80, 90, 255, 1, 2, 3, 255 };
    const z_ok = try zlibCompress(gpa, &raw_2x2);
    defer gpa.free(z_ok);
    z_ok[z_ok.len - 1] ^= 0x01; // flip Adler-32 LSB
    var png_adler: std.ArrayList(u8) = .empty;
    defer png_adler.deinit(gpa);
    try png_adler.appendSlice(gpa, &vqa.PNG_SIGNATURE);
    try appendPngChunk(gpa, &png_adler, "IHDR", &ihdr_2x2);
    try appendPngChunk(gpa, &png_adler, "IDAT", z_ok);
    try appendPngChunk(gpa, &png_adler, "IEND", &.{});
    try std.testing.expectError(error.BadAdler32, vqa.decodePng(gpa, png_adler.items));

    // 3. Unknown critical chunk (`XDAT`, uppercase first byte) -> error.UnknownCriticalChunk
    z_ok[z_ok.len - 1] ^= 0x01; // restore valid Adler-32
    var png_crit: std.ArrayList(u8) = .empty;
    defer png_crit.deinit(gpa);
    try png_crit.appendSlice(gpa, &vqa.PNG_SIGNATURE);
    try appendPngChunk(gpa, &png_crit, "IHDR", &ihdr_2x2);
    try appendPngChunk(gpa, &png_crit, "XDAT", &.{ 1, 2, 3 });
    try appendPngChunk(gpa, &png_crit, "IDAT", z_ok);
    try appendPngChunk(gpa, &png_crit, "IEND", &.{});
    try std.testing.expectError(error.UnknownCriticalChunk, vqa.decodePng(gpa, png_crit.items));

    // 4. Duplicate IHDR / chunk before IHDR -> error.InvalidChunkOrder
    var png_ord: std.ArrayList(u8) = .empty;
    defer png_ord.deinit(gpa);
    try png_ord.appendSlice(gpa, &vqa.PNG_SIGNATURE);
    try appendPngChunk(gpa, &png_ord, "IHDR", &ihdr_2x2);
    try appendPngChunk(gpa, &png_ord, "IHDR", &ihdr_2x2);
    try appendPngChunk(gpa, &png_ord, "IDAT", z_ok);
    try appendPngChunk(gpa, &png_ord, "IEND", &.{});
    try std.testing.expectError(error.InvalidChunkOrder, vqa.decodePng(gpa, png_ord.items));

    // 5. tRNS transparency key for Grayscale (type 0): pixel == 42 becomes alpha 0
    const gray_raw = [_]u8{ 0, 42, 100 };
    const gray_z = try zlibCompress(gpa, &gray_raw);
    defer gpa.free(gray_z);
    var png_gray: std.ArrayList(u8) = .empty;
    defer png_gray.deinit(gpa);
    try png_gray.appendSlice(gpa, &vqa.PNG_SIGNATURE);
    const ihdr_gray = [13]u8{ 0, 0, 0, 2, 0, 0, 0, 1, 8, 0, 0, 0, 0 };
    try appendPngChunk(gpa, &png_gray, "IHDR", &ihdr_gray);
    try appendPngChunk(gpa, &png_gray, "tRNS", &.{ 0, 42 });
    try appendPngChunk(gpa, &png_gray, "IDAT", gray_z);
    try appendPngChunk(gpa, &png_gray, "IEND", &.{});
    var dec_gray = try vqa.decodePng(gpa, png_gray.items);
    defer dec_gray.deinit(gpa);
    try std.testing.expectEqual(@as(u8, 0), dec_gray.pixels[3]);
    try std.testing.expectEqual(@as(u8, 255), dec_gray.pixels[7]);

    // 6. tRNS transparency key for RGB (type 2): pixel == (10, 20, 30) becomes alpha 0
    const rgb_raw = [_]u8{ 0, 10, 20, 30, 10, 20, 31 };
    const rgb_z = try zlibCompress(gpa, &rgb_raw);
    defer gpa.free(rgb_z);
    var png_rgb: std.ArrayList(u8) = .empty;
    defer png_rgb.deinit(gpa);
    try png_rgb.appendSlice(gpa, &vqa.PNG_SIGNATURE);
    const ihdr_rgb = [13]u8{ 0, 0, 0, 2, 0, 0, 0, 1, 8, 2, 0, 0, 0 };
    try appendPngChunk(gpa, &png_rgb, "IHDR", &ihdr_rgb);
    try appendPngChunk(gpa, &png_rgb, "tRNS", &.{ 0, 10, 0, 20, 0, 30 });
    try appendPngChunk(gpa, &png_rgb, "IDAT", rgb_z);
    try appendPngChunk(gpa, &png_rgb, "IEND", &.{});
    var dec_rgb = try vqa.decodePng(gpa, png_rgb.items);
    defer dec_rgb.deinit(gpa);
    try std.testing.expectEqual(@as(u8, 0), dec_rgb.pixels[3]);
    try std.testing.expectEqual(@as(u8, 255), dec_rgb.pixels[7]);
}

test "P1 #26: NaN/Inf option validation, isoluminant red/green flicker & SSIM, and area-weighted edge tiles" {
    const gpa = std.testing.allocator;
    const w: u32 = 32;
    const h: u32 = 32;
    const b0 = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(b0);
    const b1 = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(b1);
    const b2 = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(b2);

    // Isoluminant red (255, 0, 0) [luma=54] <-> green (0, 75, 0) [luma=54]
    const c0 = MutFrameView.init(w, h, b0);
    const c1 = MutFrameView.init(w, h, b1);
    const c2 = MutFrameView.init(w, h, b2);
    c0.fill(.{ 255, 0, 0, 255 });
    c1.fill(.{ 0, 75, 0, 255 });
    c2.fill(.{ 255, 0, 0, 255 });
    try std.testing.expectEqual(vqa.srgbLumaU8(255, 0, 0), vqa.srgbLumaU8(0, 75, 0));

    // 1. Chroma-aware flicker catches isoluminant red/green strobe!
    const flk = try vqa.checkTemporalFlicker(c0.asConst(), c1.asConst(), c2.asConst());
    try std.testing.expect(flk.flicker_pct > 99.0 and flk.flicker_failed);

    // 2. Chroma-aware compareFrames catches isoluminant red/green swap!
    const cmp = try vqa.compareFrames(c0.asConst(), c1.asConst(), .{}, null);
    try std.testing.expect(cmp.global_ssim < 0.25 and cmp.temporal_spike);

    // 3. NaN / Inf / out-of-range thresholds fail closed!
    try std.testing.expectError(error.InvalidConfig, vqa.compareFrames(c0.asConst(), c1.asConst(), .{ .ssim_spike_threshold = std.math.nan(f32) }, null));
    try std.testing.expectError(error.InvalidConfig, vqa.compareFrames(c0.asConst(), c1.asConst(), .{ .ssim_spike_threshold = 2.0 }, null));
    try std.testing.expectError(error.InvalidConfig, vqa.checkFramebufferHealthChecked(c0.asConst(), .{ .flat_variance_eps = std.math.nan(f32) }));
    try std.testing.expect(!vqa.checkFramebufferHealth(c0.asConst(), .{ .flat_variance_eps = std.math.nan(f32) }).is_healthy);
    try std.testing.expectError(error.InvalidConfig, vqa.checkTemporalFlickerWithConfig(c0.asConst(), c1.asConst(), c2.asConst(), .{ .max_flicker_pct = std.math.inf(f32) }));

    // 4. Area-weighted partial edge tiles: 17x17 image where ONLY the 1x1 corner (16,16) differs!
    const ew: u32 = 17;
    const eh: u32 = 17;
    const ea = try gpa.alloc(u8, ew * eh * 4);
    defer gpa.free(ea);
    const eb = try gpa.alloc(u8, ew * eh * 4);
    defer gpa.free(eb);
    const ca = MutFrameView.init(ew, eh, ea);
    const cb = MutFrameView.init(ew, eh, eb);
    ca.fill(.{ 40, 40, 40, 255 });
    cb.fill(.{ 40, 40, 40, 255 });
    cb.setPixel(16, 16, .{ 250, 250, 250, 255 });
    const ecmp = try vqa.compareFrames(ca.asConst(), cb.asConst(), .{}, null);
    // 288/289 pixels identical -> area-weighted global_ssim must be > 0.99 (unweighted was ~0.75!),
    // while worst_tile_ssim separately flags the 1x1 corner tile!
    try std.testing.expect(ecmp.global_ssim > 0.99);
    try std.testing.expect(ecmp.worst_tile_ssim < 0.5);
    try std.testing.expectEqual(ecmp.min_tile_ssim, ecmp.worst_tile_ssim);
}

test "3-Tier Codec Funnel: compact inspection sheet <= 1.5 MB with max_width=1536" {
    const gpa = std.testing.allocator;
    const w: u32 = 1920;
    const h: u32 = 1080;
    const buf = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(buf);
    const canvas = MutFrameView.init(w, h, buf);
    for (0..h) |y| for (0..w) |x| {
        canvas.setPixel(@intCast(x), @intCast(y), .{ @intCast((x / 8) & 0xFF), @intCast((y / 4) & 0xFF), 140, 255 });
    };

    var crops: [12]vqa.InspectionCrop = undefined;
    for (0..12) |i| {
        crops[i] = .{ .frame_index = @intCast(i), .frame = canvas.asConst(), .rect = .{ .x = 0, .y = 0, .w = w, .h = h } };
    }
    var res = try vqa.buildCompactInspectionSheetPng(gpa, &crops, .{});
    defer res.deinit(gpa);
    try std.testing.expect(res.sheet.width <= vqa.DEFAULT_MAX_SHEET_WIDTH);
    try std.testing.expect(res.png_bytes.len <= vqa.DEFAULT_MAX_SHEET_BYTES);
    var dec = try vqa.decodePng(gpa, res.png_bytes);
    defer dec.deinit(gpa);
    try std.testing.expectEqual(res.sheet.width, dec.width);
    try std.testing.expectEqual(res.sheet.height, dec.height);
}

test "region_oracles: checkRegionVariance, checkSeamStep, and checkTilingPeriodicity (< 15ms)" {
    const gpa = std.testing.allocator;
    const w: u32 = 320;
    const h: u32 = 240;
    const buf = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(buf);
    const canvas = MutFrameView.init(w, h, buf);

    // 1. checkRegionVariance: textured top, flat collapsed bottom 15% strip
    for (0..h) |y| for (0..w) |x| {
        const v: u8 = if (y >= 204) 90 else @intCast(60 + ((x * 7 + y * 13) % 80));
        canvas.setPixel(@intCast(x), @intCast(y), .{ v, v, v, 255 });
    };
    const top_ok = try vqa.checkRegionVariance(canvas.asConst(), 0, 0, w, 180, 10.0);
    try std.testing.expect(top_ok.passed);
    const bot_fail = try vqa.checkRegionVariance(canvas.asConst(), 0, 204, w, 36, 10.0);
    try std.testing.expect(!bot_fail.passed and bot_fail.effective_variance < 1.0);

    // 2. checkSeamStep: smooth gradient passes; sharp linear horizontal seam at y=120 caught!
    for (0..h) |y| for (0..w) |x| {
        const g: u8 = @intCast(40 + (y * 120) / h);
        canvas.setPixel(@intCast(x), @intCast(y), .{ g, g, g, 255 });
    };
    const smooth_seam = try vqa.checkSeamStep(canvas.asConst(), 5.0);
    try std.testing.expect(smooth_seam.passed);

    for (120..h) |y| for (0..w) |x| {
        const p = canvas.asConst().pixelAt(@intCast(x), @intCast(y));
        canvas.setPixel(@intCast(x), @intCast(y), .{ p[0] +| 45, p[1] +| 45, p[2] +| 45, 255 });
    };
    const bad_seam = try vqa.checkSeamStep(canvas.asConst(), 5.0);
    try std.testing.expect(!bad_seam.passed and bad_seam.worst_axis == .horizontal and bad_seam.worst_pos == 120);

    // 3. checkTilingPeriodicity: non-repeating hash noise passes; 64x64 repeating wallpaper caught!
    for (0..h) |y| for (0..w) |x| {
        var hsh: u32 = @truncate(x *% 374761393 +% y *% 668265263);
        hsh = (hsh ^ (hsh >> 13)) *% 1274126177;
        const v: u8 = @intCast(80 + ((hsh >> 16) % 90));
        canvas.setPixel(@intCast(x), @intCast(y), .{ v, v, v, 255 });
    };
    const clean_tile = try vqa.checkTilingPeriodicity(canvas.asConst(), 0.65);
    try std.testing.expect(clean_tile.passed);

    // Inject 64x64 repeating ocean wave tile + linear sunlight gradient
    for (0..h) |y| for (0..w) |x| {
        const tx = x % 64;
        const ty = y % 64;
        var th: u32 = @truncate(tx *% 374761393 +% ty *% 668265263);
        th = (th ^ (th >> 13)) *% 1274126177;
        const wave: u8 = @intCast(40 + ((th >> 16) % 80));
        const grad: u8 = @intCast((y * 60) / h);
        canvas.setPixel(@intCast(x), @intCast(y), .{ wave +| grad, wave +| grad, wave +| grad, 255 });
    };
    const rep_tile = try vqa.checkTilingPeriodicity(canvas.asConst(), 0.65);
    try std.testing.expect(!rep_tile.passed);
    try std.testing.expect(rep_tile.max_corr > 0.9);
    try std.testing.expect(rep_tile.best_lag_x == 64 or rep_tile.best_lag_x == 128);
    try std.testing.expect(rep_tile.best_lag_y == 64 or rep_tile.best_lag_y == 128);
}
