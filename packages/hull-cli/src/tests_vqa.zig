//! End-to-End CLI Tests for `hull vqa` (`tests_vqa.zig`).
//! Covers animated moving-entity sequences with `--soa`, `--contact-sheet`, `--heatmap`,
//! raw `.rgba` fast path, and fail-closed negative tests (all-black, flat-color, frozen,
//! temporal spike, and missing/detached SoA entities).

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const vqa = @import("hull_vqa");
const cmd_vqa = @import("cmd_vqa.zig");

fn fillBackdrop(buf: []u8, w: u32, h: u32) vqa.MutFrameView {
    const view = vqa.MutFrameView.init(w, h, buf);
    for (0..h) |y_u| {
        const y: u32 = @intCast(y_u);
        for (0..w) |x_u| {
            const x: u32 = @intCast(x_u);
            const r: u8 = @intCast(18 + ((x * 20) / @max(w, 1)));
            const g: u8 = @intCast(46 + ((y * 45) / @max(h, 1)));
            const b: u8 = @intCast(96 + ((y * 55) / @max(h, 1)));
            view.setPixel(x, y, .{ r, g, b, 255 });
        }
    }
    return view;
}

fn writeFramePng(io: Io, gpa: std.mem.Allocator, path: []const u8, frame: vqa.FrameView) !void {
    const png = try vqa.encodeRgba8(gpa, frame);
    defer gpa.free(png);
    try sys.writeFile(io, path, png);
}

test "slab vqa: animated moving entity + --soa + --contact-sheet + --heatmap passes with >50% pixel reduction" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const dir = ".hull/test-vqa-pass";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const w: u32 = 320;
    const h: u32 = 180;
    const buf = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(buf);

    const f0 = dir ++ "/f0.png";
    const f1 = dir ++ "/f1.png";
    const f2 = dir ++ "/f2.png";
    const f3 = dir ++ "/f3.png";
    const paths = [_][]const u8{ f0, f1, f2, f3 };

    // Static HUD marker + moving entity across 4 frames (small localized delta -> >50% pixel reduction)
    for (paths, 0..) |p, fi| {
        const c = fillBackdrop(buf, w, h);
        c.fillRect(.{ .x = 12, .y = 12, .w = 48, .h = 20 }, .{ 240, 244, 250, 255 });
        const ex: u32 = 80 + @as(u32, @intCast(fi)) * 12;
        c.fillRect(.{ .x = ex, .y = 84, .w = 24, .h = 20 }, .{ 235, 72, 42, 255 });
        try writeFramePng(io, gpa, p, c.asConst());
    }

    const soa_path = dir ++ "/soa.json";
    try sys.writeFile(
        io,
        soa_path,
        \\[
        \\  {"id": 1, "x": 12, "y": 12, "w": 48, "h": 20, "bg": [22, 50, 100, 255], "tol": 18, "min_pct": 80.0},
        \\  {"id": 2, "frame": 0, "x": 80, "y": 84, "w": 24, "h": 20, "bg": [24, 68, 122, 255], "tol": 18, "min_pct": 50.0},
        \\  {"id": 2, "frame": 3, "x": 116, "y": 84, "w": 24, "h": 20, "bg": [24, 68, 122, 255], "tol": 18, "min_pct": 50.0}
        \\]
    );

    const sheet_path = dir ++ "/contact_sheet.png";
    const heatmap_path = dir ++ "/heatmap.png";

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const code = try cmd_vqa.runVqa(io, gpa, &.{
        "--json",
        "--expect-motion",
        "--min-ssim=0.85",
        "--soa=" ++ soa_path,
        "--contact-sheet=" ++ sheet_path,
        "--heatmap=" ++ heatmap_path,
        f0,
        f1,
        f2,
        f3,
    }, &aw.writer, null);
    try std.testing.expectEqual(@as(u8, 0), code);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expect(obj.get("ok").?.bool);
    try std.testing.expectEqual(@as(usize, 4), obj.get("frames").?.array.items.len);
    try std.testing.expectEqual(@as(usize, 4), obj.get("health").?.array.items.len);
    try std.testing.expectEqual(@as(usize, 3), obj.get("pairs").?.array.items.len);
    try std.testing.expectEqual(@as(usize, 0), obj.get("failures").?.array.items.len);
    try std.testing.expect(obj.get("elapsed_us").?.integer >= 0);

    const cs_obj = obj.get("contact_sheet").?.object;
    try std.testing.expect(cs_obj.get("dirty_crops").?.integer >= 3);
    try std.testing.expect(cs_obj.get("pixel_reduction_pct").?.float > 50.0);

    // Verify contact sheet and heatmap are real valid PNGs on disk
    const sheet_bytes = try sys.readFileAlloc(io, gpa, sheet_path);
    defer gpa.free(sheet_bytes);
    const sheet_info = try vqa.verifyPngBytes(sheet_bytes);
    try std.testing.expect(sheet_info.width > 0 and sheet_info.height > 0);
    var dec_sheet = try vqa.decodePng(gpa, sheet_bytes);
    defer dec_sheet.deinit(gpa);
    try std.testing.expectEqual(sheet_info.width, dec_sheet.width);

    const hm_bytes = try sys.readFileAlloc(io, gpa, heatmap_path);
    defer gpa.free(hm_bytes);
    const hm_info = try vqa.verifyPngBytes(hm_bytes);
    try std.testing.expectEqual(w, hm_info.width);
    try std.testing.expectEqual(h, hm_info.height);
}

test "slab vqa: fails closed on all-black and flat-color frames" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const dir = ".hull/test-vqa-black";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const w: u32 = 64;
    const h: u32 = 48;
    const buf = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(buf);

    const black_path = dir ++ "/black.png";
    const c = vqa.MutFrameView.init(w, h, buf);
    c.fill(.{ 0, 0, 0, 255 });
    try writeFramePng(io, gpa, black_path, c.asConst());

    var aw1: Io.Writer.Allocating = .init(gpa);
    defer aw1.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_vqa.runVqa(io, gpa, &.{ "--json", black_path }, &aw1.writer, null));
    var p1 = try std.json.parseFromSlice(std.json.Value, gpa, aw1.written(), .{});
    defer p1.deinit();
    try std.testing.expect(!p1.value.object.get("ok").?.bool);
    try std.testing.expect(p1.value.object.get("health").?.array.items[0].object.get("is_all_black").?.bool);
    try std.testing.expect(p1.value.object.get("failures").?.array.items.len >= 1);

    const flat_path = dir ++ "/flat.png";
    c.fill(.{ 90, 110, 130, 255 });
    try writeFramePng(io, gpa, flat_path, c.asConst());
    var aw2: Io.Writer.Allocating = .init(gpa);
    defer aw2.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_vqa.runVqa(io, gpa, &.{ "--json", flat_path }, &aw2.writer, null));
    var p2 = try std.json.parseFromSlice(std.json.Value, gpa, aw2.written(), .{});
    defer p2.deinit();
    try std.testing.expect(!p2.value.object.get("ok").?.bool);
    try std.testing.expect(p2.value.object.get("health").?.array.items[0].object.get("is_flat_color").?.bool);
}

test "slab vqa: fails closed on frozen frame with --expect-motion or --max-frozen-ssim, and on temporal spike" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const dir = ".hull/test-vqa-frozen";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const w: u32 = 96;
    const h: u32 = 64;
    const buf = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(buf);

    const f0 = dir ++ "/f0.png";
    const f1 = dir ++ "/f1.png";
    const c = fillBackdrop(buf, w, h);
    try writeFramePng(io, gpa, f0, c.asConst());
    try writeFramePng(io, gpa, f1, c.asConst());

    // Without --expect-motion, identical healthy frames exit 0
    var aw_ok: Io.Writer.Allocating = .init(gpa);
    defer aw_ok.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_vqa.runVqa(io, gpa, &.{ "--json", f0, f1 }, &aw_ok.writer, null));

    // With --expect-motion, frozen pair exits 1
    var aw_fr: Io.Writer.Allocating = .init(gpa);
    defer aw_fr.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_vqa.runVqa(io, gpa, &.{ "--json", "--expect-motion", f0, f1 }, &aw_fr.writer, null));
    var pfr = try std.json.parseFromSlice(std.json.Value, gpa, aw_fr.written(), .{});
    defer pfr.deinit();
    try std.testing.expect(!pfr.value.object.get("ok").?.bool);
    const pair0 = pfr.value.object.get("pairs").?.array.items[0].object;
    try std.testing.expect(pair0.get("is_frozen").?.bool);
    try std.testing.expect(pair0.get("frozen_failed").?.bool);

    // With --max-frozen-ssim=0.999, frozen pair exits 1
    var aw_mfs: Io.Writer.Allocating = .init(gpa);
    defer aw_mfs.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_vqa.runVqa(io, gpa, &.{ "--json", "--max-frozen-ssim=0.999", f0, f1 }, &aw_mfs.writer, null));

    // Temporal spike / shader explosion frame exits 1 under --min-ssim=0.85
    const f_boom = dir ++ "/boom.png";
    for (0..h) |y| {
        for (0..w) |x| {
            const bright: u8 = if (((x / 8) + (y / 8)) % 2 == 0) 245 else 15;
            c.setPixel(@intCast(x), @intCast(y), .{ bright, 255 - bright, 20, 255 });
        }
    }
    try writeFramePng(io, gpa, f_boom, c.asConst());
    var aw_sp: Io.Writer.Allocating = .init(gpa);
    defer aw_sp.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_vqa.runVqa(io, gpa, &.{ "--json", "--min-ssim=0.85", f0, f_boom }, &aw_sp.writer, null));
    var psp = try std.json.parseFromSlice(std.json.Value, gpa, aw_sp.written(), .{});
    defer psp.deinit();
    try std.testing.expect(psp.value.object.get("pairs").?.array.items[0].object.get("spike_failed").?.bool);
}

test "slab vqa: fails closed on missing/detached SoA entity and supports raw .rgba fast path" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const dir = ".hull/test-vqa-soa";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const w: u32 = 128;
    const h: u32 = 96;
    const buf = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(buf);
    const c = fillBackdrop(buf, w, h);
    // Only draw entity 1; entity 2 at (70, 50) is missing (only background pixels!)
    c.fillRect(.{ .x = 10, .y = 10, .w = 24, .h = 20 }, .{ 250, 220, 40, 255 });

    const frame_path = dir ++ "/scene.png";
    try writeFramePng(io, gpa, frame_path, c.asConst());

    const soa_path = dir ++ "/soa_missing.json";
    try sys.writeFile(
        io,
        soa_path,
        \\[
        \\  {"id": 1, "x": 10, "y": 10, "w": 24, "h": 20, "bg": [20, 50, 102, 255], "tol": 18, "min_pct": 50.0},
        \\  {"id": 2, "x": 70, "y": 50, "w": 24, "h": 20, "bg": [30, 74, 130, 255], "tol": 24, "min_pct": 5.0}
        \\]
    );

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_vqa.runVqa(io, gpa, &.{ "--json", "--soa=" ++ soa_path, frame_path }, &aw.writer, null));
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    try std.testing.expect(!parsed.value.object.get("ok").?.bool);
    const soa_arr = parsed.value.object.get("soa").?.array.items;
    try std.testing.expectEqual(@as(usize, 2), soa_arr.len);
    try std.testing.expect(soa_arr[0].object.get("passed").?.bool);
    try std.testing.expect(!soa_arr[1].object.get("passed").?.bool);

    // Raw .rgba fast path auto-parses dimensions from filename
    const raw_path = dir ++ "/frame0_128x96.rgba";
    try sys.writeFile(io, raw_path, buf);
    var aw_raw: Io.Writer.Allocating = .init(gpa);
    defer aw_raw.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_vqa.runVqa(io, gpa, &.{ "--json", raw_path }, &aw_raw.writer, null));
    var praw = try std.json.parseFromSlice(std.json.Value, gpa, aw_raw.written(), .{});
    defer praw.deinit();
    try std.testing.expect(praw.value.object.get("ok").?.bool);
}

fn fillShiftedWave(buf: []u8, w: u32, h: u32, shift: u32) vqa.MutFrameView {
    const view = vqa.MutFrameView.init(w, h, buf);
    for (0..h) |y_u| {
        const y: u32 = @intCast(y_u);
        for (0..w) |x_u| {
            const x: u32 = @intCast(x_u);
            const v: u8 = @intCast(40 + ((x + shift) * 110) / @max(w + 16, 1) + (y * 55) / @max(h, 1));
            view.setPixel(x, y, .{ v, v, v, 255 });
        }
    }
    return view;
}

test "slab vqa: temporal flicker & spatial aliasing pass smooth motion and fail closed on shimmer/checkerboard" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const dir = ".hull/test-vqa-artifacts";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const w: u32 = 128;
    const h: u32 = 96;
    const buf = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(buf);

    // 1. Smoothly translating gradient across 3 frames -> flicker_pct == 0.0, aliasing_pct == 0.0 (PASS)
    const s0 = dir ++ "/smooth0.png";
    const s1 = dir ++ "/smooth1.png";
    const s2 = dir ++ "/smooth2.png";
    try writeFramePng(io, gpa, s0, fillShiftedWave(buf, w, h, 0).asConst());
    try writeFramePng(io, gpa, s1, fillShiftedWave(buf, w, h, 3).asConst());
    try writeFramePng(io, gpa, s2, fillShiftedWave(buf, w, h, 6).asConst());

    var aw_ok: Io.Writer.Allocating = .init(gpa);
    defer aw_ok.deinit();
    const ok_code = try cmd_vqa.runVqa(io, gpa, &.{ "--json", "--max-flicker=1.0", "--max-aliasing=2.0", s0, s1, s2 }, &aw_ok.writer, null);
    try std.testing.expectEqual(@as(u8, 0), ok_code);
    var pok = try std.json.parseFromSlice(std.json.Value, gpa, aw_ok.written(), .{});
    defer pok.deinit();
    try std.testing.expect(pok.value.object.get("ok").?.bool);
    const flk_ok = pok.value.object.get("flicker").?.array.items;
    const ali_ok = pok.value.object.get("aliasing").?.array.items;
    try std.testing.expectEqual(@as(usize, 1), flk_ok.len);
    try std.testing.expectEqual(@as(usize, 3), ali_ok.len);
    try std.testing.expectEqual(@as(f64, 0.0), flk_ok[0].object.get("flicker_pct").?.float);
    try std.testing.expectEqual(@as(f64, 0.0), ali_ok[0].object.get("aliasing_pct").?.float);

    // 2. Injected +20 / -20 / +20 shimmer patch in tile (48, 32) -> exit 1 under --max-flicker=1.0
    const f0 = dir ++ "/shim0.png";
    const f1 = dir ++ "/shim1.png";
    const f2 = dir ++ "/shim2.png";
    const shim_vals = [_]u8{ 140, 100, 140 };
    const shim_paths = [_][]const u8{ f0, f1, f2 };
    for (shim_paths, 0..) |p, fi| {
        const c = fillShiftedWave(buf, w, h, @intCast(fi * 2));
        const sv = shim_vals[fi];
        c.fillRect(.{ .x = 48, .y = 32, .w = 16, .h = 16 }, .{ sv, sv, sv, 255 });
        try writeFramePng(io, gpa, p, c.asConst());
    }

    var aw_flk: Io.Writer.Allocating = .init(gpa);
    defer aw_flk.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_vqa.runVqa(io, gpa, &.{ "--json", "--max-flicker=1.0", f0, f1, f2 }, &aw_flk.writer, null));
    var pflk = try std.json.parseFromSlice(std.json.Value, gpa, aw_flk.written(), .{});
    defer pflk.deinit();
    try std.testing.expect(!pflk.value.object.get("ok").?.bool);
    const flk0 = pflk.value.object.get("flicker").?.array.items[0].object;
    try std.testing.expect(flk0.get("flicker_failed").?.bool);
    try std.testing.expect(flk0.get("flicker_pct").?.float > 2.0);
    try std.testing.expectEqual(@as(i64, 48), flk0.get("worst_tile_x").?.integer);
    try std.testing.expectEqual(@as(i64, 32), flk0.get("worst_tile_y").?.integer);

    // 3. Injected checkerboard/Nyquist noise patch in tile (64, 48) -> exit 1 under --max-aliasing=2.0
    const chk_path = dir ++ "/checker.png";
    const cc = fillShiftedWave(buf, w, h, 0);
    for (48..64) |y| {
        for (64..80) |x| {
            const v: u8 = if ((x + y) % 2 == 0) 210 else 50;
            cc.setPixel(@intCast(x), @intCast(y), .{ v, v, v, 255 });
        }
    }
    try writeFramePng(io, gpa, chk_path, cc.asConst());

    var aw_ali: Io.Writer.Allocating = .init(gpa);
    defer aw_ali.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_vqa.runVqa(io, gpa, &.{ "--json", "--max-aliasing=2.0", chk_path }, &aw_ali.writer, null));
    var pali = try std.json.parseFromSlice(std.json.Value, gpa, aw_ali.written(), .{});
    defer pali.deinit();
    try std.testing.expect(!pali.value.object.get("ok").?.bool);
    const ali0 = pali.value.object.get("aliasing").?.array.items[0].object;
    try std.testing.expect(ali0.get("aliasing_failed").?.bool);
    try std.testing.expect(ali0.get("aliasing_pct").?.float > 2.0);
    try std.testing.expectEqual(@as(i64, 64), ali0.get("worst_tile_x").?.integer);
    try std.testing.expectEqual(@as(i64, 48), ali0.get("worst_tile_y").?.integer);
}

test "slab vqa: --keyframes accepts scene changes, shows every frame, and keeps all other oracles" {
    const io = std.testing.io;
    const gpa = std.testing.allocator;
    const dir = ".hull/test-vqa-keyframes";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const w: u32 = 128;
    const h: u32 = 96;
    const buf = try gpa.alloc(u8, w * h * 4);
    defer gpa.free(buf);
    const f0, const f1, const f2, const black = .{ dir ++ "/k0.png", dir ++ "/k1.png", dir ++ "/k2.png", dir ++ "/black.png" };
    const c = fillBackdrop(buf, w, h);
    try writeFramePng(io, gpa, f0, c.asConst());
    try writeFramePng(io, gpa, f1, c.asConst());
    c.fillRect(.{ .x = 16, .y = 16, .w = 96, .h = 64 }, .{ 250, 240, 230, 255 });
    try writeFramePng(io, gpa, f2, c.asConst());
    c.fill(.{ 0, 0, 0, 255 });
    try writeFramePng(io, gpa, black, c.asConst());

    const Case = struct { args: []const []const u8, code: u8 };
    const cases = [_]Case{
        .{ .args = &.{ "--json", f0, f1, f2 }, .code = 1 },
        .{ .args = &.{ "--json", "--keyframes", "--contact-sheet=" ++ dir ++ "/sheet.png", f0, f1, f2 }, .code = 0 },
        .{ .args = &.{ "--json", "--keyframes", "--min-ssim=0.85", f0, f1, f2 }, .code = 1 },
        .{ .args = &.{ "--json", "--keyframes", "--expect-motion", f0, f1, f2 }, .code = 1 },
        .{ .args = &.{ "--json", "--keyframes", f0, f2, black }, .code = 1 },
    };
    for (cases, 0..) |case, idx| {
        var aw: Io.Writer.Allocating = .init(gpa);
        defer aw.deinit();
        try std.testing.expectEqual(case.code, try cmd_vqa.runVqa(io, gpa, case.args, &aw.writer, null));
        if (idx != 1) continue;
        var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
        defer parsed.deinit();
        // The oracle values are still in the report. Only the verdict changes.
        const flk = parsed.value.object.get("flicker").?.array.items[0].object;
        try std.testing.expect(flk.get("has_sudden_pop").?.bool and !flk.get("flicker_failed").?.bool);
        try std.testing.expectEqual(@as(i64, 3), parsed.value.object.get("contact_sheet").?.object.get("dirty_crops").?.integer);
    }
}
