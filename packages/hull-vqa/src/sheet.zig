//! Compact Tiled Inspection Sheet & Compressed PNG Packager (`sheet.zig`).
//! 3-Tier Codec Funnel Tier-1 packer:
//! - Area-averaged (box-filter) downscaling with `max_width` cap (default `1536` px).
//! - Clean multi-crop contact sheet shelf-packer with 2px borders and exact `PlacedCrop` coords.
//! - Sub-filtered RFC 1950 zlib PNG encoder (`encodeCompactPng`) + automatic size budget
//!   enforcement (`<= 1.5 MB` default) so VLM inspection sheets stay crisp and compact.
//! Pure Layer 1: ZERO `slab_sys`, ZERO external deps.

const std = @import("std");
const frame_mod = @import("frame.zig");
const dirty_codec = @import("dirty_codec.zig");
const manifest = @import("manifest.zig");
const png_enc = @import("png_enc.zig");
const tier0 = @import("tier0_oracles.zig");

const FrameView = frame_mod.FrameView;
const MutFrameView = frame_mod.MutFrameView;
const Rect = frame_mod.Rect;
const Rgba8 = frame_mod.Rgba8;
const PlacedCrop = manifest.PlacedCrop;
const ContactSheet = dirty_codec.ContactSheet;

pub const DEFAULT_MAX_SHEET_WIDTH: u32 = 1536;
pub const DEFAULT_MAX_SHEET_BYTES: usize = 1536 * 1024; // 1.5 MB

pub const InspectionSheetConfig = struct {
    max_width: u32 = DEFAULT_MAX_SHEET_WIDTH,
    max_cell_width: u32 = 512,
    max_cell_height: u32 = 384,
    max_png_bytes: usize = DEFAULT_MAX_SHEET_BYTES,
    border_px: u32 = dirty_codec.CONTACT_BORDER_PX,
    border_rgba: Rgba8 = .{ 0, 220, 255, 255 },
    bg_rgba: Rgba8 = .{ 16, 20, 28, 255 },
};

pub const InspectionCrop = struct {
    frame_index: u32,
    frame: FrameView,
    rect: Rect,
    mean_abs_diff: f32 = 0.0,
    entity_ids: [manifest.MAX_RECT_ENTITIES]u32 = .{0} ** manifest.MAX_RECT_ENTITIES,
    entity_count: u8 = 0,
};

pub const ScaledFrame = struct {
    width: u32,
    height: u32,
    pixels: []u8,

    pub fn view(self: *const ScaledFrame) FrameView {
        return FrameView.init(self.width, self.height, self.pixels);
    }

    pub fn deinit(self: *ScaledFrame, gpa: std.mem.Allocator) void {
        gpa.free(self.pixels);
        self.* = undefined;
    }
};

pub const CompactSheetResult = struct {
    sheet: ContactSheet,
    png_bytes: []u8,

    pub fn deinit(self: *CompactSheetResult, gpa: std.mem.Allocator) void {
        self.sheet.deinit(gpa);
        gpa.free(self.png_bytes);
        self.* = undefined;
    }
};

pub const FitDims = struct { w: u32, h: u32 };

/// Computes aspect-preserving target dimensions bounded by `max_w x max_h`.
pub fn fitDimensions(src_w: u32, src_h: u32, max_w: u32, max_h: u32) FitDims {
    if (src_w == 0 or src_h == 0) return .{ .w = 1, .h = 1 };
    const mw = @max(max_w, 1);
    const mh = @max(max_h, 1);
    if (src_w <= mw and src_h <= mh) return .{ .w = src_w, .h = src_h };
    const sx = @as(f64, @floatFromInt(mw)) / @as(f64, @floatFromInt(src_w));
    const sy = @as(f64, @floatFromInt(mh)) / @as(f64, @floatFromInt(src_h));
    const scale = @min(sx, sy);
    const nw: u32 = @max(@as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(src_w)) * scale))), 1);
    const nh: u32 = @max(@as(u32, @intFromFloat(@round(@as(f64, @floatFromInt(src_h)) * scale))), 1);
    return .{ .w = @min(nw, mw), .h = @min(nh, mh) };
}

/// Area-averaged (box-filter) downscaler for an RGBA8 `FrameView` region into `dst_w x dst_h`.
fn blitScaledRect(src: FrameView, src_rect: Rect, dst: MutFrameView, dst_rect: Rect) void {
    if (src_rect.isEmpty() or dst_rect.isEmpty()) return;
    if (src_rect.w == dst_rect.w and src_rect.h == dst_rect.h) {
        const copy_bytes = @as(usize, src_rect.w) * 4;
        for (0..src_rect.h) |dy| {
            const sy: u32 = src_rect.y + @as(u32, @intCast(dy));
            const ty: u32 = dst_rect.y + @as(u32, @intCast(dy));
            const sptr = src.rowPtr(sy) + @as(usize, src_rect.x) * 4;
            const doff = @as(usize, ty) * @as(usize, dst.stride) + @as(usize, dst_rect.x) * 4;
            @memcpy(dst.pixels[doff .. doff + copy_bytes], sptr[0..copy_bytes]);
        }
        return;
    }

    for (0..dst_rect.h) |dy_u| {
        const dy: u64 = dy_u;
        const y0: u32 = src_rect.y + @as(u32, @intCast((dy * src_rect.h) / dst_rect.h));
        const y1_raw: u32 = src_rect.y + @as(u32, @intCast(((dy + 1) * src_rect.h + dst_rect.h - 1) / dst_rect.h));
        const y1: u32 = @min(@max(y1_raw, y0 + 1), src_rect.bottom());
        const dst_row = dst.pixels[@as(usize, dst_rect.y + @as(u32, @intCast(dy_u))) * @as(usize, dst.stride) ..];

        for (0..dst_rect.w) |dx_u| {
            const dx: u64 = dx_u;
            const x0: u32 = src_rect.x + @as(u32, @intCast((dx * src_rect.w) / dst_rect.w));
            const x1_raw: u32 = src_rect.x + @as(u32, @intCast(((dx + 1) * src_rect.w + dst_rect.w - 1) / dst_rect.w));
            const x1: u32 = @min(@max(x1_raw, x0 + 1), src_rect.right());

            var sr: u64 = 0;
            var sg: u64 = 0;
            var sb: u64 = 0;
            var sa: u64 = 0;
            var cnt: u64 = 0;
            for (y0..y1) |sy_u| {
                const srow = src.rowPtr(@intCast(sy_u));
                for (x0..x1) |sx_u| {
                    const off = sx_u * 4;
                    sr += srow[off];
                    sg += srow[off + 1];
                    sb += srow[off + 2];
                    sa += srow[off + 3];
                    cnt += 1;
                }
            }
            const half = cnt / 2;
            const doff = @as(usize, dst_rect.x + @as(u32, @intCast(dx_u))) * 4;
            dst_row[doff..][0..4].* = .{
                @intCast((sr + half) / cnt),
                @intCast((sg + half) / cnt),
                @intCast((sb + half) / cnt),
                @intCast((sa + half) / cnt),
            };
        }
    }
}

/// Downscales `src` to fit inside `max_width x max_height` (preserving aspect ratio).
pub fn downscaleFrame(gpa: std.mem.Allocator, src: FrameView, max_width: u32, max_height: u32) !ScaledFrame {
    if (!src.isValid()) return tier0.OracleError.InvalidFrame;
    const dims = fitDimensions(src.width, src.height, max_width, max_height);
    const pixels = try gpa.alloc(u8, @as(usize, dims.w) * @as(usize, dims.h) * 4);
    errdefer gpa.free(pixels);
    const dst = MutFrameView.init(dims.w, dims.h, pixels);
    blitScaledRect(src, .{ .x = 0, .y = 0, .w = src.width, .h = src.height }, dst, .{ .x = 0, .y = 0, .w = dims.w, .h = dims.h });
    return .{ .width = dims.w, .height = dims.h, .pixels = pixels };
}

/// Packs multi-frame crops into a compact tiled RGBA8 inspection sheet bounded by `cfg.max_width`
/// (default `1536` px), downscaling oversized crops with area-averaged box filtering.
pub fn buildInspectionSheet(
    gpa: std.mem.Allocator,
    crops: []const InspectionCrop,
    cfg: InspectionSheetConfig,
) !ContactSheet {
    const max_w = @max(cfg.max_width, 16);
    const b = cfg.border_px;
    const max_cw = @min(@max(cfg.max_cell_width, 8), max_w -| (b * 2));
    const max_ch = @max(cfg.max_cell_height, 8);

    var placed = try gpa.alloc(PlacedCrop, crops.len);
    errdefer gpa.free(placed);

    var cur_x: u32 = 0;
    var cur_y: u32 = 0;
    var row_h: u32 = 0;
    var sheet_w: u32 = 0;
    var total_crop_px: u64 = 0;

    for (crops, 0..) |inp, i| {
        if (!inp.frame.isValid()) return tier0.OracleError.InvalidFrame;
        const src = inp.rect.clampTo(inp.frame.width, inp.frame.height);
        const fitted: FitDims = if (src.isEmpty()) .{ .w = 0, .h = 0 } else fitDimensions(src.w, src.h, max_cw, max_ch);
        const cell_w = fitted.w + b * 2;
        const cell_h = fitted.h + b * 2;

        if (cur_x > 0 and cur_x + cell_w > max_w) {
            cur_x = 0;
            cur_y += row_h;
            row_h = 0;
        }
        const border_rect: Rect = .{ .x = cur_x, .y = cur_y, .w = cell_w, .h = cell_h };
        const content_rect: Rect = .{ .x = cur_x + b, .y = cur_y + b, .w = fitted.w, .h = fitted.h };
        placed[i] = .{
            .frame_index = inp.frame_index,
            .src_rect = src,
            .sheet_rect = content_rect,
            .border_rect = border_rect,
            .mean_abs_diff = inp.mean_abs_diff,
            .entity_ids = inp.entity_ids,
            .entity_count = inp.entity_count,
        };
        cur_x += cell_w;
        if (cur_x > sheet_w) sheet_w = cur_x;
        if (cell_h > row_h) row_h = cell_h;
        total_crop_px += src.area();
    }

    const final_w = @max(@min(sheet_w, max_w), 4);
    const final_h = @max(cur_y + row_h, 4);
    const pixels = try gpa.alloc(u8, @as(usize, final_w) * @as(usize, final_h) * 4);
    errdefer gpa.free(pixels);

    var canvas = MutFrameView.init(final_w, final_h, pixels);
    canvas.fill(cfg.bg_rgba);
    for (crops, placed) |inp, p| {
        canvas.fillRect(p.border_rect, cfg.border_rgba);
        if (!p.src_rect.isEmpty() and !p.sheet_rect.isEmpty()) {
            blitScaledRect(inp.frame, p.src_rect, canvas, p.sheet_rect);
        }
    }

    return .{
        .width = final_w,
        .height = final_h,
        .pixels = pixels,
        .crops = placed,
        .total_crop_pixels = total_crop_px,
    };
}

fn appendChunk(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ctype: *const [4]u8, data: []const u8) !void {
    var tmp: [4]u8 = undefined;
    std.mem.writeInt(u32, &tmp, @intCast(data.len), .big);
    try out.appendSlice(gpa, &tmp);
    const crc_start = out.items.len;
    try out.appendSlice(gpa, ctype);
    try out.appendSlice(gpa, data);
    std.mem.writeInt(u32, &tmp, png_enc.crc32(out.items[crc_start..]), .big);
    try out.appendSlice(gpa, &tmp);
}

/// Encodes an RGBA8 `FrameView` into a compact, RFC-compliant zlib-compressed PNG (Sub filter + Deflate).
pub fn encodeCompactPng(gpa: std.mem.Allocator, frame: FrameView) ![]u8 {
    if (!frame.isValid()) return png_enc.PngError.InvalidFrame;
    const row_bytes = @as(usize, frame.width) * 4;
    const raw_len = @as(usize, frame.height) * (1 + row_bytes);
    const raw = try gpa.alloc(u8, raw_len);
    defer gpa.free(raw);

    // PNG Filter Type 1 (Sub): exploits horizontal spatial coherence for high deflate ratio.
    for (0..frame.height) |y| {
        const src_row = frame.rowSlice(@intCast(y));
        const dst = raw[y * (1 + row_bytes) ..][0 .. 1 + row_bytes];
        dst[0] = 1;
        for (0..row_bytes) |i| {
            const left: u8 = if (i >= 4) src_row[i - 4] else 0;
            dst[1 + i] = src_row[i] -% left;
        }
    }

    var comp_aw = try std.Io.Writer.Allocating.initCapacity(gpa, raw_len + 4096);
    defer comp_aw.deinit();
    const flate_buf = try gpa.alloc(u8, std.compress.flate.max_window_len);
    defer gpa.free(flate_buf);
    var comp = try std.compress.flate.Compress.init(&comp_aw.writer, flate_buf, .zlib, .default);
    try comp.writer.writeAll(raw);
    try comp.finish();
    const idat = comp_aw.written();

    var png: std.ArrayList(u8) = .empty;
    errdefer png.deinit(gpa);
    try png.appendSlice(gpa, &png_enc.PNG_SIGNATURE);
    var ihdr: [13]u8 = .{ 0, 0, 0, 0, 0, 0, 0, 0, 8, 6, 0, 0, 0 };
    std.mem.writeInt(u32, ihdr[0..4], frame.width, .big);
    std.mem.writeInt(u32, ihdr[4..8], frame.height, .big);
    try appendChunk(gpa, &png, "IHDR", &ihdr);
    try appendChunk(gpa, &png, "IDAT", idat);
    try appendChunk(gpa, &png, "IEND", &.{});
    return png.toOwnedSlice(gpa);
}

/// Builds a compact tiled inspection sheet and encodes it to zlib PNG, automatically downscaling
/// cell bounds if needed so the emitted PNG stays `<= cfg.max_png_bytes` (default `1.5 MB`).
pub fn buildCompactInspectionSheetPng(
    gpa: std.mem.Allocator,
    crops: []const InspectionCrop,
    cfg: InspectionSheetConfig,
) !CompactSheetResult {
    var cur_cfg = cfg;
    var attempt: u32 = 0;
    while (attempt < 6) : (attempt += 1) {
        var sheet = try buildInspectionSheet(gpa, crops, cur_cfg);
        errdefer sheet.deinit(gpa);
        const png_bytes = try encodeCompactPng(gpa, sheet.view());
        if (png_bytes.len <= cfg.max_png_bytes or (cur_cfg.max_cell_width <= 64 and cur_cfg.max_cell_height <= 48)) {
            return .{ .sheet = sheet, .png_bytes = png_bytes };
        }
        gpa.free(png_bytes);
        sheet.deinit(gpa);
        cur_cfg.max_width = @max((cur_cfg.max_width * 3) / 4, 256);
        cur_cfg.max_cell_width = @max((cur_cfg.max_cell_width * 3) / 4, 64);
        cur_cfg.max_cell_height = @max((cur_cfg.max_cell_height * 3) / 4, 48);
    }
    var final_sheet = try buildInspectionSheet(gpa, crops, cur_cfg);
    errdefer final_sheet.deinit(gpa);
    const final_png = try encodeCompactPng(gpa, final_sheet.view());
    return .{ .sheet = final_sheet, .png_bytes = final_png };
}
