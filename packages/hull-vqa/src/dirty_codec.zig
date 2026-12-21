//! Tier-1 Codec-Style Dirty-Rect Contact-Sheet & Diff Heatmap Packager (`dirty_codec.zig`).
//! - `extractDirtyRects`: 16x16 dirty-tile scan, adjacent/overlap merge, `max_rects` cap, SoA entity association.
//! - `buildContactSheet`: packs multi-frame dirty crops onto a single RGBA8 contact sheet with 2px borders.
//! - `buildDiffHeatmap`: builds an amplified thermal RGBA8 diff heatmap between two frames.
//! - Re-exports `buildManifestJson` (`manifest.zig`) and `scoreRefPair` (`ref_glitch.zig`).
//! Pure Layer 1: ZERO `slab_sys`, ZERO external deps.

const std = @import("std");
const frame_mod = @import("frame.zig");
const oracles = @import("tier0_oracles.zig");
pub const manifest = @import("manifest.zig");
pub const ref_glitch = @import("ref_glitch.zig");

const FrameView = frame_mod.FrameView;
const MutFrameView = frame_mod.MutFrameView;
const Rect = frame_mod.Rect;
const Rgba8 = frame_mod.Rgba8;
const SoaEntityRect = oracles.SoaEntityRect;

pub const DIRTY_TILE_SIZE: u32 = oracles.TILE_SIZE;
pub const CONTACT_BORDER_PX: u32 = 2;
pub const MAX_RECT_ENTITIES: usize = manifest.MAX_RECT_ENTITIES;

pub const PlacedCrop = manifest.PlacedCrop;
pub const Tier0SummaryFlags = manifest.Tier0SummaryFlags;
pub const SoaDeltaEntry = manifest.SoaDeltaEntry;
pub const ManifestInput = manifest.ManifestInput;
pub const computePixelReductionPct = manifest.computePixelReductionPct;
pub const buildManifestJson = manifest.buildManifestJson;

pub const RegionRole = ref_glitch.RegionRole;
pub const MaskedRegion = ref_glitch.MaskedRegion;
pub const RefPairConfig = ref_glitch.RefPairConfig;
pub const RefPairScore = ref_glitch.RefPairScore;
pub const scoreRefPair = ref_glitch.scoreRefPair;

pub const DirtyExtractConfig = struct {
    tile_diff_threshold: f32 = 2.0,
    merge_gap_px: u32 = 0,
    max_rects: u32 = 16,

    pub fn validate(self: DirtyExtractConfig) oracles.OracleError!void {
        if (!oracles.isFiniteInRange(self.tile_diff_threshold, 0.0, 255.0)) return error.InvalidConfig;
    }
};

pub const DirtyRect = struct {
    rect: Rect,
    mean_abs_diff: f32,
    max_abs_diff: u8,
    dirty_tile_count: u32,
    entity_ids: [MAX_RECT_ENTITIES]u32 = .{0} ** MAX_RECT_ENTITIES,
    entity_count: u8 = 0,

    pub fn entitySlice(self: *const DirtyRect) []const u32 {
        return self.entity_ids[0..self.entity_count];
    }

    pub fn addEntityId(self: *DirtyRect, id: u32) void {
        for (self.entity_ids[0..self.entity_count]) |existing| {
            if (existing == id) return;
        }
        if (self.entity_count < MAX_RECT_ENTITIES) {
            self.entity_ids[self.entity_count] = id;
            self.entity_count += 1;
        }
    }
};

const TileDiffResult = struct {
    mean_abs_diff: f32,
    max_abs_diff: u8,
};

fn measureTileDiff(prev: FrameView, curr: FrameView, rect: Rect) TileDiffResult {
    var sum_abs: u64 = 0;
    var max_abs: u8 = 0;
    for (rect.y..rect.bottom()) |y_usize| {
        const y: u32 = @intCast(y_usize);
        const pa = prev.rowPtr(y);
        const pb = curr.rowPtr(y);
        for (rect.x..rect.right()) |x_usize| {
            const off = x_usize * 4;
            const dr: u8 = if (pa[off] >= pb[off]) pa[off] - pb[off] else pb[off] - pa[off];
            const dg: u8 = if (pa[off + 1] >= pb[off + 1]) pa[off + 1] - pb[off + 1] else pb[off + 1] - pa[off + 1];
            const db: u8 = if (pa[off + 2] >= pb[off + 2]) pa[off + 2] - pb[off + 2] else pb[off + 2] - pa[off + 2];
            sum_abs += @as(u64, dr) + @as(u64, dg) + @as(u64, db);
            const m = @max(dr, @max(dg, db));
            if (m > max_abs) max_abs = m;
        }
    }
    const denom = 3.0 * @as(f64, @floatFromInt(rect.area()));
    return .{
        .mean_abs_diff = if (denom > 0.0) @floatCast(@as(f64, @floatFromInt(sum_abs)) / denom) else 0.0,
        .max_abs_diff = max_abs,
    };
}

fn mergeTwoDirty(a: DirtyRect, b: DirtyRect) DirtyRect {
    const total_tiles = a.dirty_tile_count + b.dirty_tile_count;
    const weighted = (@as(f64, a.mean_abs_diff) * @as(f64, @floatFromInt(a.dirty_tile_count)) +
        @as(f64, b.mean_abs_diff) * @as(f64, @floatFromInt(b.dirty_tile_count))) /
        @as(f64, @floatFromInt(@max(total_tiles, 1)));
    var out: DirtyRect = .{
        .rect = a.rect.unionWith(b.rect),
        .mean_abs_diff = @floatCast(weighted),
        .max_abs_diff = @max(a.max_abs_diff, b.max_abs_diff),
        .dirty_tile_count = total_tiles,
    };
    for (a.entitySlice()) |id| out.addEntityId(id);
    for (b.entitySlice()) |id| out.addEntityId(id);
    return out;
}

/// Extracts dirty 16x16 tiles, merges adjacent/overlapping regions into compact axis-aligned
/// bounding boxes capped at `cfg.max_rects`, and attaches overlapping SoA entity IDs.
pub fn extractDirtyRects(
    gpa: std.mem.Allocator,
    prev: FrameView,
    curr: FrameView,
    soa_entities: []const SoaEntityRect,
    cfg: DirtyExtractConfig,
) ![]DirtyRect {
    try cfg.validate();
    if (!prev.isValid() or !curr.isValid()) return error.InvalidFrame;
    if (prev.width != curr.width or prev.height != curr.height) return error.DimensionMismatch;

    var rects: std.ArrayList(DirtyRect) = .empty;
    errdefer rects.deinit(gpa);

    var iter = prev.tileIter(DIRTY_TILE_SIZE);
    while (iter.next()) |tile| {
        const diff = measureTileDiff(prev, curr, tile.rect);
        if (diff.mean_abs_diff > cfg.tile_diff_threshold) {
            try rects.append(gpa, .{
                .rect = tile.rect,
                .mean_abs_diff = diff.mean_abs_diff,
                .max_abs_diff = diff.max_abs_diff,
                .dirty_tile_count = 1,
            });
        }
    }

    var merged = true;
    while (merged) {
        merged = false;
        var i: usize = 0;
        while (i < rects.items.len) : (i += 1) {
            var j: usize = i + 1;
            while (j < rects.items.len) {
                if (rects.items[i].rect.intersectsOrAdjacent(rects.items[j].rect, cfg.merge_gap_px)) {
                    rects.items[i] = mergeTwoDirty(rects.items[i], rects.items[j]);
                    _ = rects.orderedRemove(j);
                    merged = true;
                } else {
                    j += 1;
                }
            }
        }
    }

    const cap = @max(cfg.max_rects, 1);
    while (rects.items.len > cap) {
        var best_i: usize = 0;
        var best_j: usize = 1;
        var best_cost: u64 = std.math.maxInt(u64);
        for (0..rects.items.len) |i| {
            for (i + 1..rects.items.len) |j| {
                const u_area = rects.items[i].rect.unionWith(rects.items[j].rect).area();
                const sum_area = rects.items[i].rect.area() + rects.items[j].rect.area();
                const overhead = if (u_area > sum_area) u_area - sum_area else 0;
                if (overhead < best_cost) {
                    best_cost = overhead;
                    best_i = i;
                    best_j = j;
                }
            }
        }
        rects.items[best_i] = mergeTwoDirty(rects.items[best_i], rects.items[best_j]);
        _ = rects.orderedRemove(best_j);
    }

    for (rects.items) |*dr| {
        for (soa_entities) |ent| {
            if (dr.rect.intersects(ent.rect)) dr.addEntityId(ent.entity_id);
        }
    }

    return rects.toOwnedSlice(gpa);
}

pub const ContactCropInput = struct {
    frame_index: u32,
    frame: FrameView,
    dirty: DirtyRect,
};

pub const ContactSheet = struct {
    width: u32,
    height: u32,
    pixels: []u8,
    crops: []PlacedCrop,
    total_crop_pixels: u64,

    pub fn deinit(self: *ContactSheet, gpa: std.mem.Allocator) void {
        gpa.free(self.pixels);
        gpa.free(self.crops);
        self.* = undefined;
    }

    pub fn view(self: *const ContactSheet) FrameView {
        return FrameView.init(self.width, self.height, self.pixels);
    }
};

/// Shelf-packs dirty crops from a multi-frame sequence onto one compact RGBA8 contact sheet
/// with 2px colored borders around every crop.
pub fn buildContactSheet(
    gpa: std.mem.Allocator,
    inputs: []const ContactCropInput,
    max_sheet_width: u32,
    border_rgba: Rgba8,
) !ContactSheet {
    const bg_rgba: Rgba8 = .{ 16, 20, 28, 255 };
    const b = CONTACT_BORDER_PX;
    const min_width = @max(max_sheet_width, 16);

    var placed = try gpa.alloc(PlacedCrop, inputs.len);
    errdefer gpa.free(placed);

    var cur_x: u32 = 0;
    var cur_y: u32 = 0;
    var row_h: u32 = 0;
    var sheet_w: u32 = 0;
    var total_crop_px: u64 = 0;

    for (inputs, 0..) |inp, i| {
        const src = inp.dirty.rect.clampTo(inp.frame.width, inp.frame.height);
        const cell_w = src.w + b * 2;
        const cell_h = src.h + b * 2;

        if (cur_x > 0 and cur_x + cell_w > min_width) {
            cur_x = 0;
            cur_y += row_h;
            row_h = 0;
        }

        const border_rect: Rect = .{ .x = cur_x, .y = cur_y, .w = cell_w, .h = cell_h };
        const content_rect: Rect = .{ .x = cur_x + b, .y = cur_y + b, .w = src.w, .h = src.h };
        placed[i] = .{
            .frame_index = inp.frame_index,
            .src_rect = src,
            .sheet_rect = content_rect,
            .border_rect = border_rect,
            .mean_abs_diff = inp.dirty.mean_abs_diff,
            .entity_ids = inp.dirty.entity_ids,
            .entity_count = inp.dirty.entity_count,
        };

        cur_x += cell_w;
        if (cur_x > sheet_w) sheet_w = cur_x;
        if (cell_h > row_h) row_h = cell_h;
        total_crop_px += src.area();
    }

    const final_w = @max(sheet_w, 4);
    const final_h = @max(cur_y + row_h, 4);
    const pixels = try gpa.alloc(u8, @as(usize, final_w) * @as(usize, final_h) * 4);
    errdefer gpa.free(pixels);

    var canvas = MutFrameView.init(final_w, final_h, pixels);
    canvas.fill(bg_rgba);

    for (inputs, placed) |inp, p| {
        canvas.fillRect(p.border_rect, border_rgba);
        if (!p.src_rect.isEmpty()) {
            const copy_bytes = @as(usize, p.src_rect.w) * 4;
            for (0..p.src_rect.h) |dy| {
                const sy: u32 = p.src_rect.y + @as(u32, @intCast(dy));
                const dst_y: u32 = p.sheet_rect.y + @as(u32, @intCast(dy));
                const src_ptr = inp.frame.rowPtr(sy) + @as(usize, p.src_rect.x) * 4;
                const dst_off = @as(usize, dst_y) * @as(usize, final_w) * 4 + @as(usize, p.sheet_rect.x) * 4;
                @memcpy(pixels[dst_off .. dst_off + copy_bytes], src_ptr[0..copy_bytes]);
            }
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

pub const DiffHeatmap = struct {
    width: u32,
    height: u32,
    pixels: []u8,

    pub fn deinit(self: *DiffHeatmap, gpa: std.mem.Allocator) void {
        gpa.free(self.pixels);
        self.* = undefined;
    }

    pub fn view(self: *const DiffHeatmap) FrameView {
        return FrameView.init(self.width, self.height, self.pixels);
    }
};

fn thermalColor(intensity: u8) Rgba8 {
    if (intensity == 0) return .{ 8, 10, 16, 255 };
    if (intensity < 64) return .{ 0, intensity * 2, 128 + intensity * 2, 255 };
    if (intensity < 128) {
        const t = intensity - 64;
        return .{ 0, 128 + t * 2, 255 - t * 2, 255 };
    }
    if (intensity < 192) {
        const t = intensity - 128;
        return .{ t * 4, 255, 127 - t * 2, 255 };
    }
    const t = intensity - 192;
    return .{ 255, 255 - t * 4, t * 4, 255 };
}

/// Builds an amplified RGBA8 thermal diff heatmap highlighting per-pixel differences.
pub fn buildDiffHeatmap(gpa: std.mem.Allocator, prev: FrameView, curr: FrameView, amplify: u8) !DiffHeatmap {
    if (!prev.isValid() or !curr.isValid()) return error.InvalidFrame;
    if (prev.width != curr.width or prev.height != curr.height) return error.DimensionMismatch;

    const amp: u32 = @max(@as(u32, amplify), 1);
    const pixels = try gpa.alloc(u8, @as(usize, prev.width) * @as(usize, prev.height) * 4);
    errdefer gpa.free(pixels);

    for (0..prev.height) |y_usize| {
        const y: u32 = @intCast(y_usize);
        const pa = prev.rowPtr(y);
        const pb = curr.rowPtr(y);
        const dst_row = pixels[y_usize * @as(usize, prev.width) * 4 ..];
        for (0..prev.width) |x_usize| {
            const off = x_usize * 4;
            const dr: u32 = if (pa[off] >= pb[off]) pa[off] - pb[off] else pb[off] - pa[off];
            const dg: u32 = if (pa[off + 1] >= pb[off + 1]) pa[off + 1] - pb[off + 1] else pb[off + 1] - pa[off + 1];
            const db: u32 = if (pa[off + 2] >= pb[off + 2]) pa[off + 2] - pb[off + 2] else pb[off + 2] - pa[off + 2];
            const avg = (dr + dg + db) / 3;
            const scaled: u8 = @intCast(@min(avg * amp, 255));
            dst_row[off..][0..4].* = thermalColor(scaled);
        }
    }

    return .{ .width = prev.width, .height = prev.height, .pixels = pixels };
}
