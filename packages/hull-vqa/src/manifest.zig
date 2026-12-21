//! Deterministic VQA Contact-Sheet JSON Manifest Serializer (`manifest.zig`).
//! Emits `{ frames_in, i_frames, dirty_crops, pixel_reduction_pct, tier0_flags, soa_deltas, crops }`.
//! Pure Layer 1: ZERO `slab_sys`, ZERO external deps.

const std = @import("std");
const frame_mod = @import("frame.zig");

const Rect = frame_mod.Rect;

pub const MAX_RECT_ENTITIES: usize = 8;

pub const PlacedCrop = struct {
    frame_index: u32,
    src_rect: Rect,
    sheet_rect: Rect,
    border_rect: Rect,
    mean_abs_diff: f32,
    entity_ids: [MAX_RECT_ENTITIES]u32,
    entity_count: u8,

    pub fn entitySlice(self: *const PlacedCrop) []const u32 {
        return self.entity_ids[0..self.entity_count];
    }
};

pub const Tier0SummaryFlags = struct {
    has_nan: bool = false,
    has_inf: bool = false,
    all_black_frames: u32 = 0,
    all_white_frames: u32 = 0,
    flat_frames: u32 = 0,
    frozen_frames: u32 = 0,
    temporal_spikes: u32 = 0,
    soa_failures: u32 = 0,
};

pub const SoaDeltaEntry = struct {
    frame_index: u32,
    entity_id: u32,
    dx: i32,
    dy: i32,
    rect: Rect,
};

pub const ManifestInput = struct {
    frames_in: u32,
    i_frames: u32,
    frame_width: u32,
    frame_height: u32,
    sheet_width: u32,
    sheet_height: u32,
    tier0_flags: Tier0SummaryFlags,
    soa_deltas: []const SoaDeltaEntry,
    crops: []const PlacedCrop,
};

/// Computes pixel compaction percentage comparing `(i_frames * full_frame + contact_sheet)`
/// against `frames_in * full_frame`.
pub fn computePixelReductionPct(input: ManifestInput) f64 {
    const full_px: u64 = @as(u64, input.frame_width) * @as(u64, input.frame_height);
    const total_in: u64 = @as(u64, input.frames_in) * full_px;
    if (total_in == 0) return 0.0;
    const emitted: u64 = @as(u64, input.i_frames) * full_px +
        @as(u64, input.sheet_width) * @as(u64, input.sheet_height);
    if (emitted >= total_in) return 0.0;
    return 100.0 * (1.0 - @as(f64, @floatFromInt(emitted)) / @as(f64, @floatFromInt(total_in)));
}

fn appendFmt(gpa: std.mem.Allocator, out: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
    var stack_buf: [256]u8 = undefined;
    const slice = std.fmt.bufPrint(&stack_buf, fmt, args) catch {
        const dyn = try std.fmt.allocPrint(gpa, fmt, args);
        defer gpa.free(dyn);
        try out.appendSlice(gpa, dyn);
        return;
    };
    try out.appendSlice(gpa, slice);
}

/// Emits a deterministic strict JSON manifest for a compacted VQA contact-sheet bundle.
pub fn buildManifestJson(gpa: std.mem.Allocator, input: ManifestInput) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    const reduction = computePixelReductionPct(input);
    const f = input.tier0_flags;

    try appendFmt(
        gpa,
        &out,
        "{{\"frames_in\":{d},\"i_frames\":{d},\"dirty_crops\":{d},\"pixel_reduction_pct\":{d:.2}," ++
            "\"tier0_flags\":{{\"has_nan\":{},\"has_inf\":{},\"all_black_frames\":{d},\"all_white_frames\":{d}," ++
            "\"flat_frames\":{d},\"frozen_frames\":{d},\"temporal_spikes\":{d},\"soa_failures\":{d}}},\"soa_deltas\":[",
        .{
            input.frames_in,
            input.i_frames,
            input.crops.len,
            reduction,
            f.has_nan,
            f.has_inf,
            f.all_black_frames,
            f.all_white_frames,
            f.flat_frames,
            f.frozen_frames,
            f.temporal_spikes,
            f.soa_failures,
        },
    );

    for (input.soa_deltas, 0..) |d, i| {
        if (i > 0) try out.append(gpa, ',');
        try appendFmt(
            gpa,
            &out,
            "{{\"frame\":{d},\"entity_id\":{d},\"dx\":{d},\"dy\":{d},\"rect\":[{d},{d},{d},{d}]}}",
            .{ d.frame_index, d.entity_id, d.dx, d.dy, d.rect.x, d.rect.y, d.rect.w, d.rect.h },
        );
    }

    try out.appendSlice(gpa, "],\"crops\":[");
    for (input.crops, 0..) |c, i| {
        if (i > 0) try out.append(gpa, ',');
        try appendFmt(
            gpa,
            &out,
            "{{\"frame\":{d},\"src\":[{d},{d},{d},{d}],\"sheet\":[{d},{d},{d},{d}],\"mean_diff\":{d:.2},\"entities\":[",
            .{
                c.frame_index,
                c.src_rect.x,
                c.src_rect.y,
                c.src_rect.w,
                c.src_rect.h,
                c.sheet_rect.x,
                c.sheet_rect.y,
                c.sheet_rect.w,
                c.sheet_rect.h,
                c.mean_abs_diff,
            },
        );
        for (c.entitySlice(), 0..) |eid, ei| {
            if (ei > 0) try out.append(gpa, ',');
            try appendFmt(gpa, &out, "{d}", .{eid});
        }
        try out.appendSlice(gpa, "]}");
    }
    try out.appendSlice(gpa, "]}");
    return out.toOwnedSlice(gpa);
}
