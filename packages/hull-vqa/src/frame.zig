//! Pure Layer 1 Framebuffer & Geometry Primitives (`frame.zig`).
//! Flat RGBA8 (`u8` x 4) and HDR RGBA32F (`f32` x 4) views, axis-aligned `Rect`,
//! zero-allocation tiled iteration, and sRGB BT.709 luminance helpers (scalar + SIMD).
//! ZERO `slab_sys`, ZERO external deps, ZERO heap allocation.

const std = @import("std");

pub const Rgba8 = [4]u8;
pub const Rgba32f = [4]f32;

/// Axis-aligned pixel rectangle in framebuffer coordinates.
pub const Rect = struct {
    x: u32,
    y: u32,
    w: u32,
    h: u32,

    pub inline fn right(self: Rect) u32 {
        return self.x +| self.w;
    }

    pub inline fn bottom(self: Rect) u32 {
        return self.y +| self.h;
    }

    pub inline fn area(self: Rect) u64 {
        return @as(u64, self.w) * @as(u64, self.h);
    }

    pub inline fn isEmpty(self: Rect) bool {
        return self.w == 0 or self.h == 0;
    }

    pub inline fn eql(a: Rect, b: Rect) bool {
        return a.x == b.x and a.y == b.y and a.w == b.w and a.h == b.h;
    }

    pub fn clampTo(self: Rect, width: u32, height: u32) Rect {
        if (self.x >= width or self.y >= height or self.w == 0 or self.h == 0) {
            return .{ .x = @min(self.x, width), .y = @min(self.y, height), .w = 0, .h = 0 };
        }
        const x1 = @min(self.right(), width);
        const y1 = @min(self.bottom(), height);
        return .{
            .x = self.x,
            .y = self.y,
            .w = x1 - self.x,
            .h = y1 - self.y,
        };
    }

    pub inline fn containsPoint(self: Rect, px: u32, py: u32) bool {
        return px >= self.x and px < self.right() and py >= self.y and py < self.bottom();
    }

    pub fn intersects(self: Rect, other: Rect) bool {
        if (self.isEmpty() or other.isEmpty()) return false;
        return self.x < other.right() and other.x < self.right() and
            self.y < other.bottom() and other.y < self.bottom();
    }

    pub fn intersectsOrAdjacent(self: Rect, other: Rect, gap: u32) bool {
        if (self.isEmpty() or other.isEmpty()) return false;
        return self.x <= other.right() +| gap and other.x <= self.right() +| gap and
            self.y <= other.bottom() +| gap and other.y <= self.bottom() +| gap;
    }

    pub fn unionWith(self: Rect, other: Rect) Rect {
        if (self.isEmpty()) return other;
        if (other.isEmpty()) return self;
        const x0 = @min(self.x, other.x);
        const y0 = @min(self.y, other.y);
        const x1 = @max(self.right(), other.right());
        const y1 = @max(self.bottom(), other.bottom());
        return .{ .x = x0, .y = y0, .w = x1 - x0, .h = y1 - y0 };
    }

    pub fn intersection(self: Rect, other: Rect) Rect {
        const x0 = @max(self.x, other.x);
        const y0 = @max(self.y, other.y);
        const x1 = @min(self.right(), other.right());
        const y1 = @min(self.bottom(), other.bottom());
        if (x1 <= x0 or y1 <= y0) return .{ .x = 0, .y = 0, .w = 0, .h = 0 };
        return .{ .x = x0, .y = y0, .w = x1 - x0, .h = y1 - y0 };
    }
};

/// Coordinates and pixel rectangle for one tile yielded by `TileIterator`.
pub const TileCoord = struct {
    tx: u32,
    ty: u32,
    rect: Rect,
};

/// Zero-allocation tiled iterator over a 2D framebuffer.
pub const TileIterator = struct {
    width: u32,
    height: u32,
    tile_size: u32,
    tx: u32 = 0,
    ty: u32 = 0,
    tiles_x: u32,
    tiles_y: u32,

    pub fn init(width: u32, height: u32, tile_size: u32) TileIterator {
        std.debug.assert(tile_size > 0);
        return .{
            .width = width,
            .height = height,
            .tile_size = tile_size,
            .tiles_x = if (width == 0) 0 else (width + tile_size - 1) / tile_size,
            .tiles_y = if (height == 0) 0 else (height + tile_size - 1) / tile_size,
        };
    }

    pub fn totalTiles(self: TileIterator) u32 {
        return self.tiles_x * self.tiles_y;
    }

    pub fn next(self: *TileIterator) ?TileCoord {
        if (self.ty >= self.tiles_y or self.tiles_x == 0) return null;
        const x = self.tx * self.tile_size;
        const y = self.ty * self.tile_size;
        const w = @min(self.tile_size, self.width - x);
        const h = @min(self.tile_size, self.height - y);
        const out: TileCoord = .{
            .tx = self.tx,
            .ty = self.ty,
            .rect = .{ .x = x, .y = y, .w = w, .h = h },
        };
        self.tx += 1;
        if (self.tx >= self.tiles_x) {
            self.tx = 0;
            self.ty += 1;
        }
        return out;
    }
};

/// Non-owning read-only view over a flat RGBA8 (`u8` x 4) framebuffer.
/// `stride` is row stride in bytes (`>= width * 4`).
pub const FrameView = struct {
    width: u32,
    height: u32,
    stride: u32,
    pixels: []const u8,

    pub fn init(width: u32, height: u32, pixels: []const u8) FrameView {
        return .{
            .width = width,
            .height = height,
            .stride = width * 4,
            .pixels = pixels,
        };
    }

    pub fn initStrided(width: u32, height: u32, stride: u32, pixels: []const u8) FrameView {
        return .{
            .width = width,
            .height = height,
            .stride = stride,
            .pixels = pixels,
        };
    }

    pub fn isValid(self: FrameView) bool {
        if (self.width == 0 or self.height == 0) return false;
        const row_bytes: u64 = @as(u64, self.width) * 4;
        if (self.stride < row_bytes) return false;
        const required: u64 = @as(u64, self.height - 1) * self.stride + row_bytes;
        return self.pixels.len >= required;
    }

    pub inline fn pixelCount(self: FrameView) u64 {
        return @as(u64, self.width) * @as(u64, self.height);
    }

    pub inline fn rowPtr(self: FrameView, y: u32) [*]const u8 {
        return self.pixels.ptr + @as(usize, y) * @as(usize, self.stride);
    }

    pub inline fn rowSlice(self: FrameView, y: u32) []const u8 {
        const start = @as(usize, y) * @as(usize, self.stride);
        return self.pixels[start .. start + @as(usize, self.width) * 4];
    }

    pub inline fn pixelAt(self: FrameView, x: u32, y: u32) Rgba8 {
        const off = @as(usize, y) * @as(usize, self.stride) + @as(usize, x) * 4;
        return self.pixels[off..][0..4].*;
    }

    pub inline fn tileIter(self: FrameView, tile_size: u32) TileIterator {
        return TileIterator.init(self.width, self.height, tile_size);
    }
};

/// Non-owning mutable view over a flat RGBA8 (`u8` x 4) framebuffer.
pub const MutFrameView = struct {
    width: u32,
    height: u32,
    stride: u32,
    pixels: []u8,

    pub fn init(width: u32, height: u32, pixels: []u8) MutFrameView {
        return .{
            .width = width,
            .height = height,
            .stride = width * 4,
            .pixels = pixels,
        };
    }

    pub inline fn asConst(self: MutFrameView) FrameView {
        return .{
            .width = self.width,
            .height = self.height,
            .stride = self.stride,
            .pixels = self.pixels,
        };
    }

    pub inline fn setPixel(self: MutFrameView, x: u32, y: u32, rgba: Rgba8) void {
        const off = @as(usize, y) * @as(usize, self.stride) + @as(usize, x) * 4;
        self.pixels[off..][0..4].* = rgba;
    }

    pub fn fill(self: MutFrameView, rgba: Rgba8) void {
        for (0..self.height) |y| {
            const row = self.pixels[y * self.stride ..][0 .. @as(usize, self.width) * 4];
            var x: usize = 0;
            while (x < row.len) : (x += 4) {
                row[x..][0..4].* = rgba;
            }
        }
    }

    pub fn fillRect(self: MutFrameView, rect: Rect, rgba: Rgba8) void {
        const c = rect.clampTo(self.width, self.height);
        if (c.isEmpty()) return;
        for (c.y..c.bottom()) |y| {
            const row = self.pixels[y * self.stride ..];
            for (c.x..c.right()) |x| {
                row[x * 4 ..][0..4].* = rgba;
            }
        }
    }
};

/// Non-owning read-only view over a flat HDR RGBA32F (`f32` x 4) framebuffer.
/// `stride` is row stride in `f32` elements (`>= width * 4`).
pub const HdrFrameView = struct {
    width: u32,
    height: u32,
    stride: u32,
    pixels: []const f32,

    pub fn init(width: u32, height: u32, pixels: []const f32) HdrFrameView {
        return .{
            .width = width,
            .height = height,
            .stride = width * 4,
            .pixels = pixels,
        };
    }

    pub fn initStrided(width: u32, height: u32, stride: u32, pixels: []const f32) HdrFrameView {
        return .{
            .width = width,
            .height = height,
            .stride = stride,
            .pixels = pixels,
        };
    }

    pub fn isValid(self: HdrFrameView) bool {
        if (self.width == 0 or self.height == 0) return false;
        const row_elems: u64 = @as(u64, self.width) * 4;
        if (self.stride < row_elems) return false;
        const required: u64 = @as(u64, self.height - 1) * self.stride + row_elems;
        return self.pixels.len >= required;
    }

    pub inline fn pixelCount(self: HdrFrameView) u64 {
        return @as(u64, self.width) * @as(u64, self.height);
    }

    pub inline fn pixelAt(self: HdrFrameView, x: u32, y: u32) Rgba32f {
        const off = @as(usize, y) * @as(usize, self.stride) + @as(usize, x) * 4;
        return self.pixels[off..][0..4].*;
    }

    pub inline fn tileIter(self: HdrFrameView, tile_size: u32) TileIterator {
        return TileIterator.init(self.width, self.height, tile_size);
    }
};

/// BT.709 / sRGB integer luminance in `[0, 255]`: `(54*R + 183*G + 19*B + 128) >> 8`.
/// Exact endpoints: `(0,0,0) -> 0`, `(255,255,255) -> 255`.
pub inline fn srgbLumaU8(r: u8, g: u8, b: u8) u8 {
    const num: u32 = @as(u32, r) * 54 + @as(u32, g) * 183 + @as(u32, b) * 19 + 128;
    return @intCast(num >> 8);
}

/// BT.709 / sRGB floating-point luminance (`0.2126*R + 0.7152*G + 0.0722*B`).
pub inline fn srgbLumaF32(r: f32, g: f32, b: f32) f32 {
    return 0.2126 * r + 0.7152 * g + 0.0722 * b;
}

pub const Rgb16 = struct {
    r: @Vector(16, u8),
    g: @Vector(16, u8),
    b: @Vector(16, u8),
};

const R16_MASK: [16]i32 = .{ 0, 4, 8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60 };
const G16_MASK: [16]i32 = .{ 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 49, 53, 57, 61 };
const B16_MASK: [16]i32 = .{ 2, 6, 10, 14, 18, 22, 26, 30, 34, 38, 42, 46, 50, 54, 58, 62 };

/// Deinterleaves 16 contiguous RGBA8 pixels (64 bytes) into `u8` RGB vectors.
pub inline fn loadRgb16(bytes: *const [64]u8) Rgb16 {
    const raw: @Vector(64, u8) = bytes.*;
    return .{
        .r = @shuffle(u8, raw, undefined, R16_MASK),
        .g = @shuffle(u8, raw, undefined, G16_MASK),
        .b = @shuffle(u8, raw, undefined, B16_MASK),
    };
}

/// SIMD 16-pixel sRGB luminance in `[0, 255]` bit-exact with `srgbLumaU8`.
pub inline fn srgbLumaVec16(rgb: Rgb16) @Vector(16, u16) {
    const r16: @Vector(16, u16) = rgb.r;
    const g16: @Vector(16, u16) = rgb.g;
    const b16: @Vector(16, u16) = rgb.b;
    const sum = r16 * @as(@Vector(16, u16), @splat(54)) +
        g16 * @as(@Vector(16, u16), @splat(183)) +
        b16 * @as(@Vector(16, u16), @splat(19)) +
        @as(@Vector(16, u16), @splat(128));
    return sum >> @splat(8);
}

pub const Rgb4 = struct {
    r: @Vector(4, u32),
    g: @Vector(4, u32),
    b: @Vector(4, u32),
};

/// Unpacks 4 contiguous RGBA8 pixels (16 bytes = 1 native 128-bit SIMD register) into RGB u32 lanes.
pub inline fn unpackRgb4(w: @Vector(4, u32)) Rgb4 {
    const mask: @Vector(4, u32) = @splat(0xFF);
    return .{
        .r = w & mask,
        .g = (w >> @splat(8)) & mask,
        .b = (w >> @splat(16)) & mask,
    };
}

/// Loads 4 contiguous RGBA8 pixels (16 bytes) as a native 128-bit `@Vector(4, u32)`.
pub inline fn loadRgba4(bytes: *const [16]u8) @Vector(4, u32) {
    return @bitCast(bytes.*);
}

/// SIMD 4-pixel sRGB luminance bit-exact with `srgbLumaU8`.
pub inline fn srgbLumaVec4(rgb: Rgb4) @Vector(4, u32) {
    const sum = rgb.r * @as(@Vector(4, u32), @splat(54)) +
        rgb.g * @as(@Vector(4, u32), @splat(183)) +
        rgb.b * @as(@Vector(4, u32), @splat(19)) +
        @as(@Vector(4, u32), @splat(128));
    return sum >> @splat(8);
}
