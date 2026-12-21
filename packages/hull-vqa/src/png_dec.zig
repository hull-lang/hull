//! Zero-Dependency PNG & Raw RGBA8 Decoder (`png_dec.zig`).
//! Pure Layer 1: ZERO `slab_sys`, ZERO external deps.
//! Decodes standard 8-bit non-interlaced PNGs (RGB, RGBA, Gray, GrayA, Indexed/PLTE+tRNS)
//! via `std.compress.flate.Decompress` (.zlib) with a full 32KiB+ sliding window, exact
//! Adler-32 checksum check, strict RFC 2083 chunk ordering & critical-chunk enforcement,
//! tRNS transparency keys for Gray (0), RGB (2), and Indexed (3), plus raw `.rgba` fast path.

const std = @import("std");
const frame_mod = @import("frame.zig");
const png_enc = @import("png_enc.zig");

const FrameView = frame_mod.FrameView;
const PNG_SIGNATURE = png_enc.PNG_SIGNATURE;

pub const MAX_DIMENSION: u32 = 16384;
pub const MAX_RGBA_BYTES: usize = 256 * 1024 * 1024;

pub const DecodeError = error{
    InvalidSignature,
    TruncatedChunk,
    BadCrc,
    BadAdler32,
    MissingIhdr,
    MissingIdat,
    MissingIend,
    InvalidChunkOrder,
    UnknownCriticalChunk,
    InvalidDimensions,
    ImageTooLarge,
    UnsupportedFormat,
    MissingPalette,
    BadZlibHeader,
    DecompressFailed,
    BadScanlineSize,
    InvalidFilterType,
    RawSizeMismatch,
    InvalidRawDimensions,
};

pub const Dimensions = struct { width: u32, height: u32 };

pub const DecodedFrame = struct {
    width: u32,
    height: u32,
    pixels: []u8,

    pub fn view(self: *const DecodedFrame) FrameView {
        return FrameView.init(self.width, self.height, self.pixels);
    }

    pub fn deinit(self: *DecodedFrame, gpa: std.mem.Allocator) void {
        gpa.free(self.pixels);
        self.* = undefined;
    }
};

pub fn isPng(bytes: []const u8) bool {
    return bytes.len >= 8 and std.mem.eql(u8, bytes[0..8], &PNG_SIGNATURE);
}

inline fn readBe32(src: *const [4]u8) u32 {
    return std.mem.readInt(u32, src, .big);
}

fn checkedRgbaBytes(width: u32, height: u32) DecodeError!usize {
    if (width == 0 or height == 0) return error.InvalidDimensions;
    if (width > MAX_DIMENSION or height > MAX_DIMENSION) return error.ImageTooLarge;
    const total: u64 = @as(u64, width) * @as(u64, height) * 4;
    if (total > MAX_RGBA_BYTES or total > std.math.maxInt(usize)) return error.ImageTooLarge;
    return @intCast(total);
}

/// Parses `<width>x<height>` (case-insensitive `x`) into validated `Dimensions`.
pub fn parseDimensions(spec: []const u8) DecodeError!Dimensions {
    const sep = std.mem.indexOfAny(u8, spec, "xX") orelse return error.InvalidRawDimensions;
    if (sep == 0 or sep + 1 >= spec.len) return error.InvalidRawDimensions;
    const w = std.fmt.parseInt(u32, spec[0..sep], 10) catch return error.InvalidRawDimensions;
    const h = std.fmt.parseInt(u32, spec[sep + 1 ..], 10) catch return error.InvalidRawDimensions;
    _ = try checkedRgbaBytes(w, h);
    return .{ .width = w, .height = h };
}

/// Extracts `<width>x<height>` from a path basename such as `frame0_320x180.rgba` or `128x96.rgba`.
pub fn parseDimensionsFromPath(path: []const u8) ?Dimensions {
    const base = std.fs.path.basename(path);
    const stem = if (std.mem.lastIndexOfScalar(u8, base, '.')) |dot| base[0..dot] else base;
    if (parseDimensions(stem)) |d| return d else |_| {}
    var it = std.mem.tokenizeAny(u8, stem, "_-.");
    var last: ?Dimensions = null;
    while (it.next()) |tok| {
        if (parseDimensions(tok)) |d| last = d else |_| {}
    }
    return last;
}

/// Fast-path decoder for raw tightly-packed RGBA8 byte buffers.
pub fn decodeRawRgba(
    gpa: std.mem.Allocator,
    width: u32,
    height: u32,
    bytes: []const u8,
) (DecodeError || std.mem.Allocator.Error)!DecodedFrame {
    const expected = try checkedRgbaBytes(width, height);
    if (bytes.len != expected) return error.RawSizeMismatch;
    return .{ .width = width, .height = height, .pixels = try gpa.dupe(u8, bytes) };
}

inline fn paethPredictor(a: u8, b: u8, c: u8) u8 {
    const p: i32 = @as(i32, a) + @as(i32, b) - @as(i32, c);
    const pa: u32 = @abs(p - @as(i32, a));
    const pb: u32 = @abs(p - @as(i32, b));
    const pc: u32 = @abs(p - @as(i32, c));
    if (pa <= pb and pa <= pc) return a;
    if (pb <= pc) return b;
    return c;
}

fn unfilterRow(filter_type: u8, src: []const u8, dst: []u8, prev: ?[]const u8, bpp: usize) DecodeError!void {
    switch (filter_type) {
        0 => @memcpy(dst, src),
        1 => for (0..src.len) |i| {
            dst[i] = src[i] +% (if (i >= bpp) dst[i - bpp] else 0);
        },
        2 => if (prev) |p| {
            for (0..src.len) |i| dst[i] = src[i] +% p[i];
        } else @memcpy(dst, src),
        3 => for (0..src.len) |i| {
            const left: u16 = if (i >= bpp) dst[i - bpp] else 0;
            const up: u16 = if (prev) |p| p[i] else 0;
            dst[i] = src[i] +% @as(u8, @intCast((left + up) >> 1));
        },
        4 => for (0..src.len) |i| {
            const left: u8 = if (i >= bpp) dst[i - bpp] else 0;
            const up: u8 = if (prev) |p| p[i] else 0;
            const up_left: u8 = if (prev) |p| (if (i >= bpp) p[i - bpp] else 0) else 0;
            dst[i] = src[i] +% paethPredictor(left, up, up_left);
        },
        else => return error.InvalidFilterType,
    }
}

fn expandRowToRgba(
    color_type: u8,
    width: u32,
    row: []const u8,
    dst: []u8,
    palette: ?[]const u8,
    trns: ?[]const u8,
) DecodeError!void {
    switch (color_type) {
        6 => @memcpy(dst, row),
        2 => {
            const has_key = if (trns) |t| t.len == 6 else false;
            const kr: u16 = if (has_key) std.mem.readInt(u16, trns.?[0..2], .big) else 0xFFFF;
            const kg: u16 = if (has_key) std.mem.readInt(u16, trns.?[2..4], .big) else 0xFFFF;
            const kb: u16 = if (has_key) std.mem.readInt(u16, trns.?[4..6], .big) else 0xFFFF;
            for (0..width) |x| {
                const r = row[x * 3];
                const g = row[x * 3 + 1];
                const b = row[x * 3 + 2];
                const a: u8 = if (has_key and r == kr and g == kg and b == kb) 0 else 255;
                dst[x * 4 ..][0..4].* = .{ r, g, b, a };
            }
        },
        0 => {
            const has_key = if (trns) |t| t.len == 2 else false;
            const kg: u16 = if (has_key) std.mem.readInt(u16, trns.?[0..2], .big) else 0xFFFF;
            for (0..width) |x| {
                const v = row[x];
                const a: u8 = if (has_key and v == kg) 0 else 255;
                dst[x * 4 ..][0..4].* = .{ v, v, v, a };
            }
        },
        4 => for (0..width) |x| {
            const v = row[x * 2];
            dst[x * 4 ..][0..4].* = .{ v, v, v, row[x * 2 + 1] };
        },
        3 => {
            const pal = palette orelse return error.MissingPalette;
            const entries = pal.len / 3;
            for (0..width) |x| {
                const idx = row[x];
                if (idx >= entries) return error.MissingPalette;
                const a: u8 = if (trns) |t| (if (idx < t.len) t[idx] else 255) else 255;
                dst[x * 4 ..][0..4].* = .{ pal[@as(usize, idx) * 3], pal[@as(usize, idx) * 3 + 1], pal[@as(usize, idx) * 3 + 2], a };
            }
        },
        else => return error.UnsupportedFormat,
    }
}

fn inflateZlibExact(
    gpa: std.mem.Allocator,
    zlib_bytes: []const u8,
    expected_len: usize,
) (DecodeError || std.mem.Allocator.Error)![]u8 {
    if (zlib_bytes.len < 6) return error.BadZlibHeader;
    const cmf: u16 = zlib_bytes[0];
    const flg: u16 = zlib_bytes[1];
    if ((cmf & 0x0F) != 8 or (cmf >> 4) > 7 or ((cmf * 256 + flg) % 31) != 0 or (flg & 0x20) != 0) {
        return error.BadZlibHeader;
    }

    const window = try gpa.alloc(u8, std.compress.flate.max_window_len);
    defer gpa.free(window);

    var in_reader: std.Io.Reader = .fixed(zlib_bytes);
    var decomp: std.compress.flate.Decompress = .init(&in_reader, .zlib, window);
    var aw = try std.Io.Writer.Allocating.initCapacity(gpa, expected_len);
    errdefer aw.deinit();

    var total: usize = 0;
    while (true) {
        const cap_left = (expected_len + 1) - total;
        if (cap_left == 0) return error.BadScanlineSize;
        const prev_seek = in_reader.seek;
        const n = decomp.reader.stream(&aw.writer, .limited(cap_left)) catch |err| switch (err) {
            error.EndOfStream => break,
            error.WriteFailed => return error.OutOfMemory,
            error.ReadFailed => return error.DecompressFailed,
        };
        if (n == 0) {
            const has_buffered = decomp.reader.end > decomp.reader.seek;
            if (!has_buffered and decomp.state == .end) break;
            // Fail closed if stream neither buffered output nor advanced input (prevents 100% CPU hang).
            if (!has_buffered and in_reader.seek <= prev_seek) return error.DecompressFailed;
            continue;
        }
        total += n;
        if (total > expected_len) return error.BadScanlineSize;
    }
    if (decomp.state != .end) return error.DecompressFailed;
    if (total != expected_len) return error.BadScanlineSize;

    const raw = try aw.toOwnedSlice();
    errdefer gpa.free(raw);

    // Explicitly verify exact RFC 1950 Adler-32 trailer checksum parsed from the zlib footer.
    var adler: png_enc.Adler32 = .{};
    adler.update(raw);
    if (adler.final() != decomp.container_metadata.zlib.adler) return error.BadAdler32;
    return raw;
}

/// Decodes an 8-bit non-interlaced PNG byte slice (RGB, RGBA, Gray, GrayA, or Indexed) to RGBA8.
pub fn decodePng(
    gpa: std.mem.Allocator,
    bytes: []const u8,
) (DecodeError || std.mem.Allocator.Error)!DecodedFrame {
    if (!isPng(bytes)) return error.InvalidSignature;

    var pos: usize = 8;
    var chunk_index: usize = 0;
    var saw_ihdr = false;
    var saw_plte = false;
    var saw_trns = false;
    var saw_idat = false;
    var idat_ended = false;
    var saw_iend = false;
    var width: u32 = 0;
    var height: u32 = 0;
    var color_type: u8 = 0;
    var palette: ?[]const u8 = null;
    var trns: ?[]const u8 = null;
    var first_idat: ?[]const u8 = null;
    var idat_concat: std.ArrayList(u8) = .empty;
    defer idat_concat.deinit(gpa);

    while (pos < bytes.len) {
        if (pos + 12 > bytes.len) return error.TruncatedChunk;
        const length = readBe32(bytes[pos..][0..4]);
        const data_start = pos + 8;
        const data_end = data_start + @as(usize, length);
        if (data_end + 4 > bytes.len) return error.TruncatedChunk;
        if (readBe32(bytes[data_end..][0..4]) != png_enc.crc32(bytes[pos + 4 .. data_end])) return error.BadCrc;

        const ctype = bytes[pos + 4 .. data_start];
        const data = bytes[data_start..data_end];
        pos = data_end + 4;

        if (chunk_index == 0 and !std.mem.eql(u8, ctype, "IHDR")) return error.InvalidChunkOrder;
        chunk_index += 1;

        if (std.mem.eql(u8, ctype, "IHDR")) {
            if (saw_ihdr) return error.InvalidChunkOrder;
            if (data.len != 13) return error.MissingIhdr;
            width = readBe32(data[0..4]);
            height = readBe32(data[4..8]);
            color_type = data[9];
            if (data[8] != 8 or data[10] != 0 or data[11] != 0 or data[12] != 0) return error.UnsupportedFormat;
            saw_ihdr = true;
        } else if (std.mem.eql(u8, ctype, "PLTE")) {
            if (!saw_ihdr or saw_plte or saw_idat) return error.InvalidChunkOrder;
            if (color_type == 0 or color_type == 4) return error.InvalidChunkOrder;
            if (data.len == 0 or data.len > 768 or (data.len % 3) != 0) return error.MissingPalette;
            palette = data;
            saw_plte = true;
        } else if (std.mem.eql(u8, ctype, "tRNS")) {
            if (!saw_ihdr or saw_trns or saw_idat) return error.InvalidChunkOrder;
            if (color_type == 4 or color_type == 6) return error.InvalidChunkOrder;
            if (color_type == 3 and (!saw_plte or data.len > palette.?.len / 3)) return error.InvalidChunkOrder;
            if (color_type == 0 and data.len != 2) return error.InvalidChunkOrder;
            if (color_type == 2 and data.len != 6) return error.InvalidChunkOrder;
            trns = data;
            saw_trns = true;
        } else if (std.mem.eql(u8, ctype, "IDAT")) {
            if (!saw_ihdr or idat_ended) return error.InvalidChunkOrder;
            saw_idat = true;
            if (first_idat == null and idat_concat.items.len == 0) {
                first_idat = data;
            } else {
                if (first_idat) |prev_idat| {
                    try idat_concat.appendSlice(gpa, prev_idat);
                    first_idat = null;
                }
                try idat_concat.appendSlice(gpa, data);
            }
        } else if (std.mem.eql(u8, ctype, "IEND")) {
            if (!saw_ihdr) return error.MissingIhdr;
            if (!saw_idat) return error.MissingIdat;
            if (data.len != 0) return error.MissingIend;
            saw_iend = true;
            break;
        } else {
            // Reject unknown critical chunks (RFC 2083 bit 5 of first byte == 0 -> critical).
            if ((ctype[0] & 0x20) == 0) return error.UnknownCriticalChunk;
            if (saw_idat) idat_ended = true;
        }
    }

    if (!saw_ihdr) return error.MissingIhdr;
    if (!saw_iend) return error.MissingIend;
    const zlib_bytes: []const u8 = if (idat_concat.items.len > 0) idat_concat.items else first_idat orelse return error.MissingIdat;

    const rgba_bytes = try checkedRgbaBytes(width, height);
    const bpp: usize = switch (color_type) {
        0, 3 => 1,
        4 => 2,
        2 => 3,
        6 => 4,
        else => return error.UnsupportedFormat,
    };
    if (color_type == 3 and palette == null) return error.MissingPalette;

    const row_bytes = @as(usize, width) * bpp;
    const scanline_bytes = 1 + row_bytes;
    const raw = try inflateZlibExact(gpa, zlib_bytes, scanline_bytes * @as(usize, height));
    defer gpa.free(raw);

    const pixels = try gpa.alloc(u8, rgba_bytes);
    errdefer gpa.free(pixels);
    const cur_row = try gpa.alloc(u8, row_bytes);
    defer gpa.free(cur_row);
    const prev_row = try gpa.alloc(u8, row_bytes);
    defer gpa.free(prev_row);

    for (0..height) |y| {
        const line = raw[y * scanline_bytes ..][0..scanline_bytes];
        try unfilterRow(line[0], line[1..], cur_row, if (y == 0) null else prev_row, bpp);
        try expandRowToRgba(color_type, width, cur_row, pixels[y * @as(usize, width) * 4 ..][0 .. @as(usize, width) * 4], palette, trns);
        @memcpy(prev_row, cur_row);
    }
    return .{ .width = width, .height = height, .pixels = pixels };
}
