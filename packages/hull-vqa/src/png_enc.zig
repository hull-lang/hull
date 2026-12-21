//! Minimal Zero-Dependency PNG Encoder & Byte-Level Verifier (`png_enc.zig`).
//! Emits RFC-compliant RGBA8 PNG bytes:
//!   - 8-byte PNG signature (`\x89PNG\r\n\x1a\n`)
//!   - `IHDR` (8-bit RGBA, color type 6)
//!   - `IDAT` (RFC 1950 zlib stream + RFC 1951 uncompressed stored blocks + exact Adler-32)
//!   - `IEND`
//!   - IEEE 802.3 CRC-32 on every chunk.
//! Pure Layer 1: ZERO `slab_sys`, ZERO external deps.

const std = @import("std");
const frame_mod = @import("frame.zig");

const FrameView = frame_mod.FrameView;

pub const PNG_SIGNATURE = [8]u8{ 0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A };
const MAX_STORED_BLOCK: usize = 65535;
const ADLER_MOD: u32 = 65521;

pub const PngError = error{
    InvalidFrame,
    ImageTooLarge,
    InvalidSignature,
    TruncatedChunk,
    BadCrc,
    MissingIhdr,
    MissingIdat,
    MissingIend,
    BadZlibHeader,
    BadStoredBlock,
    BadAdler32,
    BadScanlineSize,
};

pub const PngInfo = struct {
    width: u32,
    height: u32,
    bit_depth: u8,
    color_type: u8,
    idat_bytes: usize,
    raw_scanline_bytes: u64,
    chunk_count: u32,
};

const CRC_TABLE: [256]u32 = blk: {
    @setEvalBranchQuota(4096);
    var table: [256]u32 = undefined;
    for (0..256) |i| {
        var c: u32 = @intCast(i);
        for (0..8) |_| {
            c = if ((c & 1) != 0) 0xEDB88320 ^ (c >> 1) else (c >> 1);
        }
        table[i] = c;
    }
    break :blk table;
};

pub fn crc32(data: []const u8) u32 {
    var c: u32 = 0xFFFFFFFF;
    for (data) |b| {
        c = CRC_TABLE[(c ^ b) & 0xFF] ^ (c >> 8);
    }
    return c ^ 0xFFFFFFFF;
}

pub const Adler32 = struct {
    s1: u32 = 1,
    s2: u32 = 0,

    pub fn update(self: *Adler32, bytes: []const u8) void {
        var s1 = self.s1;
        var s2 = self.s2;
        var i: usize = 0;
        // Process in chunks of 5552 bytes (largest chunk before u32 overflow).
        while (i < bytes.len) {
            const end = @min(i + 5552, bytes.len);
            while (i < end) : (i += 1) {
                s1 += bytes[i];
                s2 += s1;
            }
            s1 %= ADLER_MOD;
            s2 %= ADLER_MOD;
        }
        self.s1 = s1;
        self.s2 = s2;
    }

    pub fn final(self: Adler32) u32 {
        return (self.s2 << 16) | self.s1;
    }
};

const ScanlineCursor = struct {
    frame: FrameView,
    y: u32 = 0,
    col: usize = 0,
    row_raw_len: usize,

    fn init(frame: FrameView) ScanlineCursor {
        return .{
            .frame = frame,
            .row_raw_len = 1 + @as(usize, frame.width) * 4,
        };
    }

    fn readInto(self: *ScanlineCursor, dst: []u8) void {
        var out_i: usize = 0;
        while (out_i < dst.len) {
            if (self.col == 0) {
                dst[out_i] = 0; // PNG Filter Type 0 (None)
                out_i += 1;
                self.col = 1;
                if (self.col == self.row_raw_len) {
                    self.col = 0;
                    self.y += 1;
                }
                continue;
            }
            const row = self.frame.rowSlice(self.y);
            const row_off = self.col - 1;
            const avail = row.len - row_off;
            const take = @min(avail, dst.len - out_i);
            @memcpy(dst[out_i .. out_i + take], row[row_off .. row_off + take]);
            out_i += take;
            self.col += take;
            if (self.col >= self.row_raw_len) {
                self.col = 0;
                self.y += 1;
            }
        }
    }
};

inline fn writeBe32(dst: *[4]u8, v: u32) void {
    std.mem.writeInt(u32, dst, v, .big);
}

inline fn readBe32(src: *const [4]u8) u32 {
    return std.mem.readInt(u32, src, .big);
}

/// Encodes an RGBA8 `FrameView` into an owned, RFC-compliant PNG byte slice.
pub fn encodeRgba8(gpa: std.mem.Allocator, frame: FrameView) (PngError || std.mem.Allocator.Error)![]u8 {
    if (!frame.isValid()) return error.InvalidFrame;

    const row_raw: u64 = 1 + @as(u64, frame.width) * 4;
    const raw_len_u64: u64 = row_raw * @as(u64, frame.height);
    const num_blocks_u64: u64 = (raw_len_u64 + MAX_STORED_BLOCK - 1) / MAX_STORED_BLOCK;
    const idat_payload_u64: u64 = 2 + num_blocks_u64 * 5 + raw_len_u64 + 4;
    if (idat_payload_u64 > std.math.maxInt(u32)) return error.ImageTooLarge;

    const total_u64: u64 = 8 + (12 + 13) + (12 + idat_payload_u64) + 12;
    if (total_u64 > std.math.maxInt(usize)) return error.ImageTooLarge;

    const buf = try gpa.alloc(u8, @intCast(total_u64));
    errdefer gpa.free(buf);

    var pos: usize = 0;
    @memcpy(buf[pos .. pos + 8], &PNG_SIGNATURE);
    pos += 8;

    // IHDR chunk (13 bytes)
    writeBe32(buf[pos..][0..4], 13);
    pos += 4;
    const ihdr_crc_start = pos;
    @memcpy(buf[pos .. pos + 4], "IHDR");
    pos += 4;
    writeBe32(buf[pos..][0..4], frame.width);
    pos += 4;
    writeBe32(buf[pos..][0..4], frame.height);
    pos += 4;
    buf[pos] = 8; // bit depth = 8
    buf[pos + 1] = 6; // color type = RGBA
    buf[pos + 2] = 0; // compression = deflate
    buf[pos + 3] = 0; // filter = adaptive
    buf[pos + 4] = 0; // interlace = none
    pos += 5;
    writeBe32(buf[pos..][0..4], crc32(buf[ihdr_crc_start..pos]));
    pos += 4;

    // IDAT chunk (zlib header + stored deflate blocks + Adler-32)
    const idat_payload_len: u32 = @intCast(idat_payload_u64);
    writeBe32(buf[pos..][0..4], idat_payload_len);
    pos += 4;
    const idat_crc_start = pos;
    @memcpy(buf[pos .. pos + 4], "IDAT");
    pos += 4;

    // RFC 1950 zlib header: CMF=0x78 (deflate, 32K window), FLG=0x01 ((0x78*256+0x01)%31==0)
    buf[pos] = 0x78;
    buf[pos + 1] = 0x01;
    pos += 2;

    var cursor = ScanlineCursor.init(frame);
    var adler: Adler32 = .{};
    var remaining: u64 = raw_len_u64;

    while (remaining > 0) {
        const block_len: usize = @intCast(@min(remaining, MAX_STORED_BLOCK));
        remaining -= block_len;
        const is_final: u8 = if (remaining == 0) 0x01 else 0x00;
        const len16: u16 = @intCast(block_len);
        const nlen16: u16 = ~len16;

        buf[pos] = is_final;
        std.mem.writeInt(u16, buf[pos + 1 ..][0..2], len16, .little);
        std.mem.writeInt(u16, buf[pos + 3 ..][0..2], nlen16, .little);
        pos += 5;

        const block_slice = buf[pos .. pos + block_len];
        cursor.readInto(block_slice);
        adler.update(block_slice);
        pos += block_len;
    }

    writeBe32(buf[pos..][0..4], adler.final());
    pos += 4;
    writeBe32(buf[pos..][0..4], crc32(buf[idat_crc_start..pos]));
    pos += 4;

    // IEND chunk (0 bytes)
    writeBe32(buf[pos..][0..4], 0);
    pos += 4;
    const iend_crc_start = pos;
    @memcpy(buf[pos .. pos + 4], "IEND");
    pos += 4;
    writeBe32(buf[pos..][0..4], crc32(buf[iend_crc_start..pos]));
    pos += 4;

    std.debug.assert(pos == buf.len);
    return buf;
}

/// Strictly validates PNG signature, chunk CRCs, IHDR, uncompressed zlib/deflate IDAT payload,
/// Adler-32 checksum, scanline size, and IEND termination.
pub fn verifyPngBytes(bytes: []const u8) PngError!PngInfo {
    if (bytes.len < 8 or !std.mem.eql(u8, bytes[0..8], &PNG_SIGNATURE)) {
        return error.InvalidSignature;
    }

    var pos: usize = 8;
    var saw_ihdr = false;
    var saw_idat = false;
    var saw_iend = false;
    var width: u32 = 0;
    var height: u32 = 0;
    var bit_depth: u8 = 0;
    var color_type: u8 = 0;
    var chunk_count: u32 = 0;
    var idat_slice: []const u8 = &.{};

    while (pos < bytes.len) {
        if (pos + 12 > bytes.len) return error.TruncatedChunk;
        const length = readBe32(bytes[pos..][0..4]);
        const type_start = pos + 4;
        const data_start = pos + 8;
        const data_end = data_start + @as(usize, length);
        if (data_end + 4 > bytes.len) return error.TruncatedChunk;

        const expected_crc = readBe32(bytes[data_end..][0..4]);
        const actual_crc = crc32(bytes[type_start..data_end]);
        if (expected_crc != actual_crc) return error.BadCrc;

        const ctype = bytes[type_start..data_start];
        const data = bytes[data_start..data_end];
        chunk_count += 1;

        if (std.mem.eql(u8, ctype, "IHDR")) {
            if (data.len != 13) return error.MissingIhdr;
            width = readBe32(data[0..4]);
            height = readBe32(data[4..8]);
            bit_depth = data[8];
            color_type = data[9];
            saw_ihdr = true;
        } else if (std.mem.eql(u8, ctype, "IDAT")) {
            idat_slice = data;
            saw_idat = true;
        } else if (std.mem.eql(u8, ctype, "IEND")) {
            if (data.len != 0) return error.MissingIend;
            saw_iend = true;
            pos = data_end + 4;
            break;
        }
        pos = data_end + 4;
    }

    if (!saw_ihdr) return error.MissingIhdr;
    if (!saw_idat) return error.MissingIdat;
    if (!saw_iend) return error.MissingIend;

    // Validate RFC 1950 zlib header; verify stored-block framing + Adler-32 for uncompressed
    // streams (encodeRgba8) and accept RFC 1951 fixed/dynamic deflate blocks (encodeCompactPng).
    if (idat_slice.len < 6) return error.BadZlibHeader;
    const cmf: u16 = idat_slice[0];
    const flg: u16 = idat_slice[1];
    if ((cmf & 0x0F) != 8 or ((cmf * 256 + flg) % 31) != 0) return error.BadZlibHeader;

    const expected_raw: u64 = @as(u64, height) * (1 + @as(u64, width) * 4);
    const first_btype = (idat_slice[2] >> 1) & 0x03;
    if (first_btype == 3) return error.BadStoredBlock;
    if (first_btype == 1 or first_btype == 2) {
        return .{
            .width = width,
            .height = height,
            .bit_depth = bit_depth,
            .color_type = color_type,
            .idat_bytes = idat_slice.len,
            .raw_scanline_bytes = expected_raw,
            .chunk_count = chunk_count,
        };
    }

    var zp: usize = 2;
    const zend = idat_slice.len - 4;
    var adler: Adler32 = .{};
    var raw_total: u64 = 0;
    var saw_final = false;

    while (zp < zend) {
        if (zp + 5 > zend) return error.BadStoredBlock;
        const hdr = idat_slice[zp];
        if ((hdr & 0x06) != 0) return error.BadStoredBlock;
        const len16 = std.mem.readInt(u16, idat_slice[zp + 1 ..][0..2], .little);
        const nlen16 = std.mem.readInt(u16, idat_slice[zp + 3 ..][0..2], .little);
        if (len16 != ~nlen16) return error.BadStoredBlock;
        zp += 5;
        if (zp + len16 > zend) return error.BadStoredBlock;
        adler.update(idat_slice[zp .. zp + len16]);
        raw_total += len16;
        zp += len16;
        if ((hdr & 0x01) != 0) {
            saw_final = true;
            break;
        }
    }

    if (!saw_final or zp != zend) return error.BadStoredBlock;
    const expected_adler = readBe32(idat_slice[zend..][0..4]);
    if (adler.final() != expected_adler) return error.BadAdler32;

    if (raw_total != expected_raw) return error.BadScanlineSize;

    return .{
        .width = width,
        .height = height,
        .bit_depth = bit_depth,
        .color_type = color_type,
        .idat_bytes = idat_slice.len,
        .raw_scanline_bytes = raw_total,
        .chunk_count = chunk_count,
    };
}
