//! Immutable cross-platform `.sst` / `.bsst` table (zero `mmap`, positional reads only).
//! Binary layout (all integers little-endian):
//!   Header (16B):  magic="BSST" (4B), version=1 (u16), flags=0 (u16),
//!                  entry_count (u32), index_offset (u32)
//!   Payloads:      contiguous raw value bytes starting at offset 16
//!   Sorted Index:  at `index_offset`, `entry_count * 40` bytes sorted asc by digest:
//!                  digest ([32]u8), val_offset (u32), val_len (u32)
//!   Footer (32B):  BLAKE3 checksum of bytes `[0 .. file_len - 32]`

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const fs_safe = @import("fs_safe.zig");

pub const magic: [4]u8 = "BSST".*;
pub const format_version: u16 = 1;
pub const header_size: usize = 16;
pub const index_entry_size: usize = 40;
pub const footer_size: usize = 32;
pub const min_file_size: usize = header_size + footer_size;
pub const max_file_size: u64 = 256 * 1024 * 1024;
pub const max_entry_count: u32 = @intCast((max_file_size - min_file_size) / index_entry_size);

const small_file_threshold: usize = 8192;
const stream_chunk_size: usize = 32 * 1024;

pub const SstError = error{
    CorruptSst,
    SstTooLarge,
};

pub const IndexEntry = struct {
    digest: [32]u8,
    val_offset: u32,
    val_len: u32,
};

pub const WriteEntry = struct {
    digest: [32]u8,
    payload: []const u8,
};

const Header = struct {
    entry_count: u32,
    index_offset: u32,
    index_bytes: usize,
};

pub fn lessThanWriteEntry(_: void, a: WriteEntry, b: WriteEntry) bool {
    return std.mem.order(u8, &a.digest, &b.digest) == .lt;
}

pub const SstReader = struct {
    file: sys.File,
    entries: []IndexEntry,
    file_size: u64,
    index_offset: u32,

    pub fn open(io: Io, gpa: std.mem.Allocator, path: []const u8) !SstReader {
        const opened = try fs_safe.openRegularFilePath(io, path);
        return openFromOpened(io, gpa, opened);
    }

    pub fn openInDir(io: Io, gpa: std.mem.Allocator, dir: Io.Dir, name: []const u8) !SstReader {
        const opened = try fs_safe.openRegularFileInDir(io, dir, name);
        return openFromOpened(io, gpa, opened);
    }

    fn openFromOpened(io: Io, gpa: std.mem.Allocator, opened: fs_safe.OpenedFile) !SstReader {
        const file = opened.file;
        errdefer sys.closeFile(io, file);

        const file_len = opened.size;
        if (file_len < min_file_size or file_len > max_file_size) {
            return error.CorruptSst;
        }

        if (file_len <= small_file_threshold) {
            var stack_buf: [small_file_threshold]u8 = undefined;
            const buf = stack_buf[0..@intCast(file_len)];
            if (try sys.readPositionalAll(io, file, buf, 0) != buf.len) {
                return error.CorruptSst;
            }
            const hdr = try parseAndValidateHeader(buf[0..header_size], file_len);
            const checksum_off = buf.len - footer_size;
            var actual: [32]u8 = undefined;
            std.crypto.hash.Blake3.hash(buf[0..checksum_off], &actual, .{});
            if (!std.mem.eql(u8, &actual, buf[checksum_off..])) {
                return error.CorruptSst;
            }
            const raw_idx = buf[hdr.index_offset..checksum_off];
            const entries = try parseIndex(gpa, raw_idx, hdr.entry_count, hdr.index_offset);
            return .{
                .file = file,
                .entries = entries,
                .file_size = file_len,
                .index_offset = hdr.index_offset,
            };
        }

        var hdr_buf: [header_size]u8 = undefined;
        if (try sys.readPositionalAll(io, file, &hdr_buf, 0) != header_size) {
            return error.CorruptSst;
        }
        const hdr = try parseAndValidateHeader(&hdr_buf, file_len);
        const checksum_off = file_len - footer_size;

        const raw_idx = try gpa.alloc(u8, hdr.index_bytes);
        defer gpa.free(raw_idx);

        // Single-pass BLAKE3 verification: hashes the exact header, payload chunks,
        // and index bytes that are parsed (eliminates double-read & TOCTOU).
        try verifyAndReadIndex(io, file, &hdr_buf, hdr.index_offset, raw_idx, checksum_off);

        const entries = try parseIndex(gpa, raw_idx, hdr.entry_count, hdr.index_offset);
        return .{
            .file = file,
            .entries = entries,
            .file_size = file_len,
            .index_offset = hdr.index_offset,
        };
    }

    pub fn deinit(self: *SstReader, io: Io, gpa: std.mem.Allocator) void {
        gpa.free(self.entries);
        sys.closeFile(io, self.file);
        self.* = undefined;
    }

    /// Pure O(log N) binary search over the sorted in-RAM digest index.
    pub fn find(self: *const SstReader, digest: [32]u8) ?IndexEntry {
        var lo: usize = 0;
        var hi: usize = self.entries.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            switch (std.mem.order(u8, &self.entries[mid].digest, &digest)) {
                .lt => lo = mid + 1,
                .gt => hi = mid,
                .eq => return self.entries[mid],
            }
        }
        return null;
    }

    /// Positional read of a bounds-checked index entry (caller frees returned slice).
    pub fn readEntry(self: *const SstReader, io: Io, gpa: std.mem.Allocator, entry: IndexEntry) ![]u8 {
        if (entry.val_offset < header_size) return error.CorruptSst;
        const val_end = std.math.add(u64, entry.val_offset, entry.val_len) catch return error.CorruptSst;
        if (val_end > self.index_offset or val_end > self.file_size) return error.CorruptSst;

        const out = try gpa.alloc(u8, entry.val_len);
        errdefer gpa.free(out);
        if (entry.val_len == 0) return out;
        if (try sys.readPositionalAll(io, self.file, out, entry.val_offset) != entry.val_len) {
            return error.CorruptSst;
        }
        return out;
    }

    /// 1 RAM binary search + 1 positional read (`pread` / Windows `OVERLAPPED`).
    pub fn get(self: *const SstReader, io: Io, gpa: std.mem.Allocator, digest: [32]u8) !?[]u8 {
        const entry = self.find(digest) orelse return null;
        return try self.readEntry(io, gpa, entry);
    }
};

pub fn parseAndValidateHeader(buf: *const [header_size]u8, file_len: u64) SstError!Header {
    if (file_len < min_file_size or file_len > max_file_size) return error.CorruptSst;
    if (!std.mem.eql(u8, buf[0..4], &magic)) return error.CorruptSst;

    const version = std.mem.readInt(u16, buf[4..6], .little);
    const flags = std.mem.readInt(u16, buf[6..8], .little);
    if (version != format_version or flags != 0) return error.CorruptSst;

    const entry_count = std.mem.readInt(u32, buf[8..12], .little);
    const index_offset = std.mem.readInt(u32, buf[12..16], .little);
    if (entry_count > max_entry_count) return error.CorruptSst;
    if (index_offset < header_size or index_offset > file_len - footer_size) return error.CorruptSst;

    const index_bytes_u64 = std.math.mul(u64, entry_count, index_entry_size) catch return error.CorruptSst;
    const idx_end = std.math.add(u64, index_offset, index_bytes_u64) catch return error.CorruptSst;
    const expected_len = std.math.add(u64, idx_end, footer_size) catch return error.CorruptSst;
    if (file_len != expected_len) return error.CorruptSst;

    const index_bytes = std.math.cast(usize, index_bytes_u64) orelse return error.CorruptSst;
    return .{
        .entry_count = entry_count,
        .index_offset = index_offset,
        .index_bytes = index_bytes,
    };
}

fn verifyAndReadIndex(
    io: Io,
    file: sys.File,
    hdr_buf: *const [header_size]u8,
    index_offset: u32,
    raw_idx: []u8,
    checksum_off: u64,
) !void {
    var hasher = std.crypto.hash.Blake3.init(.{});
    hasher.update(hdr_buf);

    var chunk: [stream_chunk_size]u8 = undefined;
    var off: u64 = header_size;
    while (off < index_offset) {
        const rem = @as(u64, index_offset) - off;
        const to_read: usize = @intCast(@min(rem, chunk.len));
        if (try sys.readPositionalAll(io, file, chunk[0..to_read], off) != to_read) {
            return error.CorruptSst;
        }
        hasher.update(chunk[0..to_read]);
        off += to_read;
    }

    if (raw_idx.len > 0) {
        if (try sys.readPositionalAll(io, file, raw_idx, index_offset) != raw_idx.len) {
            return error.CorruptSst;
        }
        hasher.update(raw_idx);
    }

    var expected: [32]u8 = undefined;
    if (try sys.readPositionalAll(io, file, &expected, checksum_off) != footer_size) {
        return error.CorruptSst;
    }
    var actual: [32]u8 = undefined;
    hasher.final(&actual);
    if (!std.mem.eql(u8, &actual, &expected)) return error.CorruptSst;
}

pub fn parseIndex(
    gpa: std.mem.Allocator,
    raw_idx: []const u8,
    entry_count: u32,
    index_offset: u32,
) ![]IndexEntry {
    if (entry_count > max_entry_count or index_offset < header_size) return error.CorruptSst;
    const expected_bytes = std.math.mul(usize, entry_count, index_entry_size) catch return error.CorruptSst;
    if (raw_idx.len != expected_bytes) return error.CorruptSst;

    const entries = try gpa.alloc(IndexEntry, entry_count);
    errdefer gpa.free(entries);

    for (0..entry_count) |i| {
        const off = i * index_entry_size;
        const digest = raw_idx[off..][0..32].*;
        const val_offset = std.mem.readInt(u32, raw_idx[off + 32 ..][0..4], .little);
        const val_len = std.mem.readInt(u32, raw_idx[off + 36 ..][0..4], .little);

        if (val_offset < header_size) return error.CorruptSst;
        const val_end = std.math.add(u64, val_offset, val_len) catch return error.CorruptSst;
        if (val_end > index_offset) return error.CorruptSst;
        if (i > 0 and std.mem.order(u8, &entries[i - 1].digest, &digest) != .lt) {
            return error.CorruptSst;
        }
        entries[i] = .{ .digest = digest, .val_offset = val_offset, .val_len = val_len };
    }
    return entries;
}

/// Encode strictly sorted, deduplicated entries into a complete immutable `.sst` image.
pub fn encodeSst(gpa: std.mem.Allocator, sorted_entries: []const WriteEntry) ![]u8 {
    if (sorted_entries.len > max_entry_count) return error.SstTooLarge;
    var payload_bytes: u64 = 0;
    for (sorted_entries, 0..) |e, i| {
        if (i > 0 and std.mem.order(u8, &sorted_entries[i - 1].digest, &e.digest) != .lt) {
            return error.CorruptSst;
        }
        if (e.payload.len > std.math.maxInt(u32)) return error.SstTooLarge;
        payload_bytes = std.math.add(u64, payload_bytes, e.payload.len) catch return error.SstTooLarge;
    }

    const index_off_u64 = std.math.add(u64, header_size, payload_bytes) catch return error.SstTooLarge;
    const index_bytes_u64 = std.math.mul(u64, sorted_entries.len, index_entry_size) catch return error.SstTooLarge;
    const idx_end_u64 = std.math.add(u64, index_off_u64, index_bytes_u64) catch return error.SstTooLarge;
    const total_u64 = std.math.add(u64, idx_end_u64, footer_size) catch return error.SstTooLarge;
    if (total_u64 > max_file_size or total_u64 > std.math.maxInt(u32)) return error.SstTooLarge;

    const buf = try gpa.alloc(u8, @intCast(total_u64));
    errdefer gpa.free(buf);

    @memcpy(buf[0..4], &magic);
    std.mem.writeInt(u16, buf[4..6], format_version, .little);
    std.mem.writeInt(u16, buf[6..8], 0, .little);
    std.mem.writeInt(u32, buf[8..12], @intCast(sorted_entries.len), .little);
    std.mem.writeInt(u32, buf[12..16], @intCast(index_off_u64), .little);

    var val_off: u32 = header_size;
    var idx_off: usize = @intCast(index_off_u64);
    for (sorted_entries) |e| {
        const len_u32: u32 = @intCast(e.payload.len);
        @memcpy(buf[val_off .. val_off + e.payload.len], e.payload);
        @memcpy(buf[idx_off .. idx_off + 32], &e.digest);
        std.mem.writeInt(u32, buf[idx_off + 32 ..][0..4], val_off, .little);
        std.mem.writeInt(u32, buf[idx_off + 36 ..][0..4], len_u32, .little);
        val_off += len_u32;
        idx_off += index_entry_size;
    }

    var checksum: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(buf[0..idx_off], &checksum, .{});
    @memcpy(buf[idx_off .. idx_off + footer_size], &checksum);
    return buf;
}

/// Atomically write an immutable `.sst` file inside a verified directory handle.
pub fn writeSstInDir(
    io: Io,
    gpa: std.mem.Allocator,
    dir: Io.Dir,
    final_name: []const u8,
    unique_suffix: u64,
    sorted_entries: []const WriteEntry,
) !u64 {
    const encoded = try encodeSst(gpa, sorted_entries);
    defer gpa.free(encoded);
    try fs_safe.writeFileAtomicInDir(io, dir, final_name, unique_suffix, encoded);
    return encoded.len;
}

/// Atomically write an immutable `.sst` file via temp file + `fsync` + rename.
pub fn writeSst(
    io: Io,
    gpa: std.mem.Allocator,
    dir_path: []const u8,
    final_path: []const u8,
    unique_suffix: u64,
    sorted_entries: []const WriteEntry,
) !u64 {
    _ = try fs_safe.validateFilePath(final_path);
    const base = std.fs.path.basename(final_path);
    const dir = try fs_safe.ensureRootDir(io, dir_path);
    defer dir.close(io);
    return writeSstInDir(io, gpa, dir, base, unique_suffix, sorted_entries);
}
