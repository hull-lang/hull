//! M124 adversarial BSST / CAS stress suite:
//! 1. 2,000-entry scale, 400 overwrites, reopen & O(log N) binary-search integrity.
//! 2. Multi-segment overlapping compaction, latest-gen precedence & disk size shrink.
//! 3. Corruption & truncation matrix (single-bit flips, forged checksums, truncations,
//!    trailing garbage) across both small (<=4KB) and streaming (>4KB) SST paths.
//! 4. 10x fresh-DebugAllocator scrambled-order 32-byte BLAKE3 serialization determinism.

const std = @import("std");
const sys = @import("hull_sys");
const cas = @import("root.zig");
const sstable = cas.sstable;

fn makeKey(id: u32) [32]u8 {
    var msg: [12]u8 = "m124-key\x00\x00\x00\x00".*;
    std.mem.writeInt(u32, msg[8..12], id, .little);
    var out: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(&msg, &out, .{});
    return out;
}

fn scalePayloadLen(id: u32, gen: u8) usize {
    if (gen == 1) {
        if (id == 0 or id % 257 == 0) return 0;
        if (id == 1 or id % 313 == 0) return 4096;
        return ((@as(usize, id) *% 137 +% 19) % 4096) + 1;
    }
    if (id == 5 or id == 500) return 0;
    if (id == 0 or id == 1995) return 4096;
    return ((@as(usize, id) *% 251 +% 73) % 4096) + 1;
}

fn fillPayload(buf: []u8, id: u32, gen: u8) void {
    var x: u32 = (id *% 0x9e3779b1) ^ (@as(u32, gen) *% 0x85ebca6b) ^ 0x27d4eb2d;
    for (buf) |*b| {
        x = x *% 1664525 +% 1013904223;
        b.* = @truncate(x >> 24);
    }
}

fn hexEncode32(digest: [32]u8) [64]u8 {
    const alphabet = "0123456789abcdef";
    var out: [64]u8 = undefined;
    for (digest, 0..) |b, i| {
        out[i * 2] = alphabet[b >> 4];
        out[i * 2 + 1] = alphabet[b & 0x0f];
    }
    return out;
}

fn rehashFooter(sst: []u8) void {
    const off = sst.len - sstable.footer_size;
    var digest: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(sst[0..off], &digest, .{});
    @memcpy(sst[off..], &digest);
}

fn expectCorruptBytes(io: std.Io, gpa: std.mem.Allocator, path: []const u8, bytes: []const u8) !void {
    try sys.writeFile(io, path, bytes);
    try std.testing.expectError(error.CorruptSst, sstable.SstReader.open(io, gpa, path));
}

fn verifyCorruptionMatrix(io: std.Io, gpa: std.mem.Allocator, path: []const u8, valid: []const u8, expected_entries: usize) !void {
    try sys.writeFile(io, path, valid);
    {
        var ok_reader = try sstable.SstReader.open(io, gpa, path);
        defer ok_reader.deinit(io, gpa);
        try std.testing.expectEqual(expected_entries, ok_reader.entries.len);
    }

    const index_off: usize = std.mem.readInt(u32, valid[12..16], .little);
    const footer_off: usize = valid.len - sstable.footer_size;
    const mid_payload: usize = sstable.header_size + (index_off - sstable.header_size) / 2;
    const ies = sstable.index_entry_size;

    // 1. Single-bit flips: header (magic/version/flags/entry_count/index_offset), payload, index, footer.
    const flip_offsets = [_]usize{
        0, 3, 4, 6, 8, 11, 12, 15,
        sstable.header_size, mid_payload, index_off - 1,
        index_off, index_off + 32, index_off + 36, footer_off - 1,
        footer_off, footer_off + 16, valid.len - 1,
    };
    const work = try gpa.dupe(u8, valid);
    defer gpa.free(work);
    for (flip_offsets) |off| {
        work[off] ^= 0x01;
        try expectCorruptBytes(io, gpa, path, work);
        work[off] ^= 0x01;
    }

    // 2. Forged-checksum semantic corruptions: OOB val_offset, OOB val_len, unsorted & duplicate digests.
    @memcpy(work, valid);
    std.mem.writeInt(u32, work[index_off + 32 ..][0..4], 4, .little);
    rehashFooter(work);
    try expectCorruptBytes(io, gpa, path, work);

    @memcpy(work, valid);
    std.mem.writeInt(u32, work[index_off + 36 ..][0..4], @intCast(index_off), .little);
    rehashFooter(work);
    try expectCorruptBytes(io, gpa, path, work);

    @memcpy(work, valid);
    var tmp: [ies]u8 = undefined;
    @memcpy(&tmp, work[index_off .. index_off + ies]);
    @memcpy(work[index_off .. index_off + ies], work[index_off + ies .. index_off + 2 * ies]);
    @memcpy(work[index_off + ies .. index_off + 2 * ies], &tmp);
    rehashFooter(work);
    try expectCorruptBytes(io, gpa, path, work);

    @memcpy(work, valid);
    @memcpy(work[index_off + ies .. index_off + ies + 32], work[index_off .. index_off + 32]);
    rehashFooter(work);
    try expectCorruptBytes(io, gpa, path, work);

    // 3. Truncations (0 B, 4 B, 15 B, 16 B, half-size, len - 1) and trailing garbage appends.
    for ([_]usize{ 0, 4, 15, sstable.header_size, valid.len / 2, valid.len - 1 }) |n| try expectCorruptBytes(io, gpa, path, valid[0..n]);
    for ([_][]const u8{ &[_]u8{0x00}, &[_]u8{ 0xDE, 0xAD, 0xBE, 0xEF, 0x42 } }) |junk| {
        const appended = try std.mem.concat(gpa, u8, &.{ valid, junk });
        defer gpa.free(appended);
        try expectCorruptBytes(io, gpa, path, appended);
    }
}

test "M124 stress 1: 2000-entry scale, 400 overwrites, reopen & binary-search integrity" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".hull/tmp-m124-scale";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);

    var val_buf: [4096]u8 = undefined;
    var saw_zero = false;
    var saw_4k = false;
    var overwrites: usize = 0;
    {
        var s = try cas.CasSession.open(io, gpa, dir);
        defer s.deinit();
        for (0..2000) |idx| {
            const id: u32 = @intCast(idx);
            const len = scalePayloadLen(id, 1);
            saw_zero = saw_zero or (len == 0);
            saw_4k = saw_4k or (len == 4096);
            fillPayload(val_buf[0..len], id, 1);
            try s.put(makeKey(id), val_buf[0..len]);
        }
        for (0..2000) |idx| {
            if (idx % 5 != 0) continue;
            const id: u32 = @intCast(idx);
            const len = scalePayloadLen(id, 2);
            fillPayload(val_buf[0..len], id, 2);
            try s.put(makeKey(id), val_buf[0..len]);
            overwrites += 1;
        }
        try std.testing.expect(saw_zero and saw_4k and overwrites == 400);
        try s.commit();
        try std.testing.expectEqual(@as(usize, 1), s.activeTableCount());
        try std.testing.expectEqual(@as(usize, 2000), s.tables.items[0].reader.entries.len);
        try std.testing.expect(s.totalDiskBytes() > 4096);
    }

    var reopened = try cas.CasSession.open(io, gpa, dir);
    defer reopened.deinit();
    try std.testing.expectEqual(@as(usize, 1), reopened.activeTableCount());
    const reader = &reopened.tables.items[0].reader;
    try std.testing.expectEqual(@as(usize, 2000), reader.entries.len);
    for (1..reader.entries.len) |i| try std.testing.expectEqual(std.math.Order.lt, std.mem.order(u8, &reader.entries[i - 1].digest, &reader.entries[i].digest));

    var v1_hits: usize = 0;
    var v2_hits: usize = 0;
    for (0..2000) |idx| {
        const id: u32 = @intCast(idx);
        const gen: u8 = if (idx % 5 == 0) 2 else 1;
        const exp_len = scalePayloadLen(id, gen);
        fillPayload(val_buf[0..exp_len], id, gen);
        const key = makeKey(id);
        try std.testing.expect(reader.find(key) != null);
        const got = (try reopened.get(key)).?;
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u8, val_buf[0..exp_len], got);
        if (gen == 2) v2_hits += 1 else v1_hits += 1;
    }
    try std.testing.expect(v2_hits == 400 and v1_hits == 1600);

    for (100_000..100_500) |idx| {
        const absent = makeKey(@intCast(idx));
        try std.testing.expectEqual(@as(?sstable.IndexEntry, null), reader.find(absent));
        try std.testing.expectEqual(@as(?[]u8, null), try reopened.get(absent));
    }
}

test "M124 stress 2: 3-segment overlapping compaction, latest-gen precedence & size shrink" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".hull/tmp-m124-compact";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);

    var val_buf: [1024]u8 = undefined;
    var uncompacted_bytes: u64 = 0;
    var old_names: [3][]u8 = undefined;
    var old_count: usize = 0;
    defer for (old_names[0..old_count]) |n| gpa.free(n);

    {
        var s = try cas.CasSession.openWithConfig(io, gpa, dir, .{ .max_sst_files = 16, .max_total_bytes = 64 * 1024 * 1024 });
        defer s.deinit();
        const ranges = [_]struct { start: u32, end: u32, gen: u8 }{
            .{ .start = 0, .end = 300, .gen = 1 },
            .{ .start = 100, .end = 400, .gen = 2 },
            .{ .start = 200, .end = 500, .gen = 3 },
        };
        for (ranges, 0..) |r, seg_i| {
            for (r.start..r.end) |idx| {
                const id: u32 = @intCast(idx);
                const len: usize = 128 + ((@as(usize, id) *% 29 +% @as(usize, r.gen) *% 61) % 896);
                fillPayload(val_buf[0..len], id, r.gen);
                try s.put(makeKey(id), val_buf[0..len]);
            }
            try s.commit();
            try std.testing.expectEqual(seg_i + 1, s.activeTableCount());
            old_names[old_count] = try gpa.dupe(u8, s.tables.items[seg_i].name);
            old_count += 1;
        }
        uncompacted_bytes = s.totalDiskBytes();
    }

    var compacted_bytes: u64 = 0;
    {
        var s = try cas.CasSession.openWithConfig(io, gpa, dir, .{ .max_sst_files = 1, .max_total_bytes = 64 * 1024 * 1024 });
        defer s.deinit();
        try std.testing.expectEqual(@as(usize, 3), s.activeTableCount());
        try std.testing.expectEqual(uncompacted_bytes, s.totalDiskBytes());
        try std.testing.expect(try s.compactIfNeeded());
        try std.testing.expectEqual(@as(usize, 1), s.activeTableCount());
        try std.testing.expectEqual(@as(usize, 500), s.tables.items[0].reader.entries.len);
        compacted_bytes = s.totalDiskBytes();
        try std.testing.expect(compacted_bytes < uncompacted_bytes);
    }

    for (old_names[0..old_count]) |old_name| {
        var path_buf: [512]u8 = undefined;
        try std.testing.expectError(error.FileNotFound, sys.openFileRead(io, try cas.manifest.joinPath(&path_buf, dir, old_name)));
    }

    var reopened = try cas.CasSession.open(io, gpa, dir);
    defer reopened.deinit();
    try std.testing.expectEqual(@as(usize, 1), reopened.activeTableCount());
    try std.testing.expectEqual(compacted_bytes, reopened.totalDiskBytes());
    for (0..500) |idx| {
        const id: u32 = @intCast(idx);
        const exp_gen: u8 = if (id >= 200) 3 else if (id >= 100) 2 else 1;
        const len: usize = 128 + ((@as(usize, id) *% 29 +% @as(usize, exp_gen) *% 61) % 896);
        fillPayload(val_buf[0..len], id, exp_gen);
        const got = (try reopened.get(makeKey(id))).?;
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u8, val_buf[0..len], got);
    }
    for (500..600) |idx| try std.testing.expectEqual(@as(?[]u8, null), try reopened.get(makeKey(@intCast(idx))));
}

test "M124 stress 3: adversarial corruption, single-bit flips & truncation matrix" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".hull/tmp-m124-corrupt";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    // Exercise both small (<=4KB fast path) and large (>4KB streaming path) SSTables.
    inline for (.{ .{ 6, 48, "small.sst" }, .{ 24, 420, "large.sst" } }) |spec| {
        const count: usize = spec[0];
        const entries = try gpa.alloc(sstable.WriteEntry, count);
        defer gpa.free(entries);
        const payloads = try gpa.alloc([]u8, count);
        var built: usize = 0;
        defer {
            for (payloads[0..built]) |p| gpa.free(p);
            gpa.free(payloads);
        }
        for (0..count) |i| {
            payloads[i] = try gpa.alloc(u8, spec[1] + i * 7);
            built += 1;
            fillPayload(payloads[i], @intCast(i + 10), 1);
            entries[i] = .{ .digest = makeKey(@intCast(i + 10)), .payload = payloads[i] };
        }
        std.mem.sort(sstable.WriteEntry, entries, {}, sstable.lessThanWriteEntry);
        const encoded = try sstable.encodeSst(gpa, entries);
        defer gpa.free(encoded);
        if (count == 6) try std.testing.expect(encoded.len <= 4096) else try std.testing.expect(encoded.len > 4096);

        var path_buf: [512]u8 = undefined;
        try verifyCorruptionMatrix(io, gpa, try cas.manifest.joinPath(&path_buf, dir, spec[2]), encoded, count);
    }
}

test "M124 stress 4: 10x fresh-allocator scrambled-order 32-byte BLAKE3 determinism" {
    const io = std.testing.io;
    const dir = ".hull/tmp-m124-det";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);

    const key_count: usize = 500;
    var baseline_digest: [32]u8 = undefined;

    for (0..10) |run| {
        sys.deleteTreeBestEffort(io, dir);
        var iter_dbg: std.heap.DebugAllocator(.{}) = .init;
        errdefer _ = iter_dbg.deinit();
        {
            const iter_gpa = iter_dbg.allocator();
            var order: [key_count]u32 = undefined;
            for (&order, 0..) |*slot, i| slot.* = @intCast(i);
            var prng = std.Random.DefaultPrng.init(0xB164_C450 +% @as(u64, run) *% 0x9e3779b97f4a7c15);
            prng.random().shuffle(u32, &order);

            var val_buf: [512]u8 = undefined;
            var s = try cas.CasSession.open(io, iter_gpa, dir);
            defer s.deinit();
            for (order) |id| {
                const len: usize = if (id % 97 == 0) 0 else ((@as(usize, id) *% 37 +% 13) % 512) + 1;
                fillPayload(val_buf[0..len], id, 4);
                try s.put(makeKey(id), val_buf[0..len]);
            }
            try s.commit();
            try std.testing.expectEqual(@as(usize, 1), s.activeTableCount());
            try std.testing.expectEqual(key_count, s.tables.items[0].reader.entries.len);

            var path_buf: [512]u8 = undefined;
            const raw_sst = try sys.readFileAlloc(io, iter_gpa, try cas.manifest.joinPath(&path_buf, dir, s.tables.items[0].name));
            defer iter_gpa.free(raw_sst);

            var digest: [32]u8 = undefined;
            std.crypto.hash.Blake3.hash(raw_sst, &digest, .{});
            if (run == 0) baseline_digest = digest else try std.testing.expectEqualSlices(u8, &baseline_digest, &digest);
        }
        try std.testing.expectEqual(std.heap.Check.ok, iter_dbg.deinit());
        sys.deleteTreeBestEffort(io, dir);
    }

    try std.testing.expectEqualStrings("4b17b584a66ecbb07c4cfc7296042bc239eabda357abf740f93f21c24a03b7e2", &hexEncode32(baseline_digest));
}
