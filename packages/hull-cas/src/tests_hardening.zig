//! Adversarial hardening, security, durability, and throughput tests for `hull-cas`.
//! Covers truncated BSSTs, bogus `0xFFFFFFFF` entry counts, offset/len overflows,
//! bit-flipped payload checksum failures, symlink/traversal rejection, atomic write
//! cleanliness, compaction stats reporting, and 1,000-entry round-trip timing.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const cas = @import("root.zig");
const sstable = cas.sstable;
const manifest = cas.manifest;

fn makeDigest(tag: u32) [32]u8 {
    var msg: [12]u8 = "hard-key\x00\x00\x00\x00".*;
    std.mem.writeInt(u32, msg[8..12], tag, .little);
    var out: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(&msg, &out, .{});
    return out;
}

fn rehashFooter(sst: []u8) void {
    const off = sst.len - sstable.footer_size;
    var digest: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(sst[0..off], &digest, .{});
    @memcpy(sst[off..], &digest);
}

fn makeValidSst(gpa: std.mem.Allocator, count: usize, payload_len: usize) ![]u8 {
    const entries = try gpa.alloc(sstable.WriteEntry, count);
    defer gpa.free(entries);
    const payloads = try gpa.alloc([]u8, count);
    var built: usize = 0;
    defer {
        for (payloads[0..built]) |p| gpa.free(p);
        gpa.free(payloads);
    }
    for (0..count) |i| {
        payloads[i] = try gpa.alloc(u8, payload_len);
        built += 1;
        @memset(payloads[i], @truncate(0x30 + (i % 64)));
        entries[i] = .{ .digest = makeDigest(@intCast(i + 1)), .payload = payloads[i] };
    }
    std.mem.sort(sstable.WriteEntry, entries, {}, sstable.lessThanWriteEntry);
    return sstable.encodeSst(gpa, entries);
}

test "adversarial BSST: truncated files return CorruptSst without panic" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".zig-cache/tmp-cas-hard-trunc";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const valid = try makeValidSst(gpa, 4, 64);
    defer gpa.free(valid);

    const path = dir ++ "/trunc.bsst";
    const cuts = [_]usize{ 0, 1, 4, 15, 16, 20, 47, valid.len / 2, valid.len - 33, valid.len - 1 };
    for (cuts) |cut| {
        try sys.writeFile(io, path, valid[0..cut]);
        try std.testing.expectError(error.CorruptSst, sstable.SstReader.open(io, gpa, path));
    }
}

test "adversarial BSST: bogus entry_count 0xFFFFFFFF and header integer overflows rejected" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".zig-cache/tmp-cas-hard-overflow";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const path = dir ++ "/bogus.bsst";
    const bad_headers = [_]struct { ver: u16, flags: u16, count: u32, idx_off: u32 }{
        .{ .ver = 1, .flags = 0, .count = 0xFFFF_FFFF, .idx_off = 16 },
        .{ .ver = 1, .flags = 0, .count = 0xFFFF_FFFF, .idx_off = 0xFFFF_FFFF },
        // 0x0666_6667 * 40 wraps u32 to 24! Must never wrap or allocate.
        .{ .ver = 1, .flags = 0, .count = 0x0666_6667, .idx_off = 16 },
        .{ .ver = 1, .flags = 0, .count = 1, .idx_off = 0 },
        .{ .ver = 1, .flags = 0, .count = 1, .idx_off = 15 },
        .{ .ver = 1, .flags = 0, .count = 0, .idx_off = 0xFFFF_FFF0 },
        .{ .ver = 0, .flags = 0, .count = 0, .idx_off = 16 },
        .{ .ver = 2, .flags = 0, .count = 0, .idx_off = 16 },
        .{ .ver = 1, .flags = 1, .count = 0, .idx_off = 16 },
    };

    for (bad_headers) |h| {
        var raw: [sstable.min_file_size]u8 = @splat(0);
        @memcpy(raw[0..4], &sstable.magic);
        std.mem.writeInt(u16, raw[4..6], h.ver, .little);
        std.mem.writeInt(u16, raw[6..8], h.flags, .little);
        std.mem.writeInt(u32, raw[8..12], h.count, .little);
        std.mem.writeInt(u32, raw[12..16], h.idx_off, .little);
        rehashFooter(&raw);

        try std.testing.expectError(error.CorruptSst, sstable.parseAndValidateHeader(raw[0..16], raw.len));
        try sys.writeFile(io, path, &raw);
        try std.testing.expectError(error.CorruptSst, sstable.SstReader.open(io, gpa, path));
    }

    // Direct parseIndex guard against mismatched slice len / bogus entry count.
    const empty_slice: []const u8 = &.{};
    try std.testing.expectError(error.CorruptSst, sstable.parseIndex(gpa, empty_slice, 0xFFFF_FFFF, 16));
    try std.testing.expectError(error.CorruptSst, sstable.parseIndex(gpa, empty_slice, 1, 16));
}

test "adversarial BSST: out-of-range payload offset/len and forged readEntry rejected" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".zig-cache/tmp-cas-hard-oob";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const valid = try makeValidSst(gpa, 2, 32);
    defer gpa.free(valid);
    const idx_off: usize = std.mem.readInt(u32, valid[12..16], .little);
    const path = dir ++ "/oob.bsst";

    const bad_spans = [_]struct { off: u32, len: u32 }{
        .{ .off = 0, .len = 8 },
        .{ .off = 15, .len = 1 },
        .{ .off = 16, .len = 0xFFFF_FFFF },
        .{ .off = 0xFFFF_FFF0, .len = 0x20 },
        .{ .off = @intCast(idx_off), .len = 1 },
        .{ .off = @intCast(idx_off - 4), .len = 8 },
    };

    const mutated = try gpa.dupe(u8, valid);
    defer gpa.free(mutated);
    for (bad_spans) |span| {
        @memcpy(mutated, valid);
        std.mem.writeInt(u32, mutated[idx_off + 32 ..][0..4], span.off, .little);
        std.mem.writeInt(u32, mutated[idx_off + 36 ..][0..4], span.len, .little);
        rehashFooter(mutated);
        try sys.writeFile(io, path, mutated);
        try std.testing.expectError(error.CorruptSst, sstable.SstReader.open(io, gpa, path));
    }

    // Valid table + direct forged IndexEntry into readEntry must fail safely.
    try sys.writeFile(io, path, valid);
    var reader = try sstable.SstReader.open(io, gpa, path);
    defer reader.deinit(io, gpa);
    for (bad_spans) |span| {
        const forged: sstable.IndexEntry = .{
            .digest = makeDigest(999),
            .val_offset = span.off,
            .val_len = span.len,
        };
        try std.testing.expectError(error.CorruptSst, reader.readEntry(io, gpa, forged));
    }
}

test "adversarial BSST: flipped payload byte fails BLAKE3 checksum (small + streaming paths)" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".zig-cache/tmp-cas-hard-bitflip";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    // Small (<= 8KB) and large (> 8KB streaming) tables.
    inline for (.{ .{ 3, 64, "small.bsst" }, .{ 32, 512, "large.bsst" } }) |spec| {
        const valid = try makeValidSst(gpa, spec[0], spec[1]);
        defer gpa.free(valid);
        const path = dir ++ "/" ++ spec[2];

        const flipped = try gpa.dupe(u8, valid);
        defer gpa.free(flipped);
        flipped[sstable.header_size + 17] ^= 0x04;
        try sys.writeFile(io, path, flipped);
        try std.testing.expectError(error.CorruptSst, sstable.SstReader.open(io, gpa, path));
    }
}

test "security: symlink and path-traversal rejection on CAS root, manifest, and shards" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const base = ".zig-cache/tmp-cas-hard-sec";
    sys.deleteTreeBestEffort(io, base);
    defer sys.deleteTreeBestEffort(io, base);

    // 1. Traversal / NUL / backslash root paths rejected.
    const bad_roots = [_][]const u8{ "", "../escape", ".zig-cache/../../escape", "a\\b", "dir\x00evil" };
    for (bad_roots) |bad_root| {
        try std.testing.expectError(error.InvalidCasPath, cas.CasSession.open(io, gpa, bad_root));
    }

    // 2. Traversal shard filenames rejected in joinPath & appendToManifest.
    var pbuf: [256]u8 = undefined;
    const bad_names = [_][]const u8{
        "../evil.sst",
        "/etc/passwd",
        "sub/shard.sst",
        ".hidden.sst",
        "a..b.sst",
        "evil\x00.sst",
        "-flag.sst",
        ".sst",
    };
    for (bad_names) |bn| {
        try std.testing.expect(!manifest.isValidSstName(bn));
        try std.testing.expectError(error.InvalidCasPath, manifest.joinPath(&pbuf, base, bn));
        try std.testing.expectError(error.InvalidCasPath, manifest.appendToManifest(io, gpa, base ++ "/ok", bn));
    }

    // 3. Manifest traversal lines are silently filtered by readManifest.
    const clean_dir = base ++ "/clean";
    try sys.ensureDir(io, clean_dir);
    try sys.writeFile(io, clean_dir ++ "/manifest.meta", "../escape.sst\n/etc/passwd\nsub/a.sst\n.dot.sst\ngood.sst\n");
    var parsed = try manifest.readManifest(io, gpa, clean_dir);
    defer manifest.freeNameList(gpa, &parsed);
    try std.testing.expectEqual(@as(usize, 1), parsed.items.len);
    try std.testing.expectEqualStrings("good.sst", parsed.items[0]);

    // 4. Symlinked CAS root (both without and WITH trailing slash) rejected.
    const real_target = base ++ "/real-target";
    const link_root = base ++ "/link-root";
    try sys.ensureDir(io, real_target);
    const cwd = Io.Dir.cwd();
    try cwd.symLink(io, "real-target", link_root, .{ .is_directory = true });
    try std.testing.expectError(error.UnsafeSymlink, cas.CasSession.open(io, gpa, link_root));
    try std.testing.expectError(error.UnsafeSymlink, cas.CasSession.open(io, gpa, link_root ++ "/"));
    // Symlinked intermediate directory rejected.
    try std.testing.expectError(error.UnsafeSymlink, cas.CasSession.open(io, gpa, link_root ++ "/nested"));

    // 5. Symlinked manifest.meta rejected.
    const mf_dir = base ++ "/sym-mf";
    try sys.ensureDir(io, mf_dir);
    try sys.writeFile(io, base ++ "/outside.meta", "good.sst\n");
    try cwd.symLink(io, "../outside.meta", mf_dir ++ "/manifest.meta", .{});
    try std.testing.expectError(error.UnsafeSymlink, cas.CasSession.open(io, gpa, mf_dir));

    // 6. Symlinked .sst shard rejected by both SstReader.open and CasSession.open.
    const sh_dir = base ++ "/sym-shard";
    try sys.ensureDir(io, sh_dir);
    const valid = try makeValidSst(gpa, 1, 16);
    defer gpa.free(valid);
    try sys.writeFile(io, base ++ "/outside.sst", valid);
    try cwd.symLink(io, "../outside.sst", sh_dir ++ "/evil.sst", .{});
    try std.testing.expectError(error.UnsafeSymlink, sstable.SstReader.open(io, gpa, sh_dir ++ "/evil.sst"));
    try manifest.appendToManifest(io, gpa, sh_dir, "evil.sst");
    try std.testing.expectError(error.UnsafeSymlink, cas.CasSession.open(io, gpa, sh_dir));
}

test "durability & compaction stats: zero leftover temps and accurate CasStats" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".zig-cache/tmp-cas-hard-stats";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);

    {
        var s = try cas.CasSession.openWithConfig(io, gpa, dir, .{ .max_sst_files = 4, .max_total_bytes = 1024 * 1024 });
        defer s.deinit();
        for (0..3) |seg| {
            for (0..20) |i| {
                var buf: [32]u8 = undefined;
                const val = try std.fmt.bufPrint(&buf, "seg{d}-k{d}", .{ seg, i });
                try s.put(makeDigest(@intCast(i + seg * 10)), val);
            }
            try s.commit();
        }
        const hit_v = (try s.get(makeDigest(10))).?;
        defer gpa.free(hit_v);
        try std.testing.expectEqual(@as(?[]u8, null), try s.get(makeDigest(9999)));

        const pre = s.stats();
        try std.testing.expectEqual(@as(usize, 3), pre.active_tables);
        try std.testing.expectEqual(@as(usize, 60), pre.indexed_entries);
        try std.testing.expectEqual(@as(u64, 1), pre.hits);
        try std.testing.expectEqual(@as(u64, 1), pre.misses);
    }

    // Trigger compaction with max_sst_files = 1 and inspect CompactionStats.
    {
        var s = try cas.CasSession.openWithConfig(io, gpa, dir, .{ .max_sst_files = 1, .max_total_bytes = 1024 * 1024 });
        defer s.deinit();
        const cst = try s.compactWithStats();
        try std.testing.expect(cst.ran);
        try std.testing.expectEqual(@as(usize, 3), cst.tables_before);
        try std.testing.expectEqual(@as(usize, 1), cst.tables_after);
        try std.testing.expectEqual(@as(usize, 60), cst.entries_scanned);
        try std.testing.expectEqual(@as(usize, 40), cst.entries_kept);
        try std.testing.expectEqual(@as(usize, 20), cst.entries_dropped);
        try std.testing.expect(cst.bytes_after < cst.bytes_before);

        const st = s.stats();
        try std.testing.expectEqual(@as(u64, 1), st.compactions);
        try std.testing.expectEqual(@as(usize, 40), st.indexed_entries);
        try std.testing.expectEqual(cst.bytes_after, st.total_disk_bytes);
    }

    // Verify zero leftover `.tmp` files exist in CAS root directory.
    const d = try Io.Dir.cwd().openDir(io, dir, .{ .iterate = true, .follow_symlinks = false });
    defer d.close(io);
    var it = d.iterate();
    var sst_count: usize = 0;
    var mf_count: usize = 0;
    while (try it.next(io)) |entry| {
        try std.testing.expect(!std.mem.endsWith(u8, entry.name, ".tmp"));
        if (std.mem.endsWith(u8, entry.name, ".sst")) sst_count += 1;
        if (std.mem.eql(u8, entry.name, manifest.manifest_filename)) mf_count += 1;
    }
    try std.testing.expectEqual(@as(usize, 1), sst_count);
    try std.testing.expectEqual(@as(usize, 1), mf_count);
}

test "throughput: 1,000-entry round-trip write, cold reopen, and read timing" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".zig-cache/tmp-cas-hard-1k-bench";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);

    const n_entries: usize = 1000;
    var payload_buf: [512]u8 = undefined;

    const t_write0 = sys.nowMonotonic(io);
    {
        var s = try cas.CasSession.open(io, gpa, dir);
        defer s.deinit();
        for (0..n_entries) |i| {
            const len: usize = 64 + ((i * 73) % 448);
            @memset(payload_buf[0..len], @truncate((i * 31) ^ 0xA5));
            try s.put(makeDigest(@intCast(i)), payload_buf[0..len]);
        }
        try s.commit();
        try std.testing.expectEqual(@as(usize, 1), s.activeTableCount());
    }
    const write_us = sys.elapsedUs(io, t_write0);

    const t_open0 = sys.nowMonotonic(io);
    var reader = try cas.CasSession.open(io, gpa, dir);
    defer reader.deinit();
    const open_us = sys.elapsedUs(io, t_open0);

    const t_read0 = sys.nowMonotonic(io);
    for (0..n_entries) |i| {
        const len: usize = 64 + ((i * 73) % 448);
        @memset(payload_buf[0..len], @truncate((i * 31) ^ 0xA5));
        const got = (try reader.get(makeDigest(@intCast(i)))).?;
        defer gpa.free(got);
        try std.testing.expectEqualSlices(u8, payload_buf[0..len], got);
    }
    for (n_entries .. n_entries + 200) |i| {
        try std.testing.expectEqual(@as(?[]u8, null), try reader.get(makeDigest(@intCast(i))));
    }
    const read_us = sys.elapsedUs(io, t_read0);
    const total_us = write_us + open_us + read_us;

    const st = reader.stats();
    try std.testing.expectEqual(@as(u64, n_entries), st.hits);
    try std.testing.expectEqual(@as(u64, 200), st.misses);
    try std.testing.expectEqual(@as(usize, n_entries), st.indexed_entries);
    try std.testing.expect(st.total_disk_bytes > 300_000);
    try std.testing.expect(total_us < 10_000_000); // Sanity bound: < 10s even in Debug mode.
}
