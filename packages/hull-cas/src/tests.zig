//! Unit tests for `hull-cas` Immutable SSTable + Manifest CAS.
//! Every test runs under `std.testing.allocator` (strict leak detection).

const std = @import("std");
const sys = @import("hull_sys");
const cas = @import("root.zig");

fn makeDigest(tag: u32) [32]u8 {
    var input: [4]u8 = undefined;
    std.mem.writeInt(u32, &input, tag, .little);
    var out: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(&input, &out, .{});
    return out;
}

test "multi-session put/get exact hit/miss, overwrite, large sst, and Cas facade" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".zig-cache/tmp-hull-cas-test-basic";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);

    const k1 = makeDigest(1);
    const k2 = makeDigest(2);
    const k3 = makeDigest(3);
    const k_miss = makeDigest(999);

    // Session 1: batch write k1 (small), k2 (empty), k3 (> 4KB to hit streaming BLAKE3 path).
    const big_val = try gpa.alloc(u8, 6000);
    defer gpa.free(big_val);
    @memset(big_val, 0x5A);

    {
        var s = try cas.CasSession.open(io, gpa, dir);
        defer s.deinit();
        try std.testing.expectEqual(@as(?[]u8, null), try s.get(k1));
        try s.put(k1, "alpha-v1");
        try s.put(k2, "");
        try s.put(k3, big_val);
        // Buffered write visible before commit.
        const pre = (try s.get(k1)).?;
        defer gpa.free(pre);
        try std.testing.expectEqualStrings("alpha-v1", pre);
        try s.commit();
        try std.testing.expectEqual(@as(usize, 1), s.activeTableCount());
    }

    // Session 2: read hits/misses from disk, overwrite k1 in a newer .sst.
    {
        var s = try cas.CasSession.open(io, gpa, dir);
        defer s.deinit();
        const v1 = (try s.get(k1)).?;
        defer gpa.free(v1);
        try std.testing.expectEqualStrings("alpha-v1", v1);

        const v2 = (try s.get(k2)).?;
        defer gpa.free(v2);
        try std.testing.expectEqual(@as(usize, 0), v2.len);

        const v3 = (try s.get(k3)).?;
        defer gpa.free(v3);
        try std.testing.expectEqualSlices(u8, big_val, v3);

        try std.testing.expectEqual(@as(?[]u8, null), try s.get(k_miss));

        try s.put(k1, "alpha-v2");
        try s.commit();
        try std.testing.expectEqual(@as(usize, 2), s.activeTableCount());
    }

    // Session 3 + backwards-compatible Cas facade: newest value wins.
    const store: cas.Cas = .{ .root_dir = dir };
    const latest = (try store.get(io, gpa, k1)).?;
    defer gpa.free(latest);
    try std.testing.expectEqualStrings("alpha-v2", latest);

    const k4 = makeDigest(4);
    try store.put(io, k4, "facade-val");
    const v4 = (try store.get(io, gpa, k4)).?;
    defer gpa.free(v4);
    try std.testing.expectEqualStrings("facade-val", v4);
}

test "20+ sessions trigger automatic compaction to 1 deduplicated sst with zero data loss" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".zig-cache/tmp-hull-cas-test-compact";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);

    const total_sessions: u32 = 22;
    const shared_key = makeDigest(10_000);

    var first_sst_name: ?[]u8 = null;
    defer if (first_sst_name) |n| gpa.free(n);

    for (0..total_sessions) |i| {
        var s = try cas.CasSession.open(io, gpa, dir);
        defer s.deinit();

        var val_buf: [32]u8 = undefined;
        const val = try std.fmt.bufPrint(&val_buf, "entry-{d:0>3}", .{i});
        try s.put(makeDigest(@intCast(i)), val);

        var shared_buf: [32]u8 = undefined;
        const shared_val = try std.fmt.bufPrint(&shared_buf, "rev-{d:0>3}", .{i});
        try s.put(shared_key, shared_val);
        try s.commit();

        if (i == 0) {
            first_sst_name = try gpa.dupe(u8, s.tables.items[0].name);
        } else if (i == 16) {
            // 17th commit crosses default max_sst_files=16 -> auto-compacts to 1 .sst!
            try std.testing.expectEqual(@as(usize, 1), s.activeTableCount());
            var old_path_buf: [512]u8 = undefined;
            const old_path = try cas.manifest.joinPath(&old_path_buf, dir, first_sst_name.?);
            try std.testing.expectError(error.FileNotFound, sys.openFileRead(io, old_path));
        }
    }

    // After 22 sessions (> max_sst_files=16), compaction must have merged down well below limit.
    var names = try cas.manifest.readManifest(io, gpa, dir);
    defer cas.manifest.freeNameList(gpa, &names);
    try std.testing.expect(names.items.len <= 16);

    // Force compaction to 1 table by setting max_sst_files = 1 on verify check, or verify on 17th:
    // Actually on session 17 it compacted 17->1, then sessions 18..22 added 5 -> 6 files.
    // Run one session with max_sst_files=1 to confirm exact collapse to 1 file as well.
    {
        var s = try cas.CasSession.openWithConfig(io, gpa, dir, .{ .max_sst_files = 1 });
        defer s.deinit();
        try std.testing.expect(try s.compactIfNeeded());
        try std.testing.expectEqual(@as(usize, 1), s.activeTableCount());
    }

    // Verify manifest has exactly 1 active .sst and ALL 22 keys + latest shared key survived.
    var names_after = try cas.manifest.readManifest(io, gpa, dir);
    defer cas.manifest.freeNameList(gpa, &names_after);
    try std.testing.expectEqual(@as(usize, 1), names_after.items.len);

    var verify = try cas.CasSession.open(io, gpa, dir);
    defer verify.deinit();
    try std.testing.expectEqual(@as(usize, 1), verify.activeTableCount());

    for (0..total_sessions) |i| {
        var exp_buf: [32]u8 = undefined;
        const exp = try std.fmt.bufPrint(&exp_buf, "entry-{d:0>3}", .{i});
        const got = (try verify.get(makeDigest(@intCast(i)))).?;
        defer gpa.free(got);
        try std.testing.expectEqualStrings(exp, got);
    }

    const got_shared = (try verify.get(shared_key)).?;
    defer gpa.free(got_shared);
    try std.testing.expectEqualStrings("rev-021", got_shared);
}

test "disk budget drops oldest cold entries while retaining hot and newest entries" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".zig-cache/tmp-hull-cas-test-budget";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);

    // Each 200B payload costs 240B in SST (200B payload + 40B index).
    // Base overhead = 48B. Budget 600B fits at most 2 entries (48 + 2*240 = 528B <= 600B).
    const cfg: cas.CompactionConfig = .{
        .max_sst_files = 16,
        .max_total_bytes = 600,
    };

    var p_hot: [200]u8 = @splat('H');
    var p_cold: [200]u8 = @splat('C');
    var p_new: [200]u8 = @splat('N');
    const k_hot = makeDigest(101);
    const k_cold = makeDigest(102);
    const k_new = makeDigest(103);

    // Session 1: write k_hot and k_cold into table 0 (528B <= 600B).
    {
        var s = try cas.CasSession.openWithConfig(io, gpa, dir, cfg);
        defer s.deinit();
        try s.put(k_hot, &p_hot);
        try s.put(k_cold, &p_cold);
        try s.commit();
        try std.testing.expect(s.totalDiskBytes() <= cfg.max_total_bytes);
    }

    // Session 2: read k_hot (marks it HOT!), then put k_new -> triggers budget compaction!
    {
        var s = try cas.CasSession.openWithConfig(io, gpa, dir, cfg);
        defer s.deinit();
        const hit = (try s.get(k_hot)).?;
        defer gpa.free(hit);
        try std.testing.expectEqualSlices(u8, &p_hot, hit);

        try s.put(k_new, &p_new);
        try s.commit();
        try std.testing.expectEqual(@as(usize, 1), s.activeTableCount());
        try std.testing.expect(s.totalDiskBytes() <= cfg.max_total_bytes);
    }

    // Session 3: k_hot (hot!) and k_new (newest!) retained; k_cold (oldest cold!) evicted!
    {
        var s = try cas.CasSession.openWithConfig(io, gpa, dir, cfg);
        defer s.deinit();
        const got_hot = (try s.get(k_hot)).?;
        defer gpa.free(got_hot);
        try std.testing.expectEqualSlices(u8, &p_hot, got_hot);

        const got_new = (try s.get(k_new)).?;
        defer gpa.free(got_new);
        try std.testing.expectEqualSlices(u8, &p_new, got_new);

        try std.testing.expectEqual(@as(?[]u8, null), try s.get(k_cold));
    }
}

test "corrupt, truncated, bit-flipped, and missing sst files are gracefully skipped" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".zig-cache/tmp-hull-cas-test-corrupt";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);

    const k_good = makeDigest(500);
    const k_bad = makeDigest(501);

    // Session 1: write a valid .sst with k_good.
    {
        var s = try cas.CasSession.open(io, gpa, dir);
        defer s.deinit();
        try s.put(k_good, "healthy-payload");
        try s.commit();
    }

    // Session 2: write a second valid .sst with k_bad, then corrupt it on disk!
    {
        var s = try cas.CasSession.open(io, gpa, dir);
        defer s.deinit();
        try s.put(k_bad, "will-be-corrupted");
        try s.commit();
    }

    var names = try cas.manifest.readManifest(io, gpa, dir);
    defer cas.manifest.freeNameList(gpa, &names);
    try std.testing.expectEqual(@as(usize, 2), names.items.len);

    // Bit-flip a payload byte in the second .sst file.
    var bad_path_buf: [512]u8 = undefined;
    const bad_path = try cas.manifest.joinPath(&bad_path_buf, dir, names.items[1]);
    const bad_bytes = try sys.readFileAlloc(io, gpa, bad_path);
    defer gpa.free(bad_bytes);
    bad_bytes[cas.sstable.header_size] ^= 0xFF;
    try sys.writeFile(io, bad_path, bad_bytes);

    // Also add a truncated .sst, a bad-magic .sst, and a missing .sst to manifest.meta.
    try sys.writeFile(io, dir ++ "/truncated.sst", "BSST\x01\x00\x00\x00");
    try sys.writeFile(io, dir ++ "/badmagic.sst", "NOPE01234567890123456789012345678901234567890123456789");
    try cas.manifest.appendToManifest(io, gpa, dir, "truncated.sst");
    try cas.manifest.appendToManifest(io, gpa, dir, "badmagic.sst");
    try cas.manifest.appendToManifest(io, gpa, dir, "does-not-exist.sst");

    // Opening session must NOT crash; skips all 4 bad entries and serves k_good!
    var s = try cas.CasSession.open(io, gpa, dir);
    defer s.deinit();
    try std.testing.expectEqual(@as(usize, 1), s.activeTableCount());

    const got = (try s.get(k_good)).?;
    defer gpa.free(got);
    try std.testing.expectEqualStrings("healthy-payload", got);
    try std.testing.expectEqual(@as(?[]u8, null), try s.get(k_bad));
}

test "parallel lock-free swarm sessions merge cleanly without overwriting" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const dir = ".zig-cache/tmp-hull-cas-test-swarm";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);

    // Two agents open sessions concurrently before either commits.
    var agent_a = try cas.CasSession.open(io, gpa, dir);
    defer agent_a.deinit();
    var agent_b = try cas.CasSession.open(io, gpa, dir);
    defer agent_b.deinit();

    const ka = makeDigest(701);
    const kb = makeDigest(702);
    try agent_a.put(ka, "from-agent-a");
    try agent_b.put(kb, "from-agent-b");

    try agent_a.commit();
    try agent_b.commit();

    // A third session must observe BOTH agents' immutable .sst tables.
    var reader = try cas.CasSession.open(io, gpa, dir);
    defer reader.deinit();
    try std.testing.expectEqual(@as(usize, 2), reader.activeTableCount());

    const va = (try reader.get(ka)).?;
    defer gpa.free(va);
    try std.testing.expectEqualStrings("from-agent-a", va);

    const vb = (try reader.get(kb)).?;
    defer gpa.free(vb);
    try std.testing.expectEqualStrings("from-agent-b", vb);
}
