//! Manifest (`manifest.meta`) management, lock-free parallel swarm merges,
//! and idle compaction with bounded disk budget + hot-key preservation.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const fs_safe = @import("fs_safe.zig");
const sstable = @import("sstable.zig");

pub const manifest_filename = "manifest.meta";
pub const max_manifest_bytes: usize = 4 * 1024 * 1024;

pub const CompactionConfig = struct {
    max_sst_files: usize = 16,
    max_total_bytes: u64 = 64 * 1024 * 1024,
};

pub const CompactionStats = struct {
    ran: bool = false,
    tables_before: usize = 0,
    tables_after: usize = 0,
    entries_scanned: usize = 0,
    entries_kept: usize = 0,
    entries_dropped: usize = 0,
    bytes_before: u64 = 0,
    bytes_after: u64 = 0,
};

pub const LoadedTable = struct {
    name: []u8,
    reader: sstable.SstReader,
};

const Candidate = struct {
    table_idx: usize,
    entry: sstable.IndexEntry,
};

var file_seq: std.atomic.Value(u64) = .init(0);

pub fn nextUniqueSuffix(io: Io) u64 {
    return fs_safe.nextRandomSuffix(io, &file_seq);
}

pub fn formatSstName(io: Io, buf: []u8) ![]const u8 {
    var rand_bytes: [4]u8 = undefined;
    io.random(&rand_bytes);
    const rand_u32 = std.mem.readInt(u32, &rand_bytes, .little);
    const ns_low: u64 = @truncate(@as(u96, @bitCast(sys.nowMonotonic(io).nanoseconds)));
    const seq_u32: u32 = @truncate(file_seq.fetchAdd(1, .monotonic));
    return std.fmt.bufPrint(buf, "sst-{x:0>16}-{x:0>8}.sst", .{ ns_low, seq_u32 ^ rand_u32 });
}

pub fn joinPath(buf: []u8, root_dir: []const u8, name: []const u8) ![]const u8 {
    return fs_safe.joinSafePath(buf, root_dir, name);
}

pub fn isValidSstName(name: []const u8) bool {
    return fs_safe.isValidShardName(name);
}

pub fn freeNameList(gpa: std.mem.Allocator, list: *std.ArrayList([]u8)) void {
    for (list.items) |name| gpa.free(name);
    list.deinit(gpa);
}

pub fn readManifestInDir(io: Io, gpa: std.mem.Allocator, dir: Io.Dir) !std.ArrayList([]u8) {
    var names: std.ArrayList([]u8) = .empty;
    errdefer freeNameList(gpa, &names);

    const raw = fs_safe.readFileBoundedInDir(io, gpa, dir, manifest_filename, max_manifest_bytes) catch |err| switch (err) {
        error.FileNotFound => return names,
        else => return err,
    };
    defer gpa.free(raw);

    var it = std.mem.splitScalar(u8, raw, '\n');
    while (it.next()) |line| {
        const trimmed = std.mem.trim(u8, line, " \t\r");
        if (!isValidSstName(trimmed)) continue;
        if (containsName(names.items, trimmed)) continue;
        try names.ensureUnusedCapacity(gpa, 1);
        names.appendAssumeCapacity(try gpa.dupe(u8, trimmed));
    }
    return names;
}

pub fn readManifest(io: Io, gpa: std.mem.Allocator, root_dir: []const u8) !std.ArrayList([]u8) {
    const dir = (try fs_safe.openRootDirExisting(io, root_dir)) orelse return .empty;
    defer dir.close(io);
    return readManifestInDir(io, gpa, dir);
}

fn containsName(list: []const []const u8, target: []const u8) bool {
    for (list) |item| if (std.mem.eql(u8, item, target)) return true;
    return false;
}

fn writeManifestAtomicInDir(io: Io, gpa: std.mem.Allocator, dir: Io.Dir, names: []const []const u8) !void {
    var total_len: usize = 0;
    for (names) |n| {
        if (!isValidSstName(n)) return error.InvalidCasPath;
        total_len = std.math.add(usize, total_len, n.len + 1) catch return error.FileTooBig;
    }
    if (total_len > max_manifest_bytes) return error.FileTooBig;

    const buf = try gpa.alloc(u8, total_len);
    defer gpa.free(buf);
    var pos: usize = 0;
    for (names) |n| {
        @memcpy(buf[pos .. pos + n.len], n);
        buf[pos + n.len] = '\n';
        pos += n.len + 1;
    }
    try fs_safe.writeFileAtomicInDir(io, dir, manifest_filename, nextUniqueSuffix(io), buf);
}

pub fn appendToManifestInDir(io: Io, gpa: std.mem.Allocator, dir: Io.Dir, new_name: []const u8) !void {
    if (!isValidSstName(new_name)) return error.InvalidCasPath;
    var names = try readManifestInDir(io, gpa, dir);
    defer freeNameList(gpa, &names);
    if (!containsName(names.items, new_name)) {
        try names.ensureUnusedCapacity(gpa, 1);
        names.appendAssumeCapacity(try gpa.dupe(u8, new_name));
    }
    try writeManifestAtomicInDir(io, gpa, dir, names.items);
}

/// Lock-free append: re-reads current on-disk manifest to preserve concurrent
/// swarm writes, appends `new_name`, and atomically replaces `manifest.meta`.
pub fn appendToManifest(io: Io, gpa: std.mem.Allocator, root_dir: []const u8, new_name: []const u8) !void {
    if (!isValidSstName(new_name)) return error.InvalidCasPath;
    const dir = try fs_safe.ensureRootDir(io, root_dir);
    defer dir.close(io);
    try appendToManifestInDir(io, gpa, dir, new_name);
}

fn replaceInManifestInDir(
    io: Io,
    gpa: std.mem.Allocator,
    dir: Io.Dir,
    old_names: []const []const u8,
    new_name: ?[]const u8,
) !void {
    if (new_name) |nn| if (!isValidSstName(nn)) return error.InvalidCasPath;
    var disk_names = try readManifestInDir(io, gpa, dir);
    defer freeNameList(gpa, &disk_names);
    var merged: std.ArrayList([]const u8) = .empty;
    defer merged.deinit(gpa);
    if (new_name) |nn| try merged.append(gpa, nn);
    for (disk_names.items) |dn| {
        if (containsName(old_names, dn)) continue;
        if (new_name) |nn| if (std.mem.eql(u8, dn, nn)) continue;
        try merged.append(gpa, dn);
    }
    try writeManifestAtomicInDir(io, gpa, dir, merged.items);
}

/// Idle compaction + bounded disk budget enforcement with compact stats reporting.
pub fn compactWithStats(
    io: Io,
    gpa: std.mem.Allocator,
    root_dir: []const u8,
    config: CompactionConfig,
    tables: *std.ArrayList(LoadedTable),
    hot_digests: *const std.AutoHashMapUnmanaged([32]u8, void),
) !CompactionStats {
    var total_bytes: u64 = 0;
    var scanned: usize = 0;
    for (tables.items) |t| {
        total_bytes +|= t.reader.file_size;
        scanned +|= t.reader.entries.len;
    }
    if (tables.items.len == 0 or (tables.items.len <= config.max_sst_files and total_bytes <= config.max_total_bytes)) {
        return .{
            .ran = false,
            .tables_before = tables.items.len,
            .tables_after = tables.items.len,
            .entries_scanned = scanned,
            .entries_kept = scanned,
            .entries_dropped = 0,
            .bytes_before = total_bytes,
            .bytes_after = total_bytes,
        };
    }

    const dir = try fs_safe.ensureRootDir(io, root_dir);
    defer dir.close(io);

    var seen: std.AutoHashMapUnmanaged([32]u8, void) = .empty;
    defer seen.deinit(gpa);
    var kept: std.ArrayList(Candidate) = .empty;
    defer kept.deinit(gpa);

    var running_bytes: u64 = sstable.min_file_size;
    try collectPass(gpa, tables.items, hot_digests, true, config.max_total_bytes, &running_bytes, &seen, &kept);
    try collectPass(gpa, tables.items, hot_digests, false, config.max_total_bytes, &running_bytes, &seen, &kept);

    var write_entries: std.ArrayList(sstable.WriteEntry) = .empty;
    defer {
        for (write_entries.items) |e| gpa.free(e.payload);
        write_entries.deinit(gpa);
    }
    for (kept.items) |c| {
        const payload = tables.items[c.table_idx].reader.readEntry(io, gpa, c.entry) catch |err| switch (err) {
            error.CorruptSst => continue,
            else => return err,
        };
        write_entries.append(gpa, .{ .digest = c.entry.digest, .payload = payload }) catch |err| {
            gpa.free(payload);
            return err;
        };
    }

    std.mem.sort(sstable.WriteEntry, write_entries.items, {}, sstable.lessThanWriteEntry);

    var new_name_buf: [64]u8 = undefined;
    var new_name_opt: ?[]const u8 = null;
    var bytes_after: u64 = 0;
    if (write_entries.items.len > 0) {
        const new_name = try formatSstName(io, &new_name_buf);
        bytes_after = try sstable.writeSstInDir(io, gpa, dir, new_name, nextUniqueSuffix(io), write_entries.items);
        new_name_opt = new_name;
    }

    const tables_before = tables.items.len;
    const old_names = try gpa.alloc([]const u8, tables_before);
    defer gpa.free(old_names);
    for (tables.items, 0..) |t, i| old_names[i] = t.name;

    // A table that no manifest lists is invisible to compaction: delete it when publishing fails.
    replaceInManifestInDir(io, gpa, dir, old_names, new_name_opt) catch |err| {
        if (new_name_opt) |nn| dir.deleteFile(io, nn) catch {};
        return err;
    };

    // Close all old handles BEFORE best-effort unlink (required on Windows!).
    var to_unlink: std.ArrayList([]u8) = .empty;
    defer freeNameList(gpa, &to_unlink);
    try to_unlink.ensureTotalCapacity(gpa, tables_before);
    for (tables.items) |*t| {
        t.reader.deinit(io, gpa);
        to_unlink.appendAssumeCapacity(t.name);
    }
    tables.clearRetainingCapacity();

    for (to_unlink.items) |old_name| {
        if (isValidSstName(old_name)) dir.deleteFile(io, old_name) catch {};
    }

    if (new_name_opt) |nn| {
        const owned = try gpa.dupe(u8, nn);
        errdefer gpa.free(owned);
        var reader = try sstable.SstReader.openInDir(io, gpa, dir, nn);
        errdefer reader.deinit(io, gpa);
        bytes_after = reader.file_size;
        try tables.append(gpa, .{ .name = owned, .reader = reader });
    }

    const entries_kept = write_entries.items.len;
    return .{
        .ran = true,
        .tables_before = tables_before,
        .tables_after = tables.items.len,
        .entries_scanned = scanned,
        .entries_kept = entries_kept,
        .entries_dropped = scanned -| entries_kept,
        .bytes_before = total_bytes,
        .bytes_after = bytes_after,
    };
}

/// Idle compaction + bounded disk budget enforcement.
pub fn compactIfNeeded(
    io: Io,
    gpa: std.mem.Allocator,
    root_dir: []const u8,
    config: CompactionConfig,
    tables: *std.ArrayList(LoadedTable),
    hot_digests: *const std.AutoHashMapUnmanaged([32]u8, void),
) !bool {
    const st = try compactWithStats(io, gpa, root_dir, config, tables, hot_digests);
    return st.ran;
}

fn collectPass(
    gpa: std.mem.Allocator,
    tables: []const LoadedTable,
    hot_digests: *const std.AutoHashMapUnmanaged([32]u8, void),
    hot_only: bool,
    max_total_bytes: u64,
    running_bytes: *u64,
    seen: *std.AutoHashMapUnmanaged([32]u8, void),
    kept: *std.ArrayList(Candidate),
) !void {
    var ti: usize = tables.len;
    while (ti > 0) {
        ti -= 1;
        for (tables[ti].reader.entries) |entry| {
            if (hot_only and !hot_digests.contains(entry.digest)) continue;
            const gop = try seen.getOrPut(gpa, entry.digest);
            if (gop.found_existing) continue;
            const cost: u64 = @as(u64, entry.val_len) + sstable.index_entry_size;
            if (cost <= max_total_bytes and running_bytes.* <= max_total_bytes - cost) {
                running_bytes.* += cost;
                try kept.append(gpa, .{ .table_idx = ti, .entry = entry });
            }
        }
    }
}
