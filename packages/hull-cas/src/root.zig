//! Cross-platform, zero-dependency Immutable SSTable + `.meta` Manifest CAS.
//! Uses portable `std.Io.File` positional reads (`pread` / Windows `OVERLAPPED`),
//! compact in-RAM sorted digest indexes, symlink-safe directory-anchored I/O,
//! durable `O_EXCL`+`fsync`+`rename` writes, and bounded compaction with stats.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");

pub const fs_safe = @import("fs_safe.zig");
pub const sstable = @import("sstable.zig");
pub const manifest = @import("manifest.zig");
pub const CompactionConfig = manifest.CompactionConfig;
pub const CompactionStats = manifest.CompactionStats;
pub const LoadedTable = manifest.LoadedTable;

pub const CasStats = struct {
    active_tables: usize = 0,
    pending_entries: usize = 0,
    indexed_entries: usize = 0,
    total_disk_bytes: u64 = 0,
    hits: u64 = 0,
    misses: u64 = 0,
    corrupt_tables_skipped: u64 = 0,
    compactions: u64 = 0,
    last_compaction: CompactionStats = .{},
};

pub const CasSession = struct {
    io: Io,
    gpa: std.mem.Allocator,
    root_dir: []u8,
    config: CompactionConfig,
    tables: std.ArrayList(LoadedTable) = .empty,
    pending: std.AutoHashMapUnmanaged([32]u8, []u8) = .empty,
    hot_digests: std.AutoHashMapUnmanaged([32]u8, void) = .empty,
    hits: u64 = 0,
    misses: u64 = 0,
    corrupt_tables_skipped: u64 = 0,
    compactions: u64 = 0,
    last_compaction: CompactionStats = .{},

    pub fn open(io: Io, gpa: std.mem.Allocator, root_dir: []const u8) !CasSession {
        return openWithConfig(io, gpa, root_dir, .{});
    }

    pub fn openWithConfig(
        io: Io,
        gpa: std.mem.Allocator,
        root_dir: []const u8,
        config: CompactionConfig,
    ) !CasSession {
        const clean_root = try fs_safe.validateRootPath(root_dir);
        var session: CasSession = .{
            .io = io,
            .gpa = gpa,
            .root_dir = try gpa.dupe(u8, clean_root),
            .config = config,
        };
        errdefer session.deinit();

        const dir_opt = try fs_safe.openRootDirExisting(io, clean_root);
        const dir = dir_opt orelse return session;
        defer dir.close(io);

        var manifest_names = try manifest.readManifestInDir(io, gpa, dir);
        var idx: usize = 0;
        errdefer {
            for (manifest_names.items[idx..]) |rem| gpa.free(rem);
            manifest_names.deinit(gpa);
        }

        while (idx < manifest_names.items.len) {
            const name = manifest_names.items[idx];
            idx += 1;

            var reader = sstable.SstReader.openInDir(io, gpa, dir, name) catch |err| switch (err) {
                error.OutOfMemory => {
                    gpa.free(name);
                    return error.OutOfMemory;
                },
                error.UnsafeSymlink => {
                    gpa.free(name);
                    return error.UnsafeSymlink;
                },
                error.InvalidCasPath => {
                    gpa.free(name);
                    return error.InvalidCasPath;
                },
                else => {
                    session.corrupt_tables_skipped += 1;
                    gpa.free(name);
                    continue;
                },
            };
            session.tables.append(gpa, .{ .name = name, .reader = reader }) catch |err| {
                reader.deinit(io, gpa);
                gpa.free(name);
                return err;
            };
        }
        manifest_names.deinit(gpa);
        return session;
    }

    pub fn deinit(self: *CasSession) void {
        for (self.tables.items) |*t| {
            t.reader.deinit(self.io, self.gpa);
            self.gpa.free(t.name);
        }
        self.tables.deinit(self.gpa);

        var pit = self.pending.valueIterator();
        while (pit.next()) |v| self.gpa.free(v.*);
        self.pending.deinit(self.gpa);
        self.hot_digests.deinit(self.gpa);
        self.gpa.free(self.root_dir);
        self.* = undefined;
    }

    /// Look up `digest`: checks buffered writes first, then active `.sst` tables
    /// newest-to-oldest (O(log N) binary search in RAM + 1 positional read).
    /// Caller owns the returned slice (`gpa.free`).
    pub fn get(self: *CasSession, digest: [32]u8) !?[]u8 {
        if (self.pending.get(digest)) |buf| {
            const out = try self.gpa.dupe(u8, buf);
            self.hits += 1;
            return out;
        }
        var i: usize = self.tables.items.len;
        while (i > 0) {
            i -= 1;
            const res = self.tables.items[i].reader.get(self.io, self.gpa, digest) catch |err| switch (err) {
                error.CorruptSst => continue,
                else => return err,
            };
            if (res) |buf| {
                self.hot_digests.put(self.gpa, digest, {}) catch {};
                self.hits += 1;
                return buf;
            }
        }
        self.misses += 1;
        return null;
    }

    /// Buffer a cache entry in memory (flushed as ONE immutable `.sst` on `commit()`).
    pub fn put(self: *CasSession, digest: [32]u8, payload: []const u8) !void {
        const copy = try self.gpa.dupe(u8, payload);
        errdefer self.gpa.free(copy);

        const gop = try self.pending.getOrPut(self.gpa, digest);
        if (gop.found_existing) {
            self.gpa.free(gop.value_ptr.*);
        }
        gop.value_ptr.* = copy;
    }

    /// Flush all buffered `put` misses into ONE immutable `.sst` file, atomically
    /// update `manifest.meta`, and trigger idle compaction when over budget.
    pub fn commit(self: *CasSession) !void {
        if (self.pending.count() > 0) {
            const entries = try self.gpa.alloc(sstable.WriteEntry, self.pending.count());
            defer self.gpa.free(entries);

            var it = self.pending.iterator();
            var idx: usize = 0;
            while (it.next()) |e| {
                entries[idx] = .{ .digest = e.key_ptr.*, .payload = e.value_ptr.* };
                idx += 1;
            }
            std.mem.sort(sstable.WriteEntry, entries, {}, sstable.lessThanWriteEntry);

            const dir = try fs_safe.ensureRootDir(self.io, self.root_dir);
            defer dir.close(self.io);

            var name_buf: [64]u8 = undefined;
            const sst_name = try manifest.formatSstName(self.io, &name_buf);
            _ = try sstable.writeSstInDir(
                self.io,
                self.gpa,
                dir,
                sst_name,
                manifest.nextUniqueSuffix(self.io),
                entries,
            );
            // A table that no manifest lists is invisible to compaction: delete it when publishing fails.
            manifest.appendToManifestInDir(self.io, self.gpa, dir, sst_name) catch |err| {
                dir.deleteFile(self.io, sst_name) catch {};
                return err;
            };

            const owned_name = try self.gpa.dupe(u8, sst_name);
            errdefer self.gpa.free(owned_name);
            var reader = try sstable.SstReader.openInDir(self.io, self.gpa, dir, sst_name);
            errdefer reader.deinit(self.io, self.gpa);
            try self.tables.append(self.gpa, .{ .name = owned_name, .reader = reader });

            var pit = self.pending.valueIterator();
            while (pit.next()) |v| self.gpa.free(v.*);
            self.pending.clearRetainingCapacity();
        }
        _ = try self.compactWithStats();
    }

    pub fn compactWithStats(self: *CasSession) !CompactionStats {
        const st = try manifest.compactWithStats(
            self.io,
            self.gpa,
            self.root_dir,
            self.config,
            &self.tables,
            &self.hot_digests,
        );
        if (st.ran) {
            self.compactions += 1;
            self.last_compaction = st;
        }
        return st;
    }

    pub fn compactIfNeeded(self: *CasSession) !bool {
        const st = try self.compactWithStats();
        return st.ran;
    }

    pub fn activeTableCount(self: *const CasSession) usize {
        return self.tables.items.len;
    }

    pub fn totalDiskBytes(self: *const CasSession) u64 {
        var total: u64 = 0;
        for (self.tables.items) |t| total +|= t.reader.file_size;
        return total;
    }

    pub fn stats(self: *const CasSession) CasStats {
        var indexed: usize = 0;
        for (self.tables.items) |t| indexed +|= t.reader.entries.len;
        return .{
            .active_tables = self.tables.items.len,
            .pending_entries = self.pending.count(),
            .indexed_entries = indexed,
            .total_disk_bytes = self.totalDiskBytes(),
            .hits = self.hits,
            .misses = self.misses,
            .corrupt_tables_skipped = self.corrupt_tables_skipped,
            .compactions = self.compactions,
            .last_compaction = self.last_compaction,
        };
    }
};

/// Backwards-compatible single-shot CAS facade delegating to `CasSession`.
pub const Cas = struct {
    root_dir: []const u8 = ".hull/cas",
    compaction: CompactionConfig = .{},

    pub fn openSession(self: Cas, io: Io, gpa: std.mem.Allocator) !CasSession {
        return CasSession.openWithConfig(io, gpa, self.root_dir, self.compaction);
    }

    pub fn put(
        self: Cas,
        io: Io,
        digest: [32]u8,
        payload: []const u8,
    ) !void {
        var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
        defer arena.deinit();
        var session = try self.openSession(io, arena.allocator());
        defer session.deinit();
        try session.put(digest, payload);
        try session.commit();
    }

    pub fn get(
        self: Cas,
        io: Io,
        gpa: std.mem.Allocator,
        digest: [32]u8,
    ) !?[]u8 {
        var session = try self.openSession(io, gpa);
        defer session.deinit();
        return session.get(digest);
    }
};

test {
    _ = @import("tests.zig");
    _ = @import("tests_cas_stress.zig");
    _ = @import("tests_hardening.zig");
    _ = @import("tests_publish_failure.zig");
}
