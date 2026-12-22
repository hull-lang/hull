//! A table that the manifest does not list is never read, compacted or deleted.
//! These tests make the manifest update fail and check that no such table stays.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const cas = @import("root.zig");
const manifest = cas.manifest;

fn countTables(io: Io, path: []const u8) !usize {
    const dir = try Io.Dir.cwd().openDir(io, path, .{ .iterate = true });
    defer dir.close(io);
    var it = dir.iterate();
    var n: usize = 0;
    while (try it.next(io)) |entry| {
        if (std.mem.endsWith(u8, entry.name, ".sst")) n += 1;
    }
    return n;
}

/// A directory at the manifest path makes each manifest read fail.
fn blockManifest(io: Io, comptime dir: []const u8) !void {
    try Io.Dir.cwd().deleteFile(io, dir ++ "/" ++ manifest.manifest_filename);
    try sys.ensureDir(io, dir ++ "/" ++ manifest.manifest_filename);
}

test "commit and compaction delete the new table when the manifest update fails" {
    const io = std.testing.io;
    const dir = ".zig-cache/tmp-cas-publish-failure";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);

    var s = try cas.CasSession.openWithConfig(io, std.testing.allocator, dir, .{ .max_sst_files = 2 });
    defer s.deinit();
    for (0..2) |i| {
        try s.put(@splat(@intCast(i + 1)), "payload");
        try s.commit();
    }
    try std.testing.expectEqual(@as(usize, 2), try countTables(io, dir));
    try blockManifest(io, dir);

    try s.put(@splat(9), "payload");
    try std.testing.expect(std.meta.isError(s.commit()));
    try std.testing.expectEqual(@as(usize, 2), try countTables(io, dir));

    s.config.max_sst_files = 1;
    try std.testing.expect(std.meta.isError(s.compactWithStats()));
    try std.testing.expectEqual(@as(usize, 2), try countTables(io, dir));
}

fn readNamesOnce(gpa: std.mem.Allocator, dir: Io.Dir) !void {
    var names = try manifest.readManifestInDir(std.testing.io, gpa, dir);
    manifest.freeNameList(gpa, &names);
}

fn appendNameOnce(gpa: std.mem.Allocator, dir: Io.Dir) !void {
    try manifest.appendToManifestInDir(std.testing.io, gpa, dir, "b.sst");
    try manifest.appendToManifestInDir(std.testing.io, gpa, dir, "a.sst");
}

test "manifest read and append free table names on each allocation failure" {
    const io = std.testing.io;
    const path = ".zig-cache/tmp-cas-manifest-alloc";
    sys.deleteTreeBestEffort(io, path);
    defer sys.deleteTreeBestEffort(io, path);
    try sys.ensureDir(io, path);
    const dir = try Io.Dir.cwd().openDir(io, path, .{});
    defer dir.close(io);
    try manifest.appendToManifestInDir(io, std.testing.allocator, dir, "a.sst");
    try std.testing.checkAllAllocationFailures(std.testing.allocator, readNamesOnce, .{dir});
    try sys.writeFile(io, path ++ "/" ++ manifest.manifest_filename, "");
    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
        appendNameOnce(failing.allocator(), dir) catch {};
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) break;
        try sys.writeFile(io, path ++ "/" ++ manifest.manifest_filename, "");
    }
}
