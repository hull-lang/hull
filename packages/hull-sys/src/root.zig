//! Single OS/stdlib I/O boundary for Zig 0.16.
//! Keep all `std.Io` filesystem and clock calls isolated here so future Zig
//! stdlib changes touch only this file.

const std = @import("std");
const Io = std.Io;

pub const File = Io.File;
pub const max_source_bytes: usize = 16 * 1024 * 1024;

pub fn readFileAlloc(io: Io, gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    return Io.Dir.cwd().readFileAlloc(io, path, gpa, .limited(max_source_bytes));
}

/// Resolve `path` (relative to cwd or absolute) to its canonical filesystem path.
pub fn realPathAlloc(io: Io, gpa: std.mem.Allocator, path: []const u8) ![]u8 {
    var buf: [Io.Dir.max_path_bytes]u8 = undefined;
    const n = try Io.Dir.cwd().realPathFile(io, path, &buf);
    return gpa.dupe(u8, buf[0..n]);
}

pub fn openFileRead(io: Io, path: []const u8) !File {
    return Io.Dir.cwd().openFile(io, path, .{ .mode = .read_only });
}

pub fn closeFile(io: Io, file: File) void {
    file.close(io);
}

pub fn fileLength(io: Io, file: File) !u64 {
    return file.length(io);
}

/// Cross-platform positional read (`pread` on POSIX, `OVERLAPPED` on Windows).
/// Zero `mmap`, thread-safe, never mutates the file seek position.
pub fn readPositionalAll(io: Io, file: File, buf: []u8, offset: u64) !usize {
    return file.readPositionalAll(io, buf, offset);
}

pub fn ensureDir(io: Io, path: []const u8) !void {
    try Io.Dir.cwd().createDirPath(io, path);
}

pub fn writeFile(io: Io, path: []const u8, data: []const u8) !void {
    try Io.Dir.cwd().writeFile(io, .{ .sub_path = path, .data = data });
}

/// Lock-free atomic write via sibling temp file + atomic rename.
/// Safe under concurrent agent swarms sharing `.hull/cas/`.
pub fn writeFileAtomic(
    io: Io,
    dir_path: []const u8,
    final_path: []const u8,
    unique_suffix: u64,
    data: []const u8,
) !void {
    const cwd = Io.Dir.cwd();
    try cwd.createDirPath(io, dir_path);
    var tmp_buf: [512]u8 = undefined;
    const tmp_path = try std.fmt.bufPrint(&tmp_buf, "{s}.tmp.{x}", .{ final_path, unique_suffix });
    try cwd.writeFile(io, .{ .sub_path = tmp_path, .data = data });
    Io.Dir.rename(cwd, tmp_path, cwd, final_path, io) catch |err| {
        cwd.deleteFile(io, tmp_path) catch {};
        return err;
    };
}

/// Best-effort file deletion (ignores missing files and Windows sharing errors).
pub fn deleteFileBestEffort(io: Io, path: []const u8) void {
    Io.Dir.cwd().deleteFile(io, path) catch {};
}

/// Best-effort recursive directory deletion (used by test cleanup).
pub fn deleteTreeBestEffort(io: Io, path: []const u8) void {
    Io.Dir.cwd().deleteTree(io, path) catch {};
}

pub fn nowMonotonic(io: Io) Io.Timestamp {
    return Io.Clock.now(.awake, io);
}

pub fn elapsedUs(io: Io, start: Io.Timestamp) u64 {
    const dur = start.durationTo(Io.Clock.now(.awake, io));
    if (dur.nanoseconds <= 0) return 0;
    return @intCast(@divTrunc(dur.nanoseconds, 1000));
}
