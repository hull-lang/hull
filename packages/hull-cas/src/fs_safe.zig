//! Path-traversal & symlink-safe filesystem primitives for `hull-cas`.
//! Enforces `O_NOFOLLOW`, `resolve_beneath`, regular-file `fstat` checks,
//! and durable `O_EXCL` + `0600` + `fsync` + atomic `rename` writes.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");

pub const SafeFsError = error{
    InvalidCasPath,
    UnsafeSymlink,
};

pub const max_basename_len: usize = 128;

const file_perms: Io.File.Permissions = if (@hasDecl(Io.File.Permissions, "fromMode"))
    .fromMode(0o600)
else
    .default_file;

pub fn trimTrailingSlashes(path: []const u8) []const u8 {
    var end = path.len;
    while (end > 1 and path[end - 1] == '/') : (end -= 1) {}
    return path[0..end];
}

pub fn validateRootPath(root_dir: []const u8) SafeFsError![]const u8 {
    if (root_dir.len == 0) return error.InvalidCasPath;
    if (std.mem.indexOfAny(u8, root_dir, "\x00\\") != null) return error.InvalidCasPath;

    var it = std.mem.splitScalar(u8, root_dir, '/');
    while (it.next()) |seg| {
        if (std.mem.eql(u8, seg, "..")) return error.InvalidCasPath;
    }
    const clean = trimTrailingSlashes(root_dir);
    if (clean.len == 0) return error.InvalidCasPath;
    return clean;
}

pub fn validateFilePath(path: []const u8) SafeFsError![]const u8 {
    if (path.len == 0 or path[path.len - 1] == '/') return error.InvalidCasPath;
    return validateRootPath(path);
}

pub fn isValidBasename(name: []const u8) bool {
    if (name.len == 0 or name.len > max_basename_len) return false;
    if (!std.ascii.isAlphanumeric(name[0])) return false;
    if (std.mem.indexOf(u8, name, "..") != null) return false;
    for (name) |c| {
        if (!(std.ascii.isAlphanumeric(c) or c == '.' or c == '_' or c == '-')) return false;
    }
    return true;
}

pub fn isValidShardName(name: []const u8) bool {
    if (!isValidBasename(name)) return false;
    if (std.mem.endsWith(u8, name, ".sst")) return name.len > 4;
    if (std.mem.endsWith(u8, name, ".bsst")) return name.len > 5;
    return false;
}

pub fn joinSafePath(buf: []u8, root_dir: []const u8, name: []const u8) ![]const u8 {
    const clean_root = try validateRootPath(root_dir);
    if (!isValidBasename(name)) return error.InvalidCasPath;
    if (std.mem.eql(u8, clean_root, "/")) {
        return std.fmt.bufPrint(buf, "/{s}", .{name});
    }
    return std.fmt.bufPrint(buf, "{s}/{s}", .{ clean_root, name });
}

pub fn nextRandomSuffix(io: Io, seq: *std.atomic.Value(u64)) u64 {
    var rand_bytes: [8]u8 = undefined;
    io.random(&rand_bytes);
    const rand_u64 = std.mem.readInt(u64, &rand_bytes, .little);
    const ts = sys.nowMonotonic(io);
    const ns_low: u64 = @truncate(@as(u96, @bitCast(ts.nanoseconds)));
    const step = seq.fetchAdd(1, .monotonic);
    return rand_u64 ^ ns_low ^ (step *% 0x9e3779b97f4a7c15);
}

fn openSubDirNoFollow(io: Io, parent: Io.Dir, sub: []const u8) !Io.Dir {
    return parent.openDir(io, sub, .{ .follow_symlinks = false }) catch |err| switch (err) {
        error.SymLinkLoop => return error.UnsafeSymlink,
        error.NotDir => {
            if (parent.statFile(io, sub, .{ .follow_symlinks = false })) |st| {
                if (st.kind == .sym_link) return error.UnsafeSymlink;
            } else |_| {}
            return error.NotDir;
        },
        else => return err,
    };
}

/// Opens an existing CAS root directory without following symlinks.
/// Returns `null` if the directory does not exist yet.
/// For relative paths, verifies every intermediate path component is non-symlink.
pub fn openRootDirExisting(io: Io, root_dir: []const u8) !?Io.Dir {
    const clean = try validateRootPath(root_dir);
    const cwd = Io.Dir.cwd();

    if (clean[0] == '/') {
        return openSubDirNoFollow(io, cwd, clean) catch |err| switch (err) {
            error.FileNotFound => return null,
            else => return err,
        };
    }

    var cur = cwd;
    var owned = false;
    errdefer if (owned) cur.close(io);

    var it = std.mem.splitScalar(u8, clean, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        const next = openSubDirNoFollow(io, cur, seg) catch |err| switch (err) {
            error.FileNotFound => {
                if (owned) cur.close(io);
                return null;
            },
            else => return err,
        };
        if (owned) cur.close(io);
        cur = next;
        owned = true;
    }
    if (!owned) return try openSubDirNoFollow(io, cwd, ".");
    return cur;
}

/// Creates (if missing) and opens a CAS root directory without following symlinks.
pub fn ensureRootDir(io: Io, root_dir: []const u8) !Io.Dir {
    const clean = try validateRootPath(root_dir);
    const cwd = Io.Dir.cwd();

    if (clean[0] == '/') {
        if (cwd.statFile(io, clean, .{ .follow_symlinks = false })) |st| {
            if (st.kind == .sym_link) return error.UnsafeSymlink;
            if (st.kind != .directory) return error.NotDir;
        } else |err| switch (err) {
            error.FileNotFound => try cwd.createDirPath(io, clean),
            else => return err,
        }
        return try openSubDirNoFollow(io, cwd, clean);
    }

    var cur = cwd;
    var owned = false;
    errdefer if (owned) cur.close(io);

    var it = std.mem.splitScalar(u8, clean, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        const next = openSubDirNoFollow(io, cur, seg) catch |err| switch (err) {
            error.FileNotFound => blk: {
                cur.createDir(io, seg, .default_dir) catch |cerr| switch (cerr) {
                    error.PathAlreadyExists => {},
                    else => return cerr,
                };
                break :blk try openSubDirNoFollow(io, cur, seg);
            },
            else => return err,
        };
        if (owned) cur.close(io);
        cur = next;
        owned = true;
    }
    if (!owned) return try openSubDirNoFollow(io, cwd, ".");
    return cur;
}

fn verifyRegularFile(io: Io, file: Io.File) !Io.File.Stat {
    const st = file.stat(io) catch |err| return err;
    if (st.kind == .sym_link) return error.UnsafeSymlink;
    if (st.kind != .file) return error.InvalidCasPath;
    return st;
}

pub const OpenedFile = struct {
    file: Io.File,
    size: u64,
};

/// Opens a regular file inside an already-verified CAS root handle (`O_NOFOLLOW` + `resolve_beneath`).
pub fn openRegularFileInDir(io: Io, dir: Io.Dir, name: []const u8) !OpenedFile {
    if (!isValidBasename(name)) return error.InvalidCasPath;
    const file = dir.openFile(io, name, .{
        .mode = .read_only,
        .allow_directory = false,
        .follow_symlinks = false,
        .resolve_beneath = true,
    }) catch |err| switch (err) {
        error.SymLinkLoop => return error.UnsafeSymlink,
        else => return err,
    };
    errdefer file.close(io);
    const st = try verifyRegularFile(io, file);
    return .{ .file = file, .size = st.size };
}

/// Opens a regular file by full path without following symlinks.
/// For relative paths, walks parent components with `follow_symlinks = false`.
pub fn openRegularFilePath(io: Io, path: []const u8) !OpenedFile {
    const clean = try validateFilePath(path);
    if (clean[0] != '/') {
        if (std.fs.path.dirname(clean)) |parent_path| {
            const base = std.fs.path.basename(clean);
            const dir = (try openRootDirExisting(io, parent_path)) orelse return error.FileNotFound;
            defer dir.close(io);
            return openRegularFileInDir(io, dir, base);
        }
    }
    const file = Io.Dir.cwd().openFile(io, clean, .{
        .mode = .read_only,
        .allow_directory = false,
        .follow_symlinks = false,
    }) catch |err| switch (err) {
        error.SymLinkLoop => return error.UnsafeSymlink,
        else => return err,
    };
    errdefer file.close(io);
    const st = try verifyRegularFile(io, file);
    return .{ .file = file, .size = st.size };
}

/// Reads a regular file inside `dir` up to `max_bytes` without following symlinks.
pub fn readFileBoundedInDir(
    io: Io,
    gpa: std.mem.Allocator,
    dir: Io.Dir,
    name: []const u8,
    max_bytes: usize,
) ![]u8 {
    const opened = try openRegularFileInDir(io, dir, name);
    defer opened.file.close(io);
    if (opened.size > max_bytes) return error.FileTooBig;

    const alloc_len: usize = @intCast(opened.size);
    const buf = try gpa.alloc(u8, alloc_len);
    errdefer gpa.free(buf);
    if (alloc_len == 0) return buf;

    const n = try opened.file.readPositionalAll(io, buf, 0);
    if (n == alloc_len) return buf;
    return try gpa.realloc(buf, n);
}

/// Durable atomic write inside a verified directory handle:
/// creates a unique sibling temp file (`O_EXCL`, `0600`, `resolve_beneath`),
/// writes all bytes, `fsync`s the file, closes it, and atomically renames it.
pub fn writeFileAtomicInDir(
    io: Io,
    dir: Io.Dir,
    final_name: []const u8,
    seed_suffix: u64,
    data: []const u8,
) !void {
    if (!isValidBasename(final_name)) return error.InvalidCasPath;

    if (dir.statFile(io, final_name, .{ .follow_symlinks = false })) |st| {
        if (st.kind == .sym_link) return error.UnsafeSymlink;
        if (st.kind != .file) return error.InvalidCasPath;
    } else |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    }

    var tmp_buf: [max_basename_len + 32]u8 = undefined;
    var tmp_name: []const u8 = "";
    var file: Io.File = undefined;
    var created = false;

    for (0..16) |attempt| {
        var rand_bytes: [8]u8 = undefined;
        io.random(&rand_bytes);
        const tag = std.mem.readInt(u64, &rand_bytes, .little) ^
            seed_suffix ^ (@as(u64, attempt) *% 0x9e3779b97f4a7c15);
        tmp_name = try std.fmt.bufPrint(&tmp_buf, ".{s}.{x:0>16}.tmp", .{ final_name, tag });
        file = dir.createFile(io, tmp_name, .{
            .exclusive = true,
            .truncate = true,
            .permissions = file_perms,
            .resolve_beneath = true,
        }) catch |err| switch (err) {
            error.PathAlreadyExists => continue,
            else => return err,
        };
        created = true;
        break;
    }
    if (!created) return error.PathAlreadyExists;

    errdefer dir.deleteFile(io, tmp_name) catch {};
    {
        var closed = false;
        errdefer if (!closed) file.close(io);
        try file.writeStreamingAll(io, data);
        try file.sync(io);
        file.close(io);
        closed = true;
    }
    try Io.Dir.rename(dir, tmp_name, dir, final_name, io);
}
