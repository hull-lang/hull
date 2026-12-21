//! Compile-time `@embed("relative/path.wgsl")` expansion and security guard.
//! Scans `.hull` source outside `//` comments and `"..."` string literals,
//! resolves relative paths against the importer's directory within the workspace
//! root, rejects absolute paths / root escapes / NUL bytes with `E_EMBED_PATH`,
//! encodes file bytes as escaped Slab string literals, and records canonical
//! paths + SHA-256 digests for `hull dev` / `hull lock` tracking.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const config_loader = @import("config_loader.zig");

pub const MAX_EMBED_BYTES: usize = 4 * 1024 * 1024;
pub const MAX_TOTAL_EMBED_BYTES: usize = 16 * 1024 * 1024;

pub const ErrorLoc = struct {
    line: u32 = 1,
    col: u32 = 1,
};

pub const EmbeddedFile = struct {
    path: []u8,
    display_path: []u8,
    hash: [32]u8,
    size: usize = 0,

    pub fn deinit(self: EmbeddedFile, gpa: std.mem.Allocator) void {
        gpa.free(self.path);
        gpa.free(self.display_path);
    }
};

pub fn isPathWithinRoot(path: []const u8, root: []const u8) bool {
    if (root.len == 0) return false;
    if (std.mem.eql(u8, root, "/")) return path.len > 0 and path[0] == '/';
    if (std.mem.eql(u8, path, root)) return true;
    if (!std.mem.startsWith(u8, path, root)) return false;
    return if (root[root.len - 1] == '/') true else path[root.len] == '/';
}

pub fn allowedRootFor(cfg: *const config_loader.SlabConfig, entry_canon: []const u8, importer_canon: []const u8) []const u8 {
    if (cfg.config_dir) |dir| {
        if (isPathWithinRoot(importer_canon, dir)) return dir;
        var it = cfg.packages.valueIterator();
        while (it.next()) |pkg_dir| {
            if (isPathWithinRoot(importer_canon, pkg_dir.*)) return pkg_dir.*;
        }
    }
    return std.fs.path.dirname(entry_canon) orelse ".";
}

/// Expands all `@embed("...")` expressions in `raw`. Returns `null` if no
/// `@embed(...)` directive was found outside comments and string literals.
pub fn expandEmbeds(
    io: Io,
    gpa: std.mem.Allocator,
    raw: []const u8,
    importer_canon: []const u8,
    allowed_root: []const u8,
    embeds: *std.ArrayList(EmbeddedFile),
    embed_seen: *std.StringHashMapUnmanaged(void),
    err_slot: ?*?[]u8,
    err_loc: ?*ErrorLoc,
) !?[]u8 {
    if (std.mem.indexOf(u8, raw, "@embed") == null) return null;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var expanded = false;

    var root_canon_owned: ?[]u8 = null;
    defer if (root_canon_owned) |rc| gpa.free(rc);
    var total_embed_bytes: usize = 0;
    for (embeds.items) |ef| total_embed_bytes +|= ef.size;

    var i: usize = 0;
    while (i < raw.len) {
        const c = raw[i];
        if (c == '/' and i + 1 < raw.len and raw[i + 1] == '/') {
            const start = i;
            i += 2;
            while (i < raw.len and raw[i] != '\n') : (i += 1) {}
            try out.appendSlice(gpa, raw[start..i]);
            continue;
        }
        if (c == '"') {
            const start = i;
            i += 1;
            while (i < raw.len and raw[i] != '\n') {
                if (raw[i] == '\\' and i + 1 < raw.len) {
                    i += 2;
                    continue;
                }
                if (raw[i] == '"') {
                    i += 1;
                    break;
                }
                i += 1;
            }
            try out.appendSlice(gpa, raw[start..i]);
            continue;
        }
        if (c == '@' and std.mem.startsWith(u8, raw[i..], "@embed") and (i + 6 >= raw.len or !isIdentCont(raw[i + 6]))) {
            var j = skipWs(raw, i + 6);
            if (j < raw.len and raw[j] == '(') {
                setErrLoc(err_loc, raw, i);
                j = skipWs(raw, j + 1);
                var spec: std.ArrayList(u8) = .empty;
                defer spec.deinit(gpa);
                j = try parseEmbedStringArg(gpa, raw, j, &spec, err_slot);
                j = skipWs(raw, j);
                if (j >= raw.len or raw[j] != ')') {
                    try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: expected `)` after @embed(\"...\")", .{});
                    return error.EmbedPathInvalid;
                }
                j += 1;
                const root_canon = root_canon_owned orelse blk: {
                    const rc = sys.realPathAlloc(io, gpa, allowed_root) catch {
                        try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: cannot resolve workspace root `{s}`", .{allowed_root});
                        return error.EmbedPathInvalid;
                    };
                    root_canon_owned = rc;
                    break :blk rc;
                };
                try emitEmbeddedLiteral(io, gpa, spec.items, importer_canon, root_canon, &total_embed_bytes, &out, embeds, embed_seen, err_slot);
                expanded = true;
                i = j;
                continue;
            }
        }
        try out.append(gpa, c);
        i += 1;
    }

    if (!expanded) {
        out.deinit(gpa);
        return null;
    }
    return try out.toOwnedSlice(gpa);
}

fn parseEmbedStringArg(
    gpa: std.mem.Allocator,
    raw: []const u8,
    start: usize,
    spec: *std.ArrayList(u8),
    err_slot: ?*?[]u8,
) !usize {
    if (start >= raw.len or raw[start] != '"') {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: @embed(...) requires a string literal path", .{});
        return error.EmbedPathInvalid;
    }
    var j = start + 1;
    while (j < raw.len) {
        const ch = raw[j];
        if (ch == 0) {
            try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: NUL byte is not allowed in @embed path", .{});
            return error.EmbedPathInvalid;
        }
        if (ch == '\n' or ch == '\r') {
            try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: unterminated string literal in @embed(...)", .{});
            return error.EmbedPathInvalid;
        }
        if (ch == '\\' and j + 1 < raw.len) {
            const nx = raw[j + 1];
            if (nx == '0' or (nx == 'x' and j + 3 < raw.len and raw[j + 2] == '0' and raw[j + 3] == '0')) {
                try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: NUL escape is not allowed in @embed path", .{});
                return error.EmbedPathInvalid;
            }
            try spec.append(gpa, nx);
            j += 2;
            continue;
        }
        if (ch == '"') return j + 1;
        try spec.append(gpa, ch);
        j += 1;
    }
    try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: unterminated string literal in @embed(...)", .{});
    return error.EmbedPathInvalid;
}

fn validateEmbedSpec(gpa: std.mem.Allocator, spec: []const u8, err_slot: ?*?[]u8) !void {
    if (spec.len == 0) {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: @embed path must not be empty", .{});
        return error.EmbedPathInvalid;
    }
    if (std.mem.indexOfScalar(u8, spec, 0) != null) {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: NUL byte is not allowed in @embed path", .{});
        return error.EmbedPathInvalid;
    }
    if (spec[0] == '/' or spec[0] == '\\' or (spec.len >= 2 and std.ascii.isAlphabetic(spec[0]) and spec[1] == ':')) {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: absolute path `{s}` is not allowed in @embed(...)", .{spec});
        return error.EmbedPathInvalid;
    }
    if (std.mem.indexOfScalar(u8, spec, '\\') != null) {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: backslash in `{s}` is not allowed in @embed(...)", .{spec});
        return error.EmbedPathInvalid;
    }
}

fn emitEmbeddedLiteral(
    io: Io,
    gpa: std.mem.Allocator,
    spec: []const u8,
    importer_canon: []const u8,
    root_canon: []const u8,
    total_embed_bytes: *usize,
    out: *std.ArrayList(u8),
    embeds: *std.ArrayList(EmbeddedFile),
    embed_seen: *std.StringHashMapUnmanaged(void),
    err_slot: ?*?[]u8,
) !void {
    try validateEmbedSpec(gpa, spec, err_slot);

    const importer_dir = std.fs.path.dirname(importer_canon) orelse ".";
    const resolved = try std.fs.path.resolve(gpa, &.{ importer_dir, spec });
    defer gpa.free(resolved);
    if (!isPathWithinRoot(resolved, root_canon)) {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: @embed(\"{s}\") escapes workspace root", .{spec});
        return error.EmbedPathInvalid;
    }

    const real_path = sys.realPathAlloc(io, gpa, resolved) catch {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_NOT_FOUND]: embedded file `{s}` not found", .{spec});
        return error.EmbedNotFound;
    };
    defer gpa.free(real_path);
    if (!isPathWithinRoot(real_path, root_canon)) {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: @embed(\"{s}\") symlink target escapes workspace root", .{spec});
        return error.EmbedPathInvalid;
    }

    // Stat before opening so FIFOs/pipes/sockets/devices cannot block open().
    const cwd = Io.Dir.cwd();
    const st_pre = cwd.statFile(io, real_path, .{}) catch {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_NOT_FOUND]: cannot stat embedded file `{s}`", .{spec});
        return error.EmbedNotFound;
    };
    if (st_pre.kind != .file) {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: @embed(\"{s}\") must reference a regular file (got {s})", .{ spec, @tagName(st_pre.kind) });
        return error.EmbedPathInvalid;
    }

    const file = cwd.openFile(io, real_path, .{ .mode = .read_only, .allow_directory = false }) catch {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_NOT_FOUND]: cannot read embedded file `{s}`", .{spec});
        return error.EmbedNotFound;
    };
    defer file.close(io);

    // Re-stat and canonicalize the opened fd to defeat TOCTOU swaps to non-regular files or outside root.
    const st = file.stat(io) catch {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_NOT_FOUND]: cannot stat embedded file `{s}`", .{spec});
        return error.EmbedNotFound;
    };
    if (st.kind != .file) {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: @embed(\"{s}\") must reference a regular file (got {s})", .{ spec, @tagName(st.kind) });
        return error.EmbedPathInvalid;
    }
    var fd_path_buf: [Io.Dir.max_path_bytes]u8 = undefined;
    if (file.realPath(io, &fd_path_buf)) |fd_len| {
        if (!isPathWithinRoot(fd_path_buf[0..fd_len], root_canon)) {
            try setErrFmt(gpa, err_slot, "error[E_EMBED_PATH]: @embed(\"{s}\") opened file escapes workspace root", .{spec});
            return error.EmbedPathInvalid;
        }
    } else |_| {}

    if (st.size > MAX_EMBED_BYTES) {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_TOO_LARGE]: @embed(\"{s}\") exceeds {d} byte per-file limit ({d} bytes)", .{ spec, MAX_EMBED_BYTES, st.size });
        return error.EmbedTooLarge;
    }
    const file_size: usize = @intCast(st.size);
    if (total_embed_bytes.* > MAX_TOTAL_EMBED_BYTES or file_size > MAX_TOTAL_EMBED_BYTES - total_embed_bytes.*) {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_TOO_LARGE]: cumulative @embed size exceeds {d} byte limit at `{s}`", .{ MAX_TOTAL_EMBED_BYTES, spec });
        return error.EmbedTooLarge;
    }

    const max_allowed = @min(MAX_EMBED_BYTES, MAX_TOTAL_EMBED_BYTES - total_embed_bytes.*);
    const read_buf = try gpa.alloc(u8, file_size + 1);
    defer gpa.free(read_buf);
    const n_read = file.readPositionalAll(io, read_buf, 0) catch {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_NOT_FOUND]: cannot read embedded file `{s}`", .{spec});
        return error.EmbedNotFound;
    };
    if (n_read > max_allowed) {
        try setErrFmt(gpa, err_slot, "error[E_EMBED_TOO_LARGE]: @embed(\"{s}\") exceeded size limit during read", .{spec});
        return error.EmbedTooLarge;
    }
    const bytes = read_buf[0..n_read];
    total_embed_bytes.* += bytes.len;

    var hash: [32]u8 = undefined;
    std.crypto.hash.sha2.Sha256.hash(bytes, &hash, .{});

    if (!embed_seen.contains(real_path)) {
        const seen_key = try gpa.dupe(u8, real_path);
        embed_seen.put(gpa, seen_key, {}) catch |err| {
            gpa.free(seen_key);
            return err;
        };
        const p_dup = try gpa.dupe(u8, real_path);
        errdefer gpa.free(p_dup);
        const d_dup = try gpa.dupe(u8, spec);
        errdefer gpa.free(d_dup);
        try embeds.append(gpa, .{ .path = p_dup, .display_path = d_dup, .hash = hash, .size = bytes.len });
    }

    try appendEscapedSlabString(gpa, out, bytes);
}

pub fn appendEscapedSlabString(gpa: std.mem.Allocator, out: *std.ArrayList(u8), bytes: []const u8) !void {
    try out.append(gpa, '"');
    for (bytes) |b| {
        switch (b) {
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '"' => try out.appendSlice(gpa, "\\\""),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            0 => try out.appendSlice(gpa, "\\0"),
            else => try out.append(gpa, b),
        }
    }
    try out.append(gpa, '"');
}

fn isIdentCont(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

fn skipWs(s: []const u8, start: usize) usize {
    var i = start;
    while (i < s.len and (s[i] == ' ' or s[i] == '\t' or s[i] == '\r' or s[i] == '\n')) : (i += 1) {}
    return i;
}

fn setErrLoc(loc: ?*ErrorLoc, raw: []const u8, offset: usize) void {
    const out = loc orelse return;
    var line: u32 = 1;
    var col: u32 = 1;
    for (raw[0..@min(offset, raw.len)]) |ch| {
        if (ch == '\n') {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    out.* = .{ .line = line, .col = col };
}

fn setErrFmt(gpa: std.mem.Allocator, slot: ?*?[]u8, comptime fmt: []const u8, args: anytype) !void {
    const s = slot orelse return;
    const msg = try std.fmt.allocPrint(gpa, fmt, args);
    if (s.*) |old| gpa.free(old);
    s.* = msg;
}
