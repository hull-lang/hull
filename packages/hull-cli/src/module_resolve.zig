//! Import path resolution & workspace/package root containment for `module_loader.zig`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const embed_loader = @import("embed_loader.zig");
const mt = @import("module_types.zig");

pub const ResolvedPath = struct {
    path: []const u8,
    owned: bool,
};

pub fn resolveImportPath(
    io: Io,
    gpa: std.mem.Allocator,
    ws_root_canon: []const u8,
    pkg_roots: *const std.StringHashMapUnmanaged([]u8),
    states: *const std.StringHashMapUnmanaged(mt.VisitState),
    canon_cache: *std.StringHashMapUnmanaged([]u8),
    err_info: ?*mt.LoadErrorInfo,
    importer_canon: []const u8,
    spec: []const u8,
    display_path: []const u8,
    line: u32,
) !ResolvedPath {
    if (std.mem.indexOfScalar(u8, spec, 0) != null or std.mem.indexOfScalar(u8, spec, '\\') != null) {
        return rejectPath(gpa, err_info, display_path, line, "invalid `use` path `{s}` (NUL or backslash forbidden)", .{spec});
    }
    var ext_buf: [512]u8 = undefined;
    const with_ext = try mt.appendExtBuf(&ext_buf, gpa, spec);
    defer if (with_ext.owned) gpa.free(with_ext.slice);

    if (std.fs.path.isAbsolute(with_ext.slice)) {
        if (!isAllowedAnyRoot(ws_root_canon, pkg_roots, with_ext.slice)) {
            return rejectPath(gpa, err_info, display_path, line, "absolute `use` path `{s}` escapes workspace root", .{spec});
        }
        const res = (try resolveCandidate(io, gpa, states, canon_cache, with_ext.slice)) orelse return error.ModuleNotFound;
        if (!isAllowedAnyRoot(ws_root_canon, pkg_roots, res.path)) {
            if (res.owned) gpa.free(res.path);
            return rejectPath(gpa, err_info, display_path, line, "`use` target `{s}` symlink escapes workspace root", .{spec});
        }
        return res;
    }

    const is_rel = std.mem.startsWith(u8, spec, "./") or std.mem.startsWith(u8, spec, "../");
    if (!is_rel) {
        const sp = mt.splitPackageSpec(spec);
        const pkg_name = sp.pkg;
        if (pkg_roots.get(pkg_name)) |pkg_root| {
            const sub = sp.sub orelse "index";
            if (sub.len == 0) return error.ModuleNotFound;
            var sub_buf: [512]u8 = undefined;
            const sub_ext = try mt.appendExtBuf(&sub_buf, gpa, sub);
            defer if (sub_ext.owned) gpa.free(sub_ext.slice);
            const cand_pkg = try std.fs.path.resolve(gpa, &.{ pkg_root, sub_ext.slice });
            defer gpa.free(cand_pkg);
            if (!embed_loader.isPathWithinRoot(cand_pkg, pkg_root)) {
                return rejectPath(gpa, err_info, display_path, line, "`use` import `{s}` escapes package `{s}` root", .{ spec, pkg_name });
            }
            const res = (try resolveCandidate(io, gpa, states, canon_cache, cand_pkg)) orelse return error.ModuleNotFound;
            if (!embed_loader.isPathWithinRoot(res.path, pkg_root)) {
                if (res.owned) gpa.free(res.path);
                return rejectPath(gpa, err_info, display_path, line, "`use` import `{s}` symlink escapes package `{s}` root", .{ spec, pkg_name });
            }
            return res;
        }
    }

    const importer_root = allowedRootForCanon(ws_root_canon, pkg_roots, importer_canon);
    const importer_dir = std.fs.path.dirname(importer_canon) orelse ".";
    const cand_local = try std.fs.path.resolve(gpa, &.{ importer_dir, with_ext.slice });
    defer gpa.free(cand_local);
    if (!embed_loader.isPathWithinRoot(cand_local, importer_root)) {
        return rejectPath(gpa, err_info, display_path, line, "`use` import `{s}` escapes workspace root", .{spec});
    }
    const res = (try resolveCandidate(io, gpa, states, canon_cache, cand_local)) orelse return error.ModuleNotFound;
    if (!embed_loader.isPathWithinRoot(res.path, importer_root)) {
        if (res.owned) gpa.free(res.path);
        return rejectPath(gpa, err_info, display_path, line, "`use` import `{s}` symlink target escapes workspace root", .{spec});
    }
    return res;
}

pub fn allowedRootForCanon(
    ws_root_canon: []const u8,
    pkg_roots: *const std.StringHashMapUnmanaged([]u8),
    importer_canon: []const u8,
) []const u8 {
    if (embed_loader.isPathWithinRoot(importer_canon, ws_root_canon)) return ws_root_canon;
    var it = pkg_roots.valueIterator();
    while (it.next()) |pr| if (embed_loader.isPathWithinRoot(importer_canon, pr.*)) return pr.*;
    return ws_root_canon;
}

pub fn isAllowedAnyRoot(
    ws_root_canon: []const u8,
    pkg_roots: *const std.StringHashMapUnmanaged([]u8),
    path: []const u8,
) bool {
    if (embed_loader.isPathWithinRoot(path, ws_root_canon)) return true;
    var it = pkg_roots.valueIterator();
    while (it.next()) |pr| if (embed_loader.isPathWithinRoot(path, pr.*)) return true;
    return false;
}

fn resolveCandidate(
    io: Io,
    gpa: std.mem.Allocator,
    states: *const std.StringHashMapUnmanaged(mt.VisitState),
    canon_cache: *std.StringHashMapUnmanaged([]u8),
    cand: []const u8,
) !?ResolvedPath {
    if (states.getKey(cand)) |canon| return .{ .path = canon, .owned = false };
    if (canon_cache.get(cand)) |canon| return .{ .path = canon, .owned = false };
    const canon = sys.realPathAlloc(io, gpa, cand) catch return null;
    if (std.mem.eql(u8, cand, canon)) return .{ .path = canon, .owned = true };
    errdefer gpa.free(canon);
    const k = try gpa.dupe(u8, cand);
    errdefer gpa.free(k);
    try canon_cache.put(gpa, k, canon);
    return .{ .path = canon, .owned = false };
}

fn rejectPath(
    gpa: std.mem.Allocator,
    err_info: ?*mt.LoadErrorInfo,
    display_path: []const u8,
    line: u32,
    comptime fmt: []const u8,
    args: anytype,
) error{ ModulePathInvalid, OutOfMemory } {
    if (err_info) |info| {
        const msg = try std.fmt.allocPrint(gpa, fmt, args);
        defer gpa.free(msg);
        info.setFull(gpa, "E_USE_PATH", display_path, line, 1, msg, "Keep `use` imports inside the workspace root or configured `.config.hull` package directories.");
    }
    return error.ModulePathInvalid;
}
