//! Lightweight multi-file `use` linker for `hull-headless`.
//! Discovers nearest `.config.hull` `packages { ... }` mappings and flattens
//! top-level `use` imports in topological order with diamond deduplication.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");

pub fn loadLinkedSource(io: Io, gpa: std.mem.Allocator, entry_path: []const u8) ![]u8 {
    const entry_canon = try sys.realPathAlloc(io, gpa, entry_path);
    defer gpa.free(entry_canon);

    var pkg_map: std.StringHashMapUnmanaged([]u8) = .empty;
    defer {
        var it = pkg_map.iterator();
        while (it.next()) |e| {
            gpa.free(e.key_ptr.*);
            gpa.free(e.value_ptr.*);
        }
        pkg_map.deinit(gpa);
    }
    try loadConfigPackages(io, gpa, entry_canon, &pkg_map);

    var visited: std.StringHashMapUnmanaged(u8) = .empty;
    defer {
        var it = visited.keyIterator();
        while (it.next()) |k| gpa.free(k.*);
        visited.deinit(gpa);
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    var single_raw: ?[]u8 = null;
    errdefer if (single_raw) |s| gpa.free(s);

    try visit(io, gpa, &pkg_map, &visited, &out, &single_raw, entry_canon, true);
    if (single_raw) |raw| return raw;
    return out.toOwnedSlice(gpa);
}

fn visit(
    io: Io,
    gpa: std.mem.Allocator,
    pkg_map: *const std.StringHashMapUnmanaged([]u8),
    visited: *std.StringHashMapUnmanaged(u8),
    out: *std.ArrayList(u8),
    single_raw: *?[]u8,
    canon: []const u8,
    is_entry: bool,
) anyerror!void {
    if (visited.get(canon)) |st| {
        if (st == 2) return;
        return error.ImportCycle;
    }
    const key = try gpa.dupe(u8, canon);
    visited.put(gpa, key, 1) catch |err| {
        gpa.free(key);
        return err;
    };

    const raw = try sys.readFileAlloc(io, gpa, key);
    var moved = false;
    defer if (!moved) gpa.free(raw);

    var imports: std.ArrayList([]const u8) = .empty;
    defer imports.deinit(gpa);
    var stripped: std.ArrayList(u8) = .empty;
    defer stripped.deinit(gpa);

    var depth: usize = 0;
    var pos: usize = 0;
    while (pos < raw.len) {
        const nl = std.mem.indexOfScalarPos(u8, raw, pos, '\n');
        const line = raw[pos..(nl orelse raw.len)];
        const next_pos = if (nl) |n| n + 1 else raw.len;
        if (depth == 0) {
            if (parseUseLine(line)) |spec| {
                try imports.append(gpa, spec);
                pos = next_pos;
                continue;
            }
        }
        updateDepth(line, &depth);
        try stripped.appendSlice(gpa, raw[pos..next_pos]);
        pos = next_pos;
    }

    if (is_entry and imports.items.len == 0) {
        single_raw.* = raw;
        moved = true;
        try visited.put(gpa, key, 2);
        return;
    }

    for (imports.items) |spec| {
        const dep = try resolveImport(io, gpa, pkg_map, key, spec);
        defer gpa.free(dep);
        try visit(io, gpa, pkg_map, visited, out, single_raw, dep, false);
    }

    try out.appendSlice(gpa, "// @module ");
    try out.appendSlice(gpa, key);
    try out.append(gpa, '\n');
    try out.appendSlice(gpa, stripped.items);
    if (stripped.items.len > 0 and stripped.items[stripped.items.len - 1] != '\n') try out.append(gpa, '\n');
    try visited.put(gpa, key, 2);
}

fn loadConfigPackages(
    io: Io,
    gpa: std.mem.Allocator,
    entry_canon: []const u8,
    pkg_map: *std.StringHashMapUnmanaged([]u8),
) !void {
    var cur: []const u8 = std.fs.path.dirname(entry_canon) orelse ".";
    while (true) {
        const cand = try std.fs.path.join(gpa, &.{ cur, ".config.hull" });
        defer gpa.free(cand);
        if (sys.readFileAlloc(io, gpa, cand)) |src| {
            defer gpa.free(src);
            try parsePackagesBlock(gpa, src, cur, pkg_map);
            return;
        } else |_| {}
        const parent = std.fs.path.dirname(cur) orelse break;
        if (std.mem.eql(u8, parent, cur)) break;
        cur = parent;
    }
}

fn parsePackagesBlock(
    gpa: std.mem.Allocator,
    src: []const u8,
    cfg_dir: []const u8,
    pkg_map: *std.StringHashMapUnmanaged([]u8),
) !void {
    const start = std.mem.indexOf(u8, src, "packages") orelse return;
    const lb = std.mem.indexOfScalarPos(u8, src, start, '{') orelse return;
    const rb = std.mem.indexOfScalarPos(u8, src, lb + 1, '}') orelse return;
    var i = lb + 1;
    while (i < rb) {
        const q1 = std.mem.indexOfScalarPos(u8, src, i, '"') orelse break;
        if (q1 >= rb) break;
        const q2 = std.mem.indexOfScalarPos(u8, src, q1 + 1, '"') orelse break;
        if (q2 >= rb) break;
        const q3 = std.mem.indexOfScalarPos(u8, src, q2 + 1, '"') orelse break;
        if (q3 >= rb) break;
        const q4 = std.mem.indexOfScalarPos(u8, src, q3 + 1, '"') orelse break;
        if (q4 >= rb) break;
        const k = src[q1 + 1 .. q2];
        const v = src[q3 + 1 .. q4];
        const resolved = if (std.fs.path.isAbsolute(v)) try gpa.dupe(u8, v) else try std.fs.path.resolve(gpa, &.{ cfg_dir, v });
        if (pkg_map.getPtr(k)) |slot| {
            gpa.free(slot.*);
            slot.* = resolved;
        } else {
            const kd = gpa.dupe(u8, k) catch |err| {
                gpa.free(resolved);
                return err;
            };
            pkg_map.put(gpa, kd, resolved) catch |err| {
                gpa.free(kd);
                gpa.free(resolved);
                return err;
            };
        }
        i = q4 + 1;
    }
}

fn resolveImport(
    io: Io,
    gpa: std.mem.Allocator,
    pkg_map: *const std.StringHashMapUnmanaged([]u8),
    importer: []const u8,
    spec: []const u8,
) ![]u8 {
    const with_ext = if (std.mem.endsWith(u8, spec, ".hull"))
        try gpa.dupe(u8, spec)
    else
        try std.fmt.allocPrint(gpa, "{s}.hull", .{spec});
    defer gpa.free(with_ext);
    if (std.fs.path.isAbsolute(with_ext)) return sys.realPathAlloc(io, gpa, with_ext) catch return error.ModuleNotFound;

    const is_rel = std.mem.startsWith(u8, spec, "./") or std.mem.startsWith(u8, spec, "../");
    if (!is_rel) {
        const slash = std.mem.indexOfScalar(u8, spec, '/');
        const pkg = if (slash) |idx| spec[0..idx] else spec;
        if (pkg_map.get(pkg)) |dir| {
            const sub = if (slash) |idx| spec[idx + 1 ..] else "index";
            const sub_ext = if (std.mem.endsWith(u8, sub, ".hull"))
                try gpa.dupe(u8, sub)
            else
                try std.fmt.allocPrint(gpa, "{s}.hull", .{sub});
            defer gpa.free(sub_ext);
            const cand = try std.fs.path.resolve(gpa, &.{ dir, sub_ext });
            defer gpa.free(cand);
            if (sys.realPathAlloc(io, gpa, cand)) |c| return c else |_| {}
        }
    }
    const base_dir = std.fs.path.dirname(importer) orelse ".";
    const local = try std.fs.path.resolve(gpa, &.{ base_dir, with_ext });
    defer gpa.free(local);
    if (sys.realPathAlloc(io, gpa, local)) |c| return c else |_| {}
    if (!is_rel) if (sys.realPathAlloc(io, gpa, with_ext)) |c| return c else |_| {};
    return error.ModuleNotFound;
}

fn parseUseLine(line: []const u8) ?[]const u8 {
    var s = std.mem.trim(u8, line, " \t\r");
    if (std.mem.startsWith(u8, s, "pub") and s.len > 3 and (s[3] == ' ' or s[3] == '\t')) {
        s = std.mem.trimStart(u8, s[3..], " \t");
    }
    if (!std.mem.startsWith(u8, s, "use") or s.len <= 3 or (s[3] != ' ' and s[3] != '\t')) return null;
    s = std.mem.trimStart(u8, s[3..], " \t");
    if (s.len == 0 or std.mem.startsWith(u8, s, "//")) return null;
    if (s[0] == '"') {
        const close = std.mem.indexOfScalarPos(u8, s, 1, '"') orelse return null;
        return if (close > 1) s[1..close] else null;
    }
    const no_c = if (std.mem.indexOf(u8, s, "//")) |c| s[0..c] else s;
    const tr = std.mem.trimEnd(u8, no_c, " \t");
    return if (tr.len > 0) tr[0..(std.mem.indexOfAny(u8, tr, " \t") orelse tr.len)] else null;
}

fn updateDepth(line: []const u8, depth: *usize) void {
    var in_str = false;
    var i: usize = 0;
    while (i < line.len) : (i += 1) {
        const c = line[i];
        if (in_str) {
            if (c == '\\' and i + 1 < line.len) i += 1 else if (c == '"') in_str = false;
            continue;
        }
        if (c == '/' and i + 1 < line.len and line[i + 1] == '/') break;
        if (c == '"') in_str = true else if (c == '{') depth.* += 1 else if (c == '}' and depth.* > 0) depth.* -= 1;
    }
}
