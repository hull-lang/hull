//! Shared data types, source-line mapping, and strict `use`-line parsing for `module_loader.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const verify_mod = @import("hull_verify");
const embed_loader = @import("embed_loader.zig");

pub const EmbeddedFile = embed_loader.EmbeddedFile;

pub const VisitState = enum { visiting, visited };

pub const CapacitySpan = struct {
    orig_start: u32,
    orig_end: u32,
    new_start: u32,
    new_end: u32,
};

pub const ModuleSpan = struct {
    path: []u8,
    linked_start_line: u32,
    linked_end_line: u32,
};

pub const SourceLoc = struct {
    file: []const u8,
    line: u32,
};

pub const LinkedSource = struct {
    source: []u8,
    module_count: usize,
    embedded_files: []EmbeddedFile = &.{},
    spans: []ModuleSpan = &.{},
    capacity_overrides_applied: u32 = 0,
    capacity_spans: []CapacitySpan = &.{},
    diff_synthesized: u32 = 0,
    user_source_len: ?usize = null,
    entry_is_external: bool = false,
    external_module_lines: []u32 = &.{},

    pub fn deinit(self: *LinkedSource, gpa: std.mem.Allocator) void {
        gpa.free(self.source);
        self.deinitMeta(gpa);
    }

    pub fn deinitMeta(self: *LinkedSource, gpa: std.mem.Allocator) void {
        for (self.embedded_files) |ef| ef.deinit(gpa);
        if (self.embedded_files.len > 0) gpa.free(self.embedded_files);
        for (self.spans) |sp| gpa.free(sp.path);
        if (self.spans.len > 0) gpa.free(self.spans);
        if (self.capacity_spans.len > 0) gpa.free(self.capacity_spans);
        if (self.external_module_lines.len > 0) gpa.free(self.external_module_lines);
        self.embedded_files = &.{};
        self.spans = &.{};
        self.capacity_spans = &.{};
        self.external_module_lines = &.{};
    }

    pub fn applyToVerifyOptions(self: *const LinkedSource, opts: *verify_mod.VerifyOptions) void {
        opts.entry_is_external = self.entry_is_external;
        opts.external_module_lines = self.external_module_lines;
        opts.user_source_len = self.user_source_len;
    }

    pub fn canFixInPlace(self: *const LinkedSource) bool {
        return self.module_count == 1 and self.embedded_files.len == 0 and self.capacity_overrides_applied == 0 and self.diff_synthesized == 0;
    }

    /// Maps diagnostic `byte_span` and `fix` byte offsets from capacity-rewritten
    /// source back to the original source file. Drops `fix` if it overlaps an
    /// overridden capacity span so callers never corrupt overridden tokens on disk.
    pub fn mapDiagToOriginal(self: *const LinkedSource, d: syntax.ast.Diagnostic) syntax.ast.Diagnostic {
        if (self.capacity_spans.len == 0) return d;
        var out = d;
        out.byte_start = mapByteToOriginal(self.capacity_spans, d.byte_start);
        out.byte_end = mapByteToOriginal(self.capacity_spans, d.byte_end);
        const clamped_start = @min(@as(usize, d.byte_start), self.source.len);
        const line_start_new: u32 = if (std.mem.lastIndexOfScalar(u8, self.source[0..clamped_start], '\n')) |nl|
            @intCast(nl + 1)
        else
            0;
        const line_start_orig = mapByteToOriginal(self.capacity_spans, line_start_new);
        out.col = if (out.byte_start >= line_start_orig) (out.byte_start - line_start_orig) + 1 else d.col;
        if (d.fix) |f| {
            if (fixOverlapsCapacitySpan(self.capacity_spans, f.start_byte, f.end_byte)) {
                out.fix = null;
            } else {
                var mf = f;
                mf.start_byte = mapByteToOriginal(self.capacity_spans, f.start_byte);
                mf.end_byte = mapByteToOriginal(self.capacity_spans, f.end_byte);
                out.fix = mf;
            }
        }
        return out;
    }

    /// Maps a 1-based line number in `self.source` back to its originating module path & line.
    pub fn mapLine(self: *const LinkedSource, default_path: []const u8, linked_line: u32) SourceLoc {
        const ln: u32 = if (linked_line == 0) 1 else linked_line;
        for (self.spans) |sp| {
            if (ln >= sp.linked_start_line and ln <= sp.linked_end_line) {
                return .{ .file = sp.path, .line = ln - sp.linked_start_line + 1 };
            }
        }
        return .{ .file = default_path, .line = ln };
    }
};

pub const LoadErrorInfo = struct {
    code: ?[]u8 = null,
    file: ?[]u8 = null,
    message: ?[]u8 = null,
    tip: ?[]u8 = null,
    line: u32 = 1,
    col: u32 = 1,

    pub fn deinit(self: *LoadErrorInfo, gpa: std.mem.Allocator) void {
        if (self.code) |c| gpa.free(c);
        if (self.file) |f| gpa.free(f);
        if (self.message) |m| gpa.free(m);
        if (self.tip) |t| gpa.free(t);
        self.* = .{};
    }

    pub fn set(self: *LoadErrorInfo, gpa: std.mem.Allocator, msg: []u8) void {
        if (self.message) |old| gpa.free(old);
        self.message = msg;
    }

    pub fn setFile(self: *LoadErrorInfo, gpa: std.mem.Allocator, path: []const u8) void {
        if (self.file) |old| gpa.free(old);
        self.file = gpa.dupe(u8, path) catch null;
    }

    pub fn setFull(self: *LoadErrorInfo, gpa: std.mem.Allocator, code: []const u8, file: []const u8, line: u32, col: u32, msg: []const u8, tip: []const u8) void {
        if (self.code) |old| gpa.free(old);
        if (self.file) |old| gpa.free(old);
        if (self.message) |old| gpa.free(old);
        if (self.tip) |old| gpa.free(old);
        self.code = gpa.dupe(u8, code) catch null;
        self.file = gpa.dupe(u8, file) catch null;
        self.message = gpa.dupe(u8, msg) catch null;
        self.tip = gpa.dupe(u8, tip) catch null;
        self.line = if (line == 0) 1 else line;
        self.col = if (col == 0) 1 else col;
    }
};

pub const UseParseResult = union(enum) { none, wildcard, ok: []const u8, invalid: []const u8 };

pub fn parseUseLineStrict(line: []const u8) UseParseResult {
    var s = std.mem.trim(u8, line, " \t\r");
    if (std.mem.startsWith(u8, s, "pub") and s.len > 3 and (s[3] == ' ' or s[3] == '\t')) {
        s = std.mem.trimStart(u8, s[3..], " \t");
    }
    if (!std.mem.startsWith(u8, s, "use")) return .none;
    if (s.len == 3) return .{ .invalid = "missing module path after `use`" };
    const after = s[3];
    if (std.ascii.isAlphanumeric(after) or after == '_') return .none;
    if (after != ' ' and after != '\t') return .{ .invalid = "expected whitespace between `use` and module path" };

    s = std.mem.trimStart(u8, s[3..], " \t");
    if (s.len == 0 or std.mem.startsWith(u8, s, "//")) return .{ .invalid = "missing module path after `use`" };

    if (s[0] == '"') {
        const close = std.mem.indexOfScalarPos(u8, s, 1, '"') orelse return .{ .invalid = "unterminated string in `use` declaration" };
        const spec = s[1..close];
        const rest = std.mem.trim(u8, s[close + 1 ..], " \t");
        if (rest.len > 0 and !std.mem.startsWith(u8, rest, "//")) return .{ .invalid = "unexpected trailing tokens in `use` declaration" };
        if (spec.len == 0) return .{ .invalid = "empty string path in `use` declaration" };
        if (std.mem.indexOfScalar(u8, spec, '*') != null) return .wildcard;
        return .{ .ok = spec };
    }
    const no_comment = if (std.mem.indexOf(u8, s, "//")) |c| s[0..c] else s;
    const trimmed = std.mem.trimEnd(u8, no_comment, " \t");
    if (trimmed.len == 0) return .{ .invalid = "missing module path after `use`" };
    if (std.mem.indexOfScalar(u8, trimmed, '*') != null) return .wildcard;
    if (std.mem.indexOfAny(u8, trimmed, " \t") != null) return .{ .invalid = "malformed `use` path contains unexpected whitespace" };
    return .{ .ok = trimmed };
}

pub fn countLines(s: []const u8) u32 {
    var n: u32 = 0;
    for (s) |c| if (c == '\n') {
        n += 1;
    };
    return n;
}

pub fn updateBraceDepth(line: []const u8, depth: *usize) void {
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

pub fn appendExtBuf(buf: *[512]u8, gpa: std.mem.Allocator, s: []const u8) !struct { slice: []const u8, owned: bool } {
    if (std.mem.endsWith(u8, s, ".hull")) return .{ .slice = s, .owned = false };
    if (s.len + 5 <= buf.len) {
        @memcpy(buf[0..s.len], s);
        @memcpy(buf[s.len .. s.len + 5], ".hull");
        return .{ .slice = buf[0 .. s.len + 5], .owned = false };
    }
    return .{ .slice = try std.fmt.allocPrint(gpa, "{s}.hull", .{s}), .owned = true };
}

pub fn specColumn(line: []const u8, spec: []const u8) u32 {
    if (std.mem.indexOf(u8, line, spec)) |idx| return @intCast(idx + 1);
    return 1;
}

pub const PackageSpec = struct { pkg: []const u8, sub: ?[]const u8 };

/// Splits a bare package specifier into package name and optional subpath,
/// supporting both unscoped (`engine/core/slab`) and scoped (`@acme/engine/core/slab`) names.
pub fn splitPackageSpec(spec: []const u8) PackageSpec {
    if (spec.len > 0 and spec[0] == '@') {
        const first = std.mem.indexOfScalar(u8, spec, '/') orelse return .{ .pkg = spec, .sub = null };
        if (first + 1 >= spec.len) return .{ .pkg = spec, .sub = null };
        const second = std.mem.indexOfScalarPos(u8, spec, first + 1, '/') orelse return .{ .pkg = spec, .sub = null };
        return .{ .pkg = spec[0..second], .sub = spec[second + 1 ..] };
    }
    const slash = std.mem.indexOfScalar(u8, spec, '/') orelse return .{ .pkg = spec, .sub = null };
    return .{ .pkg = spec[0..slash], .sub = spec[slash + 1 ..] };
}

fn mapByteToOriginal(spans: []const CapacitySpan, pos: u32) u32 {
    var delta: i64 = 0;
    for (spans) |sp| {
        if (pos < sp.new_start) break;
        if (pos <= sp.new_end) {
            return if (pos == sp.new_end) sp.orig_end else sp.orig_start;
        }
        const orig_len: i64 = @as(i64, sp.orig_end) - @as(i64, sp.orig_start);
        const new_len: i64 = @as(i64, sp.new_end) - @as(i64, sp.new_start);
        delta += new_len - orig_len;
    }
    const mapped = @as(i64, pos) - delta;
    return if (mapped < 0) 0 else @intCast(mapped);
}

fn fixOverlapsCapacitySpan(spans: []const CapacitySpan, start: u32, end: u32) bool {
    for (spans) |sp| {
        if (start == end) {
            if (start > sp.new_start and start < sp.new_end) return true;
        } else {
            if (start < sp.new_end and end > sp.new_start) return true;
        }
    }
    return false;
}
