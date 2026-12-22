//! Workspace `.config.hull` discovery and strict parser (Layer 2).
//! Walks upward from `dirname(entry_path)` (falling back to cwd) looking for
//! `.config.hull`, resolving configured `packages` relative to the config dir.
//! Rejects unknown keys/sections, malformed strings, bad suffixes, negatives,
//! and integer overflows with structured `error.InvalidConfig` diagnostics.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const verify_mod = @import("hull_verify");

pub const ConfigErrorInfo = struct {
    path: ?[]u8 = null,
    message: ?[]u8 = null,
    line: u32 = 1,
    col: u32 = 1,

    pub fn deinit(self: *ConfigErrorInfo, gpa: std.mem.Allocator) void {
        if (self.path) |p| gpa.free(p);
        if (self.message) |m| gpa.free(m);
        self.* = .{};
    }

    fn set(self: *ConfigErrorInfo, gpa: std.mem.Allocator, path: []const u8, line: u32, col: u32, msg: []u8) void {
        if (self.path) |p| gpa.free(p);
        if (self.message) |m| gpa.free(m);
        self.path = gpa.dupe(u8, path) catch null;
        self.message = msg;
        self.line = line;
        self.col = col;
    }
};

pub const A11yConfig = struct {
    contrast: ?[]u8 = null,
    min_font_px: ?u32 = null,
    min_tap_px: ?u32 = null,
    focus_ring: ?[]u8 = null,
    heading_order: ?bool = null,

    pub fn deinit(self: *A11yConfig, gpa: std.mem.Allocator) void {
        if (self.contrast) |s| gpa.free(s);
        if (self.focus_ring) |s| gpa.free(s);
        self.* = .{};
    }
};

pub const MotionConfig = struct { gpu_only: bool = true, max_duration_ms: ?u32 = null };

pub const BudgetConfig = struct {
    cold_bytes: ?u64 = null,
    hull_bytes: ?u64 = null,
    hull_kb: ?u64 = null,
    tables: ?u32 = null,
    gpu_canvases: ?u32 = null,
    view_nodes: ?u32 = null,
    machines: ?u32 = null,
    max_dom_nodes: ?u32 = null,
    max_dirty_ops: ?u32 = null,

    pub fn effectiveSlabBytes(self: BudgetConfig) ?u64 {
        const kb_bytes: ?u64 = if (self.hull_kb) |kb| std.math.mul(u64, kb, 1024) catch null else null;
        if (self.hull_bytes) |sb| {
            if (kb_bytes) |kb| return @min(sb, kb);
            return sb;
        }
        return kb_bytes;
    }

    pub fn toVerifyBudget(self: BudgetConfig) verify_mod.budget_proof.BudgetConfig {
        return .{
            .hull_bytes = self.effectiveSlabBytes(),
            .cold_bytes = self.cold_bytes,
            .tables = self.tables,
            .gpu_canvases = self.gpu_canvases,
            .view_nodes = self.view_nodes,
            .machines = self.machines,
        };
    }
};

pub const SlabConfig = struct {
    config_dir: ?[]u8 = null,
    packages: std.StringHashMapUnmanaged([]u8) = .empty,
    a11y: A11yConfig = .{},
    motion: MotionConfig = .{},
    budget: BudgetConfig = .{},
    strict: bool = false,
    strict_lint: bool = true,

    pub fn deinit(self: *SlabConfig, gpa: std.mem.Allocator) void {
        if (self.config_dir) |d| gpa.free(d);
        var it = self.packages.iterator();
        while (it.next()) |e| {
            gpa.free(e.key_ptr.*);
            gpa.free(e.value_ptr.*);
        }
        self.packages.deinit(gpa);
        self.a11y.deinit(gpa);
        self.* = .{};
    }

    pub fn toVerifyOptions(self: *const SlabConfig) verify_mod.VerifyOptions {
        var opts: verify_mod.VerifyOptions = .{
            .gpu_only_motion = self.motion.gpu_only,
            .strict_lint = self.strict_lint,
        };
        if (self.a11y.contrast) |c| {
            if (std.ascii.eqlIgnoreCase(c, "off") or std.ascii.eqlIgnoreCase(c, "none")) opts.a11y.contrast = .off else if (std.ascii.eqlIgnoreCase(c, "warn")) opts.a11y.contrast = .warn else if (std.ascii.eqlIgnoreCase(c, "aaa")) opts.a11y.contrast = .aaa else if (std.ascii.eqlIgnoreCase(c, "aa")) opts.a11y.contrast = .aa;
        }
        if (self.a11y.min_font_px) |v| opts.a11y.min_font_px = @floatFromInt(v);
        if (self.a11y.min_tap_px) |v| opts.a11y.min_tap_px = @floatFromInt(v);
        if (self.a11y.focus_ring) |fr| {
            if (std.ascii.eqlIgnoreCase(fr, "off") or std.ascii.eqlIgnoreCase(fr, "none")) opts.a11y.focus_ring = .off else if (std.ascii.eqlIgnoreCase(fr, "warn")) opts.a11y.focus_ring = .warn else if (std.ascii.eqlIgnoreCase(fr, "error")) opts.a11y.focus_ring = .error_level;
        }
        if (self.a11y.heading_order) |ho| opts.a11y.heading_order = ho;
        opts.budget = self.budget.toVerifyBudget();
        return opts;
    }
};

pub fn loadNearestConfig(io: Io, gpa: std.mem.Allocator, entry_path: []const u8) !SlabConfig {
    return loadNearestConfigWithError(io, gpa, entry_path, null);
}

pub fn loadNearestConfigWithError(io: Io, gpa: std.mem.Allocator, entry_path: []const u8, err_info: ?*ConfigErrorInfo) !SlabConfig {
    const start_dir = resolveStartDir(io, gpa, entry_path) catch return .{};
    defer gpa.free(start_dir);
    var cur: []const u8 = start_dir;
    while (true) {
        const cand = try std.fs.path.join(gpa, &.{ cur, ".config.hull" });
        defer gpa.free(cand);
        if (sys.readFileAlloc(io, gpa, cand)) |src| {
            defer gpa.free(src);
            return parseConfigWithError(gpa, src, cur, cand, err_info);
        } else |_| {}
        const parent = std.fs.path.dirname(cur) orelse break;
        if (std.mem.eql(u8, parent, cur)) break;
        cur = parent;
    }
    return .{};
}

fn resolveStartDir(io: Io, gpa: std.mem.Allocator, entry_path: []const u8) ![]u8 {
    if (entry_path.len > 0) {
        if (sys.realPathAlloc(io, gpa, entry_path)) |c| {
            defer gpa.free(c);
            return gpa.dupe(u8, std.fs.path.dirname(c) orelse c);
        } else |_| {}
        if (std.fs.path.dirname(entry_path)) |d| if (sys.realPathAlloc(io, gpa, d)) |c| return c else |_| {};
    }
    return sys.realPathAlloc(io, gpa, ".");
}

pub fn parseConfig(gpa: std.mem.Allocator, src: []const u8, config_dir: []const u8) !SlabConfig {
    return parseConfigWithError(gpa, src, config_dir, ".config.hull", null);
}

pub fn parseConfigWithError(
    gpa: std.mem.Allocator,
    src: []const u8,
    config_dir: []const u8,
    config_path: []const u8,
    err_info: ?*ConfigErrorInfo,
) !SlabConfig {
    var cfg: SlabConfig = .{ .config_dir = try gpa.dupe(u8, config_dir) };
    errdefer cfg.deinit(gpa);
    var p: Parser = .{ .src = src, .gpa = gpa, .path = config_path, .err_info = err_info };
    p.skipWs();
    var has_wrapper = false;
    if (std.mem.startsWith(u8, p.src[p.pos..], "config") and (p.pos + 6 >= p.src.len or !isIdentChar(p.src[p.pos + 6]))) {
        p.pos += 6;
        p.skipWs();
        if (!p.consume('{')) return p.fail(p.pos, "expected `{{` after `config`", .{});
        has_wrapper = true;
    }
    try p.parseRoot(&cfg, config_dir, has_wrapper);
    p.skipWs();
    if (p.pos < p.src.len) return p.fail(p.pos, "unexpected trailing content in .config.hull", .{});
    return cfg;
}

const Entry = struct { key: []const u8, val: []const u8, key_pos: usize, val_pos: usize };

const Parser = struct {
    src: []const u8,
    pos: usize = 0,
    gpa: std.mem.Allocator,
    path: []const u8,
    err_info: ?*ConfigErrorInfo,

    fn fail(self: *const Parser, at: usize, comptime fmt: []const u8, args: anytype) error{ InvalidConfig, OutOfMemory } {
        if (self.err_info) |info| {
            var line: u32 = 1;
            var col: u32 = 1;
            for (self.src[0..@min(at, self.src.len)]) |ch| {
                if (ch == '\n') {
                    line += 1;
                    col = 1;
                } else col += 1;
            }
            const msg = try std.fmt.allocPrint(self.gpa, fmt, args);
            info.set(self.gpa, self.path, line, col, msg);
        }
        return error.InvalidConfig;
    }

    fn skipWs(self: *Parser) void {
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == ',') self.pos += 1 else if (c == '/' and self.pos + 1 < self.src.len and self.src[self.pos + 1] == '/') {
                while (self.pos < self.src.len and self.src[self.pos] != '\n') self.pos += 1;
            } else break;
        }
    }

    fn consume(self: *Parser, ch: u8) bool {
        if (self.pos < self.src.len and self.src[self.pos] == ch) {
            self.pos += 1;
            return true;
        }
        return false;
    }

    fn readAtom(self: *Parser) ![]const u8 {
        self.skipWs();
        if (self.pos >= self.src.len) return self.fail(self.pos, "unexpected end of .config.hull", .{});
        const at = self.pos;
        if (self.src[self.pos] == '"') {
            self.pos += 1;
            const start = self.pos;
            while (self.pos < self.src.len) {
                const c = self.src[self.pos];
                if (c == '\n' or c == '\r') return self.fail(at, "unterminated string literal in .config.hull", .{});
                if (c == 0) return self.fail(self.pos, "NUL byte is not allowed in .config.hull string", .{});
                if (c == '\\') {
                    if (self.pos + 1 >= self.src.len or self.src[self.pos + 1] == '\n' or self.src[self.pos + 1] == '\r') {
                        return self.fail(at, "unterminated escape in .config.hull string", .{});
                    }
                    self.pos += 2;
                    continue;
                }
                if (c == '"') {
                    const out = self.src[start..self.pos];
                    self.pos += 1;
                    return out;
                }
                self.pos += 1;
            }
            return self.fail(at, "unterminated string literal in .config.hull", .{});
        }
        const start = self.pos;
        while (self.pos < self.src.len) : (self.pos += 1) {
            const c = self.src[self.pos];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == ':' or c == '{' or c == '}' or c == ',' or c == '"') break;
            if (c == '/' and self.pos + 1 < self.src.len and self.src[self.pos + 1] == '/') break;
        }
        if (self.pos == start) return self.fail(at, "unexpected character `{c}` in .config.hull", .{self.src[at]});
        return self.src[start..self.pos];
    }

    fn nextEntry(self: *Parser, section: []const u8) !?Entry {
        self.skipWs();
        if (self.pos >= self.src.len) return self.fail(self.pos, "unclosed `{{` in `{s}` section", .{section});
        if (self.consume('}')) return null;
        const key_pos = self.pos;
        const key = try self.readAtom();
        self.skipWs();
        if (!self.consume(':')) return self.fail(self.pos, "expected `:` after `{s}.{s}`", .{ section, key });
        self.skipWs();
        const val_pos = self.pos;
        const val = try self.readAtom();
        return .{ .key = key, .val = val, .key_pos = key_pos, .val_pos = val_pos };
    }

    fn parseRoot(self: *Parser, cfg: *SlabConfig, config_dir: []const u8, has_wrapper: bool) !void {
        while (true) {
            self.skipWs();
            if (self.pos >= self.src.len) {
                if (has_wrapper) return self.fail(self.pos, "unclosed `config {{` block", .{});
                return;
            }
            if (self.consume('}')) {
                if (!has_wrapper) return self.fail(self.pos - 1, "unexpected `}}` in .config.hull", .{});
                return;
            }
            const key_pos = self.pos;
            const key = try self.readAtom();
            self.skipWs();
            if (self.consume(':')) {
                self.skipWs();
                const val_pos = self.pos;
                const val = try self.readAtom();
                if (std.mem.eql(u8, key, "strict")) {
                    cfg.strict = parseBoolStrict(val) orelse return self.fail(val_pos, "invalid boolean `{s}` for `strict` (expected `true` or `false`)", .{val});
                } else if (std.mem.eql(u8, key, "strict_lint")) {
                    cfg.strict_lint = parseBoolStrict(val) orelse return self.fail(val_pos, "invalid boolean `{s}` for `strict_lint` (expected `true` or `false`)", .{val});
                } else return self.fail(key_pos, "unknown config key `{s}`", .{key});
            } else if (self.consume('{')) {
                if (std.mem.eql(u8, key, "packages")) try self.parsePackages(cfg, config_dir) else if (std.mem.eql(u8, key, "a11y")) try self.parseA11y(cfg) else if (std.mem.eql(u8, key, "motion")) try self.parseMotion(cfg) else if (std.mem.eql(u8, key, "budget")) try self.parseBudget(cfg) else return self.fail(key_pos, "unknown config section `{s}`", .{key});
            } else return self.fail(self.pos, "expected `:` or `{{` after config key `{s}`", .{key});
        }
    }

    fn parsePackages(self: *Parser, cfg: *SlabConfig, config_dir: []const u8) !void {
        while (try self.nextEntry("packages")) |e| {
            if (e.key.len == 0 or e.val.len == 0) return self.fail(e.key_pos, "package name and path must not be empty", .{});
            const resolved = if (std.fs.path.isAbsolute(e.val)) try self.gpa.dupe(u8, e.val) else try std.fs.path.resolve(self.gpa, &.{ config_dir, e.val });
            if (cfg.packages.getPtr(e.key)) |slot| {
                self.gpa.free(slot.*);
                slot.* = resolved;
                continue;
            }
            const k = self.gpa.dupe(u8, e.key) catch |err| {
                self.gpa.free(resolved);
                return err;
            };
            cfg.packages.put(self.gpa, k, resolved) catch |err| {
                self.gpa.free(k);
                self.gpa.free(resolved);
                return err;
            };
        }
    }

    fn parseA11y(self: *Parser, cfg: *SlabConfig) !void {
        while (try self.nextEntry("a11y")) |e| {
            if (std.mem.eql(u8, e.key, "contrast")) {
                if (!isValidContrast(e.val)) return self.fail(e.val_pos, "invalid a11y.contrast `{s}` (expected `off`, `none`, `warn`, `aa`, or `aaa`)", .{e.val});
                try replaceStr(self.gpa, &cfg.a11y.contrast, e.val);
            } else if (std.mem.eql(u8, e.key, "focus_ring")) {
                if (!isValidFocusRing(e.val)) return self.fail(e.val_pos, "invalid a11y.focus_ring `{s}` (expected `off`, `none`, `warn`, or `error`)", .{e.val});
                try replaceStr(self.gpa, &cfg.a11y.focus_ring, e.val);
            } else if (std.mem.eql(u8, e.key, "min_font_px")) {
                cfg.a11y.min_font_px = parseU32Suffix(e.val, "px") orelse return self.fail(e.val_pos, "invalid integer `{s}` for `a11y.min_font_px`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "min_tap_px")) {
                cfg.a11y.min_tap_px = parseU32Suffix(e.val, "px") orelse return self.fail(e.val_pos, "invalid integer `{s}` for `a11y.min_tap_px`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "heading_order")) {
                cfg.a11y.heading_order = parseBoolStrict(e.val) orelse return self.fail(e.val_pos, "invalid boolean `{s}` for `a11y.heading_order`", .{e.val});
            } else return self.fail(e.key_pos, "unknown key `{s}` in `a11y` section", .{e.key});
        }
    }

    fn parseMotion(self: *Parser, cfg: *SlabConfig) !void {
        while (try self.nextEntry("motion")) |e| {
            if (std.mem.eql(u8, e.key, "gpu_only")) {
                cfg.motion.gpu_only = parseBoolStrict(e.val) orelse return self.fail(e.val_pos, "invalid boolean `{s}` for `motion.gpu_only`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "max_duration_ms")) {
                cfg.motion.max_duration_ms = parseU32Suffix(e.val, "ms") orelse return self.fail(e.val_pos, "invalid integer `{s}` for `motion.max_duration_ms`", .{e.val});
            } else return self.fail(e.key_pos, "unknown key `{s}` in `motion` section", .{e.key});
        }
    }

    fn parseBudget(self: *Parser, cfg: *SlabConfig) !void {
        while (try self.nextEntry("budget")) |e| {
            if (std.mem.eql(u8, e.key, "cold_bytes")) {
                cfg.budget.cold_bytes = parseBytes(e.val) orelse return self.fail(e.val_pos, "invalid byte size `{s}` for `budget.cold_bytes` (use B, KB, or MB)", .{e.val});
            } else if (std.mem.eql(u8, e.key, "hull_bytes")) {
                cfg.budget.hull_bytes = parseBytes(e.val) orelse return self.fail(e.val_pos, "invalid byte size `{s}` for `budget.hull_bytes` (use B, KB, or MB)", .{e.val});
            } else if (std.mem.eql(u8, e.key, "hull_kb")) {
                const kb = parseUint(u64, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `budget.hull_kb`", .{e.val});
                _ = std.math.mul(u64, kb, 1024) catch return self.fail(e.val_pos, "overflow in `budget.hull_kb`: `{s}`", .{e.val});
                cfg.budget.hull_kb = kb;
            } else if (std.mem.eql(u8, e.key, "tables")) {
                cfg.budget.tables = parseUint(u32, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `budget.tables`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "gpu_canvases")) {
                cfg.budget.gpu_canvases = parseUint(u32, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `budget.gpu_canvases`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "view_nodes")) {
                cfg.budget.view_nodes = parseUint(u32, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `budget.view_nodes`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "machines")) {
                cfg.budget.machines = parseUint(u32, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `budget.machines`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "max_dom_nodes")) {
                cfg.budget.max_dom_nodes = parseUint(u32, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `budget.max_dom_nodes`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "max_dirty_ops")) {
                cfg.budget.max_dirty_ops = parseUint(u32, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `budget.max_dirty_ops`", .{e.val});
            } else return self.fail(e.key_pos, "unknown key `{s}` in `budget` section", .{e.key});
        }
    }
};

fn isIdentChar(c: u8) bool { return std.ascii.isAlphanumeric(c) or c == '_'; }
fn replaceStr(gpa: std.mem.Allocator, slot: *?[]u8, val: []const u8) !void {
    const next = try gpa.dupe(u8, val);
    if (slot.*) |old| gpa.free(old);
    slot.* = next;
}
fn parseBoolStrict(raw: []const u8) ?bool {
    if (std.mem.eql(u8, raw, "true")) return true;
    if (std.mem.eql(u8, raw, "false")) return false;
    return null;
}
fn isValidContrast(c: []const u8) bool {
    return std.ascii.eqlIgnoreCase(c, "off") or std.ascii.eqlIgnoreCase(c, "none") or
        std.ascii.eqlIgnoreCase(c, "warn") or std.ascii.eqlIgnoreCase(c, "aa") or std.ascii.eqlIgnoreCase(c, "aaa");
}
fn isValidFocusRing(fr: []const u8) bool {
    return std.ascii.eqlIgnoreCase(fr, "off") or std.ascii.eqlIgnoreCase(fr, "none") or
        std.ascii.eqlIgnoreCase(fr, "warn") or std.ascii.eqlIgnoreCase(fr, "error");
}
fn parseUint(comptime T: type, raw: []const u8) ?T {
    var val: T = 0;
    var digits: usize = 0;
    for (raw) |c| {
        if (c == '_') continue;
        if (c < '0' or c > '9') return null;
        val = std.math.add(T, std.math.mul(T, val, 10) catch return null, @intCast(c - '0')) catch return null;
        digits += 1;
    }
    return if (digits > 0) val else null;
}
fn parseU32Suffix(raw: []const u8, suffix: []const u8) ?u32 {
    const s = if (std.mem.endsWith(u8, raw, suffix)) raw[0 .. raw.len - suffix.len] else raw;
    return parseUint(u32, s);
}
fn parseBytes(raw: []const u8) ?u64 {
    if (std.mem.endsWith(u8, raw, "MB")) return std.math.mul(u64, parseUint(u64, raw[0 .. raw.len - 2]) orelse return null, 1024 * 1024) catch null;
    if (std.mem.endsWith(u8, raw, "KB")) return std.math.mul(u64, parseUint(u64, raw[0 .. raw.len - 2]) orelse return null, 1024) catch null;
    if (std.mem.endsWith(u8, raw, "B")) return parseUint(u64, raw[0 .. raw.len - 1]);
    return parseUint(u64, raw);
}

test {
    _ = @import("tests_config_loader.zig");
    _ = @import("tests_alloc_failure.zig");
}
