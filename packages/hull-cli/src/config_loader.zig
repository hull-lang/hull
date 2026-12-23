//! Workspace `.config.hull` discovery and strict parser (Layer 2).
//! Walks upward from `dirname(entry_path)` (falling back to cwd) looking for
//! `.config.hull`, resolving configured `packages` relative to the config dir
//! and optional `[layers]` / `layers { ... }` architectural DAG rules.
//! Rejects unknown keys/sections, malformed strings, bad suffixes, negatives,
//! and integer overflows with structured `error.InvalidConfig` diagnostics.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const ct = @import("config_types.zig");

pub const ConfigErrorInfo = ct.ConfigErrorInfo;
pub const A11yConfig = ct.A11yConfig;
pub const MotionConfig = ct.MotionConfig;
pub const BudgetConfig = ct.BudgetConfig;
pub const LintConfig = ct.LintConfig;
pub const TuneConfig = ct.TuneConfig;
pub const SlabConfig = ct.SlabConfig;
pub const LayerRule = ct.LayerRule;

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
    if (std.mem.startsWith(u8, p.src[p.pos..], "config") and (p.pos + 6 >= p.src.len or !ct.isIdentChar(p.src[p.pos + 6]))) {
        p.pos += 6;
        p.skipWs();
        if (!p.consume('{')) return p.fail(p.pos, "expected `{{` after `config`", .{});
        has_wrapper = true;
    }
    try p.parseRoot(&cfg, config_dir, has_wrapper);
    p.skipWs();
    if (p.pos < p.src.len) return p.fail(p.pos, "unexpected trailing content in .config.hull", .{});
    try cfg.validateNamespaces(gpa, config_path, err_info);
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
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n' or c == ':' or c == '{' or c == '}' or c == '[' or c == ']' or c == ',' or c == '"') break;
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

    fn parseStrArray(self: *Parser, field: []const u8, out: *std.ArrayList([]u8)) !void {
        self.skipWs();
        if (!self.consume('[')) return self.fail(self.pos, "expected `[` for `{s}` list", .{field});
        while (true) {
            self.skipWs();
            if (self.pos >= self.src.len) return self.fail(self.pos, "unclosed `[` in `{s}` list", .{field});
            if (self.consume(']')) return;
            const at = self.pos;
            const val = try self.readAtom();
            if (val.len == 0) return self.fail(at, "empty entry in `{s}` list", .{field});
            const dup = try self.gpa.dupe(u8, val);
            errdefer self.gpa.free(dup);
            try out.append(self.gpa, dup);
        }
    }

    fn parseLayerBody(self: *Parser, cfg: *SlabConfig, name: []const u8, name_pos: usize) !void {
        if (name.len == 0) return self.fail(name_pos, "layer name must not be empty", .{});
        for (cfg.layers.items) |existing| {
            if (std.mem.eql(u8, existing.name, name)) return self.fail(name_pos, "duplicate layer `{s}`", .{name});
        }
        var dir_val: ?[]u8 = null;
        errdefer if (dir_val) |d| self.gpa.free(d);
        var allow: std.ArrayList([]u8) = .empty;
        errdefer {
            for (allow.items) |a| self.gpa.free(a);
            allow.deinit(self.gpa);
        }
        var deny_libs: std.ArrayList([]u8) = .empty;
        errdefer {
            for (deny_libs.items) |d| self.gpa.free(d);
            deny_libs.deinit(self.gpa);
        }
        var data_only = false;

        while (true) {
            self.skipWs();
            if (self.pos >= self.src.len) return self.fail(self.pos, "unclosed `{{` in layer `{s}`", .{name});
            if (self.consume('}')) break;
            const key_pos = self.pos;
            const key = try self.readAtom();
            self.skipWs();
            if (!self.consume(':')) return self.fail(self.pos, "expected `:` after `layer.{s}.{s}`", .{ name, key });
            self.skipWs();
            const val_pos = self.pos;
            if (std.mem.eql(u8, key, "dir")) {
                const v = try self.readAtom();
                if (v.len == 0) return self.fail(val_pos, "layer `{s}` `dir` must not be empty", .{name});
                try ct.replaceStr(self.gpa, &dir_val, v);
            } else if (std.mem.eql(u8, key, "allow")) {
                try self.parseStrArray("allow", &allow);
            } else if (std.mem.eql(u8, key, "deny_libs")) {
                try self.parseStrArray("deny_libs", &deny_libs);
            } else if (std.mem.eql(u8, key, "data_only")) {
                const v = try self.readAtom();
                data_only = ct.parseBoolStrict(v) orelse return self.fail(val_pos, "invalid boolean `{s}` for `layer.{s}.data_only`", .{ v, name });
            } else return self.fail(key_pos, "unknown key `{s}` in layer `{s}`", .{ key, name });
        }

        const dir_owned = dir_val orelse return self.fail(name_pos, "layer `{s}` is missing required `dir` key", .{name});
        dir_val = null;
        errdefer self.gpa.free(dir_owned);
        const name_owned = try self.gpa.dupe(u8, name);
        errdefer self.gpa.free(name_owned);
        const allow_slice: [][]u8 = if (allow.items.len > 0) try allow.toOwnedSlice(self.gpa) else blk: {
            allow.deinit(self.gpa);
            break :blk &.{};
        };
        errdefer {
            for (allow_slice) |a| self.gpa.free(a);
            if (allow_slice.len > 0) self.gpa.free(allow_slice);
        }
        const deny_slice: [][]u8 = if (deny_libs.items.len > 0) try deny_libs.toOwnedSlice(self.gpa) else blk: {
            deny_libs.deinit(self.gpa);
            break :blk &.{};
        };
        errdefer {
            for (deny_slice) |d| self.gpa.free(d);
            if (deny_slice.len > 0) self.gpa.free(deny_slice);
        }
        try cfg.layers.append(self.gpa, .{
            .name = name_owned,
            .dir = dir_owned,
            .allow = allow_slice,
            .deny_libs = deny_slice,
            .data_only = data_only,
        });
    }

    fn parseLayers(self: *Parser, cfg: *SlabConfig) !void {
        while (true) {
            self.skipWs();
            if (self.pos >= self.src.len) return self.fail(self.pos, "unclosed `{{` in `layers` section", .{});
            if (self.consume('}')) return;
            const pos0 = self.pos;
            const first = try self.readAtom();
            self.skipWs();
            if (std.mem.eql(u8, first, "layer") and (self.pos >= self.src.len or self.src[self.pos] != '{')) {
                const name_pos = self.pos;
                const lname = try self.readAtom();
                self.skipWs();
                if (!self.consume('{')) return self.fail(self.pos, "expected `{{` after layer `{s}`", .{lname});
                try self.parseLayerBody(cfg, lname, name_pos);
            } else {
                if (!self.consume('{')) return self.fail(self.pos, "expected `{{` after layer `{s}`", .{first});
                try self.parseLayerBody(cfg, first, pos0);
            }
        }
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
            if (self.consume('[')) {
                const sec_pos = self.pos;
                const sec = try self.readAtom();
                self.skipWs();
                if (!self.consume(']')) return self.fail(self.pos, "expected `]` after `[{s}`", .{sec});
                if (!std.mem.eql(u8, sec, "layers")) return self.fail(sec_pos, "unknown config section `[{s}]`", .{sec});
                continue;
            }
            const key_pos = self.pos;
            const key = try self.readAtom();
            self.skipWs();
            if (std.mem.eql(u8, key, "layer") and self.pos < self.src.len and self.src[self.pos] != ':' and self.src[self.pos] != '{') {
                const name_pos = self.pos;
                const lname = try self.readAtom();
                self.skipWs();
                if (!self.consume('{')) return self.fail(self.pos, "expected `{{` after layer `{s}`", .{lname});
                try self.parseLayerBody(cfg, lname, name_pos);
            } else if (self.consume(':')) {
                self.skipWs();
                const val_pos = self.pos;
                const val = try self.readAtom();
                if (std.mem.eql(u8, key, "strict")) {
                    cfg.strict = ct.parseBoolStrict(val) orelse return self.fail(val_pos, "invalid boolean `{s}` for `strict` (expected `true` or `false`)", .{val});
                } else if (std.mem.eql(u8, key, "strict_lint")) {
                    cfg.strict_lint = ct.parseBoolStrict(val) orelse return self.fail(val_pos, "invalid boolean `{s}` for `strict_lint` (expected `true` or `false`)", .{val});
                } else return self.fail(key_pos, "unknown config key `{s}`", .{key});
            } else if (self.consume('{')) {
                if (std.mem.eql(u8, key, "packages")) try self.parsePackages(cfg, config_dir) else if (std.mem.eql(u8, key, "capacities")) try self.parseCapacities(cfg) else if (std.mem.eql(u8, key, "layers")) try self.parseLayers(cfg) else if (std.mem.eql(u8, key, "a11y")) try self.parseA11y(cfg) else if (std.mem.eql(u8, key, "motion")) try self.parseMotion(cfg) else if (std.mem.eql(u8, key, "budget")) try self.parseBudget(cfg) else if (std.mem.eql(u8, key, "lint")) try self.parseLint(cfg) else if (std.mem.eql(u8, key, "tune")) try self.parseTune(cfg) else return self.fail(key_pos, "unknown config section `{s}`", .{key});
            } else return self.fail(self.pos, "expected `:` or `{{` after config key `{s}`", .{key});
        }
    }

    fn parseCapacities(self: *Parser, cfg: *SlabConfig) !void {
        while (try self.nextEntry("capacities")) |e| {
            if (!ct.isValidTableIdent(e.key)) return self.fail(e.key_pos, "invalid table name `{s}` in `capacities` section", .{e.key});
            if (cfg.capacities.contains(e.key)) return self.fail(e.key_pos, "duplicate capacity override for table `{s}`", .{e.key});
            const cap = ct.parseUint(u32, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `capacities.{s}`", .{ e.val, e.key });
            if (cap == 0) return self.fail(e.val_pos, "capacity for `{s}` must be a positive integer >= 1", .{e.key});
            const k = try self.gpa.dupe(u8, e.key);
            errdefer self.gpa.free(k);
            try cfg.capacities.put(self.gpa, k, cap);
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
                if (!ct.isValidContrast(e.val)) return self.fail(e.val_pos, "invalid a11y.contrast `{s}` (expected `off`, `none`, `warn`, `aa`, or `aaa`)", .{e.val});
                try ct.replaceStr(self.gpa, &cfg.a11y.contrast, e.val);
            } else if (std.mem.eql(u8, e.key, "focus_ring")) {
                if (!ct.isValidFocusRing(e.val)) return self.fail(e.val_pos, "invalid a11y.focus_ring `{s}` (expected `off`, `none`, `warn`, or `error`)", .{e.val});
                try ct.replaceStr(self.gpa, &cfg.a11y.focus_ring, e.val);
            } else if (std.mem.eql(u8, e.key, "min_font_px")) {
                cfg.a11y.min_font_px = ct.parseU32Suffix(e.val, "px") orelse return self.fail(e.val_pos, "invalid integer `{s}` for `a11y.min_font_px`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "min_tap_px")) {
                cfg.a11y.min_tap_px = ct.parseU32Suffix(e.val, "px") orelse return self.fail(e.val_pos, "invalid integer `{s}` for `a11y.min_tap_px`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "heading_order")) {
                cfg.a11y.heading_order = ct.parseBoolStrict(e.val) orelse return self.fail(e.val_pos, "invalid boolean `{s}` for `a11y.heading_order`", .{e.val});
            } else return self.fail(e.key_pos, "unknown key `{s}` in `a11y` section", .{e.key});
        }
    }

    fn parseMotion(self: *Parser, cfg: *SlabConfig) !void {
        while (try self.nextEntry("motion")) |e| {
            if (std.mem.eql(u8, e.key, "gpu_only")) {
                cfg.motion.gpu_only = ct.parseBoolStrict(e.val) orelse return self.fail(e.val_pos, "invalid boolean `{s}` for `motion.gpu_only`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "max_duration_ms")) {
                cfg.motion.max_duration_ms = ct.parseU32Suffix(e.val, "ms") orelse return self.fail(e.val_pos, "invalid integer `{s}` for `motion.max_duration_ms`", .{e.val});
            } else return self.fail(e.key_pos, "unknown key `{s}` in `motion` section", .{e.key});
        }
    }

    fn parseBudget(self: *Parser, cfg: *SlabConfig) !void {
        while (try self.nextEntry("budget")) |e| {
            if (std.mem.eql(u8, e.key, "cold_bytes")) {
                cfg.budget.cold_bytes = ct.parseBytes(e.val) orelse return self.fail(e.val_pos, "invalid byte size `{s}` for `budget.cold_bytes` (use B, KB, or MB)", .{e.val});
            } else if (std.mem.eql(u8, e.key, "hull_bytes")) {
                cfg.budget.hull_bytes = ct.parseBytes(e.val) orelse return self.fail(e.val_pos, "invalid byte size `{s}` for `budget.hull_bytes` (use B, KB, or MB)", .{e.val});
            } else if (std.mem.eql(u8, e.key, "hull_kb")) {
                const kb = ct.parseUint(u64, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `budget.hull_kb`", .{e.val});
                _ = std.math.mul(u64, kb, 1024) catch return self.fail(e.val_pos, "overflow in `budget.hull_kb`: `{s}`", .{e.val});
                cfg.budget.hull_kb = kb;
            } else if (std.mem.eql(u8, e.key, "tables")) {
                cfg.budget.tables = ct.parseUint(u32, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `budget.tables`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "gpu_canvases")) {
                cfg.budget.gpu_canvases = ct.parseUint(u32, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `budget.gpu_canvases`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "view_nodes")) {
                cfg.budget.view_nodes = ct.parseUint(u32, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `budget.view_nodes`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "machines")) {
                cfg.budget.machines = ct.parseUint(u32, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `budget.machines`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "max_dom_nodes")) {
                cfg.budget.max_dom_nodes = ct.parseUint(u32, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `budget.max_dom_nodes`", .{e.val});
            } else if (std.mem.eql(u8, e.key, "max_dirty_ops")) {
                cfg.budget.max_dirty_ops = ct.parseUint(u32, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `budget.max_dirty_ops`", .{e.val});
            } else return self.fail(e.key_pos, "unknown key `{s}` in `budget` section", .{e.key});
        }
    }

    fn parseLint(self: *Parser, cfg: *SlabConfig) !void {
        while (try self.nextEntry("lint")) |e| {
            if (std.mem.eql(u8, e.key, "max_file_lines")) {
                cfg.lint.max_file_lines = ct.parseUint(u32, e.val) orelse return self.fail(e.val_pos, "invalid integer `{s}` for `lint.max_file_lines` (use a non-negative integer, or `0` to disable)", .{e.val});
            } else return self.fail(e.key_pos, "unknown key `{s}` in `lint` section", .{e.key});
        }
    }

    fn parseTune(self: *Parser, cfg: *SlabConfig) !void {
        while (try self.nextEntry("tune")) |e| {
            if (std.mem.eql(u8, e.key, "enabled")) {
                cfg.tune.enabled = ct.parseBoolStrict(e.val) orelse return self.fail(e.val_pos, "invalid boolean `{s}` for `tune.enabled` (expected `true` or `false`)", .{e.val});
            } else if (std.mem.eql(u8, e.key, "budget_ms")) {
                const ms = ct.parseU32Suffix(e.val, "ms") orelse return self.fail(e.val_pos, "invalid integer `{s}` for `tune.budget_ms`", .{e.val});
                if (ms == 0 or ms > ct.MAX_TUNE_BUDGET_MS) return self.fail(e.val_pos, "`tune.budget_ms` must be between 1 and {d}", .{ct.MAX_TUNE_BUDGET_MS});
                cfg.tune.budget_ms = ms;
            } else return self.fail(e.key_pos, "unknown key `{s}` in `tune` section", .{e.key});
        }
    }
};

test {
    _ = @import("tests_config_loader.zig");
    _ = @import("tests_alloc_failure.zig");
}
