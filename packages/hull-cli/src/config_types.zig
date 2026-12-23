//! Data types for parsed `.config.hull` workspace configuration (Layer 2).

const std = @import("std");
const verify_mod = @import("hull_verify");
const layer_check = @import("layer_check.zig");

pub const LayerRule = layer_check.LayerRule;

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

    pub fn set(self: *ConfigErrorInfo, gpa: std.mem.Allocator, path: []const u8, line: u32, col: u32, msg: []u8) void {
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

pub const LintConfig = struct {
    max_file_lines: u32 = verify_mod.lint_file_size.DEFAULT_MAX_FILE_LINES,
};

pub const DEFAULT_TUNE_BUDGET_MS: u32 = 400;
pub const MAX_TUNE_BUDGET_MS: u32 = 30_000;

pub const TuneConfig = struct {
    enabled: bool = true,
    budget_ms: u32 = DEFAULT_TUNE_BUDGET_MS,
};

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
    capacities: std.StringHashMapUnmanaged(u32) = .empty,
    layers: std.ArrayList(LayerRule) = .empty,
    a11y: A11yConfig = .{},
    motion: MotionConfig = .{},
    budget: BudgetConfig = .{},
    lint: LintConfig = .{},
    tune: TuneConfig = .{},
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
        var cit = self.capacities.keyIterator();
        while (cit.next()) |k| gpa.free(k.*);
        self.capacities.deinit(gpa);
        for (self.layers.items) |*l| l.deinit(gpa);
        self.layers.deinit(gpa);
        self.a11y.deinit(gpa);
        self.* = .{};
    }

    pub fn validateNamespaces(
        self: *const SlabConfig,
        gpa: std.mem.Allocator,
        config_path: []const u8,
        err_info: ?*ConfigErrorInfo,
    ) error{ InvalidConfig, OutOfMemory }!void {
        if (self.packages.contains("self")) {
            if (err_info) |info| info.set(gpa, config_path, 1, 1, try gpa.dupe(u8, "package name `self` is reserved for layer subtree self-imports"));
            return error.InvalidConfig;
        }
        for (self.layers.items) |*rule| {
            if (std.mem.eql(u8, rule.name, "self")) {
                if (err_info) |info| info.set(gpa, config_path, 1, 1, try gpa.dupe(u8, "layer name `self` is reserved for layer subtree self-imports"));
                return error.InvalidConfig;
            }
            if (self.packages.contains(rule.name)) {
                if (err_info) |info| info.set(
                    gpa,
                    config_path,
                    1,
                    1,
                    try std.fmt.allocPrint(gpa, "package `{s}` collides with layer `{s}` (packages and layers share the `allow` namespace)", .{ rule.name, rule.name }),
                );
                return error.InvalidConfig;
            }
        }
    }

    pub fn toVerifyOptions(self: *const SlabConfig) verify_mod.VerifyOptions {
        var opts: verify_mod.VerifyOptions = .{
            .gpu_only_motion = self.motion.gpu_only,
            .strict_lint = self.strict_lint,
            .max_file_lines = self.lint.max_file_lines,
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

pub fn isIdentChar(c: u8) bool {
    return std.ascii.isAlphanumeric(c) or c == '_';
}

pub fn isValidTableIdent(name: []const u8) bool {
    if (name.len == 0) return false;
    if (!(std.ascii.isAlphabetic(name[0]) or name[0] == '_')) return false;
    for (name[1..]) |c| if (!isIdentChar(c)) return false;
    return true;
}

pub fn replaceStr(gpa: std.mem.Allocator, slot: *?[]u8, val: []const u8) !void {
    const next = try gpa.dupe(u8, val);
    if (slot.*) |old| gpa.free(old);
    slot.* = next;
}

pub fn parseBoolStrict(raw: []const u8) ?bool {
    if (std.mem.eql(u8, raw, "true")) return true;
    if (std.mem.eql(u8, raw, "false")) return false;
    return null;
}

pub fn isValidContrast(c: []const u8) bool {
    return std.ascii.eqlIgnoreCase(c, "off") or std.ascii.eqlIgnoreCase(c, "none") or
        std.ascii.eqlIgnoreCase(c, "warn") or std.ascii.eqlIgnoreCase(c, "aa") or std.ascii.eqlIgnoreCase(c, "aaa");
}

pub fn isValidFocusRing(fr: []const u8) bool {
    return std.ascii.eqlIgnoreCase(fr, "off") or std.ascii.eqlIgnoreCase(fr, "none") or
        std.ascii.eqlIgnoreCase(fr, "warn") or std.ascii.eqlIgnoreCase(fr, "error");
}

pub fn parseUint(comptime T: type, raw: []const u8) ?T {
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

pub fn parseU32Suffix(raw: []const u8, suffix: []const u8) ?u32 {
    const s = if (std.mem.endsWith(u8, raw, suffix)) raw[0 .. raw.len - suffix.len] else raw;
    return parseUint(u32, s);
}

pub fn parseBytes(raw: []const u8) ?u64 {
    if (std.mem.endsWith(u8, raw, "MB")) return std.math.mul(u64, parseUint(u64, raw[0 .. raw.len - 2]) orelse return null, 1024 * 1024) catch null;
    if (std.mem.endsWith(u8, raw, "KB")) return std.math.mul(u64, parseUint(u64, raw[0 .. raw.len - 2]) orelse return null, 1024) catch null;
    if (std.mem.endsWith(u8, raw, "B")) return parseUint(u64, raw[0 .. raw.len - 1]);
    return parseUint(u64, raw);
}
