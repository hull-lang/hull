//! Content-Hash Change Detector, Multi-File Tracker, 4-Tier HMR Classifier & Incremental Recompile.
//! Wires `slab_syntax`, `slab_ir`, `slab_verify`, `slab_emit_web`, and `slab_sys`.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const verify_mod = @import("hull_verify");
const emit_web = @import("hull_emit_web");

const http = @import("http.zig");
const hmr_client = @import("hmr_client.zig");
const ws = @import("ws.zig");
pub const deps = @import("deps.zig");

pub const extractModulePaths = deps.extractModulePaths;
pub const computeCompositeHash = deps.computeCompositeHash;

pub const UpdateKind = enum {
    none,
    css_hot,
    gpu_hot,
    slab_hot,
    full_reload,
};

/// Classifies an incremental rebuild into the minimal browser HMR action:
/// - slab `sig_hash` changed -> `.full_reload` (slab binary ABI changed)
/// - `js_changed` (same slab `sig_hash`) -> `.slab_hot` (sub-5ms ArrayBuffer + overlay preservation)
/// - `gpu_changed` (same slab `sig_hash`, JS unchanged) -> `.gpu_hot` (WGSL shader swap)
/// - `css_changed` only -> `.css_hot` (zero-state-loss `<style>` swap)
/// - none -> `.none`
pub fn classifyUpdate(
    prev_sig: [32]u8,
    next_sig: [32]u8,
    css_changed: bool,
    gpu_changed: bool,
    js_changed: bool,
) UpdateKind {
    if (!std.mem.eql(u8, &prev_sig, &next_sig)) return .full_reload;
    if (js_changed) return .slab_hot;
    if (gpu_changed) return .gpu_hot;
    if (css_changed) return .css_hot;
    return .none;
}

pub fn hashBytes(bytes: []const u8) [32]u8 {
    var digest: [32]u8 = undefined;
    std.crypto.hash.Blake3.hash(bytes, &digest, .{});
    return digest;
}

fn hashOptU64(h: *std.crypto.hash.Blake3, v: ?u64) void {
    h.update(&.{@intFromBool(v != null)});
    if (v) |n| h.update(std.mem.asBytes(&n));
}

fn hashOptU32(h: *std.crypto.hash.Blake3, v: ?u32) void {
    h.update(&.{@intFromBool(v != null)});
    if (v) |n| h.update(std.mem.asBytes(&n));
}

pub fn hashVerifyOptions(vopts: verify_mod.VerifyOptions) [32]u8 {
    var h = std.crypto.hash.Blake3.init(.{});
    const flags = [_]u8{
        @intFromEnum(vopts.a11y.contrast),
        @intFromEnum(vopts.a11y.focus_ring),
        @intFromBool(vopts.a11y.heading_order),
        @intFromBool(vopts.gpu_only_motion),
        @intFromBool(vopts.strict_boundaries),
        @intFromBool(vopts.strict_lint),
        @intFromBool(vopts.entry_is_external),
    };
    h.update(&flags);
    h.update(std.mem.asBytes(&@as(u32, @bitCast(vopts.a11y.min_font_px))));
    h.update(std.mem.asBytes(&@as(u32, @bitCast(vopts.a11y.min_tap_px))));
    h.update(std.mem.asBytes(&vopts.max_file_lines));
    hashOptU64(&h, vopts.budget.hull_bytes);
    hashOptU64(&h, vopts.budget.cold_bytes);
    hashOptU32(&h, vopts.budget.tables);
    hashOptU32(&h, vopts.budget.gpu_canvases);
    hashOptU32(&h, vopts.budget.view_nodes);
    hashOptU32(&h, vopts.budget.machines);
    hashOptU32(&h, vopts.budget.max_dom_nodes);
    hashOptU32(&h, vopts.budget.max_dirty_ops);
    hashOptU64(&h, vopts.budget.measured_cold_bytes);
    const ext_len: u64 = vopts.external_module_lines.len;
    h.update(std.mem.asBytes(&ext_len));
    for (vopts.external_module_lines) |ln| h.update(std.mem.asBytes(&ln));
    const tgt_len: u64 = vopts.spec.targets.len;
    h.update(std.mem.asBytes(&tgt_len));
    for (vopts.spec.targets) |t| {
        h.update(&.{ @intFromEnum(t.browser), @intFromBool(t.gpu_blocklisted) });
        h.update(std.mem.asBytes(&t.version));
    }
    if (vopts.spec.response_headers) |hdrs| {
        h.update(&.{1});
        for (hdrs) |hdr| {
            h.update(hdr.name);
            h.update(&.{0});
            h.update(hdr.value);
            h.update(&.{0});
        }
    } else h.update(&.{0});
    var digest: [32]u8 = undefined;
    h.final(&digest);
    return digest;
}

pub const MappedLoc = struct { file: []const u8, line: u32 };

/// Maps a 1-based line number in linked `// @module` source back to its module path & line.
pub fn mapLinkedLine(source: []const u8, default_path: []const u8, linked_line: u32) MappedLoc {
    const target = if (linked_line == 0) 1 else linked_line;
    var cur_file = default_path;
    var mod_start: u32 = 1;
    var line_no: u32 = 1;
    var pos: usize = 0;
    while (pos < source.len and line_no <= target) : (line_no += 1) {
        const nl = std.mem.indexOfScalarPos(u8, source, pos, '\n');
        const raw = source[pos..(nl orelse source.len)];
        if (std.mem.startsWith(u8, raw, "// @module ")) {
            cur_file = std.mem.trim(u8, raw["// @module ".len..], " \t\r");
            mod_start = line_no + 1;
        }
        pos = if (nl) |n| n + 1 else source.len;
    }
    return .{ .file = cur_file, .line = if (target >= mod_start) target - mod_start + 1 else 1 };
}

pub const OwnedDiag = struct {
    code: []u8,
    line: u32,
    col: u32,
    message: []u8,
    tip: []u8,

    pub fn deinit(self: *OwnedDiag, gpa: std.mem.Allocator) void {
        gpa.free(self.code);
        gpa.free(self.message);
        gpa.free(self.tip);
    }

    pub fn asItem(self: *const OwnedDiag) ws.DiagItem {
        return .{ .code = self.code, .line = self.line, .col = self.col, .message = self.message, .tip = self.tip };
    }
};

pub const CompileResult = struct {
    ok: bool,
    elapsed_us: u64,
    sig_hash: [32]u8,
    body_hash: [32]u8,
    assets: ?http.AssetBundle = null,
    diagnostics: std.ArrayList(OwnedDiag) = .empty,

    pub fn deinit(self: *CompileResult, gpa: std.mem.Allocator) void {
        if (self.assets) |*a| a.deinit(gpa);
        for (self.diagnostics.items) |*d| d.deinit(gpa);
        self.diagnostics.deinit(gpa);
    }
};

/// Runs parse -> verify -> lower IR (for `@canvas` WGSL) -> emitWebBundle -> HMR injection.
pub fn compileSource(io: Io, gpa: std.mem.Allocator, source: []const u8, rev: u64) !CompileResult {
    return compileSourceWithOptions(io, gpa, source, rev, .{});
}

pub fn compileSourceWithOptions(
    io: Io,
    gpa: std.mem.Allocator,
    source: []const u8,
    rev: u64,
    vopts: verify_mod.VerifyOptions,
) !CompileResult {
    const t0 = sys.nowMonotonic(io);

    var unit = try syntax.parseUnit(gpa, source);
    defer unit.deinit(gpa);

    var vrep = try verify_mod.verifyWithOptions(gpa, source, &unit, vopts);
    defer vrep.deinit(gpa);

    const gpu_diag = ir_mod.gpu_only.targetDiag(source, &unit);
    const aosoa_diag = ir_mod.gpu_only.aosoaTargetDiag(source, &unit);
    var verify_errs: usize = 0;
    for (vrep.diagnostics.items) |d| if (!d.isWarning()) { verify_errs += 1; };
    if (unit.parse.diagnostics.items.len > 0 or verify_errs > 0 or gpu_diag != null or aosoa_diag != null) {
        var diags: std.ArrayList(OwnedDiag) = .empty;
        errdefer {
            for (diags.items) |*d| d.deinit(gpa);
            diags.deinit(gpa);
        }
        try copyDiags(gpa, &diags, unit.parse.diagnostics.items, false);
        try copyDiags(gpa, &diags, vrep.diagnostics.items, true);
        if (gpu_diag) |d| try copyDiags(gpa, &diags, &.{d}, false);
        if (aosoa_diag) |d| try copyDiags(gpa, &diags, &.{d}, false);
        return .{
            .ok = false,
            .elapsed_us = sys.elapsedUs(io, t0),
            .sig_hash = unit.parse.file_sig_hash,
            .body_hash = unit.parse.file_body_hash,
            .diagnostics = diags,
        };
    }

    var warnings: std.ArrayList(OwnedDiag) = .empty;
    errdefer {
        for (warnings.items) |*w| w.deinit(gpa);
        warnings.deinit(gpa);
    }
    try copyDiags(gpa, &warnings, vrep.diagnostics.items, false);

    var ir = try ir_mod.lower(gpa, source, &unit);
    defer ir.deinit(gpa);
    var gpu_art = try deps.buildGpuWgsl(gpa, &ir);
    errdefer gpu_art.deinit(gpa);

    var web = try emit_web.emitWebBundle(gpa, source, &unit);
    defer web.deinit(gpa);

    const injected_html = try hmr_client.injectIntoHtml(gpa, web.html);
    errdefer gpa.free(injected_html);
    const app_css = try gpa.dupe(u8, web.css);
    errdefer gpa.free(app_css);
    const app_js = try gpa.dupe(u8, web.js);
    errdefer gpa.free(app_js);
    const manifest_json = try gpa.dupe(u8, web.manifest_json);
    errdefer gpa.free(manifest_json);

    var chunks: std.ArrayList(http.OwnedChunk) = .empty;
    errdefer {
        for (chunks.items) |*c| c.deinit(gpa);
        chunks.deinit(gpa);
    }
    for (web.chunks) |ch| {
        const path = try std.fmt.allocPrint(gpa, "/{s}", .{ch.name});
        errdefer gpa.free(path);
        const body = try gpa.dupe(u8, ch.content);
        errdefer gpa.free(body);
        try chunks.append(gpa, .{ .path = path, .body = body });
    }

    const slab_sig = hashBytes(&web.slab_sig_hex);
    return .{
        .ok = true,
        .elapsed_us = sys.elapsedUs(io, t0),
        .sig_hash = slab_sig,
        .body_hash = unit.parse.file_body_hash,
        .assets = .{
            .index_html = injected_html,
            .app_css = app_css,
            .app_js = app_js,
            .manifest_json = manifest_json,
            .gpu_wgsl = gpu_art.wgsl,
            .chunks = chunks,
            .sig_hash = slab_sig,
            .html_hash = hashBytes(injected_html),
            .css_hash = hashBytes(app_css),
            .gpu_hash = gpu_art.hash,
            .js_hash = hashBytes(app_js),
            .rev = rev,
        },
        .diagnostics = warnings,
    };
}

pub const WatchStep = union(enum) {
    unchanged: void,
    compiled: struct {
        kind: UpdateKind,
        elapsed_us: u64,
        assets: http.AssetBundle,
        warnings: std.ArrayList(OwnedDiag) = .empty,
    },
    failed: struct {
        elapsed_us: u64,
        diagnostics: std.ArrayList(OwnedDiag),
    },

    pub fn deinit(self: *WatchStep, gpa: std.mem.Allocator) void {
        switch (self.*) {
            .unchanged => {},
            .compiled => |*c| {
                c.assets.deinit(gpa);
                for (c.warnings.items) |*w| w.deinit(gpa);
                c.warnings.deinit(gpa);
            },
            .failed => |*f| {
                for (f.diagnostics.items) |*d| d.deinit(gpa);
                f.diagnostics.deinit(gpa);
            },
        }
    }
};

pub const WatchState = struct {
    initialized: bool = false,
    has_processed: bool = false,
    rev: u64 = 0,
    last_source_hash: [32]u8 = [_]u8{0} ** 32,
    last_composite_hash: ?[32]u8 = null,
    last_sig_hash: [32]u8 = [_]u8{0} ** 32,
    last_html_hash: [32]u8 = [_]u8{0} ** 32,
    last_css_hash: [32]u8 = [_]u8{0} ** 32,
    last_gpu_hash: [32]u8 = [_]u8{0} ** 32,
    last_js_hash: [32]u8 = [_]u8{0} ** 32,
    last_vopts_hash: [32]u8 = [_]u8{0} ** 32,
    tracked_paths: std.ArrayList([]u8) = .empty,

    pub fn deinit(self: *WatchState, gpa: std.mem.Allocator) void {
        deps.freePaths(gpa, &self.tracked_paths);
    }

    pub fn updateTrackedModules(self: *WatchState, gpa: std.mem.Allocator, source: []const u8) !void {
        const next = try deps.extractModulePaths(gpa, source);
        deps.freePaths(gpa, &self.tracked_paths);
        self.tracked_paths = next;
    }

    pub fn invalidateSourceCache(self: *WatchState) void {
        self.has_processed = false;
    }

    /// Fast composite BLAKE3 poll check across entry, all `// @module` deps, and `.config.hull`.
    pub fn isDiskUnchanged(self: *WatchState, io: Io, gpa: std.mem.Allocator, entry_path: []const u8) !bool {
        if (!self.has_processed) return false;
        const prev = self.last_composite_hash orelse return false;
        const cur = (try deps.computeCompositeHash(io, gpa, entry_path, self.tracked_paths.items)) orelse return false;
        return std.mem.eql(u8, &prev, &cur);
    }

    pub fn recordDiskHash(self: *WatchState, io: Io, gpa: std.mem.Allocator, entry_path: []const u8) !void {
        self.last_composite_hash = try deps.computeCompositeHash(io, gpa, entry_path, self.tracked_paths.items);
    }

    pub fn processSource(self: *WatchState, io: Io, gpa: std.mem.Allocator, source: []const u8) !WatchStep {
        return self.processSourceWithOptions(io, gpa, source, .{});
    }

    pub fn processSourceWithOptions(self: *WatchState, io: Io, gpa: std.mem.Allocator, source: []const u8, vopts: verify_mod.VerifyOptions) !WatchStep {
        try self.updateTrackedModules(gpa, source);
        const src_hash = hashBytes(source);
        const vopts_hash = hashVerifyOptions(vopts);
        if (self.has_processed and std.mem.eql(u8, &self.last_source_hash, &src_hash) and
            std.mem.eql(u8, &self.last_vopts_hash, &vopts_hash))
        {
            return .unchanged;
        }

        const next_rev = self.rev + 1;
        var res = try compileSourceWithOptions(io, gpa, source, next_rev, vopts);
        if (!res.ok) {
            self.has_processed = true;
            self.last_source_hash = src_hash;
            self.last_vopts_hash = vopts_hash;
            const diags = res.diagnostics;
            res.diagnostics = .empty;
            return .{ .failed = .{ .elapsed_us = res.elapsed_us, .diagnostics = diags } };
        }

        const assets = res.assets.?;
        const warnings = res.diagnostics;
        res.diagnostics = .empty;
        const kind: UpdateKind = if (!self.initialized)
            .full_reload
        else
            classifyUpdate(
                self.last_sig_hash,
                assets.sig_hash,
                !std.mem.eql(u8, &self.last_css_hash, &assets.css_hash),
                !std.mem.eql(u8, &self.last_gpu_hash, &assets.gpu_hash),
                !std.mem.eql(u8, &self.last_js_hash, &assets.js_hash) or !std.mem.eql(u8, &self.last_html_hash, &assets.html_hash),
            );

        self.initialized = true;
        self.has_processed = true;
        self.rev = next_rev;
        self.last_source_hash = src_hash;
        self.last_vopts_hash = vopts_hash;
        self.last_sig_hash = assets.sig_hash;
        self.last_html_hash = assets.html_hash;
        self.last_css_hash = assets.css_hash;
        self.last_gpu_hash = assets.gpu_hash;
        self.last_js_hash = assets.js_hash;
        return .{ .compiled = .{ .kind = kind, .elapsed_us = res.elapsed_us, .assets = assets, .warnings = warnings } };
    }
};

fn copyDiags(gpa: std.mem.Allocator, dst: *std.ArrayList(OwnedDiag), src: []const syntax.ast.Diagnostic, skip_warnings: bool) !void {
    for (src) |d| {
        if (skip_warnings and d.isWarning()) continue;
        const code = try gpa.dupe(u8, d.code);
        errdefer gpa.free(code);
        const msg = try gpa.dupe(u8, d.message);
        errdefer gpa.free(msg);
        const tip = try gpa.dupe(u8, d.tip);
        errdefer gpa.free(tip);
        try dst.append(gpa, .{ .code = code, .line = d.line, .col = d.col, .message = msg, .tip = tip });
    }
}

test {
    _ = @import("tests_watcher.zig");
}
