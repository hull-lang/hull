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
    const t0 = sys.nowMonotonic(io);

    var unit = try syntax.parseUnit(gpa, source);
    defer unit.deinit(gpa);

    var vrep = try verify_mod.verify(gpa, source, &unit);
    defer vrep.deinit(gpa);

    const gpu_diag = ir_mod.gpu_only.targetDiag(source, &unit);
    if (unit.parse.diagnostics.items.len > 0 or vrep.diagnostics.items.len > 0 or gpu_diag != null) {
        var diags: std.ArrayList(OwnedDiag) = .empty;
        errdefer {
            for (diags.items) |*d| d.deinit(gpa);
            diags.deinit(gpa);
        }
        try copyDiags(gpa, &diags, unit.parse.diagnostics.items);
        try copyDiags(gpa, &diags, vrep.diagnostics.items);
        if (gpu_diag) |d| try copyDiags(gpa, &diags, &.{d});
        return .{
            .ok = false,
            .elapsed_us = sys.elapsedUs(io, t0),
            .sig_hash = unit.parse.file_sig_hash,
            .body_hash = unit.parse.file_body_hash,
            .diagnostics = diags,
        };
    }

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
    };
}

pub const WatchStep = union(enum) {
    unchanged: void,
    compiled: struct {
        kind: UpdateKind,
        elapsed_us: u64,
        assets: http.AssetBundle,
    },
    failed: struct {
        elapsed_us: u64,
        diagnostics: std.ArrayList(OwnedDiag),
    },

    pub fn deinit(self: *WatchStep, gpa: std.mem.Allocator) void {
        switch (self.*) {
            .unchanged => {},
            .compiled => |*c| c.assets.deinit(gpa),
            .failed => |*f| {
                for (f.diagnostics.items) |*d| d.deinit(gpa);
                f.diagnostics.deinit(gpa);
            },
        }
    }
};

pub const WatchState = struct {
    initialized: bool = false,
    rev: u64 = 0,
    last_source_hash: [32]u8 = [_]u8{0} ** 32,
    last_composite_hash: ?[32]u8 = null,
    last_sig_hash: [32]u8 = [_]u8{0} ** 32,
    last_html_hash: [32]u8 = [_]u8{0} ** 32,
    last_css_hash: [32]u8 = [_]u8{0} ** 32,
    last_gpu_hash: [32]u8 = [_]u8{0} ** 32,
    last_js_hash: [32]u8 = [_]u8{0} ** 32,
    tracked_paths: std.ArrayList([]u8) = .empty,

    pub fn deinit(self: *WatchState, gpa: std.mem.Allocator) void {
        deps.freePaths(gpa, &self.tracked_paths);
    }

    pub fn updateTrackedModules(self: *WatchState, gpa: std.mem.Allocator, source: []const u8) !void {
        const next = try deps.extractModulePaths(gpa, source);
        deps.freePaths(gpa, &self.tracked_paths);
        self.tracked_paths = next;
    }

    /// Fast composite BLAKE3 poll check across entry, all `// @module` deps, and `.config.hull`.
    pub fn isDiskUnchanged(self: *WatchState, io: Io, gpa: std.mem.Allocator, entry_path: []const u8) !bool {
        if (!self.initialized) return false;
        const prev = self.last_composite_hash orelse return false;
        const cur = (try deps.computeCompositeHash(io, gpa, entry_path, self.tracked_paths.items)) orelse return false;
        return std.mem.eql(u8, &prev, &cur);
    }

    pub fn recordDiskHash(self: *WatchState, io: Io, gpa: std.mem.Allocator, entry_path: []const u8) !void {
        self.last_composite_hash = try deps.computeCompositeHash(io, gpa, entry_path, self.tracked_paths.items);
    }

    pub fn processSource(self: *WatchState, io: Io, gpa: std.mem.Allocator, source: []const u8) !WatchStep {
        try self.updateTrackedModules(gpa, source);
        const src_hash = hashBytes(source);
        if (self.initialized and std.mem.eql(u8, &self.last_source_hash, &src_hash)) {
            return .unchanged;
        }

        const next_rev = self.rev + 1;
        var res = try compileSource(io, gpa, source, next_rev);
        if (!res.ok) {
            self.last_source_hash = src_hash;
            const diags = res.diagnostics;
            res.diagnostics = .empty;
            return .{ .failed = .{ .elapsed_us = res.elapsed_us, .diagnostics = diags } };
        }

        const assets = res.assets.?;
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
        self.rev = next_rev;
        self.last_source_hash = src_hash;
        self.last_sig_hash = assets.sig_hash;
        self.last_html_hash = assets.html_hash;
        self.last_css_hash = assets.css_hash;
        self.last_gpu_hash = assets.gpu_hash;
        self.last_js_hash = assets.js_hash;

        return .{ .compiled = .{ .kind = kind, .elapsed_us = res.elapsed_us, .assets = assets } };
    }
};

fn copyDiags(gpa: std.mem.Allocator, dst: *std.ArrayList(OwnedDiag), src: []const syntax.ast.Diagnostic) !void {
    for (src) |d| {
        const code = try gpa.dupe(u8, d.code);
        errdefer gpa.free(code);
        const msg = try gpa.dupe(u8, d.message);
        errdefer gpa.free(msg);
        const tip = try gpa.dupe(u8, d.tip);
        errdefer gpa.free(tip);
        try dst.append(gpa, .{ .code = code, .line = d.line, .col = d.col, .message = msg, .tip = tip });
    }
}

test "classifyUpdate distinguishes none, css_hot, gpu_hot, slab_hot, and full_reload" {
    const sig_a = hashBytes("sig_a");
    const sig_b = hashBytes("sig_b");

    try std.testing.expectEqual(UpdateKind.none, classifyUpdate(sig_a, sig_a, false, false, false));
    try std.testing.expectEqual(UpdateKind.css_hot, classifyUpdate(sig_a, sig_a, true, false, false));
    try std.testing.expectEqual(UpdateKind.gpu_hot, classifyUpdate(sig_a, sig_a, false, true, false));
    try std.testing.expectEqual(UpdateKind.gpu_hot, classifyUpdate(sig_a, sig_a, true, true, false));
    try std.testing.expectEqual(UpdateKind.slab_hot, classifyUpdate(sig_a, sig_a, false, false, true));
    try std.testing.expectEqual(UpdateKind.slab_hot, classifyUpdate(sig_a, sig_a, true, true, true));
    try std.testing.expectEqual(UpdateKind.full_reload, classifyUpdate(sig_a, sig_b, false, false, false));
    try std.testing.expectEqual(UpdateKind.full_reload, classifyUpdate(sig_a, sig_b, true, true, true));
}

test "multi-file // @module extraction and composite BLAKE3 hash track deps and .config.hull" {
    const io, const gpa, const dir = .{ std.testing.io, std.testing.allocator, ".hull/test-dev-multifile" };
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir ++ "/ui");
    try sys.writeFile(io, dir ++ "/.config.hull", "config { packages { \"ui\": \"./ui\" } }\n");
    try sys.writeFile(io, dir ++ "/ui/tokens.hull", "theme Base { bg: #0b0d11 }\n");
    try sys.writeFile(io, dir ++ "/app.hull", "hull C { v: i32 }\n");

    const linked = "// @module " ++ dir ++ "/ui/tokens.hull\ntheme Base { bg: #0b0d11 }\n// @module " ++ dir ++ "/app.hull\n// @module " ++ dir ++ "/ui/tokens.hull\nhull C { v: i32 }\n";
    var paths = try extractModulePaths(gpa, linked);
    defer deps.freePaths(gpa, &paths);
    try std.testing.expectEqual(@as(usize, 2), paths.items.len);
    try std.testing.expectEqualStrings(dir ++ "/ui/tokens.hull", paths.items[0]);
    try std.testing.expectEqualStrings(dir ++ "/app.hull", paths.items[1]);

    const h1 = (try computeCompositeHash(io, gpa, dir ++ "/app.hull", paths.items)).?;
    const h2 = (try computeCompositeHash(io, gpa, dir ++ "/app.hull", paths.items)).?;
    try std.testing.expectEqualSlices(u8, &h1, &h2);

    // Editing a dependent module invalidates composite hash immediately
    try sys.writeFile(io, dir ++ "/ui/tokens.hull", "theme Base { bg: #111827 }\n");
    const h3 = (try computeCompositeHash(io, gpa, dir ++ "/app.hull", paths.items)).?;
    try std.testing.expect(!std.mem.eql(u8, &h1, &h3));

    // Editing .config.hull also invalidates composite hash
    try sys.writeFile(io, dir ++ "/.config.hull", "config { packages { \"ui\": \"./ui2\" } }\n");
    const h4 = (try computeCompositeHash(io, gpa, dir ++ "/app.hull", paths.items)).?;
    try std.testing.expect(!std.mem.eql(u8, &h3, &h4));
}

test "WatchState tracks all 4 HMR tiers: css_hot, gpu_hot, slab_hot, full_reload, and diagnostics" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    var state: WatchState = .{};
    defer state.deinit(gpa);

    const v1 =
        \\theme Base { bg: #0b0d11, primary: #2563eb, accent: #10b981, pad_md: 16px }
        \\hull Counter[64, ring] { step: i32, value: i32, samples: [64]f32 }
        \\action inc(c: mut Counter) effects pure { c.value += c.step }
        \\view App(c: Counter) uses Base {
        \\  @dom Stack(dir: Row, pad: Base.pad_md, role: Main) {
        \\    Text(label: "Count", role: Status, value: c.value)
        \\    Button(action: inc, label: "Inc")
        \\    @canvas Canvas(label: "Wave", role: Img, bg: Base.bg) {
        \\      Path(data: c.samples, reduce: minmax(64), stroke: Base.primary)
        \\    }
        \\  }
        \\}
    ;
    var s1 = try state.processSource(io, gpa, v1);
    defer s1.deinit(gpa);
    try std.testing.expect(s1 == .compiled and s1.compiled.kind == .full_reload);
    try std.testing.expect(std.mem.indexOf(u8, s1.compiled.assets.gpu_wgsl, "fs_path") != null);

    var s_same = try state.processSource(io, gpa, v1);
    defer s_same.deinit(gpa);
    try std.testing.expect(s_same == .unchanged);

    // 1. Theme token hex edit -> css_hot (0 state loss!)
    const v2_css =
        \\theme Base { bg: #111827, primary: #2563eb, accent: #10b981, pad_md: 16px }
        \\hull Counter[64, ring] { step: i32, value: i32, samples: [64]f32 }
        \\action inc(c: mut Counter) effects pure { c.value += c.step }
        \\view App(c: Counter) uses Base {
        \\  @dom Stack(dir: Row, pad: Base.pad_md, role: Main) {
        \\    Text(label: "Count", role: Status, value: c.value)
        \\    Button(action: inc, label: "Inc")
        \\    @canvas Canvas(label: "Wave", role: Img, bg: Base.bg) {
        \\      Path(data: c.samples, reduce: minmax(64), stroke: Base.primary)
        \\    }
        \\  }
        \\}
    ;
    var s2 = try state.processSource(io, gpa, v2_css);
    defer s2.deinit(gpa);
    try std.testing.expect(s2 == .compiled and s2.compiled.kind == .css_hot);

    // 2. @canvas Canvas / WGSL mark edit (slab & JS unchanged!) -> gpu_hot!
    const v3_gpu =
        \\theme Base { bg: #111827, primary: #2563eb, accent: #10b981, pad_md: 16px }
        \\hull Counter[64, ring] { step: i32, value: i32, samples: [64]f32 }
        \\action inc(c: mut Counter) effects pure { c.value += c.step }
        \\view App(c: Counter) uses Base {
        \\  @dom Stack(dir: Row, pad: Base.pad_md, role: Main) {
        \\    Text(label: "Count", role: Status, value: c.value)
        \\    Button(action: inc, label: "Inc")
        \\    @canvas Canvas(label: "Wave", role: Img, bg: Base.bg) {
        \\      Path(data: c.samples, reduce: bin(32), stroke: Base.accent)
        \\      Circle(x: 10, y: 10, r: raw(4px), fill: Base.primary)
        \\    }
        \\  }
        \\}
    ;
    var s3 = try state.processSource(io, gpa, v3_gpu);
    defer s3.deinit(gpa);
    try std.testing.expect(s3 == .compiled);
    try std.testing.expectEqual(UpdateKind.gpu_hot, s3.compiled.kind);
    try std.testing.expect(std.mem.indexOf(u8, s3.compiled.assets.gpu_wgsl, "fs_circle") != null);

    // 3. Action body edit (same slab sig_hash, JS changed) -> slab_hot!
    const v4_js =
        \\theme Base { bg: #111827, primary: #2563eb, accent: #10b981, pad_md: 16px }
        \\hull Counter[64, ring] { step: i32, value: i32, samples: [64]f32 }
        \\action inc(c: mut Counter) effects pure { c.value += 2 }
        \\view App(c: Counter) uses Base {
        \\  @dom Stack(dir: Row, pad: Base.pad_md, role: Main) {
        \\    Text(label: "Count", role: Status, value: c.value)
        \\    Button(action: inc, label: "Inc")
        \\    @canvas Canvas(label: "Wave", role: Img, bg: Base.bg) {
        \\      Path(data: c.samples, reduce: bin(32), stroke: Base.accent)
        \\      Circle(x: 10, y: 10, r: raw(4px), fill: Base.primary)
        \\    }
        \\  }
        \\}
    ;
    var s4 = try state.processSource(io, gpa, v4_js);
    defer s4.deinit(gpa);
    try std.testing.expect(s4 == .compiled and s4.compiled.kind == .slab_hot);

    // 4. Slab schema edit (slab_sig_hex changes) -> full_reload!
    const v5_schema =
        \\theme Base { bg: #111827, primary: #2563eb, accent: #10b981, pad_md: 16px }
        \\hull Counter[64, ring] { step: i32, value: i32, extra: u32, samples: [64]f32 }
        \\action inc(c: mut Counter) effects pure { c.value += 2 }
        \\view App(c: Counter) uses Base {
        \\  @dom Stack(dir: Row, pad: Base.pad_md, role: Main) {
        \\    Text(label: "Count", role: Status, value: c.value)
        \\    Button(action: inc, label: "Inc")
        \\    @canvas Canvas(label: "Wave", role: Img, bg: Base.bg) {
        \\      Path(data: c.samples, reduce: bin(32), stroke: Base.accent)
        \\      Circle(x: 10, y: 10, r: raw(4px), fill: Base.primary)
        \\    }
        \\  }
        \\}
    ;
    var s5 = try state.processSource(io, gpa, v5_schema);
    defer s5.deinit(gpa);
    try std.testing.expect(s5 == .compiled and s5.compiled.kind == .full_reload);

    // 5. Verification error -> failed with diagnostics
    var s6 = try state.processSource(io, gpa, "hull BadRing[1000, ring] { code: [1000]u16 }");
    defer s6.deinit(gpa);
    try std.testing.expect(s6 == .failed and s6.failed.diagnostics.items.len > 0);
}
