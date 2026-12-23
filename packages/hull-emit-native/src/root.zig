//! Pure Layer 1 `hull-emit-native` compiler package (Experimental Apple Metal + C11 Target).
//! Translates `slab_syntax.ParsedUnit` / `slab_ir.IrModule` into:
//! - `metal_src`: Tree-shaken Apple Metal Shading Language (`.metal`) shaders
//! - `host_objc`: Portable C11/ObjC-Metal headless runner (`native_app.m`) with flat SoA slabs,
//!   1-byte state machine jump tables, linear RGBA light/dark theme palettes, and CPU-SDF fallback
//! - `manifest_json`: Machine-readable native target manifest
//!
//! Pure Layer 1 invariant: imports ONLY `std`, `slab_syntax`, and `slab_ir` (ZERO OS I/O).

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");

pub const msl_marks = @import("msl_marks.zig");
pub const msl_compute = @import("msl_compute.zig");
pub const native_slab_c = @import("native_slab_c.zig");
pub const native_table_layout = @import("native_table_layout.zig");
pub const metal_harness = @import("metal_harness.zig");
pub const metal_compute_harness = @import("metal_compute_harness.zig");

pub const NativeBundle = struct {
    metal_src: []u8,
    host_objc: []u8,
    manifest_json: []u8,

    pub fn deinit(self: *NativeBundle, gpa: std.mem.Allocator) void {
        gpa.free(self.metal_src);
        gpa.free(self.host_objc);
        gpa.free(self.manifest_json);
    }
};

pub fn emitNativeBundle(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
) !NativeBundle {
    var ir = try ir_mod.lower(gpa, source, unit);
    defer ir.deinit(gpa);
    var cpasses = try msl_compute.extract(gpa, source, unit, &ir);
    defer cpasses.deinit(gpa);
    return emitNativeBundleWithCompute(gpa, &ir, &cpasses);
}

pub fn emitNativeBundleFromIr(
    gpa: std.mem.Allocator,
    ir: *const ir_mod.IrModule,
) !NativeBundle {
    var empty_cp: msl_compute.ComputePassSet = .{};
    return emitNativeBundleWithCompute(gpa, ir, &empty_cp);
}

pub fn emitNativeBundleWithCompute(
    gpa: std.mem.Allocator,
    ir: *const ir_mod.IrModule,
    cpasses: *const msl_compute.ComputePassSet,
) !NativeBundle {
    for (ir.tables.items) |*tbl| {
        if (tbl.layout_kind == .aosoa4) return error.UnsupportedLayout;
    }
    const base_msl = try msl_marks.emitMsl(gpa, ir.gpu_features);
    const metal_src = blk: {
        if (!cpasses.hasAny()) break :blk base_msl;
        defer gpa.free(base_msl);
        var buf: std.ArrayList(u8) = .empty;
        errdefer buf.deinit(gpa);
        try buf.appendSlice(gpa, base_msl);
        try msl_compute.appendMsl(gpa, &buf, cpasses, base_msl.len == 0);
        break :blk try buf.toOwnedSlice(gpa);
    };
    errdefer gpa.free(metal_src);

    const host_objc = try metal_harness.emitMetalHarness(gpa, ir, metal_src);
    errdefer gpa.free(host_objc);

    const manifest_json = try emitManifestJson(gpa, ir, cpasses.passes.items.len, metal_src.len, host_objc.len);
    errdefer gpa.free(manifest_json);

    return .{
        .metal_src = metal_src,
        .host_objc = host_objc,
        .manifest_json = manifest_json,
    };
}

fn emitManifestJson(
    gpa: std.mem.Allocator,
    ir: *const ir_mod.IrModule,
    compute_pass_count: usize,
    metal_bytes: usize,
    host_bytes: usize,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    const f = ir.gpu_features;
    const cv0: ?*const ir_mod.gpu_scene.GpuCanvasIr = if (ir.gpu_canvases.items.len > 0) &ir.gpu_canvases.items[0] else null;
    const pl = native_slab_c.resolveCanvasPalette(ir, cv0, false);
    const pd = native_slab_c.resolveCanvasPalette(ir, cv0, true);

    try native_slab_c.appendFmt(gpa, &out,
        \\{{"target":"native-metal","metal_bytes":{d},"host_bytes":{d},"canvases":{d},"compute_passes":{d},"features":{{"path":{s},"rect":{s},"segment":{s},"circle":{s},"arc":{s},"compute_minmax":{s},"compute_bin":{s}}},"tables":[
    , .{
        metal_bytes,
        host_bytes,
        ir.gpu_canvases.items.len,
        compute_pass_count,
        boolStr(f.uses_path),
        boolStr(f.uses_rect),
        boolStr(f.uses_segment),
        boolStr(f.uses_circle),
        boolStr(f.uses_arc),
        boolStr(f.uses_compute_minmax),
        boolStr(f.uses_compute_bin),
    });

    for (ir.tables.items, 0..) |*t, ti| {
        if (ti > 0) try out.append(gpa, ',');
        const m = native_table_layout.computeMetrics(t);
        try out.appendSlice(gpa, "{\"name\":");
        try native_slab_c.appendJsonStr(gpa, &out, t.name);
        try native_slab_c.appendFmt(gpa, &out, ",\"capacity\":{d},\"total_bytes\":{d},\"dirty_offset\":{d}}}", .{
            t.capacity, m.total_bytes, m.dirty_offset,
        });
    }

    try out.appendSlice(gpa, "],\"machines\":[");
    for (ir.machines.items, 0..) |*m, mi| {
        if (mi > 0) try out.append(gpa, ',');
        try out.appendSlice(gpa, "{\"name\":");
        try native_slab_c.appendJsonStr(gpa, &out, m.name);
        try native_slab_c.appendFmt(gpa, &out, ",\"states\":{d},\"events\":{d},\"initial_idx\":{d}}}", .{
            m.states.items.len, m.events.items.len, m.initial_idx,
        });
    }

    try out.appendSlice(gpa, "],\"theme\":{\"light\":{\"bg\":");
    try appendJsonF4(gpa, &out, pl.bg);
    try out.appendSlice(gpa, ",\"primary\":");
    try appendJsonF4(gpa, &out, pl.primary);
    try out.appendSlice(gpa, "},\"dark\":{\"bg\":");
    try appendJsonF4(gpa, &out, pd.bg);
    try out.appendSlice(gpa, ",\"primary\":");
    try appendJsonF4(gpa, &out, pd.primary);
    try out.appendSlice(gpa, "}}}\n");

    return out.toOwnedSlice(gpa);
}

fn appendJsonF4(gpa: std.mem.Allocator, out: *std.ArrayList(u8), c: [4]f32) !void {
    try native_slab_c.appendFmt(gpa, out, "[{d:.6},{d:.6},{d:.6},{d:.6}]", .{
        native_slab_c.finiteF32(c[0], 0), native_slab_c.finiteF32(c[1], 0),
        native_slab_c.finiteF32(c[2], 0), native_slab_c.finiteF32(c[3], 0),
    });
}

fn boolStr(b: bool) []const u8 {
    return if (b) "true" else "false";
}

test "emitNativeBundle tree-shakes MSL to Rect-only when only Rect is used" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  surface: #f4f4f5
        \\  primary: #2563eb
        \\  border: #e4e4e7
        \\  radius_md: 8px
        \\  dark { surface: #141821, primary: #3b82f6 }
        \\}
        \\hull Cards[32] { score: [32]f32 }
        \\view RectOnly(cards: Cards) uses Ui {
        \\  @canvas Canvas(label: "Rects", role: Img, bg: Ui.surface) {
        \\    Rect(x: 40, y: 40, w: 120, h: 80, fill: Ui.primary, radius: Ui.radius_md)
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try emitNativeBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "#include <metal_stdlib>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "vs_sdf_rect") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "fs_sdf_rect") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "sdRoundedBox") != null);
    // Strict tree-shaking: unused marks & compute kernels must NOT be emitted
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "vs_path") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "vs_segment") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "vs_circle") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "vs_arc") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "decimate_minmax") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "segDist") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.host_objc, "Slab_Cards") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.host_objc, "MTLCreateSystemDefaultDevice") != null);
}

test "emitNativeBundle emits all 5 marks, SoA offsets, 1-byte machine jump table, and linear theme" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Brand {
        \\  surface: #f4f4f5
        \\  primary: #2563eb
        \\  accent: #10b981
        \\  border: #e4e4e7
        \\  dark { surface: #141821, primary: #3b82f6, accent: #34d399 }
        \\}
        \\enum Mode { Idle, Active }
        \\hull Telemetry[64, ring] {
        \\  mode: Mode
        \\  timestamps: [64]u32
        \\  values: [64]f32
        \\}
        \\machine PanelState {
        \\  initial: Closed
        \\  state Closed { on OPEN -> Open }
        \\  state Open {
        \\    on CLOSE -> Closed
        \\    on ESC -> Closed
        \\  }
        \\}
        \\view MultiMark(t: Telemetry) uses Brand {
        \\  @canvas Canvas(label: "Multi", role: Img, bg: Brand.surface, border: Brand.border) {
        \\    Path(data: t.values, reduce: minmax(64), stroke: Brand.primary)
        \\    Rect(x: 40, y: 40, w: 90, h: 60, fill: Brand.primary)
        \\    Segment(x0: 20, y0: 300, x1: 600, y1: 60, stroke: Brand.border, width: 2px)
        \\    Circle(x: 320, y: 180, r: 36, fill: Brand.accent)
        \\    Arc(cx: 500, cy: 180, r_inner: 20, r_outer: 50, start: 0, end: 3.14, fill: Brand.primary)
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    var bundle = try emitNativeBundleFromIr(gpa, &ir);
    defer bundle.deinit(gpa);

    // All 5 marks + compute reducer present in MSL
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "decimate_minmax") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "vs_path") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "vs_sdf_rect") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "vs_segment") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "vs_circle") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "vs_arc") != null);

    // Exact 16-byte GPU-padded SoA table total bytes match Slab_Telemetry & Wasm/WGSL/Rust
    const tbl = ir.findTable("Telemetry").?;
    const expected_total = native_table_layout.tableTotalBytes(tbl);
    try std.testing.expectEqual(@as(u32, 0), expected_total % 16);
    const tot_needle = try std.fmt.allocPrint(gpa, "SLAB_TBL_Telemetry_TOTAL_BYTES = {d}", .{expected_total});
    defer gpa.free(tot_needle);
    try std.testing.expect(std.mem.indexOf(u8, bundle.host_objc, tot_needle) != null);

    // Exact 1-byte machine state & dense int8_t jump table
    try std.testing.expect(std.mem.indexOf(u8, bundle.host_objc, "static uint8_t slab_m_state[SLAB_MACHINE_COUNT] = {0u};") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.host_objc, "static const int8_t slab_m_0_tbl[6] = {1, -1, -1, -1, 0, 0};") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.manifest_json, "\"PanelState\"") != null);
}

test "emitNativeBundle lowers tests/fixtures/gpu_chart.hull with minmax Path and zero leaks" {
    const gpa = std.testing.allocator;
    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/gpu_chart.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(src);

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var bundle = try emitNativeBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "decimate_minmax") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "vs_path") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "vs_sdf_rect") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.host_objc, "Slab_Samples") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.manifest_json, "\"compute_minmax\":true") != null);
}

test {
    _ = @import("tests_compute.zig");
    _ = @import("tests_native_stress.zig");
    _ = @import("tests_security.zig");
}
