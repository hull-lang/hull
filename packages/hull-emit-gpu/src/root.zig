//! Pure Layer 1 `hull-emit-gpu` Composable `@canvas Canvas` + 6-Mark Tree-Shaken Compiler.
//! Lowers `slab_ir.IrModule` (`ir.themes`, `ir.gpu_canvases`, `ir.gpu_features`) into:
//! - Tree-shaken WGSL 1.0 module containing ONLY marks used in the `.hull` module
//! - Shared-device multi-canvas 3-tier ES module (`webgpu -> webgl2 -> canvas2d`)
//! - Minimal standalone HTML shell driven strictly by `.hull` theme tokens
//!
//! Enforced by `build.zig`: imports ONLY `std`, `slab_syntax`, and `slab_ir` (ZERO `slab_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");

pub const wgsl_marks = @import("wgsl_marks.zig");
pub const wgsl_media_mark = @import("wgsl_media_mark.zig");
pub const wgsl_compose = @import("wgsl_compose.zig");
pub const gpu_scene_meta = @import("gpu_scene_meta.zig");
pub const gpu_scene_bind = @import("gpu_scene_bind.zig");
pub const gpu_scene_gl = @import("gpu_scene_gl.zig");
pub const gpu_scene_draw = @import("gpu_scene_draw.zig");
pub const gpu_tooltip_js = @import("gpu_tooltip_js.zig");
pub const gpu_host_js = @import("gpu_host_js.zig");
pub const gpu_dts = @import("gpu_dts.zig");
pub const gpu_scene_js = @import("gpu_scene_js.zig");
pub const shader_pass = @import("shader_pass.zig");
pub const compute_pass = @import("compute_pass.zig");
pub const wgsl_check = @import("wgsl_check.zig");

pub const hexToLinearRgba = ir_mod.theme_ir.hexToLinearRgba;
pub const GpuFeatures = ir_mod.gpu_scene.GpuFeatures;

pub const GpuBundle = struct {
    html: []u8,
    wgsl: []u8,
    js: []u8,
    dts: []u8,
    table_name: []u8,
    ring_capacity: u32 = 0,
    canvas_count: usize = 0,
    shader_pass_count: usize = 0,
    compute_pass_count: usize = 0,
    features: GpuFeatures = .{},

    pub fn deinit(self: *GpuBundle, gpa: std.mem.Allocator) void {
        gpa.free(self.html);
        gpa.free(self.wgsl);
        gpa.free(self.js);
        gpa.free(self.dts);
        gpa.free(self.table_name);
    }
};

pub fn emitGpuSceneBundle(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit) !GpuBundle {
    var ir = try ir_mod.lower(gpa, source, unit);
    defer ir.deinit(gpa);

    if (ir.gpu_canvases.items.len == 0) {
        return .{
            .html = try gpa.dupe(u8, ""),
            .wgsl = try gpa.dupe(u8, ""),
            .js = try gpa.dupe(u8, ""),
            .dts = try gpa.dupe(u8, ""),
            .table_name = try gpa.dupe(u8, ""),
            .ring_capacity = 0,
            .canvas_count = 0,
            .features = .{},
        };
    }

    var passes = try shader_pass.extract(gpa, source, unit, &ir);
    defer passes.deinit(gpa);
    var cpasses = try compute_pass.extract(gpa, source, unit, &ir);
    defer cpasses.deinit(gpa);

    const wgsl = try wgsl_compose.emitWgslWithPasses(gpa, ir.gpu_features, &passes, &cpasses);
    errdefer gpa.free(wgsl);
    const js = try gpu_scene_js.emitSceneJs(gpa, &ir, &passes, &cpasses);
    errdefer gpa.free(js);
    const dts = try gpu_dts.emitGpuDts(gpa, &ir, &passes, &cpasses);
    errdefer gpa.free(dts);
    const html = try emitStandaloneHtml(gpa, &ir, wgsl, js);
    errdefer gpa.free(html);

    const first = &ir.gpu_canvases.items[0];
    const base_tbl = gpu_scene_bind.canvasTableName(&ir, first);
    const sp_tbl = if (base_tbl.len > 0) base_tbl else passes.firstTableForCanvas(first.id);
    const resolved_tbl = if (sp_tbl.len > 0) sp_tbl else cpasses.firstTableForCanvas(first.id);
    const table_name = try gpa.dupe(u8, resolved_tbl);
    errdefer gpa.free(table_name);

    return .{
        .html = html,
        .wgsl = wgsl,
        .js = js,
        .dts = dts,
        .table_name = table_name,
        .ring_capacity = gpu_scene_meta.tableCapacityForName(&ir, resolved_tbl, first.features.uses_media_quad),
        .canvas_count = ir.gpu_canvases.items.len,
        .shader_pass_count = passes.passes.items.len,
        .compute_pass_count = cpasses.passes.items.len,
        .features = ir.gpu_features,
    };
}

pub fn emitGpuBundle(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit) !GpuBundle {
    return emitGpuSceneBundle(gpa, source, unit);
}

pub fn emitGpuMediaBundle(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit) !GpuBundle {
    return emitGpuSceneBundle(gpa, source, unit);
}

fn emitStandaloneHtml(gpa: std.mem.Allocator, ir: *const ir_mod.IrModule, wgsl: []const u8, js: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, wgsl.len + js.len + 1024);

    const first = &ir.gpu_canvases.items[0];
    const dt = gpu_scene_meta.defaultThemeOf(ir, first);
    const title = if (first.view_name.len > 0) first.view_name else "Slab GPU Scene";

    const l_bg = gpu_scene_meta.resolveColorExpr(&ir.themes, dt, "", &first.bg_token, "bg", false).css;
    const l_fg = gpu_scene_meta.resolveColorExpr(&ir.themes, dt, "", null, "fg", false).css;
    const l_bd = gpu_scene_meta.resolveColorExpr(&ir.themes, dt, "", &first.border_token, "border", false).css;
    const l_pr = gpu_scene_meta.resolveColorExpr(&ir.themes, dt, "", &first.primary_token, "primary", false).css;
    const d_bg = gpu_scene_meta.resolveColorExpr(&ir.themes, dt, "", &first.bg_token, "bg", true).css;
    const d_fg = gpu_scene_meta.resolveColorExpr(&ir.themes, dt, "", null, "fg", true).css;
    const d_bd = gpu_scene_meta.resolveColorExpr(&ir.themes, dt, "", &first.border_token, "border", true).css;
    const d_pr = gpu_scene_meta.resolveColorExpr(&ir.themes, dt, "", &first.primary_token, "primary", true).css;

    try appendFmt(gpa, &out,
        \\<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{s}</title><style>
        \\:root{{--bg:{s};--fg:{s};--bd:{s};--pr:{s};}}
        \\[data-theme="dark"]{{--bg:{s};--fg:{s};--bd:{s};--pr:{s};}}
        \\*{{box-sizing:border-box;}}body{{margin:0;padding:16px;background:var(--bg);color:var(--fg);font:13px/1.4 ui-sans-serif,system-ui,sans-serif;}}
        \\.hull-gpu-stage{{max-width:1200px;margin:0 auto;display:flex;flex-direction:column;gap:12px;}}
        \\canvas[data-hull-gpu]{{width:100%;display:block;outline:none;border:1px solid var(--bd);}}
        \\canvas[data-hull-gpu]:focus-visible{{box-shadow:0 0 0 2px var(--pr);}}
        \\</style></head><body><main class="slab-gpu-stage">
        \\
    , .{ title, l_bg, l_fg, l_bd, l_pr, d_bg, d_fg, d_bd, d_pr });

    for (ir.gpu_canvases.items) |*cv| {
        const rad = gpu_scene_meta.resolvePxExpr(&ir.themes, gpu_scene_meta.defaultThemeOf(ir, cv), "", &cv.radius_token, 0);
        const h_px: f32 = if (cv.height_px > 0) cv.height_px else if (cv.features.uses_media_quad) 540 else 360;
        const role = if (cv.aria_role.len > 0) cv.aria_role else "img";
        try appendFmt(gpa, &out, "<canvas data-hull-gpu=\"{d}\" role=\"", .{cv.id});
        try appendLowerHtml(gpa, &out, role);
        try out.appendSlice(gpa, "\" aria-label=\"");
        try appendHtmlEscaped(gpa, &out, cv.aria_label);
        try appendFmt(gpa, &out, "\" tabindex=\"0\" style=\"height:{d:.0}px;border-radius:{d:.0}px\"></canvas>\n", .{ h_px, rad });
    }

    try appendFmt(gpa, &out,
        \\</main>
        \\<script id="__hull_wgsl" type="text/plain">
        \\{s}</script>
        \\<script type="module">
        \\{s}</script></body></html>
        \\
    , .{ wgsl, js });

    return out.toOwnedSlice(gpa);
}

fn appendLowerHtml(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    for (s) |ch| try out.append(gpa, std.ascii.toLower(ch));
}

fn appendHtmlEscaped(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(gpa, "&quot;"),
            '<' => try out.appendSlice(gpa, "&lt;"),
            '>' => try out.appendSlice(gpa, "&gt;"),
            '&' => try out.appendSlice(gpa, "&amp;"),
            else => try out.append(gpa, ch),
        }
    }
}

fn appendFmt(gpa: std.mem.Allocator, out: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
    const tmp = try std.fmt.allocPrint(gpa, fmt, args);
    defer gpa.free(tmp);
    try out.appendSlice(gpa, tmp);
}

test {
    _ = @import("tests.zig");
    _ = @import("tests_media.zig");
    _ = @import("tests_sync.zig");
    _ = @import("tests_shader_pass.zig");
    _ = @import("tests_compute_pass.zig");
    _ = @import("tests_gpu_stress.zig");
    _ = @import("tests_tooltip.zig");
    _ = @import("tests_perf.zig");
    _ = @import("tests_public_api.zig");
    _ = @import("tests_wgsl_check.zig");
    _ = @import("tests_wgsl_ext.zig");
    _ = @import("tests_wgsl_spinwait.zig");
    _ = @import("tests_wgsl_tune_meta.zig");
    _ = @import("tests_wgsl_uniformity.zig");
    _ = @import("wgsl_perf_tests.zig");
    _ = @import("tests_host_lifecycle.zig");
    _ = @import("tests_host_failure.zig");
    _ = @import("tests_alloc_failure.zig");
}
