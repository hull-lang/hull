//! Pure Layer 1 `hull-emit-web` full-stack declarative web compiler.
//! Orchestrates `slab_ir.lower()` into modular, zero-I/O CSS, HTML, and JS emitters:
//! - `emit_css_tokens` + `emit_css_rules` (thin `emit_css` facade)
//! - `emit_html_snap` + `emit_html_render`
//! - `slab_js`, `actions_js`, `dom_patch_js`, `router_js`, `net_js`
//!
//! Enforced by `build.zig`: imports ONLY `std`, `slab_syntax`, and `slab_ir` (ZERO `slab_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");

pub const emit_util = @import("emit_util.zig");
pub const emit_css_tokens = @import("emit_css_tokens.zig");
pub const emit_css_state = @import("emit_css_state.zig");
pub const emit_css_rules = @import("emit_css_rules.zig");
pub const emit_motion_css = @import("emit_motion_css.zig");
pub const emit_css = @import("emit_css.zig");
pub const emit_html_snap = @import("emit_html_snap.zig");
pub const emit_html_compose = @import("emit_html_compose.zig");
pub const emit_html_primitives = @import("emit_html_primitives.zig");
pub const emit_html_widgets = @import("emit_html_widgets.zig");
pub const emit_html_render = @import("emit_html_render.zig");
pub const slab_js = @import("hull_js.zig");
pub const wasm_simd_js = @import("wasm_simd_js.zig");
pub const actions_js = @import("actions_js.zig");
pub const view_compile_js = @import("view_compile_js.zig");
pub const dom_patch_js = @import("dom_patch_js.zig");
pub const router_js = @import("router_js.zig");
pub const net_js = @import("net_js.zig");
pub const machines_js = @import("machines_js.zig");
pub const behaviors_js = @import("behaviors_js.zig");

pub const OutputFormat = enum { app, esm };

pub const EmitOptions = struct {
    format: OutputFormat = .app,
};

pub const ChunkFile = router_js.ChunkFile;

pub const WebBundle = struct {
    html: []u8,
    css: []u8,
    js: []u8,
    atomic_class_count: usize,
    chunks: []ChunkFile,
    manifest_json: []u8,
    slab_sig_hex: [16]u8,

    pub fn deinit(self: *WebBundle, gpa: std.mem.Allocator) void {
        gpa.free(self.html);
        gpa.free(self.css);
        gpa.free(self.js);
        for (self.chunks) |*c| c.deinit(gpa);
        gpa.free(self.chunks);
        gpa.free(self.manifest_json);
    }
};

pub fn emitWebBundle(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
) !WebBundle {
    return emitWebBundleOpts(gpa, source, unit, .{});
}

pub fn emitWebBundleOpts(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    opts: EmitOptions,
) !WebBundle {
    var ir = try ir_mod.lower(gpa, source, unit);
    defer ir.deinit(gpa);

    const slab_sig_hex = try slab_js.computeSlabSig(gpa, &ir);

    // 1. CSS (tokens + deduplicated atomic rules + containment + hot toggle classes)
    var css_out = try emit_css.emitCss(gpa, source, unit);
    defer css_out.deinit(gpa);

    // 2. Content-hashed route chunks & manifest
    const chunks = try router_js.buildRouteChunks(gpa, &ir);
    errdefer {
        for (chunks) |*c| c.deinit(gpa);
        gpa.free(chunks);
    }

    const manifest_json = try router_js.buildManifestJson(gpa, &ir, chunks, &slab_sig_hex);
    errdefer gpa.free(manifest_json);

    // 3. Resumable SSR HTML with optional initial route modulepreload hint
    const preload_href: ?[]const u8 = if (chunks.len > 0) chunks[0].name else null;
    var html_out = try emit_html_render.emitHtml(gpa, source, unit, &ir, &css_out, preload_href, &slab_sig_hex);
    errdefer html_out.deinit(gpa);

    // 4. IR-driven JS bundle: slabs + actions + net + router + compiled view DOM patcher
    var js_buf: std.ArrayList(u8) = .empty;
    errdefer js_buf.deinit(gpa);
    try js_buf.ensureTotalCapacity(gpa, 4096);

    const dom_feat = view_compile_js.scanFeatures(&ir);
    const has_sort = actions_js.hasSort(&ir, source, unit);
    const has_derived = actions_js.hasDerived(&ir);
    const has_swap = actions_js.hasSwapOrWindow(&ir);
    const card_tbl_name: []const u8 = if (dom_feat.has_card_grid and dom_feat.card_table_idx < ir.tables.items.len)
        ir.tables.items[dom_feat.card_table_idx].name
    else
        "";

    const slab_info = try slab_js.emitSlabs(gpa, &js_buf, &ir, slab_sig_hex, has_sort);
    try actions_js.emitActions(gpa, &js_buf, source, unit, &ir, card_tbl_name);
    try net_js.emitNet(gpa, &js_buf, &ir);
    try machines_js.emitMachines(gpa, &js_buf, &ir);
    try router_js.emitRouterJs(gpa, &js_buf, &ir, chunks);
    const beh = try behaviors_js.emitBehaviors(gpa, &js_buf, source, unit, &ir);
    const has_hitch = html_out.hitch_count > 0 or blk: {
        for (unit.parse.decls.items(.kind)) |k| if (k == .hitch) break :blk true;
        break :blk false;
    };
    const ev = dom_patch_js.scanEventFlags(&ir);
    try dom_patch_js.emitDomRuntime(gpa, &js_buf, &ir, dom_feat, .{
        .is_esm = opts.format == .esm,
        .has_sort = has_sort,
        .has_derived = has_derived,
        .has_swap = has_swap,
        .has_rows = slab_info.has_rows,
        .has_multi_snap = ir.tables.items.len > 1 or slab_info.has_str_cols,
        .has_dark_theme = css_out.dark_token_count > 0,
        .has_behaviors = beh.any(),
        .has_theme_trigger = beh.triggers,
        .has_hitch = has_hitch,
        .has_optimistic = actions_js.hasOptimistic(&ir, unit),
        .has_on_input = ev.has_on_input,
        .has_on_change = ev.has_on_change,
        .has_on_submit = ev.has_on_submit,
        .has_on_keydown = ev.has_on_keydown,
        .has_on_focus = ev.has_on_focus,
        .has_on_blur = ev.has_on_blur,
    }, manifest_json);

    const js_bytes = try js_buf.toOwnedSlice(gpa);
    errdefer gpa.free(js_bytes);

    const css_bytes = try gpa.dupe(u8, css_out.css);
    errdefer gpa.free(css_bytes);

    return .{
        .html = html_out.html,
        .css = css_bytes,
        .js = js_bytes,
        .atomic_class_count = css_out.unique_class_count,
        .chunks = chunks,
        .manifest_json = manifest_json,
        .slab_sig_hex = slab_sig_hex,
    };
}

test {
    _ = @import("tests.zig");
    _ = @import("tests_hotpath.zig");
    _ = @import("tests_compose.zig");
    _ = @import("tests_behaviors.zig");
    _ = @import("tests_machines.zig");
    _ = @import("tests_events.zig");
    _ = @import("tests_wasm.zig");
    _ = @import("tests_web_stress.zig");
    _ = @import("tests_security.zig");
    _ = @import("tests_router_css.zig");
    _ = @import("tests_canary.zig");
    _ = @import("tests_outlet.zig");
    _ = @import("tests_wave1b.zig");
    _ = @import("tests_alloc_failure.zig");
    _ = @import("tests_net_runtime.zig");
}
