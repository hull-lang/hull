//! Pure Layer 1 scene geometry, SoA slab seeder, and portable C11 CPU-SDF fallback emitter
//! used by `metal_harness.zig`. Imports ONLY `std`, `slab_ir`, and `native_slab_c`.

const std = @import("std");
const ir_mod = @import("hull_ir");
const slab_c = @import("native_slab_c.zig");

const gpu_scene = ir_mod.gpu_scene;
const theme_ir = ir_mod.theme_ir;

pub fn emitEmbeddedMsl(gpa: std.mem.Allocator, out: *std.ArrayList(u8), metal_src: []const u8) !void {
    try out.appendSlice(gpa, "SLAB_UNUSED static const char SLAB_MSL_SRC[] =\n");
    if (metal_src.len == 0) {
        try out.appendSlice(gpa, "    \"\";\n\n");
        return;
    }
    var it = std.mem.splitScalar(u8, metal_src, '\n');
    while (it.next()) |line| {
        try out.appendSlice(gpa, "    ");
        try slab_c.appendCStr(gpa, out, line);
        try out.appendSlice(gpa, " \"\\n\"\n");
    }
    try out.appendSlice(gpa, ";\n\n");
}

pub fn emitSceneGeometry(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule) !void {
    const cv0: ?*const gpu_scene.GpuCanvasIr = if (ir.gpu_canvases.items.len > 0) &ir.gpu_canvases.items[0] else null;
    const pal = slab_c.resolveCanvasPalette(ir, cv0, false);

    var path_sc = pal.primary;
    var path_f0 = pal.primary;
    var path_f1 = pal.bg;
    var path_ac = pal.accent;
    var path_sw = pal.stroke_w;
    var path_bc: u32 = 256;
    var pad: [4]f32 = .{ 16, 16, 16, 16 };
    if (cv0) |cv| {
        if (cv.padding_px[0] > 0 or cv.padding_px[1] > 0 or cv.padding_px[2] > 0 or cv.padding_px[3] > 0) pad = cv.padding_px;
    }

    var rects: std.ArrayList([16]f32) = .empty;
    defer rects.deinit(gpa);
    var segs: std.ArrayList([12]f32) = .empty;
    defer segs.deinit(gpa);
    var circs: std.ArrayList([12]f32) = .empty;
    defer circs.deinit(gpa);
    var arcs: std.ArrayList([12]f32) = .empty;
    defer arcs.deinit(gpa);

    for (ir.gpu_canvases.items) |*cv| {
        const cdt = slab_c.defaultThemeName(ir, cv);
        for (cv.marks.items, 0..) |*mk, mi| {
            const idx_f: f32 = @floatFromInt(mi);
            switch (mk.*) {
                .path => |p| {
                    path_sc = slab_c.resolveColorRgba(&ir.themes, cdt, p.stroke_expr, &cv.primary_token, "primary", false);
                    const f0 = slab_c.resolveColorRgba(&ir.themes, cdt, p.fill_from_expr, null, "", false);
                    if (f0[3] > 0) path_f0 = f0;
                    const f1 = slab_c.resolveColorRgba(&ir.themes, cdt, p.fill_to_expr, null, "", false);
                    if (f1[3] > 0) path_f1 = f1;
                    const hv = slab_c.resolveColorRgba(&ir.themes, cdt, p.hover_expr, &cv.accent_token, "accent", false);
                    if (hv[3] > 0) path_ac = hv;
                    if (p.stroke_width_px > 0) path_sw = p.stroke_width_px;
                    if (p.reduce_buckets >= 2) path_bc = @min(p.reduce_buckets, 512);
                },
                .rect => |r| {
                    const fc = nonZeroRgba(slab_c.resolveColorRgba(&ir.themes, cdt, r.fill_expr, &cv.primary_token, "primary", false), pal.primary);
                    const x = parseNumOr(r.x_expr, 64.0 + idx_f * 90.0);
                    const y = parseNumOr(r.y_expr, 72.0);
                    const w = @max(parseNumOr(r.w_expr, 120.0), 16.0);
                    const h = @max(parseNumOr(r.h_expr, 180.0), 16.0);
                    const rd = slab_c.resolvePxExpr(&ir.themes, cdt, r.radius_expr, &cv.radius_token, pal.radius_px);
                    const bw = if (r.border_width_px > 0) r.border_width_px else 1.5;
                    try rects.append(gpa, .{ x, y, w, h, rd, rd, rd, rd, fc[0], fc[1], fc[2], fc[3], bw, pal.shadow_blur, pal.shadow_dy, 0.0 });
                },
                .segment => |s| {
                    const sc = nonZeroRgba(slab_c.resolveColorRgba(&ir.themes, cdt, s.stroke_expr, &cv.border_token, "primary", false), pal.primary);
                    const x0 = parseNumOr(s.x0_expr, 48.0 + idx_f * 40.0);
                    const y0 = parseNumOr(s.y0_expr, 300.0);
                    const x1 = parseNumOr(s.x1_expr, 560.0);
                    const y1 = parseNumOr(s.y1_expr, 60.0 + idx_f * 20.0);
                    const sw = if (s.width_px > 0) s.width_px else 3.0;
                    try segs.append(gpa, .{ x0, y0, x1, y1, sc[0], sc[1], sc[2], sc[3], sw, 0, 0, 0 });
                },
                .circle => |c| {
                    const fc = nonZeroRgba(slab_c.resolveColorRgba(&ir.themes, cdt, c.fill_expr, &cv.primary_token, "primary", false), pal.primary);
                    const sc = slab_c.resolveColorRgba(&ir.themes, cdt, c.stroke_expr, &cv.border_token, "border", false);
                    const cx = parseNumOr(c.x_expr, 380.0 + idx_f * 45.0);
                    const cy = parseNumOr(c.y_expr, 180.0);
                    const rad = @max(parseNumOr(c.r_expr, 48.0), 8.0);
                    try circs.append(gpa, .{ cx, cy, rad, c.stroke_width_px, fc[0], fc[1], fc[2], fc[3], sc[0], sc[1], sc[2], sc[3] });
                },
                .arc => |a| {
                    const fc = nonZeroRgba(slab_c.resolveColorRgba(&ir.themes, cdt, a.fill_expr, &cv.accent_token, "primary", false), pal.accent);
                    const cx = parseNumOr(a.cx_expr, 500.0);
                    const cy = parseNumOr(a.cy_expr, 180.0);
                    const ri = parseNumOr(a.r_inner_expr, 28.0);
                    const ro = @max(parseNumOr(a.r_outer_expr, 68.0), ri + 12.0);
                    const st = parseNumOr(a.start_expr, 0.0);
                    const en = parseNumOr(a.end_expr, 4.2);
                    try arcs.append(gpa, .{ cx, cy, ri, ro, st, en, 0.0, 0.0, fc[0], fc[1], fc[2], fc[3] });
                },
                .media_quad => {},
            }
        }
    }

    try slab_c.appendFmt(gpa, out, "#define SLAB_WIDTH 640u\n#define SLAB_HEIGHT 360u\n#define SLAB_PATH_BUCKETS {d}u\n", .{path_bc});
    try slab_c.appendFmt(gpa, out, "#define SLAB_RECT_COUNT {d}u\n#define SLAB_SEG_COUNT {d}u\n#define SLAB_CIRC_COUNT {d}u\n#define SLAB_ARC_COUNT {d}u\n\n", .{
        rects.items.len, segs.items.len, circs.items.len, arcs.items.len,
    });

    try out.appendSlice(gpa, "static SlabSceneU slab_make_scene_u(uint32_t sample_n, uint32_t ring_mask) {\n");
    try slab_c.appendFmt(gpa, out, "    SlabSceneU u = {{ .n = sample_n, .hd = sample_n, .mk = ring_mask, .bc = SLAB_PATH_BUCKETS, .lo = 0.0f, .hi = 100.0f, .w = (float)SLAB_WIDTH, .h = (float)SLAB_HEIGHT, .hx = -1.0f, .pl = {d:.2}f, .pt = {d:.2}f, .pr = {d:.2}f, .pb = {d:.2}f, .sw = {d:.2}f, .rd = {d:.2}f, .sb = {d:.2}f,\n", .{
        slab_c.finiteF32(pad[3], 16), slab_c.finiteF32(pad[0], 16), slab_c.finiteF32(pad[1], 16), slab_c.finiteF32(pad[2], 16),
        slab_c.finiteF32(path_sw, 2), slab_c.finiteF32(pal.radius_px, 0), slab_c.finiteF32(pal.shadow_blur, 0),
    });
    try out.appendSlice(gpa, "        .sc = ");
    try slab_c.appendCFloat4(gpa, out, path_sc);
    try out.appendSlice(gpa, ", .f0 = ");
    try slab_c.appendCFloat4(gpa, out, path_f0);
    try out.appendSlice(gpa, ", .f1 = ");
    try slab_c.appendCFloat4(gpa, out, path_f1);
    try out.appendSlice(gpa, ",\n        .ac = ");
    try slab_c.appendCFloat4(gpa, out, path_ac);
    try out.appendSlice(gpa, ", .bd = ");
    try slab_c.appendCFloat4(gpa, out, pal.border);
    try out.appendSlice(gpa, ", .sh = ");
    try slab_c.appendCFloat4(gpa, out, pal.shadow);
    try out.appendSlice(gpa, " };\n    return u;\n}\n\n");

    try emitRectArray(gpa, out, rects.items);
    try emitInstArray(gpa, out, "SlabSegInst", "SLAB_SEGS", segs.items);
    try emitInstArray(gpa, out, "SlabCircInst", "SLAB_CIRCS", circs.items);
    try emitInstArray(gpa, out, "SlabArcInst", "SLAB_ARCS", arcs.items);
}

fn emitRectArray(gpa: std.mem.Allocator, out: *std.ArrayList(u8), items: []const [16]f32) !void {
    if (items.len == 0) {
        try out.appendSlice(gpa, "SLAB_UNUSED static const SlabSdfRect SLAB_RECTS[1] = {0};\n");
        return;
    }
    try slab_c.appendFmt(gpa, out, "SLAB_UNUSED static const SlabSdfRect SLAB_RECTS[{d}] = {{\n", .{items.len});
    for (items) |v| {
        try slab_c.appendFmt(gpa, out, "    {{ {{{d:.3}f,{d:.3}f,{d:.3}f,{d:.3}f}}, {{{d:.3}f,{d:.3}f,{d:.3}f,{d:.3}f}}, {{{d:.6}f,{d:.6}f,{d:.6}f,{d:.6}f}}, {{{d:.3}f,{d:.3}f,{d:.3}f,{d:.3}f}} }},\n", .{
            slab_c.finiteF32(v[0], 0),  slab_c.finiteF32(v[1], 0),  slab_c.finiteF32(v[2], 0),  slab_c.finiteF32(v[3], 0),
            slab_c.finiteF32(v[4], 0),  slab_c.finiteF32(v[5], 0),  slab_c.finiteF32(v[6], 0),  slab_c.finiteF32(v[7], 0),
            slab_c.finiteF32(v[8], 0),  slab_c.finiteF32(v[9], 0),  slab_c.finiteF32(v[10], 0), slab_c.finiteF32(v[11], 0),
            slab_c.finiteF32(v[12], 0), slab_c.finiteF32(v[13], 0), slab_c.finiteF32(v[14], 0), slab_c.finiteF32(v[15], 0),
        });
    }
    try out.appendSlice(gpa, "};\n");
}

fn emitInstArray(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ty: []const u8, name: []const u8, items: []const [12]f32) !void {
    if (items.len == 0) {
        try slab_c.appendFmt(gpa, out, "SLAB_UNUSED static const {s} {s}[1] = {{0}};\n", .{ ty, name });
        return;
    }
    try slab_c.appendFmt(gpa, out, "SLAB_UNUSED static const {s} {s}[{d}] = {{\n", .{ ty, name, items.len });
    for (items) |v| {
        try slab_c.appendFmt(gpa, out, "    {{ {{{d:.3}f,{d:.3}f,{d:.3}f,{d:.3}f}}, {{{d:.6}f,{d:.6}f,{d:.6}f,{d:.6}f}}, {{{d:.6}f,{d:.6}f,{d:.6}f,{d:.6}f}} }},\n", .{
            slab_c.finiteF32(v[0], 0), slab_c.finiteF32(v[1], 0), slab_c.finiteF32(v[2], 0),  slab_c.finiteF32(v[3], 0),
            slab_c.finiteF32(v[4], 0), slab_c.finiteF32(v[5], 0), slab_c.finiteF32(v[6], 0),  slab_c.finiteF32(v[7], 0),
            slab_c.finiteF32(v[8], 0), slab_c.finiteF32(v[9], 0), slab_c.finiteF32(v[10], 0), slab_c.finiteF32(v[11], 0),
        });
    }
    try out.appendSlice(gpa, "};\n");
}

pub fn emitSlabSeed(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule) !void {
    try out.appendSlice(gpa, "\ntypedef struct { uint64_t hash; uint32_t bytes; float* samples; uint32_t sample_count; uint32_t ring_mask; void* slab_mem; } SlabProof;\n");
    try out.appendSlice(gpa, "static SlabProof slab_seed(void) {\n    SlabProof p = {0};\n");
    const seed_tbl: ?*const ir_mod.schema.SlabTable = for (ir.tables.items) |*t| {
        if (!t.is_uniform and !t.is_gpu_only) break t;
    } else null;
    if (seed_tbl) |t| {
        const tn = try slab_c.sanitizeIdentAlloc(gpa, t.name);
        defer gpa.free(tn);
        const cap = @max(t.capacity, 1);
        const seed_n = @min(cap, 1024);
        try slab_c.appendFmt(gpa, out, "    Slab_{s}* s = (Slab_{s}*)calloc(1, sizeof(Slab_{s}));\n", .{ tn, tn, tn });
        try out.appendSlice(gpa, "    if (s) {\n");
        try slab_c.appendFmt(gpa, out, "        *slab_{s}_count_ptr(s) = {d}u;\n        *slab_{s}_head_ptr(s) = {d}u;\n", .{ tn, seed_n, tn, seed_n });
        var has_f32_col = false;
        for (t.columns.items) |*c| {
            const cn = try slab_c.sanitizeIdentAlloc(gpa, c.name);
            defer gpa.free(cn);
            if (c.kind == .array and c.elem_type == .f32_t and !has_f32_col) {
                has_f32_col = true;
                const actual_n = @min(c.len, seed_n);
                const is_pow2 = (actual_n >= 2) and ((actual_n & (actual_n - 1)) == 0);
                const mask: u32 = if (is_pow2) actual_n - 1 else 0xFFFFFFFF;
                try slab_c.appendFmt(gpa, out, "        float* vals = slab_{s}_col_{s}(s);\n", .{ tn, cn });
                try slab_c.appendFmt(gpa, out, "        for (uint32_t i = 0; i < {d}u; i++) vals[i] = 50.0f + 35.0f * sinf((float)i * 0.045f);\n", .{actual_n});
                try slab_c.appendFmt(gpa, out, "        p.samples = vals; p.sample_count = {d}u; p.ring_mask = {d}u;\n", .{ actual_n, mask });
            } else if (c.kind == .array and c.elem_type == .u32_t) {
                try slab_c.appendFmt(gpa, out, "        {{ uint32_t* ts = slab_{s}_col_{s}(s); for (uint32_t i = 0; i < {d}u; i++) ts[i] = i * 16u; }}\n", .{ tn, cn, @min(c.len, seed_n) });
            }
        }
        try out.appendSlice(gpa, "        p.bytes = (uint32_t)sizeof(*s);\n        p.hash = slab_fnv1a64(s->bytes, sizeof(*s));\n        p.slab_mem = s;\n    }\n");
    }
    try out.appendSlice(gpa,
        \\    static float slab_syn_samples[1024];
        \\    if (!p.samples) {
        \\        for (uint32_t i = 0; i < 1024u; i++) slab_syn_samples[i] = 50.0f + 35.0f * sinf((float)i * 0.045f);
        \\        p.samples = slab_syn_samples; p.sample_count = 1024u; p.ring_mask = 1023u;
        \\        if (!p.slab_mem) { p.bytes = (uint32_t)sizeof(slab_syn_samples); p.hash = slab_fnv1a64((const uint8_t*)slab_syn_samples, sizeof(slab_syn_samples)); }
        \\    }
        \\    return p;
        \\}
        \\
        \\
    );
}

pub fn emitCpuSdfFallback(gpa: std.mem.Allocator, out: *std.ArrayList(u8)) !void {
    try out.appendSlice(gpa,
        \\typedef struct { const char* surface; const char* device; uint32_t msl_errors; uint32_t non_bg_pixels; uint32_t marks_drawn; uint64_t fb_hash; } SlabRenderProof;
        \\
        \\static uint32_t slab_count_non_bg(const uint8_t* px, const float bg[4]) {
        \\    int br = (int)lroundf(fminf(fmaxf(bg[0], 0.0f), 1.0f) * 255.0f);
        \\    int bgc = (int)lroundf(fminf(fmaxf(bg[1], 0.0f), 1.0f) * 255.0f);
        \\    int bb = (int)lroundf(fminf(fmaxf(bg[2], 0.0f), 1.0f) * 255.0f);
        \\    uint32_t cnt = 0;
        \\    for (uint32_t i = 0; i < SLAB_WIDTH * SLAB_HEIGHT; i++) {
        \\        int dr = abs((int)px[i * 4 + 0] - br), dg = abs((int)px[i * 4 + 1] - bgc), db = abs((int)px[i * 4 + 2] - bb);
        \\        if (dr > 2 || dg > 2 || db > 2) cnt++;
        \\    }
        \\    return cnt;
        \\}
        \\
        \\static float slab_cpu_sd_box(float px, float py, float bx, float by, float r) {
        \\    float qx = fabsf(px) - bx + r, qy = fabsf(py) - by + r;
        \\    float mx = qx > 0.0f ? qx : 0.0f, my = qy > 0.0f ? qy : 0.0f;
        \\    return fminf(fmaxf(qx, qy), 0.0f) + sqrtf(mx * mx + my * my) - r;
        \\}
        \\
        \\static SlabRenderProof slab_render_cpu_sdf(const SlabSceneU* u) {
        \\    SlabRenderProof rp = { "native-cpu-sdf", "CPU-SDF-C11", 0, 0, 0, 0 };
        \\    size_t sz = (size_t)SLAB_WIDTH * SLAB_HEIGHT * 4;
        \\    uint8_t* px = (uint8_t*)calloc(1, sz);
        \\    if (!px) { rp.msl_errors = 1; return rp; }
        \\    const float* bg = SLAB_THEME_LIGHT.bg;
        \\    for (uint32_t y = 0; y < SLAB_HEIGHT; y++) {
        \\        for (uint32_t x = 0; x < SLAB_WIDTH; x++) {
        \\            float r = bg[0], g = bg[1], b = bg[2];
        \\            for (uint32_t i = 0; i < SLAB_RECT_COUNT; i++) {
        \\                const SlabSdfRect* rc = &SLAB_RECTS[i];
        \\                float cx = rc->ps[0] + rc->ps[2] * 0.5f, cy = rc->ps[1] + rc->ps[3] * 0.5f;
        \\                if (slab_cpu_sd_box((float)x - cx, (float)y - cy, rc->ps[2] * 0.5f, rc->ps[3] * 0.5f, rc->rd[0]) <= 0.0f) {
        \\                    r = rc->fc[0]; g = rc->fc[1]; b = rc->fc[2];
        \\                }
        \\            }
        \\            for (uint32_t i = 0; i < SLAB_CIRC_COUNT; i++) {
        \\                const SlabCircInst* c = &SLAB_CIRCS[i];
        \\                float dx = (float)x - c->g[0], dy = (float)y - c->g[1];
        \\                if (sqrtf(dx * dx + dy * dy) <= c->g[2]) { r = c->fc[0]; g = c->fc[1]; b = c->fc[2]; }
        \\            }
        \\            if (SLAB_RECT_COUNT == 0 && SLAB_CIRC_COUNT == 0) {
        \\                float wy = 180.0f - 100.0f * sinf((float)x * 0.04f);
        \\                if (fabsf((float)y - wy) <= fmaxf(u->sw, 2.0f)) { r = u->sc[0]; g = u->sc[1]; b = u->sc[2]; }
        \\            }
        \\            size_t o = ((size_t)y * SLAB_WIDTH + x) * 4;
        \\            px[o + 0] = (uint8_t)lroundf(fminf(fmaxf(r, 0.0f), 1.0f) * 255.0f);
        \\            px[o + 1] = (uint8_t)lroundf(fminf(fmaxf(g, 0.0f), 1.0f) * 255.0f);
        \\            px[o + 2] = (uint8_t)lroundf(fminf(fmaxf(b, 0.0f), 1.0f) * 255.0f);
        \\            px[o + 3] = 255u;
        \\        }
        \\    }
        \\    rp.marks_drawn = SLAB_RECT_COUNT + SLAB_SEG_COUNT + SLAB_CIRC_COUNT + SLAB_ARC_COUNT + (SLAB_RECT_COUNT + SLAB_CIRC_COUNT == 0 ? 1u : 0u);
        \\    rp.non_bg_pixels = slab_count_non_bg(px, bg);
        \\    rp.fb_hash = slab_fnv1a64(px, sz);
        \\    free(px);
        \\    return rp;
        \\}
        \\
        \\
    );
}

fn nonZeroRgba(c: [4]f32, fallback: [4]f32) [4]f32 {
    return if (c[3] > 0.001) c else fallback;
}

fn parseNumOr(raw: []const u8, fallback: f32) f32 {
    const v = theme_ir.parsePxFloat(raw) orelse return fallback;
    return slab_c.finiteF32(v, fallback);
}
