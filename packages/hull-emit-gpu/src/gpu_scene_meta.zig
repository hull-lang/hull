//! Pure Layer 1 scene descriptor & `.hull` theme token serializer for `hull-emit-gpu`.
//! Resolves EVERY color, radius, and shadow strictly from `ir.themes` and `ir.gpu_canvases`.
//! ZERO hardcoded default hex colors or domain widget names.

const std = @import("std");
const ir_mod = @import("hull_ir");
const bind = @import("gpu_scene_bind.zig");
const shader_pass = @import("shader_pass.zig");
const compute_pass = @import("compute_pass.zig");

const theme_ir = ir_mod.theme_ir;
const gpu_scene = ir_mod.gpu_scene;

pub const ColorVal = struct {
    rgba: [4]f32 = .{ 0, 0, 0, 0 },
    css: []const u8 = "",
};

pub fn featureBits(f: gpu_scene.GpuFeatures) u16 {
    var bits: u16 = 0;
    if (f.uses_path) bits |= 1;
    if (f.uses_rect) bits |= 2;
    if (f.uses_segment) bits |= 4;
    if (f.uses_circle) bits |= 8;
    if (f.uses_arc) bits |= 16;
    if (f.uses_media_quad) bits |= 32;
    if (f.uses_compute_minmax) bits |= 64;
    if (f.uses_compute_bin) bits |= 128;
    return bits;
}

pub fn defaultThemeOf(ir: *const ir_mod.IrModule, cv: *const gpu_scene.GpuCanvasIr) []const u8 {
    if (cv.uses_theme.len > 0) return cv.uses_theme;
    if (ir.themes.themes.items.len > 0) return ir.themes.themes.items[0].name;
    return "";
}

pub fn resolveColorExpr(
    themes: *const theme_ir.ThemeTable,
    dt: []const u8,
    expr: []const u8,
    fallback_prop: ?*const gpu_scene.ResolvedThemeProp,
    fallback_tok: []const u8,
    is_dark: bool,
) ColorVal {
    const clean = stripRaw(expr);
    if (clean.len > 0) {
        if (themes.resolveRef(clean, dt, is_dark)) |tok| {
            if (tok.kind == .color) return .{ .rgba = rgbaArr(tok.rgba), .css = tok.raw };
        }
        if (theme_ir.hexToLinearRgba(clean)) |c| return .{ .rgba = rgbaArr(c), .css = clean };
    }
    if (fallback_prop) |prop| {
        const picked = if (is_dark) (prop.dark orelse prop.light) else prop.light;
        if (picked) |tok| {
            if (tok.kind == .color) return .{ .rgba = rgbaArr(tok.rgba), .css = tok.raw };
        }
    }
    if (fallback_tok.len > 0 and dt.len > 0) {
        if (themes.resolveToken(dt, fallback_tok, is_dark)) |tok| {
            if (tok.kind == .color) return .{ .rgba = rgbaArr(tok.rgba), .css = tok.raw };
        }
    }
    return .{};
}

pub fn resolveShadowVal(prop: *const gpu_scene.ResolvedThemeProp, is_dark: bool) theme_ir.ShadowVal {
    const picked = if (is_dark) (prop.dark orelse prop.light) else prop.light;
    if (picked) |tok| if (tok.kind == .shadow) return tok.shadow;
    return .{};
}

pub fn resolvePxExpr(
    themes: *const theme_ir.ThemeTable,
    dt: []const u8,
    expr: []const u8,
    fallback_prop: ?*const gpu_scene.ResolvedThemeProp,
    default_val: f32,
) f32 {
    const clean = stripRaw(expr);
    if (clean.len > 0) {
        if (themes.resolveRef(clean, dt, false)) |tok| if (tok.kind == .px) return tok.px_val;
        if (theme_ir.parsePxFloat(clean)) |v| return v;
    }
    if (fallback_prop) |prop| {
        if (prop.light) |tok| if (tok.kind == .px) return tok.px_val;
    }
    return default_val;
}

pub fn tableCapacityForName(ir: *const ir_mod.IrModule, tname: []const u8, is_media: bool) u32 {
    if (tname.len > 0) {
        if (ir.findTable(tname)) |t| {
            if (t.policy == .ring) {
                if (t.capacity >= 2 and (t.capacity & (t.capacity - 1)) == 0) return t.capacity;
                return std.math.ceilPowerOfTwo(u32, @max(t.capacity, 2)) catch 65536;
            }
            if (t.capacity > 0) return t.capacity;
        }
    }
    return if (is_media) 16 else 256;
}

pub fn tableCapacity(ir: *const ir_mod.IrModule, cv: *const gpu_scene.GpuCanvasIr) u32 {
    return tableCapacityForName(ir, bind.canvasTableName(ir, cv), cv.features.uses_media_quad);
}

pub fn appendScenesJs(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule, passes: *const shader_pass.ShaderPassSet, cpasses: *const compute_pass.ComputePassSet) !void {
    try out.appendSlice(gpa, "export const SCENES=[");
    for (ir.gpu_canvases.items, 0..) |*cv, idx| {
        if (idx > 0) try out.append(gpa, ',');
        try appendCanvasScene(gpa, out, ir, cv, passes, cpasses);
    }
    try out.appendSlice(gpa, "];\n");
}

fn appendCanvasScene(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule, cv: *const gpu_scene.GpuCanvasIr, passes: *const shader_pass.ShaderPassSet, cpasses: *const compute_pass.ComputePassSet) !void {
    const dt = defaultThemeOf(ir, cv);
    const has_sp = passes.canvasHasPass(cv.id);
    const has_cp = cpasses.canvasHasPass(cv.id);
    const base_tbl = bind.canvasTableName(ir, cv);
    const sp_tbl = if (base_tbl.len > 0) base_tbl else passes.firstTableForCanvas(cv.id);
    const tname = if (sp_tbl.len > 0) sp_tbl else cpasses.firstTableForCanvas(cv.id);
    const cap = tableCapacityForName(ir, tname, cv.features.uses_media_quad);
    const rad = resolvePxExpr(&ir.themes, dt, "", &cv.radius_token, 0);
    const sh_l = resolveShadowVal(&cv.shadow_token, false);

    try appendFmt(gpa, out, "{{id:{d},label:", .{cv.id});
    try appendJsStr(gpa, out, cv.aria_label);
    try out.appendSlice(gpa, ",table:");
    try appendJsStr(gpa, out, tname);
    try appendFmt(gpa, out, ",cap:{d}", .{cap});
    if (cv.width_px > 0) {
        try out.appendSlice(gpa, ",w:");
        try appendF32(gpa, out, cv.width_px);
    }
    if (cv.height_px > 0) {
        try out.appendSlice(gpa, ",h:");
        try appendF32(gpa, out, cv.height_px);
    }
    if (cv.padding_px[0] != 0 or cv.padding_px[1] != 0 or cv.padding_px[2] != 0 or cv.padding_px[3] != 0) {
        try out.appendSlice(gpa, ",pad:[");
        for (cv.padding_px, 0..) |pv, pi| {
            if (pi > 0) try out.append(gpa, ',');
            try appendF32(gpa, out, pv);
        }
        try out.append(gpa, ']');
    }
    if (rad != 0) {
        try out.appendSlice(gpa, ",rad:");
        try appendF32(gpa, out, rad);
    }
    if (sh_l.dx != 0 or sh_l.dy != 0 or sh_l.blur != 0 or sh_l.spread != 0) {
        try out.appendSlice(gpa, ",sh:[");
        try appendF32(gpa, out, sh_l.dx);
        try out.append(gpa, ',');
        try appendF32(gpa, out, sh_l.dy);
        try out.append(gpa, ',');
        try appendF32(gpa, out, sh_l.blur);
        try out.append(gpa, ',');
        try appendF32(gpa, out, sh_l.spread);
        try out.append(gpa, ']');
    }
    try appendFmt(gpa, out, ",feats:{d},th:[", .{featureBits(cv.features) | (if (has_sp) @as(u16, 256) else 0) | (if (has_cp) @as(u16, 512) else 0)});
    try appendCanvasTheme(gpa, out, &ir.themes, dt, cv, false, has_sp or has_cp);
    try out.append(gpa, ',');
    try appendCanvasTheme(gpa, out, &ir.themes, dt, cv, true, has_sp or has_cp);
    try out.appendSlice(gpa, "],marks:[");
    for (cv.marks.items, 0..) |*mk, mi| {
        if (mi > 0) try out.append(gpa, ',');
        try appendMarkMeta(gpa, out, ir, dt, cv, mk);
    }
    try out.append(gpa, ']');
    try shader_pass.appendCanvasPassesMeta(gpa, out, ir, passes, cv.id);
    try compute_pass.appendCanvasPassesMeta(gpa, out, ir, cpasses, cv.id);
    try out.append(gpa, '}');
}

fn appendCanvasTheme(gpa: std.mem.Allocator, out: *std.ArrayList(u8), themes: *const theme_ir.ThemeTable, dt: []const u8, cv: *const gpu_scene.GpuCanvasIr, is_dark: bool, has_sp: bool) !void {
    const bg = resolveColorExpr(themes, dt, "", &cv.bg_token, "bg", is_dark);
    const bd = resolveColorExpr(themes, dt, "", &cv.border_token, "border", is_dark);
    const ac = resolveColorExpr(themes, dt, "", &cv.accent_token, "accent", is_dark);
    const fg = resolveColorExpr(themes, dt, "", null, "fg", is_dark);
    const any_scene = has_sp or cv.features.uses_path or cv.features.uses_rect or cv.features.uses_segment or cv.features.uses_circle or cv.features.uses_arc;
    try out.appendSlice(gpa, "{bg:");
    try appendRgba(gpa, out, bg.rgba);
    try out.appendSlice(gpa, ",bd:");
    try appendRgba(gpa, out, bd.rgba);
    if (any_scene) {
        const pr = resolveColorExpr(themes, dt, "", &cv.primary_token, "primary", is_dark);
        const sh = resolveShadowVal(&cv.shadow_token, is_dark);
        try out.appendSlice(gpa, ",pr:");
        try appendRgba(gpa, out, pr.rgba);
        try out.appendSlice(gpa, ",sh:");
        try appendRgba(gpa, out, rgbaArr(sh.rgba));
    }
    try out.appendSlice(gpa, ",ac:");
    try appendRgba(gpa, out, ac.rgba);
    try out.appendSlice(gpa, ",hx:[");
    try appendJsStr(gpa, out, bg.css);
    try out.append(gpa, ',');
    try appendJsStr(gpa, out, bd.css);
    try out.append(gpa, ',');
    try appendJsStr(gpa, out, if (any_scene) resolveColorExpr(themes, dt, "", &cv.primary_token, "primary", is_dark).css else "");
    try out.append(gpa, ',');
    try appendJsStr(gpa, out, ac.css);
    if (any_scene and fg.css.len > 0) {
        try out.append(gpa, ',');
        try appendJsStr(gpa, out, fg.css);
    }
    try out.appendSlice(gpa, "]}");
}

fn appendMarkMeta(gpa: std.mem.Allocator, out: *std.ArrayList(u8), ir: *const ir_mod.IrModule, dt: []const u8, cv: *const gpu_scene.GpuCanvasIr, mk: *const gpu_scene.GpuMarkIr) !void {
    const themes = &ir.themes;
    switch (mk.*) {
        .path => |p| {
            const sw = if (p.stroke_width_px > 0) p.stroke_width_px else resolvePxExpr(themes, dt, "stroke_w", null, 2.0);
            try appendFmt(gpa, out, "{{k:\"path\",rb:{d}", .{p.reduce_buckets});
            if (p.reduce_mode == .bin) try out.appendSlice(gpa, ",rm:2");
            try out.appendSlice(gpa, ",sw:");
            try appendF32(gpa, out, sw);
            try bind.appendMarkBindings(gpa, out, ir, dt, cv, mk);
            try out.appendSlice(gpa, ",c:[");
            inline for (.{ false, true }) |dk| {
                if (dk) try out.append(gpa, ',');
                const st = resolveColorExpr(themes, dt, p.stroke_expr, &cv.primary_token, "primary", dk);
                const f0 = resolveColorExpr(themes, dt, p.fill_from_expr, null, "", dk);
                const f1 = resolveColorExpr(themes, dt, p.fill_to_expr, null, "", dk);
                const hv = resolveColorExpr(themes, dt, p.hover_expr, &cv.accent_token, "accent", dk);
                try out.appendSlice(gpa, "{s:");
                try appendRgba(gpa, out, st.rgba);
                try out.appendSlice(gpa, ",f0:");
                try appendRgba(gpa, out, f0.rgba);
                try out.appendSlice(gpa, ",f1:");
                try appendRgba(gpa, out, f1.rgba);
                try out.appendSlice(gpa, ",h:");
                try appendRgba(gpa, out, hv.rgba);
                try out.appendSlice(gpa, ",sx:");
                try appendJsStr(gpa, out, st.css);
                try out.appendSlice(gpa, ",f0x:");
                try appendJsStr(gpa, out, f0.css);
                try out.appendSlice(gpa, ",f1x:");
                try appendJsStr(gpa, out, f1.css);
                try out.append(gpa, '}');
            }
            try out.appendSlice(gpa, "]}");
        },
        .rect => |r| {
            const rd = resolvePxExpr(themes, dt, r.radius_expr, &cv.radius_token, 0);
            try out.appendSlice(gpa, "{k:\"rect\",rd:");
            try appendF32(gpa, out, rd);
            try out.appendSlice(gpa, ",bw:");
            try appendF32(gpa, out, r.border_width_px);
            try bind.appendMarkBindings(gpa, out, ir, dt, cv, mk);
            try out.appendSlice(gpa, ",c:[");
            inline for (.{ false, true }) |dk| {
                if (dk) try out.append(gpa, ',');
                const fl = resolveColorExpr(themes, dt, r.fill_expr, &cv.primary_token, "", dk);
                const hv = resolveColorExpr(themes, dt, r.hover_fill_expr, &cv.accent_token, "", dk);
                const bd = resolveColorExpr(themes, dt, r.border_expr, &cv.border_token, "", dk);
                try out.appendSlice(gpa, "{f:");
                try appendRgba(gpa, out, fl.rgba);
                try out.appendSlice(gpa, ",h:");
                try appendRgba(gpa, out, hv.rgba);
                try out.appendSlice(gpa, ",b:");
                try appendRgba(gpa, out, bd.rgba);
                try out.appendSlice(gpa, ",fx:");
                try appendJsStr(gpa, out, fl.css);
                try out.append(gpa, '}');
            }
            try out.appendSlice(gpa, "]}");
        },
        .segment => |s| {
            const sw = if (s.width_px > 0) s.width_px else 1.5;
            try out.appendSlice(gpa, "{k:\"seg\",sw:");
            try appendF32(gpa, out, sw);
            try bind.appendMarkBindings(gpa, out, ir, dt, cv, mk);
            try out.appendSlice(gpa, ",c:[");
            inline for (.{ false, true }) |dk| {
                if (dk) try out.append(gpa, ',');
                const st = resolveColorExpr(themes, dt, s.stroke_expr, &cv.border_token, "", dk);
                try out.appendSlice(gpa, "{s:");
                try appendRgba(gpa, out, st.rgba);
                try out.append(gpa, '}');
            }
            try out.appendSlice(gpa, "]}");
        },
        .circle => |c| {
            try out.appendSlice(gpa, "{k:\"circ\",sw:");
            try appendF32(gpa, out, c.stroke_width_px);
            try bind.appendMarkBindings(gpa, out, ir, dt, cv, mk);
            try out.appendSlice(gpa, ",c:[");
            inline for (.{ false, true }) |dk| {
                if (dk) try out.append(gpa, ',');
                const fl = resolveColorExpr(themes, dt, c.fill_expr, &cv.primary_token, "", dk);
                const st = resolveColorExpr(themes, dt, c.stroke_expr, &cv.border_token, "", dk);
                try out.appendSlice(gpa, "{f:");
                try appendRgba(gpa, out, fl.rgba);
                try out.appendSlice(gpa, ",s:");
                try appendRgba(gpa, out, st.rgba);
                try out.append(gpa, '}');
            }
            try out.appendSlice(gpa, "]}");
        },
        .arc => |a| {
            try out.appendSlice(gpa, "{k:\"arc\"");
            try bind.appendMarkBindings(gpa, out, ir, dt, cv, mk);
            try out.appendSlice(gpa, ",c:[");
            inline for (.{ false, true }) |dk| {
                if (dk) try out.append(gpa, ',');
                const fl = resolveColorExpr(themes, dt, a.fill_expr, &cv.primary_token, "", dk);
                try out.appendSlice(gpa, "{f:");
                try appendRgba(gpa, out, fl.rgba);
                try out.append(gpa, '}');
            }
            try out.appendSlice(gpa, "]}");
        },
        .media_quad => |q| {
            const rd = resolvePxExpr(themes, dt, q.radius_expr, &cv.radius_token, 0);
            const cv_rad = resolvePxExpr(themes, dt, "", &cv.radius_token, 0);
            try out.appendSlice(gpa, "{k:\"media\"");
            if (rd != cv_rad) {
                try out.appendSlice(gpa, ",rd:");
                try appendF32(gpa, out, rd);
            }
            try bind.appendMarkBindings(gpa, out, ir, dt, cv, mk);
            var custom = false;
            inline for (.{ false, true }) |dk| {
                const bd = resolveColorExpr(themes, dt, q.border_expr, &cv.border_token, "border", dk);
                const gl = resolveColorExpr(themes, dt, q.glow_color_expr, &cv.accent_token, "accent", dk);
                const cbd = resolveColorExpr(themes, dt, "", &cv.border_token, "border", dk);
                const cac = resolveColorExpr(themes, dt, "", &cv.accent_token, "accent", dk);
                if (!std.mem.eql(u8, bd.css, cbd.css) or !std.mem.eql(u8, gl.css, cac.css)) custom = true;
            }
            if (custom) {
                try out.appendSlice(gpa, ",c:[");
                inline for (.{ false, true }) |dk| {
                    if (dk) try out.append(gpa, ',');
                    const bd = resolveColorExpr(themes, dt, q.border_expr, &cv.border_token, "border", dk);
                    const gl = resolveColorExpr(themes, dt, q.glow_color_expr, &cv.accent_token, "accent", dk);
                    try out.appendSlice(gpa, "{b:");
                    try appendRgba(gpa, out, bd.rgba);
                    try out.appendSlice(gpa, ",g:");
                    try appendRgba(gpa, out, gl.rgba);
                    try out.appendSlice(gpa, ",bx:");
                    try appendJsStr(gpa, out, bd.css);
                    try out.appendSlice(gpa, ",gx:");
                    try appendJsStr(gpa, out, gl.css);
                    try out.append(gpa, '}');
                }
                try out.append(gpa, ']');
            }
            try out.append(gpa, '}');
        },
    }
}

fn rgbaArr(c: theme_ir.Rgba) [4]f32 {
    return .{ c.r, c.g, c.b, c.a };
}

fn stripRaw(expr: []const u8) []const u8 {
    const t = std.mem.trim(u8, expr, " \t");
    if (std.mem.startsWith(u8, t, "raw(") and t.len >= 5 and t[t.len - 1] == ')') {
        return std.mem.trim(u8, t[4 .. t.len - 1], " \t");
    }
    return t;
}

pub fn appendRgba(gpa: std.mem.Allocator, out: *std.ArrayList(u8), c: [4]f32) !void {
    try out.append(gpa, '[');
    for (c, 0..) |v, i| {
        if (i > 0) try out.append(gpa, ',');
        try appendF32(gpa, out, v);
    }
    try out.append(gpa, ']');
}

pub fn appendF32(gpa: std.mem.Allocator, out: *std.ArrayList(u8), v: f32) !void {
    if (@abs(v) <= 0.0005) return out.append(gpa, '0');
    if (@abs(v - 1.0) <= 0.0005) return out.append(gpa, '1');
    var buf: [24]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, "{d:.4}", .{v}) catch "0";
    var end = s.len;
    while (end > 1 and s[end - 1] == '0') : (end -= 1) {}
    if (end > 1 and s[end - 1] == '.') end -= 1;
    const start: usize = if (end >= 2 and s[0] == '0' and s[1] == '.') 1 else 0;
    try out.appendSlice(gpa, s[start..end]);
}

pub fn appendJsStr(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(gpa, '"');
    for (s) |ch| {
        switch (ch) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            else => try out.append(gpa, ch),
        }
    }
    try out.append(gpa, '"');
}

fn appendFmt(gpa: std.mem.Allocator, out: *std.ArrayList(u8), comptime fmt: []const u8, args: anytype) !void {
    const tmp = try std.fmt.allocPrint(gpa, fmt, args);
    defer gpa.free(tmp);
    try out.appendSlice(gpa, tmp);
}
