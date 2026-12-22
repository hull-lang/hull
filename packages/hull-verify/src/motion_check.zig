//! Compile-time GPU motion & GPU theme-token verifier (`motion_check`):
//! - `E_MOTION_LAYOUT_THRASH`: rejects layout-thrashing CSS props in `motion:` / `transition:`
//! - `E_GPU_UNKNOWN_TOKEN`: verifies every `Theme.token` ref in `@canvas` elements & marks
//! - `E_UNKNOWN_ANNOTATION`: rejects removed `@gpu` view annotation with `@canvas` auto-fix
//! Pure Layer 1 module: imports ONLY `std` and `slab_syntax`.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const scan = @import("scan.zig");
const suggest = @import("suggest.zig");
const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;

const THRASH_TIP = "Animate only GPU-composited properties: `transform`, `opacity`, or `clip-path`.";

const ThemeTokens = struct {
    name: []const u8,
    tokens: std.ArrayList([]const u8) = .empty,
    fn deinit(self: *ThemeTokens, gpa: std.mem.Allocator) void { self.tokens.deinit(gpa); }
    fn hasToken(self: *const ThemeTokens, tok: []const u8) bool {
        for (self.tokens.items) |t| if (std.mem.eql(u8, t, tok)) return true;
        return false;
    }
    fn addUnique(self: *ThemeTokens, gpa: std.mem.Allocator, tok: []const u8) !void {
        if (!self.hasToken(tok)) try self.tokens.append(gpa, tok);
    }
};

fn isLayoutThrashProp(name: []const u8) bool {
    const banned = [_][]const u8{
        "width", "height", "top", "left", "right", "bottom", "margin", "padding",
        "font-size", "font_size", "border-width", "border_width",
        "margin-top", "margin-left", "margin-right", "margin-bottom",
        "padding-top", "padding-left", "padding-right", "padding-bottom",
    };
    for (banned) |b| if (std.ascii.eqlIgnoreCase(name, b)) return true;
    return false;
}

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, gpu_only_motion: bool, sink: DiagSink) !void {
    const tokens = &unit.tokens;
    const d = &unit.parse.decls;
    const kinds = d.items(.kind);
    const name_ids = d.items(.name_id);
    const body_starts = d.items(.body_start_tok);
    const end_toks = d.items(.end_tok);

    var themes: std.ArrayList(ThemeTokens) = .empty;
    defer { for (themes.items) |*t| t.deinit(gpa); themes.deinit(gpa); }
    for (kinds, 0..) |k, di| {
        if (k != .theme) continue;
        var info: ThemeTokens = .{ .name = unit.pool.slice(name_ids[di]) };
        errdefer info.deinit(gpa);
        try collectThemeTokens(gpa, source, tokens, body_starts[di] + 1, end_toks[di] -| 1, &info);
        try themes.append(gpa, info);
    }
    for (kinds, 0..) |k, di| {
        const bs: usize = body_starts[di] + 1;
        const be: usize = end_toks[di] -| 1;
        if (k == .style) {
            if (gpu_only_motion) try checkMotionProps(gpa, source, tokens, bs, be, false, sink);
        } else if (k == .view) {
            if (gpu_only_motion) try checkMotionProps(gpa, source, tokens, bs, be, true, sink);
            try checkRemovedGpuAnnotation(gpa, source, tokens, bs, be, sink);
            if (themes.items.len > 0) try checkCanvasThemeTokens(gpa, source, tokens, bs, be, themes.items, sink);
        } else if (k == .action) {
            try checkRemovedGpuAnnotation(gpa, source, tokens, bs, be, sink);
        }
    }
}

fn collectThemeTokens(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, limit: usize, info: *ThemeTokens) !void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < limit) {
        if (tags[i] == .comment) { i += 1; continue; }
        if (tags[i] == .kw_dark) {
            const lb = scan.skipComments(tags, i + 1, limit);
            if (lb < limit and tags[lb] == .l_brace) {
                const rb = scan.findMatchingBrace(tags, lb, limit + 1) orelse limit;
                try collectThemeTokens(gpa, source, tokens, lb + 1, rb, info);
                i = rb + 1; continue;
            }
        }
        if (scan.isWordTag(tags[i])) {
            const c = scan.skipComments(tags, i + 1, limit);
            if (c < limit and tags[c] == .colon) {
                try info.addUnique(gpa, lexer.sliceOf(source, tokens, i));
                i = skipThemeValue(source, tokens, c + 1, limit); continue;
            }
        }
        i += 1;
    }
}

fn checkMotionProps(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, is_view: bool, sink: DiagSink) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    var i = start;
    while (i < end) {
        if (tags[i] != .ident) { i += 1; continue; }
        const prop = lexer.sliceOf(source, tokens, i);
        if (!std.mem.eql(u8, prop, "transition") and !std.mem.eql(u8, prop, "motion")) { i += 1; continue; }
        const colon_i = scan.skipComments(tags, i + 1, end);
        if (colon_i >= end or tags[colon_i] != .colon) { i += 1; continue; }
        const vs = colon_i + 1;
        const ve = if (is_view) scan.findPropValueEnd(tags, vs, end) else skipLine(source, tokens, vs, end);
        var v = vs;
        while (v < ve) : (v += 1) {
            if (tags[v] == .string) {
                var it = std.mem.tokenizeAny(u8, scan.unquote(lexer.sliceOf(source, tokens, v)), " \t,()[]");
                while (it.next()) |w| if (isLayoutThrashProp(w)) try emitThrash(gpa, source, starts[v], @intCast(lexer.tokenEnd(source, .string, starts[v])), prop, w, sink);
            } else if (tags[v] == .ident) {
                if (v + 2 < ve and tags[v + 1] == .minus and tags[v + 2] == .ident) {
                    const bs = starts[v];
                    const be: u32 = @intCast(lexer.tokenEnd(source, .ident, starts[v + 2]));
                    if (isLayoutThrashProp(source[bs..be])) { try emitThrash(gpa, source, bs, be, prop, source[bs..be], sink); v += 2; continue; }
                }
                const w = lexer.sliceOf(source, tokens, v);
                if (isLayoutThrashProp(w)) try emitThrash(gpa, source, starts[v], @intCast(lexer.tokenEnd(source, .ident, starts[v])), prop, w, sink);
            }
        }
        i = ve;
    }
}

fn emitThrash(gpa: std.mem.Allocator, source: []const u8, bs: u32, be: u32, prop: []const u8, bad: []const u8, sink: DiagSink) !void {
    const ce = try sink.allocPrint(gpa, "layout-thrashing property '{s}' animated in '{s}:'", .{ bad, prop });
    try sink.emit(gpa, source, bs, be, "E_MOTION_LAYOUT_THRASH", "layout-thrashing property forbidden in motion/transition declaration", ce, THRASH_TIP, null);
}

fn checkRemovedGpuAnnotation(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, sink: DiagSink) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    for (start..end) |i| {
        if (tags[i] != .annotation) continue;
        if (!std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "@gpu")) continue;
        const bs = starts[i];
        const be: u32 = @intCast(lexer.tokenEnd(source, .annotation, bs));
        try sink.emit(
            gpa,
            source,
            bs,
            be,
            "E_UNKNOWN_ANNOTATION",
            "`@gpu` was renamed to `@canvas` for view canvases",
            "`@gpu` is not a valid annotation; use `@canvas` for view canvases or `gpu hull` / `@compute` for GPU shaders",
            "Replace `@gpu` with `@canvas`.",
            .{ .start_byte = bs, .end_byte = be, .replacement = "@canvas" },
        );
    }
}

fn checkCanvasThemeTokens(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, themes: []const ThemeTokens, sink: DiagSink) !void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] != .annotation or !std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "@canvas")) continue;
        const elem_i = scan.skipComments(tags, i + 1, end);
        if (elem_i >= end or tags[elem_i] != .ident) continue;
        var cur = scan.skipComments(tags, elem_i + 1, end);
        if (cur < end and tags[cur] == .l_paren) {
            const rp = scan.findMatchingParen(tags, cur, end) orelse continue;
            try verifyThemeRefs(gpa, source, tokens, cur + 1, rp, themes, sink);
            cur = scan.skipComments(tags, rp + 1, end);
        }
        if (cur < end and tags[cur] == .l_brace) {
            const rb = scan.findMatchingBrace(tags, cur, end + 1) orelse continue;
            try verifyThemeRefs(gpa, source, tokens, cur + 1, rb, themes, sink);
            i = rb;
        }
    }
}

fn verifyThemeRefs(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, themes: []const ThemeTokens, sink: DiagSink) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    var i = start;
    while (i + 2 < end) : (i += 1) {
        if (tags[i] != .ident or tags[i + 1] != .dot or !scan.isWordTag(tags[i + 2])) continue;
        const tname = lexer.sliceOf(source, tokens, i);
        const theme = for (themes) |*t| { if (std.mem.eql(u8, t.name, tname)) break t; } else continue;
        const tok_name = lexer.sliceOf(source, tokens, i + 2);
        if (!theme.hasToken(tok_name)) {
            const bs = starts[i];
            const tok_bs = starts[i + 2];
            const be: u32 = @intCast(lexer.tokenEnd(source, tags[i + 2], tok_bs));
            var buf: std.ArrayList(u8) = .empty;
            defer buf.deinit(gpa);
            for (theme.tokens.items, 0..) |tk, idx| { if (idx > 0) try buf.appendSlice(gpa, ", "); try buf.appendSlice(gpa, tk); }
            const valid = if (buf.items.len > 0) buf.items else "(none declared)";
            const m = suggest.findClosest(tok_name, theme.tokens.items);
            const fix = try suggest.makeFix(gpa, sink, tok_bs, be, m);
            const ce = try sink.allocPrint(gpa, "unknown theme token '{s}.{s}' inside @canvas", .{ tname, tok_name });
            const base_tip = try sink.allocPrint(gpa, "Use a declared token from `{s}`: {s}.", .{ tname, valid });
            const prefix = try sink.allocPrint(gpa, "{s}.", .{tname});
            const tip = try suggest.tipWithSuggestion(gpa, sink, prefix, base_tip, m);
            try sink.emit(gpa, source, bs, be, "E_GPU_UNKNOWN_TOKEN", "unknown theme token referenced in @canvas element", ce, tip, fix);
        }
        i += 2;
    }
}

fn skipThemeValue(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) usize {
    const tags = tokens.items(.tag);
    var pdepth: usize = 0;
    var i = start;
    while (i < limit) : (i += 1) {
        if (i > start and pdepth == 0 and lexer.hasNewlineBetween(source, tokens, i - 1, i)) return i;
        if (tags[i] == .l_paren) pdepth += 1 else if (tags[i] == .r_paren and pdepth > 0) pdepth -= 1 else if (tags[i] == .comma and pdepth == 0) return i + 1;
    }
    return limit;
}

fn skipLine(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit) : (i += 1) if (i > start and lexer.hasNewlineBetween(source, tokens, i - 1, i)) return i;
    return limit;
}

test "motion_check: positive GPU motion & valid @canvas tokens, negative layout thrash, unknown token & removed @gpu" {
    const gpa = std.testing.allocator;
    const ok_src =
        \\theme Ui { surface: #fafafa, primary: #2563eb, dark { surface: #111114 } }
        \\hull Series[64, ring] { val: [64]f32 }
        \\style CardStyle uses Ui { transition: [transform, opacity, clip-path] 200ms EaseOut }
        \\view App(s: Series) uses Ui { @dom Stack(label: "Main", role: Main, motion: dialog) { @canvas Canvas(label: "Chart", role: Img, bg: Ui.surface) { Path(data: s.val, stroke: Ui.primary) } } }
    ;
    var u_ok = try syntax.parseUnit(gpa, ok_src); defer u_ok.deinit(gpa);
    var r_ok = try @import("root.zig").verify(gpa, ok_src, &u_ok); defer r_ok.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r_ok.diagnostics.items.len);

    const thrash_src = "style Bad { transition: width 200ms }\nhull S { x: u32 }\nview V(s: S) { @dom Stack(label: \"M\", role: Main, motion: \"height font-size\") {} }";
    var u_tr = try syntax.parseUnit(gpa, thrash_src); defer u_tr.deinit(gpa);
    var r_tr = try @import("root.zig").verify(gpa, thrash_src, &u_tr); defer r_tr.deinit(gpa);
    try std.testing.expect(r_tr.hasCode("E_MOTION_LAYOUT_THRASH"));
    try std.testing.expect(std.mem.indexOf(u8, r_tr.diagnostics.items[0].tip, "clip-path") != null);

    const gpu_src = "theme Ui { surface: #fafafa, primary: #2563eb }\nhull S[64, ring] { v: [64]f32 }\nview App(s: S) uses Ui { @canvas Canvas(label: \"C\", role: Img, bg: Ui.nonexistent) { Path(stroke: Ui.missing) } }";
    var u_gp = try syntax.parseUnit(gpa, gpu_src); defer u_gp.deinit(gpa);
    var r_gp = try @import("root.zig").verify(gpa, gpu_src, &u_gp); defer r_gp.deinit(gpa);
    try std.testing.expect(r_gp.hasCode("E_GPU_UNKNOWN_TOKEN"));
    try std.testing.expect(std.mem.indexOf(u8, r_gp.diagnostics.items[0].tip, "surface") != null);
    try std.testing.expect(std.mem.indexOf(u8, r_gp.diagnostics.items[0].tip, "primary") != null);

    const removed_src = "hull S[8, ring] { v: [8]f32 }\nview Old(s: S) { @gpu Canvas(label: \"C\", role: Img) { Path(data: s.v) } }";
    var u_rm = try syntax.parseUnit(gpa, removed_src); defer u_rm.deinit(gpa);
    var r_rm = try @import("root.zig").verify(gpa, removed_src, &u_rm); defer r_rm.deinit(gpa);
    try std.testing.expect(r_rm.hasCode("E_UNKNOWN_ANNOTATION"));
    const rm_fix = r_rm.diagnostics.items[0].fix.?;
    try std.testing.expectEqualStrings("@canvas", rm_fix.replacement);
    try std.testing.expectEqualStrings("@gpu", removed_src[rm_fix.start_byte..rm_fix.end_byte]);

    // Nested @gpu inside a themed @canvas body must NOT be skipped by theme scanning.
    const nested_src =
        \\theme Ui { bg: #09090b }
        \\hull P[8] { x: [8]f32 }
        \\view V(p: P) uses Ui { @canvas Canvas(label: "C", role: Img, bg: Ui.bg) { @gpu ComputePass(source: p, workgroup: 64) } }
    ;
    var u_ns = try syntax.parseUnit(gpa, nested_src); defer u_ns.deinit(gpa);
    var r_ns = try @import("root.zig").verify(gpa, nested_src, &u_ns); defer r_ns.deinit(gpa);
    try std.testing.expect(r_ns.hasCode("E_UNKNOWN_ANNOTATION"));
    const ns_fix = r_ns.diagnostics.items[0].fix.?;
    try std.testing.expectEqualStrings("@gpu", nested_src[ns_fix.start_byte..ns_fix.end_byte]);

    // Removed @gpu inside an action body must also fail closed.
    const act_src = "hull S[4] { x: [4]f32 }\naction bad(s: mut S) effects pure { @gpu s.x[0] = 1.0 }";
    var u_ac = try syntax.parseUnit(gpa, act_src); defer u_ac.deinit(gpa);
    var r_ac = try @import("root.zig").verify(gpa, act_src, &u_ac); defer r_ac.deinit(gpa);
    try std.testing.expect(r_ac.hasCode("E_UNKNOWN_ANNOTATION"));
}
