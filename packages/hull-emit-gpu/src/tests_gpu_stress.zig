//! M110 Stress Suite: 25-Canvas Single-GPUDevice Scaling, Adversarial WGSL Static
//! Validator, Bidirectional WGSL Tree-Shaking Matrix & 10x BLAKE3 Determinism Stress.
//! Pure Layer 1 test suite using leak-checking allocators (zero `slab_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");
const gpu = @import("root.zig");
const tutil = @import("tests.zig");
const Blake3 = std.crypto.hash.Blake3;

const WgslStats = struct { entry_points: usize = 0, vertex_eps: usize = 0, fragment_eps: usize = 0, compute_eps: usize = 0, structs: usize = 0, bindings: usize = 0 };

fn compileSrc(gpa: std.mem.Allocator, src: []const u8) !gpu.GpuBundle {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    return gpu.emitGpuSceneBundle(gpa, src, &unit);
}

fn blake3Digest(bytes: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    Blake3.hash(bytes, &out, .{});
    return out;
}

fn readIdent(src: []const u8, i: *usize) []const u8 {
    while (i.* < src.len and std.ascii.isWhitespace(src[i.*])) : (i.* += 1) {}
    const st = i.*;
    while (i.* < src.len and (std.ascii.isAlphanumeric(src[i.*]) or src[i.*] == '_')) : (i.* += 1) {}
    return src[st..i.*];
}

fn putUnique(map: *std.StringHashMap(void), name: []const u8, dup_err: anyerror) !void {
    try std.testing.expect(name.len > 0);
    if (map.contains(name)) return dup_err;
    try map.put(name, {});
}

fn assertBalancedDelimiters(src: []const u8, is_js: bool) !void {
    var stack: [256]u8 = undefined;
    var tpl_depths: [32]usize = undefined;
    var sp: usize = 0;
    var tpl_sp: usize = 0;
    var in_tpl = false;
    var i: usize = 0;
    while (i < src.len) {
        const c = src[i];
        if (in_tpl) {
            if (c == '\\' and i + 1 < src.len) { i += 2; continue; }
            if (c == '`') { in_tpl = false; i += 1; continue; }
            if (c == '$' and i + 1 < src.len and src[i + 1] == '{') {
                if (tpl_sp >= tpl_depths.len or sp >= stack.len) return error.DelimiterStackOverflow;
                tpl_depths[tpl_sp] = sp; tpl_sp += 1; stack[sp] = '}'; sp += 1; in_tpl = false; i += 2;
                continue;
            }
            i += 1; continue;
        }
        if (c == '/' and i + 1 < src.len and src[i + 1] == '/') { i += 2; while (i < src.len and src[i] != '\n') : (i += 1) {} continue; }
        if (c == '/' and i + 1 < src.len and src[i + 1] == '*') { i += 2; while (i + 1 < src.len and !(src[i] == '*' and src[i + 1] == '/')) : (i += 1) {} i = @min(i + 2, src.len); continue; }
        if (c == '"' or c == '\'') {
            const q = c; i += 1;
            while (i < src.len) : (i += 1) {
                if (src[i] == '\\' and i + 1 < src.len) { i += 1; continue; }
                if (src[i] == q) { i += 1; break; }
            }
            continue;
        }
        if (is_js and c == '`') { in_tpl = true; i += 1; continue; }
        switch (c) {
            '{', '(', '[' => { if (sp >= stack.len) return error.DelimiterStackOverflow; stack[sp] = if (c == '{') '}' else if (c == '(') ')' else ']'; sp += 1; },
            '}', ')', ']' => {
                if (sp == 0 or stack[sp - 1] != c) return error.UnbalancedDelimiter;
                sp -= 1;
                if (is_js and c == '}' and tpl_sp > 0 and tpl_depths[tpl_sp - 1] == sp) { tpl_sp -= 1; in_tpl = true; }
            },
            else => {},
        }
        i += 1;
    }
    try std.testing.expect(sp == 0 and tpl_sp == 0 and !in_tpl);
}

fn validateWgslStatic(gpa: std.mem.Allocator, wgsl: []const u8) !WgslStats {
    try assertBalancedDelimiters(wgsl, false);
    var stats: WgslStats = .{};
    var structs = std.StringHashMap(void).init(gpa);
    defer structs.deinit();
    var all_fns = std.StringHashMap(void).init(gpa);
    defer all_fns.deinit();
    var entry_pts = std.StringHashMap(void).init(gpa);
    defer entry_pts.deinit();
    var bindings = std.StringHashMap(void).init(gpa);
    defer bindings.deinit();

    var stage: enum { none, vertex, fragment, compute } = .none;
    var depth: usize = 0;
    var saw_binding = false;
    var i: usize = 0;
    while (i < wgsl.len) {
        const c = wgsl[i];
        if (c == '/' and i + 1 < wgsl.len and wgsl[i + 1] == '/') { while (i < wgsl.len and wgsl[i] != '\n') : (i += 1) {} continue; }
        if (c == '{' or c == '}') { depth = if (c == '{') depth + 1 else depth - 1; i += 1; continue; }
        if (c == '@') {
            i += 1;
            const attr = readIdent(wgsl, &i);
            if (depth == 0) {
                if (std.mem.eql(u8, attr, "vertex")) stage = .vertex
                else if (std.mem.eql(u8, attr, "fragment")) stage = .fragment
                else if (std.mem.eql(u8, attr, "compute")) stage = .compute
                else if (std.mem.eql(u8, attr, "binding")) saw_binding = true;
            }
            continue;
        }
        if (depth == 0 and (std.ascii.isAlphabetic(c) or c == '_')) {
            const kw = readIdent(wgsl, &i);
            if (std.mem.eql(u8, kw, "struct")) {
                try putUnique(&structs, readIdent(wgsl, &i), error.DuplicateWgslStruct);
                stats.structs += 1;
            } else if (std.mem.eql(u8, kw, "fn")) {
                const name = readIdent(wgsl, &i);
                try putUnique(&all_fns, name, error.DuplicateWgslFunction);
                if (stage != .none) {
                    try putUnique(&entry_pts, name, error.DuplicateWgslEntryPoint);
                    stats.entry_points += 1;
                    switch (stage) { .vertex => stats.vertex_eps += 1, .fragment => stats.fragment_eps += 1, .compute => stats.compute_eps += 1, .none => unreachable }
                    stage = .none;
                }
            } else if (saw_binding and std.mem.eql(u8, kw, "var")) {
                saw_binding = false;
                while (i < wgsl.len and std.ascii.isWhitespace(wgsl[i])) : (i += 1) {}
                if (i < wgsl.len and wgsl[i] == '<') { while (i < wgsl.len and wgsl[i] != '>') : (i += 1) {} if (i < wgsl.len) i += 1; }
                try putUnique(&bindings, readIdent(wgsl, &i), error.DuplicateWgslBindingVar);
                stats.bindings += 1;
            }
            continue;
        }
        i += 1;
    }
    return stats;
}

test "stress 1: 25-canvas single-GPUDevice scaling, unique WGSL entry points/structs & balanced delimiters" {
    const gpa = std.testing.allocator;
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(gpa);
    try src.appendSlice(gpa,
        \\theme Stress { bg: #f8fafc, surface: #ffffff, border: #cbd5e1, primary: #0ea5e9, accent: #10b981, bull: #16a34a
        \\  dark { bg: #09090b, surface: #18181b, border: #27272a, primary: #38bdf8, accent: #34d399, bull: #22c55e } }
        \\hull Samples[256, ring] { values: [256]f32 }
        \\hull Bars[64] { val: [64]f32 }
        \\hull Candles[64] { close: [64]f32 }
        \\hull Pts[64] { x: [64]f32, y: [64]f32 }
        \\hull Slices[16] { val: [16]f32 }
        \\hull Particles[256] { x: [256]f32, y: [256]f32, vx: [256]f32, vy: [256]f32 }
        \\
    );
    for (0..25) |idx| {
        try src.print(gpa, "view Cv{d}(s: Samples, b: Bars, c: Candles, p: Pts, sl: Slices, pt: Particles) uses Stress {{\n  @canvas Canvas(label: \"Canvas {d}\", role: Img, width: 320px, height: 180px, bg: Stress.surface) {{\n", .{ idx, idx });
        if (idx < 5) try src.appendSlice(gpa, "    Path(data: s.values, reduce: minmax(64), stroke: Stress.primary, fill_from: Stress.primary, fill_to: Stress.surface, hover: Stress.accent)\n")
        else if (idx < 9) try src.appendSlice(gpa, "    each r in b.val { Rect(x: r.x, y: r.y, w: r.w, h: r.h, fill: Stress.bull) }\n")
        else if (idx < 12) try src.appendSlice(gpa, "    each k in c.close { Segment(x0: k.x, y0: k.low, x1: k.x, y1: k.high, stroke: Stress.border, width: 1)\n      Rect(x: k.x, y: k.open, w: 6, h: k.body, fill: Stress.bull) }\n")
        else if (idx < 15) try src.appendSlice(gpa, "    each q in p.x { Circle(x: q.x, y: q.y, r: 4, fill: Stress.accent) }\n")
        else if (idx < 18) try src.appendSlice(gpa, "    each a in sl.val { Arc(cx: 90, cy: 90, r_inner: 30, r_outer: 70, start: a.a0, end: a.a1, fill: Stress.primary) }\n")
        else if (idx < 22) try src.print(gpa, "    ShaderPass(mode: \"procedural\", camera: Camera2D, cam_x: {d}, source: pt)\n", .{idx * 10})
        else try src.appendSlice(gpa, "    @canvas ComputePass(source: pt, workgroup: 64, mode: \"integrate\")\n    ShaderPass(mode: \"procedural\", camera: Camera2D, source: pt)\n");
        try src.appendSlice(gpa, "  }\n}\n");
    }

    var bundle = try compileSrc(gpa, src.items);
    defer bundle.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 25), bundle.canvas_count);
    try std.testing.expectEqual(@as(usize, 7), bundle.shader_pass_count);
    try std.testing.expectEqual(@as(usize, 3), bundle.compute_pass_count);
    try std.testing.expectEqual(@as(usize, 1), std.mem.count(u8, bundle.js, "requestDevice("));
    for (0..25) |idx| {
        var tag_buf: [32]u8 = undefined;
        try std.testing.expect(std.mem.indexOf(u8, bundle.html, try std.fmt.bufPrint(&tag_buf, "data-hull-gpu=\"{d}\"", .{idx})) != null);
    }
    const stats = try validateWgslStatic(gpa, bundle.wgsl);
    try std.testing.expect(stats.vertex_eps == 12 and stats.fragment_eps == 12 and stats.compute_eps == 4 and stats.entry_points == 28 and stats.structs >= 13);
    try assertBalancedDelimiters(bundle.js, true);
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\const mkF = (n, v) => new Float32Array(n).fill(v);
        \\globalThis.__hull = { tables: { Samples: { cap: 256, count: 64, head: 64, state_rev: 1, meta: new Uint32Array([64, 64, 255, 1]), values: mkF(256, 1) },
        \\  Particles: { cap: 256, count: 64, state_rev: 1, x: mkF(256, 10), y: mkF(256, 20), vx: mkF(256, 1), vy: mkF(256, -1) } } };
        \\globalThis.window = { addEventListener() {} };
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\globalThis.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
        \\let deviceCalls = 0, shaderModules = 0, cpDispatches = 0;
        \\Object.defineProperty(globalThis, "navigator", { configurable: true, value: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm",
        \\  requestAdapter: async () => ({ requestDevice: async () => { deviceCalls++; return {
        \\    createShaderModule: (d) => { shaderModules++; return d; }, createBindGroupLayout: (d) => d, createPipelineLayout: (d) => d, createBuffer: (d) => ({ ...d }),
        \\    createComputePipeline: (d) => ({ ep: d.compute.entryPoint, getBindGroupLayout: () => ({}) }),
        \\    createRenderPipeline: (d) => ({ ep: d.vertex.entryPoint, getBindGroupLayout: () => ({}) }),
        \\    createBindGroup: (d) => d, queue: { writeBuffer() {}, submit() {} },
        \\    createCommandEncoder: () => ({ beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() { cpDispatches++; }, end() {} }),
        \\      beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, draw() {}, end() {} }), finish: () => ({}) }),
        \\  }; } }) } } });
        \\const canvases = {};
        \\for (let i = 0; i < 25; i++) canvases[i] = { canvas: { clientWidth: 320, clientHeight: 180, width: 320, height: 180,
        \\  getContext: (k) => k === "webgpu" ? { configure() {}, getCurrentTexture: () => ({ createView: () => ({}) }) } : null, addEventListener() {} } };
        \\const mgr = await initGpuRuntime({ wgsl: "/* 25-canvas */", canvases });
        \\assert.equal(mgr.canvases.length, 25); assert.equal(deviceCalls, 1); assert.equal(shaderModules, 1); assert.ok(cpDispatches >= 3);
        \\mgr.setTheme(true); assert.equal(shaderModules, 1);
        \\for (let i = 0; i < 25; i++) { const st = mgr.byId(i).getStats(); assert.equal(st.backend, "webgpu"); assert.equal(st.dark, true); assert.equal(st.gpuErrors, 0); }
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}

test "stress 2: complete bidirectional WGSL tree-shaking matrix & ComputePass-before-RenderPass order" {
    const gpa = std.testing.allocator;
    const Case = struct { src: []const u8, must_wgsl: []const []const u8, forbid_wgsl: []const []const u8, forbid_js: []const []const u8, cp_order: bool = false };
    const cases = [_]Case{
        .{
            .src = "theme T { bg: #f8fafc, primary: #0ea5e9, accent: #10b981, surface: #ffffff }\nhull S[128, ring] { v: [128]f32 }\nview P(s: S) uses T { @canvas Canvas(label: \"P\", role: Img, bg: T.bg) { Path(data: s.v, reduce: minmax(32), stroke: T.primary) } }\n",
            .must_wgsl = &.{ "fn vs_path", "fn fs_path", "fn decimate_minmax", "struct SceneU", "struct Bucket" },
            .forbid_wgsl = &.{ "vs_media_quad", "vs_sp_", "fs_sp_", "cs_cp_", "Camera2D", "ComputeU", "vs_sdf_rect", "vs_segment", "vs_circle", "vs_arc" },
            .forbid_js = &.{ "vs_media_quad", "setCamera", "Camera2D", "_cpPipelines", "_cpSeeded", "createMediaTable" },
        },
        .{
            .src = "theme T { bg: #09090b, border: #27272a, accent: #10b981, radius_md: 8px }\nhull Streams[9, reject] { fps: [9]u16 }\nview M(s: Streams) uses T { @canvas Canvas(label: \"W\", role: Region, bg: T.bg) { MediaQuad(table: Streams, radius: T.radius_md, border: T.border, glow_color: T.accent, fit: cover) } }\n",
            .must_wgsl = &.{ "fn vs_media_quad", "fn fs_media_quad", "struct MediaU", "texture_external", "fn sdRoundedBox" },
            .forbid_wgsl = &.{ "vs_path", "fs_path", "cs_cp_", "vs_sp_", "Camera2D", "ComputeU", "vs_sdf_rect", "vs_segment", "vs_circle", "vs_arc", "decimate_minmax" },
            .forbid_js = &.{ "vs_path", "beginComputePass", "dispatchWorkgroups", "setCamera", "_cpPipelines", "createRingSlab" },
        },
        .{
            .src = "theme T { bg: #08111f, primary: #38bdf8, accent: #34d399, border: #1e293b }\nhull P[256] { x: [256]f32, y: [256]f32, vx: [256]f32, vy: [256]f32 }\nview C(p: P) uses T { @canvas Canvas(label: \"S\", role: Img, bg: T.bg) { @canvas ComputePass(source: p, workgroup: 64, mode: \"integrate\")\n  ShaderPass(source: p, camera: Camera2D, mode: \"procedural\") } }\n",
            .must_wgsl = &.{ "fn cs_cp_0", "struct ComputeU", "cp_src", "fn vs_sp_0", "fn fs_sp_0", "struct Camera2D" },
            .forbid_wgsl = &.{ "vs_media_quad", "vs_path", "vs_sdf_rect", "vs_segment", "vs_circle", "vs_arc", "decimate_minmax" },
            .forbid_js = &.{ "vs_media_quad", "createMediaTable", "createRingSlab", "vs_path" },
            .cp_order = true,
        },
        .{
            .src = "theme T { bg: #fafafa, bar: #16a34a }\nhull B[32] { v: [32]f32 }\nview R(b: B) uses T { @canvas Canvas(label: \"R\", role: Img, bg: T.bg) { each r in b.v { Rect(x: r.x, y: r.y, w: r.w, h: r.h, fill: T.bar) } } }\n",
            .must_wgsl = &.{ "fn vs_sdf_rect", "fn fs_sdf_rect", "fn sdRoundedBox" },
            .forbid_wgsl = &.{ "vs_path", "vs_media_quad", "vs_sp_", "cs_cp_", "Camera2D", "ComputeU", "vs_segment", "vs_circle", "vs_arc" },
            .forbid_js = &.{ "vs_media_quad", "setCamera", "_cpPipelines", "beginComputePass" },
        },
        .{
            .src = "theme T { bg: #fafafa, dot: #0ea5e9 }\nhull A[16] { v: [16]f32 }\nview D(a: A) uses T { @canvas Canvas(label: \"A\", role: Img, bg: T.bg) { each x in a.v { Arc(cx: 80, cy: 80, r_inner: 20, r_outer: 60, start: x.a0, end: x.a1, fill: T.dot) } } }\n",
            .must_wgsl = &.{ "fn vs_arc", "fn fs_arc" },
            .forbid_wgsl = &.{ "vs_path", "vs_media_quad", "vs_sp_", "cs_cp_", "Camera2D", "ComputeU", "vs_sdf_rect", "vs_segment", "vs_circle" },
            .forbid_js = &.{ "vs_media_quad", "setCamera", "_cpPipelines", "beginComputePass" },
        },
    };
    for (cases) |tc| {
        var bundle = try compileSrc(gpa, tc.src);
        defer bundle.deinit(gpa);
        _ = try validateWgslStatic(gpa, bundle.wgsl);
        try assertBalancedDelimiters(bundle.js, true);
        try tutil.checkJsSyntax(bundle.js);
        for (tc.must_wgsl) |tok| try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, tok) != null);
        for (tc.forbid_wgsl) |tok| try std.testing.expect(std.mem.indexOf(u8, bundle.wgsl, tok) == null);
        for (tc.forbid_js) |tok| try std.testing.expect(std.mem.indexOf(u8, bundle.js, tok) == null);
        if (tc.cp_order) {
            const i_cp = std.mem.indexOf(u8, bundle.js, "beginComputePass(") orelse return error.MissingComputePass;
            const i_disp = std.mem.indexOf(u8, bundle.js, "dispatchWorkgroups(") orelse return error.MissingDispatch;
            const i_rp = std.mem.indexOf(u8, bundle.js, "beginRenderPass(") orelse return error.MissingRenderPass;
            try std.testing.expect(i_cp < i_disp and i_disp < i_rp);
        }
    }
}

test "stress 3: 10x deterministic BLAKE3 WGSL + JS emission parity & zero-leak fresh-allocator stress" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Det { bg: #08111f, surface: #0f172a, border: #1e293b, primary: #38bdf8, accent: #34d399, bull: #22c55e
        \\  dark { bg: #030712, surface: #0b1220, border: #172554, primary: #0ea5e9, accent: #10b981, bull: #16a34a } }
        \\hull Particles[256] { x: [256]f32, y: [256]f32, vx: [256]f32, vy: [256]f32 }
        \\hull Forces[256] { fx: [256]f32, fy: [256]f32 }
        \\hull Series[128, ring] { v: [128]f32 }
        \\hull Items[64] { v: [64]f32 }
        \\view Full(pt: Particles, fc: Forces, sr: Series, it: Items) uses Det {
        \\  @canvas Canvas(label: "Full Determinism", role: Img, width: 960px, height: 600px, bg: Det.bg) {
        \\    @canvas ComputePass(source: pt, aux: fc, workgroup: 64, wgsl: "source[idx] = source[idx] + aux[idx] * dt;")
        \\    ShaderPass(mode: "procedural", camera: Camera2D, source: pt, forces: fc)
        \\    Path(data: sr.v, reduce: minmax(64), stroke: Det.primary, fill_from: Det.primary, fill_to: Det.surface, hover: Det.accent)
        \\    each x in it.v { Rect(x: x.x, y: x.y, w: x.w, h: x.h, fill: Det.bull)
        \\      Segment(x0: x.x, y0: x.low, x1: x.x, y1: x.high, stroke: Det.border, width: 1)
        \\      Circle(x: x.x, y: x.y, r: 4, fill: Det.accent)
        \\      Arc(cx: 120, cy: 120, r_inner: 30, r_outer: 60, start: x.a0, end: x.a1, fill: Det.primary) }
        \\  }
        \\}
    ;

    var ref_wgsl: ?[]u8 = null;
    defer if (ref_wgsl) |b| gpa.free(b);
    var ref_js: ?[]u8 = null;
    defer if (ref_js) |b| gpa.free(b);
    var ref_html: ?[]u8 = null;
    defer if (ref_html) |b| gpa.free(b);
    var ref_wh: [32]u8 = undefined;
    var ref_jh: [32]u8 = undefined;
    var ref_hh: [32]u8 = undefined;

    for (0..10) |iter| {
        var iter_dbg: std.heap.DebugAllocator(.{}) = .init;
        {
            const a = iter_dbg.allocator();
            var bundle = try compileSrc(a, src);
            defer bundle.deinit(a);
            const wh, const jh, const hh = .{ blake3Digest(bundle.wgsl), blake3Digest(bundle.js), blake3Digest(bundle.html) };
            if (iter == 0) {
                try std.testing.expect(bundle.canvas_count == 1 and bundle.shader_pass_count == 1 and bundle.compute_pass_count == 1);
                try std.testing.expectEqual(@as(usize, 14), (try validateWgslStatic(a, bundle.wgsl)).entry_points);
                try assertBalancedDelimiters(bundle.js, true);
                try tutil.checkJsSyntax(bundle.js);
                ref_wgsl, ref_js, ref_html = .{ try gpa.dupe(u8, bundle.wgsl), try gpa.dupe(u8, bundle.js), try gpa.dupe(u8, bundle.html) };
                ref_wh, ref_jh, ref_hh = .{ wh, jh, hh };
            } else {
                try std.testing.expectEqualSlices(u8, &ref_wh, &wh);
                try std.testing.expectEqualSlices(u8, &ref_jh, &jh);
                try std.testing.expectEqualSlices(u8, &ref_hh, &hh);
                try std.testing.expectEqualSlices(u8, ref_wgsl.?, bundle.wgsl);
                try std.testing.expectEqualSlices(u8, ref_js.?, bundle.js);
                try std.testing.expectEqualSlices(u8, ref_html.?, bundle.html);
            }
        }
        try std.testing.expectEqual(std.heap.Check.ok, iter_dbg.deinit());
    }
}
