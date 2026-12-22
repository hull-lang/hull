//! Pure Layer 1 GPU canvas pointer hit-test & keyboard index-scrub tests (`tests_tooltip.zig`).
//! Verifies tree-shaking, Node/JSC syntax, all 5 data mark hit probes (Path, Rect, Segment,
//! Circle, Arc), pure ShaderPass/MediaQuad exclusion, and ZERO chart-library DOM/CSS leakage.

const std = @import("std");
const syntax = @import("hull_syntax");
const gpu = @import("root.zig");
const tutil = @import("tests.zig");

fn compileSrc(gpa: std.mem.Allocator, src: []const u8) !gpu.GpuBundle {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    return gpu.emitGpuSceneBundle(gpa, src, &unit);
}

const MULTI_MARK_SRC =
    \\theme Ui {
    \\  bg: #f8fafc, surface: #ffffff, fg: #0f172a, border: #cbd5e1, primary: #2563eb, accent: #0ea5e9
    \\  dark { bg: #090d16, surface: #111827, fg: #f8fafc, border: #1e293b, primary: #3b82f6, accent: #38bdf8 }
    \\}
    \\hull Samples[64, ring] { values: [64]f32 }
    \\hull Bars[32] { x: [32]f32, y: [32]f32, w: [32]f32, h: [32]f32 }
    \\hull Spans[16] { x0: [16]f32, y0: [16]f32, x1: [16]f32, y1: [16]f32 }
    \\hull Pts[32] { x: [32]f32, y: [32]f32, r: [32]f32 }
    \\hull Slices[16] { a0: [16]f32, a1: [16]f32 }
    \\hull SimPts[64] { x: [64]f32, y: [64]f32 }
    \\view AllMarks(s: Samples, b: Bars, spn: Spans, p: Pts, sl: Slices, sp: SimPts) uses Ui {
    \\  @dom Stack(dir: Col) {
    \\    @canvas Canvas(label: "Line", role: Img, width: 320px, height: 180px, bg: Ui.surface) {
    \\      Path(data: s.values, reduce: minmax(32), stroke: Ui.primary, hover: Ui.accent)
    \\    }
    \\    @canvas Canvas(label: "Rects", role: Img, width: 320px, height: 180px, bg: Ui.surface) {
    \\      Rect(x: b.x, y: b.y, w: b.w, h: b.h, fill: Ui.primary)
    \\    }
    \\    @canvas Canvas(label: "Segs", role: Img, width: 320px, height: 180px, bg: Ui.surface) {
    \\      Segment(x0: spn.x0, y0: spn.y0, x1: spn.x1, y1: spn.y1, stroke: Ui.accent, width: 2)
    \\    }
    \\    @canvas Canvas(label: "Circles", role: Img, width: 320px, height: 180px, bg: Ui.surface) {
    \\      Circle(x: p.x, y: p.y, r: p.r, fill: Ui.accent)
    \\    }
    \\    @canvas Canvas(label: "Arcs", role: Img, width: 320px, height: 180px, bg: Ui.surface) {
    \\      Arc(cx: 160, cy: 90, r_inner: 30, r_outer: 70, start: sl.a0, end: sl.a1, fill: Ui.primary)
    \\    }
    \\    @canvas Canvas(label: "Procedural", role: Img, width: 320px, height: 120px, bg: Ui.bg) {
    \\      ShaderPass(mode: "procedural", camera: Camera2D, source: sp)
    \\    }
    \\  }
    \\}
;

test "hit-test tree-shaking & Invariant 10 #1 purge: zero .hull-chart-*, _tOhlc, data-chart-kind, HSL palette" {
    const gpa = std.testing.allocator;
    const chart_src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/gpu_chart.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(chart_src);
    var chart = try compileSrc(gpa, chart_src);
    defer chart.deinit(gpa);

    try std.testing.expect(chart.js.len + chart.wgsl.len < 22 * 1024);
    try std.testing.expect(std.mem.indexOf(u8, chart.js, "_htInit") != null);
    try std.testing.expect(std.mem.indexOf(u8, chart.js, "_htPath") != null);
    for ([_][]const u8{ "_htRect", "_htArc", "_htCirc", "_htSeg" }) |tok|
        try std.testing.expect(std.mem.indexOf(u8, chart.js, tok) == null);
    for ([_][]const u8{ "slab-chart-", "_tOhlc", "data-chart-kind", "222 47% 11%", "getComputedStyle" }) |forbid|
        try std.testing.expect(std.mem.indexOf(u8, chart.js, forbid) == null);
    try tutil.checkJsSyntax(chart.js);

    const sp_src =
        \\theme Sea { bg: #0c1929, primary: #38bdf8, accent: #34d399, border: #1e3a5f }
        \\hull Pts[64] { x: [64]f32, y: [64]f32, vx: [64]f32, vy: [64]f32 }
        \\view Sim(p: Pts) uses Sea {
        \\  @canvas Canvas(label: "Sim", role: Img, bg: Sea.bg) {
        \\    @canvas ComputePass(source: p, workgroup: 64, mode: "integrate")
        \\    ShaderPass(mode: "procedural", camera: Camera2D, source: p)
        \\  }
        \\}
    ;
    var sp = try compileSrc(gpa, sp_src);
    defer sp.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, sp.js, "_htInit") == null);
    try tutil.checkJsSyntax(sp.js);

    const media_src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/gpu_media_wall.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(media_src);
    var media = try compileSrc(gpa, media_src);
    defer media.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, media.js, "_htInit") == null);
    try tutil.checkJsSyntax(media.js);
}

test "live Node mock-DOM: generic Layer-1 pointer hit-test & onHover/hull:hover across all 5 marks with 0 injected DOM" {
    const gpa = std.testing.allocator;
    var bundle = try compileSrc(gpa, MULTI_MARK_SRC);
    defer bundle.deinit(gpa);
    try tutil.checkJsSyntax(bundle.js);
    for ([_][]const u8{ "slab-chart-", "_tOhlc", "data-chart-kind", "222 47% 11%" }) |forbid|
        try std.testing.expect(std.mem.indexOf(u8, bundle.js, forbid) == null);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\let createdEls = 0;
        \\const mkEl = (tag) => {
        \\  const attrs = {}, ls = {}, el = {
        \\    tagName: tag.toUpperCase(), style: {}, children: [], parentNode: null,
        \\    clientWidth: 320, clientHeight: 180, width: 320, height: 180,
        \\    setAttribute: (k, v) => { attrs[k] = String(v); }, getAttribute: (k) => (k in attrs ? attrs[k] : null),
        \\    addEventListener: (t, f) => (ls[t] ||= []).push(f),
        \\    dispatchEvent: (e) => { (ls[e.type] || []).forEach((f) => f(e)); return true; },
        \\    dispatch: (t, e = {}) => (ls[t] || []).forEach((f) => f({ preventDefault() {}, ...e })),
        \\    getContext: () => null, getBoundingClientRect: () => ({ left: 0, top: 0, width: el.clientWidth, height: el.clientHeight }),
        \\    appendChild(c) { c.parentNode = el; el.children.push(c); return c; },
        \\  };
        \\  return el;
        \\};
        \\const root = mkEl("main"), cvs = Array.from({ length: 6 }, (_, i) => { const c = mkEl("canvas"); c.setAttribute("data-hull-gpu", i); root.appendChild(c); return c; });
        \\globalThis.document = {
        \\  documentElement: { dataset: {} },
        \\  createElement: (t) => { createdEls++; return mkEl(t); },
        \\  addEventListener() {}, getElementById: () => null,
        \\  querySelector: (q) => { const m = /data-hull-gpu="(\d+)"/.exec(q); return m ? cvs[+m[1]] : null; },
        \\};
        \\const Samples = { cap: 64, policy: 1, count: 5, head: 5, state_rev: 1, values: new Float32Array([10, 15.5, 22, 12.25, 20]) };
        \\const Bars = { cap: 32, count: 3, state_rev: 1, x: new Float32Array([20, 120, 220]), y: new Float32Array([80, 40, 60]), w: new Float32Array([60, 60, 60]), h: new Float32Array([100, 140, 120]) };
        \\const Spans = { cap: 16, count: 2, state_rev: 1, x0: new Float32Array([80, 200]), y0: new Float32Array([40, 20]), x1: new Float32Array([80, 200]), y1: new Float32Array([140, 120]) };
        \\const Pts = { cap: 32, count: 2, state_rev: 1, x: new Float32Array([90, 210]), y: new Float32Array([65, 115]), r: new Float32Array([6, 10.5]) };
        \\const Slices = { cap: 16, count: 2, state_rev: 1, a0: new Float32Array([0, 3.14159]), a1: new Float32Array([3.14159, 6.28318]) };
        \\const SimPts = { cap: 64, count: 4, state_rev: 1, x: new Float32Array([1, 2, 3, 4]), y: new Float32Array([1, 2, 3, 4]) };
        \\globalThis.__hull = { tables: { Samples, Bars, Spans, Pts, Slices, SimPts } };
        \\const mgr = await initGpuRuntime({ wgsl: "" });
        \\assert.equal(createdEls, 0, "Layer 1 hit-test must inject ZERO DOM or <style> nodes");
        \\// 0: Path keyboard scrub + Escape + CustomEvent("hull:hover")
        \\const pHits = [], evHits = [];
        \\const unsub = mgr.byId(0).onHover((h) => pHits.push(h));
        \\cvs[0].addEventListener("hull:hover", (e) => evHits.push(e.detail));
        \\cvs[0].dispatch("keydown", { key: "ArrowRight" });
        \\assert.equal(pHits.at(-1)?.kind, "path"); assert.equal(pHits.at(-1)?.index, 0); assert.equal(pHits.at(-1)?.value, 10);
        \\assert.equal(evHits.at(-1)?.value, 10);
        \\cvs[0].dispatch("keydown", { key: "ArrowRight" });
        \\assert.equal(pHits.at(-1)?.index, 1); assert.equal(pHits.at(-1)?.value, 15.5);
        \\cvs[0].dispatch("keydown", { key: "Escape" });
        \\assert.equal(pHits.at(-1), null); assert.equal(mgr.byId(0).getHover(), null);
        \\unsub();
        \\// 1: Rect
        \\let rHit = null; mgr.byId(1).onHover((h) => { rHit = h; });
        \\cvs[1].dispatch("pointermove", { clientX: 150, clientY: 90 });
        \\assert.equal(rHit?.kind, "rect"); assert.equal(rHit?.index, 1); assert.equal(rHit?.h, 140);
        \\// 2: Segment
        \\let sHit = null; mgr.byId(2).onHover((h) => { sHit = h; });
        \\cvs[2].dispatch("pointermove", { clientX: 200, clientY: 70 });
        \\assert.equal(sHit?.kind, "segment"); assert.equal(sHit?.index, 1); assert.equal(sHit?.y1, 120);
        \\// 3: Circle
        \\let cHit = null; mgr.byId(3).onHover((h) => { cHit = h; });
        \\cvs[3].dispatch("pointermove", { clientX: 210, clientY: 115 });
        \\assert.equal(cHit?.kind, "circle"); assert.equal(cHit?.index, 1); assert.equal(cHit?.r, 10.5);
        \\// 4: Arc
        \\let aHit = null; mgr.byId(4).onHover((h) => { aHit = h; });
        \\cvs[4].dispatch("pointermove", { clientX: 160, clientY: 140 });
        \\assert.equal(aHit?.kind, "arc"); assert.equal(aHit?.index, 0); assert.equal(aHit?.rOut, 70);
        \\// 5: ShaderPass-only gets null hover
        \\assert.equal(mgr.byId(5).getHover(), null);
        \\assert.equal(createdEls, 0, "still 0 injected DOM nodes after all pointer/keyboard events");
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}
