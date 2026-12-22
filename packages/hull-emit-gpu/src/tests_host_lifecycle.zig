//! Tier-1 Host Interop (`canvas.d.ts`) + 100-Cycle `mountHullGpu`/`dispose` Zero-Leak Lifecycle Tests.
//! Verifies:
//! 1. Strict zero-`any` `canvas.d.ts` definitions (`HullGpuMountOptions`, `HullGpuHandle`, `HullGpuHost`, `mountHullGpu`, `createHullHost`)
//! 2. 100-cycle `mountHullGpu` / `dispose` zero-leak proof (0 lingering ResizeObservers, 0 event listeners,
//!    0 active rAF frames, 0 live GPUBuffers, 0 dead device.lost callbacks, idempotent double-dispose)
//! 3. 100-cycle MediaQuad `mountHullGpu` / `dispose` proof (0 unclosed VideoFrames, 0 lingering rAFs)
//! 4. `createHullHost` synchronous Solid 2 / React unmount-before-resolve StrictMode race safety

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

fn containsStandaloneWord(haystack: []const u8, word: []const u8) bool {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, word)) |idx| {
        const before_ok = idx == 0 or !(std.ascii.isAlphanumeric(haystack[idx - 1]) or haystack[idx - 1] == '_');
        const end = idx + word.len;
        const after_ok = end == haystack.len or !(std.ascii.isAlphanumeric(haystack[end]) or haystack[end] == '_');
        if (before_ok and after_ok) return true;
        pos = idx + 1;
    }
    return false;
}

test "canvas.d.ts: strict zero-any TS definitions and full mountHullGpu/createHullHost surface" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  bg: #ffffff, primary: #2563eb, accent: #0ea5e9, border: #cbd5e1
        \\  dark { bg: #090d16, primary: #3b82f6, accent: #38bdf8, border: #1e293b }
        \\}
        \\hull Samples[64, ring] { values: [64]f32 }
        \\view Chart(s: Samples) uses Ui {
        \\  @canvas Canvas(label: "Wave", role: Img, width: 640px, height: 240px, bg: Ui.bg) {
        \\    Path(data: s.values, reduce: minmax(32), stroke: Ui.primary)
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);

    try tutil.checkJsSyntax(bundle.js);
    const dts = bundle.dts;
    try std.testing.expect(dts.len > 400);
    try std.testing.expect(!containsStandaloneWord(dts, "any"));
    try std.testing.expect(std.mem.indexOf(u8, dts, "as any") == null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "export interface HullGpuMountOptions {") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "export interface HullGpuHandle {") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "resize(width?: number, height?: number): void;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "render(frameIndex?: number): number;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "setTheme(dark: HullThemeInput): void;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "setPalette(palette: HullGpuPalette): void;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "onHover(cb: (hit: HullGpuHoverHit | null) => void): () => void;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "dispose(): void;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "export function mountHullGpu(canvas: HTMLCanvasElement, opts?: HullGpuMountOptions): Promise<HullGpuHandle>;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "export function createHullHost(canvas: HTMLCanvasElement, opts?: HullGpuMountOptions): HullGpuHost;") != null);
}

test "100-cycle mountHullGpu/dispose zero-leak lifecycle + device.lost + createHullHost StrictMode race" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  bg: #ffffff, primary: #2563eb, accent: #0ea5e9, border: #cbd5e1
        \\  dark { bg: #090d16, primary: #3b82f6, accent: #38bdf8, border: #1e293b }
        \\}
        \\hull Samples[64, ring] { values: [64]f32 }
        \\view Wave(s: Samples) uses Ui {
        \\  @canvas Canvas(label: "Wave", role: Img, width: 640px, height: 240px, bg: Ui.bg) {
        \\    Path(data: s.values, reduce: minmax(32), stroke: Ui.primary, hover: Ui.accent)
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);
    try tutil.checkJsSyntax(bundle.js);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\let activeRO = 0, liveBuffers = 0, createdBuffers = 0, destroyedBuffers = 0, unconfigured = 0;
        \\let nextRafId = 1;
        \\const activeRafs = new Map();
        \\const globalListeners = new Map();
        \\const addMap = (m, k, fn) => { if (!m.has(k)) m.set(k, new Set()); m.get(k).add(fn); };
        \\const delMap = (m, k, fn) => { const s = m.get(k); if (s) { s.delete(fn); if (s.size === 0) m.delete(k); } };
        \\const countMap = (m) => { let n = 0; for (const s of m.values()) n += s.size; return n; };
        \\
        \\globalThis.addEventListener = (t, f) => addMap(globalListeners, t, f);
        \\globalThis.removeEventListener = (t, f) => delMap(globalListeners, t, f);
        \\globalThis.requestAnimationFrame = (cb) => { const id = nextRafId++; activeRafs.set(id, cb); return id; };
        \\globalThis.cancelAnimationFrame = (id) => { activeRafs.delete(id); };
        \\globalThis.ResizeObserver = class {
        \\  constructor(cb) { this.cb = cb; this.live = true; activeRO++; }
        \\  observe(el) { this.el = el; }
        \\  disconnect() { if (this.live) { this.live = false; activeRO--; } }
        \\};
        \\
        \\let triggerDeviceLost = null;
        \\const makeDevice = () => {
        \\  let resolveLost;
        \\  const lost = new Promise(r => { resolveLost = r; });
        \\  triggerDeviceLost = () => resolveLost({ reason: "unknown", message: "sim" });
        \\  return {
        \\    lost,
        \\    addEventListener() {},
        \\    createShaderModule: (d) => d,
        \\    createBuffer: (d) => {
        \\      createdBuffers++; liveBuffers++;
        \\      let gone = false;
        \\      return { ...d, destroy() { if (!gone) { gone = true; liveBuffers--; destroyedBuffers++; } } };
        \\    },
        \\    createComputePipeline: () => ({ getBindGroupLayout: () => ({}) }),
        \\    createRenderPipeline: () => ({ getBindGroupLayout: () => ({}) }),
        \\    createBindGroup: (d) => d,
        \\    queue: { writeBuffer() {}, submit() {} },
        \\    createCommandEncoder: () => ({
        \\      beginComputePass: () => ({ setPipeline() {}, setBindGroup() {}, dispatchWorkgroups() {}, end() {} }),
        \\      beginRenderPass: () => ({ setPipeline() {}, setBindGroup() {}, draw() {}, end() {} }),
        \\      finish: () => ({}),
        \\    }),
        \\  };
        \\};
        \\globalThis.GPUBufferUsage = { UNIFORM: 64, STORAGE: 128, COPY_DST: 8 };
        \\Object.defineProperty(globalThis, "navigator", {
        \\  configurable: true,
        \\  value: { gpu: { getPreferredCanvasFormat: () => "bgra8unorm", requestAdapter: async () => ({ requestDevice: async () => makeDevice() }) } },
        \\});
        \\
        \\const mkCanvas = (idx) => {
        \\  const ls = new Map();
        \\  const cv = {
        \\    id: `cv-${idx}`, offsetParent: {}, clientWidth: 640, clientHeight: 240, width: 640, height: 240,
        \\    getBoundingClientRect: () => ({ left: 0, top: 0, width: cv.clientWidth, height: cv.clientHeight }),
        \\    getContext: (k) => k === "webgpu" ? {
        \\      configure() {},
        \\      unconfigure() { unconfigured++; },
        \\      getCurrentTexture: () => ({ createView: () => ({}) }),
        \\    } : null,
        \\    addEventListener: (t, f) => addMap(ls, t, f),
        \\    removeEventListener: (t, f) => delMap(ls, t, f),
        \\    _ls: ls,
        \\  };
        \\  return cv;
        \\};
        \\
        \\let staleLostCalls = 0;
        \\for (let i = 0; i < 100; i++) {
        \\  const cv = mkCanvas(i);
        \\  const h = await mountHullGpu(cv, {
        \\    wgsl: "/* wgsl */",
        \\    watchTables: true,
        \\    onDeviceLost: () => { staleLostCalls++; },
        \\  });
        \\  assert.equal(h.backend, "webgpu");
        \\  assert.equal(h.disposed, false);
        \\  assert.equal(activeRO, 1, `cycle ${i}: 1 active ResizeObserver`);
        \\  assert.ok(countMap(cv._ls) >= 6, `cycle ${i}: pointer/key listeners attached`);
        \\  assert.ok(activeRafs.size >= 1, `cycle ${i}: watchTables rAF active`);
        \\  const unsub = h.onHover(() => {});
        \\  h.resize(500, 200);
        \\  h.setTheme(i % 2 === 0);
        \\  h.setPalette({ primary: "#4f46e5" });
        \\  h.render();
        \\  unsub();
        \\  h.dispose();
        \\  // Idempotent double-dispose must be a safe no-op
        \\  h.dispose();
        \\  assert.equal(h.disposed, true);
        \\  assert.equal(h.render(), 0);
        \\  h.resize(800, 400);
        \\  assert.equal(activeRO, 0, `cycle ${i}: 0 lingering ResizeObservers`);
        \\  assert.equal(countMap(cv._ls), 0, `cycle ${i}: 0 lingering canvas listeners`);
        \\  assert.equal(countMap(globalListeners), 0, `cycle ${i}: 0 lingering global listeners`);
        \\  assert.equal(activeRafs.size, 0, `cycle ${i}: 0 lingering rAFs`);
        \\  assert.equal(liveBuffers, 0, `cycle ${i}: 0 live GPUBuffers`);
        \\}
        \\assert.equal(unconfigured, 100);
        \\assert.ok(createdBuffers >= 300 && createdBuffers === destroyedBuffers);
        \\
        \\// Device lost after 100 disposed mounts fires 0 stale callbacks, and DOES fire on an active mount
        \\let liveLostCalls = 0;
        \\const liveCv = mkCanvas(999);
        \\const liveHandle = await mountHullGpu(liveCv, { wgsl: "/* wgsl */", onDeviceLost: () => { liveLostCalls++; } });
        \\triggerDeviceLost();
        \\await new Promise(r => setTimeout(r, 10));
        \\assert.equal(staleLostCalls, 0, "disposed mounts never fire onDeviceLost");
        \\assert.equal(liveLostCalls, 1, "active mount fires onDeviceLost");
        \\liveHandle.dispose();
        \\assert.equal(activeRO, 0);
        \\assert.equal(liveBuffers, 0);
        \\assert.equal(countMap(liveCv._ls), 0);
        \\assert.equal(countMap(globalListeners), 0);
        \\
        \\// createHullHost Solid 2 / React StrictMode race: synchronous dispose BEFORE mount resolves
        \\const raceCv = mkCanvas(1000);
        \\const host = createHullHost(raceCv, { wgsl: "/* wgsl */", watchTables: true });
        \\host.dispose();
        \\host.dispose();
        \\const resolved = await host.ready;
        \\assert.equal(resolved, null);
        \\assert.equal(host.disposed, true);
        \\assert.equal(activeRO, 0);
        \\assert.equal(liveBuffers, 0);
        \\assert.equal(activeRafs.size, 0);
        \\assert.equal(countMap(raceCv._ls), 0);
        \\assert.equal(countMap(globalListeners), 0);
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}

test "100-cycle MediaQuad mountHullGpu/dispose closes every VideoFrame and cancels every rAF" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  bg: #0b0f19, primary: #38bdf8, accent: #22d3ee, border: #1e293b
        \\  dark { bg: #0b0f19, primary: #38bdf8, accent: #22d3ee, border: #1e293b }
        \\}
        \\hull Feeds[4] { glow: [4]u8, dim: [4]u8 }
        \\view Wall(f: Feeds) uses Ui {
        \\  @canvas Canvas(label: "Wall", role: Img, width: 640px, height: 360px, bg: Ui.bg) {
        \\    MediaQuad(table: Feeds, glow: f.glow, dim: f.dim, border: Ui.border)
        \\  }
        \\}
    ;
    var bundle = try compileSrc(gpa, src);
    defer bundle.deinit(gpa);
    try tutil.checkJsSyntax(bundle.js);
    try std.testing.expect(!containsStandaloneWord(bundle.dts, "any"));
    try std.testing.expect(bundle.js.len + bundle.wgsl.len < 16 * 1024);

    const harness =
        \\
        \\import assert from "node:assert/strict";
        \\let activeRO = 0, nextRaf = 1, openFrames = 0;
        \\const activeRafs = new Map(), globalListeners = new Map();
        \\const addM = (m, k, f) => { if (!m.has(k)) m.set(k, new Set()); m.get(k).add(f); };
        \\const delM = (m, k, f) => { const s = m.get(k); if (s) { s.delete(f); if (!s.size) m.delete(k); } };
        \\const cntM = (m) => { let n = 0; for (const s of m.values()) n += s.size; return n; };
        \\globalThis.addEventListener = (t, f) => addM(globalListeners, t, f);
        \\globalThis.removeEventListener = (t, f) => delM(globalListeners, t, f);
        \\globalThis.requestAnimationFrame = (cb) => { const id = nextRaf++; activeRafs.set(id, cb); return id; };
        \\globalThis.cancelAnimationFrame = (id) => { activeRafs.delete(id); };
        \\globalThis.ResizeObserver = class {
        \\  constructor() { this.live = true; activeRO++; }
        \\  observe() {}
        \\  disconnect() { if (this.live) { this.live = false; activeRO--; } }
        \\};
        \\const mkFrame = () => {
        \\  openFrames++;
        \\  let closed = false;
        \\  return { displayWidth: 320, displayHeight: 180, close() { if (!closed) { closed = true; openFrames--; } } };
        \\};
        \\for (let i = 0; i < 100; i++) {
        \\  const cv = {
        \\    offsetParent: {}, clientWidth: 640, clientHeight: 360, width: 640, height: 360,
        \\    getBoundingClientRect: () => ({ left: 0, top: 0, width: 640, height: 360 }),
        \\    getContext: () => null, addEventListener() {}, removeEventListener() {},
        \\  };
        \\  const h = await mountHullGpu(cv, { wgsl: "", external: true, autoPlay: true, tileCount: 4 });
        \\  h.api.pushExternalFrames([mkFrame(), mkFrame(), mkFrame(), mkFrame()]);
        \\  assert.equal(openFrames, 4);
        \\  assert.equal(activeRafs.size, 1);
        \\  h.dispose();
        \\  h.dispose();
        \\  assert.equal(openFrames, 0, `cycle ${i}: all VideoFrames closed on dispose`);
        \\  assert.equal(activeRafs.size, 0, `cycle ${i}: media rAF cancelled on dispose`);
        \\  assert.equal(activeRO, 0);
        \\  assert.equal(cntM(globalListeners), 0);
        \\}
        \\
    ;
    const combined = try std.mem.concat(gpa, u8, &.{ bundle.js, harness });
    defer gpa.free(combined);
    try tutil.runNodeModule(&.{ "node", "--input-type=module" }, combined);
}
