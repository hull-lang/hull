//! Zero-Copy WebAssembly SIMD128 Integration & Parity Tests (`tests_wasm.zig`).
//! Verifies tree-shaking on small tables (`cap < 16384`), `WebAssembly.Memory` zero-copy
//! slab backing on large tables (`cap >= 16384`), and bit-exact live Node V8 parity for
//! `simd_count_zero_u8` and `simd_filter_u16_le` against scalar JS reference implementations.

const std = @import("std");
const syntax = @import("hull_syntax");
const web = @import("root.zig");
const hot = @import("tests_hotpath.zig");

test "small tables (< 16384) and counter.hull emit ZERO Wasm SIMD bytes (100% tree-shaken)" {
    const gpa = std.testing.allocator;

    const counter_src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/counter.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(counter_src);
    var counter_unit = try syntax.parseUnit(gpa, counter_src);
    defer counter_unit.deinit(gpa);
    var counter_bundle = try web.emitWebBundle(gpa, counter_src, &counter_unit);
    defer counter_bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, counter_bundle.js, "_WMOD") == null);
    try std.testing.expect(std.mem.indexOf(u8, counter_bundle.js, "WebAssembly") == null);
    try std.testing.expect(std.mem.indexOf(u8, counter_bundle.js, "_simd") == null);
    try std.testing.expect(std.mem.indexOf(u8, counter_bundle.js, "_colOff") == null);

    const small_tbl_src =
        \\enum FilterMode { All Active }
        \\hull SmallTasks[16383] {
        \\  filter: FilterMode
        \\  done_flags: [16383]u8
        \\  latency_ms: [16383]u16
        \\  index active where done_flags == 0
        \\  derived active_count: u32 = count(active)
        \\}
        \\view App(t: SmallTasks) { @dom Stack(dir: Col, role: Main, label: "Small") { Text(value: t.active_count) } }
    ;
    var small_unit = try syntax.parseUnit(gpa, small_tbl_src);
    defer small_unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), small_unit.parse.diagnostics.items.len);
    var small_bundle = try web.emitWebBundleOpts(gpa, small_tbl_src, &small_unit, .{ .format = .esm });
    defer small_bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, small_bundle.js, "_WMOD") == null);
    try std.testing.expect(std.mem.indexOf(u8, small_bundle.js, "WebAssembly") == null);
    try std.testing.expect(std.mem.indexOf(u8, small_bundle.js, "_simd") == null);

    try hot.evalJsWithNode(gpa, hot.mock_dom_prelude, small_bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\assert(s._simd === undefined && s._mem === undefined, 'small table has no Wasm SIMD');
        \\const df = new Uint8Array(100); for (let i = 0; i < 100; i++) df[i] = i % 3;
        \\ingestSoA(s, { done_flags: df }, 100);
        \\assert(s.active_count[0] === 34, 'small table scalar count parity');
    );
}

test "65536-row WebAssembly.Memory zero-copy slab + simd_count_zero_u8 exact parity in Node V8" {
    const gpa = std.testing.allocator;
    const src =
        \\enum FilterMode { All Active }
        \\hull Events[65536] {
        \\  filter: FilterMode
        \\  done_flags: [65536]u8
        \\  latency_ms: [65536]u16
        \\  index active where done_flags == 0
        \\  index by_latency on (latency_ms asc)
        \\  derived active_count: u32 = count(active)
        \\}
        \\action toggle_done(e: mut Events, slot: u32) effects pure {
        \\  e.done_flags[slot] ^= 1
        \\}
        \\action set_filter(e: mut Events, mode: FilterMode) effects pure {
        \\  e.filter = mode
        \\}
        \\action sort_lat(e: mut Events) effects pure {
        \\  sort(e.by_latency)
        \\}
        \\view App(e: Events) {
        \\  @dom Stack(dir: Col, role: Main, label: "Events") {
        \\    Text(value: e.active_count)
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "const _WMOD=") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "new WebAssembly.Memory(") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "simd_count_zero_u8") != null);

    try hot.evalJsWithNode(gpa, hot.mock_dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\assert(s._mem instanceof WebAssembly.Memory, 'slab backed by WebAssembly.Memory');
        \\assert(s.buf === s._mem.buffer, 's.buf is exact zero-copy WebAssembly.Memory.buffer');
        \\assert(s.done_flags.buffer === s._mem.buffer, 'done_flags shares Wasm memory');
        \\assert(s.latency_ms.buffer === s._mem.buffer, 'latency_ms shares Wasm memory');
        \\assert(s.activeIdx.buffer === s._mem.buffer && s.activeIdx instanceof Uint32Array, 'activeIdx u32 shares Wasm memory');
        \\assert(s._simd && typeof s._simd.simd_count_zero_u8 === 'function', 'simd_count_zero_u8 exported');
        \\assert(typeof s._simd.simd_filter_u16_le === 'function', 'simd_filter_u16_le exported');
        \\assert(s._colOff.done_flags === s.done_flags.byteOffset, '_colOff.done_flags exact');
        \\assert(s._colOff.latency_ms === s.latency_ms.byteOffset, '_colOff.latency_ms exact');
        \\assert(s._colOff.activeIdx === s.activeIdx.byteOffset, '_colOff.activeIdx exact');
        \\
        \\const N = 65536;
        \\const done = new Uint8Array(N), lat = new Uint16Array(N);
        \\let x = 0x13579BDF >>> 0, refZero = 0;
        \\for (let i = 0; i < N; i++) {
        \\  x ^= (x << 13) >>> 0; x ^= x >>> 17; x ^= (x << 5) >>> 0;
        \\  const v = (x % 5) === 0 ? 0 : ((x & 0xFF) || 1);
        \\  done[i] = v;
        \\  if (v === 0) refZero++;
        \\  lat[i] = x & 0xFFFF;
        \\}
        \\assert(ingestSoA(s, { done_flags: done, latency_ms: lat }, N) === N, 'ingest 65536');
        \\assert(s.active_count[0] === refZero, `derived active_count ${s.active_count[0]} === ${refZero}`);
        \\assert(s._simd.simd_count_zero_u8(s._colOff.done_flags, N) === refZero, 'direct simd_count_zero_u8 parity');
        \\
        \\// Toggle rows and verify SIMD syncDerived updates active_count bit-exactly
        \\const wasZero0 = s.done_flags[0] === 0;
        \\dispatch(0, 0);
        \\const expAfterToggle = wasZero0 ? refZero - 1 : (s.done_flags[0] === 0 ? refZero + 1 : refZero);
        \\assert(s.active_count[0] === expAfterToggle, 'post-toggle active_count parity');
        \\dispatch(0, 0);
        \\assert(s.active_count[0] === refZero, 'restore toggle active_count parity');
        \\
        \\// Switch to Active filter (identity order) and verify exact index list
        \\dispatch(1, 1);
        \\assert(s.meta[7] === refZero, 'active filter count exact');
        \\let k = 0;
        \\for (let i = 0; i < N; i++) if (s.done_flags[i] === 0) {
        \\  assert(s.activeIdx[k] === i, `activeIdx[${k}] mismatch`);
        \\  k++;
        \\}
        \\assert(k === refZero, 'checked all activeIdx entries');
        \\
        \\// Sort by latency -> _ordId=0 -> activeIdx preserves sorted order
        \\dispatch(2, null);
        \\assert(s._ordId === 0 && s.meta[7] === refZero, 'post-sort active count exact');
        \\for (let i = 1; i < refZero; i++) {
        \\  const a = s.activeIdx[i - 1], b = s.activeIdx[i];
        \\  assert(s.done_flags[a] === 0 && s.done_flags[b] === 0 && s.latency_ms[a] <= s.latency_ms[b], 'post-sort active order');
        \\}
        \\
        \\// HMR snapshot export/restore on WebAssembly.Memory-backed slab
        \\const snap = hmr.exportSlab();
        \\s.done_flags.fill(1);
        \\assert(hmr.restoreSlab(snap) === true, 'restoreSlab succeeds on Wasm memory slab');
        \\assert(s._simd.simd_count_zero_u8(s._colOff.done_flags, N) === refZero, 'post-restore Wasm memory intact');
        \\
        \\// Verify exact JS fallback when _simd is unavailable
        \\dispatch(1, 0);
        \\const savedSimd = s._simd;
        \\s._simd = null;
        \\s.meta[7] = 0; s.active_count[0] = 0;
        \\syncDerived(s, DIRTY_COUNTS);
        \\assert(s.active_count[0] === refZero, 'JS fallback exact parity');
        \\s._simd = savedSimd;
    );
}

test "65536-row simd_filter_u16_le predicate + dynamic threshold + post-sort parity in Node V8" {
    const gpa = std.testing.allocator;
    const src =
        \\enum FilterMode { All Fast }
        \\hull Metrics[65536] {
        \\  filter: FilterMode
        \\  max_lat: u16
        \\  latency_ms: [65536]u16
        \\  index fast where latency_ms <= max_lat
        \\  index by_latency on (latency_ms asc)
        \\  derived fast_count: u32 = count(fast)
        \\}
        \\action set_max_lat(m: mut Metrics, v: u16) effects pure {
        \\  m.max_lat = v
        \\}
        \\action set_filter(m: mut Metrics, mode: FilterMode) effects pure {
        \\  m.filter = mode
        \\}
        \\action sort_lat(m: mut Metrics) effects pure {
        \\  sort(m.by_latency)
        \\}
        \\view App(m: Metrics) {
        \\  @dom Stack(dir: Col, role: Main, label: "Metrics") {
        \\    Text(value: m.fast_count)
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "simd_filter_u16_le") != null);

    try hot.evalJsWithNode(gpa, hot.mock_dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\assert(s._mem instanceof WebAssembly.Memory && s._simd, 'Wasm SIMD active');
        \\const N = 65536;
        \\const lat = new Uint16Array(N);
        \\let x = 0xCAFEBABE >>> 0;
        \\for (let i = 0; i < N; i++) {
        \\  x ^= (x << 13) >>> 0; x ^= x >>> 17; x ^= (x << 5) >>> 0;
        \\  lat[i] = x & 0xFFFF;
        \\}
        \\lat[0] = 0; lat[1] = 32767; lat[2] = 32768; lat[N - 1] = 65535;
        \\ingestSoA(s, { latency_ms: lat }, N);
        \\
        \\// Verify exact parity across unsigned u16 boundary thresholds in identity order
        \\for (const thresh of [0, 120, 32767, 32768, 50000, 65535]) {
        \\  dispatch(1, 1); // FilterMode.Fast
        \\  dispatch(0, thresh); // set_max_lat
        \\  let refCount = 0;
        \\  for (let i = 0; i < N; i++) {
        \\    if (lat[i] <= thresh) {
        \\      assert(s.activeIdx[refCount] === i, `thresh=${thresh} idx mismatch at ${refCount}`);
        \\      refCount++;
        \\    }
        \\  }
        \\  assert(s.meta[7] === refCount && s.fast_count[0] === refCount, `thresh=${thresh} count mismatch`);
        \\  const direct = s._simd.simd_filter_u16_le(s._colOff.latency_ms, N, thresh, s._colOff.activeIdx);
        \\  assert(direct === refCount, `direct simd_filter_u16_le mismatch at ${thresh}`);
        \\}
        \\
        \\// Sort by latency -> _ordId=0 -> filter falls back to t.order scan preserving sorted order
        \\dispatch(2, null); // sort_lat
        \\dispatch(0, 1000); // set_max_lat(1000)
        \\let refSorted = 0;
        \\for (let i = 0; i < N; i++) {
        \\  const sl = s.order[i];
        \\  if (lat[sl] <= 1000) {
        \\    assert(s.activeIdx[refSorted] === sl, `post-sort activeIdx mismatch at ${refSorted}`);
        \\    refSorted++;
        \\  }
        \\}
        \\assert(s.fast_count[0] === refSorted && s.meta[7] === refSorted, 'post-sort u16 filter count exact');
        \\
        \\// Verify JS fallback when _simd === null
        \\const savedSimd = s._simd;
        \\s._simd = null;
        \\dispatch(1, 0);
        \\dispatch(0, 500);
        \\let ref500 = 0; for (let i = 0; i < N; i++) if (lat[i] <= 500) ref500++;
        \\assert(s.fast_count[0] === ref500, 'u16 JS fallback count parity');
        \\s._simd = savedSimd;
    );
}
