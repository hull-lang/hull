//! M26 Spatial Hash / AOI Culling & Directional Cone Grid Tests (`tests_spatial.zig`).
//! Verifies tree-shaking (0 bytes for non-spatial tables), 100% exactness vs brute-force O(N)
//! references for `queryRadius` & `queryCone`, `packAoiDelta` -> `applyDelta` wire compatibility
//! & 5-10x bandwidth savings, and Node V8 microbenchmark latencies.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `slab_ir`, and `root`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const root = @import("root.zig");

const counter_source =
    \\hull Counter[1] {
    \\  value: u32
    \\}
;

const partial_x_source =
    \\hull OneAxis[16] {
    \\  x: [16]f32
    \\  speed: [16]u16
    \\}
;

const fleet_256_source =
    \\hull Ships[256, ring] {
    \\  x: [256]f32
    \\  y: [256]f32
    \\  heading: [256]u16
    \\  heel: [256]i16
    \\  speed: [256]u16
    \\  rudder: [256]i8
    \\  sail_trim: [256]u8
    \\}
;

test "tree-shaking: non-spatial Counter[1] and single-axis tables emit 0 bytes of spatial grid" {
    const gpa = std.testing.allocator;

    for ([_][]const u8{ counter_source, partial_x_source }) |src| {
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

        var ir = try ir_mod.lower(gpa, src, &unit);
        defer ir.deinit(gpa);
        try std.testing.expect(!root.hasSpatialTables(&ir));

        var bundle = try root.emitSimModule(gpa, &ir, .{});
        defer bundle.deinit(gpa);

        for ([_][]const u8{
            "createSpatialGrid",
            "packAoiDelta",
            "queryCone",
            "queryRadius",
            "_DEFAULT_SPATIAL_CAP",
        }) |absent| {
            try std.testing.expect(std.mem.indexOf(u8, bundle.js, absent) == null);
        }

        try root.runNodeModule(&.{ "node", "--input-type=module", "--check" }, bundle.js);
    }
}

test "spatial table Ships[256, ring] emits valid ES module with spatial grid and zero DOM/GPU refs" {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, fleet_256_source);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var ir = try ir_mod.lower(gpa, fleet_256_source, &unit);
    defer ir.deinit(gpa);
    try std.testing.expect(root.hasSpatialTables(&ir));

    var bundle = try root.emitSimModule(gpa, &ir, .{});
    defer bundle.deinit(gpa);

    try std.testing.expectEqual(@as(u32, 16), bundle.primary_slot_bytes);
    for ([_][]const u8{ "createSpatialGrid", "rebuild", "queryRadius", "packAoiDelta", "queryCone" }) |present| {
        try std.testing.expect(std.mem.indexOf(u8, bundle.js, present) != null);
    }
    for ([_][]const u8{ "document", "window", "querySelector", "createElement", "GPUDevice", "requestAnimationFrame" }) |forbidden| {
        try std.testing.expect(std.mem.indexOf(u8, bundle.js, forbidden) == null);
    }

    try root.runNodeModule(&.{ "node", "--input-type=module", "--check" }, bundle.js);
}

test "live Node V8: 256-ship queryRadius, queryCone, packAoiDelta 5-10x savings, and <100us microbenchmark" {
    const gpa = std.testing.allocator;
    var bundle = try root.emitFromSource(gpa, fleet_256_source, .{});
    defer bundle.deinit(gpa);

    const harness = try std.fmt.allocPrint(
        gpa,
        \\{s}
        \\const assert = (c, m) => {{ if (!c) throw new Error('SPATIAL ASSERT: ' + m); }};
        \\
        \\// Deterministic xorshift32 PRNG
        \\let _rng = 0x13579bdf >>> 0;
        \\function nextF() {{
        \\  let x = _rng;
        \\  x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
        \\  _rng = x >>> 0;
        \\  return (_rng & 0xffffff) / 0x1000000;
        \\}}
        \\
        \\// 1. Seed 256 ships across a 2000x2000 world (including a few out-of-bounds clamped ships)
        \\const sim = createSim();
        \\const sh = sim.Ships;
        \\assert(SLOT_BYTES === 16, 'Ships record must be 16B');
        \\for (let i = 0; i < 256; i++) {{
        \\  const sl = sh.allocSlot();
        \\  if (i === 0) {{ sh.x[sl] = -45.5; sh.y[sl] = -12.25; }}
        \\  else if (i === 1) {{ sh.x[sl] = 2050.0; sh.y[sl] = 2080.0; }}
        \\  else {{ sh.x[sl] = Math.fround(nextF() * 2000); sh.y[sl] = Math.fround(nextF() * 2000); }}
        \\  sh.heading[sl] = (i * 257) & 0xffff;
        \\  sh.heel[sl] = ((i % 11) - 5) * 180;
        \\  sh.speed[sl] = 300 + i * 7;
        \\  sh.rudder[sl] = ((i % 9) - 4) * 5;
        \\  sh.sail_trim[sl] = 20 + (i % 75);
        \\}}
        \\
        \\const grid = createSpatialGrid({{ minX: 0, minY: 0, worldWidth: 2000, worldHeight: 2000, cellSize: 100, capacity: 256 }});
        \\assert(grid.cellHead instanceof Int32Array && grid.cellHead.length === 400, 'flat Int32Array cellHead');
        \\assert(grid.nextSlot instanceof Int32Array && grid.nextSlot.length === 256, 'flat Int32Array nextSlot');
        \\assert(grid.rebuild(sh.x, sh.y, 256) === 256, 'rebuild indexes 256 ships');
        \\
        \\// 2. queryRadius vs brute-force O(N) across 20 random observer queries + edge cases
        \\const outSlots = new Uint16Array(256);
        \\function sortedArr(ta, len) {{ return Array.from(ta.subarray(0, len)).sort((a, b) => a - b); }}
        \\function eqArr(a, b) {{ if (a.length !== b.length) return false; for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false; return true; }}
        \\
        \\const observers = [
        \\  [-40, -10, 60],       // near out-of-bounds ship 0
        \\  [2040, 2070, 50],     // near out-of-bounds ship 1
        \\  [1000, 1000, 0],      // zero radius
        \\];
        \\for (let q = 0; q < 20; q++) observers.push([nextF() * 2000, nextF() * 2000, 80 + nextF() * 420]);
        \\for (let q = 0; q < observers.length; q++) {{
        \\  const [cx, cy, r] = observers[q];
        \\  const gotN = grid.queryRadius(sh.x, sh.y, cx, cy, r, outSlots);
        \\  const got = sortedArr(outSlots, gotN);
        \\  const ref = [];
        \\  const r2 = r * r;
        \\  for (let i = 0; i < 256; i++) {{
        \\    const dx = sh.x[i] - cx, dy = sh.y[i] - cy;
        \\    if (dx * dx + dy * dy <= r2) ref.push(i);
        \\  }}
        \\  assert(eqArr(got, ref), `queryRadius mismatch on query ${{q}}: got ${{got.length}} vs ref ${{ref.length}}`);
        \\}}
        \\assert(grid.queryRadius(sh.x, sh.y, 500, 500, -10, outSlots) === 0, 'negative radius returns 0');
        \\
        \\// 3. queryCone vs exact dot-product cone reference (downwind wind-shadow + reflex cones)
        \\const coneAnglesDeg = [15, 22.5, 35, 60, 90, 135, 180];
        \\for (let q = 0; q < 24; q++) {{
        \\  const caster = (q * 11) & 255;
        \\  const ox = sh.x[caster], oy = sh.y[caster];
        \\  const ang = nextF() * Math.PI * 2;
        \\  const scale = 0.5 + nextF() * 3.0; // non-unit direction vector test
        \\  const dirX = Math.cos(ang) * scale, dirY = Math.sin(ang) * scale;
        \\  const range = 120 + nextF() * 500;
        \\  const halfDeg = coneAnglesDeg[q % coneAnglesDeg.length];
        \\  const halfCos = Math.cos((halfDeg * Math.PI) / 180);
        \\
        \\  const gotN = grid.queryCone(sh.x, sh.y, ox, oy, dirX, dirY, range, halfCos, outSlots);
        \\  const got = sortedArr(outSlots, gotN);
        \\  assert(!got.includes(caster), 'caster at exact origin must not self-shadow');
        \\
        \\  const len = Math.hypot(dirX, dirY);
        \\  const ux = dirX / len, uy = dirY / len;
        \\  const ref = [];
        \\  for (let i = 0; i < 256; i++) {{
        \\    const dx = sh.x[i] - ox, dy = sh.y[i] - oy;
        \\    const d = Math.hypot(dx, dy);
        \\    if (d > 0 && d <= range) {{
        \\      const cosA = (dx * ux + dy * uy) / d;
        \\      if (cosA >= halfCos) ref.push(i);
        \\    }}
        \\  }}
        \\  assert(eqArr(got, ref), `queryCone mismatch on query ${{q}} (halfDeg=${{halfDeg}}): got=[${{got}}] ref=[${{ref}}]`);
        \\}}
        \\
        \\// 4. packAoiDelta bandwidth reduction (5-10x) + exact applyDelta peer convergence
        \\markAllDirty(sh, 256);
        \\const fullBuf = new Uint8Array(CODECS.Ships.MAX_FRAME_BYTES);
        \\const fullFrame = packDirtyDelta(sh, fullBuf, 77, false);
        \\assert(fullFrame.byteLength === 6 + 256 * 18, 'full 256-ship delta = 4614B');
        \\
        \\// Observer at world center with AOI radius 380 (~11% of 2000x2000 area -> ~8-9x reduction)
        \\const aoiCx = 1000, aoiCy = 1000, aoiR = 380;
        \\const aoiBuf = new Uint8Array(CODECS.Ships.MAX_FRAME_BYTES);
        \\const aoiFrame = grid.packAoiDelta(sh, sh.x, sh.y, aoiCx, aoiCy, aoiR, aoiBuf, 77);
        \\const expectedAoiN = grid.queryRadius(sh.x, sh.y, aoiCx, aoiCy, aoiR, outSlots);
        \\const expectedSet = new Set(outSlots.subarray(0, expectedAoiN));
        \\assert(expectedAoiN > 0 && expectedAoiN < 60, `expected bounded AOI count, got ${{expectedAoiN}}`);
        \\assert(deltaTick(aoiFrame) === 77 && deltaCount(aoiFrame) === expectedAoiN, 'AOI delta header matches');
        \\assert(aoiFrame.byteLength === 6 + expectedAoiN * 18, 'AOI delta exact byte size');
        \\const bwRatio = fullFrame.byteLength / aoiFrame.byteLength;
        \\assert(bwRatio >= 5.0, `expected >= 5x bandwidth reduction, got ${{bwRatio.toFixed(2)}}x`);
        \\
        \\// Verify peer slab decodes AOI delta identically and leaves out-of-AOI slots untouched
        \\const peer = createSim();
        \\const applied = applyDelta(peer.Ships, aoiFrame);
        \\assert(applied === expectedAoiN && peer.Ships.lastDeltaTick === 77, 'applyDelta decoded AOI count & tick');
        \\for (let i = 0; i < 256; i++) {{
        \\  if (expectedSet.has(i)) {{
        \\    assert(peer.Ships.x[i] === sh.x[i] && peer.Ships.y[i] === sh.y[i], `slot ${{i}} x/y match`);
        \\    assert(peer.Ships.heading[i] === sh.heading[i] && peer.Ships.heel[i] === sh.heel[i], `slot ${{i}} hdg/heel match`);
        \\    assert(peer.Ships.speed[i] === sh.speed[i] && peer.Ships.rudder[i] === sh.rudder[i] && peer.Ships.sail_trim[i] === sh.sail_trim[i], `slot ${{i}} spd/rud/trim match`);
        \\  }} else {{
        \\    assert(peer.Ships.speed[i] === 0 && peer.Ships.sail_trim[i] === 0, `out-of-AOI slot ${{i}} untouched`);
        \\  }}
        \\}}
        \\
        \\// Verify only DIRTY slots within AOI are packed (clean slots skipped)
        \\clearDirty(sh);
        \\const firstInAoi = outSlots[0];
        \\markDirty(sh, firstInAoi);
        \\const oneDirtyAoi = grid.packAoiDelta(sh, sh.x, sh.y, aoiCx, aoiCy, aoiR, aoiBuf, 78, true);
        \\assert(deltaCount(oneDirtyAoi) === 1 && oneDirtyAoi.byteLength === 24, '1 dirty in AOI -> 6+18=24B');
        \\const afterClear = grid.packAoiDelta(sh, sh.x, sh.y, aoiCx, aoiCy, aoiR, aoiBuf, 79);
        \\assert(deltaCount(afterClear) === 0 && afterClear.byteLength === 6, 'clear=true cleared packed dirty bit');
        \\
        \\// 5. Microbenchmark: rebuild(256) + queryRadius + queryCone << 100 us
        \\const halfCos15 = Math.cos((15 * Math.PI) / 180);
        \\for (let w = 0; w < 500; w++) {{
        \\  grid.rebuild(sh.x, sh.y, 256);
        \\  grid.queryRadius(sh.x, sh.y, 1000, 1000, 380, outSlots);
        \\  grid.queryCone(sh.x, sh.y, 1000, 1000, 0.7071, 0.7071, 300, halfCos15, outSlots);
        \\}}
        \\const ITERS = 2000;
        \\const t0 = process.hrtime.bigint();
        \\let sink = 0;
        \\for (let i = 0; i < ITERS; i++) sink += grid.rebuild(sh.x, sh.y, 256);
        \\const t1 = process.hrtime.bigint();
        \\for (let i = 0; i < ITERS; i++) sink += grid.queryRadius(sh.x, sh.y, 1000, 1000, 380, outSlots);
        \\const t2 = process.hrtime.bigint();
        \\for (let i = 0; i < ITERS; i++) sink += grid.queryCone(sh.x, sh.y, 1000, 1000, 0.7071, 0.7071, 300, halfCos15, outSlots);
        \\const t3 = process.hrtime.bigint();
        \\assert(sink > 0, 'prevent DCE');
        \\const rebuildUs = Number(t1 - t0) / (ITERS * 1000);
        \\const radiusUs = Number(t2 - t1) / (ITERS * 1000);
        \\const coneUs = Number(t3 - t2) / (ITERS * 1000);
        \\const totalUs = rebuildUs + radiusUs + coneUs;
        \\assert(totalUs < 100, `combined latency ${{totalUs.toFixed(2)}}us exceeded 100us budget`);
        \\
        \\// Also verify 4,096-entity rebuild scaling (< 150 us)
        \\const x4k = new Float32Array(4096), y4k = new Float32Array(4096);
        \\for (let i = 0; i < 4096; i++) {{ x4k[i] = nextF() * 4000; y4k[i] = nextF() * 4000; }}
        \\const grid4k = createSpatialGrid({{ minX: 0, minY: 0, worldWidth: 4000, worldHeight: 4000, cellSize: 100, capacity: 4096 }});
        \\for (let w = 0; w < 200; w++) grid4k.rebuild(x4k, y4k, 4096);
        \\const t4 = process.hrtime.bigint();
        \\for (let i = 0; i < 500; i++) grid4k.rebuild(x4k, y4k, 4096);
        \\const t5 = process.hrtime.bigint();
        \\const rebuild4kUs = Number(t5 - t4) / (500 * 1000);
        \\assert(rebuild4kUs < 150, `rebuild(4096) ${{rebuild4kUs.toFixed(2)}}us exceeded 150us budget`);
        \\assert(rebuildUs < 15, `rebuild(256) ${{rebuildUs.toFixed(2)}}us exceeded 15us budget`);
        \\
    ,
        .{bundle.js},
    );
    defer gpa.free(harness);

    try root.runNodeModule(&.{ "node", "--input-type=module" }, harness);
}
