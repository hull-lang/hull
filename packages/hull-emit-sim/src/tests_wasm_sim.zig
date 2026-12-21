//! M32 Zero-Copy Wasm SIMD128 Simulation Tests (`tests_wasm_sim.zig`).
//! Verifies 100% tree-shaking (0 bytes on small/non-spatial tables), zero-copy `WebAssembly.Memory`
//! slab backing on large spatial tables (`cap >= 4096`), bit-exact `Uint32Array` parity for
//! `integratePosSimd` (< 100 us @ 65,536 entities), and 100% exact `queryRadiusSimd` vs brute-force JS.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `slab_ir`, and `root`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const root = @import("root.zig");

const ships_64_source =
    \\hull Ships[64, ring] {
    \\  x: [64]f32
    \\  y: [64]f32
    \\  heading: [64]u16
    \\  heel: [64]i16
    \\  speed: [64]u16
    \\  rudder: [64]i8
    \\  sail_trim: [64]u8
    \\}
    \\machine SailingPhase {
    \\  initial: Moored
    \\  state Moored { on CAST_OFF -> Underway }
    \\  state Underway { on TACK -> Tacking, on ANCHOR -> Moored }
    \\  state Tacking { on COMPLETE_TACK -> Underway, on ANCHOR -> Moored }
    \\}
;

const big_non_spatial_source =
    \\hull Telemetry[8192, ring] {
    \\  latency: [8192]u16
    \\  status: [8192]u8
    \\}
;

const fleet_65536_source =
    \\hull Fleet[65536, ring] {
    \\  x: [65536]f32
    \\  y: [65536]f32
    \\  vx: [65536]f32
    \\  vy: [65536]f32
    \\}
;

test "tree-shaking: Ships[64, ring] and non-spatial Telemetry[8192] emit 0 bytes of Wasm SIMD128" {
    const gpa = std.testing.allocator;
    for ([_][]const u8{ ships_64_source, big_non_spatial_source }) |src| {
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
        var ir = try ir_mod.lower(gpa, src, &unit);
        defer ir.deinit(gpa);
        try std.testing.expect(!root.hasLargeSpatialTable(&ir));
        var bundle = try root.emitSimModule(gpa, &ir, .{});
        defer bundle.deinit(gpa);
        if (std.mem.eql(u8, src, ships_64_source)) {
            try std.testing.expectEqual(@as(usize, 20721), bundle.js.len);
        }
        for ([_][]const u8{
            "_SWMOD", "_mkSimSimd", "WebAssembly", "integratePosSimd", "queryRadiusSimd", "_simdOut", "_colOff",
        }) |absent| {
            try std.testing.expect(std.mem.indexOf(u8, bundle.js, absent) == null);
        }
        try root.runNodeModule(&.{ "node", "--input-type=module", "--check" }, bundle.js);
    }
}

test "Fleet[65536, ring] emits valid zero-DOM ES module with inline Wasm SIMD128 bridge" {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, fleet_65536_source);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var ir = try ir_mod.lower(gpa, fleet_65536_source, &unit);
    defer ir.deinit(gpa);
    try std.testing.expect(root.hasLargeSpatialTable(&ir));

    var bundle = try root.emitSimModule(gpa, &ir, .{ .history_slots = 2 });
    defer bundle.deinit(gpa);

    try std.testing.expectEqual(@as(u32, 16), bundle.primary_slot_bytes);
    for ([_][]const u8{
        "_SWMOD",
        "_mkSimSimd",
        "WebAssembly.Memory",
        "integratePosSimd",
        "queryRadiusSimd",
        "simd_integrate_pos_f32",
        "simd_radius_mask_f32",
        "_colOff",
    }) |present| {
        try std.testing.expect(std.mem.indexOf(u8, bundle.js, present) != null);
    }
    for ([_][]const u8{
        "document", "window", "querySelector", "createElement", "GPUDevice", "requestAnimationFrame",
    }) |forbidden| {
        try std.testing.expect(std.mem.indexOf(u8, bundle.js, forbidden) == null);
    }

    try root.runNodeModule(&.{ "node", "--input-type=module", "--check" }, bundle.js);
}

test "live Node V8: 65,536-entity Fleet integratePosSimd bit-exact (<100us) and queryRadiusSimd parity" {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, fleet_65536_source);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, fleet_65536_source, &unit);
    defer ir.deinit(gpa);
    const tbl = ir.findTable("Fleet").?;

    var bundle = try root.emitSimModule(gpa, &ir, .{ .history_slots = 2 });
    defer bundle.deinit(gpa);

    const x_off = tbl.findColumn("x").?.byte_offset;
    const y_off = tbl.findColumn("y").?.byte_offset;
    const vx_off = tbl.findColumn("vx").?.byte_offset;
    const vy_off = tbl.findColumn("vy").?.byte_offset;

    const harness = try std.fmt.allocPrint(
        gpa,
        \\{s}
        \\const assert = (c, m) => {{ if (!c) throw new Error('WASM SIM ASSERT: ' + m); }};
        \\
        \\const N = 65536;
        \\const sim = createSim();
        \\const fl = sim.Fleet;
        \\
        \\// 1. Zero-copy WebAssembly.Memory backing + exact slab_ir offsets
        \\assert(fl._mem instanceof WebAssembly.Memory, 'Fleet slab backed by WebAssembly.Memory');
        \\assert(fl.buf === fl._mem.buffer, 'zero-copy shared ArrayBuffer');
        \\assert(fl.x.buffer === fl._mem.buffer && fl.y.buffer === fl._mem.buffer, 'x/y share Wasm memory');
        \\assert(fl.vx.buffer === fl._mem.buffer && fl.vy.buffer === fl._mem.buffer, 'vx/vy share Wasm memory');
        \\assert(fl._simd && typeof fl._simd.simd_integrate_pos_f32 === 'function', 'SIMD integrate kernel exported');
        \\assert(typeof fl._simd.simd_radius_mask_f32 === 'function', 'SIMD radius kernel exported');
        \\assert(fl._colOff.x === {d} && fl._colOff.y === {d}, 'exact x/y byte offsets');
        \\assert(fl._colOff.vx === {d} && fl._colOff.vy === {d}, 'exact vx/vy byte offsets');
        \\
        \\// 2. Seed 65,536 entities deterministically across [0, 1000]x[0, 1000]
        \\let rng = 0x9e3779b9 >>> 0;
        \\function nextU32() {{
        \\  let x = rng; x ^= x << 13; x ^= x >>> 17; x ^= x << 5;
        \\  rng = x >>> 0; return rng;
        \\}}
        \\const refX = new Float32Array(N), refY = new Float32Array(N);
        \\for (let i = 0; i < N; i++) {{
        \\  const r1 = nextU32(), r2 = nextU32();
        \\  const px = Math.fround((r1 & 0xffff) * (1000 / 65535));
        \\  const py = Math.fround((r2 & 0xffff) * (1000 / 65535));
        \\  const dvx = Math.fround((((r1 >>> 16) % 2001) - 1000) / 16.0);
        \\  const dvy = Math.fround((((r2 >>> 16) % 2001) - 1000) / 16.0);
        \\  fl.x[i] = px; refX[i] = px;
        \\  fl.y[i] = py; refY[i] = py;
        \\  fl.vx[i] = dvx; fl.vy[i] = dvy;
        \\}}
        \\fl.count = N;
        \\
        \\// 3. Bit-exact Uint32Array parity for integratePosSimd("Fleet", 65536, 0.016666668)
        \\const dt = 0.016666668;
        \\const dtf = Math.fround(dt);
        \\assert(sim.integratePosSimd('Fleet', N, dt) === N, 'integrated 65536 entities');
        \\for (let i = 0; i < N; i++) {{
        \\  refX[i] = Math.fround(refX[i] + Math.fround(fl.vx[i] * dtf));
        \\  refY[i] = Math.fround(refY[i] + Math.fround(fl.vy[i] * dtf));
        \\}}
        \\const gotXBits = new Uint32Array(fl.x.buffer, fl.x.byteOffset, N);
        \\const gotYBits = new Uint32Array(fl.y.buffer, fl.y.byteOffset, N);
        \\const refXBits = new Uint32Array(refX.buffer);
        \\const refYBits = new Uint32Array(refY.buffer);
        \\for (let i = 0; i < N; i++) {{
        \\  if (gotXBits[i] !== refXBits[i]) throw new Error(`x bit mismatch at ${{i}}: ${{gotXBits[i]}} !== ${{refXBits[i]}}`);
        \\  if (gotYBits[i] !== refYBits[i]) throw new Error(`y bit mismatch at ${{i}}: ${{gotYBits[i]}} !== ${{refYBits[i]}}`);
        \\}}
        \\
        \\// 4. Exact 100% brute-force parity for queryRadiusSimd("Fleet", 65536, 500, 500, 120, outSlots)
        \\const outSlots = new Uint32Array(N);
        \\const gotHit = sim.queryRadiusSimd('Fleet', N, 500, 500, 120, outSlots);
        \\const refHits = [];
        \\const r2 = 120 * 120;
        \\for (let i = 0; i < N; i++) {{
        \\  const dx = Math.fround(refX[i] - 500), dy = Math.fround(refY[i] - 500);
        \\  if (Math.fround(Math.fround(dx * dx) + Math.fround(dy * dy)) <= r2) refHits.push(i);
        \\}}
        \\assert(gotHit === refHits.length && gotHit > 2000, `radius hit count mismatch: got ${{gotHit}} vs ref ${{refHits.length}}`);
        \\for (let k = 0; k < gotHit; k++) {{
        \\  if (outSlots[k] !== refHits[k]) throw new Error(`radius slot mismatch at k=${{k}}: ${{outSlots[k]}} !== ${{refHits[k]}}`);
        \\}}
        \\
        \\// Verify zero-copy _simdOut path, Uint16Array target, truncation, negative radius, and JS fallback parity
        \\const zcHit = sim.queryRadiusSimd('Fleet', N, 500, 500, 120, fl._simdOut);
        \\assert(zcHit === gotHit && fl._simdOut[0] === refHits[0] && fl._simdOut[zcHit - 1] === refHits[zcHit - 1], 'zero-copy _simdOut exact');
        \\const outU16 = new Uint16Array(16);
        \\assert(sim.queryRadiusSimd('Fleet', N, 500, 500, 120, outU16) === 16 && outU16[15] === refHits[15], 'Uint16Array truncation exact');
        \\assert(sim.queryRadiusSimd('Fleet', N, 500, 500, -5, outSlots) === 0, 'negative radius returns 0');
        \\
        \\const savedSimd = fl._simd;
        \\fl._simd = null;
        \\const fbOut = new Uint32Array(N);
        \\const fbHit = sim.queryRadiusSimd('Fleet', N, 500, 500, 120, fbOut);
        \\assert(fbHit === gotHit, 'JS fallback radius count exact');
        \\for (let k = 0; k < fbHit; k++) if (fbOut[k] !== refHits[k]) throw new Error(`fallback radius mismatch at ${{k}}`);
        \\assert(sim.integratePosSimd('Fleet', 13, dt) === 13, 'JS fallback integrate tail');
        \\fl._simd = savedSimd;
        \\
        \\// 5. Microbenchmark: 65,536-entity integratePosSimd < 100 us & queryRadiusSimd timing
        \\for (let w = 0; w < 200; w++) {{
        \\  sim.integratePosSimd('Fleet', N, dt);
        \\  sim.queryRadiusSimd('Fleet', N, 500, 500, 120, fl._simdOut);
        \\}}
        \\const ITERS = 500;
        \\const t0 = process.hrtime.bigint();
        \\for (let i = 0; i < ITERS; i++) sim.integratePosSimd('Fleet', N, dt);
        \\const t1 = process.hrtime.bigint();
        \\let sink = 0;
        \\for (let i = 0; i < ITERS; i++) sink += sim.queryRadiusSimd('Fleet', N, 500, 500, 120, outSlots);
        \\const t2 = process.hrtime.bigint();
        \\assert(sink >= 0 && sim.isFiniteState(), 'all 65536 entities remain finite');
        \\const intUs = Number(t1 - t0) / (ITERS * 1000);
        \\const radUs = Number(t2 - t1) / (ITERS * 1000);
        \\assert(intUs < 100, `integratePosSimd(65536) ${{intUs.toFixed(2)}}us exceeded 100us budget`);
        \\assert(radUs < 200, `queryRadiusSimd(65536) ${{radUs.toFixed(2)}}us exceeded 200us budget`);
        \\
    ,
        .{ bundle.js, x_off, y_off, vx_off, vy_off },
    );
    defer gpa.free(harness);

    try root.runNodeModule(&.{ "node", "--input-type=module" }, harness);
}
