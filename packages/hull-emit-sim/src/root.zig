//! Pure Layer 1 `hull-emit-sim` Headless Deterministic Simulation Emitter.
//! Compiles `slab_ir.IrModule` into a zero-DOM, zero-GPU, zero-dependency ES module (`sim.mjs`)
//! with exact `slab_ir` SoA offsets, fixed-byte quantized binary delta codecs, 1-byte machine
//! jump tables, fixed-timestep `stepFrame` accumulator, FNV-1a `stateHash`, and 64-tick rollback.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `slab_ir`, and `slab_emit_wasm` (ZERO `slab_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");

pub const codec_js = @import("codec_js.zig");
pub const sim_esm = @import("sim_esm.zig");
pub const spatial_grid_js = @import("spatial_grid_js.zig");
pub const sim_wasm_js = @import("sim_wasm_js.zig");

pub const EmitOptions = sim_esm.EmitOptions;
pub const TableCodecInfo = codec_js.TableCodecInfo;
pub const DELTA_HEADER_BYTES = codec_js.DELTA_HEADER_BYTES;
pub const hasSpatialTables = spatial_grid_js.hasSpatialTables;
pub const hasLargeSpatialTable = sim_wasm_js.hasLargeSpatialTable;

pub const SimBundle = struct {
    js: []u8,
    primary_slot_bytes: u32,
    table_count: usize,
    machine_count: usize,

    pub fn deinit(self: *SimBundle, gpa: std.mem.Allocator) void {
        gpa.free(self.js);
    }
};

pub fn emitSimModule(
    gpa: std.mem.Allocator,
    ir: *const ir_mod.IrModule,
    opts: EmitOptions,
) !SimBundle {
    for (ir.tables.items) |*tbl| {
        if (tbl.layout_kind == .aosoa4) return error.UnsupportedLayout;
    }
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, 4096);

    try sim_esm.emitSimEsm(gpa, &out, ir, opts);

    const primary_slot_bytes: u32 = if (ir.tables.items.len > 0)
        codec_js.computeSlotBytes(&ir.tables.items[0])
    else
        0;

    return .{
        .js = try out.toOwnedSlice(gpa),
        .primary_slot_bytes = primary_slot_bytes,
        .table_count = ir.tables.items.len,
        .machine_count = ir.machines.items.len,
    };
}

pub fn emitFromSource(
    gpa: std.mem.Allocator,
    source: []const u8,
    opts: EmitOptions,
) !SimBundle {
    var unit = try syntax.parseUnit(gpa, source);
    defer unit.deinit(gpa);
    if (unit.parse.diagnostics.items.len > 0) return error.ParseError;

    var ir = try ir_mod.lower(gpa, source, &unit);
    defer ir.deinit(gpa);

    return emitSimModule(gpa, &ir, opts);
}

const sailing_source =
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

pub fn runNodeModule(argv: []const []const u8, script: []const u8) !void {
    var child = try std.process.spawn(std.testing.io, .{
        .argv = argv,
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    errdefer child.kill(std.testing.io);
    if (child.stdin) |*sf| {
        var wbuf: [4096]u8 = undefined;
        var w = sf.writer(std.testing.io, &wbuf);
        try w.interface.writeAll(script);
        try w.interface.flush();
        sf.close(std.testing.io);
        child.stdin = null;
    }
    var err_buf: [4096]u8 = undefined;
    var err_len: usize = 0;
    if (child.stderr) |*ef| {
        var rbuf: [1024]u8 = undefined;
        var r = ef.reader(std.testing.io, &rbuf);
        err_len = r.interface.readSliceShort(&err_buf) catch 0;
    }
    const term = try child.wait(std.testing.io);
    if (term != .exited or term.exited != 0) {
        std.debug.print("node sim test failed: {s}\n", .{err_buf[0..err_len]});
        return error.JsRuntimeError;
    }
}

test "emitFromSource computes 16-byte packed slot width, exact IR offsets, and zero DOM/GPU references" {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, sailing_source);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var ir = try ir_mod.lower(gpa, sailing_source, &unit);
    defer ir.deinit(gpa);

    const tbl = ir.findTable("Ships").?;
    try std.testing.expectEqual(@as(u32, 16), codec_js.computeSlotBytes(tbl));
    try std.testing.expectEqual(@as(u32, 6 + 64 * 18), codec_js.computeTableCodecInfo(tbl).max_frame_bytes);

    var bundle = try emitSimModule(gpa, &ir, .{});
    defer bundle.deinit(gpa);

    try std.testing.expectEqual(@as(u32, 16), bundle.primary_slot_bytes);
    try std.testing.expectEqual(@as(usize, 1), bundle.table_count);
    try std.testing.expectEqual(@as(usize, 1), bundle.machine_count);

    // Zero DOM / GPU / browser globals
    for ([_][]const u8{
        "document", "window", "querySelector", "createElement", "GPUDevice", "requestAnimationFrame",
    }) |forbidden| {
        try std.testing.expect(std.mem.indexOf(u8, bundle.js, forbidden) == null);
    }

    // Verify exact slab_ir column offsets appear verbatim in emitted JS
    for (tbl.columns.items) |*col| {
        const expected = try std.fmt.allocPrint(gpa, "{s}: {{ offset: {d},", .{ col.name, col.byte_offset });
        defer gpa.free(expected);
        try std.testing.expect(std.mem.indexOf(u8, bundle.js, expected) != null);
    }
}

test "node --input-type=module --check validates emitted sim.mjs syntax" {
    const gpa = std.testing.allocator;
    var bundle = try emitFromSource(gpa, sailing_source, .{});
    defer bundle.deinit(gpa);

    try runNodeModule(&.{ "node", "--input-type=module", "--check" }, bundle.js);
}

test "live Node V8: 64-ship 16B binary delta codec, 200-tick lockstep, and 100ms rollback convergence" {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, sailing_source);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, sailing_source, &unit);
    defer ir.deinit(gpa);
    const tbl = ir.findTable("Ships").?;

    var bundle = try emitSimModule(gpa, &ir, .{});
    defer bundle.deinit(gpa);

    const x_off = tbl.findColumn("x").?.byte_offset;
    const y_off = tbl.findColumn("y").?.byte_offset;
    const hdg_off = tbl.findColumn("heading").?.byte_offset;
    const heel_off = tbl.findColumn("heel").?.byte_offset;
    const spd_off = tbl.findColumn("speed").?.byte_offset;
    const rud_off = tbl.findColumn("rudder").?.byte_offset;
    const trim_off = tbl.findColumn("sail_trim").?.byte_offset;

    const harness = try std.fmt.allocPrint(
        gpa,
        \\{s}
        \\const assert = (c, m) => {{ if (!c) throw new Error('SIM ASSERT: ' + m); }};
        \\
        \\// 1. Verify exact slab_ir offsets, codec widths, and zero-alloc delta frame packing
        \\const s0 = createSim();
        \\assert(SLOT_BYTES === 16 && CODECS.Ships.SLOT_BYTES === 16, '16B/entity record');
        \\assert(DELTA_HEADER_BYTES === 6, '6B delta header');
        \\assert(s0.Ships.x.byteOffset === {d}, 'x offset');
        \\assert(s0.Ships.y.byteOffset === {d}, 'y offset');
        \\assert(s0.Ships.heading.byteOffset === {d}, 'heading offset');
        \\assert(s0.Ships.heel.byteOffset === {d}, 'heel offset');
        \\assert(s0.Ships.speed.byteOffset === {d}, 'speed offset');
        \\assert(s0.Ships.rudder.byteOffset === {d}, 'rudder offset');
        \\assert(s0.Ships.sail_trim.byteOffset === {d}, 'sail_trim offset');
        \\assert(s0.machineBuf.byteLength === 1 && s0.machineBytes instanceof Uint8Array, '1B machine slab');
        \\
        \\// Machine transition jump table checks
        \\assert(s0.machineState('SailingPhase') === 'Moored', 'init Moored');
        \\assert(s0.send('SailingPhase', 'TACK') === false, 'reject invalid TACK while Moored');
        \\assert(s0.send('SailingPhase', 'CAST_OFF') === true && s0.machineState('SailingPhase') === 'Underway', 'CAST_OFF -> Underway');
        \\assert(s0.send('SailingPhase', 'TACK') === true && s0.machineState('SailingPhase') === 'Tacking', 'TACK -> Tacking');
        \\assert(s0.send('SailingPhase', 'COMPLETE_TACK') === true && s0.machineState('SailingPhase') === 'Underway', 'COMPLETE_TACK -> Underway');
        \\
        \\// Fixed-timestep stepFrame + spiral-of-death guard
        \\let cbCount = 0;
        \\const stepped1 = s0.stepFrame(50, 60, () => {{ cbCount++; }});
        \\assert(stepped1 === 3 && cbCount === 3 && s0.tick === 3, '50ms @ 60Hz -> 3 ticks');
        \\assert(s0.alpha >= 0 && s0.alpha < 1, 'alpha in [0, 1)');
        \\const clamped = s0.stepFrame(5000, 60, () => {{ cbCount++; }});
        \\assert(clamped === s0.maxSubsteps && s0.alpha >= 0 && s0.alpha < 1, 'spiral-of-death clamped');
        \\
        \\// Dense 16B/entity packSlot + sparse delta frame sizing (6B header + k*(2+16)B)
        \\function seedFleet(sim) {{
        \\  const sh = sim.Ships;
        \\  for (let i = 0; i < 64; i++) {{
        \\    const sl = sh.allocSlot();
        \\    sh.x[sl] = i * 12.5;
        \\    sh.y[sl] = (i % 8) * -6.25;
        \\    sh.heading[sl] = (i * 1024) & 0xffff;
        \\    sh.heel[sl] = ((i % 9) - 4) * 120;
        \\    sh.speed[sl] = 400 + i * 5;
        \\    sh.rudder[sl] = ((i % 7) - 3) * 4;
        \\    sh.sail_trim[sl] = 35 + (i % 50);
        \\  }}
        \\  sim.send('SailingPhase', 'CAST_OFF');
        \\  sim.snapshot();
        \\}}
        \\
        \\const packSim = createSim();
        \\seedFleet(packSim);
        \\const rawRec = new ArrayBuffer(64 * SLOT_BYTES);
        \\const rawDv = new DataView(rawRec);
        \\for (let i = 0; i < 64; i++) assert(packSlot(packSim.Ships, i, rawDv, i * SLOT_BYTES) === 16, '16B packSlot');
        \\assert(rawRec.byteLength === 64 * 16, '64 * 16 = 1024B dense');
        \\const emptyDelta = packDirtyDelta(packSim.Ships, null, 0);
        \\assert(emptyDelta.byteLength === 6 && deltaCount(emptyDelta) === 0, '0 dirty -> 6B header only');
        \\markDirty(packSim.Ships, 0);
        \\markDirty(packSim.Ships, 17);
        \\markDirty(packSim.Ships, 63);
        \\const sparse = packDirtyDelta(packSim.Ships, new Uint8Array(CODECS.Ships.MAX_FRAME_BYTES), 42);
        \\assert(sparse.byteLength === 6 + 3 * (2 + 16), '3 dirty -> 6 + 3*18 = 60B');
        \\assert(deltaTick(sparse) === 42 && deltaCount(sparse) === 3, 'delta header matches');
        \\markAllDirty(packSim.Ships, 64);
        \\const fullFrame = packDirtyDelta(packSim.Ships, null, 99);
        \\assert(fullFrame.byteLength === 6 + 64 * (2 + 16), '64 dirty -> 6 + 64*18 = 1158B');
        \\
        \\// Deterministic sailing step function (pure f32/integer math, zero allocations)
        \\function stepSailing(sim, inp, tick) {{
        \\  const sh = sim.Ships;
        \\  const n = sh.count;
        \\  if (inp) {{
        \\    const sl = inp.ship & 63;
        \\    const nr = Math.max(-45, Math.min(45, sh.rudder[sl] + inp.dr));
        \\    const nt = Math.max(0, Math.min(100, sh.sail_trim[sl] + inp.dt));
        \\    sh.rudder[sl] = nr;
        \\    sh.sail_trim[sl] = nt;
        \\    if (inp.phaseEv) sim.send('SailingPhase', inp.phaseEv);
        \\  }}
        \\  for (let i = 0; i < n; i++) {{
        \\    const hdg = (sh.heading[i] + sh.rudder[i] * 6) & 0xffff;
        \\    sh.heading[i] = hdg;
        \\    const targetSpd = 250 + sh.sail_trim[i] * 8;
        \\    const spd = Math.max(0, Math.min(4000, sh.speed[i] + ((targetSpd - sh.speed[i]) >> 3)));
        \\    sh.speed[i] = spd;
        \\    sh.heel[i] = Math.max(-1800, Math.min(1800, sh.rudder[i] * 18 + ((sh.sail_trim[i] - 50) * 6)));
        \\    const rad = (hdg * 6.283185307179586) / 65536;
        \\    const dist = (spd * 0.01) / 60;
        \\    sh.x[i] = Math.fround(sh.x[i] + Math.fround(Math.cos(rad) * dist));
        \\    sh.y[i] = Math.fround(sh.y[i] + Math.fround(Math.sin(rad) * dist));
        \\    markDirty(sh, i);
        \\  }}
        \\}}
        \\
        \\// 2. 200-tick deterministic lockstep proof across two independent createSim() instances
        \\const lockA = createSim();
        \\const lockB = createSim();
        \\seedFleet(lockA);
        \\seedFleet(lockB);
        \\assert(lockA.stateHash() === lockB.stateHash(), 'initial lockstep hash');
        \\for (let t = 1; t <= 200; t++) {{
        \\  const inp = {{
        \\    ship: (t * 7) & 63,
        \\    dr: ((t % 5) - 2) * 3,
        \\    dt: ((t % 3) - 1) * 4,
        \\    phaseEv: t === 50 ? 'TACK' : (t === 80 ? 'COMPLETE_TACK' : null),
        \\  }};
        \\  lockA.predict(inp, stepSailing);
        \\  lockB.predict(inp, stepSailing);
        \\  assert(lockA.stateHash() === lockB.stateHash(), 'lockstep diverged at tick ' + t);
        \\}}
        \\assert(lockA.tick === 200 && lockB.tick === 200 && lockA.isFiniteState(), '200 ticks finite');
        \\
        \\// 3. Live client prediction + 100ms latency (6 ticks @ 60Hz) server reconciliation proof
        \\const server = createSim();
        \\const client = createSim();
        \\seedFleet(server);
        \\seedFleet(client);
        \\const inputs = new Array(13);
        \\for (let t = 1; t <= 12; t++) {{
        \\  inputs[t] = {{ ship: (t * 3) & 63, dr: (t & 1) ? 4 : -3, dt: (t % 3) - 1, phaseEv: null }};
        \\}}
        \\let serverDelta6 = null;
        \\for (let t = 1; t <= 12; t++) {{
        \\  // Client predicts locally without knowing remote gust
        \\  client.predict(inputs[t], stepSailing);
        \\  // Server simulates authoritatively + injects server-only wind gust at tick 3
        \\  server.tick = t;
        \\  stepSailing(server, inputs[t], t);
        \\  if (t === 3) {{
        \\    for (const sIdx of [0, 7, 19]) {{
        \\      server.Ships.heading[sIdx] = (server.Ships.heading[sIdx] + 2400) & 0xffff;
        \\      server.Ships.heel[sIdx] = Math.min(1800, server.Ships.heel[sIdx] + 450);
        \\      server.Ships.speed[sIdx] = Math.min(4000, server.Ships.speed[sIdx] + 320);
        \\      markDirty(server.Ships, sIdx);
        \\    }}
        \\  }}
        \\  if (t === 6) {{
        \\    // Capture authoritative binary delta at tick 6 (arrives 100ms later at tick 12)
        \\    serverDelta6 = packDirtyDelta(server.Ships, new Uint8Array(CODECS.Ships.MAX_FRAME_BYTES), 6);
        \\  }}
        \\}}
        \\assert(client.tick === 12 && server.tick === 12, 'both at tick 12');
        \\assert(client.stateHash() !== server.stateHash(), 'client must transiently diverge before reconciliation');
        \\const replayed = client.reconcile(6, serverDelta6, stepSailing);
        \\assert(replayed === 6, 'must replay 6 buffered ticks');
        \\assert(client.tick === 12, 'client back at tick 12');
        \\assert(client.stateHash() === server.stateHash(), 'BIT-IDENTICAL convergence after 100ms rollback!');
        \\assert(client.isFiniteState() && server.isFiniteState(), 'ZERO NaN/Inf after reconciliation');
        \\
    ,
        .{ bundle.js, x_off, y_off, hdg_off, heel_off, spd_off, rud_off, trim_off },
    );
    defer gpa.free(harness);

    try runNodeModule(&.{ "node", "--input-type=module" }, harness);
}

test {
    _ = @import("tests_spatial.zig");
    _ = @import("tests_wasm_sim.zig");
}
