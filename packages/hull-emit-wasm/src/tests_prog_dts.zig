//! Unit & live Node ESM tests for `program.d.ts` (`wasm_prog_dts.zig`) and `dispose()` lifecycle.
//! Verifies strict zero-`any` TypeScript definitions, exact TypedArray column views, exact
//! exported action signatures, `createProgramStreaming` numeric `ratio`, and idempotent `dispose()`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const root = @import("root.zig");

fn compileSrc(gpa: std.mem.Allocator, src: []const u8) !root.ProgramWasmBundle {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    return root.compileProgramWasm(gpa, src, &unit, &ir);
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

fn runNodeTest(gpa: std.mem.Allocator, bridge_js: []const u8, test_js: []const u8) !void {
    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, bridge_js);
    try script.appendSlice(gpa, "\nimport assert from 'node:assert/strict';\n");
    try script.appendSlice(gpa, test_js);

    var child = try std.process.spawn(std.testing.io, .{
        .argv = &.{ "node", "--input-type=module" },
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    errdefer child.kill(std.testing.io);

    if (child.stdin) |*sf| {
        var wbuf: [4096]u8 = undefined;
        var w = sf.writer(std.testing.io, &wbuf);
        try w.interface.writeAll(script.items);
        try w.interface.flush();
        sf.close(std.testing.io);
        child.stdin = null;
    }

    var err_buf: [8192]u8 = undefined;
    var err_len: usize = 0;
    if (child.stderr) |*ef| {
        var rbuf: [1024]u8 = undefined;
        var r = ef.reader(std.testing.io, &rbuf);
        err_len = r.interface.readSliceShort(&err_buf) catch 0;
    }

    const term = try child.wait(std.testing.io);
    if (term != .exited or term.exited != 0) {
        std.debug.print("node stderr:\n{s}\n", .{err_buf[0..err_len]});
        return error.NodeExecutionFailed;
    }
}

test "program.d.ts: strict zero-any TS definitions for all SoA TypedArrays & exported actions" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Entities[64] {
        \\  pos: [64]Vec3
        \\  energy: [64]f64
        \\  hp: [64]i32
        \\  id: [64]u32
        \\  tick: [64]i64
        \\  mask: [64]u64
        \\  layer: [64]u16
        \\  flags: [64]u8
        \\}
        \\fn private_helper(x: f32) -> f32 {
        \\  return x * 2.0
        \\}
        \\pub action step(e: mut Entities, dt: f32, enabled: bool) effects pure {
        \\  if enabled {
        \\    for i in 0..e.len {
        \\      e.pos[i].x += private_helper(dt)
        \\    }
        \\  }
        \\}
        \\pub fn check_hp(e: Entities, idx: i32, limit: i32) -> bool {
        \\  return e.hp[idx] >= limit
        \\}
        \\pub fn add_ticks(a: i64, b: u64) -> i64 {
        \\  return a + i64(b)
        \\}
    ;

    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    const dts = prog.dts;
    // Zero `any` anywhere in generated TypeScript declarations (even standalone word!)
    try std.testing.expect(!containsStandaloneWord(dts, "any"));
    try std.testing.expect(std.mem.indexOf(u8, dts, "as any") == null);

    // Core exported interfaces & factories
    try std.testing.expect(std.mem.indexOf(u8, dts, "export interface HullLayout {") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "export interface HullSimdKernels {") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly simd_integrate_pos_f32: (xPtr: number, yPtr: number, vxPtr: number, vyPtr: number, len: number, dt: number) => void;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly simd: HullSimdKernels;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "export declare const SIMD_WASM_BYTES: Uint8Array;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "export declare const HULL_LAYOUT: HullLayout;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly totalBytes: number;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly minPages: number;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "export interface EntitiesTableView {") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly cap: number;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "len: number;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly order: Uint16Array;") != null);

    // Exact TypedArray column mappings
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly pos: Float32Array;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly energy: Float64Array;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly hp: Int32Array;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly id: Uint32Array;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly tick: BigInt64Array;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly mask: BigUint64Array;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly layer: Uint16Array;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly flags: Uint8Array;") != null);

    // Exact exported action/fn signatures (private_helper pruned!)
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly step: (dt: number, enabled: boolean) => void;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly check_hp: (idx: number, limit: number) => boolean;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly add_ticks: (a: bigint, b: bigint) => bigint;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "private_helper") == null);

    // Progress, PerfStats, Program, and factory declarations
    try std.testing.expect(std.mem.indexOf(u8, dts, "export interface HullProgressEvent {") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly ratio: number;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "export interface HullPerfStats {") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly driftRatio: number;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "readonly onBudgetViolation?: (stats: HullPerfStats) => void;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "getPerfStats(): HullPerfStats;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "resetPerfStats(): void;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "export interface HullProgram {") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "dispose(): void;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "export function createProgram(memory?: WebAssembly.Memory): HullProgram;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "export function createProgramFromBytes(bytes: BufferSource, memory?: WebAssembly.Memory): HullProgram;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts, "export function createProgramStreaming(") != null);

    // Live Node ESM test: bool returns, streaming progress numeric ratio, and idempotent dispose()
    try runNodeTest(gpa, prog.bridge_js,
        \\const p = createProgram();
        \\assert.equal(p.disposed, false);
        \\p.tables.Entities.len = 2;
        \\p.tables.Entities.hp[0] = 50;
        \\p.tables.Entities.hp[1] = 10;
        \\assert.strictEqual(p.actions.check_hp(0, 25), true);
        \\assert.strictEqual(p.actions.check_hp(1, 25), false);
        \\assert.strictEqual(p.actions.add_ticks(100n, 23n), 123n);
        \\p.actions.step(Math.fround(1.5), true);
        \\assert.equal(p.tables.Entities.pos[0], Math.fround(3.0));
        \\p.actions.step(Math.fround(10.0), false);
        \\assert.equal(p.tables.Entities.pos[0], Math.fround(3.0));
        \\
        \\// Retained table ref + idempotent dispose()
        \\const retainedTbl = p.tables.Entities;
        \\p.dispose();
        \\assert.equal(p.disposed, true);
        \\assert.equal(p.memory, null);
        \\assert.equal(p.exports, null);
        \\assert.equal(p.tables.Entities, null);
        \\assert.equal(p.actions.step, null);
        \\assert.equal(retainedTbl.pos, null);
        \\assert.equal(retainedTbl.order, null);
        \\assert.equal(retainedTbl.len, 0);
        \\// Double dispose must be strictly idempotent
        \\p.dispose();
        \\assert.equal(p.disposed, true);
        \\
        \\// Streaming progress without Content-Length still reports numeric ratio
        \\const events = [];
        \\const p2 = await createProgramStreaming("/no-len.wasm", {
        \\  fetch: async () => new Response(new ReadableStream({
        \\    start(c) { c.enqueue(WASM_BYTES); c.close(); },
        \\  }), { status: 200, headers: { "content-type": "application/wasm" } }),
        \\  onProgress: (ev) => events.push(ev),
        \\});
        \\assert.ok(events.length >= 2);
        \\for (const ev of events) {
        \\  assert.equal(typeof ev.loaded, "number");
        \\  assert.equal(typeof ev.total, "number");
        \\  assert.equal(typeof ev.ratio, "number");
        \\}
        \\assert.equal(events.at(-1).ratio, 1);
        \\p2.dispose();
        \\assert.equal(p2.disposed, true);
        \\
        \\// Wall-clock invariance of prog.createFixedLoop across 30 Hz, 60 Hz, and 120 Hz displays!
        \\for (const displayHz of [30, 60, 120]) {
        \\  const p = createProgram();
        \\  p.tables.Entities.len = 1;
        \\  let totalSteps = 0;
        \\  let totalSimTime = 0;
        \\  const loop = p.createFixedLoop({
        \\    hz: 60,
        \\    maxSubsteps: 4,
        \\    step: (dt) => { totalSteps += 1; totalSimTime += dt; p.actions.step(dt, 1); },
        \\  });
        \\  const frameMs = 1000 / displayHz;
        \\  for (let f = 0; f < displayHz * 2; f++) loop.advance(1000 + f * frameMs);
        \\  assert.ok(totalSteps >= 119 && totalSteps <= 121, `expected ~120 steps at ${displayHz}Hz, got ${totalSteps}`);
        \\  assert.ok(Math.abs(totalSimTime - 2.0) < 0.025, `expected ~2.0s sim time at ${displayHz}Hz, got ${totalSimTime}`);
        \\  assert.ok(Math.abs(p.tables.Entities.pos[0] - 4.0) < 0.08, `expected SoA pos.x ~= 4.0 at ${displayHz}Hz, got ${p.tables.Entities.pos[0]}`);
        \\  p.dispose();
        \\  assert.equal(loop.running, false);
        \\}
        \\
        \\// Zero-alloc frame-pacing & FPS-leak telemetry: percentiles, droppedFrames, substepClamps, driftRatio, reset
        \\{
        \\  const p = createProgram();
        \\  p.tables.Entities.len = 4;
        \\  const violations = [];
        \\  const loop = p.createFixedLoop({
        \\    hz: 60,
        \\    maxSubsteps: 2,
        \\    targetFps: 120,
        \\    step: (dt) => { p.actions.step(dt, 1); },
        \\    onBudgetViolation: (st) => violations.push(st),
        \\  });
        \\  // Anchor tick + 120 steady 8.0ms frames (under 8.333ms 120fps target)
        \\  let now = 1000;
        \\  loop.advance(now);
        \\  for (let f = 0; f < 120; f++) { now += 8.0; loop.advance(now); }
        \\  const s0 = loop.getPerfStats();
        \\  assert.equal(s0.samples, 120);
        \\  assert.equal(s0.totalFrames, 120);
        \\  assert.ok(Math.abs(s0.p50Ms - 8.0) < 0.05, `expected p50~8.0, got ${s0.p50Ms}`);
        \\  assert.ok(Math.abs(s0.p95Ms - 8.0) < 0.05);
        \\  assert.ok(Math.abs(s0.p99Ms - 8.0) < 0.05);
        \\  assert.ok(Math.abs(s0.earlyP50Ms - 8.0) < 0.05, `expected earlyP50~8.0, got ${s0.earlyP50Ms}`);
        \\  assert.ok(Math.abs(s0.driftRatio - 1.0) < 0.02);
        \\  assert.equal(s0.droppedFrames, 0);
        \\  assert.equal(s0.substepClamps, 0);
        \\  assert.equal(violations.length, 0);
        \\
        \\  // Inject 120 monotonically degrading frames (8.0ms -> 14.0ms) + 2 hitches (60ms -> substep clamp at maxSubsteps=2)
        \\  for (let f = 0; f < 120; f++) {
        \\    const dtMs = (f === 50 || f === 115) ? 60.0 : (8.5 + f * 0.05);
        \\    now += dtMs;
        \\    loop.advance(now);
        \\  }
        \\  const s1 = loop.getPerfStats();
        \\  assert.equal(s1.samples, 120);
        \\  assert.equal(s1.totalFrames, 240);
        \\  assert.ok(s1.p50Ms > 11.0 && s1.p50Ms < 12.0, `expected degraded p50 ~11.5ms, got ${s1.p50Ms}`);
        \\  assert.ok(s1.p95Ms > 13.5 && s1.p95Ms < 15.0, `expected p95 ~14.2ms, got ${s1.p95Ms}`);
        \\  assert.ok(s1.p99Ms >= 59.0 && s1.maxMs >= 59.0, `expected p99/max >= 60ms, got ${s1.p99Ms}/${s1.maxMs}`);
        \\  assert.ok(Math.abs(s1.earlyP50Ms - 8.0) < 0.05, "earlyP50Ms must remain frozen");
        \\  assert.ok(s1.driftRatio > 1.35, `expected driftRatio > 1.2, got ${s1.driftRatio}`);
        \\  assert.equal(s1.droppedFrames, 120);
        \\  assert.equal(s1.substepClamps, 2);
        \\  assert.ok(violations.length >= 1 && violations.length <= 2, `rate-limited violations expected 1..2, got ${violations.length}`);
        \\  assert.ok(s1.wasmP50Ms >= 0);
        \\
        \\  // resetPerfStats() clears all counters and ring buffer cleanly
        \\  loop.resetPerfStats();
        \\  const sr = loop.getPerfStats();
        \\  assert.equal(sr.samples, 0);
        \\  assert.equal(sr.totalFrames, 0);
        \\  assert.equal(sr.p50Ms, 0);
        \\  assert.equal(sr.droppedFrames, 0);
        \\  assert.equal(sr.substepClamps, 0);
        \\  assert.equal(sr.earlyP50Ms, 0);
        \\  assert.equal(sr.driftRatio, 1);
        \\  p.dispose();
        \\}
    );
}

test "prog.simd: zero-copy SIMD128 kernels share prog.memory across all factories and clean up on dispose()" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Bodies[16] {
        \\  x: [16]f32
        \\  y: [16]f32
        \\  vx: [16]f32
        \\  vy: [16]f32
        \\  flags: [16]u8
        \\}
        \\pub action noop(b: mut Bodies) effects pure {
        \\  b.x[0] = b.x[0]
        \\}
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    try std.testing.expect(!containsStandaloneWord(prog.dts, "any"));
    try std.testing.expect(std.mem.indexOf(u8, prog.dts, "export interface HullSimdKernels {") != null);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(SIMD_WASM_BYTES), true);
        \\const cols = HULL_LAYOUT.tables.Bodies.columns;
        \\for (const make of [
        \\  () => createProgram(),
        \\  () => createProgramFromBytes(WASM_BYTES),
        \\]) {
        \\  const p = make();
        \\  const simd = p.simd;
        \\  assert.strictEqual(p.simd, simd, "prog.simd must memoize with zero hot-path allocation");
        \\  assert.strictEqual(simd.memory, p.memory);
        \\  for (let i = 0; i < 11; i++) {
        \\    p.tables.Bodies.x[i] = i * 2.0;
        \\    p.tables.Bodies.y[i] = -i;
        \\    p.tables.Bodies.vx[i] = 1.5;
        \\    p.tables.Bodies.vy[i] = 0.5;
        \\    p.tables.Bodies.flags[i] = (i % 3 === 0) ? 0 : 1;
        \\  }
        \\  simd.simd_integrate_pos_f32(cols.x.offset, cols.y.offset, cols.vx.offset, cols.vy.offset, 11, Math.fround(2.0));
        \\  for (let i = 0; i < 11; i++) {
        \\    assert.equal(p.tables.Bodies.x[i], Math.fround(i * 2.0 + 3.0));
        \\    assert.equal(p.tables.Bodies.y[i], Math.fround(-i + 1.0));
        \\  }
        \\  assert.equal(simd.simd_count_zero_u8(cols.flags.offset, 11), 4);
        \\  p.dispose();
        \\  assert.equal(p.simd, null);
        \\  assert.equal(simd.simd_integrate_pos_f32, null);
        \\  assert.equal(simd.memory, null);
        \\}
    );

    // Strict TypeScript verification (`tsc --noEmit --strict`) of program.d.ts + prog.simd
    const cwd = std.Io.Dir.cwd();
    const dir = ".hull/test-prog-dts-tsc";
    try cwd.createDirPath(std.testing.io, dir);
    defer cwd.deleteTree(std.testing.io, dir) catch {};

    try cwd.writeFile(std.testing.io, .{ .sub_path = dir ++ "/program.d.ts", .data = prog.dts });
    try cwd.writeFile(std.testing.io, .{
        .sub_path = dir ++ "/consumer.ts",
        .data =
        \\import {
        \\  HULL_LAYOUT,
        \\  SIMD_WASM_BYTES,
        \\  createProgram,
        \\  createProgramFromBytes,
        \\  createProgramStreaming,
        \\  type HullProgram,
        \\  type HullSimdKernels,
        \\} from "./program";
        \\
        \\export async function verifySimdTypes(url: string): Promise<number> {
        \\  const p: HullProgram = createProgram();
        \\  const simd: HullSimdKernels = p.simd;
        \\  const c = HULL_LAYOUT.tables.Bodies.columns;
        \\  simd.simd_integrate_pos_f32(c.x.offset, c.y.offset, c.vx.offset, c.vy.offset, 16, 0.016);
        \\  const zeros: number = simd.simd_count_zero_u8(c.flags.offset, 16);
        \\  simd.simd_minmax_f32(c.x.offset, 16, c.y.offset);
        \\  const n1: number = simd.simd_filter_u16_le(c.x.offset, 16, 100, c.y.offset);
        \\  const n2: number = simd.simd_radius_mask_f32(c.x.offset, c.y.offset, 16, 0, 0, 4, c.vx.offset);
        \\  const n3: number = simd.simd_filter_u8_eq(c.flags.offset, 0, c.vx.offset, 16, 1);
        \\  simd.simd_sum_minmax_f32(c.x.offset, 16, c.y.offset);
        \\  p.dispose();
        \\  const p2: HullProgram = createProgramFromBytes(SIMD_WASM_BYTES);
        \\  p2.dispose();
        \\  const p3: HullProgram = await createProgramStreaming(url);
        \\  p3.dispose();
        \\  return zeros + n1 + n2 + n3;
        \\}
        \\
        ,
    });

    const tsc_bin: []const u8 = if (cwd.access(std.testing.io, "js/hull-sdk/node_modules/.bin/tsc", .{}))
        "./js/hull-sdk/node_modules/.bin/tsc"
    else |_| if (cwd.access(std.testing.io, "node_modules/.bin/tsc", .{}))
        "./node_modules/.bin/tsc"
    else |_|
        "tsc";

    var child = std.process.spawn(std.testing.io, .{
        .argv = &.{
            tsc_bin,
            "--noEmit",
            "--strict",
            "--target",
            "ES2022",
            "--module",
            "ESNext",
            "--moduleResolution",
            "Bundler",
            "--lib",
            "ES2022,DOM",
            dir ++ "/consumer.ts",
        },
        .stdout = .pipe,
        .stderr = .pipe,
    }) catch |err| switch (err) {
        error.FileNotFound => return error.SkipZigTest,
        else => return err,
    };
    errdefer child.kill(std.testing.io);
    var out_buf: [4096]u8 = undefined;
    var out_len: usize = 0;
    if (child.stdout) |*of| {
        var rbuf: [1024]u8 = undefined;
        var r = of.reader(std.testing.io, &rbuf);
        out_len = r.interface.readSliceShort(&out_buf) catch 0;
    }
    const term = try child.wait(std.testing.io);
    if (term != .exited or term.exited != 0) {
        std.debug.print("tsc output:\n{s}\n", .{out_buf[0..out_len]});
        return error.TscStrictFailed;
    }
}
