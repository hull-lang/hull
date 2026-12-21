//! End-to-end live Node V8 proofs for the General-Purpose `.hull` -> Wasm32 Compiler.
//! Proves:
//!   1. Pure `.hull` 3D Physics Step (Bodies[256] Vec3/f32 + wave_height) over 100 ticks
//!   2. Pure `.hull` Chart SoA->GPU Geometry Transform (BarSeries[64] -> BarRects[64])
//!   3. Control flow (if/else if/else, for .. / ..=, while, break, continue), helpers,
//!      recursion, casts, bitwise/shifts, typed columns, and deterministic sin/cos (< 2e-5 on [-4pi, 4pi])
//!   4. Deterministic exp(x) & atan2(y, x) accuracy, edge cases, zero JS imports, and tree-shaking

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const root = @import("root.zig");

fn compileSrc(gpa: std.mem.Allocator, src: []const u8, check_diags: bool) !root.ProgramWasmBundle {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    if (check_diags) try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    return root.compileProgramWasm(gpa, src, &unit, &ir);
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

test "Test 1: Pure .hull 3D Physics Step (Bodies[256] Vec3/f32 + wave_height) 100 ticks in Node V8" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Bodies[256] {
        \\  pos: Vec3
        \\  vel: Vec3
        \\  mass: f32
        \\}
        \\
        \\fn wave_height(x: f32, z: f32, t: f32) -> f32 {
        \\  let r = sqrt(x * x + z * z)
        \\  let raw = sin(x * 0.25 + t) * 0.6 + cos(z * 0.25 - t * 0.5) * 0.4 + sin(r * 0.1) * 0.2
        \\  return clamp(raw, -1.5, 1.5)
        \\}
        \\
        \\action step_bodies(b: mut Bodies, dt: f32, gravity: f32, time: f32) effects pure {
        \\  let n = b.len
        \\  for i in 0..n {
        \\    let m = b.mass[i]
        \\    if m <= 0.0 {
        \\      continue
        \\    }
        \\    b.vel[i].y -= gravity * dt
        \\    b.pos[i].x += b.vel[i].x * dt
        \\    b.pos[i].y += b.vel[i].y * dt
        \\    b.pos[i].z += b.vel[i].z * dt
        \\    let floor_y = wave_height(b.pos[i].x, b.pos[i].z, time)
        \\    if b.pos[i].y < floor_y {
        \\      b.pos[i].y = floor_y
        \\      b.vel[i].y *= -0.65
        \\      b.vel[i].x *= 0.98
        \\      b.vel[i].z *= 0.98
        \\    }
        \\  }
        \\}
    ;

    var prog = try compileSrc(gpa, src, true);
    defer prog.deinit(gpa);

    try std.testing.expectEqual(@as(u32, 2), prog.func_count);
    try std.testing.expectEqual(@as(u32, 1), prog.table_count);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true, "Physics Wasm failed validation");
        \\assert.equal(WebAssembly.Module.imports(WASM_MODULE).length, 1, "Must only import env.memory (zero JS Math imports)");
        \\assert.equal(HULL_LAYOUT.tables.Bodies.capacity, 256);
        \\assert.equal(HULL_LAYOUT.tables.Bodies.columns.pos.elemSize, 16);
        \\assert.equal(HULL_LAYOUT.tables.Bodies.columns.pos.bytes, 256 * 16);
        \\assert.equal(HULL_LAYOUT.tables.Bodies.columns.pos.offset % 16, 0);
        \\assert.equal(HULL_LAYOUT.tables.Bodies.columns.vel.offset % 16, 0);
        \\
        \\const prog = createProgram();
        \\const B = prog.tables.Bodies;
        \\const N = 256;
        \\B.len = N;
        \\
        \\// Reference mirror arrays (f32 math via Math.fround)
        \\const refPos = new Float32Array(N * 4), refVel = new Float32Array(N * 4), refMass = new Float32Array(N);
        \\for (let i = 0; i < N; i++) {
        \\  B.pos[i * 4 + 0] = refPos[i * 4 + 0] = Math.fround((i % 16) * 0.75 - 6.0);
        \\  B.pos[i * 4 + 1] = refPos[i * 4 + 1] = Math.fround(2.0 + (i % 7) * 0.5);
        \\  B.pos[i * 4 + 2] = refPos[i * 4 + 2] = Math.fround(Math.floor(i / 16) * 0.75 - 6.0);
        \\  B.vel[i * 4 + 0] = refVel[i * 4 + 0] = Math.fround(((i % 5) - 2) * 0.4);
        \\  B.vel[i * 4 + 1] = refVel[i * 4 + 1] = Math.fround(0.25);
        \\  B.vel[i * 4 + 2] = refVel[i * 4 + 2] = Math.fround(((i % 3) - 1) * 0.3);
        \\  B.mass[i] = refMass[i] = (i % 17 === 0) ? 0.0 : Math.fround(1.0 + (i % 4) * 0.5);
        \\}
        \\
        \\const dt = Math.fround(1 / 60);
        \\const gravity = Math.fround(9.81);
        \\for (let tick = 0; tick < 100; tick++) {
        \\  const t = Math.fround(tick * dt);
        \\  prog.actions.step_bodies(dt, gravity, t);
        \\
        \\  for (let i = 0; i < N; i++) {
        \\    if (refMass[i] <= 0) continue;
        \\    refVel[i * 4 + 1] = Math.fround(refVel[i * 4 + 1] - Math.fround(gravity * dt));
        \\    refPos[i * 4 + 0] = Math.fround(refPos[i * 4 + 0] + Math.fround(refVel[i * 4 + 0] * dt));
        \\    refPos[i * 4 + 1] = Math.fround(refPos[i * 4 + 1] + Math.fround(refVel[i * 4 + 1] * dt));
        \\    refPos[i * 4 + 2] = Math.fround(refPos[i * 4 + 2] + Math.fround(refVel[i * 4 + 2] * dt));
        \\    const fy = prog.exports.wave_height(refPos[i * 4 + 0], refPos[i * 4 + 2], t);
        \\    if (refPos[i * 4 + 1] < fy) {
        \\      refPos[i * 4 + 1] = fy;
        \\      refVel[i * 4 + 1] = Math.fround(refVel[i * 4 + 1] * Math.fround(-0.65));
        \\      refVel[i * 4 + 0] = Math.fround(refVel[i * 4 + 0] * Math.fround(0.98));
        \\      refVel[i * 4 + 2] = Math.fround(refVel[i * 4 + 2] * Math.fround(0.98));
        \\    }
        \\  }
        \\}
        \\
        \\// Verify bit-exact parity via Uint32Array view + 0 NaN/Infinity
        \\const gotPosBits = new Uint32Array(prog.memory.buffer, HULL_LAYOUT.tables.Bodies.columns.pos.offset, N * 4);
        \\const refPosBits = new Uint32Array(refPos.buffer);
        \\const gotVelBits = new Uint32Array(prog.memory.buffer, HULL_LAYOUT.tables.Bodies.columns.vel.offset, N * 4);
        \\const refVelBits = new Uint32Array(refVel.buffer);
        \\let nanCount = 0;
        \\for (let i = 0; i < N * 4; i++) {
        \\  if (!Number.isFinite(B.pos[i]) || !Number.isFinite(B.vel[i])) nanCount++;
        \\  assert.equal(gotPosBits[i], refPosBits[i], `pos bit mismatch at lane ${i}: ${B.pos[i]} vs ${refPos[i]}`);
        \\  assert.equal(gotVelBits[i], refVelBits[i], `vel bit mismatch at lane ${i}: ${B.vel[i]} vs ${refVel[i]}`);
        \\}
        \\assert.equal(nanCount, 0, "Expected 0 NaN/Inf values after 100 physics ticks");
        \\// Immovable body (mass == 0) at index 0 must remain untouched
        \\assert.equal(B.pos[1], Math.fround(2.0));
    );
}

test "Test 2: Pure .hull Chart SoA->GPU Geometry Transform (BarSeries[64] -> BarRects[64]) in Node V8" {
    const gpa = std.testing.allocator;
    const src =
        \\hull BarSeries[64] {
        \\  val: f32
        \\}
        \\
        \\hull BarRects[64] {
        \\  x: f32
        \\  y: f32
        \\  w: f32
        \\  h: f32
        \\}
        \\
        \\action layout_bars(series: BarSeries, rects: mut BarRects, width: f32, height: f32, gap: f32) effects pure {
        \\  let n = series.len
        \\  if n <= 0 {
        \\    rects.len = 0
        \\    return
        \\  }
        \\  let mut max_v: f32 = 0.0
        \\  for i in 0..n {
        \\    max_v = max(max_v, series.val[i])
        \\  }
        \\  if max_v <= 0.0 {
        \\    max_v = 1.0
        \\  }
        \\  let nf = f32(n)
        \\  let bar_w = (width - gap * (nf - 1.0)) / nf
        \\  for i in 0..n {
        \\    let norm = clamp(series.val[i] / max_v, 0.0, 1.0)
        \\    let h = norm * height
        \\    rects.x[i] = f32(i) * (bar_w + gap)
        \\    rects.y[i] = height - h
        \\    rects.w[i] = bar_w
        \\    rects.h[i] = h
        \\  }
        \\  rects.len = n
        \\}
    ;

    var prog = try compileSrc(gpa, src, true);
    defer prog.deinit(gpa);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true, "Chart Wasm failed validation");
        \\const prog = createProgram();
        \\const S = prog.tables.BarSeries;
        \\const R = prog.tables.BarRects;
        \\const N = 64;
        \\S.len = N;
        \\let refMax = 0;
        \\for (let i = 0; i < N; i++) {
        \\  const v = Math.fround(10.0 + ((i * 37) % 90) * 1.25);
        \\  S.val[i] = v;
        \\  if (v > refMax) refMax = v;
        \\}
        \\const W = Math.fround(640.0), H = Math.fround(320.0), G = Math.fround(2.0);
        \\prog.actions.layout_bars(W, H, G);
        \\assert.equal(R.len, N);
        \\const refBarW = Math.fround(Math.fround(W - Math.fround(G * Math.fround(N - 1))) / N);
        \\const colH = HULL_LAYOUT.tables.BarRects.columns.h;
        \\const gpuUploadSlice = new Float32Array(prog.memory.buffer, colH.offset, colH.bytes / 4);
        \\for (let i = 0; i < N; i++) {
        \\  const norm = Math.min(Math.max(Math.fround(S.val[i] / refMax), 0), 1);
        \\  const rh = Math.fround(norm * H), rx = Math.fround(i * Math.fround(refBarW + G)), ry = Math.fround(H - rh);
        \\  assert.equal(R.x[i], rx); assert.equal(R.y[i], ry); assert.equal(R.w[i], refBarW);
        \\  assert.equal(R.h[i], rh); assert.equal(gpuUploadSlice[i], rh);
        \\}
    );
}

test "Test 3: Control flow, helpers, recursion, casts, canonical SoA, and deterministic sin/cos (< 2e-5 on [-4pi, 4pi])" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Mixed[16] {
        \\  flags: [16]u8
        \\  codes: [16]u16
        \\  scores: [16]i32
        \\  uv: [16]Vec2
        \\}
        \\
        \\fn fib(n: i32) -> i32 {
        \\  if n <= 0 {
        \\    return 0
        \\  } else if n == 1 {
        \\    return 1
        \\  } else {
        \\    return fib(n - 1) + fib(n - 2)
        \\  }
        \\}
        \\
        \\fn det_sin(x: f32) -> f32 {
        \\  return sin(x)
        \\}
        \\
        \\fn det_cos(x: f32) -> f32 {
        \\  return cos(x)
        \\}
        \\
        \\fn math_and_casts(x: f32, n: i32) -> i32 {
        \\  let a = floor(x) + ceil(x) + trunc(-x) + abs(-3.5) + sqrt(16.0)
        \\  let b = clamp(a, -100.0, 100.0)
        \\  let c = (b as i32) + i32(min(5, n)) + (max(2, n) as i32)
        \\  let bits = ((n << 2) | 3) ^ ((n >> 1) & 7)
        \\  return c + (bits % 11)
        \\}
        \\
        \\fn sum_loop_ctrl(n: i32) -> i32 {
        \\  let mut total = 0
        \\  for i in 1..=n {
        \\    if i % 3 == 0 {
        \\      continue
        \\    }
        \\    if i > 12 {
        \\      break
        \\    }
        \\    total += i
        \\  }
        \\  let mut k = 0
        \\  while k < 10 {
        \\    k += 1
        \\    if k == 4 {
        \\      continue
        \\    }
        \\    if k == 7 {
        \\      break
        \\    }
        \\    total += k
        \\  }
        \\  return total
        \\}
        \\
        \\action fill_mixed(m: mut Mixed, scale: f32) effects pure {
        \\  for i in 0..m.cap {
        \\    let ok = i >= 2 and i < 14 and not (i == 5)
        \\    if ok or i == 0 {
        \\      m.flags[i] = 1
        \\    } else {
        \\      m.flags[i] = 0
        \\    }
        \\    m.codes[i] = u32(i * 100)
        \\    m.scores[i] = fib(min(i, 10))
        \\    m.uv[i].x = (i as f32) * scale
        \\    m.uv[i].y = f32(i) * scale * 2.0
        \\  }
        \\  m.len = m.cap
        \\}
    ;

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    var prog = try root.compileProgramWasm(gpa, src, &unit, &ir);
    defer prog.deinit(gpa);

    // Verify canonical [16]T columns preserve ir_mod's exact relative byte offsets
    const tbl = ir.findTable("Mixed").?;
    const expected_uv_off = 64 + tbl.findColumn("uv").?.byte_offset;
    const expected_off_str = try std.fmt.allocPrint(gpa, "offset: {d},", .{expected_uv_off});
    defer gpa.free(expected_off_str);
    try std.testing.expect(std.mem.indexOf(u8, prog.bridge_js, expected_off_str) != null);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true, "Control flow Wasm failed validation");
        \\// Verify caller-supplied shared WebAssembly.Memory works zero-copy
        \\const sharedMem = new WebAssembly.Memory({ initial: HULL_LAYOUT.minPages + 1 });
        \\const prog = createProgram(sharedMem);
        \\assert.equal(prog.memory, sharedMem);
        \\assert.equal(prog.exports.memory, sharedMem);
        \\
        \\// 1. Recursion (Fibonacci)
        \\const expectedFib = [0, 1, 1, 2, 3, 5, 8, 13, 21, 34, 55];
        \\for (let n = 0; n < expectedFib.length; n++) {
        \\  assert.equal(prog.exports.fib(n), expectedFib[n], `fib(${n}) mismatch`);
        \\}
        \\
        \\// 2. Loops (for ..= + while + break + continue + %)
        \\// for 1..=20 skipping multiples of 3, stopping > 12: 1+2+4+5+7+8+10+11 = 48
        \\// while k=1..6 skipping 4, breaking at 7: 1+2+3+5+6 = 17 => 48 + 17 = 65
        \\assert.equal(prog.exports.sum_loop_ctrl(20), 65);
        \\
        \\// 3. Math intrinsics, casts, shifts, bitwise ops
        \\// x=2.7, n=8: floor(2.7)=2, ceil(2.7)=3, trunc(-2.7)=-2, abs(-3.5)=3.5, sqrt(16)=4 => a=10.5
        \\// b=10.5 -> i32=10 + min(5,8)=5 + max(2,8)=8 => c=23
        \\// bits = ((8<<2)|3) ^ ((8>>1)&7) = (35) ^ (4) = 39; 39 % 11 = 6 => 29
        \\assert.equal(prog.exports.math_and_casts(Math.fround(2.7), 8), 29);
        \\
        \\// 4. Deterministic sin/cos accuracy < 2e-5 across [-4*pi, 4*pi] (2001 samples)
        \\let maxSinErr = 0, maxCosErr = 0;
        \\for (let k = 0; k <= 2000; k++) {
        \\  const x = Math.fround(-4 * Math.PI + (8 * Math.PI) * (k / 2000));
        \\  maxSinErr = Math.max(maxSinErr, Math.abs(prog.exports.det_sin(x) - Math.sin(x)));
        \\  maxCosErr = Math.max(maxCosErr, Math.abs(prog.exports.det_cos(x) - Math.cos(x)));
        \\}
        \\assert.ok(maxSinErr < 2e-5, `det_sin max error ${maxSinErr} >= 2e-5`);
        \\assert.ok(maxCosErr < 2e-5, `det_cos max error ${maxCosErr} >= 2e-5`);
        \\
        \\// 5. Canonical SoA table with u8, u16, i32, Vec2 + logical and/or/not + helper calls
        \\prog.actions.fill_mixed(Math.fround(0.25));
        \\const M = prog.tables.Mixed;
        \\assert.equal(M.len, 16);
        \\for (let i = 0; i < 16; i++) {
        \\  const expectFlag = ((i >= 2 && i < 14 && i !== 5) || i === 0) ? 1 : 0;
        \\  assert.equal(M.flags[i], expectFlag, `flag[${i}]`);
        \\  assert.equal(M.codes[i], i * 100, `codes[${i}]`);
        \\  assert.equal(M.scores[i], expectedFib[Math.min(i, 10)], `scores[${i}]`);
        \\  assert.equal(M.uv[i * 2 + 0], Math.fround(i * 0.25), `uv[${i}].x`);
        \\  assert.equal(M.uv[i * 2 + 1], Math.fround(i * 0.5), `uv[${i}].y`);
        \\}
    );
}

test "Test 4: Deterministic exp(x) & atan2(y, x) accuracy, edge cases, zero JS imports, and tree-shaking" {
    const gpa = std.testing.allocator;
    const src =
        \\fn det_exp(x: f32) -> f32 {
        \\  return exp(x)
        \\}
        \\fn det_atan2(y: f32, x: f32) -> f32 {
        \\  return atan2(y, x)
        \\}
    ;
    var prog = try compileSrc(gpa, src, true);
    defer prog.deinit(gpa);

    // Tree-shaking: modules without exp/atan2 emit zero math helpers (zero extra bytes)
    var bare = try compileSrc(gpa, "fn id(x: f32) -> f32 {\n  return x\n}", true);
    defer bare.deinit(gpa);
    var only_exp = try compileSrc(gpa, "fn f(x: f32) -> f32 {\n  return exp(x)\n}", true);
    defer only_exp.deinit(gpa);
    var only_atan2 = try compileSrc(gpa, "fn f(y: f32, x: f32) -> f32 {\n  return atan2(y, x)\n}", true);
    defer only_atan2.deinit(gpa);
    try std.testing.expect(bare.wasm_bytes.len < 64);
    try std.testing.expect(bare.wasm_bytes.len < only_exp.wasm_bytes.len);
    try std.testing.expect(bare.wasm_bytes.len < only_atan2.wasm_bytes.len);
    try std.testing.expect(only_exp.wasm_bytes.len < prog.wasm_bytes.len);
    try std.testing.expect(only_atan2.wasm_bytes.len < prog.wasm_bytes.len);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const imps = WebAssembly.Module.imports(WASM_MODULE).map(i => `${i.module}.${i.name}`);
        \\assert.deepEqual(imps, ['env.memory'], "Must import only env.memory (zero JS Math imports)");
        \\const { det_exp, det_atan2 } = createProgram().exports;
        \\
        \\// exp(x): 201 samples in [-15, 15] + edge cases
        \\let maxExpRel = 0;
        \\for (let k = 0; k <= 200; k++) {
        \\  const x = Math.fround(-15 + 30 * (k / 200));
        \\  maxExpRel = Math.max(maxExpRel, Math.abs(det_exp(x) - Math.exp(x)) / Math.exp(x));
        \\}
        \\assert.ok(maxExpRel < 5e-6, `det_exp max rel err ${maxExpRel} >= 5e-6`);
        \\assert.equal(det_exp(0.0), 1.0);
        \\assert.equal(det_exp(-104.0), 0.0);
        \\assert.equal(det_exp(-Infinity), 0.0);
        \\assert.ok(det_exp(-88.0) > 0 && Math.abs(det_exp(-88.0) - Math.exp(-88.0)) / Math.exp(-88.0) < 1e-5);
        \\assert.ok(Number.isFinite(det_exp(88.0)) && Math.abs(det_exp(88.0) - Math.exp(88.0)) / Math.exp(88.0) < 5e-6);
        \\assert.equal(det_exp(89.0), Infinity);
        \\assert.equal(det_exp(Infinity), Infinity);
        \\assert.equal(Number.isNaN(det_exp(NaN)), true);
        \\
        \\// atan2(y, x): 360-degree sweep across all 4 quadrants + axes
        \\let maxAtan2Err = 0;
        \\for (let k = 0; k < 720; k++) {
        \\  const ang = -Math.PI + (2 * Math.PI) * (k / 720), r = 0.25 + (k % 7) * 1.3;
        \\  const x = Math.fround(Math.cos(ang) * r), y = Math.fround(Math.sin(ang) * r);
        \\  maxAtan2Err = Math.max(maxAtan2Err, Math.abs(det_atan2(y, x) - Math.atan2(y, x)));
        \\}
        \\assert.ok(maxAtan2Err < 5e-6, `det_atan2 max abs err ${maxAtan2Err} >= 5e-6`);
        \\assert.equal(det_atan2(0, 0), 0);
        \\assert.equal(det_atan2(0, 1), 0);
        \\assert.ok(Math.abs(det_atan2(1, 0) - Math.PI / 2) < 1e-6);
        \\assert.ok(Math.abs(det_atan2(-1, 0) + Math.PI / 2) < 1e-6);
        \\assert.ok(Math.abs(det_atan2(0, -1) - Math.PI) < 1e-6);
    );
}
