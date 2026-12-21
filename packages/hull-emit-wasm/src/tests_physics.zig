//! Live Node V8 WebAssembly.validate + exact bit-for-bit IEEE-754 parity tests
//! for `simd_integrate_pos_f32` and `simd_radius_mask_f32`.

const std = @import("std");
const root = @import("root.zig");

fn runNodeModule(argv: []const []const u8, stdin_data: []const u8) !void {
    var child = try std.process.spawn(std.testing.io, .{
        .argv = argv,
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    errdefer child.kill(std.testing.io);

    if (child.stdin) |*stdin_file| {
        var wbuf: [4096]u8 = undefined;
        var w = stdin_file.writer(std.testing.io, &wbuf);
        try w.interface.writeAll(stdin_data);
        try w.interface.flush();
        stdin_file.close(std.testing.io);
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
        std.debug.print("node stderr: {s}\n", .{err_buf[0..err_len]});
        return error.NodeExecutionFailed;
    }
}

test "live Node SIMD128 f32x4 integrate_pos + radius_mask bit-exact parity (edge sizes + 250,007, aligned & unaligned)" {
    const gpa = std.testing.allocator;
    const wasm_bytes = try root.emitSoaWasmModule(gpa);
    defer gpa.free(wasm_bytes);
    const bridge_js = try root.emitWasmBridgeJs(gpa, wasm_bytes);
    defer gpa.free(bridge_js);

    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, bridge_js);
    try script.appendSlice(gpa,
        \\
        \\import assert from "node:assert/strict";
        \\
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true, "Wasm module failed spec validation");
        \\assert.ok(WASM_BYTES.byteLength < 2560, `expected < 2560 bytes, got ${WASM_BYTES.byteLength}`);
        \\
        \\const memory = new WebAssembly.Memory({ initial: 128 }); // 8 MiB zero-copy slab
        \\const simd = createSoaSimd(memory);
        \\assert.equal(typeof simd.simd_integrate_pos_f32, "function");
        \\assert.equal(typeof simd.simd_radius_mask_f32, "function");
        \\
        \\function xorshift32(seed) {
        \\  let x = seed >>> 0;
        \\  return () => {
        \\    x ^= (x << 13) >>> 0;
        \\    x ^= x >>> 17;
        \\    x ^= (x << 5) >>> 0;
        \\    return x >>> 0;
        \\  };
        \\}
        \\
        \\const f32Tmp = new Float32Array(1);
        \\const u32Tmp = new Uint32Array(f32Tmp.buffer);
        \\function f32Bits(v) { f32Tmp[0] = v; return u32Tmp[0]; }
        \\
        \\function verifyPhysics(n, shiftElements) {
        \\  const rand = xorshift32(0x51A7F321 ^ n ^ (shiftElements << 8));
        \\  const stride = ((n + 8) * 4 + 31) & ~15;
        \\  const shiftBytes = shiftElements * 4;
        \\  const xPtr = 64 + shiftBytes;
        \\  const yPtr = xPtr + stride;
        \\  const vxPtr = yPtr + stride;
        \\  const vyPtr = vxPtr + stride;
        \\  const outPtr = ((vyPtr + stride + 31) & ~15) + shiftBytes;
        \\
        \\  const x = new Float32Array(memory.buffer, xPtr, n);
        \\  const y = new Float32Array(memory.buffer, yPtr, n);
        \\  const vx = new Float32Array(memory.buffer, vxPtr, n);
        \\  const vy = new Float32Array(memory.buffer, vyPtr, n);
        \\  const outIdx = new Uint32Array(memory.buffer, outPtr, n);
        \\
        \\  // Guard sentinels immediately after x and y buffers
        \\  const xGuard = new Uint32Array(memory.buffer, xPtr + n * 4, 2);
        \\  const yGuard = new Uint32Array(memory.buffer, yPtr + n * 4, 2);
        \\  xGuard[0] = 0xDEADBEEF; xGuard[1] = 0xCAFEBABE;
        \\  yGuard[0] = 0xDEADBEEF; yGuard[1] = 0xCAFEBABE;
        \\
        \\  const refX = new Float32Array(n);
        \\  const refY = new Float32Array(n);
        \\  for (let i = 0; i < n; i++) {
        \\    const r1 = rand();
        \\    const r2 = rand();
        \\    const px = Math.fround(((r1 % 20000) - 10000) / 10.0);
        \\    const py = Math.fround(((r2 % 20000) - 10000) / 10.0);
        \\    const dvx = Math.fround((((r1 >>> 16) % 2000) - 1000) / 16.0);
        \\    const dvy = Math.fround((((r2 >>> 16) % 2000) - 1000) / 16.0);
        \\    x[i] = px; refX[i] = px;
        \\    y[i] = py; refY[i] = py;
        \\    vx[i] = dvx;
        \\    vy[i] = dvy;
        \\  }
        \\
        \\  const dt = Math.fround(1 / 60);
        \\  simd.simd_integrate_pos_f32(xPtr, yPtr, vxPtr, vyPtr, n, dt);
        \\
        \\  const xBits = new Uint32Array(memory.buffer, xPtr, n);
        \\  const yBits = new Uint32Array(memory.buffer, yPtr, n);
        \\  for (let i = 0; i < n; i++) {
        \\    const ex = Math.fround(refX[i] + Math.fround(vx[i] * dt));
        \\    const ey = Math.fround(refY[i] + Math.fround(vy[i] * dt));
        \\    refX[i] = ex;
        \\    refY[i] = ey;
        \\    assert.equal(xBits[i], f32Bits(ex), `integrate x bit mismatch n=${n} shift=${shiftElements} i=${i}`);
        \\    assert.equal(yBits[i], f32Bits(ey), `integrate y bit mismatch n=${n} shift=${shiftElements} i=${i}`);
        \\  }
        \\  assert.equal(xGuard[0], 0xDEADBEEF, `x guard overwritten n=${n}`);
        \\  assert.equal(yGuard[0], 0xDEADBEEF, `y guard overwritten n=${n}`);
        \\
        \\  const cx = Math.fround(125.5);
        \\  const cy = Math.fround(-87.25);
        \\  const radii = n > 1000 ? [Math.fround(240 * 240)] : [Math.fround(-1), Math.fround(0), Math.fround(150 * 150), Math.fround(450 * 450), Math.fround(1e9)];
        \\  for (const r2 of radii) {
        \\    const gotCount = simd.simd_radius_mask_f32(xPtr, yPtr, n, cx, cy, r2, outPtr);
        \\    let refCount = 0;
        \\    for (let i = 0; i < n; i++) {
        \\      const dx = Math.fround(refX[i] - cx);
        \\      const dy = Math.fround(refY[i] - cy);
        \\      const d2 = Math.fround(Math.fround(dx * dx) + Math.fround(dy * dy));
        \\      if (d2 <= r2) {
        \\        assert.equal(outIdx[refCount], i, `radius idx mismatch n=${n} r2=${r2} k=${refCount}`);
        \\        refCount++;
        \\      }
        \\    }
        \\    assert.equal(gotCount, refCount, `radius count mismatch n=${n} r2=${r2}`);
        \\  }
        \\}
        \\
        \\for (const n of [0, 1, 2, 3, 4, 5, 7, 8, 15, 16, 17, 129]) {
        \\  verifyPhysics(n, 0);
        \\  verifyPhysics(n, 1);
        \\  verifyPhysics(n, 3);
        \\}
        \\verifyPhysics(250000, 0);
        \\verifyPhysics(250007, 0);
        \\verifyPhysics(250007, 1);
    );

    try runNodeModule(&.{ "node", "--input-type=module" }, script.items);
}

test "live Node SIMD128 f32x4 physics extreme edge cases: byte-unaligned, all 16 bitmasks, exact d2==r2, NaN, len<=0" {
    const gpa = std.testing.allocator;
    const wasm_bytes = try root.emitSoaWasmModule(gpa);
    defer gpa.free(wasm_bytes);
    const bridge_js = try root.emitWasmBridgeJs(gpa, wasm_bytes);
    defer gpa.free(bridge_js);

    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, bridge_js);
    try script.appendSlice(gpa,
        \\
        \\import assert from "node:assert/strict";
        \\const memory = new WebAssembly.Memory({ initial: 4 });
        \\const simd = createSoaSimd(memory);
        \\
        \\// 1. All 16 4-bit lane mask combinations (0b0000 .. 0b1111) + boundary d2 === r2 + NaN
        \\const total = 16 * 4 + 3; // 67 entities (16 SIMD blocks + 3 scalar tail)
        \\const xPtr = 64, yPtr = 512, outPtr = 1024;
        \\const x = new Float32Array(memory.buffer, xPtr, total);
        \\const y = new Float32Array(memory.buffer, yPtr, total);
        \\const outIdx = new Uint32Array(memory.buffer, outPtr, total);
        \\const expected = [];
        \\for (let m = 0; m < 16; m++) {
        \\  for (let lane = 0; lane < 4; lane++) {
        \\    const idx = m * 4 + lane;
        \\    if ((m & (1 << lane)) !== 0) {
        \\      // Exact boundary d2 = 3^2 + 4^2 = 25 === r2
        \\      x[idx] = 3.0; y[idx] = 4.0;
        \\      expected.push(idx);
        \\    } else {
        \\      x[idx] = 3.0; y[idx] = Math.fround(4.0001);
        \\    }
        \\  }
        \\}
        \\// Scalar tail: NaN (no match), exact origin (match), negative zero (match)
        \\x[64] = NaN; y[64] = 0.0;
        \\x[65] = 0.0; y[65] = 0.0; expected.push(65);
        \\x[66] = -3.0; y[66] = -4.0; expected.push(66);
        \\
        \\const got = simd.simd_radius_mask_f32(xPtr, yPtr, total, 0.0, 0.0, 25.0, outPtr);
        \\assert.equal(got, expected.length);
        \\assert.deepEqual(Array.from(outIdx.subarray(0, got)), expected);
        \\
        \\// len <= 0 early exit safety
        \\assert.equal(simd.simd_radius_mask_f32(xPtr, yPtr, 0, 0, 0, 100, outPtr), 0);
        \\assert.equal(simd.simd_radius_mask_f32(xPtr, yPtr, -9, 0, 0, 100, outPtr), 0);
        \\simd.simd_integrate_pos_f32(xPtr, yPtr, xPtr, yPtr, -5, 1.0);
        \\assert.equal(x[65], 0.0);
        \\
        \\// 2. Truly byte-unaligned (+1 byte offset) load/store via DataView
        \\const dv = new DataView(memory.buffer);
        \\const ux = 4097, uy = 4201, uvx = 4305, uvy = 4409, uout = 4513;
        \\const nU = 9;
        \\for (let i = 0; i < nU; i++) {
        \\  dv.setFloat32(ux + i * 4, Math.fround(i * 1.5 - 3), true);
        \\  dv.setFloat32(uy + i * 4, Math.fround(-i * 0.75 + 2), true);
        \\  dv.setFloat32(uvx + i * 4, Math.fround(0.5 * i + 1), true);
        \\  dv.setFloat32(uvy + i * 4, Math.fround(-0.25 * i), true);
        \\}
        \\const dtU = Math.fround(-0.125);
        \\simd.simd_integrate_pos_f32(ux, uy, uvx, uvy, nU, dtU);
        \\for (let i = 0; i < nU; i++) {
        \\  const ex = Math.fround(Math.fround(i * 1.5 - 3) + Math.fround(Math.fround(0.5 * i + 1) * dtU));
        \\  const ey = Math.fround(Math.fround(-i * 0.75 + 2) + Math.fround(Math.fround(-0.25 * i) * dtU));
        \\  assert.equal(dv.getFloat32(ux + i * 4, true), ex, `unaligned x[${i}]`);
        \\  assert.equal(dv.getFloat32(uy + i * 4, true), ey, `unaligned y[${i}]`);
        \\}
        \\const uCount = simd.simd_radius_mask_f32(ux, uy, nU, 0.0, 0.0, 10.0, uout);
        \\const uRef = [];
        \\for (let i = 0; i < nU; i++) {
        \\  const px = dv.getFloat32(ux + i * 4, true);
        \\  const py = dv.getFloat32(uy + i * 4, true);
        \\  if (Math.fround(Math.fround(px * px) + Math.fround(py * py)) <= 10.0) uRef.push(i);
        \\}
        \\assert.equal(uCount, uRef.length);
        \\for (let k = 0; k < uCount; k++) {
        \\  assert.equal(dv.getUint32(uout + k * 4, true), uRef[k]);
        \\}
    );

    try runNodeModule(&.{ "node", "--input-type=module" }, script.items);
}
