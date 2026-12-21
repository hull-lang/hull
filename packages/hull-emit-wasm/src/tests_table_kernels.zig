//! Live Node V8 WebAssembly.validate + bit-exact parity tests for Experiment 02
//! production SIMD128 kernels: `simd_filter_u8_eq` and `simd_sum_minmax_f32`.

const std = @import("std");
const root = @import("root.zig");

fn runNodeModule(stdin_data: []const u8) !void {
    var child = try std.process.spawn(std.testing.io, .{
        .argv = &.{ "node", "--input-type=module" },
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

test "emitted .wasm contains 0xFD SIMD128 opcodes (f32x4.pmin/pmax/add, i8x16.eq/bitmask) and stays < 2.5 KB" {
    const gpa = std.testing.allocator;
    const wasm = try root.emitSoaWasmModule(gpa);
    defer gpa.free(wasm);

    try std.testing.expect(wasm.len < 2560);
    // Verify LEB128-encoded 0xFD SIMD128 instruction sequences are present in emitted bytecode:
    // f32x4.pmin (0xFD 0xEA 0x01), f32x4.pmax (0xFD 0xEB 0x01), f32x4.add (0xFD 0xE4 0x01),
    // i8x16.eq (0xFD 0x23), i8x16.bitmask (0xFD 0x64).
    try std.testing.expect(std.mem.indexOf(u8, wasm, &.{ 0xFD, 0xEA, 0x01 }) != null);
    try std.testing.expect(std.mem.indexOf(u8, wasm, &.{ 0xFD, 0xEB, 0x01 }) != null);
    try std.testing.expect(std.mem.indexOf(u8, wasm, &.{ 0xFD, 0xE4, 0x01 }) != null);
    try std.testing.expect(std.mem.indexOf(u8, wasm, &.{ 0xFD, 0x23 }) != null);
    try std.testing.expect(std.mem.indexOf(u8, wasm, &.{ 0xFD, 0x64 }) != null);
    try std.testing.expect(std.mem.indexOf(u8, wasm, "simd_filter_u8_eq") != null);
    try std.testing.expect(std.mem.indexOf(u8, wasm, "simd_sum_minmax_f32") != null);
}

test "live Node V8: simd_filter_u8_eq bit-exact over 65,536 rows (25% & 50% selectivity, order & identity, tails < 16)" {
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
        \\const memory = new WebAssembly.Memory({ initial: 32, maximum: 32 }); // 2 MiB exact
        \\const simd = createSoaSimd(memory);
        \\assert.equal(typeof simd.simd_filter_u8_eq, "function");
        \\assert.equal(typeof simd.simd_sum_minmax_f32, "function");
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
        \\function verifyFilterU8(n, selectivityMod, target, useOrder, unalignedShift) {
        \\  const rand = xorshift32(0x13579BDF ^ (n * 17) ^ (selectivityMod << 8) ^ target ^ (useOrder ? 0x55 : 0));
        \\  const flagsPtr = 64 + unalignedShift;
        \\  const orderPtr = useOrder ? (((flagsPtr + n + 31) & ~15) + unalignedShift * 4) : 0;
        \\  const outPtr = (((useOrder ? orderPtr + n * 4 : flagsPtr + n) + 31) & ~15) + unalignedShift * 4;
        \\
        \\  const flags = new Uint8Array(memory.buffer, flagsPtr, n);
        \\  const order = useOrder ? new Uint32Array(memory.buffer, orderPtr, n) : null;
        \\  const out = new Uint32Array(memory.buffer, outPtr, n);
        \\  const guard = new Uint32Array(memory.buffer, outPtr + n * 4, 2);
        \\  guard[0] = 0xDEADBEEF;
        \\  guard[1] = 0xCAFEBABE;
        \\
        \\  for (let i = 0; i < n; i++) {
        \\    const r = rand();
        \\    // selectivityMod === 4 => ~25% matches, selectivityMod === 2 => ~50% matches
        \\    const match = (r % selectivityMod) === 0;
        \\    flags[i] = match ? target : ((target + 1 + (r % 254)) & 0xFF);
        \\    if (order) order[i] = ((n - 1 - i) ^ 0xA5A5) >>> 0;
        \\  }
        \\
        \\  const got = simd.simd_filter_u8_eq(flagsPtr, orderPtr, outPtr, n, target);
        \\  let refCount = 0;
        \\  for (let i = 0; i < n; i++) {
        \\    if (flags[i] === target) {
        \\      const expectedIdx = order ? order[i] : i;
        \\      assert.equal(out[refCount], expectedIdx,
        \\        `u8 filter idx mismatch n=${n} mod=${selectivityMod} order=${useOrder} k=${refCount}`);
        \\      refCount++;
        \\    }
        \\  }
        \\  assert.equal(got, refCount, `u8 filter count mismatch n=${n} mod=${selectivityMod} order=${useOrder}`);
        \\  assert.equal(guard[0], 0xDEADBEEF, `guard[0] overwritten n=${n}`);
        \\  assert.equal(guard[1], 0xCAFEBABE, `guard[1] overwritten n=${n}`);
        \\  return got;
        \\}
        \\
        \\// 1. 65,536-row benchmark scale: 25% selectivity (mod=4) and 50% selectivity (mod=2), identity & order[]
        \\const c25Id = verifyFilterU8(65536, 4, 1, false, 0);
        \\const c25Ord = verifyFilterU8(65536, 4, 1, true, 0);
        \\const c50Id = verifyFilterU8(65536, 2, 0, false, 0);
        \\const c50Ord = verifyFilterU8(65536, 2, 255, true, 0);
        \\assert.ok(c25Id > 15500 && c25Id < 17200, `expected ~25% of 65536, got ${c25Id}`);
        \\assert.ok(c25Ord > 15500 && c25Ord < 17200, `expected ~25% of 65536, got ${c25Ord}`);
        \\assert.ok(c50Id > 32000 && c50Id < 33600, `expected ~50% of 65536, got ${c50Id}`);
        \\assert.ok(c50Ord > 32000 && c50Ord < 33600, `expected ~50% of 65536, got ${c50Ord}`);
        \\// 65,536 + 7 non-multiple-of-16 tail
        \\verifyFilterU8(65543, 4, 7, false, 1);
        \\verifyFilterU8(65543, 2, 200, true, 3);
        \\
        \\// 2. Exhaustive tail < 16 and boundary lengths (aligned & unaligned)
        \\for (const n of [0, 1, 2, 3, 4, 7, 8, 9, 14, 15, 16, 17, 31, 32, 33, 63, 64, 65]) {
        \\  verifyFilterU8(n, 4, 1, false, 0);
        \\  verifyFilterU8(n, 2, 1, true, 0);
        \\  verifyFilterU8(n, 2, 255, false, 3);
        \\  verifyFilterU8(n, 4, 0, true, 1);
        \\}
        \\
        \\// 3. Flush-to-end non-overread (any 1-byte SIMD overread traps in V8) + every single lane 0..15 + invalid targets/len
        \\const memBytes = memory.buffer.byteLength;
        \\const dv = new DataView(memory.buffer);
        \\for (const n of [0, 1, 7, 15, 16, 17, 31, 33]) {
        \\  const fPtr = memBytes - n;
        \\  const oPtr = 4096;
        \\  const ordPtr = 8192;
        \\  for (let i = 0; i < n; i++) {
        \\    dv.setUint8(fPtr + i, (i & 1) === 0 ? 42 : 99);
        \\    dv.setUint32(ordPtr + i * 4, 1000 + i, true);
        \\  }
        \\  const g0 = simd.simd_filter_u8_eq(fPtr, 0, oPtr, n, 42);
        \\  const g1 = simd.simd_filter_u8_eq(fPtr, ordPtr, oPtr, n, 42);
        \\  const expectLen = Math.ceil(n / 2);
        \\  assert.equal(g0, expectLen);
        \\  assert.equal(g1, expectLen);
        \\  for (let k = 0; k < expectLen; k++) assert.equal(dv.getUint32(oPtr + k * 4, true), 1000 + k * 2);
        \\}
        \\// Single-bit lane isolation across all 16 lanes of a v128
        \\const laneFlags = new Uint8Array(memory.buffer, 16384, 16);
        \\const laneOut = new Uint32Array(memory.buffer, 16448, 16);
        \\for (let lane = 0; lane < 16; lane++) {
        \\  laneFlags.fill(0);
        \\  laneFlags[lane] = 0xAB;
        \\  assert.equal(simd.simd_filter_u8_eq(16384, 0, 16448, 16, 0xAB), 1);
        \\  assert.equal(laneOut[0], lane);
        \\}
        \\// Out-of-range targets and len <= 0
        \\assert.equal(simd.simd_filter_u8_eq(16384, 0, 16448, 0, 0), 0);
        \\assert.equal(simd.simd_filter_u8_eq(16384, 0, 16448, -16, 0), 0);
        \\assert.equal(simd.simd_filter_u8_eq(16384, 0, 16448, 16, -1), 0);
        \\assert.equal(simd.simd_filter_u8_eq(16384, 0, 16448, 16, 256), 0);
        \\assert.equal(simd.simd_filter_u8_eq(16384, 0, 16448, 16, 0x1AB), 0);
    );

    try runNodeModule(script.items);
}

test "live Node V8: simd_sum_minmax_f32 bit-exact over 65,536 rows + tails, flush-end, and edge cases" {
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
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const memory = new WebAssembly.Memory({ initial: 16, maximum: 16 }); // 1 MiB exact
        \\const simd = createSoaSimd(memory);
        \\
        \\const fTmp = new Float32Array(1);
        \\const uTmp = new Uint32Array(fTmp.buffer);
        \\const f32Bits = (v) => { fTmp[0] = v; return uTmp[0]; };
        \\const bitsToF32 = (u) => { uTmp[0] = u >>> 0; return fTmp[0]; };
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
        \\function jsSumMinMaxF32(vals) {
        \\  const n = vals.length;
        \\  if (n === 0) return [0, 0, 0];
        \\  let sum = 0;
        \\  let min = vals[0];
        \\  let max = min;
        \\  for (let i = 0; i < n; i++) {
        \\    const x = vals[i];
        \\    sum += x;
        \\    if (x < min) min = x;
        \\    if (x > max) max = x;
        \\  }
        \\  return [Math.fround(sum), min, max];
        \\}
        \\
        \\function verifySumMinMax(n, shiftElements) {
        \\  const rand = xorshift32(0x2468ACE1 ^ (n * 31) ^ (shiftElements << 12));
        \\  const outPtr = 64;
        \\  const valsPtr = 128 + shiftElements * 4;
        \\  const vals = new Float32Array(memory.buffer, valsPtr, n);
        \\  const out = new Float32Array(memory.buffer, outPtr, 3);
        \\  const guard = new Uint32Array(memory.buffer, outPtr + 12, 1);
        \\  guard[0] = 0xDEADBEEF;
        \\
        \\  // Dyadic k * 0.25 with k in [-16, 16]: every partial f32 sum stays exact (< 2^24)
        \\  for (let i = 0; i < n; i++) {
        \\    const k = (rand() % 33) - 16;
        \\    vals[i] = k * 0.25;
        \\  }
        \\
        \\  const [refSum, refMin, refMax] = jsSumMinMaxF32(vals);
        \\  simd.simd_sum_minmax_f32(valsPtr, n, outPtr);
        \\
        \\  assert.equal(f32Bits(out[0]), f32Bits(refSum), `sum bit mismatch n=${n} shift=${shiftElements}: got=${out[0]} ref=${refSum}`);
        \\  assert.equal(f32Bits(out[1]), f32Bits(refMin), `min bit mismatch n=${n} shift=${shiftElements}: got=${out[1]} ref=${refMin}`);
        \\  assert.equal(f32Bits(out[2]), f32Bits(refMax), `max bit mismatch n=${n} shift=${shiftElements}: got=${out[2]} ref=${refMax}`);
        \\  assert.equal(guard[0], 0xDEADBEEF, `out guard overwritten n=${n}`);
        \\}
        \\
        \\// 1. 65,536-row benchmark scale + 65,543 non-multiple-of-16 tail
        \\verifySumMinMax(65536, 0);
        \\verifySumMinMax(65536, 1);
        \\verifySumMinMax(65543, 0);
        \\verifySumMinMax(65543, 3);
        \\
        \\// 2. All tail combinations across 16-wide, 4-wide, and 1-wide scalar paths
        \\for (const n of [0, 1, 2, 3, 4, 5, 7, 8, 9, 12, 15, 16, 17, 19, 20, 23, 31, 32, 33, 63, 64, 65]) {
        \\  verifySumMinMax(n, 0);
        \\  verifySumMinMax(n, 3);
        \\}
        \\
        \\// 3. Flush-to-end non-overread + truly byte-unaligned (+1 byte) DataView test
        \\const memBytes = memory.buffer.byteLength;
        \\const dv = new DataView(memory.buffer);
        \\for (const n of [0, 1, 3, 4, 7, 15, 16, 17, 21, 33]) {
        \\  const vPtr = memBytes - n * 4;
        \\  const refArr = new Float32Array(n);
        \\  for (let i = 0; i < n; i++) {
        \\    const v = ((i % 17) - 8) * 0.5;
        \\    refArr[i] = v;
        \\    dv.setFloat32(vPtr + i * 4, v, true);
        \\  }
        \\  const [rs, rmin, rmax] = jsSumMinMaxF32(refArr);
        \\  simd.simd_sum_minmax_f32(vPtr, n, 64);
        \\  assert.equal(dv.getUint32(64, true), f32Bits(rs), `flush sum n=${n}`);
        \\  assert.equal(dv.getUint32(68, true), f32Bits(rmin), `flush min n=${n}`);
        \\  assert.equal(dv.getUint32(72, true), f32Bits(rmax), `flush max n=${n}`);
        \\}
        \\const uPtr = 4097, uOut = 4501;
        \\const uRef = new Float32Array(19);
        \\for (let i = 0; i < 19; i++) {
        \\  uRef[i] = (i - 9) * 0.25;
        \\  dv.setFloat32(uPtr + i * 4, uRef[i], true);
        \\}
        \\const [us, umin, umax] = jsSumMinMaxF32(uRef);
        \\simd.simd_sum_minmax_f32(uPtr, 19, uOut);
        \\assert.equal(dv.getUint32(uOut, true), f32Bits(us));
        \\assert.equal(dv.getUint32(uOut + 4, true), f32Bits(umin));
        \\assert.equal(dv.getUint32(uOut + 8, true), f32Bits(umax));
        \\
        \\// 4. Edge cases: len <= 0, single -0.0, extremes (FLT_MAX, min subnormal, +/-Inf)
        \\const edgeIn = new Float32Array(memory.buffer, 8192, 17);
        \\const edgeOut = new Float32Array(memory.buffer, 8448, 3);
        \\simd.simd_sum_minmax_f32(8192, -5, 8448);
        \\assert.deepEqual(Array.from(edgeOut), [0, 0, 0]);
        \\edgeIn[0] = -0.0;
        \\simd.simd_sum_minmax_f32(8192, 1, 8448);
        \\assert.equal(f32Bits(edgeOut[0]), 0x00000000);
        \\assert.equal(f32Bits(edgeOut[1]), 0x80000000);
        \\assert.equal(f32Bits(edgeOut[2]), 0x80000000);
        \\const minSub = bitsToF32(0x00000001), fltMax = bitsToF32(0x7F7FFFFF);
        \\edgeIn.fill(0);
        \\edgeIn[0] = minSub; edgeIn[5] = -fltMax; edgeIn[11] = fltMax; edgeIn[16] = -minSub;
        \\simd.simd_sum_minmax_f32(8192, 17, 8448);
        \\assert.equal(f32Bits(edgeOut[1]), f32Bits(-fltMax));
        \\assert.equal(f32Bits(edgeOut[2]), f32Bits(fltMax));
        \\edgeIn[3] = -Infinity; edgeIn[14] = Infinity;
        \\simd.simd_sum_minmax_f32(8192, 17, 8448);
        \\assert.equal(edgeOut[1], -Infinity);
        \\assert.equal(edgeOut[2], Infinity);
    );

    try runNodeModule(script.items);
}
