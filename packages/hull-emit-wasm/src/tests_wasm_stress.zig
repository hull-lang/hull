//! M125 Adversarial WebAssembly 2.0 + SIMD128 Stress Suite (`tests_wasm_stress.zig`).
//! Pure Layer 1 (ZERO `slab_sys`): proves tail-lane non-overread parity across 18 lengths,
//! extreme u8/u16/u32/f32 numerical boundaries, 250k-row multi-table linear memory sizing
//! with zero 16-bit wraparound, and 10x fresh-allocator 32-byte BLAKE3 binary determinism.

const std = @import("std");
const root = @import("root.zig");
const enc = root.wasm_enc;
const physics = root.physics_kernels;
const Blake3 = std.crypto.hash.Blake3;

const ROWS_250K: u32 = 250_000;
const WASM_PAGE_BYTES: u32 = 65_536;
fn align16(off: u32) u32 {
    return (off + 15) & ~@as(u32, 15);
}

// 250k-row 2-table SoA layout: Events(u8,u16,u32) + Bodies(f32 x4, u32) = 6,750,000 B (103 pages).
const OFF_FLAGS: u32 = 0;
const OFF_LAT: u32 = align16(OFF_FLAGS + ROWS_250K);
const OFF_ACTIVE: u32 = align16(OFF_LAT + ROWS_250K * 2);
const OFF_X: u32 = align16(OFF_ACTIVE + ROWS_250K * 4);
const OFF_Y: u32 = align16(OFF_X + ROWS_250K * 4);
const OFF_VX: u32 = align16(OFF_Y + ROWS_250K * 4);
const OFF_VY: u32 = align16(OFF_VX + ROWS_250K * 4);
const OFF_RIDX: u32 = align16(OFF_VY + ROWS_250K * 4);
const SLAB_BYTES_250K: u32 = OFF_RIDX + ROWS_250K * 4;
const SLAB_PAGES_250K: u32 = (SLAB_BYTES_250K + WASM_PAGE_BYTES - 1) / WASM_PAGE_BYTES;

fn blake3Digest(bytes: []const u8) [32]u8 {
    var out: [32]u8 = undefined;
    Blake3.hash(bytes, &out, .{});
    return out;
}

fn appendWasmConst(gpa: std.mem.Allocator, out: *std.ArrayList(u8), name: []const u8, bytes: []const u8) !void {
    try out.appendSlice(gpa, "const ");
    try out.appendSlice(gpa, name);
    try out.appendSlice(gpa, " = new Uint8Array([");
    var num_buf: [8]u8 = undefined;
    for (bytes, 0..) |b, idx| {
        if (idx > 0) try out.append(gpa, ',');
        try out.appendSlice(gpa, std.fmt.bufPrint(&num_buf, "{d}", .{b}) catch unreachable);
    }
    try out.appendSlice(gpa, "]);\n");
}

fn runNode(script: []const u8) !void {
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
        std.debug.print("node stderr: {s}\n", .{err_buf[0..err_len]});
        return error.NodeExecutionFailed;
    }
}

fn emitPhysicsOnlyModule(gpa: std.mem.Allocator) ![]u8 {
    var mod = enc.ModuleBuilder.init(gpa);
    defer mod.deinit();
    const t_int = try mod.addType(.{ .params = &.{ .i32, .i32, .i32, .i32, .i32, .f32 }, .results = &.{} });
    const t_rad = try mod.addType(.{ .params = &.{ .i32, .i32, .i32, .f32, .f32, .f32, .i32 }, .results = &.{.i32} });
    try mod.importMemory("env", "mem", 1, null);
    try mod.addExport("simd_integrate_pos_f32", .func, try mod.addFunction(t_int, try physics.buildIntegratePosF32(gpa)));
    try mod.addExport("simd_radius_mask_f32", .func, try mod.addFunction(t_rad, try physics.buildRadiusMaskF32(gpa)));
    return mod.finish();
}

fn emitConstI32Fn(gpa: std.mem.Allocator, val: i32) ![]u8 {
    var f = enc.FuncBuilder.init(gpa);
    defer f.deinit();
    try f.i32Const(val);
    return f.finishBody(&.{});
}

fn emitSlotBody(gpa: std.mem.Allocator, is_store: bool) ![]u8 {
    var f = enc.FuncBuilder.init(gpa);
    defer f.deinit();
    try f.localGet(0);
    try f.localGet(1);
    try f.i32Const(2);
    try f.i32Shl();
    try f.i32Add();
    if (is_store) {
        try f.localGet(2);
        try f.i32Store(2, 0);
    } else {
        try f.i32Load(2, 0);
    }
    return f.finishBody(&.{});
}

fn emitAppSlabModule(gpa: std.mem.Allocator, hull_bytes: u32) ![]u8 {
    const pages: u32 = (hull_bytes + WASM_PAGE_BYTES - 1) / WASM_PAGE_BYTES;
    var mod = enc.ModuleBuilder.init(gpa);
    defer mod.deinit();
    const t_get = try mod.addType(.{ .params = &.{}, .results = &.{.i32} });
    const t_wr = try mod.addType(.{ .params = &.{ .i32, .i32, .i32 }, .results = &.{} });
    const t_rd = try mod.addType(.{ .params = &.{ .i32, .i32 }, .results = &.{.i32} });
    try mod.addMemory(pages, pages);
    try mod.addExport("memory", .memory, 0);
    try mod.addExport("slab_pages", .func, try mod.addFunction(t_get, try emitConstI32Fn(gpa, @intCast(pages))));
    try mod.addExport("hull_bytes", .func, try mod.addFunction(t_get, try emitConstI32Fn(gpa, @intCast(hull_bytes))));
    try mod.addExport("write_u32_slot", .func, try mod.addFunction(t_wr, try emitSlotBody(gpa, true)));
    try mod.addExport("read_u32_slot", .func, try mod.addFunction(t_rd, try emitSlotBody(gpa, false)));
    return mod.finish();
}

test "stress 1: SIMD128 non-multiple-of-4/8/16 tail-lane edge matrix & flush-end non-overread in live V8" {
    const gpa = std.testing.allocator;
    const wasm_bytes = try root.emitSoaWasmModule(gpa);
    defer gpa.free(wasm_bytes);
    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, "import assert from 'node:assert/strict';\n");
    try appendWasmConst(gpa, &script, "WASM", wasm_bytes);
    try script.appendSlice(gpa,
        \\assert.equal(WebAssembly.validate(WASM), true, 'Wasm spec validate');
        \\const memory = new WebAssembly.Memory({ initial: 2, maximum: 2 });
        \\const { instance } = await WebAssembly.instantiate(WASM, { env: { mem: memory } });
        \\const ex = instance.exports, memBytes = memory.buffer.byteLength, dv = new DataView(memory.buffer);
        \\const fTmp = new Float32Array(1), uTmp = new Uint32Array(fTmp.buffer);
        \\const f32Bits = v => { fTmp[0] = v; return uTmp[0]; };
        \\for (const n of [0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 1023, 1024, 1025]) {
        \\  let s = (0x9E3779B9 ^ (n * 2654435761)) >>> 0;
        \\  const rng = () => { s ^= (s << 13) >>> 0; s ^= s >>> 17; s ^= (s << 5) >>> 0; return s >>> 0; };
        \\  const u8Ptr = memBytes - n; let refZ = 0; // flush-to-end: any 1-byte SIMD overread traps
        \\  for (let i = 0; i < n; i++) { const v = (rng() % 5 === 0) ? 0 : ((rng() & 0xFF) || 1); dv.setUint8(u8Ptr + i, v); if (v === 0) refZ++; }
        \\  assert.equal(ex.simd_count_zero_u8(u8Ptr, n), refZ, `u8 n=${n}`);
        \\  const u16Ptr = memBytes - n * 2, outPtr = 1024, u16Ref = new Uint16Array(n);
        \\  for (let i = 0; i < n; i++) { const v = rng() & 0xFFFF; u16Ref[i] = v; dv.setUint16(u16Ptr + i * 2, v, true); }
        \\  for (const th of [0, 32767, 32768, 65535]) {
        \\    dv.setUint32(outPtr + n * 4, 0xDEADBEEF, true);
        \\    const got = ex.simd_filter_u16_le(u16Ptr, n, th, outPtr); let refC = 0;
        \\    for (let i = 0; i < n; i++) if (u16Ref[i] <= th) { assert.equal(dv.getUint32(outPtr + refC * 4, true), i, `u16 idx n=${n}`); refC++; }
        \\    assert.equal(got, refC, `u16 cnt n=${n} th=${th}`);
        \\    assert.equal(dv.getUint32(outPtr + n * 4, true), 0xDEADBEEF, `u16 guard n=${n}`);
        \\  }
        \\  const f32Ptr = memBytes - n * 4, mmOut = 64; let rMin = Infinity, rMax = -Infinity;
        \\  for (let i = 0; i < n; i++) { const v = Math.fround(((rng() % 10000) - 5000) / 7.5); dv.setFloat32(f32Ptr + i * 4, v, true); rMin = Math.min(rMin, v); rMax = Math.max(rMax, v); }
        \\  ex.simd_minmax_f32(f32Ptr, n, mmOut);
        \\  assert.equal(dv.getUint32(mmOut, true), f32Bits(rMin), `min n=${n}`);
        \\  assert.equal(dv.getUint32(mmOut + 4, true), f32Bits(rMax), `max n=${n}`);
        \\  const vxPtr = memBytes - n * 4, xPtr = 8192, yPtr = 16384, vyPtr = 24576, rOut = 32768;
        \\  dv.setUint32(xPtr + n * 4, 0xCAFEBABE, true); dv.setUint32(yPtr + n * 4, 0xCAFEBABE, true);
        \\  const refX = new Float32Array(n), refY = new Float32Array(n), dt = Math.fround(1 / 60);
        \\  for (let i = 0; i < n; i++) {
        \\    const px = Math.fround(((rng() % 4000) - 2000) / 10), py = Math.fround(((rng() % 4000) - 2000) / 10);
        \\    const vx = Math.fround(((rng() % 200) - 100) / 8), vy = Math.fround(((rng() % 200) - 100) / 8);
        \\    dv.setFloat32(xPtr + i * 4, px, true); dv.setFloat32(yPtr + i * 4, py, true);
        \\    dv.setFloat32(vxPtr + i * 4, vx, true); dv.setFloat32(vyPtr + i * 4, vy, true);
        \\    refX[i] = Math.fround(px + Math.fround(vx * dt)); refY[i] = Math.fround(py + Math.fround(vy * dt));
        \\  }
        \\  ex.simd_integrate_pos_f32(xPtr, yPtr, vxPtr, vyPtr, n, dt);
        \\  for (let i = 0; i < n; i++) {
        \\    assert.equal(dv.getUint32(xPtr + i * 4, true), f32Bits(refX[i]), `int x n=${n} i=${i}`);
        \\    assert.equal(dv.getUint32(yPtr + i * 4, true), f32Bits(refY[i]), `int y n=${n} i=${i}`);
        \\    dv.setFloat32(vxPtr + i * 4, refX[i], true);
        \\  }
        \\  assert.equal(dv.getUint32(xPtr + n * 4, true), 0xCAFEBABE, `x guard n=${n}`);
        \\  assert.equal(dv.getUint32(yPtr + n * 4, true), 0xCAFEBABE, `y guard n=${n}`);
        \\  const cx = Math.fround(-12.5), cy = Math.fround(33.25), r2 = Math.fround(90 * 90);
        \\  const rGot = ex.simd_radius_mask_f32(vxPtr, yPtr, n, cx, cy, r2, rOut); let rRef = 0;
        \\  for (let i = 0; i < n; i++) {
        \\    const dx = Math.fround(refX[i] - cx), dy = Math.fround(refY[i] - cy);
        \\    if (Math.fround(Math.fround(dx * dx) + Math.fround(dy * dy)) <= r2) { assert.equal(dv.getUint32(rOut + rRef * 4, true), i, `rad n=${n}`); rRef++; }
        \\  }
        \\  assert.equal(rGot, rRef, `rad cnt n=${n}`);
        \\}
    );
    try runNode(script.items);
}

test "stress 2: extreme u8/u16/u32/f32 numerical boundaries & sign-bit/ULP/signed-zero traps in live V8" {
    const gpa = std.testing.allocator;
    const wasm_bytes = try root.emitSoaWasmModule(gpa);
    defer gpa.free(wasm_bytes);
    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, "import assert from 'node:assert/strict';\n");
    try appendWasmConst(gpa, &script, "WASM", wasm_bytes);
    try script.appendSlice(gpa,
        \\assert.equal(WebAssembly.validate(WASM), true);
        \\const memory = new WebAssembly.Memory({ initial: 2 });
        \\const { instance } = await WebAssembly.instantiate(WASM, { env: { mem: memory } });
        \\const ex = instance.exports, fTmp = new Float32Array(1), uTmp = new Uint32Array(fTmp.buffer);
        \\const f32Bits = v => { fTmp[0] = v; return uTmp[0]; };
        \\const bitsToF32 = u => { uTmp[0] = u >>> 0; return fTmp[0]; };
        \\const u8Buf = new Uint8Array(memory.buffer, 0, 257);
        \\for (let i = 0; i < 256; i++) u8Buf[i] = i;
        \\u8Buf[256] = 0;
        \\assert.equal(ex.simd_count_zero_u8(0, 256), 1); assert.equal(ex.simd_count_zero_u8(0, 257), 2);
        \\for (const bad of [-1, -16, -2147483648]) assert.equal(ex.simd_count_zero_u8(0, bad), 0);
        \\const u16Vals = [0,1,255,256,32766,32767,32768,32769,65534,65535,0x8000,0x7FFF,0,65535,1,32768,32767,0x8000,65535];
        \\const u16Buf = new Uint16Array(memory.buffer, 512, u16Vals.length), outIdx = new Uint32Array(memory.buffer, 1024, u16Vals.length);
        \\u16Buf.set(u16Vals);
        \\for (const th of [-2147483648, -1, 0, 1, 255, 32766, 32767, 32768, 32769, 65534, 65535, 65536, 2147483647]) {
        \\  const got = ex.simd_filter_u16_le(512, u16Vals.length, th, 1024), ref = [];
        \\  for (let i = 0; i < u16Vals.length; i++) if (u16Vals[i] <= th) ref.push(i);
        \\  assert.equal(got, ref.length, `u16 cnt th=${th}`);
        \\  assert.deepEqual(Array.from(outIdx.subarray(0, got)), ref, `u16 idx th=${th}`);
        \\}
        \\const fIn = new Float32Array(memory.buffer, 2048, 9), fOut = new Float32Array(memory.buffer, 2560, 2);
        \\const minSub = bitsToF32(0x00000001), fltMax = bitsToF32(0x7F7FFFFF);
        \\fIn.set([-0.0, +0.0, -0.0, +0.0, -0.0]); ex.simd_minmax_f32(2048, 5, 2560);
        \\assert.equal(f32Bits(fOut[0]), 0x80000000); assert.equal(f32Bits(fOut[1]), 0x00000000);
        \\fIn.set([-minSub, minSub, -fltMax, fltMax, -0.0, +0.0, -Infinity, Infinity, 42.0]);
        \\ex.simd_minmax_f32(2048, 6, 2560);
        \\assert.equal(f32Bits(fOut[0]), f32Bits(-fltMax)); assert.equal(f32Bits(fOut[1]), f32Bits(fltMax));
        \\ex.simd_minmax_f32(2048, 9, 2560); assert.equal(fOut[0], -Infinity); assert.equal(fOut[1], Infinity);
        \\fIn[2] = NaN; ex.simd_minmax_f32(2048, 5, 2560); assert.equal(Number.isNaN(fOut[0]) && Number.isNaN(fOut[1]), true);
        \\fIn[2] = 0; fIn[4] = NaN; ex.simd_minmax_f32(2048, 5, 2560); assert.equal(Number.isNaN(fOut[0]) && Number.isNaN(fOut[1]), true);
        \\const x = new Float32Array(memory.buffer, 4096, 7), y = new Float32Array(memory.buffer, 4160, 7);
        \\const vx = new Float32Array(memory.buffer, 4224, 7), vy = new Float32Array(memory.buffer, 4288, 7);
        \\const x0 = [-0.0, -100.5, fltMax, -fltMax, minSub, -minSub, 0.0], y0 = [-0.0, 200.25, -fltMax, fltMax, -minSub, minSub, -0.0];
        \\const vx0 = [-0.0, -1.0, fltMax, -fltMax, 1.0, -1.0, 1e20], vy0 = [0.0, 2.0, -fltMax, fltMax, -1.0, 1.0, -1e20];
        \\for (const dt of [-0.0, 0.0, minSub, Math.fround(1e-30), Math.fround(-1e-30), 2.0]) {
        \\  x.set(x0); y.set(y0); vx.set(vx0); vy.set(vy0);
        \\  ex.simd_integrate_pos_f32(4096, 4160, 4224, 4288, 7, dt);
        \\  for (let i = 0; i < 7; i++) {
        \\    assert.equal(f32Bits(x[i]), f32Bits(Math.fround(x0[i] + Math.fround(vx0[i] * dt))), `x dt=${dt} i=${i}`);
        \\    assert.equal(f32Bits(y[i]), f32Bits(Math.fround(y0[i] + Math.fround(vy0[i] * dt))), `y dt=${dt} i=${i}`);
        \\  }
        \\}
        \\const rx = new Float32Array(memory.buffer, 5120, 7), ry = new Float32Array(memory.buffer, 5184, 7), rOut = new Uint32Array(memory.buffer, 5248, 7);
        \\const r2 = Math.fround(25.0), r2B = f32Bits(r2);
        \\rx.set([3.0, -3.0, 0.0, NaN, -5.0, 0.0, bitsToF32(f32Bits(5.0) + 1)]);
        \\ry.set([4.0, -4.0, 0.0, 0.0, -0.0, -0.0, 0.0]);
        \\assert.deepEqual(Array.from(rOut.subarray(0, ex.simd_radius_mask_f32(5120, 5184, 7, 0, 0, r2, 5248))), [0, 1, 2, 4, 5]);
        \\assert.deepEqual(Array.from(rOut.subarray(0, ex.simd_radius_mask_f32(5120, 5184, 7, 0, 0, bitsToF32(r2B - 1), 5248))), [2, 5]);
        \\assert.deepEqual(Array.from(rOut.subarray(0, ex.simd_radius_mask_f32(5120, 5184, 7, 0, 0, bitsToF32(r2B + 1), 5248))), [0, 1, 2, 4, 5]);
        \\assert.deepEqual(Array.from(rOut.subarray(0, ex.simd_radius_mask_f32(5120, 5184, 7, 0, 0, -0.0, 5248))), [2, 5]);
        \\assert.equal(ex.simd_radius_mask_f32(5120, 5184, 7, 0, 0, -minSub, 5248), 0);
        \\assert.equal(ex.simd_radius_mask_f32(5120, 5184, 7, 0, 0, NaN, 5248), 0);
    );
    try runNode(script.items);
}

test "stress 3: 250k-row multi-table linear-memory sizing & high-index no-wraparound proof in live V8" {
    const gpa = std.testing.allocator;
    try std.testing.expectEqual(@as(u32, 6_750_000), SLAB_BYTES_250K);
    try std.testing.expectEqual(@as(u32, 103), SLAB_PAGES_250K);
    try std.testing.expect((SLAB_PAGES_250K - 1) * WASM_PAGE_BYTES < SLAB_BYTES_250K);
    try std.testing.expect(SLAB_PAGES_250K * WASM_PAGE_BYTES >= SLAB_BYTES_250K);

    const app_wasm = try emitAppSlabModule(gpa, SLAB_BYTES_250K);
    defer gpa.free(app_wasm);
    const soa_wasm = try root.emitSoaWasmModule(gpa);
    defer gpa.free(soa_wasm);
    const phys_wasm = try emitPhysicsOnlyModule(gpa);
    defer gpa.free(phys_wasm);

    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, "import assert from 'node:assert/strict';\n");
    try appendWasmConst(gpa, &script, "APP", app_wasm);
    try appendWasmConst(gpa, &script, "SOA", soa_wasm);
    try appendWasmConst(gpa, &script, "PHYS", phys_wasm);
    try script.appendSlice(gpa,
        \\assert.equal(WebAssembly.validate(APP) && WebAssembly.validate(SOA) && WebAssembly.validate(PHYS), true);
        \\const { instance: app } = await WebAssembly.instantiate(APP);
        \\const mem = app.exports.memory;
        \\assert.equal(app.exports.slab_pages(), 103); assert.equal(app.exports.hull_bytes(), 6750000);
        \\assert.equal(mem.buffer.byteLength, 103 * 65536);
        \\const { instance: soa } = await WebAssembly.instantiate(SOA, { env: { mem } });
        \\const { instance: phys } = await WebAssembly.instantiate(PHYS, { env: { mem } });
        \\const ex = soa.exports, N = 250000, LAST = 249999, WRAP = LAST & 0xFFFF;
        \\const OFF_FLAGS = 0, OFF_LAT = 250000, OFF_ACTIVE = 750000;
        \\const OFF_X = 1750000, OFF_Y = 2750000, OFF_VX = 3750000, OFF_VY = 4750000, OFF_RIDX = 5750000;
        \\app.exports.write_u32_slot(OFF_ACTIVE, WRAP, 0x11223344); app.exports.write_u32_slot(OFF_ACTIVE, LAST, 0x55667788);
        \\assert.equal(app.exports.read_u32_slot(OFF_ACTIVE, WRAP) >>> 0, 0x11223344);
        \\assert.equal(app.exports.read_u32_slot(OFF_ACTIVE, LAST) >>> 0, 0x55667788);
        \\app.exports.write_u32_slot(OFF_RIDX, WRAP, 0xAABBCCDD); app.exports.write_u32_slot(OFF_RIDX, LAST, 0x12345678);
        \\assert.equal(app.exports.read_u32_slot(OFF_RIDX, WRAP) >>> 0, 0xAABBCCDD);
        \\assert.equal(app.exports.read_u32_slot(OFF_RIDX, LAST) >>> 0, 0x12345678);
        \\assert.throws(() => app.exports.read_u32_slot(mem.buffer.byteLength, 0), WebAssembly.RuntimeError);
        \\const flags = new Uint8Array(mem.buffer, OFF_FLAGS, N), lat = new Uint16Array(mem.buffer, OFF_LAT, N);
        \\const activeIdx = new Uint32Array(mem.buffer, OFF_ACTIVE, N), rIdx = new Uint32Array(mem.buffer, OFF_RIDX, N);
        \\const x = new Float32Array(mem.buffer, OFF_X, N), y = new Float32Array(mem.buffer, OFF_Y, N);
        \\const vx = new Float32Array(mem.buffer, OFF_VX, N), vy = new Float32Array(mem.buffer, OFF_VY, N);
        \\flags.fill(1); lat.fill(60000); x.fill(500.0); y.fill(500.0); vx.fill(0.0); vy.fill(0.0);
        \\const HITS = [0, 65535, 65536, 131071, 131072, 249998, 249999];
        \\for (const i of HITS) { flags[i] = 0; lat[i] = 42; x[i] = 1.0; y[i] = 2.0; vx[i] = 2.0; vy[i] = 2.0; }
        \\assert.equal(ex.simd_count_zero_u8(OFF_FLAGS, N), HITS.length);
        \\assert.deepEqual(Array.from(activeIdx.subarray(0, ex.simd_filter_u16_le(OFF_LAT, N, 42, OFF_ACTIVE))), HITS);
        \\phys.exports.simd_integrate_pos_f32(OFF_X, OFF_Y, OFF_VX, OFF_VY, N, 1.0);
        \\assert.equal(x[LAST], 3.0); assert.equal(y[LAST], 4.0);
        \\assert.deepEqual(Array.from(rIdx.subarray(0, phys.exports.simd_radius_mask_f32(OFF_X, OFF_Y, N, 0, 0, 25.0, OFF_RIDX))), HITS);
    );
    try runNode(script.items);
}

test "stress 4: 10x fresh-allocator 32-byte BLAKE3 determinism across all Wasm modules & bridge" {
    const gpa = std.testing.allocator;
    var refs: [4]?[]u8 = .{ null, null, null, null };
    defer for (refs) |r| if (r) |b| gpa.free(b);
    var ref_hashes: [4][32]u8 = undefined;

    for (0..10) |iter| {
        var dbg: std.heap.DebugAllocator(.{}) = .init;
        {
            const a = dbg.allocator();
            const soa = try root.emitSoaWasmModule(a);
            defer a.free(soa);
            const phys = try emitPhysicsOnlyModule(a);
            defer a.free(phys);
            const slab = try emitAppSlabModule(a, SLAB_BYTES_250K);
            defer a.free(slab);
            const js = try root.emitWasmBridgeJs(a, soa);
            defer a.free(js);

            const arts: [4][]const u8 = .{ soa, phys, slab, js };
            for (arts, 0..) |bytes, k| {
                const digest = blake3Digest(bytes);
                if (iter == 0) {
                    if (k < 3) try std.testing.expectEqualSlices(u8, &enc.WASM_MAGIC_VERSION, bytes[0..8]);
                    refs[k] = try gpa.dupe(u8, bytes);
                    ref_hashes[k] = digest;
                } else {
                    try std.testing.expectEqualSlices(u8, &ref_hashes[k], &digest);
                    try std.testing.expectEqualSlices(u8, refs[k].?, bytes);
                }
            }
        }
        try std.testing.expectEqual(std.heap.Check.ok, dbg.deinit());
    }
}
