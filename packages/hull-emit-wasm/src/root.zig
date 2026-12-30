//! Pure Layer 1 `hull-emit-wasm` package.
//! Emits spec-valid WebAssembly 2.0 + SIMD128 binary bytecode (`.wasm`) directly
//! from Zig with ZERO external dependencies, ZERO LLVM/clang/binaryen, and ZERO `slab_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");

pub const wasm_enc = @import("wasm_enc.zig");
pub const wasm_enc_ext = @import("wasm_enc_ext.zig");
pub const wasm_math_helpers = @import("wasm_math_helpers.zig");
pub const wasm_math_ext = @import("wasm_math_ext.zig");
pub const soa_kernels = @import("soa_kernels.zig");
pub const physics_kernels = @import("physics_kernels.zig");
pub const table_kernels = @import("table_kernels.zig");
pub const wasm_prog_ir = @import("wasm_prog_ir.zig");
pub const wasm_prog_emit = @import("wasm_prog_emit.zig");
pub const wasm_prog_bridge = @import("wasm_prog_bridge.zig");
pub const wasm_prog_dts = @import("wasm_prog_dts.zig");
pub const wgsl_structs = @import("wgsl_structs.zig");
pub const wgsl_shared_fn = @import("wgsl_shared_fn.zig");
pub const wgsl_compute_fn = @import("wgsl_compute_fn.zig");
pub const wgsl_tune = @import("wgsl_tune.zig");
pub const wgsl_render_fn = @import("wgsl_render_fn.zig");
pub const wasm_prog_hash = @import("wasm_prog_hash.zig");
pub const wasm_prog_prune = @import("wasm_prog_prune.zig");
pub const wasm_tune = @import("wasm_tune.zig");

pub const CompileDiag = wasm_prog_emit.CompileDiag;
pub const CompileOptions = wasm_prog_emit.CompileOptions;
pub const ProgramWasmBundle = wasm_prog_emit.ProgramWasmBundle;
pub const ResolvedTuneSpace = wasm_tune.ResolvedTuneSpace;

/// Emits strict, zero-`any` TypeScript definitions (`program.d.ts`) from `SlabLayout` and `ProgFunc`.
pub fn emitProgramDts(
    gpa: std.mem.Allocator,
    layout: *const wasm_prog_ir.SlabLayout,
    funcs: []const wasm_prog_ir.ProgFunc,
) ![]u8 {
    return wasm_prog_dts.emitProgramDts(gpa, layout, funcs);
}

/// Emits canonical WGSL `struct` definitions matching `SlabLayout` byte offsets 1-for-1.
pub fn emitWgslStructs(gpa: std.mem.Allocator, layout: *const wasm_prog_ir.SlabLayout) ![]u8 {
    return wgsl_structs.emitWgslStructs(gpa, layout);
}

/// Emits canonical WGSL `struct` definitions PLUS all `@shared fn` definitions in `unit`.
pub fn emitWgslStructsWithShared(
    gpa: std.mem.Allocator,
    layout: *const wasm_prog_ir.SlabLayout,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    diag_out: ?*CompileDiag,
) ![]u8 {
    return wgsl_structs.emitWgslStructsWithShared(gpa, layout, source, unit, diag_out);
}

/// Emits self-contained WGSL compute shaders (`compute.wgsl`) for `@compute fn` declarations.
pub fn emitComputeWgsl(gpa: std.mem.Allocator, layout: *const wasm_prog_ir.SlabLayout, source: []const u8, unit: *const syntax.ParsedUnit, opts: wgsl_compute_fn.EmitComputeOptions, diag_out: ?*CompileDiag) !?[]u8 {
    return wgsl_compute_fn.emitComputeWgsl(gpa, layout, source, unit, opts, diag_out);
}

/// Emits self-contained WGSL 3D render shaders (`render.wgsl`) for `@vertex`/`@fragment fn` declarations.
pub fn emitRenderWgsl(gpa: std.mem.Allocator, layout: *const wasm_prog_ir.SlabLayout, source: []const u8, unit: *const syntax.ParsedUnit, diag_out: ?*CompileDiag) !?[]u8 {
    return wgsl_render_fn.emitRenderWgsl(gpa, layout, source, unit, diag_out);
}

/// Returns true if `unit` declares any top-level `action` or `fn` bodies compilable to Wasm32.
pub fn hasProgramFunctions(source: []const u8, unit: *const syntax.ParsedUnit) bool {
    return wasm_prog_ir.hasProgramFunctions(source, unit);
}

/// Compiles all top-level `.hull` `action`/`fn` declarations and SoA tables directly to
/// WebAssembly 2.0 binary bytecode + zero-dependency ESM JS bridge (`program.js`).
pub fn compileProgramWasm(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir_mod: *const ir.IrModule,
) !ProgramWasmBundle {
    return wasm_prog_emit.compileProgramWasm(gpa, source, unit, ir_mod);
}

/// Same as `compileProgramWasm`, populating `diag_out` on compilation failure.
pub fn compileProgramWasmWithDiag(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, ir_mod: *const ir.IrModule, diag_out: ?*CompileDiag) !ProgramWasmBundle {
    return wasm_prog_emit.compileProgramWasmWithDiag(gpa, source, unit, ir_mod, diag_out);
}
pub fn compileProgramWasmWithOptions(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, ir_mod: *const ir.IrModule, opts: CompileOptions, diag_out: ?*CompileDiag) !ProgramWasmBundle {
    return wasm_prog_emit.compileProgramWasmWithOptions(gpa, source, unit, ir_mod, opts, diag_out);
}

/// Emits the complete spec-valid WebAssembly 2.0 + SIMD128 SoA compute module.
/// Caller owns the returned bytes and must free with `gpa.free`.
pub fn emitSoaWasmModule(gpa: std.mem.Allocator) ![]u8 {
    return soa_kernels.emitSoaWasmModule(gpa);
}

/// Emits a zero-dependency ES module bridge that inlines `wasm_bytes` as a raw
/// `Uint8Array`, compiles `WebAssembly.Module` synchronously, and instantiates
/// the SIMD128 kernels over a caller-provided shared `WebAssembly.Memory`.
pub fn emitWasmBridgeJs(gpa: std.mem.Allocator, wasm_bytes: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try out.appendSlice(gpa,
        \\// Generated by hull-emit-wasm (WebAssembly 2.0 + SIMD128, zero-copy SoA slab)
        \\export const WASM_BYTES = new Uint8Array([
    );

    var num_buf: [8]u8 = undefined;
    for (wasm_bytes, 0..) |b, idx| {
        if (idx > 0) try out.append(gpa, ',');
        const digits = std.fmt.bufPrint(&num_buf, "{d}", .{b}) catch unreachable;
        try out.appendSlice(gpa, digits);
    }

    try out.appendSlice(gpa,
        \\]);
        \\export const WASM_MODULE = new WebAssembly.Module(WASM_BYTES);
        \\
        \\export function createSoaSimd(memory) {
        \\  const instance = new WebAssembly.Instance(WASM_MODULE, { env: { mem: memory } });
        \\  const ex = instance.exports;
        \\  return {
        \\    memory,
        \\    wasmBytes: WASM_BYTES,
        \\    simd_count_zero_u8: ex.simd_count_zero_u8,
        \\    simd_minmax_f32: ex.simd_minmax_f32,
        \\    simd_filter_u16_le: ex.simd_filter_u16_le,
        \\    simd_integrate_pos_f32: ex.simd_integrate_pos_f32,
        \\    simd_radius_mask_f32: ex.simd_radius_mask_f32,
        \\    simd_filter_u8_eq: ex.simd_filter_u8_eq,
        \\    simd_sum_minmax_f32: ex.simd_sum_minmax_f32,
        \\  };
        \\}
        \\
    );

    return out.toOwnedSlice(gpa);
}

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

test "LEB128 unsigned and signed boundary encodings" {
    const gpa = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);

    try wasm_enc.writeUleb128(gpa, &buf, 0);
    try std.testing.expectEqualSlices(u8, &.{0x00}, buf.items);
    buf.clearRetainingCapacity();

    try wasm_enc.writeUleb128(gpa, &buf, 127);
    try std.testing.expectEqualSlices(u8, &.{0x7F}, buf.items);
    buf.clearRetainingCapacity();

    try wasm_enc.writeUleb128(gpa, &buf, 128);
    try std.testing.expectEqualSlices(u8, &.{ 0x80, 0x01 }, buf.items);
    buf.clearRetainingCapacity();

    try wasm_enc.writeUleb128(gpa, &buf, 0xE8);
    try std.testing.expectEqualSlices(u8, &.{ 0xE8, 0x01 }, buf.items);
    buf.clearRetainingCapacity();

    try wasm_enc.writeSleb128(gpa, &buf, -1);
    try std.testing.expectEqualSlices(u8, &.{0x7F}, buf.items);
    buf.clearRetainingCapacity();

    try wasm_enc.writeSleb128(gpa, &buf, -16);
    try std.testing.expectEqualSlices(u8, &.{0x70}, buf.items);
    buf.clearRetainingCapacity();

    try wasm_enc.writeSleb128(gpa, &buf, -65);
    try std.testing.expectEqualSlices(u8, &.{ 0xBF, 0x7F }, buf.items);
    buf.clearRetainingCapacity();

    try wasm_enc.writeSleb128(gpa, &buf, 65535);
    try std.testing.expectEqualSlices(u8, &.{ 0xFF, 0xFF, 0x03 }, buf.items);
}

test "emitSoaWasmModule magic, version, compact size (< 2.5 KB), determinism, zero leaks" {
    const gpa = std.testing.allocator;
    const wasm_a = try emitSoaWasmModule(gpa);
    defer gpa.free(wasm_a);
    const wasm_b = try emitSoaWasmModule(gpa);
    defer gpa.free(wasm_b);

    try std.testing.expect(wasm_a.len >= 8);
    try std.testing.expect(wasm_a.len < 2560);
    try std.testing.expectEqualSlices(u8, &wasm_enc.WASM_MAGIC_VERSION, wasm_a[0..8]);
    try std.testing.expectEqualSlices(u8, wasm_a, wasm_b);
}

test "emitWasmBridgeJs syntax check and zero-dependency structure" {
    const gpa = std.testing.allocator;
    const wasm_bytes = try emitSoaWasmModule(gpa);
    defer gpa.free(wasm_bytes);

    const js = try emitWasmBridgeJs(gpa, wasm_bytes);
    defer gpa.free(js);

    try std.testing.expect(std.mem.indexOf(u8, js, "export const WASM_BYTES = new Uint8Array([0,97,115,109,1,0,0,0,") != null);
    try std.testing.expect(std.mem.indexOf(u8, js, "export const WASM_MODULE = new WebAssembly.Module(WASM_BYTES);") != null);
    try std.testing.expect(std.mem.indexOf(u8, js, "export function createSoaSimd(memory)") != null);
    try runNodeModule(&.{ "node", "--input-type=module", "--check" }, js);
}

test "live Node WebAssembly.validate + exact numerical parity on edge cases and 250,007 rows" {
    const gpa = std.testing.allocator;
    const wasm_bytes = try emitSoaWasmModule(gpa);
    defer gpa.free(wasm_bytes);
    const bridge_js = try emitWasmBridgeJs(gpa, wasm_bytes);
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
        \\// Shared 8 MiB WebAssembly.Memory backing Slab SoA columns (zero copy)
        \\const memory = new WebAssembly.Memory({ initial: 128 });
        \\const simd = createSoaSimd(memory);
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
        \\function verifySize(n, unalignedShift) {
        \\  const rand = xorshift32(0x9E3779B9 ^ n ^ (unalignedShift << 4));
        \\  const flagsPtr = 64 + unalignedShift;
        \\  const valuesPtr = ((flagsPtr + n + 31) & ~15) + (unalignedShift * 4);
        \\  const outMinMaxPtr = ((valuesPtr + n * 4 + 31) & ~15);
        \\  const latPtr = outMinMaxPtr + 64 + (unalignedShift * 2);
        \\  const outIdxPtr = ((latPtr + n * 2 + 31) & ~15);
        \\
        \\  const flags = new Uint8Array(memory.buffer, flagsPtr, n);
        \\  const values = new Float32Array(memory.buffer, valuesPtr, n);
        \\  const outMinMax = new Float32Array(memory.buffer, outMinMaxPtr, 2);
        \\  const lat = new Uint16Array(memory.buffer, latPtr, n);
        \\  const outIdx = new Uint32Array(memory.buffer, outIdxPtr, n);
        \\
        \\  let refZero = 0;
        \\  let refMin = Infinity;
        \\  let refMax = -Infinity;
        \\  for (let i = 0; i < n; i++) {
        \\    const r = rand();
        \\    const f = (r & 3) === 0 ? 0 : (r & 0xFF) || 1;
        \\    flags[i] = f;
        \\    if (f === 0) refZero++;
        \\
        \\    const fv = Math.fround(((r % 200000) - 100000) / 13.75);
        \\    values[i] = fv;
        \\    if (fv < refMin) refMin = fv;
        \\    if (fv > refMax) refMax = fv;
        \\
        \\    lat[i] = r & 0xFFFF;
        \\  }
        \\
        \\  const gotZero = simd.simd_count_zero_u8(flagsPtr, n);
        \\  assert.equal(gotZero, refZero, `count_zero mismatch at n=${n}`);
        \\
        \\  simd.simd_minmax_f32(valuesPtr, n, outMinMaxPtr);
        \\  assert.equal(outMinMax[0], refMin, `min mismatch at n=${n}`);
        \\  assert.equal(outMinMax[1], refMax, `max mismatch at n=${n}`);
        \\
        \\  for (const thresh of [-5, 0, 120, 32767, 32768, 50000, 65535, 99999]) {
        \\    const gotCount = simd.simd_filter_u16_le(latPtr, n, thresh, outIdxPtr);
        \\    let refCount = 0;
        \\    for (let i = 0; i < n; i++) {
        \\      if (lat[i] <= thresh) {
        \\        assert.equal(outIdx[refCount], i, `idx mismatch at n=${n} thresh=${thresh} k=${refCount}`);
        \\        refCount++;
        \\      }
        \\    }
        \\    assert.equal(gotCount, refCount, `filter count mismatch at n=${n} thresh=${thresh}`);
        \\  }
        \\}
        \\
        \\for (const n of [0, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 31, 32, 33, 127, 128, 129]) {
        \\  verifySize(n, 0);
        \\  verifySize(n, 3);
        \\}
        \\verifySize(250000, 0);
        \\verifySize(250007, 0);
        \\verifySize(250007, 1);
    );

    try runNodeModule(&.{ "node", "--input-type=module" }, script.items);
}

test "ModuleBuilder owned memory section + export validates in Node V8" {
    const gpa = std.testing.allocator;
    var mod = wasm_enc.ModuleBuilder.init(gpa);
    defer mod.deinit();

    const t_fn = try mod.addType(.{ .params = &.{}, .results = &.{.i32} });
    try mod.addMemory(1, 4);

    var f = wasm_enc.FuncBuilder.init(gpa);
    defer f.deinit();
    try f.i32Const(42);
    const body = try f.finishBody(&.{});
    const fn_idx = try mod.addFunction(t_fn, body);

    try mod.addExport("memory", .memory, 0);
    try mod.addExport("answer", .func, fn_idx);

    const bytes = try mod.finish();
    defer gpa.free(bytes);

    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, "import assert from 'node:assert/strict'; const b = new Uint8Array([");
    var num_buf: [8]u8 = undefined;
    for (bytes, 0..) |byte, idx| {
        if (idx > 0) try script.append(gpa, ',');
        const digits = std.fmt.bufPrint(&num_buf, "{d}", .{byte}) catch unreachable;
        try script.appendSlice(gpa, digits);
    }
    try script.appendSlice(gpa, "]); assert.equal(WebAssembly.validate(b), true); const inst = new WebAssembly.Instance(new WebAssembly.Module(b)); assert.equal(inst.exports.answer(), 42); assert.equal(inst.exports.memory.buffer.byteLength, 65536);\n");

    try runNodeModule(&.{ "node", "--input-type=module" }, script.items);
}

test "live Node SIMD128 extreme edge cases: all-zero, all-nonzero, subnormal/neg f32, u16 boundary" {
    const gpa = std.testing.allocator;
    const wasm_bytes = try emitSoaWasmModule(gpa);
    defer gpa.free(wasm_bytes);
    const bridge_js = try emitWasmBridgeJs(gpa, wasm_bytes);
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
        \\// All-zero and all-0xFF u8 arrays (length 73 = 4*16 + 9)
        \\const u8View = new Uint8Array(memory.buffer, 0, 73);
        \\u8View.fill(0);
        \\assert.equal(simd.simd_count_zero_u8(0, 73), 73);
        \\assert.equal(simd.simd_count_zero_u8(0, -10), 0);
        \\u8View.fill(0xFF);
        \\assert.equal(simd.simd_count_zero_u8(0, 73), 0);
        \\
        \\// f32 edge cases: len=0 (+Inf/-Inf), subnormals, negatives, single element
        \\const f32Out = new Float32Array(memory.buffer, 256, 2);
        \\simd.simd_minmax_f32(512, 0, 256);
        \\assert.equal(f32Out[0], Infinity);
        \\assert.equal(f32Out[1], -Infinity);
        \\const f32In = new Float32Array(memory.buffer, 512, 9);
        \\f32In.set([-0.0, -1e-40, 1e-40, -99999.5, 0.0, 42.25, -99999.5, 1e30, -1e30]);
        \\simd.simd_minmax_f32(512, 9, 256);
        \\assert.equal(f32Out[0], Math.fround(-1e30));
        \\assert.equal(f32Out[1], Math.fround(1e30));
        \\simd.simd_minmax_f32(512, 1, 256);
        \\assert.equal(Object.is(f32Out[0], -0.0), true);
        \\assert.equal(Object.is(f32Out[1], -0.0), true);
        \\
        \\// u16 unsigned boundary (32767 vs 32768 vs 65535)
        \\const u16In = new Uint16Array(memory.buffer, 1024, 11);
        \\const u32Out = new Uint32Array(memory.buffer, 2048, 11);
        \\u16In.set([0, 1, 32767, 32768, 40000, 65534, 65535, 32768, 0, 65535, 32767]);
        \\assert.equal(simd.simd_filter_u16_le(1024, 11, 32767, 2048), 5);
        \\assert.deepEqual(Array.from(u32Out.subarray(0, 5)), [0, 1, 2, 8, 10]);
        \\assert.equal(simd.simd_filter_u16_le(1024, 11, 40000, 2048), 8);
        \\assert.deepEqual(Array.from(u32Out.subarray(0, 8)), [0, 1, 2, 3, 4, 7, 8, 10]);
        \\assert.equal(simd.simd_filter_u16_le(1024, 11, 65535, 2048), 11);
        \\assert.equal(simd.simd_filter_u16_le(1024, 11, -1, 2048), 0);
        \\
    );

    try runNodeModule(&.{ "node", "--input-type=module" }, script.items);
}

test {
    _ = @import("tests_auto_simd.zig");
    _ = @import("tests_physics.zig");
    _ = @import("tests_table_kernels.zig");
    _ = @import("tests_wasm_stress.zig");
    _ = @import("tests_prog_compile.zig");
    _ = @import("tests_prog_regressions.zig");
    _ = @import("tests_prog_upgrades.zig");
    _ = @import("tests_prog_dts.zig");
    _ = @import("tests_handles_match.zig");
    _ = @import("tests_shared_fn.zig");
    _ = @import("tests_compute_fn.zig");
    _ = @import("tests_compute_gpu_primitives.zig");
    _ = @import("tests_compute_grid.zig");
    _ = @import("tests_wgsl_lower.zig");
    _ = @import("tests_render_wgsl.zig");
    _ = @import("tests_gpu_fn.zig");
    _ = @import("tests_simd_reduce.zig");
    _ = @import("tests_wgsl_unroll.zig");
    _ = @import("tests_wgsl_loop_u32.zig");
    _ = @import("wasm_diag_text.zig");
    _ = @import("wgsl_value.zig");
    _ = @import("tests_prog_shake.zig");
    _ = @import("tests_cpu_tune.zig");
    _ = @import("tests_gpu_tune.zig");
    _ = @import("tests_aosoa.zig");
}

