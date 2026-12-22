//! Tests for SIMD128 `f32x4` horizontal sum reduction & shifted `base + i` indexing
//! in `wasm_simd_vec.zig` + `wasm_simd_emit.zig`.
//! Proves:
//!   1. 64-element MLP dot-product (`acc += Weights.w[base + i] * Obs.x[i]`), plain dot-product,
//!      and plain sum emit real `v128` SIMD instructions (`f32x4_mul`, `f32x4_add`, `f32x4_extract_lane`).
//!   2. Results match scalar reference within `1e-5` across both `hull-wasm-vm` and Node V8,
//!      for all tail lengths (0..67) and base offsets, with exact trap parity on OOB `base + i`.
//!   3. Prefix sums and non-additive recurrences stay scalar (`countSimd == 0`).

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const vm = @import("hull_wasm_vm");
const root = @import("root.zig");
const harness = @import("tests_compute_fn.zig");

const gpa = std.testing.allocator;

test "64-element MLP dot-product and sum reductions emit SIMD128 and match scalar within 1e-5 in VM and V8" {
    const src =
        \\hull Weights[512] { data: [512]f32 }
        \\hull Obs[67] { data: [67]f32, alt: [67]f32 }
        \\
        \\pub fn mlp_dot_simd(base: i32, n: i32, bias: f32) -> f32 {
        \\  let mut acc: f32 = bias
        \\  for i in 0..n {
        \\    acc += Weights.data[base + i] * Obs.data[i]
        \\  }
        \\  return acc
        \\}
        \\
        \\pub fn mlp_dot_scalar(base: i32, n: i32, bias: f32) -> f32 {
        \\  let mut acc: f32 = bias
        \\  let mut i = 0
        \\  while i < n {
        \\    acc += Weights.data[base + i] * Obs.data[i]
        \\    i += 1
        \\  }
        \\  return acc
        \\}
        \\
        \\pub fn dot_simd(n: i32, init: f32) -> f32 {
        \\  let mut acc: f32 = init
        \\  for i in 0..n {
        \\    acc += Obs.data[i] * Obs.alt[i]
        \\  }
        \\  return acc
        \\}
        \\
        \\pub fn dot_scalar(n: i32, init: f32) -> f32 {
        \\  let mut acc: f32 = init
        \\  let mut i = 0
        \\  while i < n {
        \\    acc += Obs.data[i] * Obs.alt[i]
        \\    i += 1
        \\  }
        \\  return acc
        \\}
        \\
        \\pub fn sum_simd(n: i32) -> f32 {
        \\  let mut acc: f32 = 0.0
        \\  for i in 0..n {
        \\    acc += Obs.data[i]
        \\  }
        \\  return acc
        \\}
        \\
        \\pub fn sum_scalar(n: i32) -> f32 {
        \\  let mut acc: f32 = 0.0
        \\  let mut i = 0
        \\  while i < n {
        \\    acc += Obs.data[i]
        \\    i += 1
        \\  }
        \\  return acc
        \\}
        \\
        \\// Negative oracles: prefix sum and multiplicative recurrence must stay scalar.
        \\pub fn prefix_stays_scalar(n: i32) -> f32 {
        \\  let mut acc: f32 = 0.0
        \\  for i in 0..n {
        \\    acc += Obs.data[i]
        \\    Obs.alt[i] = acc
        \\  }
        \\  return acc
        \\}
        \\
        \\pub fn prod_stays_scalar(n: i32) -> f32 {
        \\  let mut acc: f32 = 1.0
        \\  for i in 0..n {
        \\    acc *= Obs.data[i]
        \\  }
        \\  return acc
        \\}
    ;

    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);

    var mod = try vm.Module.parse(gpa, prog.wasm_bytes);
    defer mod.deinit(gpa);

    // Verify real SIMD128 instructions were emitted for all 3 reduction functions.
    try std.testing.expect(try mod.countSimd("mlp_dot_simd", null) > 0);
    try std.testing.expect(try mod.countSimd("mlp_dot_simd", .f32x4_mul) > 0);
    try std.testing.expect(try mod.countSimd("mlp_dot_simd", .f32x4_add) > 0);
    try std.testing.expectEqual(@as(usize, 4), try mod.countSimd("mlp_dot_simd", .f32x4_extract_lane));
    try std.testing.expect(try mod.countSimd("dot_simd", .f32x4_mul) > 0);
    try std.testing.expect(try mod.countSimd("dot_simd", .f32x4_add) > 0);
    try std.testing.expect(try mod.countSimd("sum_simd", .f32x4_add) > 0);

    // Scalar twins & ineligible recurrences must have 0 SIMD ops.
    try std.testing.expectEqual(@as(usize, 0), try mod.countSimd("mlp_dot_scalar", null));
    try std.testing.expectEqual(@as(usize, 0), try mod.countSimd("prefix_stays_scalar", null));
    try std.testing.expectEqual(@as(usize, 0), try mod.countSimd("prod_stays_scalar", null));

    // Seed Weights & Obs deterministically and compare hull-wasm-vm SIMD vs scalar across sizes.
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    var layout = try root.wasm_prog_ir.buildSlabLayout(gpa, src, &unit, &ir, &.{});
    defer layout.deinit(gpa);

    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();
    const mem = inst.memorySlice();
    const w_off = layout.findTable("Weights").?.findColumn("data").?.abs_offset;
    const o_off = layout.findTable("Obs").?.findColumn("data").?.abs_offset;
    const a_off = layout.findTable("Obs").?.findColumn("alt").?.abs_offset;

    for (0..512) |k| {
        const v: f32 = @sin(@as(f32, @floatFromInt(k)) * 0.17) * 0.5;
        std.mem.writeInt(u32, mem[w_off + k * 4 ..][0..4], @bitCast(v), .little);
    }
    for (0..67) |k| {
        const v: f32 = @cos(@as(f32, @floatFromInt(k)) * 0.23) * 0.75;
        const u: f32 = (@as(f32, @floatFromInt(@as(i32, @intCast(k)) - 33))) * 0.03;
        std.mem.writeInt(u32, mem[o_off + k * 4 ..][0..4], @bitCast(v), .little);
        std.mem.writeInt(u32, mem[a_off + k * 4 ..][0..4], @bitCast(u), .little);
    }

    const lengths = [_]i32{ 0, 1, 2, 3, 4, 5, 7, 15, 16, 17, 63, 64, 65, 67 };
    const bases = [_]i32{ 0, 1, 64, 192, 445 };
    for (lengths) |n| {
        for (bases) |base| {
            const got = (try inst.call("mlp_dot_simd", &.{ .{ .i32 = base }, .{ .i32 = n }, .{ .f32 = 0.25 } })).?.f32;
            const ref = (try inst.call("mlp_dot_scalar", &.{ .{ .i32 = base }, .{ .i32 = n }, .{ .f32 = 0.25 } })).?.f32;
            try std.testing.expect(@abs(got - ref) < 1e-5);
        }
        const d_got = (try inst.call("dot_simd", &.{ .{ .i32 = n }, .{ .f32 = -0.125 } })).?.f32;
        const d_ref = (try inst.call("dot_scalar", &.{ .{ .i32 = n }, .{ .f32 = -0.125 } })).?.f32;
        try std.testing.expect(@abs(d_got - d_ref) < 1e-5);

        const s_got = (try inst.call("sum_simd", &.{.{ .i32 = n }})).?.f32;
        const s_ref = (try inst.call("sum_scalar", &.{.{ .i32 = n }})).?.f32;
        try std.testing.expect(@abs(s_got - s_ref) < 1e-5);
    }

    // Exact trap parity when `base + i` goes out of bounds (negative base or tail past 512).
    try std.testing.expectError(error.UnreachableExecuted, inst.call("mlp_dot_simd", &.{ .{ .i32 = -1 }, .{ .i32 = 8 }, .{ .f32 = 0.0 } }));
    try std.testing.expectError(error.UnreachableExecuted, inst.call("mlp_dot_simd", &.{ .{ .i32 = 508 }, .{ .i32 = 8 }, .{ .f32 = 0.0 } }));
    try std.testing.expectError(error.UnreachableExecuted, inst.call("mlp_dot_simd", &.{ .{ .i32 = 512 }, .{ .i32 = 4 }, .{ .f32 = 0.0 } }));

    // Live Node V8 verification of 64-element MLP dot-product + tails + OOB traps.
    try harness.runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const p = createProgram();
        \\for (let k = 0; k < 512; k++) p.tables.Weights.data[k] = Math.fround(Math.sin(k * 0.17) * 0.5);
        \\for (let k = 0; k < 67; k++) {
        \\  p.tables.Obs.data[k] = Math.fround(Math.cos(k * 0.23) * 0.75);
        \\  p.tables.Obs.alt[k] = Math.fround((k - 33) * 0.03);
        \\}
        \\for (const n of [0, 1, 2, 3, 4, 5, 7, 15, 16, 17, 63, 64, 65, 67]) {
        \\  for (const base of [0, 1, 64, 192, 445]) {
        \\    const got = p.actions.mlp_dot_simd(base, n, 0.25);
        \\    const ref = p.actions.mlp_dot_scalar(base, n, 0.25);
        \\    assert.ok(Math.abs(got - ref) < 1e-5, `mlp_dot mismatch base=${base} n=${n}: ${got} vs ${ref}`);
        \\  }
        \\  assert.ok(Math.abs(p.actions.dot_simd(n, -0.125) - p.actions.dot_scalar(n, -0.125)) < 1e-5);
        \\  assert.ok(Math.abs(p.actions.sum_simd(n) - p.actions.sum_scalar(n)) < 1e-5);
        \\}
        \\assert.throws(() => p.actions.mlp_dot_simd(-1, 8, 0), WebAssembly.RuntimeError);
        \\assert.throws(() => p.actions.mlp_dot_simd(508, 8, 0), WebAssembly.RuntimeError);
        \\assert.throws(() => p.actions.mlp_dot_simd(512, 4, 0), WebAssembly.RuntimeError);
    );
}

test "reduction reading a column written in the same loop stays scalar and preserves exact sum in VM and V8" {
    const src =
        \\hull T[16] { a: [16]f32 }
        \\
        \\pub fn drain_sum(n: i32) -> f32 {
        \\  let mut sum: f32 = 0.0
        \\  for i in 0..n {
        \\    sum += T.a[i]
        \\    T.a[i] = 0.0
        \\  }
        \\  return sum
        \\}
    ;

    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);

    var mod = try vm.Module.parse(gpa, prog.wasm_bytes);
    defer mod.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), try mod.countSimd("drain_sum", null));

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    var layout = try root.wasm_prog_ir.buildSlabLayout(gpa, src, &unit, &ir, &.{});
    defer layout.deinit(gpa);
    const a_off = layout.findTable("T").?.findColumn("a").?.abs_offset;

    for ([_]i32{ 3, 4, 5, 8 }) |n| {
        var inst = try vm.Instance.init(gpa, &mod);
        defer inst.deinit();
        const mem = inst.memorySlice();
        for (0..16) |k| {
            std.mem.writeInt(u32, mem[a_off + k * 4 ..][0..4], @bitCast(@as(f32, 1.0)), .little);
        }
        const got = (try inst.call("drain_sum", &.{.{ .i32 = n }})).?.f32;
        try std.testing.expectEqual(@as(f32, @floatFromInt(n)), got);
        for (0..16) |k| {
            const v: f32 = @bitCast(std.mem.readInt(u32, mem[a_off + k * 4 ..][0..4], .little));
            const expected: f32 = if (k < @as(usize, @intCast(n))) 0.0 else 1.0;
            try std.testing.expectEqual(expected, v);
        }
    }

    try harness.runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\for (const n of [3, 4, 5, 8]) {
        \\  const p = createProgram();
        \\  p.tables.T.a.fill(1.0);
        \\  const sum = p.actions.drain_sum(n);
        \\  assert.equal(sum, n, `drain_sum(${n}) returned ${sum}`);
        \\  for (let i = 0; i < 16; i++) {
        \\    assert.equal(p.tables.T.a[i], i < n ? 0.0 : 1.0, `T.a[${i}] mismatch for n=${n}`);
        \\  }
        \\}
    );
}
