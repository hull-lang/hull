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

    // Verify 4-accumulator 16-lane SIMD128 unrolling + 4-lane cleanup + 4 lane extracts.
    try std.testing.expect(try mod.countSimd("mlp_dot_simd", null) > 0);
    try std.testing.expectEqual(@as(usize, 5), try mod.countSimd("mlp_dot_simd", .f32x4_mul));
    try std.testing.expectEqual(@as(usize, 8), try mod.countSimd("mlp_dot_simd", .f32x4_add));
    try std.testing.expectEqual(@as(usize, 4), try mod.countSimd("mlp_dot_simd", .f32x4_extract_lane));
    try std.testing.expectEqual(@as(usize, 5), try mod.countSimd("dot_simd", .f32x4_mul));
    try std.testing.expectEqual(@as(usize, 8), try mod.countSimd("dot_simd", .f32x4_add));
    try std.testing.expectEqual(@as(usize, 8), try mod.countSimd("sum_simd", .f32x4_add));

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
        const s: i32 = @as(i32, @intCast((k * 37 + 11) % 127)) - 63;
        const v: f32 = @as(f32, @floatFromInt(s)) * 0.0078125; // exact dyadic /128
        std.mem.writeInt(u32, mem[w_off + k * 4 ..][0..4], @bitCast(v), .little);
    }
    for (0..67) |k| {
        const s1: i32 = @as(i32, @intCast((k * 53 + 7) % 113)) - 56;
        const s2: i32 = @as(i32, @intCast(k)) - 33;
        const v: f32 = @as(f32, @floatFromInt(s1)) * 0.015625; // exact dyadic /64
        const u: f32 = @as(f32, @floatFromInt(s2)) * 0.03125; // exact dyadic /32
        std.mem.writeInt(u32, mem[o_off + k * 4 ..][0..4], @bitCast(v), .little);
        std.mem.writeInt(u32, mem[a_off + k * 4 ..][0..4], @bitCast(u), .little);
    }

    const bases = [_]i32{ 0, 1, 64, 192, 445 };
    var v8_checks: std.ArrayList(u8) = .empty;
    defer v8_checks.deinit(gpa);
    try v8_checks.appendSlice(gpa,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const p = createProgram();
        \\const f32Bits = (v) => { const b = new Float32Array([v]); return new Uint32Array(b.buffer)[0]; };
        \\for (let k = 0; k < 512; k++) p.tables.Weights.data[k] = (((k * 37 + 11) % 127) - 63) * 0.0078125;
        \\for (let k = 0; k < 67; k++) {
        \\  p.tables.Obs.data[k] = (((k * 53 + 7) % 113) - 56) * 0.015625;
        \\  p.tables.Obs.alt[k] = (k - 33) * 0.03125;
        \\}
        \\
    );
    // Exhaustive lengths 0..=67 across hull-wasm-vm and Node V8 (exact bit-equality VM == V8).
    for (0..68) |nu| {
        const n: i32 = @intCast(nu);
        for (bases) |base| {
            const got = (try inst.call("mlp_dot_simd", &.{ .{ .i32 = base }, .{ .i32 = n }, .{ .f32 = 0.25 } })).?.f32;
            const ref = (try inst.call("mlp_dot_scalar", &.{ .{ .i32 = base }, .{ .i32 = n }, .{ .f32 = 0.25 } })).?.f32;
            try std.testing.expect(@abs(got - ref) < 1e-5);
            try v8_checks.print(gpa, "assert.equal(f32Bits(p.actions.mlp_dot_simd({d},{d},0.25)), {d});\n", .{ base, n, @as(u32, @bitCast(got)) });
        }
        const d_got = (try inst.call("dot_simd", &.{ .{ .i32 = n }, .{ .f32 = -0.125 } })).?.f32;
        const d_ref = (try inst.call("dot_scalar", &.{ .{ .i32 = n }, .{ .f32 = -0.125 } })).?.f32;
        try std.testing.expect(@abs(d_got - d_ref) < 1e-5);
        try v8_checks.print(gpa, "assert.equal(f32Bits(p.actions.dot_simd({d},-0.125)), {d});\n", .{ n, @as(u32, @bitCast(d_got)) });

        const s_got = (try inst.call("sum_simd", &.{.{ .i32 = n }})).?.f32;
        const s_ref = (try inst.call("sum_scalar", &.{.{ .i32 = n }})).?.f32;
        try std.testing.expect(@abs(s_got - s_ref) < 1e-5);
        try v8_checks.print(gpa, "assert.equal(f32Bits(p.actions.sum_simd({d})), {d});\n", .{ n, @as(u32, @bitCast(s_got)) });
    }

    // Exact trap parity when `base + i` goes out of bounds (negative base or tail past 512).
    for ([_][2]i32{ .{ -1, 8 }, .{ -1, 64 }, .{ 490, 30 }, .{ 508, 8 }, .{ 512, 4 } }) |pair| {
        try std.testing.expectError(error.UnreachableExecuted, inst.call("mlp_dot_simd", &.{ .{ .i32 = pair[0] }, .{ .i32 = pair[1] }, .{ .f32 = 0.0 } }));
        try v8_checks.print(gpa, "assert.throws(() => p.actions.mlp_dot_simd({d}, {d}, 0), WebAssembly.RuntimeError);\n", .{ pair[0], pair[1] });
    }

    try harness.runNodeTest(gpa, prog.bridge_js, v8_checks.items);
}

test "large 4096-element 4-accum reduction VM==V8 bit-exactness + SoA stagger WGSL parity" {
    const src =
        \\hull Vecs[4096] { a: [4096]f32, b: [4096]f32, c: [4096]f32, d: [4096]f32 }
        \\hull Short[2048] { x: f32, y: f32, vx: f32, vy: f32 }
        \\pub fn dot_large(n: i32) -> f32 {
        \\  let mut acc: f32 = 0.0
        \\  for i in 0..n { acc += Vecs.a[i] * Vecs.b[i] }
        \\  return acc
        \\}
        \\pub fn dot_large_scalar(n: i32) -> f32 {
        \\  let mut acc: f32 = 0.0
        \\  let mut i = 0
        \\  while i < n { acc += Vecs.a[i] * Vecs.b[i]; i += 1 }
        \\  return acc
        \\}
        \\pub action step_short(dt: f32) {
        \\  for i in 0..2048 {
        \\    Short.x[i] += Short.vx[i] * dt
        \\    Short.y[i] += Short.vy[i] * dt
        \\  }
        \\}
    ;
    // Strip semicolons (Hull uses newlines).
    const clean_src = try std.mem.replaceOwned(u8, gpa, src, "; ", "\n    ");
    defer gpa.free(clean_src);

    var prog = try harness.compileSrc(gpa, clean_src);
    defer prog.deinit(gpa);

    // Verify canonical [4096] and shorthand [2048] both stagger by +384B and emit `_pad*: array<u32, 96>` in WGSL.
    var unit = try syntax.parseUnit(gpa, clean_src);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, clean_src, &unit);
    defer ir.deinit(gpa);
    var funcs = try root.wasm_prog_ir.collectFunctions(gpa, clean_src, &unit, &ir);
    defer {
        for (funcs.items) |*f| f.deinit(gpa);
        funcs.deinit(gpa);
    }
    var layout = try root.wasm_prog_ir.buildSlabLayout(gpa, clean_src, &unit, &ir, funcs.items);
    defer layout.deinit(gpa);

    for ([_][]const u8{ "Vecs", "Short" }) |tname| {
        const tbl = layout.findTable(tname).?;
        for (tbl.columns.items[1..], tbl.columns.items[0 .. tbl.columns.items.len - 1]) |cur, prev| {
            try std.testing.expectEqual(prev.rel_offset + prev.byte_size + ir_mod.schema.COLUMN_STAGGER_BYTES, cur.rel_offset);
        }
    }
    const short_tbl = layout.findTable("Short").?;
    for (short_tbl.columns.items) |c| try std.testing.expectEqual(@as(u32, 0), c.rel_offset % 16);
    try std.testing.expect(std.mem.indexOf(u8, prog.wgsl_structs, "array<u32, 96>,") != null);

    // Verify VM == V8 exact bit-equality for 128, 1024, 4096 dot products.
    var mod = try vm.Module.parse(gpa, prog.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();
    const mem = inst.memorySlice();
    const a_off = layout.findTable("Vecs").?.findColumn("a").?.abs_offset;
    const b_off = layout.findTable("Vecs").?.findColumn("b").?.abs_offset;
    for (0..4096) |k| {
        const sa: i32 = @as(i32, @intCast((k * 41 + 3) % 127)) - 63;
        const sb: i32 = @as(i32, @intCast((k * 59 + 17) % 113)) - 56;
        const av: f32 = @as(f32, @floatFromInt(sa)) * 0.00390625; // exact dyadic /256
        const bv: f32 = @as(f32, @floatFromInt(sb)) * 0.00390625;
        std.mem.writeInt(u32, mem[a_off + k * 4 ..][0..4], @bitCast(av), .little);
        std.mem.writeInt(u32, mem[b_off + k * 4 ..][0..4], @bitCast(bv), .little);
    }

    var js: std.ArrayList(u8) = .empty;
    defer js.deinit(gpa);
    try js.appendSlice(gpa,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const p = createProgram();
        \\const f32Bits = (v) => { const b = new Float32Array([v]); return new Uint32Array(b.buffer)[0]; };
        \\for (let k = 0; k < 4096; k++) {
        \\  p.tables.Vecs.a[k] = (((k * 41 + 3) % 127) - 63) * 0.00390625;
        \\  p.tables.Vecs.b[k] = (((k * 59 + 17) % 113) - 56) * 0.00390625;
        \\}
        \\
    );
    for ([_]i32{ 128, 1024, 4096 }) |n| {
        const got = (try inst.call("dot_large", &.{.{ .i32 = n }})).?.f32;
        const ref = (try inst.call("dot_large_scalar", &.{.{ .i32 = n }})).?.f32;
        try std.testing.expect(@abs(got - ref) < 1e-4);
        try js.print(gpa, "assert.equal(f32Bits(p.actions.dot_large({d})), {d});\n", .{ n, @as(u32, @bitCast(got)) });
    }
    try harness.runNodeTest(gpa, prog.bridge_js, js.items);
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
