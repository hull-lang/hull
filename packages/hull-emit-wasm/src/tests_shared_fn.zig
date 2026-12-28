//! End-to-end Wasm32 + WGSL tests for `@shared fn` (single-source CPU + GPU pure math).
//! Proves:
//!   1. Multi-helper `@shared fn` (`ramp`, `sheer`, `sd_sphere`, `wave_mode`, `hash_bits`)
//!      emits clean topological WGSL inside `structs.wgsl` alongside `hull` table structs.
//!   2. `pub action` calling `@shared fn` inside `program.wasm` executes live in Node V8
//!      with bit-exact / tolerance-verified numerical results.
//!   3. Zero-table `@shared fn`-only files still emit valid `structs.wgsl`.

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

test "@shared fn multi-helper Wasm32 live Node V8 execution + WGSL structs.wgsl emission" {
    const gpa = std.testing.allocator;
    const src =
        \\hull WaveGrid[16] {
        \\  height: [16]f32
        \\  mask: [16]u32
        \\}
        \\
        \\@shared
        \\fn sheer(u: f32) -> f32 {
        \\  let t = ramp(u, 0.0, 1.0)
        \\  let mut w: f32 = t * t
        \\  if t > 0.25 and t < 0.75 or not (t <= 0.0) {
        \\    w += smoothstep(0.0, 1.0, t) * 0.5
        \\  } else {
        \\    w = 0.0
        \\  }
        \\  return w
        \\}
        \\
        \\@shared
        \\fn ramp(x: f32, a: f32, b: f32) -> f32 {
        \\  return clamp((x - a) / (b - a), 0.0, 1.0)
        \\}
        \\
        \\@shared
        \\fn sd_sphere(p: Vec3, r: f32) -> f32 {
        \\  let q = Vec3(p.x, p.y - 0.5, p.z)
        \\  return length(q) - r
        \\}
        \\
        \\@shared
        \\fn wave_mode(x: f32, z: f32, t: f32) -> f32 {
        \\  let mut acc: f32 = 0.0
        \\  for i in 0..4 {
        \\    let k = f32(i + 1)
        \\    let phase = x * k * 0.5 + z * 0.25 + t
        \\    acc += sin(phase) * cos(z * k * 0.1) / k
        \\  }
        \\  let env = sheer(ramp(sqrt(x * x + z * z), 0.0, 4.0))
        \\  return mix(acc, acc * 0.5, env)
        \\}
        \\
        \\@shared
        \\fn hash_bits(v: u32) -> u32 {
        \\  let mut h: u32 = v ^ (v >> 16)
        \\  h = (h * 73244475) & 268435455
        \\  return (h | 1) ^ (h << 3)
        \\}
        \\
        \\pub action eval_waves(g: mut WaveGrid, t: f32) effects pure {
        \\  for i in 0..8 {
        \\    let xf = f32(i) * 0.5
        \\    let zf = f32(i) * 0.25
        \\    g.height[i] = wave_mode(xf, zf, t)
        \\    g.mask[i] = hash_bits(u32(i + 1))
        \\  }
        \\  g.len = 8
        \\}
    ;

    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    // WGSL structs.wgsl must contain table struct AND all 5 @shared fns in topological order
    const wgsl = prog.wgsl_structs;
    try std.testing.expect(std.mem.indexOf(u8, wgsl, "struct WaveGridSlab {") != null);
    const pos_ramp = std.mem.indexOf(u8, wgsl, "fn ramp(x: f32, a: f32, b: f32) -> f32 {") orelse return error.MissingRamp;
    const pos_sheer = std.mem.indexOf(u8, wgsl, "fn sheer(u: f32) -> f32 {") orelse return error.MissingSheer;
    const pos_wave = std.mem.indexOf(u8, wgsl, "fn wave_mode(x: f32, z: f32, t: f32) -> f32 {") orelse return error.MissingWaveMode;
    try std.testing.expect(pos_ramp < pos_sheer);
    try std.testing.expect(pos_sheer < pos_wave);
    try std.testing.expect(std.mem.indexOf(u8, wgsl, "fn sd_sphere(p: vec3<f32>, r: f32) -> f32 {") != null);
    try std.testing.expect(std.mem.indexOf(u8, wgsl, "let q = vec3<f32>(p.x, p.y - 0.5, p.z);") != null);
    try std.testing.expect(std.mem.indexOf(u8, wgsl, "for (var i: i32 = 0; i < 4; i += 1) {") != null);
    try std.testing.expect(std.mem.indexOf(u8, wgsl, "((t > 0.25) && (t < 0.75)) || !(t <= 0.0)") != null);
    try std.testing.expect(std.mem.indexOf(u8, wgsl, "fn hash_bits(v: u32) -> u32 {") != null);

    // Live Node V8 execution proving pub action calling @shared fn produces exact values
    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const prog = createProgram();
        \\prog.actions.eval_waves(Math.fround(0.75));
        \\assert.equal(prog.tables.WaveGrid.len, 8);
        \\
        \\function jsRamp(x, a, b) { return Math.min(1, Math.max(0, (x - a) / (b - a))); }
        \\function jsSmoothstep(e0, e1, x) {
        \\  const t = Math.min(1, Math.max(0, (x - e0) / (e1 - e0)));
        \\  return t * t * (3 - 2 * t);
        \\}
        \\function jsSheer(u) {
        \\  const t = jsRamp(u, 0, 1);
        \\  let w = t * t;
        \\  if ((t > 0.25 && t < 0.75) || !(t <= 0)) w += jsSmoothstep(0, 1, t) * 0.5;
        \\  else w = 0;
        \\  return w;
        \\}
        \\function jsWaveMode(x, z, t) {
        \\  let acc = 0;
        \\  for (let i = 0; i < 4; i++) {
        \\    const k = i + 1;
        \\    const phase = x * k * 0.5 + z * 0.25 + t;
        \\    acc += Math.sin(phase) * Math.cos(z * k * 0.1) / k;
        \\  }
        \\  const env = jsSheer(jsRamp(Math.hypot(x, z), 0, 4));
        \\  return acc + (acc * 0.5 - acc) * env;
        \\}
        \\function jsHash(v) {
        \\  let h = (v ^ (v >>> 16)) >>> 0;
        \\  h = (Math.imul(h, 73244475) & 268435455) >>> 0;
        \\  return ((h | 1) ^ (h << 3)) >>> 0;
        \\}
        \\
        \\for (let i = 0; i < 8; i++) {
        \\  const expected = jsWaveMode(i * 0.5, i * 0.25, 0.75);
        \\  const got = prog.tables.WaveGrid.height[i];
        \\  assert.ok(Math.abs(got - expected) < 1e-4, `wave_mode[${i}] mismatch: got=${got} expected=${expected}`);
        \\  assert.equal(prog.tables.WaveGrid.mask[i], jsHash(i + 1), `hash_bits[${i}] mismatch`);
        \\}
    );
}

test "pub @shared fn without tables emits both Wasm32 export and structs.wgsl" {
    const gpa = std.testing.allocator;
    const src =
        \\pub @shared fn lerp_clamped(a: f32, b: f32, t: f32) -> f32 {
        \\  return mix(a, b, clamp(t, 0.0, 1.0))
        \\}
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, prog.wgsl_structs, "fn lerp_clamped(a: f32, b: f32, t: f32) -> f32 {") != null);
    try runNodeTest(gpa, prog.bridge_js,
        \\const prog = createProgram();
        \\assert.ok(Math.abs(prog.exports.lerp_clamped(10.0, 20.0, 0.25) - 12.5) < 1e-5);
        \\assert.ok(Math.abs(prog.exports.lerp_clamped(10.0, 20.0, 2.0) - 20.0) < 1e-5);
    );
}

test "@shared fn math parity: exp, floor, sqrt, sin, cos, abs, min, max, clamp, smoothstep, mix, pow, unary neg + vector dot/length/distance" {
    const gpa = std.testing.allocator;
    const src =
        \\pub @shared fn gaussian_kernel(r: f32, p: f32) -> f32 {
        \\  let g = exp(-0.23 * r * r)
        \\  let f = floor(abs(r) * 2.5) * 0.1
        \\  let s = sqrt(max(0.0, min(r * r + 1.0, 16.0)))
        \\  let w = sin(r) * cos(p) + pow(max(0.01, abs(p)), 1.45)
        \\  let t = smoothstep(0.0, 4.0, clamp(r, 0.0, 4.0))
        \\  return mix(g + f, s + w, t)
        \\}
        \\
        \\@shared fn vec_metric(a: Vec3, b: Vec3) -> f32 {
        \\  let d = distance(a, b)
        \\  return dot(a, b) + length(a) * exp(-0.23 * d * d)
        \\}
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    const wgsl = prog.wgsl_structs;
    try std.testing.expect(std.mem.indexOf(u8, wgsl, "let g = exp(-0.23 * r * r);") != null);
    try std.testing.expect(std.mem.indexOf(u8, wgsl, "pow(max(0.01, abs(p)), 1.45)") != null);
    try std.testing.expect(std.mem.indexOf(u8, wgsl, "fn vec_metric(a: vec3<f32>, b: vec3<f32>) -> f32 {") != null);
    try std.testing.expect(std.mem.indexOf(u8, wgsl, "dot(a, b) + length(a) * exp(-0.23 * d * d)") != null);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const prog = createProgram();
        \\function jsKernel(r, p) {
        \\  const g = Math.exp(-0.23 * r * r);
        \\  const f = Math.floor(Math.abs(r) * 2.5) * 0.1;
        \\  const s = Math.sqrt(Math.max(0, Math.min(r * r + 1, 16)));
        \\  const w = Math.sin(r) * Math.cos(p) + Math.pow(Math.max(0.01, Math.abs(p)), 1.45);
        \\  const c = Math.min(4, Math.max(0, r));
        \\  const u = Math.min(1, Math.max(0, c / 4));
        \\  const t = u * u * (3 - 2 * u);
        \\  return (g + f) + ((s + w) - (g + f)) * t;
        \\}
        \\for (const [r, p] of [[0.0, 1.0], [1.5, 2.25], [3.2, -0.75], [-2.0, 0.5]]) {
        \\  const got = prog.exports.gaussian_kernel(Math.fround(r), Math.fround(p));
        \\  const want = jsKernel(r, p);
        \\  assert.ok(Math.abs(got - want) < 1e-4, `gaussian_kernel(${r}, ${p}) got=${got} want=${want}`);
        \\}
    );
}

test "det pow(x, y) is trap-free across all IEEE-754 edge cases and preserves -0.0 / underflow sign bits" {
    const gpa = std.testing.allocator;
    const src =
        \\pub @shared fn test_pow(x: f32, y: f32) -> f32 {
        \\  return pow(x, y)
        \\}
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const { test_pow } = createProgram().exports;
        \\// Zero-trap checks on ±1 with ±Inf, NaN propagation, and y == 0
        \\assert.equal(test_pow(-1, Infinity), 1);
        \\assert.equal(test_pow(-1, -Infinity), 1);
        \\assert.equal(test_pow(1, Infinity), 1);
        \\assert.equal(test_pow(1, -Infinity), 1);
        \\assert.equal(test_pow(NaN, 0), 1);
        \\assert.equal(Number.isNaN(test_pow(NaN, 2)), true);
        \\assert.equal(Number.isNaN(test_pow(2, NaN)), true);
        \\assert.equal(Number.isNaN(test_pow(-2, 0.5)), true);
        \\// Sign-bit preservation for -0.0 and negative-base underflow
        \\assert.equal(Object.is(test_pow(-0, 3), -0), true);
        \\assert.equal(test_pow(-0, -3), -Infinity);
        \\assert.equal(Object.is(test_pow(-0, 2), 0), true);
        \\assert.equal(test_pow(-0, -2), Infinity);
        \\assert.equal(Object.is(test_pow(-2, -151), -0), true);
        \\assert.equal(Object.is(test_pow(-2, -150), 0), true);
        \\// Infinite bases with odd/even/fractional exponents
        \\assert.equal(test_pow(-Infinity, 3), -Infinity);
        \\assert.equal(Object.is(test_pow(-Infinity, -3), -0), true);
        \\assert.equal(test_pow(-Infinity, 1.5), Infinity);
        \\assert.equal(test_pow(-2, Infinity), Infinity);
        \\assert.equal(Object.is(test_pow(-2, -Infinity), 0), true);
    );
}

test "@shared fn supports u/i suffixed decimal, hex, and binary literals in Wasm and WGSL" {
    const gpa = std.testing.allocator;
    const src =
        \\pub @shared fn hash_mix(x: u32) -> u32 {
        \\  let mut v: u32 = x
        \\  v = wrapping_mul(v ^ (v >> 16u), 2146121005u)
        \\  v = wrapping_mul(v ^ (v >> 15u), 0x85EBCA6Bu)
        \\  return (v ^ (v >> 16u)) & (0xFFFFFFFFu ^ 0b0u)
        \\}
        \\
        \\pub @shared fn signed_add(x: i32) -> i32 {
        \\  return x + 16i - 0x10i + 0b101i
        \\}
        \\
        \\hull Buf[4] { val: [4]u32 }
        \\pub action fill_hash(b: mut Buf, seed: u32) {
        \\  b.val[0u] = hash_mix(seed)
        \\}
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, prog.wgsl_structs, "fn hash_mix(x: u32) -> u32 {") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog.wgsl_structs, "2146121005u") != null);
    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const prog = createProgram();
        \\function jsHash(x) {
        \\  let v = x >>> 0;
        \\  v = Math.imul(v ^ (v >>> 16), 2146121005) >>> 0;
        \\  v = Math.imul(v ^ (v >>> 15), 0x85EBCA6B) >>> 0;
        \\  return (v ^ (v >>> 16)) >>> 0;
        \\}
        \\for (const s of [0, 1, 42, 0x12345678, 0xFFFFFFFF]) {
        \\  assert.equal(prog.exports.hash_mix(s) >>> 0, jsHash(s));
        \\}
        \\assert.equal(prog.exports.signed_add(10), 15);
        \\prog.actions.fill_hash(42);
        \\assert.equal(prog.tables.Buf.val[0] >>> 0, jsHash(42));
    );

    // Negative oracles: `-1u`, `-1i`->`u32`, `4294967295u`->`i32`, and `let x: u32 = 1i` fail closed
    for ([_][]const u8{
        "pub @shared fn bad_neg_u() -> u32 { return -1u }\n",
        "pub @shared fn bad_neg_i_to_u() -> u32 { return -1i }\n",
        "pub @shared fn bad_u_to_i() -> i32 { return 4294967295u }\n",
        "pub @shared fn bad_let_i_to_u() -> u32 { let x: u32 = 1i\n return x }\n",
    }) |bad| {
        var unit = try syntax.parseUnit(gpa, bad);
        defer unit.deinit(gpa);
        var ir = try ir_mod.lower(gpa, bad, &unit);
        defer ir.deinit(gpa);
        try std.testing.expectError(error.TypeMismatch, root.compileProgramWasm(gpa, bad, &unit, &ir));
    }
}
