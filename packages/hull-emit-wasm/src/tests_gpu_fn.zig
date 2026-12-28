//! End-to-end tests for `@gpu_fn` shader helpers, unused table stripping in `render.wgsl` and
//! `compute.wgsl`, and compile-time WGSL reserved-column enforcement.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const root = @import("root.zig");
const harness = @import("tests_compute_fn.zig");

fn expectContains(text: []const u8, snippets: []const []const u8) !void {
    for (snippets) |s| if (std.mem.indexOf(u8, text, s) == null) {
        std.debug.print("MISSING `{s}` in:\n{s}\n", .{ s, text });
        return error.MissingSnippet;
    };
}

fn expectCompileFails(gpa: std.mem.Allocator, src: []const u8) !void {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    var diag: root.CompileDiag = .{};
    if (root.compileProgramWasmWithDiag(gpa, src, &unit, &ir, &diag)) |ok| {
        var prog = ok;
        prog.deinit(gpa);
        std.debug.print("expected compile failure for:\n{s}\n", .{src});
        return error.UnexpectedSuccess;
    } else |err| {
        if (err == error.OutOfMemory) return err;
        try std.testing.expect(diag.message.len > 0 and diag.hint.len > 0);
    }
}

test "@gpu_fn lowers across @vertex, @fragment, and @compute; strips unused Runners.active from shaders" {
    const gpa = std.testing.allocator;
    const src =
        \\// CPU-only table with WGSL §15.3 reserved column `active`: MUST be stripped from shaders!
        \\hull Runners[64] {
        \\  active: [64]u8
        \\  hp: [64]f32
        \\}
        \\
        \\gpu hull Occ[1024] {
        \\  mat: [1024]u32
        \\}
        \\
        \\uniform hull FrameU[1] {
        \\  dir: Vec4
        \\  time: f32
        \\}
        \\
        \\hull Weights[16] {
        \\  val: [16]f32
        \\}
        \\
        \\gpu hull LightOut[1024] {
        \\  lit: [1024]f32
        \\}
        \\
        \\@shared fn clamp01(x: f32) -> f32 {
        \\  return clamp(x, 0.0, 1.0)
        \\}
        \\
        \\// Declared BEFORE its callee `sample_occ` to verify topological callee-first emission!
        \\@gpu_fn
        \\fn march(p: Vec2, dir: Vec2, occ: Occ, u: FrameU) -> Vec3 {
        \\  let idx = u32(max(p.x + dir.x, 0.0)) & u32(1023)
        \\  let s = sample_occ(idx, occ, Weights)
        \\  return Vec3(s, clamp01(u.time), 1.0)
        \\}
        \\
        \\@gpu_fn
        \\fn sample_occ(idx: u32, occ: Occ, w: Weights) -> f32 {
        \\  let m = occ.mat[idx & u32(1023)]
        \\  let k = w.val[idx & u32(15)]
        \\  return clamp01(f32(m) * k)
        \\}
        \\
        \\@varying struct VsOut {
        \\  @builtin(position) clip_pos: Vec4
        \\  @location(0) wp: Vec4
        \\}
        \\
        \\@vertex fn vs_main(@builtin(vertex_index) vi: u32, u: FrameU, occ: Occ) -> VsOut {
        \\  let h = sample_occ(vi, occ, Weights)
        \\  return VsOut(Vec4(f32(vi), h, 0.0, 1.0), Vec4(f32(vi), u.time, 0.0, 1.0))
        \\}
        \\
        \\@gpu_fn
        \\fn alpha_cut(a: f32) -> f32 {
        \\  if a < 0.01 {
        \\    discard
        \\  }
        \\  return a
        \\}
        \\
        \\@fragment fn fs_main(fin: VsOut, u: FrameU, occ: Occ) -> Vec4 {
        \\  let a = alpha_cut(1.0)
        \\  return Vec4(march(fin.wp.xy, u.dir.xy, occ, u), a)
        \\}
        \\
        \\@compute(64) fn bake_light(i: u32, out_tbl: mut LightOut, occ: Occ, w: Weights) {
        \\  out_tbl.lit[i] = sample_occ(i, occ, w)
        \\}
        \\
        \\pub action tick_runner(r: mut Runners) {
        \\  r.active[0] = 1
        \\  r.hp[0] = 100.0
        \\}
    ;

    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);

    // 1. render.wgsl: includes FrameU, Occ, Weights; OMITS Runners and LightOut!
    const rw = prog.render_wgsl orelse return error.MissingRenderWgsl;
    try expectContains(rw, &.{
        "struct FrameUUniform {",
        "struct OccSlab {",
        "struct WeightsSlab {",
        "fn clamp01(x: f32) -> f32 {",
        "var<uniform> _tbl_FrameU: FrameUUniform;",
        "var<storage, read> _tbl_Occ: OccSlab;",
        "var<storage, read> _tbl_Weights: WeightsSlab;",
        "fn sample_occ(idx: u32) -> f32 {",
        "let m = _tbl_Occ.mat[idx & 1023u];",
        "let k = _tbl_Weights.val[idx & 15u];",
        "fn march(p: vec2<f32>, dir: vec2<f32>) -> vec3<f32> {",
        "let s = sample_occ(idx);",
        "let h = sample_occ(vi);",
        "fn alpha_cut(a: f32) -> f32 {",
        "discard;",
        "return vec4<f32>(march(fin.wp.xy, _tbl_FrameU.dir.xy), a);",
    });
    try std.testing.expect(std.mem.indexOf(u8, rw, "RunnersSlab") == null);
    try std.testing.expect(std.mem.indexOf(u8, rw, "LightOutSlab") == null);
    // Callee-first topological order: `sample_occ` must appear before `march`!
    try std.testing.expect(std.mem.indexOf(u8, rw, "fn sample_occ(").? < std.mem.indexOf(u8, rw, "fn march(").?);

    // 2. compute.wgsl: includes LightOut, Occ, Weights and ONLY reachable `sample_occ` (NOT `march`, NOT `Runners`, NOT `FrameU`)!
    const cw = prog.compute_wgsl orelse return error.MissingComputeWgsl;
    try expectContains(cw, &.{
        "struct LightOutSlab {",
        "struct OccSlab {",
        "struct WeightsSlab {",
        "var<storage, read_write> _tbl_LightOut: LightOutSlab;",
        "var<storage, read> _tbl_Occ: OccSlab;",
        "var<storage, read> _tbl_Weights: WeightsSlab;",
        "fn sample_occ(idx: u32) -> f32 {",
        "_tbl_LightOut.lit[i] = sample_occ(i);",
    });
    try std.testing.expect(std.mem.indexOf(u8, cw, "RunnersSlab") == null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "FrameUUniform") == null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "fn march(") == null);

    // 3. structs.wgsl keeps all valid tables (Occ, FrameU, Weights, LightOut) and omits CPU-only Runners
    //    with an explanatory comment because `Runners.active` is a WGSL reserved word (keeps structs.wgsl valid WGSL!).
    try std.testing.expect(std.mem.indexOf(u8, prog.wgsl_structs, "struct RunnersSlab {") == null);
    try std.testing.expect(std.mem.indexOf(u8, prog.wgsl_structs, "Table `Runners` omitted from WGSL structs: column `active`") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog.wgsl_structs, "struct OccSlab {") != null);

    // 4. Wasm exports ONLY `tick_runner` (not `@gpu_fn`s and not GPU-only `bake_light`), and runs cleanly in Node!
    try std.testing.expect(std.mem.indexOf(u8, prog.dts, "march") == null);
    try std.testing.expect(std.mem.indexOf(u8, prog.dts, "sample_occ") == null);
    try std.testing.expect(std.mem.indexOf(u8, prog.dts, "bake_light") == null);
    try harness.runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const p = createProgram();
        \\p.actions.tick_runner();
        \\assert.equal(p.tables.Runners.active[0], 1);
        \\assert.equal(p.tables.Runners.hp[0], 100);
    );
}

test "@gpu_fn negative cases fail closed even without hull check" {
    const gpa = std.testing.allocator;
    const cases = [_][]const u8{
        // CPU action calling @gpu_fn
        "hull T[4] { x: [4]f32 }\n@gpu_fn fn g(t: T) -> f32 { return t.x[0] }\npub action bad(t: T) { let v = g(t) }\n",
        // @gpu_fn with mut table
        "hull T[4] { x: [4]f32 }\n@gpu_fn fn g(t: mut T) -> f32 { return t.x[0] }\n@fragment fn fs(t: T) -> Vec4 { return Vec4(g(t)) }\n",
        // Recursive @gpu_fn
        "@gpu_fn fn rec(x: f32) -> f32 { return rec(x - 1.0) }\n@fragment fn fs() -> Vec4 { return Vec4(rec(1.0)) }\n",
        // Mutual recursion in @gpu_fn
        "@gpu_fn fn a(x: f32) -> f32 { return b(x) }\n@gpu_fn fn b(x: f32) -> f32 { return a(x) }\n@fragment fn fs() -> Vec4 { return Vec4(a(1.0)) }\n",
        // Wrong table passed to @gpu_fn
        "hull A[4] { x: [4]f32 }\nhull B[4] { y: [4]f32 }\n@gpu_fn fn g(a: A) -> f32 { return a.x[0] }\n@fragment fn fs(b: B) -> Vec4 { return Vec4(g(b)) }\n",
        // Shader-referenced table with WGSL reserved column `active` in @fragment
        "hull Bad[16] { active: [16]u32 }\n@fragment fn fs(b: Bad) -> Vec4 { return Vec4(f32(b.active[0])) }\n",
        // Shader-referenced table with WGSL reserved column `active` via @gpu_fn
        "gpu hull Bad[16] { active: [16]u32 }\n@gpu_fn fn h(b: Bad) -> u32 { return b.active[0] }\n@fragment fn fs() -> Vec4 { return Vec4(f32(h(Bad))) }\n",
        // @vertex reaching dpdx or discard through @gpu_fn fails closed
        "@gpu_fn fn d(x: f32) -> f32 { return dpdx(x) }\n@vertex fn vs(@builtin(vertex_index) vi: u32) -> Vec4 { return Vec4(d(f32(vi))) }\n@fragment fn fs() -> Vec4 { return Vec4(d(1.0)) }\n",
        "@gpu_fn fn cut(x: f32) -> f32 { if x < 0.5 { discard }\n return x }\n@vertex fn vs(@builtin(vertex_index) vi: u32) -> Vec4 { return Vec4(cut(f32(vi))) }\n",
        // @gpu_fn colliding with @varying struct name fails closed
        "@varying struct VsOut { @builtin(position) pos: Vec4 }\n@gpu_fn fn VsOut(x: f32) -> f32 { return x }\n@fragment fn fs() -> Vec4 { return Vec4(VsOut(1.0)) }\n",
        // @shared fn colliding with @varying struct name fails closed
        "@varying struct VsOut { @builtin(position) pos: Vec4 }\n@shared fn VsOut(x: f32) -> f32 { return x }\n@fragment fn fs() -> Vec4 { return Vec4(VsOut(1.0)) }\n",
    };
    for (cases) |c| try expectCompileFails(gpa, c);
}

test "@gpu_fn mut table parameters in compute: writes, atomics, transitive read_write, and compact gpu hull layout" {
    const gpa = std.testing.allocator;
    const src =
        \\gpu hull Counters[64] {
        \\  acc: [64]i32
        \\  out: [64]f32
        \\  short: u32
        \\}
        \\@workgroup hull Scratch[64] {
        \\  tmp: [64]f32
        \\}
        \\@gpu_fn fn scatter_leaf(idx: u32, delta: i32, g: mut Counters, s: mut Scratch) {
        \\  s.tmp[idx] = f32(delta)
        \\  let _old = atomic_add(g.acc[idx], delta)
        \\  g.out[idx] = s.tmp[idx]
        \\  g.short[idx] = idx
        \\}
        \\@gpu_fn fn scatter_wrap(idx: u32, g: mut Counters, s: mut Scratch) {
        \\  scatter_leaf(idx, 1i, g, s)
        \\}
        \\@compute(64)
        \\fn run_scatter(@builtin(local_invocation_index) lid: u32, g: mut Counters, s: mut Scratch) {
        \\  scatter_wrap(lid, g, s)
        \\}
        \\// Unreachable atomic @gpu_fn must NOT promote Buf.w to atomic<u32>
        \\gpu hull Plain[64] { w: [64]u32 }
        \\@gpu_fn fn unused_atomic(p: mut Plain) { let _o = atomic_add(p.w[0], 1u) }
        \\@compute(64) fn mul_plain(i: u32, p: mut Plain) { p.w[i] *= 2u }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    var prog = try root.compileProgramWasm(gpa, src, &unit, &ir);
    defer prog.deinit(gpa);

    const cw = prog.compute_wgsl orelse return error.MissingComputeWgsl;
    try expectContains(cw, &.{
        "struct CountersSlab {",
        "acc: array<atomic<i32>, 64>,",
        "out: array<f32, 64>,",
        "short: array<u32, 64>,",
        "var<storage, read_write> _tbl_Counters: CountersSlab;",
        "var<workgroup> _wg_Scratch_tmp: array<f32, 64>;",
        "fn scatter_leaf(idx: u32, delta: i32) {",
        "atomicAdd(&_tbl_Counters.acc[idx], delta);",
        "fn scatter_wrap(idx: u32) {",
    });
    // Compact gpu hull header: NO `_pad0` emitted in WGSL or HULL_LAYOUT
    try std.testing.expect(std.mem.indexOf(u8, cw, "_pad0") == null);
    try std.testing.expect(std.mem.indexOf(u8, prog.wgsl_structs, "_pad0") == null);
    try std.testing.expect(std.mem.indexOf(u8, prog.bridge_js, "acc: Object.freeze({ offset: 8, relOffset: 8,") != null);

    // Negative compute cases: read-only caller, mut uniform, non-mut write, direct @workgroup in @fragment,
    // effectful @gpu_fn in inline `if` expression, @tune calling mut @gpu_fn, bare table arg to mut @gpu_fn
    const bad_cases = [_][]const u8{
        "gpu hull T[16] { x: [16]f32 }\n@gpu_fn fn w(i: u32, t: mut T) { t.x[i] = 1.0 }\n@compute(16) fn k(i: u32, t: T) { w(i, t) }\n",
        "uniform hull U[1] { x: f32 }\n@gpu_fn fn w(u: mut U) { }\n@compute(16) fn k(i: u32, u: U) { w(u) }\n",
        "gpu hull T[16] { x: [16]f32 }\n@gpu_fn fn w(i: u32, t: T) { t.x[i] = 1.0 }\n@compute(16) fn k(i: u32, t: mut T) { w(i, t) }\n",
        "@workgroup hull W[16] { x: [16]f32 }\n@gpu_fn fn read_w() -> f32 { return W.x[0] }\n@fragment fn fs() -> Vec4 { return Vec4(read_w()) }\n",
        "gpu hull T[16] { x: [16]u32 }\n@gpu_fn fn inc(t: mut T) -> u32 { return atomic_add(t.x[0], 1u) }\n@compute(16) fn k(i: u32, t: mut T) { let n = if i == 0u { inc(t) } else { 0u }\n if i < 16u { t.x[i] = n } }\n",
        "gpu hull T[64] { x: [64]u32 }\n@gpu_fn fn put(i: u32, t: mut T) { t.x[0] = i }\n@tune\n@compute(64) fn k(i: u32, t: mut T) { put(i, t) }\n",
        "gpu hull T[16] { x: [16]f32 }\n@gpu_fn fn w(i: u32, t: mut T) { t.x[i] = 1.0 }\n@compute(16) fn k(i: u32) { w(i, T) }\n",
    };
    for (bad_cases) |c| try expectCompileFails(gpa, c);
}
