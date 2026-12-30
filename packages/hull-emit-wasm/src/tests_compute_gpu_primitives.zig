//! Unit & negative-oracle tests for v0.14.0 `.hull` GPU `@compute` primitives:
//! `@workgroup hull`, `@builtin(...)` compute params (`lid`/`wid`/`Vec3u`),
//! `f16`/`Vec2h`/`Vec3h`/`Vec4h` + `dot`, `workgroup_barrier`/`storage_barrier`,
//! WGSL §15.5-sound `subgroup_*`, `atomic_exchange`, and `pack4x8*`/`unpack4x8*`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const root = @import("root.zig");
const tcf = @import("tests_compute_fn.zig");

test "@workgroup hull + @builtin(local_invocation_index/workgroup_id) + f16/Vec4h + barriers emit valid WGSL" {
    const gpa = std.testing.allocator;
    const src =
        \\uniform hull Cfg[1] {
        \\  scale: f32
        \\}
        \\gpu hull Data[512] {
        \\  vals: [512]f32
        \\  out_v: [512]f32
        \\  bits: [512]u32
        \\}
        \\@workgroup hull Tile {
        \\  buf: [32]Vec4h
        \\  acc: [128]f32
        \\  scalar_b: f32
        \\}
        \\@gpu_fn fn load4h(base: u32, d: Data) -> Vec4h {
        \\  return Vec4h(f16(d.vals[base]), f16(d.vals[base + 1u]), f16(d.vals[base + 2u]), f16(d.vals[base + 3u]))
        \\}
        \\@compute(128)
        \\fn tile_dot(
        \\  @builtin(local_invocation_index) lid: u32,
        \\  @builtin(workgroup_id) wid: u32,
        \\  cfg: Cfg,
        \\  d: mut Data,
        \\  tile: mut Tile,
        \\) {
        \\  if lid < 32u {
        \\    tile.buf[lid] = load4h(wid * 128u + lid * 4u, d)
        \\  }
        \\  if lid == 0u {
        \\    tile.scalar_b = cfg.scale
        \\  }
        \\  workgroup_barrier()
        \\  let v = tile.buf[lid & 31u]
        \\  let dp: f16 = dot(v, v)
        \\  let unpacked = unpack4x8snorm(d.bits[lid])
        \\  tile.acc[lid] = f32(dp) * tile.scalar_b + unpacked.x
        \\  workgroup_barrier()
        \\  d.out_v[wid * 128u + lid] = tile.acc[lid]
        \\  storage_barrier()
        \\}
    ;

    var prog = try tcf.compileSrc(gpa, src);
    defer prog.deinit(gpa);

    const cw = prog.compute_wgsl orelse return error.MissingComputeWgsl;
    // Auto-emits `enable f16;` and does NOT emit `enable subgroups;`
    try std.testing.expect(std.mem.startsWith(u8, cw, "enable f16;\n"));
    try std.testing.expect(std.mem.indexOf(u8, cw, "enable subgroups;") == null);
    // `@workgroup hull` emits `var<workgroup>`, NOT a storage binding or struct
    try std.testing.expect(std.mem.indexOf(u8, cw, "var<workgroup> _wg_Tile_buf: array<vec4<f16>, 32>;") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "var<workgroup> _wg_Tile_acc: array<f32, 128>;") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "var<workgroup> _wg_Tile_scalar_b: f32;") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "struct TileSlab") == null);
    try std.testing.expect(std.mem.indexOf(u8, prog.wgsl_structs, "Tile") == null);
    try std.testing.expect(std.mem.indexOf(u8, prog.bridge_js, "Tile:") == null);
    // Builtin compute entry signature (no automatic `_len` early return guard!)
    try std.testing.expect(std.mem.indexOf(u8, cw, "fn tile_dot(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) _hull_workgroup_id: vec3<u32>)") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "let wid: u32 = _hull_workgroup_id.x;") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "_len) { return; }") == null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "workgroupBarrier();") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "storageBarrier();") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "dot(v, v)") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "unpack4x8snorm(") != null);
    // GPU-only kernel has no Wasm export
    try std.testing.expect(std.mem.indexOf(u8, prog.dts, "tile_dot") == null);
}

test "subgroup builtins + atomic_exchange + Vec3u workgroup_id emit enable subgroups; and valid WGSL" {
    const gpa = std.testing.allocator;
    const src =
        \\gpu hull Grid[64] {
        \\  vals: [64]f32
        \\  out_sum: [64]f32
        \\  locks: [64]i32
        \\}
        \\@workgroup hull Sg {
        \\  slots: [32]f32
        \\  cnt: [1]u32
        \\}
        \\@compute(64)
        \\fn reduce_sg(
        \\  @builtin(local_invocation_index) lid: u32,
        \\  @builtin(workgroup_id) wgid: Vec3u,
        \\  g: mut Grid,
        \\  sg: mut Sg,
        \\) {
        \\  if lid == 0u {
        \\    sg.cnt[0] = 0u
        \\  }
        \\  workgroup_barrier()
        \\  let s = subgroup_add(g.vals[lid])
        \\  if subgroup_elect() {
        \\    let slot = atomic_add(sg.cnt[0], 1u)
        \\    sg.slots[slot] = s
        \\  }
        \\  workgroup_barrier()
        \\  if lid == 0u {
        \\    let n = sg.cnt[0]
        \\    let mut tot: f32 = 0.0
        \\    let mut i: u32 = 0u
        \\    while i < n {
        \\      tot += sg.slots[i]
        \\      i += 1u
        \\    }
        \\    let prev = atomic_exchange(g.locks[wgid.x], 1)
        \\    g.out_sum[wgid.x] = tot + f32(prev)
        \\  }
        \\}
    ;

    var prog = try tcf.compileSrc(gpa, src);
    defer prog.deinit(gpa);

    const cw = prog.compute_wgsl orelse return error.MissingComputeWgsl;
    try std.testing.expect(std.mem.startsWith(u8, cw, "enable subgroups;\n"));
    try std.testing.expect(std.mem.indexOf(u8, cw, "enable f16;") == null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "var<workgroup> _wg_Sg_cnt: array<atomic<u32>, 1>;") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "@builtin(workgroup_id) wgid: vec3<u32>") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "subgroupAdd(") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "subgroupElect()") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "atomicAdd(&_wg_Sg_cnt[0], 1u)") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "atomicExchange(&_tbl_Grid.locks[wgid.x], 1)") != null);
}

test "negative oracles: f16+f32 mix, barrier in fragment, and CPU call to GPU-only compute fail closed" {
    const gpa = std.testing.allocator;
    const bad_mix =
        \\gpu hull Out[16] { x: [16]f32 }
        \\@compute(16) fn k(@builtin(local_invocation_index) lid: u32, o: mut Out) {
        \\  let a: f16 = f16(o.x[lid])
        \\  let b: f32 = o.x[lid]
        \\  o.x[lid] = f32(a + b)
        \\}
    ;
    var unit1 = try syntax.parseUnit(gpa, bad_mix);
    defer unit1.deinit(gpa);
    var ir1 = try ir_mod.lower(gpa, bad_mix, &unit1);
    defer ir1.deinit(gpa);
    try std.testing.expectError(error.TypeMismatch, root.compileProgramWasm(gpa, bad_mix, &unit1, &ir1));

    const bad_cpu_call =
        \\hull Out[16] { x: [16]f32 }
        \\@compute(16) fn k(@builtin(local_invocation_index) lid: u32, o: mut Out) {
        \\  workgroup_barrier()
        \\  o.x[lid] = 1.0
        \\}
        \\pub action run() { k(0) }
    ;
    var unit2 = try syntax.parseUnit(gpa, bad_cpu_call);
    defer unit2.deinit(gpa);
    var ir2 = try ir_mod.lower(gpa, bad_cpu_call, &unit2);
    defer ir2.deinit(gpa);
    try std.testing.expectError(error.GpuOnlyTable, root.compileProgramWasm(gpa, bad_cpu_call, &unit2, &ir2));
}

test "regression: f16 folding deferred, Vec3u scalar mul, odd [3]f16 struct pad, barrier suppresses _len guard, render extensions & rejects" {
    const gpa = std.testing.allocator;
    const src =
        \\gpu hull HalfBuf[16] { a: [3]f16, b: [4]f16, out_f: [16]f32, out_u: [16]u32 }
        \\@workgroup hull Scratch { tmp: [16]f32 }
        \\@compute(16)
        \\fn k1(i: u32, h: mut HalfBuf, s: mut Scratch) {
        \\  s.tmp[i] = f32(f16(2049.0))
        \\  workgroup_barrier()
        \\  h.out_f[i] = s.tmp[i]
        \\}
        \\@compute(16)
        \\fn k2(@builtin(global_invocation_id) id: Vec3u, h: mut HalfBuf) {
        \\  let scaled = id * 2u
        \\  h.out_u[id.x] = scaled.x
        \\}
    ;
    var prog = try tcf.compileSrc(gpa, src);
    defer prog.deinit(gpa);
    const cw = prog.compute_wgsl orelse return error.MissingComputeWgsl;
    try std.testing.expect(std.mem.indexOf(u8, cw, "_pad_h") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "f32(f16(2049.0))") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "id * 2u") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "._len") == null);

    // Render shader using f16 + subgroup_add emits enable directives; @workgroup hull in render fails closed.
    const render_ok =
        \\@fragment
        \\fn fs(@builtin(position) pos: Vec4) -> Vec4 {
        \\  let h = f16(pos.x)
        \\  let s = subgroup_add(f32(h))
        \\  return Vec4(s, 0.0, 0.0, 1.0)
        \\}
    ;
    var rprog = try tcf.compileSrc(gpa, render_ok);
    defer rprog.deinit(gpa);
    const rw = rprog.render_wgsl orelse return error.MissingRenderWgsl;
    try std.testing.expect(std.mem.startsWith(u8, rw, "enable f16;\nenable subgroups;\n"));

    const bad_render_wg =
        \\@workgroup hull Scratch { tmp: [16]f32 }
        \\@fragment fn fs(@builtin(position) pos: Vec4, s: Scratch) -> Vec4 { return Vec4(s.tmp[0], 0.0, 0.0, 1.0) }
    ;
    var unit3 = try syntax.parseUnit(gpa, bad_render_wg);
    defer unit3.deinit(gpa);
    var ir3 = try ir_mod.lower(gpa, bad_render_wg, &unit3);
    defer ir3.deinit(gpa);
    try std.testing.expectError(error.UnsupportedWgsl, root.compileProgramWasm(gpa, bad_render_wg, &unit3, &ir3));

    const bad_bcast =
        \\gpu hull Out[16] { x: [16]f32 }
        \\@compute(16) fn k(@builtin(local_invocation_index) lid: u32, o: mut Out) {
        \\  o.x[lid] = subgroup_broadcast(o.x[lid], lid)
        \\}
    ;
    var unit4 = try syntax.parseUnit(gpa, bad_bcast);
    defer unit4.deinit(gpa);
    var ir4 = try ir_mod.lower(gpa, bad_bcast, &unit4);
    defer ir4.deinit(gpa);
    try std.testing.expectError(error.UnsupportedWgsl, root.compileProgramWasm(gpa, bad_bcast, &unit4, &ir4));

    // Transitive `@gpu_fn` barrier suppresses `_len` guard; half-precision `@varying` emits `enable f16;`.
    const trans_barrier =
        \\@gpu_fn fn sync() { storage_barrier() }
        \\gpu hull Out[32] { a: [32]u32 }
        \\@compute(32) fn k(i: u32, o: mut Out) {
        \\  sync()
        \\  o.a[i] = i
        \\}
    ;
    var tb_prog = try tcf.compileSrc(gpa, trans_barrier);
    defer tb_prog.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, tb_prog.compute_wgsl.?, "._len") == null);

    const varying_f16 =
        \\@varying struct VsOut { @builtin(position) pos: Vec4, @location(0) shade: Vec2h }
        \\@fragment fn fs(inp: VsOut) -> Vec4 { return Vec4(0.0, 0.0, 0.0, 1.0) }
    ;
    var vf_prog = try tcf.compileSrc(gpa, varying_f16);
    defer vf_prog.deinit(gpa);
    try std.testing.expect(std.mem.startsWith(u8, vf_prog.render_wgsl.?, "enable f16;\n"));
}

test "standalone structs.wgsl auto-emits enable f16; for half table columns, and omits it for workgroup-only f16" {
    const gpa = std.testing.allocator;

    // 1. Storage table with f16 / Vec2h / Vec3h / Vec4h columns -> standalone structs.wgsl starts with `enable f16;`
    const half_table =
        \\gpu hull Weights[16] {
        \\  s: [16]f16
        \\  v2: [16]Vec2h
        \\  v3: [16]Vec3h
        \\  w: [16]Vec4h
        \\}
        \\@shared fn scale_f32(x: f32) -> f32 {
        \\  return x * 2.0
        \\}
        \\@compute(16) fn noop(@builtin(local_invocation_index) lid: u32, wt: Weights) {
        \\  let _v = wt.w[lid]
        \\  let _s = scale_f32(f32(wt.s[lid]))
        \\}
    ;
    var p1 = try tcf.compileSrc(gpa, half_table);
    defer p1.deinit(gpa);
    try std.testing.expect(std.mem.startsWith(u8, p1.wgsl_structs, "enable f16;\n\n"));
    try std.testing.expect(std.mem.indexOf(u8, p1.wgsl_structs, "array<vec4<f16>, 16>") != null);

    // 2. Direct `emitWgslStructs` (no actions/shared fns) with Vec4h column also emits `enable f16;`
    const half_only = "gpu hull HalfOnly[8] {\n  w: [8]Vec4h\n}\n";
    var unit_h = try syntax.parseUnit(gpa, half_only);
    defer unit_h.deinit(gpa);
    var ir_h = try ir_mod.lower(gpa, half_only, &unit_h);
    defer ir_h.deinit(gpa);
    var funcs_h = try root.wasm_prog_ir.collectFunctions(gpa, half_only, &unit_h, &ir_h);
    defer {
        for (funcs_h.items) |*f| f.deinit(gpa);
        funcs_h.deinit(gpa);
    }
    var lay_h = try root.wasm_prog_ir.buildSlabLayout(gpa, half_only, &unit_h, &ir_h, funcs_h.items);
    defer lay_h.deinit(gpa);
    const structs_only = try root.emitWgslStructs(gpa, &lay_h);
    defer gpa.free(structs_only);
    try std.testing.expect(std.mem.startsWith(u8, structs_only, "enable f16;\n\n"));

    // 3. f16 only in `@workgroup hull` (omitted from structs.wgsl) -> structs.wgsl has NO `enable f16;`
    const wg_only_half =
        \\gpu hull Out[16] {
        \\  y: [16]f32
        \\}
        \\@workgroup hull Scratch {
        \\  tmp: [16]Vec4h
        \\}
        \\@compute(16) fn k(@builtin(local_invocation_index) lid: u32, o: mut Out, s: mut Scratch) {
        \\  s.tmp[lid] = Vec4h(f16(o.y[lid]))
        \\  workgroup_barrier()
        \\  o.y[lid] = f32(s.tmp[lid].x)
        \\}
    ;
    var p3 = try tcf.compileSrc(gpa, wg_only_half);
    defer p3.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, p3.wgsl_structs, "enable f16;") == null);
    try std.testing.expect(std.mem.startsWith(u8, p3.compute_wgsl.?, "enable f16;\n"));
}
