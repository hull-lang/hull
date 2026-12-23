//! Unit tests for Track 9B GPU `@tune` WGSL specialization:
//!   1. Default bare `@tune @compute` auto-derives workgroups/items/vecs, markers, metadata, and `<fn>_vec4`.
//!   2. Explicit `@tune(workgroup: [32, 64, 128], items: [2, 4], vec: [1, 4])` and `tune_enabled = false`.
//!   3. Early `return` inside kernel body lowers to `continue;` in both scalar and hoisted-bound 4-lane loops
//!      (and extracts `_hull_body_<fn>` when `return` occurs inside a nested loop).
//!   4. Order-independent kernels with discarded `atomic_add`, read-only ping-pong stencils, or cap < 4
//!      auto-derive `vecs: [1]` safely; cross-row hazards (`g.v[i] = g.v[i - 1]`), used `atomic_add` results,
//!      non-gid writes, 2D kernels, missing default workgroup, and ineligible `vec: [4]` fail closed with `E_TUNE_INELIGIBLE`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const root = @import("root.zig");

fn compileOpts(
    gpa: std.mem.Allocator,
    src: []const u8,
    opts: root.CompileOptions,
    diag_out: ?*root.CompileDiag,
) !root.ProgramWasmBundle {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    return root.compileProgramWasmWithOptions(gpa, src, &unit, &ir, opts, diag_out);
}

test "default @tune @compute emits _hull_items, @hull-tune-meta, coarsened loop, and hoisted-bound _vec4" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Params[1] {
        \\  dt: f32
        \\  damping: f32
        \\}
        \\hull Bodies[1024] {
        \\  x: [1024]f32
        \\  vx: [1024]f32
        \\}
        \\@tune
        \\@compute(64)
        \\fn integrate(i: u32, b: mut Bodies, p: Params) {
        \\  let v = b.vx[i] * p.damping
        \\  b.vx[i] = v
        \\  b.x[i] += v * p.dt
        \\}
        \\
    ;

    var prog = try compileOpts(gpa, src, .{}, null);
    defer prog.deinit(gpa);

    const cw = prog.compute_wgsl orelse return error.MissingComputeWgsl;
    try std.testing.expect(std.mem.indexOf(u8, cw, "const _hull_items_integrate: u32 = 1u;") != null);
    try std.testing.expect(std.mem.indexOf(
        u8,
        cw,
        "// @hull-tune-meta {\"entryPoint\":\"integrate\",\"vec4EntryPoint\":\"integrate_vec4\",\"workgroups\":[32,64,128,256],\"items\":[1,2,4],\"vecs\":[1,4],\"defaultWorkgroup\":64,\"defaultItems\":1,\"defaultVec\":1,\"wgMarker\":\"@workgroup_size(64) /* @hull-tune:integrate */\",\"itemsMarker\":\"const _hull_items_integrate: u32 = 1u;\",\"bitExact\":true}",
    ) != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "@compute @workgroup_size(64) /* @hull-tune:integrate */\nfn integrate(") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "@compute @workgroup_size(64) /* @hull-tune:integrate */\nfn integrate_vec4(") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "let _hull_lanes: u32 = min(4u, _tbl_Bodies._len - _hull_base);") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "for (var _hull_lane: u32 = 0u; _hull_lane < _hull_lanes; _hull_lane = _hull_lane + 1u)") != null);
}

test "explicit @tune(...) spaces, custom default items, and tune_enabled=false plain fallback" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Bodies[512] {
        \\  x: [512]f32
        \\  vx: [512]f32
        \\}
        \\@tune(workgroup: [32, 64, 128], items: [2, 4], vec: [1, 4])
        \\@compute(64)
        \\fn step(i: i32, b: mut Bodies) {
        \\  b.x[i] += b.vx[i]
        \\}
        \\
    ;

    var tuned = try compileOpts(gpa, src, .{ .tune_enabled = true }, null);
    defer tuned.deinit(gpa);
    const cw = tuned.compute_wgsl orelse return error.MissingComputeWgsl;
    try std.testing.expect(std.mem.indexOf(u8, cw, "const _hull_items_step: u32 = 2u;") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "\"workgroups\":[32,64,128],\"items\":[2,4],\"vecs\":[1,4],\"defaultWorkgroup\":64,\"defaultItems\":2,\"defaultVec\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "let i: i32 = i32(_hull_idx);") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "let _hull_lanes: u32 = min(4u, _tbl_Bodies._len - _hull_base);") != null);

    var plain = try compileOpts(gpa, src, .{ .tune_enabled = false }, null);
    defer plain.deinit(gpa);
    const pw = plain.compute_wgsl orelse return error.MissingComputeWgsl;
    try std.testing.expect(std.mem.indexOf(u8, pw, "@hull-tune-meta") == null);
    try std.testing.expect(std.mem.indexOf(u8, pw, "_hull_items_") == null);
    try std.testing.expect(std.mem.indexOf(u8, pw, "step_vec4") == null);
    try std.testing.expect(std.mem.indexOf(u8, pw, "@compute @workgroup_size(64)\nfn step(") != null);
}

test "early return inside tuned kernel lowers to continue in both scalar and vec4 lane loops" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Units[64] {
        \\  alive: [64]u32
        \\  hp: [64]f32
        \\}
        \\@tune(workgroup: [32, 64], items: [1, 2, 4], vec: [1, 4])
        \\@compute(64)
        \\fn heal(i: u32, u: mut Units) {
        \\  if u.alive[i] == 0 {
        \\    return
        \\  }
        \\  u.hp[i] += 1.0
        \\}
        \\
    ;

    var prog = try compileOpts(gpa, src, .{}, null);
    defer prog.deinit(gpa);
    const cw = prog.compute_wgsl orelse return error.MissingComputeWgsl;

    const fn_start = std.mem.indexOf(u8, cw, "fn heal(") orelse return error.MissingEntry;
    const vec4_start = std.mem.indexOf(u8, cw, "fn heal_vec4(") orelse return error.MissingVec4;
    const scalar_body = cw[fn_start..vec4_start];
    try std.testing.expect(std.mem.indexOf(u8, scalar_body, "continue;") != null);
    try std.testing.expect(std.mem.indexOf(u8, scalar_body, "return;") == null);

    const vec4_body = cw[vec4_start..];
    try std.testing.expect(std.mem.indexOf(u8, vec4_body, "continue;") != null);
    try std.testing.expect(std.mem.indexOf(u8, vec4_body, "return;") == null);
}

test "early return inside nested loop extracts _hull_body_<name> helper for exact semantics" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Units[64] {
        \\  hp: [64]f32
        \\}
        \\@tune
        \\@compute(64)
        \\fn clamp_loop(i: u32, u: mut Units) {
        \\  for k in 0..4 {
        \\    if u.hp[i] > 10.0 {
        \\      return
        \\    }
        \\    u.hp[i] += 1.0
        \\  }
        \\}
        \\
    ;

    var prog = try compileOpts(gpa, src, .{}, null);
    defer prog.deinit(gpa);
    const cw = prog.compute_wgsl orelse return error.MissingComputeWgsl;
    try std.testing.expect(std.mem.indexOf(u8, cw, "fn _hull_body_clamp_loop(i: u32) {") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "_hull_body_clamp_loop(_hull_idx);") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "fn clamp_loop_vec4(") != null);
}

test "auto-derived @tune omits vec4 on discarded atomic_add, ping-pong read-only stencil, and cap < 4" {
    const gpa = std.testing.allocator;
    const cases = [_][]const u8{
        // 1. Discarded commutative atomic_add (including after a line ending in `true`) -> row-independent, vecs:[1]
        \\hull Stats[64] {
        \\  hits: [64]u32
        \\}
        \\@tune
        \\@compute(64)
        \\fn bump(i: u32, s: mut Stats) {
        \\  let hit = true
        \\  atomic_add(s.hits[i], 1)
        \\  if hit {
        \\    let _old = atomic_add(s.hits[i], 1)
        \\  }
        \\}
        \\
        ,
        // 2. Read-only ping-pong stencil (reads unmodified Prev[i-1], writes Next[i]) -> bit-exact, vecs:[1]
        \\hull Prev[64] {
        \\  v: [64]f32
        \\}
        \\hull Next[64] {
        \\  v: [64]f32
        \\}
        \\@tune
        \\@compute(64)
        \\fn stencil(i: u32, next: mut Next, prev: Prev) {
        \\  if i > 0 {
        \\    next.v[i] = prev.v[i - 1]
        \\  }
        \\}
        \\
        ,
        // 3. Guard capacity < 4 -> row-independent, vecs:[1]
        \\hull Tiny[2] {
        \\  x: [2]f32
        \\}
        \\@tune
        \\@compute(64)
        \\fn tiny_step(i: u32, t: mut Tiny) {
        \\  t.x[i] += 1.0
        \\}
        \\
    };
    for (cases) |src| {
        var prog = try compileOpts(gpa, src, .{}, null);
        defer prog.deinit(gpa);
        const cw = prog.compute_wgsl orelse return error.MissingComputeWgsl;
        try std.testing.expect(std.mem.indexOf(u8, cw, "\"vecs\":[1]") != null);
        try std.testing.expect(std.mem.indexOf(u8, cw, "vec4EntryPoint") == null);
        try std.testing.expect(std.mem.indexOf(u8, cw, "_vec4(") == null);
    }
}

test "negative oracles: E_TUNE_INELIGIBLE on cross-row hazards, used atomic_add, 2D kernels, and ineligible vec:4" {
    const gpa = std.testing.allocator;
    const cases = [_][]const u8{
        // 1. 2D grid kernel
        \\hull Img[64] { px: [64]f32 }
        \\@tune
        \\@compute(8, 8)
        \\fn blur(x: u32, y: u32, img: mut Img) { img.px[x + y] = 1.0 }
        \\
        ,
        // 2. 1D param with 2D workgroup
        \\hull Buf[64] { x: [64]f32 }
        \\@tune
        \\@compute(8, 8)
        \\fn bad_wg(i: u32, b: mut Buf) { b.x[i] = 1.0 }
        \\
        ,
        // 3. Explicit workgroup list omits default @compute(64)
        \\hull Buf[64] { x: [64]f32 }
        \\@tune(workgroup: [32, 128])
        \\@compute(64)
        \\fn bad_def_wg(i: u32, b: mut Buf) { b.x[i] = 1.0 }
        \\
        ,
        // 4. In-place cross-row read-after-write hazard (`g.v[i] = g.v[i - 1]`) breaks bitExact even with vec:[1]!
        \\hull Grid[64] { v: [64]f32 }
        \\@tune
        \\@compute(64)
        \\fn inplace_hazard(i: u32, g: mut Grid) {
        \\  if i > 0 { g.v[i] = g.v[i - 1] }
        \\}
        \\
        ,
        // 5. Schedule-dependent atomic_add return value used (`let slot = atomic_add(...)`) breaks bitExact!
        \\hull Stats[64] { count: [64]u32, idx: [64]u32 }
        \\@tune
        \\@compute(64)
        \\fn atomic_slot(i: u32, s: mut Stats) {
        \\  let slot = atomic_add(s.count[0], 1)
        \\  s.idx[i] = slot
        \\}
        \\
        ,
        // 6. Non-gid storage write (`b.x[0] = ...`) is a cross-invocation write race!
        \\hull Buf[64] { x: [64]f32 }
        \\@tune
        \\@compute(64)
        \\fn non_gid_write(i: u32, b: mut Buf) { b.x[0] = f32(i) }
        \\
        ,
        // 7. Explicit vec:[4] with discarded atomic_add
        \\hull Stats[64] { hits: [64]u32 }
        \\@tune(vec: [1, 4])
        \\@compute(64)
        \\fn atomic_bad_vec4(i: u32, s: mut Stats) { let _old = atomic_add(s.hits[i], 1) }
        \\
        ,
        // 8. Explicit vec:[4] with read-only non-gid stencil
        \\hull Prev[64] { v: [64]f32 }
        \\hull Next[64] { v: [64]f32 }
        \\@tune(vec: [4])
        \\@compute(64)
        \\fn stencil_bad_vec4(i: u32, next: mut Next, prev: Prev) {
        \\  if i > 0 { next.v[i] = prev.v[i - 1] }
        \\}
        \\
        ,
        // 9. Explicit vec:[4] with guard cap < 4
        \\hull Tiny[2] { x: [2]f32 }
        \\@tune(vec: [1, 4])
        \\@compute(64)
        \\fn tiny_bad(i: u32, t: mut Tiny) { t.x[i] += 1.0 }
        \\
        ,
        // 10. Transitive `@gpu_fn` reading a written table (`outer` -> `inner` -> `Grid.v[i - 1]`)
        \\hull Grid[64] { v: [64]f32 }
        \\@gpu_fn fn inner(i: u32) -> f32 { return Grid.v[i - 1] }
        \\@gpu_fn fn outer(i: u32) -> f32 { return inner(i) }
        \\@tune
        \\@compute(64)
        \\fn transitive_gfn(i: u32, g: mut Grid) {
        \\  if i > 0 { g.v[i] = outer(i) }
        \\}
        \\
        ,
        // 11. Multiline `let slot =\n atomic_add(...)` where `slot` is used
        \\hull Stats[64] { hits: [64]u32, idx: [64]u32 }
        \\@tune
        \\@compute(64)
        \\fn multiline_atomic(i: u32, s: mut Stats) {
        \\  let slot =
        \\    atomic_add(s.hits[0], 1)
        \\  s.idx[i] = slot
        \\}
        \\
        ,
        // 12. Write to scalar storage column (`p.dt = 1.0`)
        \\hull Params[1] { dt: f32 }
        \\hull Buf[64] { x: [64]f32 }
        \\@tune
        \\@compute(64)
        \\fn scalar_write(i: u32, b: mut Buf, p: mut Params) {
        \\  b.x[i] += 1.0
        \\  p.dt = 1.0
        \\}
        \\
        ,
        // 13. Reading a column mutated by `atomic_add` in the same kernel
        \\hull Stats[64] { hits: [64]u32, out: [64]u32 }
        \\@tune
        \\@compute(64)
        \\fn read_atomic(i: u32, s: mut Stats) {
        \\  let _old = atomic_add(s.hits[0], 1)
        \\  s.out[i] = s.hits[i]
        \\}
        \\
        ,
        // 14. Shadowing gid parameter inside tuned kernel
        \\hull Buf[64] { x: [64]f32 }
        \\@tune
        \\@compute(64)
        \\fn shadow_gid(i: u32, b: mut Buf) {
        \\  { let i: u32 = 0
        \\    b.x[i] = 1.0 }
        \\}
        \\
        ,
        // 15. Companion `<name>_vec4` name collision
        \\hull Buf[64] { x: [64]f32 }
        \\pub fn collide_vec4() -> u32 { return 1 }
        \\@tune
        \\@compute(64)
        \\fn collide(i: u32, b: mut Buf) { b.x[i] += 1.0 }
        \\
    };
    for (cases) |src| {
        var diag: root.CompileDiag = .{};
        try std.testing.expectError(error.TuneIneligible, compileOpts(gpa, src, .{}, &diag));
        try std.testing.expect(diag.message.len > 0);
        try std.testing.expect(diag.hint.len > 0);
    }
}
