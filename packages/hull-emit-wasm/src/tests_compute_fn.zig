//! End-to-end Wasm32 + WGSL tests for `@compute fn` (single-source GPU compute + CPU Wasm parity).
//! Proves:
//!   1. `@compute(64) fn integrate(i: u32, b: mut Bodies, p: Params)` emits self-contained
//!      `compute.wgsl` with structs, `@shared fn` helpers, `@group(0) @binding(k)` storage slabs,
//!      `@compute @workgroup_size(64)`, and the `_len` bounds guard.
//!   2. Live Node V8 execution of `prog.actions.integrate(i)` across `i = 0..64` (including
//!      out-of-bounds tail invocation `i = 64`) produces exact IEEE-754 f32 parity.
//!   3. Tree-shaking: `.hull` files without `@compute` emit `compute_wgsl == null`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const root = @import("root.zig");

pub fn compileSrc(gpa: std.mem.Allocator, src: []const u8) !root.ProgramWasmBundle {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    return root.compileProgramWasm(gpa, src, &unit, &ir);
}

pub fn runNodeTest(gpa: std.mem.Allocator, bridge_js: []const u8, test_js: []const u8) !void {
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

test "@compute(64) fn emits self-contained compute.wgsl AND executes live Wasm32 parity across 0..64" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Params[1] {
        \\  dt: f32
        \\  damping: f32
        \\}
        \\
        \\hull Bodies[64] {
        \\  x: [64]f32
        \\  vx: [64]f32
        \\}
        \\
        \\@shared fn damp(v: f32, k: f32) -> f32 {
        \\  return v * k
        \\}
        \\
        \\@compute(64)
        \\fn integrate(i: u32, b: mut Bodies, p: Params) {
        \\  let v = damp(b.vx[i], p.damping)
        \\  b.vx[i] = v
        \\  b.x[i] += v * p.dt
        \\}
        \\
    ;

    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    const cw = prog.compute_wgsl orelse return error.MissingComputeWgsl;
    try std.testing.expect(std.mem.indexOf(u8, cw, "struct ParamsSlab {") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "struct BodiesSlab {") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "fn damp(v: f32, k: f32) -> f32 {") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "@group(0) @binding(0) var<storage, read_write> _tbl_Bodies: BodiesSlab;") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "@group(0) @binding(1) var<storage, read> _tbl_Params: ParamsSlab;") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "@compute @workgroup_size(64)") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "fn integrate(@builtin(global_invocation_id) _hull_gid: vec3<u32>) {") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "  if (_hull_gid.x >= _tbl_Bodies._len) { return; }\n  let i: u32 = _hull_gid.x;\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "let v = damp(_tbl_Bodies.vx[i], _tbl_Params.damping);") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "_tbl_Bodies.x[i] += v * _tbl_Params.dt;") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog.dts, "readonly integrate: (i: number) => void;") != null);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const prog = createProgram();
        \\const dt = Math.fround(0.016);
        \\const damping = Math.fround(0.985);
        \\prog.tables.Params.len = 1;
        \\prog.tables.Params.dt[0] = dt;
        \\prog.tables.Params.damping[0] = damping;
        \\prog.tables.Bodies.len = 64;
        \\
        \\const wantX = new Float32Array(64);
        \\const wantVx = new Float32Array(64);
        \\for (let i = 0; i < 64; i++) {
        \\  const x0 = Math.fround(i * 1.25 - 20.0);
        \\  const vx0 = Math.fround((i - 32) * 0.5);
        \\  prog.tables.Bodies.x[i] = x0;
        \\  prog.tables.Bodies.vx[i] = vx0;
        \\  const v = Math.fround(vx0 * damping);
        \\  wantVx[i] = v;
        \\  wantX[i] = Math.fround(x0 + Math.fround(v * dt));
        \\}
        \\
        \\for (let i = 0; i < 64; i++) {
        \\  prog.actions.integrate(i);
        \\}
        \\// Out-of-bounds workgroup tail invocation must return cleanly (GPU parity)
        \\prog.actions.integrate(64);
        \\prog.actions.integrate(999);
        \\
        \\for (let i = 0; i < 64; i++) {
        \\  assert.equal(prog.tables.Bodies.vx[i], wantVx[i], `vx[${i}] exact IEEE-754 mismatch`);
        \\  assert.equal(prog.tables.Bodies.x[i], wantX[i], `x[${i}] exact IEEE-754 mismatch`);
        \\}
    );
}

test "multi-@compute kernel bindings are named after tables and workgroup size defaults to 64" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Params[1] { dt: f32 }
        \\hull Bodies[32] { x: [32]f32, vx: [32]f32 }
        \\
        \\@compute
        \\fn step_a(i: u32, bodies: Bodies, pass: Params) {
        \\  let _k = bodies.x[i] + pass.dt
        \\}
        \\
        \\@compute(workgroup: 128)
        \\fn step_b(gid: u32, b: mut Bodies, p: Params) {
        \\  b.x[gid] += b.vx[gid] * p.dt
        \\}
        \\
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    const cw = prog.compute_wgsl orelse return error.MissingComputeWgsl;
    // `Bodies` upgraded to `read_write` because `step_b` mutates it. Parameter names, even `pass`, do not reach WGSL.
    try std.testing.expect(std.mem.indexOf(u8, cw, "@group(0) @binding(0) var<storage, read_write> _tbl_Bodies: BodiesSlab;") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "@group(0) @binding(1) var<storage, read> _tbl_Params: ParamsSlab;") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "@compute @workgroup_size(64)") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "@compute @workgroup_size(128)") != null);
    try std.testing.expect(std.mem.indexOf(u8, cw, "_tbl_Bodies.x[gid] += _tbl_Bodies.vx[gid] * _tbl_Params.dt;") != null);
}

test "tree-shaking: .hull without @compute emits compute_wgsl == null" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Counter[1] { value: i32 }
        \\pub action inc(c: mut Counter) effects pure {
        \\  c.value += 1
        \\}
        \\
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);
    try std.testing.expectEqual(@as(?[]u8, null), prog.compute_wgsl);
}

test "@compute fn emits <k>_dispatch(start, count) Wasm batch export with exact parity and sound gid-only BCE" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Params[1] { dt: f32 }
        \\hull Bodies[64] { x: [64]f32, vx: [64]f32 }
        \\@compute(64)
        \\fn step(i: u32, b: mut Bodies, p: Params) {
        \\  b.x[i] += b.vx[i] * p.dt
        \\}
        \\
    ;
    const src_aliased =
        \\hull Params[1] { dt: f32 }
        \\hull Bodies[64] { x: [64]f32, vx: [64]f32 }
        \\@compute(64)
        \\fn step(i: u32, b: mut Bodies, p: Params) {
        \\  let j = i
        \\  b.x[j] += b.vx[j] * p.dt
        \\}
        \\
    ;
    var prog_bce = try compileSrc(gpa, src);
    defer prog_bce.deinit(gpa);
    var prog_checked = try compileSrc(gpa, src_aliased);
    defer prog_checked.deinit(gpa);

    // Direct immutable `gid` indexing on the guarded table elides redundant runtime bounds checks.
    try std.testing.expect(prog_bce.wasm_bytes.len < prog_checked.wasm_bytes.len);
    try std.testing.expect(std.mem.indexOf(u8, prog_bce.dts, "readonly step: (i: number) => void;") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog_bce.dts, "readonly step_dispatch: (start: number, count: number) => void;") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog_bce.bridge_js, "step_dispatch: _ex.step_dispatch,") != null);

    try runNodeTest(gpa, prog_bce.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const p1 = createProgram();
        \\const p2 = createProgram();
        \\for (const p of [p1, p2]) {
        \\  p.tables.Params.len = 1;
        \\  p.tables.Params.dt[0] = Math.fround(0.016);
        \\  p.tables.Bodies.len = 64;
        \\  for (let i = 0; i < 64; i++) {
        \\    p.tables.Bodies.x[i] = Math.fround(i * 0.5);
        \\    p.tables.Bodies.vx[i] = Math.fround(i - 32);
        \\  }
        \\}
        \\// Zero-count dispatch is a no-op
        \\p2.actions.step_dispatch(0, 0);
        \\assert.equal(p2.tables.Bodies.x[0], p1.tables.Bodies.x[0]);
        \\// Single-invocation loop vs Wasm-side batch dispatch (including partial ranges & tail OOB)
        \\for (let i = 0; i < 64; i++) p1.actions.step(i);
        \\p2.actions.step_dispatch(0, 20);
        \\p2.actions.step_dispatch(20, 100); // tail past len=64 returns cleanly
        \\for (let i = 0; i < 64; i++) {
        \\  assert.equal(p2.tables.Bodies.x[i], p1.tables.Bodies.x[i], `x[${i}] dispatch parity mismatch`);
        \\}
        \\// Even if host sets len > cap, compute bounds guard clamps at cap=64 safely
        \\p2.tables.Bodies.len = 999;
        \\p2.actions.step_dispatch(64, 32);
        \\// u32 wraparound & huge count (-1 = 0xFFFFFFFF) must not wrap to row 0 or spin 4B times
        \\const row0Before = p2.tables.Bodies.x[0];
        \\p2.actions.step_dispatch(0xFFFFFFFE, 4);
        \\assert.equal(p2.tables.Bodies.x[0], row0Before, "start+count wrap corrupted row 0!");
        \\p2.tables.Bodies.len = 64;
        \\p2.actions.step_dispatch(0, -1);
        \\assert.notEqual(p2.tables.Bodies.x[0], row0Before);
    );
}

test "P0-1 negative runtime trap tests: requires, u8 param, u32 wrap, shadowed/copied gid, and secondary table still trap" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Small[64] { y: [64]f32 }
        \\hull Big[128] { x: [128]f32 }
        \\pub action set_req(i: u32) requires i < 64 effects pure {
        \\  Small.y[i] = 1.0
        \\}
        \\pub action set_u8(i: u8) effects pure {
        \\  Small.y[i] = 2.0
        \\}
        \\pub action set_wrap(i: u32, k: u32) effects pure {
        \\  if i + k < 64 {
        \\    Small.y[i] = 3.0
        \\  }
        \\}
        \\@compute(64)
        \\fn shadow_gid(i: u32, s: mut Small) {
        \\  let mut j: u32 = i
        \\  j += 5000
        \\  s.y[j] = 1.0
        \\}
        \\@compute(64)
        \\fn cross_tbl(i: u32, b: mut Big, s: mut Small) {
        \\  b.x[i] = 1.0
        \\  s.y[i] = 2.0
        \\}
        \\
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const prog = createProgram();
        \\prog.tables.Small.len = 64;
        \\prog.tables.Big.len = 128;
        \\assert.throws(() => prog.actions.set_req(5000), WebAssembly.RuntimeError, "requires must not elide Wasm bounds check");
        \\assert.throws(() => prog.actions.set_u8(5000), WebAssembly.RuntimeError, "u8 param must not elide Wasm bounds check");
        \\assert.throws(() => prog.actions.set_wrap(100, 0xFFFFFFCE), WebAssembly.RuntimeError, "wrapped i+k must still trap");
        \\assert.throws(() => prog.actions.shadow_gid(0), WebAssembly.RuntimeError, "mutated copy of gid must still trap");
        \\prog.actions.cross_tbl(10);
        \\assert.equal(prog.tables.Small.y[10], 2.0);
        \\assert.throws(() => prog.actions.cross_tbl(80), WebAssembly.RuntimeError, "secondary smaller table must still trap");
    );
}

test "P1-10: user function named <k>_dispatch prevents duplicate Wasm export and keeps module valid" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Bodies[16] { x: [16]f32 }
        \\@compute(16)
        \\fn step(i: u32, b: mut Bodies) {
        \\  b.x[i] += 1.0
        \\}
        \\pub fn step_dispatch(a: u32, b: u32) -> u32 {
        \\  return a + b + 7
        \\}
        \\
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const prog = createProgram();
        \\assert.equal(prog.actions.step_dispatch(10, 20), 37);
        \\prog.tables.Bodies.len = 16;
        \\prog.actions.step(0);
        \\assert.equal(prog.tables.Bodies.x[0], 1.0);
    );
}
