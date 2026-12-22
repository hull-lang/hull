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
