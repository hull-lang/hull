//! Unit & live Node execution tests for compile-time Wasm export pruning (`--keep`),
//! `--no-simd`, and `--strip-columns` in `hull-emit-wasm`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const emit = @import("wasm_prog_emit.zig");

fn compileWithOpts(
    gpa: std.mem.Allocator,
    source: []const u8,
    opts: emit.CompileOptions,
    diag_out: ?*emit.CompileDiag,
) !emit.ProgramWasmBundle {
    var unit = try syntax.parseUnit(gpa, source);
    defer unit.deinit(gpa);
    var ir_mod = try ir.lower(gpa, source, &unit);
    defer ir_mod.deinit(gpa);
    return emit.compileProgramWasmWithOptions(gpa, source, &unit, &ir_mod, opts, diag_out);
}

fn runNodeScript(stdin_data: []const u8) !void {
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
        try w.interface.writeAll(stdin_data);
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

test "keep_exports prunes unused actions, helpers, math helpers, and state helpers while preserving layoutHash and exact execution" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Bodies[16] {
        \\  x: f32
        \\  y: f32
        \\}
        \\
        \\fn helper_add(v: f32) -> f32 {
        \\  return v + 2.5
        \\}
        \\
        \\fn unused_trig(a: f32) -> f32 {
        \\  return sin(a) + cos(a) + exp(a) + atan2(a, 1.0) + pow(a, 2.0)
        \\}
        \\
        \\pub action step(b: mut Bodies, dt: f32) {
        \\  b.x[0] = helper_add(b.x[0] + dt)
        \\}
        \\
        \\pub action debug_heavy(b: mut Bodies) {
        \\  b.y[0] = unused_trig(b.x[0] + 1.0)
        \\}
        \\
    ;

    var full = try compileWithOpts(gpa, src, .{}, null);
    defer full.deinit(gpa);

    var kept = try compileWithOpts(gpa, src, .{
        .keep_exports = &.{"step"},
    }, null);
    defer kept.deinit(gpa);

    // Pruning drops debug_heavy, unused_trig, all 5 math helpers, hull_slab_hash, and hull_reset_authoritative.
    try std.testing.expect(kept.wasm_bytes.len < full.wasm_bytes.len);
    try std.testing.expectEqual(@as(u32, 2), kept.func_count); // step + helper_add
    try std.testing.expectEqual(full.total_hull_bytes, kept.total_hull_bytes);
    try std.testing.expectEqual(full.min_pages, kept.min_pages);
    try std.testing.expectEqualStrings(full.wgsl_structs, kept.wgsl_structs);
    try std.testing.expect(std.mem.indexOf(u8, kept.bridge_js, "debug_heavy") == null);
    try std.testing.expect(std.mem.indexOf(u8, kept.bridge_js, "hull_slab_hash") == null);
    try std.testing.expect(std.mem.indexOf(u8, kept.dts, "debug_heavy") == null);
    try std.testing.expect(std.mem.indexOf(u8, kept.dts, "readonly step:") != null);

    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, kept.bridge_js);
    try script.appendSlice(gpa,
        \\
        \\import assert from "node:assert/strict";
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const prog = createProgram();
        \\assert.deepEqual(Object.keys(prog.actions).sort(), ["step"]);
        \\assert.deepEqual(Object.keys(prog.exports).sort(), ["memory", "step"]);
        \\prog.actions.step(1.5);
        \\assert.equal(prog.tables.Bodies.x[0], 4.0);
        \\assert.equal(prog.tables.Bodies.y.length, 16);
        \\prog.dispose();
        \\
    );
    try runNodeScript(script.items);
}

test "keep_exports supports compute _dispatch without exporting raw kernel, and preserves state helpers when requested" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Items[8] {
        \\  val: [8]f32
        \\}
        \\
        \\@compute(workgroup: 64)
        \\fn scale(i: u32, items: mut Items) {
        \\  if i < 8 {
        \\    items.val[i] = items.val[i] * 2.0
        \\  }
        \\}
        \\
        \\pub action unused_clear(items: mut Items) {
        \\  items.val[0] = 0.0
        \\}
        \\
    ;

    var bundle = try compileWithOpts(gpa, src, .{
        .keep_exports = &.{ "scale_dispatch", "hull_slab_hash" },
    }, null);
    defer bundle.deinit(gpa);

    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, bundle.bridge_js);
    try script.appendSlice(gpa,
        \\
        \\import assert from "node:assert/strict";
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const prog = createProgram();
        \\assert.deepEqual(Object.keys(prog.actions).sort(), ["hull_slab_hash", "scale_dispatch"]);
        \\assert.deepEqual(Object.keys(prog.exports).sort(), ["hull_slab_hash", "memory", "scale_dispatch"]);
        \\const h0 = prog.actions.hull_slab_hash();
        \\prog.tables.Items.len = 2;
        \\prog.tables.Items.val[0] = 3.0;
        \\prog.tables.Items.val[1] = 5.0;
        \\prog.actions.scale_dispatch(0, 2);
        \\assert.equal(prog.tables.Items.val[0], 6.0);
        \\assert.equal(prog.tables.Items.val[1], 10.0);
        \\assert.notEqual(prog.actions.hull_slab_hash(), h0);
        \\prog.dispose();
        \\
    );
    try runNodeScript(script.items);
}

test "include_simd=false and include_layout_columns=false shrink bridge_js cleanly while keeping runtime intact" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Particles[32] {
        \\  x: [32]f32
        \\  y: [32]f32
        \\}
        \\pub action bump() {
        \\  Particles.x[0] += 1.0
        \\}
        \\
    ;

    var full = try compileWithOpts(gpa, src, .{}, null);
    defer full.deinit(gpa);

    var slim = try compileWithOpts(gpa, src, .{
        .keep_exports = &.{"bump"},
        .include_simd = false,
        .include_layout_columns = false,
    }, null);
    defer slim.deinit(gpa);

    try std.testing.expect(slim.bridge_js.len + 2500 < full.bridge_js.len);
    try std.testing.expect(std.mem.indexOf(u8, slim.bridge_js, "_simdB64") == null);
    try std.testing.expect(std.mem.indexOf(u8, slim.bridge_js, "_getSimdModule") == null);
    try std.testing.expect(std.mem.indexOf(u8, slim.dts, "readonly simd:") == null);

    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, slim.bridge_js);
    try script.appendSlice(gpa,
        \\
        \\import assert from "node:assert/strict";
        \\assert.equal(SIMD_WASM_BYTES.byteLength, 0);
        \\assert.deepEqual(Object.keys(HULL_LAYOUT.tables.Particles.columns), []);
        \\assert.ok(HULL_LAYOUT.tables.Particles.totalBytes > 0);
        \\const prog = createProgram();
        \\prog.actions.bump();
        \\assert.equal(prog.tables.Particles.x[0], 1.0);
        \\assert.throws(() => prog.simd, /--no-simd/);
        \\prog.dispose();
        \\assert.equal(prog.simd, null);
        \\
    );
    try runNodeScript(script.items);
}

test "unknown keep_exports name fails closed with UnknownKeepExport diagnostic" {
    const gpa = std.testing.allocator;
    const src =
        \\fn priv_helper() -> i32 { return 1 }
        \\pub action run() -> i32 { return priv_helper() }
        \\
    ;

    var diag: emit.CompileDiag = .{};
    try std.testing.expectError(
        error.UnknownKeepExport,
        compileWithOpts(gpa, src, .{ .keep_exports = &.{"priv_helper"} }, &diag),
    );
    try std.testing.expectEqualStrings("priv_helper", diag.token_text);

    var diag2: emit.CompileDiag = .{};
    try std.testing.expectError(
        error.UnknownKeepExport,
        compileWithOpts(gpa, src, .{ .keep_exports = &.{"does_not_exist"} }, &diag2),
    );
    try std.testing.expectEqualStrings("does_not_exist", diag2.token_text);
}

test "keep_exports rejects orphaned @tune accessors, keeps transitive @tune helpers, and guards missing exports" {
    const gpa = std.testing.allocator;
    const src =
        \\hull B[64] {
        \\  x: [64]f32
        \\  y: [64]f32
        \\}
        \\@tune(tile: [32, 0], unroll: [1, 2])
        \\fn helper_x(n: u32) {
        \\  for i in 0..n { B.x[i] += 1.0 }
        \\}
        \\pub action driver(n: u32) {
        \\  helper_x(n)
        \\}
        \\@tune(tile: [32, 0], unroll: [1, 2])
        \\pub action step(n: u32) {
        \\  for i in 0..n { B.y[i] += 2.0 }
        \\}
        \\pub action init() {
        \\  B.x[0] = 0.0
        \\}
        \\
    ;

    // 1. Orphaned @tune accessor for unkept `step` fails closed with specific diagnostic (never over-exports).
    var diag: emit.CompileDiag = .{};
    try std.testing.expectError(
        error.UnknownKeepExport,
        compileWithOpts(gpa, src, .{ .keep_exports = &.{ "init", "__hull_set_tune_tile_step" } }, &diag),
    );
    try std.testing.expectEqualStrings("__hull_set_tune_tile_step", diag.token_text);
    try std.testing.expect(std.mem.indexOf(u8, diag.message, "target `@tune` function") != null);
    try std.testing.expect(std.mem.indexOf(u8, diag.hint, "Include the target `@tune` function") != null);

    // 2. Keeping `driver` transitively keeps private `@tune fn helper_x` and its accessors, while pruning `step`.
    var kept_drv = try compileWithOpts(gpa, src, .{ .keep_exports = &.{"driver"} }, null);
    defer kept_drv.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), kept_drv.tune_spaces.len);
    try std.testing.expectEqualStrings("helper_x", kept_drv.tune_spaces[0].fn_name);
    try std.testing.expect(std.mem.indexOf(u8, kept_drv.bridge_js, "__hull_set_tune_tile_step") == null);

    // 3. Keeping `step` + its accessor succeeds, and missing export in a mismatched Wasm throws clear Error (not TypeError).
    var kept_step = try compileWithOpts(gpa, src, .{ .keep_exports = &.{ "step", "__hull_set_tune_tile_step" } }, null);
    defer kept_step.deinit(gpa);
    var only_init = try compileWithOpts(gpa, src, .{ .keep_exports = &.{"init"} }, null);
    defer only_init.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), only_init.tune_spaces.len);

    // Feed `only_init` Wasm bytes into `kept_step`'s bridge (which has HULL_TUNE_SPACES.step) to test missing-export guard!
    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, kept_step.bridge_js);
    try script.appendSlice(gpa, "\nimport assert from \"node:assert/strict\";\nconst initWasm = new Uint8Array([");
    for (only_init.wasm_bytes, 0..) |b, i| {
        if (i > 0) try script.append(gpa, ',');
        try script.print(gpa, "{d}", .{b});
    }
    try script.appendSlice(gpa,
        \\]);
        \\const prog = createProgramFromBytes(initWasm);
        \\assert.throws(() => prog.setTuneConfig("step", { tile: 32 }), (e) => e instanceof Error && !(e instanceof TypeError) && /missing from Wasm/.test(e.message));
        \\assert.throws(() => prog.getTuneConfig("step"), (e) => e instanceof Error && !(e instanceof TypeError) && /missing from Wasm/.test(e.message));
        \\prog.dispose();
        \\
    );
    try runNodeScript(script.items);
}

test "E_TUNE_INELIGIBLE reports specific stride-mismatch diagnostics for mixed SoA/aosoa4 and mixed aosoa4 strides" {
    const gpa = std.testing.allocator;
    const mix_soa_src =
        \\hull Flat[64] { v: [64]f32 }
        \\@layout(aosoa4)
        \\hull Pack[64] { v: [64]f32 }
        \\@tune
        \\pub action mix_layouts(n: u32) {
        \\  for i in 0..n { Pack.v[i] = Flat.v[i] + 1.0 }
        \\}
        \\
    ;
    var d1: emit.CompileDiag = .{};
    try std.testing.expectError(error.TuneIneligible, compileWithOpts(gpa, mix_soa_src, .{}, &d1));
    try std.testing.expect(std.mem.indexOf(u8, d1.message, "mixes SoA and `@layout(aosoa4)`") != null);
    try std.testing.expect(std.mem.indexOf(u8, d1.hint, "block strides") != null);

    const mix_stride_src =
        \\@layout(aosoa4)
        \\hull Narrow[64] { a: [64]f32 }
        \\@layout(aosoa4)
        \\hull Wide[64] { a: [64]f32  b: [64]f32 }
        \\@tune
        \\pub action mix2(n: u32) {
        \\  for i in 0..n { Wide.a[i] = Narrow.a[i] + 1.0 }
        \\}
        \\
    ;
    var d2: emit.CompileDiag = .{};
    try std.testing.expectError(error.TuneIneligible, compileWithOpts(gpa, mix_stride_src, .{}, &d2));
    try std.testing.expect(std.mem.indexOf(u8, d2.message, "different block strides") != null);
    try std.testing.expect(std.mem.indexOf(u8, d2.hint, "same block stride") != null);
}
