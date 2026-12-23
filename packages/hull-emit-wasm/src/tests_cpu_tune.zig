//! Comprehensive CPU `@tune` tests:
//! 1. Temporal-tiled + unrolled & standalone-tiled `@tune` actions produce exact bit-identical
//!    slab memory across ALL `(tile, unroll)` configs in `hull-wasm-vm`, Node V8, and Bun JSC.
//! 2. Exact trap parity on out-of-bounds calls vs scalar reference.
//! 3. Negative oracles: `error.TuneIneligible` on non-vectorizable, reduction-only, and
//!    non-independent cross-row loops.
//! 4. `HULL_TUNE_SPACES`, `setTuneConfig`, `getTuneConfig`, `.d.ts` contract, zero overhead on
//!    non-`@tune` functions, and `wasm_prog_prune` (`--keep`) preservation in Node V8.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const vm = @import("hull_wasm_vm");
const root = @import("root.zig");

const gpa = std.testing.allocator;

fn compile(src: []const u8, opts: root.CompileOptions, diag_out: ?*root.CompileDiag) !root.ProgramWasmBundle {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    return root.compileProgramWasmWithOptions(gpa, src, &unit, &ir, opts, diag_out);
}

fn runJsRuntime(argv: []const []const u8, stdin_data: []const u8) !void {
    var child = try std.process.spawn(std.testing.io, .{ .argv = argv, .stdin = .pipe, .stdout = .pipe, .stderr = .pipe });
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
        std.debug.print("js stderr ({s}): {s}\n", .{ argv[0], err_buf[0..err_len] });
        return error.JsExecutionFailed;
    }
}

test "temporal-tiled and standalone @tune actions are bit-exact across ALL (tile, unroll) in VM, Node V8, and Bun JSC" {
    const src =
        \\hull Bodies[1024] {
        \\  x: [1024]f32
        \\  vx: [1024]f32
        \\  ax: [1024]f32
        \\}
        \\
        \\pub action seed(n: u32) {
        \\  let mut i: u32 = 0
        \\  while i < n {
        \\    Bodies.x[i] = f32(i) * 0.125 - 17.5
        \\    Bodies.vx[i] = f32((i * 13) & 63) * 0.05 - 1.25
        \\    Bodies.ax[i] = f32(((i * 7) & 31) - 15) * 0.01
        \\    i += 1
        \\  }
        \\}
        \\
        \\pub action ref_temporal(steps: u32, n: u32, dt: f32) {
        \\  let mut s: u32 = 0
        \\  while s < steps {
        \\    let mut i: u32 = 0
        \\    while i < n {
        \\      Bodies.vx[i] += Bodies.ax[i] * dt + f32(s) * 0.001
        \\      Bodies.x[i] += Bodies.vx[i] * dt
        \\      i += 1
        \\    }
        \\    s += 1
        \\  }
        \\}
        \\
        \\@tune(tile: [17, 64, 256, 512, 0], unroll: [1, 2, 4])
        \\pub action tuned_temporal(steps: u32, n: u32, dt: f32) {
        \\  for s in 0..steps {
        \\    for i in 0..n {
        \\      Bodies.vx[i] += Bodies.ax[i] * dt + f32(s) * 0.001
        \\      Bodies.x[i] += Bodies.vx[i] * dt
        \\    }
        \\  }
        \\}
        \\
        \\pub action ref_single(n: u32, dt: f32) {
        \\  let mut i: u32 = 0
        \\  while i < n {
        \\    Bodies.vx[i] += Bodies.ax[i] * dt
        \\    Bodies.x[i] += Bodies.vx[i] * dt
        \\    i += 1
        \\  }
        \\}
        \\
        \\@tune(tile: [19, 128, 0], unroll: [1, 2, 4])
        \\pub action tuned_single(n: u32, dt: f32) {
        \\  for i in 0..n {
        \\    Bodies.vx[i] += Bodies.ax[i] * dt
        \\    Bodies.x[i] += Bodies.vx[i] * dt
        \\  }
        \\}
    ;

    var bundle = try compile(src, .{}, null);
    defer bundle.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), bundle.tune_spaces.len);
    try std.testing.expectEqualStrings("tuned_temporal", bundle.tune_spaces[0].fn_name);
    try std.testing.expectEqualSlices(u32, &.{ 17, 64, 256, 512, 0 }, bundle.tune_spaces[0].tileSlice());
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 4 }, bundle.tune_spaces[0].unrollSlice());

    // 1. Verify in hull-wasm-vm across EVERY (tile, unroll) and odd row count n=777 + trap parity at n=1050.
    var mod = try vm.Module.parse(gpa, bundle.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    // Temporal reference
    _ = try inst.call("seed", &.{.{ .i32 = 1024 }});
    _ = try inst.call("ref_temporal", &.{ .{ .i32 = 6 }, .{ .i32 = 777 }, .{ .f32 = 0.016 } });
    const ref_temp_mem = try gpa.dupe(u8, inst.memorySliceConst());
    defer gpa.free(ref_temp_mem);

    for (bundle.tune_spaces[0].tileSlice()) |tile| {
        for (bundle.tune_spaces[0].unrollSlice()) |u| {
            try inst.resetState();
            _ = try inst.call("__hull_set_tune_tile_tuned_temporal", &.{.{ .i32 = @bitCast(tile) }});
            _ = try inst.call("__hull_set_tune_unroll_tuned_temporal", &.{.{ .i32 = @intCast(u) }});
            try std.testing.expectEqual(@as(i32, @bitCast(tile)), (try inst.call("__hull_get_tune_tile_tuned_temporal", &.{})).?.i32);
            try std.testing.expectEqual(@as(i32, @intCast(u)), (try inst.call("__hull_get_tune_unroll_tuned_temporal", &.{})).?.i32);
            _ = try inst.call("seed", &.{.{ .i32 = 1024 }});
            _ = try inst.call("tuned_temporal", &.{ .{ .i32 = 6 }, .{ .i32 = 777 }, .{ .f32 = 0.016 } });
            try std.testing.expectEqualSlices(u8, ref_temp_mem, inst.memorySliceConst());
        }
    }

    // Out-of-bounds trap parity: n=1050 > cap=1024 must trap with bit-identical memory!
    try inst.resetState();
    _ = try inst.call("seed", &.{.{ .i32 = 1024 }});
    try std.testing.expectError(error.UnreachableExecuted, inst.call("ref_temporal", &.{ .{ .i32 = 4 }, .{ .i32 = 1050 }, .{ .f32 = 0.016 } }));
    const ref_trap_mem = try gpa.dupe(u8, inst.memorySliceConst());
    defer gpa.free(ref_trap_mem);

    try inst.resetState();
    _ = try inst.call("__hull_set_tune_tile_tuned_temporal", &.{.{ .i32 = 64 }});
    _ = try inst.call("__hull_set_tune_unroll_tuned_temporal", &.{.{ .i32 = 4 }});
    _ = try inst.call("seed", &.{.{ .i32 = 1024 }});
    try std.testing.expectError(error.UnreachableExecuted, inst.call("tuned_temporal", &.{ .{ .i32 = 4 }, .{ .i32 = 1050 }, .{ .f32 = 0.016 } }));
    try std.testing.expectEqualSlices(u8, ref_trap_mem, inst.memorySliceConst());

    // Standalone reference
    try inst.resetState();
    _ = try inst.call("seed", &.{.{ .i32 = 1024 }});
    _ = try inst.call("ref_single", &.{ .{ .i32 = 777 }, .{ .f32 = 0.016 } });
    const ref_single_mem = try gpa.dupe(u8, inst.memorySliceConst());
    defer gpa.free(ref_single_mem);

    for (bundle.tune_spaces[1].tileSlice()) |tile| {
        for (bundle.tune_spaces[1].unrollSlice()) |u| {
            try inst.resetState();
            _ = try inst.call("__hull_set_tune_tile_tuned_single", &.{.{ .i32 = @bitCast(tile) }});
            _ = try inst.call("__hull_set_tune_unroll_tuned_single", &.{.{ .i32 = @intCast(u) }});
            _ = try inst.call("seed", &.{.{ .i32 = 1024 }});
            _ = try inst.call("tuned_single", &.{ .{ .i32 = 777 }, .{ .f32 = 0.016 } });
            try std.testing.expectEqualSlices(u8, ref_single_mem, inst.memorySliceConst());
        }
    }

    // 2. Verify in Node V8 AND Bun JSC via generated `program.js` bridge!
    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, bundle.bridge_js);
    try script.appendSlice(gpa,
        \\
        \\import assert from "node:assert/strict";
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\assert.equal(Object.isFrozen(HULL_TUNE_SPACES), true);
        \\assert.equal(HULL_TUNE_SPACES.tuned_temporal.fnName, "tuned_temporal");
        \\assert.deepEqual(HULL_TUNE_SPACES.tuned_temporal.tiles, [17, 64, 256, 512, 0]);
        \\assert.deepEqual(HULL_TUNE_SPACES.tuned_temporal.unrolls, [1, 2, 4]);
        \\assert.equal(HULL_TUNE_SPACES.tuned_temporal.defaultTile, 0);
        \\assert.equal(HULL_TUNE_SPACES.tuned_temporal.defaultUnroll, 2);
        \\assert.equal(HULL_TUNE_SPACES.tuned_temporal.tileSetter, "__hull_set_tune_tile_tuned_temporal");
        \\assert.equal(HULL_TUNE_SPACES.tuned_temporal.unrollSetter, "__hull_set_tune_unroll_tuned_temporal");
        \\assert.equal(HULL_TUNE_SPACES.tuned_temporal.bitExact, true);
        \\
        \\const ref = createProgram();
        \\ref.actions.seed(1024);
        \\ref.actions.ref_temporal(6, 777, 0.016);
        \\const refBytes = new Uint8Array(ref.memory.buffer).slice();
        \\
        \\const prog = createProgram();
        \\assert.deepEqual(prog.getTuneConfig("tuned_temporal"), { tile: 0, unroll: 2 });
        \\for (const tile of HULL_TUNE_SPACES.tuned_temporal.tiles) {
        \\  for (const unroll of HULL_TUNE_SPACES.tuned_temporal.unrolls) {
        \\    new Uint8Array(prog.memory.buffer).fill(0);
        \\    prog.setTuneConfig("tuned_temporal", { tile, unroll });
        \\    assert.deepEqual(prog.getTuneConfig("tuned_temporal"), { tile, unroll });
        \\    prog.actions.seed(1024);
        \\    prog.actions.tuned_temporal(6, 777, 0.016);
        \\    const got = new Uint8Array(prog.memory.buffer);
        \\    assert.equal(Buffer.compare(Buffer.from(got), Buffer.from(refBytes)), 0, `mismatch at tile=${tile} unroll=${unroll}`);
        \\  }
        \\}
        \\
        \\// Fail-closed JS validation on unknown fn, invalid tile/unroll, atomicity, positional SDK form, and disposed program
        \\assert.throws(() => prog.setTuneConfig("nonexistent", { tile: 0 }), /Unknown @tune/);
        \\assert.throws(() => prog.getTuneConfig("nonexistent"), /Unknown @tune/);
        \\assert.throws(() => prog.setTuneConfig("tuned_temporal", { tile: 999 }), /Invalid tile/);
        \\assert.throws(() => prog.setTuneConfig("tuned_temporal", { unroll: 3 }), /Invalid unroll/);
        \\// Atomicity: invalid unroll must NOT mutate tile!
        \\prog.setTuneConfig("tuned_temporal", 0, 2);
        \\assert.throws(() => prog.setTuneConfig("tuned_temporal", { tile: 512, unroll: 3 }), /Invalid unroll/);
        \\assert.deepEqual(prog.getTuneConfig("tuned_temporal"), { tile: 0, unroll: 2 });
        \\assert.throws(() => prog.setTuneConfig("tuned_temporal", 512, 3), /Invalid unroll/);
        \\assert.deepEqual(prog.getTuneConfig("tuned_temporal"), { tile: 0, unroll: 2 });
        \\// Positional form used by @hull-lang/sdk tuneWasmProgram(fnName, tile, unroll)
        \\prog.setTuneConfig("tuned_temporal", 256, 4);
        \\assert.deepEqual(prog.getTuneConfig("tuned_temporal"), { tile: 256, unroll: 4 });
        \\prog.dispose();
        \\assert.throws(() => prog.setTuneConfig("tuned_temporal", { tile: 0 }), /disposed/);
        \\assert.throws(() => prog.getTuneConfig("tuned_temporal"), /disposed/);
        \\ref.dispose();
    );

    try runJsRuntime(&.{ "node", "--input-type=module" }, script.items);
    // Also verify in Bun JSC if `bun` is installed in the environment!
    runJsRuntime(&.{ "bun", "-" }, script.items) catch |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    };
}

test "negative oracles: E_TUNE_INELIGIBLE on non-vectorizable, reduction-only, and cross-row dependent loops" {
    const cases = [_][]const u8{
        // Zero loops
        \\hull A[64] { x: [64]f32 }
        \\@tune
        \\pub action no_loop() { A.x[0] = 1.0 }
        ,
        // Pure reduction (never dynamically alter reduction accumulator widths)
        \\hull A[64] { x: [64]f32 }
        \\@tune
        \\pub action sum_only(n: u32) -> f32 {
        \\  let mut acc: f32 = 0.0
        \\  for i in 0..n { acc += A.x[i] }
        \\  return acc
        \\}
        ,
        // Cross-row backward dependency refuses temporal tiling & vectorization
        \\hull Grid[256] { val: [256]f32 }
        \\@tune
        \\pub action diffuse_back(steps: u32, n: u32) {
        \\  for s in 0..steps {
        \\    for i in 1..n { Grid.val[i] = (Grid.val[i - 1] + Grid.val[i]) * 0.5 }
        \\  }
        \\}
        ,
        // Cross-row forward shift on same column refuses temporal tiling & vectorization
        \\hull Grid[256] { val: [256]f32 }
        \\@tune
        \\pub action diffuse_fwd(steps: u32, n: u32) {
        \\  for s in 0..steps {
        \\    for i in 0..n { Grid.val[i] = Grid.val[i + 1] + 1.0 }
        \\  }
        \\}
        ,
    };

    for (cases) |src| {
        var diag: root.CompileDiag = .{};
        try std.testing.expectError(error.TuneIneligible, compile(src, .{}, &diag));
        try std.testing.expect(diag.message.len > 0);
        try std.testing.expect(diag.hint.len > 0);
    }
}

test "HULL_TUNE_SPACES auto-derivation, .d.ts contract, non-@tune zero overhead, and wasm_prog_prune preservation" {
    // 1. Non-@tune module emits empty HULL_TUNE_SPACES and zero Wasm globals/tune exports.
    const plain_src =
        \\hull B[64] { x: [64]f32 }
        \\pub action step(n: u32) {
        \\  for i in 0..n { B.x[i] += 1.0 }
        \\}
    ;
    var plain = try compile(plain_src, .{}, null);
    defer plain.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), plain.tune_spaces.len);
    try std.testing.expect(std.mem.indexOf(u8, plain.bridge_js, "export const HULL_TUNE_SPACES = Object.freeze({});") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain.dts, "export interface HullCpuTuneSpace") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain.dts, "export declare const HULL_TUNE_SPACES:") != null);
    try std.testing.expect(std.mem.indexOf(u8, plain.dts, "any") == null);
    var plain_mod = try vm.Module.parse(gpa, plain.wasm_bytes);
    defer plain_mod.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), plain_mod.inner.globals.len);
    try std.testing.expectError(error.ExportNotFound, plain_mod.findExportFunc("__hull_set_tune_tile_step"));

    // 2. Bare @tune auto-derives tiles < cap + [0], and --keep preserves tune exports in Node V8.
    const tuned_src =
        \\hull B[2048] { x: [2048]f32 }
        \\@tune
        \\pub action step(n: u32) {
        \\  for i in 0..n { B.x[i] += 1.0 }
        \\}
        \\pub action unused_other() { B.x[0] = 2.0 }
    ;
    const keep_names = [_][]const u8{"step"};
    var pruned = try compile(tuned_src, .{ .keep_exports = &keep_names }, null);
    defer pruned.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), pruned.tune_spaces.len);
    try std.testing.expectEqualSlices(u32, &.{ 256, 512, 1024, 0 }, pruned.tune_spaces[0].tileSlice());
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 4 }, pruned.tune_spaces[0].unrollSlice());

    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, pruned.bridge_js);
    try script.appendSlice(gpa,
        \\
        \\import assert from "node:assert/strict";
        \\const p = createProgram();
        \\assert.equal(typeof p.exports.step, "function");
        \\assert.equal(p.exports.unused_other, undefined);
        \\assert.equal(typeof p.exports.__hull_set_tune_tile_step, "function");
        \\assert.equal(typeof p.exports.__hull_get_tune_tile_step, "function");
        \\assert.equal(typeof p.exports.__hull_set_tune_unroll_step, "function");
        \\assert.equal(typeof p.exports.__hull_get_tune_unroll_step, "function");
        \\p.setTuneConfig("step", { tile: 512, unroll: 4 });
        \\assert.deepEqual(p.getTuneConfig("step"), { tile: 512, unroll: 4 });
        \\p.actions.step(1024);
        \\assert.equal(p.tables.B.x[0], 1);
        \\assert.equal(p.tables.B.x[1023], 1);
        \\p.dispose();
    );
    try runJsRuntime(&.{ "node", "--input-type=module" }, script.items);
}

test "3-deep nests and sibling loops preserve exact iteration counts and bit-exact memory under @tune" {
    const src =
        \\hull A[256] { x: [256]f32
        \\  y: [256]f32 }
        \\@tune(tile: [32, 0], unroll: [1, 2, 4])
        \\pub action nested3(n: u32) { for a in 0..2 { for s in 0..3 { for i in 0..n { A.x[i] += 1.0 } } } }
        \\@tune(tile: [32, 0], unroll: [1, 4])
        \\pub action nested3_sib(n: u32) {
        \\  for a in 0..2 { for s in 0..3 {
        \\    for i in 0..n { A.x[i] += 1.0 }
        \\    for j in 0..n { A.y[j] += 2.0 }
        \\  } }
        \\}
    ;
    var tuned = try compile(src, .{}, null);
    defer tuned.deinit(gpa);
    var untuned = try compile(src, .{ .tune_enabled = false }, null);
    defer untuned.deinit(gpa);
    var mt = try vm.Module.parse(gpa, tuned.wasm_bytes);
    defer mt.deinit(gpa);
    var it = try vm.Instance.init(gpa, &mt);
    defer it.deinit();
    var mu = try vm.Module.parse(gpa, untuned.wasm_bytes);
    defer mu.deinit(gpa);
    var iu = try vm.Instance.init(gpa, &mu);
    defer iu.deinit();

    // 3-deep nest (x=6.0) and 3-deep with sibling (x=6.0, y=12.0) must match untuned bit-for-bit.
    for ([_]struct { name: []const u8, tile_set: []const u8, unroll_set: []const u8 }{
        .{ .name = "nested3", .tile_set = "__hull_set_tune_tile_nested3", .unroll_set = "__hull_set_tune_unroll_nested3" },
        .{ .name = "nested3_sib", .tile_set = "__hull_set_tune_tile_nested3_sib", .unroll_set = "__hull_set_tune_unroll_nested3_sib" },
    }) |c| {
        try iu.resetState();
        _ = try iu.call(c.name, &.{.{ .i32 = 131 }});
        const ref_mem = try gpa.dupe(u8, iu.memorySliceConst());
        defer gpa.free(ref_mem);
        for ([_]u32{ 32, 0 }) |tile| for ([_]u8{ 1, 4 }) |u| {
            try it.resetState();
            _ = try it.call(c.tile_set, &.{.{ .i32 = @bitCast(tile) }});
            _ = try it.call(c.unroll_set, &.{.{ .i32 = @intCast(u) }});
            _ = try it.call(c.name, &.{.{ .i32 = 131 }});
            try std.testing.expectEqualSlices(u8, ref_mem, it.memorySliceConst());
        };
    }
}

fn compileTunedOnce(alloc: std.mem.Allocator, src: []const u8) !void {
    var unit = try syntax.parseUnit(alloc, src);
    defer unit.deinit(alloc);
    var ir = try ir_mod.lower(alloc, src, &unit);
    defer ir.deinit(alloc);
    var bundle = try root.compileProgramWasmWithOptions(alloc, src, &unit, &ir, .{}, null);
    bundle.deinit(alloc);
}

test "compileProgramWasmWithOptions frees everything on every allocation failure for @tune" {
    const src =
        \\hull B[64] { x: [64]f32 }
        \\@tune(tile: [32, 0], unroll: [1, 2])
        \\pub action step(steps: u32, n: u32) { for s in 0..steps { for i in 0..n { B.x[i] += 1.0 } } }
    ;
    try std.testing.checkAllAllocationFailures(gpa, compileTunedOnce, .{src});
}

test "live @hull-lang/sdk tuneWasmProgram runs end-to-end against real emitted program.js" {
    const src =
        \\hull B[512] { x: [512]f32 }
        \\@tune(tile: [128, 256, 0], unroll: [1, 2, 4])
        \\pub action step(steps: u32, n: u32) { for s in 0..steps { for i in 0..n { B.x[i] += 1.0 } } }
    ;
    var bundle = try compile(src, .{}, null);
    defer bundle.deinit(gpa);
    var script: std.ArrayList(u8) = .empty;
    defer script.deinit(gpa);
    try script.appendSlice(gpa, bundle.bridge_js);
    try script.appendSlice(gpa,
        \\
        \\import assert from "node:assert/strict";
        \\import { tuneWasmProgram } from "./js/hull-sdk/src/index.ts";
        \\const prog = createProgram();
        \\prog.tables.B.x[0] = 42.0;
        \\const res = await tuneWasmProgram(prog, HULL_TUNE_SPACES, () => prog.actions.step(4, 512), {
        \\  budgetMs: 80, minSampleMs: 0.2, yieldIntervalMs: 0, layout: HULL_LAYOUT,
        \\});
        \\assert.equal(res.aborted, false);
        \\assert.equal(res.kernels.step.fnName, "step");
        \\assert.ok(HULL_TUNE_SPACES.step.tiles.includes(res.kernels.step.tile));
        \\assert.ok(HULL_TUNE_SPACES.step.unrolls.includes(res.kernels.step.unroll));
        \\assert.equal(prog.tables.B.x[0], 42.0);
        \\prog.dispose();
    );
    runJsRuntime(&.{ "bun", "-" }, script.items) catch |err| switch (err) {
        error.FileNotFound => {},
        else => return err,
    };
}
