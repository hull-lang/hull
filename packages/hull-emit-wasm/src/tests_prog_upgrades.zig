//! Tests for Wasm diet, streaming progress bridge, peephole & constant folding, and WGSL structs:
//!   1. Type-section interning (512 identical signatures -> 1 type entry)
//!   2. `pub`-only exports + call-graph DCE (dead private helpers + dead math pruned)
//!   3. Constant-index `memarg.offset` folding & `local.set; local.get -> local.tee` peephole
//!   4. Base64 `program.js` bloat reduction + `createProgramFromBytes` + `createProgramStreaming`
//!   5. Canonical `.hull` -> `structs.wgsl` (`emitWgslStructs`) matching `HULL_LAYOUT` 1-for-1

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

test "Upgrade 1: Type-section interning deduplicates 512 identical signatures to 1 type entry" {
    const gpa = std.testing.allocator;
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(gpa);
    for (0..512) |i| {
        try src.print(gpa, "pub fn g{d}(x: i32) -> i32 {{\n  return x + {d}\n}}\n", .{ i, i });
    }

    var prog = try compileSrc(gpa, src.items);
    defer prog.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 512), prog.func_count);

    // Byte 8 = section ID (0x01 = type_sec), byte 9 = section payload size, byte 10 = type count!
    try std.testing.expectEqual(@as(u8, 0x01), prog.wasm_bytes[8]);
    const type_count = prog.wasm_bytes[10];
    try std.testing.expectEqual(@as(u8, 1), type_count);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const { g0, g511 } = createProgram().exports;
        \\assert.equal(g0(10), 10);
        \\assert.equal(g511(10), 521);
    );
}

test "Upgrade 2: pub-only exports + call-graph DCE prunes unreachable helpers & dead math" {
    const gpa = std.testing.allocator;
    const src =
        \\fn used_helper(x: f32) -> f32 {
        \\  return x * 2.0
        \\}
        \\fn dead_helper(x: f32) -> f32 {
        \\  return atan2(x, 1.0) + exp(x)
        \\}
        \\pub fn entry(x: f32) -> f32 {
        \\  return used_helper(x) + 1.0
        \\}
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    try std.testing.expectEqual(@as(u32, 2), prog.func_count);
    try std.testing.expect(prog.wasm_bytes.len < 96);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const expNames = WebAssembly.Module.exports(WASM_MODULE).map(e => e.name).sort();
        \\assert.deepEqual(expNames, ['entry', 'memory']);
        \\const prog = createProgram();
        \\assert.equal(prog.actions.entry(Math.fround(3.5)), Math.fround(8.0));
        \\assert.equal(prog.exports.used_helper, undefined);
        \\assert.equal(prog.exports.dead_helper, undefined);
    );
}

test "Upgrade 3: Constant-index memarg.offset folding & local.set; local.get -> local.tee peephole" {
    const gpa = std.testing.allocator;
    // Direct FuncBuilder peephole test: local.set 0 + local.get 0 -> local.tee 0 (0x22 0x00)
    var fb = root.wasm_enc.FuncBuilder.init(gpa);
    defer fb.deinit();
    try fb.i32Const(7);
    try fb.localSet(0);
    try fb.localGet(0);
    try std.testing.expectEqualSlices(u8, &.{ 0x41, 0x07, 0x22, 0x00 }, fb.code.items);

    // Constant-index table access folds offset directly and skips bounds-check bytecode
    const const_src =
        \\hull Buf[8] { v: [8]f32 }
        \\pub fn read3(b: Buf) -> f32 {
        \\  return b.v[3]
        \\}
    ;
    const dyn_src =
        \\hull Buf[8] { v: [8]f32 }
        \\pub fn readi(b: Buf, i: i32) -> f32 {
        \\  return b.v[i]
        \\}
    ;
    var p_const = try compileSrc(gpa, const_src);
    defer p_const.deinit(gpa);
    var p_dyn = try compileSrc(gpa, dyn_src);
    defer p_dyn.deinit(gpa);
    try std.testing.expect(p_const.wasm_bytes.len < p_dyn.wasm_bytes.len);

    try runNodeTest(gpa, p_const.bridge_js,
        \\const prog = createProgram();
        \\prog.tables.Buf.v[3] = Math.fround(42.5);
        \\assert.equal(prog.actions.read3(), Math.fround(42.5));
    );
}

test "Upgrade 4: Compact base64 program.js + createProgramFromBytes + createProgramStreaming progress" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Points[32] { pos: Vec3 }
        \\pub action shift(p: mut Points, dx: f32) effects pure {
        \\  for i in 0..p.len {
        \\    p.pos[i].x += dx
        \\  }
        \\}
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    // Must use base64, NOT decimal integer array bloat
    try std.testing.expect(std.mem.indexOf(u8, prog.bridge_js, "const _b64 = \"AGFzbQE") != null);
    try std.testing.expect(std.mem.indexOf(u8, prog.bridge_js, "new Uint8Array([") == null);

    try runNodeTest(gpa, prog.bridge_js,
        \\// 1. createProgramFromBytes
        \\const pBytes = createProgramFromBytes(WASM_BYTES);
        \\pBytes.tables.Points.len = 2;
        \\pBytes.tables.Points.pos[0] = 1.0;
        \\pBytes.tables.Points.pos[4] = 2.0;
        \\pBytes.actions.shift(Math.fround(0.5));
        \\assert.equal(pBytes.tables.Points.pos[0], Math.fround(1.5));
        \\assert.equal(pBytes.tables.Points.pos[4], Math.fround(2.5));
        \\
        \\// 2. createProgramStreaming with chunked ReadableStream + progress events (application/wasm)
        \\function makeChunkedFetch(contentType) {
        \\  return async (_url) => {
        \\    const mid = Math.floor(WASM_BYTES.byteLength / 2);
        \\    const chunks = [WASM_BYTES.subarray(0, mid), WASM_BYTES.subarray(mid)];
        \\    let ci = 0;
        \\    const body = new ReadableStream({
        \\      pull(ctrl) {
        \\        if (ci < chunks.length) ctrl.enqueue(chunks[ci++]);
        \\        else ctrl.close();
        \\      },
        \\    });
        \\    return new Response(body, {
        \\      status: 200,
        \\      headers: { "content-type": contentType, "content-length": String(WASM_BYTES.byteLength) },
        \\    });
        \\  };
        \\}
        \\
        \\const events = [];
        \\const pStream = await createProgramStreaming("/app.wasm", {
        \\  fetch: makeChunkedFetch("application/wasm"),
        \\  onProgress: (ev) => events.push(ev),
        \\});
        \\assert.ok(events.length >= 2, `expected >= 2 progress events, got ${events.length}`);
        \\assert.equal(events[events.length - 1].loaded, WASM_BYTES.byteLength);
        \\assert.equal(events[events.length - 1].ratio, 1);
        \\pStream.tables.Points.len = 1;
        \\pStream.tables.Points.pos[0] = 3.0;
        \\pStream.actions.shift(Math.fround(1.25));
        \\assert.equal(pStream.tables.Points.pos[0], Math.fround(4.25));
        \\
        \\// 3. Fallback when MIME is non-wasm
        \\const pFallback = await createProgramStreaming("/app.bin", {
        \\  fetch: makeChunkedFetch("application/octet-stream"),
        \\});
        \\pFallback.tables.Points.len = 1;
        \\pFallback.tables.Points.pos[0] = 5.0;
        \\pFallback.actions.shift(Math.fround(2.0));
        \\assert.equal(pFallback.tables.Points.pos[0], Math.fround(7.0));
    );
}

test "Upgrade 5: emitWgslStructs emits 16B-aligned WGSL structs matching HULL_LAYOUT 1-for-1" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Scene[8] {
        \\  pos: [8]Vec3
        \\  rot: [8]Quat
        \\  xform: [8]Mat4
        \\  bounds: [8]Aabb
        \\  mass: [8]f32
        \\  flags: [8]u8
        \\}
        \\pub action noop(s: Scene) effects pure {
        \\  return
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    var funcs = try root.wasm_prog_ir.collectFunctions(gpa, src, &unit, &ir);
    defer {
        for (funcs.items) |*f| f.deinit(gpa);
        funcs.deinit(gpa);
    }
    var layout = try root.wasm_prog_ir.buildSlabLayout(gpa, src, &unit, &ir, funcs.items);
    defer layout.deinit(gpa);

    const wgsl = try root.emitWgslStructs(gpa, &layout);
    defer gpa.free(wgsl);

    try std.testing.expect(std.mem.indexOf(u8, wgsl, "struct SlabAabb {") != null);
    try std.testing.expect(std.mem.indexOf(u8, wgsl, "struct SceneSlab {") != null);
    try std.testing.expect(std.mem.indexOf(u8, wgsl, "@align(16) pos: array<vec3<f32>, 8>,") != null);
    try std.testing.expect(std.mem.indexOf(u8, wgsl, "@align(16) rot: array<vec4<f32>, 8>,") != null);
    try std.testing.expect(std.mem.indexOf(u8, wgsl, "@align(16) xform: array<mat4x4<f32>, 8>,") != null);
    try std.testing.expect(std.mem.indexOf(u8, wgsl, "@align(16) bounds: array<SlabAabb, 8>,") != null);

    // Every column's exact relOffset and absOffset from SlabLayout must appear verbatim in WGSL
    const tbl = layout.findTable("Scene").?;
    for (tbl.columns.items) |*c| {
        const needle = try std.fmt.allocPrint(gpa, "relOffset: {d}, absOffset: {d},", .{ c.rel_offset, c.abs_offset });
        defer gpa.free(needle);
        try std.testing.expect(std.mem.indexOf(u8, wgsl, needle) != null);
    }
}

test "program.js releases stopped fixed loops and the body of a failed fetch" {
    const gpa = std.testing.allocator;
    var prog = try compileSrc(gpa, "pub fn id(x: i32) -> i32 {\n  return x\n}");
    defer prog.deinit(gpa);

    try runNodeTest(gpa, prog.bridge_js,
        \\import v8 from 'node:v8';
        \\import vm from 'node:vm';
        \\v8.setFlagsFromString('--expose_gc');
        \\const gc = vm.runInNewContext('gc');
        \\let rafs = 0;
        \\globalThis.requestAnimationFrame = () => ++rafs;
        \\globalThis.cancelAnimationFrame = () => { rafs--; };
        \\
        \\const p = createProgram();
        \\const runLoop = () => {
        \\  const step = () => {};
        \\  const loop = p.createFixedLoop({ step });
        \\  loop.start();
        \\  loop.stop();
        \\  return new WeakRef(step);
        \\};
        \\const step = runLoop();
        \\await new Promise((r) => setTimeout(r, 0));
        \\gc();
        \\assert.equal(step.deref(), undefined, 'a stopped loop is not kept by the program');
        \\
        \\const live = p.createFixedLoop({ step() {} });
        \\live.start();
        \\p.dispose();
        \\assert.equal(live.running, false);
        \\assert.equal(rafs, 0);
        \\
        \\let cancelled = 0;
        \\const body = new ReadableStream({ cancel() { cancelled++; } });
        \\await assert.rejects(createProgramStreaming('/x.wasm', { fetch: async () => new Response(body, { status: 503 }) }), /503/);
        \\assert.equal(cancelled, 1);
    );
}
