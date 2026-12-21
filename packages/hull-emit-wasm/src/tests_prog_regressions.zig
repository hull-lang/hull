//! Regression tests for every confirmed WASM correctness bug (#1–#10) in `hull-emit-wasm`.
//! Proves live Node V8 execution + fail-closed compile errors with zero silenced diagnostics.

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

fn expectCompileError(gpa: std.mem.Allocator, src: []const u8, expected_err: anyerror) !void {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    const res = root.compileProgramWasm(gpa, src, &unit, &ir);
    try std.testing.expectError(expected_err, res);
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

test "P0 #1: Bidirectional integer literal typing & mixed signed/unsigned rejection" {
    const gpa = std.testing.allocator;
    const src =
        \\fn udiv2(x: u32) -> u32 {
        \\  return x / 2
        \\}
        \\fn ugt1(x: u32) -> bool {
        \\  return x > 1
        \\}
        \\fn lt_lhs_lit(x: u32) -> bool {
        \\  return 1 < x
        \\}
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const { udiv2, ugt1, lt_lhs_lit } = createProgram().exports;
        \\assert.equal(udiv2(0xFFFFFFFE) >>> 0, 0x7FFFFFFF);
        \\assert.equal(ugt1(0x80000000), 1);
        \\assert.equal(lt_lhs_lit(0x80000000), 1);
        \\assert.equal(ugt1(0), 0);
    );

    try expectCompileError(gpa, "fn bad(a: u32, b: i32) -> i32 {\n  return a + b\n}", error.TypeMismatch);
    try expectCompileError(gpa, "fn bad(a: u32, b: i32) -> bool {\n  return a > b\n}", error.TypeMismatch);
    try expectCompileError(gpa, "fn bad(a: u32) -> u32 {\n  return a + (-1)\n}", error.TypeMismatch);
}

test "P0 #2: Canonical literal parsing (hex, bin, sci, underscores) & fail-closed overflow" {
    const gpa = std.testing.allocator;
    const src =
        \\fn lits() -> u32 {
        \\  let a: u32 = 0xFF_00
        \\  let b: u32 = 0b1010_0101
        \\  return a | b
        \\}
        \\fn sci() -> f32 {
        \\  return 1e3 + 1.5e-4
        \\}
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    try runNodeTest(gpa, prog.bridge_js,
        \\const { lits, sci } = createProgram().exports;
        \\assert.equal(lits() >>> 0, 0xFFA5);
        \\assert.equal(sci(), Math.fround(1000 + 0.00015));
    );

    try expectCompileError(gpa, "fn bad() -> i32 {\n  return 99999999999999999999\n}", error.InvalidLiteral);
    try expectCompileError(gpa, "fn bad() -> u32 {\n  return 0x1G\n}", error.InvalidLiteral);
    try expectCompileError(gpa, "fn bad() -> u32 {\n  return 0b2\n}", error.InvalidLiteral);
    try expectCompileError(gpa, "fn bad() -> i32 {\n  let x: i32 = 3000000000\n  return x\n}", error.InvalidLiteral);
}

test "P0 #3: Fail closed on unknown identifiers, calls, columns, and invalid assign targets" {
    const gpa = std.testing.allocator;
    try expectCompileError(gpa, "fn bad() -> i32 {\n  return ghost\n}", error.UnknownIdentifier);
    try expectCompileError(gpa, "fn bad() -> i32 {\n  return missing_fn(1)\n}", error.UnknownFunction);
    try expectCompileError(gpa, "action bad() effects pure {\n  ghost = 5\n}", error.InvalidAssignTarget);
    try expectCompileError(gpa, "hull T[4] { x: [4]i32 }\naction bad(t: mut T) effects pure {\n  t.nope[0] = 1\n}", error.UnknownColumn);
    try expectCompileError(gpa, "hull T[4] { x: [4]i32 }\nfn bad(t: T) -> i32 {\n  return t.nope[0]\n}", error.UnknownColumn);
    try expectCompileError(gpa, "hull T[4] { x: [4]i32 }\naction bad(t: mut T) effects pure {\n  t.cap = 2\n}", error.InvalidAssignTarget);
}

test "P0 #4: Native f64/i64/u64 loads, stores, arithmetic & JS bridge TypedArray parity" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Wide[4] {
        \\  d: [4]f64
        \\  s: [4]i64
        \\  u: [4]u64
        \\}
        \\action compute_wide(w: mut Wide) effects pure {
        \\  w.d[0] = 1000000000000000.0 + 0.25
        \\  w.d[1] = w.d[0] - 1000000000000000.0
        \\  w.s[0] = -1000000000000
        \\  w.s[1] = w.s[0] / 4
        \\  w.u[0] = 0xFFFFFFFFFFFFFFFE
        \\  w.u[1] = w.u[0] / 2
        \\}
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const prog = createProgram();
        \\prog.actions.compute_wide();
        \\const W = prog.tables.Wide;
        \\assert.ok(W.d instanceof Float64Array);
        \\assert.ok(W.s instanceof BigInt64Array);
        \\assert.ok(W.u instanceof BigUint64Array);
        \\assert.equal(W.d[1], 0.25);
        \\assert.equal(W.s[0], -1000000000000n);
        \\assert.equal(W.s[1], -250000000000n);
        \\assert.equal(W.u[0], 0xFFFFFFFFFFFFFFFEn);
        \\assert.equal(W.u[1], 0x7FFFFFFFFFFFFFFFn);
    );
}

test "P0 #5: Bounds-checked SoA indexing traps before corrupting adjacent table" {
    const gpa = std.testing.allocator;
    const src =
        \\hull A[2] { a: [2]i32 }
        \\hull B[2] { b: [2]i32 }
        \\action write_a(ta: mut A, i: i32, v: i32) effects pure {
        \\  ta.a[i] = v
        \\}
        \\fn read_a(ta: A, i: i32) -> i32 {
        \\  return ta.a[i]
        \\}
        \\action write_oob_const(ta: mut A) effects pure {
        \\  ta.a[2] = 777
        \\}
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const prog = createProgram();
        \\prog.tables.B.b[0] = 999;
        \\prog.actions.write_a(0, 11);
        \\prog.actions.write_a(1, 22);
        \\assert.equal(prog.exports.read_a(0), 11);
        \\assert.equal(prog.exports.read_a(1), 22);
        \\assert.throws(() => prog.actions.write_a(2, 42), WebAssembly.RuntimeError);
        \\assert.throws(() => prog.actions.write_a(-1, 42), WebAssembly.RuntimeError);
        \\assert.throws(() => prog.exports.read_a(2), WebAssembly.RuntimeError);
        \\assert.throws(() => prog.actions.write_oob_const(), WebAssembly.RuntimeError);
        \\assert.equal(prog.tables.B.b[0], 999, "Adjacent table B must not be corrupted!");
    );
}

test "P0 #6 & P1 #9: Duplicate/reserved/builtin collision, arity, void arg & float bitwise rejected" {
    const gpa = std.testing.allocator;
    try expectCompileError(gpa, "fn f() -> i32 {\n  return 1\n}\nfn f() -> i32 {\n  return 2\n}", error.DuplicateFunction);
    try expectCompileError(gpa, "fn memory() -> i32 {\n  return 1\n}", error.ReservedFunctionName);
    try expectCompileError(gpa, "fn min(a: i32, b: i32) -> i32 {\n  return a\n}", error.BuiltinShadowing);
    try expectCompileError(gpa, "action abs() effects pure {\n  return\n}", error.BuiltinShadowing);
    try expectCompileError(gpa, "fn add(a: i32, b: i32) -> i32 {\n  return a + b\n}\nfn bad() -> i32 {\n  return add(1)\n}", error.ArityMismatch);
    try expectCompileError(gpa, "action nop() effects pure {\n  return\n}\nfn id(x: i32) -> i32 {\n  return x\n}\nfn bad() -> i32 {\n  return id(nop())\n}", error.TypeMismatch);
    try expectCompileError(gpa, "fn bad(x: f32) -> i32 {\n  return x & 1\n}", error.TypeMismatch);
    try expectCompileError(gpa, "fn bad(x: f32) -> i32 {\n  return 1 | x\n}", error.TypeMismatch);
}

test "P0 #7 & P1 #8: Handle(T) .slot/.gen, insert(t) .len + order, and |= &= <<= >>=" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Tasks[4] {
        \\  val: [4]u32
        \\  sel: Handle(Tasks)
        \\}
        \\hull Ring[2, ring] {
        \\  v: [2]u32
        \\}
        \\action setup(t: mut Tasks) effects pure {
        \\  let h0 = insert(t)
        \\  let h1 = insert(t)
        \\  t.val[h0.slot] = h0.gen * 100 + h0.slot
        \\  t.val[h1.slot] = h1.gen * 100 + h1.slot
        \\  t.sel = h1
        \\  let tmp = t.order[0]
        \\  t.order[0] = t.order[1]
        \\  t.order[1] = tmp
        \\}
        \\fn sel_slot(t: Tasks) -> u32 {
        \\  return t.sel.slot
        \\}
        \\fn sel_gen(t: Tasks) -> u32 {
        \\  return t.sel.gen
        \\}
        \\fn ring_push(r: mut Ring) -> Handle(Ring) {
        \\  return insert(r)
        \\}
        \\fn bit_assign(x: u32) -> u32 {
        \\  let mut a: u32 = x
        \\  a |= 0xF0
        \\  a &= 0xFF
        \\  a <<= 4
        \\  a >>= 2
        \\  return a
        \\}
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    try runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const prog = createProgram();
        \\prog.actions.setup();
        \\const T = prog.tables.Tasks;
        \\assert.equal(T.len, 2);
        \\assert.equal(T.val[0], 100);
        \\assert.equal(T.val[1], 101);
        \\assert.equal(prog.exports.sel_slot(), 1);
        \\assert.equal(prog.exports.sel_gen(), 1);
        \\assert.equal(T.order[0], 1);
        \\assert.equal(T.order[1], 0);
        \\
        \\// Ring overflow wraps slot 0 and increments gen to 2
        \\const h0 = prog.exports.ring_push() >>> 0;
        \\const h1 = prog.exports.ring_push() >>> 0;
        \\const h2 = prog.exports.ring_push() >>> 0;
        \\assert.equal(h0 & 0xFFFF, 0); assert.equal(h0 >>> 16, 1);
        \\assert.equal(h1 & 0xFFFF, 1); assert.equal(h1 >>> 16, 1);
        \\assert.equal(h2 & 0xFFFF, 0); assert.equal(h2 >>> 16, 2);
        \\
        \\// Compound bitwise/shift assignments: ((0x15 | 0xF0) & 0xFF) << 4 >> 2 = (0xF5 << 4) >>> 2 = 0x3D4
        \\assert.equal(prog.exports.bit_assign(0x15) >>> 0, 0x3D4);
    );
}

test "P1 #10: Math helpers IEEE-754 atan2 signed-zero/(±Inf,±Inf), exp bounds, and high-x f64 sin/cos" {
    const gpa = std.testing.allocator;
    const src =
        \\fn s(x: f32) -> f32 { return sin(x) }
        \\fn c(x: f32) -> f32 { return cos(x) }
        \\fn e(x: f32) -> f32 { return exp(x) }
        \\fn a(y: f32, x: f32) -> f32 { return atan2(y, x) }
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    try runNodeTest(gpa, prog.bridge_js,
        \\const { s, c, e, a } = createProgram().exports;
        \\// exp overflow/underflow
        \\assert.equal(e(88.72284), Infinity);
        \\assert.equal(e(100), Infinity);
        \\assert.equal(e(Infinity), Infinity);
        \\assert.equal(e(-104), 0);
        \\assert.equal(e(-Infinity), 0);
        \\
        \\// atan2 all 4 signed-zero cases
        \\assert.equal(Object.is(a(0, 0), 0), true);
        \\assert.equal(Object.is(a(-0, 0), -0), true);
        \\assert.ok(Math.abs(a(0, -0) - Math.PI) < 1e-6);
        \\assert.ok(Math.abs(a(-0, -0) + Math.PI) < 1e-6);
        \\assert.equal(Object.is(a(-0, 1), -0), true);
        \\assert.ok(Math.abs(a(-0, -1) + Math.PI) < 1e-6);
        \\
        \\// atan2 all 4 (±Inf, ±Inf) cases + NaN
        \\assert.ok(Math.abs(a(Infinity, Infinity) - Math.PI / 4) < 1e-6);
        \\assert.ok(Math.abs(a(-Infinity, Infinity) + Math.PI / 4) < 1e-6);
        \\assert.ok(Math.abs(a(Infinity, -Infinity) - 3 * Math.PI / 4) < 1e-6);
        \\assert.ok(Math.abs(a(-Infinity, -Infinity) + 3 * Math.PI / 4) < 1e-6);
        \\assert.equal(Number.isNaN(a(NaN, 1)), true);
        \\assert.equal(Number.isNaN(a(1, NaN)), true);
        \\
        \\// sin/cos f64 3-part range reduction accurate up to 1e12!
        \\assert.equal(Object.is(s(-0.0), -0.0), true);
        \\for (const x of [1e4, -1e4, 1e6, -1e6, 1e9, -1e9, 1e12]) {
        \\  const fx = Math.fround(x);
        \\  assert.ok(Math.abs(s(fx) - Math.sin(fx)) < 2e-6, `sin(${fx}) err=${Math.abs(s(fx) - Math.sin(fx))}`);
        \\  assert.ok(Math.abs(c(fx) - Math.cos(fx)) < 2e-6, `cos(${fx}) err=${Math.abs(c(fx) - Math.cos(fx))}`);
        \\}
    );
}

test "Float modulo (f32/f64 %) and mid-expression unary minus emit valid Wasm with exact results" {
    const gpa = std.testing.allocator;
    const src =
        \\fn rem32(a: f32, b: f32) -> f32 { return a % b }
        \\fn rem64(a: f64, b: f64) -> f64 { return a % b }
        \\fn neg_mix(x: f32, a: f32, n: i32) -> f32 {
        \\  let t1 = x * -a
        \\  let t2 = -f32(n) * 2.0
        \\  let t3 = -f32(x) * 2.0
        \\  let t4 = x - -a
        \\  let t5 = - -a
        \\  let t6 = -(x + a) * 2.0
        \\  let t7 = (-a) % 3.0 + (a % -3.0)
        \\  return t1 + t2 + t3 + t4 + t5 + t6 + t7
        \\}
    ;
    var prog = try compileSrc(gpa, src);
    defer prog.deinit(gpa);

    try runNodeTest(gpa, prog.bridge_js,
        \\const { rem32, rem64, neg_mix } = createProgram().exports;
        \\assert.equal(rem32(7.5, 2.0), 1.5);
        \\assert.equal(rem32(-7.5, 2.0), -1.5);
        \\assert.equal(rem32(7.5, -2.0), 1.5);
        \\assert.equal(rem32(-7.5, -2.0), -1.5);
        \\assert.equal(rem64(10.25, 3.0), 1.25);
        \\assert.equal(rem64(-10.25, 3.0), -1.25);
        \\// x=3, a=4, n=5: t1=-12, t2=-10, t3=-6, t4=7, t5=4, t6=-14, t7=-1+1=0 => -31
        \\assert.equal(neg_mix(3.0, 4.0, 5), -31.0);
    );
}
