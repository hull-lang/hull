//! Regression tests for Handle(T) capacity bounds, `lru` eviction, `.ring` cursor modulo safety,
//! and strict enum-vs-integer exhaustiveness checking in `match`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const vm = @import("hull_wasm_vm");
const root = @import("root.zig");
const harness = @import("tests_compute_fn.zig");

fn expectErrWithDiag(gpa: std.mem.Allocator, src: []const u8, want: anyerror) !void {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    var diag: root.CompileDiag = .{};
    const res = root.compileProgramWasmWithDiag(gpa, src, &unit, &ir, &diag);
    try std.testing.expectError(want, res);
    try std.testing.expect(diag.message.len > 0 and diag.hint.len > 0);
}

test "Handle(T) rejects tables with capacity >= 65535 on insert, alive, delete, and handle indexing" {
    const gpa = std.testing.allocator;
    const hdr65535 = "hull Big[65535] { x: [65535]i32 }\n";
    const hdr65536 = "hull Huge[65536] { x: [65536]i32 }\n";
    try expectErrWithDiag(gpa, hdr65535 ++ "pub fn add(b: mut Big) -> Handle(Big) { return insert(b) }\n", error.HandleCapacityExceeded);
    try expectErrWithDiag(gpa, hdr65536 ++ "pub fn add(b: mut Huge) -> Handle(Huge) { return insert(b) }\n", error.HandleCapacityExceeded);
    try expectErrWithDiag(gpa, hdr65535 ++ "pub fn ok(b: Big, h: Handle(Big)) -> bool { return alive(b, h) }\n", error.HandleCapacityExceeded);
    try expectErrWithDiag(gpa, hdr65535 ++ "pub fn del(b: mut Big, h: Handle(Big)) -> bool { return delete(b, h) }\n", error.HandleCapacityExceeded);
    try expectErrWithDiag(gpa, hdr65535 ++ "pub fn get(b: Big, h: Handle(Big)) -> i32 { return b.x[h] }\n", error.HandleCapacityExceeded);
}

test "lru table policy evicts oldest live slot, invalidates stale handle, and keeps len == cap (VM + V8)" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Items[4, lru] {
        \\  val: [4]i32
        \\}
        \\pub fn put(t: mut Items, v: i32) -> Handle(Items) {
        \\  let h = insert(t)
        \\  t.val[h] = v
        \\  return h
        \\}
        \\pub fn is_live(t: Items, h: Handle(Items)) -> bool { return alive(t, h) }
        \\pub fn get_val(t: Items, h: Handle(Items)) -> i32 { return t.val[h] }
        \\pub fn get_len(t: Items) -> i32 { return t.len }
    ;

    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);

    var mod = try vm.Module.parse(gpa, prog.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    const h0 = (try inst.call("put", &.{.{ .i32 = 10 }})).?.i32;
    const h1 = (try inst.call("put", &.{.{ .i32 = 20 }})).?.i32;
    const h2 = (try inst.call("put", &.{.{ .i32 = 30 }})).?.i32;
    const h3 = (try inst.call("put", &.{.{ .i32 = 40 }})).?.i32;
    try std.testing.expectEqual(@as(i32, 4), (try inst.call("get_len", &.{})).?.i32);

    // 5th insert evicts slot 0 (oldest in order), invalidates h0, keeps len == 4
    const h4 = (try inst.call("put", &.{.{ .i32 = 50 }})).?.i32;
    try std.testing.expect(h4 != 0);
    try std.testing.expectEqual(@as(u32, 0), @as(u32, @bitCast(h4)) & 0xFFFF);
    try std.testing.expectEqual(@as(u32, 3), @as(u32, @bitCast(h4)) >> 16);
    try std.testing.expectEqual(@as(i32, 4), (try inst.call("get_len", &.{})).?.i32);
    try std.testing.expectEqual(@as(i32, 0), (try inst.call("is_live", &.{.{ .i32 = h0 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 1), (try inst.call("is_live", &.{.{ .i32 = h1 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 1), (try inst.call("is_live", &.{.{ .i32 = h2 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 1), (try inst.call("is_live", &.{.{ .i32 = h3 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 1), (try inst.call("is_live", &.{.{ .i32 = h4 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 50), (try inst.call("get_val", &.{.{ .i32 = h4 }})).?.i32);
    try std.testing.expectError(error.UnreachableExecuted, inst.call("get_val", &.{.{ .i32 = h0 }}));

    // 6th insert evicts slot 1 (next oldest)
    const h5 = (try inst.call("put", &.{.{ .i32 = 60 }})).?.i32;
    try std.testing.expectEqual(@as(u32, 1), @as(u32, @bitCast(h5)) & 0xFFFF);
    try std.testing.expectEqual(@as(i32, 0), (try inst.call("is_live", &.{.{ .i32 = h1 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 4), (try inst.call("get_len", &.{})).?.i32);

    try harness.runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const p = createProgram();
        \\const h0 = p.actions.put(10) >>> 0;
        \\const h1 = p.actions.put(20) >>> 0;
        \\const h2 = p.actions.put(30) >>> 0;
        \\const h3 = p.actions.put(40) >>> 0;
        \\const h4 = p.actions.put(50) >>> 0;
        \\assert.equal(h4 & 0xFFFF, 0);
        \\assert.equal(h4 >>> 16, 3);
        \\assert.equal(p.tables.Items.len, 4);
        \\assert.equal(p.actions.is_live(h0), false);
        \\assert.equal(p.actions.is_live(h1), true);
        \\assert.equal(p.actions.is_live(h2), true);
        \\assert.equal(p.actions.is_live(h3), true);
        \\assert.equal(p.actions.is_live(h4), true);
        \\assert.equal(p.actions.get_val(h4), 50);
        \\assert.throws(() => p.actions.get_val(h0), WebAssembly.RuntimeError);
    );
}

test "integer match scrutinee cannot omit wildcard even when matching all qualified enum variants" {
    const gpa = std.testing.allocator;
    const hdr = "enum E { A, B }\n";
    try expectErrWithDiag(gpa, hdr ++ "pub fn bad_expr(raw: i32) -> i32 { return match raw { E.A => 1, E.B => 2 } }\n", error.NonExhaustiveMatch);
    try expectErrWithDiag(gpa, hdr ++ "pub fn bad_u32(raw: u32) -> i32 { return match raw { E.A => 1, E.B => 2 } }\n", error.NonExhaustiveMatch);
    try expectErrWithDiag(gpa, hdr ++ "pub action bad_stmt(raw: i32) { match raw { E.A => { return } E.B => { return } } }\n", error.NonExhaustiveMatch);

    // Adding an explicit `_ =>` wildcard compiles and handles out-of-range ints without trapping
    const ok_src = hdr ++ "pub fn ok_expr(raw: i32) -> i32 { return match raw { E.A => 1, E.B => 2, _ => 99 } }\n";
    var prog = try harness.compileSrc(gpa, ok_src);
    defer prog.deinit(gpa);
    var mod = try vm.Module.parse(gpa, prog.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();
    try std.testing.expectEqual(@as(i32, 1), (try inst.call("ok_expr", &.{.{ .i32 = 0 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 2), (try inst.call("ok_expr", &.{.{ .i32 = 1 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 99), (try inst.call("ok_expr", &.{.{ .i32 = 2 }})).?.i32);
}

test "ring insert reduces out-of-range ring_cursor modulo capacity before indexing gens/order" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Ring[4, ring] { v: [4]u32 }
        \\pub fn push(r: mut Ring, x: u32) -> Handle(Ring) {
        \\  let h = insert(r)
        \\  r.v[h] = x
        \\  return h
        \\}
        \\pub fn get(r: Ring, h: Handle(Ring)) -> u32 { return r.v[h] }
    ;
    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    var layout = try root.wasm_prog_ir.buildSlabLayout(gpa, src, &unit, &ir, &.{});
    defer layout.deinit(gpa);
    const base = layout.findTable("Ring").?.base_offset;

    var mod = try vm.Module.parse(gpa, prog.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();
    const mem = inst.memorySlice();
    // Simulate a stale/foreign allocator word (e.g. high_water=2, free_count=1 => 65538) at base+4
    std.mem.writeInt(u32, mem[base + 4 ..][0..4], 65538, .little);

    const h = (try inst.call("push", &.{.{ .i32 = 42 }})).?.i32;
    try std.testing.expectEqual(@as(u32, 2), @as(u32, @bitCast(h)) & 0xFFFF); // 65538 % 4 == 2
    try std.testing.expectEqual(@as(u32, 3), std.mem.readInt(u32, mem[base + 4 ..][0..4], .little));
    try std.testing.expectEqual(@as(i32, 42), (try inst.call("get", &.{.{ .i32 = h }})).?.i32);
}
