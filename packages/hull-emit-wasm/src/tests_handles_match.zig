//! End-to-end `hull-wasm-vm` + live Node V8 proofs for Phase 1 compiler unlocks:
//!   1. Checked generational `Handle(T)` + `alive`/`delete` + free-list reuse + overflow parity
//!   2. Fail-closed `emit` / `dispatch` in `--target=wasm`
//!   3. Per-row `enum` columns + exhaustive `match` (stmt & expr) + pure state machines
//!   4. Rich `HULL_LAYOUT` metadata (`layoutHash`, `enums`, `gensOffset`, `policy`, `elemType`, `handleTarget`, `enumName`)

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

fn extractLayoutHash(bridge_js: []const u8) ![]const u8 {
    const needle = "layoutHash: \"";
    const start = (std.mem.indexOf(u8, bridge_js, needle) orelse return error.MissingLayoutHash) + needle.len;
    const end = std.mem.indexOfScalarPos(u8, bridge_js, start, '"') orelse return error.MissingLayoutHash;
    return bridge_js[start..end];
}

test "1. Generational Handle(T): insert/alive/delete, free-list reuse, checked traps, overflow parity (VM + V8)" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Units[3] {
        \\  hp: [3]i32
        \\  target: Handle(Units)
        \\}
        \\hull DropTbl[2, drop_newest] {
        \\  v: [2]u32
        \\}
        \\hull RingTbl[2, ring] {
        \\  v: [2]u32
        \\}
        \\pub fn spawn_unit(u: mut Units, hp: i32) -> Handle(Units) {
        \\  let h = insert(u)
        \\  if h != 0 {
        \\    u.hp[h] = hp
        \\  }
        \\  return h
        \\}
        \\pub fn unit_alive(u: Units, h: Handle(Units)) -> bool {
        \\  return alive(u, h)
        \\}
        \\pub fn kill_unit(u: mut Units, h: Handle(Units)) -> bool {
        \\  return delete(u, h)
        \\}
        \\pub fn get_hp(u: Units, h: Handle(Units)) -> i32 {
        \\  return u.hp[h]
        \\}
        \\pub action damage_unit(u: mut Units, h: Handle(Units), dmg: i32) effects pure {
        \\  u.hp[h] -= dmg
        \\}
        \\pub fn live_hp_sum(u: Units) -> i32 {
        \\  let mut sum = 0
        \\  for i in 0..u.len {
        \\    let slot = u.order[i]
        \\    sum += u.hp[slot]
        \\  }
        \\  return sum
        \\}
        \\pub fn push_drop(d: mut DropTbl) -> Handle(DropTbl) {
        \\  return insert(d)
        \\}
        \\pub fn push_ring(r: mut RingTbl, val: u32) -> Handle(RingTbl) {
        \\  let h = insert(r)
        \\  r.v[h] = val
        \\  return h
        \\}
        \\pub fn ring_alive(r: RingTbl, h: Handle(RingTbl)) -> bool {
        \\  return alive(r, h)
        \\}
        \\pub fn ring_get(r: RingTbl, h: Handle(RingTbl)) -> u32 {
        \\  return r.v[h]
        \\}
        \\pub fn ring_del(r: mut RingTbl, h: Handle(RingTbl)) -> bool {
        \\  return delete(r, h)
        \\}
    ;

    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);

    // A. Verify in built-in `hull-wasm-vm`
    var mod = try vm.Module.parse(gpa, prog.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    const h0 = (try inst.call("spawn_unit", &.{.{ .i32 = 100 }})).?.i32;
    const h1 = (try inst.call("spawn_unit", &.{.{ .i32 = 200 }})).?.i32;
    const h2 = (try inst.call("spawn_unit", &.{.{ .i32 = 300 }})).?.i32;
    const h_full = (try inst.call("spawn_unit", &.{.{ .i32 = 400 }})).?.i32;
    try std.testing.expectEqual(@as(i32, 0), h_full); // reject returns 0, does not trap
    try std.testing.expectEqual(@as(i32, 1), (try inst.call("unit_alive", &.{.{ .i32 = h0 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 0), (try inst.call("unit_alive", &.{.{ .i32 = 0 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 600), (try inst.call("live_hp_sum", &.{})).?.i32);

    _ = try inst.call("damage_unit", &.{ .{ .i32 = h1 }, .{ .i32 = 50 } });
    try std.testing.expectEqual(@as(i32, 150), (try inst.call("get_hp", &.{.{ .i32 = h1 }})).?.i32);

    // Delete h1, verify dead + double-delete returns false + stale access traps
    try std.testing.expectEqual(@as(i32, 1), (try inst.call("kill_unit", &.{.{ .i32 = h1 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 0), (try inst.call("kill_unit", &.{.{ .i32 = h1 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 0), (try inst.call("unit_alive", &.{.{ .i32 = h1 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 400), (try inst.call("live_hp_sum", &.{})).?.i32);
    try std.testing.expectError(error.UnreachableExecuted, inst.call("get_hp", &.{.{ .i32 = h1 }}));
    try std.testing.expectError(error.UnreachableExecuted, inst.call("damage_unit", &.{ .{ .i32 = h1 }, .{ .i32 = 1 } }));
    try std.testing.expectError(error.UnreachableExecuted, inst.call("get_hp", &.{.{ .i32 = 0 }}));

    // Reuse freed slot 1 with odd generation 3; stale h1 must stay invalid & trap!
    const h3 = (try inst.call("spawn_unit", &.{.{ .i32 = 777 }})).?.i32;
    try std.testing.expectEqual(@as(u32, 1), @as(u32, @bitCast(h3)) & 0xFFFF);
    try std.testing.expectEqual(@as(u32, 3), @as(u32, @bitCast(h3)) >> 16);
    try std.testing.expectEqual(@as(i32, 1), (try inst.call("unit_alive", &.{.{ .i32 = h3 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 0), (try inst.call("unit_alive", &.{.{ .i32 = h1 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 777), (try inst.call("get_hp", &.{.{ .i32 = h3 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 1177), (try inst.call("live_hp_sum", &.{})).?.i32);
    try std.testing.expectError(error.UnreachableExecuted, inst.call("get_hp", &.{.{ .i32 = h1 }}));
    _ = h2;

    // drop_newest returns 0 when full
    try std.testing.expect((try inst.call("push_drop", &.{})).?.i32 != 0);
    try std.testing.expect((try inst.call("push_drop", &.{})).?.i32 != 0);
    try std.testing.expectEqual(@as(i32, 0), (try inst.call("push_drop", &.{})).?.i32);

    // ring wraps & invalidates evicted handle
    const r0 = (try inst.call("push_ring", &.{.{ .i32 = 11 }})).?.i32;
    const r1 = (try inst.call("push_ring", &.{.{ .i32 = 22 }})).?.i32;
    const r2 = (try inst.call("push_ring", &.{.{ .i32 = 33 }})).?.i32;
    try std.testing.expectEqual(@as(i32, 0), (try inst.call("ring_alive", &.{.{ .i32 = r0 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 1), (try inst.call("ring_alive", &.{.{ .i32 = r1 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 1), (try inst.call("ring_alive", &.{.{ .i32 = r2 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 33), (try inst.call("ring_get", &.{.{ .i32 = r2 }})).?.i32);
    try std.testing.expectError(error.UnreachableExecuted, inst.call("ring_get", &.{.{ .i32 = r0 }}));
    try std.testing.expectEqual(@as(i32, 1), (try inst.call("ring_del", &.{.{ .i32 = r1 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 0), (try inst.call("ring_alive", &.{.{ .i32 = r1 }})).?.i32);

    // B. Verify identical parity in live Node V8
    try harness.runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const p = createProgram();
        \\const a = p.actions;
        \\const h0 = a.spawn_unit(10) >>> 0;
        \\const h1 = a.spawn_unit(20) >>> 0;
        \\const h2 = a.spawn_unit(30) >>> 0;
        \\assert.equal(a.spawn_unit(40) >>> 0, 0);
        \\assert.equal(p.tables.Units.len, 3);
        \\assert.equal(a.unit_alive(h0), true);
        \\assert.equal(a.unit_alive(0), false);
        \\assert.equal(a.kill_unit(h0), true);
        \\assert.equal(a.kill_unit(h0), false);
        \\assert.equal(p.tables.Units.len, 2);
        \\assert.equal(a.unit_alive(h0), false);
        \\assert.throws(() => a.get_hp(h0), WebAssembly.RuntimeError);
        \\assert.throws(() => a.damage_unit(h0, 5), WebAssembly.RuntimeError);
        \\const hReuse = a.spawn_unit(99) >>> 0;
        \\assert.equal(hReuse & 0xFFFF, 0);
        \\assert.equal(hReuse >>> 16, 3);
        \\assert.equal(a.get_hp(hReuse), 99);
        \\assert.throws(() => a.get_hp(h0), WebAssembly.RuntimeError);
        \\assert.equal(a.live_hp_sum(), 20 + 30 + 99);
        \\assert.notEqual(a.push_drop() >>> 0, 0);
        \\assert.notEqual(a.push_drop() >>> 0, 0);
        \\assert.equal(a.push_drop() >>> 0, 0);
        \\const r0 = a.push_ring(1) >>> 0;
        \\const r1 = a.push_ring(2) >>> 0;
        \\const r2 = a.push_ring(3) >>> 0;
        \\assert.equal(a.ring_alive(r0), false);
        \\assert.equal(a.ring_alive(r2), true);
        \\assert.throws(() => a.ring_get(r0), WebAssembly.RuntimeError);
        \\assert.equal(a.ring_get(r2), 3);
        \\assert.equal(p.tables.RingTbl.len, 2);
    );

    // C. Compile-time cross-table Handle(A) rejection on B
    const two_tables = "hull A[4] { x: [4]i32, ref_a: Handle(A) }\nhull B[4] { y: [4]i32, ref_b: Handle(B) }\n";
    try expectErrWithDiag(gpa, two_tables ++ "pub fn bad(a: mut A, b: B) -> i32 { let h = insert(a)\n return b.y[h] }\n", error.TypeMismatch);
    try expectErrWithDiag(gpa, two_tables ++ "pub action bad(a: mut A, b: mut B) { let h = insert(a)\n b.y[h] = 1 }\n", error.TypeMismatch);
    try expectErrWithDiag(gpa, two_tables ++ "pub fn bad(a: mut A, b: B) -> bool { let h = insert(a)\n return alive(b, h) }\n", error.TypeMismatch);
    try expectErrWithDiag(gpa, two_tables ++ "pub fn bad(a: mut A, b: mut B) -> bool { let h = insert(a)\n return delete(b, h) }\n", error.TypeMismatch);
    try expectErrWithDiag(gpa, two_tables ++ "fn take_b(h: Handle(B)) -> u32 { return h.slot }\npub fn bad(a: mut A) -> u32 { let h = insert(a)\n return take_b(h) }\n", error.TypeMismatch);
    try expectErrWithDiag(gpa, two_tables ++ "pub action bad(a: mut A, b: mut B) { let h = insert(a)\n b.ref_b = h }\n", error.TypeMismatch);
}

test "2. Fail-closed emit and dispatch in --target=wasm" {
    const gpa = std.testing.allocator;
    const base = "hull E[4] { v: [4]u32 }\n";
    try expectErrWithDiag(gpa, base ++ "pub action a(e: mut E) { emit Ping }\n", error.UnsupportedEmitDispatch);
    try expectErrWithDiag(gpa, base ++ "pub action a(e: mut E) { dispatch foo(1) }\n", error.UnsupportedEmitDispatch);
}

test "3. Per-row enum columns + exhaustive match (stmt & expr) + pure next(state, ev) (VM + V8)" {
    const gpa = std.testing.allocator;
    const src =
        \\enum State {
        \\  Idle
        \\  Running
        \\  Paused
        \\}
        \\enum Ev {
        \\  Start
        \\  Pause
        \\  Stop
        \\}
        \\hull Agents[4] {
        \\  state: [4]State
        \\  short_state: State
        \\  score: [4]i32
        \\}
        \\pub fn next(state: State, ev: Ev) -> State {
        \\  return match state {
        \\    Idle => match ev {
        \\      Start => State.Running
        \\      _ => State.Idle
        \\    }
        \\    Running => match ev {
        \\      Pause => State.Paused
        \\      Stop => State.Idle
        \\      _ => State.Running
        \\    }
        \\    Paused => match ev {
        \\      Ev.Start => State.Running
        \\      Ev.Stop => State.Idle
        \\      _ => State.Paused
        \\    }
        \\  }
        \\}
        \\pub action apply_event(a: mut Agents, idx: i32, ev: Ev) effects pure {
        \\  a.state[idx] = next(a.state[idx], ev)
        \\  a.short_state[idx] = a.state[idx]
        \\  match a.short_state[idx] {
        \\    State.Idle => { a.score[idx] = 0 }
        \\    Running => { a.score[idx] += 10 }
        \\    Paused => { a.score[idx] += 1 }
        \\  }
        \\}
        \\pub fn weight(s: State) -> f32 {
        \\  let w: f32 = match s {
        \\    State.Idle => 0.0
        \\    State.Running | State.Paused => 1.5
        \\  }
        \\  return w
        \\}
    ;

    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);

    // A. Verify in `hull-wasm-vm`
    var mod = try vm.Module.parse(gpa, prog.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    // Idle(0) + Start(0) -> Running(1); Running(1) + Pause(1) -> Paused(2); Paused(2) + Stop(2) -> Idle(0)
    try std.testing.expectEqual(@as(i32, 1), (try inst.call("next", &.{ .{ .i32 = 0 }, .{ .i32 = 0 } })).?.i32);
    try std.testing.expectEqual(@as(i32, 2), (try inst.call("next", &.{ .{ .i32 = 1 }, .{ .i32 = 1 } })).?.i32);
    try std.testing.expectEqual(@as(i32, 0), (try inst.call("next", &.{ .{ .i32 = 2 }, .{ .i32 = 2 } })).?.i32);
    try std.testing.expectEqual(@as(f32, 0.0), (try inst.call("weight", &.{.{ .i32 = 0 }})).?.f32);
    try std.testing.expectEqual(@as(f32, 1.5), (try inst.call("weight", &.{.{ .i32 = 1 }})).?.f32);
    try std.testing.expectEqual(@as(f32, 1.5), (try inst.call("weight", &.{.{ .i32 = 2 }})).?.f32);
    // Out-of-range discriminant traps cleanly in exhaustive non-wildcard match
    try std.testing.expectError(error.UnreachableExecuted, inst.call("weight", &.{.{ .i32 = 9 }}));

    // B. Verify in live Node V8
    try harness.runNodeTest(gpa, prog.bridge_js,
        \\assert.equal(WebAssembly.validate(WASM_BYTES), true);
        \\const p = createProgram();
        \\const A = p.tables.Agents;
        \\assert.ok(A.state instanceof Uint8Array);
        \\// Start(0): Idle -> Running, score += 10
        \\p.actions.apply_event(0, 0);
        \\assert.equal(A.state[0], 1);
        \\assert.equal(A.short_state[0], 1);
        \\assert.equal(A.score[0], 10);
        \\// Pause(1): Running -> Paused, score += 1
        \\p.actions.apply_event(0, 1);
        \\assert.equal(A.state[0], 2);
        \\assert.equal(A.score[0], 11);
        \\// Start(0): Paused -> Running, score += 10
        \\p.actions.apply_event(0, 0);
        \\assert.equal(A.state[0], 1);
        \\assert.equal(A.score[0], 21);
        \\// Stop(2): Running -> Idle, score = 0
        \\p.actions.apply_event(0, 2);
        \\assert.equal(A.state[0], 0);
        \\assert.equal(A.score[0], 0);
        \\assert.equal(p.actions.weight(0), 0);
        \\assert.equal(p.actions.weight(2), 1.5);
        \\assert.throws(() => p.actions.weight(99), WebAssembly.RuntimeError);
    );

    // C. Fail-closed exhaustiveness & cross-enum checks
    const enums_hdr = "enum State { Idle, Running, Paused }\nenum Ev { Start, Stop }\n";
    try expectErrWithDiag(gpa, enums_hdr ++ "pub fn bad(s: State) -> i32 { return match s { Idle => 0, Running => 1 } }\n", error.NonExhaustiveMatch);
    try expectErrWithDiag(gpa, enums_hdr ++ "pub action bad(s: State) { match s { Idle => { return } Running => { return } } }\n", error.NonExhaustiveMatch);
    try expectErrWithDiag(gpa, enums_hdr ++ "pub fn bad(x: i32) -> i32 { return match x { 0 => 1, 1 => 2 } }\n", error.NonExhaustiveMatch);
    try expectErrWithDiag(gpa, enums_hdr ++ "pub fn bad(s: State) -> i32 { return match s { Ev.Start => 1, _ => 0 } }\n", error.TypeMismatch);
    try expectErrWithDiag(gpa, enums_hdr ++ "fn need_state(s: State) -> i32 { return 0 }\npub fn bad(e: Ev) -> i32 { return need_state(e) }\n", error.TypeMismatch);
}

test "4. Rich HULL_LAYOUT schema metadata, layoutHash invariance & sensitivity, and zero-any .d.ts" {
    const gpa = std.testing.allocator;
    const base_a =
        \\enum Mode { Idle, Active }
        \\hull Entities[8, ring] {
        \\  pos: [8]Vec3
        \\  mode: [8]Mode
        \\  owner: [8]Handle(Entities)
        \\}
        \\pub fn f(e: Entities) -> u32 { return e.mode[0] }
    ;
    const base_b =
        \\enum Mode { Idle, Active }
        \\hull Entities[8, ring] {
        \\  pos: [8]Vec3
        \\  mode: [8]Mode
        \\  owner: [8]Handle(Entities)
        \\}
        \\pub fn f(e: Entities) -> u32 { return e.mode[0] + 1 }
    ;
    const changed_col =
        \\enum Mode { Idle, Active }
        \\hull Entities[8, ring] {
        \\  pos: [8]Vec4
        \\  mode: [8]Mode
        \\  owner: [8]Handle(Entities)
        \\}
        \\pub fn f(e: Entities) -> u32 { return e.mode[0] }
    ;
    const changed_enum =
        \\enum Mode { Idle, Active, Done }
        \\hull Entities[8, ring] {
        \\  pos: [8]Vec3
        \\  mode: [8]Mode
        \\  owner: [8]Handle(Entities)
        \\}
        \\pub fn f(e: Entities) -> u32 { return e.mode[0] }
    ;

    var pa = try harness.compileSrc(gpa, base_a);
    defer pa.deinit(gpa);
    var pb = try harness.compileSrc(gpa, base_b);
    defer pb.deinit(gpa);
    var pc = try harness.compileSrc(gpa, changed_col);
    defer pc.deinit(gpa);
    var pe = try harness.compileSrc(gpa, changed_enum);
    defer pe.deinit(gpa);

    const ha = try extractLayoutHash(pa.bridge_js);
    const hb = try extractLayoutHash(pb.bridge_js);
    const hc = try extractLayoutHash(pc.bridge_js);
    const he = try extractLayoutHash(pe.bridge_js);

    try std.testing.expectEqual(@as(usize, 16), ha.len);
    try std.testing.expectEqualStrings(ha, hb); // body-only edit keeps layoutHash identical
    try std.testing.expect(!std.mem.eql(u8, ha, hc)); // column type change shifts layoutHash
    try std.testing.expect(!std.mem.eql(u8, ha, he)); // enum variant change shifts layoutHash

    // Verify zero-any .d.ts metadata fields
    try std.testing.expect(std.mem.indexOf(u8, pa.dts, "export type HullOverflowPolicy = \"reject\" | \"ring\" | \"lru\" | \"drop_newest\";") != null);
    try std.testing.expect(std.mem.indexOf(u8, pa.dts, "readonly layoutHash: string;") != null);
    try std.testing.expect(std.mem.indexOf(u8, pa.dts, "readonly gensOffset: number;") != null);
    try std.testing.expect(std.mem.indexOf(u8, pa.dts, "readonly policy: HullOverflowPolicy;") != null);
    try std.testing.expect(std.mem.indexOf(u8, pa.dts, "readonly elemType: string;") != null);
    try std.testing.expect(std.mem.indexOf(u8, pa.dts, "readonly handleTarget?: string;") != null);
    try std.testing.expect(std.mem.indexOf(u8, pa.dts, "readonly enumName?: string;") != null);
    try std.testing.expect(std.mem.indexOf(u8, pa.dts, "readonly Mode: readonly string[];") != null);

    try harness.runNodeTest(gpa, pa.bridge_js,
        \\assert.match(HULL_LAYOUT.layoutHash, /^[0-9a-f]{16}$/);
        \\assert.deepEqual(HULL_LAYOUT.enums.Mode, ["Idle", "Active"]);
        \\const t = HULL_LAYOUT.tables.Entities;
        \\assert.equal(t.policy, "ring");
        \\assert.equal(t.gensOffset, t.orderOffset + 2 * t.capacity);
        \\assert.equal(t.columns.pos.elemType, "vec3");
        \\assert.equal(t.columns.pos.handleTarget, undefined);
        \\assert.equal(t.columns.mode.elemType, "enum");
        \\assert.equal(t.columns.mode.enumName, "Mode");
        \\assert.equal(t.columns.owner.elemType, "handle");
        \\assert.equal(t.columns.owner.handleTarget, "Entities");
    );
}

test "match: rejects out-of-range integer pattern literals" {
    const gpa = std.testing.allocator;
    const overflow_u32 =
        \\pub fn f(x: u32) -> i32 {
        \\  return match x {
        \\    4294967296 => 7
        \\    _ => 9
        \\  }
        \\}
    ;
    try std.testing.expectError(error.InvalidLiteral, harness.compileSrc(gpa, overflow_u32));

    const overflow_i32 =
        \\pub fn f(x: i32) -> i32 {
        \\  return match x {
        \\    -2147483649 => 1
        \\    _ => 0
        \\  }
        \\}
    ;
    try std.testing.expectError(error.InvalidLiteral, harness.compileSrc(gpa, overflow_i32));
}

test {
    _ = @import("tests_handles_match_regressions.zig");
}
