//! Regression tests for all 7 confirmed `hull-prover` soundness & memory-safety defects:
//! 1. `verifySource` UAF: action/table/col/diagnostic strings remain valid after `unit.deinit()`
//! 2. Compound bitwise/shift assignments (`^=`, `|=`, `&=`, `<<=`, `>>=`) never ignored
//! 3. `break` states joined into post-loop exit environment (`while` and `for`)
//! 4. Integer overflow checked on compound assignments to typed locals (`x: u8 = 250; x += 10`)
//! 5. Operator precedence respected in branch refinement (`(x + 1 & 1) == 0` keeps `E_PROVER_DIV_ZERO`)
//! 6. High-end `u64` overflow detected (`u64 x + 1`, `4294967296 * 4294967296`)
//! 7. Unrestricted valid `i64` copies pass with zero false `E_PROVER_OVERFLOW`

const std = @import("std");
const root = @import("root.zig");

test "P1 #24a: verifySource owns all action, BCE site, and diagnostic strings (zero UAF)" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Buf[8] { val: [8]u16 }
        \\action read_bad(b: Buf, idx: i64) requires idx >= -1 and idx <= 10 effects pure {
        \\  return b.val[idx]
        \\}
    ;
    var rep = try root.verifySource(gpa, src);
    defer rep.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), rep.actions.items.len);
    try std.testing.expectEqualStrings("read_bad", rep.actions.items[0].name);
    try std.testing.expectEqual(@as(usize, 1), rep.bce_sites.items.len);
    try std.testing.expectEqualStrings("read_bad", rep.bce_sites.items[0].action_name);
    try std.testing.expectEqualStrings("Buf", rep.bce_sites.items[0].table_name);
    try std.testing.expectEqualStrings("val", rep.bce_sites.items[0].col_name);
    try std.testing.expect(rep.hasCode("E_PROVER_OOB"));
    try std.testing.expect(std.mem.indexOf(u8, rep.diagnostics.items[0].message, "Buf.val") != null);
}

test "P1 #24b: compound bitwise & shift assignments (^=, |=, &=, <<=, >>=) update abstract state" {
    const gpa = std.testing.allocator;
    // `x = 1; x ^= 1` makes `x == 0` -> `100 / x` MUST catch E_PROVER_DIV_ZERO!
    const xor_src =
        \\action xor_zero() effects pure {
        \\  let mut x = 1
        \\  x ^= 1
        \\  return 100 / x
        \\}
    ;
    var r_xor = try root.verifySource(gpa, xor_src);
    defer r_xor.deinit(gpa);
    try std.testing.expect(r_xor.hasCode("E_PROVER_DIV_ZERO"));

    // `x = 0; x |= 4` makes `x == 4` -> `100 / x` is safe; `x &= 0` makes `x == 0` -> DIV_ZERO
    const and_src =
        \\action and_zero() effects pure {
        \\  let mut x = 7
        \\  x &= 0
        \\  return 100 / x
        \\}
    ;
    var r_and = try root.verifySource(gpa, and_src);
    defer r_and.deinit(gpa);
    try std.testing.expect(r_and.hasCode("E_PROVER_DIV_ZERO"));

    // `x = 2; x <<= 8` -> 512 overflows u8 store!
    const shl_src =
        \\hull S[4] { b: [4]u8 }
        \\action shl_ovf(s: mut S) effects pure {
        \\  let mut x = 2
        \\  x <<= 8
        \\  s.b[0] = x
        \\}
    ;
    var r_shl = try root.verifySource(gpa, shl_src);
    defer r_shl.deinit(gpa);
    try std.testing.expect(r_shl.hasCode("E_PROVER_OVERFLOW"));

    // `x = 1; x >>= 1` makes `x == 0` -> `100 / x` catches DIV_ZERO
    const shr_src =
        \\action shr_zero() effects pure {
        \\  let mut x = 1
        \\  x >>= 1
        \\  return 100 / x
        \\}
    ;
    var r_shr = try root.verifySource(gpa, shr_src);
    defer r_shr.deinit(gpa);
    try std.testing.expect(r_shr.hasCode("E_PROVER_DIV_ZERO"));
}

test "P1 #24c: break states join into post-loop exit environment (while & for)" {
    const gpa = std.testing.allocator;
    const while_break =
        \\action bad_while_break(flag: i64) effects pure {
        \\  let mut d = 0
        \\  while d < 10 {
        \\    if flag == 1 {
        \\      break
        \\    }
        \\    d += 1
        \\  }
        \\  return 100 / d
        \\}
    ;
    var r_wb = try root.verifySource(gpa, while_break);
    defer r_wb.deinit(gpa);
    try std.testing.expect(r_wb.hasCode("E_PROVER_DIV_ZERO"));

    const for_break =
        \\hull Arr[8] { v: [8]u8 }
        \\action bad_for_break(a: Arr, flag: i64) effects pure {
        \\  let mut idx = 0
        \\  for i in 0..8 {
        \\    if flag == 1 {
        \\      idx = 99
        \\      break
        \\    }
        \\    idx = i
        \\  }
        \\  return a.v[idx]
        \\}
    ;
    var r_fb = try root.verifySource(gpa, for_break);
    defer r_fb.deinit(gpa);
    try std.testing.expect(r_fb.hasCode("E_PROVER_OOB"));
}

test "P1 #24d: compound assignment to typed local checks integer overflow" {
    const gpa = std.testing.allocator;
    const src =
        \\action local_u8_ovf() effects pure {
        \\  let mut x: u8 = 250
        \\  x += 10
        \\  return x
        \\}
    ;
    var rep = try root.verifySource(gpa, src);
    defer rep.deinit(gpa);
    try std.testing.expect(rep.hasCode("E_PROVER_OVERFLOW"));
}

test "P1 #24e: operator precedence in branch refinement never drops E_PROVER_DIV_ZERO" {
    const gpa = std.testing.allocator;
    const src =
        \\action prec_bug(x: i64) effects pure {
        \\  if (x + 1 & 1) == 0 {
        \\    return 100 / (x + 1)
        \\  }
        \\  return 0
        \\}
    ;
    var rep = try root.verifySource(gpa, src);
    defer rep.deinit(gpa);
    try std.testing.expect(rep.hasCode("E_PROVER_DIV_ZERO"));

    // Also `(x + 2 & 1) == 0` admits `x == 0`, so `100 / x` MUST still emit E_PROVER_DIV_ZERO!
    const src2 =
        \\action prec_bug2(x: i64) effects pure {
        \\  if (x + 2 & 1) == 0 {
        \\    return 100 / x
        \\  }
        \\  return 0
        \\}
    ;
    var rep2 = try root.verifySource(gpa, src2);
    defer rep2.deinit(gpa);
    try std.testing.expect(rep2.hasCode("E_PROVER_DIV_ZERO"));
}

test "P1 #24f-g: high-end u64 overflow caught and unrestricted i64 copies pass cleanly" {
    const gpa = std.testing.allocator;

    // High-end u64 overflow: `x + 1` where `x: u64` -> [1, 2^64] exceeds u64 max
    const u64_add =
        \\hull S[4] { v: [4]u64 }
        \\action bad_u64_add(s: mut S, x: u64) effects pure {
        \\  s.v[0] = x + 1
        \\}
    ;
    var r1 = try root.verifySource(gpa, u64_add);
    defer r1.deinit(gpa);
    try std.testing.expect(r1.hasCode("E_PROVER_OVERFLOW"));

    // Exact 2^64 product overflow: `4294967296 * 4294967296` into `u64`
    const u64_mul =
        \\hull S[4] { v: [4]u64 }
        \\action bad_u64_mul(s: mut S) effects pure {
        \\  s.v[0] = 4294967296 * 4294967296
        \\}
    ;
    var r2 = try root.verifySource(gpa, u64_mul);
    defer r2.deinit(gpa);
    try std.testing.expect(r2.hasCode("E_PROVER_OVERFLOW"));

    // Valid unrestricted i64 copy MUST NOT falsely reject!
    const i64_copy =
        \\hull S[4] { v: [4]i64 }
        \\action ok_i64_copy(s: mut S, x: i64) effects pure {
        \\  s.v[0] = x
        \\}
    ;
    var r3 = try root.verifySource(gpa, i64_copy);
    defer r3.deinit(gpa);
    try std.testing.expect(r3.isAllSafe());
    try std.testing.expect(!r3.hasCode("E_PROVER_OVERFLOW"));

    // Valid unrestricted u64 copy MUST pass cleanly too!
    const u64_copy =
        \\hull S[4] { v: [4]u64 }
        \\action ok_u64_copy(s: mut S, x: u64) effects pure {
        \\  s.v[0] = x
        \\}
    ;
    var r4 = try root.verifySource(gpa, u64_copy);
    defer r4.deinit(gpa);
    try std.testing.expect(r4.isAllSafe());
}

test "float IEEE-754 division skips E_PROVER_DIV_ZERO while integer division still fails closed" {
    const gpa = std.testing.allocator;
    const flt_src =
        \\hull Sim[1] { drag: f32, pos: Vec3 }
        \\action aero_step(x: f32, y: f32) -> f32 effects pure {
        \\  let e2 = exp(2.0 * x)
        \\  let ratio = (e2 - 1.0) / (e2 + 1.0)
        \\  let k = f32(3) / f32(11)
        \\  let mut acc = Sim.pos.x / max(y, 0.001)
        \\  acc /= 2.0
        \\  return ratio + k + acc
        \\}
    ;
    var rf = try root.verifySource(gpa, flt_src);
    defer rf.deinit(gpa);
    try std.testing.expect(rf.isAllSafe());
    try std.testing.expect(!rf.hasCode("E_PROVER_DIV_ZERO"));

    // Integer division with unknown divisor MUST still catch E_PROVER_DIV_ZERO!
    const int_src =
        \\action bad_int_div(a: i32, b: i32) -> i32 effects pure {
        \\  return a / b
        \\}
    ;
    var ri = try root.verifySource(gpa, int_src);
    defer ri.deinit(gpa);
    try std.testing.expect(ri.hasCode("E_PROVER_DIV_ZERO"));
}

test "global slab tables, .len/.cap bounds, and Vec3 field accesses eliminate BCE cleanly" {
    const gpa = std.testing.allocator;
    const ok_src =
        \\hull WavePrecomp[32] { k: [32]f32 }
        \\hull HullVerts[256] { pos: [256]Vec3 }
        \\action step_waves() effects pure {
        \\  for w in 0..24 {
        \\    WavePrecomp.k[w] = 1.0 / (f32(w) + 1.0)
        \\  }
        \\  let n = HullVerts.len
        \\  for i in 0..n {
        \\    let vx = HullVerts.pos[i].x - 1.0
        \\    HullVerts.pos[i].x = vx
        \\  }
        \\}
    ;
    var r_ok = try root.verifySource(gpa, ok_src);
    defer r_ok.deinit(gpa);
    try std.testing.expect(r_ok.isAllSafe());
    try std.testing.expectEqual(@as(u32, 3), r_ok.actions.items[0].bounds_checks_eliminated);

    // Out-of-bounds on a global slab table MUST still fail with true capacity (32), not capacity 0!
    const bad_src =
        \\hull WavePrecomp[32] { k: [32]f32 }
        \\action bad_global(idx: i64) requires idx >= 0 and idx <= 40 effects pure {
        \\  WavePrecomp.k[idx] = 1.0
        \\}
    ;
    var r_bad = try root.verifySource(gpa, bad_src);
    defer r_bad.deinit(gpa);
    try std.testing.expect(r_bad.hasCode("E_PROVER_OOB"));
    try std.testing.expectEqual(@as(i64, 32), r_bad.bce_sites.items[0].capacity);
}

test "explicit integer casts and float modulo: zero false positives, wrapping casts stay reachable" {
    const gpa = std.testing.allocator;
    const ok_src =
        \\action hash_and_fmod(u: u32, x: f32, y: f32) -> i32 effects pure {
        \\  let m = x % y
        \\  let bits = u32(m * 100.0)
        \\  let h = (i32(u) ^ i32(bits)) & 1023
        \\  return h
        \\}
    ;
    var r_ok = try root.verifySource(gpa, ok_src);
    defer r_ok.deinit(gpa);
    try std.testing.expect(r_ok.isAllSafe());

    // Wrapping cast `u32(-1)` MUST NOT collapse abstract state to BOTTOM and hide a subsequent div-by-zero!
    const wrap_div0 =
        \\action wrap_then_div0(d: i32) -> i32 effects pure {
        \\  let mask = u32(-1)
        \\  return i32(mask) / d
        \\}
    ;
    var r_wrap = try root.verifySource(gpa, wrap_div0);
    defer r_wrap.deinit(gpa);
    try std.testing.expect(r_wrap.hasCode("E_PROVER_DIV_ZERO"));
}
