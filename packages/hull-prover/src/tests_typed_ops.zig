//! Prover tests for `hash_u32`, `rand_f32`, `wrapping_*`, and `u32` bitwise results.

const std = @import("std");
const root = @import("root.zig");

const HULL =
    \\hull Rng[16] {
    \\  bucket: [16]u8,
    \\  out: [16]f32,
    \\  signed: [16]i32,
    \\  state: [16]u32,
    \\}
    \\
;

fn expectCodes(comptime body: []const u8, codes: []const []const u8) !void {
    const gpa = std.testing.allocator;
    var rep = try root.verifySource(gpa, HULL ++ body);
    defer rep.deinit(gpa);
    errdefer for (rep.diagnostics.items) |d| std.debug.print("{s}: {s} ({s})\n", .{ d.code, d.message, d.counterexample });
    try std.testing.expectEqual(codes.len, rep.diagnostics.items.len);
    for (codes, rep.diagnostics.items) |want, got| try std.testing.expectEqualStrings(want, got.code);
}

test "u32 hash, wrapping, and bitwise chains give no overflow diagnostic" {
    try expectCodes(
        \\action step(r: mut Rng, i: u32, n: u32, d: i32) requires i < 16 and n < 32 effects pure {
        \\  let mut x = r.state[i]
        \\  x ^= x << 13
        \\  x ^= x >> 17
        \\  x ^= x << 5
        \\  x <<= n
        \\  r.state[i] = x
        \\  r.state[i] = hash_u32(x)
        \\  r.state[i] = (hash_u32(n) << 7) | (x & 127)
        \\  r.state[i] = wrapping_add(wrapping_mul(x, 747796405), u32(2891336453))
        \\  r.state[i] = wrapping_sub(u32(0), n)
        \\  r.signed[i] = wrapping_mul(d, wrapping_add(d, 1))
        \\  r.state[i] <<= 3
        \\}
    , &.{});
}

test "rand_f32 is in [0, 1] and bounds an index cast" {
    try expectCodes(
        \\action pick(r: mut Rng, seed: u32) effects pure {
        \\  let u = rand_f32(seed)
        \\  r.bucket[u32(u * 15.0)] = u8(rand_f32(seed) * 255.0)
        \\  r.out[u32(rand_f32(seed) * 15.0)] = rand_f32(seed)
        \\}
    , &.{});
}

test "negative: real overflow and out-of-bounds stay reported" {
    try expectCodes(
        \\action bad_add(r: mut Rng, i: u32) requires i < 16 effects pure {
        \\  r.state[i] = r.state[i] + 1
        \\}
    , &.{"E_PROVER_OVERFLOW"});
    try expectCodes(
        \\action bad_shl(r: mut Rng) effects pure {
        \\  let mut x = 2
        \\  x <<= 8
        \\  r.bucket[0] = x
        \\}
    , &.{"E_PROVER_OVERFLOW"});
    try expectCodes(
        \\action bad_narrow(r: mut Rng, a: u32) effects pure {
        \\  r.bucket[0] = wrapping_add(a, 1)
        \\}
    , &.{"E_PROVER_OVERFLOW"});
    try expectCodes(
        \\action bad_index(r: mut Rng, seed: u32) effects pure {
        \\  r.out[u32(rand_f32(seed) * 16.0)] = 1.0
        \\}
    , &.{"E_PROVER_OOB"});
}

test "modulo % const tightening: unsigned and non-negative modular arithmetic proves [0, K-1] cleanly" {
    const gpa = std.testing.allocator;
    const mod_src =
        \\hull ModTab[17] {
        \\  val: [17]u8
        \\  wide: [17]u32
        \\}
        \\action symexpr_poly(t: mut ModTab, a: u32, b: u32, c: u32) effects pure {
        \\  let p = (3 * a * a + 5 * b + 2 * c + 1) % 17
        \\  t.val[p] = p
        \\  let diff = (3 * a * a - 5 * b + 1) % 17
        \\  t.wide[diff] = diff
        \\  let mut acc: u32 = 10
        \\  for k in 0..8 {
        \\    acc = (acc - 1) % 17
        \\    t.val[acc] = acc
        \\  }
        \\}
    ;
    var rep = try root.verifySource(gpa, mod_src);
    defer rep.deinit(gpa);
    errdefer for (rep.diagnostics.items) |d| std.debug.print("{s}: {s} ({s})\n", .{ d.code, d.message, d.counterexample });
    try std.testing.expect(rep.isAllSafe());
    try std.testing.expectEqual(@as(u32, 3), rep.actions.items[0].bounds_checks_eliminated);

    // Negative: signed `i32` modulo can be negative -> MUST still catch E_PROVER_OOB / E_PROVER_OVERFLOW
    const bad_signed =
        \\hull ModTab[17] { val: [17]u8 }
        \\action bad_smod(t: mut ModTab, a: i32) effects pure {
        \\  let p = a % 17
        \\  t.val[p] = 1
        \\}
    ;
    var r_bad = try root.verifySource(gpa, bad_signed);
    defer r_bad.deinit(gpa);
    try std.testing.expect(r_bad.hasCode("E_PROVER_OOB"));

    // Negative: unsigned modulo by potentially-zero divisor MUST still catch E_PROVER_DIV_ZERO
    const bad_zero =
        \\action bad_uzero(a: u32, d: u32) -> u32 effects pure {
        \\  return a % d
        \\}
    ;
    var r_zero = try root.verifySource(gpa, bad_zero);
    defer r_zero.deinit(gpa);
    try std.testing.expect(r_zero.hasCode("E_PROVER_DIV_ZERO"));
}

test "prover-bounded for i in 0..n loops: accepts clamp/if/min/requires/len bounds, rejects unbounded" {
    const gpa = std.testing.allocator;
    const ok_src =
        \\hull Cfg[1] { count: u32 }
        \\hull Arr[1024] { x: [1024]f32 }
        \\action clamped_loop(c: Cfg, a: mut Arr, raw: u32) effects pure {
        \\  let n = clamp(i32(raw), 0, 1024)
        \\  for i in 0..n {
        \\    a.x[i] = f32(i)
        \\  }
        \\  let m = clamp(i32(c.count), 0, 1024)
        \\  for j in 0..m {
        \\    a.x[j] += 1.0
        \\  }
        \\}
        \\action guarded_loop(a: mut Arr, n: u32) effects pure {
        \\  if n <= 1024 {
        \\    for i in 0..n {
        \\      a.x[i] = 2.0
        \\    }
        \\  }
        \\  for k in 0..min(n, 1024) {
        \\    a.x[k] = 3.0
        \\  }
        \\}
        \\action requires_loop(a: mut Arr, n: i32) requires n <= 1024 effects pure {
        \\  for i in 0..n {
        \\    a.x[i] = 4.0
        \\  }
        \\}
    ;
    var rep = try root.verifySource(gpa, ok_src);
    defer rep.deinit(gpa);
    errdefer for (rep.diagnostics.items) |d| std.debug.print("{s}: {s} ({s})\n", .{ d.code, d.message, d.counterexample });
    try std.testing.expect(rep.isAllSafe());

    // Negative: unbounded `for i in 0..n` MUST be rejected with E_PROVER_UNBOUNDED_LOOP + clamp hint
    const bad_loops = [_][]const u8{
        "action u1(n: u32) -> i32 effects pure { let mut s = 0\n for i in 0..n { s += 1 }\n return s }",
        "action u2(n: i32) -> i32 effects pure { let mut s = 0\n for i in 0..n { s += 1 }\n return s }",
        "action u3(n: i64) -> i64 effects pure { let mut s = 0\n for i in 0..n { s += 1 }\n return s }",
    };
    for (bad_loops) |src| {
        var r = try root.verifySource(gpa, src);
        defer r.deinit(gpa);
        try std.testing.expect(r.hasCode("E_PROVER_UNBOUNDED_LOOP"));
        try std.testing.expect(std.mem.indexOf(u8, r.diagnostics.items[0].tip, "clamp(n, 0, MAX)") != null);
    }
}

test "f32_to_f16 returns [0, 65535] and bitcast_u32 returns u32 range without false overflow" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Halfs[16] {
        \\  h16: [16]u16
        \\  bits: [16]u32
        \\  out: [16]f32
        \\}
        \\action pack(t: mut Halfs, x: f32) effects pure {
        \\  for i in 0..16 {
        \\    let h = f32_to_f16(x)
        \\    t.h16[i] = h
        \\    t.bits[i] = bitcast_u32(f16_to_f32(h))
        \\    t.out[i] = tanh(log(exp2(log2(max(x, 1.0)))))
        \\  }
        \\}
    ;
    var rep = try root.verifySource(gpa, src);
    defer rep.deinit(gpa);
    errdefer for (rep.diagnostics.items) |d| std.debug.print("{s}: {s} ({s})\n", .{ d.code, d.message, d.counterexample });
    try std.testing.expect(rep.isAllSafe());
}

test "soundness: wrapped unsigned modulo divisor/dividend and mutable i32 reassignment must fail closed" {
    const gpa = std.testing.allocator;
    const unsafe_cases = [_][]const u8{
        // P0 #1a: wrapped unsigned divisor u32(0) - 1 -> 4294967295; 3 % 4294967295 = 3 OOB on Buf[2]
        \\hull Buf[2] { val: [2]u32 }
        \\pub action wrap_div1(a: u32) -> u32 {
        \\  return Buf.val[a % (u32(0) - 1)]
        \\}
        ,
        // P0 #1b: wrapped unsigned divisor u32(1) - 2 -> 4294967295
        \\hull Buf[2] { val: [2]u32 }
        \\pub action wrap_div2(a: u32) -> u32 {
        \\  return Buf.val[a % (u32(1) - 2)]
        \\}
        ,
        // P0 #1c: wrapped unsigned dividend (u32(4294967295) + 3) -> 2; 2 % 3 = 2 OOB on Buf[2]
        \\hull Buf[2] { val: [2]u32 }
        \\pub action wrap_num() -> u32 {
        \\  return Buf.val[(u32(4294967295) + 3) % 3]
        \\}
        ,
        // P0 #2a: mutable untyped i32 literal reassigned from u32 keeps i32 signedness in Wasm
        \\hull Buf[2] { val: [2]u32 }
        \\pub action retype_lit(a: u32) -> u32 {
        \\  let mut x = 0
        \\  x = a
        \\  return Buf.val[(x - 1) % 2]
        \\}
        ,
        // P0 #2b: mutable i32(0) reassigned from u32 keeps i32 signedness in Wasm
        \\hull Buf[2] { val: [2]u32 }
        \\pub action retype_i32(a: u32) -> u32 {
        \\  let mut x = i32(0)
        \\  x = a
        \\  return Buf.val[(x - 1) % 2]
        \\}
        ,
        // P0 #2c: mutable i32 local reassigned from high-bit u32 wraps negative -> x % 2 can be -1
        \\hull Buf[2] { val: [2]u32 }
        \\pub action retype_highbit(a: u32) -> u32 {
        \\  let mut x = 0
        \\  x = a
        \\  return Buf.val[x % 2]
        \\}
        ,
    };
    for (unsafe_cases) |src| {
        var r = try root.verifySource(gpa, src);
        defer r.deinit(gpa);
        try std.testing.expect(!r.isAllSafe());
        try std.testing.expect(r.hasCode("E_PROVER_OOB"));
    }

    // Valid unsigned counterparts MUST pass prover verification cleanly
    const safe_src =
        \\hull Buf[2] { val: [2]u32 }
        \\pub action ok_sub_mod(a: u32) -> u32 {
        \\  return Buf.val[(a - 4) % 2]
        \\}
        \\pub action ok_u32_mut(a: u32) -> u32 {
        \\  let mut x = u32(0)
        \\  x = a
        \\  return Buf.val[(x - 1) % 2]
        \\}
    ;
    var ok_rep = try root.verifySource(gpa, safe_src);
    defer ok_rep.deinit(gpa);
    errdefer for (ok_rep.diagnostics.items) |d| std.debug.print("{s}: {s} ({s})\n", .{ d.code, d.message, d.counterexample });
    try std.testing.expect(ok_rep.isAllSafe());
}

test "Vec3u component reads seed non-negative u32 bounds and direct gid.x refinement" {
    const gpa = std.testing.allocator;
    const safe_src =
        \\gpu hull Out[4096] { val: [4096]f32 }
        \\@compute(16, 16, 1)
        \\fn vec3u_bounds(
        \\  @builtin(global_invocation_id) gid: Vec3u,
        \\  @builtin(local_invocation_id) lid3: Vec3u,
        \\  @builtin(workgroup_id) wid3: Vec3u,
        \\  out: mut Out,
        \\) {
        \\  let gx: u32 = gid.x
        \\  let gy: u32 = gid.y
        \\  let gz: u32 = wid3.z
        \\  let v = Vec3u(1u, 2u, 3u)
        \\  let vx = v.x
        \\  if gx < 64u and gy < 64u {
        \\    out.val[gy * 64u + gx] = f32(lid3.x + lid3.y + gz)
        \\  }
        \\  if gid.x < 4096u {
        \\    out.val[gid.x] = f32(vx)
        \\  }
        \\  if vx < 4096u {
        \\    out.val[vx] = 1.0
        \\  }
        \\}
    ;
    var ok_rep = try root.verifySource(gpa, safe_src);
    defer ok_rep.deinit(gpa);
    errdefer for (ok_rep.diagnostics.items) |d| std.debug.print("vec3u_ok: {s}: {s} ({s})\n", .{ d.code, d.message, d.counterexample });
    try std.testing.expect(ok_rep.isAllSafe());

    // Negative oracles: unguarded, off-by-one, shadowed, wrapping, or OOB bracket Vec3u accesses must fail closed
    for ([_][]const u8{
        "gpu hull Out[64] { val: [64]f32 }\n@compute(64) fn bad1(@builtin(global_invocation_id) gid: Vec3u, out: mut Out) {\n  if gid.x <= 64u { out.val[gid.x] = 1.0 }\n}\n",
        "gpu hull Out[16] { val: [16]f32 }\n@compute(32, 1, 1) fn bad2(@builtin(local_invocation_id) lid3: Vec3u, out: mut Out) {\n  out.val[lid3.x] = 1.0\n}\n",
        // Shadowed Vec3u param must NOT inherit outer param's [0, 7] bounds
        "gpu hull Out[8] { val: [8]u32 }\n@compute(8) fn bad_shadow(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) {\n  if lid.x < 8u {\n    let lid = Vec3u(42u, 0u, 0u)\n    let _x = out.val[lid.x]\n  }\n}\n",
        // Unsigned wraparound in condition must NOT mark reachable OOB branch dead
        "gpu hull Out[8] { val: [8]u32 }\n@compute(8) fn bad_wrap(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) {\n  if lid.x + 0xffffffffu < 8u {\n    let _x = out.val[lid.x + 8u]\n  }\n}\n",
        // Vec3u bracket OOB (`lid[3]` and `lid[lid.x]` where lid.x in [0, 7])
        "gpu hull Out[8] { val: [8]u32 }\n@compute(8) fn bad_br1(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) {\n  let _x = lid[3]\n}\n",
        "gpu hull Out[8] { val: [8]u32 }\n@compute(8) fn bad_br2(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) {\n  let _x = lid[lid.x]\n}\n",
        // Guarded shadowed Vec3u must NOT back-propagate onto outer param component
        "gpu hull Out[8] { val: [8]u32 }\n@compute(8) fn bad_shadow_guard(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) {\n  if lid.x < 8u {\n    let lid = Vec3u(42u, 0u, 0u)\n    if lid.x >= 8u { let _x = out.val[lid.x] }\n  }\n}\n",
        // Wrapped arithmetic inside min() must NOT mark reachable OOB branch unreachable
        "gpu hull Out[8] { val: [8]u32 }\n@compute(8) fn bad_min_wrap(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) {\n  if min(lid.x + 0xffffffffu, 15u) < 8u { let _x = out.val[lid.x + 8u] }\n}\n",
        // Vec3u preserved across select(), inline if, min(), add, swizzle, and direct postfix index
        "gpu hull Out[8] { val: [8]u32 }\n@compute(8) fn bad_sel_v3u(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) {\n  let v = select(lid, lid, lid.x == 1u)\n  let _x = v[lid.x]\n}\n",
        "gpu hull Out[8] { val: [8]u32 }\n@compute(8) fn bad_if_v3u(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) {\n  let v = if lid.x == 1u { lid } else { lid }\n  let _x = v[lid.x]\n}\n",
        "gpu hull Out[8] { val: [8]u32 }\n@compute(8) fn bad_sel_direct(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) {\n  let _x = select(lid, lid, lid.x == 1u)[lid.x]\n  let _y = select(lid, lid, (lid.x == 1u))[lid.x]\n  let _z = select(lid, lid, lid.x == out.val[9u])[0u]\n  let _w = min(if lid.x == 1u { out.val[9u] } else { 0u }, 1u)\n  let _q = select(0u, 1u, lid.x == if lid.x == 1u { out.val[10u] } else { 0u })\n  let _r = select(0u, 1u, lid.x == (lid)[lid.x])\n}\n",
        "gpu hull Out[8] { val: [8]u32 }\n@compute(8) fn bad_v3u_ops(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) {\n  let _a = min(lid, lid)[lid.x]\n  let _b = (lid + lid)[lid.x]\n  let _c = lid.xyz[lid.x]\n}\n",
    }) |bad| {
        var r = try root.verifySource(gpa, bad);
        defer r.deinit(gpa);
        try std.testing.expect(!r.isAllSafe());
        try std.testing.expect(r.hasCode("E_PROVER_OOB"));
    }

    // Valid Vec3u constant bracket indexing preserves exact workgroup bound (`lid[0]` in [0, 7])
    const br_ok =
        \\gpu hull Out[8] { val: [8]u32 }
        \\@compute(8) fn ok_br(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) {
        \\  let _x = out.val[lid[0]]
        \\}
    ;
    var br_rep = try root.verifySource(gpa, br_ok);
    defer br_rep.deinit(gpa);
    try std.testing.expect(br_rep.isAllSafe());

    // Vec3u division by possibly-zero scalar still emits E_PROVER_DIV_ZERO
    const div_bad = "gpu hull Out[8] { val: [8]u32 }\n@compute(8) fn bad_v3u_div(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) { let _v = lid / lid.x }\n";
    var div_rep = try root.verifySource(gpa, div_bad);
    defer div_rep.deinit(gpa);
    try std.testing.expect(div_rep.hasCode("E_PROVER_DIV_ZERO"));
}

test "contextual identifier `op` preserves bounds across compound range guard, shift, and linear combo" {
    const gpa = std.testing.allocator;
    const safe_src =
        \\@workgroup hull Wg[128] { do_v: [128]Vec4 }
        \\@compute(128)
        \\fn wg_range_shift(@builtin(local_invocation_index) lid: u32, wg: mut Wg) {
        \\  if lid >= 64u and lid < 72u {
        \\    let oi = lid - 64u
        \\    let op = oi >> 1u
        \\    let ob = oi & 1u
        \\    for b in 0..32 {
        \\      let do_idx = u32(b) * 4u + op
        \\      wg.do_v[do_idx][ob] = f32(ob)
        \\    }
        \\  }
        \\}
    ;
    var ok_rep = try root.verifySource(gpa, safe_src);
    defer ok_rep.deinit(gpa);
    errdefer for (ok_rep.diagnostics.items) |d| std.debug.print("ctx_ok: {s}: {s} ({s})\n", .{ d.code, d.message, d.counterexample });
    try std.testing.expect(ok_rep.isAllSafe());

    // Negative oracle: `lid < 73u` -> `op` reaches 4 -> `31 * 4 + 4 = 128` OOB on Wg[128]
    const bad_src =
        \\@workgroup hull Wg[128] { do_v: [128]Vec4 }
        \\@compute(128)
        \\fn wg_range_oob(@builtin(local_invocation_index) lid: u32, wg: mut Wg) {
        \\  if lid >= 64u and lid < 73u {
        \\    let oi = lid - 64u
        \\    let op = oi >> 1u
        \\    let ob = oi & 1u
        \\    for b in 0..32 {
        \\      let do_idx = u32(b) * 4u + op
        \\      wg.do_v[do_idx][ob] = f32(ob)
        \\    }
        \\  }
        \\}
    ;
    var bad_rep = try root.verifySource(gpa, bad_src);
    defer bad_rep.deinit(gpa);
    try std.testing.expect(!bad_rep.isAllSafe());
    try std.testing.expect(bad_rep.hasCode("E_PROVER_OOB"));
}

test "boolean if arms check OOB and short-circuit call args refine RHS" {
    const gpa = std.testing.allocator;
    const oob_src =
        \\gpu hull Out[8] { val: u32 }
        \\@compute(8)
        \\fn bool_if_oob(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) {
        \\  out.val[lid.x] = select(0u, 1u, if lid.x == 1u { lid.x == out.val[9u] } else { false })
        \\}
        \\@compute(8)
        \\fn nested_if_cond_oob(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) {
        \\  out.val[lid.x] = select(0u, 1u, if if lid.x == 1u { true } else { false } { lid.x == out.val[9u] } else { false })
        \\}
        \\@compute(8)
        \\fn negated_if_cmp_oob(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) {
        \\  out.val[lid.x] = select(0u, 1u, (if lid.x < 3u { true } else { false } == false) and (lid)[lid.x] == 0u)
        \\}
    ;
    var oob_rep = try root.verifySource(gpa, oob_src);
    defer oob_rep.deinit(gpa);
    try std.testing.expect(!oob_rep.isAllSafe());
    var oob_count: usize = 0;
    for (oob_rep.diagnostics.items) |d| if (std.mem.eql(u8, d.code, "E_PROVER_OOB")) { oob_count += 1; };
    try std.testing.expectEqual(@as(usize, 3), oob_count);

    const safe_src =
        \\gpu hull Out[8] { val: u32 }
        \\@compute(8)
        \\fn short_circuit_arg(@builtin(local_invocation_id) lid: Vec3u, out: mut Out) {
        \\  let a = select(0u, 1u, (lid.x < 3u and (lid)[lid.x] == 0u))
        \\  let b = select(0u, 1u, false and (lid)[lid.x] == 0u)
        \\  let c = select(0u, 1u, true or (lid)[lid.x] == 0u)
        \\  let d = select(0u, 1u, (if lid.x < 3u { true } else { false }) and (lid)[lid.x] == 0u)
        \\  out.val[lid.x] = a + b + c + d
        \\}
    ;
    var safe_rep = try root.verifySource(gpa, safe_src);
    defer safe_rep.deinit(gpa);
    errdefer for (safe_rep.diagnostics.items) |d| std.debug.print("sc_ok: {s}: {s} ({s})\n", .{ d.code, d.message, d.counterexample });
    try std.testing.expect(safe_rep.isAllSafe());
}
