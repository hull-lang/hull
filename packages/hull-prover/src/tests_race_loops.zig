//! Regression tests for `race_check.zig` loop invariants, lexical block shadowing,
//! power-of-two offset OR, unconverged loop fail-closed, unscaled gid loop mutation, and non-uniform break.

const std = @import("std");
const root = @import("root.zig");

test "race_check loops & scopes: allows uniform while, post-loop uniform accum, and inner if shadowing" {
    const gpa = std.testing.allocator;
    const safe_kernels = [_][]const u8{
        // 1. Ordinary `while j < 4u` writing `i * 4u + j` (lane-uniform loop counter)
        \\hull Out[256] { val: [256]u32 }
        \\@compute(64)
        \\fn while_uniform_idx(i: u32, o: mut Out) {
        \\  let mut j = 0u
        \\  while j < 4u {
        \\    let idx = i * 4u + j
        \\    if idx < 256 { o.val[idx] = i }
        \\    j += 1u
        \\  }
        \\}
        ,
        // 2. Uniform accumulator after a uniform `for` loop (`i + n`)
        \\hull Out[128] { val: [128]u32 }
        \\@compute(64)
        \\fn post_loop_uniform_accum(i: u32, o: mut Out) {
        \\  let mut n = 0u
        \\  for k in 0..4 { n += 2u }
        \\  let idx = i + n
        \\  if idx < 128 { o.val[idx] = i }
        \\}
        ,
        // 3. Inner `if` lexical `let idx = 0u` does not collapse outer `idx = i`
        \\hull Out[64] { val: [64]u32 }
        \\@compute(64)
        \\fn if_lexical_shadow_outer_safe(i: u32, o: mut Out) {
        \\  let idx = i
        \\  if i > 5u {
        \\    let mut idx = 0u
        \\    idx = 1u
        \\  }
        \\  if idx < 64 { o.val[idx] = i }
        \\}
        ,
        // 4. Uniform `break` inside loop nested in outer `if i < 64u` stays safe
        \\hull Out[256] { val: [256]u32 }
        \\hull Cfg[1] { stop: [1]u32 }
        \\@compute(64)
        \\fn uniform_break_inside_lane_guard(i: u32, u: Cfg, o: mut Out) {
        \\  if i < 64u {
        \\    let mut j = 0u
        \\    while j < 4u {
        \\      if u.stop[0] > 0u { break }
        \\      let idx = i * 4u + j
        \\      if idx < 256 { o.val[idx] = i }
        \\      j += 1u
        \\    }
        \\  }
        \\}
        ,
        // 5. Uniform loop accumulators with loop iterator (`n += u32(k)`, `n = u32(k)`, `n += j`, `n += u.flag[k]`) and `min(u32(k), 2u)`
        \\hull Out[256] { val: [256]u32 }
        \\hull Cfg[8] { flag: [8]u32 }
        \\@compute(64)
        \\fn uniform_loop_var_accum(i: u32, u: Cfg, o: mut Out) {
        \\  let mut n1 = 0u
        \\  let mut n2 = 0u
        \\  let mut n3 = 0u
        \\  for k in 0..4 {
        \\    n1 += u32(k)
        \\    n2 = u32(k)
        \\    n3 += u.flag[k]
        \\    let m = min(u32(k), 2u)
        \\    let s_idx = i * 4u + m
        \\    if s_idx < 256 { o.val[s_idx] = i }
        \\  }
        \\  let mut j = 0u
        \\  let mut n4 = 0u
        \\  while j < 4u {
        \\    n4 += j
        \\    j += 1u
        \\  }
        \\  let idx = i + n1 + n2 + n3 + n4
        \\  if idx < 256 { o.val[idx] = i }
        \\}
        ,
    };
    for (safe_kernels, 0..) |src, idx| {
        var rep = try root.verifySource(gpa, src);
        defer rep.deinit(gpa);
        errdefer for (rep.diagnostics.items) |d| std.debug.print("loop_safe[{d}] {s}: {s} ({s})\n", .{ idx, d.code, d.message, d.counterexample });
        try std.testing.expect(!rep.hasCode("W_PROVER_COMPUTE_RACE"));
        try std.testing.expect(rep.isAllSafe());
    }
}

test "race_check loops & scopes: warns on pow2+offset OR, scoped key leaks/writes, keyed loop inc, unconverged loop, unscaled gid inc, nonuniform break/continue, lane for-start, and dynamic atomic step" {
    const gpa = std.testing.allocator;
    const racy_kernels = [_][]const u8{
        // 1. `(x * 32u + 1u) | slot` breaks pow2 low-bit alignment
        \\hull Out[256] { val: [256]u32 }
        \\hull Ind[64] { args: [64]u32 }
        \\@compute(8, 8)
        \\fn pow2_plus_offset_or(x: u32, y: u32, o: mut Out, ind: mut Ind) {
        \\  if x >= 8 { return }
        \\  let slot = atomic_add(ind.args[x], 1u)
        \\  let idx = (x * 32u + 1u) | slot
        \\  if idx < 256 { o.val[idx] = y }
        \\}
        ,
        // 2. `for j` iterator shadowing outer key `j` invalidates outer `slot` key inside loop
        \\hull Out[256] { val: [256]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn for_iter_shadows_atomic_key(i: u32, o: mut Out, ind: mut Ind) {
        \\  let j = i & 7u
        \\  let slot = atomic_add(ind.args[j], 1u)
        \\  for j in 0..4 {
        \\    let idx = u32(j) * 32u + slot
        \\    if idx < 256 { o.val[idx] = i }
        \\  }
        \\}
        ,
        // 3. Bare block `{ let idx = i }` does not leak to outer `idx = 0u`
        \\hull Out[64] { val: [64]u32 }
        \\@compute(64)
        \\fn bare_block_shadow_race(i: u32, o: mut Out) {
        \\  let idx = 0u
        \\  { let idx = i }
        \\  if idx < 64 { o.val[idx] = i }
        \\}
        ,
        // 4. 9-variable scaled copy chain exceeds 8-step cap -> fails closed with race warning
        \\hull Out[256] { val: [256]u32 }
        \\@compute(64)
        \\fn unconverged_copy_chain(i: u32, o: mut Out) {
        \\  let mut v0 = i * 4u
        \\  let mut v1 = i * 4u
        \\  let mut v2 = i * 4u
        \\  let mut v3 = i * 4u
        \\  let mut v4 = i * 4u
        \\  let mut v5 = i * 4u
        \\  let mut v6 = i * 4u
        \\  let mut v7 = i * 4u
        \\  let mut v8 = i * 4u
        \\  for k in 0..16 {
        \\    v0 = v1
        \\    v1 = v2
        \\    v2 = v3
        \\    v3 = v4
        \\    v4 = v5
        \\    v5 = v6
        \\    v6 = v7
        \\    v7 = v8
        \\    v8 = 0u
        \\  }
        \\  if v0 < 256 { o.val[v0] = i }
        \\}
        ,
        // 5. Unscaled gid mutated in loop (`idx += 1u`) overlaps adjacent lanes
        \\hull Out[128] { val: [128]u32 }
        \\@compute(64)
        \\fn unscaled_gid_loop_inc(i: u32, o: mut Out) {
        \\  let mut idx = i
        \\  for k in 0..4 {
        \\    if idx < 128 { o.val[idx] = i }
        \\    idx += 1u
        \\  }
        \\}
        ,
        // 6. Scaled `i * 4u` with lane-varying `break` inside loop -> fails closed
        \\hull Out[512] { val: [512]u32 }
        \\@compute(64)
        \\fn nonuniform_break_race(i: u32, o: mut Out) {
        \\  let mut idx = i * 4u
        \\  for k in 0..4 {
        \\    if i > 40u { break }
        \\    idx = i * 4u + 128u
        \\  }
        \\  if idx < 512 { o.val[idx] = i }
        \\}
        ,
        // 7. Inner block `atomic_key` escapes to pair with unrelated outer `k`
        \\hull Out[512] { val: [512]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn block_atomic_key_escape(i: u32, o: mut Out, ind: mut Ind) {
        \\  let k = i & 7u
        \\  let mut slot = 0u
        \\  {
        \\    let k = (i >> 3u) & 7u
        \\    slot = atomic_add(ind.args[k], 1u)
        \\  }
        \\  let idx = k * 64u + slot
        \\  if idx < 512 { o.val[idx] = i }
        \\}
        ,
        // 8. Outer `slot = 0u` inside block with shadowed `let k = 3u` is NOT reverted on exit
        \\hull Out[512] { val: [512]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn block_outer_slot_overwrite(i: u32, o: mut Out, ind: mut Ind) {
        \\  let k = i & 7u
        \\  let mut slot = atomic_add(ind.args[k], 1u)
        \\  {
        \\    let k = 3u
        \\    slot = 0u
        \\  }
        \\  let idx = k * 64u + slot
        \\  if idx < 512 { o.val[idx] = i }
        \\}
        ,
        // 9. Same outer `slot = 0u` inside uniform `if` with shadowed `let k = 3u`
        \\hull Out[512] { val: [512]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\hull Cfg[1] { flag: [1]u32 }
        \\@compute(64)
        \\fn uniform_if_outer_slot_overwrite(i: u32, u: Cfg, o: mut Out, ind: mut Ind) {
        \\  let k = i & 7u
        \\  let mut slot = atomic_add(ind.args[k], 1u)
        \\  if u.flag[0] > 0u {
        \\    let k = 3u
        \\    slot = 0u
        \\  }
        \\  let idx = k * 64u + slot
        \\  if idx < 512 { o.val[idx] = i }
        \\}
        ,
        // 10. Per-key `atomic_add` slot incremented in loop (`slot += 1u`) collides across lanes
        \\hull Out[512] { val: [512]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn keyed_slot_loop_inc(i: u32, o: mut Out, ind: mut Ind) {
        \\  let k = i & 7u
        \\  let mut slot = atomic_add(ind.args[k], 1u)
        \\  for j in 0..4 {
        \\    let idx = k * 64u + slot
        \\    if idx < 512 { o.val[idx] = i }
        \\    slot += 1u
        \\  }
        \\}
        ,
        // 11. Non-uniform `continue` inside loop diverges accumulator (`i + n`)
        \\hull Out[128] { val: [128]u32 }
        \\@compute(64)
        \\fn nonuniform_continue_accum(i: u32, o: mut Out) {
        \\  let mut n = 0u
        \\  for k in 0..4 {
        \\    if i > 5u { continue }
        \\    n += 1u
        \\  }
        \\  let idx = i + n
        \\  if idx < 128 { o.val[idx] = i }
        \\}
        ,
        // 12. Scaled `i * 4u` with non-uniform `continue` inside loop
        \\hull Out[512] { val: [512]u32 }
        \\@compute(64)
        \\fn nonuniform_continue_scaled(i: u32, o: mut Out) {
        \\  let mut idx = i * 4u
        \\  for k in 0..4 {
        \\    if i > 5u { continue }
        \\    idx = i * 4u + 128u
        \\  }
        \\  if idx < 512 { o.val[idx] = i }
        \\}
        ,
        // 13. Lane-varying `for` start (`for k in i..64`) varies trip count per lane
        \\hull Out[128] { val: [128]u32 }
        \\@compute(64)
        \\fn lane_varying_for_start(i: u32, o: mut Out) {
        \\  let mut n = 0u
        \\  for k in i..64 { n += 1u }
        \\  let idx = i + n
        \\  if idx < 128 { o.val[idx] = i }
        \\}
        ,
        // 14. `atomic_add` with non-literal step returns lane-varying value, not `INV` (`i + s` races)
        \\hull Out[128] { val: [128]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\hull Cfg[1] { n: [1]u32 }
        \\@compute(64)
        \\fn atomic_nonlit_step_add_gid(i: u32, u: Cfg, o: mut Out, ind: mut Ind) {
        \\  let s = atomic_add(ind.args[0], u.n[0])
        \\  let idx = i + s
        \\  if idx < 128 { o.val[idx] = i }
        \\}
        ,
    };
    for (racy_kernels, 0..) |src, idx| {
        var rep = try root.verifySource(gpa, src);
        defer rep.deinit(gpa);
        errdefer for (rep.diagnostics.items) |d| std.debug.print("loop_racy[{d}] {s}: {s} ({s})\n", .{ idx, d.code, d.message, d.counterexample });
        try std.testing.expect(rep.isAllSafe());
        try std.testing.expect(rep.hasCode("W_PROVER_COMPUTE_RACE"));
    }
}

test "lid-strided while loops prove race-free for exact WG_SIZE multiples while non-disjoint strides still warn" {
    const gpa = std.testing.allocator;
    const safe_kernels = [_][]const u8{
        // 1. Classic `p = lid; while p < N { buf.w[wid * 512 + p] = ...; p += 128u }`
        \\gpu hull Buf[2048] { w: [2048]f32 }
        \\@compute(128)
        \\fn lid_strided_add_eq(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: u32, b: mut Buf) {
        \\  if wid >= 4u { return }
        \\  let mut p: u32 = lid
        \\  while p < 512u {
        \\    b.w[wid * 512u + p] = f32(p)
        \\    p += 128u
        \\  }
        \\}
        ,
        // 2. Multiple of WG_SIZE (`p += 256u`) and `p = p + 128u`
        \\gpu hull Buf[2048] { w: [2048]f32 }
        \\@compute(128)
        \\fn lid_strided_2x(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: u32, b: mut Buf) {
        \\  if wid >= 4u { return }
        \\  let mut p: u32 = lid
        \\  while p < 512u {
        \\    b.w[wid * 512u + p] = f32(p)
        \\    p = p + 256u
        \\  }
        \\}
        ,
        // 3. 2D workgroup `@compute(8, 8, 1)` (`domain = 64`) strided by `64u`
        \\gpu hull Buf[1024] { w: [1024]f32 }
        \\@compute(8, 8, 1)
        \\fn lid_strided_2d(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: u32, b: mut Buf) {
        \\  if wid >= 4u { return }
        \\  let mut p: u32 = lid
        \\  while p < 256u {
        \\    b.w[wid * 256u + p] = f32(p)
        \\    p += 64u
        \\  }
        \\}
        ,
    };
    for (safe_kernels, 0..) |src, idx| {
        var rep = try root.verifySource(gpa, src);
        defer rep.deinit(gpa);
        errdefer for (rep.diagnostics.items) |d| std.debug.print("strided_safe[{d}] {s}: {s} ({s})\n", .{ idx, d.code, d.message, d.counterexample });
        try std.testing.expect(rep.isAllSafe());
        try std.testing.expect(!rep.hasCode("W_PROVER_COMPUTE_RACE"));
    }

    const racy_kernels = [_][]const u8{
        // 1. Half-workgroup stride (`p += 64u` in `@compute(128)`) collides lane 0 iter 1 with lane 64 iter 0!
        \\gpu hull Buf[2048] { w: [2048]f32 }
        \\@compute(128)
        \\fn strided_half_wg(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: u32, b: mut Buf) {
        \\  if wid >= 4u { return }
        \\  let mut p: u32 = lid
        \\  while p < 512u {
        \\    b.w[wid * 512u + p] = f32(p)
        \\    p += 64u
        \\  }
        \\}
        ,
        // 2. Unit stride (`p += 1u`) collides across lanes!
        \\gpu hull Buf[2048] { w: [2048]f32 }
        \\@compute(128)
        \\fn strided_unit(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: u32, b: mut Buf) {
        \\  if wid >= 4u { return }
        \\  let mut p: u32 = lid
        \\  while p < 512u {
        \\    b.w[wid * 512u + p] = f32(p)
        \\    p += 1u
        \\  }
        \\}
        ,
        // 3. Unbounded `gid` strided by `128u` collides across workgroups!
        \\gpu hull Buf[2048] { w: [2048]f32 }
        \\@compute(128)
        \\fn gid_strided_race(gid: u32, b: mut Buf) {
        \\  let mut p: u32 = gid
        \\  while p < 2048u {
        \\    b.w[p] = f32(p)
        \\    p += 128u
        \\  }
        \\}
        ,
        // 4. Missing `wid` axis (`b.w[p]` collides across workgroups!)
        \\gpu hull Buf[512] { w: [512]f32 }
        \\@compute(128)
        \\fn strided_missing_wid(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: u32, b: mut Buf) {
        \\  let mut p: u32 = lid
        \\  while p < 512u {
        \\    b.w[p] = f32(wid)
        \\    p += 128u
        \\  }
        \\}
        ,
        // 5. Non-pow2 workgroup (`@compute(96)`) with XOR-permuted `lid ^ 64u` collides mod 96!
        \\gpu hull Buf[1024] { w: [1024]f32 }
        \\@compute(96)
        \\fn strided_nonpow2_xor(@builtin(local_invocation_index) lid: u32, @builtin(workgroup_id) wid: u32, b: mut Buf) {
        \\  if wid >= 4u { return }
        \\  let mut p: u32 = lid ^ 64u
        \\  while p < 256u {
        \\    b.w[wid * 256u + p] = f32(p)
        \\    p += 96u
        \\  }
        \\}
        ,
    };
    for (racy_kernels, 0..) |src, idx| {
        var rep = try root.verifySource(gpa, src);
        defer rep.deinit(gpa);
        errdefer for (rep.diagnostics.items) |d| std.debug.print("strided_racy[{d}] {s}: {s} ({s})\n", .{ idx, d.code, d.message, d.counterexample });
        try std.testing.expect(rep.isAllSafe());
        try std.testing.expect(rep.hasCode("W_PROVER_COMPUTE_RACE"));
    }
}
