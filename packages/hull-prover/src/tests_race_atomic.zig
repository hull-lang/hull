//! Positive and negative unit tests for `atomic_add` unique-slot compaction,
//! loop-carried/control-dependent indices, `as` casts, bitwise OR, and inline `if` in `race_check.zig`.

const std = @import("std");
const root = @import("root.zig");

test "race_check atomic: allows single-counter, base+slot, multi-batch compaction, scaled loop, and uniform inline if" {
    const gpa = std.testing.allocator;
    const safe_kernels = [_][]const u8{
        // 1. Single-counter `atomic_add(..., u32(1))` compaction (cull.hull Pass 2A)
        \\hull CullVisible[64] { indices: [64]u32 }
        \\hull CullIndirect[8] { args: [8]u32 }
        \\@compute(64)
        \\fn cull_single(i: u32, vis: mut CullVisible, indirect: mut CullIndirect) {
        \\  let slot = atomic_add(indirect.args[1], u32(1))
        \\  if slot < 64 { vis.indices[slot] = i }
        \\}
        ,
        // 2. Single-counter `atomic_add(..., 1u)` with invariant base offset (`base + slot` & `slot + base`)
        \\uniform hull Cfg[1] { base: u32 }
        \\hull CullVisible[128] { indices: [128]u32 }
        \\hull CullIndirect[8] { args: [8]u32 }
        \\@compute(64)
        \\fn cull_with_base(i: u32, u: Cfg, vis: mut CullVisible, indirect: mut CullIndirect) {
        \\  let slot = atomic_add(indirect.args[0], 1u)
        \\  let out_a = u.base + slot
        \\  let out_b = slot + 16u
        \\  if out_a < 128 { vis.indices[out_a] = i }
        \\  if out_b < 128 { vis.indices[out_b] = i }
        \\}
        ,
        // 3. Multi-batch keyed `atomic_add` compaction (`batch * stride + local_slot`, cull.hull Pass 2B)
        \\uniform hull CullUniforms[1] { stride: u32 }
        \\hull CullItems[64] { packed: [64]u32 }
        \\hull CullVisible[256] { indices: [256]u32 }
        \\hull CullIndirect[40] { args: [40]u32 }
        \\@compute(64)
        \\fn cull_batches(i: u32, u: CullUniforms, items: CullItems, vis: mut CullVisible, indirect: mut CullIndirect) {
        \\  if i >= 64 { return }
        \\  let m = items.packed[i]
        \\  let batch = m & u32(7)
        \\  let stride = max(u.stride, u32(1))
        \\  let local_slot = atomic_add(indirect.args[batch * u32(5) + u32(1)], u32(1))
        \\  if local_slot < stride {
        \\    let out_idx = batch * stride + local_slot
        \\    if out_idx < 256 { vis.indices[out_idx] = m >> u32(5) }
        \\  }
        \\}
        ,
        // 4. 2D compute kernel writing through a globally unique `atomic_add` slot
        \\hull Out[256] { val: [256]u32 }
        \\hull Counter[1] { n: u32 }
        \\@compute(8, 8)
        \\fn compact_2d(x: u32, y: u32, o: mut Out, c: mut Counter) {
        \\  let slot = atomic_add(c.n, 1u)
        \\  if slot < 256 { o.val[slot] = wrapping_add(x, y) }
        \\}
        ,
        // 5. Scaled unique slot + loop index `slot * 4u + j`
        \\hull Out[256] { val: [256]u32 }
        \\hull Ind[4] { args: [4]u32 }
        \\@compute(64)
        \\fn atomic_scaled_loop(i: u32, o: mut Out, ind: mut Ind) {
        \\  let slot = atomic_add(ind.args[0], 1u)
        \\  for j in 0..4 {
        \\    let idx = slot * 4u + j
        \\    if idx < 256 { o.val[idx] = i }
        \\  }
        \\}
        ,
        // 6. Unrelated `if` does not erase `scaled_key` on `base = batch * 32u`
        \\hull Items[64] { packed: [64]u32 }
        \\hull Out[256] { val: [256]u32 }
        \\hull Ind[40] { args: [40]u32 }
        \\@compute(64)
        \\fn atomic_batch_unrelated_if(i: u32, items: Items, o: mut Out, ind: mut Ind) {
        \\  if i >= 64 { return }
        \\  let batch = items.packed[i] & u32(7)
        \\  let base = batch * 32u
        \\  let slot = atomic_add(ind.args[batch * 5u + 1u], 1u)
        \\  let mut tint = 0u
        \\  if i > 5u { tint = 1u }
        \\  let idx = base + slot
        \\  if idx < 256 { o.val[idx] = tint }
        \\}
        ,
        // 7. Inline `if` with uniform condition in `let` parses through `else { ... }`
        \\uniform hull Cfg[1] { flag: u32 }
        \\hull Out[128] { val: [128]u32 }
        \\@compute(64)
        \\fn uniform_if_expr_let(i: u32, u: Cfg, o: mut Out) {
        \\  let slot = if u.flag > 0u { i } else { i + 64u }
        \\  if slot < 128 { o.val[slot] = i }
        \\}
        ,
        // 8. Power-of-two / left-shift keyed pair with `|` and `^`
        \\hull Out[256] { val: [256]u32 }
        \\hull Ind[40] { args: [40]u32 }
        \\@compute(64)
        \\fn atomic_pow2_or_xor(i: u32, o: mut Out, ind: mut Ind) {
        \\  let batch = i & 7u
        \\  let slot = atomic_add(ind.args[batch * 5u + 1u], 1u)
        \\  let idx_a = (batch << 5u) | slot
        \\  let idx_b = (batch * 32u) ^ slot
        \\  if idx_a < 256 { o.val[idx_a] = i }
        \\  if idx_b < 256 { o.val[idx_b] = i }
        \\}
        ,
        // 9. Trailing commas in multi-line `atomic_add` and preserving casts (`u32(i,)`)
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[4] { args: [4]u32 }
        \\@compute(64)
        \\fn atomic_trailing_comma(i: u32, o: mut Out, ind: mut Ind) {
        \\  let slot = atomic_add(
        \\    ind.args[0],
        \\    u32(1,), // trailing comma + comment
        \\  )
        \\  let idx = u32(i,)
        \\  if slot < 64 { o.val[slot] = idx }
        \\}
        ,
    };
    for (safe_kernels, 0..) |src, idx| {
        var rep = try root.verifySource(gpa, src);
        defer rep.deinit(gpa);
        errdefer for (rep.diagnostics.items) |d| std.debug.print("atomic_safe[{d}] {s}: {s} ({s})\n", .{ idx, d.code, d.message, d.counterexample });
        try std.testing.expect(!rep.hasCode("W_PROVER_COMPUTE_RACE"));
        try std.testing.expect(rep.isAllSafe());
    }
}

test "race_check atomic: warns on zero-step, masked, ORed, unkeyed/stale-key, loop-carried, `as`, call, and branch races" {
    const gpa = std.testing.allocator;
    const racy_kernels = [_][]const u8{
        // 1. `atomic_add` with zero step
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[4] { args: [4]u32 }
        \\@compute(64)
        \\fn atomic_zero_step(i: u32, o: mut Out, ind: mut Ind) {
        \\  let slot = atomic_add(ind.args[0], 0u)
        \\  if slot < 64 { o.val[slot] = i }
        \\}
        ,
        // 2. `atomic_add` slot masked by `&`
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[4] { args: [4]u32 }
        \\@compute(64)
        \\fn atomic_masked_slot(i: u32, o: mut Out, ind: mut Ind) {
        \\  let slot = atomic_add(ind.args[0], 1u)
        \\  o.val[slot & 7u] = i
        \\}
        ,
        // 3. `atomic_add` slot ORed with nonzero (`slot | 1u` maps 0 and 1 to 1)
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[4] { args: [4]u32 }
        \\@compute(64)
        \\fn atomic_or_slot(i: u32, o: mut Out, ind: mut Ind) {
        \\  let slot = atomic_add(ind.args[0], 1u)
        \\  let idx = slot | 1u
        \\  if idx < 64 { o.val[idx] = i }
        \\}
        ,
        // 4. `atomic_add` slot compound-ORed (`slot |= 1u`)
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[4] { args: [4]u32 }
        \\@compute(64)
        \\fn atomic_or_assign_slot(i: u32, o: mut Out, ind: mut Ind) {
        \\  let mut slot = atomic_add(ind.args[0], 1u)
        \\  slot |= 1u
        \\  if slot < 64 { o.val[slot] = i }
        \\}
        ,
        // 5. Per-batch `atomic_add` slot written without batch offset
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[40] { args: [40]u32 }
        \\@compute(64)
        \\fn atomic_per_batch_no_offset(i: u32, o: mut Out, ind: mut Ind) {
        \\  let batch = i & 7u
        \\  let slot = atomic_add(ind.args[batch * 5u + 1u], 1u)
        \\  if slot < 64 { o.val[slot] = i }
        \\}
        ,
        // 6. Per-batch `atomic_add` slot with unscaled `batch + slot`
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[40] { args: [40]u32 }
        \\@compute(64)
        \\fn atomic_per_batch_unscaled(i: u32, o: mut Out, ind: mut Ind) {
        \\  let batch = i & 7u
        \\  let slot = atomic_add(ind.args[batch * 5u + 1u], 1u)
        \\  let idx = batch + slot
        \\  if idx < 64 { o.val[idx] = i }
        \\}
        ,
        // 7. Per-batch `atomic_add` paired with wrong key variable
        \\hull Out[256] { val: [256]u32 }
        \\hull Ind[40] { args: [40]u32 }
        \\@compute(64)
        \\fn atomic_wrong_key(i: u32, o: mut Out, ind: mut Ind) {
        \\  let batch = i & 7u
        \\  let other = (i >> 3u) & 7u
        \\  let slot = atomic_add(ind.args[batch * 5u + 1u], 1u)
        \\  let idx = other * 32u + slot
        \\  if idx < 256 { o.val[idx] = i }
        \\}
        ,
        // 8. Sum of two unique slots
        \\hull Out[128] { val: [128]u32 }
        \\hull Ind[4] { args: [4]u32 }
        \\@compute(64)
        \\fn atomic_sum_two_slots(i: u32, o: mut Out, ind: mut Ind) {
        \\  let s1 = atomic_add(ind.args[0], 1u)
        \\  let s2 = atomic_add(ind.args[1], 1u)
        \\  let idx = s1 + s2
        \\  if idx < 128 { o.val[idx] = i }
        \\}
        ,
        // 9. Key variable mutated after `atomic_add` (both unconditional and under uniform `if`)
        \\uniform hull Cfg[1] { flag: u32 }
        \\hull Out[256] { val: [256]u32 }
        \\hull Ind[40] { args: [40]u32 }
        \\@compute(64)
        \\fn atomic_uniform_if_mutated_key(i: u32, u: Cfg, o: mut Out, ind: mut Ind) {
        \\  let mut batch = i & 7u
        \\  let slot = atomic_add(ind.args[batch * 5u + 1u], 1u)
        \\  if u.flag > 0u { batch = 0u }
        \\  let idx = batch * 32u + slot
        \\  if idx < 256 { o.val[idx] = i }
        \\}
        ,
        // 10. Conditionally allocated `atomic_add` slot
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[4] { args: [4]u32 }
        \\@compute(64)
        \\fn atomic_cond_slot(i: u32, o: mut Out, ind: mut Ind) {
        \\  let mut slot = 0u
        \\  if i > 10 { slot = atomic_add(ind.args[0], 1u) }
        \\  if slot < 64 { o.val[slot] = i }
        \\}
        ,
        // 11. Counter picked by lane-dependent `if` expression
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[4] { args: [4]u32 }
        \\@compute(64)
        \\fn atomic_if_expr_counter(i: u32, o: mut Out, ind: mut Ind) {
        \\  let bucket = if i > 5u { 1u } else { 0u }
        \\  let slot = atomic_add(ind.args[bucket], 1u)
        \\  if slot < 64 { o.val[slot] = i }
        \\}
        ,
        // 12. Counter picked by lane-dependent `if` statement
        \\hull Keys[64] { k: [64]u32 }
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[4] { args: [4]u32 }
        \\@compute(64)
        \\fn atomic_if_stmt_counter(i: u32, keys: Keys, o: mut Out, ind: mut Ind) {
        \\  if i >= 64 { return }
        \\  let mut bucket = 0u
        \\  if keys.k[i] > 5u { bucket = 1u }
        \\  let slot = atomic_add(ind.args[bucket], 1u)
        \\  if slot < 64 { o.val[slot] = i }
        \\}
        ,
        // 13. Loop-selected counter in `for`
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn atomic_for_counter(i: u32, o: mut Out, ind: mut Ind) {
        \\  for j in 0..4 {
        \\    let slot = atomic_add(ind.args[j], 1u)
        \\    if slot < 64 { o.val[slot] = i }
        \\  }
        \\}
        ,
        // 14. Loop-carried counter in `while` (`j += 1u`)
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn atomic_while_counter(i: u32, o: mut Out, ind: mut Ind) {
        \\  let mut j = 0u
        \\  while j < 4u {
        \\    let slot = atomic_add(ind.args[j], 1u)
        \\    if slot < 64 { o.val[slot] = i }
        \\    j += 1u
        \\  }
        \\}
        ,
        // 15. Loop-carried manual counter in `for` (`n += 1u`)
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn atomic_for_manual_counter(i: u32, o: mut Out, ind: mut Ind) {
        \\  let mut n = 0u
        \\  for k in 0..4 {
        \\    if n < 8u {
        \\      let slot = atomic_add(ind.args[n], 1u)
        \\      if slot < 64 { o.val[slot] = i }
        \\    }
        \\    n += 1u
        \\  }
        \\}
        ,
        // 16. Loop-carried `slot += 1u` hits other lanes' slots
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[4] { args: [4]u32 }
        \\@compute(64)
        \\fn atomic_loop_slot_inc(i: u32, o: mut Out, ind: mut Ind) {
        \\  let mut slot = atomic_add(ind.args[0], 1u)
        \\  for k in 0..4 {
        \\    if slot < 64 { o.val[slot] = i }
        \\    slot += 1u
        \\  }
        \\}
        ,
        // 17. Unscaled unique slot + loop var (`slot + j`)
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[4] { args: [4]u32 }
        \\@compute(64)
        \\fn atomic_unscaled_loop(i: u32, o: mut Out, ind: mut Ind) {
        \\  let slot = atomic_add(ind.args[0], 1u)
        \\  for j in 0..4 {
        \\    let idx = slot + j
        \\    if idx < 64 { o.val[idx] = i }
        \\  }
        \\}
        ,
        // 18. Counter indexed via `as u32` cast (`batch as u32`)
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn atomic_as_cast_counter(i: u32, o: mut Out, ind: mut Ind) {
        \\  let batch = i & 7u
        \\  let slot = atomic_add(ind.args[batch as u32], 1u)
        \\  if slot < 64 { o.val[slot] = i }
        \\}
        ,
        // 19. Counter indexed via call on loop var (`wrapping_add(u32(j), 1u)`)
        \\hull Out[64] { val: [64]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn atomic_call_loop_counter(i: u32, o: mut Out, ind: mut Ind) {
        \\  for j in 0..4 {
        \\    let b = wrapping_add(u32(j), 1u)
        \\    if b < 8 {
        \\      let slot = atomic_add(ind.args[b], 1u)
        \\      if slot < 64 { o.val[slot] = i }
        \\    }
        \\  }
        \\}
        ,
        // 20. Branch-joined offset `off = i` vs `0u` collides (`6 + 6 == 12 + 0`)
        \\hull Keys[64] { k: [64]u32 }
        \\hull Out[128] { val: [128]u32 }
        \\@compute(64)
        \\fn branch_joined_offset(i: u32, keys: Keys, o: mut Out) {
        \\  if i >= 64 { return }
        \\  let mut off = 0u
        \\  if keys.k[i] > 5u { off = i }
        \\  let idx = i + off
        \\  if idx < 128 { o.val[idx] = i }
        \\}
        ,
        // 21. Invalidating `atomic_key` must mark slot `COLLAPSED`, never uniform (`i + slot` warns)
        \\hull Out[128] { val: [128]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn atomic_invalidated_key_add_gid(i: u32, o: mut Out, ind: mut Ind) {
        \\  let mut batch = i & 7u
        \\  let slot = atomic_add(ind.args[batch], 1u)
        \\  batch = 0u
        \\  let idx = i + slot
        \\  if idx < 128 { o.val[idx] = i }
        \\}
        ,
        // 22. Non-power-of-two stride with `|` or `^` (`(batch * 5u) | slot`, `(batch * 5u) ^ slot`)
        \\hull Out[256] { val: [256]u32 }
        \\hull Ind[40] { args: [40]u32 }
        \\@compute(64)
        \\fn atomic_nonpow2_or(i: u32, o: mut Out, ind: mut Ind) {
        \\  let batch = i & 7u
        \\  let slot = atomic_add(ind.args[batch * 5u + 1u], 1u)
        \\  let idx = (batch * 5u) | slot
        \\  if idx < 256 { o.val[idx] = i }
        \\}
        ,
        \\hull Out[256] { val: [256]u32 }
        \\hull Ind[40] { args: [40]u32 }
        \\@compute(64)
        \\fn atomic_nonpow2_xor(i: u32, o: mut Out, ind: mut Ind) {
        \\  let batch = i & 7u
        \\  let slot = atomic_add(ind.args[batch * 5u + 1u], 1u)
        \\  let idx = (batch * 5u) ^ slot
        \\  if idx < 256 { o.val[idx] = i }
        \\}
        ,
        // 23. Lane-varying accumulator in loop (`n = n + keys.k[i]`) must collapse `i * 4u + n`
        \\hull Keys[64] { k: [64]u32 }
        \\hull Out[256] { val: [256]u32 }
        \\@compute(64)
        \\fn loop_lane_accum(i: u32, keys: Keys, o: mut Out) {
        \\  if i >= 64 { return }
        \\  let mut n = 0u
        \\  for k in 0..4 { n = n + keys.k[i] }
        \\  let idx = i * 4u + n
        \\  if idx < 256 { o.val[idx] = i }
        \\}
        ,
        // 24. Zero-iteration loop leaves `idx = 0u` across all lanes
        \\uniform hull Cfg[1] { n: u32 }
        \\hull Out[64] { val: [64]u32 }
        \\@compute(64)
        \\fn zero_trip_loop_idx(i: u32, u: Cfg, o: mut Out) {
        \\  let mut idx = 0u
        \\  for k in 0..min(u.n, 64u) { idx = i }
        \\  if idx < 64 { o.val[idx] = i }
        \\}
        ,
        // 25. Trailing operator after inline `if` (`if u.flag > 0u { i } else { i } & 7u`)
        \\uniform hull Cfg[1] { flag: u32 }
        \\hull Out[64] { val: [64]u32 }
        \\@compute(64)
        \\fn inline_if_trailing_mask(i: u32, u: Cfg, o: mut Out) {
        \\  let idx = if u.flag > 0u { i } else { i } & 7u
        \\  if idx < 64 { o.val[idx] = i }
        \\}
        ,
    };
    for (racy_kernels, 0..) |src, idx| {
        var rep = try root.verifySource(gpa, src);
        defer rep.deinit(gpa);
        errdefer for (rep.diagnostics.items) |d| std.debug.print("atomic_racy[{d}] {s}: {s} ({s})\n", .{ idx, d.code, d.message, d.counterexample });
        try std.testing.expect(rep.isAllSafe());
        try std.testing.expect(rep.hasCode("W_PROVER_COMPUTE_RACE"));
        for (rep.diagnostics.items) |d| {
            if (std.mem.eql(u8, d.code, "W_PROVER_COMPUTE_RACE")) try std.testing.expect(d.isWarning());
        }
    }
}
