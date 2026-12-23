//! Regression tests for `race_check.zig` nested loops, loop-varying branches,
//! live `break`/`continue` state merging, saved-key invalidation, and `scope_stack` overflow.

const std = @import("std");
const root = @import("root.zig");

test "race_check scopes & jumps: warns on saved-key stale mutation, nested loop accum, loop-var branch, scaled->unscaled, and live break/continue" {
    const gpa = std.testing.allocator;
    const racy_kernels = [_][]const u8{
        // 1. Bare block shadows `slot` while mutating outer `k` -> saved `slot` key must invalidate
        \\hull Out[512] { val: [512]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn block_saved_slot_stale_key(i: u32, o: mut Out, ind: mut Ind) {
        \\  let mut k = i & 7u
        \\  let slot = atomic_add(ind.args[k], 1u)
        \\  {
        \\    let slot = 1u
        \\    k = (i >> 3u) & 7u
        \\  }
        \\  let idx = k * 64u + slot
        \\  if idx < 512 { o.val[idx] = i }
        \\}
        ,
        // 2. Bare block shadows `base = k * 64u` while mutating outer `k` -> saved `base` scaled_key must clear
        \\hull Out[512] { val: [512]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn block_saved_base_stale_key(i: u32, o: mut Out, ind: mut Ind) {
        \\  let mut k = i & 7u
        \\  let base = k * 64u
        \\  {
        \\    let base = 0u
        \\    k = (i >> 3u) & 7u
        \\  }
        \\  let slot = atomic_add(ind.args[k], 1u)
        \\  let idx = base + slot
        \\  if idx < 512 { o.val[idx] = i }
        \\}
        ,
        // 3. Inner loop inside outer `for k` must keep accumulator `loop_var`, NOT promote to `INV`
        \\hull Out[256] { val: [256]u32 }
        \\@compute(64)
        \\fn inner_loop_outer_var_race(i: u32, o: mut Out) {
        \\  for k in 0..4 {
        \\    let mut n = u32(k)
        \\    for j in 0..2 { n += 1u }
        \\    let idx = i + n
        \\    if idx < 256 { o.val[idx] = i }
        \\  }
        \\}
        ,
        // 4. Inner loop feeding `atomic_add` index inside outer `for k` is NOT a single global counter
        \\hull Out[256] { val: [256]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn inner_loop_atomic_counter_race(i: u32, o: mut Out, ind: mut Ind) {
        \\  for k in 0..4 {
        \\    let mut b = u32(k)
        \\    for j in 0..2 { b += 0u }
        \\    let slot = atomic_add(ind.args[b], 1u)
        \\    if slot < 256 { o.val[slot] = i }
        \\  }
        \\}
        ,
        // 5. Loop-varying `if` expression (`if k == 0 { 2u } else { 1u }`) stays `loop_var`, so `i + n` races
        \\hull Out[256] { val: [256]u32 }
        \\@compute(64)
        \\fn loop_var_if_expr_race(i: u32, o: mut Out) {
        \\  for k in 0..4 {
        \\    let n = if k == 0 { 2u } else { 1u }
        \\    let idx = i + n
        \\    if idx < 256 { o.val[idx] = i }
        \\  }
        \\}
        ,
        // 6. Loop-varying `if` statement (`if k == 0 { n = 2u } else { n = 1u }`) stays `loop_var`
        \\hull Out[256] { val: [256]u32 }
        \\@compute(64)
        \\fn loop_var_if_stmt_race(i: u32, o: mut Out) {
        \\  for k in 0..4 {
        \\    let mut n = 0u
        \\    if k == 0 { n = 2u } else { n = 1u }
        \\    let idx = i + n
        \\    if idx < 256 { o.val[idx] = i }
        \\  }
        \\}
        ,
        // 7. Loop-varying `if` choosing between unscaled `i` and `i + 1u` collides across iterations
        \\hull Out[256] { val: [256]u32 }
        \\@compute(64)
        \\fn loop_var_if_unscaled_axis_race(i: u32, o: mut Out) {
        \\  for k in 0..4 {
        \\    let idx = if k == 0 { i } else { i + 1u }
        \\    if idx < 256 { o.val[idx] = i }
        \\  }
        \\}
        ,
        // 8. Scaled index `i * 4u` reassigned to unscaled `i` inside loop collides across iterations
        \\hull Out[256] { val: [256]u32 }
        \\@compute(64)
        \\fn scaled_to_unscaled_in_loop(i: u32, o: mut Out) {
        \\  let mut idx = i * 4u
        \\  for k in 0..2 {
        \\    if idx < 256 { o.val[idx] = i }
        \\    idx = i
        \\  }
        \\}
        ,
        // 9. Live `idx = 0u` at `break` is merged into post-loop state
        \\hull Out[256] { val: [256]u32 }
        \\@compute(64)
        \\fn live_break_val_race(i: u32, o: mut Out) {
        \\  let mut idx = i * 4u
        \\  for k in 0..4 {
        \\    idx = 0u
        \\    if k == 1 { break }
        \\    idx = i * 4u
        \\  }
        \\  if idx < 256 { o.val[idx] = i }
        \\}
        ,
        // 10. Live `idx = 0u` at `continue` is merged into next iteration
        \\hull Out[256] { val: [256]u32 }
        \\@compute(64)
        \\fn live_continue_val_race(i: u32, o: mut Out) {
        \\  let mut idx = i * 4u
        \\  for k in 0..4 {
        \\    idx = 0u
        \\    if k == 1 { continue }
        \\    idx = i * 4u
        \\  }
        \\  if idx < 256 { o.val[idx] = i }
        \\}
        ,
        // 11. Live lane-varying `n = i & 7u` at `break` prevents post-loop promotion of `n` to `INV`
        \\hull Out[256] { val: [256]u32 }
        \\hull Cfg[8] { flag: [8]u32 }
        \\@compute(64)
        \\fn live_break_nonuniform_accum_race(i: u32, u: Cfg, o: mut Out) {
        \\  let mut n = 0u
        \\  for k in 0..4 {
        \\    n = i & 7u
        \\    if u.flag[k] > 0u { break }
        \\    n = 0u
        \\  }
        \\  let idx = i + n
        \\  if idx < 256 { o.val[idx] = i }
        \\}
        ,
        // 12. Nested scope unwind on `break` invalidates inner-k key after restoring shadowed `base`
        \\hull Out[512] { val: [512]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn nested_scope_break_key_unwind(i: u32, o: mut Out, ind: mut Ind) {
        \\  let k = i & 7u
        \\  let mut base = k * 64u
        \\  for j in 0..2 {
        \\    {
        \\      let k = (i >> 3u) & 7u
        \\      base = k * 64u
        \\      if j == 1 {
        \\        let base = 0u
        \\        break
        \\      }
        \\    }
        \\    base = k * 64u
        \\  }
        \\  let slot = atomic_add(ind.args[k], 1u)
        \\  let idx = base + slot
        \\  if idx < 512 { o.val[idx] = i }
        \\}
        ,
        // 13. Nested scope unwind on `continue` invalidates inner-k key after restoring shadowed `base`
        \\hull Out[512] { val: [512]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn nested_scope_continue_key_unwind(i: u32, o: mut Out, ind: mut Ind) {
        \\  let k = i & 7u
        \\  let mut base = k * 64u
        \\  for j in 0..2 {
        \\    {
        \\      let k = (i >> 3u) & 7u
        \\      base = k * 64u
        \\      if j == 1 {
        \\        let base = 0u
        \\        continue
        \\      }
        \\    }
        \\    base = k * 64u
        \\  }
        \\  let slot = atomic_add(ind.args[k], 1u)
        \\  let idx = base + slot
        \\  if idx < 512 { o.val[idx] = i }
        \\}
        ,
        // 14. Inner-loop `break` with unscaled `idx = i` inside outer `for k` collides across `k`
        \\hull Out[512] { val: [512]u32 }
        \\@compute(64)
        \\fn nested_loop_break_unscaled_axis(i: u32, o: mut Out) {
        \\  for k in 0..2 {
        \\    let mut idx = i * 4u
        \\    for j in 0..2 {
        \\      idx = i
        \\      if k == 1 { break }
        \\      idx = i * 4u
        \\    }
        \\    if idx < 512 { o.val[idx] = i }
        \\  }
        \\}
        ,
        // 15. Same-scope reverse unwind invalidates inner-k key on shadowed `base` (block)
        \\hull Out[512] { val: [512]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn same_scope_block_key_unwind(i: u32, o: mut Out, ind: mut Ind) {
        \\  let k = i & 7u
        \\  let mut base = k * 64u
        \\  {
        \\    let k = (i >> 3u) & 7u
        \\    base = k * 64u
        \\    let base = 0u
        \\  }
        \\  let slot = atomic_add(ind.args[k], 1u)
        \\  let idx = base + slot
        \\  if idx < 512 { o.val[idx] = i }
        \\}
        ,
        // 16. Same-scope reverse unwind invalidates inner-k key on shadowed `base` (`break`)
        \\hull Out[512] { val: [512]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn same_scope_break_key_unwind(i: u32, o: mut Out, ind: mut Ind) {
        \\  let k = i & 7u
        \\  let mut base = k * 64u
        \\  for j in 0..2 {
        \\    let k = (i >> 3u) & 7u
        \\    base = k * 64u
        \\    let base = 0u
        \\    if j == 1 { break }
        \\  }
        \\  let slot = atomic_add(ind.args[k], 1u)
        \\  let idx = base + slot
        \\  if idx < 512 { o.val[idx] = i }
        \\}
        ,
        // 17. Nested-loop `break` varying `scaled_key` offset (`b * 64u` vs `b * 64u + 1u`) clears `scaled_key`
        \\hull Out[1024] { val: [1024]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn nested_loop_break_scaled_key_shift(i: u32, o: mut Out, ind: mut Ind) {
        \\  let b = i & 7u
        \\  let slot = atomic_add(ind.args[b], 1u)
        \\  for k in 0..2 {
        \\    let mut base = b * 64u
        \\    for j in 0..2 {
        \\      base = b * 64u + 1u
        \\      if k == 1 { break }
        \\      base = b * 64u
        \\    }
        \\    let idx = base + slot
        \\    if idx < 1024 { o.val[idx] = i }
        \\  }
        \\}
        ,
        // 18. Single loop mutating `base += 1u` with pre-loop `slot` clears `scaled_key`
        \\hull Out[1024] { val: [1024]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn single_loop_scaled_key_inc(i: u32, o: mut Out, ind: mut Ind) {
        \\  let b = i & 7u
        \\  let slot = atomic_add(ind.args[b], 1u)
        \\  let mut base = b * 64u
        \\  for k in 0..2 {
        \\    let idx = base + slot
        \\    if idx < 1024 { o.val[idx] = i }
        \\    base += 1u
        \\  }
        \\}
        ,
        // 19. Loop-varying `if` choosing `b * 64u` vs `b * 64u + 1u` clears `scaled_key`
        \\hull Out[1024] { val: [1024]u32 }
        \\hull Ind[8] { args: [8]u32 }
        \\@compute(64)
        \\fn loop_var_if_scaled_key_shift(i: u32, o: mut Out, ind: mut Ind) {
        \\  let b = i & 7u
        \\  let slot = atomic_add(ind.args[b], 1u)
        \\  for k in 0..2 {
        \\    let base = if k == 0 { b * 64u } else { b * 64u + 1u }
        \\    let idx = base + slot
        \\    if idx < 1024 { o.val[idx] = i }
        \\  }
        \\}
        ,
    };
    for (racy_kernels, 0..) |src, idx| {
        var rep = try root.verifySource(gpa, src);
        defer rep.deinit(gpa);
        errdefer for (rep.diagnostics.items) |d| std.debug.print("scope_racy[{d}] {s}: {s} ({s})\n", .{ idx, d.code, d.message, d.counterexample });
        try std.testing.expect(rep.isAllSafe());
        try std.testing.expect(rep.hasCode("W_PROVER_COMPUTE_RACE"));
    }
}

test "race_check scopes: scope_stack overflow fails closed with W_PROVER_COMPUTE_RACE" {
    const gpa = std.testing.allocator;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    try buf.appendSlice(gpa, "hull Out[64] { val: [64]u32 }\n@compute(64)\nfn race_scope_overflow(i: u32, o: mut Out) {\n  let idx = i\n");
    // Depth 6 (under E_MAX_NESTING = 10) x 90 shadowed vars = 540 entries > MAX_VARS * 2 (512)
    for (0..6) |_| {
        try buf.appendSlice(gpa, "  {\n");
        for (0..90) |k| try buf.print(gpa, "    let v{d} = 0u\n", .{k});
    }
    for (0..6) |_| try buf.appendSlice(gpa, "  }\n");
    try buf.appendSlice(gpa, "  if idx >= 0 and idx < 64 { o.val[idx] = 1u }\n}\n");
    var rep = try root.verifySource(gpa, buf.items);
    defer rep.deinit(gpa);
    errdefer for (rep.diagnostics.items) |d| std.debug.print("race_overflow {s}: {s} ({s})\n", .{ d.code, d.message, d.counterexample });
    try std.testing.expect(rep.isAllSafe());
    try std.testing.expect(rep.hasCode("W_PROVER_COMPUTE_RACE"));
}
