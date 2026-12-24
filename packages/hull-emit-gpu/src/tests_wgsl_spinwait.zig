//! Unit tests for `wgsl_spinwait.zig` (`W_WGSL_SPIN_WAIT` inter-workgroup deadlock detector).

const std = @import("std");
const gpu = @import("root.zig");
const wchk = gpu.wgsl_check;

fn countCode(rep: *const wchk.CheckReport, code: wchk.Code) usize {
    var n: usize = 0;
    for (rep.diagnostics.items) |d| if (d.code == code) {
        n += 1;
    };
    return n;
}

test "wgsl_spinwait: flags while(atomicLoad), loop+atomicLoad, and helper while(true)+CAS with accurate line/col" {
    const gpa = std.testing.allocator;

    // 1. Direct while (atomicLoad(&flags[i]) == 0u) {} inside @compute
    const while_load =
        \\@group(0) @binding(0) var<storage, read_write> flags: array<atomic<u32>>;
        \\@compute @workgroup_size(64)
        \\fn cs_spin_while(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  while (atomicLoad(&flags[gid.x]) == 0u) {}
        \\}
    ;
    {
        var rep = try wchk.check(gpa, while_load);
        defer rep.deinit(gpa);
        try std.testing.expect(rep.isOk());
        try std.testing.expectEqual(@as(usize, 1), countCode(&rep, .spin_wait_deadlock));
        const d = rep.diagnostics.items[0];
        try std.testing.expectEqual(wchk.Severity.warning, d.severity);
        try std.testing.expectEqual(@as(u32, 4), d.line);
        try std.testing.expectEqual(@as(u32, 3), d.col);
    }

    // 2. loop { if (atomicLoad(&ready[i]) == 2u) { break; } } inside @compute
    const loop_load =
        \\@group(0) @binding(0) var<storage, read_write> ready: array<atomic<u32>>;
        \\@compute @workgroup_size(64)
        \\fn cs_spin_loop(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  loop {
        \\    if (atomicLoad(&ready[gid.x]) == 2u) { break; }
        \\  }
        \\}
    ;
    {
        var rep = try wchk.check(gpa, loop_load);
        defer rep.deinit(gpa);
        try std.testing.expect(rep.isOk());
        try std.testing.expectEqual(@as(usize, 1), countCode(&rep, .spin_wait_deadlock));
        const d = rep.diagnostics.items[0];
        try std.testing.expectEqual(wchk.Severity.warning, d.severity);
        try std.testing.expectEqual(@as(u32, 4), d.line);
        try std.testing.expectEqual(@as(u32, 3), d.col);
    }

    // 3. Helper called by TWO @compute entry points emits exactly 1 deduplicated warning
    const helper_cas =
        \\@group(0) @binding(0) var<storage, read_write> mtx: atomic<u32>;
        \\fn acquire_mtx() {
        \\  while (true) {
        \\    let c = atomicCompareExchangeWeak(&mtx, 0u, 1u);
        \\    if (c.exchanged) { break; }
        \\  }
        \\}
        \\fn wrap_acquire() { acquire_mtx(); }
        \\@compute @workgroup_size(64)
        \\fn cs_first() { wrap_acquire(); }
        \\@compute @workgroup_size(64)
        \\fn cs_second() { acquire_mtx(); }
    ;
    {
        var rep = try wchk.check(gpa, helper_cas);
        defer rep.deinit(gpa);
        try std.testing.expect(rep.isOk());
        try std.testing.expectEqual(@as(usize, 1), countCode(&rep, .spin_wait_deadlock));
        const d = rep.diagnostics.items[0];
        try std.testing.expectEqual(wchk.Severity.warning, d.severity);
        try std.testing.expectEqual(@as(u32, 3), d.line);
        try std.testing.expectEqual(@as(u32, 3), d.col);
    }

    // 4. Polling local var updated from atomicLoad (even with `<` comparison) still flags
    const poll_var =
        \\@group(0) @binding(0) var<storage, read_write> state: array<atomic<u32>>;
        \\@compute @workgroup_size(64)
        \\fn cs_poll_var(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  var st = atomicLoad(&state[gid.x]);
        \\  while (st < 2u) {
        \\    st = atomicLoad(&state[gid.x]);
        \\  }
        \\}
    ;
    {
        var rep = try wchk.check(gpa, poll_var);
        defer rep.deinit(gpa);
        try std.testing.expect(rep.isOk());
        try std.testing.expectEqual(@as(usize, 1), countCode(&rep, .spin_wait_deadlock));
    }

    // 5. Nested bounded `for` with `break` inside unbounded `loop` still flags the outer `loop`
    const nested_for_in_spin =
        \\@group(0) @binding(0) var<storage, read_write> ready: array<atomic<u32>>;
        \\@compute @workgroup_size(64)
        \\fn cs_nested_for() {
        \\  loop {
        \\    for (var k = 0u; k < 4u; k += 1u) { if (k >= 2u) { break; } }
        \\    if (atomicLoad(&ready[0]) == 1u) { break; }
        \\  }
        \\}
    ;
    {
        var rep = try wchk.check(gpa, nested_for_in_spin);
        defer rep.deinit(gpa);
        try std.testing.expect(rep.isOk());
        try std.testing.expectEqual(@as(usize, 1), countCode(&rep, .spin_wait_deadlock));
    }
}

test "wgsl_spinwait: allows bounded for/while/loop retry caps, non-atomic loops, single atomics, and non-compute stages" {
    const gpa = std.testing.allocator;

    // 1. Bounded for-loop CAS accumulation
    const bounded_for =
        \\@group(0) @binding(0) var<storage, read_write> acc: atomic<u32>;
        \\@compute @workgroup_size(64)
        \\fn cs_for_cas() {
        \\  for (var k: u32 = 0u; k < 32u; k = k + 1u) {
        \\    let old = atomicLoad(&acc);
        \\    let c = atomicCompareExchangeWeak(&acc, old, old + 1u);
        \\    if (c.exchanged) { break; }
        \\  }
        \\}
    ;
    {
        var rep = try wchk.check(gpa, bounded_for);
        defer rep.deinit(gpa);
        try std.testing.expect(rep.isOk());
        try std.testing.expectEqual(@as(usize, 0), countCode(&rep, .spin_wait_deadlock));
    }

    // 2. Bounded while (tries < 32u) CAS with `tries = tries + 1u` & `tries += 1u`
    const bounded_while =
        \\@group(0) @binding(0) var<storage, read_write> acc: atomic<u32>;
        \\@compute @workgroup_size(64)
        \\fn cs_while_cas() {
        \\  var tries: u32 = 0u;
        \\  while (tries < 32u) {
        \\    let old = atomicLoad(&acc);
        \\    let c = atomicCompareExchangeWeak(&acc, old, old + 1u);
        \\    if (c.exchanged) { break; }
        \\    tries = tries + 1u;
        \\  }
        \\  var tries2: u32 = 0u;
        \\  loop {
        \\    let old = atomicLoad(&acc);
        \\    let c = atomicCompareExchangeWeak(&acc, old, old + 1u);
        \\    if (c.exchanged || tries2 >= 16u) { break; }
        \\    tries2 += 1u;
        \\  }
        \\  var rem: u32 = 16u;
        \\  while (rem > 0u) {
        \\    let old = atomicLoad(&acc);
        \\    let c = atomicCompareExchangeWeak(&acc, old, old + 1u);
        \\    if (c.exchanged) { break; }
        \\    rem--;
        \\  }
        \\  var tries3: u32 = 0u;
        \\  loop {
        \\    let old = atomicLoad(&acc);
        \\    let c = atomicCompareExchangeWeak(&acc, old, old + 1u);
        \\    if (c.exchanged) { break; }
        \\    continuing { tries3 += 1u; break if tries3 >= 32u; }
        \\  }
        \\}
    ;
    {
        var rep = try wchk.check(gpa, bounded_while);
        defer rep.deinit(gpa);
        try std.testing.expect(rep.isOk());
        try std.testing.expectEqual(@as(usize, 0), countCode(&rep, .spin_wait_deadlock));
    }

    // 3. Normal while search loop without atomicLoad/CAS + single atomicAdd/atomicLoad outside loop
    const normal_and_single =
        \\@group(0) @binding(0) var<storage, read_write> vals: array<u32>;
        \\@group(0) @binding(1) var<storage, read_write> counter: atomic<u32>;
        \\@compute @workgroup_size(64)
        \\fn cs_search(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  var idx = gid.x;
        \\  while (vals[idx] != 0u) {
        \\    idx = vals[idx];
        \\  }
        \\  let prev = atomicAdd(&counter, 1u);
        \\  let snap = atomicLoad(&counter);
        \\  vals[gid.x] = prev + snap;
        \\}
    ;
    {
        var rep = try wchk.check(gpa, normal_and_single);
        defer rep.deinit(gpa);
        try std.testing.expect(rep.isOk());
        try std.testing.expectEqual(@as(usize, 0), countCode(&rep, .spin_wait_deadlock));
    }

    // 4. Fragment-only helper / entry point not called from @compute is not flagged
    const frag_only =
        \\@group(0) @binding(0) var<storage, read_write> flags: array<atomic<u32>>;
        \\fn frag_helper() {
        \\  while (atomicLoad(&flags[0]) == 0u) {}
        \\}
        \\@fragment fn fs_main() -> @location(0) vec4<f32> {
        \\  frag_helper();
        \\  return vec4<f32>(1.0);
        \\}
        \\@compute @workgroup_size(64)
        \\fn cs_clean() {
        \\  _ = atomicLoad(&flags[0]);
        \\}
    ;
    {
        var rep = try wchk.check(gpa, frag_only);
        defer rep.deinit(gpa);
        try std.testing.expect(rep.isOk());
        try std.testing.expectEqual(@as(usize, 0), countCode(&rep, .spin_wait_deadlock));
    }
}
