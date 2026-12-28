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

fn expectSpinCount(wgsl: []const u8, want: usize) !void {
    const gpa = std.testing.allocator;
    var rep = try wchk.check(gpa, wgsl);
    defer rep.deinit(gpa);
    try std.testing.expect(rep.isOk());
    try std.testing.expectEqual(want, countCode(&rep, .spin_wait_deadlock));
}

test "wgsl_spinwait: core positives (while/loop/helper deduplication, accurate line/col)" {
    const gpa = std.testing.allocator;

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
        try std.testing.expectEqual(@as(u32, 4), d.line);
        try std.testing.expectEqual(@as(u32, 3), d.col);
    }

    // Helper called by TWO @compute entry points emits exactly 1 deduplicated warning
    const helper_cas =
        \\@group(0) @binding(0) var<storage, read_write> mtx: atomic<u32>;
        \\fn acquire_mtx() {
        \\  while (true) {
        \\    let c = atomicCompareExchangeWeak(&mtx, 0u, 1u);
        \\    if (c.exchanged) { break; }
        \\  }
        \\}
        \\fn wrap_acquire() { acquire_mtx(); }
        \\@compute @workgroup_size(64) fn cs_first() { wrap_acquire(); }
        \\@compute @workgroup_size(64) fn cs_second() { acquire_mtx(); }
    ;
    {
        var rep = try wchk.check(gpa, helper_cas);
        defer rep.deinit(gpa);
        try std.testing.expect(rep.isOk());
        try std.testing.expectEqual(@as(usize, 1), countCode(&rep, .spin_wait_deadlock));
        const d = rep.diagnostics.items[0];
        try std.testing.expectEqual(@as(u32, 3), d.line);
        try std.testing.expectEqual(@as(u32, 3), d.col);
    }

    // Polling local var updated from atomicLoad (even with `<` comparison)
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> state: array<atomic<u32>>;
        \\@compute @workgroup_size(64) fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  var st = atomicLoad(&state[gid.x]);
        \\  while (st < 2u) { st = atomicLoad(&state[gid.x]); }
        \\}
    , 1);
}

test "wgsl_spinwait: P1 #1 header poll + bound & P1 #2 boolean && / || structure" {
    // P1 #1: header poll WITH sound counter bound in header or break guard MUST be allowed
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 0u;
        \\  while (atomicLoad(&f) == 0u && t < 32u) { t += 1u; }
        \\  var t2: u32 = 0u;
        \\  while (atomicLoad(&f) == 0u) { if (t2 >= 32u) { break; } t2 += 1u; }
        \\}
    , 0);

    // P1 #2: `while (t < 32u || s == 0u)` is NOT bounded (|| allows infinite spin)
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 0u;
        \\  var s: u32 = 0u;
        \\  while (t < 32u || s == 0u) { s = atomicLoad(&f); t += 1u; }
        \\}
    , 1);

    // P1 #2: `if (t >= 16u && s == 1u) { break; }` is NOT bounded (&& blocks exit when s != 1)
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 0u;
        \\  loop {
        \\    let s = atomicLoad(&f);
        \\    if (t >= 16u && s == 1u) { break; }
        \\    t += 1u;
        \\  }
        \\}
    , 1);
}

test "wgsl_spinwait: P1 #3 unconditional, monotonic, direction-matched updates & continue/redecl/reset" {
    // Conditional-only update inside `if` -> NOT bounded
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 0u;
        \\  while (t < 32u) { if (atomicLoad(&f) == 1u) { t += 1u; } }
        \\}
    , 1);

    // Earlier `continue;` skips depth-0 update -> NOT bounded
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 0u;
        \\  while (t < 32u) { if (atomicLoad(&f) == 0u) { continue; } t += 1u; }
        \\}
    , 1);

    // `continuing` update ALWAYS runs even after `continue;` -> bounded
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 0u;
        \\  loop {
        \\    if (atomicLoad(&f) == 0u) { continue; }
        \\    continuing { t += 1u; break if t >= 32u; }
        \\  }
        \\}
    , 0);

    // Wrong direction (`t < 32u` with `t -= 1u`) -> NOT bounded
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 10u;
        \\  while (t < 32u) { _ = atomicLoad(&f); t -= 1u; }
        \\}
    , 1);

    // Non-monotonic reset (`t = 0u`) or depth-0 redeclaration (`var t`) -> NOT bounded
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 0u;
        \\  while (t < 32u) { if (atomicLoad(&f) == 0u) { t = 0u; } t += 1u; }
        \\}
    , 1);
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 0u;
        \\  while (t < 32u) { var t: u32 = 0u; t += 1u; _ = atomicLoad(&f); }
        \\}
    , 1);

    // `!=` / `==` with unit ±1 step -> bounded; `!=` with step 2 -> NOT bounded
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 0u;
        \\  while (t != 32u) { if (atomicLoad(&f) == 1u) { break; } t += 1u; }
        \\  var t2: u32 = 0u;
        \\  loop { if (atomicLoad(&f) == 1u || t2 == 32u) { break; } t2 += 1u; }
        \\}
    , 0);
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 0u;
        \\  while (t != 31u) { if (atomicLoad(&f) == 1u) { break; } t += 2u; }
        \\}
    , 1);
}

test "wgsl_spinwait: P1 #4 for-loops, P1 #5 atomicExchange & zero-RMW, P1 #6 polling helpers" {
    // P1 #4: unbounded `for (;;)` and `for (; atomicLoad(&f) == 0u; )` MUST flag
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  for (;;) { if (atomicLoad(&f) == 1u) { break; } }
        \\}
    , 1);
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  for (; atomicLoad(&f) == 0u; ) {}
        \\}
    , 1);

    // P1 #4: bounded `for` with `continue;` is allowed (`update` clause always executes)
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> acc: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  for (var k: u32 = 0u; k < 32u; k = k + 1u) {
        \\    let old = atomicLoad(&acc);
        \\    let c = atomicCompareExchangeWeak(&acc, old, old + 1u);
        \\    if (!c.exchanged) { continue; }
        \\    break;
        \\  }
        \\}
    , 0);

    // P1 #5: `atomicExchange`, `atomicOr(&x, 0u)`, `atomicAdd(&x, 0u)`, `atomicSub(&x, 0u)` flag
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> lock: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  while (atomicExchange(&lock, 1u) != 0u) {}
        \\  while (atomicOr(&lock, 0u) == 0u) {}
        \\  while (atomicAdd(&lock, 0u) == 0u) {}
        \\  while (atomicSub(&lock, 0u) == 0u) {}
        \\}
    , 4);

    // P1 #5 negative: general `atomicAdd(&head, 1u)` is NOT a read-only poll
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> head: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  while (true) { let x = atomicAdd(&head, 1u); if (x > 10u) { break; } }
        \\}
    , 0);

    // P1 #6: transitive polling helper called in `while` header
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> flags: array<atomic<u32>>;
        \\fn raw_ready(i: u32) -> bool { return atomicLoad(&flags[i]) != 0u; }
        \\fn is_ready(i: u32) -> bool { return raw_ready(i); }
        \\@compute @workgroup_size(64) fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  while (!is_ready(gid.x)) {}
        \\}
    , 1);
}

test "wgsl_spinwait: P2 #7 bounded inner inside unbounded outer, P2 #8 switch break, & clean negatives" {
    // P2 #7: bounded inner `for` inside unbounded outer `loop` flags the outer `loop`
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> flags: array<atomic<u32>>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  loop {
        \\    for (var k: u32 = 0u; k < 4u; k += 1u) {
        \\      if (atomicLoad(&flags[k]) == 1u) { return; }
        \\    }
        \\  }
        \\}
    , 1);

    // P2 #8: `break;` inside `switch` exits `switch`, NOT the enclosing loop
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 0u;
        \\  loop {
        \\    let x = atomicLoad(&f);
        \\    if (t >= 16u) { switch (x) { default: { break; } } }
        \\    switch (x) { default: { if (t >= 16u) { break; } } }
        \\    t += 1u;
        \\  }
        \\}
    , 1);

    // Bounded while/loop retry caps, non-atomic search loop, standalone atomics, fragment-only
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> vals: array<u32>;
        \\@group(0) @binding(1) var<storage, read_write> acc: atomic<u32>;
        \\fn frag_helper() { while (atomicLoad(&acc) == 0u) {} }
        \\@fragment fn fs_only() -> @location(0) vec4<f32> { frag_helper(); return vec4<f32>(1.0); }
        \\@compute @workgroup_size(64) fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  var tries: u32 = 0u;
        \\  while (tries < 32u) {
        \\    let old = atomicLoad(&acc);
        \\    let c = atomicCompareExchangeWeak(&acc, old, old + 1u);
        \\    if (c.exchanged) { break; }
        \\    tries = tries + 1u;
        \\  }
        \\  var rem: u32 = 16u;
        \\  while (rem > 0u) {
        \\    let old = atomicLoad(&acc);
        \\    let c = atomicCompareExchangeWeak(&acc, old, old + 1u);
        \\    if (c.exchanged) { break; }
        \\    rem--;
        \\  }
        \\  var idx = gid.x;
        \\  while (vals[idx] != 0u) { idx = vals[idx]; }
        \\  vals[gid.x] = atomicAdd(&acc, 1u) + atomicLoad(&acc);
        \\}
    , 0);
}

test "wgsl_spinwait: round-2 fixes (#1 nested for header, #2 dynamic step, #4 malformed WGSL, #5 Or/Xor/Max, #6 continue-in-exit, #7 bitwise &)" {
    const gpa = std.testing.allocator;

    // #1: Nested `for` update clause does NOT count as an unconditional outer counter update
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> avail: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 0u;
        \\  while (t < 32u) { for (; t < atomicLoad(&avail); t += 1u) {} }
        \\}
    , 1);

    // #2: Dynamic/zero-able step (`atomicLoad(&f)` / `select(0u, 1u, ...)`) is NOT monotonic
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 0u;
        \\  while (t < 32u) { t += atomicLoad(&f); }
        \\  var t2: u32 = 0u;
        \\  while (t2 < 32u) { t2 += select(0u, 1u, atomicLoad(&f) != 0u); }
        \\}
    , 2);

    // #4: Malformed WGSL with mismatched parens across functions never panics or slices OOB
    const malformed =
        \\@compute @workgroup_size(1) fn main() { for (var i = 0u; i < 4u; i++ { } }
        \\fn g() ) {}
    ;
    {
        var rep = try wchk.check(gpa, malformed);
        defer rep.deinit(gpa);
        try std.testing.expect(!rep.isOk());
        try std.testing.expect(rep.hasCode(.unbalanced_delimiter));
    }

    // #5: `atomicOr(&lock, 1u)`, `atomicXor(&x, 0u)`, `atomicMax(&x, 0u)` are atomic polls
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> lock: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  while (atomicOr(&lock, 1u) != 0u) {}
        \\  while (atomicXor(&lock, 0u) == 0u) {}
        \\  while (atomicMax(&lock, 0u) == 0u) {}
        \\}
    , 3);

    // #6: `continue;` before `break;` inside an exit `if` block invalidates the exit guard
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> f: atomic<u32>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 0u;
        \\  loop {
        \\    if (t >= 32u) { if (atomicLoad(&f) == 0u) { continue; } break; }
        \\    t += 1u;
        \\  }
        \\}
    , 1);

    // #7: Binary bitwise `mask & t` does NOT falsely disqualify counter `t` (while unary `&t` still does)
    try expectSpinCount(
        \\@group(0) @binding(0) var<storage, read_write> flags: array<atomic<u32>>;
        \\@compute @workgroup_size(64) fn cs() {
        \\  var t: u32 = 0u;
        \\  let mask: u32 = 7u;
        \\  while (t < 32u) {
        \\    if (atomicLoad(&flags[mask & t]) == 1u) { break; }
        \\    t += 1u;
        \\  }
        \\}
    , 0);
}

test "wgsl_spinwait: bounded for-loops with const strides, lexical scope, wrap & precedence safety" {
    // Positive module/block/local const strides, expired inner shadow, 18-deep forward chain, shrinking >>=/`/=`
    try expectSpinCount(
        \\const WG: u32 = 128u; const A: u32 = 2u; const B: u32 = 4u;
        \\const C1=C2;const C2=C3;const C3=C4;const C4=C5;const C5=C6;const C6=C7;const C7=C8;const C8=C9;const C9=C10;
        \\const C10=C11;const C11=C12;const C12=C13;const C13=C14;const C14=C15;const C15=C16;const C16=C17;const C17=C18;const C18=1u;
        \\@group(0) @binding(0) var<storage, read_write> a: array<atomic<u32>>;
        \\@compute @workgroup_size(128) fn cs(@builtin(local_invocation_index) lid: u32) {
        \\  const LOCAL_STEP: u32 = 8u;
        \\  { let WG: u32 = atomicLoad(&a[0]); }
        \\  { const BLK: u32 = 2u; for (var p: u32 = 0u; p < 16u; p += BLK) { _ = atomicLoad(&a[p]); } }
        \\  for (var p: u32 = lid; p < 1024u; p += WG) { _ = atomicLoad(&a[p]); }
        \\  for (var p: u32 = 0u; p < 1024u; p = p + A * B) { _ = atomicLoad(&a[p]); }
        \\  for (var p: u32 = 0u; p < 1024u; p += u32(LOCAL_STEP)) { _ = atomicLoad(&a[p]); }
        \\  for (var p: u32 = 0u; p < 1024u; p += C1) { _ = atomicLoad(&a[p]); }
        \\  for (var s: u32 = 64u; s > 0u; s >>= 1u) { _ = atomicLoad(&a[s]); }
        \\  for (var s: u32 = 64u; s >= 1u; s /= 2u) { _ = atomicLoad(&a[s]); }
        \\  for (var s: u32 = 10u; s > 1u; s -= A) { _ = atomicLoad(&a[s]); }
        \\}
    , 0);

    // Trailing/active shadow, shadowed exit threshold, cumulative wrap, >=0u, negative i32 cast, precedence, bad shifts MUST flag
    try expectSpinCount(
        \\const S: u32 = 0u; const D: u32 = 2u; const T: u32 = 1u; const BIG: u32 = 0x80000000u; const WG: u32 = 128u;
        \\@group(0) @binding(0) var<storage, read_write> a: array<atomic<u32>>;
        \\@compute @workgroup_size(128) fn cs() {
        \\  for (var i: u32 = 0u; i < 8u; i += S) { _ = atomicLoad(&a[i]); }
        \\  const S: u32 = 1u;
        \\  var k: u32 = 0u; while (k < 8u) { let WG: u32 = atomicLoad(&a[0]); k += WG; }
        \\  var b: u32 = 4u; loop { let T: u32 = 0u; _ = atomicLoad(&a[0]); if (b < T) { break; } b >>= 1u; }
        \\  for (var i: u32 = 2u; i > 1u; i -= D) { _ = atomicLoad(&a[i]); i -= D; }
        \\  for (var i: u32 = 1u; i >= 0u; i -= T) { _ = atomicLoad(&a[i]); }
        \\  for (var i: i32 = 1i; i > i32(0xffffffffu); i >>= 1u) { _ = atomicLoad(&a[0]); }
        \\  for (var i: u32 = 2u; i > 0u; i = i / 2u + 1u) { _ = atomicLoad(&a[i]); }
        \\  for (var i: u32 = 1u; i > 0u; i -= D) { _ = atomicLoad(&a[i]); }
        \\  for (var i: u32 = 0u; i < 0xffffffffu; i += BIG) { _ = atomicLoad(&a[i]); }
        \\  for (var s: u32 = 64u; s > 0u; s >>= 0u) { _ = atomicLoad(&a[s]); }
        \\  for (var s: u32 = 64u; s > 0u; s >>= 32u) { _ = atomicLoad(&a[s]); }
        \\  for (var s: u32 = 64u; s > 0u; s /= 1u) { _ = atomicLoad(&a[s]); }
        \\  for (var s: i32 = -1; s > -5; s >>= 1u) { _ = atomicLoad(&a[0]); }
        \\  for (var s: u32 = 64u; s != 0u; s >>= 1u) { _ = atomicLoad(&a[s]); }
        \\}
    , 14);
}
