//! Regression tests for WGSL `for`-loop `u32` promotion safety (dual-target parity & inclusive wrap).

const std = @import("std");
const harness = @import("tests_compute_fn.zig");

const gpa = std.testing.allocator;

fn expectCount(haystack: []const u8, needle: []const u8, want: usize) !void {
    try std.testing.expectEqual(want, std.mem.count(u8, haystack, needle));
}

test "dual-target @compute fn keeps i32 loop counters on u32 bounds for Wasm/WGSL parity" {
    const src =
        \\hull Cells[64] { a: [64]u32, s: [64]i32 }
        \\@compute(64)
        \\fn dual(i: u32, c: mut Cells) {
        \\  let lo: u32 = 0u
        \\  let hi: u32 = 4u
        \\  let mut hit: i32 = 0
        \\  for j in lo..hi {
        \\    if j - 1 < 0 { hit = 1 }
        \\  }
        \\  c.s[i] = hit
        \\}
    ;
    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);
    const cw = prog.compute_wgsl.?;
    try expectCount(cw, "for (var j: i32 = i32(lo); j < i32(hi); j += 1) {", 1);
    try expectCount(cw, "var j: u32", 0);
}

test "inclusive u32 ranges avoid u32::MAX wraparound while safe constant inclusive ranges promote" {
    const src =
        \\gpu hull Out[64] { v: [64]u32 }
        \\@compute(64)
        \\fn k(@builtin(local_invocation_index) lid: u32, o: mut Out) {
        \\  let mut acc: u32 = 0u
        \\  for a in 0u..=(lid - 1u) {
        \\    acc += 1u
        \\  }
        \\  for b in 4294967294u..=(0u - 1u) {
        \\    acc += 1u
        \\  }
        \\  for c in 0u..=3u {
        \\    acc += c
        \\  }
        \\  o.v[lid] = acc
        \\}
    ;
    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);
    const cw = prog.compute_wgsl.?;
    // Non-constant and u32::MAX inclusive bounds stay i32 (no unsigned wraparound infinite loop).
    try expectCount(cw, "var a: u32", 0);
    try expectCount(cw, "for (var a: i32 =", 1);
    try expectCount(cw, "var b: u32", 0);
    try expectCount(cw, "{ var b: i32 = -2; {", 1);
    try expectCount(cw, "{ var b: i32 = -1; {", 1);
    // Safe constant inclusive bound (< u32::MAX) promotes cleanly to u32 (and unrolls).
    try expectCount(cw, "{ var c: u32 = 0u; {", 1);
    try expectCount(cw, "{ var c: u32 = 3u; {", 1);
}

test "inclusive float-bound loop does not panic on Const union tag access" {
    const src =
        \\hull Out[4] { v: [4]i32 }
        \\@shared fn count() -> i32 {
        \\  let mut n = 0
        \\  for j in 0..=4.0 { n += 1 }
        \\  return n
        \\}
        \\@compute(4)
        \\fn k(i: u32, o: mut Out) {
        \\  o.v[i] = count()
        \\}
    ;
    var prog = try harness.compileSrc(gpa, src);
    defer prog.deinit(gpa);
    const cw = prog.compute_wgsl.?;
    try expectCount(cw, "for (var j: i32 = 0; j <= 4; j += 1) {", 1);
}
