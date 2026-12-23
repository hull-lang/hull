//! Operator spacing tests for `hull-fmt`: contextual keywords as operands and `..=` ranges.
//! Pure Layer 1: imports ONLY `std` and `root.zig`.

const std = @import("std");
const fmt = @import("root.zig");

fn expectFormat(input: []const u8, expected: []const u8) !void {
    const gpa = std.testing.allocator;
    const once = try fmt.formatSource(gpa, input);
    defer gpa.free(once);
    try std.testing.expectEqualStrings(expected, once);
    const twice = try fmt.formatSource(gpa, once);
    defer gpa.free(twice);
    try std.testing.expectEqualStrings(expected, twice);
}

test "formatter keeps binary minus after a contextual keyword operand" {
    const source =
        \\pub fn diff(on: i32, params: i32, a: i32) -> i32 {
        \\  let d = on - a
        \\  let e = params - on
        \\  return d - e
        \\}
        \\
    ;
    try expectFormat(source, source);
}

test "formatter keeps unary minus before a contextual keyword operand" {
    const source =
        \\pub fn negate(on: i32, a: i32) -> i32 {
        \\  let d = -on
        \\  let e = a * -on
        \\  return -on + d + e
        \\}
        \\
    ;
    try expectFormat(source, source);
}

test "formatter keeps ..= tight before a parenthesized bound" {
    const source =
        \\pub fn total(a: i32, b: i32) -> i32 {
        \\  let mut sum: i32 = 0
        \\  for i in 0..=(b - 1) {
        \\    sum += i
        \\  }
        \\  for j in (a + 1)..=(b - 1) {
        \\    sum += j
        \\  }
        \\  sum = (sum + 1) * 2
        \\  return sum
        \\}
        \\
    ;
    try expectFormat(source, source);
}

test "formatter preserves @gpu_fn inline, multiline, and pub forms idempotently" {
    const source =
        \\gpu hull Occ[1024] {
        \\  mat: [1024]u32
        \\}
        \\
        \\@gpu_fn
        \\fn march(p: Vec2, dir: Vec2, occ: Occ) -> Vec3 {
        \\  let m = occ.mat[u32(p.x) & u32(1023)]
        \\  return Vec3(dir.x, dir.y, f32(m))
        \\}
        \\
        \\@gpu_fn fn inline_helper(x: f32) -> f32 {
        \\  return x * 2.0
        \\}
        \\
        \\pub @gpu_fn fn pub_helper(x: f32) -> f32 {
        \\  return x + 1.0
        \\}
        \\
    ;
    try expectFormat(source, source);
}

test "formatter preserves @tune bare and parameterized CPU/GPU forms idempotently" {
    const source =
        \\@tune
        \\pub action integrate(n: u32, dt: f32) {
        \\  for i in 0..n {
        \\    Body.x[i] += Body.vx[i] * dt
        \\  }
        \\}
        \\
        \\@tune(tile: [256, 512, 0], unroll: [1, 2, 4])
        \\pub action step_sim(steps: u32, n: u32, dt: f32) {
        \\  for s in 0..steps {
        \\    for i in 0..n {
        \\      Body.x[i] += Body.vx[i] * dt
        \\    }
        \\  }
        \\}
        \\
        \\pub @tune(workgroup: [64, 128, 256], items: [1, 2, 4], vec: [1, 4]) @compute(64) fn gpu_step(gid: u32) {
        \\  Body.x[gid] += 1.0
        \\}
        \\
    ;
    try expectFormat(source, source);
}

test "formatter preserves @layout(aosoa4) and @layout(soa) inline and multiline forms idempotently" {
    const source =
        \\@layout(aosoa4)
        \\hull Particles[1024] {
        \\  x: [1024]f32
        \\  vx: [1024]f32
        \\}
        \\
        \\@layout(soa) hull Flat[64] {
        \\  x: [64]f32
        \\}
        \\
        \\pub @layout(aosoa4) @ephemeral hull Scratch[32] {
        \\  a: [32]i32
        \\}
        \\
    ;
    try expectFormat(source, source);
}
