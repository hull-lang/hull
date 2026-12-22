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
