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
