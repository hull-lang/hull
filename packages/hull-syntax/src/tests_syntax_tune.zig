//! Unit & negative-oracle tests for `@tune` and `@tune(...)` syntax parsing.

const std = @import("std");
const syntax = @import("root.zig");
const ast = syntax.ast;

test "parses bare @tune and parameterized @tune on action, fn, and @compute fn in any prefix order" {
    const gpa = std.testing.allocator;
    const src =
        \\@tune
        \\pub action step_a(n: u32) {
        \\  let x = n
        \\}
        \\pub @tune(tile: [256, 512, 0], unroll: [1, 2, 4]) fn step_b(n: u32) {
        \\  let x = n
        \\}
        \\@tune(unroll: [4, 2])
        \\action step_c() {
        \\  let x = 1
        \\}
        \\pub @tune(workgroup: [64, 128, 256], items: [1, 2, 4, 8], vec: [1, 4]) @compute(64) fn gpu_k(gid: u32) {
        \\  let x = gid
        \\}
        \\@compute @tune pub fn gpu_bare(gid: u32) {
        \\  let x = gid
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 5), unit.parse.decls.len);

    const tunes = unit.parse.decls.items(.tune);
    const pubs = unit.parse.decls.items(.is_pub);
    const comps = unit.parse.decls.items(.is_compute);

    try std.testing.expect(tunes[0].has_tune and pubs[0] and !comps[0]);
    try std.testing.expectEqual(@as(usize, 0), tunes[0].tileSlice().len);
    try std.testing.expectEqual(@as(usize, 0), tunes[0].unrollSlice().len);

    try std.testing.expect(tunes[1].has_tune and pubs[1] and !comps[1]);
    try std.testing.expectEqualSlices(u32, &.{ 256, 512, 0 }, tunes[1].tileSlice());
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 4 }, tunes[1].unrollSlice());

    try std.testing.expect(tunes[2].has_tune and !pubs[2] and !comps[2]);
    try std.testing.expectEqualSlices(u8, &.{ 4, 2 }, tunes[2].unrollSlice());

    try std.testing.expect(tunes[3].has_tune and pubs[3] and comps[3]);
    try std.testing.expectEqualSlices(u32, &.{ 64, 128, 256 }, tunes[3].workgroupSlice());
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 4, 8 }, tunes[3].itemSlice());
    try std.testing.expectEqualSlices(u8, &.{ 1, 4 }, tunes[3].vecSlice());

    try std.testing.expect(tunes[4].has_tune and pubs[4] and comps[4]);
    try std.testing.expect(!tunes[4].hasGpuKeys() and !tunes[4].hasCpuKeys());
}

test "negative oracle: @tune rejects bad targets, unknown/dup keys, bad values, and CPU/GPU key mismatches" {
    const gpa = std.testing.allocator;
    const bad_cases = [_][]const u8{
        // Forbidden targets
        "@tune hull Bad[16] { x: f32 }",
        "@tune enum Mode { A, B }",
        "@tune @varying struct VsOut { x: f32 }",
        "@tune wire Api { get ping \"/p\" -> u32 }",
        "@tune view App() { Text(value: \"hi\") }",
        "@tune @shared fn helper(x: f32) -> f32 { return x }",
        "@tune @vertex fn vs() -> f32 { return 0.0 }",
        "@tune @fragment fn fs() -> f32 { return 0.0 }",
        "@tune @gpu_fn fn gf() -> f32 { return 0.0 }",
        "@tune",
        // Duplicate @tune
        "@tune @tune action dup() { let x = 1 }",
        // Empty / unknown / duplicate keys / empty arrays
        "@tune() action empty_args() { let x = 1 }",
        "@tune(bogus: [1]) action bad_key() { let x = 1 }",
        "@tune(tile: [256], tile: [512]) action dup_key() { let x = 1 }",
        "@tune(tile: []) action empty_arr() { let x = 1 }",
        "@tune(tile: [256, 256]) action dup_val() { let x = 1 }",
        // Out-of-range / invalid values
        "@tune(tile: [4]) action small_tile() { let x = 1 }",
        "@tune(tile: [15]) action small_tile15() { let x = 1 }",
        "@tune(tile: [16777217]) action huge_tile() { let x = 1 }",
        "@tune(tile: [-1]) action neg_tile() { let x = 1 }",
        "@tune(tile: [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]) action too_many_tiles() { let x = 1 }",
        "@tune(unroll: [3]) action bad_unroll3() { let x = 1 }",
        "@tune(unroll: [8]) action bad_unroll8() { let x = 1 }",
        "@tune(unroll: [0]) action bad_unroll0() { let x = 1 }",
        "@tune(workgroup: [512]) @compute fn wg_too_big(gid: u32) { let x = gid }",
        "@tune(workgroup: [48]) @compute fn wg_not_pow2(gid: u32) { let x = gid }",
        "@tune(workgroup: [0]) @compute fn wg_zero(gid: u32) { let x = gid }",
        "@tune(items: [3]) @compute fn items_bad(gid: u32) { let x = gid }",
        "@tune(vec: [2]) @compute fn vec_bad2(gid: u32) { let x = gid }",
        "@tune(vec: [8]) @compute fn vec_bad8(gid: u32) { let x = gid }",
        // Target vs key mismatches
        "@tune(workgroup: [64, 128]) action gpu_key_on_cpu() { let x = 1 }",
        "@tune(items: [1, 2]) fn gpu_items_on_cpu() { let x = 1 }",
        "@tune(vec: [1, 4]) action gpu_vec_on_cpu() { let x = 1 }",
        "@tune(tile: [256, 0]) @compute fn cpu_tile_on_gpu(gid: u32) { let x = gid }",
        "@tune(unroll: [1, 2]) @compute(64) fn cpu_unroll_on_gpu(gid: u32) { let x = gid }",
        // Malformed punctuation
        "@tune(tile: [256, 0] action unclosed_paren() { let x = 1 }",
        "@tune(tile: [256 512]) action missing_comma() { let x = 1 }",
    };

    for (bad_cases) |src| {
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        var saw_tune_err = false;
        for (unit.parse.diagnostics.items) |d| {
            if (std.mem.eql(u8, d.code, "E_TUNE_SYNTAX")) {
                saw_tune_err = true;
                try std.testing.expect(d.tip.len > 0);
                break;
            }
        }
        if (!saw_tune_err) {
            std.debug.print("expected E_TUNE_SYNTAX for: {s}\n", .{src});
            return error.TestExpectedEqual;
        }
    }
}

test "@tune changes file_sig_hash for early-cutoff cache correctness" {
    const gpa = std.testing.allocator;
    const a = "@tune(tile: [256, 0])\naction step() {\n  let x = 1\n}\n";
    const b = "@tune(tile: [512, 0])\naction step() {\n  let x = 1\n}\n";
    var ua = try syntax.parseUnit(gpa, a);
    defer ua.deinit(gpa);
    var ub = try syntax.parseUnit(gpa, b);
    defer ub.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), ua.parse.diagnostics.items.len);
    try std.testing.expectEqual(@as(usize, 0), ub.parse.diagnostics.items.len);
    try std.testing.expect(!std.mem.eql(u8, &ua.parse.file_sig_hash, &ub.parse.file_sig_hash));
}
