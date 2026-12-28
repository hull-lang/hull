//! Unit tests for WGSL `enable f16;`, `enable subgroups;`, packed `f16` register accounting,
//! and `var<workgroup>` SRAM byte-budget checks (`wgsl_ext_check.zig` + `wgsl_compute_perf_types.zig`).

const std = @import("std");
const wc = @import("wgsl_check.zig");

test "wgsl_check rejects f16 types without enable f16; and accepts with packed register accounting" {
    const gpa = std.testing.allocator;
    const bad =
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(global_invocation_id) gid: vec3u) {
        \\  let a: vec4h = vec4h(1.0h);
        \\  out[gid.x] = f32(a.x);
        \\}
    ;
    var r_bad = try wc.check(gpa, bad);
    defer r_bad.deinit(gpa);
    try std.testing.expect(!r_bad.isOk());
    try std.testing.expect(r_bad.hasCode(.missing_enable_f16));

    const good =
        \\enable f16;
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(global_invocation_id) gid: vec3u) {
        \\  let a: vec4h = vec4h(1.0h);
        \\  let b: vec4h = vec4h(2.0h);
        \\  let c: vec2h = vec2h(3.0h);
        \\  out[gid.x] = f32(a.x + b.y + c.x);
        \\}
    ;
    var r_good = try wc.check(gpa, good);
    defer r_good.deinit(gpa);
    try std.testing.expect(r_good.isOk());
    try std.testing.expect(r_good.enable_f16);
    try std.testing.expectEqual(@as(usize, 1), r_good.compute_costs.items.len);
    // gid(3) + a(2) + b(2) + c(1) = 8 packed 32-bit scalars (would be 13 if f16 weren't packed)
    try std.testing.expect(r_good.compute_costs.items[0].peak_live_scalars <= 9);
}

test "wgsl_check rejects subgroup builtins without enable subgroups; and accepts with directive" {
    const gpa = std.testing.allocator;
    const bad =
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(global_invocation_id) gid: vec3u) {
        \\  let s = subgroupAdd(out[gid.x]);
        \\  out[gid.x] = s;
        \\}
    ;
    var r_bad = try wc.check(gpa, bad);
    defer r_bad.deinit(gpa);
    try std.testing.expect(!r_bad.isOk());
    try std.testing.expect(r_bad.hasCode(.missing_enable_subgroups));

    const good =
        \\enable subgroups;
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(global_invocation_id) gid: vec3u) {
        \\  let s = subgroupAdd(out[gid.x]);
        \\  out[gid.x] = s;
        \\}
    ;
    var r_good = try wc.check(gpa, good);
    defer r_good.deinit(gpa);
    try std.testing.expect(r_good.isOk());
    try std.testing.expect(r_good.enable_subgroups);
    try std.testing.expectEqual(@as(usize, 0), r_good.diagnostics.items.len);
}

test "wgsl_check measures var<workgroup> SRAM bytes and warns above 16 KiB core limit" {
    const gpa = std.testing.allocator;
    const ok_wg =
        \\enable f16;
        \\var<workgroup> sram_w: array<vec4h, 2048>;
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(local_invocation_index) lid: u32) {
        \\  sram_w[lid] = vec4h(1.0h);
        \\  workgroupBarrier();
        \\  out[lid] = f32(sram_w[lid].x);
        \\}
    ;
    var r_ok = try wc.check(gpa, ok_wg);
    defer r_ok.deinit(gpa);
    try std.testing.expect(r_ok.isOk());
    try std.testing.expectEqual(@as(u32, 16384), r_ok.workgroup_bytes);
    try std.testing.expect(!r_ok.hasCode(.workgroup_storage_limit));

    const over_wg =
        \\var<workgroup> sram_big: array<f32, 4097>;
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(local_invocation_index) lid: u32) {
        \\  sram_big[lid] = 1.0;
        \\  workgroupBarrier();
        \\  out[lid] = sram_big[lid];
        \\}
    ;
    var r_over = try wc.check(gpa, over_wg);
    defer r_over.deinit(gpa);
    try std.testing.expect(r_over.isOk()); // warning, not blocking error
    try std.testing.expectEqual(@as(u32, 16388), r_over.workgroup_bytes);
    try std.testing.expect(r_over.hasCode(.workgroup_storage_limit));
}
