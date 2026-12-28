//! Unit tests for WGSL `enable f16;`, `enable subgroups;`, packed `f16` register accounting,
//! and per-entry-point `var<workgroup>` SRAM byte-budget checks (`wgsl_ext_check.zig`).

const std = @import("std");
const wc = @import("wgsl_check.zig");

test "wgsl_check enforces enable f16; on types and half literals with whitespace-safe register packing" {
    const gpa = std.testing.allocator;
    const bad_ty =
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(global_invocation_id) gid: vec3u) {
        \\  let a: vec4h = vec4h(1.0h);
        \\  out[gid.x] = f32(a.x);
        \\}
    ;
    var r_bad = try wc.check(gpa, bad_ty);
    defer r_bad.deinit(gpa);
    try std.testing.expect(!r_bad.isOk());
    try std.testing.expect(r_bad.hasCode(.missing_enable_f16));

    const bad_lit =
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(global_invocation_id) gid: vec3u) {
        \\  let x = 1.0h;
        \\  out[gid.x] = f32(x);
        \\}
    ;
    var r_lit = try wc.check(gpa, bad_lit);
    defer r_lit.deinit(gpa);
    try std.testing.expect(!r_lit.isOk());
    try std.testing.expect(r_lit.hasCode(.missing_enable_f16));

    const good_ws =
        \\enable f16;
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(global_invocation_id) gid: vec3u) {
        \\  let a: vec4< f16 > = vec4< f16 >(1.0h);
        \\  let b: vec4<f16> = vec4<f16>(2.0h);
        \\  let c: vec2< f16 > = vec2< f16 >(3.0h);
        \\  out[gid.x] = f32(a.x + b.y + c.x);
        \\}
    ;
    var r_good = try wc.check(gpa, good_ws);
    defer r_good.deinit(gpa);
    try std.testing.expect(r_good.isOk());
    try std.testing.expect(r_good.enable_f16);
    try std.testing.expectEqual(@as(usize, 1), r_good.compute_costs.items.len);
    try std.testing.expect(r_good.compute_costs.items[0].peak_live_scalars <= 9);
}

test "wgsl_check enforces enable subgroups; on builtins and @builtin attrs, ignoring user fns" {
    const gpa = std.testing.allocator;
    const bad_call =
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(global_invocation_id) gid: vec3u) {
        \\  out[gid.x] = subgroupAdd(out[gid.x]);
        \\}
    ;
    var r_bad = try wc.check(gpa, bad_call);
    defer r_bad.deinit(gpa);
    try std.testing.expect(!r_bad.isOk());
    try std.testing.expect(r_bad.hasCode(.missing_enable_subgroups));

    const bad_attr =
        \\@group(0) @binding(0) var<storage, read_write> out: array<u32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(subgroup_invocation_id) sid: u32) {
        \\  out[sid] = sid;
        \\}
    ;
    var r_attr = try wc.check(gpa, bad_attr);
    defer r_attr.deinit(gpa);
    try std.testing.expect(!r_attr.isOk());
    try std.testing.expect(r_attr.hasCode(.missing_enable_subgroups));

    const user_fn =
        \\fn subgroupAdd(x: f32) -> f32 { return x + 1.0; }
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(global_invocation_id) gid: vec3u) {
        \\  out[gid.x] = subgroupAdd(out[gid.x]);
        \\}
    ;
    var r_user = try wc.check(gpa, user_fn);
    defer r_user.deinit(gpa);
    try std.testing.expect(r_user.isOk());
    try std.testing.expect(!r_user.hasCode(.missing_enable_subgroups));

    const good =
        \\enable subgroups;
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(global_invocation_id) gid: vec3u) {
        \\  out[gid.x] = subgroupAdd(out[gid.x]);
        \\}
    ;
    var r_good = try wc.check(gpa, good);
    defer r_good.deinit(gpa);
    try std.testing.expect(r_good.isOk());
    try std.testing.expect(r_good.enable_subgroups);
}

test "wgsl_check resolves const exprs, mat*h, 16B rounding, and per-entry-point workgroup SRAM" {
    const gpa = std.testing.allocator;

    // 1. const N = 4097 -> 16388 rounded up to 16400 > 16384
    const const_over =
        \\const N: u32 = 4097u;
        \\var<workgroup> buf: array<f32, N>;
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(local_invocation_index) lid: u32) { buf[lid] = 1.0; out[lid] = buf[lid]; }
    ;
    var r1 = try wc.check(gpa, const_over);
    defer r1.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 16400), r1.workgroup_bytes);
    try std.testing.expect(r1.hasCode(.workgroup_storage_limit));

    // 2. array<f32, 4096 + 1> -> 16400
    const expr_over =
        \\var<workgroup> buf: array<f32, 4096 + 1>;
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(local_invocation_index) lid: u32) { buf[lid] = 1.0; out[lid] = buf[lid]; }
    ;
    var r2 = try wc.check(gpa, expr_over);
    defer r2.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 16400), r2.workgroup_bytes);
    try std.testing.expect(r2.hasCode(.workgroup_storage_limit));

    // 3. array<mat4x4h, 600> -> 600 * 32 = 19200
    const math_over =
        \\enable f16;
        \\var<workgroup> mats: array<mat4x4h, 600>;
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(local_invocation_index) lid: u32) { out[lid] = f32(mats[lid][0][0]); }
    ;
    var r3 = try wc.check(gpa, math_over);
    defer r3.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 19200), r3.workgroup_bytes);
    try std.testing.expect(r3.hasCode(.workgroup_storage_limit));

    // 4. Two independent entry points each using 12,000B must NOT falsely warn (max = 12,000B <= 16,384B)
    const two_eps =
        \\var<workgroup> a: array<f32, 3000>;
        \\var<workgroup> b: array<f32, 3000>;
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn ep_a(@builtin(local_invocation_index) lid: u32) { a[lid] = 1.0; out[lid] = a[lid]; }
        \\@compute @workgroup_size(64)
        \\fn ep_b(@builtin(local_invocation_index) lid: u32) { b[lid] = 2.0; out[lid] = b[lid]; }
    ;
    var r4 = try wc.check(gpa, two_eps);
    defer r4.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 12000), r4.workgroup_bytes);
    try std.testing.expect(!r4.hasCode(.workgroup_storage_limit));

    // 5. Struct containing array<f32, N>, const declared AFTER var<workgroup>, and spaced atomic< i32 >
    const fwd_struct =
        \\struct S { data: array<f32, N>, }
        \\var<workgroup> ws: S;
        \\const N: u32 = 4097u;
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(local_invocation_index) lid: u32) { ws.data[lid] = 1.0; out[lid] = ws.data[lid]; }
    ;
    var r5 = try wc.check(gpa, fwd_struct);
    defer r5.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 16400), r5.workgroup_bytes);
    try std.testing.expect(r5.hasCode(.workgroup_storage_limit));

    const spaced_atomic =
        \\var<workgroup> a: array<atomic< i32 >, 4097>;
        \\@group(0) @binding(0) var<storage, read_write> out: array<i32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(local_invocation_index) lid: u32) { out[lid] = atomicLoad(&a[lid]); }
    ;
    var r6 = try wc.check(gpa, spaced_atomic);
    defer r6.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 16400), r6.workgroup_bytes);
    try std.testing.expect(r6.hasCode(.workgroup_storage_limit));

    // 6. Unused workgroup var shadowed by local `let` must report 0B
    const shadowed =
        \\var<workgroup> buf: array<f32, 4097>;
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(local_invocation_index) lid: u32) { let buf = 1.0; out[lid] = buf; }
    ;
    var r7 = try wc.check(gpa, shadowed);
    defer r7.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 0), r7.workgroup_bytes);
    try std.testing.expect(!r7.hasCode(.workgroup_storage_limit));

    // 7. Chained forward constants + workgroup var used after shadowing `for (var buf = 0u; ...)` loop
    const chain_and_for =
        \\var<workgroup> buf: array<f32, A>;
        \\const A: u32 = B;
        \\const B: u32 = C;
        \\const C: u32 = 4097u;
        \\@group(0) @binding(0) var<storage, read_write> out: array<f32>;
        \\@compute @workgroup_size(64)
        \\fn main(@builtin(local_invocation_index) lid: u32) {
        \\  for (var buf: u32 = 0u; buf < 2u; buf += 1u) { out[lid] = f32(buf); }
        \\  out[lid] = buf[lid];
        \\}
    ;
    var r8 = try wc.check(gpa, chain_and_for);
    defer r8.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 16400), r8.workgroup_bytes);
    try std.testing.expect(r8.hasCode(.workgroup_storage_limit));
}
