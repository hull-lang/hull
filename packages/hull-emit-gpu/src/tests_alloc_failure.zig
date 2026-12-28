//! Fails each allocation of the WGSL checker in turn. Each failure must return
//! OutOfMemory and free all that was allocated before it.

const std = @import("std");
const wgsl_check = @import("wgsl_check.zig");

const WGSL =
    \\struct Params { scale: f32, count: u32 }
    \\@group(0) @binding(0) var<uniform> params: Params;
    \\@group(0) @binding(1) var<storage, read_write> cells: array<f32>;
    \\@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id: vec3u) {
    \\  if (id.x < params.count) { cells[id.x] = cells[id.x] * params.scale; }
    \\}
;

const SPIN_WGSL =
    \\const WG: u32 = 64u;
    \\@group(0) @binding(0) var<storage, read_write> flags: array<atomic<u32>>;
    \\fn is_ready(i: u32) -> bool { return atomicLoad(&flags[i]) != 0u; }
    \\@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
    \\  { const S: u32 = 2u; for (var p: u32 = 0u; p < 128u; p += S) { _ = atomicLoad(&flags[p]); } }
    \\  for (var p: u32 = id.x; p < 256u; p += WG) { _ = atomicLoad(&flags[p]); }
    \\  while (!is_ready(id.x)) {}
    \\}
;

const HEAVY_COMPUTE_WGSL =
    \\@group(0) @binding(0) var<storage, read_write> buf: array<vec4<f32>>;
    \\fn helper_mats(a: mat4x4<f32>) -> mat4x4<f32> {
    \\  let hb: mat4x4<f32> = a * a;
    \\  let hc: mat4x4<f32> = hb + a;
    \\  return hc;
    \\}
    \\@compute @workgroup_size(64) fn cs_heavy(@builtin(global_invocation_id) gid: vec3<u32>) {
    \\  let idx = gid.x;
    \\  let m0: mat4x4<f32> = mat4x4<f32>(buf[idx], buf[idx + 1u], buf[idx + 2u], buf[idx + 3u]);
    \\  let m1: mat4x4<f32> = m0 * 2.0;
    \\  let m2: mat4x4<f32> = m1 + m0;
    \\  let m3: mat4x4<f32> = helper_mats(m2);
    \\  buf[idx] = m3[0] + m2[0] + m1[0] + m0[0];
    \\}
;

fn checkOnce(gpa: std.mem.Allocator) !void {
    var rep = try wgsl_check.check(gpa, WGSL);
    rep.deinit(gpa);
}

fn checkSpinOnce(gpa: std.mem.Allocator) !void {
    var rep = try wgsl_check.check(gpa, SPIN_WGSL);
    rep.deinit(gpa);
}

fn checkHeavyComputeOnce(gpa: std.mem.Allocator) !void {
    var rep = try wgsl_check.check(gpa, HEAVY_COMPUTE_WGSL);
    rep.deinit(gpa);
}

test "wgsl_check frees struct members on each allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkOnce, .{});
}

test "wgsl_check spin-wait pass frees all allocations on each allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkSpinOnce, .{});
}

test "wgsl_check compute reg-pressure pass frees all allocations on each allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkHeavyComputeOnce, .{});
}
