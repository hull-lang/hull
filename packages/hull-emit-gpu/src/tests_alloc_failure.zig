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
    \\@group(0) @binding(0) var<storage, read_write> flags: array<atomic<u32>>;
    \\fn is_ready(i: u32) -> bool { return atomicLoad(&flags[i]) != 0u; }
    \\@compute @workgroup_size(64) fn main(@builtin(global_invocation_id) id: vec3u) {
    \\  while (!is_ready(id.x)) {}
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

test "wgsl_check frees struct members on each allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkOnce, .{});
}

test "wgsl_check spin-wait pass frees all allocations on each allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkSpinOnce, .{});
}
