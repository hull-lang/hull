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

fn checkOnce(gpa: std.mem.Allocator) !void {
    var rep = try wgsl_check.check(gpa, WGSL);
    rep.deinit(gpa);
}

test "wgsl_check frees struct members on each allocation failure" {
    try std.testing.checkAllAllocationFailures(std.testing.allocator, checkOnce, .{});
}
