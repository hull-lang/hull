//! Fails each allocation of `emitWgslRustBindings` in turn. Each failure must
//! return OutOfMemory and free all that was allocated before it.

const std = @import("std");
const emit_gpu = @import("hull_emit_gpu");
const rust_wgsl_bindings = @import("rust_wgsl_bindings.zig");

const WGSL =
    \\struct Params { scale: f32, count: u32 }
    \\@group(0) @binding(0) var<uniform> params: Params;
    \\@group(0) @binding(1) var<storage, read_write> cells: array<f32>;
    \\@compute @workgroup_size(8) fn main(@builtin(global_invocation_id) id: vec3u) {
    \\  if (id.x < params.count) { cells[id.x] = cells[id.x] * params.scale; }
    \\}
;

const WGSL_NO_ENTRY_POINT =
    \\struct Params { scale: f32, count: u32 }
    \\@group(0) @binding(0) var<uniform> params: Params;
    \\@group(0) @binding(1) var<storage, read_write> cells: array<f32>;
;

fn emitOnce(gpa: std.mem.Allocator, report: *const emit_gpu.wgsl_check.CheckReport) !void {
    gpa.free(try rust_wgsl_bindings.emitWgslRustBindings(gpa, report));
}

test "emitWgslRustBindings frees constant names on each allocation failure" {
    const gpa = std.testing.allocator;
    for ([_][]const u8{ WGSL, WGSL_NO_ENTRY_POINT }) |wgsl| {
        var report = try emit_gpu.wgsl_check.check(gpa, wgsl);
        defer report.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 2), report.binding_list.items.len);
        try std.testing.checkAllAllocationFailures(gpa, emitOnce, .{&report});
    }
}
