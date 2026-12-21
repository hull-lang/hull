//! Unit tests for `wgsl_perf.zig` (static GPU fragment-cost & loop-hazard lints).

const std = @import("std");
const gpu = @import("root.zig");
const wchk = gpu.wgsl_check;

test "wgsl_perf: unconditional 20-tap fragment triggers frag_tap_budget warning while isOk() stays true" {
    const gpa = std.testing.allocator;
    const heavy_frag =
        \\@group(0) @binding(0) var tex: texture_2d<f32>;
        \\@group(0) @binding(1) var smp: sampler;
        \\fn tap4(uv: vec2<f32>) -> vec4<f32> {
        \\  var s = textureSampleLevel(tex, smp, uv, 0.0);
        \\  s += textureSampleLevel(tex, smp, uv + vec2<f32>(0.01, 0.0), 0.0);
        \\  s += textureSampleLevel(tex, smp, uv + vec2<f32>(0.0, 0.01), 0.0);
        \\  s += textureSampleLevel(tex, smp, uv + vec2<f32>(0.01, 0.01), 0.0);
        \\  return s;
        \\}
        \\@fragment
        \\fn fs_heavy(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
        \\  var acc = tap4(uv);
        \\  acc += tap4(uv * 2.0);
        \\  acc += tap4(uv * 3.0);
        \\  acc += tap4(uv * 4.0);
        \\  acc += tap4(uv * 5.0);
        \\  return acc * 0.05;
        \\}
    ;
    var rep = try wchk.check(gpa, heavy_frag);
    defer rep.deinit(gpa);

    try std.testing.expect(rep.isOk());
    try std.testing.expect(rep.hasCode(.frag_tap_budget));
    try std.testing.expectEqual(@as(usize, 1), rep.frag_costs.items.len);
    const fc = rep.frag_costs.items[0];
    try std.testing.expectEqualStrings("fs_heavy", fc.name);
    try std.testing.expectEqual(@as(u32, 20), fc.unconditional_taps);
    try std.testing.expectEqual(@as(u32, 20), fc.total_taps);
    try std.testing.expectEqual(@as(u32, 0), fc.loop_samples);
    for (rep.diagnostics.items) |d| {
        if (d.code == .frag_tap_budget) try std.testing.expectEqual(wchk.Severity.warning, d.severity);
    }
}

test "wgsl_perf: branch-guarded textureSampleGrad/textureSampleLevel do not count as unconditional taps" {
    const gpa = std.testing.allocator;
    const guarded_frag =
        \\@group(0) @binding(0) var tex: texture_2d<f32>;
        \\@group(0) @binding(1) var smp: sampler;
        \\fn hex3(uv: vec2<f32>, dx: vec2<f32>, dy: vec2<f32>) -> vec4<f32> {
        \\  let a = textureSampleGrad(tex, smp, uv, dx, dy);
        \\  let b = textureSampleGrad(tex, smp, uv + vec2<f32>(0.1), dx, dy);
        \\  let c = textureSampleGrad(tex, smp, uv + vec2<f32>(0.2), dx, dy);
        \\  return (a + b + c) / 3.0;
        \\}
        \\@fragment
        \\fn fs_guarded(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
        \\  let dx = dpdx(uv);
        \\  let dy = dpdy(uv);
        \\  var col = textureSampleLevel(tex, smp, uv, 0.0);
        \\  if uv.x > 0.2 {
        \\    col += hex3(uv, dx, dy);
        \\    col += hex3(uv * 2.0, dx, dy);
        \\    col += hex3(uv * 3.0, dx, dy);
        \\    col += hex3(uv * 4.0, dx, dy);
        \\    col += hex3(uv * 5.0, dx, dy);
        \\    col += hex3(uv * 6.0, dx, dy);
        \\  }
        \\  return col;
        \\}
    ;
    var rep = try wchk.check(gpa, guarded_frag);
    defer rep.deinit(gpa);

    try std.testing.expect(rep.isOk());
    try std.testing.expect(!rep.hasCode(.frag_tap_budget));
    try std.testing.expectEqual(@as(usize, 1), rep.frag_costs.items.len);
    const fc = rep.frag_costs.items[0];
    try std.testing.expectEqual(@as(u32, 1), fc.unconditional_taps);
    try std.testing.expectEqual(@as(u32, 19), fc.total_taps);
}

test "wgsl_perf: mat4 * vec4 inside fragment for-loop (direct or helper) triggers frag_loop_mat_mul, mat2x2 does not" {
    const gpa = std.testing.allocator;
    const loop_mat_wgsl =
        \\struct Scene { light_vp: mat4x4<f32>, }
        \\@group(0) @binding(0) var<uniform> scene: Scene;
        \\fn project_pt(p: vec3<f32>) -> vec4<f32> {
        \\  return scene.light_vp * vec4<f32>(p, 1.0);
        \\}
        \\@fragment
        \\fn fs_raymarch(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
        \\  var acc = vec4<f32>(0.0);
        \\  let rot = mat2x2<f32>(0.8, 0.6, -0.6, 0.8);
        \\  var q = uv;
        \\  for (var i = 0; i < 8; i = i + 1) {
        \\    q = rot * q;
        \\    let lp = scene.light_vp * vec4<f32>(q, f32(i), 1.0);
        \\    let lp2 = project_pt(vec3<f32>(q, f32(i)));
        \\    acc += lp + lp2;
        \\  }
        \\  return acc;
        \\}
    ;
    var rep = try wchk.check(gpa, loop_mat_wgsl);
    defer rep.deinit(gpa);

    try std.testing.expect(rep.isOk());
    try std.testing.expect(rep.hasCode(.frag_loop_mat_mul));
    var mat_warns: usize = 0;
    for (rep.diagnostics.items) |d| {
        if (d.code == .frag_loop_mat_mul) {
            try std.testing.expectEqual(wchk.Severity.warning, d.severity);
            mat_warns += 1;
        }
    }
    // Direct multiply inside loop + helper multiply reachable from loop = 2 warnings (mat2x2 NOT flagged)
    try std.testing.expectEqual(@as(usize, 2), mat_warns);
}

test "wgsl_perf: textureSample inside fragment loop triggers frag_loop_sample; textureSampleLevel does not" {
    const gpa = std.testing.allocator;
    const loop_samp_wgsl =
        \\diagnostic(off, derivative_uniformity);
        \\@group(0) @binding(0) var tex: texture_2d<f32>;
        \\@group(0) @binding(1) var smp: sampler;
        \\@fragment
        \\fn fs_loop_bad(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
        \\  var acc = vec4<f32>(0.0);
        \\  for (var i = 0; i < 4; i = i + 1) {
        \\    acc += textureSample(tex, smp, uv + vec2<f32>(f32(i) * 0.01));
        \\  }
        \\  return acc;
        \\}
        \\@fragment
        \\fn fs_loop_ok(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
        \\  var acc = vec4<f32>(0.0);
        \\  for (var i = 0; i < 4; i = i + 1) {
        \\    acc += textureSampleLevel(tex, smp, uv + vec2<f32>(f32(i) * 0.01), 0.0);
        \\  }
        \\  return acc;
        \\}
    ;
    var rep = try wchk.check(gpa, loop_samp_wgsl);
    defer rep.deinit(gpa);

    try std.testing.expect(rep.isOk());
    try std.testing.expect(rep.hasCode(.frag_loop_sample));
    var samp_warns: usize = 0;
    for (rep.diagnostics.items) |d| {
        if (d.code == .frag_loop_sample) {
            try std.testing.expectEqual(wchk.Severity.warning, d.severity);
            samp_warns += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 1), samp_warns);
    try std.testing.expectEqual(@as(usize, 2), rep.frag_costs.items.len);
    try std.testing.expectEqual(@as(u32, 1), rep.frag_costs.items[0].loop_samples);
    try std.testing.expectEqual(@as(u32, 1), rep.frag_costs.items[1].loop_samples);
}
