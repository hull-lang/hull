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

test "wgsl_compute_perf: low-pressure @compute passes with compute_costs; >64 live scalars warns non-blockingly" {
    const gpa = std.testing.allocator;
    const wgsl =
        \\@group(0) @binding(0) var<storage, read_write> buf: array<vec4<f32>>;
        \\@compute @workgroup_size(64)
        \\fn cs_light(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  let i = gid.x;
        \\  let v = buf[i];
        \\  buf[i] = v * 2.0 + vec4<f32>(1.0);
        \\}
        \\fn helper_mats(a: mat4x4<f32>) -> mat4x4<f32> {
        \\  let b: mat4x4<f32> = a * a;
        \\  let c: mat4x4<f32> = b + a;
        \\  return c;
        \\}
        \\@compute @workgroup_size(64)
        \\fn cs_heavy(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  let i = gid.x;
        \\  let m0: mat4x4<f32> = mat4x4<f32>(buf[i], buf[i + 1u], buf[i + 2u], buf[i + 3u]);
        \\  let m1: mat4x4<f32> = m0 * 2.0;
        \\  let m2: mat4x4<f32> = m1 + m0;
        \\  let m3: mat4x4<f32> = helper_mats(m2);
        \\  let m4: mat4x4<f32> = m3 + m2 + m1 + m0;
        \\  buf[i] = m4[0] + m3[0] + m2[0] + m1[0] + m0[0];
        \\}
    ;
    var rep = try wchk.check(gpa, wgsl);
    defer rep.deinit(gpa);

    try std.testing.expect(rep.isOk());
    try std.testing.expectEqual(@as(usize, 2), rep.compute_costs.items.len);
    const light = rep.compute_costs.items[0];
    try std.testing.expectEqualStrings("cs_light", light.name);
    try std.testing.expect(light.peak_live_scalars <= 16);
    try std.testing.expect(light.alu_ops >= 2);
    try std.testing.expect(light.mem_ops >= 2);

    const heavy = rep.compute_costs.items[1];
    try std.testing.expectEqualStrings("cs_heavy", heavy.name);
    try std.testing.expect(heavy.peak_live_scalars > 64);
    try std.testing.expect(rep.hasCode(.compute_reg_pressure));
    var warn_count: usize = 0;
    for (rep.diagnostics.items) |d| {
        if (d.code == .compute_reg_pressure) {
            try std.testing.expectEqual(wchk.Severity.warning, d.severity);
            warn_count += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 1), warn_count);
}

test "P1-5: helper call deduplicates live caller struct params AND parenthesized/call initializers infer exact widths" {
    const gpa = std.testing.allocator;
    const wgsl =
        \\struct Elem {
        \\  a0: vec4<f32>, a1: vec4<f32>, a2: vec4<f32>, a3: vec4<f32>,
        \\  b0: vec4<f32>, b1: vec4<f32>, b2: vec4<f32>, b3: vec4<f32>,
        \\}
        \\@group(0) @binding(0) var<storage, read_write> elems: array<Elem>;
        \\@group(0) @binding(1) var<storage, read_write> out_v: array<vec4<f32>>;
        \\fn get_corner(e: Elem, c: u32) -> vec3<f32> {
        \\  let p = (e.a0.xyz + e.b0.xyz) * 0.5;
        \\  return p + vec3<f32>(f32(c));
        \\}
        \\@compute @workgroup_size(64)
        \\fn update_vel(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  let i = gid.x;
        \\  let e = elems[i];
        \\  let p = get_corner(e, i);
        \\  let q = (e.a1 + e.b1) * 0.5;
        \\  let r = vec4<f32>(p, q.w);
        \\  out_v[i] = r + q;
        \\}
        \\@compute @workgroup_size(64)
        \\fn check_widths(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  let i = gid.x;
        \\  let a = out_v[i];
        \\  let b = out_v[i + 1u];
        \\  let sum = (a + b) * 0.5;
        \\  let v = vec4<f32>(1.0, 2.0, 3.0, 4.0);
        \\  out_v[i] = sum + v + a + b;
        \\}
    ;
    var rep = try wchk.check(gpa, wgsl);
    defer rep.deinit(gpa);

    try std.testing.expect(rep.isOk());
    try std.testing.expectEqual(@as(usize, 2), rep.compute_costs.items.len);
    const upd = rep.compute_costs.items[0];
    try std.testing.expectEqualStrings("update_vel", upd.name);
    // `e` (32 scalars) must NOT be double-counted inside `get_corner(e, i)` -> stays well under 64!
    try std.testing.expect(upd.peak_live_scalars <= 64);
    try std.testing.expect(!rep.hasCode(.compute_reg_pressure));

    const widths = rep.compute_costs.items[1];
    try std.testing.expectEqualStrings("check_widths", widths.name);
    // i(1) + a(4) + b(4) + sum(4) + v(4) = 17 scalars (not 1+4+4+1+1 = 11!)
    try std.testing.expect(widths.peak_live_scalars >= 17);
}

test "wgsl_compute_perf: a block-local in a loop body is dead after its block, an outer local lives to the loop end" {
    const gpa = std.testing.allocator;
    const wgsl =
        \\@group(0) @binding(0) var<storage, read_write> buf: array<vec4<f32>>;
        \\@compute @workgroup_size(64)
        \\fn blocks(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  for (var j = 0u; j < 64u; j += 2u) {
        \\    { let m: mat4x4<f32> = mat4x4<f32>(buf[j], buf[j], buf[j], buf[j]); let n: mat4x4<f32> = m * 2.0; buf[j] = n[0]; }
        \\    { let m: mat4x4<f32> = mat4x4<f32>(buf[j], buf[j], buf[j], buf[j]); let n: mat4x4<f32> = m * 3.0; buf[j] = n[0]; }
        \\    { let m: mat4x4<f32> = mat4x4<f32>(buf[j], buf[j], buf[j], buf[j]); let n: mat4x4<f32> = m * 4.0; buf[j] = n[0]; }
        \\  }
        \\}
        \\@compute @workgroup_size(64)
        \\fn carried(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  var a: mat4x4<f32> = mat4x4<f32>(buf[0], buf[1], buf[2], buf[3]);
        \\  var b: mat4x4<f32> = a * 2.0;
        \\  var c: mat4x4<f32> = b * 2.0;
        \\  for (var j = 0u; j < 64u; j += 1u) {
        \\    { a = a + b; b = b + c; c = c + a; }
        \\    { let m: mat4x4<f32> = mat4x4<f32>(buf[j], buf[j], buf[j], buf[j]); buf[j] = m[0]; }
        \\  }
        \\  buf[gid.x] = a[0];
        \\}
    ;
    var rep = try wchk.check(gpa, wgsl);
    defer rep.deinit(gpa);

    try std.testing.expect(rep.isOk());
    try std.testing.expectEqual(@as(usize, 2), rep.compute_costs.items.len);
    // Two live 16-scalar matrices, plus `j` and the parameter. Not six matrices.
    const blocks = rep.compute_costs.items[0].peak_live_scalars;
    try std.testing.expect(blocks >= 33 and blocks <= 40);
    // `a`, `b`, and `c` stay live for the next pass while the second block runs.
    const carried = rep.compute_costs.items[1].peak_live_scalars;
    try std.testing.expect(carried >= 65);
    try std.testing.expect(rep.hasCode(.compute_reg_pressure));
}

test "wgsl_compute_perf: peak_line and peak_live_vars attribute register pressure across helpers and in warning message" {
    const gpa = std.testing.allocator;
    const wgsl =
        \\@group(0) @binding(0) var<storage, read_write> buf: array<vec4<f32>>;
        \\fn helper_mats(a: mat4x4<f32>) -> mat4x4<f32> {
        \\  let hb: mat4x4<f32> = a * a;
        \\  let hc: mat4x4<f32> = hb + a;
        \\  return hc;
        \\}
        \\@compute @workgroup_size(64)
        \\fn cs_heavy(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  let idx = gid.x;
        \\  let m0: mat4x4<f32> = mat4x4<f32>(buf[idx], buf[idx + 1u], buf[idx + 2u], buf[idx + 3u]);
        \\  let m1: mat4x4<f32> = m0 * 2.0;
        \\  let m2: mat4x4<f32> = m1 + m0;
        \\  let m3: mat4x4<f32> = helper_mats(m2);
        \\  buf[idx] = m3[0] + m2[0] + m1[0] + m0[0];
        \\}
    ;
    var rep = try wchk.check(gpa, wgsl);
    defer rep.deinit(gpa);

    try std.testing.expect(rep.isOk());
    try std.testing.expectEqual(@as(usize, 1), rep.compute_costs.items.len);
    const cc = &rep.compute_costs.items[0];
    try std.testing.expectEqualStrings("cs_heavy", cc.name);
    try std.testing.expect(cc.peak_live_scalars > 64);
    // Peak occurs inside `helper_mats` at line 4 (`let hc = hb + a;`), with caller m0/m1/idx + callee a/hb/hc live.
    try std.testing.expectEqual(@as(u32, 4), cc.peak_line);
    try std.testing.expectEqualStrings("helper_mats", cc.peak_fn);
    const vars = cc.peakLiveVars();
    try std.testing.expect(vars.len >= 5);
    var saw_m0 = false;
    var saw_hb = false;
    var saw_hc = false;
    for (vars) |vn| {
        if (std.mem.eql(u8, vn, "m0")) saw_m0 = true;
        if (std.mem.eql(u8, vn, "hb")) saw_hb = true;
        if (std.mem.eql(u8, vn, "hc")) saw_hc = true;
    }
    try std.testing.expect(saw_m0 and saw_hb and saw_hc);

    var checked_warn = false;
    for (rep.diagnostics.items) |d| {
        if (d.code == .compute_reg_pressure) {
            try std.testing.expect(std.mem.indexOf(u8, d.message, "at line 4") != null);
            try std.testing.expect(std.mem.indexOf(u8, d.message, "in fn 'helper_mats'") != null);
            try std.testing.expect(std.mem.indexOf(u8, d.message, "top live vars:") != null);
            try std.testing.expect(std.mem.indexOf(u8, d.message, "m0") != null);
            checked_warn = true;
        }
    }
    try std.testing.expect(checked_warn);
}

test "wgsl_compute_perf: 512 locals + 512 helper calls stays strictly O(N) memory (< 2 MB peak)" {
    const base_gpa = std.testing.allocator;
    var wgsl: std.ArrayList(u8) = .empty;
    defer wgsl.deinit(base_gpa);
    try wgsl.appendSlice(base_gpa,
        \\@group(0) @binding(0) var<storage, read_write> buf: array<f32>;
        \\fn bump(x: f32) -> f32 { let t = x + 1.0; return t * 0.5; }
        \\@compute @workgroup_size(64)
        \\fn cs_many(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  let idx = gid.x;
        \\  var acc: f32 = 0.0;
        \\
    );
    const N: usize = 512;
    for (0..N) |i| {
        try wgsl.print(base_gpa, "  let v{d}: f32 = buf[idx + {d}u];\n", .{ i, i });
    }
    for (0..N) |i| {
        try wgsl.print(base_gpa, "  acc = acc + bump(v{d});\n", .{i});
    }
    try wgsl.appendSlice(base_gpa, "  buf[idx] = acc;\n}\n");

    const PeakTracker = struct {
        backing: std.mem.Allocator,
        live: usize = 0,
        peak: usize = 0,

        fn allocator(self: *@This()) std.mem.Allocator {
            return .{ .ptr = self, .vtable = &.{ .alloc = allocFn, .resize = resizeFn, .remap = remapFn, .free = freeFn } };
        }
        fn allocFn(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const ptr = self.backing.rawAlloc(len, alignment, ret_addr) orelse return null;
            self.live += len;
            if (self.live > self.peak) self.peak = self.live;
            return ptr;
        }
        fn resizeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) bool {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            if (!self.backing.rawResize(memory, alignment, new_len, ret_addr)) return false;
            self.live = self.live - memory.len + new_len;
            if (self.live > self.peak) self.peak = self.live;
            return true;
        }
        fn remapFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ret_addr: usize) ?[*]u8 {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            const ptr = self.backing.rawRemap(memory, alignment, new_len, ret_addr) orelse return null;
            self.live = self.live - memory.len + new_len;
            if (self.live > self.peak) self.peak = self.live;
            return ptr;
        }
        fn freeFn(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ret_addr: usize) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.backing.rawFree(memory, alignment, ret_addr);
            self.live -= memory.len;
        }
    };

    var tracker: PeakTracker = .{ .backing = base_gpa };
    var rep = try wchk.check(tracker.allocator(), wgsl.items);
    defer rep.deinit(tracker.allocator());

    try std.testing.expect(rep.isOk());
    try std.testing.expectEqual(@as(usize, 1), rep.compute_costs.items.len);
    const cc = &rep.compute_costs.items[0];
    try std.testing.expect(cc.peak_live_scalars >= 512);
    try std.testing.expectEqual(@as(usize, 32), cc.peakLiveVars().len);
    // O(N) peak allocation must stay well below 2 MB (was >6 MB / 26.7 MB at N=1024 before fix).
    try std.testing.expect(tracker.peak < 2 * 1024 * 1024);
}

test "wgsl_compute_perf: sequential dead bindings inside a loop do not accumulate across phases" {
    const wgsl =
        \\@group(0) @binding(0) var<storage, read_write> buf: array<vec4<f32>>;
        \\@compute @workgroup_size(64)
        \\fn sequential_phases(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  var acc: vec4<f32> = vec4<f32>(0.0);
        \\  for (var st = 0u; st < 8u; st += 1u) {
        \\    let p0: mat4x4<f32> = mat4x4<f32>(buf[0], buf[1], buf[2], buf[3]); let p1: mat4x4<f32> = p0 * 2.0; acc += p1[0];
        \\    let q0: mat4x4<f32> = mat4x4<f32>(buf[4], buf[5], buf[6], buf[7]); let q1: mat4x4<f32> = q0 * 3.0; acc += q1[0];
        \\    let r0: mat4x4<f32> = mat4x4<f32>(buf[8], buf[9], buf[10], buf[11]); let r1: mat4x4<f32> = r0 * 4.0; acc += r1[0];
        \\  }
        \\  buf[gid.x] = acc;
        \\}
    ;
    var rep = try wchk.check(std.testing.allocator, wgsl);
    defer rep.deinit(std.testing.allocator);
    try std.testing.expect(rep.isOk() and !rep.hasCode(.compute_reg_pressure));
    try std.testing.expectEqual(@as(usize, 1), rep.compute_costs.items.len);
    const peak = rep.compute_costs.items[0].peak_live_scalars;
    try std.testing.expect(peak >= 36 and peak <= 44);
}
