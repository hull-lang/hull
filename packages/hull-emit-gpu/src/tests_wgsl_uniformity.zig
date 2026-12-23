//! `derivative_uniformity` tests for `wgsl_uniformity.zig`. Tint accepts every shader in `accepted` and
//! rejects every shader in `rejected`.

const std = @import("std");
const wchk = @import("wgsl_check.zig");

test "wgsl_check: derivative_uniformity flags divergent textureSample/dpdx and respects diagnostic(off)" {
    const gpa = std.testing.allocator;
    const divergent =
        \\@group(0) @binding(0) var tex: texture_2d<f32>;
        \\@group(0) @binding(1) var smp: sampler;
        \\@fragment fn fs_bad(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
        \\  if (uv.x > 0.5) {
        \\    let s = textureSample(tex, smp, uv);
        \\    let d = dpdx(uv.x);
        \\    return s + vec4<f32>(d);
        \\  }
        \\  return vec4<f32>(0.0);
        \\}
    ;
    var r1 = try wchk.check(gpa, divergent);
    defer r1.deinit(gpa);
    try std.testing.expect(!r1.isOk());
    try std.testing.expect(r1.hasCode(.derivative_uniformity));
    try std.testing.expectEqual(@as(usize, 2), r1.diagnostics.items.len);
    try std.testing.expectEqual(@as(u32, 5), r1.diagnostics.items[0].line);
    try std.testing.expectEqual(@as(u32, 6), r1.diagnostics.items[1].line);

    const suppressed_mod = "diagnostic(off, derivative_uniformity);\n" ++ divergent;
    var r2 = try wchk.check(gpa, suppressed_mod);
    defer r2.deinit(gpa);
    try std.testing.expect(r2.isOk());

    const suppressed_fn =
        \\@group(0) @binding(0) var tex: texture_2d<f32>;
        \\@group(0) @binding(1) var smp: sampler;
        \\@fragment @diagnostic(off, derivative_uniformity)
        \\fn fs_ok(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
        \\  for (var i = 0; i < 4; i++) {
        \\    let _w = fwidth(uv.y);
        \\  }
        \\  return vec4<f32>(0.0);
        \\}
    ;
    var r3 = try wchk.check(gpa, suppressed_fn);
    defer r3.deinit(gpa);
    try std.testing.expect(r3.isOk());
}

const TEX =
    \\struct U { mode: u32, cut: f32 }
    \\@group(0) @binding(0) var tex: texture_2d<f32>;
    \\@group(0) @binding(1) var smp: sampler;
    \\@group(0) @binding(2) var<uniform> u: U;
    \\var<private> seed: f32;
    \\
;

const rejected = [_]struct { name: []const u8, line: u32, body: []const u8 }{
    .{ .name = "return depends on a fragment input", .line = 8, .body =
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    \\  if (uv.x < 0.1) { return vec4<f32>(0.0); }
    \\  return vec4<f32>(fwidth(uv.x));
    \\}
    },
    .{ .name = "return depends on a local that is derived from an input", .line = 11, .body =
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    \\  let d = length(uv) - u.cut;
    \\  var skip = false;
    \\  if (d > 0.0) { skip = true; }
    \\  if (skip) { return vec4<f32>(0.0); }
    \\  return textureSample(tex, smp, uv);
    \\}
    },
    .{ .name = "return in an else arm", .line = 8, .body =
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    \\  if (uv.x < 0.1) { seed = 1.0; } else { return vec4<f32>(0.0); }
    \\  return vec4<f32>(dpdx(uv.x));
    \\}
    },
    .{ .name = "return in a loop", .line = 10, .body =
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    \\  for (var i = 0; i < 4; i++) {
    \\    if (uv.x < f32(i)) { return vec4<f32>(0.0); }
    \\  }
    \\  return vec4<f32>(dpdyFine(uv.y));
    \\}
    },
    .{ .name = "return depends on a texture sample", .line = 9, .body =
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    \\  let c = textureSample(tex, smp, vec2<f32>(u.cut));
    \\  if (c.a < 0.5) { return c; }
    \\  return textureSample(tex, smp, uv);
    \\}
    },
    .{ .name = "return in a helper that receives an input", .line = 8, .body =
    \\fn edge(d: f32) -> f32 {
    \\  if (d > 1.0) { return 0.0; }
    \\  return fwidth(d);
    \\}
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> { return vec4<f32>(edge(uv.x)); }
    },
    .{ .name = "input is stored through a pointer argument", .line = 11, .body =
    \\fn put(p: ptr<function, f32>, v: f32) { *p = v; }
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    \\  var a = 0.0;
    \\  put(&a, uv.x);
    \\  if (a > 0.5) { return vec4<f32>(0.0); }
    \\  return textureSample(tex, smp, uv);
    \\}
    },
    .{ .name = "input is stored through a local pointer", .line = 11, .body =
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    \\  var a = 0.0;
    \\  let p = &a;
    \\  *p = uv.x;
    \\  if (a > 0.5) { return vec4<f32>(0.0); }
    \\  return textureSample(tex, smp, uv);
    \\}
    },
    .{ .name = "helper is called after the return", .line = 6, .body =
    \\fn edge(d: f32) -> f32 { return fwidth(d); }
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    \\  if (uv.x < 0.1) { return vec4<f32>(0.0); }
    \\  return vec4<f32>(edge(uv.y));
    \\}
    },
};

const accepted = [_]struct { name: []const u8, body: []const u8 }{
    .{ .name = "conditional discard keeps control flow uniform", .body =
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    \\  if (uv.x < 0.1) { discard; }
    \\  return textureSample(tex, smp, uv) + vec4<f32>(fwidth(uv.x));
    \\}
    },
    .{ .name = "return depends only on a uniform", .body =
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    \\  let is_off = u.mode == 0u;
    \\  if (is_off) { return vec4<f32>(uv, 0.0, 1.0); }
    \\  return textureSample(tex, smp, uv);
    \\}
    },
    .{ .name = "derivative before the return", .body =
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    \\  let w = fwidth(uv.x);
    \\  if (uv.x < 0.1) { return vec4<f32>(0.0); }
    \\  return vec4<f32>(w);
    \\}
    },
    .{ .name = "return in a helper does not affect its caller", .body =
    \\fn ramp(d: f32) -> f32 {
    \\  if (d > 1.0) { return 0.0; }
    \\  return d;
    \\}
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    \\  let r = ramp(uv.x);
    \\  return textureSample(tex, smp, uv) * r;
    \\}
    },
    .{ .name = "explicit level after the return", .body =
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    \\  if (uv.x < 0.1) { return vec4<f32>(0.0); }
    \\  return textureSampleLevel(tex, smp, uv, 0.0);
    \\}
    },
    .{ .name = "uniform local shadows an input", .body =
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    \\  { let d = uv.x; seed = d; }
    \\  { let uv = u.cut; let d = uv; if (d > 1.0) { return vec4<f32>(0.0); } }
    \\  return textureSample(tex, smp, uv);
    \\}
    },
    .{ .name = "break in a loop does not affect later code", .body =
    \\@fragment fn fs(@location(0) uv: vec2<f32>) -> @location(0) vec4<f32> {
    \\  for (var i = 0; i < 4; i++) { if (uv.x < f32(i)) { break; } }
    \\  return textureSample(tex, smp, uv);
    \\}
    },
};

test "derivative_uniformity rejects derivatives after a non-uniform return" {
    const gpa = std.testing.allocator;
    inline for (rejected) |c| {
        var rep = try wchk.check(gpa, TEX ++ c.body);
        defer rep.deinit(gpa);
        errdefer std.debug.print("case: {s}\n", .{c.name});
        try std.testing.expectEqual(@as(usize, 1), rep.diagnostics.items.len);
        try std.testing.expectEqual(wchk.Code.derivative_uniformity, rep.diagnostics.items[0].code);
        try std.testing.expectEqual(c.line, rep.diagnostics.items[0].line);

        var off = try wchk.check(gpa, "diagnostic(off, derivative_uniformity);\n" ++ TEX ++ c.body);
        defer off.deinit(gpa);
        try std.testing.expect(off.isOk());
    }
}

test "derivative_uniformity accepts discard, uniform returns, and hoisted derivatives" {
    const gpa = std.testing.allocator;
    inline for (accepted) |c| {
        var rep = try wchk.check(gpa, TEX ++ c.body);
        defer rep.deinit(gpa);
        errdefer std.debug.print("case: {s}\n", .{c.name});
        try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);
    }
}

test "compute barrier uniformity rejects non-uniform workgroupBarrier/storageBarrier and allows uniform barriers" {
    const gpa = std.testing.allocator;
    const bad_barriers = [_][]const u8{
        // Branch conditioned on global_invocation_id
        \\@compute @workgroup_size(64)
        \\fn cs_div_gid(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  if (gid.x < 32u) { workgroupBarrier(); }
        \\}
        ,
        // Else arm conditioned on local_invocation_id
        \\@compute @workgroup_size(64)
        \\fn cs_div_lid(@builtin(local_invocation_id) lid: vec3<u32>) {
        \\  if (lid.x == 0u) { let a = 1u; _ = a; } else { storageBarrier(); }
        \\}
        ,
        // Barrier after non-uniform early return
        \\@compute @workgroup_size(64)
        \\fn cs_early_ret(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  if (gid.x >= 100u) { return; }
        \\  workgroupBarrier();
        \\}
        ,
        // Barrier inside helper called from non-uniform branch (not suppressed by derivative_uniformity)
        \\diagnostic(off, derivative_uniformity);
        \\fn sync_step() { workgroupBarrier(); }
        \\@compute @workgroup_size(64)
        \\fn cs_helper(@builtin(local_invocation_index) li: u32) {
        \\  if (li < 16u) { sync_step(); }
        \\}
        ,
    };
    for (bad_barriers) |src| {
        var rep = try wchk.check(gpa, src);
        defer rep.deinit(gpa);
        try std.testing.expect(!rep.isOk());
        try std.testing.expect(rep.hasCode(.barrier_uniformity));
    }

    const ok_barriers =
        \\struct U { mode: u32, steps: u32 }
        \\@group(0) @binding(0) var<uniform> u: U;
        \\@group(0) @binding(1) var<storage, read_write> out: array<f32>;
        \\var<workgroup> tile: array<f32, 64>;
        \\@compute @workgroup_size(64)
        \\fn cs_reduce(
        \\  @builtin(workgroup_id) wg: vec3<u32>,
        \\  @builtin(local_invocation_id) lid: vec3<u32>,
        \\) {
        \\  tile[lid.x] = out[lid.x];
        \\  workgroupBarrier();
        \\  if (u.mode == 1u && wg.x == 0u) {
        \\    for (var s = 32u; s > 0u; s >>= 1u) {
        \\      if (lid.x < s) { tile[lid.x] += tile[lid.x + s]; }
        \\      workgroupBarrier();
        \\    }
        \\    storageBarrier();
        \\  }
        \\}
    ;
    var r_ok = try wchk.check(gpa, ok_barriers);
    defer r_ok.deinit(gpa);
    try std.testing.expect(r_ok.isOk());
    try std.testing.expect(!r_ok.hasCode(.barrier_uniformity));
}

test "P1-6 & P1-7: workgroupUniformLoad produces a uniform value AND requires uniform control flow" {
    const gpa = std.testing.allocator;
    const ok_uniform_load =
        \\var<workgroup> shared_val: u32;
        \\@compute @workgroup_size(64)
        \\fn cs_uniform_load(@builtin(local_invocation_id) lid: vec3<u32>) {
        \\  if (lid.x == 0u) { shared_val = 1u; }
        \\  let x = workgroupUniformLoad(&shared_val);
        \\  if (x > 0u) { workgroupBarrier(); }
        \\  if (workgroupUniformLoad(&shared_val) > 0u) { storageBarrier(); }
        \\}
    ;
    var r_ok = try wchk.check(gpa, ok_uniform_load);
    defer r_ok.deinit(gpa);
    try std.testing.expect(r_ok.isOk());
    try std.testing.expect(!r_ok.hasCode(.barrier_uniformity));

    const bad_uniform_load =
        \\var<workgroup> shared_val: u32;
        \\@compute @workgroup_size(64)
        \\fn cs_bad_load(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  if (gid.x > 0u) {
        \\    let x = workgroupUniformLoad(&shared_val);
        \\    _ = x;
        \\  }
        \\}
    ;
    var r_bad = try wchk.check(gpa, bad_uniform_load);
    defer r_bad.deinit(gpa);
    try std.testing.expect(!r_bad.isOk());
    try std.testing.expect(r_bad.hasCode(.barrier_uniformity));
}

test "wgsl_check rejects fragment-only derivative builtins reachable from @vertex or @compute" {
    const gpa = std.testing.allocator;
    const bad_vs =
        \\fn helper(x: f32) -> f32 { return dpdx(x); }
        \\@vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
        \\  return vec4<f32>(helper(f32(vi)), 0.0, 0.0, 1.0);
        \\}
    ;
    var r_vs = try wchk.check(gpa, bad_vs);
    defer r_vs.deinit(gpa);
    try std.testing.expect(!r_vs.isOk());
    try std.testing.expect(r_vs.hasCode(.derivative_uniformity));

    const bad_cs =
        \\fn helper(x: f32) -> f32 { return fwidth(x); }
        \\@compute @workgroup_size(64) fn cs(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  _ = helper(f32(gid.x));
        \\}
    ;
    var r_cs = try wchk.check(gpa, bad_cs);
    defer r_cs.deinit(gpa);
    try std.testing.expect(!r_cs.isOk());
    try std.testing.expect(r_cs.hasCode(.derivative_uniformity));

    const bad_vs_discard =
        \\fn cut(x: f32) -> f32 { if (x < 0.5) { discard; } return x; }
        \\@vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
        \\  return vec4<f32>(cut(f32(vi)), 0.0, 0.0, 1.0);
        \\}
    ;
    var r_vs_d = try wchk.check(gpa, bad_vs_discard);
    defer r_vs_d.deinit(gpa);
    try std.testing.expect(!r_vs_d.isOk());
    try std.testing.expect(r_vs_d.hasCode(.derivative_uniformity));

    // Fragment-only helper calling dpdx alongside a vertex entry point that does NOT call it is valid.
    const ok_fs =
        \\fn frag_only(x: f32) -> f32 { return dpdx(x); }
        \\@vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
        \\  return vec4<f32>(f32(vi), 0.0, 0.0, 1.0);
        \\}
        \\@fragment fn fs(@location(0) u: f32) -> @location(0) vec4<f32> {
        \\  return vec4<f32>(frag_only(u));
        \\}
    ;
    var r_ok = try wchk.check(gpa, ok_fs);
    defer r_ok.deinit(gpa);
    try std.testing.expect(r_ok.isOk());

    // User-defined helper named `dpdx` called from @vertex and inside non-uniform control flow must not false-positive.
    const ok_shadow =
        \\fn dpdx(x: f32) -> f32 { return x * 2.0; }
        \\fn wrap(x: f32) -> f32 { if (x > 1.0) { return dpdx(x); } return x; }
        \\@vertex fn vs(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
        \\  return vec4<f32>(wrap(f32(vi)), 0.0, 0.0, 1.0);
        \\}
        \\@fragment fn fs(@location(0) u: f32) -> @location(0) vec4<f32> {
        \\  return vec4<f32>(wrap(u));
        \\}
    ;
    var r_sh = try wchk.check(gpa, ok_shadow);
    defer r_sh.deinit(gpa);
    try std.testing.expect(r_sh.isOk());
}

test "shadowed derivative with uniform result does not make a return varying" {
    const gpa = std.testing.allocator;
    const src =
        \\@group(0) @binding(0) var<uniform> k: f32;
        \\fn dpdx(x: f32) -> f32 { return x * 2.0; }
        \\@fragment fn fs(@location(0) u: f32) -> @location(0) vec4<f32> {
        \\  if (dpdx(k) > 1.0) { return vec4<f32>(0.0); }
        \\  return vec4<f32>(dpdy(u));
        \\}
    ;
    var r = try wchk.check(gpa, src);
    defer r.deinit(gpa);
    try std.testing.expect(r.isOk());
}
