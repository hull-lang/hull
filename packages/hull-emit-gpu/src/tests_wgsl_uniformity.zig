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
