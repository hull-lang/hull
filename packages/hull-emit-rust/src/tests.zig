//! Unit + live `rustc --edition=2021` & Node V8 Wasm32 differential tests for `hull-emit-rust`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const emit_wasm = @import("hull_emit_wasm");
const emit_gpu = @import("hull_emit_gpu");
const root = @import("root.zig");

fn runCmdCapture(gpa: std.mem.Allocator, argv: []const []const u8, stdin_data: ?[]const u8) ![]u8 {
    var child = std.process.spawn(std.testing.io, .{
        .argv = argv,
        .stdin = if (stdin_data != null) .pipe else .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    }) catch |err| {
        if (err == error.FileNotFound) return error.SkipZigTest;
        return err;
    };
    errdefer child.kill(std.testing.io);

    if (stdin_data) |data| {
        if (child.stdin) |*sf| {
            var wbuf: [4096]u8 = undefined;
            var w = sf.writer(std.testing.io, &wbuf);
            try w.interface.writeAll(data);
            try w.interface.flush();
            sf.close(std.testing.io);
            child.stdin = null;
        }
    }

    var out_list: std.ArrayList(u8) = .empty;
    errdefer out_list.deinit(gpa);
    if (child.stdout) |*of| {
        var rbuf: [1024]u8 = undefined;
        var r = of.reader(std.testing.io, &rbuf);
        var tmp: [4096]u8 = undefined;
        while (true) {
            const n = r.interface.readSliceShort(&tmp) catch 0;
            if (n == 0) break;
            try out_list.appendSlice(gpa, tmp[0..n]);
        }
    }

    var err_buf: [8192]u8 = undefined;
    var err_len: usize = 0;
    if (child.stderr) |*ef| {
        var rbuf: [1024]u8 = undefined;
        var r = ef.reader(std.testing.io, &rbuf);
        err_len = r.interface.readSliceShort(&err_buf) catch 0;
    }

    const term = try child.wait(std.testing.io);
    if (term != .exited or term.exited != 0) {
        std.debug.print("cmd `{s}` failed:\n{s}\n", .{ argv[0], err_buf[0..err_len] });
        return error.CommandFailed;
    }
    return out_list.toOwnedSlice(gpa);
}

fn parseFloatLines(gpa: std.mem.Allocator, text: []const u8) ![]f64 {
    var vals: std.ArrayList(f64) = .empty;
    errdefer vals.deinit(gpa);
    var it = std.mem.tokenizeAny(u8, text, " \t\r\n");
    while (it.next()) |tok| {
        try vals.append(gpa, try std.fmt.parseFloat(f64, tok));
    }
    return vals.toOwnedSlice(gpa);
}

test "multi-table SoA layout + @shared fn: live rustc compile/run matches Node V8 Wasm32 within 1e-5 & wgsl_check passes" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Scene[8] {
        \\  pos: [8]Vec3
        \\  vel: [8]Vec4
        \\  uv: [8]Vec2
        \\  xform: [8]Mat4
        \\  bounds: [8]Aabb
        \\  samples: [16]f32
        \\  tick: i32
        \\  flags: u32
        \\  gain: f32
        \\}
        \\
        \\hull Telemetry[16, ring] {
        \\  ts: [16]u32
        \\  value: [16]f32
        \\  tag: [16]u8
        \\}
        \\
        \\pub @shared fn ramp(x: f32, a: f32, b: f32) -> f32 {
        \\  return clamp((x - a) / (b - a), 0.0, 1.0)
        \\}
        \\
        \\pub @shared fn wave_mode(x: f32, z: f32, t: f32) -> f32 {
        \\  let mut acc: f32 = 0.0
        \\  for i in 0..4 {
        \\    let k = f32(i + 1)
        \\    let phase = x * k * 0.5 + z * 0.25 + t
        \\    acc += sin(phase) * cos(z * k * 0.1) / k
        \\  }
        \\  let r = ramp(sqrt(x * x + z * z), 0.0, 4.0)
        \\  let env = smoothstep(0.0, 1.0, r)
        \\  return mix(acc, acc * 0.5, env)
        \\}
        \\
        \\pub @shared fn ripple_height(dx: f32, dz: f32, age: f32, amp: f32) -> f32 {
        \\  let ring = sqrt(dx * dx + dz * dz) - age * 4.0
        \\  return amp * cos(4.7 * ring) * exp(- 0.23 * ring * ring)
        \\}
        \\
        \\pub @shared fn pow_kernel(x: f32, y: f32) -> f32 {
        \\  let base = max(0.05, abs(x))
        \\  return pow(base, y) + floor(base * 2.0) * 0.1
        \\}
        \\
        \\@shared fn vec_probe(a: Vec3, b: Vec3) -> f32 {
        \\  let q = Vec3(a.x, a.y - 0.5, a.z)
        \\  return dot(q, b) + length(q) + distance(a, b)
        \\}
        \\
        \\pub @shared fn hash_bits(v: u32) -> u32 {
        \\  let mut h: u32 = v ^ (v >> 16)
        \\  h = (h * 73244475) & 268435455
        \\  return (h | 1) ^ (h << 3)
        \\}
        \\
    ;

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    var bundle = try root.emitRustBundle(gpa, src, &unit, &ir, .{}, null);
    defer bundle.deinit(gpa);

    try std.testing.expectEqual(@as(u32, 2), bundle.table_count);
    try std.testing.expectEqual(@as(u32, 6), bundle.shared_fn_count);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub struct SlabAabb {") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub struct SceneSlab {") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub struct TelemetrySlab {") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub _gen: u32,") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub _head: u32,") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub fn as_bytes(&self) -> &[u8]") != null);

    // 1. Verify structs.wgsl passes static wgsl_check with 0 diagnostics
    var wrep = try emit_gpu.wgsl_check.check(gpa, bundle.structs_wgsl);
    defer wrep.deinit(gpa);
    try std.testing.expect(wrep.isOk());
    try std.testing.expectEqual(@as(usize, 0), wrep.diagnostics.items.len);

    // 2. Compile same .hull to Wasm32 and collect live Node V8 outputs
    var wprog = try emit_wasm.compileProgramWasm(gpa, src, &unit, &ir);
    defer wprog.deinit(gpa);

    var node_script: std.ArrayList(u8) = .empty;
    defer node_script.deinit(gpa);
    try node_script.appendSlice(gpa, wprog.bridge_js);
    try node_script.appendSlice(gpa,
        \\
        \\const ex = createProgram().exports;
        \\const out = [
        \\  ex.ramp(-0.5, 0.0, 2.0),
        \\  ex.ramp(0.75, 0.0, 2.0),
        \\  ex.ramp(3.0, 0.0, 2.0),
        \\  ex.wave_mode(0.5, 0.25, 0.75),
        \\  ex.wave_mode(1.75, -0.6, 1.2),
        \\  ex.wave_mode(-2.2, 1.4, 0.3),
        \\  ex.ripple_height(1.2, -0.8, 0.25, 0.42),
        \\  ex.ripple_height(0.1, 0.3, 0.9, 0.85),
        \\  ex.pow_kernel(1.75, 1.45),
        \\  ex.pow_kernel(-2.3, 0.75),
        \\  (ex.hash_bits(42) >>> 0),
        \\  (ex.hash_bits(99999) >>> 0),
        \\];
        \\process.stdout.write(out.join("\n") + "\n");
        \\
    );
    const wasm_out = try runCmdCapture(gpa, &.{ "node", "--input-type=module" }, node_script.items);
    defer gpa.free(wasm_out);
    const wasm_vals = try parseFloatLines(gpa, wasm_out);
    defer gpa.free(wasm_vals);
    try std.testing.expectEqual(@as(usize, 12), wasm_vals.len);

    // 3. Write hull_layout.rs + Rust harness to /tmp, compile with rustc --edition=2021, and execute
    const cwd = std.Io.Dir.cwd();
    const dir = "/tmp/hull-emit-rust-test-1";
    try cwd.createDirPath(std.testing.io, dir);
    defer cwd.deleteTree(std.testing.io, dir) catch {};

    try cwd.writeFile(std.testing.io, .{ .sub_path = dir ++ "/hull_layout.rs", .data = bundle.layout_rs });
    try cwd.writeFile(std.testing.io, .{
        .sub_path = dir ++ "/harness.rs",
        .data =
        \\mod hull_layout;
        \\use hull_layout::*;
        \\
        \\fn main() {
        \\    let scene: SceneSlab = unsafe { core::mem::zeroed() };
        \\    assert_eq!(scene.as_bytes().len(), SceneSlab::TOTAL_BYTES);
        \\    let tel: TelemetrySlab = unsafe { core::mem::zeroed() };
        \\    assert_eq!(tel.as_bytes().len(), TelemetrySlab::TOTAL_BYTES);
        \\    assert!(TOTAL_SLAB_BYTES >= SceneSlab::TOTAL_BYTES + TelemetrySlab::TOTAL_BYTES);
        \\
        \\    let vp = vec_probe([1.0, 2.5, -1.0], [0.5, 1.0, 0.25]);
        \\    assert!(vp.is_finite());
        \\
        \\    let vals: [f64; 12] = [
        \\        ramp(-0.5, 0.0, 2.0) as f64,
        \\        ramp(0.75, 0.0, 2.0) as f64,
        \\        ramp(3.0, 0.0, 2.0) as f64,
        \\        wave_mode(0.5, 0.25, 0.75) as f64,
        \\        wave_mode(1.75, -0.6, 1.2) as f64,
        \\        wave_mode(-2.2, 1.4, 0.3) as f64,
        \\        ripple_height(1.2, -0.8, 0.25, 0.42) as f64,
        \\        ripple_height(0.1, 0.3, 0.9, 0.85) as f64,
        \\        pow_kernel(1.75, 1.45) as f64,
        \\        pow_kernel(-2.3, 0.75) as f64,
        \\        hash_bits(42) as f64,
        \\        hash_bits(99999) as f64,
        \\    ];
        \\    for v in vals {
        \\        println!("{:.9}", v);
        \\    }
        \\}
        \\
        ,
    });

    const compile_out = try runCmdCapture(gpa, &.{
        "rustc", "--edition=2021", dir ++ "/harness.rs", "-o", dir ++ "/harness",
    }, null);
    defer gpa.free(compile_out);

    const rust_out = try runCmdCapture(gpa, &.{dir ++ "/harness"}, null);
    defer gpa.free(rust_out);
    const rust_vals = try parseFloatLines(gpa, rust_out);
    defer gpa.free(rust_vals);

    try std.testing.expectEqual(wasm_vals.len, rust_vals.len);
    for (wasm_vals, rust_vals, 0..) |wv, rv, i| {
        const diff = @abs(wv - rv);
        if (diff >= 1e-5) {
            std.debug.print("differential mismatch at idx {d}: wasm={d} rust={d} diff={d}\n", .{ i, wv, rv, diff });
            return error.DifferentialMismatch;
        }
    }
}

test "emitWgslRustBindings on multi-entry WGSL shader compiles with live rustc and asserts exact slots" {
    const gpa = std.testing.allocator;
    const wgsl =
        \\struct Globals {
        \\  time: f32,
        \\  dt: f32,
        \\  pad0: f32,
        \\  pad1: f32,
        \\};
        \\
        \\@group(0) @binding(0) var<uniform> globals: Globals;
        \\@group(0) @binding(1) var<storage, read_write> particles: array<vec4<f32>>;
        \\@group(1) @binding(0) var colorTex: texture_2d<f32>;
        \\@group(1) @binding(1) var linearSampler: sampler;
        \\@group(1) @binding(2) var outImg: texture_storage_2d<rgba8unorm, write>;
        \\
        \\@compute @workgroup_size(64)
        \\fn cs_step(@builtin(global_invocation_id) gid: vec3<u32>) {
        \\  let i = gid.x;
        \\  particles[i] = particles[i] + vec4<f32>(globals.dt);
        \\  textureStore(outImg, vec2<i32>(i32(i), 0), particles[i]);
        \\}
        \\
        \\@vertex
        \\fn vs_main(@builtin(vertex_index) vi: u32) -> @builtin(position) vec4<f32> {
        \\  return particles[vi] + vec4<f32>(globals.time);
        \\}
        \\
        \\@fragment
        \\fn fs_main(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {
        \\  return textureSample(colorTex, linearSampler, pos.xy) * globals.time;
        \\}
        \\
    ;

    var rep = try emit_gpu.wgsl_check.check(gpa, wgsl);
    defer rep.deinit(gpa);
    try std.testing.expect(rep.isOk());
    try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);

    const bindings_rs = try root.emitWgslRustBindings(gpa, &rep);
    defer gpa.free(bindings_rs);

    const cwd = std.Io.Dir.cwd();
    const dir = "/tmp/hull-emit-rust-test-2";
    try cwd.createDirPath(std.testing.io, dir);
    defer cwd.deleteTree(std.testing.io, dir) catch {};

    try cwd.writeFile(std.testing.io, .{ .sub_path = dir ++ "/bindings.rs", .data = bindings_rs });
    try cwd.writeFile(std.testing.io, .{
        .sub_path = dir ++ "/harness.rs",
        .data =
        \\mod bindings;
        \\use bindings::{BindingKind, BindingSlot, ShaderStage};
        \\
        \\fn main() {
        \\    assert_eq!(bindings::cs_step::STAGE, ShaderStage::Compute);
        \\    assert_eq!(bindings::cs_step::GLOBALS, BindingSlot { group: 0, binding: 0, kind: BindingKind::Uniform });
        \\    assert_eq!(bindings::cs_step::PARTICLES, BindingSlot { group: 0, binding: 1, kind: BindingKind::Storage });
        \\    assert_eq!(bindings::cs_step::OUT_IMG, BindingSlot { group: 1, binding: 2, kind: BindingKind::StorageTexture });
        \\    assert_eq!(bindings::cs_step::ALL.len(), 3);
        \\
        \\    assert_eq!(bindings::vs_main::STAGE, ShaderStage::Vertex);
        \\    assert_eq!(bindings::vs_main::GLOBALS, BindingSlot { group: 0, binding: 0, kind: BindingKind::Uniform });
        \\    assert_eq!(bindings::vs_main::PARTICLES, BindingSlot { group: 0, binding: 1, kind: BindingKind::Storage });
        \\    assert_eq!(bindings::vs_main::ALL.len(), 2);
        \\
        \\    assert_eq!(bindings::fs_main::STAGE, ShaderStage::Fragment);
        \\    assert_eq!(bindings::fs_main::GLOBALS, BindingSlot { group: 0, binding: 0, kind: BindingKind::Uniform });
        \\    assert_eq!(bindings::fs_main::COLOR_TEX, BindingSlot { group: 1, binding: 0, kind: BindingKind::Texture });
        \\    assert_eq!(bindings::fs_main::LINEAR_SAMPLER, BindingSlot { group: 1, binding: 1, kind: BindingKind::Sampler });
        \\    assert_eq!(bindings::fs_main::ALL.len(), 3);
        \\}
        \\
        ,
    });

    const compile_out = try runCmdCapture(gpa, &.{
        "rustc", "--edition=2021", dir ++ "/harness.rs", "-o", dir ++ "/harness",
    }, null);
    defer gpa.free(compile_out);

    const run_out = try runCmdCapture(gpa, &.{dir ++ "/harness"}, null);
    defer gpa.free(run_out);
}

test "emitRustBundle emits wgsl_check-valid compute_wgsl for @compute fn and null when absent" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Params[1] { dt: f32, damping: f32 }
        \\hull Bodies[64] { x: [64]f32, vx: [64]f32 }
        \\@shared fn damp(v: f32, k: f32) -> f32 { return v * k }
        \\@compute(64) fn integrate(i: u32, b: mut Bodies, p: Params) {
        \\  let v = damp(b.vx[i], p.damping)
        \\  b.vx[i] = v
        \\  b.x[i] += v * p.dt
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    var bundle = try root.emitRustBundle(gpa, src, &unit, &ir, .{}, null);
    defer bundle.deinit(gpa);

    const cw = bundle.compute_wgsl orelse return error.MissingComputeWgsl;
    var rep = try emit_gpu.wgsl_check.check(gpa, cw);
    defer rep.deinit(gpa);
    try std.testing.expect(rep.isOk());
    try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);
    try std.testing.expectEqual(@as(u32, 1), rep.compute_eps);
    try std.testing.expectEqual(@as(usize, 2), rep.entry_point_bindings.items.len);

    // Tree-shaking: file without @compute emits compute_wgsl == null
    const plain = "hull S[1] { v: f32 }\n";
    var unit2 = try syntax.parseUnit(gpa, plain);
    defer unit2.deinit(gpa);
    var ir2 = try ir_mod.lower(gpa, plain, &unit2);
    defer ir2.deinit(gpa);
    var b2 = try root.emitRustBundle(gpa, plain, &unit2, &ir2, .{}, null);
    defer b2.deinit(gpa);
    try std.testing.expectEqual(@as(?[]u8, null), b2.compute_wgsl);
}
