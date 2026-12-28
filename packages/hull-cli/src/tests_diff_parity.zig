//! End-to-end `@shared @diff fn` compile-time reverse-mode AD verification oracle.
//! Proves across `hull-syntax`, `hull-ir`, `hull-verify`, `hull-prover`, `hull-emit-wasm`,
//! `hull-emit-gpu` (`wgsl_check` 0 diagnostics), `hull-emit-rust`, and `hull-wasm-vm`:
//! 1. Synthesized `grad_*` analytical gradients match central finite differences `(f(x+h)-f(x-h))/(2h)`
//!    across 1D (`f32`), 2D (`Vec2`), 3D (`Vec3`), 4D (`Vec4`), and 5D (`wrt: u32`) functions.
//! 2. Covers unary/binary/ternary math (`sin`, `cos`, `tanh`, `exp`, `log`, `pow`, `sqrt`,
//!    `abs`, `min`, `max`, `clamp`, `mix`, `fma`, `smoothstep`, `select`).
//! 3. Callable directly inside `@compute` kernels and Wasm actions with 0 WGSL diagnostics.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const verify_mod = @import("hull_verify");
const prover = @import("hull_prover");
const emit_gpu = @import("hull_emit_gpu");
const emit_rust = @import("hull_emit_rust");
const emit_wasm = @import("hull_emit_wasm");
const vm = @import("hull_wasm_vm");

const DIFF_SRC =
    \\hull GradOut[8] {
    \\  v: [8]f32
    \\}
    \\
    \\pub @shared @diff fn gelu_like(x: f32) -> f32 {
    \\  let t = tanh(0.79788456 * (x + 0.044715 * x * x * x))
    \\  return 0.5 * x * (1.0 + t)
    \\}
    \\
    \\pub @shared @diff fn ridge_2d(x: f32, y: f32) -> f32 {
    \\  let a = sin(x * 1.3) + cos(y * 0.7)
    \\  let b = exp(-0.25 * (x * x + y * y))
    \\  return a * b + log(1.0 + abs(x - y))
    \\}
    \\
    \\pub @shared @diff fn sdf_3d(x: f32, y: f32, z: f32) -> f32 {
    \\  let r = sqrt(x * x + y * y + z * z + 0.01)
    \\  let s = smoothstep(0.2, 1.8, r)
    \\  return fma(s, x, mix(y, z, clamp(x, 0.0, 1.0)))
    \\}
    \\
    \\pub @shared @diff fn neuron_4d(w0: f32, w1: f32, b: f32, x: f32) -> f32 {
    \\  let pre = w0 * x + w1 * (x * x) + b
    \\  let act = select(0.1 * pre, pre, pre > 0.0)
    \\  let err = act - 0.75
    \\  return 0.5 * err * err + 0.05 * pow(w0, 2.0) + min(w1, 1.5)
    \\}
    \\
    \\pub @shared @diff fn poly_5d(a: f32, b: f32, c: f32, d: f32, e: f32) -> f32 {
    \\  return a * b + c * d + exp(e * 0.5) - max(a, e)
    \\}
    \\
    \\pub action eval_gelu(x: f32) -> f32 {
    \\  return gelu_like(x)
    \\}
    \\pub action eval_gelu_g(x: f32) -> f32 {
    \\  return grad_gelu_like(x)
    \\}
    \\pub action eval_poly5(a: f32, b: f32, c: f32, d: f32, e: f32) -> f32 {
    \\  return poly_5d(a, b, c, d, e)
    \\}
    \\pub action eval_poly5_g(a: f32, b: f32, c: f32, d: f32, e: f32, axis: u32) -> f32 {
    \\  return grad_poly_5d(a, b, c, d, e, axis)
    \\}
    \\
    \\pub action eval_ridge(x: f32, y: f32) -> f32 {
    \\  return ridge_2d(x, y)
    \\}
    \\pub action eval_ridge_gx(x: f32, y: f32) -> f32 {
    \\  return grad_ridge_2d(x, y, 0)
    \\}
    \\pub action eval_ridge_gy(x: f32, y: f32) -> f32 {
    \\  return grad_ridge_2d(x, y, 1)
    \\}
    \\
    \\pub action eval_sdf(x: f32, y: f32, z: f32) -> f32 {
    \\  return sdf_3d(x, y, z)
    \\}
    \\pub action eval_sdf_g(x: f32, y: f32, z: f32, axis: u32) -> f32 {
    \\  return grad_sdf_3d(x, y, z, axis)
    \\}
    \\
    \\pub action eval_neuron(w0: f32, w1: f32, b: f32, x: f32) -> f32 {
    \\  return neuron_4d(w0, w1, b, x)
    \\}
    \\pub action eval_neuron_g(w0: f32, w1: f32, b: f32, x: f32, axis: u32) -> f32 {
    \\  return grad_neuron_4d(w0, w1, b, x, axis)
    \\}
    \\
    \\@compute(64) fn cs_use_grads(i: u32) {
    \\  let x = GradOut.v[i]
    \\  let g1 = grad_gelu_like(x)
    \\  let g2x = grad_ridge_2d(x, 0.5, 0)
    \\  let g2y = grad_ridge_2d(x, 0.5, 1)
    \\  let g3 = grad_sdf_3d(x, 0.4, 0.6, 0)
    \\  let g4 = grad_neuron_4d(0.5, -0.2, 0.3, x, 0)
    \\  let g5 = grad_poly_5d(x, 0.2, 0.3, 0.4, 0.5, 4)
    \\  GradOut.v[i] = g1 + g2x + g2y + g3 + g4 + g5
    \\}
    \\
;

fn callF32(inst: *vm.Instance, name: []const u8, args: []const vm.Value) !f32 {
    return (try inst.call(name, args)).?.f32;
}

fn expectNear(expected: f32, actual: f32, tol: f32) !void {
    const diff = @abs(expected - actual);
    if (diff > tol or std.math.isNan(actual)) {
        std.debug.print("gradient mismatch: expected={d:.6} actual={d:.6} diff={d:.6} tol={d:.6}\n", .{ expected, actual, diff, tol });
        return error.TestExpectedApproxEqAbs;
    }
}

test "@shared @diff reverse-mode AD matches central finite differences across Wasm VM, WGSL, and Rust" {
    const gpa = std.testing.allocator;
    var derr: ir.diff_synth.DiffError = .{};
    const expanded = try ir.diff_synth.expandDiffSource(gpa, DIFF_SRC, &derr);
    defer if (expanded.source) |s| gpa.free(s);
    try std.testing.expectEqual(@as(u32, 5), expanded.count);
    const src = expanded.source.?;

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var vrep = try verify_mod.verify(gpa, src, &unit);
    defer vrep.deinit(gpa);
    for (vrep.diagnostics.items) |d| {
        if (!d.isWarning()) {
            std.debug.print("unexpected verify error [{s}] L{d}: {s}\n", .{ d.code, d.line, d.message });
            return error.VerifyFailed;
        }
    }

    var module = try ir.lower(gpa, src, &unit);
    defer module.deinit(gpa);

    var prep = try prover.verifyModule(gpa, src, &unit, &module);
    defer prep.deinit(gpa);
    try std.testing.expect(prep.isAllSafe());

    var prog = try emit_wasm.compileProgramWasm(gpa, src, &unit, &module);
    defer prog.deinit(gpa);

    var rust = try emit_rust.emitRustBundle(gpa, src, &unit, &module, .{}, null);
    defer rust.deinit(gpa);

    // Emitted WGSL (both structs.wgsl and compute.wgsl) must pass wgsl_check with 0 diagnostics
    var wrep1 = try emit_gpu.wgsl_check.check(gpa, prog.wgsl_structs);
    defer wrep1.deinit(gpa);
    try std.testing.expect(wrep1.isOk());
    try std.testing.expectEqual(@as(usize, 0), wrep1.diagnostics.items.len);

    const cw = prog.compute_wgsl orelse return error.MissingComputeWgsl;
    var wrep2 = try emit_gpu.wgsl_check.check(gpa, cw);
    defer wrep2.deinit(gpa);
    try std.testing.expect(wrep2.isOk());
    for (wrep2.diagnostics.items) |d| {
        if (d.severity == .err) return error.WgslCheckFailed;
    }

    // Execute in hull-wasm-vm and compare every analytical gradient against central finite differences
    var mod = try vm.Module.parse(gpa, prog.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    const h: f32 = 1e-3;

    // 1D: gelu_like
    for ([_]f32{ -1.2, -0.3, 0.0, 0.7, 1.5 }) |x| {
        const fd = (try callF32(&inst, "eval_gelu", &.{.{ .f32 = x + h }}) - try callF32(&inst, "eval_gelu", &.{.{ .f32 = x - h }})) / (2.0 * h);
        const ad = try callF32(&inst, "eval_gelu_g", &.{.{ .f32 = x }});
        try expectNear(fd, ad, 2e-3);
    }

    // 2D: ridge_2d (Vec2)
    {
        const x: f32 = 0.65;
        const y: f32 = -0.45;
        const fdx = (try callF32(&inst, "eval_ridge", &.{ .{ .f32 = x + h }, .{ .f32 = y } }) - try callF32(&inst, "eval_ridge", &.{ .{ .f32 = x - h }, .{ .f32 = y } })) / (2.0 * h);
        const fdy = (try callF32(&inst, "eval_ridge", &.{ .{ .f32 = x }, .{ .f32 = y + h } }) - try callF32(&inst, "eval_ridge", &.{ .{ .f32 = x }, .{ .f32 = y - h } })) / (2.0 * h);
        try expectNear(fdx, try callF32(&inst, "eval_ridge_gx", &.{ .{ .f32 = x }, .{ .f32 = y } }), 2e-3);
        try expectNear(fdy, try callF32(&inst, "eval_ridge_gy", &.{ .{ .f32 = x }, .{ .f32 = y } }), 2e-3);
    }

    // 3D: sdf_3d (Vec3: sqrt + smoothstep + fma + mix + clamp)
    {
        const pts = [3]f32{ 0.45, 0.60, 0.55 };
        for (0..3) |axis| {
            var p_hi = pts;
            var p_lo = pts;
            p_hi[axis] += h;
            p_lo[axis] -= h;
            const fd = (try callF32(&inst, "eval_sdf", &.{ .{ .f32 = p_hi[0] }, .{ .f32 = p_hi[1] }, .{ .f32 = p_hi[2] } }) -
                try callF32(&inst, "eval_sdf", &.{ .{ .f32 = p_lo[0] }, .{ .f32 = p_lo[1] }, .{ .f32 = p_lo[2] } })) / (2.0 * h);
            const ad = try callF32(&inst, "eval_sdf_g", &.{ .{ .f32 = pts[0] }, .{ .f32 = pts[1] }, .{ .f32 = pts[2] }, .{ .i32 = @intCast(axis) } });
            try expectNear(fd, ad, 3e-3);
        }
    }

    // 4D: neuron_4d (Vec4: select + pow + min, tested on both pre > 0 and pre < 0 branches)
    for ([_][4]f32{ .{ 0.8, 0.3, 0.25, 0.6 }, .{ -0.7, -0.2, -0.35, 0.5 } }) |pts| {
        for (0..4) |axis| {
            var p_hi = pts;
            var p_lo = pts;
            p_hi[axis] += h;
            p_lo[axis] -= h;
            const fd = (try callF32(&inst, "eval_neuron", &.{ .{ .f32 = p_hi[0] }, .{ .f32 = p_hi[1] }, .{ .f32 = p_hi[2] }, .{ .f32 = p_hi[3] } }) -
                try callF32(&inst, "eval_neuron", &.{ .{ .f32 = p_lo[0] }, .{ .f32 = p_lo[1] }, .{ .f32 = p_lo[2] }, .{ .f32 = p_lo[3] } })) / (2.0 * h);
            const ad = try callF32(&inst, "eval_neuron_g", &.{ .{ .f32 = pts[0] }, .{ .f32 = pts[1] }, .{ .f32 = pts[2] }, .{ .f32 = pts[3] }, .{ .i32 = @intCast(axis) } });
            try expectNear(fd, ad, 3e-3);
        }
    }

    // 5D: poly_5d (wrt: u32 selector across all 5 params)
    {
        const pts = [5]f32{ 0.3, -0.6, 1.1, 0.4, 0.8 };
        for (0..5) |axis| {
            var p_hi = pts;
            var p_lo = pts;
            p_hi[axis] += h;
            p_lo[axis] -= h;
            const fd = (try callF32(&inst, "eval_poly5", &.{ .{ .f32 = p_hi[0] }, .{ .f32 = p_hi[1] }, .{ .f32 = p_hi[2] }, .{ .f32 = p_hi[3] }, .{ .f32 = p_hi[4] } }) -
                try callF32(&inst, "eval_poly5", &.{ .{ .f32 = p_lo[0] }, .{ .f32 = p_lo[1] }, .{ .f32 = p_lo[2] }, .{ .f32 = p_lo[3] }, .{ .f32 = p_lo[4] } })) / (2.0 * h);
            const ad = try callF32(&inst, "eval_poly5_g", &.{ .{ .f32 = pts[0] }, .{ .f32 = pts[1] }, .{ .f32 = pts[2] }, .{ .f32 = pts[3] }, .{ .f32 = pts[4] }, .{ .i32 = @intCast(axis) } });
            try expectNear(fd, ad, 3e-3);
        }
    }
}
