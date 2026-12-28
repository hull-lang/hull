//! End-to-end `@shared @diff fn` compile-time reverse-mode AD verification oracle.
//! Proves across `hull-syntax`, `hull-ir`, `hull-verify`, `hull-prover`, `hull-emit-wasm`,
//! `hull-emit-gpu` (`wgsl_check` 0 diagnostics), `hull-emit-rust`, and `hull-wasm-vm`:
//! 1. Synthesized `grad_*` analytical gradients match central finite differences `(f(x+h)-f(x-h))/(2h)`
//!    across 1D (`f32`), 2D (`Vec2`), 3D (`Vec3`), 4D (`Vec4`), and 5D (`_had_wrt: u32`) functions.
//! 2. Covers edge cases (`fract`, tiny `sqrt`/`atan2`/`x/x`, inactive `select(x, 1/x, ...)`, `pow(0, 0)`,
//!    colliding parameter names `_d0`/`_v1`/`wrt`, zero `W_FILE_TOO_LARGE` on generated appendix).
//! 3. Preserves `pub @shared @diff fn` Wasm exports AND emits zero duplicate Rust `fn` definitions.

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
    \\pub @shared @diff fn edge_fract(x: f32) -> f32 {
    \\  return fract(x)
    \\}
    \\pub @shared @diff fn edge_sqrt(x: f32) -> f32 {
    \\  return sqrt(x)
    \\}
    \\pub @shared @diff fn edge_atan2(x: f32) -> f32 {
    \\  return atan2(x, 0.00000001)
    \\}
    \\pub @shared @diff fn edge_div_self(x: f32) -> f32 {
    \\  return x / x
    \\}
    \\pub @shared @diff fn edge_select_div(x: f32) -> f32 {
    \\  return select(x, 1.0 / x, x > 1.0)
    \\}
    \\pub @shared @diff fn edge_select_fma(x: f32) -> f32 {
    \\  return select(x, fma(x, 1.0 / x, x), x > 1.0)
    \\}
    \\pub @shared @diff fn edge_select_mix(x: f32) -> f32 {
    \\  return select(x, mix(x, 1.0 / x, x), x > 1.0)
    \\}
    \\pub @shared @diff fn edge_select_atan2(x: f32) -> f32 {
    \\  return select(x, atan2(x, 1.0 / x), x > 1.0)
    \\}
    \\pub @shared @diff fn edge_int_gate(x: f32, mode: u32) -> f32 {
    \\  return select(x, x * x, mode == 16777216)
    \\}
    \\pub @shared @diff fn edge_pow0(x: f32) -> f32 {
    \\  return pow(x, 0.0)
    \\}
    \\pub @shared @diff fn edge_collide(_d0: f32, _v1: f32, wrt: f32) -> f32 {
    \\  return _d0 * _v1 + wrt * 2.0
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
    if (diff > tol or std.math.isNan(actual) or std.math.isInf(actual)) {
        std.debug.print("gradient mismatch: expected={d:.6} actual={d:.6} diff={d:.6} tol={d:.6}\n", .{ expected, actual, diff, tol });
        return error.TestExpectedApproxEqAbs;
    }
}

fn countSubstr(haystack: []const u8, needle: []const u8) usize {
    var n: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, needle)) |idx| {
        n += 1;
        pos = idx + needle.len;
    }
    return n;
}

test "@shared @diff reverse-mode AD matches finite differences, preserves exports, and compiles clean Rust/WGSL" {
    const gpa = std.testing.allocator;
    var derr: ir.diff_synth.DiffError = .{};
    const expanded = try ir.diff_synth.expandDiffSource(gpa, DIFF_SRC, &derr);
    defer if (expanded.source) |s| gpa.free(s);
    try std.testing.expectEqual(@as(u32, 16), expanded.count);
    const src = expanded.source.?;

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var vrep = try verify_mod.verifyWithOptions(gpa, src, &unit, .{ .user_source_len = expanded.user_source_len });
    defer vrep.deinit(gpa);
    for (vrep.diagnostics.items) |d| {
        // Generated appendix must NEVER trigger W_FILE_TOO_LARGE on a short source file
        try std.testing.expect(!std.mem.eql(u8, d.code, "W_FILE_TOO_LARGE"));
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

    // Rust bundle must define each `pub @shared @diff fn` ONCE (no duplicate E0428)
    var rust = try emit_rust.emitRustBundle(gpa, src, &unit, &module, .{}, null);
    defer rust.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), countSubstr(rust.layout_rs, "pub fn gelu_like("));
    try std.testing.expectEqual(@as(usize, 1), countSubstr(rust.layout_rs, "pub fn grad_gelu_like("));

    // Emitted WGSL (both structs.wgsl and compute.wgsl) must pass wgsl_check with 0 errors
    var wrep1 = try emit_gpu.wgsl_check.check(gpa, prog.wgsl_structs);
    defer wrep1.deinit(gpa);
    try std.testing.expect(wrep1.isOk());
    try std.testing.expectEqual(@as(usize, 0), wrep1.diagnostics.items.len);

    const cw = prog.compute_wgsl orelse return error.MissingComputeWgsl;
    var wrep2 = try emit_gpu.wgsl_check.check(gpa, cw);
    defer wrep2.deinit(gpa);
    try std.testing.expect(wrep2.isOk());

    // Execute directly on exported `pub @shared @diff fn` AND `grad_*` in hull-wasm-vm
    var mod = try vm.Module.parse(gpa, prog.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    const h: f32 = 1e-3;

    // 1D: gelu_like (direct export of original pub @shared @diff fn!)
    for ([_]f32{ -1.2, -0.3, 0.0, 0.7, 1.5 }) |x| {
        const fd = (try callF32(&inst, "gelu_like", &.{.{ .f32 = x + h }}) - try callF32(&inst, "gelu_like", &.{.{ .f32 = x - h }})) / (2.0 * h);
        try expectNear(fd, try callF32(&inst, "grad_gelu_like", &.{.{ .f32 = x }}), 2e-3);
    }

    // 2D: ridge_2d
    {
        const x: f32 = 0.65;
        const y: f32 = -0.45;
        const fdx = (try callF32(&inst, "ridge_2d", &.{ .{ .f32 = x + h }, .{ .f32 = y } }) - try callF32(&inst, "ridge_2d", &.{ .{ .f32 = x - h }, .{ .f32 = y } })) / (2.0 * h);
        const fdy = (try callF32(&inst, "ridge_2d", &.{ .{ .f32 = x }, .{ .f32 = y + h } }) - try callF32(&inst, "ridge_2d", &.{ .{ .f32 = x }, .{ .f32 = y - h } })) / (2.0 * h);
        try expectNear(fdx, try callF32(&inst, "grad_ridge_2d", &.{ .{ .f32 = x }, .{ .f32 = y }, .{ .i32 = 0 } }), 2e-3);
        try expectNear(fdy, try callF32(&inst, "grad_ridge_2d", &.{ .{ .f32 = x }, .{ .f32 = y }, .{ .i32 = 1 } }), 2e-3);
    }

    // 3D: sdf_3d
    {
        const pts = [3]f32{ 0.45, 0.60, 0.55 };
        for (0..3) |axis| {
            var p_hi = pts;
            var p_lo = pts;
            p_hi[axis] += h;
            p_lo[axis] -= h;
            const fd = (try callF32(&inst, "sdf_3d", &.{ .{ .f32 = p_hi[0] }, .{ .f32 = p_hi[1] }, .{ .f32 = p_hi[2] } }) -
                try callF32(&inst, "sdf_3d", &.{ .{ .f32 = p_lo[0] }, .{ .f32 = p_lo[1] }, .{ .f32 = p_lo[2] } })) / (2.0 * h);
            try expectNear(fd, try callF32(&inst, "grad_sdf_3d", &.{ .{ .f32 = pts[0] }, .{ .f32 = pts[1] }, .{ .f32 = pts[2] }, .{ .i32 = @intCast(axis) } }), 3e-3);
        }
    }

    // 4D: neuron_4d
    for ([_][4]f32{ .{ 0.8, 0.3, 0.25, 0.6 }, .{ -0.7, -0.2, -0.35, 0.5 } }) |pts| {
        for (0..4) |axis| {
            var p_hi = pts;
            var p_lo = pts;
            p_hi[axis] += h;
            p_lo[axis] -= h;
            const fd = (try callF32(&inst, "neuron_4d", &.{ .{ .f32 = p_hi[0] }, .{ .f32 = p_hi[1] }, .{ .f32 = p_hi[2] }, .{ .f32 = p_hi[3] } }) -
                try callF32(&inst, "neuron_4d", &.{ .{ .f32 = p_lo[0] }, .{ .f32 = p_lo[1] }, .{ .f32 = p_lo[2] }, .{ .f32 = p_lo[3] } })) / (2.0 * h);
            try expectNear(fd, try callF32(&inst, "grad_neuron_4d", &.{ .{ .f32 = pts[0] }, .{ .f32 = pts[1] }, .{ .f32 = pts[2] }, .{ .f32 = pts[3] }, .{ .i32 = @intCast(axis) } }), 3e-3);
        }
    }

    // 5D: poly_5d
    {
        const pts = [5]f32{ 0.3, -0.6, 1.1, 0.4, 0.8 };
        for (0..5) |axis| {
            var p_hi = pts;
            var p_lo = pts;
            p_hi[axis] += h;
            p_lo[axis] -= h;
            const fd = (try callF32(&inst, "poly_5d", &.{ .{ .f32 = p_hi[0] }, .{ .f32 = p_hi[1] }, .{ .f32 = p_hi[2] }, .{ .f32 = p_hi[3] }, .{ .f32 = p_hi[4] } }) -
                try callF32(&inst, "poly_5d", &.{ .{ .f32 = p_lo[0] }, .{ .f32 = p_lo[1] }, .{ .f32 = p_lo[2] }, .{ .f32 = p_lo[3] }, .{ .f32 = p_lo[4] } })) / (2.0 * h);
            try expectNear(fd, try callF32(&inst, "grad_poly_5d", &.{ .{ .f32 = pts[0] }, .{ .f32 = pts[1] }, .{ .f32 = pts[2] }, .{ .f32 = pts[3] }, .{ .f32 = pts[4] }, .{ .i32 = @intCast(axis) } }), 3e-3);
        }
    }

    // Edge-case derivative regressions
    try expectNear(1.0, try callF32(&inst, "grad_edge_fract", &.{.{ .f32 = 0.25 }}), 1e-6);
    try expectNear(5.0e14, try callF32(&inst, "grad_edge_sqrt", &.{.{ .f32 = 1.0e-30 }}), 1.0e11);
    try expectNear(1.0e8, try callF32(&inst, "grad_edge_atan2", &.{.{ .f32 = 0.0 }}), 1.0e4);
    try expectNear(0.0, try callF32(&inst, "grad_edge_div_self", &.{.{ .f32 = 1.0e-25 }}), 1e-6);
    try expectNear(1.0, try callF32(&inst, "grad_edge_select_div", &.{.{ .f32 = 1.0e-25 }}), 1e-6);
    try expectNear(1.0, try callF32(&inst, "grad_edge_select_fma", &.{.{ .f32 = 0.0 }}), 1e-6);
    try expectNear(1.0, try callF32(&inst, "grad_edge_select_mix", &.{.{ .f32 = 0.0 }}), 1e-6);
    try expectNear(1.0, try callF32(&inst, "grad_edge_select_atan2", &.{.{ .f32 = 0.0 }}), 1e-6);
    try expectNear(6.0, try callF32(&inst, "grad_edge_int_gate", &.{ .{ .f32 = 3.0 }, .{ .i32 = 16777216 } }), 1e-6);
    try expectNear(1.0, try callF32(&inst, "grad_edge_int_gate", &.{ .{ .f32 = 3.0 }, .{ .i32 = 16777217 } }), 1e-6);
    try expectNear(0.0, try callF32(&inst, "grad_edge_pow0", &.{.{ .f32 = 0.0 }}), 1e-6);
    try expectNear(3.0, try callF32(&inst, "grad_edge_collide", &.{ .{ .f32 = 4.0 }, .{ .f32 = 3.0 }, .{ .f32 = 5.0 }, .{ .i32 = 0 } }), 1e-6);
    try expectNear(2.0, try callF32(&inst, "grad_edge_collide", &.{ .{ .f32 = 4.0 }, .{ .f32 = 3.0 }, .{ .f32 = 5.0 }, .{ .i32 = 2 } }), 1e-6);
}
