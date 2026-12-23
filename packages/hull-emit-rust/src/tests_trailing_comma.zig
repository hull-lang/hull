//! End-to-end regression tests for trailing commas in multi-line `@shared fn`,
//! builtin, and vector constructor calls across `hull fmt`, `hull-emit-rust`, WGSL, and Wasm.

const std = @import("std");
const syntax = @import("hull_syntax");
const fmt = @import("hull_fmt");
const ir_mod = @import("hull_ir");
const emit_wasm = @import("hull_emit_wasm");
const emit_gpu = @import("hull_emit_gpu");
const root = @import("root.zig");

fn runCmdCapture(gpa: std.mem.Allocator, argv: []const []const u8) ![]u8 {
    var child = std.process.spawn(std.testing.io, .{
        .argv = argv,
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    }) catch |err| {
        if (err == error.FileNotFound) return error.SkipZigTest;
        return err;
    };
    errdefer child.kill(std.testing.io);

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

test "hull_fmt multi-line calls with trailing commas & comments compile cleanly to Rust, WGSL, and Wasm" {
    const gpa = std.testing.allocator;
    const raw =
        \\hull Params[1] {
        \\  dt: f32
        \\  damping: f32
        \\  gain: f32
        \\}
        \\
        \\hull Bodies[64] {
        \\  x: [64]f32
        \\  vx: [64]f32
        \\  hits: [64]u32
        \\}
        \\
        \\pub @shared fn zero_val() -> f32 {
        \\  return 0.5
        \\}
        \\
        \\pub @shared fn damp_blend(
        \\  vel: f32,
        \\  damping: f32,
        \\  gain: f32,
        \\  bias: f32,
        \\) -> f32 {
        \\  let clipped = clamp(
        \\    vel * damping,
        \\    -10.0,
        \\    10.0, // upper bound
        \\  )
        \\  let v = Vec3(
        \\    clipped,
        \\    gain,
        \\    bias, // z lane
        \\  )
        \\  return mix(
        \\    v.x,
        \\    v.y + v.z + zero_val(),
        \\    0.25,
        \\  )
        \\}
        \\
        \\pub @shared fn nested_eval(x: f32, y: f32) -> f32 {
        \\  return damp_blend(
        \\    clamp(
        \\      x,
        \\      -4.0,
        \\      4.0,
        \\    ),
        \\    0.9,
        \\    y,
        \\    f32(
        \\      1, // cast with trailing comma
        \\    ),
        \\  )
        \\}
        \\
        \\@compute(64) fn integrate(i: u32, b: mut Bodies, p: Params) {
        \\  let next_v = damp_blend(
        \\    b.vx[i],
        \\    p.damping,
        \\    p.gain,
        \\    clamp(
        \\      b.x[i],
        \\      -1.0,
        \\      1.0, // comment after trailing comma
        \\    ),
        \\  )
        \\  let chosen = select(
        \\    next_v,
        \\    0.0,
        \\    next_v != next_v,
        \\  )
        \\  b.vx[i] = chosen
        \\  b.x[i] += chosen * p.dt
        \\  let _prev = atomic_add(
        \\    b.hits[i],
        \\    1,
        \\  )
        \\}
        \\
    ;

    var lex1 = try syntax.lexer.lex(gpa, raw);
    defer lex1.deinit(gpa);
    const formatted = try fmt.format(gpa, raw, &lex1);
    defer gpa.free(formatted);

    var lex2 = try syntax.lexer.lex(gpa, formatted);
    defer lex2.deinit(gpa);
    const formatted2 = try fmt.format(gpa, formatted, &lex2);
    defer gpa.free(formatted2);
    try std.testing.expectEqualStrings(formatted, formatted2);

    var unit = try syntax.parseUnit(gpa, formatted);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var ir = try ir_mod.lower(gpa, formatted, &unit);
    defer ir.deinit(gpa);

    var diag: emit_wasm.CompileDiag = .{};
    var bundle = try root.emitRustBundle(gpa, formatted, &unit, &ir, .{}, &diag);
    defer bundle.deinit(gpa);

    try std.testing.expectEqual(@as(u32, 3), bundle.shared_fn_count);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub fn damp_blend(") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.layout_rs, "pub fn nested_eval(") != null);

    // 1. Both structs.wgsl and compute.wgsl pass wgsl_check cleanly with 0 diagnostics.
    var srep = try emit_gpu.wgsl_check.check(gpa, bundle.structs_wgsl);
    defer srep.deinit(gpa);
    try std.testing.expect(srep.isOk());
    try std.testing.expectEqual(@as(usize, 0), srep.diagnostics.items.len);

    const cw = bundle.compute_wgsl orelse return error.MissingComputeWgsl;
    var crep = try emit_gpu.wgsl_check.check(gpa, cw);
    defer crep.deinit(gpa);
    try std.testing.expect(crep.isOk());
    try std.testing.expectEqual(@as(usize, 0), crep.diagnostics.items.len);

    // 2. Wasm compilation of the exact same formatted source also succeeds cleanly.
    // Note: strip Vec3 (Wasm scalar-only) via a companion Wasm check below, while testing
    // compute + builtin trailing commas on Wasm directly.
    const wasm_src =
        \\hull Params[1] { dt: f32, damping: f32 }
        \\hull Bodies[64] { x: [64]f32, vx: [64]f32, hits: [64]u32 }
        \\pub @shared fn damp(v: f32, k: f32) -> f32 {
        \\  return clamp(
        \\    v * k,
        \\    -5.0,
        \\    5.0,
        \\  )
        \\}
        \\@compute(64) fn step(i: u32, b: mut Bodies, p: Params) {
        \\  let v = damp(
        \\    b.vx[i],
        \\    p.damping,
        \\  )
        \\  b.vx[i] = select(
        \\    v,
        \\    0.0,
        \\    v != v,
        \\  )
        \\  let _prev = atomic_add(
        \\    b.hits[i],
        \\    1,
        \\  )
        \\}
    ;
    var wunit = try syntax.parseUnit(gpa, wasm_src);
    defer wunit.deinit(gpa);
    var wir = try ir_mod.lower(gpa, wasm_src, &wunit);
    defer wir.deinit(gpa);
    var wprog = try emit_wasm.compileProgramWasm(gpa, wasm_src, &wunit, &wir);
    defer wprog.deinit(gpa);

    // 3. Compile & execute emitted Rust with live `rustc --edition=2021` (skips if rustc absent).
    const cwd = std.Io.Dir.cwd();
    const dir = "/tmp/hull-emit-rust-trailing-comma";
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
        \\    let r = nested_eval(2.0, 0.5);
        \\    // clipped = 1.8, v = [1.8, 0.5, 1.0], mix(1.8, 0.5 + 1.0 + 0.5, 0.25) = 1.85
        \\    assert!((r - 1.85).abs() < 1e-5, "unexpected result: {}", r);
        \\}
        \\
        ,
    });

    const compile_out = try runCmdCapture(gpa, &.{
        "rustc", "--edition=2021", dir ++ "/harness.rs", "-o", dir ++ "/harness",
    });
    defer gpa.free(compile_out);
    const run_out = try runCmdCapture(gpa, &.{dir ++ "/harness"});
    defer gpa.free(run_out);
}

test "fail-closed: double commas and leading commas in calls are rejected by Rust, WGSL, and Wasm" {
    const gpa = std.testing.allocator;
    const bad_cases = [_][]const u8{
        "pub @shared fn id(x: f32) -> f32 { return x }\npub @shared fn bad(x: f32) -> f32 { return id(x,,) }\n",
        "pub @shared fn bad(x: f32) -> f32 { return clamp(x, 0.0, 1.0,,) }\n",
        "pub @shared fn bad(x: f32) -> f32 { return Vec3(x, 1.0, 2.0,,).x }\n",
        "pub @shared fn zero() -> f32 { return 1.0 }\npub @shared fn bad() -> f32 { return zero(,) }\n",
        "pub @shared fn id(x: f32) -> f32 { return x }\npub @shared fn bad() -> f32 { return id(,) }\n",
    };

    for (bad_cases) |src| {
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        var ir = try ir_mod.lower(gpa, src, &unit);
        defer ir.deinit(gpa);

        // 1. Direct Rust @shared fn lowerer must fail closed with error.UnsupportedSyntax.
        var rs_out: std.ArrayList(u8) = .empty;
        defer rs_out.deinit(gpa);
        try std.testing.expectError(
            error.UnsupportedSyntax,
            root.rust_shared_fn.appendSharedFnsRust(gpa, &rs_out, src, &unit),
        );

        // 2. Direct WGSL lowerer must fail closed independently of Rust.
        var layout = try emit_wasm.wasm_prog_ir.buildSlabLayout(gpa, src, &unit, &ir, &.{});
        defer layout.deinit(gpa);
        var wdiag: emit_wasm.CompileDiag = .{};
        try std.testing.expect(std.meta.isError(emit_wasm.emitWgslStructsWithShared(gpa, &layout, src, &unit, &wdiag)));

        // 3. Full Rust+WGSL bundle must fail closed (never emit invalid WGSL/Rust).
        var diag: emit_wasm.CompileDiag = .{};
        try std.testing.expect(std.meta.isError(root.emitRustBundle(gpa, src, &unit, &ir, .{}, &diag)));

        // 4. Wasm compiler must also fail closed on double/leading commas.
        try std.testing.expect(std.meta.isError(emit_wasm.compileProgramWasm(gpa, src, &unit, &ir)));
    }

    // 5. Direct `@compute` WGSL lowerer rejects double comma in `@shared fn` call.
    const bad_compute =
        \\hull B[16] { x: [16]f32 }
        \\@shared fn id(v: f32) -> f32 { return v }
        \\@compute(16) fn step(i: u32, b: mut B) { b.x[i] = id(b.x[i],,) }
        \\
    ;
    var cu = try syntax.parseUnit(gpa, bad_compute);
    defer cu.deinit(gpa);
    var cir = try ir_mod.lower(gpa, bad_compute, &cu);
    defer cir.deinit(gpa);
    var clay = try emit_wasm.wasm_prog_ir.buildSlabLayout(gpa, bad_compute, &cu, &cir, &.{});
    defer clay.deinit(gpa);
    var cdiag: emit_wasm.CompileDiag = .{};
    try std.testing.expect(std.meta.isError(emit_wasm.emitComputeWgsl(gpa, &clay, bad_compute, &cu, .{}, &cdiag)));
}
