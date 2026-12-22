//! M44 Tests: Native Apple Silicon Metal Compute Shaders (`@canvas ComputePass` -> MSL `kernel void`),
//! strict tree-shaking, and live Apple M4 Max Metal GPU 65,536-particle 1,000-frame benchmark + parity proof.

const std = @import("std");
const builtin = @import("builtin");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const root = @import("root.zig");
const msl_compute = @import("msl_compute.zig");
const metal_compute_harness = @import("metal_compute_harness.zig");

const PARTICLES_65K_SLAB =
    \\theme Lab {
    \\  surface: #0b1020
    \\  primary: #38bdf8
    \\  border: #1e293b
    \\}
    \\hull Particles[65536] {
    \\  x: [65536]f32
    \\  y: [65536]f32
    \\  vx: [65536]f32
    \\  vy: [65536]f32
    \\}
    \\view ParticleSim(p: Particles) uses Lab {
    \\  @canvas Canvas(label: "Particles", role: Img, bg: Lab.surface, border: Lab.border) {
    \\    @canvas ComputePass(source: Particles, workgroup: 64, mode: "integrate")
    \\  }
    \\}
;

const PARTICLES_WITH_AUX_SLAB =
    \\theme Lab { surface: #0b1020, primary: #38bdf8 }
    \\hull Particles[1024] {
    \\  vx: [1024]f32
    \\  vy: [1024]f32
    \\  x: [1024]f32
    \\  y: [1024]f32
    \\}
    \\hull Field[1024] {
    \\  density: [1024]f32
    \\}
    \\view AuxSim(p: Particles, f: Field) uses Lab {
    \\  @canvas Canvas(label: "AuxSim", role: Img, bg: Lab.surface) {
    \\    ComputePass(source: Particles, aux: Field, workgroup: 64, mode: "integrate")
    \\  }
    \\}
;

const BenchParity = struct {
    elements_checked: usize,
    max_abs_err: f64,
    mismatches_gt_1e5: u32,
    exact_bit_matches: u32,
    parity_pass: bool,
    gpu_hash: []const u8,
    cpu_hash: []const u8,
};

const BenchReport = struct {
    milestone: []const u8,
    surface: []const u8,
    device: []const u8,
    kernel: []const u8,
    storage_mode: []const u8,
    msl_errors: u32,
    msl_warnings: u32,
    msl_bytes: usize,
    particles: u32,
    buffer_bytes: usize,
    threads_per_threadgroup: u32,
    threadgroups_per_grid: u32,
    frames: u32,
    traffic_bytes_per_frame: u64,
    total_traffic_bytes: u64,
    gpu_total_ms: f64,
    gpu_us_per_frame: f64,
    gpu_effective_gb_s: f64,
    wall_total_ms: f64,
    wall_us_per_frame: f64,
    wall_effective_gb_s: f64,
    cpu_ref_total_ms: f64,
    cpu_ref_us_per_frame: f64,
    cpu_ref_effective_gb_s: f64,
    gpu_speedup_vs_cpu_ref: f64,
    parity: BenchParity,
};

fn runCapture(gpa: std.mem.Allocator, argv: []const []const u8) !struct { exit_code: u8, stdout: []u8, stderr: []u8 } {
    var child = try std.process.spawn(std.testing.io, .{
        .argv = argv,
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    errdefer child.kill(std.testing.io);

    var out_list: std.ArrayList(u8) = .empty;
    errdefer out_list.deinit(gpa);
    if (child.stdout) |*sf| {
        var rbuf: [1024]u8 = undefined;
        var r = sf.reader(std.testing.io, &rbuf);
        var chunk: [512]u8 = undefined;
        while (true) {
            const n = r.interface.readSliceShort(&chunk) catch 0;
            if (n == 0) break;
            try out_list.appendSlice(gpa, chunk[0..n]);
        }
    }

    var err_list: std.ArrayList(u8) = .empty;
    errdefer err_list.deinit(gpa);
    if (child.stderr) |*ef| {
        var rbuf: [1024]u8 = undefined;
        var r = ef.reader(std.testing.io, &rbuf);
        var chunk: [512]u8 = undefined;
        while (true) {
            const n = r.interface.readSliceShort(&chunk) catch 0;
            if (n == 0) break;
            try err_list.appendSlice(gpa, chunk[0..n]);
        }
    }

    const term = try child.wait(std.testing.io);
    const code: u8 = switch (term) {
        .exited => |c| c,
        else => return error.ProcessTerminatedAbnormally,
    };
    return .{
        .exit_code = code,
        .stdout = try out_list.toOwnedSlice(gpa),
        .stderr = try err_list.toOwnedSlice(gpa),
    };
}

test "M44 tree-shaking: tests/fixtures/gpu_chart.hull emits 0 bytes of ComputePass MSL" {
    const gpa = std.testing.allocator;
    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/gpu_chart.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(src);

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    var cpasses = try msl_compute.extract(gpa, src, &unit, &ir);
    defer cpasses.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), cpasses.passes.items.len);

    var cp_only: std.ArrayList(u8) = .empty;
    defer cp_only.deinit(gpa);
    try msl_compute.appendMsl(gpa, &cp_only, &cpasses, true);
    try std.testing.expectEqual(@as(usize, 0), cp_only.items.len);

    var bundle = try root.emitNativeBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "cs_cp_") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "ComputeU") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "cp_src") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "cp_aux") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "decimate_minmax") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "vs_path") != null);
}

test "M44 MSL compute emission: ComputePass(source: Particles, workgroup: 64, mode: integrate) and aux" {
    const gpa = std.testing.allocator;

    // 1. Standard 65,536-particle integrate pass
    {
        var unit = try syntax.parseUnit(gpa, PARTICLES_65K_SLAB);
        defer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

        var bundle = try root.emitNativeBundle(gpa, PARTICLES_65K_SLAB, &unit);
        defer bundle.deinit(gpa);

        try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "#include <metal_stdlib>") != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "struct ComputeU") != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "kernel void cs_cp_0(") != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "constant ComputeU& cp_u [[buffer(0)]]") != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "device float* cp_src [[buffer(1)]]") != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "uint gid [[thread_position_in_grid]]") != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "cp_aux") == null);
        // Canonical hull-ir alphabetical SoA column layout: vx=0, vy=1, x=2, y=3
        try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "uint xi = 2u * cap + idx;") != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "uint yi = 3u * cap + idx;") != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "uint vxi = 0u * cap + idx;") != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "uint vyi = 1u * cap + idx;") != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.manifest_json, "\"compute_passes\":1") != null);
    }

    // 2. Reordered columns + optional aux [[buffer(2)]]
    {
        var unit = try syntax.parseUnit(gpa, PARTICLES_WITH_AUX_SLAB);
        defer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

        var bundle = try root.emitNativeBundle(gpa, PARTICLES_WITH_AUX_SLAB, &unit);
        defer bundle.deinit(gpa);

        try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "device float* cp_aux [[buffer(2)]]") != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "uint xi = 2u * cap + idx;") != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.metal_src, "uint vxi = 0u * cap + idx;") != null);
    }
}

test "M44 live Apple Silicon Metal GPU compute compile, 65536-particle 1000-frame parity & benchmark" {
    if (builtin.os.tag != .macos) return error.SkipZigTest;
    const gpa = std.testing.allocator;

    var unit = try syntax.parseUnit(gpa, PARTICLES_65K_SLAB);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var ir = try ir_mod.lower(gpa, PARTICLES_65K_SLAB, &unit);
    defer ir.deinit(gpa);

    var cpasses = try msl_compute.extract(gpa, PARTICLES_65K_SLAB, &unit, &ir);
    defer cpasses.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), cpasses.passes.items.len);

    var bundle = try root.emitNativeBundleWithCompute(gpa, &ir, &cpasses);
    defer bundle.deinit(gpa);

    const bench_objc = try metal_compute_harness.emitComputeBenchHarness(gpa, bundle.metal_src, &cpasses.passes.items[0], 1000);
    defer gpa.free(bench_objc);

    const cwd = std.Io.Dir.cwd();
    const out_rel = ".hull/metal-compute-bench";
    try cwd.createDirPath(std.testing.io, out_rel);
    var out_dir = try cwd.openDir(std.testing.io, out_rel, .{});
    defer out_dir.close(std.testing.io);
    try out_dir.writeFile(std.testing.io, .{ .sub_path = "shaders.metal", .data = bundle.metal_src });
    try out_dir.writeFile(std.testing.io, .{ .sub_path = "compute_bench.m", .data = bench_objc });

    const cc = try runCapture(gpa, &.{
        "clang", "-Wall", "-Wextra", "-Werror", "-O2", "-fobjc-arc",
        "-framework", "Metal", "-framework", "Foundation",
        ".hull/metal-compute-bench/compute_bench.m",
        "-o", ".hull/metal-compute-bench/compute_bench",
    });
    defer gpa.free(cc.stdout);
    defer gpa.free(cc.stderr);
    if (cc.exit_code != 0) {
        std.debug.print("clang failed ({d}): {s}\n", .{ cc.exit_code, cc.stderr });
    }
    try std.testing.expectEqual(@as(u8, 0), cc.exit_code);

    const run = try runCapture(gpa, &.{"./.hull/metal-compute-bench/compute_bench"});
    defer gpa.free(run.stdout);
    defer gpa.free(run.stderr);
    if (run.exit_code != 0) {
        std.debug.print("compute_bench failed ({d}): {s}\n{s}\n", .{ run.exit_code, run.stderr, run.stdout });
    }
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);

    var parsed = try std.json.parseFromSlice(BenchReport, gpa, run.stdout, .{ .ignore_unknown_fields = true });
    defer parsed.deinit();
    const r = parsed.value;

    try std.testing.expectEqual(@as(u32, 0), r.msl_errors);
    try std.testing.expectEqual(@as(u32, 0), r.msl_warnings);
    try std.testing.expectEqualStrings("MTLStorageModeShared", r.storage_mode);
    try std.testing.expectEqual(@as(u32, 65536), r.particles);
    try std.testing.expectEqual(@as(usize, 1048576), r.buffer_bytes);
    try std.testing.expectEqual(@as(u32, 64), r.threads_per_threadgroup);
    try std.testing.expectEqual(@as(u32, 1024), r.threadgroups_per_grid);
    try std.testing.expectEqual(@as(u32, 1000), r.frames);
    try std.testing.expect(r.parity.parity_pass);
    try std.testing.expectEqual(@as(usize, 262144), r.parity.elements_checked);
    try std.testing.expectEqual(@as(u32, 0), r.parity.mismatches_gt_1e5);
    try std.testing.expect(r.parity.max_abs_err < 1e-5);
    try std.testing.expect(r.gpu_us_per_frame > 0.0);
    try std.testing.expect(r.gpu_effective_gb_s > 0.0);

    try out_dir.writeFile(std.testing.io, .{ .sub_path = "metal-compute-bench.json", .data = run.stdout });
}
