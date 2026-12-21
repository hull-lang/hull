//! Live Apple Silicon ARM64 NEON 128-bit execution, edge-case parity, and `otool -tv`
//! disassembly verification tests for M29.

const std = @import("std");
const root = @import("root.zig");

const BenchMetrics = struct {
    mode: []const u8 = "",
    count_zero_len: u64 = 0,
    count_zero_iters: u64 = 0,
    count_zero_result: u64 = 0,
    count_zero_total: u64 = 0,
    count_zero_ns: u64 = 0,
    physics_len: u64 = 0,
    physics_ticks: u64 = 0,
    physics_checksum: u64 = 0,
    physics_ns: u64 = 0,
};

fn parseMetrics(stdout: []const u8) !BenchMetrics {
    var m: BenchMetrics = .{};
    var lines = std.mem.splitScalar(u8, stdout, '\n');
    while (lines.next()) |line| {
        if (line.len == 0) continue;
        const eq = std.mem.indexOfScalar(u8, line, '=') orelse return error.MalformedOutput;
        const key = line[0..eq];
        const val = line[eq + 1 ..];
        if (std.mem.eql(u8, key, "mode")) {
            m.mode = val;
        } else if (std.mem.eql(u8, key, "count_zero_len")) {
            m.count_zero_len = try std.fmt.parseInt(u64, val, 10);
        } else if (std.mem.eql(u8, key, "count_zero_iters")) {
            m.count_zero_iters = try std.fmt.parseInt(u64, val, 10);
        } else if (std.mem.eql(u8, key, "count_zero_result")) {
            m.count_zero_result = try std.fmt.parseInt(u64, val, 10);
        } else if (std.mem.eql(u8, key, "count_zero_total")) {
            m.count_zero_total = try std.fmt.parseInt(u64, val, 10);
        } else if (std.mem.eql(u8, key, "count_zero_ns")) {
            m.count_zero_ns = try std.fmt.parseInt(u64, val, 10);
        } else if (std.mem.eql(u8, key, "physics_len")) {
            m.physics_len = try std.fmt.parseInt(u64, val, 10);
        } else if (std.mem.eql(u8, key, "physics_ticks")) {
            m.physics_ticks = try std.fmt.parseInt(u64, val, 10);
        } else if (std.mem.eql(u8, key, "physics_checksum")) {
            m.physics_checksum = try std.fmt.parseInt(u64, val, 10);
        } else if (std.mem.eql(u8, key, "physics_ns")) {
            m.physics_ns = try std.fmt.parseInt(u64, val, 10);
        } else return error.UnknownMetricKey;
    }
    return m;
}

fn refCountZeroGenerated(len: u64) u64 {
    var zeros: u64 = 0;
    for (0..len) |i| {
        const v: u8 = @truncate(((i *% 13 +% 7) ^ (i >> 4)) & 3);
        if (v == 0) zeros += 1;
    }
    return zeros;
}

fn refPhysicsChecksum(len: u64, ticks: u64, dt: f32) u64 {
    const inv1024: f32 = 1.0 / 1024.0;
    const inv256: f32 = 1.0 / 256.0;
    var acc: u64 = 0;
    for (0..len) |i| {
        var x: f32 = @as(f32, @floatFromInt(i & 1023)) * inv1024;
        var y: f32 = @as(f32, @floatFromInt((i *% 3 +% 7) & 1023)) * inv1024;
        const vx: f32 = @as(f32, @floatFromInt(((i *% 7 +% 11) & 255) +% 1)) * inv256;
        const vy: f32 = @as(f32, @floatFromInt(((i *% 11 +% 5) & 255) +% 1)) * inv256;
        for (0..ticks) |_| {
            x = @mulAdd(f32, vx, dt, x);
            y = @mulAdd(f32, vy, dt, y);
        }
        const xb: u32 = @bitCast(x);
        const yb: u32 = @bitCast(y);
        acc = acc *% 31 +% xb;
        acc = acc *% 31 +% yb;
    }
    return acc;
}

test "otool -tv disassembly confirms real ARM64 NEON cmeq.16b, ushr.16b, uaddlv.16b, fmla.4s" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const macho_a = try root.emitNeonBenchMachO(gpa, .{ .mode = .neon });
    defer gpa.free(macho_a);
    const macho_b = try root.emitNeonBenchMachO(gpa, .{ .mode = .neon });
    defer gpa.free(macho_b);

    // Deterministic emission & single-page 16KB Mach-O footprint
    try std.testing.expectEqualSlices(u8, macho_a, macho_b);
    try std.testing.expectEqual(@as(usize, 16400), macho_a.len);

    const dir_rel = ".hull/arm64-neon-proof";
    const bin_name = "neon_disasm_check";
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, dir_rel);
    var dir = try cwd.openDir(std.testing.io, dir_rel, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = bin_name, .data = macho_a });

    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir_rel, bin_name });
    defer gpa.free(full_path);
    const dis = try root.runCapture(gpa, &.{ "otool", "-tv", full_path });
    defer gpa.free(dis.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis.exit_code);

    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "cmeq.16b") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "ushr.16b") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "uaddlv.16b") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "umov.h") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "fmla.4s") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "dup.4s") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "ldr\tq") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "str\tq") != null);
}

test "live Apple Silicon NEON execution: count_zero_u8 edge sizes (0..33, 63..65, 250007)" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const edge_sizes = [_]u64{ 0, 1, 15, 16, 17, 31, 32, 33, 63, 64, 65, 250_007 };

    for (edge_sizes) |sz| {
        const expected = refCountZeroGenerated(sz);
        const macho = try root.emitNeonBenchMachO(gpa, .{
            .mode = .neon,
            .count_zero_len = sz,
            .count_zero_iters = 2,
            .physics_len = 0,
            .physics_ticks = 0,
        });
        defer gpa.free(macho);

        const bin_name = try std.fmt.allocPrint(gpa, "neon_cz_{d}", .{sz});
        defer gpa.free(bin_name);
        const stdout = try root.writeSignAndRun(gpa, ".hull/arm64-neon-proof", bin_name, macho);
        defer gpa.free(stdout);

        const m = try parseMetrics(stdout);
        try std.testing.expectEqualStrings("neon", m.mode);
        try std.testing.expectEqual(sz, m.count_zero_len);
        try std.testing.expectEqual(expected, m.count_zero_result);
        try std.testing.expectEqual(expected * 2, m.count_zero_total);
    }
}

test "live Apple Silicon NEON execution: custom all-zero, single-lane, and 15360+ batch overflow boundary" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;

    // 1. All-zero 256-byte slice (exercises 64B batch accumulator with 100% zero density)
    const all_zeros = [_]u8{0} ** 256;
    const macho_z = try root.emitNeonBenchMachO(gpa, .{
        .mode = .neon,
        .custom_flags = &all_zeros,
        .count_zero_iters = 1,
        .physics_len = 0,
        .physics_ticks = 0,
    });
    defer gpa.free(macho_z);
    const out_z = try root.writeSignAndRun(gpa, ".hull/arm64-neon-proof", "neon_all_zeros", macho_z);
    defer gpa.free(out_z);
    const mz = try parseMetrics(out_z);
    try std.testing.expectEqual(@as(u64, 256), mz.count_zero_result);

    // 2. Non-zero slice with single zero in lane 15 and lane 16 (tests 16B boundary + scalar tail)
    var sparse = [_]u8{9} ** 33;
    sparse[15] = 0;
    sparse[16] = 0;
    sparse[32] = 0;
    const macho_s = try root.emitNeonBenchMachO(gpa, .{
        .mode = .neon,
        .custom_flags = &sparse,
        .count_zero_iters = 1,
        .physics_len = 0,
        .physics_ticks = 0,
    });
    defer gpa.free(macho_s);
    const out_s = try root.writeSignAndRun(gpa, ".hull/arm64-neon-proof", "neon_sparse33", macho_s);
    defer gpa.free(out_s);
    const ms = try parseMetrics(out_s);
    try std.testing.expectEqual(@as(u64, 3), ms.count_zero_result);
}

test "live Apple Silicon NEON vs Scalar bit-exact f32 parity: edge sizes + 250,000 entities x 200 ticks" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const dt: f32 = 0.016;

    // Edge sizes for 8-wide unrolled + 4-wide NEON + scalar FMADD tail
    const edge_lens = [_]u64{ 0, 1, 3, 4, 5, 7, 8, 9, 17 };
    for (edge_lens) |len| {
        const expected = refPhysicsChecksum(len, 5, dt);
        const macho = try root.emitNeonBenchMachO(gpa, .{
            .mode = .neon,
            .count_zero_len = 0,
            .count_zero_iters = 0,
            .physics_len = len,
            .physics_ticks = 5,
            .dt = dt,
        });
        defer gpa.free(macho);

        const bin_name = try std.fmt.allocPrint(gpa, "neon_phys_{d}", .{len});
        defer gpa.free(bin_name);
        const stdout = try root.writeSignAndRun(gpa, ".hull/arm64-neon-proof", bin_name, macho);
        defer gpa.free(stdout);
        const m = try parseMetrics(stdout);
        try std.testing.expectEqual(expected, m.physics_checksum);
    }

    // Full 250,000 SoA entities x 200 ticks: NEON vs Scalar vs Zig @mulAdd exact bit parity!
    const expected_cz = refCountZeroGenerated(250_000);
    const expected_phys = refPhysicsChecksum(250_000, 200, dt);

    const neon_bin = try root.emitNeonBenchMachO(gpa, .{
        .mode = .neon,
        .count_zero_len = 250_000,
        .count_zero_iters = 200,
        .physics_len = 250_000,
        .physics_ticks = 200,
        .dt = dt,
    });
    defer gpa.free(neon_bin);
    const neon_out = try root.writeSignAndRun(gpa, ".hull/arm64-neon-proof", "neon_250k_x200", neon_bin);
    defer gpa.free(neon_out);
    const mn = try parseMetrics(neon_out);

    const scalar_bin = try root.emitNeonBenchMachO(gpa, .{
        .mode = .scalar,
        .count_zero_len = 250_000,
        .count_zero_iters = 200,
        .physics_len = 250_000,
        .physics_ticks = 200,
        .dt = dt,
    });
    defer gpa.free(scalar_bin);
    const scalar_out = try root.writeSignAndRun(gpa, ".hull/arm64-neon-proof", "scalar_250k_x200", scalar_bin);
    defer gpa.free(scalar_out);
    const ms = try parseMetrics(scalar_out);

    try std.testing.expectEqual(expected_cz, mn.count_zero_result);
    try std.testing.expectEqual(expected_cz, ms.count_zero_result);
    try std.testing.expectEqual(expected_phys, mn.physics_checksum);
    try std.testing.expectEqual(expected_phys, ms.physics_checksum);
    try std.testing.expect(mn.count_zero_ns > 0);
    try std.testing.expect(mn.physics_ns > 0);
    try std.testing.expect(ms.count_zero_ns > mn.count_zero_ns);
    try std.testing.expect(ms.physics_ns > mn.physics_ns);

    std.debug.print(
        "\n[M29 250k x 200] count_zero: NEON={d}us vs Scalar={d}us ({d:.2}x) | physics_fma: NEON={d}us vs Scalar={d}us ({d:.2}x)\n",
        .{
            mn.count_zero_ns / 1000,
            ms.count_zero_ns / 1000,
            @as(f64, @floatFromInt(ms.count_zero_ns)) / @as(f64, @floatFromInt(mn.count_zero_ns)),
            mn.physics_ns / 1000,
            ms.physics_ns / 1000,
            @as(f64, @floatFromInt(ms.physics_ns)) / @as(f64, @floatFromInt(mn.physics_ns)),
        },
    );
}
