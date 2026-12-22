//! Tests for Pass 19 (`compute_fn_check.zig`) and for float self-comparison exemptions.

const std = @import("std");
const syntax = @import("hull_syntax");
const root = @import("root.zig");

const TABLES =
    \\hull Params[1] { dt: f32 }
    \\hull Bodies[64] { x: [64]f32, id: [64]u32, pos: [64]Vec3, kind: [64]u8, t: [64]f64, m: [64]Mat4 }
    \\@shared fn twice(x: f32) -> f32 { return x * 2.0 }
    \\@shared fn norm(v: Vec3) -> f32 { return length(v) }
    \\fn cpu_only(x: f32) -> f32 { return x }
    \\
;

fn expectCodes(src: []const u8, expected: ?[]const u8) !void {
    const gpa = std.testing.allocator;
    const full = try std.mem.concat(gpa, u8, &.{ TABLES, src });
    defer gpa.free(full);
    var unit = try syntax.parseUnit(gpa, full);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var rep = try root.verify(gpa, full, &unit);
    defer rep.deinit(gpa);

    var found = false;
    for (rep.diagnostics.items) |d| {
        if (!std.mem.startsWith(u8, d.code, "E_COMPUTE_FN_")) continue;
        found = true;
        const want = expected orelse {
            std.debug.print("unexpected {s}: {s}\n  {s}\n", .{ d.code, d.message, src });
            return error.UnexpectedDiagnostic;
        };
        try std.testing.expectEqualStrings(want, d.code);
        try std.testing.expect(d.byte_end > d.byte_start and d.byte_end <= full.len and d.tip.len > 0);
    }
    if (!found and expected != null) {
        std.debug.print("missing {s}\n  {s}\n", .{ expected.?, src });
        return error.MissingDiagnostic;
    }
}

test "@compute fn verifier accepts valid kernels" {
    for ([_][]const u8{
        "@compute fn step(i: u32, b: mut Bodies, p: Params) { b.x[i] += twice(b.x[i]) * p.dt }",
        "@compute fn step(b: mut Bodies, i: i32) effects pure { b.x[i] = sqrt(abs(b.x[i])) }",
        "@compute fn step(i: u32) -> unit { Bodies.x[i] = Params.dt }",
        "@compute fn step(on: u32, params: Params, b: mut Bodies) { b.pos[on].x = params.dt }",
        "@compute fn step(i: u32, pass: mut Bodies) { pass.id[i] ^= u32(pass.len) }",
    }) |src| try expectCodes(src, null);
}

test "@compute fn verifier rejects invalid signatures, callees, names, columns, and writes" {
    const Case = struct { src: []const u8, code: []const u8 };
    for ([_]Case{
        .{ .src = "@compute fn step(b: mut Bodies) { b.x[0] = 1.0 }", .code = "E_COMPUTE_FN_SIGNATURE" },
        .{ .src = "@compute fn step(i: u32, j: u32, k: u32, l: u32, b: mut Bodies) { b.x[i] = 1.0 }", .code = "E_COMPUTE_FN_SIGNATURE" },
        .{ .src = "@compute fn step(i: u32, k: f32, b: mut Bodies) { b.x[i] = k }", .code = "E_COMPUTE_FN_SIGNATURE" },
        .{ .src = "@compute fn step(i: u32, k: ?u32, b: mut Bodies) { b.x[i] = 1.0 }", .code = "E_COMPUTE_FN_SIGNATURE" },
        .{ .src = "@compute fn step(i: u32, b: Bodies) -> f32 { return b.x[i] }", .code = "E_COMPUTE_FN_SIGNATURE" },
        .{ .src = "@compute fn step(i: u32, b: mut Bodies) { b.x[i] = cpu_only(1.0) }", .code = "E_COMPUTE_FN_CALL" },
        .{ .src = "@compute fn step(i: u32, b: mut Bodies) { b.x[i] = tan(1.0) }", .code = "E_COMPUTE_FN_CALL" },
        .{ .src = "@compute fn step(i: u32, b: mut Bodies) { b.x[i] = norm(Vec3(1.0, 2.0, 3.0)) }", .code = "E_COMPUTE_FN_CALL" },
        .{ .src = "@compute fn step(i: u32, b: mut Bodies) { b.x[i] = 1.0\n emit Ping() }", .code = "E_COMPUTE_FN_CALL" },
        .{ .src = "@compute fn move(i: u32, b: mut Bodies) { b.x[i] = 1.0 }", .code = "E_COMPUTE_FN_NAME" },
        .{ .src = "@compute fn mix(i: u32, b: mut Bodies) { b.x[i] = 1.0 }", .code = "E_COMPUTE_FN_NAME" },
        .{ .src = "@compute fn length(i: u32, b: mut Bodies) { b.x[i] = 1.0 }", .code = "E_COMPUTE_FN_NAME" },
        .{ .src = "@compute fn step(i: u32, b: mut Bodies) { let target = 1.0\n b.x[i] = target }", .code = "E_COMPUTE_FN_NAME" },
        .{ .src = "@compute fn step(i: u32, b: mut Bodies) { let mut _tbl_Bodies = 1.0\n b.x[i] = _tbl_Bodies }", .code = "E_COMPUTE_FN_NAME" },
        .{ .src = "@compute fn step(i: u32, b: mut Bodies) { for loop in 0..4 { b.x[i] += f32(loop) } }", .code = "E_COMPUTE_FN_NAME" },
        .{ .src = "@compute fn step(self: u32, b: mut Bodies) { b.x[self] = 1.0 }", .code = "E_COMPUTE_FN_NAME" },
        .{ .src = "hull Bad[1] { move: f32 }\n@compute fn step(i: u32, b: mut Bodies) { b.x[i] = 1.0 }", .code = "E_COMPUTE_FN_NAME" },
        .{ .src = "@compute fn step(i: u32, b: mut Bodies) { b.kind[i] = 1 }", .code = "E_COMPUTE_FN_COLUMN_TYPE" },
        .{ .src = "@compute fn step(i: u32, b: mut Bodies) { b.x[i] = f32(b.t[i]) }", .code = "E_COMPUTE_FN_COLUMN_TYPE" },
        .{ .src = "@compute fn step(i: u32, b: mut Bodies) { b.x[i] = f32(b.order[i]) }", .code = "E_COMPUTE_FN_COLUMN_TYPE" },
        .{ .src = "@compute fn step(i: u32) { Bodies.kind[i] = 1 }", .code = "E_COMPUTE_FN_COLUMN_TYPE" },
        .{ .src = "@compute fn step(i: u32, b: Bodies) { b.x[i] *= 2.0 }", .code = "E_COMPUTE_FN_WRITE" },
        .{ .src = "@compute fn step(i: u32, b: mut Bodies) { b.len = i }", .code = "E_COMPUTE_FN_WRITE" },
    }) |c| try expectCodes(c.src, c.code);
}

test "`x != x` is exempt only when the initializer of x is a float" {
    const gpa = std.testing.allocator;
    const Case = struct { init: []const u8, is_float: bool };
    for ([_]Case{
        .{ .init = "p", .is_float = true },
        .{ .init = "on", .is_float = true },
        .{ .init = "p + 1", .is_float = true },
        .{ .init = "n as f32", .is_float = true },
        .{ .init = "i32(p) + p", .is_float = true },
        .{ .init = "n", .is_float = false },
        .{ .init = "p as i32", .is_float = false },
        .{ .init = "i32(p) + n", .is_float = false },
    }) |c| {
        const src = try std.fmt.allocPrint(gpa, "hull S {{ x: u32 }}\naction a(s: mut S, p: f32, on: f32, n: i32) {{ let d = {s}\n if d != d {{ s.x = 1 }} }}", .{c.init});
        defer gpa.free(src);
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        var rep = try root.verify(gpa, src, &unit);
        defer rep.deinit(gpa);
        if (rep.hasCode("E_SELF_COMPARE") == c.is_float) {
            std.debug.print("wrong E_SELF_COMPARE result for `let d = {s}`\n", .{c.init});
            return error.WrongSelfCompareResult;
        }
    }
}

test "@compute fn verifier checks atomic_add targets and grid parameters" {
    for ([_][]const u8{
        "@compute(4, 4, 4) fn step(x: u32, y: u32, z: i32, b: mut Bodies) { b.x[(x + y + u32(z)) & 63] = 1.0 }",
        "@compute(8, 8) fn step(x: u32, y: u32, b: mut Bodies) { let old = atomic_add(b.id[x], y)\n b.x[y] = f32(old) }",
        "@compute fn step(i: u32) { atomic_add(Bodies.id[i], 1)\n Bodies.id[i] ^= 3 }",
    }) |src| try expectCodes(src, null);

    const Case = struct { src: []const u8, code: []const u8 };
    for ([_]Case{
        .{ .src = "@compute fn step(i: u32, b: mut Bodies) { atomic_add(b.x[i], 1.0) }", .code = "E_COMPUTE_FN_ATOMIC" },
        .{ .src = "@compute fn step(i: u32, b: mut Bodies) { atomic_add(b.id, 1) }", .code = "E_COMPUTE_FN_ATOMIC" },
        .{ .src = "@compute fn step(i: u32, b: mut Bodies) { let mut n = 0\n atomic_add(n, 1) }", .code = "E_COMPUTE_FN_ATOMIC" },
        .{ .src = "@compute fn step(i: u32, b: mut Bodies) { atomic_add(b.id[i], 1)\n b.id[i] <<= 1 }", .code = "E_COMPUTE_FN_ATOMIC" },
        .{ .src = "action step() { atomic_add(Bodies.id[0], 1) }", .code = "E_COMPUTE_FN_ATOMIC" },
        .{ .src = "@compute fn step(i: u32, b: Bodies) { atomic_add(b.id[i], 1) }", .code = "E_COMPUTE_FN_WRITE" },
        .{ .src = "@compute(4, 4) fn step(x: u32, target: u32, b: mut Bodies) { b.x[x] = 1.0 }", .code = "E_COMPUTE_FN_NAME" },
    }) |c| try expectCodes(c.src, c.code);
}

test "gpu hull tables reject CPU access and do not count toward the slab budget" {
    const gpa = std.testing.allocator;
    const Case = struct { src: []const u8, near: ?[]const u8 };
    for ([_]Case{
        .{ .src = "@compute fn k(i: u32, v: mut Volume) { v.d[i] = 1.0 }", .near = null },
        .{ .src = "@compute fn k(i: u32) { Volume.d[i] = C.x[0] }\naction a() { C.x[0] = 1.0 }", .near = null },
        .{ .src = "action a() { Volume.d[0] = 1.0 }", .near = "Volume.d[0]" },
        .{ .src = "fn a() -> i32 { return Volume.len }", .near = "Volume.len" },
        .{ .src = "action a(v: mut Volume) { C.x[0] = 1.0 }", .near = "Volume) {" },
        .{ .src = "@compute fn k(i: u32, v: mut Volume) { v.d[i] = 1.0 }\naction a() { k(0) }", .near = "k(0)" },
        .{ .src = "gpu hull Bad[8] { on: [8]u32, derived n: u32 = count(on) }", .near = "derived n" },
    }) |c| {
        const full = try std.mem.concat(gpa, u8, &.{ "@budget(hull_kb: 1)\ngpu hull Volume[4096] { d: [4096]f32 }\nhull C[4] { x: [4]f32 }\n", c.src });
        defer gpa.free(full);
        var unit = try syntax.parseUnit(gpa, full);
        defer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
        var rep = try root.verify(gpa, full, &unit);
        defer rep.deinit(gpa);
        try std.testing.expect(rep.total_hull_bytes < 1024);
        var found: ?u32 = null;
        for (rep.diagnostics.items) |d| {
            try std.testing.expect(!std.mem.eql(u8, d.code, "E_BUDGET_HULL_EXCEEDED"));
            if (std.mem.eql(u8, d.code, "E_GPU_ONLY_TABLE")) found = d.byte_start;
        }
        const want: ?u32 = if (c.near) |near| @intCast(std.mem.lastIndexOf(u8, full, near).?) else null;
        std.testing.expectEqual(want, found) catch |err| {
            std.debug.print("source: {s}\n", .{c.src});
            return err;
        };
    }
}
