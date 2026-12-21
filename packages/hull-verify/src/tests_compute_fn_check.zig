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
        .{ .src = "@compute fn step(i: u32, j: u32, b: mut Bodies) { b.x[i] = 1.0 }", .code = "E_COMPUTE_FN_SIGNATURE" },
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
