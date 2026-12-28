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

test "gpu_fn_check validates @gpu_fn helpers, blocks CPU calls/mut tables/recursion, and checks shader-referenced WGSL reserved columns" {
    const gpa = std.testing.allocator;
    // Valid: @gpu_fn reading gpu hull + uniform hull + regular hull, plus UNUSED CPU table with WGSL reserved column `active`!
    const ok_src =
        \\hull Runners[64] {
        \\  active: [64]u8
        \\  hp: [64]f32
        \\}
        \\gpu hull Occ[1024] {
        \\  mat: [1024]u32
        \\}
        \\uniform hull FrameU[1] {
        \\  dir: Vec4
        \\  time: f32
        \\}
        \\hull Weights[16] {
        \\  val: [16]f32
        \\}
        \\gpu hull LightOut[16] {
        \\  cnt: [16]i32
        \\  lit: [16]f32
        \\}
        \\@shared fn clamp01(x: f32) -> f32 {
        \\  return clamp(x, 0.0, 1.0)
        \\}
        \\@gpu_fn
        \\fn sample_occ(idx: u32, occ: Occ, w: Weights) -> f32 {
        \\  return clamp01(f32(occ.mat[idx & u32(1023)]) * w.val[idx & u32(15)])
        \\}
        \\@gpu_fn
        \\fn march(p: Vec2, dir: Vec2, occ: Occ, u: FrameU, w: Weights) -> Vec3 {
        \\  let s = sample_occ(u32(p.x + dir.x), occ, w)
        \\  return Vec3(s, u.time, 1.0)
        \\}
        \\@varying struct VsOut {
        \\  @builtin(position) clip_pos: Vec4
        \\  @location(0) wp: Vec4
        \\}
        \\@fragment fn fs_main(fin: VsOut, u: FrameU, occ: Occ, w: Weights) -> Vec4 {
        \\  return Vec4(march(fin.wp.xy, u.dir.xy, occ, u, w), 1.0)
        \\}
        \\// User-defined `@gpu_fn` named `dpdx` called through another `@gpu_fn` from `@vertex` must NOT false-positive.
        \\@gpu_fn fn dpdx(x: f32) -> f32 {
        \\  return x * 2.0
        \\}
        \\@gpu_fn fn use_user_dpdx(x: f32) -> f32 {
        \\  return dpdx(x)
        \\}
        \\@vertex fn vs_shadow(@builtin(vertex_index) vi: u32) -> Vec4 {
        \\  return Vec4(use_user_dpdx(f32(vi)))
        \\}
        \\@gpu_fn fn accumulate(i: u32, d: i32, l: mut LightOut) {
        \\  let _old = atomic_add(l.cnt[i], d)
        \\  let _sw = atomic_exchange(l.cnt[i], 0i)
        \\  l.lit[i] = f32(d)
        \\}
        \\@compute(16)
        \\fn bake(i: u32, l: mut LightOut) {
        \\  if i < 16u { accumulate(i, 1i, l) }
        \\}
        \\pub action tick(r: mut Runners) {
        \\  r.active[0] = 1
        \\}
    ;
    {
        var unit = try syntax.parseUnit(gpa, ok_src);
        defer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
        var rep = try root.verify(gpa, ok_src, &unit);
        defer rep.deinit(gpa);
        for (rep.diagnostics.items) |d| std.debug.print("unexpected diag: {s}: {s}\n", .{ d.code, d.message });
        try std.testing.expectEqual(@as(usize, 0), rep.diagnostics.items.len);
    }

    const Case = struct { src: []const u8, code: []const u8 };
    for ([_]Case{
        // CPU action calling @gpu_fn fails closed
        .{ .src = "hull T[4] { x: [4]f32 }\n@gpu_fn fn g(t: T) -> f32 { return t.x[0] }\naction a(t: T) { let v = g(t) }", .code = "E_GPU_FN_CPU_CALL" },
        // @shared fn calling @gpu_fn fails closed
        .{ .src = "hull T[4] { x: [4]f32 }\n@gpu_fn fn g(t: T) -> f32 { return t.x[0] }\n@shared fn s(x: f32) -> f32 { return g(T) + x }", .code = "E_GPU_FN_CPU_CALL" },
        // CPU action calling a @compute fn that calls @gpu_fn fails closed
        .{ .src = "hull T[4] { x: [4]f32 }\n@gpu_fn fn g(t: T) -> f32 { return t.x[0] }\n@compute fn k(i: u32, t: mut T) { t.x[i] = g(t) }\naction a() { k(0) }", .code = "E_GPU_FN_CPU_CALL" },
        // @gpu_fn with mut uniform hull fails closed
        .{ .src = "uniform hull U[1] { x: f32 }\n@gpu_fn fn g(u: mut U) -> f32 { return u.x }", .code = "E_GPU_FN_MUT_TABLE" },
        // @gpu_fn with mut table reachable from @fragment fails closed (compute-only)
        .{ .src = "hull T[4] { x: [4]f32 }\n@gpu_fn fn g(t: mut T) -> f32 { return t.x[0] }\n@fragment fn fs(t: T) -> Vec4 { return Vec4(g(t)) }", .code = "E_GPU_FN_STAGE" },
        // @compute passing read-only table to @gpu_fn mut table param fails closed
        .{ .src = "gpu hull T[4] { x: [4]f32 }\n@gpu_fn fn g(i: u32, t: mut T) { t.x[i] = 1.0 }\n@compute(4) fn k(i: u32, t: T) { g(i, t) }", .code = "E_COMPUTE_FN_WRITE" },
        // @gpu_fn writing to a non-mut table fails closed
        .{ .src = "hull T[4] { x: [4]f32 }\n@gpu_fn fn g(t: T) -> f32 { t.x[0] = 1.0\n return t.x[0] }", .code = "E_GPU_FN_MUT_TABLE" },
        // Direct recursion in @gpu_fn fails closed
        .{ .src = "@gpu_fn fn rec(x: f32) -> f32 { return rec(x - 1.0) }", .code = "E_GPU_FN_RECURSION" },
        // Mutual recursion in @gpu_fn fails closed
        .{ .src = "@gpu_fn fn a(x: f32) -> f32 { return b(x) }\n@gpu_fn fn b(x: f32) -> f32 { return a(x) }", .code = "E_GPU_FN_RECURSION" },
        // Shader-referenced table with WGSL reserved column `active` fails closed (@fragment, @compute, @gpu_fn)
        .{ .src = "hull Runners[16] { active: [16]u32 }\n@fragment fn fs(r: Runners) -> Vec4 { return Vec4(f32(r.active[0])) }", .code = "E_WGSL_RESERVED_COLUMN" },
        .{ .src = "hull Bad[16] { filter: [16]f32 }\n@compute fn k(i: u32, b: mut Bad) { b.filter[i] = 1.0 }", .code = "E_WGSL_RESERVED_COLUMN" },
        .{ .src = "gpu hull Bad[16] { pass: [16]u32 }\n@gpu_fn fn h(b: Bad) -> u32 { return b.pass[0] }", .code = "E_WGSL_RESERVED_COLUMN" },
        // @vertex / @compute reaching derivatives via @gpu_fn fails closed (E_GPU_FN_STAGE)
        .{ .src = "@gpu_fn fn d(x: f32) -> f32 { return dpdx(x) }\n@vertex fn vs(@builtin(vertex_index) vi: u32) -> Vec4 { return Vec4(d(f32(vi))) }", .code = "E_GPU_FN_STAGE" },
        .{ .src = "gpu hull Out[16] { v: [16]f32 }\n@gpu_fn fn d(x: f32) -> f32 { return fwidth(x) }\n@compute fn cs(i: u32, o: mut Out) { o.v[i] = d(f32(i)) }", .code = "E_GPU_FN_STAGE" },
        // @compute reaching a @gpu_fn using @varying struct (return OR body constructor) fails closed (E_GPU_FN_STAGE)
        .{ .src = "@varying struct VsOut { @builtin(position) pos: Vec4 }\ngpu hull Out[16] { v: [16]f32 }\n@gpu_fn fn mk() -> VsOut { return VsOut(Vec4(0.0)) }\n@compute fn cs(i: u32, o: mut Out) { let s = mk()\n o.v[i] = s.pos.x }", .code = "E_GPU_FN_STAGE" },
        .{ .src = "@varying struct VsOut { @builtin(position) pos: Vec4 }\ngpu hull Out[16] { v: [16]f32 }\n@gpu_fn fn g(x: f32) -> f32 { let v = VsOut(Vec4(x))\n return v.pos.x }\n@compute fn cs(i: u32, o: mut Out) { o.v[i] = g(1.0) }", .code = "E_GPU_FN_STAGE" },
        // @vertex / @compute reaching `discard` via @gpu_fn fails closed (E_GPU_FN_STAGE)
        .{ .src = "@gpu_fn fn cut(x: f32) -> f32 { if x < 0.5 { discard }\n return x }\n@vertex fn vs(@builtin(vertex_index) vi: u32) -> Vec4 { return Vec4(cut(f32(vi))) }", .code = "E_GPU_FN_STAGE" },
        // @gpu_fn colliding with @varying struct name fails closed (E_GPU_FN_NAME)
        .{ .src = "@varying struct VsOut { @builtin(position) pos: Vec4 }\n@gpu_fn fn VsOut(x: f32) -> f32 { return x }", .code = "E_GPU_FN_NAME" },
        // @gpu_fn calling workgroup_barrier reachable from @fragment fails closed (E_GPU_FN_STAGE)
        .{ .src = "@gpu_fn fn sync() { workgroup_barrier() }\n@fragment fn fs() -> Vec4 { sync()\n return Vec4(1.0) }", .code = "E_GPU_FN_STAGE" },
        // CPU hull table with f16/Vec4h column fails closed (E_GPU_ONLY_TABLE)
        .{ .src = "hull BadHalf[16] { w: [16]Vec4h }", .code = "E_GPU_ONLY_TABLE" },
        // @gpu_fn atomic_add on non-mut table fails closed
        .{ .src = "gpu hull T[16] { cnt: [16]i32 }\n@gpu_fn fn g(i: u32, t: T) { let _x = atomic_add(t.cnt[i], 1i) }", .code = "E_GPU_FN_MUT_TABLE" },
        // @gpu_fn direct @workgroup hull reference reachable from @fragment fails closed
        .{ .src = "@workgroup hull W[16] { x: [16]f32 }\n@gpu_fn fn r() -> f32 { return W.x[0] }\n@fragment fn fs() -> Vec4 { return Vec4(r()) }", .code = "E_GPU_FN_STAGE" },
        // @gpu_fn non-atomic operator on atomic column fails closed (only when atomic helper is compute-reachable!)
        .{ .src = "gpu hull T[16] { cnt: [16]i32 }\n@gpu_fn fn g(i: u32, t: mut T) { let _x = atomic_add(t.cnt[i], 1i)\n t.cnt[i] *= 2i }\n@compute(16) fn k(i: u32, t: mut T) { g(i, t) }", .code = "E_COMPUTE_FN_ATOMIC" },
        // @gpu_fn accessing .order or narrow u8 column fails closed in hull check
        .{ .src = "gpu hull T[16] { x: [16]u32 }\n@gpu_fn fn g(i: u32, t: mut T) { t.order[i] = 1u }", .code = "E_COMPUTE_FN_COLUMN_TYPE" },
        .{ .src = "gpu hull T[16] { x: [16]u8 }\n@gpu_fn fn g(i: u32, t: mut T) { t.x[i] = 1u }", .code = "E_COMPUTE_FN_COLUMN_TYPE" },
        // @gpu_fn local shadowing table parameter fails closed
        .{ .src = "gpu hull T[4] { x: f32 }\n@gpu_fn fn g(b: mut T) { let mut b = Vec3(1.0, 2.0, 3.0)\n b.x = 4.0 }", .code = "E_GPU_FN_NAME" },
        // Mismatched table type passed to @gpu_fn mut parameter fails closed
        .{ .src = "gpu hull A[16] { x: [16]f32 }\ngpu hull B[16] { x: [16]f32 }\n@gpu_fn fn w(i: u32, a: mut A) { a.x[i] = 1.0 }\n@compute(16) fn k(i: u32, b: mut B) { w(i, b) }", .code = "E_GPU_FN_SIGNATURE" },
        // Bare global table passed to @gpu_fn mut parameter without caller mut param fails closed
        .{ .src = "gpu hull A[16] { x: [16]f32 }\n@gpu_fn fn w(i: u32, a: mut A) { a.x[i] = 1.0 }\n@compute(16) fn k(i: u32) { w(i, A) }", .code = "E_COMPUTE_FN_WRITE" },
        // Mixing plain gid + @builtin(...) on @compute fn fails closed (E_COMPUTE_FN_SIGNATURE)
        .{ .src = "gpu hull Out[16] { x: [16]f32 }\n@compute(16) fn k(i: u32, @builtin(local_invocation_index) lid: u32, o: mut Out) { o.x[i] = f32(lid) }", .code = "E_COMPUTE_FN_SIGNATURE" },
    }) |c| {
        var unit = try syntax.parseUnit(gpa, c.src);
        defer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
        var rep = try root.verify(gpa, c.src, &unit);
        defer rep.deinit(gpa);
        if (!rep.hasCode(c.code)) {
            std.debug.print("expected {s} for:\n{s}\ngot:\n", .{ c.code, c.src });
            for (rep.diagnostics.items) |d| std.debug.print("  {s}: {s}\n", .{ d.code, d.message });
            return error.MissingDiagnostic;
        }
    }
}
