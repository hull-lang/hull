//! Regression tests for the typed `.hull` -> WGSL lowerer. Every construct lowers exactly or fails
//! with a source location; nothing becomes a literal `0` and no statement disappears.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const root = @import("root.zig");

const TABLES =
    \\hull Params[1] { dt: f32, n: i32 }
    \\hull Bodies[64] { x: [64]f32, vx: [64]f32, id: [64]u32, s: [64]i32, pos: [64]Vec3, kind: [64]u8, t: [64]f64 }
    \\
;

const Compiled = union(enum) { ok: root.ProgramWasmBundle, failed: root.CompileDiag };

fn compile(gpa: std.mem.Allocator, src: []const u8) !Compiled {
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    var diag: root.CompileDiag = .{};
    const bundle = root.compileProgramWasmWithDiag(gpa, src, &unit, &ir, &diag) catch |err| {
        if (err == error.OutOfMemory) return err;
        return .{ .failed = diag };
    };
    return .{ .ok = bundle };
}

/// Compiles `body` as a kernel `k(i: u32, b: mut Bodies, p: Params)` and checks for WGSL snippets.
fn expectKernel(body: []const u8, snippets: []const []const u8) !void {
    const gpa = std.testing.allocator;
    const src = try std.fmt.allocPrint(gpa, "{s}@compute fn k(i: u32, b: mut Bodies, p: Params) {{\n{s}\n}}\n", .{ TABLES, body });
    defer gpa.free(src);
    try expectWgsl(src, snippets);
}

fn expectWgsl(src: []const u8, snippets: []const []const u8) !void {
    const gpa = std.testing.allocator;
    var result = try compile(gpa, src);
    switch (result) {
        .failed => |d| {
            std.debug.print("{d}:{d}: {s} (near '{s}')\n{s}\n", .{ d.line, d.col, d.message, d.token_text, src });
            return error.UnexpectedCompileFailure;
        },
        .ok => |*prog| {
            defer prog.deinit(gpa);
            const wgsl = prog.compute_wgsl orelse prog.wgsl_structs;
            for (snippets) |snippet| if (std.mem.indexOf(u8, wgsl, snippet) == null) {
                std.debug.print("missing `{s}` in:\n{s}\n", .{ snippet, wgsl[std.mem.indexOf(u8, wgsl, "\nfn ") orelse 0 ..] });
                return error.MissingSnippet;
            };
        },
    }
}

/// Compiles `src` and checks that it fails at the last occurrence of `near`.
fn expectFailure(src: []const u8, near: []const u8) !void {
    const gpa = std.testing.allocator;
    var result = try compile(gpa, src);
    switch (result) {
        .ok => |*prog| {
            defer prog.deinit(gpa);
            std.debug.print("compiled, but must fail near `{s}`:\n{s}\n", .{ near, src });
            return error.UnexpectedSuccess;
        },
        .failed => |d| {
            const expected = std.mem.lastIndexOf(u8, src, near) orelse return error.BadTestCase;
            if (d.byte_offset != expected) {
                std.debug.print("failed at {d}:{d} near '{s}' ({s}), expected near `{s}`:\n{s}\n", .{ d.line, d.col, d.token_text, d.message, near, src });
                return error.WrongLocation;
            }
            try std.testing.expect(d.message.len > 0 and d.hint.len > 0);
        },
    }
}

fn expectKernelFailure(body: []const u8, near: []const u8) !void {
    const gpa = std.testing.allocator;
    const src = try std.fmt.allocPrint(gpa, "{s}@compute fn k(i: u32, b: mut Bodies, p: Params) {{\n{s}\n}}\n", .{ TABLES, body });
    defer gpa.free(src);
    try expectFailure(src, near);
}

test "contextual keywords and if expressions lower instead of becoming 0" {
    try expectWgsl(
        \\@shared fn pick(on: f32, params: f32) -> f32 {
        \\  let at = if on > params { on } else { params * 2.0 }
        \\  return at - on
        \\}
    , &.{ "fn pick(on: f32, params: f32) -> f32 {", "let at = select(params * 2.0, on, (on > params));", "return at - on;" });
    try expectKernel("b.x[i] = if i > 3 { 1.0 } else if i > 1 { 2.0 } else { 3.0 }", &.{"= select(select(3.0, 2.0, (i > 1u)), 1.0, (i > 3u));"});
}

test "loop variables are i32 and `len` converts from the u32 header field" {
    try expectKernel(
        \\let mut t: f32 = 0.0
        \\for j in 0..b.len {
        \\  if u32(j) != i { t += b.x[j] }
        \\}
        \\for m in 0..=p.n { t += f32(m) }
        \\b.vx[i] = t
    , &.{
        "for (var j: i32 = 0; j < i32(_tbl_Bodies._len); j += 1) {",
        "if (u32(j) != i) {",
        "for (var m: i32 = 0; m <= _hull_end_0; m += 1) {",
    });
    // The name ends in `u`, which selected a u32 loop variable before.
    try expectWgsl(
        \\@shared fn sum(menu: i32) -> f32 {
        \\  let mut t: f32 = 0.0
        \\  for i in 0..menu { t += f32(i) }
        \\  return t
        \\}
    , &.{"for (var i: i32 = 0; i < menu; i += 1) {"});
    try expectWgsl(TABLES ++
        \\@compute fn k(i: i32, b: mut Bodies) {
        \\  for j in 0..b.len { if j != i { b.vx[i] += b.x[j] } }
        \\}
    , &.{ "let i: i32 = i32(_hull_gid.x);", "if (j != i) {" });
}

test "a loop bound that the body can change is evaluated once" {
    try expectKernel("let mut n: i32 = 4\nfor j in 0..n { n += 1 }\nb.s[i] = n", &.{ "let _hull_end_0: i32 = n;", "j < _hull_end_0;" });
}

test "table bindings use a reserved prefix, so locals and builtins cannot collide with them" {
    try expectWgsl(TABLES ++
        \\@compute fn a(i: u32, mix: mut Bodies, p: Params) { mix.x[i] = mix(mix.x[i], 1.0, p.dt) }
        \\@compute fn c(i: u32, b: mut Bodies) { let p = 2.0
        \\  b.x[i] = p }
    , &.{
        "var<storage, read_write> _tbl_Bodies: BodiesSlab;",
        "var<storage, read> _tbl_Params: ParamsSlab;",
        "= mix(_tbl_Bodies.x[i], 1.0, _tbl_Params.dt);",
        "let p = 2.0;",
    });
}

test "a kernel name can match a WGSL builtin unless GPU code calls that name" {
    try expectWgsl(TABLES ++ "@compute fn step(i: u32, b: mut Bodies) { b.x[i] = 1.0 }", &.{"fn step(@builtin(global_invocation_id)"});
    try expectFailure(TABLES ++
        \\@shared fn norm(v: Vec3) -> f32 { return length(v) }
        \\@compute fn length(i: u32, b: mut Bodies) { b.x[i] = 1.0 }
    , "length(i: u32");
}

test "every compound assignment to a direct table reference makes its binding read_write" {
    const gpa = std.testing.allocator;
    for ([_][]const u8{ "Bodies.x[i] *= 2.0", "Bodies.x[i] /= 2.0", "Bodies.id[i] |= 2", "Bodies.id[i] &= 2", "Bodies.id[i] <<= 2", "Bodies.id[i] >>= 2", "Bodies.id[i] ^= 2" }) |stmt| {
        const src = try std.fmt.allocPrint(gpa, "{s}@compute fn k(i: u32) {{ {s} }}\n", .{ TABLES, stmt });
        defer gpa.free(src);
        try expectWgsl(src, &.{ "var<storage, read_write> _tbl_Bodies: BodiesSlab;", "if (_hull_gid.x >= _tbl_Bodies._len) { return; }" });
    }
}

test "constants fold with Wasm integer rules" {
    try expectKernel("b.id[i] = 1 << 33\nb.s[i] = 2147483647 + 1\nb.x[i] = floor(5 / 2)", &.{ "_tbl_Bodies.id[i] = 2u;", "_tbl_Bodies.x[i] = floor(2.0);" });
    try expectKernel("b.x[i] = clamp(b.x[i], p.dt, 1.0)", &.{"min(max(_tbl_Bodies.x[i], _tbl_Params.dt), 1.0)"});
}

test "columns without an exact 32-bit storage form fail at the column name" {
    try expectKernelFailure("b.kind[i] = 1", "kind[i]");
    try expectKernelFailure("b.x[i] = f32(b.t[i])", "t[i]");
    try expectKernelFailure("b.x[i] = f32(b.order[i])", "order[i]");
}

test "constructs without an exact WGSL form fail with a location" {
    try expectKernelFailure("let target = 1.0\nb.x[i] = target", "target = 1.0");
    try expectKernelFailure("b.x[i] = f32(1 / 0)", "/ 0");
    try expectKernelFailure("let v = 1.0\nlet v = 2.0\nb.x[i] = v", "v = 2.0");
    try expectKernelFailure("p.dt = 1.0", "p.dt");
    try expectKernelFailure("b.len = 4", "b.len");
    try expectKernelFailure("b.x[64] = 1.0", "64]");
    try expectFailure("@shared fn f(x: f32) -> f32 { if x > 0.0 { return 1.0 } }", "}");
    try expectFailure("@shared fn f(v: Vec3) -> f32 { return f(v) }", "f(v) }");
    try expectFailure("@shared fn f(v: Vec3) -> f32 { return \"text\" }", "\"text\"");
    try expectFailure("@shared fn f(v: Vec3) -> f32 { return v.x + missing }", "missing");
    try expectFailure("fn cpu(x: f32) -> f32 { return x }\n@shared fn f(v: Vec3) -> f32 { return cpu(v.x) }", "cpu(v.x)");
}

test "invalid kernel signatures fail when `hull check` did not run" {
    try expectFailure(TABLES ++ "@compute fn k(b: mut Bodies) { b.x[0] = 1.0 }", "k(b");
    try expectFailure(TABLES ++ "@compute fn k(i: u32, j: u32, k: u32, l: u32, b: mut Bodies) { b.x[i] = 1.0 }", "l: u32");
    try expectFailure(TABLES ++ "@compute fn k(i: u32, g: f32, b: mut Bodies) { b.x[i] = g }", "f32, b");
    try expectFailure(TABLES ++ "@compute fn k(i: u32, b: Bodies) -> f32 { return b.x[i] }", "f32 {");
    try expectFailure(TABLES ++ "@compute fn move(i: u32, b: mut Bodies) { b.x[i] = 1.0 }", "move");
    try expectFailure("hull Bad[8] { target: [8]f32 }\n@compute fn k(i: u32, b: mut Bad) { b.target[i] = 1.0 }", "target: [8]");
}

test "bit-exact WGSL strength reduction, algebraic identities, and constant-cond if folding" {
    try expectKernel(
        \\let q: u32 = b.id[i] / 8
        \\let r: u32 = b.id[i] % 16
        \\let s: i32 = b.s[i] / 8
        \\let fx: f32 = b.x[i] * 1.0 / 4.0
        \\let id_u: u32 = b.id[i] + 0 | 0
        \\let sel: f32 = if 2 > 1 { fx } else { b.vx[i] }
        \\b.id[i] = q + r + id_u
        \\b.s[i] = s
        \\b.x[i] = sel
    , &.{
        "let q: u32 = _tbl_Bodies.id[i] >> 3u;",
        "let r: u32 = _tbl_Bodies.id[i] & 15u;",
        "let s: i32 = _tbl_Bodies.s[i] / 8;",
        "let fx: f32 = _tbl_Bodies.x[i] * 0.25;",
        "let id_u: u32 = _tbl_Bodies.id[i];",
        "let sel: f32 = fx;",
    });
    try expectWgsl(
        \\@shared fn scale_v(v: Vec3) -> Vec3 {
        \\  let a = v / 2.0 * 1.0
        \\  return 1.0 * a
        \\}
    , &.{
        "let a = v * 0.5;",
        "return a;",
    });
}

test "algebraic identity and constant-cond if folds strip lvalue and int_lit metadata" {
    // Folded constant-cond `if` with an i32 literal arm and an i32 variable arm must produce a typed i32 rvalue,
    // never leaking `int_lit = true` to silently coerce into u32.
    try expectFailure("@shared fn bad_mix(v: Vec3, s: i32, u: u32) -> f32 {\n  let x = (if 1 == 1 { 1 } else { s }) + u\n  return v.x + f32(x)\n}", "+ u");
    // Folded algebraic identity (`wrapping_add(x, 0)`) must return an rvalue, not an assignable place.
    try expectFailure("@shared fn bad_wrap(v: Vec3, a: u32) -> f32 {\n  let mut x: u32 = a\n  wrapping_add(x, 0) = 5\n  return v.x + f32(x)\n}", "wrapping_add");
}
