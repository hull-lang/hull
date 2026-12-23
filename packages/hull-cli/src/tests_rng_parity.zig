//! Bit-exact parity of `hash_u32`, `rand_f32`, and `wrapping_*` across five executions:
//! the reference formula, `hull-wasm-vm`, Node V8, the emitted Rust, and the emitted WGSL.
//! No WGSL runtime is a dependency here, so `rustc` compiles the emitted WGSL text itself:
//! with overflow checks off, Rust `u32`/`i32` `+ - * ^ >>` have the WGSL semantics.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const emit_gpu = @import("hull_emit_gpu");
const emit_rust = @import("hull_emit_rust");
const emit_wasm = @import("hull_emit_wasm");
const vm = @import("hull_wasm_vm");

const SRC =
    \\pub @shared fn mix_i(a: i32, b: i32) -> i32 {
    \\  return wrapping_sub(wrapping_mul(a, b), wrapping_add(b, 2147483647))
    \\}
    \\
    \\pub @shared fn mix_u(a: u32, b: u32) -> u32 {
    \\  return wrapping_add(wrapping_mul(a, 747796405), wrapping_sub(3, b))
    \\}
    \\
    \\pub @shared fn unit(seed: u32) -> f32 {
    \\  return rand_f32(seed)
    \\}
    \\
    \\pub @shared fn word(x: u32) -> u32 {
    \\  return hash_u32(x)
    \\}
    \\
;

const CASES = 4096;
const DIR = ".hull/test-rng-parity";

/// Walks the edge values first, then spreads over the whole `u32` range.
fn input(i: u32) u32 {
    const edges = [_]u32{ 0, 1, 2, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff };
    return if (i < edges.len) edges[i] else i *% 0x9e37_79b9;
}

fn run(gpa: std.mem.Allocator, argv: []const []const u8) ![]u8 {
    const res = std.process.run(gpa, std.testing.io, .{ .argv = argv }) catch |err| {
        return if (err == error.FileNotFound) error.SkipZigTest else err;
    };
    defer gpa.free(res.stderr);
    errdefer gpa.free(res.stdout);
    if (res.term != .exited or res.term.exited != 0) {
        std.debug.print("cmd `{s}` failed:\n{s}\n", .{ argv[0], res.stderr });
        return error.CommandFailed;
    }
    return res.stdout;
}

/// Rewrites WGSL `12u` literals as Rust `12u32`. All other emitted text is valid Rust.
fn wgslAsRust(gpa: std.mem.Allocator, wgsl: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    for (wgsl, 0..) |c, i| {
        try out.append(gpa, c);
        if (c != 'u' or i == 0 or !std.ascii.isDigit(wgsl[i - 1])) continue;
        if (i + 1 < wgsl.len and std.ascii.isAlphanumeric(wgsl[i + 1])) continue;
        try out.appendSlice(gpa, "32");
    }
    return out.toOwnedSlice(gpa);
}

const RUST_MAIN = std.fmt.comptimePrint(
    \\fn input(i: u32) -> u32 {{
    \\    let edges = [0, 1, 2, 0x7fff_ffff, 0x8000_0000, 0xffff_ffff_u32];
    \\    if (i as usize) < edges.len() {{ edges[i as usize] }} else {{ i.wrapping_mul(0x9e37_79b9) }}
    \\}}
    \\fn main() {{
    \\    for i in 0..{d}u32 {{
    \\        let (a, b) = (input(i), input(i + 1));
    \\        println!("{{}} {{}} {{}} {{}}", word(a), unit(a).to_bits(), mix_u(a, b), mix_i(a as i32, b as i32) as u32);
    \\    }}
    \\}}
    \\
, .{CASES});

test "hash_u32, rand_f32, and wrapping_* are bit-exact across reference, VM, V8, Rust, and WGSL" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    var unit = try syntax.parseUnit(gpa, SRC);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var module = try ir.lower(gpa, SRC, &unit);
    defer module.deinit(gpa);
    var prog = try emit_wasm.compileProgramWasm(gpa, SRC, &unit, &module);
    defer prog.deinit(gpa);
    var rust = try emit_rust.emitRustBundle(gpa, SRC, &unit, &module, .{}, null);
    defer rust.deinit(gpa);

    var report = try emit_gpu.wgsl_check.check(gpa, prog.wgsl_structs);
    defer report.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), report.diagnostics.items.len);

    var want: std.ArrayList(u8) = .empty;
    defer want.deinit(gpa);
    var got: std.ArrayList(u8) = .empty;
    defer got.deinit(gpa);
    var mod = try vm.Module.parse(gpa, prog.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();
    for (0..CASES) |n| {
        const a = input(@intCast(n));
        const b = input(@intCast(n + 1));
        const s = a *% 747796405 +% 2891336453;
        const w = ((s >> @intCast((s >> 28) + 4)) ^ s) *% 277803737;
        const h = (w >> 22) ^ w;
        const r = @as(f32, @floatFromInt(h >> 8)) * (1.0 / 16777216.0);
        try std.testing.expect(r >= 0.0 and r < 1.0);
        const mix_u = a *% 747796405 +% (3 -% b);
        const mix_i = a *% b -% (b +% 2147483647);
        try want.print(gpa, "{d} {d} {d} {d}\n", .{ h, @as(u32, @bitCast(r)), mix_u, mix_i });

        const ai: vm.Value = .{ .i32 = @bitCast(a) };
        const bi: vm.Value = .{ .i32 = @bitCast(b) };
        try got.print(gpa, "{d} {d} {d} {d}\n", .{
            @as(u32, @bitCast((try inst.call("word", &.{ai})).?.i32)),
            @as(u32, @bitCast((try inst.call("unit", &.{ai})).?.f32)),
            @as(u32, @bitCast((try inst.call("mix_u", &.{ ai, bi })).?.i32)),
            @as(u32, @bitCast((try inst.call("mix_i", &.{ ai, bi })).?.i32)),
        });
    }
    try std.testing.expectStringStartsWith(want.items, "129708002 ");
    try std.testing.expectEqualStrings(want.items, got.items);

    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, DIR);
    defer cwd.deleteTree(io, DIR) catch {};

    const node = try std.fmt.allocPrint(gpa,
        \\{s}
        \\const ex = createProgram().exports;
        \\const bits = new Uint32Array(1);
        \\const floats = new Float32Array(bits.buffer);
        \\const edges = [0, 1, 2, 0x7fffffff, 0x80000000, 0xffffffff];
        \\const input = (i) => (i < edges.length ? edges[i] : Math.imul(i, 0x9e3779b9) >>> 0);
        \\let out = "";
        \\for (let i = 0; i < {d}; i++) {{
        \\  const a = input(i), b = input(i + 1);
        \\  floats[0] = ex.unit(a);
        \\  out += `${{ex.word(a) >>> 0}} ${{bits[0]}} ${{ex.mix_u(a, b) >>> 0}} ${{ex.mix_i(a, b) >>> 0}}\n`;
        \\}}
        \\process.stdout.write(out);
        \\
    , .{ prog.bridge_js, CASES });
    defer gpa.free(node);
    try cwd.writeFile(io, .{ .sub_path = DIR ++ "/run.mjs", .data = node });
    const v8 = try run(gpa, &.{ "node", DIR ++ "/run.mjs" });
    defer gpa.free(v8);
    try std.testing.expectEqualStrings(want.items, v8);

    const wgsl = try wgslAsRust(gpa, prog.wgsl_structs);
    defer gpa.free(wgsl);
    const cases = [_]struct { name: []const u8, prelude: []const u8, body: []const u8 }{
        .{ .name = DIR ++ "/rust", .prelude = "", .body = rust.layout_rs },
        .{ .name = DIR ++ "/wgsl", .prelude = "fn f32(x: u32) -> f32 { x as f32 }\n", .body = wgsl },
    };
    for (cases) |case| {
        const text = try std.mem.concat(gpa, u8, &.{ case.body, "\n", case.prelude, RUST_MAIN });
        defer gpa.free(text);
        const path = try std.fmt.allocPrint(gpa, "{s}.rs", .{case.name});
        defer gpa.free(path);
        try cwd.writeFile(io, .{ .sub_path = path, .data = text });
        gpa.free(try run(gpa, &.{ "rustc", "--edition=2021", "-A", "warnings", "-C", "overflow-checks=off", path, "-o", case.name }));
        const out = try run(gpa, &.{case.name});
        defer gpa.free(out);
        try std.testing.expectEqualStrings(want.items, out);
    }
}
