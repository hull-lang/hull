//! Auto-vectorizer tests. Each loop body compiles two times: as a `for` loop, and as a `while`
//! loop, which always stays scalar. Both run on the same memory in `hull-wasm-vm` and Node V8.
//! The full memory and the trap state must agree for all four executions.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const vm = @import("hull_wasm_vm");
const root = @import("root.zig");

const S = vm.SimdOp;
const gpa = std.testing.allocator;

const Case = struct {
    body: []const u8,
    /// Statements before the loop, and after it.
    pre: []const u8 = "",
    post: []const u8 = "",
    /// Opcodes that the vector loop must contain. Empty means that the loop must stay scalar.
    ops: []const S = &.{},
};

const vector_cases = [_]Case{
    .{ .body = "T.a[i] += T.b[i] * dt\n T.c[i] += T.d[i] * dt", .ops = &.{ .f32x4_mul, .f32x4_add, .f32x4_splat } },
    .{ .body = "T.a[i] += T.b[i] * P.dt", .ops = &.{ .f32x4_mul, .f32x4_add, .f32x4_splat } },
    .{ .body = "T.a[i] = dt * T.b[i] + T.c[i]\n T.b[i] -= T.d[i] * 0.5\n T.d[i] *= T.a[i]", .ops = &.{ .f32x4_sub, .f32x4_mul } },
    .{ .body = "T.a[i] = clamp(T.b[i], -1.0, 1.0)\n T.c[i] = sqrt(abs(T.d[i]))", .ops = &.{ .f32x4_min, .f32x4_max, .f32x4_sqrt, .f32x4_abs } },
    .{ .body = "T.a[i] = min(T.b[i], T.c[i])\n T.d[i] = max(T.c[i], T.b[i])", .ops = &.{ .f32x4_min, .f32x4_max } },
    .{ .body = "T.a[i] = -T.b[i]\n T.c[i] /= T.d[i]\n T.b[i] = T.c[i] / T.a[i]", .ops = &.{ .f32x4_neg, .f32x4_div } },
    .{ .body = "T.a[i] = floor(T.b[i])\n T.b[i] = ceil(T.c[i])\n T.c[i] = trunc(T.d[i])\n T.d[i] = round(T.d[i])", .ops = &.{ .f32x4_floor, .f32x4_ceil, .f32x4_trunc, .f32x4_nearest } },
    .{ .body = "T.a[i] = f32(T.p[i])\n T.b[i] = f32(T.u[i]) * 2", .ops = &.{ .f32x4_convert_i32x4_s, .f32x4_convert_i32x4_u } },
    .{ .body = "T.p[i] = T.p[i] * n + T.q[i] - 7\n T.q[i] = -T.q[i]", .ops = &.{ .i32x4_mul, .i32x4_add, .i32x4_sub } },
    .{ .body = "T.u[i] = (T.u[i] & 0xFF00FF) | (T.v[i] ^ 0x80000001)\n T.v[i] ^= T.u[i]", .ops = &.{ .v128_and, .v128_or, .v128_xor } },
    .{ .body = "T.u[i] = (T.u[i] << 5) ^ (T.v[i] >> 3)\n T.p[i] = T.p[i] >> n\n T.q[i] <<= n * 3", .ops = &.{ .i32x4_shl, .i32x4_shr_u, .i32x4_shr_s } },
    .{ .body = "T.u[i] = wrapping_add(wrapping_mul(T.u[i], 747796405), wrapping_sub(T.v[i], 3))", .ops = &.{ .i32x4_mul, .i32x4_add, .i32x4_sub } },
    .{ .body = "T.p[i] = min(T.p[i], T.q[i])\n T.q[i] = max(abs(T.q[i]), n)\n T.u[i] = clamp(T.u[i], 9, T.v[i])", .ops = &.{ .i32x4_min_s, .i32x4_max_s, .i32x4_abs, .i32x4_min_u, .i32x4_max_u } },
    // Locals: lanes, invariants, a mutable local inside one row, and a value from before a store
    .{ .body = "let old = T.a[i]\n let k = dt * 2.0 + P.dt\n let mut x = T.b[i] * k\n x += old\n T.a[i] = x\n T.b[i] = old\n T.c[i] = T.a[i] - old", .ops = &.{ .f32x4_mul, .f32x4_add, .f32x4_sub } },
    // Swap: each load has one reader, on the other side of a store to its column
    .{ .body = "let old = T.a[i]\n T.a[i] = T.b[i] * dt\n T.b[i] = old", .ops = &.{.f32x4_mul} },
    .{ .pre = "let k = f32(n) * 0.25", .body = "T.a[i] = mix(T.a[i], T.b[i], k)\n T.c[i] = fract(T.d[i])\n T.d[i] = fma(T.a[i], k, 1)", .ops = &.{ .f32x4_floor, .f32x4_mul, .f32x4_add } },
    .{ .body = "T.a[i] = smoothstep(0.0, 1.0, T.b[i])\n T.c[i] = T.d[i] % 1.5", .ops = &.{ .f32x4_div, .f32x4_trunc } },
    .{ .body = "T.a[i] = 0.0\n T.p[i] = n\n T.u[i] = T.v[i]", .ops = &.{ .f32x4_splat, .i32x4_splat } },
    .{ .body = "T.a[i] = Z.a[i] * dt\n Z.b[i] += T.a[i]", .ops = &.{ .f32x4_mul, .f32x4_add } },
    .{ .body = "T.a[i] = select(T.c[i], T.b[i], T.b[i] < T.c[i])\n T.d[i] = select(0.0, T.b[i], T.b[i] > 0.0)", .ops = &.{ .f32x4_lt, .f32x4_gt, .v128_bitselect } },
    .{ .body = "T.a[i] = select(T.b[i], T.c[i], T.b[i] <= T.c[i])\n T.b[i] = select(1.0, T.d[i], T.d[i] >= dt)\n T.c[i] = select(T.a[i], T.d[i], T.a[i] == T.d[i])\n T.d[i] = select(T.a[i], T.b[i], T.a[i] != T.b[i])", .ops = &.{ .f32x4_le, .f32x4_ge, .f32x4_eq, .f32x4_ne, .v128_bitselect } },
    // Explicit NaN compare parity: `0.0 / 0.0` (NaN) must make ==/<=/</>/=> false and != true in both SIMD and scalar.
    .{ .body = "let q = 0.0 / 0.0\n T.a[i] = select(1.0, 2.0, q == T.b[i]) + select(4.0, 8.0, q != T.b[i])\n T.b[i] = select(1.0, 2.0, q < T.c[i]) + select(4.0, 8.0, q <= T.c[i])\n T.c[i] = select(1.0, 2.0, q > T.d[i]) + select(4.0, 8.0, q >= T.d[i])", .ops = &.{ .f32x4_eq, .f32x4_ne, .f32x4_lt, .f32x4_le, .f32x4_gt, .f32x4_ge, .v128_bitselect } },
};

const scalar_cases = [_]Case{
    .{ .body = "T.a[i] = T.a[i - 1]" },
    .{ .body = "T.a[i] = T.a[i + 1] * dt" },
    .{ .body = "T.b[i] = T.a[i]\n T.a[i + 1] = T.b[i]" },
    .{ .pre = "let mut sum = 0.0", .body = "sum += T.a[i]", .post = "P.out = sum" },
    .{ .pre = "let mut sum: f32 = 1.0", .body = "sum += T.b[i]\n T.a[i] = sum" },
    .{ .pre = "let mut last = 0.0", .body = "last = T.b[i]\n T.a[i] = last", .post = "P.out = last" },
    .{ .body = "if T.b[i] > 0.0 { T.a[i] = T.b[i] }" },
    .{ .body = "T.a[i] = if T.b[i] > 0.0 { 1.0 } else { 2.0 }" },
    .{ .body = "T.a[i] = twice(T.b[i])" },
    .{ .body = "T.a[i] = sin(T.b[i])" },
    .{ .body = "T.a[i] = T.b[i]\n if i > 5 { break }" },
    .{ .body = "T.a[i] = T.a[0] + 1.0" },
    .{ .body = "T.a[i] = T.b[i]\n P.out = T.b[i]" },
    .{ .body = "T.a[i] = T.a[i] * P.out\n P.out = dt" },
    .{ .body = "T.p[i] = T.q[i] / n" },
    .{ .body = "T.p[i] = i32(T.a[i])" },
    .{ .body = "T.p[i] = n >> (T.q[i] & 7)" },
    .{ .body = "T.a[i * 2] = T.b[i]" },
    .{ .body = "T.byte[i] = T.u[i]" },
    .{ .body = "T.half[i] += 3" },
    .{ .body = "T.wide[i] = T.wide[i] * 0.5" },
    .{ .body = "T.big[i] += 5" },
    .{ .body = "T.p[i] = i" },
    .{ .body = "assert T.p[i] != 77\n T.p[i] = 1" },
};

const tables =
    \\hull T[@] {{
    \\  a: [@]f32
    \\  b: [@]f32
    \\  byte: [@]u8
    \\  c: [@]f32
    \\  d: [@]f32
    \\  p: [@]i32
    \\  q: [@]i32
    \\  half: [@]u16
    \\  u: [@]u32
    \\  v: [@]u32
    \\  wide: [@]f64
    \\  big: [@]i64
    \\}}
    \\hull Z[@] {{
    \\  a: [@]f32
    \\  b: [@]f32
    \\}}
    \\hull P[1] {{
    \\  dt: f32
    \\  out: f32
    \\}}
    \\fn twice(x: f32) -> f32 {{ return x * 2.0 }}
    \\
;

const FloatRanges = struct {
    f32: [][2]usize,
    f64: [][2]usize,

    fn deinit(self: *FloatRanges) void {
        gpa.free(self.f32);
        gpa.free(self.f64);
    }
};

const Program = struct {
    bundle: root.ProgramWasmBundle,
    mod: vm.Module,
    floats: FloatRanges,

    fn init(src: []const u8) !Program {
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
        var ir = try ir_mod.lower(gpa, src, &unit);
        defer ir.deinit(gpa);
        var diag: root.wasm_prog_emit.CompileDiag = .{};
        var bundle = root.compileProgramWasmWithDiag(gpa, src, &unit, &ir, &diag) catch |err| {
            std.debug.print("{s}: {s} at `{s}`\n", .{ diag.func_name, diag.message, diag.token_text });
            return err;
        };
        errdefer bundle.deinit(gpa);
        var layout = try root.wasm_prog_ir.buildSlabLayout(gpa, src, &unit, &ir, &.{});
        defer layout.deinit(gpa);
        var f32_ranges: std.ArrayList([2]usize) = .empty;
        errdefer f32_ranges.deinit(gpa);
        var f64_ranges: std.ArrayList([2]usize) = .empty;
        errdefer f64_ranges.deinit(gpa);
        for (layout.tables.items) |*t| {
            if (t.is_gpu_only) continue;
            for (t.columns.items) |*c| {
                const range = [2]usize{ c.abs_offset / 4, (c.abs_offset + c.byte_size) / 4 };
                if (c.elem_type == .f32_t) try f32_ranges.append(gpa, range) else if (c.elem_type == .f64_t) try f64_ranges.append(gpa, range);
            }
        }
        var mod = try vm.Module.parse(gpa, bundle.wasm_bytes);
        errdefer mod.deinit(gpa);
        return .{
            .bundle = bundle,
            .mod = mod,
            .floats = .{
                .f32 = try f32_ranges.toOwnedSlice(gpa),
                .f64 = try f64_ranges.toOwnedSlice(gpa),
            },
        };
    }

    fn deinit(self: *Program) void {
        self.floats.deinit();
        self.mod.deinit(gpa);
        self.bundle.deinit(gpa);
    }
};

/// `f<n>` is the `for` form of case `n`, `g<n>` is `for ..=`, and `w<n>` is the scalar twin.
fn buildSource(cases: []const Case, comptime cap: []const u8) ![]u8 {
    @setEvalBranchQuota(20_000);
    const decls = comptime blk: {
        var out: []const u8 = "";
        for (tables) |c| out = out ++ if (c == '@') cap else &[_]u8{c};
        break :blk out;
    };
    var src: std.ArrayList(u8) = .empty;
    errdefer src.deinit(gpa);
    try src.print(gpa, decls, .{});
    const sig = "(lo: i32, hi: i32, dt: f32, n: i32) {{\n ";
    for (cases, 0..) |c, id| {
        try src.print(gpa, "pub action f{d}" ++ sig ++ "{s}\n for i in lo..hi {{\n {s}\n }}\n {s}\n}}\n", .{ id, c.pre, c.body, c.post });
        try src.print(gpa, "pub action g{d}" ++ sig ++ "{s}\n for i in lo..=hi {{\n {s}\n }}\n {s}\n}}\n", .{ id, c.pre, c.body, c.post });
        try src.print(gpa, "pub action w{d}" ++ sig ++ "{s}\n let mut i = lo\n while i < hi {{\n {s}\n i += 1\n }}\n {s}\n}}\n", .{ id, c.pre, c.body, c.post });
    }
    return src.toOwnedSlice(gpa);
}

/// Edge bit patterns: zeros, infinities, NaN payloads (two signaling), ties, 2^23, and denormals.
const edges = [_]u32{
    0x8000_0000, 0x7FC0_0000, 0xBF80_0000, 0x0000_0000, 0x7F80_0000, 0xFF80_0000, 0xFFC1_2345, 0x7FA0_0001,
    0xFF80_0007, 0x3F00_0000, 0xBF00_0000, 0x3FC0_0000, 0x4020_0000, 0xC020_0000, 0x4B00_0001, 0xCB00_0000,
    0x4AFF_FFFF, 0x0000_0001, 0x8000_0001, 0x7F7F_FFFF, 0xFF7F_FFFF, 0x7FFF_FFFF, 0xFFFF_FFFF, 0x0000_004D,
};

fn seedMemory(mem: []u8, total: usize) void {
    @memset(mem, 0);
    for (16..total / 4) |w| {
        var h = @as(u32, @intCast(w)) *% 0x9E37_79B9;
        h = (h ^ (h >> 15)) *% 0x85EB_CA6B;
        h ^= h >> 13;
        // Word mix: edges, ordinary floats in about [-8, 8], and arbitrary bits.
        const word = switch (h & 3) {
            0 => edges[(h >> 8) % edges.len],
            1, 2 => @as(u32, @bitCast(@as(f32, @floatFromInt(@as(i32, @bitCast(h)) >> 8)) * 0x1p-20)),
            else => h,
        };
        std.mem.writeInt(u32, mem[w * 4 ..][0..4], word, .little);
    }
}

const node_harness =
    \\import assert from "node:assert/strict";
    \\const edges = [0x80000000, 0x7FC00000, 0xBF800000, 0, 0x7F800000, 0xFF800000, 0xFFC12345, 0x7FA00001,
    \\  0xFF800007, 0x3F000000, 0xBF000000, 0x3FC00000, 0x40200000, 0xC0200000, 0x4B000001, 0xCB000000,
    \\  0x4AFFFFFF, 1, 0x80000001, 0x7F7FFFFF, 0xFF7FFFFF, 0x7FFFFFFF, 0xFFFFFFFF, 0x4D];
    \\const prog = createProgram(), ex = prog.exports, mem = new Uint8Array(prog.memory.buffer);
    \\const words = new Uint32Array(prog.memory.buffer), image = new Uint32Array(TOTAL / 4);
    \\const f = new Float32Array(1), fu = new Uint32Array(f.buffer);
    \\for (let w = 16; w < image.length; w++) {
    \\  let h = Math.imul(w, 0x9E3779B9); h = Math.imul(h ^ (h >>> 15), 0x85EBCA6B); h = (h ^ (h >>> 13)) >>> 0;
    \\  f[0] = ((h | 0) >> 8) * 2 ** -20;
    \\  image[w] = (h & 3) === 0 ? edges[(h >>> 8) % edges.length] : (h & 3) === 3 ? h : fu[0];
    \\}
    \\const run = (name, lo, hi, dt, n) => {
    \\  words.set(image);
    \\  let h = 0x811C9DC5;
    \\  try { ex[name](lo, hi, dt, n); } catch (e) { assert.ok(e instanceof WebAssembly.RuntimeError); h = 1; }
    \\  for (const [s, e] of F32_RANGES) for (let i = s; i < e; i++) if ((words[i] & 0x7FC00000) === 0x7FC00000) words[i] = 0x7FC00000;
    \\  for (const [s, e] of F64_RANGES) for (let i = s; i + 1 < e; i += 2) if ((words[i + 1] & 0x7FF80000) === 0x7FF80000) { words[i] = 0; words[i + 1] = 0x7FF80000; }
    \\  for (let w = 0; w < image.length; w++) h = Math.imul(h ^ words[w], 0x01000193);
    \\  return h >>> 0;
    \\};
    \\for (const [id, lo, hi, dt, n, want] of RUNS) {
    \\  assert.equal(run("w" + id, lo, hi, dt, n), want, `scalar w${id} ${lo}..${hi}`);
    \\  assert.equal(run("f" + id, lo, hi, dt, n), want, `f${id} ${lo}..${hi}`);
    \\  assert.equal(run("g" + id, lo, hi - 1, dt, n), want, `g${id} ${lo}..=${hi - 1}`);
    \\}
    \\
;

/// Runs one export on the seeded image and hashes the trap state and the memory words.
/// Quiet NaNs in float columns are canonicalized per Wasm 2.0 §4.3.3 (sign/payload bits are
/// engine- and ISA-defined for FP arithmetic ops); all finite, ±0, ±Inf, sNaN, and integer bits stay exact.
fn runVm(inst: *vm.Instance, image: []const u8, floats: FloatRanges, comptime prefix: []const u8, id: usize, lo: i32, hi: i32, n: i32) !u32 {
    const mem = inst.memorySlice()[0..image.len];
    @memcpy(mem, image);
    var buf: [16]u8 = undefined;
    const name = try std.fmt.bufPrint(&buf, prefix ++ "{d}", .{id});
    var h: u32 = 0x811C_9DC5;
    _ = inst.call(name, &.{ .{ .i32 = lo }, .{ .i32 = hi }, .{ .f32 = 0.75 }, .{ .i32 = n } }) catch |err| switch (err) {
        error.UnreachableExecuted, error.IntegerDivideByZero, error.IntegerOverflow, error.InvalidConversionToInteger => h = 1,
        else => return err,
    };
    const ws = std.mem.bytesAsSlice(u32, mem);
    for (floats.f32) |r| {
        for (ws[r[0]..r[1]]) |*w| if ((w.* & 0x7FC0_0000) == 0x7FC0_0000) {
            w.* = 0x7FC0_0000;
        };
    }
    for (floats.f64) |r| {
        var wi = r[0];
        while (wi + 1 < r[1]) : (wi += 2) {
            if ((ws[wi + 1] & 0x7FF8_0000) == 0x7FF8_0000) {
                ws[wi] = 0;
                ws[wi + 1] = 0x7FF8_0000;
            }
        }
    }
    for (ws) |w| h = (h ^ w) *% 0x0100_0193;
    return h;
}

fn runNode(bridge_js: []const u8, prelude: []const u8, script: []const u8) !void {
    const path = ".hull/test-auto-simd.mjs";
    const io = std.testing.io;
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, ".hull");
    const text = try std.mem.concat(gpa, u8, &.{ bridge_js, "\n", prelude, script });
    defer gpa.free(text);
    try cwd.writeFile(io, .{ .sub_path = path, .data = text });
    defer cwd.deleteFile(io, path) catch {};
    const res = try std.process.run(gpa, io, .{ .argv = &.{ "node", path } });
    defer gpa.free(res.stdout);
    defer gpa.free(res.stderr);
    if (res.term == .exited and res.term.exited == 0) return;
    std.debug.print("node stderr:\n{s}\n", .{res.stderr});
    return error.NodeExecutionFailed;
}

fn expectParity(cases: []const Case, comptime cap: u32) !void {
    const src = try buildSource(cases, std.fmt.comptimePrint("{d}", .{cap}));
    defer gpa.free(src);
    var prog = try Program.init(src);
    defer prog.deinit();
    var inst = try vm.Instance.init(gpa, &prog.mod);
    defer inst.deinit();

    const total = prog.bundle.total_hull_bytes;
    const image = try gpa.alignedAlloc(u8, .@"4", total);
    defer gpa.free(image);
    seedMemory(image, total);

    var runs: std.ArrayList(u8) = .empty;
    defer runs.deinit(gpa);
    try runs.print(gpa, "const TOTAL = {d};\nconst F32_RANGES = [", .{total});
    for (prog.floats.f32) |r| try runs.print(gpa, "[{d},{d}],", .{ r[0], r[1] });
    try runs.appendSlice(gpa, "];\nconst F64_RANGES = [");
    for (prog.floats.f64) |r| try runs.print(gpa, "[{d},{d}],", .{ r[0], r[1] });
    try runs.appendSlice(gpa, "];\nconst RUNS = [");
    const top: i32 = @intCast(cap);
    const counts = [_]i32{ 0, 1, 2, 3, 4, 5, 7, 15, 16, 17, 63, 64, 65 };
    // Empty and reversed ranges, and ranges that trap at row -2, `cap`, or after a full table
    const odd = [_][2]i32{ .{ 9, 3 }, .{ -2, 9 }, .{ top - 6, top + 9 }, .{ 0, top }, .{ 1, top + 1 }, .{ 0, 2147483647 }, .{ 0, -2147483647 }, .{ top, top + 4 } };
    for (cases, 0..) |case, id| {
        for (0..counts.len * 4 + odd.len) |r| {
            const lo: i32, const hi: i32 = if (r < counts.len * 4) blk: {
                const lo: i32 = @intCast(r % 4);
                break :blk .{ lo, lo + counts[r / 4] };
            } else odd[r - counts.len * 4];
            const n = @as(i32, @intCast(r % 5)) - 1;
            const want = try runVm(&inst, image, prog.floats, "w", id, lo, hi, n);
            errdefer std.debug.print("case {d} range {d}..{d}: {s}\n", .{ id, lo, hi, case.body });
            try std.testing.expectEqual(want, try runVm(&inst, image, prog.floats, "f", id, lo, hi, n));
            try std.testing.expectEqual(want, try runVm(&inst, image, prog.floats, "g", id, lo, hi - 1, n));
            try runs.print(gpa, "[{d},{d},{d},0.75,{d},{d}],", .{ id, lo, hi, n, want });
        }
        var buf: [16]u8 = undefined;
        errdefer std.debug.print("case {d}: {s}\n", .{ id, case.body });
        for ("fgw") |prefix| {
            const name = try std.fmt.bufPrint(&buf, "{c}{d}", .{ prefix, id });
            const is_vector = prefix != 'w' and case.ops.len > 0;
            try std.testing.expectEqual(is_vector, try prog.mod.countSimd(name, null) > 0);
            if (is_vector) for (case.ops) |op| try std.testing.expect(try prog.mod.countSimd(name, op) > 0);
        }
    }
    try runs.appendSlice(gpa, "];\n");
    try runNode(prog.bundle.bridge_js, runs.items, node_harness);
}

test "eligible loops use SIMD128 and match the scalar twin in the VM and V8 (67 rows)" {
    try expectParity(&vector_cases, 67);
}

test "eligible loops match the scalar twin with an alignment prologue (300 rows)" {
    try expectParity(&vector_cases, 300);
}

test "ineligible loops stay scalar and keep their results and traps" {
    try expectParity(&scalar_cases, 67);
}

test "the scalar twin detects a wrong SIMD opcode" {
    const src = try buildSource(&.{.{ .body = "T.a[i] += T.b[i] * dt" }}, "67");
    defer gpa.free(src);
    var prog = try Program.init(src);
    defer prog.deinit();
    const image = try gpa.alignedAlloc(u8, .@"4", prog.bundle.total_hull_bytes);
    defer gpa.free(image);
    seedMemory(image, image.len);

    const bytes = try gpa.dupe(u8, prog.bundle.wasm_bytes);
    defer gpa.free(bytes);
    const add = [_]u8{ 0xFD, @intFromEnum(S.f32x4_add), 0x01 };
    const at = std.mem.indexOf(u8, bytes, &add) orelse return error.NoVectorAdd;
    bytes[at + 1] = @intFromEnum(S.f32x4_sub);
    var mod = try vm.Module.parse(gpa, bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();
    const want = try runVm(&inst, image, prog.floats, "w", 0, 0, 65, 1);
    try std.testing.expect(want != try runVm(&inst, image, prog.floats, "f", 0, 0, 65, 1));
}

test "the lifter rejects a local that carries a value between iterations" {
    const vec = @import("wasm_simd_vec.zig");
    const check = [_]u8{ 0x20, 0, 0x41, 8, 0x4F, 0x04, 0x40, 0x00, 0x0B }; // if (iv >= 8) unreachable
    const row = check ++ [_]u8{ 0x20, 0, 0x41, 2, 0x74 }; // iv << 2
    const store = [_]u8{ 0x38, 2, 64 };
    const carried = row ++ [_]u8{ 0x20, 1 } ++ store ++ [_]u8{ 0x43, 0, 0, 0, 0, 0x21, 1 };
    const local = [_]u8{ 0x43, 0, 0, 0, 0, 0x21, 1 } ++ row ++ [_]u8{ 0x20, 1 } ++ store;
    for ([_][]const u8{ &local, &carried }, [_]bool{ true, false }) |code, is_ok| {
        var lifter = try vec.Lifter.init(gpa, .{ .code = code, .iv_slot = 0, .local_types = &.{ .i32, .f32 }, .live_out = &.{} });
        defer lifter.deinit();
        if (is_ok) try lifter.lift() else try std.testing.expectError(error.NotVectorizable, lifter.lift());
    }
}

test "tables with fewer than 4 rows stay scalar" {
    var prog = try Program.init("hull S[3] { x: [3]f32 }\npub action f(k: f32) { for i in 0..3 { S.x[i] += k } }");
    defer prog.deinit();
    try std.testing.expectEqual(@as(usize, 0), try prog.mod.countSimd("f", null));
}

test "atomic_add, nested outer loops, and aliased table parameters" {
    var prog = try Program.init(
        \\hull H[64] { bins: [64]u32, x: [64]f32 }
        \\pub @compute fn bump(gid: u32, h: mut H) {
        \\  for i in 0..64 { atomic_add(h.bins[i], 1) }
        \\}
        \\pub action nested(k: f32) {
        \\  for j in 0..3 {
        \\    for i in 0..H.len { H.x[i] += k }
        \\  }
        \\}
        \\pub action same_row(mut dst: H, src: H) { for i in 0..64 { dst.x[i] = src.x[i] + 1.0 } }
        \\pub action shifted(mut dst: H, src: H) { for i in 1..64 { dst.x[i] = src.x[i - 1] + 1.0 } }
    );
    defer prog.deinit();
    try std.testing.expectEqual(@as(usize, 0), try prog.mod.countSimd("bump", null));
    try std.testing.expectEqual(@as(usize, 1), try prog.mod.countSimd("nested", .f32x4_add));
    try std.testing.expectEqual(@as(usize, 1), try prog.mod.countSimd("same_row", .f32x4_add));
    try std.testing.expectEqual(@as(usize, 0), try prog.mod.countSimd("shifted", null));
    try runNode(prog.bundle.bridge_js, "import assert from 'node:assert/strict';\n",
        \\const { actions: a, tables: t } = createProgram();
        \\t.H.len = 63;
        \\a.nested(0.5);
        \\assert.deepEqual([...t.H.x], Array.from({ length: 64 }, (_, i) => (i < 63 ? 1.5 : 0)));
        \\a.same_row(); a.shifted();
        \\assert.deepEqual([...t.H.x], Array.from({ length: 64 }, (_, i) => 2.5 + i));
    );
}

test "250,000 and 250,007 particles: user loop, scalar twin, and prog.simd agree bit for bit in V8" {
    const src = "hull B[250007] {\n x: [250007]f32\n y: [250007]f32\n vx: [250007]f32\n vy: [250007]f32\n}\n" ++
        "pub action simd(n: i32, dt: f32) { for i in 0..n { B.x[i] += B.vx[i] * dt\n B.y[i] += B.vy[i] * dt } }\n" ++
        "pub action scalar(n: i32, dt: f32) { let mut i = 0\n while i < n { B.x[i] += B.vx[i] * dt\n B.y[i] += B.vy[i] * dt\n i += 1 } }\n";
    var prog = try Program.init(src);
    defer prog.deinit();
    try std.testing.expectEqual(@as(usize, 2), try prog.mod.countSimd("simd", .f32x4_mul));
    try runNode(prog.bundle.bridge_js, "import assert from 'node:assert/strict';\n",
        \\const cols = HULL_LAYOUT.tables.B.columns, N = 250007, dt = Math.fround(1 / 60);
        \\const fill = (p) => ["x", "y", "vx", "vy"].forEach((k, j) => {
        \\  const u = new Uint32Array(p.memory.buffer, cols[k].offset, N);
        \\  for (let i = 0; i < N; i++) u[i] = Math.imul(i + j * N, 0x9E3779B9);
        \\});
        \\for (const n of [250000, 250007]) {
        \\  const [a, b, c] = [0, 0, 0].map(() => { const p = createProgram(); fill(p); return p; });
        \\  for (let r = 0; r < 3; r++) {
        \\    a.exports.simd(n, dt); b.exports.scalar(n, dt);
        \\    c.simd.simd_integrate_pos_f32(cols.x.offset, cols.y.offset, cols.vx.offset, cols.vy.offset, n, dt);
        \\  }
        \\  const bytes = (p) => Buffer.from(p.memory.buffer, 64, 16 * N);
        \\  assert.ok(bytes(a).equals(bytes(b)), "auto-SIMD == scalar");
        \\  assert.ok(bytes(c).equals(bytes(b)), "prog.simd == scalar");
        \\}
    );
}
