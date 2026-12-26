//! Exhaustive 65,536-pattern IEEE-754 `f16`, `bitcast_u32`/`bitcast_f32`, `log`/`log2`/`exp2`/`tanh`,
//! and prover `% const` / bounded `for i in 0..n` cross-target parity oracle.
//! Verifies bit-exact agreement across:
//! 1. Zig reference (`wasm_math_ext.f32ToF16` / `f16ToF32`)
//! 2. `hull-wasm-vm` (in-process Wasm 2.0 interpreter)
//! 3. Node V8 Wasm
//! 4. Emitted Rust (`rustc --edition=2021`)
//! 5. Emitted WGSL (`wgsl_check` zero diagnostics)

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const verify_mod = @import("hull_verify");
const prover = @import("hull_prover");
const emit_gpu = @import("hull_emit_gpu");
const emit_rust = @import("hull_emit_rust");
const emit_wasm = @import("hull_emit_wasm");
const vm = @import("hull_wasm_vm");

const DIR = ".hull/test-math-f16-parity";

const F16_MATH_SRC =
    \\hull Scratch[8] {
    \\  out: [8]f32
    \\  bits: [8]u32
    \\}
    \\pub @shared fn sh_f32_to_f16(x: f32) -> u32 { return f32_to_f16(x) }
    \\pub @shared fn sh_f16_to_f32(h: u32) -> f32 { return f16_to_f32(h) }
    \\pub @shared fn sh_bc_u32(x: f32) -> u32 { return bitcast_u32(x) }
    \\pub @shared fn sh_bc_f32(b: u32) -> f32 { return bitcast_f32(b) }
    \\pub action act_f32_to_f16(x: f32) -> u32 { return f32_to_f16(x) }
    \\pub action act_f16_to_f32(h: u32) -> f32 { return f16_to_f32(h) }
    \\pub action act_bc_u32(x: f32) -> u32 { return bitcast_u32(x) }
    \\pub action act_bc_f32(b: u32) -> f32 { return bitcast_f32(b) }
    \\pub action act_f16_bits(h: u32) -> u32 { return bitcast_u32(f16_to_f32(h)) }
    \\pub action act_f16_rt(h: u32) -> u32 { return f32_to_f16(f16_to_f32(h)) }
    \\pub action act_log(x: f32) -> f32 { return log(x) }
    \\pub action act_log2(x: f32) -> f32 { return log2(x) }
    \\pub action act_exp2(x: f32) -> f32 { return exp2(x) }
    \\pub action act_tanh(x: f32) -> f32 { return tanh(x) }
    \\@compute(64) fn cs_f16_math(i: u32) {
    \\  let v: f32 = Scratch.out[i]
    \\  let h: u32 = f32_to_f16(tanh(v))
    \\  Scratch.bits[i] = bitcast_u32(f16_to_f32(h))
    \\  Scratch.out[i] = bitcast_f32(Scratch.bits[i]) + log2(exp2(1.0)) + log(1.0)
    \\}
    \\
;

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

/// FNV-1a 64-bit hash over exact bit outputs so 65,536-value cross-target comparison is O(1) stdout.
fn fnvUpdateU32(h: *u64, v: u32) void {
    h.* ^= v;
    h.* *%= 0x100000001b3;
}

const EDGE_F32_CASES = [_]struct { bits: u32, expect_f16: u32 }{
    .{ .bits = 0x0000_0000, .expect_f16 = 0x0000 }, // +0.0
    .{ .bits = 0x8000_0000, .expect_f16 = 0x8000 }, // -0.0
    .{ .bits = 0x3F80_0000, .expect_f16 = 0x3C00 }, // 1.0
    .{ .bits = 0xBF80_0000, .expect_f16 = 0xBC00 }, // -1.0
    .{ .bits = 0x477F_E000, .expect_f16 = 0x7BFF }, // 65504.0 (max f16 finite)
    .{ .bits = 0x477F_EFE6, .expect_f16 = 0x7BFF }, // ~65519.9 (below tie -> max finite)
    .{ .bits = 0x477F_F000, .expect_f16 = 0x7C00 }, // 65520.0 (tie to even -> +Inf!)
    .{ .bits = 0xC77F_F000, .expect_f16 = 0xFC00 }, // -65520.0 (tie to even -> -Inf!)
    .{ .bits = 0x3380_0000, .expect_f16 = 0x0001 }, // 2^-24 = 5.9604645e-8 (smallest subnormal)
    .{ .bits = 0x3300_0000, .expect_f16 = 0x0000 }, // 2^-25 (exact halfway to 0 -> tie-to-even 0x0000)
    .{ .bits = 0x3300_0001, .expect_f16 = 0x0001 }, // just above 2^-25 -> rounds up to 0x0001
    .{ .bits = 0x33C0_0000, .expect_f16 = 0x0002 }, // 3*2^-25 (halfway between 1 and 2 -> tie-to-even 0x0002)
    .{ .bits = 0x3F80_1000, .expect_f16 = 0x3C00 }, // 1.0 + 2^-11 (halfway to even 0x3C00)
    .{ .bits = 0x3F80_3000, .expect_f16 = 0x3C02 }, // 1.0 + 3*2^-11 (halfway to even 0x3C02)
    .{ .bits = 0x7F80_0000, .expect_f16 = 0x7C00 }, // +Inf
    .{ .bits = 0xFF80_0000, .expect_f16 = 0xFC00 }, // -Inf
    .{ .bits = 0x7FC0_0000, .expect_f16 = 0x7E00 }, // qNaN
};

test "exhaustive 65,536 f16 round-trip + boundary oracle across Zig ref, hull-wasm-vm, V8, Rust, and WGSL" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    var unit = try syntax.parseUnit(gpa, F16_MATH_SRC);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var vrep = try verify_mod.verify(gpa, F16_MATH_SRC, &unit);
    defer vrep.deinit(gpa);
    for (vrep.diagnostics.items) |d| {
        if (!d.isWarning()) {
            std.debug.print("unexpected verify error [{s}] L{d}: {s}\n", .{ d.code, d.line, d.message });
            return error.VerifyFailed;
        }
    }

    var module = try ir.lower(gpa, F16_MATH_SRC, &unit);
    defer module.deinit(gpa);

    var prep = try prover.verifyModule(gpa, F16_MATH_SRC, &unit, &module);
    defer prep.deinit(gpa);
    try std.testing.expect(prep.isAllSafe());

    var prog = try emit_wasm.compileProgramWasm(gpa, F16_MATH_SRC, &unit, &module);
    defer prog.deinit(gpa);
    // Zero-dep Wasm check: no Math.* JS imports
    try std.testing.expect(std.mem.indexOf(u8, prog.bridge_js, "Math.log") == null);
    try std.testing.expect(std.mem.indexOf(u8, prog.bridge_js, "Math.tanh") == null);

    var rust = try emit_rust.emitRustBundle(gpa, F16_MATH_SRC, &unit, &module, .{}, null);
    defer rust.deinit(gpa);

    // WGSL validation on BOTH structs.wgsl (with @shared fns) AND compute.wgsl
    var wrep1 = try emit_gpu.wgsl_check.check(gpa, prog.wgsl_structs);
    defer wrep1.deinit(gpa);
    try std.testing.expect(wrep1.isOk());
    try std.testing.expectEqual(@as(usize, 0), wrep1.diagnostics.items.len);
    const cw = prog.compute_wgsl orelse return error.MissingComputeWgsl;
    var wrep2 = try emit_gpu.wgsl_check.check(gpa, cw);
    defer wrep2.deinit(gpa);
    try std.testing.expect(wrep2.isOk());
    try std.testing.expectEqual(@as(usize, 0), wrep2.diagnostics.items.len);

    // 1 & 2. Exhaustive 65,536-value Zig ref vs hull-wasm-vm (both action & @shared fn)
    var mod = try vm.Module.parse(gpa, prog.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    var ref_hash: u64 = 0xcbf29ce484222325;
    var vm_hash: u64 = 0xcbf29ce484222325;
    var non_nan_rt_ok: u32 = 0;
    var nan_preserved: u32 = 0;

    for (0..65536) |hu| {
        const h: u32 = @intCast(hu);
        const ref_f = emit_wasm.wasm_math_ext.f16ToF32(h);
        const ref_fb: u32 = @bitCast(ref_f);
        const ref_back = emit_wasm.wasm_math_ext.f32ToF16(ref_f);

        const is_nan = ((h & 0x7C00) == 0x7C00) and ((h & 0x03FF) != 0);
        if (is_nan) {
            try std.testing.expect(((ref_back & 0x7C00) == 0x7C00) and ((ref_back & 0x03FF) != 0));
            nan_preserved += 1;
        } else {
            try std.testing.expectEqual(h, ref_back);
            non_nan_rt_ok += 1;
        }
        fnvUpdateU32(&ref_hash, ref_fb);
        fnvUpdateU32(&ref_hash, ref_back);

        const vm_f = (try inst.call("act_f16_to_f32", &.{.{ .i32 = @bitCast(h) }})).?.f32;
        const vm_fb: u32 = @bitCast(vm_f);
        const vm_back: u32 = @bitCast((try inst.call("act_f32_to_f16", &.{.{ .f32 = vm_f }})).?.i32);
        try std.testing.expectEqual(ref_fb, vm_fb);
        try std.testing.expectEqual(ref_back, vm_back);
        fnvUpdateU32(&vm_hash, vm_fb);
        fnvUpdateU32(&vm_hash, vm_back);

        // Spot-check @shared fn + bitcast round-trip on every 257th value + edges
        if (hu < 32 or hu > 65504 or (hu % 257) == 0) {
            const sh_fb: u32 = @bitCast((try inst.call("sh_f16_to_f32", &.{.{ .i32 = @bitCast(h) }})).?.f32);
            const sh_back: u32 = @bitCast((try inst.call("sh_f32_to_f16", &.{.{ .f32 = vm_f }})).?.i32);
            const bc_u: u32 = @bitCast((try inst.call("act_bc_u32", &.{.{ .f32 = vm_f }})).?.i32);
            const bc_f: u32 = @bitCast((try inst.call("act_bc_f32", &.{.{ .i32 = @bitCast(bc_u) }})).?.f32);
            try std.testing.expectEqual(ref_fb, sh_fb);
            try std.testing.expectEqual(ref_back, sh_back);
            try std.testing.expectEqual(ref_fb, bc_u);
            try std.testing.expectEqual(ref_fb, bc_f);
        }
    }
    try std.testing.expectEqual(@as(u32, 63490), non_nan_rt_ok);
    try std.testing.expectEqual(@as(u32, 2046), nan_preserved);
    try std.testing.expectEqual(ref_hash, vm_hash);

    // Critical IEEE-754 boundary cases in Zig ref & hull-wasm-vm
    var edge_hash: u64 = 0xcbf29ce484222325;
    for (EDGE_F32_CASES) |c| {
        const fv: f32 = @bitCast(c.bits);
        const r = emit_wasm.wasm_math_ext.f32ToF16(fv);
        const v: u32 = @bitCast((try inst.call("act_f32_to_f16", &.{.{ .f32 = fv }})).?.i32);
        try std.testing.expectEqual(c.expect_f16, r);
        try std.testing.expectEqual(c.expect_f16, v);
        fnvUpdateU32(&edge_hash, v);
    }

    const want_line = try std.fmt.allocPrint(gpa, "{x} {x}\n", .{ ref_hash, edge_hash });
    defer gpa.free(want_line);

    // 3. Node V8 Wasm exhaustive 65,536 + boundary oracle
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, DIR);
    defer cwd.deleteTree(io, DIR) catch {};

    const node_js = try std.fmt.allocPrint(gpa,
        \\{s}
        \\const ex = createProgram().exports;
        \\const u32v = new Uint32Array(1);
        \\const f32v = new Float32Array(u32v.buffer);
        \\const mask64 = (1n << 64n) - 1n;
        \\const fnv = (h, v) => ((h ^ BigInt(v >>> 0)) * 0x100000001b3n) & mask64;
        \\let h1 = 0xcbf29ce484222325n;
        \\for (let i = 0; i < 65536; i++) {{
        \\  const fb = ex.act_f16_bits(i) >>> 0;
        \\  const bk = ex.act_f16_rt(i) >>> 0;
        \\  const f = ex.act_f16_to_f32(i);
        \\  const isNan = ((i & 0x7c00) === 0x7c00) && ((i & 0x03ff) !== 0);
        \\  if (isNan) {{
        \\    if (!Number.isNaN(f)) throw new Error("expected NaN for " + i);
        \\    const jb = ex.act_f32_to_f16(f) >>> 0;
        \\    if (((jb & 0x7c00) !== 0x7c00) || ((jb & 0x03ff) === 0)) throw new Error("expected f16 NaN for " + i);
        \\  }} else {{
        \\    f32v[0] = f;
        \\    if ((u32v[0] >>> 0) !== fb) throw new Error("f32 bits mismatch at " + i);
        \\    if ((ex.act_f32_to_f16(f) >>> 0) !== bk) throw new Error("f16 round-trip mismatch at " + i);
        \\  }}
        \\  h1 = fnv(fnv(h1, fb), bk);
        \\}}
        \\const edges = [0x00000000,0x80000000,0x3f800000,0xbf800000,0x477fe000,0x477fefe6,0x477ff000,0xc77ff000,0x33800000,0x33000000,0x33000001,0x33c00000,0x3f801000,0x3f803000,0x7f800000,0xff800000,0x7fc00000];
        \\let h2 = 0xcbf29ce484222325n;
        \\for (const b of edges) {{
        \\  u32v[0] = b;
        \\  h2 = fnv(h2, ex.act_f32_to_f16(f32v[0]) >>> 0);
        \\}}
        \\process.stdout.write(`${{h1.toString(16)}} ${{h2.toString(16)}}\n`);
        \\
    , .{prog.bridge_js});
    defer gpa.free(node_js);
    try cwd.writeFile(io, .{ .sub_path = DIR ++ "/f16_oracle.mjs", .data = node_js });
    const v8_out = try run(gpa, &.{ "node", DIR ++ "/f16_oracle.mjs" });
    defer gpa.free(v8_out);
    try std.testing.expectEqualStrings(want_line, v8_out);

    // 3b. Bun Wasm exhaustive 65,536 + boundary oracle (if `bun` is installed)
    if (run(gpa, &.{ "bun", DIR ++ "/f16_oracle.mjs" })) |bun_out| {
        defer gpa.free(bun_out);
        try std.testing.expectEqualStrings(want_line, bun_out);
    } else |err| {
        if (err != error.SkipZigTest) return err;
    }

    // 4. Emitted Rust (`rustc --edition=2021`) exhaustive 65,536 + boundary oracle
    const rust_harness = try std.mem.concat(gpa, u8, &.{
        rust.layout_rs,
        \\
        \\fn fnv(h: u64, v: u32) -> u64 { (h ^ (v as u64)).wrapping_mul(0x100000001b3) }
        \\fn main() {
        \\    let mut h1: u64 = 0xcbf29ce484222325;
        \\    for i in 0..65536u32 {
        \\        let f = act_f16_to_f32(i);
        \\        let fb = act_bc_u32(f);
        \\        assert_eq!(act_bc_f32(fb).to_bits(), fb);
        \\        let bk = act_f32_to_f16(f);
        \\        assert_eq!(sh_f16_to_f32(i).to_bits(), fb);
        \\        assert_eq!(sh_f32_to_f16(f), bk);
        \\        h1 = fnv(fnv(h1, fb), bk);
        \\    }
        \\    let edges: [u32; 17] = [0x00000000,0x80000000,0x3f800000,0xbf800000,0x477fe000,0x477fefe6,0x477ff000,0xc77ff000,0x33800000,0x33000000,0x33000001,0x33c00000,0x3f801000,0x3f803000,0x7f800000,0xff800000,0x7fc00000];
        \\    let mut h2: u64 = 0xcbf29ce484222325;
        \\    for b in edges {
        \\        h2 = fnv(h2, act_f32_to_f16(f32::from_bits(b)));
        \\    }
        \\    println!("{:x} {:x}", h1, h2);
        \\}
        \\
    });
    defer gpa.free(rust_harness);
    try cwd.writeFile(io, .{ .sub_path = DIR ++ "/f16_oracle.rs", .data = rust_harness });
    gpa.free(try run(gpa, &.{ "rustc", "--edition=2021", "-A", "warnings", DIR ++ "/f16_oracle.rs", "-o", DIR ++ "/f16_oracle" }));
    const rust_out = try run(gpa, &.{DIR ++ "/f16_oracle"});
    defer gpa.free(rust_out);
    try std.testing.expectEqualStrings(want_line, rust_out);
}

test "log, log2, exp2, tanh in regular actions: bit-exact VM == V8 and <= 1 ULP vs f64 reference" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    var unit = try syntax.parseUnit(gpa, F16_MATH_SRC);
    defer unit.deinit(gpa);
    var module = try ir.lower(gpa, F16_MATH_SRC, &unit);
    defer module.deinit(gpa);
    var prog = try emit_wasm.compileProgramWasm(gpa, F16_MATH_SRC, &unit, &module);
    defer prog.deinit(gpa);

    var mod = try vm.Module.parse(gpa, prog.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    const pos_xs = [_]f32{ 1.0e-38, 1.0e-10, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.7182817, 10.0, 1024.0, 1.0e20 };
    const all_xs = [_]f32{ -25.0, -5.0, -1.5, -0.5, -1.0e-5, -0.0, 0.0, 1.0e-5, 0.5, 1.0, 1.5, 5.0, 25.0 };

    var vm_out: std.ArrayList(u8) = .empty;
    defer vm_out.deinit(gpa);

    for (pos_xs) |x| {
        const lg = (try inst.call("act_log", &.{.{ .f32 = x }})).?.f32;
        const l2 = (try inst.call("act_log2", &.{.{ .f32 = x }})).?.f32;
        const ref_lg: f32 = @floatCast(@log(@as(f64, x)));
        const ref_l2: f32 = @floatCast(@log2(@as(f64, x)));
        const lg_ulp = @abs(@as(i64, @as(u32, @bitCast(lg))) - @as(i64, @as(u32, @bitCast(ref_lg))));
        const l2_ulp = @abs(@as(i64, @as(u32, @bitCast(l2))) - @as(i64, @as(u32, @bitCast(ref_l2))));
        try std.testing.expect(lg_ulp <= 1);
        try std.testing.expect(l2_ulp <= 1);
        try vm_out.print(gpa, "{d} {d}\n", .{ @as(u32, @bitCast(lg)), @as(u32, @bitCast(l2)) });
    }
    for (all_xs) |x| {
        const e2 = (try inst.call("act_exp2", &.{.{ .f32 = x }})).?.f32;
        const th = (try inst.call("act_tanh", &.{.{ .f32 = x }})).?.f32;
        const ref_e2: f32 = @floatCast(@exp2(@as(f64, x)));
        const ref_th: f32 = @floatCast(std.math.tanh(@as(f64, x)));
        if (std.math.isFinite(ref_e2)) {
            const e2_ulp = @abs(@as(i64, @as(u32, @bitCast(e2))) - @as(i64, @as(u32, @bitCast(ref_e2))));
            try std.testing.expect(e2_ulp <= 1);
        }
        const th_ulp = @abs(@as(i64, @as(u32, @bitCast(th))) - @as(i64, @as(u32, @bitCast(ref_th))));
        try std.testing.expect(th_ulp <= 1);
        try vm_out.print(gpa, "{d} {d}\n", .{ @as(u32, @bitCast(e2)), @as(u32, @bitCast(th)) });
    }

    // Special values: log(0)=-Inf, log(-1)=NaN, exp2(-Inf)=0, exp2(+Inf)=+Inf, tanh(±Inf)=±1
    try std.testing.expectEqual(@as(u32, 0xFF80_0000), @as(u32, @bitCast((try inst.call("act_log", &.{.{ .f32 = 0.0 }})).?.f32)));
    try std.testing.expect(std.math.isNan((try inst.call("act_log", &.{.{ .f32 = -1.0 }})).?.f32));
    try std.testing.expectEqual(@as(f32, 0.0), (try inst.call("act_exp2", &.{.{ .f32 = -std.math.inf(f32) }})).?.f32);
    try std.testing.expectEqual(std.math.inf(f32), (try inst.call("act_exp2", &.{.{ .f32 = std.math.inf(f32) }})).?.f32);
    try std.testing.expectEqual(@as(f32, 1.0), (try inst.call("act_tanh", &.{.{ .f32 = std.math.inf(f32) }})).?.f32);
    try std.testing.expectEqual(@as(f32, -1.0), (try inst.call("act_tanh", &.{.{ .f32 = -std.math.inf(f32) }})).?.f32);

    // Bit-exact VM == Node V8 Wasm check across all pos_xs & all_xs
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, DIR);
    defer cwd.deleteTree(io, DIR) catch {};
    const v8_script = try std.fmt.allocPrint(gpa,
        \\{s}
        \\const ex = createProgram().exports;
        \\const u = new Uint32Array(1), f = new Float32Array(u.buffer);
        \\const bits = (v) => {{ f[0] = v; return u[0] >>> 0; }};
        \\const pos = [1e-38,1e-10,0.25,0.5,0.75,1,1.5,2,2.7182817,10,1024,1e20];
        \\const all = [-25,-5,-1.5,-0.5,-1e-5,-0.0,0.0,1e-5,0.5,1,1.5,5,25];
        \\let out = "";
        \\for (const x of pos) out += `${{bits(ex.act_log(x))}} ${{bits(ex.act_log2(x))}}\n`;
        \\for (const x of all) out += `${{bits(ex.act_exp2(x))}} ${{bits(ex.act_tanh(x))}}\n`;
        \\process.stdout.write(out);
        \\
    , .{prog.bridge_js});
    defer gpa.free(v8_script);
    try cwd.writeFile(io, .{ .sub_path = DIR ++ "/math_v8.mjs", .data = v8_script });
    const v8_out = try run(gpa, &.{ "node", DIR ++ "/math_v8.mjs" });
    defer gpa.free(v8_out);
    try std.testing.expectEqualStrings(vm_out.items, v8_out);
}

test "prover % const + prover-bounded for i in 0..n: end-to-end verify, prove, Wasm VM == Rust parity" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const src =
        \\hull Buckets[17] {
        \\  hits: [17]u32
        \\}
        \\
        \\pub action tally(count: u32, b: u32, c: u32) -> u32 {
        \\  let n: i32 = clamp(i32(count), 0, 128)
        \\  let mut sum: u32 = 0
        \\  for i in 0..n {
        \\    let a: u32 = u32(i)
        \\    let idx: u32 = (3 * a * a + 5 * b + 2 * c + 1) % 17
        \\    Buckets.hits[idx] = wrapping_add(Buckets.hits[idx], 1)
        \\    sum = wrapping_add(sum, idx)
        \\  }
        \\  return sum
        \\}
        \\pub action ok_sub_mod(a: u32) -> u32 {
        \\  return Buckets.hits[(a - 4) % 2]
        \\}
        \\pub action ok_u32_mut(a: u32) -> u32 {
        \\  let mut x = u32(0)
        \\  x = a
        \\  return Buckets.hits[(x - 1) % 2]
        \\}
        \\
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var module = try ir.lower(gpa, src, &unit);
    defer module.deinit(gpa);

    var prep = try prover.verifyModule(gpa, src, &unit, &module);
    defer prep.deinit(gpa);
    try std.testing.expect(prep.isAllSafe());

    var prog = try emit_wasm.compileProgramWasm(gpa, src, &unit, &module);
    defer prog.deinit(gpa);
    var rust = try emit_rust.emitRustBundle(gpa, src, &unit, &module, .{}, null);
    defer rust.deinit(gpa);

    var mod = try vm.Module.parse(gpa, prog.wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();
    const vm_sum: u32 = @bitCast((try inst.call("tally", &.{ .{ .i32 = 64 }, .{ .i32 = 7 }, .{ .i32 = 13 } })).?.i32);
    for ([_]u32{ 0, 1, 2, 3, 0x7FFF_FFFF, 0x8000_0000, 0xFFFF_FFFF }) |edge| {
        _ = (try inst.call("ok_sub_mod", &.{.{ .i32 = @bitCast(edge) }})).?.i32;
        _ = (try inst.call("ok_u32_mut", &.{.{ .i32 = @bitCast(edge) }})).?.i32;
    }

    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(io, DIR);
    defer cwd.deleteTree(io, DIR) catch {};
    const rs = try std.mem.concat(gpa, u8, &.{
        rust.layout_rs,
        \\
        \\fn main() {
        \\    let mut b: BucketsSlab = unsafe { core::mem::zeroed() };
        \\    let s = tally(64, 7, 13, &mut b);
        \\    println!("{}", s);
        \\}
        \\
    });
    defer gpa.free(rs);
    try cwd.writeFile(io, .{ .sub_path = DIR ++ "/prover_mod.rs", .data = rs });
    gpa.free(try run(gpa, &.{ "rustc", "--edition=2021", "-A", "warnings", DIR ++ "/prover_mod.rs", "-o", DIR ++ "/prover_mod" }));
    const rust_out = try run(gpa, &.{DIR ++ "/prover_mod"});
    defer gpa.free(rust_out);

    const want = try std.fmt.allocPrint(gpa, "{d}\n", .{vm_sum});
    defer gpa.free(want);
    try std.testing.expectEqualStrings(want, rust_out);
}
