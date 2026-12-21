//! Comprehensive unit & live Apple Silicon native execution tests for M15B:
//! Extended ARM64 ALU/control-flow/stack-frame encodings + full Slab Core
//! multi-function compiler (`fib(30)`, `gcd(1071, 462)`, `sum_squares(1000)`,
//! `collatz_steps(27)`, bitwise/shift/negative/spill stress, and error paths).

const std = @import("std");
const root = @import("root.zig");
const enc = @import("arm64_enc.zig");
const cg = @import("core_codegen.zig");

const CORE_BENCH_SUITE =
    \\// Multi-function Slab Core module compiled directly to Apple Silicon ARM64 Mach-O
    \\fn fib(n: i64) -> i64 {
    \\  if (n <= 1) {
    \\    return n
    \\  }
    \\  return fib(n - 1) + fib(n - 2)
    \\}
    \\
    \\fn gcd(a: i64, b: i64) -> i64 {
    \\  if (b == 0) {
    \\    return a
    \\  }
    \\  return gcd(b, a % b)
    \\}
    \\
    \\fn sum_squares(n: i64) -> i64 {
    \\  let mut acc: i64 = 0
    \\  let mut i: i64 = 1
    \\  while (i <= n) {
    \\    acc += i * i
    \\    i += 1
    \\  }
    \\  return acc
    \\}
    \\
    \\fn collatz_steps(n: i64) -> i64 {
    \\  let mut x: i64 = n
    \\  let mut steps: i64 = 0
    \\  while (x != 1) {
    \\    if ((x & 1) == 0) {
    \\      x = x / 2
    \\    } else {
    \\      x = 3 * x + 1
    \\    }
    \\    steps += 1
    \\  }
    \\  return steps
    \\}
;

test "arm64_alu & arm64_enc extended ALU, conditional branches, BL, and FP/SP frame encodings" {
    // Signed division & bitwise/shift/neg/movn/cset
    try std.testing.expectEqual(@as(u32, 0x9AC3_0C04), enc.encSdiv(true, .x4, .x0, .x3));
    try std.testing.expectEqual(@as(u32, 0x8A02_0020), enc.encAndReg(true, .x0, .x1, .x2));
    try std.testing.expectEqual(@as(u32, 0xAA02_0020), enc.encOrrReg(true, .x0, .x1, .x2));
    try std.testing.expectEqual(@as(u32, 0xCA02_0020), enc.encEorReg(true, .x0, .x1, .x2));
    try std.testing.expectEqual(@as(u32, 0x9AC2_2020), enc.encLslv(true, .x0, .x1, .x2));
    try std.testing.expectEqual(@as(u32, 0x9AC2_2420), enc.encLsrv(true, .x0, .x1, .x2));
    try std.testing.expectEqual(@as(u32, 0x9AC2_2820), enc.encAsrv(true, .x0, .x1, .x2));
    try std.testing.expectEqual(@as(u32, 0xCB01_03E0), enc.encNeg(true, .x0, .x1));
    try std.testing.expectEqual(@as(u32, 0x9280_0000), enc.encMovn(true, .x0, 0, 0));
    try std.testing.expectEqual(@as(u32, 0x9A9F_17E0), enc.encCset(true, .x0, .eq));
    try std.testing.expectEqual(@as(u32, 0x9A9F_A7E0), enc.encCset(true, .x0, .lt));

    // FP-relative unscaled signed load/store, SP-relative pair load/store, and SP ext/imm add/sub
    try std.testing.expectEqual(@as(u32, 0xF85F_83A0), enc.encLdur64(.x0, .fp, -8));
    try std.testing.expectEqual(@as(u32, 0xF81F_83A0), enc.encStur64(.x0, .fp, -8));
    try std.testing.expectEqual(@as(u32, 0xA900_53F3), try enc.encStpOff64(.x19, .x20, .sp_zr, 0));
    try std.testing.expectEqual(@as(u32, 0xA940_53F3), try enc.encLdpOff64(.x19, .x20, .sp_zr, 0));
    try std.testing.expectEqual(@as(u32, 0xCB30_63FF), enc.encSubSpExt(.x16));
    try std.testing.expectEqual(@as(u32, 0x8B30_63FF), enc.encAddSpExt(.x16));
    try std.testing.expectEqual(@as(u32, 0xD13F_C3FF), enc.encSubImm(true, .sp_zr, .sp_zr, 4080, false));
    try std.testing.expectEqual(@as(u32, 0x913F_C3FF), enc.encAddImm(true, .sp_zr, .sp_zr, 4080, false));

    // All 10 required conditional branch condition codes (signed & unsigned)
    try std.testing.expectEqual(@as(u32, 0x5400_0020), enc.encBCond(.eq, 1));
    try std.testing.expectEqual(@as(u32, 0x5400_0021), enc.encBCond(.ne, 1));
    try std.testing.expectEqual(@as(u32, 0x5400_0022), enc.encBCond(.hs, 1));
    try std.testing.expectEqual(@as(u32, 0x5400_0023), enc.encBCond(.lo, 1));
    try std.testing.expectEqual(@as(u32, 0x5400_0028), enc.encBCond(.hi, 1));
    try std.testing.expectEqual(@as(u32, 0x5400_0029), enc.encBCond(.ls, 1));
    try std.testing.expectEqual(@as(u32, 0x5400_002A), enc.encBCond(.ge, 1));
    try std.testing.expectEqual(@as(u32, 0x5400_002B), enc.encBCond(.lt, 1));
    try std.testing.expectEqual(@as(u32, 0x5400_002C), enc.encBCond(.gt, 1));
    try std.testing.expectEqual(@as(u32, 0x5400_002D), enc.encBCond(.le, 1));

    // BL forward + recursive backward patching
    const gpa = std.testing.allocator;
    var a = enc.Assembler.init(gpa);
    defer a.deinit();
    const l_fn = try a.newLabel();
    try a.bl(l_fn); // off 0 -> target 8 (+2 insts)
    try a.ret(); // off 4
    a.bind(l_fn); // off 8
    try a.bl(l_fn); // off 8 -> target 8 (0 insts, recursive self-call)
    try a.ret(); // off 12
    try a.patchBranches();
    try std.testing.expectEqual(enc.encBl(2), std.mem.readInt(u32, a.code.items[0..4], .little));
    try std.testing.expectEqual(enc.encBl(0), std.mem.readInt(u32, a.code.items[8..12], .little));
}

test "live Apple Silicon execution: standalone fib(30) == 832040" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const macho = try root.compileCoreToMachO(gpa, CORE_BENCH_SUITE, .{
        .calls = &.{.{ .fn_name = "fib", .args = &.{30} }},
    });
    defer gpa.free(macho);

    const stdout = try root.writeSignAndRun(gpa, ".hull/arm64-proof", "core_fib30", macho);
    defer gpa.free(stdout);
    try std.testing.expectEqualStrings("832040\n", stdout);
}

test "live Apple Silicon execution: standalone gcd(1071, 462) == 21" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const macho = try root.compileCoreToMachO(gpa, CORE_BENCH_SUITE, .{
        .calls = &.{.{ .fn_name = "gcd", .args = &.{ 1071, 462 } }},
    });
    defer gpa.free(macho);

    const stdout = try root.writeSignAndRun(gpa, ".hull/arm64-proof", "core_gcd", macho);
    defer gpa.free(stdout);
    try std.testing.expectEqualStrings("21\n", stdout);
}

test "live Apple Silicon execution: standalone sum_squares(1000) == 333833500" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const macho = try root.compileCoreToMachO(gpa, CORE_BENCH_SUITE, .{
        .calls = &.{.{ .fn_name = "sum_squares", .args = &.{1000} }},
    });
    defer gpa.free(macho);

    const stdout = try root.writeSignAndRun(gpa, ".hull/arm64-proof", "core_sum_squares", macho);
    defer gpa.free(stdout);
    try std.testing.expectEqualStrings("333833500\n", stdout);
}

test "live Apple Silicon execution: standalone collatz_steps(27) == 111" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const macho = try root.compileCoreToMachO(gpa, CORE_BENCH_SUITE, .{
        .calls = &.{.{ .fn_name = "collatz_steps", .args = &.{27} }},
    });
    defer gpa.free(macho);

    const stdout = try root.writeSignAndRun(gpa, ".hull/arm64-proof", "core_collatz", macho);
    defer gpa.free(stdout);
    try std.testing.expectEqualStrings("111\n", stdout);
}

test "live Apple Silicon execution: multi-call + forced FP/SP stack-frame spill parity" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const calls = [_]cg.CoreCall{
        .{ .fn_name = "fib", .args = &.{30} },
        .{ .fn_name = "gcd", .args = &.{ 1071, 462 } },
        .{ .fn_name = "sum_squares", .args = &.{1000} },
        .{ .fn_name = "collatz_steps", .args = &.{27} },
    };

    const bin_reg = try root.compileCoreToMachO(gpa, CORE_BENCH_SUITE, .{ .calls = &calls });
    defer gpa.free(bin_reg);
    const out_reg = try root.writeSignAndRun(gpa, ".hull/arm64-proof", "core_suite_reg", bin_reg);
    defer gpa.free(out_reg);

    // Deterministic emission check
    const bin_reg2 = try root.compileCoreToMachO(gpa, CORE_BENCH_SUITE, .{ .calls = &calls });
    defer gpa.free(bin_reg2);
    try std.testing.expectEqualSlices(u8, bin_reg, bin_reg2);

    // Forced FP/SP stack-frame spill parity check
    const bin_stack = try root.compileCoreToMachO(gpa, CORE_BENCH_SUITE, .{
        .calls = &calls,
        .force_stack_locals = true,
    });
    defer gpa.free(bin_stack);
    const out_stack = try root.writeSignAndRun(gpa, ".hull/arm64-proof", "core_suite_stack", bin_stack);
    defer gpa.free(out_stack);

    const expected = "832040\n21\n333833500\n111\n";
    try std.testing.expectEqualStrings(expected, out_reg);
    try std.testing.expectEqualStrings(expected, out_stack);
}

test "live Apple Silicon execution: bitwise, shifts, signed division, negatives, and 12-local stack spill" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const src =
        \\fn mix(a: i64, b: i64) -> i64 {
        \\  let x = (a & b) | ((a ^ b) << 2)
        \\  let y = (-a) / 3
        \\  let z = (-a) % 3
        \\  return x + y + z + (a >> 1)
        \\}
        \\
        \\fn spill12(n: i64) -> i64 {
        \\  let a = n + 1
        \\  let b = a + 2
        \\  let c = b + 3
        \\  let d = c + 4
        \\  let e = d + 5
        \\  let f = e + 6
        \\  let g = f + 7
        \\  let h = g + 8
        \\  let mut k = h + 9
        \\  let m = k + 10
        \\  k -= 5
        \\  if (m > 50 and not (n < 0)) {
        \\    return a + b + c + d + e + f + g + h + k + m
        \\  } else {
        \\    return -m
        \\  }
        \\}
        \\
        \\fn main() -> i64 {
        \\  return mix(25, 13) + spill12(10)
        \\}
    ;
    // mix(25, 13):
    //   25 & 13 = 9; (25 ^ 13) << 2 = 20 << 2 = 80; x = 9 | 80 = 89
    //   y = -25 / 3 = -8; z = -25 % 3 = -1; 25 >> 1 = 12
    //   mix = 89 - 8 - 1 + 12 = 92
    // spill12(10):
    //   a=11, b=13, c=16, d=20, e=25, f=31, g=38, h=46, k_init=55, m=65, k=50
    //   sum = 11+13+16+20+25+31+38+46+50+65 = 315
    // spill12(-10):
    //   m = -10 + 55 = 45 -> else -> -45
    // main = 92 + 315 = 407
    const macho = try root.compileCoreToMachO(gpa, src, .{
        .calls = &.{
            .{ .fn_name = "mix", .args = &.{ 25, 13 } },
            .{ .fn_name = "spill12", .args = &.{10} },
            .{ .fn_name = "spill12", .args = &.{-10} },
            .{ .fn_name = "main", .args = &.{} },
        },
    });
    defer gpa.free(macho);

    const stdout = try root.writeSignAndRun(gpa, ".hull/arm64-proof", "core_alu_spill", macho);
    defer gpa.free(stdout);
    try std.testing.expectEqualStrings("92\n315\n-45\n407\n", stdout);
}

test "core_codegen & core_ast reject unknown fn, arity mismatch, undefined var, dup fn, syntax error with zero leaks" {
    const gpa = std.testing.allocator;

    // Unknown callee inside function body
    try std.testing.expectError(error.UnknownFunction, root.compileCoreToMachO(gpa,
        \\fn main() -> i64 { return ghost(1) }
    , .{}));

    // Unknown entry function
    try std.testing.expectError(error.UnknownFunction, root.compileCoreToMachO(gpa,
        \\fn f(x: i64) -> i64 { return x }
    , .{ .calls = &.{.{ .fn_name = "missing", .args = &.{} }} }));

    // Arity mismatch in call expression
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToMachO(gpa,
        \\fn add(a: i64, b: i64) -> i64 { return a + b }
        \\fn main() -> i64 { return add(1) }
    , .{}));

    // Arity mismatch in entry call
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToMachO(gpa,
        \\fn add(a: i64, b: i64) -> i64 { return a + b }
    , .{ .calls = &.{.{ .fn_name = "add", .args = &.{1} }} }));

    // Undefined variable
    try std.testing.expectError(error.UndefinedVariable, root.compileCoreToMachO(gpa,
        \\fn main() -> i64 { return nope + 1 }
    , .{}));

    // Duplicate function
    try std.testing.expectError(error.DuplicateFunction, root.compileCoreToMachO(gpa,
        \\fn f() -> i64 { return 1 }
        \\fn f() -> i64 { return 2 }
    , .{ .calls = &.{.{ .fn_name = "f", .args = &.{} }} }));

    // Syntax error & empty module
    try std.testing.expectError(error.SyntaxError, root.compileCoreToMachO(gpa, "fn bad( { }", .{}));
    try std.testing.expectError(error.EmptyModule, root.compileCoreToMachO(gpa, "// empty", .{}));

    // Unbound BL label in assembler
    var a = enc.Assembler.init(gpa);
    defer a.deinit();
    const missing_lbl = try a.newLabel();
    try a.bl(missing_lbl);
    try std.testing.expectError(error.UnboundLabel, a.patchBranches());
}

test "live Apple Silicon execution: >4096-byte stack frame uses SUB/ADD SP ext without corrupting FP/LR" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(gpa);

    try src.appendSlice(gpa,
        \\fn leaf_add(x: i64, y: i64) -> i64 {
        \\  return x + y
        \\}
        \\fn large_frame(seed: i64) -> i64 {
        \\
    );
    // 200 spilled locals + 359 right-nested binary expr temps => body_bytes > 4096 (4448 B / 4464 B)
    var i: usize = 0;
    while (i < 200) : (i += 1) {
        const line = try std.fmt.allocPrint(gpa, "  let v{d}: i64 = seed + {d}\n", .{ i, i });
        defer gpa.free(line);
        try src.appendSlice(gpa, line);
    }
    try src.appendSlice(gpa, "  let deep: i64 = ");
    for (0..359) |_| try src.appendSlice(gpa, "1 + (");
    try src.appendSlice(gpa, "1");
    for (0..359) |_| try src.appendSlice(gpa, ")");
    try src.appendSlice(gpa,
        \\
        \\  let mut acc: i64 = leaf_add(v0, v199)
        \\  acc += v0 + v31 + v32 + v100 + v199 + deep
        \\  return acc
        \\}
        \\fn main() -> i64 {
        \\  return large_frame(7) + large_frame(13)
        \\}
        \\
    );

    const calls = [_]cg.CoreCall{
        .{ .fn_name = "large_frame", .args = &.{7} },
        .{ .fn_name = "main", .args = &.{} },
    };

    const bin_reg = try root.compileCoreToMachO(gpa, src.items, .{ .calls = &calls });
    defer gpa.free(bin_reg);
    const out_reg = try root.writeSignAndRun(gpa, ".hull/arm64-proof", "core_large_frame", bin_reg);
    defer gpa.free(out_reg);
    try std.testing.expectEqualStrings("970\n1982\n", out_reg);

    // Forced-stack parity: all 203 locals spilled to FP/SP slots inside the >4096-byte frame
    const bin_stack = try root.compileCoreToMachO(gpa, src.items, .{
        .calls = &calls,
        .force_stack_locals = true,
    });
    defer gpa.free(bin_stack);
    const out_stack = try root.writeSignAndRun(gpa, ".hull/arm64-proof", "core_large_frame_stack", bin_stack);
    defer gpa.free(out_stack);
    try std.testing.expectEqualStrings("970\n1982\n", out_stack);

    // Verify `otool -tv` disassembly emits extended-register `sub sp, sp, x16` / `add sp, sp, x16`, NEVER `xzr`
    const dis = try root.runCapture(gpa, &.{ "otool", "-tv", ".hull/arm64-proof/core_large_frame" });
    defer gpa.free(dis.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "sub\tsp, sp, x16") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "add\tsp, sp, x16") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "xzr, xzr, x16") == null);
}
