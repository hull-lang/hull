//! Comprehensive M37 unit & Apple LLVM 21 `objdump -d` disassembly tests:
//! 1. Exact x86-64 SSE2/POPCNT (XMM0..XMM15) & extended ALU opcode byte sequences.
//! 2. `emitX64SseKernelsElf` `< 2 KB` standalone Linux x86-64 ELF64 verification.
//! 3. `compileCoreToX64Elf` multi-function Slab Core (`fib`, `gcd`, `sum_squares`)
//!    System V AMD64 ABI ELF64 verification & error-path zero-leak tests.

const std = @import("std");
const root = @import("root.zig");
const enc = @import("x64_enc.zig");
const sse = @import("x64_sse.zig");
const core = @import("core_x64.zig");

const CORE_BENCH_SUITE =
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
;

fn writeElfAndDisassemble(gpa: std.mem.Allocator, bin_name: []const u8, elf_bytes: []const u8) ![]u8 {
    const dir_rel = ".hull/x64-proof";
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, dir_rel);
    var dir = try cwd.openDir(std.testing.io, dir_rel, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = bin_name, .data = elf_bytes });

    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir_rel, bin_name });
    defer gpa.free(full_path);

    const file_res = try root.runCapture(gpa, &.{ "file", full_path });
    defer gpa.free(file_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), file_res.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, file_res.stdout, "ELF 64-bit LSB executable") != null);
    try std.testing.expect(std.mem.indexOf(u8, file_res.stdout, "x86-64") != null);

    const dis_res = try root.runCapture(gpa, &.{ "objdump", "-d", full_path });
    errdefer gpa.free(dis_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis_res.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, dis_res.stdout, "<unknown>") == null);
    try std.testing.expect(std.mem.indexOf(u8, dis_res.stdout, "(bad)") == null);
    return dis_res.stdout;
}

test "x64_sse exact SSE2/POPCNT XMM0..XMM15 opcode encodings" {
    const gpa = std.testing.allocator;
    var a = enc.Assembler.init(gpa);
    defer a.deinit();
    const s: sse.SseEmitter = .{ .a = &a };

    // MOVDQU load/store (low & high XMM/GPR + disp8 + RSP SIB)
    try s.movdquLoad(.xmm0, .rdi, 0); // F3 0F 6F 07
    try s.movdquStore(.rdi, 0, .xmm0); // F3 0F 7F 07
    try s.movdquLoad(.xmm9, .r8, 16); // F3 45 0F 6F 48 10
    try s.movdquStore(.rsp, 16, .xmm2); // F3 0F 7F 54 24 10
    try std.testing.expectEqualSlices(u8, &.{
        0xF3, 0x0F, 0x6F, 0x07,
        0xF3, 0x0F, 0x7F, 0x07,
        0xF3, 0x45, 0x0F, 0x6F, 0x48, 0x10,
        0xF3, 0x0F, 0x7F, 0x54, 0x24, 0x10,
    }, a.code.items);

    // PXOR, PCMPEQB, PMOVMSKB, POPCNT (low & high registers)
    a.code.clearRetainingCapacity();
    try s.pxor(.xmm1, .xmm1); // 66 0F EF C9
    try s.pcmpeqb(.xmm0, .xmm1); // 66 0F 74 C1
    try s.pmovmskb(.rcx, .xmm0); // 66 0F D7 C8
    try s.pmovmskb(.r8, .xmm15); // 66 45 0F D7 C7
    try s.popcnt32(.rcx, .rcx); // F3 0F B8 C9
    try s.popcnt32(.r8, .r9); // F3 45 0F B8 C1
    try std.testing.expectEqualSlices(u8, &.{
        0x66, 0x0F, 0xEF, 0xC9,
        0x66, 0x0F, 0x74, 0xC1,
        0x66, 0x0F, 0xD7, 0xC8,
        0x66, 0x45, 0x0F, 0xD7, 0xC7,
        0xF3, 0x0F, 0xB8, 0xC9,
        0xF3, 0x45, 0x0F, 0xB8, 0xC1,
    }, a.code.items);

    // MOVUPS, MOVSS, SHUFPS, MULPS, ADDPS
    a.code.clearRetainingCapacity();
    try s.movupsLoad(.xmm0, .rdi, 0); // 0F 10 07
    try s.movupsStore(.rdi, 0, .xmm0); // 0F 11 07
    try s.movssLoad(.xmm2, .rcx, 0); // F3 0F 10 11
    try s.shufps(.xmm2, .xmm2, 0x00); // 0F C6 D2 00
    try s.mulps(.xmm1, .xmm2); // 0F 59 CA
    try s.addps(.xmm0, .xmm1); // 0F 58 C1
    try std.testing.expectEqualSlices(u8, &.{
        0x0F, 0x10, 0x07,
        0x0F, 0x11, 0x07,
        0xF3, 0x0F, 0x10, 0x11,
        0x0F, 0xC6, 0xD2, 0x00,
        0x0F, 0x59, 0xCA,
        0x0F, 0x58, 0xC1,
    }, a.code.items);
}

test "x64_enc extended signed ALU, shifts, setcc, and disp32 frame addressing" {
    const gpa = std.testing.allocator;
    var a = enc.Assembler.init(gpa);
    defer a.deinit();

    try a.cqo(); // 48 99
    try a.idivReg(.rcx); // 48 F7 F9
    try a.negReg(.rax); // 48 F7 D8
    try a.andReg(.rax, .rcx); // 48 21 C8
    try a.orReg(.rax, .rcx); // 48 09 C8
    try a.xorReg64(.rax, .rcx); // 48 31 C8
    try a.shlCl(.rax); // 48 D3 E0
    try a.sarCl(.rax); // 48 D3 F8
    try a.setcc(.jle, .rax); // 0F 9E C0
    try a.movzxByteReg(.rax, .rax); // 0F B6 C0
    try a.movLoadDisp(.rax, .rbp, -256); // 48 8B 85 00 FF FF FF
    try std.testing.expectEqualSlices(u8, &.{
        0x48, 0x99, 0x48, 0xF7, 0xF9, 0x48, 0xF7, 0xD8,
        0x48, 0x21, 0xC8, 0x48, 0x09, 0xC8, 0x48, 0x31, 0xC8,
        0x48, 0xD3, 0xE0, 0x48, 0xD3, 0xF8,
        0x0F, 0x9E, 0xC0, 0x0F, 0xB6, 0xC0,
        0x48, 0x8B, 0x85, 0x00, 0xFF, 0xFF, 0xFF,
    }, a.code.items);
}

test "x64_sse emitX64SseKernelsElf emits < 2 KB ELF64 verified by Apple LLVM 21 objdump -d" {
    const gpa = std.testing.allocator;
    const t0 = std.Io.Clock.now(.awake, std.testing.io);
    const elf_a = try root.emitX64SseKernelsElf(gpa, .{});
    const ns = t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds;
    defer gpa.free(elf_a);

    const elf_b = try root.emitX64SseKernelsElf(gpa, .{});
    defer gpa.free(elf_b);
    try std.testing.expectEqualSlices(u8, elf_a, elf_b);
    try std.testing.expect(elf_a.len < 2048);

    std.debug.print("\n[hull-emit-x64] SSE2/POPCNT ELF64: {d} bytes in {d} us ({d} ns)\n", .{ elf_a.len, @divTrunc(ns, 1000), ns });

    const dis = try writeElfAndDisassemble(gpa, "slab_sse_kernels_x64_elf", elf_a);
    defer gpa.free(dis);

    for ([_][]const u8{
        "movdqu", "pxor", "pcmpeqb", "pmovmskb", "popcntl",
        "movups", "movss", "shufps", "mulps", "addps", "syscall",
    }) |mnem| {
        try std.testing.expect(std.mem.indexOf(u8, dis, mnem) != null);
    }
}

test "core_x64 compileCoreToX64Elf compiles fib(30) + gcd(1071, 462) + sum_squares into < 2 KB ELF64" {
    const gpa = std.testing.allocator;
    const calls = [_]core.CoreCall{
        .{ .fn_name = "fib", .args = &.{30} },
        .{ .fn_name = "gcd", .args = &.{ 1071, 462 } },
        .{ .fn_name = "sum_squares", .args = &.{1000} },
    };

    const t0 = std.Io.Clock.now(.awake, std.testing.io);
    const elf_a = try root.compileCoreToX64Elf(gpa, CORE_BENCH_SUITE, .{ .calls = &calls });
    const ns = t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds;
    defer gpa.free(elf_a);

    const elf_b = try root.compileCoreToX64Elf(gpa, CORE_BENCH_SUITE, .{ .calls = &calls });
    defer gpa.free(elf_b);
    try std.testing.expectEqualSlices(u8, elf_a, elf_b);
    try std.testing.expect(elf_a.len < 2048);

    std.debug.print("\n[hull-emit-x64] Core fib+gcd+sum_squares ELF64: {d} bytes in {d} us ({d} ns)\n", .{ elf_a.len, @divTrunc(ns, 1000), ns });

    const dis = try writeElfAndDisassemble(gpa, "slab_core_suite_x64_elf", elf_a);
    defer gpa.free(dis);

    for ([_][]const u8{ "callq", "imulq", "idivq", "cqto", "retq", "syscall" }) |mnem| {
        try std.testing.expect(std.mem.indexOf(u8, dis, mnem) != null);
    }
}

test "core_x64 handles bitwise/logic/else-if and rejects invalid modules with zero leaks" {
    const gpa = std.testing.allocator;
    const logic_src =
        \\fn mix(a: i64, b: i64) -> i64 {
        \\  let x = (a & b) | ((a ^ b) << 2)
        \\  if (x > 10 and not (b < 0)) { return -x + (a >> 1) }
        \\  else if (a == 0 or b == 0) { return 0 }
        \\  else { return x }
        \\}
        \\fn main() -> i64 { return mix(25, 13) }
    ;
    const elf = try root.compileCoreToX64Elf(gpa, logic_src, .{});
    defer gpa.free(elf);
    try std.testing.expect(elf.len < 2048);
    const dis = try writeElfAndDisassemble(gpa, "slab_core_mix_x64_elf", elf);
    defer gpa.free(dis);
    try std.testing.expect(std.mem.indexOf(u8, dis, "negq") != null);

    try std.testing.expectError(error.UnknownFunction, root.compileCoreToX64Elf(gpa, "fn main() -> i64 { return nope(1) }", .{}));
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToX64Elf(gpa, "fn add(a: i64, b: i64) -> i64 { return a + b }\nfn main() -> i64 { return add(1) }", .{}));
    try std.testing.expectError(error.UndefinedVariable, root.compileCoreToX64Elf(gpa, "fn main() -> i64 { return missing + 1 }", .{}));
    try std.testing.expectError(error.DuplicateFunction, root.compileCoreToX64Elf(gpa, "fn f() -> i64 { return 1 }\nfn f() -> i64 { return 2 }", .{ .calls = &.{.{ .fn_name = "f" }} }));
    try std.testing.expectError(error.TooManyArguments, root.compileCoreToX64Elf(gpa, "fn f(a: i64, b: i64, c: i64, d: i64, e: i64, g: i64, h: i64) -> i64 { return a }", .{ .calls = &.{.{ .fn_name = "f" }} }));
    try std.testing.expectError(error.SyntaxError, root.compileCoreToX64Elf(gpa, "fn bad( { }", .{}));
    try std.testing.expectError(error.EmptyModule, root.compileCoreToX64Elf(gpa, "// nothing", .{}));
}
