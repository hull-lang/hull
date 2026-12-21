//! M58 unit, ELF64 validation, Apple LLVM 21 `objdump -d` disassembly, and compile-latency tests:
//! 1. Exact x86-64 SIB `MOVZX r32, BYTE PTR [base+idx]` & `MOV BYTE PTR [base+idx], r8` encodings
//!    (REX byte regs `spl`/`bpl`/`sil`/`dil`/`r8b..r15b`, `rsp`/`r12` SIB, `rbp`/`r13` disp8=0).
//! 2. 1-instruction `byte_at`/`byte_set` lowering, `.rodata` `const_slice`, `SYS_mmap` RW buffer,
//!    `SYS_write` stdout loop, and arity/option error paths with zero leaks.
//! 3. Real Slab Core `lex_count_tokens` (`tests/fixtures/gpu_compute_flow.hull`) & `normalize_slab`
//!    (`tests/fixtures/counter.hull`) compiled directly to standalone Linux x86-64 ELF64 binaries
//!    with 100% clean `objdump -d` disassembly, determinism, and `< 100 us` ReleaseFast compile time.

const std = @import("std");
const builtin = @import("builtin");
const root = @import("root.zig");
const enc = @import("x64_enc.zig");
const elf64 = @import("elf64_enc.zig");
const proofs = @import("core_x64_proofs.zig");

fn countOccurrences(haystack: []const u8, needle: []const u8) usize {
    var count: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, needle)) |idx| {
        count += 1;
        pos = idx + needle.len;
    }
    return count;
}

fn validateElf64HeaderAndRodata(elf_bytes: []const u8, expected_rodata: ?[]const u8) !void {
    try std.testing.expect(elf_bytes.len >= elf64.TEXT_FILE_OFFSET);
    try std.testing.expectEqualSlices(u8, "\x7fELF", elf_bytes[0..4]);
    try std.testing.expectEqual(elf64.ELFCLASS64, elf_bytes[4]);
    try std.testing.expectEqual(elf64.ELFDATA2LSB, elf_bytes[5]);
    try std.testing.expectEqual(elf64.ET_EXEC, std.mem.readInt(u16, elf_bytes[16..18], .little));
    try std.testing.expectEqual(elf64.EM_X86_64, std.mem.readInt(u16, elf_bytes[18..20], .little));
    try std.testing.expectEqual(elf64.PT_LOAD, std.mem.readInt(u32, elf_bytes[64..68], .little));
    try std.testing.expectEqual(elf64.PF_RX, std.mem.readInt(u32, elf_bytes[68..72], .little));
    try std.testing.expectEqual(elf64.PT_LOAD, std.mem.readInt(u32, elf_bytes[120..124], .little));
    try std.testing.expectEqual(elf64.PF_R, std.mem.readInt(u32, elf_bytes[124..128], .little));
    const ro_off = std.mem.readInt(u64, elf_bytes[128..136], .little);
    const ro_vaddr = std.mem.readInt(u64, elf_bytes[136..144], .little);
    const ro_filesz = std.mem.readInt(u64, elf_bytes[152..160], .little);
    try std.testing.expectEqual(ro_off % elf64.PAGE_SIZE, ro_vaddr % elf64.PAGE_SIZE);
    if (expected_rodata) |want| {
        try std.testing.expect(ro_filesz >= want.len);
        try std.testing.expectEqualSlices(u8, want, elf_bytes[@intCast(ro_off)..][0..want.len]);
    }
}

fn verifyElfFileAndDisasm(gpa: std.mem.Allocator, bin_name: []const u8, elf_bytes: []const u8) ![]u8 {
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
    try std.testing.expect(std.mem.indexOf(u8, file_res.stdout, "ELF 64-bit LSB executable, x86-64, version 1 (SYSV), statically linked") != null);

    // Disassemble 100% of `.text` via Apple LLVM objdump and assert zero bad/unknown instructions.
    const dis_res = try root.runCapture(gpa, &.{ "objdump", "-d", "--section=.text", full_path });
    errdefer gpa.free(dis_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis_res.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, dis_res.stdout, "Disassembly of section .text:") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis_res.stdout, "<unknown>") == null);
    try std.testing.expect(std.mem.indexOf(u8, dis_res.stdout, "(bad)") == null);
    return dis_res.stdout;
}

test "M58: x64_enc SIB movzxByteIdx & movStoreByteIdx REX/RSP/R12/RBP/R13 byte encodings + objdump" {
    const gpa = std.testing.allocator;
    var a = enc.Assembler.init(gpa);
    defer a.deinit();

    // Byte store: low reg, REX sil/dil/spl/bpl, r8b..r15b, RSP/R12 base & index, RBP/R13 disp8=0
    try a.movStoreByteIdx(.rdi, .rcx, .rax); // 88 04 0F         movb %al, (%rdi,%rcx)
    try a.movStoreByteIdx(.rdi, .rcx, .rsi); // 40 88 34 0F      movb %sil, (%rdi,%rcx)
    try a.movStoreByteIdx(.rsp, .rax, .rdx); // 88 14 04         movb %dl, (%rsp,%rax)
    try a.movStoreByteIdx(.r8, .r12, .r15); // 47 88 3C 20       movb %r15b, (%r8,%r12)
    try a.movStoreByteIdx(.r13, .r9, .rdi); // 43 88 7C 0D 00    movb %dil, (%r13,%r9)
    try a.movStoreByteIdx(.rbp, .r12, .rbx); // 42 88 5C 25 00   movb %bl, (%rbp,%r12)
    try a.movStoreByteIdx(.r12, .r11, .rsp); // 43 88 24 1C      movb %spl, (%r12,%r11)
    try a.movStoreByteIdx(.rcx, .rdx, .rbp); // 40 88 2C 11      movb %bpl, (%rcx,%rdx)

    // Byte load: R13 disp8=0 + R12 index + R15 dst, RSP base + RAX index
    try a.movzxByteIdx(.r15, .r13, .r12); // 47 0F B6 7C 25 00   movzbl (%r13,%r12), %r15d
    try a.movzxByteIdx(.rax, .rsp, .rax); // 0F B6 04 04         movzbl (%rsp,%rax), %eax
    try a.ret(); // C3

    try std.testing.expectEqualSlices(u8, &.{
        0x88, 0x04, 0x0F,
        0x40, 0x88, 0x34, 0x0F,
        0x88, 0x14, 0x04,
        0x47, 0x88, 0x3C, 0x20,
        0x43, 0x88, 0x7C, 0x0D, 0x00,
        0x42, 0x88, 0x5C, 0x25, 0x00,
        0x43, 0x88, 0x24, 0x1C,
        0x40, 0x88, 0x2C, 0x11,
        0x47, 0x0F, 0xB6, 0x7C, 0x25, 0x00,
        0x0F, 0xB6, 0x04, 0x04,
        0xC3,
    }, a.code.items);

    // RSP as SIB index must be rejected for both load & store
    try std.testing.expectError(error.InvalidIndexRegister, a.movStoreByteIdx(.rdi, .rsp, .rax));
    try std.testing.expectError(error.InvalidIndexRegister, a.movzxByteIdx(.rax, .rdi, .rsp));

    // Verify Apple LLVM objdump decodes 100% of our SIB matrix cleanly
    const elf = try elf64.emitElf64Executable(gpa, a.code.items, &.{}, 0);
    defer gpa.free(elf);
    const dis = try verifyElfFileAndDisasm(gpa, "m58_sib_matrix_x64_elf", elf);
    defer gpa.free(dis);
    for ([_][]const u8{
        "movb\t%al, (%rdi,%rcx)",
        "movb\t%sil, (%rdi,%rcx)",
        "movb\t%dl, (%rsp,%rax)",
        "movb\t%r15b, (%r8,%r12)",
        "movb\t%dil, (%r13,%r9)",
        "movb\t%bl, (%rbp,%r12)",
        "movb\t%spl, (%r12,%r11)",
        "movb\t%bpl, (%rcx,%rdx)",
        "movzbl\t(%r13,%r12), %r15d",
        "movzbl\t(%rsp,%rax), %eax",
    }) |want| {
        try std.testing.expect(std.mem.indexOf(u8, dis, want) != null);
    }
}

test "M58: byte_at & byte_set 1-instruction lowering, SYS_mmap + SYS_write loop, and error paths" {
    const gpa = std.testing.allocator;
    const copy_upper =
        \\fn to_upper(in_ptr: i64, in_len: i64, out_ptr: i64) -> i64 {
        \\  let mut i: i64 = 0
        \\  let mut c: i64 = 0
        \\  while (i < in_len) {
        \\    c = byte_at(in_ptr + 0, i)
        \\    if (c >= 97 and c <= 122) {
        \\      c -= 32
        \\    }
        \\    byte_set(out_ptr + 0, i + 0, c)
        \\    i += 1
        \\  }
        \\  return in_len
        \\}
    ;

    const elf_a = try root.compileCoreToX64Elf(gpa, copy_upper, .{
        .calls = &.{.{
            .fn_name = "to_upper",
            .const_slice = "slab-x86-64!",
            .out_buf_size = 64 * 1024,
            .print_out_buf = true,
        }},
    });
    defer gpa.free(elf_a);
    const elf_b = try root.compileCoreToX64Elf(gpa, copy_upper, .{
        .calls = &.{.{
            .fn_name = "to_upper",
            .const_slice = "slab-x86-64!",
            .out_buf_size = 64 * 1024,
            .print_out_buf = true,
        }},
    });
    defer gpa.free(elf_b);
    try std.testing.expectEqualSlices(u8, elf_a, elf_b);
    try validateElf64HeaderAndRodata(elf_a, "slab-x86-64!");

    const dis = try verifyElfFileAndDisasm(gpa, "m58_to_upper_x64_elf", elf_a);
    defer gpa.free(dis);
    for ([_][]const u8{
        "movzbl\t(%rcx,%rax), %eax",
        "movb\t%al, (%rcx,%rdx)",
        "leaq\t",
        "(%rip), %rdi",
        "movq\t$0x9, %rax",
        "movq\t$0x22, %r10",
        "movq\t$0x3, %rdx",
        "movq\t$-0x1, %r8",
        "movq\t$0x1, %rax",
        "movq\t$0x3c, %rax",
    }) |want| {
        try std.testing.expect(std.mem.indexOf(u8, dis, want) != null);
    }
    try std.testing.expect(countOccurrences(dis, "syscall") >= 4);

    // Empty const_slice compiles cleanly with non-empty readable .rodata mapping
    const empty_elf = try root.compileNativeLexerX64Elf(gpa, "");
    defer gpa.free(empty_elf);
    try validateElf64HeaderAndRodata(empty_elf, null);

    // Error paths with zero leaks
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToX64Elf(gpa,
        \\fn bad(p: i64) -> i64 { return byte_at(p) }
    , .{ .calls = &.{.{ .fn_name = "bad", .args = &.{0} }} }));
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToX64Elf(gpa,
        \\fn bad() -> i64 { return byte_at() }
    , .{ .calls = &.{.{ .fn_name = "bad" }} }));
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToX64Elf(gpa,
        \\fn bad(p: i64, i: i64) -> i64 { return byte_at(p, i, 1) }
    , .{ .calls = &.{.{ .fn_name = "bad", .args = &.{ 0, 0 } }} }));
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToX64Elf(gpa,
        \\fn bad(p: i64, i: i64) -> i64 { byte_set(p, i) return 0 }
    , .{ .calls = &.{.{ .fn_name = "bad", .args = &.{ 0, 0 } }} }));
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToX64Elf(gpa,
        \\fn bad(p: i64, i: i64, v: i64) -> i64 { byte_set(p, i, v, 1) return 0 }
    , .{ .calls = &.{.{ .fn_name = "bad", .args = &.{ 0, 0, 0 } }} }));
    try std.testing.expectError(error.MissingOutputBuffer, root.compileCoreToX64Elf(gpa, copy_upper, .{
        .calls = &.{.{ .fn_name = "to_upper", .const_slice = "x", .print_out_buf = true }},
    }));
}

test "M58: native Linux x86-64 ELF64 Slab lexer (gpu_compute_flow.hull) & normalizer (counter.hull)" {
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    const flow_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/gpu_compute_flow.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(flow_src);
    const counter_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/counter.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(counter_src);

    // 1. Compile lex_count_tokens with tests/fixtures/gpu_compute_flow.hull -> deterministic ELF64
    const lex_a = try root.compileNativeLexerX64Elf(gpa, flow_src);
    defer gpa.free(lex_a);
    const lex_b = try root.compileNativeLexerX64Elf(gpa, flow_src);
    defer gpa.free(lex_b);
    try std.testing.expectEqualSlices(u8, lex_a, lex_b);
    try validateElf64HeaderAndRodata(lex_a, flow_src);

    const lex_dis = try verifyElfFileAndDisasm(gpa, "m58_lex_flow_x64_elf", lex_a);
    defer gpa.free(lex_dis);
    try std.testing.expect(countOccurrences(lex_dis, "movzbl\t(%rcx,%rax), %eax") >= 10);
    try std.testing.expect(std.mem.indexOf(u8, lex_dis, "leaq\t") != null);
    try std.testing.expect(std.mem.indexOf(u8, lex_dis, "(%rip), %rdi") != null);
    try std.testing.expect(countOccurrences(lex_dis, "syscall") >= 2);

    // 2. Compile normalize_slab with tests/fixtures/counter.hull -> deterministic ELF64
    const fmt_a = try root.compileNativeFmtX64Elf(gpa, counter_src, proofs.DEFAULT_OUT_BUF_SIZE, true);
    defer gpa.free(fmt_a);
    const fmt_b = try root.compileNativeFmtX64Elf(gpa, counter_src, proofs.DEFAULT_OUT_BUF_SIZE, true);
    defer gpa.free(fmt_b);
    try std.testing.expectEqualSlices(u8, fmt_a, fmt_b);
    try validateElf64HeaderAndRodata(fmt_a, counter_src);

    const fmt_dis = try verifyElfFileAndDisasm(gpa, "m58_fmt_counter_x64_elf", fmt_a);
    defer gpa.free(fmt_dis);
    try std.testing.expect(countOccurrences(fmt_dis, "movzbl\t(%rcx,%rax), %eax") >= 4);
    try std.testing.expect(countOccurrences(fmt_dis, "movb\t%al, (%rcx,%rdx)") >= 12);
    try std.testing.expect(std.mem.indexOf(u8, fmt_dis, "leaq\t") != null);
    try std.testing.expect(std.mem.indexOf(u8, fmt_dis, "(%rip), %rdi") != null);
    try std.testing.expect(std.mem.indexOf(u8, fmt_dis, "movq\t$0x9, %rax") != null);
    try std.testing.expect(std.mem.indexOf(u8, fmt_dis, "movq\t$0x22, %r10") != null);
    try std.testing.expect(std.mem.indexOf(u8, fmt_dis, "movq\t$0x1, %rax") != null);
    try std.testing.expect(std.mem.indexOf(u8, fmt_dis, "movq\t$0x3c, %rax") != null);
    try std.testing.expect(countOccurrences(fmt_dis, "syscall") >= 4);

    // 3. Steady-state 100-iteration Arena compile latency benchmark (must be < 100 us in ReleaseFast)
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const iters: usize = 100;
    var lex_ns: [iters]i128 = undefined;
    var fmt_ns: [iters]i128 = undefined;
    for (0..iters) |si| {
        _ = arena.reset(.retain_capacity);
        const t0 = std.Io.Clock.now(.awake, std.testing.io);
        const bin = try root.compileNativeLexerX64Elf(arena.allocator(), flow_src);
        lex_ns[si] = t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds;
        std.mem.doNotOptimizeAway(bin.ptr);

        _ = arena.reset(.retain_capacity);
        const t1 = std.Io.Clock.now(.awake, std.testing.io);
        const fbin = try root.compileNativeFmtX64Elf(arena.allocator(), counter_src, proofs.DEFAULT_OUT_BUF_SIZE, true);
        fmt_ns[si] = t1.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds;
        std.mem.doNotOptimizeAway(fbin.ptr);
    }
    std.mem.sort(i128, &lex_ns, {}, std.sort.asc(i128));
    std.mem.sort(i128, &fmt_ns, {}, std.sort.asc(i128));
    const lex_p50_us: f64 = @as(f64, @floatFromInt(lex_ns[iters / 2])) / 1000.0;
    const lex_min_us: f64 = @as(f64, @floatFromInt(lex_ns[0])) / 1000.0;
    const fmt_p50_us: f64 = @as(f64, @floatFromInt(fmt_ns[iters / 2])) / 1000.0;
    const fmt_min_us: f64 = @as(f64, @floatFromInt(fmt_ns[0])) / 1000.0;

    std.debug.print(
        "\n[M58 x86-64 ELF64 Lexer (gpu_compute_flow.hull)] {d} B ELF64 ({d} B .rodata) | p50={d:.2} us | min={d:.2} us\n" ++
            "[M58 x86-64 ELF64 Normalizer (counter.hull)] {d} B ELF64 ({d} B .rodata) | p50={d:.2} us | min={d:.2} us\n",
        .{ lex_a.len, flow_src.len, lex_p50_us, lex_min_us, fmt_a.len, counter_src.len, fmt_p50_us, fmt_min_us },
    );

    if (builtin.mode != .Debug) {
        try std.testing.expect(lex_p50_us < 100.0);
        try std.testing.expect(fmt_p50_us < 100.0);
    }
}
