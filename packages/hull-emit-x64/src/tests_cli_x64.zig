//! M72 unit, ELF64 validation, Apple LLVM 21 `objdump -d` disassembly, and compile-latency tests:
//! 1. Exact x86-64 SIB scale-8 `MOV r64, QWORD PTR [base+idx*8]` & `MOV QWORD PTR [base+idx*8], r64`
//!    encodings (`REX.W/R/X/B`, `rsp`/`r12` base, `r12` index, `rbp`/`r13` disp8=0, `rsp` index rejection).
//! 2. 1-instruction `i64_at`/`i64_set` lowering, Linux CLI `read_cli_file` runtime (`argc`/`argv[1]` +
//!    `SYS_open`/`SYS_read`/`SYS_close`/`SYS_mmap`/`SYS_write`/`SYS_exit`), and validation error paths.
//! 3. ONE standalone zero-libc Linux x86-64 ELF64 3-pass Slab-to-JS CLI compiler (`slab-x64-js`,
//!    14 functions, 6 args, 34 locals, 64-bit immediates, ZERO `.rodata` embedded source, `< 28 KiB`),
//!    verified byte-for-byte deterministic, `file`-validated, 100% clean `objdump -d`, and benchmarked.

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

fn validateCliElf64(elf_bytes: []const u8) !struct { text_size: u64, ro_size: u64 } {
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
    const text_filesz = std.mem.readInt(u64, elf_bytes[96..104], .little);
    const ro_off = std.mem.readInt(u64, elf_bytes[128..136], .little);
    const ro_vaddr = std.mem.readInt(u64, elf_bytes[136..144], .little);
    const ro_filesz = std.mem.readInt(u64, elf_bytes[152..160], .little);
    try std.testing.expectEqual(ro_off % elf64.PAGE_SIZE, ro_vaddr % elf64.PAGE_SIZE);
    return .{ .text_size = text_filesz - elf64.TEXT_FILE_OFFSET, .ro_size = ro_filesz };
}

fn verifyElfFileAndDisasm(gpa: std.mem.Allocator, bin_name: []const u8, elf_bytes: []const u8) !struct {
    file_out: []u8,
    dis_out: []u8,
} {
    const dir_rel = ".hull/x64-cli-proof";
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, dir_rel);
    var dir = try cwd.openDir(std.testing.io, dir_rel, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = bin_name, .data = elf_bytes });

    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir_rel, bin_name });
    defer gpa.free(full_path);

    const file_res = try root.runCapture(gpa, &.{ "file", full_path });
    errdefer gpa.free(file_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), file_res.exit_code);
    try std.testing.expect(std.mem.indexOf(
        u8,
        file_res.stdout,
        "ELF 64-bit LSB executable, x86-64, version 1 (SYSV), statically linked, stripped",
    ) != null);

    const dis_res = try root.runCapture(gpa, &.{ "objdump", "-d", "--section=.text", full_path });
    errdefer gpa.free(dis_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis_res.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, dis_res.stdout, "Disassembly of section .text:") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis_res.stdout, "<unknown>") == null);
    try std.testing.expect(std.mem.indexOf(u8, dis_res.stdout, "(bad)") == null);
    return .{ .file_out = file_res.stdout, .dis_out = dis_res.stdout };
}

test "M72: x64_enc SIB scale-8 movLoadQwordIdx8 & movStoreQwordIdx8 byte encodings + objdump" {
    const gpa = std.testing.allocator;
    var a = enc.Assembler.init(gpa);
    defer a.deinit();

    // Scaled-8 64-bit loads: standard, high regs + R13 disp8=0 + R12 idx, RSP base, RBP base
    try a.movLoadQwordIdx8(.rax, .rcx, .rax); // 48 8B 04 C1         movq (%rcx,%rax,8), %rax
    try a.movLoadQwordIdx8(.r15, .r13, .r12); // 4F 8B 7C E5 00      movq (%r13,%r12,8), %r15
    try a.movLoadQwordIdx8(.rdx, .rsp, .r8); //  4A 8B 14 C4         movq (%rsp,%r8,8), %rdx
    try a.movLoadQwordIdx8(.rsi, .rbp, .rdi); // 48 8B 74 FD 00      movq (%rbp,%rdi,8), %rsi

    // Scaled-8 64-bit stores: standard, high regs + R13 disp8=0 + R12 idx, R12 base, RSP base
    try a.movStoreQwordIdx8(.rcx, .rdx, .rax); // 48 89 04 D1        movq %rax, (%rcx,%rdx,8)
    try a.movStoreQwordIdx8(.r13, .r12, .r15); // 4F 89 7C E5 00     movq %r15, (%r13,%r12,8)
    try a.movStoreQwordIdx8(.r12, .r11, .rsp); // 4B 89 24 DC        movq %rsp, (%r12,%r11,8)
    try a.movStoreQwordIdx8(.rsp, .rax, .r9); //  4C 89 0C C4        movq %r9, (%rsp,%rax,8)
    try a.ret(); // C3

    try std.testing.expectEqualSlices(u8, &.{
        0x48, 0x8B, 0x04, 0xC1,
        0x4F, 0x8B, 0x7C, 0xE5, 0x00,
        0x4A, 0x8B, 0x14, 0xC4,
        0x48, 0x8B, 0x74, 0xFD, 0x00,
        0x48, 0x89, 0x04, 0xD1,
        0x4F, 0x89, 0x7C, 0xE5, 0x00,
        0x4B, 0x89, 0x24, 0xDC,
        0x4C, 0x89, 0x0C, 0xC4,
        0xC3,
    }, a.code.items);

    try std.testing.expectError(error.InvalidIndexRegister, a.movLoadQwordIdx8(.rax, .rdi, .rsp));
    try std.testing.expectError(error.InvalidIndexRegister, a.movStoreQwordIdx8(.rdi, .rsp, .rax));

    const elf = try elf64.emitElf64Executable(gpa, a.code.items, &.{}, 0);
    defer gpa.free(elf);
    const res = try verifyElfFileAndDisasm(gpa, "m72_movq_scale8_matrix_elf", elf);
    defer gpa.free(res.file_out);
    defer gpa.free(res.dis_out);

    for ([_][]const u8{
        "movq\t(%rcx,%rax,8), %rax",
        "movq\t(%r13,%r12,8), %r15",
        "movq\t(%rsp,%r8,8), %rdx",
        "movq\t(%rbp,%rdi,8), %rsi",
        "movq\t%rax, (%rcx,%rdx,8)",
        "movq\t%r15, (%r13,%r12,8)",
        "movq\t%rsp, (%r12,%r11,8)",
        "movq\t%r9, (%rsp,%rax,8)",
    }) |want| {
        try std.testing.expect(std.mem.indexOf(u8, res.dis_out, want) != null);
    }
}

test "M72: i64_at & i64_set 1-instruction lowering, CLI file-I/O runtime, and error paths" {
    const gpa = std.testing.allocator;
    const probe_src =
        \\fn soa_cli_probe(in_ptr: i64, in_len: i64, out_ptr: i64) -> i64 {
        \\  let mut i: i64 = 0
        \\  let mut sum: i64 = 0
        \\  while (i < in_len) {
        \\    i64_set(out_ptr, i, byte_at(in_ptr, i) + 1)
        \\    sum += i64_at(out_ptr + 0, i)
        \\    i += 1
        \\  }
        \\  return sum
        \\}
    ;

    // Default in_buf_size (0 -> 262,144 B = 0x40000) + out_buf_size -> print_i64
    const probe_elf = try root.compileCoreToX64Elf(gpa, probe_src, .{
        .calls = &.{.{
            .fn_name = "soa_cli_probe",
            .read_cli_file = true,
            .out_buf_size = 64 * 1024,
        }},
    });
    defer gpa.free(probe_elf);
    const info = try validateCliElf64(probe_elf);
    try std.testing.expectEqual(@as(u64, 0), info.ro_size);

    const res = try verifyElfFileAndDisasm(gpa, "m72_soa_cli_probe_elf", probe_elf);
    defer gpa.free(res.file_out);
    defer gpa.free(res.dis_out);
    for ([_][]const u8{
        "movq\t(%rsp), %r14",
        "movq\t0x10(%rsp), %r15",
        "movq\t$0x40000, %rdx", // default 262,144 B CLI input buffer
        "movq\t(%rcx,%rax,8), %rax",
        "movq\t%rax, (%rcx,%rdx,8)",
        "movzbl\t(%rcx,%rax), %eax",
        "movq\t$0x2, %rax", // SYS_open
        "movq\t$0x0, %rax", // SYS_read
        "movq\t$0x3, %rax", // SYS_close
        "movq\t$0x9, %rax", // SYS_mmap
        "movq\t$0x1, %rax", // SYS_write
        "movq\t$0x3c, %rax", // SYS_exit
        "cmpq\t$-0xfff, %rax",
    }) |want| {
        try std.testing.expect(std.mem.indexOf(u8, res.dis_out, want) != null);
    }

    // Error paths with zero leaks
    try std.testing.expectError(error.ConflictingInputMode, root.compileCoreToX64Elf(gpa, probe_src, .{
        .calls = &.{.{
            .fn_name = "soa_cli_probe",
            .const_slice = "x",
            .read_cli_file = true,
            .out_buf_size = 4096,
        }},
    }));
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToX64Elf(gpa,
        \\fn bad(x: i64) -> i64 { return x }
    , .{ .calls = &.{.{ .fn_name = "bad", .read_cli_file = true }} }));
    try std.testing.expectError(error.MissingOutputBuffer, root.compileCoreToX64Elf(gpa,
        \\fn bad(p: i64, n: i64) -> i64 { return n }
    , .{ .calls = &.{.{ .fn_name = "bad", .read_cli_file = true, .print_out_buf = true }} }));
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToX64Elf(gpa,
        \\fn bad(p: i64) -> i64 { return i64_at(p) }
    , .{ .calls = &.{.{ .fn_name = "bad", .args = &.{0} }} }));
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToX64Elf(gpa,
        \\fn bad(p: i64, i: i64) -> i64 { return i64_at(p, i, 1) }
    , .{ .calls = &.{.{ .fn_name = "bad", .args = &.{ 0, 0 } }} }));
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToX64Elf(gpa,
        \\fn bad(p: i64, i: i64) -> i64 { i64_set(p, i) return 0 }
    , .{ .calls = &.{.{ .fn_name = "bad", .args = &.{ 0, 0 } }} }));
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToX64Elf(gpa,
        \\fn bad(p: i64, i: i64, v: i64) -> i64 { i64_set(p, i, v, 1) return 0 }
    , .{ .calls = &.{.{ .fn_name = "bad", .args = &.{ 0, 0, 0 } }} }));
}

test "M72: ONE standalone zero-libc Linux x86-64 ELF64 3-pass Slab-to-JS CLI compiler (slab-x64-js)" {
    const gpa = std.testing.allocator;

    // 1. Compile ONE standalone general-purpose Linux x86-64 CLI binary (ZERO .rodata source!)
    const cli_a = try root.compileNativeCliX64Elf(gpa, proofs.DEFAULT_CLI_IN_BUF, proofs.DEFAULT_CLI_OUT_BUF);
    defer gpa.free(cli_a);
    const cli_b = try root.compileNativeCliX64Elf(gpa, proofs.DEFAULT_CLI_IN_BUF, proofs.DEFAULT_CLI_OUT_BUF);
    defer gpa.free(cli_b);

    // Byte-identical determinism & strict < 28 KiB raw ELF64 size budget
    try std.testing.expectEqualSlices(u8, cli_a, cli_b);
    try std.testing.expect(cli_a.len < 28 * 1024);

    // Valid ELF64 headers with ZERO .rodata embedded source and ZERO libc/example strings
    const info = try validateCliElf64(cli_a);
    try std.testing.expectEqual(@as(u64, 0), info.ro_size);
    for ([_][]const u8{ "Counter", "ControlsState", "Particles", "FlowHud", "libc.so", "ld-linux" }) |forbidden| {
        try std.testing.expect(std.mem.indexOf(u8, cli_a, forbidden) == null);
    }

    // 2. Verify with `file` and Apple LLVM 21 `objdump -d --section=.text` (0 <unknown>, 0 (bad))
    const res = try verifyElfFileAndDisasm(gpa, "slab-x64-js", cli_a);
    defer gpa.free(res.file_out);
    defer gpa.free(res.dis_out);

    // Assert real scaled-8 64-bit SoA loads & stores, 1-instruction byte loads & stores
    const movq_load_n = countOccurrences(res.dis_out, "movq\t(%rcx,%rax,8), %rax");
    const movq_store_n = countOccurrences(res.dis_out, "movq\t%rax, (%rcx,%rdx,8)");
    const movzbl_n = countOccurrences(res.dis_out, "movzbl\t(%rcx,%rax), %eax");
    const movb_n = countOccurrences(res.dis_out, "movb\t%al, (%rcx,%rdx)");
    try std.testing.expect(movq_load_n >= 40);
    try std.testing.expect(movq_store_n >= 15);
    try std.testing.expect(movzbl_n >= 15);
    try std.testing.expect(movb_n >= 10);

    // Assert Linux x86-64 _start ABI + all 6 CLI syscalls (open=2, read=0, close=3, mmap=9, write=1, exit=60)
    for ([_][]const u8{
        "movq\t(%rsp), %r14", // argc = QWORD PTR [rsp]
        "movq\t0x10(%rsp), %r15", // argv[1] = QWORD PTR [rsp + 16]
        "movq\t$0x40000, %rdx", // 262,144 B in_buf
        "movq\t$0x80000, %rdi", // 524,288 B out_buf
        "movq\t$0x2, %rax", // SYS_open (2)
        "movq\t$0x0, %rax", // SYS_read (0)
        "movq\t$0x3, %rax", // SYS_close (3)
        "movq\t$0x9, %rax", // SYS_mmap (9)
        "movq\t$0x1, %rax", // SYS_write (1)
        "movq\t$0x3c, %rax", // SYS_exit (60)
        "movq\t$0x2, %rdi", // exit(2): argc < 2
        "movq\t$0x3, %rdi", // exit(3): open failed
        "movq\t$0x4, %rdi", // exit(4): read failed
        "cmpq\t$-0xfff, %rax", // Linux -errno check (-4095)
        "jae\t", // unsigned >= -4095 error branch
        "movabsq\t$", // 64-bit packed JS literals
        "subq\t$0x110, %rsp", // 34-local stack frame (272 B) in extract_tables_and_actions
        "-0x110(%rbp)", // >128 B local slot displacement
    }) |want| {
        try std.testing.expect(std.mem.indexOf(u8, res.dis_out, want) != null);
    }
    const syscall_n = countOccurrences(res.dis_out, "syscall");
    try std.testing.expect(syscall_n >= 10);

    // 3. Steady-state 100-iteration Arena compile latency benchmark
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const iters: usize = 100;
    var ns_samples: [iters]i128 = undefined;
    for (0..iters) |si| {
        _ = arena.reset(.retain_capacity);
        const t0 = std.Io.Clock.now(.awake, std.testing.io);
        const bin = try root.compileNativeCliX64Elf(
            arena.allocator(),
            proofs.DEFAULT_CLI_IN_BUF,
            proofs.DEFAULT_CLI_OUT_BUF,
        );
        ns_samples[si] = t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds;
        std.mem.doNotOptimizeAway(bin.ptr);
    }
    std.mem.sort(i128, &ns_samples, {}, std.sort.asc(i128));
    const p50_us: f64 = @as(f64, @floatFromInt(ns_samples[iters / 2])) / 1000.0;
    const min_us: f64 = @as(f64, @floatFromInt(ns_samples[0])) / 1000.0;

    std.debug.print(
        "\n[M72 slab-x64-js Standalone Linux x86-64 CLI ELF64] raw={d} B (.text={d} B, .rodata={d} B) | " ++
            "movq_ld={d} movq_st={d} movzbl={d} movb={d} syscalls={d} | " ++
            "compile p50={d:.2} us min={d:.2} us\n",
        .{ cli_a.len, info.text_size, info.ro_size, movq_load_n, movq_store_n, movzbl_n, movb_n, syscall_n, p50_us, min_us },
    );

    if (builtin.mode != .Debug) {
        try std.testing.expect(p50_us < 1000.0);
    }
}
