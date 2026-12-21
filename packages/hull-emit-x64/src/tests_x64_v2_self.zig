//! M105 Verification Suite — Direct Linux x86-64 ELF64 Multi-Function Recursive
//! (`CALL`/`RET`) Native-to-Native Compiler (`slab-x64-elf64-v2`) & Direct Recursive Proofs:
//! 1. Direct `compileCoreToX64Elf` of `fib(20)`, `ack(3, 4)`, and `sum_squares(100)`
//!    (`x64_fib_20.elf`, `x64_ack_3_4.elf`, `x64_sum_squares_100.elf`), verified with
//!    ELF64 header inspection, `file`, and 100% clean Apple LLVM 21 `objdump -d`.
//! 2. ONE standalone zero-libc Linux x86-64 ELF64 multi-function recursive native-to-native
//!    compiler CLI (`slab-x64-elf64-v2`, `< 36 KiB`, `rodata = 0 B`, `read_cli_file = true`),
//!    verified byte-identical, `file`-validated, and 100% clean `objdump -d`.
//! 3. 100-iteration steady-state Arena compile latency benchmark (`p50`/`min` µs).

const std = @import("std");
const builtin = @import("builtin");
const root = @import("root.zig");
const elf64 = @import("elf64_enc.zig");
const self_src = @import("core_x64_self_src.zig");

const V2_PROOF_DIR = ".hull/x64-v2-proof";

const ElfHeaderInfo = struct {
    text_size: u64,
    ro_size: u64,
};

const DisasmStats = struct {
    total_insts: usize = 0,
    callq_count: usize = 0,
    retq_count: usize = 0,
    push_rbp_count: usize = 0,
    mov_rsp_rbp_count: usize = 0,
    movq_scale8_ld: usize = 0,
    movq_scale8_st: usize = 0,
    movzbl_idx: usize = 0,
    movb_idx: usize = 0,
    syscall_count: usize = 0,
    bad_count: usize = 0,
};

fn validateElf64Header(elf_bytes: []const u8) !ElfHeaderInfo {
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

fn parseObjdumpStats(dis_out: []const u8) DisasmStats {
    var s: DisasmStats = .{};
    var lines = std.mem.splitScalar(u8, dis_out, '\n');
    while (lines.next()) |raw| {
        const line = std.mem.trimEnd(u8, raw, "\r");
        if (std.mem.indexOf(u8, line, "<unknown>") != null or std.mem.indexOf(u8, line, "(bad)") != null) {
            s.bad_count += 1;
        }
        // Instruction lines look like: "  4000c9: 55                           \tpushq\t%rbp"
        const tab_idx = std.mem.indexOfScalar(u8, line, '\t') orelse continue;
        if (std.mem.indexOfScalar(u8, line[0..tab_idx], ':') == null) continue;
        const body = line[tab_idx + 1 ..];
        s.total_insts += 1;
        if (std.mem.startsWith(u8, body, "callq\t")) s.callq_count += 1;
        if (std.mem.eql(u8, body, "retq")) s.retq_count += 1;
        if (std.mem.eql(u8, body, "pushq\t%rbp")) s.push_rbp_count += 1;
        if (std.mem.eql(u8, body, "movq\t%rsp, %rbp")) s.mov_rsp_rbp_count += 1;
        if (std.mem.indexOf(u8, body, "movq\t(%rcx,%rax,8), %rax") != null) s.movq_scale8_ld += 1;
        if (std.mem.indexOf(u8, body, "movq\t%rax, (%rcx,%rdx,8)") != null) s.movq_scale8_st += 1;
        if (std.mem.indexOf(u8, body, "movzbl\t(%rcx,%rax), %eax") != null) s.movzbl_idx += 1;
        if (std.mem.indexOf(u8, body, "movb\t%al, (%rcx,%rdx)") != null) s.movb_idx += 1;
        if (std.mem.eql(u8, body, "syscall")) s.syscall_count += 1;
    }
    return s;
}

fn writeAndVerifyElf(gpa: std.mem.Allocator, bin_name: []const u8, elf_bytes: []const u8) !struct {
    dis_out: []u8,
    stats: DisasmStats,
} {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, V2_PROOF_DIR);
    var dir = try cwd.openDir(std.testing.io, V2_PROOF_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = bin_name, .data = elf_bytes });

    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ V2_PROOF_DIR, bin_name });
    defer gpa.free(full_path);

    const file_res = try root.runCapture(gpa, &.{ "file", full_path });
    defer gpa.free(file_res.stdout);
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

    const stats = parseObjdumpStats(dis_res.stdout);
    try std.testing.expectEqual(@as(usize, 0), stats.bad_count);
    try std.testing.expect(stats.total_insts > 0);
    return .{ .dis_out = dis_res.stdout, .stats = stats };
}

fn verifyDirectRecursiveElf(
    gpa: std.mem.Allocator,
    bin_name: []const u8,
    source: []const u8,
    expected_calls: usize,
    expected_rets: usize,
    expected_frames: usize,
) !struct { raw_bytes: usize, text_bytes: u64, stats: DisasmStats } {
    const bin_a = try root.compileCoreToX64Elf(gpa, source, .{});
    defer gpa.free(bin_a);
    const bin_b = try root.compileCoreToX64Elf(gpa, source, .{});
    defer gpa.free(bin_b);
    try std.testing.expectEqualSlices(u8, bin_a, bin_b);
    try std.testing.expect(bin_a.len < 4096);

    const hdr = try validateElf64Header(bin_a);
    try std.testing.expectEqual(@as(u64, 0), hdr.ro_size);

    const ver = try writeAndVerifyElf(gpa, bin_name, bin_a);
    defer gpa.free(ver.dis_out);

    try std.testing.expectEqual(expected_calls, ver.stats.callq_count);
    try std.testing.expectEqual(expected_rets, ver.stats.retq_count);
    try std.testing.expectEqual(expected_frames, ver.stats.push_rbp_count);
    try std.testing.expectEqual(expected_frames, ver.stats.mov_rsp_rbp_count);
    try std.testing.expectEqual(@as(usize, 2), ver.stats.syscall_count);
    try std.testing.expect(std.mem.indexOf(u8, ver.dis_out, "movq\t$0x1, %rax") != null);
    try std.testing.expect(std.mem.indexOf(u8, ver.dis_out, "movq\t$0x3c, %rax") != null);
    return .{ .raw_bytes = bin_a.len, .text_bytes = hdr.text_size, .stats = ver.stats };
}

test "M105: direct compileCoreToX64Elf multi-fn recursive fib(20), ack(3,4), sum_squares(100)" {
    const gpa = std.testing.allocator;

    const r_fib = try verifyDirectRecursiveElf(
        gpa,
        "x64_fib_20.elf",
        self_src.FIB_REC_20_SOURCE,
        5, // _start->main, _start->write_i64, main->fib, fib->fib (x2)
        3, // fib, main, write_i64
        4, // _start, fib, main, write_i64
    );
    const r_ack = try verifyDirectRecursiveElf(
        gpa,
        "x64_ack_3_4.elf",
        self_src.ACK_3_4_SOURCE,
        6, // _start->main, _start->write_i64, main->ack, ack->ack (x3)
        3, // ack, main, write_i64
        4, // _start, ack, main, write_i64
    );
    const r_sq = try verifyDirectRecursiveElf(
        gpa,
        "x64_sum_squares_100.elf",
        self_src.SUM_SQUARES_100_SOURCE,
        5, // _start->main, _start->write_i64, main->sum_squares, sum_squares->square, sum_squares->sum_squares
        4, // main, sum_squares, square, write_i64
        5, // _start, main, sum_squares, square, write_i64
    );

    std.debug.print(
        "\n[M105 Direct ELF64 1/3 x64_fib_20.elf]          raw={d} B (.text={d} B, {d} insts, {d} callq, {d} retq, {d} frames, {d} syscall, 0 bad)" ++
            "\n[M105 Direct ELF64 2/3 x64_ack_3_4.elf]         raw={d} B (.text={d} B, {d} insts, {d} callq, {d} retq, {d} frames, {d} syscall, 0 bad)" ++
            "\n[M105 Direct ELF64 3/3 x64_sum_squares_100.elf] raw={d} B (.text={d} B, {d} insts, {d} callq, {d} retq, {d} frames, {d} syscall, 0 bad)\n",
        .{
            r_fib.raw_bytes, r_fib.text_bytes, r_fib.stats.total_insts, r_fib.stats.callq_count, r_fib.stats.retq_count, r_fib.stats.push_rbp_count, r_fib.stats.syscall_count,
            r_ack.raw_bytes, r_ack.text_bytes, r_ack.stats.total_insts, r_ack.stats.callq_count, r_ack.stats.retq_count, r_ack.stats.push_rbp_count, r_ack.stats.syscall_count,
            r_sq.raw_bytes,  r_sq.text_bytes,  r_sq.stats.total_insts,  r_sq.stats.callq_count,  r_sq.stats.retq_count,  r_sq.stats.push_rbp_count,  r_sq.stats.syscall_count,
        },
    );
}

test "M105: ONE standalone zero-libc Linux x86-64 multi-fn recursive native compiler (slab-x64-elf64-v2)" {
    const gpa = std.testing.allocator;

    const cli_a = try root.compileNativeX64V2CliElf(
        gpa,
        self_src.DEFAULT_V2_CLI_IN_BUF,
        self_src.DEFAULT_V2_CLI_OUT_BUF,
    );
    defer gpa.free(cli_a);
    const cli_b = try root.compileNativeX64V2CliElf(
        gpa,
        self_src.DEFAULT_V2_CLI_IN_BUF,
        self_src.DEFAULT_V2_CLI_OUT_BUF,
    );
    defer gpa.free(cli_b);

    // Byte-identical determinism & strict < 36 KiB raw ELF64 size budget
    try std.testing.expectEqualSlices(u8, cli_a, cli_b);
    try std.testing.expect(cli_a.len < 36 * 1024);

    // Valid ELF64 headers, ZERO .rodata embedded source, ZERO libc/example leaks
    const hdr = try validateElf64Header(cli_a);
    try std.testing.expectEqual(@as(u64, 0), hdr.ro_size);
    for ([_][]const u8{ "6765", "338350", "libc.so", "ld-linux" }) |forbidden| {
        try std.testing.expect(std.mem.indexOf(u8, cli_a, forbidden) == null);
    }

    // Verify with `file` and Apple LLVM 21 `objdump -d --section=.text` (0 <unknown>, 0 (bad))
    const ver = try writeAndVerifyElf(gpa, "slab-x64-elf64-v2", cli_a);
    defer gpa.free(ver.dis_out);

    // Confirm real multi-function CALL/RET, RBP stack frames, scaled-8 SoA, byte ops, and syscalls
    try std.testing.expect(ver.stats.callq_count >= 150);
    try std.testing.expect(ver.stats.retq_count >= 45);
    try std.testing.expect(ver.stats.push_rbp_count >= 45);
    try std.testing.expect(ver.stats.mov_rsp_rbp_count >= 45);
    try std.testing.expect(ver.stats.movq_scale8_ld >= 80);
    try std.testing.expect(ver.stats.movq_scale8_st >= 30);
    try std.testing.expect(ver.stats.movzbl_idx >= 8);
    try std.testing.expect(ver.stats.movb_idx >= 15);
    try std.testing.expect(ver.stats.syscall_count >= 10);

    // Confirm Linux _start argc/argv[1] ABI and all 6 CLI syscalls
    for ([_][]const u8{
        "movq\t(%rsp), %r14", // argc
        "movq\t0x10(%rsp), %r15", // argv[1]
        "movq\t$0x10000, %rdx", // 65,536 B in_buf
        "movq\t$0x40000, %rdi", // 262,144 B out_buf
        "movq\t$0x2, %rax", // SYS_open
        "movq\t$0x0, %rax", // SYS_read
        "movq\t$0x3, %rax", // SYS_close
        "movq\t$0x9, %rax", // SYS_mmap
        "movq\t$0x1, %rax", // SYS_write
        "movq\t$0x3c, %rax", // SYS_exit
        "cmpq\t$-0xfff, %rax", // Linux -errno check
    }) |want| {
        try std.testing.expect(std.mem.indexOf(u8, ver.dis_out, want) != null);
    }

    std.debug.print(
        "\n[M105 slab-x64-elf64-v2 Standalone CLI ELF64] raw={d} B (.text={d} B, .rodata={d} B) | " ++
            "insts={d} callq={d} retq={d} frames={d} movq_ld={d} movq_st={d} movzbl={d} movb={d} syscalls={d} bad=0\n",
        .{
            cli_a.len,               hdr.text_size,          hdr.ro_size,
            ver.stats.total_insts,   ver.stats.callq_count,  ver.stats.retq_count,
            ver.stats.push_rbp_count, ver.stats.movq_scale8_ld, ver.stats.movq_scale8_st,
            ver.stats.movzbl_idx,    ver.stats.movb_idx,     ver.stats.syscall_count,
        },
    );
}

test "M105: 100-iter steady-state Arena compile latency benchmark for slab-x64-elf64-v2" {
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();

    const iters: usize = 100;
    var ns_samples: [iters]i128 = undefined;
    var last_len: usize = 0;

    for (0..iters) |si| {
        _ = arena.reset(.retain_capacity);
        const t0 = std.Io.Clock.now(.awake, std.testing.io);
        const bin = try root.compileNativeX64V2CliElf(
            arena.allocator(),
            self_src.DEFAULT_V2_CLI_IN_BUF,
            self_src.DEFAULT_V2_CLI_OUT_BUF,
        );
        ns_samples[si] = t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds;
        last_len = bin.len;
        std.mem.doNotOptimizeAway(bin.ptr);
    }

    std.mem.sort(i128, &ns_samples, {}, std.sort.asc(i128));
    const p50_us: f64 = @as(f64, @floatFromInt(ns_samples[iters / 2])) / 1000.0;
    const min_us: f64 = @as(f64, @floatFromInt(ns_samples[0])) / 1000.0;

    try std.testing.expect(last_len < 36 * 1024);
    std.debug.print(
        "\n[M105 slab-x64-elf64-v2 100-iter Arena Compile Latency] ({s}) raw={d} B | p50={d:.2} us | min={d:.2} us\n",
        .{ @tagName(builtin.mode), last_len, p50_us, min_us },
    );

    if (builtin.mode != .Debug) {
        try std.testing.expect(p50_us < 1000.0);
    }
}
