//! Live Apple Silicon ARM64 Mach-O tests for M89:
//! Cross-Architecture Zero-Dylib Apple Silicon ARM64 CLI Compiler
//! (`./slab-arm64-elf64 <file.hull>`) directly emitting statically linked,
//! zero-libc 64-bit Linux x86-64 ELF64 executables, verified LIVE on Apple M4 Max
//! via `otool -L`, `file`, and Apple LLVM 21 `objdump -d --section=.text`.

const std = @import("std");
const root = @import("root.zig");
const ep = @import("core_elf64_proof.zig");
const mp = @import("core_macho_proof.zig");
const lp = @import("core_lexer_proof.zig");

const PROOF_DIR = ".hull/arm64-elf64-proof";

fn writeFile(sub_path: []const u8, data: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, PROOF_DIR);
    var dir = try cwd.openDir(std.testing.io, PROOF_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = sub_path, .data = data });
}

fn writeAndSign(gpa: std.mem.Allocator, bin_name: []const u8, macho_bytes: []const u8) ![]u8 {
    try writeFile(bin_name, macho_bytes);
    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ PROOF_DIR, bin_name });
    defer gpa.free(full_path);

    const ch = try root.runCapture(gpa, &.{ "chmod", "+x", full_path });
    defer gpa.free(ch.stdout);
    try std.testing.expectEqual(@as(u8, 0), ch.exit_code);

    const cs = try root.runCapture(gpa, &.{ "codesign", "-f", "-s", "-", full_path });
    defer gpa.free(cs.stdout);
    try std.testing.expectEqual(@as(u8, 0), cs.exit_code);

    return std.fmt.allocPrint(gpa, "./{s}", .{full_path});
}

fn verifyZeroDylibOtool(gpa: std.mem.Allocator, rel_path: []const u8) ![]u8 {
    const otool = try root.runCapture(gpa, &.{ "otool", "-L", rel_path });
    errdefer gpa.free(otool.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool.exit_code);
    const expected_line = try std.fmt.allocPrint(gpa, "{s}:", .{rel_path});
    defer gpa.free(expected_line);
    const trimmed = std.mem.trimEnd(u8, otool.stdout, "\r\n");
    try std.testing.expectEqualStrings(expected_line, trimmed);
    try std.testing.expect(std.mem.indexOf(u8, otool.stdout, ".dylib") == null);
    try std.testing.expect(std.mem.indexOf(u8, otool.stdout, "libSystem") == null);
    return otool.stdout;
}

const ChildElfProof = struct {
    elf_bytes: []u8,
    text_bytes: u64,
    stats: ep.DisasmStats,
    file_desc: []u8,
    compile_ms: f64,
};

fn compileAndVerifyChildElf(
    gpa: std.mem.Allocator,
    compiler_exec: []const u8,
    src_name: []const u8,
    src_text: []const u8,
    child_elf_name: []const u8,
) !ChildElfProof {
    try writeFile(src_name, src_text);
    const src_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ PROOF_DIR, src_name });
    defer gpa.free(src_path);

    const t0 = std.Io.Clock.now(.awake, std.testing.io);
    const emitted = try root.runCapture(gpa, &.{ compiler_exec, src_path });
    const compile_ms: f64 = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    errdefer gpa.free(emitted.stdout);
    try std.testing.expectEqual(@as(u8, 0), emitted.exit_code);
    try std.testing.expect(emitted.stdout.len >= 350 and emitted.stdout.len <= 900);

    // 1. Structural ELF64 header, PT_LOAD, and .text section validation
    const hdr = try ep.inspectElf64(emitted.stdout);
    try std.testing.expectEqual(ep.ELFCLASS64, hdr.class);
    try std.testing.expectEqual(ep.ELFDATA2LSB, hdr.data);
    try std.testing.expectEqual(ep.EV_CURRENT, hdr.version);
    try std.testing.expectEqual(ep.ELFOSABI_NONE, hdr.osabi);
    try std.testing.expectEqual(ep.ET_EXEC, hdr.e_type);
    try std.testing.expectEqual(ep.EM_X86_64, hdr.e_machine);
    try std.testing.expectEqual(ep.ENTRY_VADDR, hdr.e_entry);
    try std.testing.expectEqual(@as(u64, 64), hdr.e_phoff);
    try std.testing.expectEqual(@as(u16, 1), hdr.e_phnum);
    try std.testing.expectEqual(@as(u16, 3), hdr.e_shnum);
    try std.testing.expectEqual(@as(u16, 2), hdr.e_shstrndx);
    try std.testing.expectEqual(ep.PT_LOAD, hdr.p_type);
    try std.testing.expectEqual(ep.PF_RX, hdr.p_flags);
    try std.testing.expectEqual(@as(u64, 0), hdr.p_offset);
    try std.testing.expectEqual(ep.VADDR_BASE, hdr.p_vaddr);
    try std.testing.expectEqual(ep.TEXT_OFFSET + hdr.text_size, hdr.p_filesz);
    try std.testing.expectEqual(hdr.p_filesz, hdr.p_memsz);
    try std.testing.expectEqual(@as(u64, 0x1000), hdr.p_align);
    try std.testing.expectEqual(ep.TEXT_OFFSET, hdr.text_offset);
    try std.testing.expectEqual(ep.ENTRY_VADDR, hdr.text_vaddr);
    try std.testing.expectEqual(ep.SHF_ALLOC_EXEC, hdr.text_flags);
    try std.testing.expect(!hdr.has_interp_or_dynamic);
    try std.testing.expect(hdr.text_size >= 100);

    // 2. Write emitted ELF64 child to disk and verify with `file`
    try writeFile(child_elf_name, emitted.stdout);
    const elf_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ PROOF_DIR, child_elf_name });
    defer gpa.free(elf_path);

    const file_res = try root.runCapture(gpa, &.{ "file", elf_path });
    errdefer gpa.free(file_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), file_res.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, file_res.stdout, "ELF 64-bit LSB executable, x86-64, version 1 (SYSV), statically linked, stripped") != null);

    // 3. Disassemble with Apple LLVM 21 `objdump -d --section=.text` AND `objdump -d`
    const dis_sec = try root.runCapture(gpa, &.{ "objdump", "-d", "--section=.text", elf_path });
    defer gpa.free(dis_sec.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis_sec.exit_code);

    const dis_all = try root.runCapture(gpa, &.{ "objdump", "-d", elf_path });
    defer gpa.free(dis_all.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis_all.exit_code);
    try std.testing.expectEqualStrings(dis_sec.stdout, dis_all.stdout);

    const stats = ep.analyzeX64Disasm(dis_sec.stdout);
    try std.testing.expectEqual(@as(usize, 0), stats.unknown_count);
    try std.testing.expectEqual(@as(usize, 0), stats.bad_count);
    try std.testing.expect(stats.decoded_insts >= 35);
    try std.testing.expectEqual(@as(usize, 2), stats.syscall_count);
    try std.testing.expect(stats.branch_count >= 4);
    try std.testing.expect(stats.has_sys_write_1);
    try std.testing.expect(stats.has_sys_exit_60);
    try std.testing.expect(stats.has_arith);
    try std.testing.expect(stats.has_cmp);

    return .{
        .elf_bytes = emitted.stdout,
        .text_bytes = hdr.text_size,
        .stats = stats,
        .file_desc = file_res.stdout,
        .compile_ms = compile_ms,
    };
}

test "M89 live Apple Silicon: zero-dylib slab-arm64-elf64 cross-compiling Linux x86-64 ELF64 executables" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    // 1. Compile ONE standalone zero-dylib ARM64 Mach-O cross-compiler deterministically
    const cli_a = try ep.compileNativeElf64CliMachO(gpa, ep.DEFAULT_CLI_IN_BUF, ep.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_a);
    const cli_b = try ep.compileNativeElf64CliMachO(gpa, ep.DEFAULT_CLI_IN_BUF, ep.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_b);
    try std.testing.expectEqualSlices(u8, cli_a, cli_b);

    try std.testing.expect(cli_a.len >= 16_400 and cli_a.len <= 32_784);
    try std.testing.expect(std.mem.indexOf(u8, cli_a, "1071") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_a, "832040") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_a, "5050") == null);
    try std.testing.expect(std.mem.indexOf(u8, cli_a, "libSystem") == null);

    const parent_hdr = try mp.inspectMachO(cli_a);
    try std.testing.expectEqual(@as(u32, 8), parent_hdr.ncmds);
    try std.testing.expectEqual(@as(u32, 0), parent_hdr.dylib_cmds);

    const exec_path = try writeAndSign(gpa, "slab-arm64-elf64", cli_a);
    defer gpa.free(exec_path);
    const parent_stat = try cwd.statFile(std.testing.io, PROOF_DIR ++ "/slab-arm64-elf64", .{});
    const parent_otool = try verifyZeroDylibOtool(gpa, PROOF_DIR ++ "/slab-arm64-elf64");
    defer gpa.free(parent_otool);

    // CLI error codes: missing arg -> exit 2, missing file -> exit 3
    const r_noarg = try root.runCapture(gpa, &.{exec_path});
    defer gpa.free(r_noarg.stdout);
    try std.testing.expectEqual(@as(u8, 2), r_noarg.exit_code);
    const r_nofile = try root.runCapture(gpa, &.{ exec_path, "/nonexistent/m89_missing.hull" });
    defer gpa.free(r_nofile.stdout);
    try std.testing.expectEqual(@as(u8, 3), r_nofile.exit_code);

    // 2. Cross-compile 3 core programs + full ALU/movabs/stack-spill edge suite LIVE on M4 Max
    const c_sum = try compileAndVerifyChildElf(gpa, exec_path, "sum_100.hull", ep.SUM_100_SOURCE, "child_sum_100.elf");
    defer gpa.free(c_sum.elf_bytes);
    defer gpa.free(c_sum.file_desc);

    const c_fib = try compileAndVerifyChildElf(gpa, exec_path, "fib_30.hull", ep.FIB_30_SOURCE, "child_fib_30.elf");
    defer gpa.free(c_fib.elf_bytes);
    defer gpa.free(c_fib.file_desc);

    const c_gcd = try compileAndVerifyChildElf(gpa, exec_path, "gcd_branch.hull", ep.GCD_BRANCH_SOURCE, "child_gcd_branch.elf");
    defer gpa.free(c_gcd.elf_bytes);
    defer gpa.free(c_gcd.file_desc);

    const c_edge = try compileAndVerifyChildElf(gpa, exec_path, "expr_edge.hull", ep.EXPR_EDGE_SOURCE, "child_expr_edge.elf");
    defer gpa.free(c_edge.elf_bytes);
    defer gpa.free(c_edge.file_desc);
    try std.testing.expect(c_edge.stats.has_movabs);
    try std.testing.expect(c_edge.stats.has_imul);
    try std.testing.expect(c_edge.stats.has_idiv);
    try std.testing.expect(c_edge.stats.has_neg);

    // 3. Forced FP/SP stack-spill parent must emit byte-for-byte identical Linux x86-64 ELF64 children
    const cli_stk = try ep.compileNativeElf64CliMachO(gpa, ep.DEFAULT_CLI_IN_BUF, ep.DEFAULT_CLI_OUT_BUF, true);
    defer gpa.free(cli_stk);
    const stk_exec = try writeAndSign(gpa, "slab-arm64-elf64-stk", cli_stk);
    defer gpa.free(stk_exec);

    const s_sum = try root.runCapture(gpa, &.{ stk_exec, PROOF_DIR ++ "/sum_100.hull" });
    defer gpa.free(s_sum.stdout);
    try std.testing.expectEqual(@as(u8, 0), s_sum.exit_code);
    try std.testing.expectEqualSlices(u8, c_sum.elf_bytes, s_sum.stdout);

    const s_fib = try root.runCapture(gpa, &.{ stk_exec, PROOF_DIR ++ "/fib_30.hull" });
    defer gpa.free(s_fib.stdout);
    try std.testing.expectEqual(@as(u8, 0), s_fib.exit_code);
    try std.testing.expectEqualSlices(u8, c_fib.elf_bytes, s_fib.stdout);

    const s_gcd = try root.runCapture(gpa, &.{ stk_exec, PROOF_DIR ++ "/gcd_branch.hull" });
    defer gpa.free(s_gcd.stdout);
    try std.testing.expectEqual(@as(u8, 0), s_gcd.exit_code);
    try std.testing.expectEqualSlices(u8, c_gcd.elf_bytes, s_gcd.stdout);

    const s_edge = try root.runCapture(gpa, &.{ stk_exec, PROOF_DIR ++ "/expr_edge.hull" });
    defer gpa.free(s_edge.stdout);
    try std.testing.expectEqual(@as(u8, 0), s_edge.exit_code);
    try std.testing.expectEqualSlices(u8, c_edge.elf_bytes, s_edge.stdout);

    std.debug.print(
        "\n[M89 Parent slab-arm64-elf64] raw={d} B | signed={d} B | __text={d} B ({d} insts) | otool -L=\"{s}\" (0 dylibs)" ++
            "\n[M89 Child 1/4 child_sum_100.elf]    size={d} B | .text={d} B | objdump={d} insts (0 unknown, 0 bad, {d} syscalls, {d} branches) | cold={d:.2} ms" ++
            "\n[M89 Child 2/4 child_fib_30.elf]     size={d} B | .text={d} B | objdump={d} insts (0 unknown, 0 bad, {d} syscalls, {d} branches) | cold={d:.2} ms" ++
            "\n[M89 Child 3/4 child_gcd_branch.elf] size={d} B | .text={d} B | objdump={d} insts (0 unknown, 0 bad, {d} syscalls, {d} branches) | cold={d:.2} ms" ++
            "\n[M89 Child 4/4 child_expr_edge.elf]  size={d} B | .text={d} B | objdump={d} insts (0 unknown, 0 bad, {d} syscalls, {d} branches, movabs+imul+idiv+neg) | cold={d:.2} ms\n",
        .{
            cli_a.len,               parent_stat.size,        parent_hdr.text_size,    parent_hdr.text_instructions,
            std.mem.trimEnd(u8, parent_otool, "\r\n"),
            c_sum.elf_bytes.len,     c_sum.text_bytes,        c_sum.stats.decoded_insts, c_sum.stats.syscall_count,  c_sum.stats.branch_count,  c_sum.compile_ms,
            c_fib.elf_bytes.len,     c_fib.text_bytes,        c_fib.stats.decoded_insts, c_fib.stats.syscall_count,  c_fib.stats.branch_count,  c_fib.compile_ms,
            c_gcd.elf_bytes.len,     c_gcd.text_bytes,        c_gcd.stats.decoded_insts, c_gcd.stats.syscall_count,  c_gcd.stats.branch_count,  c_gcd.compile_ms,
            c_edge.elf_bytes.len,    c_edge.text_bytes,       c_edge.stats.decoded_insts, c_edge.stats.syscall_count, c_edge.stats.branch_count, c_edge.compile_ms,
        },
    );
}

test "M89 live Apple Silicon: 5,000-iter CNTVCT_EL0 & 20x cold CLI fib_30 -> Linux x86-64 ELF64 benchmark" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const iters: u64 = 5_000;

    const bench_bin = try ep.compileNativeElf64BenchMachO(gpa, ep.FIB_30_SOURCE, iters, false);
    defer gpa.free(bench_bin);
    const bench_hdr = try mp.inspectMachO(bench_bin);
    const bench_out = try root.writeSignAndRun(gpa, PROOF_DIR, "slab_elf64_fib30_5k", bench_bin);
    defer gpa.free(bench_out);
    const bench = try lp.parseBenchStdout(bench_out);
    try std.testing.expect(bench.token_count >= 350 and bench.token_count <= 900);
    try std.testing.expect(bench.elapsed_ns > 0);
    const m = mp.computeSelfCompileThroughput(ep.FIB_30_SOURCE.len, @intCast(bench.token_count), iters, bench.elapsed_ns);

    const cli_bin = try ep.compileNativeElf64CliMachO(gpa, ep.DEFAULT_CLI_IN_BUF, ep.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(cli_bin);
    const exec_path = try writeAndSign(gpa, "slab-arm64-elf64", cli_bin);
    defer gpa.free(exec_path);
    try writeFile("fib_30.hull", ep.FIB_30_SOURCE);

    var cold_ns: [20]u64 = undefined;
    for (0..20) |i| {
        const t0 = std.Io.Clock.now(.awake, std.testing.io);
        const res = try root.runCapture(gpa, &.{ exec_path, PROOF_DIR ++ "/fib_30.hull" });
        cold_ns[i] = @intCast(t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds);
        defer gpa.free(res.stdout);
        try std.testing.expectEqual(@as(u8, 0), res.exit_code);
        try std.testing.expectEqual(@as(usize, @intCast(bench.token_count)), res.stdout.len);
    }
    std.mem.sort(u64, &cold_ns, {}, std.sort.asc(u64));
    var cold_sum: u64 = 0;
    for (cold_ns) |v| cold_sum += v;

    std.debug.print(
        "\n[M89 5k CNTVCT_EL0 ARM64->x86-64 ELF64] fib_30.hull ({d} B -> {d} B ELF64, bench {d} B / __text {d} B): {d:.3} ms | {d:.3} us/compile | {d:.0} binaries/s | {d:.2} MB/s out" ++
            "\n[M89 Cold CLI 20x fib_30] p50={d:.3} ms | mean={d:.3} ms | min={d:.3} ms | max={d:.3} ms\n",
        .{
            ep.FIB_30_SOURCE.len,
            bench.token_count,
            bench_bin.len,
            bench_hdr.text_size,
            @as(f64, @floatFromInt(bench.elapsed_ns)) / 1_000_000.0,
            m.us_per_compile,
            m.compiles_per_sec,
            m.out_mb_per_sec,
            @as(f64, @floatFromInt(cold_ns[10])) / 1_000_000.0,
            (@as(f64, @floatFromInt(cold_sum)) / 20.0) / 1_000_000.0,
            @as(f64, @floatFromInt(cold_ns[0])) / 1_000_000.0,
            @as(f64, @floatFromInt(cold_ns[19])) / 1_000_000.0,
        },
    );
}
