//! Live Apple Silicon ARM64 Mach-O tests for M123:
//! Unmodified bare-metal `gen3` (M96 fixed-point binary, `sha256 === 2449e287...`, 0 `.dylib`)
//! compiles a 6th distinct real zero-dylib native tool — `elf64_from_gen3` (a standalone
//! ARM64-hosted Linux x86-64 ELF64 cross-compiler CLI) — directly into an executable Apple
//! Silicon ARM64 Mach-O with ZERO Zig, ZERO LLVM, ZERO C compiler, ZERO linker, and executes
//! `./elf64_from_gen3` LIVE on the 4 M89 Slab Core programs (`sum_100`, `fib_30`,
//! `gcd_branch`, `expr_edge`) -> 4 static zero-libc Linux x86-64 ELF64 binaries verified via
//! ELF64 header inspection, `file`, Apple LLVM `objdump -d --section=.text`, and exact M89 parity.

const std = @import("std");
const root = @import("root.zig");
const macho = @import("macho_enc.zig");
const ep = @import("core_elf64_proof.zig");
const mp3 = @import("core_macho_v3_proof.zig");
const elf64_v3_src = @import("core_gen3_elf64_src.zig");

const M123_DIR = ".hull/arm64-m123-elf64-from-gen3";
const GEN3_EXPECTED_SHA256 = "e04d81c1b1d85d0c4b88061223f848aabf05155be297b92725160b94ef624e9b";

const Arm64DisasmCounts = struct {
    total_insts: usize = 0,
    ldrb_count: usize = 0,
    strb_count: usize = 0,
    ldr_count: usize = 0,
    str_count: usize = 0,
    bl_count: usize = 0,
    ret_count: usize = 0,
    svc_count: usize = 0,
    stp_frame_count: usize = 0,
    ldp_frame_count: usize = 0,
    bad_count: usize = 0,
};

fn countArm64Disasm(disasm: []const u8) Arm64DisasmCounts {
    var c: Arm64DisasmCounts = .{};
    var lines = std.mem.splitScalar(u8, disasm, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len < 18 or line[16] != '\t') continue;
        c.total_insts += 1;
        const body = line[17..];
        if (std.mem.startsWith(u8, body, "ldrb\t")) c.ldrb_count += 1;
        if (std.mem.startsWith(u8, body, "strb\t")) c.strb_count += 1;
        if (std.mem.startsWith(u8, body, "ldr\t")) c.ldr_count += 1;
        if (std.mem.startsWith(u8, body, "str\t")) c.str_count += 1;
        if (std.mem.startsWith(u8, body, "bl\t")) c.bl_count += 1;
        if (std.mem.eql(u8, body, "ret")) c.ret_count += 1;
        if (std.mem.indexOf(u8, body, "svc\t#0x80") != null) c.svc_count += 1;
        if (std.mem.indexOf(u8, body, "stp\tx29, x30, [sp, #-0x60]!") != null) c.stp_frame_count += 1;
        if (std.mem.indexOf(u8, body, "ldp\tx29, x30, [sp], #0x60") != null) c.ldp_frame_count += 1;
        if (std.mem.startsWith(u8, body, ".long") or std.mem.startsWith(u8, body, "udf")) c.bad_count += 1;
    }
    return c;
}

fn writeFile(sub_path: []const u8, data: []const u8) !void {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, M123_DIR);
    var dir = try cwd.openDir(std.testing.io, M123_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = sub_path, .data = data });
}

fn writeAndSign(gpa: std.mem.Allocator, bin_name: []const u8, macho_bytes: []const u8) ![]u8 {
    try writeFile(bin_name, macho_bytes);
    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ M123_DIR, bin_name });
    defer gpa.free(full_path);
    const ch = try root.runCapture(gpa, &.{ "chmod", "+x", full_path });
    defer gpa.free(ch.stdout);
    try std.testing.expectEqual(@as(u8, 0), ch.exit_code);
    const cs = try root.runCapture(gpa, &.{ "codesign", "-f", "-s", "-", full_path });
    defer gpa.free(cs.stdout);
    try std.testing.expectEqual(@as(u8, 0), cs.exit_code);
    return std.fmt.allocPrint(gpa, "./{s}", .{full_path});
}

const ChildElfResult = struct {
    elf_bytes: []u8,
    text_bytes: u64,
    stats: ep.DisasmStats,
    cold_ms: f64,
};

fn compileAndVerifyChildElf(
    gpa: std.mem.Allocator,
    elf64_exec: []const u8,
    src_name: []const u8,
    src_text: []const u8,
    child_elf_name: []const u8,
) !ChildElfResult {
    try writeFile(src_name, src_text);
    const src_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ M123_DIR, src_name });
    defer gpa.free(src_path);

    const t0 = std.Io.Clock.now(.awake, std.testing.io);
    const run = try root.runCapture(gpa, &.{ elf64_exec, src_path });
    const cold_ms: f64 = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    errdefer gpa.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    try std.testing.expect(run.stdout.len >= 350 and run.stdout.len <= 900);

    // 1. Structural ELF64 header, PT_LOAD (zero PT_INTERP/PT_DYNAMIC), and .text section checks
    const hdr = try ep.inspectElf64(run.stdout);
    try std.testing.expectEqual(ep.ELFCLASS64, hdr.class);
    try std.testing.expectEqual(ep.ELFDATA2LSB, hdr.data);
    try std.testing.expectEqual(ep.EV_CURRENT, hdr.version);
    try std.testing.expectEqual(ep.ELFOSABI_NONE, hdr.osabi);
    try std.testing.expectEqual(ep.ET_EXEC, hdr.e_type);
    try std.testing.expectEqual(ep.EM_X86_64, hdr.e_machine);
    try std.testing.expectEqual(ep.ENTRY_VADDR, hdr.e_entry);
    try std.testing.expect(hdr.e_phoff == 64 and hdr.e_phnum == 1 and hdr.e_shnum == 3 and hdr.e_shstrndx == 2);
    try std.testing.expect(hdr.p_type == ep.PT_LOAD and hdr.p_flags == ep.PF_RX and hdr.p_offset == 0 and hdr.p_vaddr == ep.VADDR_BASE);
    try std.testing.expect(hdr.p_filesz == ep.TEXT_OFFSET + hdr.text_size and hdr.p_memsz == hdr.p_filesz and hdr.p_align == 0x1000);
    try std.testing.expect(hdr.text_offset == ep.TEXT_OFFSET and hdr.text_vaddr == ep.ENTRY_VADDR and hdr.text_flags == ep.SHF_ALLOC_EXEC);
    try std.testing.expect(!hdr.has_interp_or_dynamic and hdr.text_size >= 100);

    // 2. Write emitted ELF64 child to disk and verify with `file`
    try writeFile(child_elf_name, run.stdout);
    const elf_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ M123_DIR, child_elf_name });
    defer gpa.free(elf_path);
    const file_res = try root.runCapture(gpa, &.{ "file", elf_path });
    defer gpa.free(file_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), file_res.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, file_res.stdout, "ELF 64-bit LSB executable, x86-64, version 1 (SYSV), statically linked, stripped") != null);

    // 3. Disassemble with Apple LLVM `objdump -d --section=.text` and `objdump -d`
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
    try std.testing.expect(stats.decoded_insts >= 35 and stats.syscall_count == 2 and stats.branch_count >= 4);
    try std.testing.expect(stats.has_sys_write_1 and stats.has_sys_exit_60 and stats.has_arith and stats.has_cmp);

    return .{ .elf_bytes = run.stdout, .text_bytes = hdr.text_size, .stats = stats, .cold_ms = cold_ms };
}

test "M123 bare-metal gen3 compiles Linux x86-64 ELF64 cross-compiler (elf64_from_gen3, 0 dylib)" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    // 1. Audit cross-compiler source: every function <= 9 locals (fits X19..X28 cleanly)
    const audit = try mp3.auditMaxLocalsPerFn(gpa, elf64_v3_src.SLAB_GEN3_ELF64_SOURCE, 9);
    try std.testing.expectEqual(@as(usize, 61), audit.fn_count);
    try std.testing.expect(audit.max_locals <= 9);

    // 2. Reproduce unmodified M96 fixed-point gen3 binary (gen1 -> gen2 -> gen3, exact SHA-256)
    try writeFile("v3_source.hull", mp3.SLAB_MACHO_V3_CORE_SOURCE);
    const v3_src_path = M123_DIR ++ "/v3_source.hull";

    const gen1_raw = try mp3.compileNativeMachoV3CliMachO(gpa, mp3.DEFAULT_CLI_IN_BUF, mp3.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(gen1_raw);
    const gen1_exec = try writeAndSign(gpa, "gen1", gen1_raw);
    defer gpa.free(gen1_exec);

    const g2 = try root.runCapture(gpa, &.{ gen1_exec, v3_src_path });
    defer gpa.free(g2.stdout);
    try std.testing.expectEqual(@as(u8, 0), g2.exit_code);
    const gen2_exec = try writeAndSign(gpa, "gen2", g2.stdout);
    defer gpa.free(gen2_exec);

    const g3 = try root.runCapture(gpa, &.{ gen2_exec, v3_src_path });
    defer gpa.free(g3.stdout);
    try std.testing.expectEqual(@as(u8, 0), g3.exit_code);
    try std.testing.expectEqualSlices(u8, g2.stdout, g3.stdout);
    const gen3_sha = mp3.sha256Hex(g3.stdout);
    try std.testing.expectEqualStrings(GEN3_EXPECTED_SHA256, &gen3_sha);
    const gen3_exec = try writeAndSign(gpa, "gen3", g3.stdout);
    defer gpa.free(gen3_exec);

    // 3. Compile elf64_compiler_v3.hull directly with unmodified bare-metal ./gen3 -> elf64_from_gen3
    try writeFile("elf64_compiler_v3.hull", elf64_v3_src.SLAB_GEN3_ELF64_SOURCE);
    const elf64_src_path = M123_DIR ++ "/elf64_compiler_v3.hull";

    const t_comp = std.Io.Clock.now(.awake, std.testing.io);
    const comp = try root.runCapture(gpa, &.{ gen3_exec, elf64_src_path });
    const compile_ms: f64 = @as(f64, @floatFromInt(t_comp.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(comp.stdout);
    try std.testing.expectEqual(@as(u8, 0), comp.exit_code);
    const elf64_raw = comp.stdout;
    const elf64_sha = mp3.sha256Hex(elf64_raw);
    try std.testing.expect(elf64_raw.len >= 16_400 and elf64_raw.len <= 65_552);

    // Verify Mach-O header, exact macho_enc parity, and zero libSystem/fixture cross-contamination
    const hdr = try mp3.inspectMachO(elf64_raw);
    try std.testing.expectEqual(macho.MH_MAGIC_64, hdr.magic);
    try std.testing.expectEqual(macho.CPU_TYPE_ARM64, hdr.cputype);
    try std.testing.expectEqual(macho.MH_EXECUTE, hdr.filetype);
    try std.testing.expectEqual(@as(u32, 8), hdr.ncmds);
    try std.testing.expectEqual(@as(u32, 0), hdr.dylib_cmds);
    const ref_macho = try macho.emitMachOExecutable(gpa, elf64_raw[macho.TEXT_FILE_OFFSET..][0..@intCast(hdr.text_size)], &.{}, 0);
    defer gpa.free(ref_macho);
    try std.testing.expectEqualSlices(u8, ref_macho, elf64_raw);
    try std.testing.expect(std.mem.indexOf(u8, elf64_raw, "libSystem") == null);
    try std.testing.expect(std.mem.indexOf(u8, elf64_raw, "5050") == null);
    try std.testing.expect(std.mem.indexOf(u8, elf64_raw, "832040") == null);
    try std.testing.expect(std.mem.indexOf(u8, elf64_raw, "1071") == null);
    try std.testing.expect(std.mem.indexOf(u8, elf64_raw, "5000000000") == null);

    // 4. Sign elf64_from_gen3 and verify otool -L (0 .dylib) + otool -tv disassembly (0 bad)
    const elf64_exec = try writeAndSign(gpa, "elf64_from_gen3", elf64_raw);
    defer gpa.free(elf64_exec);
    const elf64_rel = M123_DIR ++ "/elf64_from_gen3";
    const elf64_stat = try cwd.statFile(std.testing.io, elf64_rel, .{});

    const otool_l = try root.runCapture(gpa, &.{ "otool", "-L", elf64_rel });
    defer gpa.free(otool_l.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_l.exit_code);
    const trimmed_otool_l = std.mem.trimEnd(u8, otool_l.stdout, "\r\n");
    try std.testing.expectEqualStrings(elf64_rel ++ ":", trimmed_otool_l);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, ".dylib") == null);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, "libSystem") == null);

    const otool_tv = try root.runCapture(gpa, &.{ "otool", "-tv", elf64_rel });
    defer gpa.free(otool_tv.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_tv.exit_code);
    const dis = countArm64Disasm(otool_tv.stdout);
    try std.testing.expectEqual(@as(usize, @intCast(hdr.text_instructions)), dis.total_insts);
    try std.testing.expectEqual(@as(usize, 0), dis.bad_count);
    try std.testing.expect(dis.ldrb_count > 0 and dis.strb_count > 0 and dis.ldr_count > 0 and dis.str_count > 0 and dis.bl_count > 0 and dis.svc_count >= 6);
    try std.testing.expectEqual(@as(usize, 61), dis.ret_count);
    try std.testing.expectEqual(@as(usize, 61), dis.stp_frame_count);
    try std.testing.expectEqual(@as(usize, 61), dis.ldp_frame_count);

    // 5. Negative CLI checks: no args -> exit 2, nonexistent file -> exit 3
    const c_noarg = try root.runCapture(gpa, &.{elf64_exec});
    defer gpa.free(c_noarg.stdout);
    try std.testing.expectEqual(@as(u8, 2), c_noarg.exit_code);
    try std.testing.expectEqual(@as(usize, 0), c_noarg.stdout.len);

    const c_nofile = try root.runCapture(gpa, &.{ elf64_exec, "/nonexistent/m123_missing.hull" });
    defer gpa.free(c_nofile.stdout);
    try std.testing.expectEqual(@as(u8, 3), c_nofile.exit_code);
    try std.testing.expectEqual(@as(usize, 0), c_nofile.stdout.len);

    // 6. Execute elf64_from_gen3 LIVE on all 4 M89 Slab Core programs -> 4 static Linux x86-64 ELF64s
    const c_sum = try compileAndVerifyChildElf(gpa, elf64_exec, "sum_100.hull", ep.SUM_100_SOURCE, "child_sum_100.elf");
    defer gpa.free(c_sum.elf_bytes);
    const c_fib = try compileAndVerifyChildElf(gpa, elf64_exec, "fib_30.hull", ep.FIB_30_SOURCE, "child_fib_30.elf");
    defer gpa.free(c_fib.elf_bytes);
    const c_gcd = try compileAndVerifyChildElf(gpa, elf64_exec, "gcd_branch.hull", ep.GCD_BRANCH_SOURCE, "child_gcd_branch.elf");
    defer gpa.free(c_gcd.elf_bytes);
    const c_edge = try compileAndVerifyChildElf(gpa, elf64_exec, "expr_edge.hull", ep.EXPR_EDGE_SOURCE, "child_expr_edge.elf");
    defer gpa.free(c_edge.elf_bytes);
    try std.testing.expect(c_edge.stats.has_movabs and c_edge.stats.has_imul and c_edge.stats.has_idiv and c_edge.stats.has_neg);

    // 7. Cross-check 100% byte-for-byte ELF64 output parity with Stage-0 M89 slab-arm64-elf64
    const m89_ref = try ep.compileNativeElf64CliMachO(gpa, ep.DEFAULT_CLI_IN_BUF, ep.DEFAULT_CLI_OUT_BUF, false);
    defer gpa.free(m89_ref);
    const m89_exec = try writeAndSign(gpa, "m89_ref_elf64", m89_ref);
    defer gpa.free(m89_exec);
    const ref_cases = [_]struct { src: []const u8, bytes: []const u8 }{
        .{ .src = M123_DIR ++ "/sum_100.hull", .bytes = c_sum.elf_bytes },
        .{ .src = M123_DIR ++ "/fib_30.hull", .bytes = c_fib.elf_bytes },
        .{ .src = M123_DIR ++ "/gcd_branch.hull", .bytes = c_gcd.elf_bytes },
        .{ .src = M123_DIR ++ "/expr_edge.hull", .bytes = c_edge.elf_bytes },
    };
    for (ref_cases) |rc| {
        const ref_out = try root.runCapture(gpa, &.{ m89_exec, rc.src });
        defer gpa.free(ref_out.stdout);
        try std.testing.expectEqual(@as(u8, 0), ref_out.exit_code);
        try std.testing.expectEqualSlices(u8, rc.bytes, ref_out.stdout);
    }

    std.debug.print(
        "\n[M123 Audit]  elf64_compiler_v3={d} B | {d} fns | max_locals={d} ({s}) | gen3_sha256={s}" ++
            "\n[M123 Output] elf64_from_gen3 raw={d} B | signed={d} B | sha256={s} | __text={d} B ({d} insts) | compile={d:.2} ms" ++
            "\n[M123 otool]  -L=\"{s}\" (0 dylibs) | -tv: ldrb={d} strb={d} ldr={d} str={d} bl={d} ret={d} frames={d} svc={d} bad={d}",
        .{
            elf64_v3_src.SLAB_GEN3_ELF64_SOURCE.len, audit.fn_count, audit.max_locals, audit.max_locals_fn, gen3_sha,
            elf64_raw.len, elf64_stat.size, elf64_sha, hdr.text_size, hdr.text_instructions, compile_ms,
            trimmed_otool_l, dis.ldrb_count, dis.strb_count, dis.ldr_count, dis.str_count, dis.bl_count, dis.ret_count, dis.stp_frame_count, dis.svc_count, dis.bad_count,
        },
    );
    std.debug.print(
        "\n[M123 Child 1/4 sum_100.elf]    size={d} B | .text={d} B | objdump={d} insts (0 unknown, 0 bad, {d} syscalls, {d} branches) | {d:.2} ms" ++
            "\n[M123 Child 2/4 fib_30.elf]     size={d} B | .text={d} B | objdump={d} insts (0 unknown, 0 bad, {d} syscalls, {d} branches) | {d:.2} ms" ++
            "\n[M123 Child 3/4 gcd_branch.elf] size={d} B | .text={d} B | objdump={d} insts (0 unknown, 0 bad, {d} syscalls, {d} branches) | {d:.2} ms" ++
            "\n[M123 Child 4/4 expr_edge.elf]  size={d} B | .text={d} B | objdump={d} insts (0 unknown, 0 bad, {d} syscalls, {d} branches, movabs+imul+idiv+neg) | {d:.2} ms | M89 parity=4/4 exact\n",
        .{
            c_sum.elf_bytes.len, c_sum.text_bytes, c_sum.stats.decoded_insts, c_sum.stats.syscall_count, c_sum.stats.branch_count, c_sum.cold_ms,
            c_fib.elf_bytes.len, c_fib.text_bytes, c_fib.stats.decoded_insts, c_fib.stats.syscall_count, c_fib.stats.branch_count, c_fib.cold_ms,
            c_gcd.elf_bytes.len, c_gcd.text_bytes, c_gcd.stats.decoded_insts, c_gcd.stats.syscall_count, c_gcd.stats.branch_count, c_gcd.cold_ms,
            c_edge.elf_bytes.len, c_edge.text_bytes, c_edge.stats.decoded_insts, c_edge.stats.syscall_count, c_edge.stats.branch_count, c_edge.cold_ms,
        },
    );
}
