//! Pure Layer 1 `hull-emit-x64` direct Linux x86-64 (AMD64) static ELF64 backend.
//! Emits real x86-64 machine instructions AND spec-valid 64-bit Linux ELF64 executables
//! directly from Slab IR — ZERO LLVM, ZERO clang, ZERO external linker, ZERO `slab_sys`.

const std = @import("std");
const slab_syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");

pub const x64_enc = @import("x64_enc.zig");
pub const elf64_enc = @import("elf64_enc.zig");
pub const lower_ir = @import("lower_ir.zig");
pub const x64_sse = @import("x64_sse.zig");
pub const core_x64 = @import("core_x64.zig");
pub const core_x64_runtime = @import("core_x64_runtime.zig");
pub const core_x64_proofs = @import("core_x64_proofs.zig");
pub const core_e2e_src = @import("core_e2e_src.zig");
pub const core_e2e_emit_src = @import("core_e2e_emit_src.zig");
pub const core_x64_self_enc_src = @import("core_x64_self_enc_src.zig");
pub const core_x64_self_lex_src = @import("core_x64_self_lex_src.zig");
pub const core_x64_self_src = @import("core_x64_self_src.zig");

pub const EmitOptions = lower_ir.EmitOptions;
pub const SseKernelOptions = x64_sse.SseKernelOptions;
pub const CoreCall = core_x64.CoreCall;
pub const CoreEmitOptions = core_x64.CoreEmitOptions;

pub fn emitX64SseKernelsElf(gpa: std.mem.Allocator, opts: SseKernelOptions) x64_sse.EmitError![]u8 {
    return x64_sse.emitX64SseKernelsElf(gpa, opts);
}

pub fn compileCoreToX64Elf(gpa: std.mem.Allocator, source: []const u8, opts: CoreEmitOptions) core_x64.CompileError![]u8 {
    return core_x64.compileCoreToX64Elf(gpa, source, opts);
}

pub fn compileNativeLexerX64Elf(gpa: std.mem.Allocator, source_to_lex: []const u8) core_x64.CompileError![]u8 {
    return core_x64_proofs.compileNativeLexerX64Elf(gpa, source_to_lex);
}

pub fn compileNativeFmtX64Elf(
    gpa: std.mem.Allocator,
    source_to_fmt: []const u8,
    out_buf_size: usize,
    print_out_buf: bool,
) core_x64.CompileError![]u8 {
    return core_x64_proofs.compileNativeFmtX64Elf(gpa, source_to_fmt, out_buf_size, print_out_buf);
}

pub fn compileNativeCliX64Elf(
    gpa: std.mem.Allocator,
    in_buf_size: usize,
    out_buf_size: usize,
) core_x64.CompileError![]u8 {
    return core_x64_proofs.compileNativeCliX64Elf(gpa, in_buf_size, out_buf_size);
}

pub fn compileNativeX64V2CliElf(
    gpa: std.mem.Allocator,
    in_buf_size: usize,
    out_buf_size: usize,
) core_x64.CompileError![]u8 {
    return core_x64_self_src.compileNativeX64V2CliElf(gpa, in_buf_size, out_buf_size);
}

/// Compiles `ir` directly into a standalone Linux x86-64 static ELF64 executable binary.
/// Caller owns the returned bytes and must free with `gpa.free`.
pub fn emitX64Elf64(gpa: std.mem.Allocator, ir: *const slab_ir.IrModule) lower_ir.LowerError![]u8 {
    return lower_ir.lowerIrToX64Elf64(gpa, ir, .{});
}

/// Compiles `ir` directly into a Linux x86-64 static ELF64 executable with custom options.
/// Caller owns the returned bytes and must free with `gpa.free`.
pub fn emitX64Elf64WithOptions(
    gpa: std.mem.Allocator,
    ir: *const slab_ir.IrModule,
    opts: EmitOptions,
) lower_ir.LowerError![]u8 {
    return lower_ir.lowerIrToX64Elf64(gpa, ir, opts);
}

// --- Test Helpers ---

pub fn runCapture(gpa: std.mem.Allocator, argv: []const []const u8) !struct { exit_code: u8, stdout: []u8 } {
    var child = try std.process.spawn(std.testing.io, .{
        .argv = argv,
        .stdin = .ignore,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    errdefer child.kill(std.testing.io);

    var out_list: std.ArrayList(u8) = .empty;
    errdefer out_list.deinit(gpa);
    if (child.stdout) |*sf| {
        var rbuf: [1024]u8 = undefined;
        var r = sf.reader(std.testing.io, &rbuf);
        var chunk: [512]u8 = undefined;
        while (true) {
            const n = r.interface.readSliceShort(&chunk) catch 0;
            if (n == 0) break;
            try out_list.appendSlice(gpa, chunk[0..n]);
        }
    }

    var err_buf: [2048]u8 = undefined;
    var err_len: usize = 0;
    if (child.stderr) |*ef| {
        var rbuf: [1024]u8 = undefined;
        var r = ef.reader(std.testing.io, &rbuf);
        err_len = r.interface.readSliceShort(&err_buf) catch 0;
    }

    const term = try child.wait(std.testing.io);
    const code: u8 = switch (term) {
        .exited => |c| c,
        else => return error.ProcessTerminatedAbnormally,
    };
    if (code != 0) std.debug.print("cmd exit={d} ({s}): {s}\n", .{ code, argv[0], err_buf[0..err_len] });
    return .{ .exit_code = code, .stdout = try out_list.toOwnedSlice(gpa) };
}

// --- Unit & Disassembly Verification Tests ---

test "x64_enc exact REX/ModRM/SIB/SYSCALL/LEA-RIP opcode byte sequences" {
    const gpa = std.testing.allocator;
    var a = x64_enc.Assembler.init(gpa);
    defer a.deinit();

    // MOV r64, imm64: movabs $0x0102030405060708, %r12 -> 49 BC 08 07 06 05 04 03 02 01
    try a.movImm64(.r12, 0x0102_0304_0506_0708);
    try std.testing.expectEqualSlices(u8, &.{ 0x49, 0xBC, 0x08, 0x07, 0x06, 0x05, 0x04, 0x03, 0x02, 0x01 }, a.code.items);

    // MOV r64, imm32: movq $60, %rax -> 48 C7 C0 3C 00 00 00
    a.code.clearRetainingCapacity();
    try a.movImm32(.rax, 60);
    try std.testing.expectEqualSlices(u8, &.{ 0x48, 0xC7, 0xC0, 0x3C, 0x00, 0x00, 0x00 }, a.code.items);

    // MOV r64, r64: movq %r15, %rdi -> 4C 89 FF ; XOR r32, r32: xorl %edi, %edi -> 31 FF ; xorl %r8d, %r8d -> 45 31 C0
    a.code.clearRetainingCapacity();
    try a.movReg(.rdi, .r15);
    try a.xorReg32(.rdi, .rdi);
    try a.xorReg32(.r8, .r8);
    try std.testing.expectEqualSlices(u8, &.{ 0x4C, 0x89, 0xFF, 0x31, 0xFF, 0x45, 0x31, 0xC0 }, a.code.items);

    // ADD/SUB/CMP/IMUL/DIV/INC/DEC
    a.code.clearRetainingCapacity();
    try a.addReg(.rax, .rcx); // 48 01 C8
    try a.subReg(.rax, .rdx); // 48 29 D0
    try a.cmpReg(.rcx, .rdi); // 48 39 F9
    try a.imulReg(.rax, .rdx); // 48 0F AF C2
    try a.divReg(.r9); // 49 F7 F1
    try a.incReg(.r14); // 49 FF C6
    try a.decReg(.rsi); // 48 FF CE
    try std.testing.expectEqualSlices(u8, &.{
        0x48, 0x01, 0xC8, 0x48, 0x29, 0xD0, 0x48, 0x39, 0xF9,
        0x48, 0x0F, 0xAF, 0xC2, 0x49, 0xF7, 0xF1, 0x49, 0xFF, 0xC6, 0x48, 0xFF, 0xCE,
    }, a.code.items);

    // Memory SIB & disp8: movzbl (%r15,%r14), %esi -> 43 0F B6 34 37 ; movzbl (%rbp,%rax), %eax -> 0F B6 44 05 00
    a.code.clearRetainingCapacity();
    try a.movzxByteIdx(.rsi, .r15, .r14);
    try a.movzxByteIdx(.rax, .rbp, .rax);
    try std.testing.expectEqualSlices(u8, &.{ 0x43, 0x0F, 0xB6, 0x34, 0x37, 0x0F, 0xB6, 0x44, 0x05, 0x00 }, a.code.items);

    // MOV byte [base+disp8], r8 & MOV r64/[base+disp8] (including RSP SIB & RBP disp8)
    a.code.clearRetainingCapacity();
    try a.movStoreByteDisp8(.rsi, 0, .rdx); // 88 16
    try a.movStoreByteDisp8(.rsp, 4, .rsi); // 40 88 74 24 04
    try a.movLoadDisp8(.rax, .rbp, -8); // 48 8B 45 F8
    try a.movStoreDisp8(.rsp, 8, .r15); // 4C 89 7C 24 08
    try std.testing.expectEqualSlices(u8, &.{
        0x88, 0x16, 0x40, 0x88, 0x74, 0x24, 0x04,
        0x48, 0x8B, 0x45, 0xF8, 0x4C, 0x89, 0x7C, 0x24, 0x08,
    }, a.code.items);

    // LEA r64, [rip + disp32] + PUSH/POP + SYSCALL + RET
    a.code.clearRetainingCapacity();
    try a.leaRipDisp32(.r12, 0x100); // 4C 8D 25 00 01 00 00
    try a.pushReg(.rbp); // 55
    try a.pushReg(.r12); // 41 54
    try a.popReg(.r12); // 41 5C
    try a.popReg(.rbp); // 5D
    try a.syscall(); // 0F 05
    try a.ret(); // C3
    try std.testing.expectEqualSlices(u8, &.{
        0x4C, 0x8D, 0x25, 0x00, 0x01, 0x00, 0x00,
        0x55, 0x41, 0x54, 0x41, 0x5C, 0x5D, 0x0F, 0x05, 0xC3,
    }, a.code.items);

    // Reject RSP as SIB index register
    try std.testing.expectError(error.InvalidIndexRegister, a.movzxByteIdx(.rax, .rdi, .rsp));
}

test "x64_enc forward & backward JMP/JNE/CALL rel32 label patching and unbound label check" {
    const gpa = std.testing.allocator;
    var a = x64_enc.Assembler.init(gpa);
    defer a.deinit();

    const l_loop = try a.newLabel();
    const l_done = try a.newLabel();
    const l_fn = try a.newLabel();

    try a.call(l_fn); // off 0 (len 5, next_ip=5) -> target l_fn
    try a.jmp(l_done); // off 5 (len 5, next_ip=10) -> target l_done
    a.bind(l_loop); // off 10
    try a.decReg(.rax); // off 10 (len 3)
    try a.jne(l_loop); // off 13 (len 6, next_ip=19) -> target 10 (delta = -9)
    a.bind(l_done); // off 19
    try a.ret(); // off 19 (len 1)
    a.bind(l_fn); // off 20
    try a.ret(); // off 20

    try a.patchBranches();
    try std.testing.expectEqual(@as(i32, 15), std.mem.readInt(i32, a.code.items[1..5], .little)); // 20 - 5
    try std.testing.expectEqual(@as(i32, 9), std.mem.readInt(i32, a.code.items[6..10], .little)); // 19 - 10
    try std.testing.expectEqual(@as(i32, -9), std.mem.readInt(i32, a.code.items[15..19], .little)); // 10 - 19

    const l_missing = try a.newLabel();
    try a.je(l_missing);
    try std.testing.expectError(error.UnboundLabel, a.patchBranches());
}

test "elf64_enc emits deterministic < 5 KB Linux x86-64 static ELF64 header, phdrs, and shdrs" {
    const gpa = std.testing.allocator;
    const code = [_]u8{ 0x48, 0xC7, 0xC0, 0x3C, 0x00, 0x00, 0x00, 0x31, 0xFF, 0x0F, 0x05 };

    const bin_a = try elf64_enc.emitElf64Executable(gpa, &code, "hello\n", 0);
    defer gpa.free(bin_a);
    const bin_b = try elf64_enc.emitElf64Executable(gpa, &code, "hello\n", 0);
    defer gpa.free(bin_b);

    try std.testing.expectEqualSlices(u8, bin_a, bin_b);
    try std.testing.expect(bin_a.len < 5120);

    // Validate Elf64_Ehdr
    try std.testing.expectEqualSlices(u8, "\x7fELF", bin_a[0..4]);
    try std.testing.expectEqual(elf64_enc.ELFCLASS64, bin_a[4]);
    try std.testing.expectEqual(elf64_enc.ELFDATA2LSB, bin_a[5]);
    try std.testing.expectEqual(elf64_enc.ET_EXEC, std.mem.readInt(u16, bin_a[16..18], .little));
    try std.testing.expectEqual(elf64_enc.EM_X86_64, std.mem.readInt(u16, bin_a[18..20], .little));
    try std.testing.expectEqual(elf64_enc.VADDR_BASE + elf64_enc.TEXT_FILE_OFFSET, std.mem.readInt(u64, bin_a[24..32], .little));
    try std.testing.expectEqual(@as(u64, 64), std.mem.readInt(u64, bin_a[32..40], .little)); // e_phoff
    try std.testing.expectEqual(@as(u16, 2), std.mem.readInt(u16, bin_a[56..58], .little)); // e_phnum
    try std.testing.expectEqual(@as(u16, 4), std.mem.readInt(u16, bin_a[60..62], .little)); // e_shnum

    // Validate 2x PT_LOAD phdrs: PF_R|PF_X and PF_R, page congruence p_vaddr % 4096 == p_offset % 4096
    try std.testing.expectEqual(elf64_enc.PT_LOAD, std.mem.readInt(u32, bin_a[64..68], .little));
    try std.testing.expectEqual(elf64_enc.PF_RX, std.mem.readInt(u32, bin_a[68..72], .little));
    try std.testing.expectEqual(elf64_enc.PT_LOAD, std.mem.readInt(u32, bin_a[120..124], .little));
    try std.testing.expectEqual(elf64_enc.PF_R, std.mem.readInt(u32, bin_a[124..128], .little));
    const ro_off = std.mem.readInt(u64, bin_a[128..136], .little);
    const ro_vaddr = std.mem.readInt(u64, bin_a[136..144], .little);
    try std.testing.expectEqual(ro_off % elf64_enc.PAGE_SIZE, ro_vaddr % elf64_enc.PAGE_SIZE);

    try std.testing.expectError(error.EmptyCodeSection, elf64_enc.emitElf64Executable(gpa, &.{}, &.{}, 0));
    try std.testing.expectError(error.InvalidEntryOffset, elf64_enc.emitElf64Executable(gpa, &code, &.{}, 99));
}

test "lower_ir emits valid < 5 KB Linux x86-64 ELF64 verified by objdump -d and file" {
    const gpa = std.testing.allocator;
    const src =
        \\machine JobFlow {
        \\  initial: Pending
        \\  state Pending { on START -> Running, on CANCEL -> Cancelled }
        \\  state Running { on FINISH -> Done, on CANCEL -> Cancelled }
        \\  @terminal state Done {}
        \\  terminal state Cancelled {}
        \\}
    ;

    var unit = try slab_syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var ir = try slab_ir.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    const t0 = std.Io.Clock.now(.awake, std.testing.io);
    const elf_bytes = try emitX64Elf64(gpa, &ir);
    const compile_ns = t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds;
    defer gpa.free(elf_bytes);

    try std.testing.expect(elf_bytes.len < 5120);
    std.debug.print(
        "\n[hull-emit-x64] emitted {d} bytes ELF64 in {d} us ({d} ns)\n",
        .{ elf_bytes.len, @divTrunc(compile_ns, 1000), compile_ns },
    );

    const dir_rel = ".hull/x64-proof";
    const bin_name = "slab_jobflow_x64_elf";
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, dir_rel);
    var dir = try cwd.openDir(std.testing.io, dir_rel, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = bin_name, .data = elf_bytes });

    const full_path = dir_rel ++ "/" ++ bin_name;

    // 1. Inspect with `file`
    const file_res = try runCapture(gpa, &.{ "file", full_path });
    defer gpa.free(file_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), file_res.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, file_res.stdout, "ELF 64-bit LSB executable") != null);
    try std.testing.expect(std.mem.indexOf(u8, file_res.stdout, "x86-64") != null);

    // 2. Disassemble with `objdump -d` and verify real x86-64 instructions & zero bad/unknown opcodes
    const dis_res = try runCapture(gpa, &.{ "objdump", "-d", full_path });
    defer gpa.free(dis_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis_res.exit_code);
    for ([_][]const u8{ "syscall", "lea", "div", "movzbl", "ret", "imul" }) |mnem| {
        try std.testing.expect(std.mem.indexOf(u8, dis_res.stdout, mnem) != null);
    }
    try std.testing.expect(std.mem.indexOf(u8, dis_res.stdout, "<unknown>") == null);
    try std.testing.expect(std.mem.indexOf(u8, dis_res.stdout, "(bad)") == null);
}

test "lower_ir handles custom options, empty machine, and rejects missing machine or event" {
    const gpa = std.testing.allocator;
    var empty_ir: slab_ir.IrModule = .{};
    defer empty_ir.deinit(gpa);

    const zero_elf = try emitX64Elf64WithOptions(gpa, &empty_ir, .{ .sum_n = 0, .soa_flags = &.{} });
    defer gpa.free(zero_elf);
    try std.testing.expect(zero_elf.len < 5120);
    try std.testing.expectEqualSlices(u8, "\x7fELF", zero_elf[0..4]);

    try std.testing.expectError(error.UnknownMachine, emitX64Elf64WithOptions(gpa, &empty_ir, .{ .machine_name = "NoSuch" }));

    const src = "machine M { initial: A state A { on GO -> B } @terminal state B {} }";
    var unit = try slab_syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try slab_ir.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    try std.testing.expectError(error.UnknownEvent, emitX64Elf64WithOptions(gpa, &ir, .{ .machine_events = &.{"NOPE"} }));
}

test {
    _ = @import("disasm_test_util.zig");
    _ = @import("tests_simd_core.zig");
    _ = @import("tests_byte_slice_x64.zig");
    _ = @import("tests_cli_x64.zig");
    _ = @import("tests_x64_v2_self.zig");
    _ = @import("tests_hardening_x64.zig");
}
