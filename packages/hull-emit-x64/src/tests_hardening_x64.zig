//! Adversarial hardening & `objdump -d` disassembly regression tests for `hull-emit-x64`:
//! 1. `SUB/ADD RSP` imm8 (`<= 127 B`) vs imm32 (`128..4095 B`, `> 4096 B`) & sign-extension/overflow bounds.
//! 2. Dedicated large-frame (`> 4096 B`, 520 locals = `0x1040` B) Slab Core -> ELF64 `objdump -d` proof.
//! 3. Signed `IDIV` (`INT64_MIN / -1`, `INT64_MIN % -1`) `#DE` guard & `INT64_MIN` literal lowering.
//! 4. `MOVABS` / `emitImmI64` boundary encodings + `rel32` branch & `.rodata` RIP-relative patching bounds.
//! 5. ELF64 page-congruence / non-overlap / overflow bounds, duplicate-param / `MAX_LOCALS` guards, SSE ABI.

const std = @import("std");
const root = @import("root.zig");
const enc = @import("x64_enc.zig");
const elf64 = @import("elf64_enc.zig");
const core = @import("core_x64.zig");
const rt = @import("core_x64_runtime.zig");

fn writeAndDisassemble(gpa: std.mem.Allocator, bin_name: []const u8, elf_bytes: []const u8) ![]u8 {
    const dir_rel = ".hull/x64-hardening-proof";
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
    try std.testing.expect(std.mem.indexOf(u8, file_res.stdout, "ELF 64-bit LSB executable, x86-64") != null);

    const dis_res = try root.runCapture(gpa, &.{ "objdump", "-d", "--section=.text", full_path });
    errdefer gpa.free(dis_res.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis_res.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, dis_res.stdout, "Disassembly of section .text:") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis_res.stdout, "<unknown>") == null);
    try std.testing.expect(std.mem.indexOf(u8, dis_res.stdout, "(bad)") == null);
    return dis_res.stdout;
}

test "hardening: SUB/ADD RSP imm8 (<=127 B) vs imm32 (128..4095 B & >4096 B) exact bytes + objdump" {
    const gpa = std.testing.allocator;
    var a = enc.Assembler.init(gpa);
    defer a.deinit();

    // 0 B -> no-op
    try a.subRsp(0);
    try a.addRsp(0);
    try std.testing.expectEqual(@as(usize, 0), a.code.items.len);

    // <= 127 B: 4-byte 0x83 imm8 (signed i8, strictly <= 127)
    try a.subRsp(8); // 48 83 EC 08
    try a.addRsp(8); // 48 83 C4 08
    try a.subRsp(127); // 48 83 EC 7F
    try a.addRsp(127); // 48 83 C4 7F

    // 128..4095 B: 7-byte 0x81 imm32 (128 MUST NOT use 0x83 which would sign-extend to -128!)
    try a.subRsp(128); // 48 81 EC 80 00 00 00
    try a.addRsp(128); // 48 81 C4 80 00 00 00
    try a.subRsp(4095); // 48 81 EC FF 0F 00 00
    try a.addRsp(4095); // 48 81 C4 FF 0F 00 00

    // >= 4096 B: 7-byte 0x81 imm32
    try a.subRsp(4096); // 48 81 EC 00 10 00 00
    try a.addRsp(4096); // 48 81 C4 00 10 00 00
    try a.subRsp(4112); // 48 81 EC 10 10 00 00
    try a.addRsp(4112); // 48 81 C4 10 10 00 00
    try a.subRsp(65536); // 48 81 EC 00 00 01 00
    try a.addRsp(65536); // 48 81 C4 00 00 01 00
    try a.subRsp(0x7FFF_FFF0); // 48 81 EC F0 FF FF 7F
    try a.addRsp(0x7FFF_FFF0); // 48 81 C4 F0 FF FF 7F

    // Generic signed ALU imm8/imm32 boundary on high & low regs
    try a.cmpImm(.rcx, -1); // 48 83 F9 FF
    try a.cmpImm(.r15, -128); // 49 83 FF 80
    try a.cmpImm(.r15, -129); // 49 81 FF 7F FF FF FF
    try a.addImm(.r12, 127); // 49 83 C4 7F
    try a.subImm(.r12, 128); // 49 81 EC 80 00 00 00
    try a.ret();

    try std.testing.expectEqualSlices(u8, &.{
        0x48, 0x83, 0xEC, 0x08,
        0x48, 0x83, 0xC4, 0x08,
        0x48, 0x83, 0xEC, 0x7F,
        0x48, 0x83, 0xC4, 0x7F,
        0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00,
        0x48, 0x81, 0xC4, 0x80, 0x00, 0x00, 0x00,
        0x48, 0x81, 0xEC, 0xFF, 0x0F, 0x00, 0x00,
        0x48, 0x81, 0xC4, 0xFF, 0x0F, 0x00, 0x00,
        0x48, 0x81, 0xEC, 0x00, 0x10, 0x00, 0x00,
        0x48, 0x81, 0xC4, 0x00, 0x10, 0x00, 0x00,
        0x48, 0x81, 0xEC, 0x10, 0x10, 0x00, 0x00,
        0x48, 0x81, 0xC4, 0x10, 0x10, 0x00, 0x00,
        0x48, 0x81, 0xEC, 0x00, 0x00, 0x01, 0x00,
        0x48, 0x81, 0xC4, 0x00, 0x00, 0x01, 0x00,
        0x48, 0x81, 0xEC, 0xF0, 0xFF, 0xFF, 0x7F,
        0x48, 0x81, 0xC4, 0xF0, 0xFF, 0xFF, 0x7F,
        0x48, 0x83, 0xF9, 0xFF,
        0x49, 0x83, 0xFF, 0x80,
        0x49, 0x81, 0xFF, 0x7F, 0xFF, 0xFF, 0xFF,
        0x49, 0x83, 0xC4, 0x7F,
        0x49, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00,
        0xC3,
    }, a.code.items);

    // Reject > maxInt(i32) to prevent silent sign-extension wrap (would ADD instead of SUB!)
    try std.testing.expectError(error.OffsetOutOfRange, a.subRsp(0x8000_0000));
    try std.testing.expectError(error.OffsetOutOfRange, a.addRsp(0x8000_0000));
    try std.testing.expectError(error.OffsetOutOfRange, a.subRsp(0x1_0000_0000));
    try std.testing.expectError(error.OffsetOutOfRange, a.addRsp(0x1_0000_0000));

    const elf = try elf64.emitElf64Executable(gpa, a.code.items, &.{}, 0);
    defer gpa.free(elf);
    const dis = try writeAndDisassemble(gpa, "hardening_rsp_matrix_elf", elf);
    defer gpa.free(dis);

    for ([_][]const u8{
        "subq\t$0x8, %rsp",
        "addq\t$0x8, %rsp",
        "subq\t$0x7f, %rsp",
        "addq\t$0x7f, %rsp",
        "subq\t$0x80, %rsp",
        "addq\t$0x80, %rsp",
        "subq\t$0xfff, %rsp",
        "addq\t$0xfff, %rsp",
        "subq\t$0x1000, %rsp",
        "addq\t$0x1000, %rsp",
        "subq\t$0x1010, %rsp",
        "addq\t$0x1010, %rsp",
        "subq\t$0x10000, %rsp",
        "addq\t$0x10000, %rsp",
        "subq\t$0x7ffffff0, %rsp",
        "addq\t$0x7ffffff0, %rsp",
        "cmpq\t$-0x1, %rcx",
        "cmpq\t$-0x80, %r15",
        "cmpq\t$-0x81, %r15",
    }) |want| {
        try std.testing.expect(std.mem.indexOf(u8, dis, want) != null);
    }
}

test "hardening: large-frame (> 4096 B) Slab Core ELF64 regression verified by objdump -d" {
    const gpa = std.testing.allocator;
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(gpa);

    // 1) small_frame: 4 locals -> 32 B (0x20 <= 127 B, imm8)
    try src.appendSlice(gpa, "fn small_frame() -> i64 {\n");
    for (0..4) |i| try src.print(gpa, "  let s{d}: i64 = {d}\n", .{ i, i + 1 });
    try src.appendSlice(gpa, "  return s0 + s3\n}\n\n");

    // 2) mid_frame: 20 locals -> 160 B (0xa0 in 128..4095 B, imm32)
    try src.appendSlice(gpa, "fn mid_frame() -> i64 {\n");
    for (0..20) |i| try src.print(gpa, "  let m{d}: i64 = {d}\n", .{ i, i + 1 });
    try src.appendSlice(gpa, "  return m0 + m19\n}\n\n");

    // 3) huge_frame: 1 param + 519 locals = 520 locals -> 4160 B (0x1040 > 4096 B, imm32)
    try src.appendSlice(gpa, "fn huge_frame(x: i64) -> i64 {\n");
    for (0..519) |i| try src.print(gpa, "  let v{d}: i64 = {d}\n", .{ i, i });
    try src.appendSlice(gpa, "  return x + v14 + v15 + v518\n}\n\n");
    try src.appendSlice(gpa, "fn main() -> i64 { return small_frame() + mid_frame() + huge_frame(7) }\n");

    const elf_a = try root.compileCoreToX64Elf(gpa, src.items, .{});
    defer gpa.free(elf_a);
    const elf_b = try root.compileCoreToX64Elf(gpa, src.items, .{});
    defer gpa.free(elf_b);
    try std.testing.expectEqualSlices(u8, elf_a, elf_b);

    const dis = try writeAndDisassemble(gpa, "hardening_large_frame_4160_elf", elf_a);
    defer gpa.free(dis);

    // Verify exact subq + addq across all 3 tiers + disp8/disp32 local slots across -0x80/-0x88/-0x1040
    for ([_][]const u8{
        "subq\t$0x20, %rsp",
        "addq\t$0x20, %rsp",
        "subq\t$0xa0, %rsp",
        "addq\t$0xa0, %rsp",
        "subq\t$0x1040, %rsp",
        "addq\t$0x1040, %rsp",
        "-0x8(%rbp)",
        "-0x80(%rbp)",
        "-0x88(%rbp)",
        "-0x1040(%rbp)",
    }) |want| {
        try std.testing.expect(std.mem.indexOf(u8, dis, want) != null);
    }
}

test "hardening: signed IDIV INT64_MIN / -1 & INT64_MIN % -1 guard + INT64_MIN literal + objdump" {
    const gpa = std.testing.allocator;
    const div_src =
        \\fn safe_div_min() -> i64 {
        \\  let a: i64 = -9223372036854775808
        \\  let b: i64 = -1
        \\  return a / b
        \\}
        \\fn safe_mod_min() -> i64 {
        \\  let a: i64 = -9223372036854775808
        \\  let b: i64 = -1
        \\  return a % b
        \\}
        \\fn main() -> i64 { return safe_div_min() + safe_mod_min() }
    ;
    const elf = try root.compileCoreToX64Elf(gpa, div_src, .{});
    defer gpa.free(elf);
    const dis = try writeAndDisassemble(gpa, "hardening_idiv_int64_min_elf", elf);
    defer gpa.free(dis);

    for ([_][]const u8{
        "movabsq\t$-0x8000000000000000, %rax",
        "cmpq\t$-0x1, %rcx",
        "jne\t",
        "negq\t%rax",
        "xorl\t%eax, %eax",
        "cqto",
        "idivq\t%rcx",
        "movq\t%rdx, %rax",
    }) |want| {
        try std.testing.expect(std.mem.indexOf(u8, dis, want) != null);
    }

    // Reject out-of-range negative integer literal (-2^63 - 1) with zero leaks
    try std.testing.expectError(
        error.InvalidInteger,
        root.compileCoreToX64Elf(gpa, "fn main() -> i64 { return -9223372036854775809 }", .{}),
    );
}

test "hardening: MOVABS / emitImmI64 boundaries + rel32 branch & rodata patching bounds" {
    const gpa = std.testing.allocator;
    var a = enc.Assembler.init(gpa);
    defer a.deinit();

    // movConst64 & emitImmI64 boundary encodings (i32 vs imm64)
    try a.movConst64(.rax, 0); // 31 C0
    try a.movConst64(.rax, 0x7FFF_FFFF); // 48 C7 C0 FF FF FF 7F
    try a.movConst64(.rax, 0x8000_0000); // 48 B8 00 00 00 80 00 00 00 00 (MUST use movabs!)
    try rt.emitImmI64(&a, .r15, std.math.minInt(i32)); // 49 C7 C7 00 00 00 80
    try rt.emitImmI64(&a, .r15, @as(i64, std.math.minInt(i32)) - 1); // 49 BF FF FF FF 7F FF FF FF FF
    try rt.emitImmI64(&a, .r15, std.math.minInt(i64)); // 49 BF 00 00 00 00 00 00 00 80
    try a.ret();

    try std.testing.expectEqualSlices(u8, &.{
        0x31, 0xC0,
        0x48, 0xC7, 0xC0, 0xFF, 0xFF, 0xFF, 0x7F,
        0x48, 0xB8, 0x00, 0x00, 0x00, 0x80, 0x00, 0x00, 0x00, 0x00,
        0x49, 0xC7, 0xC7, 0x00, 0x00, 0x00, 0x80,
        0x49, 0xBF, 0xFF, 0xFF, 0xFF, 0x7F, 0xFF, 0xFF, 0xFF, 0xFF,
        0x49, 0xBF, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x80,
        0xC3,
    }, a.code.items);

    const elf = try elf64.emitElf64Executable(gpa, a.code.items, &.{}, 0);
    defer gpa.free(elf);
    const dis = try writeAndDisassemble(gpa, "hardening_movabs_bounds_elf", elf);
    defer gpa.free(dis);
    try std.testing.expect(std.mem.indexOf(u8, dis, "movabsq\t$0x80000000, %rax") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis, "movabsq\t$-0x8000000000000000, %r15") != null);

    // Out-of-range RIP-relative rodata fixup (including high canonical u64 vaddrs) returns error, never panics
    var b = enc.Assembler.init(gpa);
    defer b.deinit();
    try b.leaRodata(.rdi, 0);
    try b.ret();
    try std.testing.expectError(error.OffsetOutOfRange, b.patchRodataRefs(0x0040_0000, 0x0040_0000 + 0x9000_0000));
    try std.testing.expectError(error.OffsetOutOfRange, b.patchRodataRefs(0xFFFF_FFFF_0000_0000, 0x0040_0000));
    try b.patchRodataRefs(0xFFFF_FFFF_8000_0000, 0xFFFF_FFFF_8000_1000);
    try std.testing.expectEqual(@as(i32, 0x1000 - 7), std.mem.readInt(i32, b.code.items[3..7], .little));

    // Truncated code buffer & out-of-bounds label ID return errors, never panic
    b.code.shrinkRetainingCapacity(4);
    try std.testing.expectError(error.OffsetOutOfRange, b.patchRodataRefs(0x40_0000, 0x40_1000));
    try b.jmp(.{ .id = 999 });
    try std.testing.expectError(error.UnboundLabel, b.patchBranches());
}

test "hardening: ELF64 page-boundary & overflow bounds, duplicate params, MAX_LOCALS, SSE alignment" {
    const gpa = std.testing.allocator;

    // 1. Page-boundary congruence & zero virtual-page overlap across PF_RX / PF_R segments
    const text_sizes = [_]usize{ 1, 3888, 3896, 3904, 3912, 8192 };
    for (text_sizes) |tlen| {
        const lay = try elf64.computeLayout(tlen, 64, 0);
        try std.testing.expectEqual(lay.rodata_off % elf64.PAGE_SIZE, lay.rodata_vaddr % elf64.PAGE_SIZE);
        const text_seg_end_page = elf64.VADDR_BASE + elf64.alignUp(lay.text_off + lay.text_size, elf64.PAGE_SIZE);
        try std.testing.expect(lay.rodata_vaddr >= text_seg_end_page);
        try std.testing.expect(lay.rodata_vaddr + lay.rodata_size <= elf64.MAX_USER_VADDR);
    }

    // 2. ELF64 overflow & non-canonical vaddr rejection (no panics!)
    try std.testing.expectError(error.SectionTooLarge, elf64.alignUpChecked(std.math.maxInt(u64), elf64.PAGE_SIZE));
    try std.testing.expectError(error.SectionTooLarge, elf64.computeLayout(std.math.maxInt(usize), 0, 0));
    try std.testing.expectError(error.SectionTooLarge, elf64.computeLayout(16, std.math.maxInt(usize), 0));
    try std.testing.expectError(error.SectionTooLarge, elf64.computeLayout(16, @intCast(elf64.MAX_USER_VADDR), 0));

    // 3. Duplicate parameter rejection & overflowing mmap buffer size rejection (zero leaks)
    try std.testing.expectError(
        error.SyntaxError,
        root.compileCoreToX64Elf(gpa, "fn dup(a: i64, a: i64, a: i64) -> i64 { return a }\nfn main() -> i64 { return dup(1, 2, 3) }", .{}),
    );
    try std.testing.expectError(
        error.SectionTooLarge,
        root.compileCoreToX64Elf(gpa, "fn f(p: i64) -> i64 { return p }", .{
            .calls = &.{.{ .fn_name = "f", .out_buf_size = std.math.maxInt(usize) }},
        }),
    );

    // 4. MAX_LOCALS + 1 rejected with error.TooManyLocals (zero leaks)
    var too_many: std.ArrayList(u8) = .empty;
    defer too_many.deinit(gpa);
    try too_many.appendSlice(gpa, "fn main() -> i64 {\n");
    for (0..core.MAX_LOCALS + 1) |i| try too_many.print(gpa, "  let l{d}: i64 = 0\n", .{i});
    try too_many.appendSlice(gpa, "  return l0\n}\n");
    try std.testing.expectError(error.TooManyLocals, root.compileCoreToX64Elf(gpa, too_many.items, .{}));

    // 5. SSE _start 16-byte stack alignment check (push rbp + sub rsp, 40 = 48 B -> RSP % 16 == 0 before CALL)
    const sse_elf = try root.emitX64SseKernelsElf(gpa, .{});
    defer gpa.free(sse_elf);
    const sse_dis = try writeAndDisassemble(gpa, "hardening_sse_align_elf", sse_elf);
    defer gpa.free(sse_dis);
    try std.testing.expect(std.mem.indexOf(u8, sse_dis, "subq\t$0x28, %rsp") != null);
    try std.testing.expect(std.mem.indexOf(u8, sse_dis, "addq\t$0x28, %rsp") != null);
}
