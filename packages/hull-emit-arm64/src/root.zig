//! Pure Layer 1 `hull-emit-arm64` direct native AArch64 (ARM64) Mach-O backend.
//! Emits real Apple Silicon 32-bit AArch64 machine instructions AND spec-valid 64-bit
//! macOS Mach-O executables directly from Slab IR — ZERO LLVM, ZERO clang, ZERO zig cc,
//! ZERO external dependencies.

const std = @import("std");
const builtin = @import("builtin");
const slab_syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");

pub const arm64_enc = @import("arm64_enc.zig");
pub const arm64_alu = @import("arm64_alu.zig");
pub const arm64_neon = @import("arm64_neon.zig");
pub const macho_enc = @import("macho_enc.zig");
pub const lower_ir = @import("lower_ir.zig");
pub const core_ast = @import("core_ast.zig");
pub const core_codegen = @import("core_codegen.zig");
pub const core_lexer_proof = @import("core_lexer_proof.zig");
pub const core_fmt_proof = @import("core_fmt_proof.zig");
pub const core_parser_proof = @import("core_parser_proof.zig");
pub const core_e2e_proof = @import("core_e2e_proof.zig");
pub const core_web_proof = @import("core_web_proof.zig");
pub const core_check_proof = @import("core_check_proof.zig");
pub const core_wasm_proof = @import("core_wasm_proof.zig");
pub const core_macho_proof = @import("core_macho_proof.zig");
pub const core_macho_v2_proof = @import("core_macho_v2_proof.zig");
pub const core_macho_v3_proof = @import("core_macho_v3_proof.zig");
pub const core_elf64_proof = @import("core_elf64_proof.zig");
pub const neon_kernels = @import("neon_kernels.zig");

pub const EmitOptions = lower_ir.EmitOptions;
pub const CoreCall = core_codegen.CoreCall;
pub const CoreEmitOptions = core_codegen.CoreEmitOptions;
pub const NeonBenchOptions = neon_kernels.NeonBenchOptions;
pub const emitNeonBenchMachO = neon_kernels.emitNeonBenchMachO;

/// Parses Slab Core source and compiles it directly into a standalone macOS ARM64 Mach-O binary.
/// Caller owns the returned bytes and must free with `gpa.free`.
pub fn compileCoreToMachO(
    gpa: std.mem.Allocator,
    source: []const u8,
    opts: CoreEmitOptions,
) core_codegen.CodegenError![]u8 {
    return core_codegen.compileCoreToMachO(gpa, source, opts);
}

test {
    _ = @import("arm64_neon.zig");
    _ = @import("tests_core.zig");
    _ = @import("tests_neon.zig");
    _ = @import("tests_lexer_native.zig");
    _ = @import("tests_fmt_native.zig");
    _ = @import("tests_parser_native.zig");
    _ = @import("tests_e2e_native.zig");
    _ = @import("tests_cli_native.zig");
    _ = @import("tests_web_cli_native.zig");
    _ = @import("tests_check_cli_native.zig");
    _ = @import("tests_wasm_cli_native.zig");
    _ = @import("tests_macho_self_native.zig");
    _ = @import("tests_macho_v2_native.zig");
    _ = @import("tests_macho_v3_fixedpoint.zig");
    _ = @import("tests_gen3_compiles_lexer.zig");
    _ = @import("tests_gen3_compiles_wasm.zig");
    _ = @import("tests_gen3_compiles_js.zig");
    _ = @import("tests_gen3_compiles_html.zig");
    _ = @import("tests_gen3_compiles_check.zig");
    _ = @import("tests_gen3_compiles_elf64.zig");
    _ = @import("tests_elf64_cross_native.zig");
}

/// Compiles `ir` directly to a standalone macOS ARM64 64-bit Mach-O executable binary.
/// Caller owns the returned bytes and must free with `gpa.free`.
pub fn emitArm64MachO(gpa: std.mem.Allocator, ir: *const slab_ir.IrModule) lower_ir.LowerError![]u8 {
    return lower_ir.lowerIrToArm64MachO(gpa, ir, .{});
}

/// Compiles `ir` directly to a macOS ARM64 64-bit Mach-O executable with custom options.
/// Caller owns the returned bytes and must free with `gpa.free`.
pub fn emitArm64MachOWithOptions(
    gpa: std.mem.Allocator,
    ir: *const slab_ir.IrModule,
    opts: EmitOptions,
) lower_ir.LowerError![]u8 {
    return lower_ir.lowerIrToArm64MachO(gpa, ir, opts);
}

// --- Test Helpers (live macOS ARM64 codesign + execution) ---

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
        else => {
            std.debug.print("cmd failed ({s}): {s}\n", .{ argv[0], err_buf[0..err_len] });
            return error.ProcessTerminatedAbnormally;
        },
    };
    if (code != 0) {
        std.debug.print("cmd exit={d} ({s}): {s}\n", .{ code, argv[0], err_buf[0..err_len] });
    }
    return .{ .exit_code = code, .stdout = try out_list.toOwnedSlice(gpa) };
}

pub fn requireAppleSiliconHost() !void {
    if (builtin.os.tag != .macos or builtin.cpu.arch != .aarch64) return error.SkipZigTest;
}

pub fn writeSignAndRun(gpa: std.mem.Allocator, dir_rel: []const u8, bin_name: []const u8, macho_bytes: []const u8) ![]u8 {
    try requireAppleSiliconHost();
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, dir_rel);
    var dir = try cwd.openDir(std.testing.io, dir_rel, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = bin_name, .data = macho_bytes });

    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ dir_rel, bin_name });
    defer gpa.free(full_path);

    const ch = try runCapture(gpa, &.{ "chmod", "+x", full_path });
    defer gpa.free(ch.stdout);
    try std.testing.expectEqual(@as(u8, 0), ch.exit_code);

    const cs = try runCapture(gpa, &.{ "codesign", "-f", "-s", "-", full_path });
    defer gpa.free(cs.stdout);
    try std.testing.expectEqual(@as(u8, 0), cs.exit_code);

    const exec_path = try std.fmt.allocPrint(gpa, "./{s}", .{full_path});
    defer gpa.free(exec_path);
    const run = try runCapture(gpa, &.{exec_path});
    errdefer gpa.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    return run.stdout;
}

// --- Unit & Live Apple Silicon Execution Tests ---

test "arm64_enc exact 32-bit ARMv8-A instruction encodings" {
    const e = arm64_enc;
    // MOVZ X0, #1 -> 0xD2800020 ; MOVZ X16, #4 -> 0xD2800090
    try std.testing.expectEqual(@as(u32, 0xD280_0020), e.encMovz(true, .x0, 1, 0));
    try std.testing.expectEqual(@as(u32, 0xD280_0090), e.encMovz(true, .x16, 4, 0));
    // MOVK X0, #0x1234, LSL #16 -> 0xF2A24680
    try std.testing.expectEqual(@as(u32, 0xF2A2_4680), e.encMovk(true, .x0, 0x1234, 1));
    // MOV X0, X1 (ORR X0, XZR, X1) -> 0xAA0103E0
    try std.testing.expectEqual(@as(u32, 0xAA01_03E0), e.encMovReg(true, .x0, .x1));
    // ADD X2, X2, #1 -> 0x91000442 ; SUB SP, SP, #32 -> 0xD10083FF
    try std.testing.expectEqual(@as(u32, 0x9100_0442), e.encAddImm(true, .x2, .x2, 1, false));
    try std.testing.expectEqual(@as(u32, 0xD100_83FF), e.encSubImm(true, .sp_zr, .sp_zr, 32, false));
    // ADD X1, X1, X2 -> 0x8B020021 ; SUB X1, X1, X2 -> 0xCB020021
    try std.testing.expectEqual(@as(u32, 0x8B02_0021), e.encAddReg(true, .x1, .x1, .x2));
    try std.testing.expectEqual(@as(u32, 0xCB02_0021), e.encSubReg(true, .x1, .x1, .x2));
    // MUL X4, X0, X2 -> 0x9B027C04 ; UDIV X4, X0, X3 -> 0x9AC30804 ; MSUB X5, X4, X3, X0 -> 0x9B038085
    try std.testing.expectEqual(@as(u32, 0x9B02_7C04), e.encMul(true, .x4, .x0, .x2));
    try std.testing.expectEqual(@as(u32, 0x9AC3_0804), e.encUdiv(true, .x4, .x0, .x3));
    try std.testing.expectEqual(@as(u32, 0x9B03_8085), e.encMsub(true, .x5, .x4, .x3, .x0));
    // CMP X2, #0 -> 0xF100005F ; CMP X2, X0 -> 0xEB00005F
    try std.testing.expectEqual(@as(u32, 0xF100_005F), e.encCmpImm(true, .x2, 0));
    try std.testing.expectEqual(@as(u32, 0xEB00_005F), e.encCmpReg(true, .x2, .x0));
    // Loads/stores: LDR X0,[X1,#8], STR X0,[X1,#8], LDR W1,[X4,#0], LDRB W0,[X3,X4], STRB W5,[X1,#0]
    try std.testing.expectEqual(@as(u32, 0xF940_0420), try e.encLdrUoff64(.x0, .x1, 8));
    try std.testing.expectEqual(@as(u32, 0xF900_0420), try e.encStrUoff64(.x0, .x1, 8));
    try std.testing.expectEqual(@as(u32, 0xB940_0081), try e.encLdrUoff32(.x1, .x4, 0));
    try std.testing.expectEqual(@as(u32, 0x3864_6860), e.encLdrbReg(.x0, .x3, .x4));
    try std.testing.expectEqual(@as(u32, 0x3900_0025), e.encStrbUoff(.x5, .x1, 0));
    // Prologue/epilogue: STP FP, LR, [SP, #-16]! -> 0xA9BF7BFD ; LDP FP, LR, [SP], #16 -> 0xA8C17BFD
    try std.testing.expectEqual(@as(u32, 0xA9BF_7BFD), try e.encStpPre64(.fp, .lr, .sp_zr, -16));
    try std.testing.expectEqual(@as(u32, 0xA8C1_7BFD), try e.encLdpPost64(.fp, .lr, .sp_zr, 16));
    // ADR X1, #16 -> immlo=0, immhi=4 -> 0x10000081
    try std.testing.expectEqual(@as(u32, 0x1000_0081), e.encAdr(.x1, 16));
    // SVC #0x80 -> 0xD4001001 ; RET -> 0xD65F03C0
    try std.testing.expectEqual(@as(u32, 0xD400_1001), e.encSvc(0x80));
    try std.testing.expectEqual(@as(u32, 0xD65F_03C0), e.encRet(.lr));
}

test "arm64_enc single-pass forward & backward branch patching and unbound label check" {
    const gpa = std.testing.allocator;
    var a = arm64_enc.Assembler.init(gpa);
    defer a.deinit();

    const l_loop = try a.newLabel();
    const l_done = try a.newLabel();
    try a.cbz(true, .x0, l_done); // off 0 -> target 12 (+3 insts)
    a.bind(l_loop); // off 4
    try a.subImm(.x0, .x0, 1); // off 4
    try a.cbnz(true, .x0, l_loop); // off 8 -> target 4 (-1 inst)
    a.bind(l_done); // off 12
    try a.ret(); // off 12

    try a.patchBranches();
    const inst0 = std.mem.readInt(u32, a.code.items[0..4], .little);
    const inst2 = std.mem.readInt(u32, a.code.items[8..12], .little);
    try std.testing.expectEqual(arm64_enc.encCbz(true, .x0, 3), inst0);
    try std.testing.expectEqual(arm64_enc.encCbnz(true, .x0, -1), inst2);

    // Unbound label must fail deterministically
    const l_missing = try a.newLabel();
    try a.b(l_missing);
    try std.testing.expectError(error.UnboundLabel, a.patchBranches());
}

test "macho_enc emits deterministic 16KB-aligned ARM64 Mach-O header with zero leaks" {
    const gpa = std.testing.allocator;
    var code: [8]u8 = undefined;
    std.mem.writeInt(u32, code[0..4], arm64_enc.encMovz(true, .x0, 0, 0), .little);
    std.mem.writeInt(u32, code[4..8], arm64_enc.encRet(.lr), .little);

    const bin_a = try macho_enc.emitMachOExecutable(gpa, &code, "hi", 0);
    defer gpa.free(bin_a);
    const bin_b = try macho_enc.emitMachOExecutable(gpa, &code, "hi", 0);
    defer gpa.free(bin_b);

    try std.testing.expectEqualSlices(u8, bin_a, bin_b);
    try std.testing.expectEqual(@as(usize, 16384 + 16), bin_a.len);
    try std.testing.expectEqual(macho_enc.MH_MAGIC_64, std.mem.readInt(u32, bin_a[0..4], .little));
    try std.testing.expectEqual(macho_enc.CPU_TYPE_ARM64, std.mem.readInt(u32, bin_a[4..8], .little));
    try std.testing.expectEqual(macho_enc.MH_EXECUTE, std.mem.readInt(u32, bin_a[12..16], .little));
    try std.testing.expectEqual(@as(u32, 8), std.mem.readInt(u32, bin_a[16..20], .little));
}

test "live Apple Silicon execution: Slab JobFlow machine + sum_loop(1000000) + SoA count_zero_u8" {
    try requireAppleSiliconHost();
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
    const macho_bytes = try emitArm64MachO(gpa, &ir);
    const compile_ns = t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds;
    defer gpa.free(macho_bytes);

    std.debug.print(
        "\n[hull-emit-arm64] emitted {d} bytes Mach-O in {d} us ({d} ns)\n",
        .{ macho_bytes.len, @divTrunc(compile_ns, 1000), compile_ns },
    );

    const stdout = try writeSignAndRun(gpa, ".hull/arm64-proof", "slab_machine_native", macho_bytes);
    defer gpa.free(stdout);

    // Count expected zeros in DEFAULT_SOA_FLAGS
    var expected_zeros: usize = 0;
    for (lower_ir.DEFAULT_SOA_FLAGS) |b| if (b == 0) {
        expected_zeros += 1;
    };
    const expected = try std.fmt.allocPrint(
        gpa,
        "machine JobFlow: Pending -> Running -> Done\nsum_loop(1000000) = 500000500000\ncount_zero_u8({d}) = {d}\n",
        .{ lower_ir.DEFAULT_SOA_FLAGS.len, expected_zeros },
    );
    defer gpa.free(expected);
    try std.testing.expectEqualStrings(expected, stdout);
}

test "live Apple Silicon execution: cyclic DialogState with explicit events + custom SoA & sum_n" {
    try requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const src =
        \\machine DialogState {
        \\  initial: Closed
        \\  state Closed { on OPEN -> Open }
        \\  state Open { on CLOSE -> Closed, on ESC -> Closed }
        \\}
    ;

    var unit = try slab_syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var ir = try slab_ir.lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    const custom_flags = [_]u8{ 0, 0, 5, 0, 9, 0, 0, 1, 0 };
    const macho_bytes = try emitArm64MachOWithOptions(gpa, &ir, .{
        .machine_name = "DialogState",
        .machine_events = &.{ "OPEN", "CLOSE", "OPEN", "ESC", "CLOSE" },
        .sum_n = 100,
        .soa_flags = &custom_flags,
    });
    defer gpa.free(macho_bytes);

    const stdout = try writeSignAndRun(gpa, ".hull/arm64-proof", "slab_dialog_native", macho_bytes);
    defer gpa.free(stdout);

    // Note: trailing CLOSE in Closed state exercises the deterministic self-loop in the byte table!
    try std.testing.expectEqualStrings(
        "machine DialogState: Closed -> Open -> Closed -> Open -> Closed -> Closed\nsum_loop(100) = 5050\ncount_zero_u8(9) = 6\n",
        stdout,
    );
}

test "live Apple Silicon execution: zero-iteration kernels & empty machine module" {
    try requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    var empty_ir: slab_ir.IrModule = .{};
    defer empty_ir.deinit(gpa);

    const macho_bytes = try emitArm64MachOWithOptions(gpa, &empty_ir, .{
        .sum_n = 0,
        .soa_flags = &.{},
    });
    defer gpa.free(macho_bytes);

    const stdout = try writeSignAndRun(gpa, ".hull/arm64-proof", "slab_zero_native", macho_bytes);
    defer gpa.free(stdout);

    try std.testing.expectEqualStrings("sum_loop(0) = 0\ncount_zero_u8(0) = 0\n", stdout);
}

test "encoder, macho, and lower_ir reject invalid alignment, missing machines, and bad events" {
    const gpa = std.testing.allocator;
    try std.testing.expectError(error.UnalignedOffset, arm64_enc.encLdrUoff64(.x0, .x1, 4));
    try std.testing.expectError(error.UnalignedOffset, arm64_enc.encStrUoff32(.x0, .x1, 2));
    try std.testing.expectError(error.UnalignedOffset, arm64_enc.encStpPre64(.fp, .lr, .sp_zr, -4));
    try std.testing.expectError(error.EmptyCodeSection, macho_enc.emitMachOExecutable(gpa, &.{}, &.{}, 0));
    try std.testing.expectError(error.InvalidEntryOffset, macho_enc.emitMachOExecutable(gpa, &.{ 0, 0, 0, 0 }, &.{}, 2));

    var empty_ir: slab_ir.IrModule = .{};
    defer empty_ir.deinit(gpa);
    try std.testing.expectError(error.UnknownMachine, emitArm64MachOWithOptions(gpa, &empty_ir, .{ .machine_name = "NoSuch" }));

    const src = "machine M { initial: A state A { on GO -> B } @terminal state B {} }";
    var unit = try slab_syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try slab_ir.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    try std.testing.expectError(error.UnknownEvent, emitArm64MachOWithOptions(gpa, &ir, .{ .machine_events = &.{"NOPE"} }));
}
