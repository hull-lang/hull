//! Live Apple Silicon ARM64 Mach-O tests for M103:
//! Bare-metal `gen3` (M96 fixed-point binary, `sha256 === 2449e287...`, 0 `.dylib`)
//! compiles a real Slab-source CLI Token Scanner (`lexer_from_gen3`) directly into
//! an executable zero-dylib Apple Silicon ARM64 Mach-O — ZERO Zig, ZERO LLVM,
//! ZERO C compiler, ZERO linker — and runs `./lexer_from_gen3` LIVE across 5 CLI cases
//! with exact Stage 0 `slab_syntax.lexer.lex` token-count parity.

const std = @import("std");
const root = @import("root.zig");
const macho = @import("macho_enc.zig");
const lp = @import("core_lexer_proof.zig");
const mp3 = @import("core_macho_v3_proof.zig");

const M103_DIR = ".hull/arm64-m103-lexer-from-gen3";
const GEN3_EXPECTED_SHA256 = "e04d81c1b1d85d0c4b88061223f848aabf05155be297b92725160b94ef624e9b";

/// Pure Slab Core CLI Token Scanner compiled directly by bare-metal `./gen3`.
/// Uses `gen3`'s Darwin CLI file-I/O `_start` (`SYS_open`/`SYS_mmap`/`SYS_read`/`SYS_write`),
/// lexes `in_ptr[0..in_len]`, formats `<count>\n` into `out_ptr` via `byte_set`, and
/// returns `ascii_len`. Every function uses <= 6 locals.
pub const SLAB_GEN3_CLI_LEXER_SOURCE =
    \\fn is_ident_start(c: i64) -> i64 {
    \\  if ((c >= 97 and c <= 122) or (c >= 65 and c <= 90) or c == 95) { return 1 }
    \\  return 0
    \\}
    \\fn is_ident_cont(c: i64) -> i64 {
    \\  if (is_ident_start(c) == 1 or (c >= 48 and c <= 57)) { return 1 }
    \\  return 0
    \\}
    \\fn is_digit_or_us(c: i64) -> i64 {
    \\  if ((c >= 48 and c <= 57) or c == 95) { return 1 }
    \\  return 0
    \\}
    \\fn is_alpha(c: i64) -> i64 {
    \\  if ((c >= 97 and c <= 122) or (c >= 65 and c <= 90)) { return 1 }
    \\  return 0
    \\}
    \\fn is_hex_digit(c: i64) -> i64 {
    \\  if ((c >= 48 and c <= 57) or (c >= 97 and c <= 102) or (c >= 65 and c <= 70)) { return 1 }
    \\  return 0
    \\}
    \\fn is_two_char_op(c: i64, sc: i64) -> i64 {
    \\  if (c == 46 and sc == 46) { return 1 }
    \\  if (c == 45 and (sc == 62 or sc == 61)) { return 1 }
    \\  if (c == 61 and (sc == 61 or sc == 62)) { return 1 }
    \\  if (sc == 61 and (c == 33 or c == 60 or c == 62 or c == 43 or c == 94)) { return 1 }
    \\  return 0
    \\}
    \\fn skip_ident(ptr: i64, len: i64, start: i64) -> i64 {
    \\  let mut i: i64 = start + 1
    \\  while (i < len and is_ident_cont(byte_at(ptr, i)) == 1) { i += 1 }
    \\  return i
    \\}
    \\fn skip_string(ptr: i64, len: i64, start: i64) -> i64 {
    \\  let mut i: i64 = start + 1
    \\  let mut sc: i64 = 0
    \\  while (i < len) {
    \\    sc = byte_at(ptr, i)
    \\    if (sc == 34) { return i + 1 }
    \\    if (sc == 92 and i + 1 < len) { i += 2 }
    \\    else if (sc == 10) { return i }
    \\    else { i += 1 }
    \\  }
    \\  return i
    \\}
    \\fn skip_number(ptr: i64, len: i64, start: i64) -> i64 {
    \\  let mut i: i64 = start + 1
    \\  while (i < len and is_digit_or_us(byte_at(ptr, i)) == 1) { i += 1 }
    \\  if (i + 1 < len and byte_at(ptr, i) == 46) {
    \\    let sc: i64 = byte_at(ptr, i + 1)
    \\    if (sc >= 48 and sc <= 57) {
    \\      i += 2
    \\      while (i < len and is_digit_or_us(byte_at(ptr, i)) == 1) { i += 1 }
    \\    }
    \\  }
    \\  while (i < len and is_alpha(byte_at(ptr, i)) == 1) { i += 1 }
    \\  return i
    \\}
    \\fn skip_hex(ptr: i64, len: i64, start: i64) -> i64 {
    \\  let mut i: i64 = start + 1
    \\  while (i < len and is_hex_digit(byte_at(ptr, i)) == 1) { i += 1 }
    \\  return i
    \\}
    \\fn skip_line_comment(ptr: i64, len: i64, start: i64) -> i64 {
    \\  let mut i: i64 = start + 2
    \\  while (i < len and byte_at(ptr, i) != 10) { i += 1 }
    \\  return i
    \\}
    \\fn lex_count_tokens(ptr: i64, len: i64) -> i64 {
    \\  let mut i: i64 = 0
    \\  let mut count: i64 = 0
    \\  let mut c: i64 = 0
    \\  while (i < len) {
    \\    c = byte_at(ptr, i)
    \\    if (c == 32 or c == 10 or c == 9 or c == 13) { i += 1 }
    \\    else if (is_ident_start(c) == 1) { i = skip_ident(ptr, len, i) count += 1 }
    \\    else if (c == 34) { i = skip_string(ptr, len, i) count += 1 }
    \\    else if (c >= 48 and c <= 57) { i = skip_number(ptr, len, i) count += 1 }
    \\    else if (c == 47 and i + 1 < len and byte_at(ptr, i + 1) == 47) { i = skip_line_comment(ptr, len, i) count += 1 }
    \\    else if (c == 35) { i = skip_hex(ptr, len, i) count += 1 }
    \\    else if (c == 64) { i = skip_ident(ptr, len, i) count += 1 }
    \\    else {
    \\      if (i + 1 < len and is_two_char_op(c, byte_at(ptr, i + 1)) == 1) { i += 2 } else { i += 1 }
    \\      count += 1
    \\    }
    \\  }
    \\  return count
    \\}
    \\fn reverse_bytes(buf: i64, lo: i64, hi: i64) -> i64 {
    \\  let mut l: i64 = lo
    \\  let mut r: i64 = hi
    \\  let mut tmp: i64 = 0
    \\  while (l < r) {
    \\    tmp = byte_at(buf, l)
    \\    byte_set(buf, l, byte_at(buf, r))
    \\    byte_set(buf, r, tmp)
    \\    l += 1
    \\    r -= 1
    \\  }
    \\  return 0
    \\}
    \\fn format_i64_line(val: i64, out_ptr: i64) -> i64 {
    \\  if (val == 0) { byte_set(out_ptr, 0, 48) byte_set(out_ptr, 1, 10) return 2 }
    \\  let mut n: i64 = val
    \\  let mut pos: i64 = 0
    \\  if (n < 0) { byte_set(out_ptr, 0, 45) pos = 1 n = 0 - n }
    \\  let start: i64 = pos
    \\  while (n > 0) {
    \\    byte_set(out_ptr, pos, 48 + (n % 10))
    \\    n = n / 10
    \\    pos += 1
    \\  }
    \\  reverse_bytes(out_ptr, start, pos - 1)
    \\  byte_set(out_ptr, pos, 10)
    \\  return pos + 1
    \\}
    \\fn compile_slab_v3_to_macho(in_ptr: i64, in_len: i64, out_ptr: i64) -> i64 {
    \\  let count: i64 = lex_count_tokens(in_ptr, in_len)
    \\  return format_i64_line(count, out_ptr)
    \\}
;

const LexerDisasmCounts = struct {
    total_insts: usize = 0,
    ldrb_count: usize = 0,
    strb_count: usize = 0,
    bl_count: usize = 0,
    ret_count: usize = 0,
    svc_count: usize = 0,
    stp_frame_count: usize = 0,
    ldp_frame_count: usize = 0,
    bad_count: usize = 0,
};

fn countLexerDisasm(disasm: []const u8) LexerDisasmCounts {
    var c: LexerDisasmCounts = .{};
    var lines = std.mem.splitScalar(u8, disasm, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        if (line.len < 18 or line[16] != '\t') continue;
        c.total_insts += 1;
        const body = line[17..];
        if (std.mem.startsWith(u8, body, "ldrb\t")) c.ldrb_count += 1;
        if (std.mem.startsWith(u8, body, "strb\t")) c.strb_count += 1;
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
    try cwd.createDirPath(std.testing.io, M103_DIR);
    var dir = try cwd.openDir(std.testing.io, M103_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = sub_path, .data = data });
}

fn writeAndSign(gpa: std.mem.Allocator, bin_name: []const u8, macho_bytes: []const u8) ![]u8 {
    try writeFile(bin_name, macho_bytes);
    const full_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ M103_DIR, bin_name });
    defer gpa.free(full_path);
    const ch = try root.runCapture(gpa, &.{ "chmod", "+x", full_path });
    defer gpa.free(ch.stdout);
    try std.testing.expectEqual(@as(u8, 0), ch.exit_code);
    const cs = try root.runCapture(gpa, &.{ "codesign", "-f", "-s", "-", full_path });
    defer gpa.free(cs.stdout);
    try std.testing.expectEqual(@as(u8, 0), cs.exit_code);
    return std.fmt.allocPrint(gpa, "./{s}", .{full_path});
}

fn runAndAssertFileCase(
    gpa: std.mem.Allocator,
    lexer_exec: []const u8,
    file_path: []const u8,
    expected_tokens: i64,
    expected_stdout: []const u8,
) !f64 {
    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, file_path, gpa, .limited(1024 * 1024));
    defer gpa.free(src);
    try std.testing.expectEqual(expected_tokens, try lp.referenceStage0TokenCount(gpa, src));
    const t0 = std.Io.Clock.now(.awake, std.testing.io);
    const res = try root.runCapture(gpa, &.{ lexer_exec, file_path });
    const ms: f64 = @as(f64, @floatFromInt(t0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(res.stdout);
    try std.testing.expectEqual(@as(u8, 0), res.exit_code);
    try std.testing.expectEqualStrings(expected_stdout, res.stdout);
    return ms;
}

test "M103 bare-metal gen3 compiles Slab CLI Token Lexer into zero-dylib ARM64 Mach-O (5 live CLI cases)" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    // 1. Audit lexer source: every function <= 7 locals (strictly fits X19..X28)
    const audit = try mp3.auditMaxLocalsPerFn(gpa, SLAB_GEN3_CLI_LEXER_SOURCE, 7);
    try std.testing.expectEqual(@as(usize, 15), audit.fn_count);
    try std.testing.expect(audit.max_locals <= 7);

    // 2. Reproduce M96 fixed-point gen3 binary (gen1 -> gen2 -> gen3, sha256 exact!)
    try writeFile("v3_source.hull", mp3.SLAB_MACHO_V3_CORE_SOURCE);
    const v3_src_path = M103_DIR ++ "/v3_source.hull";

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

    // 3. Feed pure Slab Core CLI Token Lexer source to bare-metal ./gen3 -> lexer_from_gen3
    try writeFile("lexer_cli.hull", SLAB_GEN3_CLI_LEXER_SOURCE);
    const lex_src_path = M103_DIR ++ "/lexer_cli.hull";

    const t_comp = std.Io.Clock.now(.awake, std.testing.io);
    const lex_comp = try root.runCapture(gpa, &.{ gen3_exec, lex_src_path });
    const compile_ms: f64 = @as(f64, @floatFromInt(t_comp.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds)) / 1_000_000.0;
    defer gpa.free(lex_comp.stdout);
    try std.testing.expectEqual(@as(u8, 0), lex_comp.exit_code);
    const lex_raw = lex_comp.stdout;
    try std.testing.expect(lex_raw.len >= 16_400 and lex_raw.len <= 32_784);

    // Verify Mach-O header & exact macho_enc byte parity + zero embedded libSystem string
    const hdr = try mp3.inspectMachO(lex_raw);
    try std.testing.expectEqual(macho.MH_MAGIC_64, hdr.magic);
    try std.testing.expectEqual(macho.CPU_TYPE_ARM64, hdr.cputype);
    try std.testing.expectEqual(macho.MH_EXECUTE, hdr.filetype);
    try std.testing.expectEqual(@as(u32, 8), hdr.ncmds);
    try std.testing.expectEqual(@as(u32, 0), hdr.dylib_cmds);
    const ref_macho = try macho.emitMachOExecutable(gpa, lex_raw[macho.TEXT_FILE_OFFSET..][0..@intCast(hdr.text_size)], &.{}, 0);
    defer gpa.free(ref_macho);
    try std.testing.expectEqualSlices(u8, ref_macho, lex_raw);
    try std.testing.expect(std.mem.indexOf(u8, lex_raw, "libSystem") == null);

    // 4. Sign lexer_from_gen3 and verify otool -L (0 .dylib) + otool -tv disassembly
    const lex_exec = try writeAndSign(gpa, "lexer_from_gen3", lex_raw);
    defer gpa.free(lex_exec);
    const lex_rel = M103_DIR ++ "/lexer_from_gen3";
    const lex_stat = try cwd.statFile(std.testing.io, lex_rel, .{});

    const otool_l = try root.runCapture(gpa, &.{ "otool", "-L", lex_rel });
    defer gpa.free(otool_l.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_l.exit_code);
    const trimmed_otool_l = std.mem.trimEnd(u8, otool_l.stdout, "\r\n");
    try std.testing.expectEqualStrings(lex_rel ++ ":", trimmed_otool_l);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, ".dylib") == null);
    try std.testing.expect(std.mem.indexOf(u8, otool_l.stdout, "libSystem") == null);

    const otool_tv = try root.runCapture(gpa, &.{ "otool", "-tv", lex_rel });
    defer gpa.free(otool_tv.stdout);
    try std.testing.expectEqual(@as(u8, 0), otool_tv.exit_code);
    const dis = countLexerDisasm(otool_tv.stdout);
    try std.testing.expectEqual(@as(usize, @intCast(hdr.text_instructions)), dis.total_insts);
    try std.testing.expectEqual(@as(usize, 0), dis.bad_count);
    try std.testing.expect(dis.ldrb_count > 0 and dis.strb_count > 0 and dis.bl_count > 0 and dis.svc_count >= 6);
    try std.testing.expectEqual(@as(usize, 15), dis.ret_count);
    try std.testing.expectEqual(@as(usize, 15), dis.stp_frame_count);
    try std.testing.expectEqual(@as(usize, 15), dis.ldp_frame_count);

    // 5. Execute ./lexer_from_gen3 LIVE on Apple Silicon across all 5 CLI cases
    const c1 = try root.runCapture(gpa, &.{lex_exec});
    defer gpa.free(c1.stdout);
    try std.testing.expectEqual(@as(u8, 2), c1.exit_code);
    try std.testing.expectEqual(@as(usize, 0), c1.stdout.len);

    const c2 = try root.runCapture(gpa, &.{ lex_exec, "/nonexistent/file.hull" });
    defer gpa.free(c2.stdout);
    try std.testing.expectEqual(@as(u8, 3), c2.exit_code);
    try std.testing.expectEqual(@as(usize, 0), c2.stdout.len);

    const ms_counter = try runAndAssertFileCase(gpa, lex_exec, "tests/fixtures/counter.hull", 278, "278\n");
    const ms_controls = try runAndAssertFileCase(gpa, lex_exec, "tests/fixtures/styled_controls.hull", 995, "995\n");
    const ms_gpu = try runAndAssertFileCase(gpa, lex_exec, "tests/fixtures/gpu_compute_flow.hull", 1936, "1936\n");

    std.debug.print(
        "\n[M103 Audit]  lexer_cli={d} B | {d} fns | max_locals={d} ({s}) | gen3_sha256={s}" ++
            "\n[M103 Output] lexer_from_gen3 raw={d} B | signed={d} B | __text={d} B ({d} insts) | compile={d:.2} ms" ++
            "\n[M103 otool]  -L=\"{s}\" (0 dylibs) | -tv: ldrb={d} strb={d} bl={d} ret={d} frames={d} svc={d} bad={d}" ++
            "\n[M103 CLI 1/5] no args -> exit 2" ++
            "\n[M103 CLI 2/5] /nonexistent/file.hull -> exit 3" ++
            "\n[M103 CLI 3/5] tests/fixtures/counter.hull -> 278 (Stage 0 exact, {d:.2} ms)" ++
            "\n[M103 CLI 4/5] tests/fixtures/styled_controls.hull -> 995 (Stage 0 exact, {d:.2} ms)" ++
            "\n[M103 CLI 5/5] tests/fixtures/gpu_compute_flow.hull -> 1936 (Stage 0 exact, {d:.2} ms)\n",
        .{
            SLAB_GEN3_CLI_LEXER_SOURCE.len, audit.fn_count, audit.max_locals, audit.max_locals_fn, gen3_sha,
            lex_raw.len, lex_stat.size, hdr.text_size, hdr.text_instructions, compile_ms,
            trimmed_otool_l, dis.ldrb_count, dis.strb_count, dis.bl_count, dis.ret_count, dis.stp_frame_count, dis.svc_count, dis.bad_count,
            ms_counter, ms_controls, ms_gpu,
        },
    );
}
