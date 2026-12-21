//! Live Apple Silicon ARM64 Mach-O tests for M59:
//! 1. `LDR Xt, [Xn, Xm, LSL #3]` & `STR Xt, [Xn, Xm, LSL #3]` bit-exactness, `i64_at`/`i64_set`
//!    1-instruction disassembly (`otool -tv`), signed 64-bit SoA round-trip & arity checks.
//! 2. Multi-pass native ARM64 Slab SoA lexer + top-level declaration parser edge cases
//!    (`use`, `pub`, `fn`, strings/comments with braces, unbalanced braces, forced FP/SP stack spills).
//! 3. Live Apple M4 Max 100% exact parity vs Stage 0 `slab_syntax.parseUnit` (`slab_syntax.ast.parse`)
//!    on `tests/fixtures/counter.hull`, `tests/fixtures/styled_controls.hull`, and `tests/fixtures/gpu_compute_flow.hull`,
//!    plus 5,000-iteration `CNTVCT_EL0` full Lex-to-SoA + Parse benchmark on `gpu_compute_flow.hull`.

const std = @import("std");
const root = @import("root.zig");
const enc = @import("arm64_enc.zig");
const lp = @import("core_lexer_proof.zig");
const pp = @import("core_parser_proof.zig");

fn hasDisasmLine(disasm: []const u8, op_prefix: []const u8, suffix: []const u8) bool {
    var lines = std.mem.splitScalar(u8, disasm, '\n');
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, op_prefix) != null and std.mem.indexOf(u8, line, suffix) != null) {
            return true;
        }
    }
    return false;
}

test "M59: LDR/STR [Xn, Xm, LSL #3] encodings, i64_at/i64_set 64-bit SoA round-trip & otool -tv proof" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;

    // Exact ARMv8-A encodings:
    // LDR X5, [X3, X4, LSL #3] -> 0xF8607800 | (4 << 16) | (3 << 5) | 5 = 0xF8647865
    // STR X5, [X3, X4, LSL #3] -> 0xF8207800 | (4 << 16) | (3 << 5) | 5 = 0xF8247865
    try std.testing.expectEqual(@as(u32, 0xF864_7865), enc.encLdrXRegLsl3(.x5, .x3, .x4));
    try std.testing.expectEqual(@as(u32, 0xF824_7865), enc.encStrXRegLsl3(.x5, .x3, .x4));
    try std.testing.expectEqual(@as(u32, 0xF861_7840), enc.encLdrXRegLsl3(.x0, .x2, .x1));
    try std.testing.expectEqual(@as(u32, 0xF821_7840), enc.encStrXRegLsl3(.x0, .x2, .x1));

    // Exercises full 64-bit values (large > 2^40 & negative) in a SYS_mmap SoA buffer
    const soa_src =
        \\fn roundtrip_i64(buf: i64, n: i64) -> i64 {
        \\  let mut i: i64 = 0
        \\  let mut val: i64 = 0
        \\  let mut acc: i64 = 0
        \\  while (i < n) {
        \\    val = (i * 1099511627776) - 7
        \\    i64_set(buf, i, val)
        \\    i += 1
        \\  }
        \\  i = 0
        \\  while (i < n) {
        \\    acc += i64_at(buf, i)
        \\    i += 1
        \\  }
        \\  return acc
        \\}
    ;
    const macho_a = try root.compileCoreToMachO(gpa, soa_src, .{
        .calls = &.{.{ .fn_name = "roundtrip_i64", .out_buf_size = 16 * 1024, .args = &.{5} }},
    });
    defer gpa.free(macho_a);
    const macho_b = try root.compileCoreToMachO(gpa, soa_src, .{
        .calls = &.{.{ .fn_name = "roundtrip_i64", .out_buf_size = 16 * 1024, .args = &.{5} }},
    });
    defer gpa.free(macho_b);
    try std.testing.expectEqualSlices(u8, macho_a, macho_b);

    // sum_{i=0..4} (i * 2^40 - 7) = 10 * 1099511627776 - 35 = 10995116277725
    const out = try root.writeSignAndRun(gpa, ".hull/arm64-parser-proof", "i64_soa_roundtrip", macho_a);
    defer gpa.free(out);
    try std.testing.expectEqualStrings("10995116277725\n", out);

    // Confirm real `ldr x..., [x..., x..., lsl #3]` AND `str x..., [x..., x..., lsl #3]` via otool -tv
    const dis = try root.runCapture(gpa, &.{ "otool", "-tv", ".hull/arm64-parser-proof/i64_soa_roundtrip" });
    defer gpa.free(dis.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis.exit_code);
    try std.testing.expect(hasDisasmLine(dis.stdout, "ldr\tx", "lsl #3]"));
    try std.testing.expect(hasDisasmLine(dis.stdout, "str\tx", "lsl #3]"));

    // Forced stack-spill mode for i64_at / i64_set
    const macho_stk = try root.compileCoreToMachO(gpa, soa_src, .{
        .calls = &.{.{ .fn_name = "roundtrip_i64", .out_buf_size = 16 * 1024, .args = &.{5} }},
        .force_stack_locals = true,
    });
    defer gpa.free(macho_stk);
    const out_stk = try root.writeSignAndRun(gpa, ".hull/arm64-parser-proof", "i64_soa_roundtrip_stk", macho_stk);
    defer gpa.free(out_stk);
    try std.testing.expectEqualStrings("10995116277725\n", out_stk);

    // Arity mismatch checks on i64_at and i64_set
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToMachO(gpa,
        \\fn bad_at(p: i64) -> i64 { return i64_at(p) }
    , .{ .calls = &.{.{ .fn_name = "bad_at", .args = &.{0} }} }));
    try std.testing.expectError(error.ArityMismatch, root.compileCoreToMachO(gpa,
        \\fn bad_set(p: i64, i: i64) -> i64 { i64_set(p, i) return 0 }
    , .{ .calls = &.{.{ .fn_name = "bad_set", .args = &.{ 0, 0 } }} }));
}

test "M59: multi-pass parser edge cases (use, pub, fn, strings/comments, unbalanced braces, stack spill)" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;

    const mixed_src =
        \\// slab Fake { } action Fake2 { }
        \\pub use std.math
        \\use ui.tokens
        \\theme T { accent: #fff }
        \\pub hull State[16] { x: i32 }
        \\machine Flow { initial: A state A { on GO -> B } state B {} }
        \\action step(s: mut State) effects pure {
        \\  let msg = "hull Fake { } view Nope { }"
        \\  if s.x > 0 { s.x -= 1 }
        \\}
        \\style Card uses T { pad: 8px }
        \\view App(s: State) { Stack { Text(value: "{}") } }
        \\route "/" { view: App }
        \\fn helper(a: i64) -> i64 { return a + 1 }
    ;

    const bin_reg = try pp.compileNativeParserMachO(gpa, mixed_src, 0, false);
    defer gpa.free(bin_reg);
    const out_reg = try root.writeSignAndRun(gpa, ".hull/arm64-parser-proof", "parser_mixed_reg", bin_reg);
    defer gpa.free(out_reg);
    const s_reg = pp.unpackDeclSummary(try std.fmt.parseInt(i64, std.mem.trimEnd(u8, out_reg, "\n"), 10));

    try std.testing.expectEqual(@as(u16, 1), s_reg.hull);
    try std.testing.expectEqual(@as(u16, 1), s_reg.view);
    try std.testing.expectEqual(@as(u16, 1), s_reg.action);
    try std.testing.expectEqual(@as(u16, 1), s_reg.style);
    try std.testing.expectEqual(@as(u16, 1), s_reg.theme);
    try std.testing.expectEqual(@as(u16, 1), s_reg.machine);
    try std.testing.expectEqual(@as(u16, 1), s_reg.route);
    try std.testing.expectEqual(@as(u16, 2), s_reg.use_decl);
    try std.testing.expectEqual(@as(u16, 1), s_reg.fn_decl);
    try std.testing.expectEqual(@as(u16, 0), s_reg.other);
    try std.testing.expect(s_reg.balanced);
    try std.testing.expectEqual(@as(u32, @intCast(try lp.referenceStage0TokenCount(gpa, mixed_src))), s_reg.tok_count);

    // Forced FP/SP stack-spill parity
    const bin_stk = try pp.compileNativeParserMachO(gpa, mixed_src, 0, true);
    defer gpa.free(bin_stk);
    const out_stk = try root.writeSignAndRun(gpa, ".hull/arm64-parser-proof", "parser_mixed_stk", bin_stk);
    defer gpa.free(out_stk);
    try std.testing.expectEqualStrings(out_reg, out_stk);

    // Unbalanced brace detection: unclosed `{` and stray `}` must both set balanced == false
    const unclosed = "hull Broken { value: i32";
    const bin_unc = try pp.compileNativeParserMachO(gpa, unclosed, 0, false);
    defer gpa.free(bin_unc);
    const out_unc = try root.writeSignAndRun(gpa, ".hull/arm64-parser-proof", "parser_unclosed", bin_unc);
    defer gpa.free(out_unc);
    const s_unc = pp.unpackDeclSummary(try std.fmt.parseInt(i64, std.mem.trimEnd(u8, out_unc, "\n"), 10));
    try std.testing.expectEqual(@as(u16, 1), s_unc.hull);
    try std.testing.expect(!s_unc.balanced);

    const extra_close = "hull Ok { value: i32 } }";
    const bin_ext = try pp.compileNativeParserMachO(gpa, extra_close, 0, false);
    defer gpa.free(bin_ext);
    const out_ext = try root.writeSignAndRun(gpa, ".hull/arm64-parser-proof", "parser_extra_close", bin_ext);
    defer gpa.free(out_ext);
    const s_ext = pp.unpackDeclSummary(try std.fmt.parseInt(i64, std.mem.trimEnd(u8, out_ext, "\n"), 10));
    try std.testing.expectEqual(@as(u16, 1), s_ext.hull);
    try std.testing.expect(!s_ext.balanced);
}

test "M59 live Apple Silicon: 100% Stage 0 parity on counter, styled_controls, gpu_compute_flow + 5k bench" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    const files = [_]struct { path: []const u8, bin: []const u8 }{
        .{ .path = "tests/fixtures/counter.hull", .bin = "parser_counter" },
        .{ .path = "tests/fixtures/styled_controls.hull", .bin = "parser_controls" },
        .{ .path = "tests/fixtures/gpu_compute_flow.hull", .bin = "parser_gpu_flow" },
    };

    var flow_src: []u8 = undefined;
    var flow_ref: pp.DeclSummary = undefined;
    defer gpa.free(flow_src);

    for (files) |f| {
        const src = try cwd.readFileAlloc(std.testing.io, f.path, gpa, .limited(1024 * 1024));
        const is_flow = std.mem.eql(u8, f.bin, "parser_gpu_flow");
        defer if (!is_flow) gpa.free(src);

        const ref = try pp.referenceStage0DeclSummary(gpa, src);
        const bin = try pp.compileNativeParserMachO(gpa, src, 0, false);
        defer gpa.free(bin);
        const out = try root.writeSignAndRun(gpa, ".hull/arm64-parser-proof", f.bin, bin);
        defer gpa.free(out);

        const native = pp.unpackDeclSummary(try std.fmt.parseInt(i64, std.mem.trimEnd(u8, out, "\n"), 10));
        try std.testing.expectEqual(ref, native);
        try std.testing.expect(native.balanced);

        if (is_flow) {
            flow_src = src;
            flow_ref = ref;
        }
        std.debug.print(
            "\n[M59 Parity] {s}: {d} B | tokens={d} | decls={d} (slab={d} view={d} action={d} style={d} theme={d} machine={d} route={d} use={d} other={d}) balanced={}",
            .{
                f.path,         src.len,      native.tok_count, native.totalDecls(),
                native.hull,   native.view,  native.action,    native.style,
                native.theme,   native.machine, native.route,   native.use_decl,
                native.other,   native.balanced,
            },
        );
    }

    // Disassemble compiled parser binary and confirm real scaled 64-bit SoA LDR/STR instructions
    const dis = try root.runCapture(gpa, &.{ "otool", "-tv", ".hull/arm64-parser-proof/parser_gpu_flow" });
    defer gpa.free(dis.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis.exit_code);
    try std.testing.expect(hasDisasmLine(dis.stdout, "ldr\tx", "lsl #3]"));
    try std.testing.expect(hasDisasmLine(dis.stdout, "str\tx", "lsl #3]"));

    // 5,000-iteration CNTVCT_EL0 full Lex-to-SoA + Parse benchmark on gpu_compute_flow.hull
    const iters: u64 = 5_000;
    const bench_macho = try pp.compileNativeParserMachO(gpa, flow_src, iters, false);
    defer gpa.free(bench_macho);
    const bench_out = try root.writeSignAndRun(gpa, ".hull/arm64-parser-proof", "parser_gpu_flow_5k", bench_macho);
    defer gpa.free(bench_out);
    const bench = try lp.parseBenchStdout(bench_out);
    const bench_summary = pp.unpackDeclSummary(bench.token_count);
    try std.testing.expectEqual(flow_ref, bench_summary);
    try std.testing.expect(bench.elapsed_ns > 0);

    const m = pp.computeParserThroughput(
        flow_src.len,
        bench_summary.tok_count,
        bench_summary.totalDecls(),
        iters,
        bench.elapsed_ns,
    );

    // Steady-state 100-iteration Arena compile latency
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const bench_compiles: usize = 100;
    var samples_ns: [bench_compiles]i128 = undefined;
    for (0..bench_compiles) |si| {
        _ = arena.reset(.retain_capacity);
        const ct0 = std.Io.Clock.now(.awake, std.testing.io);
        const b = try pp.compileNativeParserMachO(arena.allocator(), flow_src, iters, false);
        samples_ns[si] = ct0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds;
        std.mem.doNotOptimizeAway(b.ptr);
    }
    std.mem.sort(i128, &samples_ns, {}, std.sort.asc(i128));
    var sum_ns: i128 = 0;
    for (samples_ns) |s| sum_ns += s;
    const p50_us: f64 = @as(f64, @floatFromInt(samples_ns[bench_compiles / 2])) / 1000.0;
    const min_us: f64 = @as(f64, @floatFromInt(samples_ns[0])) / 1000.0;
    const mean_us: f64 = (@as(f64, @floatFromInt(sum_ns)) / @as(f64, bench_compiles)) / 1000.0;

    std.debug.print(
        "\n[M59 Compile 100-iter Arena] p50={d:.2} us | mean={d:.2} us | min={d:.2} us | Mach-O={d} B\n" ++
            "[M59 5,000-iter CNTVCT_EL0 Lex+SoA+Parse] {d:.2} ms -> {d:.1} MB/s | {d:.2} M tok/s | {d:.0} decls/s | {d:.0} files/s\n",
        .{
            p50_us,
            mean_us,
            min_us,
            bench_macho.len,
            @as(f64, @floatFromInt(bench.elapsed_ns)) / 1_000_000.0,
            m.mb_per_sec,
            m.m_tokens_per_sec,
            m.decls_per_sec,
            m.files_per_sec,
        },
    );
}
