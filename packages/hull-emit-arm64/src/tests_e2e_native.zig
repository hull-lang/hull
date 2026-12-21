//! Live Apple Silicon ARM64 Mach-O tests for M62:
//! Direct Zero-C-Compiler ARM64 Mach-O End-to-End 3-Pass Slab-to-JS Compiler Proof.
//!
//! 1. Synthetic all-TypedArray corpus (`i32`/`u32`/`f32`/`f64`/`u8`/`i8`/`i16`/`u16`/`i64`/`u64`/`bool`,
//!    `pub slab`, `index`/`derived` skipping, `@unit(...)`, `use`, `decrement`, empty input,
//!    forced FP/SP stack-spill byte-exact parity, deterministic Mach-O, `otool -tv` verification).
//! 2. Live Apple M4 Max compilation of `tests/fixtures/counter.hull` and `tests/fixtures/gpu_compute_flow.hull`
//!    -> `node --check` + live `node --input-type=module` state mutation + 100% Stage 0 IR parity.
//! 3. 5,000-iteration `CNTVCT_EL0` end-to-end 3-pass (Lex + Parse + JS Codegen) benchmark
//!    on both `tests/fixtures/counter.hull` and `tests/fixtures/gpu_compute_flow.hull`.

const std = @import("std");
const root = @import("root.zig");
const lp = @import("core_lexer_proof.zig");
const ep = @import("core_e2e_proof.zig");

const PROOF_DIR = ".hull/arm64-e2e-proof";

fn hasDisasmLine(disasm: []const u8, op_prefix: []const u8, suffix: []const u8) bool {
    var lines = std.mem.splitScalar(u8, disasm, '\n');
    while (lines.next()) |line| {
        if (std.mem.indexOf(u8, line, op_prefix) != null and std.mem.indexOf(u8, line, suffix) != null) {
            return true;
        }
    }
    return false;
}

fn writeJsAndVerifyNode(
    gpa: std.mem.Allocator,
    js_filename: []const u8,
    js_bytes: []const u8,
    verify_script: []const u8,
) ![]u8 {
    const cwd = std.Io.Dir.cwd();
    try cwd.createDirPath(std.testing.io, PROOF_DIR);
    var dir = try cwd.openDir(std.testing.io, PROOF_DIR, .{});
    defer dir.close(std.testing.io);
    try dir.writeFile(std.testing.io, .{ .sub_path = js_filename, .data = js_bytes });

    const js_path = try std.fmt.allocPrint(gpa, "{s}/{s}", .{ PROOF_DIR, js_filename });
    defer gpa.free(js_path);

    const chk = try root.runCapture(gpa, &.{ "node", "--check", js_path });
    defer gpa.free(chk.stdout);
    try std.testing.expectEqual(@as(u8, 0), chk.exit_code);

    const run = try root.runCapture(gpa, &.{ "node", "--input-type=module", "-e", verify_script });
    errdefer gpa.free(run.stdout);
    try std.testing.expectEqual(@as(u8, 0), run.exit_code);
    return run.stdout;
}

test "M62: 3-pass native ARM64 Slab-to-JS edge cases, all TypedArrays, otool -tv & stack-spill parity" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;

    const all_types_src =
        \\// Comment with slab Fake { x: i32 } action Nope() {}
        \\pub use app.action
        \\use std.hull
        \\
        \\pub hull AllTypes[16, ring] {
        \\  a_i32: i32 @unit(Meters)
        \\  a_u32: u32
        \\  a_f32: [16]f32 @unit(Knots)
        \\  a_f64: f64
        \\  a_u8: u8
        \\  a_i8: i8
        \\  a_i16: i16
        \\  a_u16: u16
        \\  a_i64: i64
        \\  a_u64: u64
        \\  a_bool: bool
        \\  index active where a_bool == 0
        \\  derived total: u32 = count(active)
        \\}
        \\
        \\hull ScalarOnly {
        \\  val: i32
        \\}
        \\
        \\action increment(s: mut ScalarOnly) effects pure {
        \\  let msg = "hull Fake {} action Fake2() {}"
        \\  s.val += 1
        \\}
        \\
        \\action decrement(s: mut ScalarOnly) effects pure {
        \\  s.val -= 1
        \\}
        \\
        \\view App(action: ScalarOnly) {
        \\  Stack { Button(action: increment, label: "Inc") }
        \\}
    ;

    // Deterministic ARM64 Mach-O emission
    const bin_a = try ep.compileNativeE2eMachO(gpa, all_types_src, true, 0, false);
    defer gpa.free(bin_a);
    const bin_b = try ep.compileNativeE2eMachO(gpa, all_types_src, true, 0, false);
    defer gpa.free(bin_b);
    try std.testing.expectEqualSlices(u8, bin_a, bin_b);

    const js_reg = try root.writeSignAndRun(gpa, PROOF_DIR, "e2e_all_types_reg", bin_a);
    defer gpa.free(js_reg);
    try std.testing.expect(std.mem.startsWith(u8, js_reg, "// Compiled directly by Slab Native ARM64 Compiler\n"));

    // Forced FP/SP stack-spill mode must produce byte-for-byte identical JS output
    const bin_stk = try ep.compileNativeE2eMachO(gpa, all_types_src, true, 0, true);
    defer gpa.free(bin_stk);
    const js_stk = try root.writeSignAndRun(gpa, PROOF_DIR, "e2e_all_types_stk", bin_stk);
    defer gpa.free(js_stk);
    try std.testing.expectEqualSlices(u8, js_reg, js_stk);

    // Verify all 4 memory intrinsics in compiled ARM64 Mach-O via `otool -tv`
    const dis = try root.runCapture(gpa, &.{ "otool", "-tv", PROOF_DIR ++ "/e2e_all_types_reg" });
    defer gpa.free(dis.stdout);
    try std.testing.expectEqual(@as(u8, 0), dis.exit_code);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "ldrb\tw") != null);
    try std.testing.expect(std.mem.indexOf(u8, dis.stdout, "strb\tw") != null);
    try std.testing.expect(hasDisasmLine(dis.stdout, "ldr\tx", "lsl #3]"));
    try std.testing.expect(hasDisasmLine(dis.stdout, "str\tx", "lsl #3]"));

    // Run `node --check` + live Node ESM Stage 0 IR parity + mutation/reset proof
    const check = try ep.buildStage0ParityNodeScript(gpa, all_types_src, "./" ++ PROOF_DIR ++ "/all_types.mjs");
    defer gpa.free(check.script);
    try std.testing.expectEqual(@as(usize, 2), check.table_count);
    try std.testing.expectEqual(@as(usize, 12), check.column_count);
    try std.testing.expectEqual(@as(usize, 2), check.action_count);
    // AllTypes: 16 * (4+4+4+8+1+1+2+2+8+8+1) = 16 * 43 = 688; ScalarOnly: 1 * 4 = 4 => 692 B
    try std.testing.expectEqual(@as(usize, 692), check.expected_hull_bytes);

    const node_out = try writeJsAndVerifyNode(gpa, "all_types.mjs", js_reg, check.script);
    defer gpa.free(node_out);
    try std.testing.expectEqualStrings("{\"ok\":true,\"tables\":2,\"actions\":2,\"slabBytes\":692}\n", node_out);

    // Empty / comment-only `.hull` source must still emit valid ES module JS with 0 slab bytes
    const empty_src = "// empty module\n\n";
    const bin_empty = try ep.compileNativeE2eMachO(gpa, empty_src, true, 0, false);
    defer gpa.free(bin_empty);
    const js_empty = try root.writeSignAndRun(gpa, PROOF_DIR, "e2e_empty", bin_empty);
    defer gpa.free(js_empty);

    const empty_script =
        \\import assert from "node:assert/strict";
        \\import * as m from "./.hull/arm64-e2e-proof/empty.mjs";
        \\assert.deepStrictEqual(m.TABLE_NAMES, []);
        \\assert.deepStrictEqual(m.ACTION_NAMES, []);
        \\assert.strictEqual(m.totalSlabBytes(), 0);
        \\m.resetSlabs();
        \\console.log("EMPTY_OK");
    ;
    const empty_out = try writeJsAndVerifyNode(gpa, "empty.mjs", js_empty, empty_script);
    defer gpa.free(empty_out);
    try std.testing.expectEqualStrings("EMPTY_OK\n", empty_out);
}

test "M62 live Apple Silicon: counter.hull & gpu_compute_flow.hull native ARM64 -> JS + Node ESM + Stage 0 IR parity" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();

    // 1. tests/fixtures/counter.hull -> native ARM64 Mach-O -> emitted JS -> node --check + live ESM execution
    const counter_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/counter.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(counter_src);

    const counter_bin = try ep.compileNativeE2eMachO(gpa, counter_src, true, 0, false);
    defer gpa.free(counter_bin);
    const counter_js = try root.writeSignAndRun(gpa, PROOF_DIR, "slabc_counter", counter_bin);
    defer gpa.free(counter_js);

    const counter_explicit =
        \\import assert from "node:assert/strict";
        \\import { TABLES, TABLE_NAMES, ACTION_NAMES, totalSlabBytes, resetSlabs } from "./.hull/arm64-e2e-proof/counter.mjs";
        \\assert.deepStrictEqual(TABLE_NAMES, ["Counter"]);
        \\assert.deepStrictEqual(ACTION_NAMES, ["increment", "reset"]);
        \\assert.strictEqual(TABLES.Counter.capacity, 1);
        \\assert.strictEqual(TABLES.Counter.count, 0);
        \\assert.ok(TABLES.Counter.step instanceof Int32Array);
        \\assert.ok(TABLES.Counter.value instanceof Int32Array);
        \\assert.strictEqual(totalSlabBytes(), 8);
        \\TABLES.Counter.step[0] = 2;
        \\TABLES.Counter.value[0] = 42;
        \\TABLES.Counter.count = 1;
        \\resetSlabs();
        \\assert.strictEqual(TABLES.Counter.count, 0);
        \\assert.strictEqual(TABLES.Counter.step[0], 0);
        \\assert.strictEqual(TABLES.Counter.value[0], 0);
        \\console.log("COUNTER_ESM_OK");
    ;
    const counter_node_1 = try writeJsAndVerifyNode(gpa, "counter.mjs", counter_js, counter_explicit);
    defer gpa.free(counter_node_1);
    try std.testing.expectEqualStrings("COUNTER_ESM_OK\n", counter_node_1);

    const counter_ir = try ep.buildStage0ParityNodeScript(gpa, counter_src, "./" ++ PROOF_DIR ++ "/counter.mjs");
    defer gpa.free(counter_ir.script);
    const counter_node_2 = try writeJsAndVerifyNode(gpa, "counter.mjs", counter_js, counter_ir.script);
    defer gpa.free(counter_node_2);
    try std.testing.expectEqualStrings("{\"ok\":true,\"tables\":1,\"actions\":2,\"slabBytes\":8}\n", counter_node_2);

    // 2. tests/fixtures/gpu_compute_flow.hull -> native ARM64 Mach-O -> emitted JS -> node --check + Stage 0 IR parity
    const flow_src = try cwd.readFileAlloc(std.testing.io, "tests/fixtures/gpu_compute_flow.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(flow_src);

    const flow_bin = try ep.compileNativeE2eMachO(gpa, flow_src, true, 0, false);
    defer gpa.free(flow_bin);
    const flow_js = try root.writeSignAndRun(gpa, PROOF_DIR, "slabc_flow", flow_bin);
    defer gpa.free(flow_js);

    const flow_ir = try ep.buildStage0ParityNodeScript(gpa, flow_src, "./" ++ PROOF_DIR ++ "/gpu_compute_flow.mjs");
    defer gpa.free(flow_ir.script);
    try std.testing.expectEqual(@as(usize, 3), flow_ir.table_count);
    try std.testing.expectEqual(@as(usize, 14), flow_ir.column_count);
    try std.testing.expectEqual(@as(usize, 5), flow_ir.action_count);
    try std.testing.expectEqual(@as(usize, 1572882), flow_ir.expected_hull_bytes);

    const flow_node = try writeJsAndVerifyNode(gpa, "gpu_compute_flow.mjs", flow_js, flow_ir.script);
    defer gpa.free(flow_node);
    try std.testing.expectEqualStrings("{\"ok\":true,\"tables\":3,\"actions\":5,\"slabBytes\":1572882}\n", flow_node);

    std.debug.print(
        "\n[M62 E2E Node ESM Verified] counter.hull: {d} B -> {d} B JS (1 table, 2 cols, 2 actions, 8 B slab)" ++
            "\n[M62 E2E Node ESM Verified] gpu_compute_flow.hull: {d} B -> {d} B JS (3 tables, 14 cols, 5 actions, 1572882 B slab)\n",
        .{ counter_src.len, counter_js.len, flow_src.len, flow_js.len },
    );
}

test "M62 live Apple Silicon: 5,000-iter CNTVCT_EL0 E2E Lex+Parse+Codegen JS benchmark (counter + gpu_compute_flow)" {
    try root.requireAppleSiliconHost();
    const gpa = std.testing.allocator;
    const cwd = std.Io.Dir.cwd();
    const iters: u64 = 5_000;

    const workloads = [_]struct {
        path: []const u8,
        print_bin: []const u8,
        bench_bin: []const u8,
    }{
        .{ .path = "tests/fixtures/counter.hull", .print_bin = "e2e_counter_emit", .bench_bin = "e2e_counter_5k" },
        .{ .path = "tests/fixtures/gpu_compute_flow.hull", .print_bin = "e2e_flow_emit", .bench_bin = "e2e_flow_5k" },
    };

    var flow_src_len: usize = 0;
    var flow_src_buf: []u8 = undefined;
    defer if (flow_src_len > 0) gpa.free(flow_src_buf);

    for (workloads) |w| {
        const src = try cwd.readFileAlloc(std.testing.io, w.path, gpa, .limited(1024 * 1024));
        const is_flow = std.mem.eql(u8, w.bench_bin, "e2e_flow_5k");
        defer if (!is_flow) gpa.free(src);
        if (is_flow) {
            flow_src_buf = src;
            flow_src_len = src.len;
        }

        const emit_bin = try ep.compileNativeE2eMachO(gpa, src, true, 0, false);
        defer gpa.free(emit_bin);
        const js_out = try root.writeSignAndRun(gpa, PROOF_DIR, w.print_bin, emit_bin);
        defer gpa.free(js_out);

        const bench_bin = try ep.compileNativeE2eMachO(gpa, src, false, iters, false);
        defer gpa.free(bench_bin);
        const bench_stdout = try root.writeSignAndRun(gpa, PROOF_DIR, w.bench_bin, bench_bin);
        defer gpa.free(bench_stdout);
        const bench = try lp.parseBenchStdout(bench_stdout);
        try std.testing.expectEqual(@as(i64, @intCast(js_out.len)), bench.token_count);
        try std.testing.expect(bench.elapsed_ns > 0);

        const m = ep.computeE2eThroughput(src.len, js_out.len, iters, bench.elapsed_ns);
        std.debug.print(
            "\n[M62 5k CNTVCT_EL0 E2E] {s} ({d} B -> {d} B JS, Mach-O {d} B): {d:.2} ms | {d:.2} us/compile | {d:.0} files/s | {d:.1} MB/s in | {d:.1} MB/s R+W",
            .{
                w.path,
                src.len,
                js_out.len,
                bench_bin.len,
                @as(f64, @floatFromInt(bench.elapsed_ns)) / 1_000_000.0,
                m.us_per_compile,
                m.files_per_sec,
                m.in_mb_per_sec,
                m.total_rw_mb_per_sec,
            },
        );
    }

    // 100-iteration Arena compile latency (Slab Core 3-pass compiler -> ARM64 Mach-O)
    var arena = std.heap.ArenaAllocator.init(std.heap.page_allocator);
    defer arena.deinit();
    const n_compiles: usize = 100;
    var samples_ns: [n_compiles]i128 = undefined;
    for (0..n_compiles) |si| {
        _ = arena.reset(.retain_capacity);
        const ct0 = std.Io.Clock.now(.awake, std.testing.io);
        const b = try ep.compileNativeE2eMachO(arena.allocator(), flow_src_buf, false, iters, false);
        samples_ns[si] = ct0.durationTo(std.Io.Clock.now(.awake, std.testing.io)).nanoseconds;
        std.mem.doNotOptimizeAway(b.ptr);
    }
    std.mem.sort(i128, &samples_ns, {}, std.sort.asc(i128));
    var sum_ns: i128 = 0;
    for (samples_ns) |s| sum_ns += s;
    const p50_us: f64 = @as(f64, @floatFromInt(samples_ns[n_compiles / 2])) / 1000.0;
    const min_us: f64 = @as(f64, @floatFromInt(samples_ns[0])) / 1000.0;
    const mean_us: f64 = (@as(f64, @floatFromInt(sum_ns)) / @as(f64, n_compiles)) / 1000.0;

    std.debug.print(
        "\n[M62 Compile 100-iter Arena] p50={d:.2} us | mean={d:.2} us | min={d:.2} us\n",
        .{ p50_us, mean_us, min_us },
    );
}
