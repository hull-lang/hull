//! CLI integration tests for `hull run` (`.hull` in-memory compile+run, `.wasm` direct run,
//! persistent linear memory across `--call`, `--bench`, `--no-reset`, `--dump`+`--out`,
//! `--hash`, `--json`, SIMD128 `soa_simd.wasm` parity, and fail-closed error diagnostics).

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const emit_wasm = @import("hull_emit_wasm");
const vm = @import("hull_wasm_vm");
const cmd_run = @import("cmd_run.zig");

test "hull run executes .hull in-memory with persistent SoA memory, --bench, --dump, --hash, --json" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const dir = ".hull/test-cli-run";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const hull_src =
        \\hull Counter[4] {
        \\  val: i32
        \\}
        \\
        \\action bump(delta: i32) -> i32 {
        \\  Counter.val[0] = Counter.val[0] + delta
        \\  return Counter.val[0]
        \\}
        \\
        \\action get_val() -> i32 {
        \\  return Counter.val[0]
        \\}
        \\
    ;
    const fpath = dir ++ "/counter.hull";
    const dump_path = dir ++ "/mem.bin";
    try sys.writeFile(io, fpath, hull_src);

    // 1. Multi-call on persistent memory + --hash + --dump + --out + --json
    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const rc = try cmd_run.runWasm(io, gpa, &.{
        fpath,
        "--call=bump(10)",
        "--call=bump(32)",
        "--call=get_val",
        "--hash",
        "--dump=64:128",
        "--out=" ++ dump_path,
        "--json",
    }, &aw.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    const obj = parsed.value.object;
    try std.testing.expectEqual(true, obj.get("ok").?.bool);
    const calls = obj.get("calls").?.array.items;
    try std.testing.expectEqual(@as(usize, 3), calls.len);
    try std.testing.expectEqual(@as(i64, 10), calls[0].object.get("result").?.integer);
    try std.testing.expectEqual(@as(i64, 42), calls[1].object.get("result").?.integer);
    try std.testing.expectEqual(@as(i64, 42), calls[2].object.get("result").?.integer);
    const hash_obj = obj.get("hash").?.object;
    try std.testing.expectEqual(@as(usize, 16), hash_obj.get("fnv1a").?.string.len);
    try std.testing.expectEqual(@as(usize, 64), hash_obj.get("sha256").?.string.len);

    // Verify dumped raw memory bytes contain little-endian i32 42 in Counter.val[0]
    const dumped = try sys.readFileAlloc(io, gpa, dump_path);
    defer gpa.free(dumped);
    try std.testing.expectEqual(@as(usize, 128), dumped.len);
    var found_42 = false;
    var off: usize = 0;
    while (off + 4 <= dumped.len) : (off += 4) {
        if (std.mem.readInt(i32, dumped[off..][0..4], .little) == 42) {
            found_42 = true;
            break;
        }
    }
    try std.testing.expect(found_42);

    // 2. --bench with reset (each iter starts from 0 -> final result == 5)
    var aw_b1: Io.Writer.Allocating = .init(gpa);
    defer aw_b1.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_run.runWasm(io, gpa, &.{
        fpath, "--call=bump(5)", "--bench=4", "--json",
    }, &aw_b1.writer, null));
    var pb1 = try std.json.parseFromSlice(std.json.Value, gpa, aw_b1.written(), .{});
    defer pb1.deinit();
    try std.testing.expectEqual(@as(i64, 5), pb1.value.object.get("calls").?.array.items[0].object.get("result").?.integer);
    try std.testing.expectEqual(@as(i64, 4), pb1.value.object.get("bench").?.object.get("iters").?.integer);

    // 3. --bench with --no-reset (warmup 1 + 4 iters = 5 calls -> 5 * 5 = 25)
    var aw_b2: Io.Writer.Allocating = .init(gpa);
    defer aw_b2.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_run.runWasm(io, gpa, &.{
        fpath, "--call=bump(5)", "--bench=4", "--no-reset", "--json",
    }, &aw_b2.writer, null));
    var pb2 = try std.json.parseFromSlice(std.json.Value, gpa, aw_b2.written(), .{});
    defer pb2.deinit();
    try std.testing.expectEqual(@as(i64, 25), pb2.value.object.get("calls").?.array.items[0].object.get("result").?.integer);
}

test "hull run executes .wasm directly and fails closed on unknown export, bad arity, and OOB dump" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const dir = ".hull/test-cli-run-wasm";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const wasm_bytes = try emit_wasm.emitSoaWasmModule(gpa);
    defer gpa.free(wasm_bytes);
    const wpath = dir ++ "/soa_simd.wasm";
    try sys.writeFile(io, wpath, wasm_bytes);

    // Zero-initialized 64 KiB memory: counting zeros in first 257 bytes yields 257!
    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_run.runWasm(io, gpa, &.{
        wpath, "--call=simd_count_zero_u8(0,257)", "--json",
    }, &aw.writer, null));
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, aw.written(), .{});
    defer parsed.deinit();
    try std.testing.expectEqual(@as(i64, 257), parsed.value.object.get("calls").?.array.items[0].object.get("result").?.integer);

    // Unknown export -> E_RUN_EXPORT
    var aw_err1: Io.Writer.Allocating = .init(gpa);
    defer aw_err1.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_run.runWasm(io, gpa, &.{
        wpath, "--call=no_such_fn", "--json",
    }, &aw_err1.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_err1.written(), "E_RUN_EXPORT") != null);

    // Bad arity -> E_RUN_ARITY
    var aw_err2: Io.Writer.Allocating = .init(gpa);
    defer aw_err2.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_run.runWasm(io, gpa, &.{
        wpath, "--call=simd_count_zero_u8(0)", "--json",
    }, &aw_err2.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_err2.written(), "E_RUN_ARITY") != null);

    // OOB dump -> E_RUN_DUMP_OOB
    var aw_err3: Io.Writer.Allocating = .init(gpa);
    defer aw_err3.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_run.runWasm(io, gpa, &.{
        wpath, "--dump=65530:16", "--out=" ++ dir ++ "/oob.bin", "--json",
    }, &aw_err3.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_err3.written(), "E_RUN_DUMP_OOB") != null);
}

test "hull-wasm-vm executes real Hull SIMD128 soa_simd.wasm kernels bit-exact over 250,007 rows" {
    const gpa = std.testing.allocator;
    const wasm_bytes = try emit_wasm.emitSoaWasmModule(gpa);
    defer gpa.free(wasm_bytes);

    var mod = try vm.Module.parse(gpa, wasm_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.initWithMinPages(gpa, &mod, 128); // 8 MiB
    defer inst.deinit();

    const n: usize = 250_007;
    const mem = inst.memorySlice();
    const flags_ptr: usize = 64;
    const x_ptr: usize = (flags_ptr + n + 63) & ~@as(usize, 63);
    const y_ptr: usize = x_ptr + n * 4 + 64;
    const vx_ptr: usize = y_ptr + n * 4 + 64;
    const vy_ptr: usize = vx_ptr + n * 4 + 64;
    const out_mm_ptr: usize = vy_ptr + n * 4 + 64;

    var seed: u32 = 0x9E3779B9;
    var ref_zero: i32 = 0;
    var ref_min: f32 = std.math.inf(f32);
    var ref_max: f32 = -std.math.inf(f32);
    for (0..n) |i| {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        const f: u8 = if ((seed & 3) == 0) 0 else @as(u8, @truncate((seed & 0xFF) | 1));
        mem[flags_ptr + i] = f;
        if (f == 0) ref_zero += 1;

        const fv: f32 = @as(f32, @floatFromInt(@as(i32, @intCast(seed % 200000)) - 100000)) / 13.75;
        std.mem.writeInt(u32, mem[x_ptr + i * 4 ..][0..4], @bitCast(fv), .little);
        std.mem.writeInt(u32, mem[y_ptr + i * 4 ..][0..4], @bitCast(-fv), .little);
        std.mem.writeInt(u32, mem[vx_ptr + i * 4 ..][0..4], @bitCast(@as(f32, 1.5)), .little);
        std.mem.writeInt(u32, mem[vy_ptr + i * 4 ..][0..4], @bitCast(@as(f32, -0.5)), .little);
        if (fv < ref_min) ref_min = fv;
        if (fv > ref_max) ref_max = fv;
    }

    // 1. simd_count_zero_u8
    const got_zero = (try inst.call("simd_count_zero_u8", &.{
        .{ .i32 = @intCast(flags_ptr) },
        .{ .i32 = @intCast(n) },
    })).?.i32;
    try std.testing.expectEqual(ref_zero, got_zero);

    // 2. simd_minmax_f32
    _ = try inst.call("simd_minmax_f32", &.{
        .{ .i32 = @intCast(x_ptr) },
        .{ .i32 = @intCast(n) },
        .{ .i32 = @intCast(out_mm_ptr) },
    });
    const got_min: f32 = @bitCast(std.mem.readInt(u32, mem[out_mm_ptr..][0..4], .little));
    const got_max: f32 = @bitCast(std.mem.readInt(u32, mem[out_mm_ptr + 4 ..][0..4], .little));
    try std.testing.expectEqual(ref_min, got_min);
    try std.testing.expectEqual(ref_max, got_max);

    // 3. simd_integrate_pos_f32 (x += vx * dt, y += vy * dt)
    const x0_before: f32 = @bitCast(std.mem.readInt(u32, mem[x_ptr..][0..4], .little));
    const xlast_before: f32 = @bitCast(std.mem.readInt(u32, mem[x_ptr + (n - 1) * 4 ..][0..4], .little));
    _ = try inst.call("simd_integrate_pos_f32", &.{
        .{ .i32 = @intCast(x_ptr) },
        .{ .i32 = @intCast(y_ptr) },
        .{ .i32 = @intCast(vx_ptr) },
        .{ .i32 = @intCast(vy_ptr) },
        .{ .i32 = @intCast(n) },
        .{ .f32 = 0.25 },
    });
    const x0_after: f32 = @bitCast(std.mem.readInt(u32, mem[x_ptr..][0..4], .little));
    const xlast_after: f32 = @bitCast(std.mem.readInt(u32, mem[x_ptr + (n - 1) * 4 ..][0..4], .little));
    try std.testing.expectEqual(x0_before + 1.5 * 0.25, x0_after);
    try std.testing.expectEqual(xlast_before + 1.5 * 0.25, xlast_after);
}

test "hull run frees everything on each allocation failure" {
    const io = std.testing.io;
    const dir = ".hull/test-cli-run-alloc";
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);
    const fpath = dir ++ "/counter.hull";
    try sys.writeFile(io, fpath, "hull Counter[4] {\n  val: i32\n}\n\naction bump(delta: i32) -> i32 {\n  Counter.val[0] = Counter.val[0] + delta\n  return Counter.val[0]\n}\n");

    const Case = struct { exit: u8, argv: []const []const u8 };
    const cases = [_]Case{
        .{ .exit = 0, .argv = &.{ fpath, "--call=bump(2)*3", "--call=bump(1)", "--bench=2", "--hash", "--dump=0:64", "--out=" ++ dir ++ "/mem.bin", "--json" } },
        .{ .exit = 1, .argv = &.{ fpath, "--call=bump(2)", "--call=no_such_fn" } },
    };
    for (cases) |case| {
        var fail_index: usize = 0;
        while (true) : (fail_index += 1) {
            var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = fail_index });
            var out: Io.Writer.Discarding = .init(&.{});
            const code = cmd_run.runWasm(io, failing.allocator(), case.argv, &out.writer, null) catch 1;
            try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
            if (!failing.has_induced_failure) {
                try std.testing.expectEqual(case.exit, code);
                break;
            }
        }
    }
}
