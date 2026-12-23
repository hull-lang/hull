//! Comprehensive tests for pure Layer 1 `hull-wasm-shake`.
//! Validates every rewritten `.wasm` with live Node `WebAssembly.validate` + execution parity,
//! plus zero-leak checks under `std.testing.allocator`.

const std = @import("std");
const shake = @import("root.zig");
const wr = @import("wasm_read.zig");

fn runNodeScript(stdin_data: []const u8) !void {
    var child = try std.process.spawn(std.testing.io, .{
        .argv = &.{ "node", "--input-type=module" },
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    errdefer child.kill(std.testing.io);

    if (child.stdin) |*sf| {
        var wbuf: [4096]u8 = undefined;
        var w = sf.writer(std.testing.io, &wbuf);
        try w.interface.writeAll(stdin_data);
        try w.interface.flush();
        sf.close(std.testing.io);
        child.stdin = null;
    }

    var err_buf: [4096]u8 = undefined;
    var err_len: usize = 0;
    if (child.stderr) |*ef| {
        var rbuf: [1024]u8 = undefined;
        var r = ef.reader(std.testing.io, &rbuf);
        err_len = r.interface.readSliceShort(&err_buf) catch 0;
    }

    const term = try child.wait(std.testing.io);
    if (term != .exited or term.exited != 0) {
        std.debug.print("node stderr: {s}\n", .{err_buf[0..err_len]});
        return error.NodeExecutionFailed;
    }
}

fn appendBytesArrayJs(gpa: std.mem.Allocator, out: *std.ArrayList(u8), name: []const u8, bytes: []const u8) !void {
    try out.print(gpa, "const {s} = new Uint8Array([", .{name});
    for (bytes, 0..) |b, i| {
        if (i > 0) try out.append(gpa, ',');
        try out.print(gpa, "{d}", .{b});
    }
    try out.appendSlice(gpa, "]);\n");
}

/// Builds a synthetic Wasm 2.0 + SIMD128 binary exercising imports, globals, call_indirect,
/// tables, active element segments, data + data_count, SIMD128 ops, bulk memory, and dead code.
fn buildRichTestModule(gpa: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });

    var sec: std.ArrayList(u8) = .empty;
    defer sec.deinit(gpa);

    // Type section:
    // t0: (i32) -> (i32)
    // t1: (i32, i32) -> (i32)
    // t2: () -> (f64)  [dead type, used only by dead_export]
    // t3: () -> ()
    try wr.writeU32(gpa, &sec, 4);
    try sec.appendSlice(gpa, &.{ 0x60, 1, 0x7F, 1, 0x7F });
    try sec.appendSlice(gpa, &.{ 0x60, 2, 0x7F, 0x7F, 1, 0x7F });
    try sec.appendSlice(gpa, &.{ 0x60, 0, 1, 0x7C });
    try sec.appendSlice(gpa, &.{ 0x60, 0, 0 });
    try wr.writeSection(gpa, &out, 0x01, sec.items);

    // Import section: func 0 = env.host_add : t1
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 1);
    try wr.writeName(gpa, &sec, "env");
    try wr.writeName(gpa, &sec, "host_add");
    try sec.appendSlice(gpa, &.{ 0x00, 0x01 }); // func, type 1
    try wr.writeSection(gpa, &out, 0x02, sec.items);

    // Function section (defined funcs 1..7):
    // f1 (def 0): live_helper(x) -> x + g1 [t0]
    // f2 (def 1): dead_helper(x) -> x + g0 [t0]
    // f3 (def 2): table_slot0(x) -> live_helper(x) + 10 [t0]
    // f4 (def 3): table_slot1_dead(x) -> dead_helper(x) + 99 [t0]
    // f5 (def 4): dispatch(slot, x) -> call_indirect t0 (x, slot) + host_add(x, 1) [t1]
    // f6 (def 5): dead_export() -> f64.const 3.5 [t2]
    // f7 (def 6): simd_sum() -> loads v128 from mem[0], adds v128.const, stores to mem[16], returns mem[16] [t3] -> make t0
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 7);
    try sec.appendSlice(gpa, &.{ 0, 0, 0, 0, 1, 2, 0 });
    try wr.writeSection(gpa, &out, 0x03, sec.items);

    // Table section: 1 funcref table, min=4
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 1);
    try sec.appendSlice(gpa, &.{ 0x70, 0x00, 4 });
    try wr.writeSection(gpa, &out, 0x04, sec.items);

    // Memory section: 1 memory, min=1
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 1);
    try sec.appendSlice(gpa, &.{ 0x00, 1 });
    try wr.writeSection(gpa, &out, 0x05, sec.items);

    // Global section:
    // g0: dead mut i32 = 77
    // g1: live imm i32 = 5
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 2);
    try sec.appendSlice(gpa, &.{ 0x7F, 0x01, 0x41, 77, 0x0B });
    try sec.appendSlice(gpa, &.{ 0x7F, 0x00, 0x41, 5, 0x0B });
    try wr.writeSection(gpa, &out, 0x06, sec.items);

    // Export section: memory, dispatch (f5), dead_export (f6), simd_sum (f7)
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 4);
    try wr.writeName(gpa, &sec, "memory");
    try sec.appendSlice(gpa, &.{ 0x02, 0 });
    try wr.writeName(gpa, &sec, "dispatch");
    try sec.appendSlice(gpa, &.{ 0x00, 5 });
    try wr.writeName(gpa, &sec, "dead_export");
    try sec.appendSlice(gpa, &.{ 0x00, 6 });
    try wr.writeName(gpa, &sec, "simd_sum");
    try sec.appendSlice(gpa, &.{ 0x00, 7 });
    try wr.writeSection(gpa, &out, 0x07, sec.items);

    // Element section: active flags=0, offset=i32.const 1, funcs=[f3, f4] -> slots 1 and 2
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 1);
    try sec.appendSlice(gpa, &.{ 0x00, 0x41, 1, 0x0B, 2, 3, 4 });
    try wr.writeSection(gpa, &out, 0x09, sec.items);

    // DataCount section: 1 data segment
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 1);
    try wr.writeSection(gpa, &out, 0x0C, sec.items);

    // Code section (7 bodies)
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 7);
    // f1: local.get 0; global.get 1; i32.add; end
    const b1 = [_]u8{ 0, 0x20, 0, 0x23, 1, 0x6A, 0x0B };
    try wr.writeU32(gpa, &sec, b1.len);
    try sec.appendSlice(gpa, &b1);
    // f2 (dead): local.get 0; global.get 0; i32.add; end (padded with nops so pruning saves obvious bytes)
    var b2: std.ArrayList(u8) = .empty;
    defer b2.deinit(gpa);
    try b2.append(gpa, 0);
    for (0..64) |_| try b2.append(gpa, 0x01); // nop padding
    try b2.appendSlice(gpa, &.{ 0x20, 0, 0x23, 0, 0x6A, 0x0B });
    try wr.writeU32(gpa, &sec, @intCast(b2.items.len));
    try sec.appendSlice(gpa, b2.items);
    // f3 (table slot 1): local.get 0; call f1; i32.const 10; i32.add; end
    const b3 = [_]u8{ 0, 0x20, 0, 0x10, 1, 0x41, 10, 0x6A, 0x0B };
    try wr.writeU32(gpa, &sec, b3.len);
    try sec.appendSlice(gpa, &b3);
    // f4 (table slot 2): local.get 0; call f2; i32.const 99; i32.add; end
    const b4 = [_]u8{ 0, 0x20, 0, 0x10, 2, 0x41, 0xE3, 0x00, 0x6A, 0x0B };
    try wr.writeU32(gpa, &sec, b4.len);
    try sec.appendSlice(gpa, &b4);
    // f5 (dispatch(slot, x)): local.get 1; local.get 0; call_indirect t0 table 0; local.get 1; i32.const 1; call f0; i32.add; end
    const b5 = [_]u8{ 0, 0x20, 1, 0x20, 0, 0x11, 0, 0, 0x20, 1, 0x41, 1, 0x10, 0, 0x6A, 0x0B };
    try wr.writeU32(gpa, &sec, b5.len);
    try sec.appendSlice(gpa, &b5);
    // f6 (dead_export): f64.const 0; end
    const b6 = [_]u8{ 0, 0x44, 0, 0, 0, 0, 0, 0, 0, 0, 0x0B };
    try wr.writeU32(gpa, &sec, b6.len);
    try sec.appendSlice(gpa, &b6);
    // f7 (simd_sum(x)): v128.load(0); v128.const [1,0,0,0,...]; i32x4.add (0xFD 0xAE 0x01); i32x4.extract_lane 0 (0xFD 0x1B 0); local.get 0; i32.add; end
    const b7 = [_]u8{
        0,
        0x41, 0, 0xFD, 0x00, 0x02, 0x00, // v128.load align=2 offset=0
        0xFD, 0x0C, 1, 0, 0, 0, 2, 0, 0, 0, 3, 0, 0, 0, 4, 0, 0, 0, // v128.const
        0xFD, 0xAE, 0x01, // i32x4.add
        0xFD, 0x1B, 0x00, // i32x4.extract_lane 0
        0x20, 0, 0x6A, 0x0B,
    };
    try wr.writeU32(gpa, &sec, b7.len);
    try sec.appendSlice(gpa, &b7);
    try wr.writeSection(gpa, &out, 0x0A, sec.items);

    // Data section: active mem 0, offset 0, 16 bytes with i32(10) in lane 0
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 1);
    try sec.appendSlice(gpa, &.{ 0x00, 0x41, 0, 0x0B, 16, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0 });
    try wr.writeSection(gpa, &out, 0x0B, sec.items);

    // Custom "name" section (must be dropped when reindexed) + custom "meta" section
    sec.clearRetainingCapacity();
    try wr.writeName(gpa, &sec, "name");
    try sec.appendSlice(gpa, &.{ 1, 2, 3, 4 });
    try wr.writeSection(gpa, &out, 0x00, sec.items);

    sec.clearRetainingCapacity();
    try wr.writeName(gpa, &sec, "meta");
    try sec.appendSlice(gpa, "ok");
    try wr.writeSection(gpa, &out, 0x00, sec.items);

    return out.toOwnedSlice(gpa);
}

test "static shakeWasm prunes dead exports, types, globals, and keeps indirect table targets intact" {
    const gpa = std.testing.allocator;
    const raw = try buildRichTestModule(gpa);
    defer gpa.free(raw);

    var res = try shake.shakeWasm(gpa, raw, .{
        .keep_exports = &.{ "dispatch", "simd_sum" },
    });
    defer res.deinit(gpa);

    try std.testing.expect(res.wasm_bytes.len < raw.len);
    try std.testing.expectEqual(@as(u32, 0), res.stats.stubs_emitted);
    // dead_export (f6) and its type t2 (()->f64) and dead unused t3 (()->()) are pruned.
    try std.testing.expectEqual(@as(u32, 6), res.stats.funcs_after);
    try std.testing.expectEqual(@as(u32, 2), res.stats.types_after);
    try std.testing.expect(std.mem.indexOf(u8, res.dts, "readonly dispatch: (arg0: number, arg1: number) => number;") != null);
    try std.testing.expect(std.mem.indexOf(u8, res.dts, "readonly simd_sum: (arg0: number) => number;") != null);
    try std.testing.expect(std.mem.indexOf(u8, res.dts, "readonly memory: WebAssembly.Memory;") != null);
    try std.testing.expect(std.mem.indexOf(u8, res.dts, "dead_export") == null);

    var js: std.ArrayList(u8) = .empty;
    defer js.deinit(gpa);
    try js.appendSlice(gpa, "import assert from 'node:assert/strict';\n");
    try appendBytesArrayJs(gpa, &js, "orig", raw);
    try appendBytesArrayJs(gpa, &js, "shaken", res.wasm_bytes);
    try js.appendSlice(gpa,
        \\assert.equal(WebAssembly.validate(orig), true);
        \\assert.equal(WebAssembly.validate(shaken), true);
        \\const imp = { env: { host_add: (a, b) => a + b } };
        \\const o = new WebAssembly.Instance(new WebAssembly.Module(orig), imp).exports;
        \\const s = new WebAssembly.Instance(new WebAssembly.Module(shaken), imp).exports;
        \\assert.deepEqual(Object.keys(s).sort(), ["dispatch", "memory", "simd_sum"]);
        \\assert.equal(s.dispatch(1, 7), o.dispatch(1, 7));
        \\assert.equal(s.dispatch(2, 7), o.dispatch(2, 7));
        \\assert.equal(s.simd_sum(5), o.simd_sum(5));
        \\assert.equal(s.simd_sum(5), 16);
        \\
    );
    try runNodeScript(js.items);
}

test "trace-guided shakeWasm stubs uncalled call_indirect slots with unreachable while preserving exact slot indices" {
    const gpa = std.testing.allocator;
    const raw = try buildRichTestModule(gpa);
    defer gpa.free(raw);

    // Trace observed only table 0 slot 1 (f3); slot 2 (f4 -> f2 -> g0) is pruned & stubbed!
    var res = try shake.shakeWasm(gpa, raw, .{
        .keep_exports = &.{"dispatch"},
        .strip_custom = true,
        .traced_table_slots = &.{.{ .table_idx = 0, .slot_idx = 1 }},
    });
    defer res.deinit(gpa);

    try std.testing.expect(res.wasm_bytes.len + 70 < raw.len);
    try std.testing.expectEqual(@as(u32, 1), res.stats.stubs_emitted);
    // Surviving defined funcs: f1 (live_helper), f3 (slot 1), f5 (dispatch), + 1 trap stub = 4
    try std.testing.expectEqual(@as(u32, 4), res.stats.funcs_after);
    // Dead global g0 pruned; only g1 survives!
    try std.testing.expectEqual(@as(u32, 1), res.stats.globals_after);

    var js: std.ArrayList(u8) = .empty;
    defer js.deinit(gpa);
    try js.appendSlice(gpa, "import assert from 'node:assert/strict';\n");
    try appendBytesArrayJs(gpa, &js, "orig", raw);
    try appendBytesArrayJs(gpa, &js, "shaken", res.wasm_bytes);
    try js.appendSlice(gpa,
        \\assert.equal(WebAssembly.validate(shaken), true);
        \\const imp = { env: { host_add: (a, b) => a + b } };
        \\const o = new WebAssembly.Instance(new WebAssembly.Module(orig), imp).exports;
        \\const s = new WebAssembly.Instance(new WebAssembly.Module(shaken), imp).exports;
        \\assert.deepEqual(Object.keys(s).sort(), ["dispatch", "memory"]);
        \\// Live slot 1 executes identically at its original index 1!
        \\assert.equal(s.dispatch(1, 7), o.dispatch(1, 7));
        \\// Uncalled slot 2 traps deterministically with unreachable!
        \\assert.throws(() => s.dispatch(2, 7), WebAssembly.RuntimeError);
        \\
    );
    try runNodeScript(js.items);
}

test "shakeWasm fails closed on unknown keep export and malformed wasm binaries" {
    const gpa = std.testing.allocator;
    const raw = try buildRichTestModule(gpa);
    defer gpa.free(raw);

    try std.testing.expectError(
        error.UnknownKeepExport,
        shake.shakeWasm(gpa, raw, .{ .keep_exports = &.{"not_an_export"} }),
    );
    try std.testing.expectError(
        error.InvalidWasmMagic,
        shake.shakeWasm(gpa, "not wasm", .{ .keep_exports = &.{} }),
    );
    try std.testing.expectError(
        error.UnexpectedEof,
        shake.shakeWasm(gpa, raw[0 .. raw.len / 2], .{ .keep_exports = &.{"dispatch"} }),
    );
}
