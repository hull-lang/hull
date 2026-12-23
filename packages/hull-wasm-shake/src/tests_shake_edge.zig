//! Edge-case & OOM tests for `hull-wasm-shake`:
//! - `ref.func` surviving after its declaring export is pruned (appends declarative elem segment)
//! - Pinned exported tables under trace mode
//! - Stale `.debug_*` custom section stripping
//! - Strict `.d.ts` escaping & `WebAssembly.Global<"anyfunc">`
//! - Allocation-failure injection (`std.testing.FailingAllocator`) with zero leaks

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

fn appendBytesJs(gpa: std.mem.Allocator, out: *std.ArrayList(u8), name: []const u8, bytes: []const u8) !void {
    try out.print(gpa, "const {s} = new Uint8Array([", .{name});
    for (bytes, 0..) |b, i| {
        if (i > 0) try out.append(gpa, ',');
        try out.print(gpa, "{d}", .{b});
    }
    try out.appendSlice(gpa, "]);\n");
}

test "ref.func whose declaring export is pruned gets a trailing declarative elem segment and passes V8 WebAssembly.validate" {
    const gpa = std.testing.allocator;
    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(gpa);
    try raw.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });

    var sec: std.ArrayList(u8) = .empty;
    defer sec.deinit(gpa);

    // Types: t0 = ()->i32, t1 = ()->funcref
    try wr.writeU32(gpa, &sec, 2);
    try sec.appendSlice(gpa, &.{ 0x60, 0, 1, 0x7F });
    try sec.appendSlice(gpa, &.{ 0x60, 0, 1, 0x70 });
    try wr.writeSection(gpa, &raw, 0x01, sec.items);

    // Funcs: f0 (cb: t0), f1 (getcb: t1)
    sec.clearRetainingCapacity();
    try sec.appendSlice(gpa, &.{ 2, 0, 1 });
    try wr.writeSection(gpa, &raw, 0x03, sec.items);

    // Exports: cb (f0 - only declaration of f0!), getcb (f1)
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 2);
    try wr.writeName(gpa, &sec, "cb");
    try sec.appendSlice(gpa, &.{ 0x00, 0 });
    try wr.writeName(gpa, &sec, "getcb");
    try sec.appendSlice(gpa, &.{ 0x00, 1 });
    try wr.writeSection(gpa, &raw, 0x07, sec.items);

    // Code: f0 returns 42; f1 executes ref.func 0
    sec.clearRetainingCapacity();
    try sec.appendSlice(gpa, &.{ 2, 4, 0, 0x41, 42, 0x0B, 4, 0, 0xD2, 0, 0x0B });
    try wr.writeSection(gpa, &raw, 0x0A, sec.items);

    // Custom .debug_info section (must be dropped when indices/sections change)
    sec.clearRetainingCapacity();
    try wr.writeName(gpa, &sec, ".debug_info");
    for (0..64) |_| try sec.append(gpa, 0xAA);
    try wr.writeSection(gpa, &raw, 0x00, sec.items);

    var res = try shake.shakeWasm(gpa, raw.items, .{ .keep_exports = &.{"getcb"} });
    defer res.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, res.wasm_bytes, ".debug_info") == null);

    var js: std.ArrayList(u8) = .empty;
    defer js.deinit(gpa);
    try js.appendSlice(gpa, "import assert from 'node:assert/strict';\n");
    try appendBytesJs(gpa, &js, "orig", raw.items);
    try appendBytesJs(gpa, &js, "shaken", res.wasm_bytes);
    try js.appendSlice(gpa,
        \\assert.equal(WebAssembly.validate(orig), true);
        \\assert.equal(WebAssembly.validate(shaken), true);
        \\const inst = new WebAssembly.Instance(new WebAssembly.Module(shaken));
        \\assert.equal(inst.exports.getcb()(), 42);
        \\
    );
    try runNodeScript(js.items);
}

test "trace mode preserves all slots of a kept exported table and does not stub already-live functions" {
    const gpa = std.testing.allocator;
    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(gpa);
    try raw.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });

    var sec: std.ArrayList(u8) = .empty;
    defer sec.deinit(gpa);

    try sec.appendSlice(gpa, &.{ 1, 0x60, 0, 1, 0x7F }); // t0: ()->i32
    try wr.writeSection(gpa, &raw, 0x01, sec.items);
    sec.clearRetainingCapacity();
    try sec.appendSlice(gpa, &.{ 2, 0, 0 }); // f0, f1
    try wr.writeSection(gpa, &raw, 0x03, sec.items);
    sec.clearRetainingCapacity();
    try sec.appendSlice(gpa, &.{ 1, 0x70, 0x00, 2 }); // table 0: funcref min=2
    try wr.writeSection(gpa, &raw, 0x04, sec.items);
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 2);
    try wr.writeName(gpa, &sec, "a");
    try sec.appendSlice(gpa, &.{ 0x00, 0 });
    try wr.writeName(gpa, &sec, "tbl");
    try sec.appendSlice(gpa, &.{ 0x01, 0 });
    try wr.writeSection(gpa, &raw, 0x07, sec.items);
    sec.clearRetainingCapacity();
    try sec.appendSlice(gpa, &.{ 1, 0x00, 0x41, 0, 0x0B, 2, 0, 1 }); // slots 0=f0, 1=f1
    try wr.writeSection(gpa, &raw, 0x09, sec.items);
    sec.clearRetainingCapacity();
    try sec.appendSlice(gpa, &.{ 2, 4, 0, 0x41, 11, 0x0B, 4, 0, 0x41, 22, 0x0B });
    try wr.writeSection(gpa, &raw, 0x0A, sec.items);

    var res = try shake.shakeWasm(gpa, raw.items, .{
        .keep_exports = &.{ "a", "tbl" },
        .traced_table_slots = &.{.{ .table_idx = 0, .slot_idx = 0 }},
    });
    defer res.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 0), res.stats.stubs_emitted);

    var js: std.ArrayList(u8) = .empty;
    defer js.deinit(gpa);
    try js.appendSlice(gpa, "import assert from 'node:assert/strict';\n");
    try appendBytesJs(gpa, &js, "shaken", res.wasm_bytes);
    try js.appendSlice(gpa,
        \\assert.equal(WebAssembly.validate(shaken), true);
        \\const ex = new WebAssembly.Instance(new WebAssembly.Module(shaken)).exports;
        \\assert.equal(ex.a(), 11);
        \\assert.equal(ex.tbl.get(1)(), 22);
        \\
    );
    try runNodeScript(js.items);
}

test "dts_emit escapes control chars and uses WebAssembly.Global<anyfunc> for funcref" {
    const gpa = std.testing.allocator;
    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(gpa);
    try raw.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });

    var sec: std.ArrayList(u8) = .empty;
    defer sec.deinit(gpa);
    // Global 0: imm funcref = ref.null funcref
    try sec.appendSlice(gpa, &.{ 1, 0x70, 0x00, 0xD0, 0x70, 0x0B });
    try wr.writeSection(gpa, &raw, 0x06, sec.items);
    // Export with newline in name
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 1);
    try wr.writeName(gpa, &sec, "g\n1");
    try sec.appendSlice(gpa, &.{ 0x03, 0 });
    try wr.writeSection(gpa, &raw, 0x07, sec.items);

    const dts = try shake.emitDtsFromWasm(gpa, raw.items);
    defer gpa.free(dts);
    try std.testing.expect(std.mem.indexOf(u8, dts, "\"g\\n1\": WebAssembly.Global<\"anyfunc\">;") != null);
}

test "shakeWasm frees all memory cleanly on every OOM allocation failure" {
    const gpa = std.testing.allocator;
    var raw: std.ArrayList(u8) = .empty;
    defer raw.deinit(gpa);
    try raw.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });
    var sec: std.ArrayList(u8) = .empty;
    defer sec.deinit(gpa);
    try sec.appendSlice(gpa, &.{ 1, 0x60, 0, 1, 0x7F });
    try wr.writeSection(gpa, &raw, 0x01, sec.items);
    sec.clearRetainingCapacity();
    try sec.appendSlice(gpa, &.{ 2, 0, 0 });
    try wr.writeSection(gpa, &raw, 0x03, sec.items);
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 1);
    try wr.writeName(gpa, &sec, "ok");
    try sec.appendSlice(gpa, &.{ 0x00, 0 });
    try wr.writeSection(gpa, &raw, 0x07, sec.items);
    sec.clearRetainingCapacity();
    try sec.appendSlice(gpa, &.{ 2, 4, 0, 0x41, 7, 0x0B, 4, 0, 0x41, 9, 0x0B });
    try wr.writeSection(gpa, &raw, 0x0A, sec.items);

    var fail_index: usize = 0;
    while (true) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(gpa, .{ .fail_index = fail_index });
        if (shake.shakeWasm(failing.allocator(), raw.items, .{ .keep_exports = &.{"ok"} })) |*r| {
            var mut_r = r.*;
            mut_r.deinit(failing.allocator());
        } else |_| {}
        try std.testing.expectEqual(failing.allocated_bytes, failing.freed_bytes);
        if (!failing.has_induced_failure) break;
    }
}

test "findUntracedIndirectExport catches kept exported table reaching unpinned call_indirect and padded LEB drops .debug_info" {
    const gpa = std.testing.allocator;
    // 1) Exported table 1 contains a function that calls call_indirect on unpinned table 0
    var mod_raw: std.ArrayList(u8) = .empty;
    defer mod_raw.deinit(gpa);
    try mod_raw.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });
    var sec: std.ArrayList(u8) = .empty;
    defer sec.deinit(gpa);
    try sec.appendSlice(gpa, &.{ 1, 0x60, 0, 1, 0x7F }); // t0: ()->i32
    try wr.writeSection(gpa, &mod_raw, 0x01, sec.items);
    sec.clearRetainingCapacity();
    try sec.appendSlice(gpa, &.{ 2, 0, 0 }); // f0 (returns 7), f1 (call_indirect tbl 0 slot 0)
    try wr.writeSection(gpa, &mod_raw, 0x03, sec.items);
    sec.clearRetainingCapacity();
    try sec.appendSlice(gpa, &.{ 2, 0x70, 0x00, 1, 0x70, 0x00, 1 }); // tbl0, tbl1
    try wr.writeSection(gpa, &mod_raw, 0x04, sec.items);
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 2);
    try wr.writeName(gpa, &sec, "d");
    try sec.appendSlice(gpa, &.{ 0x00, 0 });
    try wr.writeName(gpa, &sec, "tbl1");
    try sec.appendSlice(gpa, &.{ 0x01, 1 });
    try wr.writeSection(gpa, &mod_raw, 0x07, sec.items);
    sec.clearRetainingCapacity();
    try sec.appendSlice(gpa, &.{ 2, 0x00, 0x41, 0, 0x0B, 1, 0, 0x02, 1, 0x41, 0, 0x0B, 0x00, 1, 1 });
    try wr.writeSection(gpa, &mod_raw, 0x09, sec.items);
    sec.clearRetainingCapacity();
    try sec.appendSlice(gpa, &.{ 2, 4, 0, 0x41, 7, 0x0B, 7, 0, 0x41, 0, 0x11, 0, 0, 0x0B });
    try wr.writeSection(gpa, &mod_raw, 0x0A, sec.items);

    const untraced = try shake.findUntracedIndirectExport(gpa, mod_raw.items, &.{ "d", "tbl1" }, &.{"d"});
    try std.testing.expect(untraced != null);
    try std.testing.expectEqualStrings("tbl1", untraced.?);

    // 2) Padded LEB in code body shifts byte offsets even when counts are unchanged -> drops .debug_info
    var leb_raw: std.ArrayList(u8) = .empty;
    defer leb_raw.deinit(gpa);
    try leb_raw.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });
    sec.clearRetainingCapacity();
    try sec.appendSlice(gpa, &.{ 1, 0x60, 0, 1, 0x7F });
    try wr.writeSection(gpa, &leb_raw, 0x01, sec.items);
    sec.clearRetainingCapacity();
    try sec.appendSlice(gpa, &.{ 1, 0 });
    try wr.writeSection(gpa, &leb_raw, 0x03, sec.items);
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 1);
    try wr.writeName(gpa, &sec, "f");
    try sec.appendSlice(gpa, &.{ 0x00, 0 });
    try wr.writeSection(gpa, &leb_raw, 0x07, sec.items);
    sec.clearRetainingCapacity();
    // Padded 2-byte LEB for `call 0`? Use `block (type 0)` with padded s33 or `call` -> `i32.const 1; drop; call 0`
    // Use `call` with 2-byte padded u32 LEB (0x80, 0x00) inside dead branch: i32.const 1; if (void) call 0; drop; end; i32.const 7
    try sec.appendSlice(gpa, &.{ 1, 13, 0, 0x41, 0, 0x04, 0x40, 0x10, 0x80, 0x00, 0x1A, 0x0B, 0x41, 7, 0x0B });
    try wr.writeSection(gpa, &leb_raw, 0x0A, sec.items);
    sec.clearRetainingCapacity();
    try wr.writeName(gpa, &sec, ".debug_info");
    try sec.appendSlice(gpa, &.{ 1, 2, 3, 4 });
    try wr.writeSection(gpa, &leb_raw, 0x00, sec.items);

    var res = try shake.shakeWasm(gpa, leb_raw.items, .{ .keep_exports = &.{"f"} });
    defer res.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, res.wasm_bytes, ".debug_info") == null);
}
