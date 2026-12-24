//! CLI integration tests for `hull shake` (static tree-shaking, VM trace-guided `call_indirect`
//! slot pruning with bit-exact parity verification, `.d.ts` output, `--json`, and error paths).

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const shake = @import("hull_wasm_shake");
const wr = shake.wasm_read;
const cmd_shake = @import("cmd_shake.zig");

/// Builds a self-contained Wasm 2.0 binary (no imports) with `call_indirect` over table 0
/// so `hull-wasm-vm` can trace live slots and verify bit-exact parity end-to-end.
fn buildIndirectDispatchWasm(gpa: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });

    var sec: std.ArrayList(u8) = .empty;
    defer sec.deinit(gpa);

    // Types: t0 = (i32)->(i32), t1 = (i32, i32)->(i32)
    try wr.writeU32(gpa, &sec, 2);
    try sec.appendSlice(gpa, &.{ 0x60, 1, 0x7F, 1, 0x7F });
    try sec.appendSlice(gpa, &.{ 0x60, 2, 0x7F, 0x7F, 1, 0x7F });
    try wr.writeSection(gpa, &out, 0x01, sec.items);

    // Functions:
    // f0: slot0_live(x) -> store x+10 to mem[0], return x+10 [t0]
    // f1: slot1_dead(x) -> big nop-padded dead branch [t0]
    // f2: dispatch(slot, x) -> call_indirect t0 (x, slot) [t1]
    // f3: unused_export(x) -> x + 1 [t0]
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 4);
    try sec.appendSlice(gpa, &.{ 0, 0, 1, 0 });
    try wr.writeSection(gpa, &out, 0x03, sec.items);

    // Table 0: funcref, min=4
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 1);
    try sec.appendSlice(gpa, &.{ 0x70, 0x00, 4 });
    try wr.writeSection(gpa, &out, 0x04, sec.items);

    // Memory 0: min=1
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 1);
    try sec.appendSlice(gpa, &.{ 0x00, 1 });
    try wr.writeSection(gpa, &out, 0x05, sec.items);

    // Exports: memory, dispatch (f2), unused_export (f3)
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 3);
    try wr.writeName(gpa, &sec, "memory");
    try sec.appendSlice(gpa, &.{ 0x02, 0 });
    try wr.writeName(gpa, &sec, "dispatch");
    try sec.appendSlice(gpa, &.{ 0x00, 2 });
    try wr.writeName(gpa, &sec, "unused_export");
    try sec.appendSlice(gpa, &.{ 0x00, 3 });
    try wr.writeSection(gpa, &out, 0x07, sec.items);

    // Element: active table 0, offset 0, funcs=[f0, f1]
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 1);
    try sec.appendSlice(gpa, &.{ 0x00, 0x41, 0, 0x0B, 2, 0, 1 });
    try wr.writeSection(gpa, &out, 0x09, sec.items);

    // Code
    sec.clearRetainingCapacity();
    try wr.writeU32(gpa, &sec, 4);
    // f0: i32.const 0; local.get 0; i32.const 10; i32.add; i32.store; local.get 0; i32.const 10; i32.add; end
    const b0 = [_]u8{ 0, 0x41, 0, 0x20, 0, 0x41, 10, 0x6A, 0x36, 2, 0, 0x20, 0, 0x41, 10, 0x6A, 0x0B };
    try wr.writeU32(gpa, &sec, b0.len);
    try sec.appendSlice(gpa, &b0);

    // f1 (dead, padded with 96 nops so pruning saves obvious bytes)
    var b1: std.ArrayList(u8) = .empty;
    defer b1.deinit(gpa);
    try b1.append(gpa, 0);
    for (0..96) |_| try b1.append(gpa, 0x01);
    try b1.appendSlice(gpa, &.{ 0x20, 0, 0x41, 42, 0x6A, 0x0B });
    try wr.writeU32(gpa, &sec, @intCast(b1.items.len));
    try sec.appendSlice(gpa, b1.items);

    // f2 (dispatch(slot, x)): local.get 1; local.get 0; call_indirect type 0 table 0; end
    const b2 = [_]u8{ 0, 0x20, 1, 0x20, 0, 0x11, 0, 0, 0x0B };
    try wr.writeU32(gpa, &sec, b2.len);
    try sec.appendSlice(gpa, &b2);

    // f3 (unused_export)
    const b3 = [_]u8{ 0, 0x20, 0, 0x41, 1, 0x6A, 0x0B };
    try wr.writeU32(gpa, &sec, b3.len);
    try sec.appendSlice(gpa, &b3);
    try wr.writeSection(gpa, &out, 0x0A, sec.items);

    return out.toOwnedSlice(gpa);
}

test "hull shake traces live call_indirect slots in hull-wasm-vm, verifies parity, and emits .wasm + .d.ts" {
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const dir = ".hull/test-shake-cli";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const raw = try buildIndirectDispatchWasm(gpa);
    defer gpa.free(raw);
    const in_path = dir ++ "/in.wasm";
    const out_path = dir ++ "/out.wasm";
    const dts_path = dir ++ "/out.d.ts";
    try sys.writeFile(io, in_path, raw);

    var aw: Io.Writer.Allocating = .init(gpa);
    defer aw.deinit();
    const rc = try cmd_shake.runShake(io, gpa, &.{
        in_path,
        "--keep=dispatch",
        "--trace-call=dispatch(0,7)",
        "--out=" ++ out_path,
        "--dts=" ++ dts_path,
        "--strip-custom",
        "--json",
    }, &aw.writer, null);
    try std.testing.expectEqual(@as(u8, 0), rc);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "\"verified_parity\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "\"stubs_emitted\":1") != null);
    try std.testing.expect(std.mem.indexOf(u8, aw.written(), "\"traced_slots\":1") != null);

    const out_bytes = try sys.readFileAlloc(io, gpa, out_path);
    defer gpa.free(out_bytes);
    try std.testing.expect(out_bytes.len + 70 < raw.len);

    const dts_bytes = try sys.readFileAlloc(io, gpa, dts_path);
    defer gpa.free(dts_bytes);
    try std.testing.expect(std.mem.indexOf(u8, dts_bytes, "readonly dispatch: (arg0: number, arg1: number) => number;") != null);
    try std.testing.expect(std.mem.indexOf(u8, dts_bytes, "unused_export") == null);

    // Reject missing --keep, unknown --keep export, and --trace-call of unkept export.
    var aw_bad1: Io.Writer.Allocating = .init(gpa);
    defer aw_bad1.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_shake.runShake(io, gpa, &.{ in_path, "--out=" ++ out_path }, &aw_bad1.writer, null));

    var aw_bad2: Io.Writer.Allocating = .init(gpa);
    defer aw_bad2.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_shake.runShake(io, gpa, &.{ in_path, "--keep=nope", "--out=" ++ out_path }, &aw_bad2.writer, null));

    var aw_bad3: Io.Writer.Allocating = .init(gpa);
    defer aw_bad3.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_shake.runShake(io, gpa, &.{ in_path, "--keep=dispatch", "--trace-call=unused_export(1)", "--out=" ++ out_path }, &aw_bad3.writer, null));

    // Kept export reaching call_indirect without --trace-call coverage fails closed (E_SHAKE_TRACE).
    var aw_bad4: Io.Writer.Allocating = .init(gpa);
    defer aw_bad4.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_shake.runShake(io, gpa, &.{ in_path, "--keep=dispatch,unused_export", "--trace-call=unused_export(1)", "--out=" ++ out_path, "--json" }, &aw_bad4.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_bad4.written(), "E_SHAKE_TRACE") != null);

    // JSON output escapes quotes cleanly and routes unwritable --out through JSON error contract.
    const quoted_out = dir ++ "/q\"x.wasm";
    var aw_q: Io.Writer.Allocating = .init(gpa);
    defer aw_q.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_shake.runShake(io, gpa, &.{ in_path, "--keep=dispatch", "--out=" ++ quoted_out, "--json" }, &aw_q.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_q.written(), "q\\\"x.wasm") != null);

    var aw_io: Io.Writer.Allocating = .init(gpa);
    defer aw_io.deinit();
    try std.testing.expectEqual(@as(u8, 1), try cmd_shake.runShake(io, gpa, &.{ in_path, "--keep=dispatch", "--out=" ++ in_path ++ "/child.wasm", "--json" }, &aw_io.writer, null));
    try std.testing.expect(std.mem.indexOf(u8, aw_io.written(), "E_SHAKE_IO") != null);
}

test "hull shake --keep=<fn> automatically retains matching @tune accessor exports and drops unkept @tune accessors" {
    const cmd_build = @import("cmd_build.zig");
    const vm = @import("hull_wasm_vm");
    const io, const gpa = .{ std.testing.io, std.testing.allocator };
    const dir = ".hull/test-shake-tune-cli";
    sys.deleteTreeBestEffort(io, dir);
    defer sys.deleteTreeBestEffort(io, dir);
    try sys.ensureDir(io, dir);

    const hull_path = dir ++ "/sim.hull";
    try sys.writeFile(io, hull_path,
        \\hull A[64] {
        \\  x: [64]f32
        \\  y: [64]f32
        \\}
        \\@tune(tile: [32, 0], unroll: [1, 2])
        \\fn helper_x(n: u32) {
        \\  for i in 0..n { A.x[i] += 1.0 }
        \\}
        \\pub action driver(n: u32) {
        \\  helper_x(n)
        \\}
        \\@tune(tile: [32, 0], unroll: [1, 2])
        \\pub action step(n: u32) {
        \\  for i in 0..n { A.x[i] += 1.0 }
        \\}
        \\@tune(tile: [32, 0], unroll: [1, 2])
        \\pub action other(n: u32) {
        \\  for i in 0..n { A.y[i] += 2.0 }
        \\}
        \\
    );

    var aw_bld: Io.Writer.Allocating = .init(gpa);
    defer aw_bld.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_build.runBuild(io, gpa, &.{ hull_path, "--target=wasm", "--out=" ++ dir ++ "/dist" }, &aw_bld.writer, null));

    // 1. Direct keep (`--keep=step`): retains `step` accessors, strips `other` and `helper_x` accessors.
    const out_wasm = dir ++ "/shaken.wasm";
    var aw_shk: Io.Writer.Allocating = .init(gpa);
    defer aw_shk.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_shake.runShake(io, gpa, &.{
        dir ++ "/dist/program.wasm",
        "--keep=step",
        "--out=" ++ out_wasm,
        "--json",
    }, &aw_shk.writer, null));

    const shaken_bytes = try sys.readFileAlloc(io, gpa, out_wasm);
    defer gpa.free(shaken_bytes);
    var mod = try vm.Module.parse(gpa, shaken_bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    _ = try inst.call("__hull_set_tune_tile_step", &.{.{ .i32 = 32 }});
    _ = try inst.call("__hull_set_tune_unroll_step", &.{.{ .i32 = 1 }});
    try std.testing.expectEqual(@as(i32, 32), (try inst.call("__hull_get_tune_tile_step", &.{})).?.i32);
    try std.testing.expectEqual(@as(i32, 1), (try inst.call("__hull_get_tune_unroll_step", &.{})).?.i32);
    _ = try inst.call("step", &.{.{ .i32 = 16 }});

    try std.testing.expectError(error.ExportNotFound, mod.findExportFunc("other"));
    try std.testing.expectError(error.ExportNotFound, mod.findExportFunc("__hull_set_tune_tile_other"));
    try std.testing.expectError(error.ExportNotFound, mod.findExportFunc("__hull_get_tune_tile_other"));
    try std.testing.expectError(error.ExportNotFound, mod.findExportFunc("__hull_set_tune_unroll_other"));
    try std.testing.expectError(error.ExportNotFound, mod.findExportFunc("__hull_get_tune_unroll_other"));
    try std.testing.expectError(error.ExportNotFound, mod.findExportFunc("__hull_set_tune_tile_helper_x"));

    // 2. Transitive keep (`--keep=driver` calling private `@tune fn helper_x`): retains `helper_x` accessors!
    const out_drv = dir ++ "/shaken-driver.wasm";
    var aw_drv: Io.Writer.Allocating = .init(gpa);
    defer aw_drv.deinit();
    try std.testing.expectEqual(@as(u8, 0), try cmd_shake.runShake(io, gpa, &.{
        dir ++ "/dist/program.wasm",
        "--keep=driver",
        "--out=" ++ out_drv,
        "--json",
    }, &aw_drv.writer, null));

    const drv_bytes = try sys.readFileAlloc(io, gpa, out_drv);
    defer gpa.free(drv_bytes);
    var dmod = try vm.Module.parse(gpa, drv_bytes);
    defer dmod.deinit(gpa);
    var dinst = try vm.Instance.init(gpa, &dmod);
    defer dinst.deinit();
    _ = try dinst.call("__hull_set_tune_tile_helper_x", &.{.{ .i32 = 32 }});
    _ = try dinst.call("__hull_set_tune_unroll_helper_x", &.{.{ .i32 = 2 }});
    try std.testing.expectEqual(@as(i32, 32), (try dinst.call("__hull_get_tune_tile_helper_x", &.{})).?.i32);
    try std.testing.expectEqual(@as(i32, 2), (try dinst.call("__hull_get_tune_unroll_helper_x", &.{})).?.i32);
    _ = try dinst.call("driver", &.{.{ .i32 = 16 }});
    try std.testing.expectError(error.ExportNotFound, dmod.findExportFunc("__hull_set_tune_tile_step"));
    try std.testing.expectError(error.ExportNotFound, dmod.findExportFunc("__hull_set_tune_tile_other"));
}
