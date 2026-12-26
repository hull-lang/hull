//! Unit tests for `hull-wasm-vm` exact `TrapInfo` attribution (function index,
//! exported and `name`-section decoded names, PC, and trap kinds).

const std = @import("std");
const vm = @import("root.zig");
const helpers = @import("tests_wasm_vm.zig");

const gpa = std.testing.allocator;

test "TrapInfo records exact func_idx, exported name, pc, and trap kind across trap types" {
    // 1. UnreachableExecuted
    const b_unr = try helpers.makeSingleFuncWasm(&.{}, &.{}, &.{}, &.{0x00}, null);
    defer gpa.free(b_unr);
    var m_unr = try vm.Module.parse(gpa, b_unr);
    defer m_unr.deinit(gpa);
    var i_unr = try vm.Instance.init(gpa, &m_unr);
    defer i_unr.deinit();
    try std.testing.expect(i_unr.lastTrap() == null);
    try std.testing.expectError(error.UnreachableExecuted, i_unr.call("f", &.{}));
    const t_unr = i_unr.lastTrap().?;
    try std.testing.expectEqual(vm.TrapKind.unreachable_executed, t_unr.kind);
    try std.testing.expectEqual(@as(u32, 0), t_unr.func_idx);
    try std.testing.expectEqualStrings("f", t_unr.func_name.?);
    try std.testing.expectEqual(@as(u32, 0), t_unr.pc);

    // 2. IntegerDivideByZero and IntegerOverflow
    const b_div = try helpers.makeSingleFuncWasm(&.{ 0x7F, 0x7F }, &.{0x7F}, &.{}, &.{ 0x20, 0, 0x20, 1, 0x6D }, null);
    defer gpa.free(b_div);
    var m_div = try vm.Module.parse(gpa, b_div);
    defer m_div.deinit(gpa);
    var i_div = try vm.Instance.init(gpa, &m_div);
    defer i_div.deinit();

    try std.testing.expectError(error.IntegerDivideByZero, i_div.call("f", &.{ .{ .i32 = 9 }, .{ .i32 = 0 } }));
    const t_div = i_div.lastTrap().?;
    try std.testing.expectEqual(vm.TrapKind.integer_divide_by_zero, t_div.kind);
    try std.testing.expectEqualStrings("f", t_div.func_name.?);

    try std.testing.expectError(error.IntegerOverflow, i_div.call("f", &.{ .{ .i32 = std.math.minInt(i32) }, .{ .i32 = -1 } }));
    try std.testing.expectEqual(vm.TrapKind.integer_overflow, i_div.lastTrap().?.kind);

    // Successful call clears lastTrap()
    _ = try i_div.call("f", &.{ .{ .i32 = 10 }, .{ .i32 = 2 } });
    try std.testing.expect(i_div.lastTrap() == null);

    // 3. MemoryOutOfBounds
    const b_mem = try helpers.makeSingleFuncWasm(&.{0x7F}, &.{0x7F}, &.{}, &.{ 0x20, 0, 0x28, 2, 0 }, 1);
    defer gpa.free(b_mem);
    var m_mem = try vm.Module.parse(gpa, b_mem);
    defer m_mem.deinit(gpa);
    var i_mem = try vm.Instance.init(gpa, &m_mem);
    defer i_mem.deinit();
    try std.testing.expectError(error.MemoryOutOfBounds, i_mem.call("f", &.{.{ .i32 = 65536 }}));
    const t_mem = i_mem.lastTrap().?;
    try std.testing.expectEqual(vm.TrapKind.memory_out_of_bounds, t_mem.kind);
    try std.testing.expectEqual(@as(u32, 0), t_mem.func_idx);
    try std.testing.expectEqualStrings("f", t_mem.func_name.?);
}

test "TrapInfo attributes trap inside non-exported callee via Wasm `name` custom section" {
    // f0 (internal helper, named "inner_trap" via Wasm name section): unreachable
    // f1 (exported "outer"): call f0
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    try out.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });
    // Type section: t0 = () -> ()
    try helpers.appendSec(&out, 0x01, &.{ 1, 0x60, 0, 0 });
    // Function section: f0: t0, f1: t0
    try helpers.appendSec(&out, 0x03, &.{ 2, 0, 0 });
    // Export section: "outer" -> f1
    try helpers.appendSec(&out, 0x07, &.{ 1, 5, 'o', 'u', 't', 'e', 'r', 0x00, 1 });
    // Code section: f0 = unreachable, f1 = call 0
    try helpers.appendSec(&out, 0x0A, &.{
        2,
        3, 0, 0x00, 0x0B, // f0: unreachable
        4, 0, 0x10, 0, 0x0B, // f1: call 0
    });
    // Custom section "name": subsection 1 (func names): 1 entry -> func 0 = "inner_trap"
    const name_payload = [_]u8{
        4, 'n', 'a', 'm', 'e', // section name
        1, // subsection id = function names
        13, // subsection len: count(1) + idx(1) + name_len(1) + 10 chars = 13
        1, // 1 entry
        0, // func_idx 0
        10, 'i', 'n', 'n', 'e', 'r', '_', 't', 'r', 'a', 'p',
    };
    try helpers.appendSec(&out, 0x00, &name_payload);

    var mod = try vm.Module.parse(gpa, out.items);
    defer mod.deinit(gpa);
    try std.testing.expectEqualStrings("inner_trap", mod.funcName(0).?);
    try std.testing.expectEqualStrings("outer", mod.funcName(1).?);

    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();
    try std.testing.expectError(error.UnreachableExecuted, inst.call("outer", &.{}));
    const ti = inst.lastTrap().?;
    try std.testing.expectEqual(vm.TrapKind.unreachable_executed, ti.kind);
    try std.testing.expectEqual(@as(u32, 0), ti.func_idx);
    try std.testing.expectEqualStrings("inner_trap", ti.func_name.?);
}
