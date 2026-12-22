//! Hostile input, allocation failure, and trap recovery: nothing may leak or corrupt.

const std = @import("std");
const vm = @import("root.zig");
const base = @import("tests_wasm_vm.zig");

const gpa = std.testing.allocator;

/// Two functions, a memory, globals, exports, and data. `run(n)` recurses `n` times
/// through 512-byte frames, then grows memory by one page and returns `n`.
fn richModule(a: std.mem.Allocator) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(a);
    try out.appendSlice(a, "\x00asm\x01\x00\x00\x00");
    const run = [_]u8{
        1, 62, 0x7E, // 62 i64 locals
        0x20, 0, 0x45, 0x04, 0x7F, // if (n == 0)
        0x41, 1, 0x40, 0, 0x1A, 0x23, 0, // memory.grow(1); drop; global 0
        0x05, 0x20, 0, 0x41, 1, 0x6B, 0x10, 0, 0x41, 1, 0x6A, 0x0B, // else run(n - 1) + 1
        0x0B,
    };
    const trap = [_]u8{ 0, 0x20, 0, 0x28, 2, 0, 0x0B }; // i32.load(n)
    const sections = [_]struct { id: u8, body: []const u8 }{
        .{ .id = 0, .body = &.{ 1, 'x', 9, 9 } },
        .{ .id = 1, .body = &.{ 1, 0x60, 1, 0x7F, 1, 0x7F } },
        .{ .id = 3, .body = &.{ 2, 0, 0 } },
        .{ .id = 5, .body = &.{ 1, 1, 1, 4 } },
        .{ .id = 6, .body = &.{ 1, 0x7F, 1, 0x41, 0, 0x0B } },
        .{ .id = 7, .body = &.{ 3, 3, 'r', 'u', 'n', 0, 0, 4, 't', 'r', 'a', 'p', 0, 1, 1, 'm', 2, 0 } },
        .{ .id = 10, .body = &([_]u8{ 2, run.len } ++ run ++ [_]u8{trap.len} ++ trap) },
        .{ .id = 11, .body = &.{ 1, 0, 0x41, 16, 0x0B, 4, 1, 2, 3, 4 } },
    };
    for (sections) |s| {
        try out.appendSlice(a, &.{ s.id, @intCast(s.body.len) });
        try out.appendSlice(a, s.body);
    }
    return out.toOwnedSlice(a);
}

fn parseInitCall(a: std.mem.Allocator, bytes: []const u8) !void {
    var mod = try vm.Module.parse(a, bytes);
    defer mod.deinit(a);
    var inst = try vm.Instance.init(a, &mod);
    defer inst.deinit();
    // 200 frames outgrow the initial stack, so the stack moves mid-call.
    const r = (try inst.call("run", &.{.{ .i32 = 200 }})).?;
    try std.testing.expectEqual(@as(i32, 200), r.i32);
    if (inst.memorySlice().len == vm.page_size) return error.OutOfMemory; // memory.grow reported -1
    try inst.resetState();
    try std.testing.expectEqual(vm.page_size, inst.memorySlice().len);
}

test "every allocation failure in parse, init, call, and reset is clean" {
    const bytes = try richModule(gpa);
    defer gpa.free(bytes);
    try std.testing.checkAllAllocationFailures(gpa, parseInitCall, .{bytes});
}

test "a failed reset keeps the instance valid" {
    const bytes = try richModule(gpa);
    defer gpa.free(bytes);
    var failing = std.testing.FailingAllocator.init(gpa, .{});
    const a = failing.allocator();
    var mod = try vm.Module.parse(a, bytes);
    defer mod.deinit(a);
    var inst = try vm.Instance.init(a, &mod);
    defer inst.deinit(); // double-freed memory before the fix
    _ = try inst.call("run", &.{.{ .i32 = 0 }});
    failing.fail_index = failing.alloc_index;
    failing.resize_fail_index = failing.resize_index;
    try std.testing.expectError(error.OutOfMemory, inst.resetState());
    try std.testing.expectEqual(2 * vm.page_size, inst.memorySlice().len);
    failing.fail_index = std.math.maxInt(usize);
    failing.resize_fail_index = std.math.maxInt(usize);
    try inst.resetState();
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3, 4 }, inst.memorySlice()[16..20]);
}

test "every truncation and single-bit flip parses or fails without leaking" {
    const bytes = try richModule(gpa);
    defer gpa.free(bytes);
    for (0..bytes.len) |n| {
        var mod = vm.Module.parse(gpa, bytes[0..n]) catch continue;
        mod.deinit(gpa);
    }
    for (0..bytes.len * 8) |bit| {
        bytes[bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
        defer bytes[bit / 8] ^= @as(u8, 1) << @intCast(bit % 8);
        var mod = vm.Module.parse(gpa, bytes) catch continue;
        defer mod.deinit(gpa);
        var inst = vm.Instance.init(gpa, &mod) catch continue;
        inst.deinit();
    }
}

fn expectParseError(want: vm.VmError, sections: []const u8) !void {
    const bytes = try std.mem.concat(gpa, u8, &.{ "\x00asm\x01\x00\x00\x00", sections });
    defer gpa.free(bytes);
    try std.testing.expectError(want, vm.Module.parse(gpa, bytes));
}

test "malformed sections are rejected" {
    const ty = [_]u8{ 1, 4, 1, 0x60, 0, 0 };
    const func = [_]u8{ 3, 2, 1, 0 };
    const body = [_]u8{ 10, 4, 1, 2, 0, 0x0B };
    // A second code section used to overflow the function list.
    try expectParseError(error.InvalidSectionId, &(ty ++ func ++ body ++ body));
    try expectParseError(error.InvalidSectionId, &([_]u8{ 5, 1, 0 } ++ ty));
    // Counts of 2^32-1 used to size allocations before any element was read.
    const huge = [_]u8{ 0xFF, 0xFF, 0xFF, 0xFF, 0x0F };
    for ([_]u8{ 1, 3, 6, 7, 11 }) |id| {
        try expectParseError(error.UnexpectedEof, &([_]u8{ id, huge.len } ++ huge));
    }
    try expectParseError(error.InvalidFunctionIndex, &(ty ++ func ++ [_]u8{ 7, 5, 1, 1, 'f', 0, 1 } ++ body));
    try expectParseError(error.InvalidMemoryIndex, &(ty ++ func ++ [_]u8{ 7, 5, 1, 1, 'm', 2, 0 } ++ body));
    try expectParseError(error.InvalidName, &(ty ++ func ++ [_]u8{ 7, 5, 1, 1, 0xFF, 0, 0 } ++ body));
    try expectParseError(error.SectionLengthMismatch, &(ty ++ func));
}

test "traps leave the instance usable" {
    const bytes = try richModule(gpa);
    defer gpa.free(bytes);
    var mod = try vm.Module.parse(gpa, bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();
    for (0..50) |_| {
        try std.testing.expectError(error.MemoryOutOfBounds, inst.call("trap", &.{.{ .i32 = -1 }}));
        try std.testing.expectError(error.MemoryOutOfBounds, inst.call("trap", &.{.{ .i32 = 65533 }}));
        try std.testing.expectError(error.CallStackExhausted, inst.call("run", &.{.{ .i32 = 5000 }}));
        try std.testing.expectEqual(@as(i32, 0x04030201), (try inst.call("trap", &.{.{ .i32 = 16 }})).?.i32);
    }
}

test "writes to an immutable global are rejected at parse time" {
    const ty = [_]u8{ 1, 4, 1, 0x60, 0, 0 };
    const func = [_]u8{ 3, 2, 1, 0 };
    const global = [_]u8{ 6, 6, 1, 0x7F, 0, 0x41, 0, 0x0B };
    const code = [_]u8{ 10, 8, 1, 6, 0, 0x41, 1, 0x24, 0, 0x0B };
    try expectParseError(error.ImmutableGlobal, &(ty ++ func ++ global ++ code));
}

test "deep operand stacks and wide frames grow the stack" {
    // Pushes 300 constants, then adds them up.
    var body: std.ArrayList(u8) = .empty;
    defer body.deinit(gpa);
    for (0..300) |_| try body.appendSlice(gpa, &.{ 0x41, 1 });
    for (0..299) |_| try body.append(gpa, 0x6A);
    const bytes = try base.makeSingleFuncWasm(&.{}, &.{0x7F}, &.{.{ .cnt = 127, .vt = 0x7B }}, body.items, null);
    defer gpa.free(bytes);
    var mod = try vm.Module.parse(gpa, bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();
    try std.testing.expectEqual(@as(i32, 300), (try inst.call("f", &.{})).?.i32);
}
