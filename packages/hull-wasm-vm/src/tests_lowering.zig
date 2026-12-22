//! Lowering tests: every fusion and lazy-operand rule must be invisible to the program.

const std = @import("std");
const vm = @import("root.zig");
const base = @import("tests_wasm_vm.zig");

const gpa = std.testing.allocator;

fn Harness(comptime n: usize) type {
    return struct {
        bytes: []u8,
        mod: *vm.Module,
        inst: vm.Instance,

        fn init(ty: u8, locals: []const base.LocalGroup, body: []const u8) !@This() {
            const params = [_]u8{ty} ** n;
            const bytes = try base.makeSingleFuncWasm(&params, &.{ty}, locals, body, 1);
            errdefer gpa.free(bytes);
            const mod = try gpa.create(vm.Module);
            errdefer gpa.destroy(mod);
            mod.* = try vm.Module.parse(gpa, bytes);
            errdefer mod.deinit(gpa);
            return .{ .bytes = bytes, .mod = mod, .inst = try vm.Instance.init(gpa, mod) };
        }

        fn deinit(self: *@This()) void {
            self.inst.deinit();
            self.mod.deinit(gpa);
            gpa.destroy(self.mod);
            gpa.free(self.bytes);
        }

        fn i32Of(self: *@This(), args: [n]i32) !i32 {
            var vals: [n]vm.Value = undefined;
            for (&vals, args) |*v, a| v.* = .{ .i32 = a };
            return (try self.inst.call("f", &vals)).?.i32;
        }

        fn f32Of(self: *@This(), args: [n]f32) !f32 {
            var vals: [n]vm.Value = undefined;
            for (&vals, args) |*v, a| v.* = .{ .f32 = a };
            return (try self.inst.call("f", &vals)).?.f32;
        }
    };
}

const Case = struct { a: i32, b: i32, want: i32 };

fn expectCases(comptime name: []const u8, body: []const u8, cases: []const Case) !void {
    var h = try Harness(2).init(0x7F, &.{.{ .cnt = 2, .vt = 0x7F }}, body);
    defer h.deinit();
    for (cases) |c| {
        const got = try h.i32Of(.{ c.a, c.b });
        if (got != c.want) {
            std.debug.print("{s}({d}, {d}) = {d}, want {d}\n", .{ name, c.a, c.b, got, c.want });
            return error.TestUnexpectedResult;
        }
    }
}

test "lazy local reads see the value from before a later write" {
    // a; a = 7; + a
    try expectCases("set", &.{ 0x20, 0, 0x41, 7, 0x21, 0, 0x20, 0, 0x6A }, &.{.{ .a = 5, .b = 0, .want = 12 }});
    // a + (tee a = b)
    try expectCases("tee", &.{ 0x20, 0, 0x20, 1, 0x22, 0, 0x6A, 0x20, 0, 0x6A }, &.{.{ .a = 5, .b = 3, .want = 11 }});
    // a stays on the stack across `if (b) { a = 9 }`
    try expectCases("if", &.{ 0x20, 0, 0x20, 1, 0x04, 0x40, 0x41, 9, 0x21, 0, 0x0B, 0x20, 0, 0x6A }, &.{
        .{ .a = 5, .b = 1, .want = 14 },
        .{ .a = 5, .b = 0, .want = 10 },
    });
}

test "and/or short circuits as conditions and as values" {
    const a_and_b = [_]u8{ 0x20, 0, 0x04, 0x7F, 0x20, 1, 0x05, 0x41, 0, 0x0B };
    const a_or_b = [_]u8{ 0x20, 0, 0x04, 0x7F, 0x41, 1, 0x05, 0x20, 1, 0x0B };
    const pick = [_]u8{ 0x04, 0x7F, 0x41, 10, 0x05, 0x41, 20, 0x0B };
    try expectCases("and-if", &(a_and_b ++ pick), &.{
        .{ .a = 0, .b = 1, .want = 20 }, .{ .a = 1, .b = 0, .want = 20 }, .{ .a = 1, .b = 1, .want = 10 },
    });
    try expectCases("or-if", &(a_or_b ++ pick), &.{
        .{ .a = 0, .b = 0, .want = 20 }, .{ .a = 1, .b = 0, .want = 10 }, .{ .a = 0, .b = 1, .want = 10 },
    });
    // The value form keeps the operand itself, not just its truth.
    try expectCases("and-value", &a_and_b, &.{ .{ .a = 1, .b = 6, .want = 6 }, .{ .a = 0, .b = 6, .want = 0 } });
    try expectCases("or-value", &a_or_b, &.{ .{ .a = 2, .b = 6, .want = 1 }, .{ .a = 0, .b = 6, .want = 6 } });
    // A lazy operand below the condition survives the branch.
    try expectCases("or-below", &([_]u8{ 0x20, 1 } ++ a_or_b ++ pick ++ [_]u8{0x6A}), &.{
        .{ .a = 0, .b = 0, .want = 20 }, .{ .a = 0, .b = 4, .want = 14 },
    });
}

test "branches carry block results" {
    // block (result i32) { a; br_if 0 (b); drop; 99 }
    try expectCases("br_if", &.{ 0x02, 0x7F, 0x20, 0, 0x20, 1, 0x0D, 0, 0x1A, 0x41, 0xE3, 0, 0x0B }, &.{
        .{ .a = 5, .b = 1, .want = 5 },
        .{ .a = 5, .b = 0, .want = 99 },
    });
    // if (b) { return a } a + 1
    try expectCases("return", &.{ 0x20, 1, 0x04, 0x40, 0x20, 0, 0x0F, 0x0B, 0x20, 0, 0x41, 1, 0x6A }, &.{
        .{ .a = 5, .b = 1, .want = 5 },
        .{ .a = 5, .b = 0, .want = 6 },
    });
    // 100 + (if (!!b) a - 1 else a * 2)
    try expectCases("else", &.{
        0x41, 0xE4, 0, 0x20, 1, 0x45, 0x45, 0x04, 0x7F, 0x20, 0, 0x41, 1, 0x6B, 0x05, 0x20, 0, 0x41, 2, 0x6C, 0x0B, 0x6A,
    }, &.{ .{ .a = 5, .b = 2, .want = 104 }, .{ .a = 5, .b = 0, .want = 110 } });
}

test "loops re-test their condition and terminate" {
    // block { loop { br_if 1 (i >= a); s += i + b; i += 1; br 0 } } s
    const body = [_]u8{
        0x02, 0x40, 0x03, 0x40, 0x20, 2,    0x20, 0,    0x4E, 0x0D, 1,
        0x20, 3,    0x20, 2,    0x6A, 0x20, 1,    0x6A, 0x21, 3,    0x20,
        2,    0x41, 1,    0x6A, 0x21, 2,    0x0C, 0,    0x0B, 0x0B, 0x20,
        3,
    };
    try expectCases("sum", &body, &.{
        .{ .a = 0, .b = 9, .want = 0 },
        .{ .a = 1, .b = 9, .want = 9 },
        .{ .a = 5, .b = 1, .want = 15 },
    });
}

test "declared locals read as zero when no write dominates the read" {
    // if (b) { x = a } x
    const body = [_]u8{ 0x20, 1, 0x04, 0x40, 0x20, 0, 0x21, 2, 0x0B, 0x20, 2 };
    try expectCases("maybe-set", &body, &.{
        .{ .a = 77, .b = 1, .want = 77 }, // leaves 77 in the stack slot
        .{ .a = 77, .b = 0, .want = 0 },
    });
}

/// i32 store then load of row `T` in a table of `n` rows at 64, guarded as the
/// compiler guards rows: `T = X; if (T >= n) unreachable; (T << 2)`.
fn checkedRow(comptime n: u6, comptime x: u8) [18]u8 {
    return .{ 0x20, x, 0x21, 2, 0x20, 2, 0x41, n, 0x4F, 0x04, 0x40, 0x00, 0x0B, 0x20, 2, 0x41, 2, 0x74 };
}

test "checked row accesses trap at the limit and write the index first" {
    const store = checkedRow(8, 0) ++ [_]u8{ 0x20, 2, 0x36, 2, 0xC0, 0 }; // stores T itself
    const load = checkedRow(8, 1) ++ [_]u8{ 0x28, 2, 0xC0, 0 };
    var h = try Harness(2).init(0x7F, &.{.{ .cnt = 1, .vt = 0x7F }}, &(store ++ load));
    defer h.deinit();
    try std.testing.expectEqual(@as(i32, 7), try h.i32Of(.{ 7, 7 }));
    try std.testing.expectEqual(@as(i32, 0), try h.i32Of(.{ 3, 6 }));
    try std.testing.expectError(error.UnreachableExecuted, h.i32Of(.{ 8, 0 }));
    try std.testing.expectError(error.UnreachableExecuted, h.i32Of(.{ -1, 0 }));
    // 63 rows of 4 bytes at 65532 are not provably in bounds: the check must stay.
    const far = checkedRow(63, 0) ++ [_]u8{ 0x28, 2, 0xFC, 0xFF, 3 };
    var g = try Harness(2).init(0x7F, &.{.{ .cnt = 1, .vt = 0x7F }}, &far);
    defer g.deinit();
    try std.testing.expectEqual(@as(i32, 0), try g.i32Of(.{ 0, 0 }));
    try std.testing.expectError(error.MemoryOutOfBounds, g.i32Of(.{ 1, 0 }));
    try std.testing.expectError(error.UnreachableExecuted, g.i32Of(.{ 63, 0 }));
}

test "effective addresses wrap the shift but not the offset" {
    // load8_u((a << 2) + 1)
    var h = try Harness(1).init(0x7F, &.{}, &.{ 0x20, 0, 0x41, 2, 0x74, 0x2D, 0, 1 });
    defer h.deinit();
    h.inst.memorySlice()[5] = 42;
    try std.testing.expectEqual(@as(i32, 42), try h.i32Of(.{1}));
    try std.testing.expectEqual(@as(i32, 42), try h.i32Of(.{0x40000001})); // the shift wraps to 4
    try std.testing.expectError(error.MemoryOutOfBounds, h.i32Of(.{0x3FFFFFFF})); // 0xFFFFFFFC + 1 does not
}

test "fused f32 chains round after every operation" {
    const Chain = Harness(6);
    const mul = 0x94;
    const add = 0x92;
    const sub = 0x93;
    const ab = [_]u8{ 0x20, 0, 0x20, 1, mul };
    const cd = [_]u8{ 0x20, 2, 0x20, 3, mul };
    const ef = [_]u8{ 0x20, 4, 0x20, 5, mul };
    const e = [_]u8{ 0x20, 4 };
    const bodies = [_][]const u8{
        &(ab ++ cd ++ [_]u8{add} ++ ef ++ [_]u8{add}),
        &(ab ++ cd ++ [_]u8{sub} ++ ef ++ [_]u8{sub}),
        &(ab ++ e ++ [_]u8{add}),
        &(ab ++ e ++ [_]u8{sub}),
        &(e ++ ab ++ [_]u8{add}),
        &(e ++ ab ++ [_]u8{sub}),
        // x = a - b; y = c - d; x * y, then x = y - x reads the new y
        &.{ 0x20, 0, 0x20, 1, sub, 0x21, 0, 0x20, 2, 0x20, 0, sub, 0x21, 1, 0x20, 0, 0x20, 1, mul },
    };
    var chains: [bodies.len]Chain = undefined;
    var made: usize = 0;
    defer for (chains[0..made]) |*c| c.deinit();
    for (&chains, bodies) |*c, body| {
        c.* = try Chain.init(0x7D, &.{}, body);
        made += 1;
    }
    var prng = std.Random.DefaultPrng.init(0x4055);
    const rnd = prng.random();
    for (0..500) |_| {
        var v: [6]f32 = undefined;
        for (&v) |*x| x.* = (rnd.float(f32) - 0.5) * std.math.pow(f32, 10, rnd.float(f32) * 8);
        const p0 = v[0] * v[1];
        const p1 = v[2] * v[3];
        const p2 = v[4] * v[5];
        const s_add = p0 + p1;
        const s_sub = p0 - p1;
        const x = v[0] - v[1];
        const want = [bodies.len]f32{ s_add + p2, s_sub - p2, p0 + v[4], p0 - v[4], v[4] + p0, v[4] - p0, x * (v[2] - x) };
        for (&chains, want) |*c, w| {
            try std.testing.expectEqual(@as(u32, @bitCast(w)), @as(u32, @bitCast(try c.f32Of(v))));
        }
    }
}

test "fusion never crosses a branch target" {
    // if (a > b) { c = a - b }; d = b - a; c * 100 + d  (c, d are locals 2, 3 set to 0)
    const f32_100 = [_]u8{ 0x43, 0, 0, 0xC8, 0x42 };
    const body = [_]u8{ 0x20, 0, 0x20, 1, 0x5E, 0x04, 0x40, 0x20, 0, 0x20, 1, 0x93, 0x21, 2, 0x0B } ++
        [_]u8{ 0x20, 1, 0x20, 0, 0x93, 0x21, 3, 0x20, 2 } ++ f32_100 ++ [_]u8{ 0x94, 0x20, 3, 0x92 };
    var h = try Harness(2).init(0x7D, &.{.{ .cnt = 2, .vt = 0x7D }}, &body);
    defer h.deinit();
    try std.testing.expectEqual(@as(f32, 198), try h.f32Of(.{ 5, 3 }));
    try std.testing.expectEqual(@as(f32, 2), try h.f32Of(.{ 3, 5 }));
}

test "min/max order signed zeros and propagate NaN" {
    const neg_zero: u32 = 0x80000000;
    for ([_]u8{ 0x96, 0x97 }, [_]u32{ neg_zero, 0 }) |op, want| {
        var h = try Harness(2).init(0x7D, &.{}, &.{ 0x20, 0, 0x20, 1, op });
        defer h.deinit();
        try std.testing.expectEqual(want, @as(u32, @bitCast(try h.f32Of(.{ 0.0, -0.0 }))));
        try std.testing.expectEqual(want, @as(u32, @bitCast(try h.f32Of(.{ -0.0, 0.0 }))));
        try std.testing.expect(std.math.isNan(try h.f32Of(.{ std.math.nan(f32), 1 })));
        try std.testing.expect(std.math.isNan(try h.f32Of(.{ 1, std.math.nan(f32) })));
    }
}
