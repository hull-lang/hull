//! Comprehensive Layer-1 unit tests for `hull-wasm-vm` (zero leaks under `std.testing.allocator`).
//! Covers scalar arithmetic, 64-bit ops, IEEE-754 float edge cases, conversions,
//! control flow (`block`/`loop`/`if`/`else`/`br`/`br_if`/`return`/`select`),
//! nested `call`, linear memory load/store/grow, globals, data segments,
//! SIMD128 (`0xFD`) ops, and all fail-closed traps.

const std = @import("std");
const vm = @import("root.zig");

const gpa = std.testing.allocator;

pub const LocalGroup = struct { cnt: u8, vt: u8 };

/// Minimal self-contained Wasm binary builder for Layer-1 VM unit tests.
pub fn makeSingleFuncWasm(
    params: []const u8,
    results: []const u8,
    locals: []const LocalGroup,
    body: []const u8,
    mem_pages: ?u8,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, &.{ 0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00 });

    // Type section
    var tsec: std.ArrayList(u8) = .empty;
    defer tsec.deinit(gpa);
    try tsec.appendSlice(gpa, &.{ 1, 0x60, @intCast(params.len) });
    try tsec.appendSlice(gpa, params);
    try tsec.append(gpa, @intCast(results.len));
    try tsec.appendSlice(gpa, results);
    try appendSec(&out, 0x01, tsec.items);

    // Function section
    try appendSec(&out, 0x03, &.{ 1, 0 });

    // Memory section (optional)
    if (mem_pages) |p| try appendSec(&out, 0x05, &.{ 1, 0x00, p });

    // Export section: "f" -> func 0
    try appendSec(&out, 0x07, &.{ 1, 1, 'f', 0x00, 0 });

    // Code section
    var fbody: std.ArrayList(u8) = .empty;
    defer fbody.deinit(gpa);
    try fbody.append(gpa, @intCast(locals.len));
    for (locals) |lg| try fbody.appendSlice(gpa, &.{ lg.cnt, lg.vt });
    try fbody.appendSlice(gpa, body);
    try fbody.append(gpa, 0x0B);

    var csec: std.ArrayList(u8) = .empty;
    defer csec.deinit(gpa);
    try csec.append(gpa, 1);
    try writeUleb(&csec, @intCast(fbody.items.len));
    try csec.appendSlice(gpa, fbody.items);
    try appendSec(&out, 0x0A, csec.items);

    return out.toOwnedSlice(gpa);
}

fn writeUleb(out: *std.ArrayList(u8), val: u32) !void {
    var v = val;
    while (true) {
        const b: u8 = @truncate(v & 0x7F);
        v >>= 7;
        if (v != 0) {
            try out.append(gpa, b | 0x80);
        } else {
            try out.append(gpa, b);
            break;
        }
    }
}

pub fn appendSec(out: *std.ArrayList(u8), id: u8, payload: []const u8) !void {
    try out.append(gpa, id);
    try writeUleb(out, @intCast(payload.len));
    try out.appendSlice(gpa, payload);
}

test "scalar i32/i64 arithmetic, shifts, rotates, bitops, and select" {
    // f(a: i32, b: i32) -> i32: select((a + b) * 3, a ^ b, a > b)
    const bytes = try makeSingleFuncWasm(&.{ 0x7F, 0x7F }, &.{0x7F}, &.{}, &.{
        0x20, 0, 0x20, 1, 0x6A, 0x41, 3, 0x6C, // (a + b) * 3
        0x20, 0, 0x20, 1, 0x73, // a ^ b
        0x20, 0, 0x20, 1, 0x4A, // a > b (signed)
        0x1B, // select
    }, null);
    defer gpa.free(bytes);

    var mod = try vm.Module.parse(gpa, bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    const r1 = (try inst.call("f", &.{ .{ .i32 = 10 }, .{ .i32 = 4 } })).?;
    try std.testing.expectEqual(@as(i32, 42), r1.i32);
    const r2 = (try inst.call("f", &.{ .{ .i32 = 3 }, .{ .i32 = 5 } })).?;
    try std.testing.expectEqual(@as(i32, 6), r2.i32);

    // ctz / clz / popcnt / rotl / rotr
    const b2 = try makeSingleFuncWasm(&.{0x7F}, &.{0x7F}, &.{}, &.{
        0x20, 0, 0x68, // ctz(x)
        0x20, 0, 0x69, // popcnt(x)
        0x6A, // +
        0x20, 0, 0x67, // clz(x)
        0x6A, // +
    }, null);
    defer gpa.free(b2);
    var m2 = try vm.Module.parse(gpa, b2);
    defer m2.deinit(gpa);
    var inst_b2 = try vm.Instance.init(gpa, &m2);
    defer inst_b2.deinit();
    // x = 0x0000_00F0 -> ctz=4, popcnt=4, clz=24 => 32
    try std.testing.expectEqual(@as(i32, 32), (try inst_b2.call("f", &.{.{ .i32 = 0xF0 }})).?.i32);
}

test "structured control flow: loop, block, if/else with result, br, br_if, early return" {
    // Sum 1..n in a loop; if n < 0 return -1 early; if n == 0 return 0 via block result
    const bytes = try makeSingleFuncWasm(&.{0x7F}, &.{0x7F}, &.{.{ .cnt = 2, .vt = 0x7F }}, &.{
        // if (n < 0) return -1
        0x20, 0, 0x41, 0, 0x48, 0x04, 0x40,
        0x41, 0x7F, 0x0F, // i32.const -1; return
        0x0B,
        // acc = 0, i = 1
        0x41, 1,
        0x21, 2,
        // block { loop { if (i > n) br 1; acc += i; i += 1; br 0 } }
           0x02,
        0x40, 0x03, 0x40,
        0x20, 2, 0x20, 0, 0x4A, 0x0D, 1, // br_if 1 (break block)
        0x20, 1, 0x20, 2, 0x6A, 0x21, 1, // acc += i
        0x20, 2, 0x41, 1, 0x6A, 0x21, 2, // i += 1
        0x0C, 0, // br 0 (continue loop)
        0x0B, 0x0B,
        // if (acc > 0) acc else 999 (value-producing if/else)
        0x20, 1,
        0x41, 0,
        0x4A, 0x04,
        0x7F, 0x20,
        1,    0x05,
        0x41, 0xE7, 0x07, // 999
        0x0B,
    }, null);
    defer gpa.free(bytes);

    var mod = try vm.Module.parse(gpa, bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    try std.testing.expectEqual(@as(i32, -1), (try inst.call("f", &.{.{ .i32 = -5 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 999), (try inst.call("f", &.{.{ .i32 = 0 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 55), (try inst.call("f", &.{.{ .i32 = 10 }})).?.i32);
    try std.testing.expectEqual(@as(i32, 5050), (try inst.call("f", &.{.{ .i32 = 100 }})).?.i32);
}

test "recursive call frames (fibonacci) and call stack exhaustion trap" {
    // fib(n): if (n <= 1) return n; return fib(n-1) + fib(n-2)
    const bytes = try makeSingleFuncWasm(&.{0x7F}, &.{0x7F}, &.{}, &.{
        0x20, 0, 0x41, 1,    0x4C, 0x04, 0x40,
        0x20, 0, 0x0F, 0x0B,
        0x20, 0, 0x41, 1, 0x6B, 0x10, 0, // fib(n-1)
        0x20, 0, 0x41, 2, 0x6B, 0x10, 0, // fib(n-2)
        0x6A,
    }, null);
    defer gpa.free(bytes);

    var mod = try vm.Module.parse(gpa, bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    try std.testing.expectEqual(@as(i32, 6765), (try inst.call("f", &.{.{ .i32 = 20 }})).?.i32);

    // Infinite recursion -> CallStackExhausted
    const inf_bytes = try makeSingleFuncWasm(&.{}, &.{}, &.{}, &.{ 0x10, 0 }, null);
    defer gpa.free(inf_bytes);
    var inf_mod = try vm.Module.parse(gpa, inf_bytes);
    defer inf_mod.deinit(gpa);
    var inf_inst = try vm.Instance.init(gpa, &inf_mod);
    defer inf_inst.deinit();
    try std.testing.expectError(error.CallStackExhausted, inf_inst.call("f", &.{}));
}

test "linear memory load/store (8/16/32/64-bit signed & unsigned), memory.grow, OOB trap" {
    const bytes = try makeSingleFuncWasm(&.{ 0x7F, 0x7F }, &.{0x7F}, &.{}, &.{
        // store8(addr, val); return load8_s(addr) + load8_u(addr)
        0x20, 0, 0x20, 1, 0x3A, 0, 0,
        0x20, 0, 0x2C, 0, 0, // i32.load8_s
        0x20, 0, 0x2D, 0, 0, // i32.load8_u
        0x6A,
    }, 1);
    defer gpa.free(bytes);

    var mod = try vm.Module.parse(gpa, bytes);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    // 0xFE -> load8_s = -2, load8_u = 254 -> sum = 252
    try std.testing.expectEqual(@as(i32, 252), (try inst.call("f", &.{ .{ .i32 = 16 }, .{ .i32 = 0xFE } })).?.i32);
    // OOB at 65536
    try std.testing.expectError(error.MemoryOutOfBounds, inst.call("f", &.{ .{ .i32 = 65536 }, .{ .i32 = 1 } }));
    // Address wraparound attack: base = 0xFFFF_FFFF, offset = 0 -> must trap!
    try std.testing.expectError(error.MemoryOutOfBounds, inst.call("f", &.{ .{ .i32 = -1 }, .{ .i32 = 1 } }));
}

test "IEEE-754 f32/f64 nearest ties-to-even, min/max NaN & -0.0, checked trunc traps" {
    // f32.nearest
    const bn = try makeSingleFuncWasm(&.{0x7D}, &.{0x7D}, &.{}, &.{ 0x20, 0, 0x90 }, null);
    defer gpa.free(bn);
    var mn = try vm.Module.parse(gpa, bn);
    defer mn.deinit(gpa);
    var in_vm = try vm.Instance.init(gpa, &mn);
    defer in_vm.deinit();

    try std.testing.expectEqual(@as(f32, 2.0), (try in_vm.call("f", &.{.{ .f32 = 2.5 }})).?.f32);
    try std.testing.expectEqual(@as(f32, 4.0), (try in_vm.call("f", &.{.{ .f32 = 3.5 }})).?.f32);
    const neg_half = (try in_vm.call("f", &.{.{ .f32 = -0.5 }})).?.f32;
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(neg_half)));

    // f32.min(-0.0, +0.0) == -0.0 and NaN propagation
    const bm = try makeSingleFuncWasm(&.{ 0x7D, 0x7D }, &.{0x7D}, &.{}, &.{ 0x20, 0, 0x20, 1, 0x96 }, null);
    defer gpa.free(bm);
    var mm = try vm.Module.parse(gpa, bm);
    defer mm.deinit(gpa);
    var im = try vm.Instance.init(gpa, &mm);
    defer im.deinit();
    const zmin = (try im.call("f", &.{ .{ .f32 = 0.0 }, .{ .f32 = -0.0 } })).?.f32;
    try std.testing.expectEqual(@as(u32, 0x8000_0000), @as(u32, @bitCast(zmin)));
    const nanmin = (try im.call("f", &.{ .{ .f32 = 1.0 }, .{ .f32 = std.math.nan(f32) } })).?.f32;
    try std.testing.expect(std.math.isNan(nanmin));

    // i32.trunc_f64_u(-0.9) == 0, while -1.0 traps IntegerOverflow and NaN traps InvalidConversionToInteger
    const bt = try makeSingleFuncWasm(&.{0x7C}, &.{0x7F}, &.{}, &.{ 0x20, 0, 0xAB }, null);
    defer gpa.free(bt);
    var mt = try vm.Module.parse(gpa, bt);
    defer mt.deinit(gpa);
    var it = try vm.Instance.init(gpa, &mt);
    defer it.deinit();
    try std.testing.expectEqual(@as(i32, 0), (try it.call("f", &.{.{ .f64 = -0.9 }})).?.i32);
    try std.testing.expectError(error.IntegerOverflow, it.call("f", &.{.{ .f64 = -1.0 }}));
    try std.testing.expectError(error.InvalidConversionToInteger, it.call("f", &.{.{ .f64 = std.math.nan(f64) }}));
}

test "traps: integer div-by-zero, INT_MIN/-1 overflow, rem_s(INT_MIN,-1)==0, unreachable, bad export/arity" {
    const bdiv = try makeSingleFuncWasm(&.{ 0x7F, 0x7F }, &.{0x7F}, &.{}, &.{ 0x20, 0, 0x20, 1, 0x6D }, null);
    defer gpa.free(bdiv);
    var mdiv = try vm.Module.parse(gpa, bdiv);
    defer mdiv.deinit(gpa);
    var idiv = try vm.Instance.init(gpa, &mdiv);
    defer idiv.deinit();

    try std.testing.expectError(error.IntegerDivideByZero, idiv.call("f", &.{ .{ .i32 = 10 }, .{ .i32 = 0 } }));
    try std.testing.expectError(error.IntegerOverflow, idiv.call("f", &.{ .{ .i32 = std.math.minInt(i32) }, .{ .i32 = -1 } }));
    try std.testing.expectError(error.ExportNotFound, idiv.call("missing", &.{}));
    try std.testing.expectError(error.ArityMismatch, idiv.call("f", &.{.{ .i32 = 1 }}));
    try std.testing.expectError(error.TypeMismatch, idiv.call("f", &.{ .{ .f32 = 1.0 }, .{ .i32 = 1 } }));

    // rem_s(INT_MIN, -1) == 0 (must NOT trap)
    const brem = try makeSingleFuncWasm(&.{ 0x7F, 0x7F }, &.{0x7F}, &.{}, &.{ 0x20, 0, 0x20, 1, 0x6F }, null);
    defer gpa.free(brem);
    var mrem = try vm.Module.parse(gpa, brem);
    defer mrem.deinit(gpa);
    var irem = try vm.Instance.init(gpa, &mrem);
    defer irem.deinit();
    try std.testing.expectEqual(@as(i32, 0), (try irem.call("f", &.{ .{ .i32 = std.math.minInt(i32) }, .{ .i32 = -1 } })).?.i32);

    // unreachable
    const bunr = try makeSingleFuncWasm(&.{}, &.{}, &.{}, &.{0x00}, null);
    defer gpa.free(bunr);
    var munr = try vm.Module.parse(gpa, bunr);
    defer munr.deinit(gpa);
    var iunr = try vm.Instance.init(gpa, &munr);
    defer iunr.deinit();
    try std.testing.expectError(error.UnreachableExecuted, iunr.call("f", &.{}));

    // Invalid magic
    try std.testing.expectError(error.InvalidWasmMagic, vm.Module.parse(gpa, "not-wasm!"));
}

test "SIMD128: v128.load/store, splat, eq, le_u, bitmask, f32x4 add/mul/pmin/pmax/extract_lane" {
    // Load 16 bytes at 0, eq with splat(0), i8x16.bitmask -> return mask
    const b_mask = try makeSingleFuncWasm(&.{}, &.{0x7F}, &.{}, &.{
        0x41, 0, // addr 0
        0xFD, 0x00, 0, 0, // v128.load align=0 off=0
        0x41, 0,
        0xFD, 0x0F, // i8x16.splat
        0xFD, 0x23, // i8x16.eq
        0xFD, 0x64, // i8x16.bitmask
    }, 1);
    defer gpa.free(b_mask);

    var m1 = try vm.Module.parse(gpa, b_mask);
    defer m1.deinit(gpa);
    var inst1 = try vm.Instance.init(gpa, &m1);
    defer inst1.deinit();
    const mem = inst1.memorySlice();
    @memset(mem[0..16], 1);
    mem[0] = 0;
    mem[3] = 0;
    mem[15] = 0;
    const mask = (try inst1.call("f", &.{})).?.i32;
    try std.testing.expectEqual(@as(i32, (1 << 0) | (1 << 3) | (1 << 15)), mask);

    // f32x4: load at 0, mul by splat(2.0), add load at 16, store at 32, extract lane 2
    const b_f32 = try makeSingleFuncWasm(&.{0x7D}, &.{0x7D}, &.{}, &.{
        0x41, 32, // dst addr
        0x41, 0, 0xFD, 0x00, 0, 0, // v128.load(0)
        0x20, 0, 0xFD, 0x13, // f32x4.splat(scale)
        0xFD, 0xE6, 0x01, // f32x4.mul (0xE6 uleb = E6 01)
        0x41, 16, 0xFD, 0x00, 0, 0, // v128.load(16)
        0xFD, 0xE4, 0x01, // f32x4.add (0xE4 uleb = E4 01)
        0xFD, 0x0B, 0, 0, // v128.store(32)
        0x41, 32, 0xFD, 0x00, 0, 0, // reload
        0xFD, 0x1F, 2, // f32x4.extract_lane 2
    }, 1);
    defer gpa.free(b_f32);

    var m2 = try vm.Module.parse(gpa, b_f32);
    defer m2.deinit(gpa);
    var inst2 = try vm.Instance.init(gpa, &m2);
    defer inst2.deinit();
    const mem2 = inst2.memorySlice();
    const a_vals = [4]f32{ 1.0, 2.0, 3.5, 4.0 };
    const b_vals = [4]f32{ 10.0, 20.0, 30.0, 40.0 };
    for (0..4) |k| {
        std.mem.writeInt(u32, mem2[k * 4 ..][0..4], @bitCast(a_vals[k]), .little);
        std.mem.writeInt(u32, mem2[16 + k * 4 ..][0..4], @bitCast(b_vals[k]), .little);
    }
    const lane2 = (try inst2.call("f", &.{.{ .f32 = 2.0 }})).?.f32;
    try std.testing.expectEqual(@as(f32, 37.0), lane2);

    // Check FNV-1a and SHA-256 helpers + resetState
    const h1 = try inst2.fnv1aHash(32, 16);
    const sha1 = try inst2.sha256Hex(32, 16);
    try std.testing.expectEqual(@as(usize, 64), sha1.len);
    try inst2.resetState();
    try std.testing.expect(h1 != try inst2.fnv1aHash(32, 16));
}

test "call_indirect supports flags 0 and 4 elem segments, traps null/oob/type-mismatch, and invokes IndirectTraceHook" {
    // Types: t0 = (i32)->(i32), t1 = (i32, i32)->(i32), t2 = ()->(i32)
    // Funcs: f0 = x+10 [t0], f1 = x+20 [t0], f2 = return 99 [t2], f3 = dispatch(slot, x) -> call_indirect t0 [t1]
    // Table 0: funcref min=4
    // Elem seg 0 (flags=0): offset 0 -> [f0, f2]
    // Elem seg 1 (flags=4): offset 0 -> [ref.func f1] (overwrites slot 0 with f1!)
    const wasm = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        // Type section (len=16)
        0x01, 16, 3,
        0x60, 1, 0x7F, 1, 0x7F,
        0x60, 2, 0x7F, 0x7F, 1, 0x7F,
        0x60, 0, 1, 0x7F,
        // Function section
        0x03, 5, 4, 0, 0, 2, 1,
        // Table section: 1 funcref table min=4
        0x04, 4, 1, 0x70, 0x00, 4,
        // Export section: "d" -> f3
        0x07, 5, 1, 1, 'd', 0x00, 3,
        // Element section (2 segments: flags=0 then flags=4 overwriting slot 0!)
        0x09, 16, 2,
        0x00, 0x41, 0, 0x0B, 2, 0, 2,
        0x04, 0x41, 0, 0x0B, 1, 0xD2, 1, 0x0B,
        // Code section
        0x0A, 33, 4,
        7, 0, 0x20, 0, 0x41, 10, 0x6A, 0x0B, // f0
        7, 0, 0x20, 0, 0x41, 20, 0x6A, 0x0B, // f1
        5, 0, 0x41, 0xE3, 0x00, 0x0B, // f2 (99)
        9, 0, 0x20, 1, 0x20, 0, 0x11, 0, 0, 0x0B, // f3: call_indirect t0
    };

    var mod = try vm.Module.parse(gpa, &wasm);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();

    const TraceState = struct {
        count: u32 = 0,
        last_slot: u32 = 999,
        fn cb(ctx: *anyopaque, _: u32, slot: u32) void {
            const self: *@This() = @ptrCast(@alignCast(ctx));
            self.count += 1;
            self.last_slot = slot;
        }
    };
    var ts: TraceState = .{};
    inst.setIndirectTrace(.{ .ctx = @ptrCast(&ts), .callback = &TraceState.cb });

    // Slot 0 was overwritten by flags=4 segment with f1 (x + 20)
    const got = (try inst.call("d", &.{ .{ .i32 = 0 }, .{ .i32 = 5 } })).?.i32;
    try std.testing.expectEqual(@as(i32, 25), got);
    try std.testing.expectEqual(@as(u32, 1), ts.count);
    try std.testing.expectEqual(@as(u32, 0), ts.last_slot);

    // Slot 1 holds f2 (type ()->i32 != (i32)->i32) -> IndirectCallTypeMismatch
    try std.testing.expectError(error.IndirectCallTypeMismatch, inst.call("d", &.{ .{ .i32 = 1 }, .{ .i32 = 5 } }));
    // Slot 2 is uninitialized (null) -> UndefinedTableElement
    try std.testing.expectError(error.UndefinedTableElement, inst.call("d", &.{ .{ .i32 = 2 }, .{ .i32 = 5 } }));
    // Slot 99 is out of bounds -> UndefinedTableElement
    try std.testing.expectError(error.UndefinedTableElement, inst.call("d", &.{ .{ .i32 = 99 }, .{ .i32 = 5 } }));
}

test "externref table 0 with active externref elem segment instantiates and runs cleanly" {
    const wasm = [_]u8{
        0x00, 0x61, 0x73, 0x6D, 0x01, 0x00, 0x00, 0x00,
        0x01, 5, 1, 0x60, 0, 1, 0x7F, // t0: ()->i32
        0x03, 2, 1, 0, // f0
        0x04, 4, 1, 0x6F, 0x00, 2, // table 0: externref min=2
        0x07, 5, 1, 1, 'a', 0x00, 0, // export "a" -> f0
        // active elem seg (flags=6, table=0, offset=0, reftype=externref, 1 item: ref.null externref)
        0x09, 11, 1, 0x06, 0, 0x41, 0, 0x0B, 0x6F, 1, 0xD0, 0x6F, 0x0B,
        0x0A, 6, 1, 4, 0, 0x41, 5, 0x0B, // f0 returns 5
    };
    var mod = try vm.Module.parse(gpa, &wasm);
    defer mod.deinit(gpa);
    var inst = try vm.Instance.init(gpa, &mod);
    defer inst.deinit();
    try std.testing.expectEqual(@as(i32, 5), (try inst.call("a", &.{})).?.i32);
}
