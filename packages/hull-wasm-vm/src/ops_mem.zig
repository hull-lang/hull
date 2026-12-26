//! Linear-memory handlers for every access width and address mode.

const std = @import("std");
const ir = @import("ir.zig");
const eng = @import("engine.zig");

const W = ir.W;
const Ip = eng.Ip;
const Fp = eng.Fp;
const Exit = eng.Exit;
const Machine = eng.Machine;
const Table = eng.Table;

/// In-memory representation of `w`, whose signedness selects the extension.
fn Cell(comptime w: W) type {
    return switch (w) {
        .i32_load8_s, .i64_load8_s => i8,
        .i32_load8_u, .i64_load8_u, .i32_store8, .i64_store8 => u8,
        .i32_load16_s, .i64_load16_s => i16,
        .i32_load16_u, .i64_load16_u, .i32_store16, .i64_store16 => u16,
        .i64_load32_s => i32,
        .i32_load, .i64_load32_u, .i32_store, .i64_store32 => u32,
        .i64_load, .i64_store => u64,
        .f32_load, .f32_store => f32,
        .f64_load, .f64_store => f64,
        .v128_load, .v128_store => @Vector(16, u8),
        else => comptime unreachable,
    };
}

inline fn widen(comptime Out: type, v: anytype) Out {
    const In = @TypeOf(v);
    if (In == Out) return v;
    if (@typeInfo(In).int.signedness == .unsigned) return v;
    const Signed = std.meta.Int(.signed, @bitSizeOf(Out));
    return @bitCast(@as(Signed, v));
}

const Fault = error{ Index, Bounds };

/// `chk`: writes the index to its local and tests it against the row count.
inline fn checkedIndex(ip: Ip, fp: Fp) Fault!u32 {
    const idx = eng.get(u32, fp, ip[0].b);
    eng.set(u32, fp, ip[0].c, idx);
    return if (idx < ip[0].x.w.hi) idx else error.Index;
}

inline fn address(comptime mode: ir.Addr, comptime bytes: usize, ip: Ip, fp: Fp, len: usize) Fault!usize {
    const off: usize = ip[0].x.w.lo;
    switch (mode) {
        // Lowering proved both of these against the minimum memory size.
        .abs => return off,
        .chk => return @as(usize, try checkedIndex(ip, fp)) * bytes + off,
        .reg, .idx => {
            const base = eng.get(u32, fp, ip[0].b);
            const scaled: usize = if (mode == .idx) base << @as(u5, @truncate(ip[0].c)) else base;
            return if (scaled + off + bytes > len) error.Bounds else scaled + off;
        },
    }
}

inline fn exitOf(fault: Fault) Exit {
    return switch (fault) {
        error.Index => .unreachable_executed,
        error.Bounds => .memory_out_of_bounds,
    };
}

pub fn access(comptime w: W, comptime mode: ir.Addr) eng.Handler {
    const sig = comptime ir.memSig(w);
    const T = eng.NativeOf(sig.ty);
    const C = Cell(w);
    return struct {
        fn h(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
            const ea = address(mode, sig.bytes, ip, fp, len) catch |fault| return eng.trap(m, ip, exitOf(fault));
            const cell: *align(1) C = @ptrCast(mem + ea);
            if (sig.store) {
                const v = eng.get(T, fp, ip[0].a);
                cell.* = if (T == C) v else @truncate(v);
            } else {
                eng.set(T, fp, ip[0].a, widen(T, cell.*));
            }
            return eng.next(ip + 1, fp, mem, len, m, table);
        }
    }.h;
}

pub fn chkShl(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
    const idx = checkedIndex(ip, fp) catch |fault| return eng.trap(m, ip, exitOf(fault));
    eng.set(u32, fp, ip[0].a, idx << @as(u5, @truncate(ip[0].x.w.lo)));
    return eng.next(ip + 1, fp, mem, len, m, table);
}

pub fn memorySize(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
    eng.set(u32, fp, ip[0].a, @intCast(len / ir.page_size));
    return eng.next(ip + 1, fp, mem, len, m, table);
}

pub fn memoryGrow(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
    _ = mem;
    _ = len;
    eng.set(u32, fp, ip[0].a, @bitCast(m.growMemory(eng.get(u32, fp, ip[0].b))));
    return eng.next(ip + 1, fp, m.memory.ptr, m.memory.len, m, table);
}
