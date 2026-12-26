//! Control flow, calls, moves, selects, and globals.

const std = @import("std");
const ir = @import("ir.zig");
const eng = @import("engine.zig");

const Ip = eng.Ip;
const Fp = eng.Fp;
const Exit = eng.Exit;
const Machine = eng.Machine;
const Table = eng.Table;

const V128 = eng.NativeOf(.v128);

pub fn halt(_: Ip, _: Fp, _: [*]u8, _: usize, _: *Machine, _: Table) Exit {
    return .done;
}

pub fn trapUnreachable(ip: Ip, _: Fp, _: [*]u8, _: usize, m: *Machine, _: Table) Exit {
    return eng.trap(m, ip, .unreachable_executed);
}

pub fn jmp(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
    return eng.next(eng.jump(ip), fp, mem, len, m, table);
}

pub fn truth(comptime when: bool, comptime trap: bool) eng.Handler {
    return struct {
        fn h(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
            if ((eng.get(u32, fp, ip[0].b) != 0) == when) {
                if (trap) return eng.trap(m, ip, .unreachable_executed);
                return eng.next(eng.jump(ip), fp, mem, len, m, table);
            }
            return eng.next(ip + 1, fp, mem, len, m, table);
        }
    }.h;
}

/// The callee frame starts at the caller's argument slots, so arguments and results
/// are passed in place.
pub fn call(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
    const callee = &m.mod.funcs[@intCast(ip[0].x.u64)];
    if (m.depth == ir.max_call_depth) return eng.trap(m, ip, .call_stack_exhausted);
    m.frames[m.depth] = .{ .ip = ip + 1, .fp_delta = ip[0].a };
    m.depth += 1;
    const base: Fp = @alignCast(fp + ip[0].a);
    if (callee.zero_len > 0 or @intFromPtr(base) + callee.frame_bytes > @intFromPtr(m.stack.ptr) + m.stack.len) {
        return eng.next(&enter_slow, base, mem, len, m, table);
    }
    return eng.next(callee.insts.ptr, base, mem, len, m, table);
}

fn funcTypesEqual(a: ir.FuncType, b: ir.FuncType) bool {
    return std.mem.eql(ir.ValType, a.params, b.params) and std.mem.eql(ir.ValType, a.results, b.results);
}

pub fn callIndirect(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
    const slot = eng.get(u32, fp, ip[0].b);
    if (slot >= m.mod.table_entries.len) return eng.trap(m, ip, .undefined_table_element);
    const func_idx = m.mod.table_entries[slot] orelse return eng.trap(m, ip, .undefined_table_element);
    const callee = &m.mod.funcs[func_idx];
    if (!funcTypesEqual(m.mod.types[callee.type_idx], m.mod.types[ip[0].x.w.lo])) {
        return eng.trap(m, ip, .indirect_call_type_mismatch);
    }
    if (m.indirect_trace) |hook| hook.callback(hook.ctx, ip[0].x.w.hi, slot);
    if (m.depth == ir.max_call_depth) return eng.trap(m, ip, .call_stack_exhausted);
    m.frames[m.depth] = .{ .ip = ip + 1, .fp_delta = ip[0].a };
    m.depth += 1;
    const at = (@intFromPtr(fp) - @intFromPtr(m.stack.ptr)) + ip[0].a;
    const end = at + callee.frame_bytes;
    if (end > m.stack.len) m.growStack(end) catch |err| return eng.trap(m, ip, eng.exitOf(err));
    const base: Fp = @alignCast(m.stack.ptr + at);
    if (callee.zero_len > 0) @memset(base[callee.zero_off..][0..callee.zero_len], 0);
    return eng.next(callee.insts.ptr, base, mem, len, m, table);
}

const enter_slow = [1]ir.Inst{.{ .op = ir.code.misc(.enter_slow) }};

/// Finishes a call that needs a larger stack or zeroed locals. Kept out of `call` so
/// that the common path saves no registers.
pub fn enterSlow(_: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
    const site = m.frames[m.depth - 1].ip - 1;
    const callee = &m.mod.funcs[@intCast(site[0].x.u64)];
    const at = @intFromPtr(fp) - @intFromPtr(m.stack.ptr);
    const end = at + callee.frame_bytes;
    if (end > m.stack.len) m.growStack(end) catch |err| return eng.trap(m, site, eng.exitOf(err));
    const base: Fp = @alignCast(m.stack.ptr + at);
    @memset(base[callee.zero_off..][0..callee.zero_len], 0);
    return eng.next(callee.insts.ptr, base, mem, len, m, table);
}

inline fn leave(fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
    if (m.depth == 0) return .done;
    m.depth -= 1;
    const f = m.frames[m.depth];
    return eng.next(f.ip, @alignCast(fp - f.fp_delta), mem, len, m, table);
}

pub fn ret(_: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
    return leave(fp, mem, len, m, table);
}

pub fn retValue(comptime T: type) eng.Handler {
    return struct {
        fn h(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
            eng.set(T, fp, 0, eng.get(T, fp, ip[0].b));
            return leave(fp, mem, len, m, table);
        }
    }.h;
}

pub fn retImm(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
    eng.set(u64, fp, 0, ip[0].x.u64);
    return leave(fp, mem, len, m, table);
}

pub fn mov(comptime T: type) eng.Handler {
    return struct {
        fn h(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
            eng.set(T, fp, ip[0].a, eng.get(T, fp, ip[0].b));
            return eng.next(ip + 1, fp, mem, len, m, table);
        }
    }.h;
}

pub fn imm64(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
    eng.set(u64, fp, ip[0].a, ip[0].x.u64);
    return eng.next(ip + 1, fp, mem, len, m, table);
}

pub fn imm128(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
    eng.set(V128, fp, ip[0].a, m.mod.consts128[@intCast(ip[0].x.u64)]);
    return eng.next(ip + 1, fp, mem, len, m, table);
}

/// Copies `n` 32-bit locals into consecutive argument slots.
pub fn args(comptime n: usize) eng.Handler {
    return struct {
        fn h(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
            const dst = ip[0].a;
            const srcs = [6]u16{ ip[0].b, ip[0].c, ip[0].x.h[0], ip[0].x.h[1], ip[0].x.h[2], ip[0].x.h[3] };
            inline for (0..n) |i| eng.set(u32, fp, dst + @as(u16, i * 8), eng.get(u32, fp, srcs[i]));
            return eng.next(ip + 1, fp, mem, len, m, table);
        }
    }.h;
}

pub fn select(comptime T: type) eng.Handler {
    return struct {
        fn h(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
            const set = eng.get(T, fp, ip[0].b);
            const unset = eng.get(T, fp, ip[0].c);
            eng.set(T, fp, ip[0].a, if (eng.get(u32, fp, ip[0].x.h[0]) != 0) set else unset);
            return eng.next(ip + 1, fp, mem, len, m, table);
        }
    }.h;
}

pub fn globalGet(comptime T: type) eng.Handler {
    return struct {
        fn h(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
            const idx: usize = @intCast(ip[0].x.u64);
            if (m.global_read_mask) |mask| {
                if (idx < mask.len) mask[idx] = true;
            }
            const cell: *align(1) const T = @ptrCast(&m.globals[idx]);
            eng.set(T, fp, ip[0].a, cell.*);
            return eng.next(ip + 1, fp, mem, len, m, table);
        }
    }.h;
}

pub fn globalSet(comptime T: type) eng.Handler {
    return struct {
        fn h(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
            const cell: *align(1) T = @ptrCast(&m.globals[@intCast(ip[0].x.u64)]);
            cell.* = eng.get(T, fp, ip[0].b);
            return eng.next(ip + 1, fp, mem, len, m, table);
        }
    }.h;
}
