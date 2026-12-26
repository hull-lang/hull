//! Numeric handlers: unary, binary (register/immediate), fused compare-and-branch,
//! and two-rounding f32 multiply/add chains.

const std = @import("std");
const ir = @import("ir.zig");
const eng = @import("engine.zig");
const math = @import("exec_math.zig");

const W = ir.W;
const Ip = eng.Ip;
const Fp = eng.Fp;
const Exit = eng.Exit;
const Machine = eng.Machine;
const Table = eng.Table;

pub fn unary(comptime w: W) eng.Handler {
    const sig = comptime ir.numericSig(@intFromEnum(w)).?;
    const In = eng.NativeOf(sig.in);
    const Out = eng.NativeOf(sig.out);
    return struct {
        fn h(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
            const v = eng.get(In, fp, ip[0].b);
            const out: Out = math.unary(w, In, Out, v) catch |err| return eng.trap(m, ip, eng.exitOf(err));
            eng.set(Out, fp, ip[0].a, out);
            return eng.next(ip + 1, fp, mem, len, m, table);
        }
    }.h;
}

pub fn binary(comptime w: W, comptime mode: ir.Mode) eng.Handler {
    const sig = comptime ir.numericSig(@intFromEnum(w)).?;
    const T = eng.NativeOf(sig.in);
    const Out = eng.NativeOf(sig.out);
    return struct {
        fn h(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
            const lhs = if (mode == .ir) eng.immOf(T, ip[0].x.u64) else eng.get(T, fp, ip[0].b);
            const rhs = if (mode == .ri) eng.immOf(T, ip[0].x.u64) else eng.get(T, fp, ip[0].c);
            if (comptime ir.isCompare(w)) {
                eng.set(u32, fp, ip[0].a, @intFromBool(math.compare(w, T, lhs, rhs)));
            } else {
                const out: Out = math.binary(w, T, lhs, rhs) catch |err| return eng.trap(m, ip, eng.exitOf(err));
                eng.set(Out, fp, ip[0].a, out);
            }
            return eng.next(ip + 1, fp, mem, len, m, table);
        }
    }.h;
}

pub fn compareAct(comptime w: W, comptime imm: bool, comptime act: ir.Act) eng.Handler {
    const sig = comptime ir.numericSig(@intFromEnum(w)).?;
    const T = eng.NativeOf(sig.in);
    return struct {
        fn h(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
            const lhs = eng.get(T, fp, ip[0].b);
            const rhs = if (imm) eng.immOf(T, ip[0].x.w.hi) else eng.get(T, fp, ip[0].c);
            const hit = math.compare(w, T, lhs, rhs) == (act == .br_if or act == .trap_if);
            if (act == .trap_if or act == .trap_unless) {
                if (hit) return eng.trap(m, ip, .unreachable_executed);
                return eng.next(ip + 1, fp, mem, len, m, table);
            }
            // One dispatch per outcome gives each direction its own branch history.
            if (hit) return eng.next(eng.jump(ip), fp, mem, len, m, table);
            return eng.next(ip + 1, fp, mem, len, m, table);
        }
    }.h;
}

pub const Fused = enum { mul_add, mul_sub, acc_add_mul, acc_sub_mul, mul_add_mul, mul_sub_mul, dot3 };

pub fn fusedF32(comptime kind: Fused) eng.Handler {
    return struct {
        fn h(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
            const p = eng.get(f32, fp, ip[0].b) * eng.get(f32, fp, ip[0].c);
            const z = eng.get(f32, fp, ip[0].x.h[0]);
            const out: f32 = switch (kind) {
                .mul_add => p + z,
                .mul_sub => p - z,
                .acc_add_mul => z + p,
                .acc_sub_mul => z - p,
                .mul_add_mul => p + z * eng.get(f32, fp, ip[0].x.h[1]),
                .dot3 => p + z * eng.get(f32, fp, ip[0].x.h[1]) +
                    eng.get(f32, fp, ip[0].x.h[2]) * eng.get(f32, fp, ip[0].x.h[3]),
                .mul_sub_mul => p - z * eng.get(f32, fp, ip[0].x.h[1]),
            };
            eng.set(f32, fp, ip[0].a, out);
            return eng.next(ip + 1, fp, mem, len, m, table);
        }
    }.h;
}

pub fn sub2(ip: Ip, fp: Fp, mem: [*]u8, len: usize, m: *Machine, table: Table) Exit {
    const x = ip[0].x.h;
    eng.set(f32, fp, ip[0].a, eng.get(f32, fp, ip[0].b) - eng.get(f32, fp, ip[0].c));
    eng.set(f32, fp, x[0], eng.get(f32, fp, x[1]) - eng.get(f32, fp, x[2]));
    return eng.next(ip + 1, fp, mem, len, m, table);
}
