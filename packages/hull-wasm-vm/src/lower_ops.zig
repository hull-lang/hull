//! Numeric, memory, call, and compare-and-branch lowering with instruction fusion.
//! Fusion only rewrites the most recent instructions and never crosses `Lower.barrier`.

const std = @import("std");
const ir = @import("ir.zig");
const lower = @import("lower.zig");

const Inst = ir.Inst;
const W = ir.W;
const Act = ir.Act;
const Val = lower.Val;
const Lower = lower.Lower;
const ValType = ir.ValType;
const VmError = ir.VmError;
const code = ir.code;
const none = lower.none;

const BinInst = struct { w: W, mode: ir.Mode };

fn binOf(inst: *const Inst) ?BinInst {
    if (inst.op >= code.un_base) return null;
    return .{ .w = @enumFromInt(inst.op / 3), .mode = @enumFromInt(inst.op % 3) };
}

/// Integer op equal to `w` with its operands exchanged. Floats keep their operand
/// order so NaN payloads propagate exactly as written.
fn swapped(w: W) ?W {
    return switch (w) {
        .i32_eq, .i32_ne, .i32_add, .i32_mul, .i32_and, .i32_or, .i32_xor => w,
        .i64_eq, .i64_ne, .i64_add, .i64_mul, .i64_and, .i64_or, .i64_xor => w,
        .i32_lt_s => .i32_gt_s,
        .i32_lt_u => .i32_gt_u,
        .i32_gt_s => .i32_lt_s,
        .i32_gt_u => .i32_lt_u,
        .i32_le_s => .i32_ge_s,
        .i32_le_u => .i32_ge_u,
        .i32_ge_s => .i32_le_s,
        .i32_ge_u => .i32_le_u,
        else => null,
    };
}

pub fn unary(self: *Lower, w: W, sig: ir.Sig) VmError!void {
    const v = try self.pop(sig.in);
    switch (w) {
        // Same bits, same slot width: only the static type changes.
        .i32_reinterpret_f32, .i64_reinterpret_f64, .f32_reinterpret_i32, .f64_reinterpret_i64 => {
            if (v.src == .imm) return self.pushImm(sig.out, v.src.imm);
            if (v.src == .temp) return self.pushTemp(sig.out, v.def);
        },
        else => {},
    }
    const src = try self.slot(v);
    try self.pushTemp(sig.out, try self.emit(.{ .op = code.un(w), .a = @intCast(v.home), .b = src }));
}

pub fn binary(self: *Lower, w_in: W, sig: ir.Sig) VmError!void {
    var w = w_in;
    var rhs = try self.pop(sig.in);
    var lhs = try self.pop(sig.in);
    const home: u16 = @intCast(lhs.home);
    if (lhs.src == .imm and rhs.src != .imm) {
        if (swapped(w)) |sw| {
            w = sw;
            std.mem.swap(Val, &lhs, &rhs);
        }
    }
    if (try fuseMulAdd(self, w, lhs, rhs, home)) return;
    if (try fuseCheckedShift(self, w, lhs, rhs, home)) return;

    const inst: Inst = if (rhs.src == .imm)
        .{ .op = code.bin(w, .ri), .a = home, .b = try self.slot(lhs), .x = .{ .u64 = rhs.src.imm } }
    else if (lhs.src == .imm)
        .{ .op = code.bin(w, .ir), .a = home, .c = try self.slot(rhs), .x = .{ .u64 = lhs.src.imm } }
    else
        .{ .op = code.bin(w, .rr), .a = home, .b = try self.slot(lhs), .c = try self.slot(rhs) };
    try self.pushTemp(sig.out, try self.emit(inst));
}

fn isMulRR(inst: *const Inst) bool {
    return inst.op == code.bin(.f32_mul, .rr);
}

/// `a*b +- c*d`, `z +- a*b`, and `a*b +- z` as one instruction, rounding twice.
fn fuseMulAdd(self: *Lower, w: W, lhs: Val, rhs: Val, home: u16) VmError!bool {
    if (w != .f32_add and w != .f32_sub) return false;
    const add = w == .f32_add;
    const items = &self.insts;
    var fused: Inst = undefined;
    if (self.defOf(rhs)) |m2| {
        if (!isMulRR(m2)) return false;
        const at2 = self.pc() - 1;
        if (self.definedJustBefore(lhs, at2) and isMulRR(&items.items[lhs.def])) {
            const m1 = items.items[lhs.def];
            fused = .{
                .op = code.misc(if (add) .f32_mul_add_mul else .f32_mul_sub_mul),
                .a = home,
                .b = m1.b,
                .c = m1.c,
                .x = .{ .h = .{ m2.b, m2.c, 0, 0 } },
            };
            items.shrinkRetainingCapacity(lhs.def);
        } else if (add and self.definedJustBefore(lhs, at2) and items.items[lhs.def].op == code.misc(.f32_mul_add_mul)) {
            fused = items.items[lhs.def];
            fused.op = code.misc(.f32_dot3);
            fused.a = home;
            fused.x.h[2] = m2.b;
            fused.x.h[3] = m2.c;
            items.shrinkRetainingCapacity(lhs.def);
        } else {
            if (lhs.src == .imm) return false;
            fused = .{
                .op = code.misc(if (add) .f32_acc_add_mul else .f32_acc_sub_mul),
                .a = home,
                .b = m2.b,
                .c = m2.c,
                .x = .{ .h = .{ try self.slot(lhs), 0, 0, 0 } },
            };
            items.shrinkRetainingCapacity(at2);
        }
    } else if (self.defOf(lhs)) |m1| {
        if (!isMulRR(m1) or rhs.src == .imm) return false;
        fused = .{
            .op = code.misc(if (add) .f32_mul_add else .f32_mul_sub),
            .a = home,
            .b = m1.b,
            .c = m1.c,
            .x = .{ .h = .{ try self.slot(rhs), 0, 0, 0 } },
        };
        items.shrinkRetainingCapacity(self.pc() - 1);
    } else return false;
    try self.pushTemp(.f32, try self.emit(fused));
    return true;
}

/// Folds `T = X; if (T >= N) unreachable; T << k` into `chk_shl`.
fn fuseCheckedShift(self: *Lower, w: W, lhs: Val, rhs: Val, home: u16) VmError!bool {
    if (w != .i32_shl or rhs.src != .imm or lhs.src != .local) return false;
    const trap = self.lastInst() orelse return false;
    const t = self.locals.items[lhs.src.local].off;
    if (trap.op != code.br(.i32_ge_u, true, .trap_if) or trap.b != t) return false;
    const limit = trap.x.w.hi;
    self.insts.shrinkRetainingCapacity(self.pc() - 1);
    var x = t;
    if (self.lastInst()) |mov| {
        if (mov.op == code.misc(.mov32) and mov.a == t) {
            x = mov.b;
            self.insts.shrinkRetainingCapacity(self.pc() - 1);
        }
    }
    const shift: u32 = @as(u5, @truncate(rhs.src.imm));
    try self.pushTemp(.i32, try self.emit(.{
        .op = code.misc(.chk_shl),
        .a = home,
        .b = x,
        .c = t,
        .x = .{ .w = .{ .lo = shift, .hi = limit } },
    }));
    return true;
}

/// Folds the address computation of a memory access into the access, if possible.
fn fuseAddress(self: *Lower, w: W, addr: Val, off: u32) ?Inst {
    const bytes: u64 = ir.memSig(w).bytes;
    const min = self.env.min_memory_bytes;
    if (addr.src == .imm) {
        const ea = @as(u64, @as(u32, @truncate(addr.src.imm))) + off;
        if (ea + bytes > min) return null;
        return .{ .op = code.mem(w, .abs), .x = .{ .w = .{ .lo = @intCast(ea), .hi = 0 } } };
    }
    const def = (self.defOf(addr) orelse return null).*;
    if (def.op == code.misc(.chk_shl)) {
        if ((@as(u64, 1) << @intCast(def.x.w.lo)) != bytes) return null;
        if (@as(u64, def.x.w.hi) * bytes + off > min) return null;
        self.insts.shrinkRetainingCapacity(self.pc() - 1);
        return .{ .op = code.mem(w, .chk), .b = def.b, .c = def.c, .x = .{ .w = .{ .lo = off, .hi = def.x.w.hi } } };
    }
    if (def.op == code.bin(.i32_shl, .ri)) {
        self.insts.shrinkRetainingCapacity(self.pc() - 1);
        const shift: u16 = @as(u5, @truncate(def.x.u64));
        return .{ .op = code.mem(w, .idx), .b = def.b, .c = shift, .x = .{ .w = .{ .lo = off, .hi = 0 } } };
    }
    return null;
}

pub fn load(self: *Lower, w: W, off: u32) VmError!void {
    const addr = try self.pop(.i32);
    var inst = fuseAddress(self, w, addr, off) orelse Inst{
        .op = code.mem(w, .reg),
        .b = try self.slot(addr),
        .x = .{ .w = .{ .lo = off, .hi = 0 } },
    };
    inst.a = @intCast(addr.home);
    try self.pushTemp(ir.memSig(w).ty, try self.emit(inst));
}

pub fn store(self: *Lower, w: W, off: u32) VmError!void {
    const val = try self.pop(ir.memSig(w).ty);
    const addr = try self.pop(.i32);
    // A computed value sits between the address and the store, so only constant
    // addresses fuse then (`defOf` already rejects everything else).
    var inst = fuseAddress(self, w, addr, off) orelse Inst{
        .op = code.mem(w, .reg),
        .b = try self.slot(addr),
        .x = .{ .w = .{ .lo = off, .hi = 0 } },
    };
    inst.a = try self.slot(val);
    _ = try self.emit(inst);
}

pub fn simd(self: *Lower, s: ir.S, sig: ir.Sig, lane: u8) VmError!void {
    var inst: Inst = .{ .op = code.simd(s), .x = .{ .u64 = lane } };
    if (sig.n == 3) {
        inst.x = .{ .h = .{ try self.slot(try self.pop(sig.in)), 0, 0, 0 } };
        inst.c = try self.slot(try self.pop(sig.in));
    } else if (sig.n == 2) {
        inst.c = try self.slot(try self.pop(if (ir.isSimdShift(s)) .i32 else sig.in));
    }
    const lhs = try self.pop(sig.in);
    inst.b = try self.slot(lhs);
    inst.a = @intCast(lhs.home);
    try self.pushTemp(sig.out, try self.emit(inst));
}

pub fn select(self: *Lower) VmError!void {
    const cond = try self.pop(.i32);
    const if_zero = try self.popAny();
    const if_set = try self.pop(if_zero.ty);
    const op: ir.Misc = switch (if_set.ty) {
        .i32, .f32 => .select32,
        .i64, .f64 => .select64,
        .v128 => .select128,
    };
    try self.pushTemp(if_set.ty, try self.emit(.{
        .op = code.misc(op),
        .a = @intCast(if_set.home),
        .b = try self.slot(if_set),
        .c = try self.slot(if_zero),
        .x = .{ .h = .{ try self.slot(cond), 0, 0, 0 } },
    }));
}

pub fn globalGet(self: *Lower, idx: u32) VmError!void {
    const g = self.env.globals[idx];
    const op: ir.Misc = switch (g.val_type) {
        .i32, .f32 => .global_get32,
        .i64, .f64 => .global_get64,
        .v128 => .global_get128,
    };
    const dst: u16 = @intCast(self.off);
    try self.pushTemp(g.val_type, try self.emit(.{ .op = code.misc(op), .a = dst, .x = .{ .u64 = idx } }));
}

pub fn globalSet(self: *Lower, idx: u32) VmError!void {
    const g = self.env.globals[idx];
    if (!g.mutable) return error.ImmutableGlobal;
    const src = try self.slot(try self.pop(g.val_type));
    const op: ir.Misc = switch (g.val_type) {
        .i32, .f32 => .global_set32,
        .i64, .f64 => .global_set64,
        .v128 => .global_set128,
    };
    _ = try self.emit(.{ .op = code.misc(op), .b = src, .x = .{ .u64 = idx } });
}

pub fn call(self: *Lower, func_idx: u32) VmError!void {
    const ft = self.env.types[self.env.func_types[func_idx]];
    try self.checkTypes(ft.params);
    const args = self.stack.items[self.stack.items.len - ft.params.len ..];
    const base: u16 = @intCast(if (args.len > 0) args[0].home else self.off);
    var i: usize = 0;
    while (i < args.len) {
        const run = localRun(args[i..]);
        if (run < 2) {
            if (args[i].src != .temp) try self.moveTo(args[i], args[i].home);
            i += 1;
            continue;
        }
        var srcs: [6]u16 = .{0} ** 6;
        for (args[i..][0..run], 0..) |v, k| srcs[k] = self.locals.items[v.src.local].off;
        const op: ir.Misc = @enumFromInt(@intFromEnum(ir.Misc.args2) + @as(u8, @intCast(run - 2)));
        _ = try self.emit(.{
            .op = code.misc(op),
            .a = @intCast(args[i].home),
            .b = srcs[0],
            .c = srcs[1],
            .x = .{ .h = srcs[2..6].* },
        });
        i += run;
    }
    for (ft.params) |_| _ = try self.popAny();
    _ = try self.emit(.{ .op = code.misc(.call), .a = base, .x = .{ .u64 = func_idx } });
    try self.pushTemps(ft.results);
}

pub fn callIndirect(self: *Lower, type_idx: u32, table_idx: u32) VmError!void {
    if (table_idx != 0) return error.InvalidTableIndex;
    if (self.env.table_unsupported) return error.UnsupportedOpcode;
    const idx_val = try self.pop(.i32);
    const idx_slot = try self.slot(idx_val);
    const ft = self.env.types[type_idx];
    try self.checkTypes(ft.params);
    const args = self.stack.items[self.stack.items.len - ft.params.len ..];
    const base: u16 = @intCast(if (args.len > 0) args[0].home else self.off);
    for (args) |v| {
        if (v.src != .temp) try self.moveTo(v, v.home);
    }
    for (ft.params) |_| _ = try self.popAny();
    _ = try self.emit(.{
        .op = code.misc(.call_indirect),
        .a = base,
        .b = idx_slot,
        .x = .{ .w = .{ .lo = type_idx, .hi = table_idx } },
    });
    try self.pushTemps(ft.results);
}

/// Length (up to 6) of the leading run of 32-bit lazy locals.
fn localRun(vals: []const Val) usize {
    for (vals, 0..) |v, i| {
        if (i == 6 or v.src != .local or v.ty.slotBytes() != 8 or (v.ty != .i32 and v.ty != .f32)) return i;
    }
    return @min(vals.len, 6);
}

/// Pops the condition and emits a branch taken when its truth equals `sense`.
/// Returns the unpatched chain, newest instruction first.
pub fn condBranch(self: *Lower, sense: bool) VmError!u32 {
    const s = self.short orelse return branchOn(self, try self.pop(.i32), sense);
    self.short = null;
    const at = try branchOn(self, s.val, sense);
    if ((s.k != 0) == sense) return self.link(at, s.chain);
    self.patchHere(s.chain);
    return at;
}

fn branchOn(self: *Lower, cond: Val, sense_in: bool) VmError!u32 {
    var sense = sense_in;
    if (self.defOf(cond) != null) {
        while (self.lastInst()) |last| {
            if (last.a != cond.home) break;
            if (last.op == code.un(.i32_eqz)) {
                const src = last.b;
                self.insts.shrinkRetainingCapacity(self.pc() - 1);
                sense = !sense;
                if (src == cond.home) {
                    const prev = self.lastInst();
                    if (prev != null and prev.?.a == cond.home and definesBool(prev.?)) continue;
                }
                return emitTruth(self, src, sense);
            }
            const inst = fuseCompare(last, sense) orelse break;
            self.insts.shrinkRetainingCapacity(self.pc() - 1);
            return self.emit(inst);
        }
    }
    return emitTruth(self, try self.slot(cond), sense);
}

fn definesBool(inst: *const Inst) bool {
    if (inst.op == code.un(.i32_eqz)) return true;
    const b = binOf(inst) orelse return false;
    return ir.isCompare(b.w);
}

fn emitTruth(self: *Lower, src: u16, sense: bool) VmError!u32 {
    return self.emit(.{ .op = code.misc(if (sense) .br_nz else .br_z), .b = src, .x = .{ .w = .{ .lo = none, .hi = 0 } } });
}

fn fuseCompare(cmp: *const Inst, sense: bool) ?Inst {
    const b = binOf(cmp) orelse return null;
    if (!ir.isCompare(b.w) or b.mode == .ir) return null;
    const imm = b.mode == .ri;
    // The displacement leaves 32 bits for an immediate.
    if (imm and ir.numericSig(@intFromEnum(b.w)).?.in != .i32 and ir.numericSig(@intFromEnum(b.w)).?.in != .f32) return null;
    return .{
        .op = code.br(b.w, imm, if (sense) .br_if else .br_unless),
        .b = cmp.b,
        .c = cmp.c,
        .x = .{ .w = .{ .lo = none, .hi = if (imm) cmp.x.w.lo else 0 } },
    };
}

/// Flips the condition of an instruction made by `condBranch`.
pub fn invert(inst: *Inst) void {
    if (inst.op < code.misc_base) {
        inst.op = code.br_base + ((inst.op - code.br_base) ^ 1);
    } else {
        inst.op = code.misc(if (inst.op == code.misc(.br_nz)) .br_z else .br_nz);
    }
}

/// Turns `branch over a trap` into a conditional trap.
pub fn toTrap(inst: *Inst) void {
    invert(inst);
    if (inst.op < code.misc_base) {
        inst.op += @intFromEnum(Act.trap_if);
    } else {
        inst.op = code.misc(if (inst.op == code.misc(.br_nz)) .trap_nz else .trap_z);
    }
}
