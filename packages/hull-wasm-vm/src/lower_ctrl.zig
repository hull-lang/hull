//! Structured control flow for the register IR: blocks, branches, and block results.
//! Also folds `a and b` / `a or b`, lone conditional jumps, and loop re-tests.

const std = @import("std");
const ir = @import("ir.zig");
const dec = @import("decode.zig");
const lower = @import("lower.zig");
const ops = @import("lower_ops.zig");

const Lower = lower.Lower;
const Frame = lower.Frame;
const ValType = ir.ValType;
const VmError = ir.VmError;
const code = ir.code;
const none = lower.none;

pub const BlockType = struct { params: []const ValType, results: []const ValType };

pub fn slotTotal(types: []const ValType) u32 {
    var n: u32 = 0;
    for (types) |t| n += t.slotBytes();
    return n;
}

/// True if entering a block now would have to write operands below the condition.
pub fn lazyBelowCond(lw: *Lower, n_params: usize) bool {
    if (n_params > 0) return true;
    const end = lw.stack.items.len - @intFromBool(lw.short == null);
    for (lw.stack.items[lw.frame().height..end]) |v| if (v.src == .local) return true;
    return false;
}

pub fn openFrame(lw: *Lower, kind: lower.FrameKind, bt: BlockType, else_chain: u32) VmError!void {
    try lw.frames.append(lw.gpa, .{
        .kind = kind,
        .height = @intCast(lw.stack.items.len - bt.params.len),
        .off = lw.off - slotTotal(bt.params),
        .params = bt.params,
        .results = bt.results,
        .start_pc = lw.pc(),
        .set_log_start = @intCast(lw.set_log.items.len),
        .else_chain = else_chain,
    });
}

pub fn kill(lw: *Lower) VmError!void {
    try lw.resetToFrame();
    lw.frame().dead = true;
}

fn emitReturn(lw: *Lower, results: []const ValType) VmError!void {
    if (results.len == 1 and results[0] != .v128) {
        try lw.checkTypes(results);
        const v = lw.stack.items[lw.stack.items.len - 1];
        if (v.src == .imm) {
            _ = try lw.emit(.{ .op = code.misc(.ret_imm), .x = .{ .u64 = v.src.imm } });
        } else {
            const op: ir.Misc = if (v.ty == .i32 or v.ty == .f32) .ret32 else .ret64;
            _ = try lw.emit(.{ .op = code.misc(op), .b = try lw.slot(v) });
        }
        return;
    }
    try lw.copyResults(results, 0);
    _ = try lw.emit(.{ .op = code.misc(.ret) });
}

/// Emits an unconditional branch (or return) to frame `idx`, leaving the stack as is.
pub fn branchTo(lw: *Lower, idx: usize) VmError!void {
    const target = &lw.frames.items[idx];
    if (target.kind == .func) return emitReturn(lw, target.results);
    if (target.kind != .loop) {
        try lw.copyResults(target.results, target.off);
        target.end_chain = lw.link(try lw.emit(.{ .op = code.misc(.jmp) }), target.end_chain);
        return;
    }
    try lw.copyResults(target.params, target.off);
    if (target.head_exit != none) {
        // Re-test the loop condition here instead of jumping to it.
        var head = lw.insts.items[target.start_pc];
        ops.invert(&head);
        lw.setTarget(try lw.emit(head), target.start_pc + 1);
        const exit = &lw.frames.items[target.head_exit];
        exit.end_chain = lw.link(try lw.emit(.{ .op = code.misc(.jmp) }), exit.end_chain);
        return;
    }
    lw.setTarget(try lw.emit(.{ .op = code.misc(.jmp) }), target.start_pc);
}

pub fn lowerBrIf(lw: *Lower, idx: usize) VmError!void {
    const target = &lw.frames.items[idx];
    const arity = if (target.kind == .loop) target.params.len else target.results.len;
    if (arity > 0 or target.kind == .func) {
        const over = try ops.condBranch(lw, false);
        try branchTo(lw, idx);
        lw.patchHere(over);
        return;
    }
    const chain = try ops.condBranch(lw, true);
    if (target.kind == .loop) {
        var at = chain;
        while (at != none) {
            const next = lw.insts.items[at].x.w.lo;
            lw.setTarget(at, target.start_pc);
            at = next;
        }
        return;
    }
    const top = lw.frame();
    if (top.kind == .loop and chain == top.start_pc) top.head_exit = @intCast(idx);
    target.end_chain = joinChains(lw, chain, target.end_chain);
}

fn joinChains(lw: *Lower, newer: u32, older: u32) u32 {
    var at = newer;
    while (lw.insts.items[at].x.w.lo != none) at = lw.insts.items[at].x.w.lo;
    lw.insts.items[at].x.w.lo = older;
    return newer;
}

pub fn lowerElse(lw: *Lower, r: *dec.Reader) VmError!void {
    const f = lw.frame();
    if (f.kind != .if_then) return error.InvalidControlFlow;
    const is_bool = f.params.len == 0 and f.results.len == 1 and f.results[0] == .i32;
    var rest = f.else_chain;
    if (!f.dead) {
        try checkArmEnd(lw, f);
        if (is_bool) {
            const top = lw.stack.items[lw.stack.items.len - 1];
            const const_else = if (f.end_chain == none) try constElseArm(r) else null;
            if (const_else) |k| {
                lw.short = .{ .chain = f.else_chain, .k = k, .val = try lw.pop(.i32) };
                return closeFrame(lw);
            }
            // `if (c) K else ...`: branch on `c` straight to the constant.
            if (top.src == .imm and lw.pc() == f.start_pc and f.else_chain + 1 == f.start_pc and lw.barrier != f.start_pc) {
                const head = &lw.insts.items[f.else_chain];
                rest = head.x.w.lo;
                ops.invert(head);
                f.const_chain = lw.link(f.else_chain, none);
                f.const_k = @truncate(top.src.imm);
            }
        }
        if (f.const_chain == none) {
            try sinkResults(lw, f);
            f.end_chain = lw.link(try lw.emit(.{ .op = code.misc(.jmp) }), f.end_chain);
        }
    }
    lw.patchHere(rest);
    try lw.resetToFrame();
    lw.undoSets(f.set_log_start);
    f.kind = .if_else;
    f.else_chain = none;
    f.dead = false;
    try lw.pushTemps(f.params);
}

/// Consumes `i32.const K; end` if that is the whole else-arm.
fn constElseArm(r: *dec.Reader) VmError!?u32 {
    var peek = r.*;
    if (try peek.readByte() != 0x41) return null;
    const k = try peek.readI32();
    if (try peek.readByte() != 0x0B) return null;
    r.* = peek;
    return @bitCast(k);
}

fn checkArmEnd(lw: *Lower, f: *const Frame) VmError!void {
    try lw.checkTypes(f.results);
    if (lw.stack.items.len != f.height + f.results.len) return error.InvalidControlFlow;
}

/// Moves the arm's results into the slots its parent will read them from.
fn sinkResults(lw: *Lower, f: *const Frame) VmError!void {
    if (f.results.len == 1) return lw.sink(lw.stack.items[lw.stack.items.len - 1], f.off);
    try lw.copyResults(f.results, f.off);
}

/// Pops the frame and its operands; the caller pushes the results.
fn closeFrame(lw: *Lower) VmError!void {
    try lw.resetToFrame();
    lw.undoSets(lw.frame().set_log_start);
    _ = lw.frames.pop();
}

pub fn lowerEnd(lw: *Lower) VmError!void {
    var f = lw.frame().*;
    if (!f.dead) try checkArmEnd(lw, &f);
    if (f.kind == .func) {
        if (!f.dead) try emitReturn(lw, f.results);
        lw.frames.items.len = 0;
        return;
    }
    if (f.const_chain != none) {
        if (!f.dead and f.end_chain == none) {
            lw.short = .{ .chain = f.const_chain, .k = f.const_k, .val = try lw.pop(.i32) };
            return closeFrame(lw);
        }
        if (!f.dead) {
            try sinkResults(lw, &f);
            f.end_chain = lw.link(try lw.emit(.{ .op = code.misc(.jmp) }), f.end_chain);
        }
        lw.patchHere(f.const_chain);
        _ = try lw.emit(.{ .op = code.misc(.imm64), .a = @intCast(f.off), .x = .{ .u64 = f.const_k } });
    } else if (!f.dead) try sinkResults(lw, &f);

    if (f.kind == .if_then) {
        if (!std.mem.eql(ValType, f.params, f.results)) return error.InvalidControlFlow;
        if (f.results.len == 0) f.else_chain = foldLoneJump(lw, &f);
        lw.patchHere(f.else_chain);
    }
    lw.patchHere(f.end_chain);
    try closeFrame(lw);
    try lw.pushTemps(f.results);
}

/// `if (c) { unreachable }` and `if (c) { br N }` become one conditional instruction.
/// Returns the part of the else chain that still needs patching.
fn foldLoneJump(lw: *Lower, f: *const Frame) u32 {
    if (lw.pc() != f.start_pc + 1 or f.else_chain + 1 != f.start_pc or lw.barrier >= f.start_pc) return f.else_chain;
    const cond = &lw.insts.items[f.else_chain];
    const body = lw.insts.items[f.start_pc];
    const rest = cond.x.w.lo;
    if (body.op == code.misc(.unreachable_op)) {
        ops.toTrap(cond);
    } else if (body.op == code.misc(.jmp)) {
        for (lw.frames.items[0 .. lw.frames.items.len - 1]) |*t| {
            if (t.end_chain != f.start_pc) continue;
            ops.invert(cond);
            cond.x.w.lo = body.x.w.lo;
            t.end_chain = f.else_chain;
            break;
        } else return f.else_chain;
    } else return f.else_chain;
    lw.insts.shrinkRetainingCapacity(f.start_pc);
    return rest;
}
