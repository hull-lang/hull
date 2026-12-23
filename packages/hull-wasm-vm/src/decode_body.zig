//! Single-pass WebAssembly 2.0 + SIMD128 function body decoder.
//! Validates operand types, resolves structured control flow into relative branches,
//! and emits the register IR through `Lower`. Unreachable code is parsed, not emitted.

const std = @import("std");
const ir = @import("ir.zig");
const dec = @import("decode.zig");
const lower = @import("lower.zig");
const ops = @import("lower_ops.zig");
const ctl = @import("lower_ctrl.zig");

const Lower = lower.Lower;
const ValType = ir.ValType;
const VmError = ir.VmError;
const code = ir.code;
const none = lower.none;

fn readBlockType(r: *dec.Reader, types: []const ir.FuncType) VmError!ctl.BlockType {
    if (r.remaining() == 0) return error.UnexpectedEof;
    const one: []const ValType = switch (r.data[r.pos]) {
        0x40 => &.{},
        0x7F => &.{.i32},
        0x7E => &.{.i64},
        0x7D => &.{.f32},
        0x7C => &.{.f64},
        0x7B => &.{.v128},
        else => {
            const idx = try r.readI64();
            if (idx < 0 or @as(u64, @intCast(idx)) >= types.len) return error.InvalidBlockType;
            const ft = types[@intCast(idx)];
            return .{ .params = ft.params, .results = ft.results };
        },
    };
    r.pos += 1;
    return .{ .params = &.{}, .results = one };
}

fn readIndex(r: *dec.Reader, len: usize, err: VmError) VmError!u32 {
    const idx = try r.readU32();
    if (idx >= len) return err;
    return idx;
}

fn readMemArg(r: *dec.Reader, bytes: u8, has_memory: bool) VmError!u32 {
    if (!has_memory) return error.InvalidMemoryIndex;
    if (try r.readU32() > std.math.log2_int(u8, bytes)) return error.InvalidAlignment;
    return r.readU32();
}

/// Lowers one function body. `lw` is scratch space reused across functions; the
/// returned instructions are owned by `arena`.
pub fn decodeFuncBody(lw: *Lower, arena: std.mem.Allocator, body: []const u8, type_idx: u32) VmError!ir.FuncDef {
    const ft = lw.env.types[type_idx];
    var r: dec.Reader = .{ .data = body };
    lw.reset();

    for (ft.params) |ty| try addLocal(lw, ty, false);
    const local_groups = try r.readU32();
    for (0..local_groups) |_| {
        const count = try r.readU32();
        const ty = try ValType.fromByte(try r.readByte());
        if (count > ir.max_locals_per_func) return error.InvalidLocalIndex;
        for (0..count) |_| try addLocal(lw, ty, true);
    }
    lw.max_off = lw.off;

    try lw.frames.append(lw.gpa, .{
        .kind = .func,
        .height = 0,
        .off = lw.off,
        .params = &.{},
        .results = ft.results,
        .start_pc = 0,
        .set_log_start = 0,
    });
    var dead_depth: u32 = 0;
    while (lw.frames.items.len > 0) {
        const op = try r.readByte();
        if (lw.frame().dead) {
            try skipDead(lw, &r, op, &dead_depth);
        } else {
            try lowerOp(lw, &r, op);
        }
    }
    if (r.remaining() != 0) return error.SectionLengthMismatch;

    const has_unset = lw.zero_lo != none;
    return .{
        .type_idx = type_idx,
        .frame_bytes = @max(lw.max_off, ctl.slotTotal(ft.results)),
        .zero_off = if (has_unset) lw.zero_lo else 0,
        .zero_len = if (has_unset) lw.zero_hi - lw.zero_lo else 0,
        .insts = try arena.dupe(ir.Inst, lw.insts.items),
    };
}

fn addLocal(lw: *Lower, ty: ValType, unset: bool) VmError!void {
    if (lw.locals.items.len >= ir.max_locals_per_func) return error.InvalidLocalIndex;
    if (lw.off + ty.slotBytes() > ir.max_frame_bytes - 16) return error.StackOverflow;
    try lw.locals.append(lw.gpa, .{ .ty = ty, .off = @intCast(lw.off), .unset = unset });
    lw.off += ty.slotBytes();
}

/// Parses one opcode of unreachable code; only `else`/`end` can end the region.
fn skipDead(lw: *Lower, r: *dec.Reader, op: u8, depth: *u32) VmError!void {
    switch (op) {
        0x02, 0x03, 0x04 => {
            _ = try readBlockType(r, lw.env.types);
            depth.* += 1;
        },
        0x05 => if (depth.* == 0) try ctl.lowerElse(lw, r),
        0x0B => if (depth.* == 0) try ctl.lowerEnd(lw) else {
            depth.* -= 1;
        },
        0x00, 0x01, 0x0F, 0x1A, 0x1B => {},
        0x0C, 0x0D => _ = try readIndex(r, lw.frames.items.len + depth.*, error.InvalidBranchDepth),
        0x10 => _ = try readIndex(r, lw.env.func_types.len, error.InvalidFunctionIndex),
        0x11 => {
            _ = try readIndex(r, lw.env.types.len, error.InvalidTypeIndex);
            _ = try r.readU32();
        },
        0x20, 0x21, 0x22 => _ = try readIndex(r, lw.locals.items.len, error.InvalidLocalIndex),
        0x23, 0x24 => _ = try readIndex(r, lw.env.globals.len, error.InvalidGlobalIndex),
        0x28...0x3E => _ = try readMemArg(r, ir.memSig(@enumFromInt(op)).bytes, lw.env.has_memory),
        0x3F, 0x40 => if (!lw.env.has_memory or (try r.readByte()) != 0x00) return error.InvalidMemoryIndex,
        0x41 => _ = try r.readI32(),
        0x42 => _ = try r.readI64(),
        0x43 => _ = try r.readF32Bits(),
        0x44 => _ = try r.readF64Bits(),
        0xFD => _ = try readSimd(r, lw.env.has_memory),
        else => if (ir.numericSig(op) == null) return error.UnsupportedOpcode,
    }
}

const SimdOp = union(enum) {
    mem: struct { w: ir.W, off: u32 },
    constant: [16]u8,
    op: struct { s: ir.S, lane: u8 },
};

fn readSimd(r: *dec.Reader, has_memory: bool) VmError!SimdOp {
    const sub = try r.readU32();
    switch (sub) {
        0x00 => return .{ .mem = .{ .w = .v128_load, .off = try readMemArg(r, 16, has_memory) } },
        0x0B => return .{ .mem = .{ .w = .v128_store, .off = try readMemArg(r, 16, has_memory) } },
        0x0C => return .{ .constant = (try r.readBytes(16))[0..16].* },
        else => {},
    }
    const s = std.enums.fromInt(ir.S, sub) orelse return error.UnsupportedOpcode;
    const lane = if (s == .f32x4_extract_lane) try r.readByte() else 0;
    if (lane >= 4) return error.InvalidLaneIndex;
    return .{ .op = .{ .s = s, .lane = lane } };
}

fn lowerOp(lw: *Lower, r: *dec.Reader, op: u8) VmError!void {
    // Only a conditional consumer can use a pending `and`/`or` without a 0/1 value.
    if (op != 0x04 and op != 0x0D) try lw.settleShort();
    switch (op) {
        0x00 => {
            _ = try lw.emit(.{ .op = code.misc(.unreachable_op) });
            try ctl.kill(lw);
        },
        0x01 => {},
        0x02, 0x03 => {
            const bt = try readBlockType(r, lw.env.types);
            try lw.checkTypes(bt.params);
            try lw.settleForBlock(bt.params.len);
            if (op == 0x03) lw.barrier = lw.pc();
            try ctl.openFrame(lw, if (op == 0x02) .block else .loop, bt, none);
        },
        0x04 => {
            const bt = try readBlockType(r, lw.env.types);
            const height = lw.stack.items.len - lw.frame().height;
            if (lw.short == null and height < bt.params.len + 1) return error.StackUnderflow;
            // Moves must precede the branch, which has to stay next to its compare.
            if (ctl.lazyBelowCond(lw, bt.params.len)) {
                try lw.settleShort();
                try lw.settleForBlock(bt.params.len + 1);
            }
            const chain = try ops.condBranch(lw, false);
            try lw.checkTypes(bt.params);
            try ctl.openFrame(lw, .if_then, bt, chain);
        },
        0x05 => try ctl.lowerElse(lw, r),
        0x0B => try ctl.lowerEnd(lw),
        0x0C => {
            const depth = try readIndex(r, lw.frames.items.len, error.InvalidBranchDepth);
            try ctl.branchTo(lw, lw.frames.items.len - 1 - depth);
            try ctl.kill(lw);
        },
        0x0D => {
            const depth = try readIndex(r, lw.frames.items.len, error.InvalidBranchDepth);
            try ctl.lowerBrIf(lw, lw.frames.items.len - 1 - depth);
        },
        0x0F => {
            try ctl.branchTo(lw, 0);
            try ctl.kill(lw);
        },
        0x10 => try ops.call(lw, try readIndex(r, lw.env.func_types.len, error.InvalidFunctionIndex)),
        0x11 => try ops.callIndirect(lw, try readIndex(r, lw.env.types.len, error.InvalidTypeIndex), try r.readU32()),
        0x1A => _ = try lw.popAny(),
        0x1B => try ops.select(lw),
        0x20 => try lw.pushLocal(try readIndex(r, lw.locals.items.len, error.InvalidLocalIndex)),
        0x21, 0x22 => {
            const idx = try readIndex(r, lw.locals.items.len, error.InvalidLocalIndex);
            try lw.setLocal(idx);
            if (op == 0x22) try lw.pushLocal(idx);
        },
        0x23 => try ops.globalGet(lw, try readIndex(r, lw.env.globals.len, error.InvalidGlobalIndex)),
        0x24 => try ops.globalSet(lw, try readIndex(r, lw.env.globals.len, error.InvalidGlobalIndex)),
        0x28...0x3E => {
            const w: ir.W = @enumFromInt(op);
            const sig = ir.memSig(w);
            const off = try readMemArg(r, sig.bytes, lw.env.has_memory);
            if (sig.store) try ops.store(lw, w, off) else try ops.load(lw, w, off);
        },
        0x3F => {
            if (!lw.env.has_memory or (try r.readByte()) != 0x00) return error.InvalidMemoryIndex;
            const dst: u16 = @intCast(lw.off);
            try lw.pushTemp(.i32, try lw.emit(.{ .op = code.misc(.memory_size), .a = dst }));
        },
        0x40 => {
            if (!lw.env.has_memory or (try r.readByte()) != 0x00) return error.InvalidMemoryIndex;
            const delta = try lw.pop(.i32);
            const src = try lw.slot(delta);
            try lw.pushTemp(.i32, try lw.emit(.{ .op = code.misc(.memory_grow), .a = @intCast(delta.home), .b = src }));
        },
        0x41 => try lw.pushImm(.i32, @as(u32, @bitCast(try r.readI32()))),
        0x42 => try lw.pushImm(.i64, @bitCast(try r.readI64())),
        0x43 => try lw.pushImm(.f32, try r.readF32Bits()),
        0x44 => try lw.pushImm(.f64, try r.readF64Bits()),
        0xFD => switch (try readSimd(r, lw.env.has_memory)) {
            .mem => |m| if (m.w == .v128_store) try ops.store(lw, m.w, m.off) else try ops.load(lw, m.w, m.off),
            .constant => |bytes| {
                const idx = lw.consts128.items.len;
                try lw.consts128.append(lw.gpa, bytes);
                const dst: u16 = @intCast(lw.off);
                try lw.pushTemp(.v128, try lw.emit(.{ .op = code.misc(.imm128), .a = dst, .x = .{ .u64 = idx } }));
            },
            .op => |o| try ops.simd(lw, o.s, ir.simdSig(o.s), o.lane),
        },
        else => {
            const sig = ir.numericSig(op) orelse return error.UnsupportedOpcode;
            const w: ir.W = @enumFromInt(op);
            if (sig.n == 2) try ops.binary(lw, w, sig) else try ops.unary(lw, w, sig);
        },
    }
}
