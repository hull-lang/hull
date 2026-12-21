//! Pure Layer 1 Slab Core expression, binary operator, function call, and
//! 1-instruction byte-slice (`byte_at` / `byte_set`) & 64-bit scaled SoA
//! (`i64_at` / `i64_set`) x86-64 lowering.
//! Extracted from `core_x64.zig` to keep every file strictly < 400 lines.

const std = @import("std");
const slab_syntax = @import("hull_syntax");
const enc = @import("x64_enc.zig");
const rt = @import("core_x64_runtime.zig");
const core = @import("core_x64.zig");

const lexer = slab_syntax.lexer;
const Tag = lexer.Tag;
const Compiler = core.Compiler;
const CompileError = core.CompileError;
const ARG_REGS = rt.ARG_REGS;

const BinOp = enum(u8) {
    add, sub, mul, div, mod, bit_and, bit_or, bit_xor, shl, shr,
    eq, ne, lt, le, gt, ge, log_and, log_or,
};

fn peekBinOp(c: *const Compiler) ?struct { op: BinOp, prec: u8, width: usize } {
    if (c.isPercent()) return .{ .op = .mod, .prec = 10, .width = 1 };
    if (c.isShift(.lt)) return .{ .op = .shl, .prec = 8, .width = 2 };
    if (c.isShift(.gt)) return .{ .op = .shr, .prec = 8, .width = 2 };
    return switch (c.peek()) {
        .kw_or => .{ .op = .log_or, .prec = 1, .width = 1 },
        .kw_and => .{ .op = .log_and, .prec = 2, .width = 1 },
        .pipe => .{ .op = .bit_or, .prec = 3, .width = 1 },
        .caret => .{ .op = .bit_xor, .prec = 4, .width = 1 },
        .amp => .{ .op = .bit_and, .prec = 5, .width = 1 },
        .eq_eq => .{ .op = .eq, .prec = 6, .width = 1 },
        .bang_eq => .{ .op = .ne, .prec = 6, .width = 1 },
        .lt => .{ .op = .lt, .prec = 7, .width = 1 },
        .lt_eq => .{ .op = .le, .prec = 7, .width = 1 },
        .gt => .{ .op = .gt, .prec = 7, .width = 1 },
        .gt_eq => .{ .op = .ge, .prec = 7, .width = 1 },
        .plus => .{ .op = .add, .prec = 9, .width = 1 },
        .minus => .{ .op = .sub, .prec = 9, .width = 1 },
        .star => .{ .op = .mul, .prec = 10, .width = 1 },
        .slash => .{ .op = .div, .prec = 10, .width = 1 },
        else => null,
    };
}

pub fn emitPrec(c: *Compiler, min_prec: u8) CompileError!void {
    try emitUnary(c);
    while (true) {
        _ = c.skip();
        const info = peekBinOp(c) orelse break;
        if (info.prec < min_prec) break;
        c.pos += info.width;
        if (info.op == .log_and or info.op == .log_or) {
            const l_short = try c.a.newLabel();
            const l_done = try c.a.newLabel();
            try c.a.cmpImm32(.rax, 0);
            if (info.op == .log_and) try c.a.je(l_short) else try c.a.jne(l_short);
            try emitPrec(c, info.prec + 1);
            try c.a.cmpImm32(.rax, 0);
            try c.emitSetBool(.jne);
            try c.a.jmp(l_done);
            c.a.bind(l_short);
            if (info.op == .log_and) try c.a.xorReg32(.rax, .rax) else try c.a.movImm32(.rax, 1);
            c.a.bind(l_done);
            continue;
        }
        try c.a.pushReg(.rax);
        c.eval_depth += 1;
        try emitPrec(c, info.prec + 1);
        try c.a.movReg(.rcx, .rax);
        try c.a.popReg(.rax);
        c.eval_depth -= 1;
        switch (info.op) {
            .add => try c.a.addReg(.rax, .rcx),
            .sub => try c.a.subReg(.rax, .rcx),
            .mul => try c.a.imulReg(.rax, .rcx),
            .div => try emitSignedDivMod(c.a, false),
            .mod => try emitSignedDivMod(c.a, true),
            .bit_and => try c.a.andReg(.rax, .rcx),
            .bit_or => try c.a.orReg(.rax, .rcx),
            .bit_xor => try c.a.xorReg64(.rax, .rcx),
            .shl => try c.a.shlCl(.rax),
            .shr => try c.a.sarCl(.rax),
            .eq, .ne, .lt, .le, .gt, .ge => {
                try c.a.cmpReg(.rax, .rcx);
                try c.emitSetBool(switch (info.op) {
                    .eq => .je, .ne => .jne, .lt => .jl, .le => .jle, .gt => .jg, .ge => .jge,
                    else => unreachable,
                });
            },
            .log_and, .log_or => unreachable,
        }
    }
}

/// Emits signed 64-bit `rax / rcx` or `rax % rcx` with an `rcx == -1` guard so
/// `INT64_MIN / -1` wraps cleanly to `INT64_MIN` and `INT64_MIN % -1` yields `0`
/// instead of raising x86-64 `#DE` (SIGFPE). Clobbers `rdx` and flags; preserves `rcx`.
fn emitSignedDivMod(a: *enc.Assembler, comptime is_mod: bool) enc.EncodeError!void {
    const l_idiv = try a.newLabel();
    const l_done = try a.newLabel();
    try a.cmpImm(.rcx, -1);
    try a.jne(l_idiv);
    if (is_mod) try a.xorReg32(.rax, .rax) else try a.negReg(.rax);
    try a.jmp(l_done);
    a.bind(l_idiv);
    try a.cqo();
    try a.idivReg(.rcx);
    if (is_mod) try a.movReg(.rax, .rdx);
    a.bind(l_done);
}

fn emitUnary(c: *Compiler) CompileError!void {
    if (c.skip() == .minus) {
        c.pos += 1;
        if (c.skip() == .number) {
            const mag = std.fmt.parseInt(u64, c.slice(c.pos), 0) catch return error.InvalidInteger;
            const min_mag: u64 = @as(u64, 1) << 63;
            if (mag > min_mag) return error.InvalidInteger;
            c.pos += 1;
            const val: i64 = if (mag == min_mag) std.math.minInt(i64) else -@as(i64, @intCast(mag));
            return rt.emitImmI64(c.a, .rax, val);
        }
        try emitUnary(c);
        return c.a.negReg(.rax);
    }
    if (c.peek() == .kw_not) {
        c.pos += 1;
        try emitUnary(c);
        try c.a.cmpImm32(.rax, 0);
        return c.emitSetBool(.je);
    }
    switch (c.skip()) {
        .number => {
            const v = std.fmt.parseInt(i64, c.slice(c.pos), 0) catch return error.InvalidInteger;
            c.pos += 1;
            return rt.emitImmI64(c.a, .rax, v);
        },
        .kw_true => { c.pos += 1; return c.a.movImm32(.rax, 1); },
        .kw_false => { c.pos += 1; return c.a.xorReg32(.rax, .rax); },
        .l_paren => { c.pos += 1; try emitPrec(c, 1); return c.expect(.r_paren); },
        .ident => {
            const tok = c.pos;
            const name = c.slice(tok);
            c.pos += 1;
            if (c.skip() == .l_paren and !lexer.hasNewlineBetween(c.source, c.tokens, tok, c.pos)) {
                return emitCall(c, name);
            }
            return c.a.movLoadDisp(.rax, .rbp, c.findLocalOff(name) orelse return error.UndefinedVariable);
        },
        else => return error.SyntaxError,
    }
}

/// Lowers `byte_at(ptr, idx)` -> `MOVZX eax, BYTE PTR [rcx + rax]` and
/// `i64_at(ptr, idx)` -> `MOV rax, QWORD PTR [rcx + rax*8]` (1 instruction, zero call overhead).
fn emitLoadIdx(c: *Compiler, comptime is_i64: bool) CompileError!void {
    try c.expect(.l_paren);
    if (c.skip() == .r_paren) return error.ArityMismatch;
    const ptr_off = try c.tryConsumeSimpleLocal(.comma);
    if (ptr_off == null) {
        try emitPrec(c, 1);
        if (c.skip() == .r_paren) return error.ArityMismatch;
        try c.expect(.comma);
        try c.a.pushReg(.rax);
        c.eval_depth += 1;
    }
    if (c.skip() == .r_paren) return error.ArityMismatch;
    try emitPrec(c, 1);
    if (c.skip() == .comma) return error.ArityMismatch;
    try c.expect(.r_paren);
    if (ptr_off) |po| {
        try c.a.movLoadDisp(.rcx, .rbp, po);
    } else {
        try c.a.popReg(.rcx);
        c.eval_depth -= 1;
    }
    if (is_i64) try c.a.movLoadQwordIdx8(.rax, .rcx, .rax) else try c.a.movzxByteIdx(.rax, .rcx, .rax);
}

/// Lowers `byte_set(ptr, idx, val)` -> `MOV BYTE PTR [rcx + rdx], al` and
/// `i64_set(ptr, idx, val)` -> `MOV QWORD PTR [rcx + rdx*8], rax` (1 instruction, zero call overhead).
fn emitStoreIdx(c: *Compiler, comptime is_i64: bool) CompileError!void {
    try c.expect(.l_paren);
    if (c.skip() == .r_paren) return error.ArityMismatch;
    const ptr_off = try c.tryConsumeSimpleLocal(.comma);
    if (ptr_off == null) {
        try emitPrec(c, 1);
        if (c.skip() == .r_paren) return error.ArityMismatch;
        try c.expect(.comma);
        try c.a.pushReg(.rax);
        c.eval_depth += 1;
    }
    if (c.skip() == .r_paren) return error.ArityMismatch;
    const idx_off = try c.tryConsumeSimpleLocal(.comma);
    if (idx_off == null) {
        try emitPrec(c, 1);
        if (c.skip() == .r_paren) return error.ArityMismatch;
        try c.expect(.comma);
        try c.a.pushReg(.rax);
        c.eval_depth += 1;
    }
    if (c.skip() == .r_paren) return error.ArityMismatch;
    try emitPrec(c, 1);
    if (c.skip() == .comma) return error.ArityMismatch;
    try c.expect(.r_paren);
    if (idx_off) |io| {
        try c.a.movLoadDisp(.rdx, .rbp, io);
    } else {
        try c.a.popReg(.rdx);
        c.eval_depth -= 1;
    }
    if (ptr_off) |po| {
        try c.a.movLoadDisp(.rcx, .rbp, po);
    } else {
        try c.a.popReg(.rcx);
        c.eval_depth -= 1;
    }
    if (is_i64) try c.a.movStoreQwordIdx8(.rcx, .rdx, .rax) else try c.a.movStoreByteIdx(.rcx, .rdx, .rax);
}

fn emitCall(c: *Compiler, callee: []const u8) CompileError!void {
    if (std.mem.eql(u8, callee, "byte_at")) return emitLoadIdx(c, false);
    if (std.mem.eql(u8, callee, "byte_set")) return emitStoreIdx(c, false);
    if (std.mem.eql(u8, callee, "i64_at")) return emitLoadIdx(c, true);
    if (std.mem.eql(u8, callee, "i64_set")) return emitStoreIdx(c, true);
    const fi = c.findFunc(callee) orelse return error.UnknownFunction;
    try c.expect(.l_paren);
    var argc: usize = 0;
    while (c.skip() != .r_paren and c.peek() != .eof) {
        try emitPrec(c, 1);
        try c.a.pushReg(.rax);
        c.eval_depth += 1;
        argc += 1;
        if (c.skip() == .comma) c.pos += 1 else break;
    }
    try c.expect(.r_paren);
    if (argc != c.funcs.items[fi].arity) return error.ArityMismatch;
    var i = argc;
    while (i > 0) : (c.eval_depth -= 1) {
        i -= 1;
        try c.a.popReg(ARG_REGS[i]);
    }
    const pad = (c.eval_depth & 1) != 0;
    if (pad) try c.a.subRsp(8);
    try c.a.call(c.funcs.items[fi].label);
    if (pad) try c.a.addRsp(8);
}
