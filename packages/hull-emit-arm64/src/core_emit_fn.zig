//! Pure Layer 1 Slab Core function-body ARM64 codegen (`FnCodegen`).
//! Emits register-allocated AAPCS64 statements, short-circuit logic, direct
//! branch folding for `if`/`while`, arithmetic/bitwise ops, and recursive `BL` calls.

const std = @import("std");
const ast = @import("core_ast.zig");
const enc = @import("arm64_enc.zig");
const cg_mod = @import("core_codegen.zig");
const intr = @import("core_emit_intrinsics.zig");

const Reg = enc.Reg;
const Label = enc.Label;
const Assembler = enc.Assembler;

pub const CALLEE_REGS = [_]Reg{ .x19, .x20, .x21, .x22, .x23, .x24, .x25, .x26, .x27, .x28 };
pub const LEAF_LOCAL_REGS = [_]Reg{ .x9, .x10, .x11, .x12, .x13, .x14 };
pub const LEAF_SCRATCH_REGS = [_]Reg{ .x1, .x2, .x3, .x4, .x5, .x6, .x7, .x15 };
pub const FRAME_SCRATCH_REGS = [_]Reg{ .x9, .x10, .x11, .x12, .x13, .x14, .x15 };

pub const Loc = union(enum) { reg: Reg, stack: u32 };
pub const LocalBinding = struct { name: []const u8, loc: Loc };
pub const SavedTemp = struct { loc: Loc, kind: enum { scratch, call_reg, stack_slot } };

pub const isByteAtIntrinsic = intr.isByteAtIntrinsic;
pub const isByteSetIntrinsic = intr.isByteSetIntrinsic;
pub const isI64AtIntrinsic = intr.isI64AtIntrinsic;
pub const isI64SetIntrinsic = intr.isI64SetIntrinsic;
pub const isByteIntrinsic = intr.isByteIntrinsic;
pub const isMemIntrinsic = intr.isMemIntrinsic;
pub const exprHasCall = intr.exprHasCall;

pub const FnCodegen = struct {
    a: *Assembler,
    mod: *const ast.CoreModule,
    fn_labels: []const Label,
    bindings: []const LocalBinding,
    leaf_fast: bool,
    call_temp_base: usize,
    call_temp_regs: usize,
    temp_slot_base: u32,
    body_bytes: u32,
    epilogue: Label,
    scratch_sp: usize = 0,
    call_sp: usize = 0,
    stack_sp: u32 = 0,

    fn findLocal(self: *const FnCodegen, name: []const u8) cg_mod.CodegenError!Loc {
        for (self.bindings) |b| if (std.mem.eql(u8, b.name, name)) return b.loc;
        return error.UndefinedVariable;
    }

    pub fn localReg(self: *const FnCodegen, eid: u32) ?Reg {
        return switch (self.mod.exprs.items[eid]) {
            .ident => |name| blk: {
                for (self.bindings) |b| if (std.mem.eql(u8, b.name, name)) {
                    break :blk switch (b.loc) {
                        .reg => |r| r,
                        .stack => null,
                    };
                };
                break :blk null;
            },
            else => null,
        };
    }

    fn smallU12(self: *const FnCodegen, eid: u32) ?u12 {
        return switch (self.mod.exprs.items[eid]) {
            .int_lit => |v| if (v >= 0 and v <= 4095) @intCast(v) else null,
            else => null,
        };
    }

    pub fn loadLoc(self: *FnCodegen, dst: Reg, loc: Loc) enc.EncodeError!void {
        switch (loc) {
            .reg => |r| if (r != dst) try self.a.movReg(dst, r),
            .stack => |slot| {
                const neg_off: i32 = -8 * @as(i32, @intCast(slot + 1));
                if (neg_off >= -256) {
                    try self.a.ldur64(dst, .fp, @intCast(neg_off));
                } else {
                    const sp_off: u15 = @intCast(self.body_bytes - 8 * (slot + 1));
                    try self.a.ldr64(dst, .sp_zr, sp_off);
                }
            },
        }
    }

    pub fn storeLoc(self: *FnCodegen, loc: Loc, src: Reg) enc.EncodeError!void {
        switch (loc) {
            .reg => |r| if (r != src) try self.a.movReg(r, src),
            .stack => |slot| {
                const neg_off: i32 = -8 * @as(i32, @intCast(slot + 1));
                if (neg_off >= -256) {
                    try self.a.stur64(src, .fp, @intCast(neg_off));
                } else {
                    const sp_off: u15 = @intCast(self.body_bytes - 8 * (slot + 1));
                    try self.a.str64(src, .sp_zr, sp_off);
                }
            },
        }
    }

    pub fn pushTemp(self: *FnCodegen, src: Reg, call_safe: bool) enc.EncodeError!SavedTemp {
        if (call_safe) {
            if (self.call_sp < self.call_temp_regs) {
                const r = CALLEE_REGS[self.call_temp_base + self.call_sp];
                self.call_sp += 1;
                try self.a.movReg(r, src);
                return .{ .loc = .{ .reg = r }, .kind = .call_reg };
            }
            const slot = self.temp_slot_base + self.stack_sp;
            self.stack_sp += 1;
            try self.storeLoc(.{ .stack = slot }, src);
            return .{ .loc = .{ .stack = slot }, .kind = .stack_slot };
        }
        const pool = if (self.leaf_fast) &LEAF_SCRATCH_REGS else &FRAME_SCRATCH_REGS;
        if (self.scratch_sp < pool.len) {
            const r = pool[self.scratch_sp];
            self.scratch_sp += 1;
            try self.a.movReg(r, src);
            return .{ .loc = .{ .reg = r }, .kind = .scratch };
        }
        const slot = self.temp_slot_base + self.stack_sp;
        self.stack_sp += 1;
        try self.storeLoc(.{ .stack = slot }, src);
        return .{ .loc = .{ .stack = slot }, .kind = .stack_slot };
    }

    pub fn popTemp(self: *FnCodegen, saved: SavedTemp) void {
        switch (saved.kind) {
            .scratch => self.scratch_sp -= 1,
            .call_reg => self.call_sp -= 1,
            .stack_slot => self.stack_sp -= 1,
        }
    }

    pub fn materializeSaved(self: *FnCodegen, saved: SavedTemp, fallback: Reg) enc.EncodeError!Reg {
        return switch (saved.loc) {
            .reg => |r| r,
            .stack => blk: {
                try self.loadLoc(fallback, saved.loc);
                break :blk fallback;
            },
        };
    }

    pub fn emitBlock(self: *FnCodegen, blk: ast.BlockSpan) cg_mod.CodegenError!void {
        for (self.mod.stmt_lists.items[blk.start..][0..blk.len]) |sid| try self.emitStmt(sid);
    }

    fn emitStmt(self: *FnCodegen, sid: u32) cg_mod.CodegenError!void {
        switch (self.mod.stmts.items[sid]) {
            .let_decl => |ld| try self.emitAssignSet(try self.findLocal(ld.name), ld.init),
            .assign => |as| {
                const loc = try self.findLocal(as.name);
                switch (as.op) {
                    .set => try self.emitAssignSet(loc, as.value),
                    .add_set => try self.emitAssignCompound(loc, as.value, true),
                    .sub_set => try self.emitAssignCompound(loc, as.value, false),
                }
            },
            .if_stmt => |is| {
                const l_end = try self.a.newLabel();
                if (is.else_blk.len > 0) {
                    const l_else = try self.a.newLabel();
                    try self.emitBranchIfFalse(is.cond, l_else);
                    try self.emitBlock(is.then_blk);
                    try self.a.b(l_end);
                    self.a.bind(l_else);
                    try self.emitBlock(is.else_blk);
                } else {
                    try self.emitBranchIfFalse(is.cond, l_end);
                    try self.emitBlock(is.then_blk);
                }
                self.a.bind(l_end);
            },
            .while_stmt => |ws| {
                const l_head = try self.a.newLabel();
                const l_exit = try self.a.newLabel();
                self.a.bind(l_head);
                try self.emitBranchIfFalse(ws.cond, l_exit);
                try self.emitBlock(ws.body);
                try self.a.b(l_head);
                self.a.bind(l_exit);
            },
            .return_stmt => |eid| {
                try self.emitExpr(eid);
                if (self.leaf_fast) try self.a.ret() else try self.a.b(self.epilogue);
            },
            .expr_stmt => |eid| switch (self.mod.exprs.items[eid]) {
                .call => |c| if (intr.isByteSetIntrinsic(c.callee))
                    try intr.emitByteSet(self, c.args_start, c.args_len, false)
                else if (intr.isI64SetIntrinsic(c.callee))
                    try intr.emitI64Set(self, c.args_start, c.args_len, false)
                else
                    try self.emitExpr(eid),
                else => try self.emitExpr(eid),
            },
        }
    }

    fn emitAssignSet(self: *FnCodegen, loc: Loc, val_id: u32) cg_mod.CodegenError!void {
        if (loc == .reg) {
            const dst = loc.reg;
            switch (self.mod.exprs.items[val_id]) {
                .int_lit => |v| return self.a.movImm64(dst, @bitCast(v)),
                .call => |c| if (intr.isByteAtIntrinsic(c.callee)) {
                    return intr.emitByteAt(self, dst, c.args_start, c.args_len);
                } else if (intr.isI64AtIntrinsic(c.callee)) {
                    return intr.emitI64At(self, dst, c.args_start, c.args_len);
                },
                else => {},
            }
            if (self.localReg(val_id)) |src| {
                if (src != dst) try self.a.movReg(dst, src);
                return;
            }
        }
        try self.emitExpr(val_id);
        try self.storeLoc(loc, .x0);
    }

    fn emitAssignCompound(self: *FnCodegen, loc: Loc, val_id: u32, is_add: bool) cg_mod.CodegenError!void {
        if (loc == .reg) {
            const dst = loc.reg;
            if (self.smallU12(val_id)) |imm| {
                return if (is_add) self.a.addImm(dst, dst, imm) else self.a.subImm(dst, dst, imm);
            }
            if (self.localReg(val_id)) |src| {
                return if (is_add) self.a.addReg(dst, dst, src) else self.a.subReg(dst, dst, src);
            }
        }
        try self.emitExpr(val_id);
        if (loc == .reg) {
            const dst = loc.reg;
            return if (is_add) self.a.addReg(dst, dst, .x0) else self.a.subReg(dst, dst, .x0);
        }
        try self.loadLoc(.x8, loc);
        if (is_add) try self.a.addReg(.x0, .x8, .x0) else try self.a.subReg(.x0, .x8, .x0);
        try self.storeLoc(loc, .x0);
    }

    fn emitBranchIfFalse(self: *FnCodegen, cond_id: u32, l_false: Label) cg_mod.CodegenError!void {
        return self.emitBranch(cond_id, l_false, false);
    }

    fn emitBranch(self: *FnCodegen, cond_id: u32, target: Label, jump_if_true: bool) cg_mod.CodegenError!void {
        switch (self.mod.exprs.items[cond_id]) {
            .unary => |u| if (u.op == .log_not) return self.emitBranch(u.operand, target, !jump_if_true),
            .binary => |b| {
                if (b.op == .log_and) {
                    if (!jump_if_true) {
                        try self.emitBranch(b.lhs, target, false);
                        return self.emitBranch(b.rhs, target, false);
                    }
                    const l_skip = try self.a.newLabel();
                    try self.emitBranch(b.lhs, l_skip, false);
                    try self.emitBranch(b.rhs, target, true);
                    self.a.bind(l_skip);
                    return;
                }
                if (b.op == .log_or) {
                    if (jump_if_true) {
                        try self.emitBranch(b.lhs, target, true);
                        return self.emitBranch(b.rhs, target, true);
                    }
                    const l_skip = try self.a.newLabel();
                    try self.emitBranch(b.lhs, l_skip, true);
                    try self.emitBranch(b.rhs, target, false);
                    self.a.bind(l_skip);
                    return;
                }
                if (intr.cmpCond(b.op)) |raw_cond| {
                    const cond = if (jump_if_true) raw_cond else raw_cond.invert();
                    if (self.localReg(b.lhs)) |lr| {
                        if (self.smallU12(b.rhs)) |imm| {
                            try self.a.cmpImm(lr, imm);
                            return self.a.bCond(cond, target);
                        }
                        if (self.localReg(b.rhs)) |rr| {
                            try self.a.cmpReg(lr, rr);
                            return self.a.bCond(cond, target);
                        }
                    }
                    try self.emitExpr(b.lhs);
                    if (self.smallU12(b.rhs)) |imm| {
                        try self.a.cmpImm(.x0, imm);
                        return self.a.bCond(cond, target);
                    }
                    if (self.localReg(b.rhs)) |rr| {
                        try self.a.cmpReg(.x0, rr);
                        return self.a.bCond(cond, target);
                    }
                    const saved = try self.pushTemp(.x0, exprHasCall(self.mod, b.rhs));
                    try self.emitExpr(b.rhs);
                    const lhs_reg = try self.materializeSaved(saved, .x8);
                    try self.a.cmpReg(lhs_reg, .x0);
                    self.popTemp(saved);
                    return self.a.bCond(cond, target);
                }
            },
            else => {},
        }
        try self.emitExpr(cond_id);
        if (jump_if_true) try self.a.cbnz(true, .x0, target) else try self.a.cbz(true, .x0, target);
    }

    pub fn emitExpr(self: *FnCodegen, eid: u32) cg_mod.CodegenError!void {
        switch (self.mod.exprs.items[eid]) {
            .int_lit => |v| try self.a.movImm64(.x0, @bitCast(v)),
            .ident => |name| try self.loadLoc(.x0, try self.findLocal(name)),
            .unary => |u| {
                try self.emitExpr(u.operand);
                switch (u.op) {
                    .neg => try self.a.neg(.x0, .x0),
                    .log_not => {
                        try self.a.cmpImm(.x0, 0);
                        try self.a.cset(.x0, .eq);
                    },
                }
            },
            .binary => |b| try self.emitBinary(b.op, b.lhs, b.rhs),
            .call => |c| if (intr.isByteAtIntrinsic(c.callee))
                try intr.emitByteAt(self, .x0, c.args_start, c.args_len)
            else if (intr.isI64AtIntrinsic(c.callee))
                try intr.emitI64At(self, .x0, c.args_start, c.args_len)
            else if (intr.isByteSetIntrinsic(c.callee))
                try intr.emitByteSet(self, c.args_start, c.args_len, true)
            else if (intr.isI64SetIntrinsic(c.callee))
                try intr.emitI64Set(self, c.args_start, c.args_len, true)
            else
                try self.emitCall(c.callee, c.args_start, c.args_len),
        }
    }

    fn emitBinary(self: *FnCodegen, op: ast.BinOp, lhs: u32, rhs: u32) cg_mod.CodegenError!void {
        if (op == .log_and or op == .log_or) {
            const l_short = try self.a.newLabel();
            const l_end = try self.a.newLabel();
            try self.emitExpr(lhs);
            if (op == .log_and) try self.a.cbz(true, .x0, l_short) else try self.a.cbnz(true, .x0, l_short);
            try self.emitExpr(rhs);
            try self.a.cmpImm(.x0, 0);
            try self.a.cset(.x0, .ne);
            try self.a.b(l_end);
            self.a.bind(l_short);
            try self.a.movz(.x0, if (op == .log_and) 0 else 1, 0);
            self.a.bind(l_end);
            return;
        }
        if ((op == .add or op == .sub) and self.smallU12(rhs) != null) {
            const imm = self.smallU12(rhs).?;
            const src = if (self.localReg(lhs)) |lr| lr else blk: {
                try self.emitExpr(lhs);
                break :blk Reg.x0;
            };
            return if (op == .add) self.a.addImm(.x0, src, imm) else self.a.subImm(.x0, src, imm);
        }
        if (self.localReg(rhs)) |rr| {
            const lr = if (self.localReg(lhs)) |r| r else blk: {
                try self.emitExpr(lhs);
                break :blk Reg.x0;
            };
            return intr.emitBinReg(self, op, lr, rr);
        }
        try self.emitExpr(lhs);
        const saved = try self.pushTemp(.x0, intr.exprHasCall(self.mod, rhs));
        try self.emitExpr(rhs);
        const lr = try self.materializeSaved(saved, .x8);
        try intr.emitBinReg(self, op, lr, .x0);
        self.popTemp(saved);
    }

    fn emitCall(self: *FnCodegen, callee: []const u8, args_start: u32, args_len: u32) cg_mod.CodegenError!void {
        const fi = self.mod.findFunc(callee) orelse return error.UnknownFunction;
        if (args_len != self.mod.funcs.items[fi].params_len) return error.ArityMismatch;
        if (args_len > 8) return error.TooManyArguments;

        const args = self.mod.arg_lists.items[args_start..][0..args_len];
        if (args.len == 0) return self.a.bl(self.fn_labels[fi]);
        if (args.len == 1) {
            try self.emitExpr(args[0]);
            return self.a.bl(self.fn_labels[fi]);
        }

        var saved: [8]SavedTemp = undefined;
        for (0..args.len - 1) |i| {
            try self.emitExpr(args[i]);
            saved[i] = try self.pushTemp(.x0, true);
        }
        try self.emitExpr(args[args.len - 1]);
        try self.a.movReg(@enumFromInt(args.len - 1), .x0);
        var i: usize = args.len - 1;
        while (i > 0) {
            i -= 1;
            try self.loadLoc(@enumFromInt(i), saved[i].loc);
            self.popTemp(saved[i]);
        }
        try self.a.bl(self.fn_labels[fi]);
    }
};
