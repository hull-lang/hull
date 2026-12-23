//! Lowering state shared by the Wasm-to-register-IR passes: a typed abstract operand
//! stack, instruction emission, and forward-branch chains.
//!
//! `local.get` and constants push lazy operands and emit nothing, so consumers read
//! locals and immediates directly. Every stack entry owns a canonical `home` slot
//! that it is written to only when control flow or a local write requires it.

const std = @import("std");
const ir = @import("ir.zig");

const Inst = ir.Inst;
const ValType = ir.ValType;
const VmError = ir.VmError;
const code = ir.code;

/// End of a branch chain / "no defining instruction".
pub const none: u32 = std.math.maxInt(u32);

pub const Src = union(enum) { temp, local: u32, imm: u64 };

pub const Val = struct {
    ty: ValType,
    home: u32,
    src: Src,
    /// Instruction that wrote `home`, if it may still be retargeted or fused.
    def: u32 = none,
};

pub const Local = struct {
    ty: ValType,
    off: u16,
    /// Lazy operands on the stack that still read this local.
    refs: u32 = 0,
    /// Declared (non-parameter) local with no dominating write yet.
    unset: bool,
};

pub const FrameKind = enum { func, block, loop, if_then, if_else };

/// An i32 that equals `k` when any branch in `chain` is taken, else `val`.
/// This is how `a and b` / `a or b` reach the branch that consumes them.
pub const ShortCircuit = struct { chain: u32, k: u32, val: Val };

pub const Frame = struct {
    kind: FrameKind,
    height: u32,
    off: u32,
    params: []const ValType,
    results: []const ValType,
    start_pc: u32,
    set_log_start: u32,
    end_chain: u32 = none,
    else_chain: u32 = none,
    /// Then-arm was the constant `k`; `const_chain` branches there.
    const_chain: u32 = none,
    const_k: u32 = 0,
    /// Frame left by the conditional branch at `start_pc` of a loop.
    head_exit: u32 = none,
    dead: bool = false,
};

pub const Env = struct {
    types: []const ir.FuncType,
    func_types: []const u32,
    globals: []const ir.GlobalDef,
    has_memory: bool,
    /// Linear memory never shrinks below this, so accesses under it need no check.
    min_memory_bytes: u64,
    table_unsupported: bool = false,
};

pub const Lower = struct {
    gpa: std.mem.Allocator,
    env: Env,
    consts128: std.ArrayList([16]u8) = .empty,
    insts: std.ArrayList(Inst) = .empty,
    stack: std.ArrayList(Val) = .empty,
    locals: std.ArrayList(Local) = .empty,
    frames: std.ArrayList(Frame) = .empty,
    /// Locals first written inside a frame; undone when that frame closes.
    set_log: std.ArrayList(u32) = .empty,
    short: ?ShortCircuit = null,
    /// Instructions before this pc may be branch targets and must not be fused.
    barrier: u32 = 0,
    off: u32 = 0,
    max_off: u32 = 0,
    zero_lo: u32 = none,
    zero_hi: u32 = 0,

    pub fn deinit(self: *Lower) void {
        self.insts.deinit(self.gpa);
        self.stack.deinit(self.gpa);
        self.locals.deinit(self.gpa);
        self.frames.deinit(self.gpa);
        self.set_log.deinit(self.gpa);
        self.consts128.deinit(self.gpa);
    }

    pub fn reset(self: *Lower) void {
        self.insts.clearRetainingCapacity();
        self.stack.clearRetainingCapacity();
        self.locals.clearRetainingCapacity();
        self.frames.clearRetainingCapacity();
        self.set_log.clearRetainingCapacity();
        self.short = null;
        self.barrier = 0;
        self.off = 0;
        self.max_off = 0;
        self.zero_lo = none;
        self.zero_hi = 0;
    }

    pub fn pc(self: *const Lower) u32 {
        return @intCast(self.insts.items.len);
    }

    pub fn frame(self: *Lower) *Frame {
        return &self.frames.items[self.frames.items.len - 1];
    }

    pub fn emit(self: *Lower, inst: Inst) VmError!u32 {
        const at = self.pc();
        try self.insts.append(self.gpa, inst);
        return at;
    }

    /// The last instruction, unless a branch may land after it.
    pub fn lastInst(self: *Lower) ?*Inst {
        const n = self.insts.items.len;
        return if (n > self.barrier) &self.insts.items[n - 1] else null;
    }

    /// The defining instruction of `v` when it is the last one emitted.
    pub fn defOf(self: *Lower, v: Val) ?*Inst {
        if (v.src != .temp or v.def == none or v.def + 1 != self.pc()) return null;
        return self.lastInst();
    }

    /// True if `v` was computed by the fusible instruction directly before `at`.
    pub fn definedJustBefore(self: *const Lower, v: Val, at: u32) bool {
        return v.src == .temp and v.def != none and v.def + 1 == at and v.def >= self.barrier;
    }

    /// Joins the last two instructions if both are `local = a - b` on `f32`.
    fn pairSubs(self: *Lower) void {
        const n = self.insts.items.len;
        if (n < self.barrier + 2) return;
        const first = &self.insts.items[n - 2];
        const second = self.insts.items[n - 1];
        const sub = code.bin(.f32_sub, .rr);
        if (first.op != sub or second.op != sub or first.a >= self.frames.items[0].off) return;
        first.op = code.misc(.f32_sub2);
        first.x = .{ .h = .{ second.a, second.b, second.c, 0 } };
        self.insts.shrinkRetainingCapacity(n - 1);
    }

    // --- Operand stack ---

    fn pushVal(self: *Lower, ty: ValType, src: Src, def: u32) VmError!void {
        const home = self.off;
        self.off += ty.slotBytes();
        if (self.off > ir.max_frame_bytes - 16) return error.StackOverflow;
        self.max_off = @max(self.max_off, self.off);
        try self.stack.append(self.gpa, .{ .ty = ty, .home = home, .src = src, .def = def });
    }

    pub fn pushTemp(self: *Lower, ty: ValType, def: u32) VmError!void {
        return self.pushVal(ty, .temp, def);
    }

    pub fn pushImm(self: *Lower, ty: ValType, bits: u64) VmError!void {
        return self.pushVal(ty, .{ .imm = bits }, none);
    }

    pub fn pushLocal(self: *Lower, idx: u32) VmError!void {
        const l = &self.locals.items[idx];
        if (l.unset) {
            self.zero_lo = @min(self.zero_lo, l.off);
            self.zero_hi = @max(self.zero_hi, l.off + l.ty.slotBytes());
        }
        try self.pushVal(l.ty, .{ .local = idx }, none);
        l.refs += 1;
    }

    pub fn popAny(self: *Lower) VmError!Val {
        if (self.stack.items.len <= self.frame().height) return error.StackUnderflow;
        const v = self.stack.pop().?;
        self.off = v.home;
        if (v.src == .local) self.locals.items[v.src.local].refs -= 1;
        return v;
    }

    pub fn pop(self: *Lower, ty: ValType) VmError!Val {
        const v = try self.popAny();
        if (v.ty != ty) return error.TypeMismatch;
        return v;
    }

    /// Drops everything above the current frame's entry height.
    pub fn resetToFrame(self: *Lower) VmError!void {
        while (self.stack.items.len > self.frame().height) _ = try self.popAny();
    }

    /// Slot holding `v`, materializing an immediate into its home.
    pub fn slot(self: *Lower, v: Val) VmError!u16 {
        switch (v.src) {
            .temp => return @intCast(v.home),
            .local => |i| return self.locals.items[i].off,
            .imm => {
                try self.moveTo(v, v.home);
                return @intCast(v.home);
            },
        }
    }

    pub fn emitMove(self: *Lower, ty: ValType, dst: u32, src: u32) VmError!void {
        if (dst == src) return;
        const op: ir.Misc = switch (ty) {
            .i32, .f32 => .mov32,
            .i64, .f64 => .mov64,
            .v128 => .mov128,
        };
        _ = try self.emit(.{ .op = code.misc(op), .a = @intCast(dst), .b = @intCast(src) });
    }

    pub fn moveTo(self: *Lower, v: Val, dst: u32) VmError!void {
        switch (v.src) {
            .temp => try self.emitMove(v.ty, dst, v.home),
            .local => |i| try self.emitMove(v.ty, dst, self.locals.items[i].off),
            .imm => |bits| _ = try self.emit(.{ .op = code.misc(.imm64), .a = @intCast(dst), .x = .{ .u64 = bits } }),
        }
    }

    /// Stores a popped value into `dst`, writing it there directly when its defining
    /// instruction was just emitted.
    pub fn sink(self: *Lower, v: Val, dst: u32) VmError!void {
        if (self.defOf(v)) |inst| {
            inst.a = @intCast(dst);
        } else try self.moveTo(v, dst);
    }

    fn settleVal(self: *Lower, v: *Val) VmError!void {
        if (v.src == .temp) return;
        try self.moveTo(v.*, v.home);
        if (v.src == .local) self.locals.items[v.src.local].refs -= 1;
        v.src = .temp;
        v.def = none;
    }

    /// Materializes lazy reads of `idx` before it is overwritten.
    pub fn spillLocal(self: *Lower, idx: u32) VmError!void {
        var i = self.stack.items.len;
        while (self.locals.items[idx].refs > 0) {
            i -= 1;
            const v = &self.stack.items[i];
            if (v.src == .local and v.src.local == idx) try self.settleVal(v);
        }
    }

    /// Makes this frame's operands independent of control flow entered next.
    /// The top `n_params` also become temps because branches may rewrite them.
    pub fn settleForBlock(self: *Lower, n_params: usize) VmError!void {
        const items = self.stack.items;
        if (items.len < self.frame().height + n_params) return error.StackUnderflow;
        for (items[self.frame().height..], self.frame().height..) |*v, i| {
            if (v.src == .local or i >= items.len - n_params) try self.settleVal(v);
        }
    }

    pub fn setLocal(self: *Lower, idx: u32) VmError!void {
        const l = &self.locals.items[idx];
        const v = try self.pop(l.ty);
        if (l.refs > 0) try self.spillLocal(idx);
        if (v.src != .local or v.src.local != idx) {
            const retargeted = self.defOf(v) != null;
            try self.sink(v, l.off);
            if (retargeted) self.pairSubs();
        }
        if (l.unset) {
            l.unset = false;
            try self.set_log.append(self.gpa, idx);
        }
    }

    /// Writes made inside a closed frame no longer dominate what follows.
    pub fn undoSets(self: *Lower, start: u32) void {
        for (self.set_log.items[start..]) |idx| self.locals.items[idx].unset = true;
        self.set_log.shrinkRetainingCapacity(start);
    }

    // --- Forward-branch chains (linked through `x.w.lo` until patched) ---

    pub fn link(self: *Lower, at: u32, chain: u32) u32 {
        self.insts.items[at].x.w.lo = chain;
        return at;
    }

    pub fn setTarget(self: *Lower, at: u32, target: u32) void {
        const disp = @as(i32, @intCast(target)) - @as(i32, @intCast(at));
        self.insts.items[at].x.w.lo = @bitCast(disp);
    }

    pub fn patchHere(self: *Lower, chain: u32) void {
        var at = chain;
        while (at != none) {
            const next = self.insts.items[at].x.w.lo;
            self.setTarget(at, self.pc());
            at = next;
            self.barrier = self.pc();
        }
    }

    // --- Block results ---

    pub fn checkTypes(self: *Lower, types: []const ValType) VmError!void {
        const items = self.stack.items;
        if (items.len < self.frame().height + types.len) return error.StackUnderflow;
        for (items[items.len - types.len ..], types) |v, t| if (v.ty != t) return error.TypeMismatch;
    }

    /// Copies the top `types.len` values to `dst` without changing the stack, so it
    /// is also valid on the taken side of a conditional branch.
    pub fn copyResults(self: *Lower, types: []const ValType, dst: u32) VmError!void {
        try self.checkTypes(types);
        const vals = self.stack.items[self.stack.items.len - types.len ..];
        if (vals.len == 1) return self.moveTo(vals[0], dst);
        // Homes sit at or above `dst`, so an ascending copy never clobbers a source.
        for (vals) |v| if (v.src != .temp) try self.moveTo(v, v.home);
        var to = dst;
        for (vals) |v| {
            try self.emitMove(v.ty, to, v.home);
            to += v.ty.slotBytes();
        }
    }

    pub fn pushTemps(self: *Lower, types: []const ValType) VmError!void {
        for (types) |t| try self.pushTemp(t, none);
    }

    /// Turns a pending `and`/`or` into a plain 0/1-style temp.
    pub fn settleShort(self: *Lower) VmError!void {
        const s = self.short orelse return;
        self.short = null;
        try self.sink(s.val, s.val.home);
        const over = self.link(try self.emit(.{ .op = code.misc(.jmp) }), none);
        self.patchHere(s.chain);
        _ = try self.emit(.{ .op = code.misc(.imm64), .a = @intCast(s.val.home), .x = .{ .u64 = s.k } });
        self.patchHere(over);
        try self.pushTemp(.i32, none);
    }
};
