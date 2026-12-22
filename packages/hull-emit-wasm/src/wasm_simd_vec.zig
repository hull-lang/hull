//! Eligibility and dependence analysis for auto-vectorized `for iv in a..b` loops.
//! The input is the scalar bytecode of one loop body, so types, literals, and builtins are
//! already resolved. The body lifts to a value-numbered list of 4-lane nodes, or fails with
//! `error.NotVectorizable`, and then the scalar loop runs alone.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const enc = @import("wasm_enc.zig");
const simd = @import("wasm_simd_enc.zig");

const Simd = simd.Simd;
pub const LiftError = error{ NotVectorizable, OutOfMemory };

pub const none: u32 = std.math.maxInt(u32);
/// Hash-indexed value numbering supports large multi-column simulation bodies.
const max_nodes = 2048;
const max_cap: u32 = 1 << 29;

const NodeKey = struct {
    kind: Kind,
    op: u8,
    ty: enc.ValType,
    a: u32,
    b: u32,
    c: u32,
    imm: u32,
};

pub const Kind = enum {
    /// Same scalar in each iteration. `op` is a scalar opcode.
    inv,
    /// The induction variable.
    iv,
    /// `iv << 2` after a bounds check against `imm` rows.
    addr,
    /// Four lanes. `op` is a `Simd` opcode.
    vec,
    /// Comparison with a lane operand or `iv`. `op` is a scalar opcode.
    cond,
    /// `v128.store` of `a` at column offset `imm`.
    store,
};

pub const Node = struct {
    kind: Kind,
    op: u8 = 0,
    ty: enc.ValType = .i32,
    /// Operand nodes. A lane load has none; its `c` counts earlier stores to the column.
    a: u32 = none,
    b: u32 = none,
    c: u32 = none,
    /// Constant bits, local slot, memory offset, or row count.
    imm: u32 = 0,
    /// Number of stores before this node.
    epoch: u32 = 0,

    fn key(self: Node) NodeKey {
        return .{ .kind = self.kind, .op = self.op, .ty = self.ty, .a = self.a, .b = self.b, .c = self.c, .imm = self.imm };
    }
};

pub const LoopBody = struct {
    /// Scalar bytecode of one iteration.
    code: []const u8,
    iv_slot: u32,
    /// Type of each function local, indexed by slot.
    local_types: []const enc.ValType,
    /// Locals that a statement after the loop can read.
    live_out: []const u32,
};

/// Bytes that a memory access can touch over the whole loop.
const Region = struct { off: u64, len: u64, by_iv: bool, written: bool };

pub const Lifter = struct {
    gpa: std.mem.Allocator,
    body: LoopBody,
    at: usize = 0,
    nodes: std.ArrayList(Node) = .empty,
    value_map: std.AutoHashMapUnmanaged(NodeKey, u32) = .empty,
    stack: std.ArrayList(u32) = .empty,
    regions: std.ArrayList(Region) = .empty,
    /// Node that each local holds, or `none` before its first write.
    current: []u32,
    /// Locals that supplied a value from outside the iteration.
    read_outer: []bool,
    epoch: u32 = 0,
    last_cap: u32 = 0,
    /// Each access traps unless `iv < min_cap`.
    min_cap: u32 = max_cap,

    pub fn init(gpa: std.mem.Allocator, body: LoopBody) !Lifter {
        const current = try gpa.alloc(u32, body.local_types.len);
        errdefer gpa.free(current);
        @memset(current, none);
        const read_outer = try gpa.alloc(bool, body.local_types.len);
        @memset(read_outer, false);
        return .{ .gpa = gpa, .body = body, .current = current, .read_outer = read_outer };
    }

    pub fn deinit(self: *Lifter) void {
        self.nodes.deinit(self.gpa);
        self.value_map.deinit(self.gpa);
        self.stack.deinit(self.gpa);
        self.regions.deinit(self.gpa);
        self.gpa.free(self.current);
        self.gpa.free(self.read_outer);
    }

    pub fn lift(self: *Lifter) LiftError!void {
        while (self.at < self.body.code.len) {
            const op = self.body.code[self.at];
            self.at += 1;
            switch (op) {
                0x04 => try self.boundsCheck(),
                0x1B => try self.select(),
                0x20 => try self.push(try self.readLocal(try self.uleb())),
                0x21 => try self.writeLocal(try self.uleb(), try self.pop()),
                0x22 => {
                    const v = try self.pop();
                    try self.writeLocal(try self.uleb(), v);
                    try self.push(v);
                },
                0x28 => try self.load(op, .i32),
                0x2A => try self.load(op, .f32),
                0x36, 0x38 => try self.store(),
                0x41 => try self.push(try self.add(.{ .kind = .inv, .op = op, .imm = @bitCast(try self.sleb()) })),
                0x43 => {
                    if (self.at + 4 > self.body.code.len) return error.NotVectorizable;
                    const bits = std.mem.readInt(u32, self.body.code[self.at..][0..4], .little);
                    self.at += 4;
                    try self.push(try self.add(.{ .kind = .inv, .op = op, .ty = .f32, .imm = bits }));
                },
                else => try self.numeric(op),
            }
        }
        if (self.epoch == 0 or self.stack.items.len != 0) return error.NotVectorizable;
        if (self.min_cap < 4) return error.NotVectorizable;
        try self.checkAliases();
    }

    // --- Decoding and the abstract stack ---

    fn uleb(self: *Lifter) LiftError!u32 {
        var out: u32 = 0;
        var shift: u5 = 0;
        while (self.at < self.body.code.len) : (shift += 7) {
            const b = self.body.code[self.at];
            self.at += 1;
            out |= @as(u32, b & 0x7F) << shift;
            if (b & 0x80 == 0) return out;
            if (shift == 28) break;
        }
        return error.NotVectorizable;
    }

    fn sleb(self: *Lifter) LiftError!i32 {
        const start = self.at;
        const raw = try self.uleb();
        const bits = 7 * (self.at - start);
        if (bits >= 32) return @bitCast(raw);
        const unused: u5 = @intCast(32 - bits);
        return @as(i32, @bitCast(raw << unused)) >> unused;
    }

    fn push(self: *Lifter, id: u32) LiftError!void {
        try self.stack.append(self.gpa, id);
    }

    fn pop(self: *Lifter) LiftError!u32 {
        return self.stack.pop() orelse error.NotVectorizable;
    }

    fn node(self: *const Lifter, id: u32) Node {
        return self.nodes.items[id];
    }

    /// Returns the node that already holds this value, or appends it.
    fn add(self: *Lifter, new: Node) LiftError!u32 {
        const k = new.key();
        if (self.value_map.get(k)) |id| return id;
        const id = try self.append(new);
        try self.value_map.put(self.gpa, k, id);
        return id;
    }

    fn append(self: *Lifter, new: Node) LiftError!u32 {
        if (self.nodes.items.len >= max_nodes) return error.NotVectorizable;
        var n = new;
        n.epoch = self.epoch;
        try self.nodes.append(self.gpa, n);
        return @intCast(self.nodes.items.len - 1);
    }

    fn isConst(self: *const Lifter, id: u32, val: u32) bool {
        const n = self.node(id);
        return n.kind == .inv and n.op == 0x41 and n.imm == val;
    }

    // --- Locals ---

    fn readLocal(self: *Lifter, slot: u32) LiftError!u32 {
        if (slot == self.body.iv_slot) return self.add(.{ .kind = .iv });
        if (self.current[slot] != none) return self.current[slot];
        const ty = self.body.local_types[slot];
        if (ty != .i32 and ty != .f32) return error.NotVectorizable;
        self.read_outer[slot] = true;
        return self.add(.{ .kind = .inv, .op = 0x20, .ty = ty, .imm = slot });
    }

    /// Rejects reductions (read, then written) and last-value writes (live after the loop).
    fn writeLocal(self: *Lifter, slot: u32, val: u32) LiftError!void {
        if (slot == self.body.iv_slot or self.read_outer[slot]) return error.NotVectorizable;
        if (std.mem.indexOfScalar(u32, self.body.live_out, slot) != null) return error.NotVectorizable;
        self.current[slot] = val;
    }

    // --- Memory ---

    /// Accepts only `if (iv >= rows) unreachable`. Any other `if` is a real branch.
    fn boundsCheck(self: *Lifter) LiftError!void {
        const trap = [_]u8{ 0x40, 0x00, 0x0B };
        if (!std.mem.startsWith(u8, self.body.code[self.at..], &trap)) return error.NotVectorizable;
        self.at += trap.len;
        const cond = self.node(try self.pop());
        if (cond.kind != .cond or cond.op != 0x4F) return error.NotVectorizable;
        const rows = self.node(cond.b);
        if (self.node(cond.a).kind != .iv or rows.kind != .inv or rows.op != 0x41) return error.NotVectorizable;
        if (rows.imm > max_cap) return error.NotVectorizable;
        self.last_cap = rows.imm;
        self.min_cap = @min(self.min_cap, rows.imm);
    }

    fn memOffset(self: *Lifter) LiftError!u32 {
        _ = try self.uleb(); // alignment hint
        return self.uleb();
    }

    fn load(self: *Lifter, op: u8, ty: enc.ValType) LiftError!void {
        const addr_id = try self.pop();
        const addr = self.node(addr_id);
        const off = try self.memOffset();
        switch (addr.kind) {
            .addr => {
                try self.touch(off, addr.imm, false);
                var version: u32 = 0;
                for (self.nodes.items) |n| version += @intFromBool(n.kind == .store and n.imm == off);
                try self.push(try self.add(.{ .kind = .vec, .op = @intFromEnum(Simd.v128_load), .ty = ty, .c = version, .imm = off }));
            },
            .inv => {
                if (addr.op != 0x41) return error.NotVectorizable;
                try self.regions.append(self.gpa, .{
                    .off = @as(u64, addr.imm) + off,
                    .len = 4,
                    .by_iv = false,
                    .written = false,
                });
                try self.push(try self.add(.{ .kind = .inv, .op = op, .ty = ty, .a = addr_id, .imm = off }));
            },
            else => return error.NotVectorizable,
        }
    }

    fn store(self: *Lifter) LiftError!void {
        const val = try self.pop();
        const addr = self.node(try self.pop());
        const off = try self.memOffset();
        if (addr.kind != .addr or !self.isLaneValue(val)) return error.NotVectorizable;
        try self.touch(off, addr.imm, true);
        _ = try self.append(.{ .kind = .store, .a = val, .imm = off });
        self.epoch += 1;
    }

    fn touch(self: *Lifter, off: u32, rows: u32, written: bool) LiftError!void {
        try self.regions.append(self.gpa, .{ .off = off, .len = @as(u64, rows) * 4, .by_iv = true, .written = written });
    }

    /// Two accesses at the same `iv` offset meet only within one iteration. All other pairs
    /// that include a write must be disjoint for the whole loop.
    fn checkAliases(self: *const Lifter) LiftError!void {
        for (self.regions.items) |w| {
            if (!w.written) continue;
            for (self.regions.items) |r| {
                if (r.by_iv and r.off == w.off) continue;
                if (r.off < w.off + w.len and w.off < r.off + r.len) return error.NotVectorizable;
            }
        }
    }

    // --- Values ---

    fn isLaneValue(self: *const Lifter, id: u32) bool {
        const k = self.node(id).kind;
        return k == .vec or k == .inv;
    }

    fn numeric(self: *Lifter, op: u8) LiftError!void {
        const sig = simd.scalarSig(op) orelse return error.NotVectorizable;
        const b = if (sig.args == 2) try self.pop() else none;
        const a = try self.pop();
        const a_kind = self.node(a).kind;
        const b_kind: Kind = if (b == none) .inv else self.node(b).kind;

        if (a_kind == .inv and b_kind == .inv) {
            return self.push(try self.add(.{ .kind = .inv, .op = op, .ty = sig.out, .a = a, .b = b }));
        }
        // Comparisons feed only `select` and `boundsCheck`, which test their operands.
        if ((op >= 0x46 and op <= 0x4F) or (op >= 0x5B and op <= 0x60)) {
            return self.push(try self.add(.{ .kind = .cond, .op = op, .a = a, .b = b }));
        }
        if (op == 0x74 and a_kind == .iv and self.isConst(b, 2) and self.last_cap != 0) {
            return self.push(try self.add(.{ .kind = .addr, .imm = self.last_cap }));
        }
        if (!self.isLaneValue(a) or (b != none and !self.isLaneValue(b))) return error.NotVectorizable;
        const lane_op = simd.fromScalar(op) orelse return error.NotVectorizable;
        // Wasm has no per-lane shift counts.
        if (lane_op.isShift() and b_kind != .inv) return error.NotVectorizable;
        try self.pushVec(lane_op, sig.out, a, b);
    }

    fn pushVec(self: *Lifter, op: Simd, ty: enc.ValType, a: u32, b: u32) LiftError!void {
        try self.push(try self.add(.{ .kind = .vec, .op = @intFromEnum(op), .ty = ty, .a = a, .b = b }));
    }

    /// Recognizes integer `min`/`max`/`abs` and branchless `f32` `select` (`f32x4.<cmp>` + `v128.bitselect`).
    fn select(self: *Lifter) LiftError!void {
        const cond_id = try self.pop();
        const b = try self.pop();
        const a = try self.pop();
        const cond = self.node(cond_id);
        if (cond.kind == .inv and self.node(a).kind == .inv and self.node(b).kind == .inv) {
            return self.push(try self.add(.{ .kind = .inv, .op = 0x1B, .ty = self.node(a).ty, .a = a, .b = b, .c = cond_id }));
        }
        if (cond.kind != .cond or !self.isLaneValue(a) or !self.isLaneValue(b)) return error.NotVectorizable;
        if (simd.f32CmpFromScalar(cond.op)) |cmp_op| {
            if (!self.isLaneValue(cond.a) or !self.isLaneValue(cond.b)) return error.NotVectorizable;
            if (self.node(a).ty != self.node(b).ty) return error.NotVectorizable;
            const mask = try self.add(.{ .kind = .vec, .op = @intFromEnum(cmp_op), .ty = .i32, .a = cond.a, .b = cond.b });
            return self.push(try self.add(.{ .kind = .vec, .op = @intFromEnum(Simd.v128_bitselect), .ty = self.node(a).ty, .a = a, .b = b, .c = mask }));
        }
        if (cond.a != a) return error.NotVectorizable;
        if (cond.b == b) {
            const op: Simd = switch (cond.op) {
                0x48 => .i32x4_min_s,
                0x49 => .i32x4_min_u,
                0x4A => .i32x4_max_s,
                0x4B => .i32x4_max_u,
                else => return error.NotVectorizable,
            };
            return self.pushVec(op, .i32, a, b);
        }
        const neg = self.node(b);
        const is_neg = neg.kind == .vec and neg.op == @intFromEnum(Simd.i32x4_sub) and
            self.isConst(neg.a, 0) and neg.b == a;
        if (cond.op != 0x4E or !self.isConst(cond.b, 0) or !is_neg) return error.NotVectorizable;
        try self.pushVec(.i32x4_abs, .i32, a, none);
    }
};
