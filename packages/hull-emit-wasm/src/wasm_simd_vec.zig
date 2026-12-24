//! Eligibility and dependence analysis for auto-vectorized `for iv in a..b` loops.
//! The input is the scalar bytecode of one loop body, so types, literals, and builtins are
//! already resolved. The body lifts to a value-numbered list of 4-lane nodes, or fails with
//! `error.NotVectorizable`, and then the scalar loop runs alone.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const enc = @import("wasm_enc.zig");
const simd = @import("wasm_simd_enc.zig");
const aosoa = @import("wasm_aosoa.zig");

const Simd = simd.Simd;
pub const LiftError = error{ NotVectorizable, OutOfMemory };

pub const none: u32 = std.math.maxInt(u32);
/// Hash-indexed value numbering supports large multi-column simulation bodies.
const max_nodes = 2048;
const max_cap: u32 = 1 << 29;

const NodeKey = struct { kind: Kind, op: u8, ty: enc.ValType, a: u32, b: u32, c: u32, imm: u32 };

pub const Kind = enum {
    /// `inv`=loop-invariant scalar, `iv`=induction var, `addr`=bounds-checked address,
    /// `vec`=4-lane SIMD, `cond`=comparison, `store`=`v128.store`, `aosoa_*`=AoSoA-4 addr intermediates.
    inv, iv, addr, vec, cond, store, aosoa_blk, aosoa_blk_off, aosoa_lane, aosoa_lane_off,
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
const Region = aosoa.MemRegion;

pub const Reduction = struct { slot: u32, term: u32 };
pub const ShiftedBound = struct { base: u32, cap: u32 };

pub const Lifter = struct {
    gpa: std.mem.Allocator,
    body: LoopBody,
    at: usize = 0,
    nodes: std.ArrayList(Node) = .empty,
    value_map: std.AutoHashMapUnmanaged(NodeKey, u32) = .empty,
    stack: std.ArrayList(u32) = .empty,
    regions: std.ArrayList(Region) = .empty,
    reds: std.ArrayList(Reduction) = .empty,
    red_nodes: std.ArrayList(u32) = .empty,
    shifted_bounds: std.ArrayList(ShiftedBound) = .empty,
    /// Node that each local holds, or `none` before its first write.
    current: []u32,
    /// Initial `.inv` node created when a local is first read from outside the loop.
    outer_node: []u32,
    /// Locals that supplied a value from outside the iteration.
    read_outer: []bool,
    epoch: u32 = 0,
    last_cap: u32 = 0,
    last_iv: u32 = none,
    /// Each access traps unless `iv < min_cap`.
    min_cap: u32 = max_cap,
    /// `0` = none, `1` = SoA, `>= 16` = AoSoA-4 `block_stride` (rejects mixed layouts/strides).
    vec_stride: u32 = 0,
    mismatch_a: u32 = 0,
    mismatch_b: u32 = 0,

    pub fn aosoaStride(self: *const Lifter) u32 { return if (self.vec_stride >= 16) self.vec_stride else 0; }

    pub fn init(gpa: std.mem.Allocator, body: LoopBody) !Lifter {
        const current = try gpa.alloc(u32, body.local_types.len);
        errdefer gpa.free(current);
        @memset(current, none);
        const outer_node = try gpa.alloc(u32, body.local_types.len);
        errdefer gpa.free(outer_node);
        @memset(outer_node, none);
        const read_outer = try gpa.alloc(bool, body.local_types.len);
        @memset(read_outer, false);
        return .{ .gpa = gpa, .body = body, .current = current, .outer_node = outer_node, .read_outer = read_outer };
    }

    pub fn deinit(self: *Lifter) void {
        self.nodes.deinit(self.gpa);
        self.value_map.deinit(self.gpa);
        self.stack.deinit(self.gpa);
        self.regions.deinit(self.gpa);
        self.reds.deinit(self.gpa);
        self.red_nodes.deinit(self.gpa);
        self.shifted_bounds.deinit(self.gpa);
        self.gpa.free(self.current);
        self.gpa.free(self.outer_node);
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
        if ((self.epoch == 0 and self.reds.items.len == 0) or self.stack.items.len != 0) return error.NotVectorizable;
        if (self.min_cap < 4) return error.NotVectorizable;
        for (self.shifted_bounds.items) |sb| if (sb.cap < 4) return error.NotVectorizable;
        try self.checkAliases();
        try self.checkReductions();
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

    pub fn push(self: *Lifter, id: u32) LiftError!void {
        try self.stack.append(self.gpa, id);
    }

    fn pop(self: *Lifter) LiftError!u32 {
        return self.stack.pop() orelse error.NotVectorizable;
    }

    fn node(self: *const Lifter, id: u32) Node {
        return self.nodes.items[id];
    }

    /// Returns the node that already holds this value, or appends it.
    pub fn add(self: *Lifter, new: Node) LiftError!u32 {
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

    pub fn isConst(self: *const Lifter, id: u32, val: u32) bool {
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
        const id = try self.add(.{ .kind = .inv, .op = 0x20, .ty = ty, .imm = slot });
        self.outer_node[slot] = id;
        return id;
    }

    /// Accepts `f32` sum reductions (`acc += expr`); rejects other carried or live-out writes.
    fn writeLocal(self: *Lifter, slot: u32, val: u32) LiftError!void {
        if (slot == self.body.iv_slot) return error.NotVectorizable;
        if (self.read_outer[slot]) return self.recordReduction(slot, val);
        if (std.mem.indexOfScalar(u32, self.body.live_out, slot) != null) return error.NotVectorizable;
        self.current[slot] = val;
    }

    fn recordReduction(self: *Lifter, slot: u32, val: u32) LiftError!void {
        if (self.body.local_types[slot] != .f32) return error.NotVectorizable;
        const prev = if (self.current[slot] != none) self.current[slot] else self.outer_node[slot];
        const v = self.node(val);
        const is_add = (v.kind == .vec and v.op == @intFromEnum(Simd.f32x4_add)) or (v.kind == .inv and v.op == 0x92);
        if (!is_add) return error.NotVectorizable;
        const term = if (v.a == prev and v.b != prev) v.b else if (v.b == prev and v.a != prev) v.a else return error.NotVectorizable;
        if (!self.isLaneValue(term) or self.node(term).ty != .f32) return error.NotVectorizable;

        for (self.reds.items) |*r| {
            if (r.slot == slot) {
                r.term = try self.add(.{ .kind = .vec, .op = @intFromEnum(Simd.f32x4_add), .ty = .f32, .a = r.term, .b = term });
                try self.red_nodes.append(self.gpa, val);
                self.current[slot] = val;
                return;
            }
        }
        if (self.reds.items.len >= 4) return error.NotVectorizable;
        try self.reds.append(self.gpa, .{ .slot = slot, .term = term });
        try self.red_nodes.append(self.gpa, prev);
        try self.red_nodes.append(self.gpa, val);
        self.current[slot] = val;
    }

    /// Rejects any reduction whose accumulator leaks into a store or reduction term,
    /// or whose term reads a column written by any store in the same loop.
    fn checkReductions(self: *const Lifter) LiftError!void {
        if (self.reds.items.len == 0) return;
        const n = self.nodes.items.len;
        const reach = try self.gpa.alloc(u8, n);
        defer self.gpa.free(reach);
        @memset(reach, 0);
        for (self.nodes.items, 0..) |nd, id| if (nd.kind == .store) {
            reach[id] |= 1;
        };
        for (self.reds.items) |r| {
            if (self.node(r.term).kind != .vec) return error.NotVectorizable;
            reach[r.term] |= 2;
        }
        var i = n;
        while (i > 0) {
            i -= 1;
            const mask = reach[i];
            if (mask == 0) continue;
            const nd = self.nodes.items[i];
            if ((mask & 2) != 0 and self.epoch > 0 and nd.kind == .vec and nd.op == @intFromEnum(Simd.v128_load)) {
                for (self.nodes.items) |s| if (s.kind == .store and s.imm == nd.imm) return error.NotVectorizable;
            }
            for ([_]u32{ nd.a, nd.b, if (nd.kind == .vec and nd.op == @intFromEnum(Simd.v128_bitselect)) nd.c else none }) |arg| {
                if (arg != none) reach[arg] |= mask;
            }
        }
        for (self.red_nodes.items) |rn| if (reach[rn] != 0) return error.NotVectorizable;
    }

    // --- Memory ---

    /// Accepts `if (iv >= rows) unreachable` and `if ((base + iv) >= rows) unreachable`.
    fn boundsCheck(self: *Lifter) LiftError!void {
        const trap = [_]u8{ 0x40, 0x00, 0x0B };
        if (!std.mem.startsWith(u8, self.body.code[self.at..], &trap)) return error.NotVectorizable;
        self.at += trap.len;
        const cond = self.node(try self.pop());
        if (cond.kind != .cond or cond.op != 0x4F) return error.NotVectorizable;
        const idx = self.node(cond.a);
        const rows = self.node(cond.b);
        if (idx.kind != .iv or rows.kind != .inv or rows.op != 0x41) return error.NotVectorizable;
        if (rows.imm > max_cap) return error.NotVectorizable;
        self.last_cap = rows.imm;
        self.last_iv = cond.a;
        if (idx.a == none) {
            self.min_cap = @min(self.min_cap, rows.imm);
        } else {
            for (self.shifted_bounds.items) |*sb| if (sb.base == idx.a) {
                sb.cap = @min(sb.cap, rows.imm);
                return;
            };
            try self.shifted_bounds.append(self.gpa, .{ .base = idx.a, .cap = rows.imm });
        }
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
                try self.recordAddrAccess(off, addr, false);
                var version: u32 = 0;
                for (self.nodes.items) |n| version += @intFromBool(n.kind == .store and n.imm == off);
                try self.push(try self.add(.{ .kind = .vec, .op = @intFromEnum(Simd.v128_load), .ty = ty, .a = addr.a, .c = version, .imm = off }));
            },
            .inv => {
                if (addr.op != 0x41) return error.NotVectorizable;
                try self.regions.append(self.gpa, .{ .off = @as(u64, addr.imm) + off, .len = 4, .by_iv = false, .written = false });
                try self.push(try self.add(.{ .kind = .inv, .op = op, .ty = ty, .a = addr_id, .imm = off }));
            },
            else => return error.NotVectorizable,
        }
    }

    fn store(self: *Lifter) LiftError!void {
        const val = try self.pop();
        const addr = self.node(try self.pop());
        const off = try self.memOffset();
        if (addr.kind != .addr or addr.a != none or !self.isLaneValue(val)) return error.NotVectorizable;
        try self.recordAddrAccess(off, addr, true);
        _ = try self.append(.{ .kind = .store, .a = val, .imm = off });
        self.epoch += 1;
    }

    fn recordAddrAccess(self: *Lifter, off: u32, addr: Node, written: bool) LiftError!void {
        const stride: u32 = if (addr.b == none) 0 else addr.b;
        const req: u32 = if (stride >= 16) stride else 1;
        if (self.vec_stride == 0) {
            self.vec_stride = req;
        } else if (self.vec_stride != req) {
            self.mismatch_a = self.vec_stride;
            self.mismatch_b = req;
            return error.NotVectorizable;
        }
        if (stride >= 16) {
            if (addr.a != none or addr.imm < 4 or (addr.imm % 4) != 0) return error.NotVectorizable;
            try self.regions.append(self.gpa, .{ .off = off, .len = (@as(u64, addr.imm) / 4) * stride, .stride = stride, .by_iv = true, .written = written });
        } else {
            try self.regions.append(self.gpa, .{ .off = off, .len = @as(u64, addr.imm) * 4, .by_iv = addr.a == none, .written = written });
        }
    }

    fn checkAliases(self: *const Lifter) LiftError!void {
        for (self.regions.items) |w| {
            if (!w.written) continue;
            for (self.regions.items) |r| {
                if (aosoa.regionsMayAlias(w, r)) return error.NotVectorizable;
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
        if (try aosoa.tryLiftAosoaNumeric(self, op, a, b)) return;
        if (op == 0x6A) {
            if (a_kind == .iv and self.node(a).a == none and b_kind == .inv and self.node(b).ty == .i32) return self.push(try self.add(.{ .kind = .iv, .ty = .i32, .a = b }));
            if (b_kind == .iv and self.node(b).a == none and a_kind == .inv and self.node(a).ty == .i32) return self.push(try self.add(.{ .kind = .iv, .ty = .i32, .a = a }));
        }
        if (op == 0x74 and a_kind == .iv and a == self.last_iv and self.isConst(b, 2) and self.last_cap != 0) {
            return self.push(try self.add(.{ .kind = .addr, .a = self.node(a).a, .imm = self.last_cap }));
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
