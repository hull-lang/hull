//! Emits the 4-lane main loop that runs before a scalar `for` loop, and splices it in.
//! The scalar loop then starts at the first row that the main loop did not process, so it is
//! the exact tail and also raises each trap at the same row as before.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const enc = @import("wasm_enc.zig");
const simd = @import("wasm_simd_enc.zig");
const vec = @import("wasm_simd_vec.zig");
const unroll = @import("wasm_simd_unroll.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const tune_mod = @import("wasm_tune.zig");
const tune_loop = @import("wasm_tune_loop.zig");
const aosoa = @import("wasm_aosoa.zig");

const FuncBuilder = enc.FuncBuilder;
const FuncCompiler = ctx_mod.FuncCompiler;
const Simd = simd.Simd;
const none = vec.none;

pub const ScalarLoop = struct {
    iv_slot: u32,
    limit_slot: u32,
    inclusive: bool,
    /// Code offset between the limit `local.set` and the scalar loop.
    head: usize,
    /// Code span of one scalar iteration.
    body_start: usize,
    body_end: usize,
    /// Token span of the loop body.
    first_tok: usize,
    last_tok: usize,
};

/// Adds a vector main loop in front of `loop`, or leaves the code unchanged.
pub fn vectorize(fc: *FuncCompiler, loop: ScalarLoop) error{OutOfMemory}!void {
    for (loop.first_tok..loop.last_tok) |t| {
        if (fc.tags[t] == .ident and std.mem.eql(u8, fc.sliceAt(t), "atomic_add")) return;
    }
    var types: std.ArrayList(enc.ValType) = .empty;
    defer types.deinit(fc.gpa);
    for (fc.cur_func.params.items) |p| {
        if (p.table_idx == null) try types.append(fc.gpa, p.scalar_type.toWasm() orelse return);
    }
    try types.appendSlice(fc.gpa, fc.extra_locals.items);

    var live_out: std.ArrayList(u32) = .empty;
    defer live_out.deinit(fc.gpa);
    for (fc.bindings.items) |b| try live_out.append(fc.gpa, b.slot);

    var lifter = try vec.Lifter.init(fc.gpa, .{
        .code = fc.fb.code.items[loop.body_start..loop.body_end],
        .iv_slot = loop.iv_slot,
        .local_types = types.items,
        .live_out = live_out.items,
    });
    defer lifter.deinit();
    lifter.lift() catch |err| switch (err) {
        error.NotVectorizable => {
            if (lifter.mismatch_a != 0 and fc.tune_state.stride_mismatch_a == 0) {
                fc.tune_state.stride_mismatch_a = lifter.mismatch_a;
                fc.tune_state.stride_mismatch_b = lifter.mismatch_b;
            }
            return;
        },
        error.OutOfMemory => |e| return e,
    };

    if (tune_mod.isCpuTuneActive(fc.cur_func) and lifter.epoch > 0 and lifter.reds.items.len == 0 and lifter.shifted_bounds.items.len == 0) {
        try tune_loop.emitTunedStandaloneLoop(fc, loop, &lifter);
        return;
    }

    const n = lifter.nodes.items.len;
    const slots = try fc.gpa.alloc(u32, 4 * n);
    defer fc.gpa.free(slots);
    @memset(slots, none);
    const aosoa_stride = lifter.aosoaStride();
    var em: Emitter = .{
        .fc = fc,
        .fb = FuncBuilder.init(fc.gpa),
        .nodes = lifter.nodes.items,
        .reds = lifter.reds.items,
        .shifted_bounds = lifter.shifted_bounds.items,
        .uses = slots[0..n],
        .lanes = slots[n .. 2 * n],
        .counts = slots[2 * n .. 3 * n],
        .base_ptrs = slots[3 * n ..],
        .is_aosoa = aosoa_stride > 0,
        .step_bytes = if (aosoa_stride > 0) aosoa_stride else 16,
    };
    defer em.fb.deinit();
    try em.emitMainLoop(loop, lifter.min_cap);
    try fc.fb.code.insertSlice(fc.gpa, loop.head, em.fb.code.items);
    fc.fb.has_last_set = false;
}

pub const Emitter = struct {
    fc: *FuncCompiler,
    fb: FuncBuilder,
    nodes: []const vec.Node,
    reds: []const vec.Reduction,
    shifted_bounds: []const vec.ShiftedBound,
    /// Reads of each node by live nodes.
    uses: []u32,
    /// `v128` local that holds the lanes of a node, else `none`.
    lanes: []u32,
    /// `i32` local that holds a hoisted shift count, else `none`.
    counts: []u32,
    /// `i32` local that holds a hoisted shifted-load byte offset (`base << 2`), else `none`.
    base_ptrs: []u32,
    /// `v128` accumulator locals for each `f32` sum reduction.
    red_vecs: [4]u32 = @splat(none),
    ptr: u32 = none,
    is_aosoa: bool = false,
    step_bytes: u32 = 16,
    v128_used: usize = 0,
    /// First `v128` pool slot available for per-sub-iteration temporary locals.
    temp_v128_base: usize = 0,

    fn emitMainLoop(self: *Emitter, loop: ScalarLoop, min_cap: u32) error{OutOfMemory}!void {
        const fb = &self.fb;
        const iv = loop.iv_slot;
        const end = try self.fc.allocLocal(.i32);
        self.ptr = try self.fc.allocLocal(.i32);
        self.countUses();

        // end = min(limit, rows), as an exclusive bound that cannot overflow
        const last: i32 = @intCast(if (loop.inclusive) min_cap - 1 else min_cap);
        try fb.localGet(loop.limit_slot);
        try fb.i32Const(last);
        try fb.localGet(loop.limit_slot);
        try fb.i32Const(last);
        try fb.i32LtS();
        try fb.select();
        if (loop.inclusive) {
            try fb.i32Const(1);
            try fb.i32Add();
        }
        try fb.localSet(end);

        // Clamp `end` against every shifted `base + iv < cap` bound (avail = base <u cap ? cap - base : 0).
        if (self.shifted_bounds.len > 0) {
            const tmp_base = try self.fc.allocLocal(.i32);
            const tmp_avail = try self.fc.allocLocal(.i32);
            for (self.shifted_bounds) |sb| {
                try self.emitScalar(sb.base);
                try fb.localTee(tmp_base);
                try fb.i32Const(@intCast(sb.cap));
                try fb.i32LtU();
                try fb.ifBlock(.i32);
                try fb.i32Const(@intCast(sb.cap));
                try fb.localGet(tmp_base);
                try fb.i32Sub();
                try fb.elseBlock();
                try fb.i32Const(0);
                try fb.end();
                try fb.localSet(tmp_avail);

                try fb.localGet(end);
                try fb.localGet(tmp_avail);
                try fb.localGet(end);
                try fb.localGet(tmp_avail);
                try fb.i32LtS();
                try fb.select();
                try fb.localSet(end);
            }
        }

        // if (iv <u rows and iv <s end): a negative or late start stays scalar
        try fb.localGet(iv);
        try fb.i32Const(@intCast(min_cap));
        try fb.i32LtU();
        try fb.localGet(iv);
        try fb.localGet(end);
        try fb.i32LtS();
        try fb.i32And();
        try fb.ifBlock(.void);

        if (self.is_aosoa) {
            try aosoa.emitAlignPeel(fb, iv, end, self.fc.fb.code.items[loop.body_start..loop.body_end]);
        } else if (min_cap >= unroll.min_peel_rows and self.reds.len == 0 and self.shifted_bounds.len == 0) {
            try unroll.peelToAlignment(self, loop, end);
        }

        // ptr = rowToPtr(iv); iv += (end - iv) & -4; end = rowToPtr(iv)
        try aosoa.emitRowToPtr(fb, iv, self.is_aosoa, self.step_bytes);
        try fb.localSet(self.ptr);
        try fb.localGet(iv);
        try fb.localGet(end);
        try fb.localGet(iv);
        try fb.i32Sub();
        try fb.i32Const(-4);
        try fb.i32And();
        try fb.i32Add();
        try fb.localSet(iv);
        try aosoa.emitRowToPtr(fb, iv, self.is_aosoa, self.step_bytes);
        try fb.localSet(end);

        try fb.localGet(self.ptr);
        try fb.localGet(end);
        try fb.i32LtU();
        try fb.ifBlock(.void);
        try self.hoistInvariants();
        const crosses_store = try self.computeCrossesStore();
        defer self.fc.gpa.free(crosses_store);
        const hoist_v128 = self.v128_used;
        const iter_v128 = self.countIterTemps(crosses_store);
        for (self.reds, 0..) |_, ri| {
            self.red_vecs[ri] = try self.takeV128();
            try fb.v128Const(.{0} ** 16);
            try fb.localSet(self.red_vecs[ri]);
        }
        const plan = unroll.choosePlan(self, min_cap, hoist_v128, iter_v128);
        switch (plan) {
            .red4 => {
                const accs = [4]u32{
                    self.red_vecs[0],
                    try self.takeV128(),
                    try self.takeV128(),
                    try self.takeV128(),
                };
                self.temp_v128_base = self.v128_used;
                try unroll.emitRed4Loop(self, end, crosses_store, accs);
            },
            .store2 => {
                self.temp_v128_base = self.v128_used;
                try unroll.emitStore2Loop(self, end, crosses_store);
            },
            .none => {
                self.temp_v128_base = self.v128_used;
            },
        }
        if (plan != .none) {
            try fb.localGet(self.ptr);
            try fb.localGet(end);
            try fb.i32LtU();
            try fb.ifBlock(.void);
        }
        try fb.loop(.void);
        try self.emitSubIter(crosses_store, 0, null);
        try fb.localGet(self.ptr);
        try fb.i32Const(@bitCast(self.step_bytes));
        try fb.i32Add();
        try fb.localSet(self.ptr);
        try fb.localGet(self.ptr);
        try fb.localGet(end);
        try fb.i32LtU();
        try fb.brIf(0);
        try fb.end();
        if (plan != .none) try fb.end();
        for (self.reds, 0..) |r, ri| {
            const rv = self.red_vecs[ri];
            try fb.localGet(r.slot);
            try fb.localGet(rv);
            try fb.f32x4ExtractLane(0);
            try fb.localGet(rv);
            try fb.f32x4ExtractLane(1);
            try fb.f32Add();
            try fb.localGet(rv);
            try fb.f32x4ExtractLane(2);
            try fb.localGet(rv);
            try fb.f32x4ExtractLane(3);
            try fb.f32Add();
            try fb.f32Add();
            try fb.f32Add();
            try fb.localSet(r.slot);
        }
        try fb.end();
        try fb.end();
    }

    /// Operands come before their users, so one reverse pass finds all live nodes.
    pub fn countUses(self: *Emitter) void {
        @memset(self.uses, 0);
        for (self.reds) |r| self.uses[r.term] += 1;
        var i = self.nodes.len;
        while (i > 0) {
            i -= 1;
            if (!self.isLiveOp(i)) continue;
            const n = self.nodes[i];
            if (n.kind == .vec and n.op == @intFromEnum(Simd.v128_load)) continue;
            for ([_]u32{ n.a, n.b, if (isTernary(n)) n.c else none }) |arg| {
                if (arg != none) self.uses[arg] += 1;
            }
        }
    }

    pub fn isLiveOp(self: *const Emitter, id: usize) bool {
        const kind = self.nodes[id].kind;
        return kind == .store or (kind == .vec and self.uses[id] > 0);
    }

    fn isShift(n: vec.Node) bool {
        return n.kind == .vec and @as(Simd, @enumFromInt(n.op)).isShift();
    }

    fn isTernary(n: vec.Node) bool {
        return n.kind == .vec and n.op == @intFromEnum(Simd.v128_bitselect);
    }

    /// Computes each invariant operand once, before the loop.
    pub fn hoistInvariants(self: *Emitter) error{OutOfMemory}!void {
        for (self.nodes, 0..) |n, id| {
            if (!self.isLiveOp(id)) continue;
            if (n.kind == .vec and n.op == @intFromEnum(Simd.v128_load)) {
                if (n.a != none) try self.hoistBasePtr(n.a);
                continue;
            }
            if (n.a != none) try self.hoistSplat(n.a);
            if (n.b != none) try if (isShift(n)) self.hoistCount(n.b) else self.hoistSplat(n.b);
            if (isTernary(n) and n.c != none) try self.hoistSplat(n.c);
        }
        for (self.reds) |r| try self.hoistSplat(r.term);
    }

    fn hoistBasePtr(self: *Emitter, id: u32) error{OutOfMemory}!void {
        if (self.base_ptrs[id] != none) return;
        self.base_ptrs[id] = try self.fc.allocLocal(.i32);
        try self.emitScalar(id);
        try self.fb.i32Const(2);
        try self.fb.i32Shl();
        try self.fb.localSet(self.base_ptrs[id]);
    }

    fn hoistSplat(self: *Emitter, id: u32) error{OutOfMemory}!void {
        const n = self.nodes[id];
        if (n.kind != .inv or self.lanes[id] != none) return;
        self.lanes[id] = try self.takeV128();
        try self.emitScalar(id);
        try simd.emit(&self.fb, if (n.ty == .f32) .f32x4_splat else .i32x4_splat);
        try self.fb.localSet(self.lanes[id]);
    }

    /// A constant count stays in the loop, because engines encode it into the shift.
    fn hoistCount(self: *Emitter, id: u32) error{OutOfMemory}!void {
        if (self.nodes[id].op == 0x41 or self.counts[id] != none) return;
        self.counts[id] = try self.fc.allocLocal(.i32);
        try self.emitScalar(id);
        try self.fb.localSet(self.counts[id]);
    }

    /// Emits an invariant expression with its original scalar opcodes.
    fn emitScalar(self: *Emitter, id: u32) error{OutOfMemory}!void {
        const n = self.nodes[id];
        for ([_]u32{ n.a, n.b, n.c }) |arg| if (arg != none) try self.emitScalar(arg);
        switch (n.op) {
            0x20 => try self.fb.localGet(n.imm),
            0x28 => try self.fb.i32Load(2, n.imm),
            0x2A => try self.fb.f32Load(2, n.imm),
            0x41 => try self.fb.i32Const(@bitCast(n.imm)),
            0x43 => try self.fb.f32Const(@bitCast(n.imm)),
            else => {
                self.fb.has_last_set = false;
                try self.fb.code.append(self.fb.gpa, n.op);
            },
        }
    }

    pub fn computeCrossesStore(self: *const Emitter) error{OutOfMemory}![]bool {
        const crosses_store = try self.fc.gpa.alloc(bool, self.nodes.len);
        @memset(crosses_store, false);
        for (self.nodes, 0..) |n, id| {
            if (!self.isLiveOp(id)) continue;
            for ([_]u32{ n.a, n.b, if (isTernary(n)) n.c else none }) |arg| {
                if (arg != none and self.nodes[arg].epoch != n.epoch) crosses_store[arg] = true;
            }
        }
        return crosses_store;
    }

    fn countIterTemps(self: *const Emitter, crosses_store: []const bool) usize {
        var count: usize = 0;
        for (self.nodes, 0..) |n, id| {
            if (n.kind != .store and self.isLiveOp(id) and (self.uses[id] > 1 or crosses_store[id])) {
                count += 1;
            }
        }
        return count;
    }

    /// Emits nodes in program order for one 4-lane sub-iteration at memory offset `+byte_delta`.
    /// A node gets a reusable temp local if it has more than one reader or crosses a store.
    pub fn emitSubIter(self: *Emitter, crosses_store: []const bool, byte_delta: u32, acc_override: ?u32) error{OutOfMemory}!void {
        self.v128_used = self.temp_v128_base;
        for (self.nodes, 0..) |n, id| {
            if (n.kind != .inv) self.lanes[id] = none;
        }
        const align_log2: u32 = if (self.is_aosoa) 4 else 2;
        for (self.nodes, 0..) |n, id| {
            if (n.kind == .store) {
                try self.fb.localGet(self.ptr);
                try self.emitLanesDelta(n.a, byte_delta);
                try self.fb.v128Store(align_log2, n.imm + byte_delta);
            } else if (self.isLiveOp(id) and (self.uses[id] > 1 or crosses_store[id])) {
                try self.emitLanesDelta(@intCast(id), byte_delta);
                self.lanes[id] = try self.takeV128();
                try self.fb.localSet(self.lanes[id]);
            }
        }
        for (self.reds, 0..) |r, ri| {
            const rv = if (acc_override) |acc| acc else self.red_vecs[ri];
            try self.fb.localGet(rv);
            try self.emitLanesDelta(r.term, byte_delta);
            try self.fb.f32x4Add();
            try self.fb.localSet(rv);
        }
    }

    fn emitLanesDelta(self: *Emitter, id: u32, byte_delta: u32) error{OutOfMemory}!void {
        if (self.lanes[id] != none) return self.fb.localGet(self.lanes[id]);
        const n = self.nodes[id];
        const op: Simd = @enumFromInt(n.op);
        if (op == .v128_load) {
            try self.fb.localGet(self.ptr);
            if (n.a != none) {
                try self.fb.localGet(self.base_ptrs[n.a]);
                try self.fb.i32Add();
            }
            return self.fb.v128Load(if (self.is_aosoa) 4 else 2, n.imm + byte_delta);
        }
        try self.emitLanesDelta(n.a, byte_delta);
        if (op.isShift()) {
            if (self.counts[n.b] != none) try self.fb.localGet(self.counts[n.b]) else try self.emitScalar(n.b);
        } else if (n.b != none) try self.emitLanesDelta(n.b, byte_delta);
        if (op == .v128_bitselect) try self.emitLanesDelta(n.c, byte_delta);
        try simd.emit(&self.fb, op);
    }

    /// Loops of one function reuse the same `v128` locals, because none is live between loops.
    pub fn takeV128(self: *Emitter) error{OutOfMemory}!u32 {
        const pool = &self.fc.simd_locals;
        if (self.v128_used == pool.items.len) try pool.append(self.fc.gpa, try self.fc.allocLocal(.v128));
        self.v128_used += 1;
        return pool.items[self.v128_used - 1];
    }
};
