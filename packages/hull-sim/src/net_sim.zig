//! Deterministic Optimistic Mutation, Rebasing & Network-Fault Fuzzer.
//! Pure Layer 1 module importing ONLY `std` and `table_slab`.
//!
//! Models:
//! - Fixed-capacity confirmed `base: TableSlab` + optimistic `view: TableSlab`
//! - Fixed-capacity `MutationLog` (64 slots) pending optimistic mutation journal
//! - Out-of-order network delivery & fault injection (`ok`, `err`, `timeout`, `reorder`, `duplicate_ack`)
//! - Core invariant: after all in-flight responses drain in ANY permutation,
//!   `client.view` == `client.base` == authoritative `server` slab bit-for-bit,
//!   with ZERO leaked pending entries and ZERO drift.

const std = @import("std");
const table_slab = @import("table_slab.zig");

const Handle = table_slab.Handle;
const OverflowPolicy = table_slab.OverflowPolicy;
const TableSlab = table_slab.TableSlab;

pub const MAX_PENDING: usize = 64;

pub const MutationKind = union(enum) {
    insert: struct { priority: u8, value: i32 },
    delete: Handle,
    touch: Handle,
    toggle_done: Handle,
    swap_rows: struct { a: u16, b: u16 },
    select_row: Handle,

    pub fn apply(self: MutationKind, slab: *TableSlab) ?Handle {
        return switch (self) {
            .insert => |ins| slab.insert(ins.priority, ins.value),
            .delete => |h| blk: {
                _ = slab.delete(h);
                break :blk null;
            },
            .touch => |h| blk: {
                _ = slab.touch(h);
                break :blk null;
            },
            .toggle_done => |h| blk: {
                _ = slab.toggleDone(h);
                break :blk null;
            },
            .swap_rows => |sw| blk: {
                _ = slab.swapRows(sw.a, sw.b);
                break :blk null;
            },
            .select_row => |h| blk: {
                _ = slab.selectRow(h);
                break :blk null;
            },
        };
    }
};

pub const PendingMutation = struct {
    op_id: u64,
    kind: MutationKind,
    optimistic_handle: ?Handle = null,
};

/// Fixed-capacity optimistic mutation journal (`MutationLog[64]`, zero heap allocations).
pub const MutationLog = struct {
    entries: [MAX_PENDING]PendingMutation = undefined,
    len: usize = 0,

    pub fn push(self: *MutationLog, entry: PendingMutation) bool {
        if (self.len >= MAX_PENDING) return false;
        self.entries[self.len] = entry;
        self.len += 1;
        return true;
    }

    pub fn findIndex(self: *const MutationLog, op_id: u64) ?usize {
        for (self.entries[0..self.len], 0..) |e, i| {
            if (e.op_id == op_id) return i;
        }
        return null;
    }

    pub fn removeById(self: *MutationLog, op_id: u64) ?PendingMutation {
        const idx = self.findIndex(op_id) orelse return null;
        const removed = self.entries[idx];
        if (idx + 1 < self.len) {
            std.mem.copyForwards(PendingMutation, self.entries[idx .. self.len - 1], self.entries[idx + 1 .. self.len]);
        }
        self.len -= 1;
        return removed;
    }

    pub fn slice(self: *const MutationLog) []const PendingMutation {
        return self.entries[0..self.len];
    }
};

pub const ResponseKind = enum { ok, err, timeout };

pub const NetEvent = struct {
    op_id: u64,
    server_seq: u32 = 0,
    kind: ResponseKind,
};

const BufferedAck = struct {
    op_id: u64,
    server_seq: u32,
};

pub const OptimisticClient = struct {
    base: TableSlab,
    view: TableSlab,
    pending: MutationLog = .{},
    base_seq: u32 = 0,
    next_op_id: u64 = 1,
    ack_buf: [MAX_PENDING]BufferedAck = undefined,
    ack_buf_len: usize = 0,

    pub fn init(gpa: std.mem.Allocator, cap: u16, policy: OverflowPolicy) !OptimisticClient {
        var base = try TableSlab.init(gpa, cap, policy);
        errdefer base.deinit(gpa);
        const view = try TableSlab.init(gpa, cap, policy);
        return .{ .base = base, .view = view };
    }

    pub fn deinit(self: *OptimisticClient, gpa: std.mem.Allocator) void {
        self.base.deinit(gpa);
        self.view.deinit(gpa);
    }

    /// Optimistically applies `kind` immediately to `self.view` and appends to `MutationLog[64]`.
    pub fn applyOptimistic(self: *OptimisticClient, kind: MutationKind) ?PendingMutation {
        if (self.pending.len >= MAX_PENDING) return null;
        const op_id = self.next_op_id;
        self.next_op_id += 1;
        const handle = kind.apply(&self.view);
        const entry: PendingMutation = .{
            .op_id = op_id,
            .kind = kind,
            .optimistic_handle = handle,
        };
        _ = self.pending.push(entry);
        return entry;
    }

    /// Processes a network response (`ok` commit + pending rebasing, `err`/`timeout` rollback + replay,
    /// out-of-order ack buffering, and duplicate-ack idempotency).
    pub fn onResponse(self: *OptimisticClient, ev: NetEvent) bool {
        // Idempotent duplicate-ack guard: if op_id is no longer pending, ignore cleanly.
        if (self.pending.findIndex(ev.op_id) == null) return false;

        switch (ev.kind) {
            .err, .timeout => {
                _ = self.pending.removeById(ev.op_id);
                self.rebaseView();
                return true;
            },
            .ok => {
                if (self.hasBufferedAck(ev.op_id)) return false;
                if (ev.server_seq == self.base_seq + 1) {
                    self.commitPendingOp(ev.op_id);
                    self.drainBufferedAcks();
                    self.rebaseView();
                    return true;
                }
                if (ev.server_seq > self.base_seq + 1 and self.ack_buf_len < MAX_PENDING) {
                    self.ack_buf[self.ack_buf_len] = .{ .op_id = ev.op_id, .server_seq = ev.server_seq };
                    self.ack_buf_len += 1;
                    return true;
                }
                return false;
            },
        }
    }

    fn hasBufferedAck(self: *const OptimisticClient, op_id: u64) bool {
        for (self.ack_buf[0..self.ack_buf_len]) |a| {
            if (a.op_id == op_id) return true;
        }
        return false;
    }

    fn commitPendingOp(self: *OptimisticClient, op_id: u64) void {
        if (self.pending.removeById(op_id)) |entry| {
            _ = entry.kind.apply(&self.base);
            self.base_seq += 1;
        }
    }

    fn drainBufferedAcks(self: *OptimisticClient) void {
        var progressed = true;
        while (progressed) {
            progressed = false;
            var i: usize = 0;
            while (i < self.ack_buf_len) : (i += 1) {
                if (self.ack_buf[i].server_seq == self.base_seq + 1) {
                    const op_id = self.ack_buf[i].op_id;
                    self.ack_buf[i] = self.ack_buf[self.ack_buf_len - 1];
                    self.ack_buf_len -= 1;
                    self.commitPendingOp(op_id);
                    progressed = true;
                    break;
                }
            }
        }
    }

    /// Zero-allocation rebase: resets `view` to confirmed `base` and replays all remaining `pending`.
    pub fn rebaseView(self: *OptimisticClient) void {
        self.view.copyFrom(&self.base);
        for (self.pending.slice()) |entry| {
            _ = entry.kind.apply(&self.view);
        }
    }
};

pub const FuzzReport = struct {
    iterations: usize = 0,
    ops_issued: usize = 0,
    committed: usize = 0,
    rolled_back: usize = 0,
    timed_out: usize = 0,
    reordered_reqs: usize = 0,
    reordered_acks: usize = 0,
    duplicate_acks: usize = 0,
    offline_bursts: usize = 0,
    max_pending_depth: usize = 0,
};

const InFlightReq = struct {
    op_id: u64,
    kind: MutationKind,
};

/// Deterministic PRNG fault-injection fuzzer verifying zero drift and zero leaked pending entries
/// across reordered requests, reordered acks, partial failures, timeouts, duplicates, and offline bursts.
pub fn fuzzOptimisticRebasing(gpa: std.mem.Allocator, seed: u64, iterations: usize) !FuzzReport {
    var report: FuzzReport = .{ .iterations = iterations };
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const policies = [_]OverflowPolicy{ .reject, .ring, .lru };

    for (0..iterations) |iter| {
        const policy = policies[iter % policies.len];
        const cap: u16 = 16;

        var server = try TableSlab.init(gpa, cap, policy);
        defer server.deinit(gpa);
        var client = try OptimisticClient.init(gpa, cap, policy);
        defer client.deinit(gpa);

        var req_q: [MAX_PENDING]InFlightReq = undefined;
        var req_len: usize = 0;
        var resp_q: [MAX_PENDING * 2]NetEvent = undefined;
        var resp_len: usize = 0;
        var server_seq: u32 = 0;

        // 1. Issue an offline or mixed burst of optimistic mutations (4..24 ops per permutation)
        const burst_len = rng.intRangeAtMost(usize, 4, 24);
        if (burst_len >= 12) report.offline_bursts += 1;

        for (0..burst_len) |_| {
            const kind = randomMutation(rng, &client.view, cap);
            if (client.applyOptimistic(kind)) |entry| {
                req_q[req_len] = .{ .op_id = entry.op_id, .kind = entry.kind };
                req_len += 1;
                report.ops_issued += 1;
                if (client.pending.len > report.max_pending_depth) {
                    report.max_pending_depth = client.pending.len;
                }
            }
        }

        // 2. Deliver requests to server in arbitrary permuted order with ok / err / timeout faults
        while (req_len > 0) {
            const idx = rng.uintLessThan(usize, req_len);
            if (idx != 0) report.reordered_reqs += 1;
            const req = req_q[idx];
            req_q[idx] = req_q[req_len - 1];
            req_len -= 1;

            const fault_roll = rng.uintLessThan(u8, 10);
            const ev: NetEvent = if (fault_roll < 6) blk: {
                _ = req.kind.apply(&server);
                server_seq += 1;
                report.committed += 1;
                break :blk .{ .op_id = req.op_id, .server_seq = server_seq, .kind = .ok };
            } else if (fault_roll < 8) blk: {
                report.rolled_back += 1;
                break :blk .{ .op_id = req.op_id, .kind = .err };
            } else blk: {
                report.timed_out += 1;
                break :blk .{ .op_id = req.op_id, .kind = .timeout };
            };

            resp_q[resp_len] = ev;
            resp_len += 1;
            // Inject duplicate acks (25% chance)
            if (rng.uintLessThan(u8, 4) == 0 and resp_len < resp_q.len) {
                resp_q[resp_len] = ev;
                resp_len += 1;
                report.duplicate_acks += 1;
            }
        }

        // 3. Deliver responses back to client in arbitrary permuted order (testing out-of-order acks + duplicates)
        while (resp_len > 0) {
            const idx = rng.uintLessThan(usize, resp_len);
            if (idx != 0) report.reordered_acks += 1;
            const ev = resp_q[idx];
            resp_q[idx] = resp_q[resp_len - 1];
            resp_len -= 1;
            _ = client.onResponse(ev);
        }

        // 4. Core Invariant Verification: ZERO leaked pending, ZERO buffered acks, BIT-EXACT slab match!
        if (client.pending.len != 0) return error.LeakedPendingMutations;
        if (client.ack_buf_len != 0) return error.LeakedBufferedAcks;
        if (client.base_seq != server_seq) return error.SequenceDrift;
        if (!TableSlab.eql(&client.base, &server)) return error.BaseSlabDrift;
        if (!TableSlab.eql(&client.view, &server)) return error.ViewSlabDrift;
    }

    return report;
}

fn randomMutation(rng: std.Random, view: *const TableSlab, cap: u16) MutationKind {
    const roll = rng.uintLessThan(u8, 6);
    if (view.count == 0 or roll <= 1) {
        return .{ .insert = .{ .priority = rng.uintLessThan(u8, 8), .value = rng.intRangeAtMost(i32, -100, 100) } };
    }
    const h = view.handleAt(rng.uintLessThan(u16, view.count)) orelse Handle{ .slot = 0, .gen = 1 };
    return switch (roll) {
        2 => .{ .toggle_done = h },
        3 => .{ .select_row = h },
        4 => .{ .swap_rows = .{ .a = rng.uintLessThan(u16, cap), .b = rng.uintLessThan(u16, cap) } },
        else => if (rng.uintLessThan(u8, 2) == 0) .{ .delete = h } else .{ .touch = h },
    };
}

test "optimistic apply, server err rollback + pending replay, and duplicate ack idempotency" {
    const gpa = std.testing.allocator;
    var server = try TableSlab.init(gpa, 8, .reject);
    defer server.deinit(gpa);
    var client = try OptimisticClient.init(gpa, 8, .reject);
    defer client.deinit(gpa);

    // Client optimistically inserts 2 rows and toggles the second
    const m1 = client.applyOptimistic(.{ .insert = .{ .priority = 1, .value = 100 } }).?;
    const m2 = client.applyOptimistic(.{ .insert = .{ .priority = 2, .value = 200 } }).?;
    try std.testing.expectEqual(@as(u16, 2), client.view.count);
    try std.testing.expectEqual(@as(usize, 2), client.pending.len);

    // Server REJECTS m1 -> client automatically rolls back m1 and replays m2!
    try std.testing.expect(client.onResponse(.{ .op_id = m1.op_id, .kind = .err }));
    try std.testing.expectEqual(@as(u16, 1), client.view.count);
    try std.testing.expectEqual(@as(i32, 200), client.view.value[client.view.order[0]]);
    try std.testing.expectEqual(@as(usize, 1), client.pending.len);

    // Server ACCEPTS m2 -> commits to base, pending drains to 0
    _ = m2.kind.apply(&server);
    try std.testing.expect(client.onResponse(.{ .op_id = m2.op_id, .server_seq = 1, .kind = .ok }));
    // Duplicate ack is a safe no-op
    try std.testing.expect(!client.onResponse(.{ .op_id = m2.op_id, .server_seq = 1, .kind = .ok }));

    try std.testing.expectEqual(@as(usize, 0), client.pending.len);
    try std.testing.expect(TableSlab.eql(&client.view, &server));
    try std.testing.expect(TableSlab.eql(&client.base, &server));
}

test "out-of-order server ok acks rebase cleanly without drift" {
    const gpa = std.testing.allocator;
    var server = try TableSlab.init(gpa, 8, .reject);
    defer server.deinit(gpa);
    var client = try OptimisticClient.init(gpa, 8, .reject);
    defer client.deinit(gpa);

    const m1 = client.applyOptimistic(.{ .insert = .{ .priority = 5, .value = 10 } }).?;
    const m2 = client.applyOptimistic(.{ .insert = .{ .priority = 1, .value = 20 } }).?;
    const m3 = client.applyOptimistic(.{ .swap_rows = .{ .a = 0, .b = 1 } }).?;

    // Server executes in order: m2 (seq 1), m1 (seq 2), m3 (seq 3)
    _ = m2.kind.apply(&server);
    _ = m1.kind.apply(&server);
    _ = m3.kind.apply(&server);

    // Client receives acks completely reversed: seq 3, then seq 2, then seq 1!
    try std.testing.expect(client.onResponse(.{ .op_id = m3.op_id, .server_seq = 3, .kind = .ok }));
    try std.testing.expect(client.onResponse(.{ .op_id = m1.op_id, .server_seq = 2, .kind = .ok }));
    try std.testing.expect(client.onResponse(.{ .op_id = m2.op_id, .server_seq = 1, .kind = .ok }));

    try std.testing.expectEqual(@as(usize, 0), client.pending.len);
    try std.testing.expectEqual(@as(usize, 0), client.ack_buf_len);
    try std.testing.expect(TableSlab.eql(&client.base, &server));
    try std.testing.expect(TableSlab.eql(&client.view, &server));
}

test "fuzzOptimisticRebasing verifies 1,500 fault permutations with zero drift and zero leaks" {
    const rep = try fuzzOptimisticRebasing(std.testing.allocator, 0xB164_F007, 1500);
    try std.testing.expectEqual(@as(usize, 1500), rep.iterations);
    try std.testing.expect(rep.committed > 0);
    try std.testing.expect(rep.rolled_back > 0);
    try std.testing.expect(rep.timed_out > 0);
    try std.testing.expect(rep.reordered_reqs > 0);
    try std.testing.expect(rep.reordered_acks > 0);
    try std.testing.expect(rep.duplicate_acks > 0);
    try std.testing.expect(rep.offline_bursts > 0);
}
