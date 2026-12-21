//! M129 Adversarial `hull-sim` Stress & Determinism Suite.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `slab_ir`, and `root.zig` (ZERO `slab_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const root = @import("root.zig");

const expect = std.testing.expect;
const expectEq = std.testing.expectEqual;
const expectStr = std.testing.expectEqualStrings;
const Handle = root.Handle;
const OverflowPolicy = root.OverflowPolicy;
const TableSlab = root.TableSlab;
const NONE_SLOT = root.table_slab.NONE_SLOT;

const MACHINE_STRESS_SRC =
    \\hull Alerts[8, ring] { code: [8]u16, severity: [8]u8, index crit where severity == 2, derived crit_n: u16 = count(crit) }
    \\action push_alert(alerts: mut Alerts) effects pure { let _ = insert(alerts) }
    \\view Feed(alerts: Alerts) { @dom Stack(dir: Col) {} }
    \\test "m129 inline ring" { let alerts = Alerts {}, let first = insert(alerts), each _ in 0..8 { let _ = insert(alerts) }, assert not alive(alerts, first) }
    \\machine AirlockCtrl {
    \\  initial: Sealed, @never(Open, DEPRESSURIZE -> Sealed), @never(LockedDown, OPEN -> Open)
    \\  state Sealed { entry: seal_hatch, on PRESSURIZE -> Pressurizing do start_pump, on EMERGENCY -> LockedDown do trigger_lockdown }
    \\  state Pressurizing { exit: stop_pump, on HOLD -> Pressurizing do steady_pump, on OPEN -> Open do open_doors, on ABORT -> Sealed do bleed_valve, on EMERGENCY -> LockedDown do trigger_lockdown }
    \\  state Open { entry: unlock_interlock, exit: lock_interlock, on DEPRESSURIZE -> Depressurizing do close_doors, on EMERGENCY -> LockedDown do trigger_lockdown }
    \\  state Depressurizing { on SEAL -> Sealed do clamp_bolts, on EMERGENCY -> LockedDown do trigger_lockdown }
    \\  @terminal state LockedDown { entry: log_lockdown }
    \\}
    \\machine VesselNav {
    \\  initial: Docked, @never(Docked, REEF -> Reefed)
    \\  state Docked { on CAST_OFF -> Underway, on SCRAP -> Scrapped }
    \\  state Underway { on HOLD -> Underway, on REEF -> Reefed, on DOCK -> Docked }
    \\  state Reefed { on UNREEF -> Underway, on DOCK -> Docked }
    \\  @terminal state Scrapped {}
    \\}
;

fn assertSlabInvariants(slab: *const TableSlab) !void {
    const cap = slab.cap;
    try expect(slab.count <= cap and slab.active_len == slab.derived_active_count and slab.active_len <= slab.count and slab.by_priority_len == slab.count);
    var seen = [_]bool{false} ** 64;
    for (0..slab.count) |pos| {
        const s = slab.order[pos];
        try expect(s < cap and !seen[s] and slab.slot_alive[s] == 1 and slab.slot_order_pos[s] == @as(u16, @intCast(pos)));
        seen[s] = true;
    }
    for (slab.count..cap) |pos| try expectEq(NONE_SLOT, slab.order[pos]);
    var live_cnt: u16 = 0;
    for (0..cap) |s| {
        try expect(slab.gen[s] >= 1);
        if (slab.slot_alive[s] == 1) { live_cnt += 1; try expect(seen[s]); } else try expect(slab.slot_order_pos[s] == NONE_SLOT and slab.lru_prev[s] == NONE_SLOT and slab.lru_next[s] == NONE_SLOT);
    }
    try expectEq(slab.count, live_cnt);
    if (slab.policy != .ring) {
        var seen_f, var fcnt: u16, var cur = .{ [_]bool{false} ** 64, @as(u16, 0), slab.free_head };
        while (cur != NONE_SLOT) : ({ fcnt += 1; cur = slab.free_next[cur]; }) { try expect(cur < cap and !seen_f[cur] and slab.slot_alive[cur] == 0); seen_f[cur] = true; }
        try expectEq(cap - slab.count, fcnt);
    }
    if (slab.policy == .lru) {
        var seen_l, var lcnt: u16, var cur, var prev: u16 = .{ [_]bool{false} ** 64, 0, slab.lru_head, NONE_SLOT };
        while (cur != NONE_SLOT) : ({ prev = cur; cur = slab.lru_next[cur]; lcnt += 1; }) { try expect(cur < cap and !seen_l[cur] and slab.slot_alive[cur] == 1 and slab.lru_prev[cur] == prev); seen_l[cur] = true; }
        try expect(lcnt == slab.count and prev == slab.lru_tail);
    }
    for (0..slab.active_len) |i| { const s = slab.active_idx[i]; try expect(s < cap and slab.slot_alive[s] == 1 and slab.done_flags[s] == 0 and (i == 0 or slab.active_idx[i - 1] < s)); }
    for (slab.active_len..cap) |i| try expectEq(NONE_SLOT, slab.active_idx[i]);
    for (0..slab.by_priority_len) |i| { const s = slab.by_priority_idx[i]; try expect(s < cap and slab.slot_alive[s] == 1 and (i == 0 or slab.byPriorityLess(slab.by_priority_idx[i - 1], s))); }
    for (slab.by_priority_len..cap) |i| try expectEq(NONE_SLOT, slab.by_priority_idx[i]);
    if (slab.selected) |sel| try expect(slab.alive(sel));
}

fn hashU32(h: *std.crypto.hash.Blake3, v: u32) void { var b: [4]u8 = undefined; std.mem.writeInt(u32, &b, v, .little); h.update(&b); }

fn hashSlab(h: *std.crypto.hash.Blake3, slab: *const TableSlab) void {
    const n: usize = slab.cap;
    for ([_]u32{ slab.cap, @intFromEnum(slab.policy), slab.state_rev, slab.count, slab.free_head, slab.ring_head, slab.lru_head, slab.lru_tail, slab.active_len, slab.by_priority_len, slab.derived_active_count, slab.dirty_mask, if (slab.selected) |s| @as(u32, @bitCast(s)) else 0xFFFF_FFFF }) |w| hashU32(h, w);
    for (slab.lru_prev.ptr[0 .. n * 8]) |u| hashU32(h, u);
    h.update(slab.slot_alive.ptr[0 .. n * 3]);
    for (slab.value) |v| hashU32(h, @bitCast(v));
}

test "M129.1 4-policy SoA slab overflow, agent-plane dry-run & snapshot/restore stress" {
    const gpa = std.testing.allocator;
    try std.testing.expectError(error.InvalidCapacity, TableSlab.init(gpa, 0, .reject));
    try std.testing.expectError(error.InvalidCapacity, TableSlab.init(gpa, NONE_SLOT, .lru));
    try std.testing.expectError(error.RingCapacityNotPowerOfTwo, TableSlab.init(gpa, 12, .ring));

    const policies = [_]OverflowPolicy{ .ring, .lru, .drop_newest, .reject };
    var total_ops: usize, var selected_evictions: usize, var evictions, var rejected_full = .{ @as(usize, 0), @as(usize, 0), [_]usize{0} ** 4, [_]usize{0} ** 4 };

    for (policies, 0..) |policy, pi| {
        const cap: u16 = 16;
        var slab = try TableSlab.init(gpa, cap, policy); defer slab.deinit(gpa);
        var ref = try root.RefTable.init(gpa, cap, policy); defer ref.deinit(gpa);
        var snap = try TableSlab.init(gpa, cap, policy); defer snap.deinit(gpa);
        var scratch = try TableSlab.init(gpa, cap, policy); defer scratch.deinit(gpa);
        var prng = std.Random.DefaultPrng.init(0xB164_1290 + pi);
        const rng = prng.random();
        var hist, var hcur = .{ [_]?Handle{null} ** 32, @as(usize, 0) };

        for (0..1500) |step| {
            total_ops += 1;
            const h_pick = if (slab.count > 0 and rng.uintLessThan(u8, 3) != 0) slab.handleAt(rng.uintLessThan(u16, slab.count)).? else hist[rng.uintLessThan(usize, hist.len)] orelse Handle{ .slot = 3, .gen = 99 };
            const op: root.CommitOp = switch (rng.uintLessThan(u8, 10)) {
                0, 1, 2, 3 => .{ .insert = .{ .priority = rng.uintLessThan(u8, 8), .value = rng.intRangeAtMost(i32, -500, 500) } },
                4 => .{ .delete = h_pick }, 5 => .{ .touch = h_pick }, 6 => .{ .toggle_done = h_pick },
                7 => .{ .swap_rows = .{ .a = rng.uintLessThan(u16, cap + 2), .b = rng.uintLessThan(u16, cap + 2) } },
                else => .{ .select_row = h_pick },
            };
            if (step % 41 == 0) {
                snap.copyFrom(&slab);
                const stale = root.uiCommit(&slab, op, slab.state_rev +% 7, false);
                try expect(!stale.ok and std.mem.eql(u8, stale.code, "E_STALE_REV") and TableSlab.eql(&snap, &slab));
            }
            const prev_sel, const prev_full = .{ slab.selected, slab.count == cap };
            snap.copyFrom(&slab);
            const dry = root.uiCommit(&slab, op, slab.state_rev, true);
            try expect(TableSlab.eql(&snap, &slab) and slab.dirty_mask == snap.dirty_mask);
            const real = root.uiCommit(&slab, op, slab.state_rev, false);
            try expect(dry.ok == real.ok and std.mem.eql(u8, dry.code, real.code) and dry.state_rev == real.state_rev and dry.dirty_mask == real.dirty_mask);
            switch (op) {
                .insert => |ins| {
                    const rh = try ref.insert(gpa, ins.priority, ins.value);
                    if (real.ok) {
                        try expect(Handle.eql(real.handle.?, rh.?));
                        hist[hcur] = real.handle; hcur = (hcur + 1) % hist.len;
                        if (prev_full) evictions[pi] += 1;
                        if (prev_sel != null and slab.selected == null) selected_evictions += 1;
                    } else { try expect(rh == null and std.mem.eql(u8, real.code, "E_TABLE_FULL")); rejected_full[pi] += 1; }
                },
                .delete => |h| try expectEq(try ref.delete(gpa, h), real.ok), .touch => |h| try expectEq(ref.touch(h), real.ok),
                .toggle_done => |h| try expectEq(ref.toggleDone(h), real.ok), .swap_rows => |sw| try expectEq(ref.swapRows(sw.a, sw.b), real.ok),
                .select_row => |h| try expectEq(ref.selectRow(h), real.ok),
            }
            try root.diffCompare(&slab, &ref);
            try assertSlabInvariants(&slab);
            if (step % 150 == 149) {
                snap.copyFrom(&slab);
                const q_orig = try root.uiQueryJson(gpa, &slab); defer gpa.free(q_orig);
                scratch.copyFrom(&snap); _ = scratch.insert(7, 9999); _ = scratch.swapRows(0, 1); scratch.copyFrom(&snap);
                try expect(TableSlab.eql(&scratch, &slab) and scratch.dirty_mask == slab.dirty_mask);
                const q_rest = try root.uiQueryJson(gpa, &scratch); defer gpa.free(q_rest);
                try expectStr(q_orig, q_rest); slab.clearDirty();
            }
        }
    }
    try expect(total_ops == 6000 and evictions[0] > 100 and evictions[1] > 100 and rejected_full[2] > 50 and rejected_full[3] > 50 and selected_evictions > 0);
}

test "M129.2 machine_sim adversarial 1,000-event walk & @never/@terminal safety proof" {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, MACHINE_STRESS_SRC); defer unit.deinit(gpa);
    try expectEq(@as(usize, 0), unit.parse.diagnostics.items.len);
    var ir = try ir_mod.lower(gpa, MACHINE_STRESS_SRC, &unit); defer ir.deinit(gpa);
    const spec, const nav = .{ ir.findMachine("AirlockCtrl").?, ir.findMachine("VesselNav").? };
    var inst = root.MachineInstance.init(spec);
    try expect(std.mem.eql(u8, inst.currentStateName(), "Sealed") and std.mem.eql(u8, inst.last_entry_action, "seal_hatch"));
    const bad = [_][]const u8{ "BOGUS", "", "DEPRESSURIZE_NOW", "OPEN_SESAME" };
    var prng = std.Random.DefaultPrng.init(0xB164_2129);
    const rng = prng.random();
    var visited = [_]bool{false} ** 16;
    visited[inst.state] = true;
    var valid_fired: usize, var rejected: usize, var terminal_hits: usize = .{ 0, 0, 0 };

    for (0..1000) |step| {
        const prev = inst;
        if (step % 17 == 0) {
            try expect(!inst.dispatchEventIdx(if (step % 34 == 0) 255 else @intCast(spec.events.items.len)) and inst.state == prev.state and inst.step_count == prev.step_count);
            rejected += 1; continue;
        }
        const ev = if (rng.uintLessThan(u8, 4) == 0) bad[rng.uintLessThan(usize, bad.len)] else spec.events.items[rng.uintLessThan(usize, spec.events.items.len)];
        const exp = if (spec.findEvent(ev)) |ei| spec.findTransition(prev.state, ei) else null;
        const fired = inst.dispatch(ev);
        try expectEq(exp != null, fired);
        if (!fired) {
            try expect(inst.state == prev.state and inst.step_count == prev.step_count and std.mem.eql(u8, inst.last_action, prev.last_action) and std.mem.eql(u8, inst.last_exit_action, prev.last_exit_action) and std.mem.eql(u8, inst.last_entry_action, prev.last_entry_action));
            rejected += 1;
        } else {
            const tr = exp.?; const nxt = tr.to_state.?;
            try expect(inst.state == nxt and inst.step_count == prev.step_count + 1);
            try expectStr(spec.states.items[prev.state].exit_action, inst.last_exit_action);
            try expectStr(tr.action_name, inst.last_action);
            try expectStr(spec.states.items[nxt].entry_action, inst.last_entry_action);
            const fnm, const tnm = .{ spec.states.items[prev.state].name, spec.states.items[nxt].name };
            try expect(!(std.mem.eql(u8, fnm, "Open") and std.mem.eql(u8, ev, "DEPRESSURIZE") and std.mem.eql(u8, tnm, "Sealed")));
            try expect(!(std.mem.eql(u8, fnm, "LockedDown") and std.mem.eql(u8, ev, "OPEN") and std.mem.eql(u8, tnm, "Open")));
            visited[inst.state] = true; valid_fired += 1;
        }
        if (inst.isTerminal()) {
            terminal_hits += 1;
            for (spec.events.items) |e| try expect(!inst.dispatch(e));
            for (bad) |e| try expect(!inst.dispatch(e));
            try expect(inst.isTerminal()); inst = root.MachineInstance.init(spec);
        }
    }
    for (0..spec.states.items.len) |i| try expect(visited[i]);
    try expect(valid_fired > 150 and rejected > 300 and terminal_hits >= 5);
    const f1, const f2 = .{ try root.fuzzMachine(spec, 0xB164_2222, 1000), try root.fuzzMachine(nav, 0xB164_2333, 1000) };
    try expect(f1.visited_states == 5 and f2.visited_states == 4 and f1.reached_terminal and f2.reached_terminal);
}

const PeerPacket = struct { active: bool = false, deliver_tick: u32 = 0, server_tick: u32 = 0, len: usize = 0, buf: [root.rollback_sim.MAX_DELTA_BYTES]u8 = undefined };
const MultiPeerStats = struct { server_hash: u32 = 0, drops: usize = 0, dups: usize = 0, ooo: usize = 0, rollbacks: usize = 0, replayed: usize = 0, divergences: usize = 0 };

fn drainPeerQueue(pq: []PeerPacket, due_tick: ?u32, peer: *root.PredictiveClient, ack: *u32, st: *MultiPeerStats) void {
    var qi: usize = pq.len;
    while (qi > 0) {
        qi -= 1;
        if (!pq[qi].active) continue;
        if (due_tick) |t| if (pq[qi].deliver_tick > t) continue;
        pq[qi].active = false;
        if (peer.reconcile(pq[qi].buf[0..pq[qi].len])) |rep| {
            st.rollbacks += 1; st.replayed += rep;
            if (pq[qi].server_tick > ack.*) ack.* = pq[qi].server_tick;
        } else st.ooo += 1;
    }
}

fn runMultiPeerRollback(gpa: std.mem.Allocator, seed: u64, ticks: u32) !MultiPeerStats {
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const ships: u16 = 32;
    const server = try gpa.create(root.ShipSoa); defer gpa.destroy(server);
    server.seedFleet(ships);
    var peers: [3]root.PredictiveClient = undefined;
    var inited: usize = 0;
    errdefer for (0..inited) |i| peers[i].deinit(gpa);
    for (0..3) |i| { peers[i] = try root.PredictiveClient.init(gpa); inited += 1; peers[i].soa.seedFleet(ships); peers[i].snapshotCurrent(); }
    defer for (&peers) |*p| p.deinit(gpa);
    const queues = try gpa.alloc(PeerPacket, 3 * 64); defer gpa.free(queues);
    for (queues) |*q| q.active = false;
    var peer_ack, var st = .{ [_]u32{ 0, 0, 0 }, MultiPeerStats{} };

    for (1..ticks + 1) |tu| {
        const t: u32 = @intCast(tu);
        var inps: [3]root.rollback_sim.ShipInput = undefined;
        for (0..3) |pi| inps[pi] = .{ .ship_idx = rng.uintLessThan(u8, ships), .rudder_delta = rng.intRangeAtMost(i8, -5, 5), .trim_delta = rng.intRangeAtMost(i8, -4, 4) };
        const gust: ?root.rollback_sim.WindGust = if (rng.uintLessThan(u8, 3) == 0) .{ .ship_idx = rng.uintLessThan(u8, ships), .d_heading = rng.intRangeAtMost(i16, -2400, 2400), .d_heel = rng.intRangeAtMost(i16, -450, 450), .d_speed = rng.intRangeAtMost(i16, -300, 350) } else null;
        for (0..3) |pi| peers[pi].predict(inps[pi]);
        root.rollback_sim.stepPhysics(server, t, inps[t % 3], gust);
        for (0..3) |pi| {
            if (peers[pi].soa.stateHash() != server.stateHash()) st.divergences += 1;
            const pq = queues[pi * 64 .. (pi + 1) * 64];
            if (rng.uintLessThan(u8, 100) < 25) st.drops += 1 else {
                const copies: usize = if (rng.uintLessThan(u8, 100) < 30) 2 else 1;
                if (copies == 2) st.dups += 1;
                var placed: usize = 0;
                for (pq) |*slot| if (!slot.active) {
                    slot.* = .{ .active = true, .server_tick = t, .deliver_tick = t + rng.intRangeAtMost(u32, 1, 10), .len = 0, .buf = undefined };
                    slot.len = server.packDeltaSince(t, peer_ack[pi], &slot.buf);
                    placed += 1;
                    if (placed == copies) break;
                };
            }
            if (t % 19 == 0) try expect(peers[pi].reconcile(&[_]u8{ 1, 2, 3 }) == null);
            drainPeerQueue(pq, t, &peers[pi], &peer_ack[pi], &st);
        }
    }
    const sync_buf = try gpa.alloc(u8, root.rollback_sim.MAX_DELTA_BYTES); defer gpa.free(sync_buf);
    for (0..3) |pi| {
        drainPeerQueue(queues[pi * 64 .. (pi + 1) * 64], null, &peers[pi], &peer_ack[pi], &st);
        if (peer_ack[pi] < ticks) if (peers[pi].reconcile(sync_buf[0..server.packDeltaSince(ticks, peer_ack[pi], sync_buf)])) |rep| { st.rollbacks += 1; st.replayed += rep; };
        try expect(peers[pi].tick == ticks and peers[pi].soa.isFinite() and server.isFinite() and peers[pi].soa.stateHash() == server.stateHash());
        try std.testing.expectEqualSlices(f32, server.x[0..ships], peers[pi].soa.x[0..ships]);
        try std.testing.expectEqualSlices(f32, server.y[0..ships], peers[pi].soa.y[0..ships]);
        try std.testing.expectEqualSlices(u16, server.heading[0..ships], peers[pi].soa.heading[0..ships]);
    }
    st.server_hash = server.stateHash();
    return st;
}

test "M129.3 net_sim & rollback_sim adversarial loss, dup, jitter & multi-peer convergence" {
    const gpa = std.testing.allocator;
    const r = try runMultiPeerRollback(gpa, 0xB164_3129, 120);
    try expect(r.drops > 40 and r.dups > 40 and r.ooo > 30 and r.rollbacks > 80 and r.replayed > 200 and r.divergences > 100);
    const nr = try root.fuzzOptimisticRebasing(gpa, 0xB164_3229, 300);
    try expect(nr.committed > 0 and nr.rolled_back > 0 and nr.timed_out > 0 and nr.reordered_reqs > 0 and nr.reordered_acks > 0 and nr.duplicate_acks > 0);
    for ([_]OverflowPolicy{ .reject, .ring, .lru, .drop_newest }) |policy| {
        var server = try TableSlab.init(gpa, 8, policy); defer server.deinit(gpa);
        var client = try root.OptimisticClient.init(gpa, 8, policy); defer client.deinit(gpa);
        var ops: [10]root.net_sim.PendingMutation = undefined;
        for (0..10) |i| ops[i] = client.applyOptimistic(.{ .insert = .{ .priority = @intCast(i % 4), .value = @intCast(i * 17) } }).?;
        var seq: u32, var rlen: usize, var idx: usize = .{ 0, 0, 10 };
        var resps: [20]root.net_sim.NetEvent = undefined;
        while (idx > 0) {
            idx -= 1;
            const ev: root.net_sim.NetEvent = if (idx % 2 == 1) blk: { _ = ops[idx].kind.apply(&server); seq += 1; break :blk .{ .op_id = ops[idx].op_id, .server_seq = seq, .kind = .ok }; } else .{ .op_id = ops[idx].op_id, .kind = if (idx % 4 == 0) .timeout else .err };
            resps[rlen] = ev; resps[rlen + 1] = ev; rlen += 2;
        }
        while (rlen > 0) { rlen -= 1; _ = client.onResponse(resps[rlen]); }
        try expect(client.pending.len == 0 and client.ack_buf_len == 0 and TableSlab.eql(&client.base, &server) and TableSlab.eql(&client.view, &server));
    }
}

fn runDeterminismWorkload(a: std.mem.Allocator) ![32]u8 {
    var h = std.crypto.hash.Blake3.init(.{});
    var unit = try syntax.parseUnit(a, MACHINE_STRESS_SRC); defer unit.deinit(a);
    const idx_json = try root.uiIndexJson(a, MACHINE_STRESS_SRC, &unit); defer a.free(idx_json);
    h.update(idx_json);
    const inl = try root.runInlineTests(a, MACHINE_STRESS_SRC, &unit);
    var ir = try ir_mod.lower(a, MACHINE_STRESS_SRC, &unit); defer ir.deinit(a);
    const spec = ir.findMachine("AirlockCtrl").?;
    var inst = root.MachineInstance.init(spec);
    for ([_][]const u8{ "PRESSURIZE", "HOLD", "OPEN", "BOGUS", "DEPRESSURIZE", "SEAL", "EMERGENCY", "OPEN" }) |ev| _ = inst.dispatch(ev);
    const mf = try root.fuzzMachine(spec, 0xB164_4129, 250);
    for ([_]u32{ inl.passed, inl.failed, inst.state, inst.step_count, mf.transitions_taken, mf.visited_states }) |w| hashU32(&h, w);
    h.update(inst.last_entry_action);
    for ([_]OverflowPolicy{ .ring, .lru, .drop_newest, .reject }, 0..) |policy, pi| {
        var slab = try TableSlab.init(a, 16, policy); defer slab.deinit(a);
        for (0..40) |k| {
            const res = root.uiCommit(&slab, .{ .insert = .{ .priority = @intCast((k + pi) % 5), .value = @as(i32, @intCast(k)) * 13 - 20 } }, slab.state_rev, false);
            if (res.handle) |hnd| {
                if (k % 3 == 0) _ = root.uiCommit(&slab, .{ .toggle_done = hnd }, slab.state_rev, false);
                if (k % 5 == 0) _ = root.uiCommit(&slab, .{ .select_row = hnd }, slab.state_rev, false);
                if (k % 7 == 0) _ = root.uiCommit(&slab, .{ .touch = hnd }, slab.state_rev, false);
            }
        }
        hashSlab(&h, &slab);
        const q = try root.uiQueryJson(a, &slab); defer a.free(q);
        h.update(q);
    }
    const nr = try root.fuzzOptimisticRebasing(a, 0xB164_4229, 48);
    const mp = try runMultiPeerRollback(a, 0xB164_4329, 48);
    const rb = try root.fuzzRollbackConvergence(a, 0xB164_4429, 32);
    for ([_]u32{ @intCast(nr.committed), @intCast(nr.rolled_back), @intCast(nr.timed_out), mp.server_hash, @intCast(mp.rollbacks), @intCast(mp.replayed), @intCast(rb.converged), @intCast(rb.reconciliations), @intCast(rb.replayed_ticks) }) |w| hashU32(&h, w);
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

test "M129.4 10x fresh-allocator 32-byte BLAKE3 simulation determinism" {
    var baseline: [32]u8 = [_]u8{0} ** 32;
    for (0..10) |iter| {
        var dbg: std.heap.DebugAllocator(.{}) = .init;
        {
            const digest = try runDeterminismWorkload(dbg.allocator());
            if (iter == 0) baseline = digest else try std.testing.expectEqualSlices(u8, &baseline, &digest);
        }
        try expectEq(std.heap.Check.ok, dbg.deinit());
    }
    const hex = std.fmt.bytesToHex(baseline, .lower);
    try expectStr("b08eb34ebdf335b840c8430718267968b15cb2206c1476dbaaea006c8768c416", &hex);
}
