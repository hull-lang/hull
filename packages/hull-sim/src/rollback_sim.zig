//! Deterministic Client-Prediction / Server-Reconciliation Rollback Fuzzer (`rollback_sim.zig`).
//! Pure Layer 1 module importing ONLY `std` (ZERO `slab_sys`).
//!
//! Models a 64-entity sailing SoA slab with exact 16-byte quantized binary delta frames
//! `[tick:u32, count:u16, (slot:u16 + 16B record)...]`, 64-tick client prediction ring buffer,
//! and a 1,000-trial network jitter fuzzer (50-150ms RTT, 0-15% packet drop, out-of-order
//! delta delivery, and server-only stochastic wind gusts).

const std = @import("std");

pub const MAX_ENTITIES: usize = 64;
pub const HISTORY_SLOTS: usize = 64;
pub const HISTORY_MASK: usize = HISTORY_SLOTS - 1;
pub const SLOT_BYTES: usize = 16;
pub const DELTA_HEADER_BYTES: usize = 6;
pub const MAX_DELTA_BYTES: usize = DELTA_HEADER_BYTES + MAX_ENTITIES * (2 + SLOT_BYTES);

pub const ShipInput = struct { ship_idx: u8 = 0, rudder_delta: i8 = 0, trim_delta: i8 = 0 };
pub const WindGust = struct { ship_idx: u8, d_heading: i16, d_heel: i16, d_speed: i16 };

/// Flat 64-entity SoA slab matching `Ships[64, ring]` (16-byte packed binary record per entity).
pub const ShipSoa = struct {
    count: u16 = 0,
    x: [MAX_ENTITIES]f32 = [_]f32{0} ** MAX_ENTITIES,
    y: [MAX_ENTITIES]f32 = [_]f32{0} ** MAX_ENTITIES,
    heading: [MAX_ENTITIES]u16 = [_]u16{0} ** MAX_ENTITIES,
    heel: [MAX_ENTITIES]i16 = [_]i16{0} ** MAX_ENTITIES,
    speed: [MAX_ENTITIES]u16 = [_]u16{0} ** MAX_ENTITIES,
    rudder: [MAX_ENTITIES]i8 = [_]i8{0} ** MAX_ENTITIES,
    sail_trim: [MAX_ENTITIES]u8 = [_]u8{0} ** MAX_ENTITIES,
    slot_mod_tick: [MAX_ENTITIES]u32 = [_]u32{0} ** MAX_ENTITIES,

    pub fn seedFleet(self: *ShipSoa, active_count: u16) void {
        self.* = .{};
        const n: u16 = @min(active_count, @as(u16, MAX_ENTITIES));
        self.count = n;
        for (0..n) |i| {
            self.x[i] = @as(f32, @floatFromInt(i)) * 12.5;
            self.y[i] = @as(f32, @floatFromInt(i % 8)) * -6.25;
            self.heading[i] = @truncate(i * 1024);
            self.heel[i] = @as(i16, @intCast(@as(isize, @intCast(i % 9)) - 4)) * 120;
            self.speed[i] = @intCast(400 + i * 5);
            self.rudder[i] = @as(i8, @intCast(@as(isize, @intCast(i % 7)) - 3)) * 4;
            self.sail_trim[i] = @intCast(35 + (i % 50));
        }
    }

    /// Deterministic FNV-1a 32-bit hash over all authoritative SoA state bytes.
    pub fn stateHash(self: *const ShipSoa) u32 {
        var h: u32 = 2166136261;
        const cnt_bytes = std.mem.toBytes(std.mem.nativeToLittle(u16, self.count));
        h = fnv1aUpdate(h, &cnt_bytes);
        const n: usize = self.count;
        inline for (.{ self.x[0..n], self.y[0..n], self.heading[0..n], self.heel[0..n], self.speed[0..n], self.rudder[0..n], self.sail_trim[0..n] }) |col| {
            h = fnv1aUpdate(h, std.mem.sliceAsBytes(col));
        }
        return h;
    }

    pub fn isFinite(self: *const ShipSoa) bool {
        for (0..self.count) |i| {
            if (std.math.isNan(self.x[i]) or std.math.isInf(self.x[i])) return false;
            if (std.math.isNan(self.y[i]) or std.math.isInf(self.y[i])) return false;
        }
        return true;
    }

    /// Packs every slot modified after `baseline_ack` into `[tick:u32, count:u16, (slot:u16 + 16B)...]`.
    pub fn packDeltaSince(self: *const ShipSoa, tick: u32, baseline_ack: u32, out: []u8) usize {
        var off: usize = DELTA_HEADER_BYTES;
        var packed_count: u16 = 0;
        for (0..self.count) |i| {
            if (self.slot_mod_tick[i] <= baseline_ack) continue;
            std.mem.writeInt(u16, out[off..][0..2], @intCast(i), .little);
            off += 2;
            std.mem.writeInt(u32, out[off..][0..4], @bitCast(self.x[i]), .little);
            std.mem.writeInt(u32, out[off + 4 ..][0..4], @bitCast(self.y[i]), .little);
            std.mem.writeInt(u16, out[off + 8 ..][0..2], self.heading[i], .little);
            std.mem.writeInt(i16, out[off + 10 ..][0..2], self.heel[i], .little);
            std.mem.writeInt(u16, out[off + 12 ..][0..2], self.speed[i], .little);
            out[off + 14] = @bitCast(self.rudder[i]);
            out[off + 15] = self.sail_trim[i];
            off += SLOT_BYTES;
            packed_count += 1;
        }
        std.mem.writeInt(u32, out[0..4], tick, .little);
        std.mem.writeInt(u16, out[4..6], packed_count, .little);
        return off;
    }

    /// Applies an authoritative quantized binary delta directly into the SoA slab (zero allocations).
    pub fn applyDelta(self: *ShipSoa, frame: []const u8) u32 {
        if (frame.len < DELTA_HEADER_BYTES) return 0;
        const tick = std.mem.readInt(u32, frame[0..4], .little);
        const cnt = std.mem.readInt(u16, frame[4..6], .little);
        var off: usize = DELTA_HEADER_BYTES;
        for (0..cnt) |_| {
            if (off + 2 + SLOT_BYTES > frame.len) break;
            const slot = std.mem.readInt(u16, frame[off..][0..2], .little);
            off += 2;
            if (slot < MAX_ENTITIES) {
                self.x[slot] = @bitCast(std.mem.readInt(u32, frame[off..][0..4], .little));
                self.y[slot] = @bitCast(std.mem.readInt(u32, frame[off + 4 ..][0..4], .little));
                self.heading[slot] = std.mem.readInt(u16, frame[off + 8 ..][0..2], .little);
                self.heel[slot] = std.mem.readInt(i16, frame[off + 10 ..][0..2], .little);
                self.speed[slot] = std.mem.readInt(u16, frame[off + 12 ..][0..2], .little);
                self.rudder[slot] = @bitCast(frame[off + 14]);
                self.sail_trim[slot] = frame[off + 15];
                self.slot_mod_tick[slot] = tick;
                if (slot + 1 > self.count) self.count = slot + 1;
            }
            off += SLOT_BYTES;
        }
        return tick;
    }
};

fn fnv1aUpdate(h_in: u32, bytes: []const u8) u32 {
    var h = h_in;
    for (bytes) |b| h = (h ^ b) *% 16777619;
    return h;
}

/// Deterministic 60 Hz sailing physics step (zero NaN/Inf, bit-identical on server & client).
pub fn stepPhysics(soa: *ShipSoa, tick: u32, inp: ShipInput, gust: ?WindGust) void {
    const n: usize = soa.count;
    if (n == 0) return;

    const target: usize = inp.ship_idx % n;
    soa.rudder[target] = @intCast(std.math.clamp(@as(i16, soa.rudder[target]) + inp.rudder_delta, -45, 45));
    soa.sail_trim[target] = @intCast(std.math.clamp(@as(i16, soa.sail_trim[target]) + inp.trim_delta, 0, 100));

    for (0..n) |i| {
        const hdg: u16 = @truncate(@as(u32, @bitCast(@as(i32, soa.heading[i]) + @as(i32, soa.rudder[i]) * 6)));
        soa.heading[i] = hdg;
        const target_spd: i32 = 250 + @as(i32, soa.sail_trim[i]) * 8;
        const cur_spd: i32 = soa.speed[i];
        const next_spd = std.math.clamp(cur_spd + @divTrunc(target_spd - cur_spd, 8), 0, 4000);
        soa.speed[i] = @intCast(next_spd);
        const raw_heel: i32 = @as(i32, soa.rudder[i]) * 18 + (@as(i32, soa.sail_trim[i]) - 50) * 6;
        soa.heel[i] = @intCast(std.math.clamp(raw_heel, -1800, 1800));

        const rad: f32 = (@as(f32, @floatFromInt(hdg)) * (2.0 * std.math.pi)) / 65536.0;
        const dist: f32 = (@as(f32, @floatFromInt(next_spd)) * 0.01) / 60.0;
        soa.x[i] += @cos(rad) * dist;
        soa.y[i] += @sin(rad) * dist;
        soa.slot_mod_tick[i] = tick;
    }

    if (gust) |g| {
        const gi: usize = g.ship_idx % n;
        soa.heading[gi] = @truncate(@as(u32, @bitCast(@as(i32, soa.heading[gi]) + g.d_heading)));
        soa.heel[gi] = @intCast(std.math.clamp(@as(i32, soa.heel[gi]) + g.d_heel, -1800, 1800));
        soa.speed[gi] = @intCast(std.math.clamp(@as(i32, soa.speed[gi]) + g.d_speed, 0, 4000));
        soa.slot_mod_tick[gi] = tick;
    }
}

pub const PredictiveClient = struct {
    soa: ShipSoa = .{},
    tick: u32 = 0,
    last_ack_tick: u32 = 0,
    ring_snaps: []ShipSoa,
    ring_inputs: [HISTORY_SLOTS]ShipInput = [_]ShipInput{.{}} ** HISTORY_SLOTS,
    ring_ticks: [HISTORY_SLOTS]i64 = [_]i64{-1} ** HISTORY_SLOTS,

    pub fn init(gpa: std.mem.Allocator) !PredictiveClient {
        const snaps = try gpa.alloc(ShipSoa, HISTORY_SLOTS);
        for (snaps) |*s| s.* = .{};
        return .{ .ring_snaps = snaps };
    }
    pub fn deinit(self: *PredictiveClient, gpa: std.mem.Allocator) void { gpa.free(self.ring_snaps); }
    pub fn snapshotCurrent(self: *PredictiveClient) void {
        const idx = self.tick & HISTORY_MASK;
        self.ring_snaps[idx] = self.soa;
        self.ring_ticks[idx] = self.tick;
    }
    pub fn predict(self: *PredictiveClient, inp: ShipInput) void {
        self.tick += 1;
        self.ring_inputs[self.tick & HISTORY_MASK] = inp;
        stepPhysics(&self.soa, self.tick, inp, null);
        self.snapshotCurrent();
    }

    /// Reconciles against an incoming authoritative server delta; returns replayed ticks or null if stale.
    pub fn reconcile(self: *PredictiveClient, frame: []const u8) ?u32 {
        if (frame.len < DELTA_HEADER_BYTES) return null;
        const s_tick = std.mem.readInt(u32, frame[0..4], .little);
        if (s_tick <= self.last_ack_tick) return null;

        const target_tick = self.tick;
        self.last_ack_tick = s_tick;
        if (s_tick > target_tick or (target_tick - s_tick) >= HISTORY_SLOTS) {
            _ = self.soa.applyDelta(frame);
            self.tick = s_tick;
            self.snapshotCurrent();
            return 0;
        }

        const s_idx = s_tick & HISTORY_MASK;
        if (self.ring_ticks[s_idx] == s_tick) self.soa = self.ring_snaps[s_idx];
        _ = self.soa.applyDelta(frame);
        self.ring_snaps[s_idx] = self.soa;
        self.ring_ticks[s_idx] = s_tick;

        var replayed: u32 = 0;
        var t = s_tick + 1;
        while (t <= target_tick) : (t += 1) {
            const idx = t & HISTORY_MASK;
            stepPhysics(&self.soa, t, self.ring_inputs[idx], null);
            self.ring_snaps[idx] = self.soa;
            self.ring_ticks[idx] = t;
            replayed += 1;
        }
        self.tick = target_tick;
        return replayed;
    }
};

pub const RollbackFuzzReport = struct {
    trials: usize = 0,
    converged: usize = 0,
    reconciliations: usize = 0,
    replayed_ticks: usize = 0,
    packets_sent: usize = 0,
    packets_dropped: usize = 0,
    out_of_order_deltas: usize = 0,
    gusts_injected: usize = 0,
    transient_divergences: usize = 0,
};

const InFlightPacket = struct {
    active: bool = false, deliver_tick: u32 = 0, server_tick: u32 = 0, len: usize = 0,
    buf: [MAX_DELTA_BYTES]u8 = undefined,
};

fn deliverDuePackets(queue: []InFlightPacket, now_tick: ?u32, client: *PredictiveClient, server_known_ack: *u32, report: *RollbackFuzzReport) void {
    for (queue) |*slot| {
        if (!slot.active) continue;
        if (now_tick) |t| if (slot.deliver_tick > t) continue;
        slot.active = false;
        if (client.reconcile(slot.buf[0..slot.len])) |replayed| {
            report.reconciliations += 1;
            report.replayed_ticks += replayed;
            if (slot.server_tick > server_known_ack.*) server_known_ack.* = slot.server_tick;
        } else report.out_of_order_deltas += 1;
    }
}

/// Runs `trials` randomized network-jitter rollback trials (50-150ms RTT, 0-15% drop,
/// out-of-order delta delivery, server-only gusts) proving 100% convergence with zero leaks.
pub fn fuzzRollbackConvergence(gpa: std.mem.Allocator, seed: u64, trials: usize) !RollbackFuzzReport {
    var report: RollbackFuzzReport = .{ .trials = trials };
    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    const queue = try gpa.alloc(InFlightPacket, 64);
    defer gpa.free(queue);
    const final_buf = try gpa.alloc(u8, MAX_DELTA_BYTES);
    defer gpa.free(final_buf);
    const server = try gpa.create(ShipSoa);
    defer gpa.destroy(server);
    var client = try PredictiveClient.init(gpa);
    defer client.deinit(gpa);
    const active_ships: u16 = 16;
    const sim_ticks: u32 = 40;

    for (0..trials) |_| {
        server.seedFleet(active_ships);
        client.soa.seedFleet(active_ships);
        client.tick = 0;
        client.last_ack_tick = 0;
        @memset(&client.ring_ticks, -1);
        client.snapshotCurrent();
        for (queue) |*p| p.active = false;

        const rtt_ms = rng.intRangeAtMost(u32, 50, 150);
        const one_way_ticks: u32 = @max(@as(u32, 2), (rtt_ms + 16) / 33);
        const drop_pct = rng.intRangeAtMost(u8, 0, 15);
        var server_known_ack: u32 = 0;

        for (1..sim_ticks + 1) |t_usize| {
            const t: u32 = @intCast(t_usize);
            const inp: ShipInput = .{ .ship_idx = rng.uintLessThan(u8, active_ships), .rudder_delta = rng.intRangeAtMost(i8, -5, 5), .trim_delta = rng.intRangeAtMost(i8, -4, 4) };
            const gust: ?WindGust = if (rng.uintLessThan(u8, 4) == 0) blk: {
                report.gusts_injected += 1;
                break :blk .{ .ship_idx = rng.uintLessThan(u8, active_ships), .d_heading = rng.intRangeAtMost(i16, -2400, 2400), .d_heel = rng.intRangeAtMost(i16, -450, 450), .d_speed = rng.intRangeAtMost(i16, -300, 350) };
            } else null;

            client.predict(inp);
            stepPhysics(server, t, inp, gust);
            if (client.soa.stateHash() != server.stateHash()) report.transient_divergences += 1;
            report.packets_sent += 1;
            if (rng.uintLessThan(u8, 100) < drop_pct) {
                report.packets_dropped += 1;
            } else for (queue) |*slot| {
                if (!slot.active) {
                    slot.len = server.packDeltaSince(t, server_known_ack, &slot.buf);
                    slot.server_tick = t;
                    slot.deliver_tick = t + one_way_ticks + rng.intRangeAtMost(u32, 0, 4);
                    slot.active = true;
                    break;
                }
            }
            deliverDuePackets(queue, t, &client, &server_known_ack, &report);
        }

        deliverDuePackets(queue, null, &client, &server_known_ack, &report);
        if (server_known_ack < sim_ticks) {
            const flen = server.packDeltaSince(sim_ticks, server_known_ack, final_buf);
            if (client.reconcile(final_buf[0..flen])) |replayed| {
                report.reconciliations += 1;
                report.replayed_ticks += replayed;
            }
        }
        if (client.tick != sim_ticks) return error.TickMismatch;
        if (!client.soa.isFinite() or !server.isFinite()) return error.NonFiniteState;
        if (client.soa.stateHash() != server.stateHash()) return error.StateHashDivergence;
        report.converged += 1;
    }
    return report;
}

test "fuzzRollbackConvergence proves 1,000/1,000 jitter+drop+gust trials converge with zero NaN/Inf and zero leaks" {
    const rep = try fuzzRollbackConvergence(std.testing.allocator, 0xB164_5A11, 1000);
    try std.testing.expectEqual(@as(usize, 1000), rep.trials);
    try std.testing.expectEqual(@as(usize, 1000), rep.converged);
    try std.testing.expect(rep.reconciliations > 10_000);
    try std.testing.expect(rep.replayed_ticks > 10_000);
    try std.testing.expect(rep.packets_dropped > 500);
    try std.testing.expect(rep.out_of_order_deltas > 500);
    try std.testing.expect(rep.gusts_injected > 5_000);
    try std.testing.expect(rep.transient_divergences > 1_000);
}
