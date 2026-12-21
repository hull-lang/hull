//! Oracle 2: Deliberately Naive Reference Evaluator (`RefTable`).
//! Completely independent, unoptimized implementation using plain `ArrayList(RefRow)`
//! with linear scans to verify `TableSlab` bit-exact equivalence.
//! ZERO SoA columns, ZERO dirty bitmasks, ZERO intrusive free-list/LRU pointers.

const std = @import("std");
const sim_soa = @import("sim_soa.zig");
const Handle = sim_soa.Handle;
const OverflowPolicy = sim_soa.OverflowPolicy;
const TableSlab = sim_soa.TableSlab;

pub const RefRow = struct {
    slot: u16,
    gen: u16,
    done: bool,
    priority: u8,
    value: i32,
    last_touch_tick: u64,
};

pub const DiffError = error{
    DivergenceCapacity,
    DivergencePolicy,
    DivergenceStateRev,
    DivergenceCount,
    DivergenceOrder,
    DivergenceGen,
    DivergenceColumns,
    DivergenceAlive,
    DivergenceSelected,
    DivergenceActiveCount,
    DivergenceActiveIndex,
    DivergenceByPriorityIndex,
};

pub const RefTable = struct {
    cap: u16,
    policy: OverflowPolicy,
    state_rev: u32 = 0,
    rows: std.ArrayList(RefRow) = .empty,
    slot_gens: []u16,
    freed_slots: std.ArrayList(u16) = .empty,
    next_fresh_slot: u16 = 0,
    ring_cursor: u32 = 0,
    tick: u64 = 0,
    selected: ?Handle = null,

    pub fn init(gpa: std.mem.Allocator, cap: u16, policy: OverflowPolicy) sim_soa.SlabError!RefTable {
        if (cap == 0 or cap == sim_soa.NONE_SLOT) return error.InvalidCapacity;
        if (policy == .ring and !std.math.isPowerOfTwo(cap)) return error.RingCapacityNotPowerOfTwo;
        const slot_gens = try gpa.alloc(u16, cap);
        @memset(slot_gens, 1);
        return .{ .cap = cap, .policy = policy, .slot_gens = slot_gens };
    }

    pub fn deinit(self: *RefTable, gpa: std.mem.Allocator) void {
        self.rows.deinit(gpa);
        self.freed_slots.deinit(gpa);
        gpa.free(self.slot_gens);
    }

    pub fn alive(self: *const RefTable, h: Handle) bool {
        for (self.rows.items) |r| {
            if (r.slot == h.slot and r.gen == h.gen) return true;
        }
        return false;
    }

    pub fn handleAt(self: *const RefTable, visual_pos: u16) ?Handle {
        if (visual_pos >= self.rows.items.len) return null;
        const r = self.rows.items[visual_pos];
        return .{ .slot = r.slot, .gen = r.gen };
    }

    pub fn activeCount(self: *const RefTable) u16 {
        var total: u16 = 0;
        for (self.rows.items) |r| {
            if (!r.done) total += 1;
        }
        return total;
    }

    pub fn computeActiveSlots(self: *const RefTable, gpa: std.mem.Allocator) ![]u16 {
        var out: std.ArrayList(u16) = .empty;
        errdefer out.deinit(gpa);
        for (self.rows.items) |r| {
            if (!r.done) try out.append(gpa, r.slot);
        }
        std.mem.sort(u16, out.items, {}, std.sort.asc(u16));
        return out.toOwnedSlice(gpa);
    }

    pub fn computeByPrioritySlots(self: *const RefTable, gpa: std.mem.Allocator) ![]u16 {
        var copy: std.ArrayList(RefRow) = .empty;
        defer copy.deinit(gpa);
        try copy.appendSlice(gpa, self.rows.items);
        std.mem.sort(RefRow, copy.items, {}, struct {
            fn lessThan(_: void, a: RefRow, b: RefRow) bool {
                if (a.priority != b.priority) return a.priority < b.priority;
                if (a.value != b.value) return a.value < b.value;
                return a.slot < b.slot;
            }
        }.lessThan);
        const slots = try gpa.alloc(u16, copy.items.len);
        for (copy.items, 0..) |r, i| slots[i] = r.slot;
        return slots;
    }

    pub fn insert(self: *RefTable, gpa: std.mem.Allocator, priority: u8, value: i32) !?Handle {
        const slot: u16 = switch (self.policy) {
            .reject, .drop_newest => blk: {
                if (self.rows.items.len == self.cap) return null;
                break :blk self.allocSlot();
            },
            .ring => blk: {
                const s: u16 = @intCast(self.ring_cursor % @as(u32, self.cap));
                self.ring_cursor +%= 1;
                if (self.findRowIndexBySlot(s)) |idx| self.evictRowAt(idx);
                break :blk s;
            },
            .lru => blk: {
                if (self.rows.items.len == self.cap) {
                    var min_idx: usize = 0;
                    for (self.rows.items, 0..) |r, idx| {
                        if (r.last_touch_tick < self.rows.items[min_idx].last_touch_tick) min_idx = idx;
                    }
                    const victim_slot = self.rows.items[min_idx].slot;
                    self.evictRowAt(min_idx);
                    break :blk victim_slot;
                }
                break :blk self.allocSlot();
            },
        };
        self.tick += 1;
        const g = self.slot_gens[slot];
        try self.rows.append(gpa, .{
            .slot = slot,
            .gen = g,
            .done = false,
            .priority = priority,
            .value = value,
            .last_touch_tick = self.tick,
        });
        self.state_rev +%= 1;
        return .{ .slot = slot, .gen = g };
    }

    pub fn delete(self: *RefTable, gpa: std.mem.Allocator, h: Handle) !bool {
        const idx = self.findRowIndexByHandle(h) orelse return false;
        const slot = self.rows.items[idx].slot;
        self.evictRowAt(idx);
        if (self.policy != .ring) try self.freed_slots.append(gpa, slot);
        self.state_rev +%= 1;
        return true;
    }

    pub fn touch(self: *RefTable, h: Handle) bool {
        const idx = self.findRowIndexByHandle(h) orelse return false;
        self.tick += 1;
        self.rows.items[idx].last_touch_tick = self.tick;
        self.state_rev +%= 1;
        return true;
    }

    pub fn toggleDone(self: *RefTable, h: Handle) bool {
        const idx = self.findRowIndexByHandle(h) orelse return false;
        self.rows.items[idx].done = !self.rows.items[idx].done;
        self.state_rev +%= 1;
        return true;
    }

    pub fn swapRows(self: *RefTable, a: u16, b: u16) bool {
        if (a >= self.rows.items.len or b >= self.rows.items.len) return false;
        std.mem.swap(RefRow, &self.rows.items[a], &self.rows.items[b]);
        self.state_rev +%= 1;
        return true;
    }

    pub fn selectRow(self: *RefTable, h: Handle) bool {
        if (!self.alive(h)) return false;
        self.selected = h;
        self.state_rev +%= 1;
        return true;
    }

    fn allocSlot(self: *RefTable) u16 {
        if (self.freed_slots.items.len > 0) return self.freed_slots.pop().?;
        const s = self.next_fresh_slot;
        self.next_fresh_slot += 1;
        return s;
    }

    fn findRowIndexBySlot(self: *const RefTable, slot: u16) ?usize {
        for (self.rows.items, 0..) |r, idx| {
            if (r.slot == slot) return idx;
        }
        return null;
    }

    fn findRowIndexByHandle(self: *const RefTable, h: Handle) ?usize {
        for (self.rows.items, 0..) |r, idx| {
            if (r.slot == h.slot and r.gen == h.gen) return idx;
        }
        return null;
    }

    fn evictRowAt(self: *RefTable, idx: usize) void {
        const row = self.rows.orderedRemove(idx);
        if (self.selected) |sel| {
            if (sel.slot == row.slot and sel.gen == row.gen) self.selected = null;
        }
        self.slot_gens[row.slot] = sim_soa.nextGen(row.gen);
    }
};

/// Verifies bit-exact agreement between Oracle 1 (`TableSlab`) and Oracle 2 (`RefTable`).
pub fn diffCompare(soa: *const TableSlab, ref: *const RefTable) DiffError!void {
    if (soa.cap != ref.cap) return error.DivergenceCapacity;
    if (soa.policy != ref.policy) return error.DivergencePolicy;
    if (soa.state_rev != ref.state_rev) return error.DivergenceStateRev;
    if (soa.count != ref.rows.items.len) return error.DivergenceCount;

    for (ref.rows.items, 0..) |ref_row, pos| {
        const soa_slot = soa.order[pos];
        if (soa_slot != ref_row.slot) return error.DivergenceOrder;
        if (soa.gen[soa_slot] != ref_row.gen) return error.DivergenceGen;
        if ((soa.done_flags[soa_slot] != 0) != ref_row.done) return error.DivergenceColumns;
        if (soa.priority[soa_slot] != ref_row.priority) return error.DivergenceColumns;
        if (soa.value[soa_slot] != ref_row.value) return error.DivergenceColumns;
    }

    for (0..soa.cap) |s_usize| {
        const s: u16 = @intCast(s_usize);
        if (soa.gen[s] != ref.slot_gens[s]) return error.DivergenceGen;
        const live_h: Handle = .{ .slot = s, .gen = ref.slot_gens[s] };
        if (soa.alive(live_h) != ref.alive(live_h)) return error.DivergenceAlive;
        const stale_h: Handle = .{ .slot = s, .gen = ref.slot_gens[s] -% 1 };
        if (soa.alive(stale_h) != ref.alive(stale_h)) return error.DivergenceAlive;
    }

    if (soa.selected == null and ref.selected == null) {} else if (soa.selected != null and ref.selected != null) {
        if (!Handle.eql(soa.selected.?, ref.selected.?)) return error.DivergenceSelected;
    } else return error.DivergenceSelected;

    const ref_active = ref.activeCount();
    if (soa.derived_active_count != ref_active) return error.DivergenceActiveCount;
    if (soa.active_len != ref_active) return error.DivergenceActiveIndex;

    for (0..soa.active_len) |i| {
        const slot = soa.active_idx[i];
        if (i > 0 and soa.active_idx[i - 1] >= slot) return error.DivergenceActiveIndex;
        const ref_idx = ref.findRowIndexBySlot(slot) orelse return error.DivergenceActiveIndex;
        if (ref.rows.items[ref_idx].done) return error.DivergenceActiveIndex;
    }

    if (soa.by_priority_len != ref.rows.items.len) return error.DivergenceByPriorityIndex;
    var prev_row: ?RefRow = null;
    for (0..soa.by_priority_len) |i| {
        const slot = soa.by_priority_idx[i];
        const ref_idx = ref.findRowIndexBySlot(slot) orelse return error.DivergenceByPriorityIndex;
        const cur_row = ref.rows.items[ref_idx];
        if (prev_row) |p| {
            const less = if (p.priority != cur_row.priority)
                p.priority < cur_row.priority
            else if (p.value != cur_row.value)
                p.value < cur_row.value
            else
                p.slot < cur_row.slot;
            if (!less) return error.DivergenceByPriorityIndex;
        }
        prev_row = cur_row;
    }
}

fn runDifferentialFuzz(gpa: std.mem.Allocator, policy: OverflowPolicy, cap: u16, seed: u64, steps: usize) !void {
    var soa = try TableSlab.init(gpa, cap, policy);
    defer soa.deinit(gpa);
    var ref = try RefTable.init(gpa, cap, policy);
    defer ref.deinit(gpa);

    var prng = std.Random.DefaultPrng.init(seed);
    const rng = prng.random();
    var history: [64]?Handle = [_]?Handle{null} ** 64;
    var hist_cursor: usize = 0;

    for (0..steps) |_| {
        switch (rng.uintLessThan(u8, 8)) {
            0, 1 => {
                const prio = rng.uintLessThan(u8, 8);
                const val = rng.intRangeAtMost(i32, -50, 50);
                const h_soa = soa.insert(prio, val);
                const h_ref = try ref.insert(gpa, prio, val);
                if (h_soa == null and h_ref == null) {} else if (h_soa != null and h_ref != null) {
                    try std.testing.expect(Handle.eql(h_soa.?, h_ref.?));
                    history[hist_cursor] = h_soa;
                    hist_cursor = (hist_cursor + 1) % history.len;
                } else return error.DivergenceInsertResult;
            },
            2 => if (pickHandle(rng, &soa, &history)) |h| try std.testing.expectEqual(try ref.delete(gpa, h), soa.delete(h)),
            3 => if (pickHandle(rng, &soa, &history)) |h| try std.testing.expectEqual(ref.touch(h), soa.touch(h)),
            4 => if (pickHandle(rng, &soa, &history)) |h| try std.testing.expectEqual(ref.toggleDone(h), soa.toggleDone(h)),
            5 => {
                const a = rng.uintLessThan(u16, cap + 2);
                const b = rng.uintLessThan(u16, cap + 2);
                try std.testing.expectEqual(ref.swapRows(a, b), soa.swapRows(a, b));
            },
            6 => if (pickHandle(rng, &soa, &history)) |h| try std.testing.expectEqual(ref.selectRow(h), soa.selectRow(h)),
            else => {
                const pos = rng.uintLessThan(u16, cap + 2);
                const h_soa = soa.handleAt(pos);
                const h_ref = ref.handleAt(pos);
                if (h_soa == null and h_ref == null) {} else if (h_soa != null and h_ref != null) {
                    try std.testing.expect(Handle.eql(h_soa.?, h_ref.?));
                } else return error.DivergenceHandleAt;
                soa.clearDirty();
            },
        }
        try diffCompare(&soa, &ref);
    }

    const ref_active = try ref.computeActiveSlots(gpa);
    defer gpa.free(ref_active);
    try std.testing.expectEqualSlices(u16, ref_active, soa.active_idx[0..soa.active_len]);

    const ref_prio = try ref.computeByPrioritySlots(gpa);
    defer gpa.free(ref_prio);
    try std.testing.expectEqualSlices(u16, ref_prio, soa.by_priority_idx[0..soa.by_priority_len]);
}

fn pickHandle(rng: std.Random, soa: *const TableSlab, history: *const [64]?Handle) ?Handle {
    if (soa.count > 0 and rng.uintLessThan(u8, 3) != 0) {
        return soa.handleAt(rng.uintLessThan(u16, soa.count));
    }
    return history[rng.uintLessThan(usize, history.len)];
}

pub fn runDifferentialSuite(gpa: std.mem.Allocator, steps: usize) !void {
    try runDifferentialFuzz(gpa, .reject, 16, 0xB164_7001, steps);
    try runDifferentialFuzz(gpa, .ring, 16, 0xB164_7002, steps);
    try runDifferentialFuzz(gpa, .lru, 16, 0xB164_7003, steps);
    try runDifferentialFuzz(gpa, .drop_newest, 16, 0xB164_7004, @max(1, steps / 4));
}

test "10,000-step randomized PRNG differential fuzz across reject, ring, lru, and drop_newest" {
    try runDifferentialSuite(std.testing.allocator, 10_000);
}

test "negative mutation self-test: diffCompare catches corrupted derived_active_count" {
    const gpa = std.testing.allocator;
    var soa = try TableSlab.init(gpa, 8, .reject);
    defer soa.deinit(gpa);
    var ref = try RefTable.init(gpa, 8, .reject);
    defer ref.deinit(gpa);

    try std.testing.expect(Handle.eql(soa.insert(1, 10).?, (try ref.insert(gpa, 1, 10)).?));
    try std.testing.expect(Handle.eql(soa.insert(2, 20).?, (try ref.insert(gpa, 2, 20)).?));
    try diffCompare(&soa, &ref);

    soa.derived_active_count +%= 1;
    try std.testing.expectError(error.DivergenceActiveCount, diffCompare(&soa, &ref));
}
