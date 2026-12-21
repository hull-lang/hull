//! Flat Structure-of-Arrays (SoA) Binary-Slab Table (`TableSlab`).
//! Pure Layer 1 data structure importing ONLY `std` and `slab_syntax`.
//!
//! Features:
//! - Generational 32-bit `Handle` (`slot: u16, gen: u16`)
//! - `reject`, power-of-2 `ring`, intrusive doubly-linked `lru`, and `drop_newest` policies
//! - Incrementally maintained static indexes (`active_idx`, `by_priority_idx`)
//! - O(1) maintained `derived_active_count`, bitfield `dirty_mask`, and `state_rev`

const std = @import("std");
const ast = @import("hull_syntax").ast;

pub const OverflowPolicy = ast.OverflowPolicy;
pub const NONE_SLOT: u16 = std.math.maxInt(u16);

pub const Handle = packed struct(u32) {
    slot: u16,
    gen: u16,

    pub fn eql(a: Handle, b: Handle) bool {
        return @as(u32, @bitCast(a)) == @as(u32, @bitCast(b));
    }
};

comptime {
    std.debug.assert(@sizeOf(Handle) == 4);
}

pub const Dirty = struct {
    pub const ROWS: u32 = 1 << 0;
    pub const ORDER: u32 = 1 << 1;
    pub const DONE_FLAGS: u32 = 1 << 2;
    pub const PRIORITY: u32 = 1 << 3;
    pub const VALUE: u32 = 1 << 4;
    pub const ACTIVE_IDX: u32 = 1 << 5;
    pub const BY_PRIORITY_IDX: u32 = 1 << 6;
    pub const SELECTED: u32 = 1 << 7;
    pub const LRU: u32 = 1 << 8;
};

pub const SlabError = error{
    InvalidCapacity,
    RingCapacityNotPowerOfTwo,
    OutOfMemory,
};

pub fn nextGen(g: u16) u16 {
    return if (g == std.math.maxInt(u16)) 1 else g + 1;
}

pub const TableSlab = struct {
    cap: u16,
    policy: OverflowPolicy,
    state_rev: u32 = 0,
    count: u16 = 0,
    free_head: u16 = NONE_SLOT,
    ring_head: u32 = 0,

    // Intrusive doubly-linked LRU list (MRU = lru_head, LRU victim = lru_tail)
    lru_head: u16 = NONE_SLOT,
    lru_tail: u16 = NONE_SLOT,
    lru_prev: []u16,
    lru_next: []u16,

    // Intrusive singly-linked free list & slot bookkeeping
    free_next: []u16,
    slot_alive: []u8,
    slot_order_pos: []u16,

    // Core visual order & generation columns
    order: []u16,
    gen: []u16,

    // Flat SoA row columns
    done_flags: []u8,
    priority: []u8,
    value: []i32,

    // Incrementally maintained static indexes
    active_idx: []u16,
    active_len: u16 = 0,
    by_priority_idx: []u16,
    by_priority_len: u16 = 0,

    // O(1) maintained derived scalar, selection & dirty tracking
    derived_active_count: u16 = 0,
    selected: ?Handle = null,
    dirty_mask: u32 = 0,

    pub fn init(gpa: std.mem.Allocator, cap: u16, policy: OverflowPolicy) SlabError!TableSlab {
        if (cap == 0 or cap == NONE_SLOT) return error.InvalidCapacity;
        if (policy == .ring and !std.math.isPowerOfTwo(cap)) return error.RingCapacityNotPowerOfTwo;

        const n: usize = cap;
        const u16_buf = try gpa.alloc(u16, n * 8);
        errdefer gpa.free(u16_buf);
        const u8_buf = try gpa.alloc(u8, n * 3);
        errdefer gpa.free(u8_buf);
        const value = try gpa.alloc(i32, n);

        const lru_prev = u16_buf[0..n];
        const lru_next = u16_buf[n .. 2 * n];
        const free_next = u16_buf[2 * n .. 3 * n];
        const slot_order_pos = u16_buf[3 * n .. 4 * n];
        const order = u16_buf[4 * n .. 5 * n];
        const gen = u16_buf[5 * n .. 6 * n];
        const active_idx = u16_buf[6 * n .. 7 * n];
        const by_priority_idx = u16_buf[7 * n .. 8 * n];

        const slot_alive = u8_buf[0..n];
        const done_flags = u8_buf[n .. 2 * n];
        const priority = u8_buf[2 * n .. 3 * n];

        @memset(u16_buf, NONE_SLOT);
        @memset(gen, 1);
        @memset(u8_buf, 0);
        @memset(value, 0);
        for (0..n) |i| free_next[i] = if (i + 1 < n) @intCast(i + 1) else NONE_SLOT;

        return .{
            .cap = cap,
            .policy = policy,
            .free_head = 0,
            .lru_prev = lru_prev,
            .lru_next = lru_next,
            .free_next = free_next,
            .slot_alive = slot_alive,
            .slot_order_pos = slot_order_pos,
            .order = order,
            .gen = gen,
            .done_flags = done_flags,
            .priority = priority,
            .value = value,
            .active_idx = active_idx,
            .by_priority_idx = by_priority_idx,
        };
    }

    pub fn deinit(self: *TableSlab, gpa: std.mem.Allocator) void {
        const n: usize = self.cap;
        gpa.free(self.lru_prev.ptr[0 .. n * 8]);
        gpa.free(self.slot_alive.ptr[0 .. n * 3]);
        gpa.free(self.value);
    }

    /// Zero-allocation bit-exact slab copy (requires identical `cap`).
    pub fn copyFrom(dst: *TableSlab, src: *const TableSlab) void {
        std.debug.assert(dst.cap == src.cap);
        const n: usize = src.cap;
        dst.policy = src.policy;
        dst.state_rev = src.state_rev;
        dst.count = src.count;
        dst.free_head = src.free_head;
        dst.ring_head = src.ring_head;
        dst.lru_head = src.lru_head;
        dst.lru_tail = src.lru_tail;
        dst.active_len = src.active_len;
        dst.by_priority_len = src.by_priority_len;
        dst.derived_active_count = src.derived_active_count;
        dst.selected = src.selected;
        dst.dirty_mask = src.dirty_mask;
        @memcpy(dst.lru_prev.ptr[0 .. n * 8], src.lru_prev.ptr[0 .. n * 8]);
        @memcpy(dst.slot_alive.ptr[0 .. n * 3], src.slot_alive.ptr[0 .. n * 3]);
        @memcpy(dst.value, src.value);
    }

    /// Bit-exact semantic & structural equality check across all SoA columns and indexes.
    pub fn eql(a: *const TableSlab, b: *const TableSlab) bool {
        if (a.cap != b.cap or a.policy != b.policy or a.state_rev != b.state_rev) return false;
        if (a.count != b.count or a.free_head != b.free_head or a.ring_head != b.ring_head) return false;
        if (a.lru_head != b.lru_head or a.lru_tail != b.lru_tail) return false;
        if (a.active_len != b.active_len or a.by_priority_len != b.by_priority_len) return false;
        if (a.derived_active_count != b.derived_active_count) return false;
        const sel_eq = if (a.selected == null and b.selected == null)
            true
        else if (a.selected != null and b.selected != null)
            Handle.eql(a.selected.?, b.selected.?)
        else
            false;
        if (!sel_eq) return false;
        const n: usize = a.cap;
        return std.mem.eql(u16, a.lru_prev.ptr[0 .. n * 8], b.lru_prev.ptr[0 .. n * 8]) and
            std.mem.eql(u8, a.slot_alive.ptr[0 .. n * 3], b.slot_alive.ptr[0 .. n * 3]) and
            std.mem.eql(i32, a.value, b.value);
    }

    pub fn alive(self: *const TableSlab, h: Handle) bool {
        if (h.slot >= self.cap) return false;
        return self.slot_alive[h.slot] == 1 and self.gen[h.slot] == h.gen;
    }

    pub fn handleAt(self: *const TableSlab, visual_pos: u16) ?Handle {
        if (visual_pos >= self.count) return null;
        const slot = self.order[visual_pos];
        return .{ .slot = slot, .gen = self.gen[slot] };
    }

    pub fn clearDirty(self: *TableSlab) void {
        self.dirty_mask = 0;
    }

    pub fn insert(self: *TableSlab, priority: u8, value: i32) ?Handle {
        const slot: u16 = switch (self.policy) {
            .reject, .drop_newest => blk: {
                if (self.count == self.cap) return null;
                break :blk self.popFreeSlot();
            },
            .ring => blk: {
                const mask: u32 = @as(u32, self.cap) - 1;
                const s: u16 = @intCast(self.ring_head & mask);
                self.ring_head +%= 1;
                if (self.slot_alive[s] == 1) self.evictLiveSlot(s);
                break :blk s;
            },
            .lru => blk: {
                if (self.count == self.cap) {
                    const victim = self.lru_tail;
                    std.debug.assert(victim != NONE_SLOT);
                    self.lruRemove(victim);
                    self.evictLiveSlot(victim);
                    break :blk victim;
                }
                break :blk self.popFreeSlot();
            },
        };

        self.slot_alive[slot] = 1;
        self.done_flags[slot] = 0;
        self.priority[slot] = priority;
        self.value[slot] = value;

        const pos = self.count;
        self.order[pos] = slot;
        self.slot_order_pos[slot] = pos;
        self.count += 1;

        self.activeInsert(slot);
        self.derived_active_count += 1;
        self.byPriorityInsert(slot);

        if (self.policy == .lru) {
            self.lruPushFront(slot);
            self.dirty_mask |= Dirty.LRU;
        }
        self.dirty_mask |= Dirty.ROWS | Dirty.ORDER | Dirty.DONE_FLAGS | Dirty.PRIORITY | Dirty.VALUE | Dirty.ACTIVE_IDX | Dirty.BY_PRIORITY_IDX;
        self.state_rev +%= 1;
        return .{ .slot = slot, .gen = self.gen[slot] };
    }

    pub fn delete(self: *TableSlab, h: Handle) bool {
        if (!self.alive(h)) return false;
        const slot = h.slot;
        if (self.policy == .lru) {
            self.lruRemove(slot);
            self.dirty_mask |= Dirty.LRU;
        }
        self.evictLiveSlot(slot);
        if (self.policy != .ring) self.pushFreeSlot(slot);
        self.dirty_mask |= Dirty.ROWS | Dirty.ORDER | Dirty.ACTIVE_IDX | Dirty.BY_PRIORITY_IDX;
        self.state_rev +%= 1;
        return true;
    }

    pub fn touch(self: *TableSlab, h: Handle) bool {
        if (!self.alive(h)) return false;
        if (self.policy == .lru) {
            self.lruRemove(h.slot);
            self.lruPushFront(h.slot);
            self.dirty_mask |= Dirty.LRU;
        }
        self.state_rev +%= 1;
        return true;
    }

    pub fn toggleDone(self: *TableSlab, h: Handle) bool {
        if (!self.alive(h)) return false;
        const slot = h.slot;
        if (self.done_flags[slot] == 0) {
            self.done_flags[slot] = 1;
            self.activeRemove(slot);
            self.derived_active_count -= 1;
        } else {
            self.done_flags[slot] = 0;
            self.activeInsert(slot);
            self.derived_active_count += 1;
        }
        self.dirty_mask |= Dirty.DONE_FLAGS | Dirty.ACTIVE_IDX;
        self.state_rev +%= 1;
        return true;
    }

    pub fn swapRows(self: *TableSlab, a: u16, b: u16) bool {
        if (a >= self.count or b >= self.count) return false;
        const slot_a = self.order[a];
        const slot_b = self.order[b];
        self.order[a] = slot_b;
        self.order[b] = slot_a;
        self.slot_order_pos[slot_a] = b;
        self.slot_order_pos[slot_b] = a;
        self.dirty_mask |= Dirty.ORDER;
        self.state_rev +%= 1;
        return true;
    }

    pub fn selectRow(self: *TableSlab, h: Handle) bool {
        if (!self.alive(h)) return false;
        self.selected = h;
        self.dirty_mask |= Dirty.SELECTED;
        self.state_rev +%= 1;
        return true;
    }

    pub fn byPriorityLess(self: *const TableSlab, a: u16, b: u16) bool {
        if (self.priority[a] != self.priority[b]) return self.priority[a] < self.priority[b];
        if (self.value[a] != self.value[b]) return self.value[a] < self.value[b];
        return a < b;
    }

    fn popFreeSlot(self: *TableSlab) u16 {
        const slot = self.free_head;
        std.debug.assert(slot != NONE_SLOT);
        self.free_head = self.free_next[slot];
        self.free_next[slot] = NONE_SLOT;
        return slot;
    }

    fn pushFreeSlot(self: *TableSlab, slot: u16) void {
        self.free_next[slot] = self.free_head;
        self.free_head = slot;
    }

    fn evictLiveSlot(self: *TableSlab, slot: u16) void {
        const old_gen = self.gen[slot];
        if (self.done_flags[slot] == 0) {
            self.activeRemove(slot);
            self.derived_active_count -= 1;
        }
        self.byPriorityRemove(slot);

        const pos = self.slot_order_pos[slot];
        std.debug.assert(pos < self.count);
        const new_count = self.count - 1;
        if (pos < new_count) {
            std.mem.copyForwards(u16, self.order[pos..new_count], self.order[pos + 1 .. self.count]);
            var i: u16 = pos;
            while (i < new_count) : (i += 1) self.slot_order_pos[self.order[i]] = i;
        }
        self.order[new_count] = NONE_SLOT;
        self.slot_order_pos[slot] = NONE_SLOT;
        self.count = new_count;

        if (self.selected) |sel| {
            if (sel.slot == slot and sel.gen == old_gen) {
                self.selected = null;
                self.dirty_mask |= Dirty.SELECTED;
            }
        }
        self.slot_alive[slot] = 0;
        self.gen[slot] = nextGen(old_gen);
    }

    fn lruRemove(self: *TableSlab, slot: u16) void {
        const prev = self.lru_prev[slot];
        const next = self.lru_next[slot];
        if (prev != NONE_SLOT) self.lru_next[prev] = next else self.lru_head = next;
        if (next != NONE_SLOT) self.lru_prev[next] = prev else self.lru_tail = prev;
        self.lru_prev[slot] = NONE_SLOT;
        self.lru_next[slot] = NONE_SLOT;
    }

    fn lruPushFront(self: *TableSlab, slot: u16) void {
        self.lru_prev[slot] = NONE_SLOT;
        self.lru_next[slot] = self.lru_head;
        if (self.lru_head != NONE_SLOT) self.lru_prev[self.lru_head] = slot else self.lru_tail = slot;
        self.lru_head = slot;
    }

    fn activePos(self: *const TableSlab, slot: u16) usize {
        var lo: usize = 0;
        var hi: usize = self.active_len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.active_idx[mid] < slot) lo = mid + 1 else hi = mid;
        }
        return lo;
    }

    fn activeInsert(self: *TableSlab, slot: u16) void {
        const lo = self.activePos(slot);
        const len: usize = self.active_len;
        if (lo < len) std.mem.copyBackwards(u16, self.active_idx[lo + 1 .. len + 1], self.active_idx[lo..len]);
        self.active_idx[lo] = slot;
        self.active_len += 1;
    }

    fn activeRemove(self: *TableSlab, slot: u16) void {
        const lo = self.activePos(slot);
        std.debug.assert(lo < self.active_len and self.active_idx[lo] == slot);
        const new_len: usize = self.active_len - 1;
        if (lo < new_len) std.mem.copyForwards(u16, self.active_idx[lo..new_len], self.active_idx[lo + 1 .. self.active_len]);
        self.active_idx[new_len] = NONE_SLOT;
        self.active_len = @intCast(new_len);
    }

    fn byPriorityPos(self: *const TableSlab, slot: u16) usize {
        var lo: usize = 0;
        var hi: usize = self.by_priority_len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            if (self.byPriorityLess(self.by_priority_idx[mid], slot)) lo = mid + 1 else hi = mid;
        }
        return lo;
    }

    fn byPriorityInsert(self: *TableSlab, slot: u16) void {
        const lo = self.byPriorityPos(slot);
        const len: usize = self.by_priority_len;
        if (lo < len) std.mem.copyBackwards(u16, self.by_priority_idx[lo + 1 .. len + 1], self.by_priority_idx[lo..len]);
        self.by_priority_idx[lo] = slot;
        self.by_priority_len += 1;
    }

    fn byPriorityRemove(self: *TableSlab, slot: u16) void {
        const lo = self.byPriorityPos(slot);
        std.debug.assert(lo < self.by_priority_len and self.by_priority_idx[lo] == slot);
        const new_len: usize = self.by_priority_len - 1;
        if (lo < new_len) std.mem.copyForwards(u16, self.by_priority_idx[lo..new_len], self.by_priority_idx[lo + 1 .. self.by_priority_len]);
        self.by_priority_idx[new_len] = NONE_SLOT;
        self.by_priority_len = @intCast(new_len);
    }
};
