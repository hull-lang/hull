//! Global contiguous `InternPool` (`u32` `InternId` handles).
//! Deduplicates identifiers, types, and literals into one flat byte buffer so
//! equality is a single `u32 == u32` instruction with zero per-string heap allocs.

const std = @import("std");

pub const InternId = enum(u32) {
    empty = 0,
    _,
};

pub const InternPool = struct {
    bytes: std.ArrayList(u8) = .empty,
    offsets: std.ArrayList(u32) = .empty,
    lens: std.ArrayList(u32) = .empty,
    // Open-addressed table storing (InternId + 1); 0 = empty slot.
    slots: []u32 = &.{},
    max_probe: u32 = 0,

    pub fn init(gpa: std.mem.Allocator) !InternPool {
        var pool: InternPool = .{};
        errdefer pool.deinit(gpa);
        try pool.bytes.ensureTotalCapacity(gpa, 2048);
        try pool.offsets.ensureTotalCapacity(gpa, 256);
        try pool.lens.ensureTotalCapacity(gpa, 256);
        try pool.offsets.append(gpa, 0);
        try pool.lens.append(gpa, 0);
        pool.slots = try gpa.alloc(u32, 256);
        @memset(pool.slots, 0);
        return pool;
    }

    pub fn deinit(self: *InternPool, gpa: std.mem.Allocator) void {
        self.bytes.deinit(gpa);
        self.offsets.deinit(gpa);
        self.lens.deinit(gpa);
        if (self.slots.len > 0) gpa.free(self.slots);
    }

    pub fn count(self: *const InternPool) usize {
        return self.offsets.items.len;
    }

    pub fn slice(self: *const InternPool, id: InternId) []const u8 {
        const idx = @intFromEnum(id);
        if (idx >= self.offsets.items.len) return "";
        const off = self.offsets.items[idx];
        const len = self.lens.items[idx];
        return self.bytes.items[off .. off + len];
    }

    pub fn intern(self: *InternPool, gpa: std.mem.Allocator, text: []const u8) !InternId {
        if (text.len == 0) return .empty;
        if ((self.offsets.items.len + 1) * 10 >= self.slots.len * 6) {
            try self.grow(gpa);
        }

        const mask = self.slots.len - 1;
        var slot = @as(usize, @truncate(hashBytes(text))) & mask;
        var probe: u32 = 0;
        while (true) : (probe += 1) {
            const entry = self.slots[slot];
            if (entry == 0) {
                const new_id: u32 = @intCast(self.offsets.items.len);
                const off: u32 = @intCast(self.bytes.items.len);
                try self.bytes.appendSlice(gpa, text);
                try self.offsets.append(gpa, off);
                try self.lens.append(gpa, @intCast(text.len));
                self.slots[slot] = new_id + 1;
                if (probe > self.max_probe) self.max_probe = probe;
                return @enumFromInt(new_id);
            }
            const existing_id: InternId = @enumFromInt(entry - 1);
            if (std.mem.eql(u8, self.slice(existing_id), text)) {
                if (probe > self.max_probe) self.max_probe = probe;
                return existing_id;
            }
            slot = (slot + 1) & mask;
        }
    }

    fn grow(self: *InternPool, gpa: std.mem.Allocator) !void {
        const new_cap = if (self.slots.len == 0) 256 else self.slots.len * 2;
        const new_slots = try gpa.alloc(u32, new_cap);
        @memset(new_slots, 0);
        const mask = new_cap - 1;

        var id: u32 = 1;
        while (id < self.offsets.items.len) : (id += 1) {
            const text = self.slice(@enumFromInt(id));
            var slot = @as(usize, @truncate(hashBytes(text))) & mask;
            while (new_slots[slot] != 0) {
                slot = (slot + 1) & mask;
            }
            new_slots[slot] = id + 1;
        }
        if (self.slots.len > 0) gpa.free(self.slots);
        self.slots = new_slots;
    }

    fn hashBytes(bytes: []const u8) u64 {
        // FNV-1a 64-bit with avalanche finalizer (fast, zero-dep, great distribution).
        var h: u64 = 0xcbf29ce484222325;
        for (bytes) |b| {
            h ^= b;
            h *%= 0x100000001b3;
        }
        h ^= h >> 33;
        h *%= 0xff51afd7ed558ccd;
        h ^= h >> 33;
        return h;
    }
};

test "InternPool deduplicates strings to stable u32 IDs" {
    const gpa = std.testing.allocator;
    var pool = try InternPool.init(gpa);
    defer pool.deinit(gpa);

    const a = try pool.intern(gpa, "Tasks");
    const b = try pool.intern(gpa, "Counter");
    const a2 = try pool.intern(gpa, "Tasks");

    try std.testing.expectEqual(a, a2);
    try std.testing.expect(a != b);
    try std.testing.expectEqualStrings("Tasks", pool.slice(a));
    try std.testing.expectEqualStrings("Counter", pool.slice(b));
}
