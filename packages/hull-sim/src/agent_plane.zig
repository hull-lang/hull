//! Built-In Agent Control Plane (`uiCommit`, optimistic `expected_rev`, `dry_run`).
//! Pure Layer 1 module wiring `sim_types` and `agent_json`.

const std = @import("std");
const types = @import("sim_types.zig");
pub const agent_json = @import("agent_json.zig");

const Handle = types.Handle;
const TableSlab = types.TableSlab;
const Dirty = types.Dirty;

pub const CommitResult = agent_json.CommitResult;
pub const uiIndexJson = agent_json.uiIndexJson;
pub const uiIndexJsonWithRev = agent_json.uiIndexJsonWithRev;
pub const uiQueryJson = agent_json.uiQueryJson;
pub const commitResultJson = agent_json.commitResultJson;

pub const CommitOp = union(enum) {
    insert: struct {
        priority: u8 = 0,
        value: i32 = 0,
    },
    delete: Handle,
    touch: Handle,
    toggle_done: Handle,
    swap_rows: struct {
        a: u16,
        b: u16,
    },
    select_row: Handle,
};

fn failResult(slab: *const TableSlab, code: []const u8, dry_run: bool) CommitResult {
    return .{
        .ok = false,
        .code = code,
        .dry_run = dry_run,
        .state_rev = slab.state_rev,
        .dirty_mask = slab.dirty_mask,
    };
}

fn okResult(slab: *const TableSlab, handle: ?Handle) CommitResult {
    return .{
        .ok = true,
        .code = "OK",
        .dry_run = false,
        .state_rev = slab.state_rev,
        .dirty_mask = slab.dirty_mask,
        .handle = handle,
    };
}

/// Validates `expected_rev == slab.state_rev` (rejects with `E_STALE_REV` on mismatch),
/// supports `dry_run: true` without mutating `slab`, or commits atomically.
pub fn uiCommit(slab: *TableSlab, op: CommitOp, expected_rev: u32, dry_run: bool) CommitResult {
    if (expected_rev != slab.state_rev) return failResult(slab, "E_STALE_REV", dry_run);
    if (dry_run) return dryRunCheck(slab, op);

    return switch (op) {
        .insert => |args| if (slab.insert(args.priority, args.value)) |h|
            okResult(slab, h)
        else
            failResult(slab, "E_TABLE_FULL", false),
        .delete => |h| if (slab.delete(h)) okResult(slab, null) else failResult(slab, "E_STALE_HANDLE", false),
        .touch => |h| if (slab.touch(h)) okResult(slab, null) else failResult(slab, "E_STALE_HANDLE", false),
        .toggle_done => |h| if (slab.toggleDone(h)) okResult(slab, null) else failResult(slab, "E_STALE_HANDLE", false),
        .swap_rows => |args| if (slab.swapRows(args.a, args.b)) okResult(slab, null) else failResult(slab, "E_OUT_OF_BOUNDS", false),
        .select_row => |h| if (slab.selectRow(h)) okResult(slab, null) else failResult(slab, "E_STALE_HANDLE", false),
    };
}

fn dryRunCheck(slab: *const TableSlab, op: CommitOp) CommitResult {
    switch (op) {
        .insert => {
            if ((slab.policy == .reject or slab.policy == .drop_newest) and slab.count == slab.cap) {
                return failResult(slab, "E_TABLE_FULL", true);
            }
            var predicted = slab.dirty_mask | Dirty.ROWS | Dirty.ORDER | Dirty.DONE_FLAGS | Dirty.PRIORITY | Dirty.VALUE | Dirty.ACTIVE_IDX | Dirty.BY_PRIORITY_IDX;
            if (slab.policy == .lru) predicted |= Dirty.LRU;
            if (slab.selected) |sel| {
                const victim: ?u16 = switch (slab.policy) {
                    .ring => blk: {
                        const s: u16 = @intCast(slab.ring_head & (@as(u32, slab.cap) - 1));
                        break :blk if (slab.slot_alive[s] == 1) s else null;
                    },
                    .lru => if (slab.count == slab.cap) slab.lru_tail else null,
                    .reject, .drop_newest => null,
                };
                if (victim) |v| {
                    if (sel.slot == v and sel.gen == slab.gen[v]) predicted |= Dirty.SELECTED;
                }
            }
            return .{ .ok = true, .dry_run = true, .state_rev = slab.state_rev +% 1, .dirty_mask = predicted };
        },
        .delete => |h| {
            if (!slab.alive(h)) return failResult(slab, "E_STALE_HANDLE", true);
            var predicted = slab.dirty_mask | Dirty.ROWS | Dirty.ORDER | Dirty.ACTIVE_IDX | Dirty.BY_PRIORITY_IDX;
            if (slab.policy == .lru) predicted |= Dirty.LRU;
            if (slab.selected) |sel| {
                if (Handle.eql(sel, h)) predicted |= Dirty.SELECTED;
            }
            return .{ .ok = true, .dry_run = true, .state_rev = slab.state_rev +% 1, .dirty_mask = predicted };
        },
        .touch => |h| {
            if (!slab.alive(h)) return failResult(slab, "E_STALE_HANDLE", true);
            var predicted = slab.dirty_mask;
            if (slab.policy == .lru) predicted |= Dirty.LRU;
            return .{ .ok = true, .dry_run = true, .state_rev = slab.state_rev +% 1, .dirty_mask = predicted };
        },
        .toggle_done => |h| {
            if (!slab.alive(h)) return failResult(slab, "E_STALE_HANDLE", true);
            return .{ .ok = true, .dry_run = true, .state_rev = slab.state_rev +% 1, .dirty_mask = slab.dirty_mask | Dirty.DONE_FLAGS | Dirty.ACTIVE_IDX };
        },
        .swap_rows => |args| {
            if (args.a >= slab.count or args.b >= slab.count) return failResult(slab, "E_OUT_OF_BOUNDS", true);
            return .{ .ok = true, .dry_run = true, .state_rev = slab.state_rev +% 1, .dirty_mask = slab.dirty_mask | Dirty.ORDER };
        },
        .select_row => |h| {
            if (!slab.alive(h)) return failResult(slab, "E_STALE_HANDLE", true);
            return .{ .ok = true, .dry_run = true, .state_rev = slab.state_rev +% 1, .dirty_mask = slab.dirty_mask | Dirty.SELECTED };
        },
    }
}

test "uiQueryJson and uiCommit enforce expected_rev, dry_run, and atomic commits" {
    const gpa = std.testing.allocator;
    var slab = try TableSlab.init(gpa, 4, .reject);
    defer slab.deinit(gpa);

    const stale = uiCommit(&slab, .{ .insert = .{ .priority = 1, .value = 10 } }, 99, false);
    try std.testing.expect(!stale.ok);
    try std.testing.expectEqualStrings("E_STALE_REV", stale.code);
    try std.testing.expectEqual(@as(u32, 0), slab.state_rev);

    const dry = uiCommit(&slab, .{ .insert = .{ .priority = 1, .value = 10 } }, 0, true);
    try std.testing.expect(dry.ok and dry.dry_run);
    try std.testing.expectEqual(@as(u32, 1), dry.state_rev);
    try std.testing.expectEqual(@as(u32, 0), slab.state_rev);
    try std.testing.expectEqual(@as(u16, 0), slab.count);

    const c1 = uiCommit(&slab, .{ .insert = .{ .priority = 2, .value = 42 } }, 0, false);
    try std.testing.expect(c1.ok);
    const h0 = c1.handle.?;

    const c2 = uiCommit(&slab, .{ .select_row = h0 }, 1, false);
    try std.testing.expect(c2.ok);
    const c3 = uiCommit(&slab, .{ .toggle_done = h0 }, 2, false);
    try std.testing.expect(c3.ok);

    const qjson = try uiQueryJson(gpa, &slab);
    defer gpa.free(qjson);
    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, qjson, .{});
    defer parsed.deinit();
    const q = parsed.value.object;
    try std.testing.expectEqual(@as(i64, 3), q.get("state_rev").?.integer);
    try std.testing.expectEqual(@as(i64, 1), q.get("count").?.integer);
    try std.testing.expectEqual(@as(i64, 0), q.get("active_count").?.integer);
    try std.testing.expectEqual(@as(i64, h0.slot), q.get("selected").?.object.get("slot").?.integer);

    const cjson = try commitResultJson(gpa, c1);
    defer gpa.free(cjson);
    var parsed_c = try std.json.parseFromSlice(std.json.Value, gpa, cjson, .{});
    defer parsed_c.deinit();
    try std.testing.expect(parsed_c.value.object.get("ok").?.bool);
}
