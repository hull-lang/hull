//! Oracle 1: Fast SoA Action Executor & Inline `test "..."` Runner.
//! Pure Layer 1 simulator wiring `sim_types`, `sim_eval`, and `table_slab`.
//! Re-exports core slab types for downstream callers (`hull-cli`, `ref_eval`, `agent_plane`).

const std = @import("std");
const syntax = @import("hull_syntax");
const lexer = syntax.lexer;

pub const sim_types = @import("sim_types.zig");
pub const sim_eval = @import("sim_eval.zig");

pub const OverflowPolicy = sim_types.OverflowPolicy;
pub const NONE_SLOT = sim_types.NONE_SLOT;
pub const Handle = sim_types.Handle;
pub const Dirty = sim_types.Dirty;
pub const SlabError = sim_types.SlabError;
pub const nextGen = sim_types.nextGen;
pub const TableSlab = sim_types.TableSlab;
pub const TestRunReport = sim_types.TestRunReport;
pub const SimReport = sim_types.SimReport;
pub const SoaState = sim_types.SoaState;
const Value = sim_types.Value;

/// Pure zero-I/O inline test runner executing all `test "..."` declarations in `unit`.
pub fn runInlineTests(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
) !TestRunReport {
    var report: TestRunReport = .{};
    const kinds = unit.parse.decls.items(.kind);
    const body_starts = unit.parse.decls.items(.body_start_tok);
    const end_toks = unit.parse.decls.items(.end_tok);

    for (kinds, 0..) |k, idx| {
        if (k != .test_block) continue;

        var state: SoaState = .{
            .gpa = gpa,
            .source = source,
            .unit = unit,
        };
        defer state.deinit();

        try execBlock(&state, body_starts[idx] + 1, end_toks[idx] - 1);
        if (state.assertion_failed) {
            report.failed += 1;
            if (report.first_fail_line == 0) {
                report.first_fail_line = state.fail_line;
                report.fail_lhs = state.fail_lhs;
                report.fail_rhs = state.fail_rhs;
            }
        } else {
            report.passed += 1;
        }
    }
    return report;
}

pub fn execBlock(state: *SoaState, start_tok: usize, end_tok: usize) anyerror!void {
    const tags = state.unit.tokens.items(.tag);
    var i = start_tok;
    while (i < end_tok and !state.assertion_failed) {
        i = sim_types.skipComments(tags, i, end_tok);
        if (i >= end_tok) break;

        switch (tags[i]) {
            .kw_let => i = try execLet(state, i, end_tok),
            .kw_dispatch => i = try execDispatch(state, i, end_tok),
            .kw_assert => i = try execAssert(state, i, end_tok),
            .kw_each => i = try execEach(state, i, end_tok),
            .kw_emit, .kw_return => i = sim_types.skipToNextLine(state.source, &state.unit.tokens, i, end_tok),
            .ident => i = try execIdentStmt(state, i, end_tok),
            else => i += 1,
        }
    }
}

fn execLet(state: *SoaState, start: usize, end_tok: usize) !usize {
    const tags = state.unit.tokens.items(.tag);
    var i = sim_types.skipComments(tags, start + 1, end_tok);
    if (i >= end_tok) return end_tok;
    const var_name = state.tokSlice(i);
    i = sim_types.skipComments(tags, i + 1, end_tok);
    if (i >= end_tok or tags[i] != .eq) return sim_types.skipToNextLine(state.source, &state.unit.tokens, i, end_tok);
    i = sim_types.skipComments(tags, i + 1, end_tok);
    const eval_res = try sim_eval.evalExpr(state, i, end_tok);
    try state.setVar(var_name, eval_res.val);
    return eval_res.next_tok;
}

fn execDispatch(state: *SoaState, start: usize, end_tok: usize) !usize {
    const tags = state.unit.tokens.items(.tag);
    var i = sim_types.skipComments(tags, start + 1, end_tok);
    if (i >= end_tok) return end_tok;
    const action_name = state.tokSlice(i);
    i = sim_types.skipComments(tags, i + 1, end_tok);

    var args: std.ArrayList(Value) = .empty;
    defer args.deinit(state.gpa);

    if (i < end_tok and tags[i] == .l_paren) {
        i = sim_types.skipComments(tags, i + 1, end_tok);
        while (i < end_tok and tags[i] != .r_paren) {
            const arg = try sim_eval.evalExpr(state, i, end_tok);
            try args.append(state.gpa, arg.val);
            i = sim_types.skipComments(tags, arg.next_tok, end_tok);
            if (i < end_tok and tags[i] == .comma) i = sim_types.skipComments(tags, i + 1, end_tok);
        }
        if (i < end_tok and tags[i] == .r_paren) i += 1;
    }

    try invokeAction(state, action_name, args.items);
    return i;
}

fn execAssert(state: *SoaState, start: usize, end_tok: usize) !usize {
    const tags = state.unit.tokens.items(.tag);
    const i = sim_types.skipComments(tags, start + 1, end_tok);
    const res = try sim_eval.evalExpr(state, i, end_tok);
    const ok = switch (res.val) {
        .boolean => |b| b,
        else => false,
    };
    if (!ok) {
        state.assertion_failed = true;
        if (state.fail_line == 0) {
            state.fail_line = lexer.lineCol(state.source, state.unit.tokens.items(.start)[start]).line;
        }
    }
    return res.next_tok;
}

fn execEach(state: *SoaState, start: usize, end_tok: usize) !usize {
    const tags = state.unit.tokens.items(.tag);
    var i = sim_types.skipComments(tags, start + 1, end_tok);
    if (i >= end_tok) return end_tok;
    const loop_var = state.tokSlice(i);
    i = sim_types.skipComments(tags, i + 1, end_tok);
    if (i < end_tok and tags[i] == .kw_in) i = sim_types.skipComments(tags, i + 1, end_tok);

    const lo_res = try sim_eval.evalPrimary(state, i, end_tok);
    i = sim_types.skipComments(tags, lo_res.next_tok, end_tok);
    var hi_val: i64 = 0;
    if (i < end_tok and tags[i] == .dot_dot) {
        i = sim_types.skipComments(tags, i + 1, end_tok);
        const hi_res = try sim_eval.evalPrimary(state, i, end_tok);
        hi_val = if (hi_res.val == .int) hi_res.val.int else 0;
        i = sim_types.skipComments(tags, hi_res.next_tok, end_tok);
    }
    const lo_val: i64 = if (lo_res.val == .int) lo_res.val.int else 0;

    if (i >= end_tok or tags[i] != .l_brace) return i;
    const body_start = i + 1;
    const body_end_excl = sim_types.findMatchingBrace(tags, i, end_tok) orelse return end_tok;

    var iter: i64 = lo_val;
    while (iter < hi_val and !state.assertion_failed) : (iter += 1) {
        try state.setVar(loop_var, .{ .int = iter });
        try execBlock(state, body_start, body_end_excl);
    }
    return body_end_excl + 1;
}

fn execIdentStmt(state: *SoaState, start: usize, end_tok: usize) !usize {
    const tags = state.unit.tokens.items(.tag);
    const name = state.tokSlice(start);
    var i = sim_types.skipComments(tags, start + 1, end_tok);

    if (i < end_tok and tags[i] == .l_paren) {
        const res = try sim_eval.evalCall(state, name, i, end_tok);
        return res.next_tok;
    }

    if (i < end_tok and tags[i] == .dot) {
        i = sim_types.skipComments(tags, i + 1, end_tok);
        if (i >= end_tok) return end_tok;
        const field = state.tokSlice(i);
        i = sim_types.skipComments(tags, i + 1, end_tok);

        if (i < end_tok and tags[i] == .l_bracket) {
            return execIndexedMutation(state, name, field, i, end_tok);
        }

        if (i >= end_tok) return end_tok;
        const op = tags[i];
        if (op == .eq or op == .plus_eq or op == .minus_eq) {
            i = sim_types.skipComments(tags, i + 1, end_tok);
            const rhs = try sim_eval.evalExpr(state, i, end_tok);
            try applyFieldMutation(state, name, field, op, rhs.val);
            return rhs.next_tok;
        }
    }
    return sim_types.skipToNextLine(state.source, &state.unit.tokens, start, end_tok);
}

fn execIndexedMutation(state: *SoaState, name: []const u8, field: []const u8, l_br: usize, end_tok: usize) !usize {
    const tags = state.unit.tokens.items(.tag);
    var i = sim_types.skipComments(tags, l_br + 1, end_tok);
    const idx_res = try sim_eval.evalExpr(state, i, end_tok);
    i = sim_types.skipComments(tags, idx_res.next_tok, end_tok);
    if (i < end_tok and tags[i] == .r_bracket) i = sim_types.skipComments(tags, i + 1, end_tok);
    if (i >= end_tok) return end_tok;
    const op = tags[i];
    i = sim_types.skipComments(tags, i + 1, end_tok);
    const rhs = try sim_eval.evalExpr(state, i, end_tok);

    if (state.getVar(name)) |target_val| {
        if (target_val == .slab_idx) {
            const slab = &state.slabs.items[target_val.slab_idx];
            const idx_u16: u16 = switch (idx_res.val) {
                .int => |v| if (v >= 0 and v < NONE_SLOT) @intCast(v) else NONE_SLOT,
                else => NONE_SLOT,
            };
            if (std.mem.eql(u8, field, "done_flags") and op == .caret_eq and idx_u16 < slab.cap) {
                _ = slab.toggleDone(.{ .slot = idx_u16, .gen = slab.gen[idx_u16] });
            } else if (std.mem.eql(u8, field, "order") and op == .eq and idx_u16 < slab.count) {
                if (rhs.val == .int and rhs.val.int >= 0 and rhs.val.int < slab.cap) {
                    const new_slot: u16 = @intCast(rhs.val.int);
                    slab.order[idx_u16] = new_slot;
                    slab.slot_order_pos[new_slot] = idx_u16;
                    slab.dirty_mask |= Dirty.ORDER;
                    slab.state_rev +%= 1;
                }
            }
        }
    }
    return rhs.next_tok;
}

fn applyFieldMutation(state: *SoaState, name: []const u8, field: []const u8, op: lexer.Tag, rhs_val: Value) !void {
    const target_val = state.getVar(name) orelse return;
    switch (target_val) {
        .scalar_idx => |sidx| {
            const s = &state.scalars.items[sidx];
            if (op == .eq) {
                try s.set(state.gpa, field, rhs_val);
            } else {
                const cur: i64 = if (s.get(field)) |cv| (if (cv == .int) cv.int else 0) else 0;
                const rv: i64 = if (rhs_val == .int) rhs_val.int else 0;
                try s.set(state.gpa, field, .{ .int = if (op == .plus_eq) cur + rv else cur - rv });
            }
        },
        .slab_idx => |slidx| {
            const slab = &state.slabs.items[slidx];
            if (std.mem.eql(u8, field, "selected") and op == .eq) {
                switch (rhs_val) {
                    .opt_none => {
                        slab.selected = null;
                        slab.dirty_mask |= Dirty.SELECTED;
                        slab.state_rev +%= 1;
                    },
                    .handle => |h| _ = slab.selectRow(h),
                    else => {},
                }
            }
        },
        else => {},
    }
}

pub fn invokeAction(state: *SoaState, action_name: []const u8, args: []const Value) !void {
    if (std.mem.eql(u8, action_name, "swap_rows") and args.len >= 3 and args[0] == .slab_idx and args[1] == .int and args[2] == .int) {
        const slab = &state.slabs.items[args[0].slab_idx];
        if (args[1].int >= 0 and args[2].int >= 0) _ = slab.swapRows(@intCast(args[1].int), @intCast(args[2].int));
        return;
    }

    const decl_idx = state.findActionDecl(action_name) orelse return;
    const name_tok = state.unit.parse.decls.items(.name_tok)[decl_idx];
    const body_start = state.unit.parse.decls.items(.body_start_tok)[decl_idx];
    const end_tok = state.unit.parse.decls.items(.end_tok)[decl_idx];
    const tags = state.unit.tokens.items(.tag);

    var params: std.ArrayList([]const u8) = .empty;
    defer params.deinit(state.gpa);
    var p = sim_types.skipComments(tags, name_tok + 1, body_start);
    if (p < body_start and tags[p] == .l_paren) {
        p += 1;
        var depth: usize = 1;
        while (p < body_start and depth > 0) : (p += 1) {
            if (tags[p] == .l_paren) {
                depth += 1;
            } else if (tags[p] == .r_paren) {
                depth -= 1;
            } else if (depth == 1 and tags[p] == .ident) {
                const nxt = sim_types.skipComments(tags, p + 1, body_start);
                if (nxt < body_start and tags[nxt] == .colon) try params.append(state.gpa, state.tokSlice(p));
            }
        }
    }

    const saved_len = state.vars.items.len;
    defer state.vars.shrinkRetainingCapacity(saved_len);
    for (params.items, 0..) |pname, idx| {
        if (idx < args.len) try state.vars.append(state.gpa, .{ .name = pname, .val = args[idx] });
    }
    try execBlock(state, body_start + 1, end_tok - 1);
}

test "TableSlab basic operations, maintained indexes, and dirty flags" {
    const gpa = std.testing.allocator;
    var slab = try TableSlab.init(gpa, 4, .reject);
    defer slab.deinit(gpa);

    const h0 = slab.insert(5, 100).?;
    const h1 = slab.insert(2, 200).?;
    const h2 = slab.insert(5, 50).?;

    try std.testing.expectEqual(@as(u16, 3), slab.count);
    try std.testing.expectEqual(@as(u16, 3), slab.derived_active_count);
    try std.testing.expectEqual(h1.slot, slab.by_priority_idx[0]);
    try std.testing.expectEqual(h2.slot, slab.by_priority_idx[1]);
    try std.testing.expectEqual(h0.slot, slab.by_priority_idx[2]);

    try std.testing.expect(slab.toggleDone(h1));
    try std.testing.expectEqual(@as(u16, 2), slab.derived_active_count);
    try std.testing.expect(slab.selectRow(h0));
    try std.testing.expect(slab.swapRows(0, 2));
    try std.testing.expect(Handle.eql(h0, slab.selected.?));
    try std.testing.expect(Handle.eql(h2, slab.handleAt(0).?));
    try std.testing.expect(Handle.eql(h0, slab.handleAt(2).?));

    try std.testing.expect(slab.delete(h0));
    try std.testing.expect(!slab.alive(h0));
    try std.testing.expect(slab.selected == null);
    try std.testing.expect(!slab.delete(h0));
    slab.clearDirty();
    try std.testing.expectEqual(@as(u32, 0), slab.dirty_mask);
}

test "TableSlab ring, lru, and drop_newest eviction policies" {
    const gpa = std.testing.allocator;
    var ring = try TableSlab.init(gpa, 4, .ring);
    defer ring.deinit(gpa);
    const first = ring.insert(1, 10).?;
    for (0..4) |i| _ = ring.insert(1, @intCast(i));
    try std.testing.expect(!ring.alive(first));
    try std.testing.expectEqual(@as(u16, 4), ring.count);

    var lru = try TableSlab.init(gpa, 4, .lru);
    defer lru.deinit(gpa);
    const pinned = lru.insert(1, 10).?;
    const coldest = lru.insert(1, 20).?;
    try std.testing.expect(lru.touch(pinned));
    _ = lru.insert(1, 30);
    _ = lru.insert(1, 40);
    _ = lru.insert(1, 50);
    try std.testing.expect(lru.alive(pinned));
    try std.testing.expect(!lru.alive(coldest));

    var drop = try TableSlab.init(gpa, 2, .drop_newest);
    defer drop.deinit(gpa);
    try std.testing.expect(drop.insert(0, 1) != null);
    try std.testing.expect(drop.insert(0, 2) != null);
    try std.testing.expect(drop.insert(0, 3) == null);
}

test "runInlineTests executes Counter, Tasks, Alerts, and ThumbCache tests cleanly" {
    const gpa = std.testing.allocator;
    const counter_src =
        \\hull Counter { step: i32
        \\  value: i32 }
        \\action increment(counter: mut Counter) effects pure { counter.value += counter.step }
        \\action reset(counter: mut Counter) effects pure { counter.value = 0 }
        \\test "increment and reset" {
        \\  let counter = Counter { step: 2, value: 0 }
        \\  dispatch increment(counter)
        \\  dispatch increment(counter)
        \\  assert counter.value == 4
        \\  dispatch reset(counter)
        \\  assert counter.value == 0
        \\}
        \\test "failing assert" {
        \\  let counter = Counter { step: 1, value: 0 }
        \\  dispatch increment(counter)
        \\  assert counter.value == 99
        \\}
    ;
    var unit1 = try syntax.parseUnit(gpa, counter_src);
    defer unit1.deinit(gpa);
    const r1 = try runInlineTests(gpa, counter_src, &unit1);
    try std.testing.expectEqual(@as(u32, 1), r1.passed);
    try std.testing.expectEqual(@as(u32, 1), r1.failed);

    const tasks_src =
        \\hull Tasks[1024] { selected: ?Handle(Tasks)
        \\  done_flags: [1024]u8 }
        \\action select_row(tasks: mut Tasks, row: Handle(Tasks)) effects pure { tasks.selected = some(row) }
        \\action swap_rows(tasks: mut Tasks, a: u16, b: u16) effects pure {
        \\  let tmp = tasks.order[a]
        \\  tasks.order[a] = tasks.order[b]
        \\  tasks.order[b] = tmp
        \\}
        \\test "swap preserves identity" {
        \\  let tasks = seed_tasks(2)
        \\  let h0 = handle_at(tasks, 0)
        \\  let h1 = handle_at(tasks, 1)
        \\  dispatch select_row(tasks, h0)
        \\  dispatch swap_rows(tasks, 0, 1)
        \\  assert tasks.selected == some(h0)
        \\  assert handle_at(tasks, 1) == h0
        \\  assert handle_at(tasks, 0) == h1
        \\}
    ;
    var unit2 = try syntax.parseUnit(gpa, tasks_src);
    defer unit2.deinit(gpa);
    const r2 = try runInlineTests(gpa, tasks_src, &unit2);
    try std.testing.expectEqual(@as(u32, 1), r2.passed);
    try std.testing.expectEqual(@as(u32, 0), r2.failed);

    const telemetry_src =
        \\hull Alerts[1024, ring] { code: [1024]u16 }
        \\hull ThumbCache[256, lru] { bytes_len: [256]u32 }
        \\action touch_thumb(cache: mut ThumbCache, entry: Handle(ThumbCache)) effects pure { touch(cache, entry) }
        \\test "ring eviction" {
        \\  let alerts = Alerts {}
        \\  let first = insert(alerts)
        \\  assert alive(alerts, first)
        \\  each _ in 0..1024 { let _ = insert(alerts) }
        \\  assert not alive(alerts, first)
        \\}
        \\test "lru cache" {
        \\  let cache = ThumbCache {}
        \\  let pinned = insert(cache)
        \\  let coldest = insert(cache)
        \\  dispatch touch_thumb(cache, pinned)
        \\  each _ in 0..255 { let _ = insert(cache) }
        \\  assert alive(cache, pinned)
        \\  assert not alive(cache, coldest)
        \\}
    ;
    var unit3 = try syntax.parseUnit(gpa, telemetry_src);
    defer unit3.deinit(gpa);
    const r3 = try runInlineTests(gpa, telemetry_src, &unit3);
    try std.testing.expectEqual(@as(u32, 2), r3.passed);
    try std.testing.expectEqual(@as(u32, 0), r3.failed);
}
