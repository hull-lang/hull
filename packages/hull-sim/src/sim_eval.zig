//! Precedence-Climbing Expression Evaluator for `SoaState`.
//! Pure Layer 1 module importing ONLY `std`, `slab_syntax`, and `sim_types`.
//!
//! CRITICAL: Preserves `noinline` on all recursive expression boundaries to avoid
//! the Zig 0.16 ARM64 `ReleaseSafe`/`ReleaseFast` LLVM pass-through error-return
//! miscompilation over `union(enum)` payloads.

const std = @import("std");
const lexer = @import("hull_syntax").lexer;
const types = @import("sim_types.zig");

const SoaState = types.SoaState;
const Value = types.Value;
const EvalRes = types.EvalRes;
const ScalarSlab = types.ScalarSlab;
const SlabSpec = types.SlabSpec;

pub noinline fn evalExpr(state: *SoaState, start: usize, end_tok: usize) anyerror!EvalRes {
    return evalPrec(state, start, end_tok, 0);
}

/// Unified precedence-climbing evaluator (flat loop with `noinline` boundary).
/// Levels: 0 = `or`, 1 = `and`, 2 = comparisons, 3 = `+`/`-`.
pub noinline fn evalPrec(state: *SoaState, start: usize, end_tok: usize, min_prec: u8) anyerror!EvalRes {
    const tags = state.unit.tokens.items(.tag);
    var cur = try evalUnary(state, start, end_tok);

    while (true) {
        const nxt = types.skipComments(tags, cur.next_tok, end_tok);
        if (nxt >= end_tok) break;
        const op = tags[nxt];
        const prec: u8 = switch (op) {
            .kw_or => 0,
            .kw_and => 1,
            .eq_eq, .bang_eq, .lt, .lt_eq, .gt, .gt_eq => 2,
            .plus, .minus => 3,
            else => break,
        };
        if (prec < min_prec) break;
        if ((op == .plus or op == .minus) and nxt > 0 and lexer.hasNewlineBetween(state.source, &state.unit.tokens, nxt - 1, nxt)) break;

        const rhs = try evalPrec(state, types.skipComments(tags, nxt + 1, end_tok), end_tok, prec + 1);
        switch (op) {
            .kw_or => {
                const lb = cur.val == .boolean and cur.val.boolean;
                const rb = rhs.val == .boolean and rhs.val.boolean;
                cur = .{ .val = .{ .boolean = lb or rb }, .next_tok = rhs.next_tok };
            },
            .kw_and => {
                const lb = cur.val == .boolean and cur.val.boolean;
                const rb = rhs.val == .boolean and rhs.val.boolean;
                cur = .{ .val = .{ .boolean = lb and rb }, .next_tok = rhs.next_tok };
            },
            .eq_eq, .bang_eq, .lt, .lt_eq, .gt, .gt_eq => {
                const res: bool = switch (op) {
                    .eq_eq => Value.eql(cur.val, rhs.val),
                    .bang_eq => !Value.eql(cur.val, rhs.val),
                    .lt => (cur.val == .int and rhs.val == .int and cur.val.int < rhs.val.int),
                    .lt_eq => (cur.val == .int and rhs.val == .int and cur.val.int <= rhs.val.int),
                    .gt => (cur.val == .int and rhs.val == .int and cur.val.int > rhs.val.int),
                    .gt_eq => (cur.val == .int and rhs.val == .int and cur.val.int >= rhs.val.int),
                    else => false,
                };
                if (!res) {
                    state.fail_lhs = if (cur.val == .int) cur.val.int else -9999;
                    state.fail_rhs = if (rhs.val == .int) rhs.val.int else -9999;
                }
                cur = .{ .val = .{ .boolean = res }, .next_tok = rhs.next_tok };
            },
            .plus, .minus => {
                if (cur.val == .int and rhs.val == .int) {
                    cur = .{
                        .val = .{ .int = if (op == .plus) cur.val.int + rhs.val.int else cur.val.int - rhs.val.int },
                        .next_tok = rhs.next_tok,
                    };
                } else {
                    cur.next_tok = rhs.next_tok;
                    break;
                }
            },
            else => break,
        }
    }
    return cur;
}

pub noinline fn evalUnary(state: *SoaState, start: usize, end_tok: usize) anyerror!EvalRes {
    const tags = state.unit.tokens.items(.tag);
    const i = types.skipComments(tags, start, end_tok);
    if (i >= end_tok) return .{ .val = .unit, .next_tok = end_tok };
    if (tags[i] == .kw_not) {
        const inner = try evalUnary(state, i + 1, end_tok);
        const b = inner.val == .boolean and inner.val.boolean;
        return .{ .val = .{ .boolean = !b }, .next_tok = inner.next_tok };
    }
    if (tags[i] == .minus) {
        const inner = try evalUnary(state, i + 1, end_tok);
        const v = if (inner.val == .int) -inner.val.int else 0;
        return .{ .val = .{ .int = v }, .next_tok = inner.next_tok };
    }
    return evalPrimary(state, i, end_tok);
}

pub noinline fn evalPrimary(state: *SoaState, start: usize, end_tok: usize) anyerror!EvalRes {
    const tags = state.unit.tokens.items(.tag);
    var i = types.skipComments(tags, start, end_tok);
    if (i >= end_tok) return .{ .val = .unit, .next_tok = end_tok };

    switch (tags[i]) {
        .number => {
            const n = types.parseSignedStripUnderscore(state.tokSlice(i)) orelse 0;
            return .{ .val = .{ .int = n }, .next_tok = i + 1 };
        },
        .kw_true => return .{ .val = .{ .boolean = true }, .next_tok = i + 1 },
        .kw_false => return .{ .val = .{ .boolean = false }, .next_tok = i + 1 },
        .kw_none => return .{ .val = .{ .opt_none = {} }, .next_tok = i + 1 },
        .l_paren => {
            const inner = try evalExpr(state, i + 1, end_tok);
            var nxt = types.skipComments(tags, inner.next_tok, end_tok);
            if (nxt < end_tok and tags[nxt] == .r_paren) nxt += 1;
            return .{ .val = inner.val, .next_tok = nxt };
        },
        .ident => {
            const name = state.tokSlice(i);
            const nxt = types.skipComments(tags, i + 1, end_tok);

            if (nxt < end_tok and tags[nxt] == .l_brace) {
                return evalStructLiteral(state, name, nxt, end_tok);
            }
            if (nxt < end_tok and tags[nxt] == .l_paren) {
                return evalCall(state, name, nxt, end_tok);
            }

            var cur = state.getVar(name) orelse Value{ .unit = {} };
            i += 1;
            while (true) {
                const p = types.skipComments(tags, i, end_tok);
                if (p >= end_tok or tags[p] != .dot) break;
                const f_tok = types.skipComments(tags, p + 1, end_tok);
                if (f_tok >= end_tok) break;
                const field = state.tokSlice(f_tok);
                i = f_tok + 1;

                const maybe_br = types.skipComments(tags, i, end_tok);
                if (maybe_br < end_tok and tags[maybe_br] == .l_bracket) {
                    const idx_res = try evalExpr(state, maybe_br + 1, end_tok);
                    var after_br = types.skipComments(tags, idx_res.next_tok, end_tok);
                    if (after_br < end_tok and tags[after_br] == .r_bracket) after_br += 1;
                    i = after_br;
                    cur = readIndexedColumn(state, cur, field, idx_res.val);
                    continue;
                }
                cur = readField(state, cur, field);
            }
            return .{ .val = cur, .next_tok = i };
        },
        else => return .{ .val = .unit, .next_tok = i + 1 },
    }
}

fn evalStructLiteral(state: *SoaState, name: []const u8, l_brace: usize, end_tok: usize) anyerror!EvalRes {
    const tags = state.unit.tokens.items(.tag);
    const close = types.findMatchingBrace(tags, l_brace, end_tok) orelse end_tok;
    if (state.findSlabDecl(name)) |info| {
        if (info.cap > 1 or info.policy != .reject) {
            const slab_val = try state.createSlab(info.cap, info.policy);
            return .{ .val = slab_val, .next_tok = @min(close + 1, end_tok) };
        }
    }
    var sb: ScalarSlab = .{ .type_name = name };
    errdefer sb.deinit(state.gpa);
    var f = types.skipComments(tags, l_brace + 1, close);
    while (f < close) {
        if (tags[f] == .ident) {
            const fname = state.tokSlice(f);
            f = types.skipComments(tags, f + 1, close);
            if (f < close and tags[f] == .colon) {
                f = types.skipComments(tags, f + 1, close);
                const fval = try evalExpr(state, f, close);
                try sb.set(state.gpa, fname, fval.val);
                f = types.skipComments(tags, fval.next_tok, close);
                if (f < close and tags[f] == .comma) f = types.skipComments(tags, f + 1, close);
                continue;
            }
        }
        f += 1;
    }
    try state.scalars.append(state.gpa, sb);
    return .{ .val = .{ .scalar_idx = state.scalars.items.len - 1 }, .next_tok = @min(close + 1, end_tok) };
}

fn readIndexedColumn(state: *const SoaState, cur: Value, field: []const u8, idx_val: Value) Value {
    if (cur != .slab_idx or idx_val != .int or idx_val.int < 0) return cur;
    const slab = &state.slabs.items[cur.slab_idx];
    const idx_u16: u16 = @intCast(idx_val.int);
    if (std.mem.eql(u8, field, "order") and idx_u16 < slab.count) return .{ .int = slab.order[idx_u16] };
    if (std.mem.eql(u8, field, "done_flags") and idx_u16 < slab.cap) return .{ .int = slab.done_flags[idx_u16] };
    if (std.mem.eql(u8, field, "priority") and idx_u16 < slab.cap) return .{ .int = slab.priority[idx_u16] };
    if (std.mem.eql(u8, field, "value") and idx_u16 < slab.cap) return .{ .int = slab.value[idx_u16] };
    return cur;
}

fn readField(state: *const SoaState, cur: Value, field: []const u8) Value {
    return switch (cur) {
        .scalar_idx => |sidx| state.scalars.items[sidx].get(field) orelse .{ .int = 0 },
        .handle => |h| if (std.mem.eql(u8, field, "slot"))
            .{ .int = h.slot }
        else if (std.mem.eql(u8, field, "gen"))
            .{ .int = h.gen }
        else
            .unit,
        .slab_idx => |slidx| blk: {
            const slab = &state.slabs.items[slidx];
            if (std.mem.eql(u8, field, "count")) break :blk .{ .int = slab.count };
            if (std.mem.eql(u8, field, "active_count")) break :blk .{ .int = slab.derived_active_count };
            if (std.mem.eql(u8, field, "state_rev")) break :blk .{ .int = slab.state_rev };
            if (std.mem.eql(u8, field, "dirty_mask")) break :blk .{ .int = slab.dirty_mask };
            if (std.mem.eql(u8, field, "selected")) {
                break :blk if (slab.selected) |h| .{ .handle = h } else .{ .opt_none = {} };
            }
            break :blk .unit;
        },
        else => .unit,
    };
}

pub noinline fn evalCall(state: *SoaState, fn_name: []const u8, l_paren_tok: usize, end_tok: usize) anyerror!EvalRes {
    const tags = state.unit.tokens.items(.tag);
    var i = types.skipComments(tags, l_paren_tok + 1, end_tok);
    var args: std.ArrayList(Value) = .empty;
    defer args.deinit(state.gpa);

    while (i < end_tok and tags[i] != .r_paren) {
        const arg = try evalExpr(state, i, end_tok);
        try args.append(state.gpa, arg.val);
        i = types.skipComments(tags, arg.next_tok, end_tok);
        if (i < end_tok and tags[i] == .comma) i = types.skipComments(tags, i + 1, end_tok);
    }
    if (i < end_tok and tags[i] == .r_paren) i += 1;

    if (std.mem.eql(u8, fn_name, "seed_tasks")) {
        const n: usize = if (args.items.len >= 1 and args.items[0] == .int and args.items[0].int > 0) @intCast(args.items[0].int) else 0;
        const info = state.findSlabDecl("Tasks") orelse SlabSpec{ .cap = 1024, .policy = .reject };
        const slab_val = try state.createSlab(info.cap, info.policy);
        const slab = &state.slabs.items[slab_val.slab_idx];
        for (0..n) |k| _ = slab.insert(@intCast(k & 0xff), @intCast(k));
        return .{ .val = slab_val, .next_tok = i };
    }
    if (std.mem.eql(u8, fn_name, "insert")) {
        if (args.items.len >= 1 and args.items[0] == .slab_idx) {
            const slab = &state.slabs.items[args.items[0].slab_idx];
            const prio: u8 = if (args.items.len >= 2 and args.items[1] == .int) @intCast(@mod(args.items[1].int, 256)) else 0;
            const val: i32 = if (args.items.len >= 3 and args.items[2] == .int) @intCast(args.items[2].int) else 0;
            if (slab.insert(prio, val)) |h| return .{ .val = .{ .handle = h }, .next_tok = i };
            return .{ .val = .{ .opt_none = {} }, .next_tok = i };
        }
        return .{ .val = .unit, .next_tok = i };
    }
    if (std.mem.eql(u8, fn_name, "delete") or std.mem.eql(u8, fn_name, "touch") or std.mem.eql(u8, fn_name, "alive")) {
        if (args.items.len >= 2 and args.items[0] == .slab_idx) {
            const slab = &state.slabs.items[args.items[0].slab_idx];
            if (types.extractHandle(args.items[1])) |h| {
                const ok = if (std.mem.eql(u8, fn_name, "delete"))
                    slab.delete(h)
                else if (std.mem.eql(u8, fn_name, "touch"))
                    slab.touch(h)
                else
                    slab.alive(h);
                return .{ .val = .{ .boolean = ok }, .next_tok = i };
            }
        }
        return .{ .val = .{ .boolean = false }, .next_tok = i };
    }
    if (std.mem.eql(u8, fn_name, "handle_at")) {
        if (args.items.len >= 2 and args.items[0] == .slab_idx and args.items[1] == .int and args.items[1].int >= 0) {
            const slab = &state.slabs.items[args.items[0].slab_idx];
            if (slab.handleAt(@intCast(args.items[1].int))) |ok_h| return .{ .val = .{ .handle = ok_h }, .next_tok = i };
        }
        return .{ .val = .{ .opt_none = {} }, .next_tok = i };
    }
    if (std.mem.eql(u8, fn_name, "some")) {
        if (args.items.len >= 1) {
            if (types.extractHandle(args.items[0])) |h| return .{ .val = .{ .handle = h }, .next_tok = i };
        }
        return .{ .val = .{ .opt_none = {} }, .next_tok = i };
    }
    return .{ .val = .unit, .next_tok = i };
}
