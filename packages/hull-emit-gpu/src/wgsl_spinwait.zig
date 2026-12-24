//! Pure Layer 1 Static WGSL Inter-Workgroup Spin-Wait Deadlock Detector (`wgsl_spinwait.zig`).
//! Zero external dependencies (imports ONLY `std`, `wgsl_layout.zig`, `wgsl_bindings.zig`,
//! and `wgsl_spinwait_bound.zig`).
//! Detects unbounded `while`/`loop`/`for` atomic spin-waits reachable from `@compute` entry
//! points (directly or via polling helper functions), which stall or deadlock on GPUs without
//! inter-workgroup forward-progress guarantees (Apple Silicon, mobile TBDR).
//! Emits non-blocking warning `spin_wait_deadlock` (`W_WGSL_SPIN_WAIT`).

const std = @import("std");
const layout = @import("wgsl_layout.zig");
const bnd = @import("wgsl_bindings.zig");
const bound = @import("wgsl_spinwait_bound.zig");

const Token = layout.Token;
const eql = bound.eql;
const isDot = bound.isDot;

const LoopInfo = struct {
    kw: usize,
    cond_s: usize,
    cond_e: usize,
    upd_s: usize,
    upd_e: usize,
    body_l: usize,
    body_r: usize,
    flagged: bool = false,
};

fn isDirectAtomicPollCall(toks: []const Token, k: usize, end: usize) bool {
    if (k + 1 >= end or toks[k + 1].kind != .l_paren) return false;
    const name = toks[k].text;
    if (eql(name, "atomicLoad") or eql(name, "atomicCompareExchangeWeak") or eql(name, "atomicExchange")) {
        return true;
    }
    // Lock-bit / read-only RMW idioms: `atomicOr(&x, 0u|1u)` (constant bit) and
    // zero-arg `atomicAdd`/`atomicSub`/`atomicXor`/`atomicMax(&x, 0u)`.
    const is_or = eql(name, "atomicOr");
    const is_zero_rmw = eql(name, "atomicAdd") or eql(name, "atomicSub") or
        eql(name, "atomicXor") or eql(name, "atomicMax");
    if (is_or or is_zero_rmw) {
        const rp = layout.findClose(toks, k + 1, .l_paren, .r_paren) orelse return false;
        if (rp >= end) return false;
        var depth: usize = 0;
        var comma: ?usize = null;
        for (k + 2 .. rp) |j| switch (toks[j].kind) {
            .l_paren, .l_bracket => depth += 1,
            .r_paren, .r_bracket => depth -|= 1,
            .comma => if (depth == 0) { comma = j; break; },
            else => {},
        };
        const c = comma orelse return false;
        if (c + 1 >= rp) return false;
        var arg2_e = rp;
        if (arg2_e > c + 1 and toks[arg2_e - 1].kind == .comma) arg2_e -= 1;
        const lit = bound.parseIntLit(toks, c + 1, arg2_e) orelse return false;
        return if (is_or) true else lit == 0;
    }
    return false;
}

fn sliceHasAtomicPoll(
    toks: []const Token,
    start: usize,
    end: usize,
    fn_index: *const std.StringHashMapUnmanaged(usize),
    fn_polls: []const bool,
    flagged_spans: []const bound.Span,
) bool {
    if (start >= end) return false;
    var k = start;
    while (k < end) : (k += 1) {
        // Skip bodies of nested loops that were ALREADY flagged (avoid duplicate attribution),
        // while still inspecting nested BOUNDED loops so an unbounded outer wrapper is caught.
        var skipped = false;
        for (flagged_spans) |fs| {
            if (k >= fs.s and k <= fs.e) {
                k = fs.e;
                skipped = true;
                break;
            }
        }
        if (skipped) continue;

        const t = toks[k];
        if (t.kind != .ident or (k > 0 and isDot(toks[k - 1]))) continue;
        if (k + 1 >= end or toks[k + 1].kind != .l_paren) continue;
        if (isDirectAtomicPollCall(toks, k, end)) return true;
        if (fn_index.get(t.text)) |callee| if (fn_polls[callee]) return true;
    }
    return false;
}

fn checkFuncSpinWaits(
    gpa: std.mem.Allocator,
    toks: []const Token,
    f: bnd.FuncSpan,
    fn_index: *const std.StringHashMapUnmanaged(usize),
    fn_polls: []const bool,
    rep: anytype,
    addDiagFn: anytype,
) !void {
    var loops: std.ArrayList(LoopInfo) = .empty;
    defer loops.deinit(gpa);

    for (f.body_l + 1 .. f.body_r) |i| {
        const t = toks[i];
        if (t.kind != .ident or (i > 0 and isDot(toks[i - 1]))) continue;
        if (eql(t.text, "while")) {
            const body_l = bound.findBrace(toks, i + 1, f.body_r) orelse continue;
            const body_r = layout.findClose(toks, body_l, .l_brace, .r_brace) orelse break;
            if (body_r >= f.body_r) continue;
            try loops.append(gpa, .{
                .kw = i, .cond_s = i + 1, .cond_e = body_l, .upd_s = 0, .upd_e = 0,
                .body_l = body_l, .body_r = body_r,
            });
        } else if (eql(t.text, "loop")) {
            const body_l = bound.findBrace(toks, i + 1, f.body_r) orelse continue;
            const body_r = layout.findClose(toks, body_l, .l_brace, .r_brace) orelse break;
            if (body_r >= f.body_r) continue;
            try loops.append(gpa, .{
                .kw = i, .cond_s = 0, .cond_e = 0, .upd_s = 0, .upd_e = 0,
                .body_l = body_l, .body_r = body_r,
            });
        } else if (eql(t.text, "for")) {
            if (i + 1 >= f.body_r or toks[i + 1].kind != .l_paren) continue;
            const rp = layout.findClose(toks, i + 1, .l_paren, .r_paren) orelse continue;
            if (rp >= f.body_r) continue;
            const hdr = bound.splitForHeader(toks, i + 1, rp) orelse continue;
            const body_l = bound.findBrace(toks, rp + 1, f.body_r) orelse continue;
            const body_r = layout.findClose(toks, body_l, .l_brace, .r_brace) orelse break;
            if (body_r >= f.body_r) continue;
            try loops.append(gpa, .{
                .kw = i, .cond_s = hdr.cond_s, .cond_e = hdr.cond_e, .upd_s = hdr.upd_s, .upd_e = hdr.upd_e,
                .body_l = body_l, .body_r = body_r,
            });
        }
    }
    if (loops.items.len == 0) return;

    var flagged_spans: std.ArrayList(bound.Span) = .empty;
    defer flagged_spans.deinit(gpa);

    // Evaluate innermost loops first (reverse token order) so already-flagged inner loops
    // are skipped by outer loops, while bounded inner loops remain visible to outer loops.
    var li = loops.items.len;
    while (li > 0) {
        li -= 1;
        const lp = &loops.items[li];
        const polls =
            (lp.cond_s < lp.cond_e and sliceHasAtomicPoll(toks, lp.cond_s, lp.cond_e, fn_index, fn_polls, &.{})) or
            (lp.upd_s < lp.upd_e and sliceHasAtomicPoll(toks, lp.upd_s, lp.upd_e, fn_index, fn_polls, &.{})) or
            sliceHasAtomicPoll(toks, lp.body_l + 1, lp.body_r, fn_index, fn_polls, flagged_spans.items);
        if (!polls) continue;

        const bounded =
            (lp.cond_s < lp.cond_e and bound.condHasBound(toks, lp.cond_s, lp.cond_e, .continue_cond, lp.body_l + 1, lp.body_r, lp.upd_s, lp.upd_e)) or
            bound.hasBoundedBreakGuard(toks, lp.body_l + 1, lp.body_r, lp.upd_s, lp.upd_e);
        if (!bounded) {
            lp.flagged = true;
            try flagged_spans.append(gpa, .{ .s = lp.kw, .e = lp.body_r });
        }
    }

    for (loops.items) |lp| {
        if (!lp.flagged) continue;
        try addDiagFn(
            gpa,
            rep,
            .spin_wait_deadlock,
            .warning,
            toks[lp.kw].loc(),
            "unbounded atomic spin-wait in '{s}' can deadlock or stall on GPUs without inter-workgroup forward-progress guarantees (Apple Silicon, mobile TBDR); use wait-free multi-pass dispatch (e.g. hierarchical Blelloch scan) or a bounded retry counter",
            .{f.name},
        );
    }
}

pub fn checkComputeSpinWaits(
    gpa: std.mem.Allocator,
    toks: []const Token,
    funcs: []const bnd.FuncSpan,
    rep: anytype,
    addDiagFn: anytype,
) !void {
    var has_compute = false;
    for (funcs) |f| if (f.is_compute) { has_compute = true; break; };
    if (!has_compute) return;

    var fn_index: std.StringHashMapUnmanaged(usize) = .empty;
    defer fn_index.deinit(gpa);
    for (funcs, 0..) |f, fi| try fn_index.put(gpa, f.name, fi);

    // Transitive atomic-poll propagation across helper functions.
    const fn_polls = try gpa.alloc(bool, funcs.len);
    defer gpa.free(fn_polls);
    @memset(fn_polls, false);
    for (funcs, 0..) |f, fi| {
        for (f.body_l + 1 .. f.body_r) |k| {
            const t = toks[k];
            if (t.kind != .ident or (k > 0 and isDot(toks[k - 1]))) continue;
            if (isDirectAtomicPollCall(toks, k, f.body_r)) {
                fn_polls[fi] = true;
                break;
            }
        }
    }
    var changed = funcs.len > 1;
    while (changed) {
        changed = false;
        for (funcs, 0..) |f, fi| {
            if (fn_polls[fi]) continue;
            for (f.body_l + 1 .. f.body_r) |k| {
                const t = toks[k];
                if (t.kind != .ident or (k > 0 and isDot(toks[k - 1]))) continue;
                if (k + 1 >= f.body_r or toks[k + 1].kind != .l_paren) continue;
                if (fn_index.get(t.text)) |callee| if (fn_polls[callee]) {
                    fn_polls[fi] = true;
                    changed = true;
                    break;
                };
            }
        }
    }

    // BFS reachability from `@compute` entry points.
    const reachable = try gpa.alloc(bool, funcs.len);
    defer gpa.free(reachable);
    @memset(reachable, false);

    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(gpa);
    for (funcs, 0..) |f, fi| if (f.is_compute) {
        reachable[fi] = true;
        try queue.append(gpa, fi);
    };

    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const f = funcs[queue.items[head]];
        for (f.body_l + 1 .. f.body_r) |k| {
            const t = toks[k];
            if (t.kind != .ident or (k > 0 and isDot(toks[k - 1]))) continue;
            if (k + 1 >= f.body_r or toks[k + 1].kind != .l_paren) continue;
            if (fn_index.get(t.text)) |callee| if (!reachable[callee]) {
                reachable[callee] = true;
                try queue.append(gpa, callee);
            };
        }
    }

    for (funcs, 0..) |f, fi| {
        if (reachable[fi]) try checkFuncSpinWaits(gpa, toks, f, &fn_index, fn_polls, rep, addDiagFn);
    }
}
