//! Pure Layer 1 Static WGSL Inter-Workgroup Spin-Wait Deadlock Detector (`wgsl_spinwait.zig`).
//! Zero external dependencies (imports ONLY `std`, `wgsl_layout.zig`, `wgsl_bindings.zig`).
//! Detects unbounded `while`/`loop` atomic spin-waits (`atomicLoad`/`atomicCompareExchangeWeak`)
//! reachable from `@compute` entry points, which stall or deadlock on GPUs without
//! inter-workgroup forward-progress guarantees (Apple Silicon, mobile TBDR).
//! Emits non-blocking warning `spin_wait_deadlock` (`W_WGSL_SPIN_WAIT`).

const std = @import("std");
const layout = @import("wgsl_layout.zig");
const bnd = @import("wgsl_bindings.zig");

const Token = layout.Token;

fn eql(a: []const u8, b: []const u8) bool { return std.mem.eql(u8, a, b); }
fn isDot(t: Token) bool { return t.kind == .punct and eql(t.text, "."); }
fn isPunct(t: Token, ch: []const u8) bool { return t.kind == .punct and eql(t.text, ch); }
fn isAtomicPoll(name: []const u8) bool {
    return eql(name, "atomicLoad") or eql(name, "atomicCompareExchangeWeak");
}

fn findBrace(toks: []const Token, start: usize, limit: usize) ?usize {
    var pdepth: usize = 0;
    for (start..limit) |k| switch (toks[k].kind) {
        .l_paren => pdepth += 1,
        .r_paren => pdepth -|= 1,
        .l_brace => if (pdepth == 0) return k,
        .semi, .r_brace => if (pdepth == 0) return null,
        else => {},
    };
    return null;
}

fn skipNestedLoop(toks: []const Token, idx: usize, limit: usize) ?usize {
    const lb = findBrace(toks, idx + 1, limit) orelse return null;
    const rb = layout.findClose(toks, lb, .l_brace, .r_brace) orelse return null;
    return @min(rb, limit - 1);
}

fn sliceHasAtomicPoll(toks: []const Token, start: usize, end: usize, skip_nested: bool) bool {
    var k = start;
    while (k < end) : (k += 1) {
        const t = toks[k];
        if (t.kind != .ident or (k > 0 and isDot(toks[k - 1]))) continue;
        if (skip_nested and (eql(t.text, "while") or eql(t.text, "loop"))) {
            if (skipNestedLoop(toks, k, end)) |rb| { k = rb; continue; }
        }
        if (isAtomicPoll(t.text) and k + 1 < end and toks[k + 1].kind == .l_paren) return true;
    }
    return false;
}

fn isCounterMutatedInBody(toks: []const Token, body_start: usize, body_end: usize, name: []const u8) bool {
    var k = body_start;
    while (k < body_end) : (k += 1) {
        const t = toks[k];
        if (t.kind != .ident or (k > 0 and isDot(toks[k - 1]))) continue;
        if (eql(t.text, "for") or eql(t.text, "while") or eql(t.text, "loop")) {
            if (skipNestedLoop(toks, k, body_end)) |rb| { k = rb; continue; }
        }
        if (!eql(t.text, name)) continue;
        if (k > body_start and toks[k - 1].kind == .ident and
            (eql(toks[k - 1].text, "var") or eql(toks[k - 1].text, "let") or eql(toks[k - 1].text, "const"))) continue;
        // `v++`, `v--`, `v += ...`, `v -= ...`
        if (k + 2 < body_end) {
            const p1 = toks[k + 1];
            const p2 = toks[k + 2];
            if (isPunct(p1, "+") and (isPunct(p2, "+") or p2.kind == .eq)) return true;
            if (isPunct(p1, "-") and (isPunct(p2, "-") or p2.kind == .eq)) return true;
        }
        // `v = v + ...`, `v = v - ...`, `v = <expr> + v`
        if (k + 3 < body_end and toks[k + 1].kind == .eq and toks[k + 2].kind != .eq) {
            var rhs = k + 2;
            while (rhs < body_end and toks[rhs].kind == .l_paren) : (rhs += 1) {}
            if (rhs + 1 < body_end and toks[rhs].kind == .ident and eql(toks[rhs].text, name) and
                (isPunct(toks[rhs + 1], "+") or isPunct(toks[rhs + 1], "-"))) return true;
            if (rhs + 2 < body_end and isPunct(toks[rhs + 1], "+") and
                toks[rhs + 2].kind == .ident and eql(toks[rhs + 2].text, name)) return true;
        }
    }
    return false;
}

fn hasBoundedCounterInCond(
    toks: []const Token,
    cond_start: usize,
    cond_end: usize,
    body_start: usize,
    body_end: usize,
) bool {
    for (cond_start..cond_end) |k| {
        const kind = toks[k].kind;
        if (kind != .lt and kind != .gt) continue;
        if ((k > cond_start and toks[k - 1].kind == kind) or (k + 1 < cond_end and toks[k + 1].kind == kind)) continue;
        if (kind == .gt and k > cond_start and isPunct(toks[k - 1], "-")) continue;

        if (k > cond_start) {
            var lhs = k - 1;
            while (lhs > cond_start and toks[lhs].kind == .r_paren) : (lhs -= 1) {}
            if (toks[lhs].kind == .ident and (lhs == 0 or !isDot(toks[lhs - 1])) and
                isCounterMutatedInBody(toks, body_start, body_end, toks[lhs].text)) return true;
        }
        var rhs = if (k + 1 < cond_end and toks[k + 1].kind == .eq) k + 2 else k + 1;
        while (rhs < cond_end and toks[rhs].kind == .l_paren) : (rhs += 1) {}
        if (rhs < cond_end and toks[rhs].kind == .ident and (rhs + 1 >= cond_end or !isDot(toks[rhs + 1])) and
            isCounterMutatedInBody(toks, body_start, body_end, toks[rhs].text)) return true;
    }
    return false;
}

fn blockHasDirectLoopExit(toks: []const Token, start: usize, end: usize) bool {
    var depth: usize = 0;
    for (start..end) |k| {
        const t = toks[k];
        if (t.kind == .l_brace) { depth += 1; continue; }
        if (t.kind == .r_brace) { depth -|= 1; continue; }
        if (depth != 0 or t.kind != .ident or (k > 0 and isDot(toks[k - 1]))) continue;
        if (eql(t.text, "break") or eql(t.text, "return")) return true;
    }
    return false;
}

fn hasBoundedBreakGuard(toks: []const Token, body_start: usize, body_end: usize) bool {
    var k = body_start;
    while (k < body_end) : (k += 1) {
        const t = toks[k];
        if (t.kind != .ident or (k > 0 and isDot(toks[k - 1]))) continue;
        if (eql(t.text, "for") or eql(t.text, "while") or eql(t.text, "loop")) {
            if (skipNestedLoop(toks, k, body_end)) |rb| { k = rb; continue; }
        }
        if (eql(t.text, "break") and k + 1 < body_end and toks[k + 1].kind == .ident and eql(toks[k + 1].text, "if")) {
            var semi = k + 2;
            while (semi < body_end and toks[semi].kind != .semi) : (semi += 1) {}
            if (hasBoundedCounterInCond(toks, k + 2, semi, body_start, body_end)) return true;
            k = semi;
            continue;
        }
        if (eql(t.text, "if")) {
            const if_l = findBrace(toks, k + 1, body_end) orelse continue;
            const if_r = layout.findClose(toks, if_l, .l_brace, .r_brace) orelse continue;
            if (if_r < body_end and blockHasDirectLoopExit(toks, if_l + 1, if_r) and
                hasBoundedCounterInCond(toks, k + 1, if_l, body_start, body_end)) return true;
        }
    }
    return false;
}

fn checkFuncSpinWaits(
    gpa: std.mem.Allocator,
    toks: []const Token,
    f: bnd.FuncSpan,
    rep: anytype,
    addDiagFn: anytype,
) !void {
    for (f.body_l + 1 .. f.body_r) |i| {
        const t = toks[i];
        if (t.kind != .ident or (i > 0 and isDot(toks[i - 1]))) continue;
        const is_while = eql(t.text, "while");
        if (!is_while and !eql(t.text, "loop")) continue;

        const body_l = findBrace(toks, i + 1, f.body_r) orelse continue;
        const body_r = layout.findClose(toks, body_l, .l_brace, .r_brace) orelse break;

        const flagged = if (is_while and sliceHasAtomicPoll(toks, i + 1, body_l, false))
            true
        else if (sliceHasAtomicPoll(toks, body_l + 1, body_r, true))
            !(is_while and hasBoundedCounterInCond(toks, i + 1, body_l, body_l + 1, body_r)) and
                !hasBoundedBreakGuard(toks, body_l + 1, body_r)
        else
            false;

        if (flagged) {
            try addDiagFn(
                gpa,
                rep,
                .spin_wait_deadlock,
                .warning,
                t.loc(),
                "unbounded atomic spin-wait in '{s}' can deadlock or stall on GPUs without inter-workgroup forward-progress guarantees (Apple Silicon, mobile TBDR); use wait-free multi-pass dispatch (e.g. hierarchical Blelloch scan) or a bounded retry counter",
                .{f.name},
            );
        }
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
        if (reachable[fi]) try checkFuncSpinWaits(gpa, toks, f, rep, addDiagFn);
    }
}
