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
const ext_chk = @import("wgsl_ext_check.zig");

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

const ScopeEntry = struct { name: []const u8, prev: ?i64, depth: usize };

fn buildLoopConsts(
    gpa: std.mem.Allocator,
    wgsl: []const u8,
    toks: []const Token,
    f: bnd.FuncSpan,
    lp: LoopInfo,
    mod_consts: *const ext_chk.ConstMap,
    hdr_out: *ext_chk.ConstMap,
    body_out: *ext_chk.ConstMap,
) !void {
    hdr_out.clearRetainingCapacity();
    var it = mod_consts.iterator();
    while (it.next()) |e| try hdr_out.put(gpa, e.key_ptr.*, e.value_ptr.*);

    var stack: std.ArrayList(ScopeEntry) = .empty;
    defer stack.deinit(gpa);

    if (f.fn_kw + 2 < f.body_l and toks[f.fn_kw + 2].kind == .l_paren) {
        const rp = layout.findClose(toks, f.fn_kw + 2, .l_paren, .r_paren) orelse f.body_l;
        var p = f.fn_kw + 3;
        while (p + 1 < rp) : (p += 1) {
            if (toks[p].kind == .ident and toks[p + 1].kind == .colon) _ = hdr_out.remove(toks[p].text);
        }
    }

    var depth: usize = 0;
    var for_hdr_end: usize = 0;
    var i = f.body_l + 1;
    while (i < lp.kw and i < f.body_r) : (i += 1) {
        const t = toks[i];
        if (t.kind == .l_brace) { depth += 1; continue; }
        if (t.kind == .r_brace) {
            while (stack.items.len > 0 and stack.items[stack.items.len - 1].depth >= depth) {
                const popped = stack.pop().?;
                if (popped.prev) |pv| try hdr_out.put(gpa, popped.name, pv) else _ = hdr_out.remove(popped.name);
            }
            depth -|= 1;
            continue;
        }
        if (t.kind != .ident) continue;
        if (eql(t.text, "for") and i + 1 < f.body_r and toks[i + 1].kind == .l_paren) {
            for_hdr_end = layout.findClose(toks, i + 1, .l_paren, .r_paren) orelse i + 1;
            continue;
        }
        const is_const = eql(t.text, "const");
        if (is_const or eql(t.text, "var") or eql(t.text, "let")) {
            var ni = i + 1;
            if (ni < f.body_r and toks[ni].kind == .lt) ni = (layout.findClose(toks, ni, .lt, .gt) orelse ni) + 1;
            if (ni >= f.body_r or toks[ni].kind != .ident) continue;
            const name = toks[ni].text;
            const scope_d = if (i < for_hdr_end) depth + 1 else depth;
            try stack.append(gpa, .{ .name = name, .prev = hdr_out.get(name), .depth = scope_d });
            if (is_const) {
                var j = ni + 1;
                while (j < f.body_r and toks[j].kind != .eq and toks[j].kind != .semi) : (j += 1) {}
                if (j < f.body_r and toks[j].kind == .eq) {
                    const rs = j + 1;
                    var re = rs;
                    while (re < f.body_r and toks[re].kind != .semi) : (re += 1) {}
                    if (rs < re) {
                        const expr_txt = wgsl[toks[rs].offset .. toks[re - 1].offset + toks[re - 1].text.len];
                        if (ext_chk.evalConstExpr(expr_txt, hdr_out)) |val| try hdr_out.put(gpa, name, val) else _ = hdr_out.remove(name);
                    }
                    i = re;
                    continue;
                }
            }
            _ = hdr_out.remove(name);
            i = ni;
        }
    }

    // Any `for`-init declaration shadows module/outer consts for both the header and body.
    if (eql(toks[lp.kw].text, "for") and lp.cond_s > lp.kw + 2) {
        var k = lp.kw + 2;
        while (k < lp.cond_s) : (k += 1) {
            if (toks[k].kind == .ident and (eql(toks[k].text, "var") or eql(toks[k].text, "let") or eql(toks[k].text, "const"))) {
                var ni = k + 1;
                if (ni < lp.cond_s and toks[ni].kind == .lt) ni = (layout.findClose(toks, ni, .lt, .gt) orelse ni) + 1;
                if (ni < lp.cond_s and toks[ni].kind == .ident) _ = hdr_out.remove(toks[ni].text);
            }
        }
    }

    // Body const map conservatively drops any name redeclared inside the loop body.
    body_out.clearRetainingCapacity();
    var hit = hdr_out.iterator();
    while (hit.next()) |e| try body_out.put(gpa, e.key_ptr.*, e.value_ptr.*);
    var bk = lp.body_l + 1;
    while (bk < lp.body_r) : (bk += 1) {
        const bt = toks[bk];
        if (bt.kind == .ident and (eql(bt.text, "var") or eql(bt.text, "let") or eql(bt.text, "const"))) {
            var ni = bk + 1;
            if (ni < lp.body_r and toks[ni].kind == .lt) ni = (layout.findClose(toks, ni, .lt, .gt) orelse ni) + 1;
            if (ni < lp.body_r and toks[ni].kind == .ident) _ = body_out.remove(toks[ni].text);
        }
    }
}

fn checkFuncSpinWaits(
    gpa: std.mem.Allocator,
    wgsl: []const u8,
    toks: []const Token,
    f: bnd.FuncSpan,
    fn_index: *const std.StringHashMapUnmanaged(usize),
    fn_polls: []const bool,
    mod_consts: *const ext_chk.ConstMap,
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
    var hdr_consts: ext_chk.ConstMap = .empty;
    defer hdr_consts.deinit(gpa);
    var body_consts: ext_chk.ConstMap = .empty;
    defer body_consts.deinit(gpa);

    var li = loops.items.len;
    while (li > 0) {
        li -= 1;
        const lp = &loops.items[li];
        const polls =
            (lp.cond_s < lp.cond_e and sliceHasAtomicPoll(toks, lp.cond_s, lp.cond_e, fn_index, fn_polls, &.{})) or
            (lp.upd_s < lp.upd_e and sliceHasAtomicPoll(toks, lp.upd_s, lp.upd_e, fn_index, fn_polls, &.{})) or
            sliceHasAtomicPoll(toks, lp.body_l + 1, lp.body_r, fn_index, fn_polls, flagged_spans.items);
        if (!polls) continue;

        try buildLoopConsts(gpa, wgsl, toks, f, lp.*, mod_consts, &hdr_consts, &body_consts);
        const ctx: bound.StepCtx = .{ .wgsl = wgsl, .hdr_consts = &hdr_consts, .body_consts = &body_consts };
        const lb: bound.LoopBody = .{ .body_s = lp.body_l + 1, .body_e = lp.body_r, .upd_s = lp.upd_s, .upd_e = lp.upd_e };
        const bounded =
            (lp.cond_s < lp.cond_e and bound.condHasBound(ctx, toks, lp.cond_s, lp.cond_e, .continue_cond, lb)) or
            bound.hasBoundedBreakGuard(ctx, toks, lb);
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
    wgsl: []const u8,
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

    var mod_consts: ext_chk.ConstMap = .empty;
    defer mod_consts.deinit(gpa);
    try ext_chk.collectTopConsts(gpa, wgsl, toks, &mod_consts);

    for (funcs, 0..) |f, fi| {
        if (reachable[fi]) {
            try checkFuncSpinWaits(gpa, wgsl, toks, f, &fn_index, fn_polls, &mod_consts, rep, addDiagFn);
        }
    }
}
