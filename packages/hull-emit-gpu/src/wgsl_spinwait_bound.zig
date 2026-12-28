//! Pure Layer 1 Loop-Bound & Monotonic-Counter Analyzer for `wgsl_spinwait.zig`.
//! Zero external dependencies (imports ONLY `std` and `wgsl_layout.zig`).
//! Verifies boolean structure (`&&` for continue conditions, `||` for exit guards),
//! direction-matched monotonic counter updates, `continue` dominance, `continuing` /
//! `for`-update clauses, and `switch` scoping.
//! Note: struct-member counters (`st.t`) and `else { break; }` exit forms are
//! conservatively flagged (false-positive-safe side).

const std = @import("std");
const layout = @import("wgsl_layout.zig");
const ext_chk = @import("wgsl_ext_check.zig");

const Token = layout.Token;

pub const CondMode = enum { continue_cond, exit_cond };
pub const Span = struct { s: usize, e: usize };
pub const ForHeader = struct { cond_s: usize, cond_e: usize, upd_s: usize, upd_e: usize };
pub const LoopBody = struct { body_s: usize, body_e: usize, upd_s: usize, upd_e: usize };
pub const StepCtx = struct { wgsl: []const u8, consts: *const ext_chk.ConstMap };

const CmpOp = enum { lt, le, gt, ge, eq, ne };
const WantDir = enum { inc, dec, either_unit };
const MutKind = enum { none, inc_unit, inc_step, dec_unit, dec_step, dec_shrink, bad };

pub fn eql(a: []const u8, b: []const u8) bool { return std.mem.eql(u8, a, b); }
pub fn isDot(t: Token) bool { return t.kind == .punct and eql(t.text, "."); }
pub fn isPunct(t: Token, ch: []const u8) bool { return t.kind == .punct and eql(t.text, ch); }

pub fn findBrace(toks: []const Token, start: usize, limit: usize) ?usize {
    if (start >= limit) return null;
    var pdepth: usize = 0;
    for (start..limit) |k| switch (toks[k].kind) {
        .l_paren, .l_bracket => pdepth += 1,
        .r_paren, .r_bracket => pdepth -|= 1,
        .l_brace => if (pdepth == 0) return k,
        .semi, .r_brace => if (pdepth == 0) return null,
        else => {},
    };
    return null;
}

pub fn stripOuterParens(toks: []const Token, raw_s: usize, raw_e: usize) Span {
    var s = raw_s;
    var e = raw_e;
    while (s + 1 < e and toks[s].kind == .l_paren and toks[e - 1].kind == .r_paren) {
        if ((layout.findClose(toks, s, .l_paren, .r_paren) orelse 0) != e - 1) break;
        s += 1;
        e -= 1;
    }
    return .{ .s = s, .e = e };
}

pub fn parseIntLit(toks: []const Token, raw_s: usize, raw_e: usize) ?u64 {
    const sp = stripOuterParens(toks, raw_s, raw_e);
    if (sp.s + 1 != sp.e or toks[sp.s].kind != .number) return null;
    var txt = toks[sp.s].text;
    while (txt.len > 0 and (txt[txt.len - 1] == 'u' or txt[txt.len - 1] == 'i')) txt = txt[0 .. txt.len - 1];
    return std.fmt.parseInt(u64, txt, 0) catch null;
}

pub fn splitForHeader(toks: []const Token, lp: usize, rp: usize) ?ForHeader {
    if (lp + 1 >= rp) return null;
    var depth: usize = 0;
    var s1: ?usize = null;
    var s2: ?usize = null;
    for (lp + 1 .. rp) |k| switch (toks[k].kind) {
        .l_paren, .l_bracket => depth += 1,
        .r_paren, .r_bracket => depth -|= 1,
        .semi => if (depth == 0) {
            if (s1 == null) s1 = k else if (s2 == null) s2 = k else return null;
        },
        else => {},
    };
    const semi1 = s1 orelse return null;
    const semi2 = s2 orelse return null;
    return .{ .cond_s = semi1 + 1, .cond_e = semi2, .upd_s = semi2 + 1, .upd_e = rp };
}

fn stmtEnd(toks: []const Token, start: usize, end: usize) usize {
    if (start >= end) return end;
    var depth: usize = 0;
    for (start..end) |k| switch (toks[k].kind) {
        .l_paren, .l_bracket => depth += 1,
        .r_paren, .r_bracket => {
            if (depth == 0) return k;
            depth -= 1;
        },
        .semi, .comma, .r_brace => if (depth == 0) return k,
        else => {},
    };
    return end;
}

fn evalPosConst(ctx: StepCtx, toks: []const Token, raw_s: usize, raw_e: usize) ?u64 {
    var sp = stripOuterParens(toks, raw_s, raw_e);
    if (sp.s >= sp.e) return null;
    if (parseIntLit(toks, sp.s, sp.e)) |v| return if (v > 0) v else null;
    // Unwrap `u32(...)` / `i32(...)` scalar constructor around a constant expression.
    while (sp.s + 3 <= sp.e and toks[sp.s].kind == .ident and
        (eql(toks[sp.s].text, "u32") or eql(toks[sp.s].text, "i32")) and
        toks[sp.s + 1].kind == .l_paren and (layout.findClose(toks, sp.s + 1, .l_paren, .r_paren) orelse 0) == sp.e - 1)
    {
        sp = stripOuterParens(toks, sp.s + 2, sp.e - 1);
    }
    if (sp.s >= sp.e or isPunct(toks[sp.s], "-")) return null;
    const expr_txt = ctx.wgsl[toks[sp.s].offset .. toks[sp.e - 1].offset + toks[sp.e - 1].text.len];
    const val = ext_chk.evalConstExpr(expr_txt, ctx.consts) orelse return null;
    return if (val > 0) @intCast(val) else null;
}

fn stepMut(ctx: StepCtx, toks: []const Token, ds: usize, de: usize, is_inc: bool) MutKind {
    const v = evalPosConst(ctx, toks, ds, de) orelse return .bad;
    if (v == 1) return if (is_inc) .inc_unit else .dec_unit;
    return if (is_inc) .inc_step else .dec_step;
}

fn shrinkMut(ctx: StepCtx, toks: []const Token, ds: usize, de: usize, is_shr: bool) MutKind {
    const v = evalPosConst(ctx, toks, ds, de) orelse return .bad;
    if (is_shr) return if (v >= 1 and v < 32) .dec_shrink else .bad;
    return if (v >= 2) .dec_shrink else .bad;
}

fn isUnaryAddrOf(toks: []const Token, k: usize, start: usize) bool {
    if (k <= start or !isPunct(toks[k - 1], "&")) return false;
    if (k == start + 1) return true;
    const prev = toks[k - 2];
    if (isPunct(prev, "&")) return false;
    return switch (prev.kind) {
        .ident, .number, .r_paren, .r_bracket => false,
        else => true,
    };
}

fn classifyMutation(ctx: StepCtx, toks: []const Token, k: usize, start: usize, end: usize, name: []const u8) MutKind {
    if (isUnaryAddrOf(toks, k, start)) return .bad;
    if (k + 2 < end) {
        const p1 = toks[k + 1];
        const p2 = toks[k + 2];
        if (isPunct(p1, "+") and isPunct(p2, "+")) return .inc_unit;
        if (isPunct(p1, "-") and isPunct(p2, "-")) return .dec_unit;
        if (p2.kind == .eq) {
            if (isPunct(p1, "+")) return stepMut(ctx, toks, k + 3, stmtEnd(toks, k + 3, end), true);
            if (isPunct(p1, "-")) return stepMut(ctx, toks, k + 3, stmtEnd(toks, k + 3, end), false);
            if (isPunct(p1, "/")) return shrinkMut(ctx, toks, k + 3, stmtEnd(toks, k + 3, end), false);
            if (p1.kind == .punct and (eql(p1.text, "*") or eql(p1.text, "%") or
                eql(p1.text, "&") or eql(p1.text, "|") or eql(p1.text, "^"))) return .bad;
        }
    }
    if (k + 3 < end and toks[k + 3].kind == .eq) {
        if (toks[k + 1].kind == .gt and toks[k + 2].kind == .gt) return shrinkMut(ctx, toks, k + 4, stmtEnd(toks, k + 4, end), true);
        if (toks[k + 1].kind == .lt and toks[k + 2].kind == .lt) return .bad;
    }
    if (k + 1 < end and toks[k + 1].kind == .eq and (k + 2 >= end or toks[k + 2].kind != .eq)) {
        const rhs = stripOuterParens(toks, k + 2, stmtEnd(toks, k + 2, end));
        if (rhs.s + 2 <= rhs.e and toks[rhs.s].kind == .ident and eql(toks[rhs.s].text, name)) {
            if (isPunct(toks[rhs.s + 1], "+")) return stepMut(ctx, toks, rhs.s + 2, rhs.e, true);
            if (isPunct(toks[rhs.s + 1], "-")) return stepMut(ctx, toks, rhs.s + 2, rhs.e, false);
            if (isPunct(toks[rhs.s + 1], "/")) return shrinkMut(ctx, toks, rhs.s + 2, rhs.e, false);
            if (rhs.s + 3 <= rhs.e and toks[rhs.s + 1].kind == .gt and toks[rhs.s + 2].kind == .gt) return shrinkMut(ctx, toks, rhs.s + 3, rhs.e, true);
        }
        if (rhs.e >= rhs.s + 3 and toks[rhs.e - 1].kind == .ident and eql(toks[rhs.e - 1].text, name) and
            isPunct(toks[rhs.e - 2], "+")) return stepMut(ctx, toks, rhs.s, rhs.e - 2, true);
        return .bad;
    }
    return .none;
}

fn isDeclBefore(toks: []const Token, k: usize, min_idx: usize) bool {
    if (k <= min_idx) return false;
    const prev = toks[k - 1];
    if (prev.kind == .ident and (eql(prev.text, "var") or eql(prev.text, "let") or eql(prev.text, "const"))) return true;
    if (prev.kind == .gt) {
        var j = k - 1;
        while (j > min_idx) {
            j -= 1;
            if (toks[j].kind == .lt) return j > min_idx and toks[j - 1].kind == .ident and eql(toks[j - 1].text, "var");
        }
    }
    return false;
}

/// Tracks brace nesting, `continuing { ... }`, nested loop boundaries, and `continue;` dominance.
const LoopWalker = struct {
    brace_depth: usize = 0,
    in_cont: bool = false,
    cont_depth: usize = 0,
    pending_cont: bool = false,
    pending_nested_loop: bool = false,
    nested_loop_depth: ?usize = null,
    shadow_depth: ?usize = null,
    saw_continue: bool = false,

    /// Consumes structural tokens (`{`, `}`, `continuing`, nested loop headers, `continue`).
    /// Returns true if the token was structural and should not be processed further.
    fn step(self: *LoopWalker, t: Token, prev_is_dot: bool) bool {
        if (t.kind == .l_brace) {
            if (self.pending_cont and self.brace_depth == 0 and !self.in_cont) {
                self.in_cont = true;
                self.cont_depth = 0;
                self.pending_cont = false;
            } else if (self.in_cont) {
                self.cont_depth += 1;
            } else {
                self.brace_depth += 1;
                if (self.pending_nested_loop) {
                    if (self.nested_loop_depth == null) self.nested_loop_depth = self.brace_depth;
                    self.pending_nested_loop = false;
                }
            }
            return true;
        }
        if (t.kind == .r_brace) {
            if (self.in_cont) {
                if (self.cont_depth == 0) self.in_cont = false else self.cont_depth -= 1;
            } else {
                if (self.nested_loop_depth) |nd| if (self.brace_depth == nd) { self.nested_loop_depth = null; };
                if (self.shadow_depth) |sd| if (self.brace_depth == sd) { self.shadow_depth = null; };
                self.brace_depth -|= 1;
            }
            return true;
        }
        if (t.kind != .ident or prev_is_dot) return true;
        if (!self.in_cont and self.brace_depth == 0 and eql(t.text, "continuing")) { self.pending_cont = true; return true; }
        if (!self.in_cont and (eql(t.text, "for") or eql(t.text, "while") or eql(t.text, "loop"))) {
            self.pending_nested_loop = true;
            return true;
        }
        if (!self.in_cont and self.nested_loop_depth == null and eql(t.text, "continue")) { self.saw_continue = true; return true; }
        return false;
    }

    fn isUncond(self: LoopWalker) bool {
        return (self.in_cont and self.cont_depth == 0) or
            (!self.in_cont and self.brace_depth == 0 and !self.saw_continue and !self.pending_nested_loop);
    }
};

const UpdateState = struct {
    want: WantDir,
    allow_shrink: bool = false,
    has_uncond: bool = false,
    uncond_unit: bool = false,
    seen_dir: ?enum { inc, dec } = null,

    fn apply(self: *UpdateState, mut: MutKind, is_uncond: bool) bool {
        switch (mut) {
            .none => return true,
            .bad => return false,
            .inc_unit, .inc_step => {
                if (self.want == .dec or self.seen_dir == .dec) return false;
                self.seen_dir = .inc;
                if (is_uncond) { self.has_uncond = true; if (mut == .inc_unit) self.uncond_unit = true; }
                return true;
            },
            .dec_unit, .dec_step => {
                if (self.want == .inc or self.seen_dir == .inc) return false;
                self.seen_dir = .dec;
                if (is_uncond) { self.has_uncond = true; if (mut == .dec_unit) self.uncond_unit = true; }
                return true;
            },
            .dec_shrink => {
                if (!self.allow_shrink or self.want != .dec or self.seen_dir == .inc) return false;
                self.seen_dir = .dec;
                if (is_uncond) self.has_uncond = true;
                return true;
            },
        }
    }
};

fn checkCounterUpdate(ctx: StepCtx, toks: []const Token, lb: LoopBody, name: []const u8, want: WantDir, allow_shrink: bool) bool {
    var st: UpdateState = .{ .want = want, .allow_shrink = allow_shrink };
    if (lb.upd_s < lb.upd_e) for (lb.upd_s..lb.upd_e) |k| {
        const t = toks[k];
        if (t.kind != .ident or (k > 0 and isDot(toks[k - 1])) or !eql(t.text, name)) continue;
        if (!st.apply(classifyMutation(ctx, toks, k, lb.upd_s, lb.upd_e, name), true)) return false;
    };

    var w: LoopWalker = .{};
    if (lb.body_s < lb.body_e) for (lb.body_s..lb.body_e) |k| {
        const t = toks[k];
        if (w.step(t, k > 0 and isDot(toks[k - 1]))) continue;
        if (!eql(t.text, name) or w.shadow_depth != null) continue;
        if (isDeclBefore(toks, k, lb.body_s)) {
            if ((!w.in_cont and w.brace_depth == 0 and !w.pending_nested_loop) or (w.in_cont and w.cont_depth == 0)) return false;
            w.shadow_depth = if (w.pending_nested_loop) w.brace_depth + 1 else w.brace_depth;
            continue;
        }
        if (!st.apply(classifyMutation(ctx, toks, k, lb.body_s, lb.body_e, name), w.isUncond())) return false;
    };
    return st.has_uncond and (want != .either_unit or st.uncond_unit);
}

fn allowsShrinkBound(ctx: StepCtx, toks: []const Token, mode: CondMode, op: CmpOp, bound_sp: Span) bool {
    const strict_pos = (mode == .continue_cond and op == .ge) or (mode == .exit_cond and op == .lt);
    const nonneg = (mode == .continue_cond and op == .gt) or (mode == .exit_cond and op == .le);
    if (!strict_pos and !nonneg) return false;
    const sp = stripOuterParens(toks, bound_sp.s, bound_sp.e);
    if (sp.s >= sp.e or isPunct(toks[sp.s], "-")) return false;
    const expr_txt = ctx.wgsl[toks[sp.s].offset .. toks[sp.e - 1].offset + toks[sp.e - 1].text.len];
    const v = ext_chk.evalConstExpr(expr_txt, ctx.consts) orelse return false;
    return if (strict_pos) v >= 1 else v >= 0;
}

fn wantDir(mode: CondMode, op: CmpOp) ?WantDir {
    return switch (mode) {
        .continue_cond => switch (op) { .lt, .le => .inc, .gt, .ge => .dec, .ne => .either_unit, .eq => null },
        .exit_cond => switch (op) { .gt, .ge => .inc, .lt, .le => .dec, .eq => .either_unit, .ne => null },
    };
}

fn flipOp(op: CmpOp) CmpOp {
    return switch (op) { .lt => .gt, .le => .ge, .gt => .lt, .ge => .le, .eq => .eq, .ne => .ne };
}

fn splitCombinatorHasBound(ctx: StepCtx, toks: []const Token, sp: Span, ch: []const u8, mode: CondMode, lb: LoopBody) bool {
    var depth: usize = 0;
    var seg_s = sp.s;
    var k = sp.s;
    while (k < sp.e) : (k += 1) {
        switch (toks[k].kind) {
            .l_paren, .l_bracket => depth += 1,
            .r_paren, .r_bracket => depth -|= 1,
            else => if (depth == 0 and k + 1 < sp.e and isPunct(toks[k], ch) and isPunct(toks[k + 1], ch)) {
                if (condHasBound(ctx, toks, seg_s, k, mode, lb)) return true;
                k += 1;
                seg_s = k + 1;
            },
        }
    }
    return condHasBound(ctx, toks, seg_s, sp.e, mode, lb);
}

pub fn condHasBound(ctx: StepCtx, toks: []const Token, raw_s: usize, raw_e: usize, mode: CondMode, lb: LoopBody) bool {
    const sp = stripOuterParens(toks, raw_s, raw_e);
    if (sp.s >= sp.e) return false;

    var has_and = false;
    var has_or = false;
    var depth: usize = 0;
    var k = sp.s;
    while (k < sp.e) : (k += 1) switch (toks[k].kind) {
        .l_paren, .l_bracket => depth += 1,
        .r_paren, .r_bracket => depth -|= 1,
        else => if (depth == 0 and k + 1 < sp.e) {
            if (isPunct(toks[k], "&") and isPunct(toks[k + 1], "&")) { has_and = true; k += 1; }
            if (isPunct(toks[k], "|") and isPunct(toks[k + 1], "|")) { has_or = true; k += 1; }
        },
    };
    if (mode == .continue_cond) {
        if (has_or) return false;
        if (has_and) return splitCombinatorHasBound(ctx, toks, sp, "&", .continue_cond, lb);
    } else {
        if (has_or) return splitCombinatorHasBound(ctx, toks, sp, "|", .exit_cond, lb);
        if (has_and) return false;
    }

    var op_kind: ?CmpOp = null;
    var op_s: usize = 0;
    var op_e: usize = 0;
    depth = 0;
    k = sp.s;
    while (k < sp.e) : (k += 1) switch (toks[k].kind) {
        .l_paren, .l_bracket => depth += 1,
        .r_paren, .r_bracket => depth -|= 1,
        else => if (depth == 0) {
            const tk = toks[k];
            if (tk.kind == .lt and !(k > sp.s and toks[k - 1].kind == .lt) and !(k + 1 < sp.e and toks[k + 1].kind == .lt)) {
                const is_eq = k + 1 < sp.e and toks[k + 1].kind == .eq;
                op_kind = if (is_eq) .le else .lt; op_s = k; op_e = k + 1 + @intFromBool(is_eq); break;
            }
            if (tk.kind == .gt and !(k > sp.s and toks[k - 1].kind == .gt) and !(k + 1 < sp.e and toks[k + 1].kind == .gt) and
                !(k > sp.s and isPunct(toks[k - 1], "-")))
            {
                const is_eq = k + 1 < sp.e and toks[k + 1].kind == .eq;
                op_kind = if (is_eq) .ge else .gt; op_s = k; op_e = k + 1 + @intFromBool(is_eq); break;
            }
            if (tk.kind == .eq and k + 1 < sp.e and toks[k + 1].kind == .eq) { op_kind = .eq; op_s = k; op_e = k + 2; break; }
            if (isPunct(tk, "!") and k + 1 < sp.e and toks[k + 1].kind == .eq) { op_kind = .ne; op_s = k; op_e = k + 2; break; }
        },
    };
    const op = op_kind orelse return false;
    const lhs = stripOuterParens(toks, sp.s, op_s);
    const rhs = stripOuterParens(toks, op_e, sp.e);

    if (lhs.s + 1 == lhs.e and toks[lhs.s].kind == .ident) {
        if (wantDir(mode, op)) |w| if (checkCounterUpdate(ctx, toks, lb, toks[lhs.s].text, w, allowsShrinkBound(ctx, toks, mode, op, rhs))) return true;
    }
    if (rhs.s + 1 == rhs.e and toks[rhs.s].kind == .ident) {
        const fop = flipOp(op);
        if (wantDir(mode, fop)) |w| if (checkCounterUpdate(ctx, toks, lb, toks[rhs.s].text, w, allowsShrinkBound(ctx, toks, mode, fop, lhs))) return true;
    }
    return false;
}

fn blockHasDirectLoopExit(toks: []const Token, start: usize, end: usize) bool {
    if (start >= end) return false;
    var depth: usize = 0;
    var pending_loop = false;
    var loop_depth: ?usize = null;
    for (start..end) |k| {
        const t = toks[k];
        if (t.kind == .l_brace) {
            depth += 1;
            if (pending_loop) {
                if (loop_depth == null) loop_depth = depth;
                pending_loop = false;
            }
            continue;
        }
        if (t.kind == .r_brace) {
            if (loop_depth) |ld| if (depth == ld) { loop_depth = null; };
            depth -|= 1;
            continue;
        }
        if (t.kind != .ident or (k > 0 and isDot(toks[k - 1]))) continue;
        if (eql(t.text, "for") or eql(t.text, "while") or eql(t.text, "loop")) { pending_loop = true; continue; }
        if (loop_depth == null and eql(t.text, "continue")) return false;
        if (depth == 0 and (eql(t.text, "break") or eql(t.text, "return"))) return true;
    }
    return false;
}

pub fn hasBoundedBreakGuard(ctx: StepCtx, toks: []const Token, lb: LoopBody) bool {
    var w: LoopWalker = .{};
    var k = lb.body_s;
    while (k < lb.body_e) : (k += 1) {
        const t = toks[k];
        if (w.step(t, k > 0 and isDot(toks[k - 1]))) continue;
        if (w.in_cont and w.cont_depth == 0 and eql(t.text, "break") and k + 1 < lb.body_e and
            toks[k + 1].kind == .ident and eql(toks[k + 1].text, "if"))
        {
            var semi = k + 2;
            while (semi < lb.body_e and toks[semi].kind != .semi) : (semi += 1) {}
            if (condHasBound(ctx, toks, k + 2, semi, .exit_cond, lb)) return true;
            k = semi;
            continue;
        }
        const is_else_if = k > lb.body_s and toks[k - 1].kind == .ident and eql(toks[k - 1].text, "else");
        if (w.isUncond() and !is_else_if and eql(t.text, "if")) {
            const if_l = findBrace(toks, k + 1, lb.body_e) orelse continue;
            const if_r = layout.findClose(toks, if_l, .l_brace, .r_brace) orelse continue;
            if (if_r < lb.body_e and blockHasDirectLoopExit(toks, if_l + 1, if_r) and
                condHasBound(ctx, toks, k + 1, if_l, .exit_cond, lb)) return true;
        }
    }
    return false;
}
