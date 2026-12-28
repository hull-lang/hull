//! Pure Layer 1 Step-Expression, Precedence, & Wraparound-Bound Classifier for
//! `wgsl_spinwait_bound.zig`. Zero external dependencies (imports ONLY `std`,
//! `wgsl_layout.zig`, and `wgsl_ext_check.zig`).

const std = @import("std");
const layout = @import("wgsl_layout.zig");
const wconsts = @import("wgsl_consts.zig");

const Token = layout.Token;

pub const CondMode = enum { continue_cond, exit_cond };
pub const Span = struct { s: usize, e: usize };
pub const CmpOp = enum { lt, le, gt, ge, eq, ne };
pub const WantDir = enum { inc, dec, either_unit };
pub const MutKind = enum { none, inc_unit, inc_step, dec_unit, dec_step, dec_shrink, bad };
pub const Mut = struct { kind: MutKind, step: u64 = 0 };
pub const BoundInfo = struct { allow_shrink: bool = false, max_inc_step: u64 = 1, max_dec_step: u64 = 1 };
pub const StepCtx = struct {
    wgsl: []const u8,
    hdr_consts: *const wconsts.ConstMap,
    body_consts: *const wconsts.ConstMap,
};

pub fn eql(a: []const u8, b: []const u8) bool { return std.mem.eql(u8, a, b); }
pub fn isDot(t: Token) bool { return t.kind == .punct and eql(t.text, "."); }
pub fn isPunct(t: Token, ch: []const u8) bool { return t.kind == .punct and eql(t.text, ch); }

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

pub fn stmtEnd(toks: []const Token, start: usize, end: usize) usize {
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

pub fn evalConstVal(wgsl: []const u8, consts: *const wconsts.ConstMap, toks: []const Token, raw_s: usize, raw_e: usize) ?i64 {
    const sp = stripOuterParens(toks, raw_s, raw_e);
    if (sp.s >= sp.e) return null;
    if (parseIntLit(toks, sp.s, sp.e)) |v| return std.math.cast(i64, v);
    if (sp.s + 3 <= sp.e and toks[sp.s].kind == .ident and
        toks[sp.s + 1].kind == .l_paren and (layout.findClose(toks, sp.s + 1, .l_paren, .r_paren) orelse 0) == sp.e - 1)
    {
        if (eql(toks[sp.s].text, "i32")) {
            const inner = evalConstVal(wgsl, consts, toks, sp.s + 2, sp.e - 1) orelse return null;
            const bits: u32 = @truncate(@as(u64, @bitCast(inner)));
            return @as(i32, @bitCast(bits));
        }
        if (eql(toks[sp.s].text, "u32")) {
            const inner = evalConstVal(wgsl, consts, toks, sp.s + 2, sp.e - 1) orelse return null;
            if (inner < 0 or inner > std.math.maxInt(u32)) return null;
            return inner;
        }
    }
    if (isPunct(toks[sp.s], "-")) return null;
    const expr_txt = wgsl[toks[sp.s].offset .. toks[sp.e - 1].offset + toks[sp.e - 1].text.len];
    return wconsts.evalConstExpr(expr_txt, consts);
}

fn evalPosConst(wgsl: []const u8, consts: *const wconsts.ConstMap, toks: []const Token, raw_s: usize, raw_e: usize) ?u64 {
    const val = evalConstVal(wgsl, consts, toks, raw_s, raw_e) orelse return null;
    return if (val > 0) @intCast(val) else null;
}

fn hasTopLevelOp(toks: []const Token, s: usize, e: usize, allow_mul_div: bool) bool {
    var depth: usize = 0;
    for (s..e) |k| switch (toks[k].kind) {
        .l_paren, .l_bracket => depth += 1,
        .r_paren, .r_bracket => depth -|= 1,
        .lt, .gt => if (depth == 0) return true,
        .punct => if (depth == 0) {
            const t = toks[k].text;
            if (eql(t, "+") or eql(t, "-") or eql(t, "&") or eql(t, "|") or eql(t, "^") or eql(t, "%")) return true;
            if (!allow_mul_div and (eql(t, "*") or eql(t, "/"))) return true;
        },
        else => {},
    };
    return false;
}

fn stepMut(wgsl: []const u8, consts: *const wconsts.ConstMap, toks: []const Token, ds: usize, de: usize, is_inc: bool) Mut {
    const v = evalPosConst(wgsl, consts, toks, ds, de) orelse return .{ .kind = .bad };
    if (v == 1) return .{ .kind = if (is_inc) .inc_unit else .dec_unit, .step = 1 };
    return .{ .kind = if (is_inc) .inc_step else .dec_step, .step = v };
}

fn shrinkMut(wgsl: []const u8, consts: *const wconsts.ConstMap, toks: []const Token, ds: usize, de: usize, is_shr: bool) Mut {
    const v = evalPosConst(wgsl, consts, toks, ds, de) orelse return .{ .kind = .bad };
    if (is_shr) return .{ .kind = if (v >= 1 and v < 32) .dec_shrink else .bad };
    return .{ .kind = if (v >= 2) .dec_shrink else .bad };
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

pub fn classifyMutation(wgsl: []const u8, consts: *const wconsts.ConstMap, toks: []const Token, k: usize, start: usize, end: usize, name: []const u8) Mut {
    if (isUnaryAddrOf(toks, k, start)) return .{ .kind = .bad };
    if (k + 2 < end) {
        const p1 = toks[k + 1];
        const p2 = toks[k + 2];
        if (isPunct(p1, "+") and isPunct(p2, "+")) return .{ .kind = .inc_unit, .step = 1 };
        if (isPunct(p1, "-") and isPunct(p2, "-")) return .{ .kind = .dec_unit, .step = 1 };
        if (p2.kind == .eq) {
            if (isPunct(p1, "+")) return stepMut(wgsl, consts, toks, k + 3, stmtEnd(toks, k + 3, end), true);
            if (isPunct(p1, "-")) return stepMut(wgsl, consts, toks, k + 3, stmtEnd(toks, k + 3, end), false);
            if (isPunct(p1, "/")) return shrinkMut(wgsl, consts, toks, k + 3, stmtEnd(toks, k + 3, end), false);
            if (p1.kind == .punct and (eql(p1.text, "*") or eql(p1.text, "%") or
                eql(p1.text, "&") or eql(p1.text, "|") or eql(p1.text, "^"))) return .{ .kind = .bad };
        }
    }
    if (k + 3 < end and toks[k + 3].kind == .eq) {
        if (toks[k + 1].kind == .gt and toks[k + 2].kind == .gt) return shrinkMut(wgsl, consts, toks, k + 4, stmtEnd(toks, k + 4, end), true);
        if (toks[k + 1].kind == .lt and toks[k + 2].kind == .lt) return .{ .kind = .bad };
    }
    if (k + 1 < end and toks[k + 1].kind == .eq and (k + 2 >= end or toks[k + 2].kind != .eq)) {
        const rhs = stripOuterParens(toks, k + 2, stmtEnd(toks, k + 2, end));
        if (rhs.s + 2 <= rhs.e and toks[rhs.s].kind == .ident and eql(toks[rhs.s].text, name)) {
            if (isPunct(toks[rhs.s + 1], "+") and !hasTopLevelOp(toks, rhs.s + 2, rhs.e, true)) return stepMut(wgsl, consts, toks, rhs.s + 2, rhs.e, true);
            if (isPunct(toks[rhs.s + 1], "-") and !hasTopLevelOp(toks, rhs.s + 2, rhs.e, true)) return stepMut(wgsl, consts, toks, rhs.s + 2, rhs.e, false);
            if (isPunct(toks[rhs.s + 1], "/") and !hasTopLevelOp(toks, rhs.s + 2, rhs.e, false)) return shrinkMut(wgsl, consts, toks, rhs.s + 2, rhs.e, false);
            if (rhs.s + 3 <= rhs.e and toks[rhs.s + 1].kind == .gt and toks[rhs.s + 2].kind == .gt and !hasTopLevelOp(toks, rhs.s + 3, rhs.e, false))
                return shrinkMut(wgsl, consts, toks, rhs.s + 3, rhs.e, true);
        }
        if (rhs.e >= rhs.s + 3 and toks[rhs.e - 1].kind == .ident and eql(toks[rhs.e - 1].text, name) and
            isPunct(toks[rhs.e - 2], "+") and !hasTopLevelOp(toks, rhs.s, rhs.e - 2, true)) return stepMut(wgsl, consts, toks, rhs.s, rhs.e - 2, true);
        return .{ .kind = .bad };
    }
    return .{ .kind = .none };
}

pub fn computeBoundInfo(ctx: StepCtx, toks: []const Token, mode: CondMode, op: CmpOp, bound_sp: Span) BoundInfo {
    var info: BoundInfo = .{};
    const cmap = if (mode == .exit_cond) ctx.body_consts else ctx.hdr_consts;
    const v = evalConstVal(ctx.wgsl, cmap, toks, bound_sp.s, bound_sp.e) orelse return info;
    if (v < 0) return info;
    const uv: u64 = @intCast(v);
    // Inc wrap-safety: guarantee `limit + total_step <= 0x7fffffff` (safe for both i32 and u32).
    if ((mode == .continue_cond and (op == .lt or op == .le)) or (mode == .exit_cond and (op == .ge or op == .gt))) {
        const limit = uv + @intFromBool((mode == .continue_cond and op == .le) or (mode == .exit_cond and op == .gt));
        if (limit < 0x7fffffff) info.max_inc_step = 0x7fffffff - limit;
    }
    // Dec wrap-safety & shrink safety: smallest continuing value is `min_cont >= total_step` (>= 1 for shrink).
    // If `min_cont == 0` (e.g. `i >= 0u` or `if (i < 0u) break`), unsigned termination is impossible.
    const strict_pos = (mode == .continue_cond and op == .ge) or (mode == .exit_cond and op == .lt);
    const nonneg = (mode == .continue_cond and op == .gt) or (mode == .exit_cond and op == .le);
    if (strict_pos or nonneg) {
        const min_cont = uv + @intFromBool(nonneg);
        if (min_cont == 0) {
            info.max_dec_step = 0;
        } else {
            info.allow_shrink = true;
            info.max_dec_step = min_cont;
        }
    }
    return info;
}
