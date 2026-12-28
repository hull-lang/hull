//! Pure Layer 1 write-injectivity dependency lattice, diagnostic emitter, & token helpers
//! for `race_check.zig`. Tracks gid axes, scaling, collapse, loop variables, globally unique
//! `atomic_add` slots, and per-key `atomic_add` batch slots (`batch * stride + local_slot`).
//! Zero I/O, zero external deps.

const std = @import("std");
const syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");
const aw = @import("ast_walk.zig");
const report_mod = @import("report.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const tu = slab_ir.tok_util;
const ts = aw.ts;

pub const Dep = struct {
    /// Bitmask of gid axes (bit 0 = x, bit 1 = y, bit 2 = z) represented injectively.
    axes: u3 = 0,
    /// Subset of `axes` scaled by a non-unit factor (stride != 0, 1 or left shift > 0).
    scaled: u3 = 0,
    /// Set when a many-to-one op (`%`, `&`, `/`, `>>`, `abs`, `x + y`, ...) or lane-varying branch collapses lanes.
    collapsed: bool = false,
    /// Set for loop induction variables (`for j in 0..4`): varies across iterations (not constant).
    loop_var: bool = false,
    /// Globally unique per invocation (`atomic_add` on uniform counter with step >= 1, or keyed pair).
    unique: bool = false,
    /// Set when `unique` is scaled by a non-unit invariant factor (allowing `slot * 4 + j`).
    unique_scaled: bool = false,
    /// Local variable id whose distinct counter produced this per-key unique `atomic_add` slot.
    atomic_key: ?aw.VarId = null,
    /// Local variable id scaled by a non-unit invariant factor (e.g. `batch * stride` or `batch << k`).
    scaled_key: ?aw.VarId = null,
    /// True only when `scaled_key` was produced by `<<` or a power-of-two literal stride >= 2 (safe for `|` / `^`).
    scaled_key_pow2: bool = false,
    /// Direct reference to a local variable (used to match `batch` in `batch * stride` or `args[batch]`).
    src_var: ?aw.VarId = null,
    /// True when lanes were permuted by bitwise XOR (only preserves mod-domain congruence when domain is pow2).
    bit_permuted: bool = false,
    /// Constant scale factor on a scaled axis (`wid * 512u` -> `512`), or `0` when unknown/unscaled.
    min_stride: u32 = 0,
    /// Upper bound `L` on a `lid`-strided `while` induction var (`p < L`), requiring `wid * S` with `S >= L` for global writes.
    strided_limit: u32 = 0,

    pub const INV: Dep = .{};
    pub const COLLAPSED: Dep = .{ .collapsed = true };

    pub fn isInvariant(self: Dep) bool {
        return self.axes == 0 and !self.collapsed and !self.loop_var and !self.unique and self.atomic_key == null;
    }

    /// True when all GPU lanes observe the same value on a given loop iteration
    /// (either globally constant/uniform or a uniform loop variable / accumulator).
    pub fn isLaneUniform(self: Dep) bool {
        return self.axes == 0 and !self.collapsed and !self.unique and self.atomic_key == null;
    }

    pub fn hasLaneInfo(self: Dep) bool {
        return self.axes != 0 or self.unique or self.atomic_key != null;
    }

    pub fn withoutSrc(self: Dep) Dep {
        var d = self;
        d.src_var = null;
        return d;
    }
};

pub fn joinDep(a: Dep, b: Dep) Dep {
    if (std.meta.eql(a, b)) return a;
    if (a.collapsed or b.collapsed) {
        const sk: ?aw.VarId = if (a.scaled_key != null and a.scaled_key == b.scaled_key) a.scaled_key else null;
        return .{ .collapsed = true, .scaled_key = sk, .scaled_key_pow2 = sk != null and a.scaled_key_pow2 and b.scaled_key_pow2 };
    }
    if (a.isInvariant() and b.isInvariant()) return Dep.INV;
    if (a.isLaneUniform() and b.isLaneUniform()) {
        const sk: ?aw.VarId = if (a.scaled_key != null and a.scaled_key == b.scaled_key) a.scaled_key else null;
        return .{ .loop_var = true, .scaled_key = sk, .scaled_key_pow2 = sk != null and a.scaled_key_pow2 and b.scaled_key_pow2 };
    }
    const unique = a.unique and b.unique;
    const unique_scaled = unique and a.unique_scaled and b.unique_scaled;
    const atomic_key: ?aw.VarId = if (a.atomic_key != null and a.atomic_key == b.atomic_key) a.atomic_key else null;
    const scaled_key: ?aw.VarId = if (a.scaled_key != null and a.scaled_key == b.scaled_key) a.scaled_key else null;
    const sk_pow2 = scaled_key != null and a.scaled_key_pow2 and b.scaled_key_pow2;
    const axes = a.axes & b.axes;
    const scaled = (a.scaled & b.scaled) & axes;
    if (unique or atomic_key != null or axes != 0) {
        return .{
            .axes = axes,
            .scaled = scaled,
            .unique = unique,
            .unique_scaled = unique_scaled,
            .atomic_key = atomic_key,
            .scaled_key = scaled_key,
            .scaled_key_pow2 = sk_pow2,
            .bit_permuted = a.bit_permuted or b.bit_permuted,
            .min_stride = @min(a.min_stride, b.min_stride),
            .strided_limit = @max(a.strided_limit, b.strided_limit),
        };
    }
    return .{ .collapsed = true, .scaled_key = scaled_key, .scaled_key_pow2 = sk_pow2 };
}

pub fn joinBranchDep(cond: Dep, a: Dep, b: Dep) Dep {
    if (!cond.isLaneUniform()) return Dep.COLLAPSED;
    var j = joinDep(a, b);
    if (cond.isInvariant()) return j;
    j.scaled_key = null;
    j.scaled_key_pow2 = false;
    if (j.isInvariant()) return .{ .loop_var = true };
    if (j.axes != 0 and (j.axes & ~j.scaled) != 0) return Dep.COLLAPSED;
    if ((j.unique and !j.unique_scaled) or j.atomic_key != null) return Dep.COLLAPSED;
    return j;
}

pub fn combineAdd(a: Dep, b: Dep, allow_key_merge: bool) Dep {
    if (allow_key_merge) {
        if (matchesKeyedPair(a, b, false) or matchesKeyedPair(b, a, false)) return .{ .unique = true };
    }
    if (a.scaled_key != null and (a.collapsed or a.loop_var) and b.isInvariant()) {
        return .{ .collapsed = a.collapsed, .loop_var = a.loop_var, .scaled_key = a.scaled_key };
    }
    if (b.scaled_key != null and (b.collapsed or b.loop_var) and a.isInvariant()) {
        return .{ .collapsed = b.collapsed, .loop_var = b.loop_var, .scaled_key = b.scaled_key };
    }
    if (a.collapsed or b.collapsed) return Dep.COLLAPSED;
    if (a.unique) {
        if (b.isInvariant()) return .{ .unique = true, .unique_scaled = a.unique_scaled };
        if (b.loop_var and a.unique_scaled) return .{ .unique = true };
        return Dep.COLLAPSED;
    }
    if (b.unique) {
        if (a.isInvariant()) return .{ .unique = true, .unique_scaled = b.unique_scaled };
        if (a.loop_var and b.unique_scaled) return .{ .unique = true };
        return Dep.COLLAPSED;
    }
    if (a.atomic_key != null) return if (b.isInvariant()) .{ .atomic_key = a.atomic_key } else Dep.COLLAPSED;
    if (b.atomic_key != null) return if (a.isInvariant()) .{ .atomic_key = b.atomic_key } else Dep.COLLAPSED;
    if (a.loop_var and b.loop_var) return .{ .loop_var = true };
    if (a.loop_var) {
        if (b.isInvariant()) return .{ .loop_var = true };
        if (b.axes != 0 and (b.axes & ~b.scaled) == 0) return .{ .axes = b.axes, .scaled = b.scaled };
        return Dep.COLLAPSED;
    }
    if (b.loop_var) {
        if (a.isInvariant()) return .{ .loop_var = true };
        if (a.axes != 0 and (a.axes & ~a.scaled) == 0) return .{ .axes = a.axes, .scaled = a.scaled };
        return Dep.COLLAPSED;
    }
    if (a.axes == 0) {
        var d = b.withoutSrc();
        d.scaled_key_pow2 = false;
        return d;
    }
    if (b.axes == 0) {
        var d = a.withoutSrc();
        d.scaled_key_pow2 = false;
        return d;
    }
    if ((a.axes & b.axes) != 0) return Dep.COLLAPSED;
    if (a.strided_limit > 0 and b.strided_limit > 0) return Dep.COLLAPSED;
    if (a.strided_limit > 0 and (b.scaled != b.axes or b.min_stride < a.strided_limit)) return Dep.COLLAPSED;
    if (b.strided_limit > 0 and (a.scaled != a.axes or a.min_stride < b.strided_limit)) return Dep.COLLAPSED;
    const axes = a.axes | b.axes;
    const scaled = a.scaled | b.scaled;
    const unscaled = axes & ~scaled;
    if (@popCount(unscaled) > 1) return Dep.COLLAPSED;
    return .{ .axes = axes, .scaled = scaled, .bit_permuted = a.bit_permuted or b.bit_permuted };
}

/// Bitwise XOR (`a ^ b`): bijection with invariant, keyed-pair merge ONLY for power-of-two/shift stride.
pub fn combineBitXor(a: Dep, b: Dep) Dep {
    if (matchesKeyedPair(a, b, true) or matchesKeyedPair(b, a, true)) return .{ .unique = true };
    if (a.strided_limit > 0 or b.strided_limit > 0) return Dep.COLLAPSED;
    var d = combineAdd(a, b, false);
    if (d.axes != 0) d.bit_permuted = true;
    d.min_stride = 0;
    return d;
}

fn matchesKeyedPair(scaled_side: Dep, slot_side: Dep, require_pow2: bool) bool {
    const sk = scaled_side.scaled_key orelse return false;
    const ak = slot_side.atomic_key orelse return false;
    if (require_pow2 and !scaled_side.scaled_key_pow2) return false;
    if (sk != ak or slot_side.collapsed or slot_side.unique) return false;
    if (scaled_side.unique or scaled_side.atomic_key != null) return false;
    return true;
}

/// Bitwise OR (`a | b`): many-to-one with any nonzero operand (`0 | 1 == 1 | 1`),
/// except literal 0, matched `(batch << k) | local_slot` / power-of-two stride, or scaled+unscaled axes.
pub fn combineBitOr(a: Dep, b: Dep, l_is_zero: bool, r_is_zero: bool) Dep {
    if (l_is_zero) return b.withoutSrc();
    if (r_is_zero) return a.withoutSrc();
    if (matchesKeyedPair(a, b, true) or matchesKeyedPair(b, a, true)) return .{ .unique = true };
    if (a.collapsed or b.collapsed) return Dep.COLLAPSED;
    if (a.unique or b.unique or a.atomic_key != null or b.atomic_key != null) return Dep.COLLAPSED;
    if (a.loop_var or b.loop_var) {
        if (a.isLaneUniform() and b.isLaneUniform()) return .{ .loop_var = true };
        if (a.loop_var and b.axes != 0 and (b.axes & ~b.scaled) == 0) return .{ .axes = b.axes, .scaled = b.scaled };
        if (b.loop_var and a.axes != 0 and (a.axes & ~a.scaled) == 0) return .{ .axes = a.axes, .scaled = a.scaled };
        return Dep.COLLAPSED;
    }
    if (a.isInvariant() and b.isInvariant()) return Dep.INV;
    if (a.isLaneUniform() and b.isLaneUniform()) {
        const sk: ?aw.VarId = if (a.scaled_key != null and a.scaled_key == b.scaled_key) a.scaled_key else null;
        return .{ .loop_var = true, .scaled_key = sk, .scaled_key_pow2 = sk != null and a.scaled_key_pow2 and b.scaled_key_pow2 };
    }
    if (a.strided_limit > 0 or b.strided_limit > 0) return Dep.COLLAPSED;
    if (a.axes != 0 and b.axes != 0 and (a.axes & b.axes) == 0) {
        const axes = a.axes | b.axes;
        const scaled = a.scaled | b.scaled;
        if (@popCount(axes & ~scaled) <= 1) return .{ .axes = axes, .scaled = scaled, .bit_permuted = a.bit_permuted or b.bit_permuted };
    }
    if (a.isLaneUniform() and b.isLaneUniform()) return .{ .loop_var = true };
    return Dep.COLLAPSED;
}

fn constStride(c: ?i128) u32 {
    const v = c orelse return 0;
    const mag: i128 = if (v < 0) -v else v;
    if (mag < 2) return 0;
    return @intCast(@min(mag, std.math.maxInt(u32)));
}

fn isPow2Const(c: ?i128) bool {
    const v = c orelse return false;
    return v >= 2 and (v & (v - 1)) == 0;
}

fn scaleAxisByConst(base: Dep, c: ?i128, is_one: bool, is_pow2: bool) Dep {
    if (is_one) return base.withoutSrc();
    const sk = base.scaled_key orelse base.src_var;
    const p2 = sk != null and is_pow2 and (base.scaled_key == null or base.scaled_key_pow2);
    const k = constStride(c);
    const ms: u32 = if (k == 0) 0 else if (base.scaled == 0) k else base.min_stride *| k;
    const sl: u32 = if (base.strided_limit > 0 and k > 0) base.strided_limit *| k else if (base.strided_limit > 0) std.math.maxInt(u32) else 0;
    return .{
        .axes = base.axes,
        .scaled = base.axes,
        .scaled_key = sk,
        .scaled_key_pow2 = p2,
        .bit_permuted = base.bit_permuted,
        .min_stride = ms,
        .strided_limit = sl,
    };
}

pub fn combineMul(a: Dep, b: Dep, l_const: ?i128, r_const: ?i128) Dep {
    const l_is_one = l_const != null and l_const.? == 1;
    const r_is_one = r_const != null and r_const.? == 1;
    const l_pow2 = isPow2Const(l_const);
    const r_pow2 = isPow2Const(r_const);
    if (b.isInvariant()) {
        if (a.axes != 0) return scaleAxisByConst(a, r_const, r_is_one, r_pow2);
        const sk = if (r_is_one) a.scaled_key else (a.scaled_key orelse a.src_var);
        const p2 = sk != null and ((r_is_one and a.scaled_key_pow2) or (!r_is_one and r_pow2 and (a.scaled_key == null or a.scaled_key_pow2)));
        if (a.collapsed) return .{ .collapsed = true, .scaled_key = sk, .scaled_key_pow2 = p2 };
        if (a.loop_var) return .{ .loop_var = true, .scaled_key = sk, .scaled_key_pow2 = p2 };
        if (a.unique) return .{ .unique = true, .unique_scaled = a.unique_scaled or !r_is_one };
        if (a.atomic_key != null) return .{ .atomic_key = a.atomic_key };
        return Dep.INV;
    }
    if (a.isInvariant()) {
        if (b.axes != 0) return scaleAxisByConst(b, l_const, l_is_one, l_pow2);
        const sk = if (l_is_one) b.scaled_key else (b.scaled_key orelse b.src_var);
        const p2 = sk != null and ((l_is_one and b.scaled_key_pow2) or (!l_is_one and l_pow2 and (b.scaled_key == null or b.scaled_key_pow2)));
        if (b.collapsed) return .{ .collapsed = true, .scaled_key = sk, .scaled_key_pow2 = p2 };
        if (b.loop_var) return .{ .loop_var = true, .scaled_key = sk, .scaled_key_pow2 = p2 };
        if (b.unique) return .{ .unique = true, .unique_scaled = b.unique_scaled or !l_is_one };
        if (b.atomic_key != null) return .{ .atomic_key = b.atomic_key };
        return Dep.INV;
    }
    if (a.isLaneUniform() and b.isLaneUniform()) return .{ .loop_var = true };
    return Dep.COLLAPSED;
}

pub fn emitRace(
    gpa: std.mem.Allocator,
    source: []const u8,
    act: *const aw.ActionView,
    proof: *report_mod.ActionProof,
    report: *report_mod.ProofReport,
    tbl_raw: []const u8,
    col_raw: []const u8,
    sp: aw.Span,
    scalar: bool,
    dep: Dep,
) error{OutOfMemory}!void {
    const tbl = act.findTableParam(tbl_raw);
    const tname = try report.dupeStr(gpa, if (tbl) |t| t.name else tbl_raw);
    const cname = try report.dupeStr(gpa, col_raw);
    const kind: []const u8 = if (scalar) "scalar " else "";
    const msg = try report.allocStr(
        gpa,
        "advisory: non-atomic {s}write to `{s}.{s}` in `@compute fn {s}` may race across GPU invocations",
        .{ kind, tname, cname, proof.name },
    );
    const ce = if (scalar)
        "all GPU invocations write the same scalar storage address"
    else if (dep.collapsed)
        "write index collapses multiple invocation ids onto the same slot"
    else if (dep.atomic_key != null)
        "per-batch atomic slot is not paired with a scaled batch offset"
    else if (dep.axes != 0)
        "write index does not cover every invocation-id axis in this multi-dimensional kernel"
    else
        "write index does not depend on invocation id (shared across all GPU threads)";
    try report.emitDiag(
        gpa,
        source,
        proof,
        sp,
        "W_PROVER_COMPUTE_RACE",
        msg,
        ce,
        "Index the store injectively across all invocation-id axes (e.g. `gid`, `x + y * W`), guard with `if gid == 0`, or use `atomic_add`.",
    );
}

pub fn isCollapsingCall(name: []const u8) bool {
    const fns = [_][]const u8{ "abs", "min", "max", "clamp", "sign", "floor", "ceil", "round", "trunc" };
    for (fns) |f| if (std.mem.eql(u8, name, f)) return true;
    return false;
}

pub fn isPreservingCast(name: []const u8) bool {
    return std.mem.eql(u8, name, "u32") or std.mem.eql(u8, name, "i32") or
        std.mem.eql(u8, name, "u64") or std.mem.eql(u8, name, "i64");
}

pub fn sameIdent(source: []const u8, tokens: *const TokenList, a: aw.TokRange, b: aw.TokRange) bool {
    const tags = tokens.items(.tag);
    return a.start + 1 == a.end and b.start + 1 == b.end and syntax.isContextualIdent(tags[a.start]) and syntax.isContextualIdent(tags[b.start]) and
        std.mem.eql(u8, lexer.sliceOf(source, tokens, a.start), lexer.sliceOf(source, tokens, b.start));
}

pub fn trimTrailingComma(tags: []const lexer.Tag, raw: aw.TokRange) aw.TokRange {
    const r = ts.trimRange(tags, raw);
    if (r.isEmpty() or tags[r.end - 1] != .comma) return r;
    return ts.trimRange(tags, .{ .start = r.start, .end = r.end - 1 });
}

/// Parses an integer constant expression, unwrapping outer parens and integer casts (`u32(1)`, `1u`, `1`).
pub fn parseConstInt(source: []const u8, tokens: *const TokenList, range: aw.TokRange) ?i128 {
    const tags = tokens.items(.tag);
    var r = ts.stripOuterParens(tags, range);
    if (r.isEmpty()) return null;
    if (tags[r.start] == .ident) {
        const n1 = ts.skipComments(tags, r.start + 1, r.end);
        if (n1 < r.end and tags[n1] == .l_paren) {
            if (tu.findMatchingParen(tags, n1, r.end)) |rp| {
                if (ts.skipComments(tags, rp + 1, r.end) == r.end and isPreservingCast(lexer.sliceOf(source, tokens, r.start))) {
                    return parseConstInt(source, tokens, trimTrailingComma(tags, .{ .start = n1 + 1, .end = rp }));
                }
            }
        }
    }
    var negate = false;
    if (tags[r.start] == .minus) {
        negate = true;
        r = ts.trimRange(tags, .{ .start = r.start + 1, .end = r.end });
    }
    if (r.start + 1 != r.end or tags[r.start] != .number) return null;
    return ts.parseIntLiteral(lexer.sliceOf(source, tokens, r.start), negate);
}

pub fn isLit(source: []const u8, tokens: *const TokenList, range: aw.TokRange, want: i128) bool {
    return (parseConstInt(source, tokens, range) orelse return false) == want;
}

pub fn isPow2Lit(source: []const u8, tokens: *const TokenList, range: aw.TokRange) bool {
    const v = parseConstInt(source, tokens, range) orelse return false;
    return v >= 2 and (v & (v - 1)) == 0;
}

pub fn invalidateDepsKey(deps: *[aw.MAX_VARS]Dep, count: u16, vid: aw.VarId) bool {
    var changed = false;
    for (0..count) |k| {
        if (deps[k].atomic_key == vid) {
            deps[k] = Dep.COLLAPSED;
            changed = true;
        }
        if (deps[k].scaled_key == vid) {
            deps[k].scaled_key = null;
            deps[k].scaled_key_pow2 = false;
            changed = true;
        }
    }
    return changed;
}

pub fn applyCompoundAssign(
    source: []const u8,
    tokens: *const TokenList,
    kind: ts.AssignKind,
    cur: Dep,
    rd_val: Dep,
    rhs_r: aw.TokRange,
) Dep {
    return (switch (kind) {
        .eq => rd_val,
        .add => combineAdd(cur, rd_val, true),
        .bit_xor => combineBitXor(cur, rd_val),
        .bit_or => combineBitOr(cur, rd_val, false, isLit(source, tokens, rhs_r, 0)),
        .sub => combineAdd(cur, rd_val, false),
        .mul => if (isLit(source, tokens, rhs_r, 0)) Dep.INV else combineMul(cur, rd_val, null, parseConstInt(source, tokens, rhs_r)),
        .div => if (cur.isInvariant() and rd_val.isInvariant()) Dep.INV else if (cur.isLaneUniform() and rd_val.isLaneUniform()) Dep{ .loop_var = true } else if (cur.collapsed or !rd_val.isInvariant() or (cur.hasLaneInfo() and !isLit(source, tokens, rhs_r, 1))) Dep.COLLAPSED else cur,
        .rem => if (isLit(source, tokens, rhs_r, 1) or (cur.isInvariant() and rd_val.isInvariant())) Dep.INV else if (cur.isLaneUniform() and rd_val.isLaneUniform()) Dep{ .loop_var = true } else Dep.COLLAPSED,
        .bit_and => if (isLit(source, tokens, rhs_r, 0) or (cur.isInvariant() and rd_val.isInvariant())) Dep.INV else if (cur.isLaneUniform() and rd_val.isLaneUniform()) Dep{ .loop_var = true } else Dep.COLLAPSED,
        .shr => if (cur.isInvariant() and rd_val.isInvariant()) Dep.INV else if (cur.isLaneUniform() and rd_val.isLaneUniform()) Dep{ .loop_var = true } else if (cur.collapsed or !rd_val.isInvariant() or (cur.hasLaneInfo() and !isLit(source, tokens, rhs_r, 0))) Dep.COLLAPSED else cur,
        .shl => if (cur.isInvariant() and rd_val.isInvariant()) Dep.INV else if (cur.isLaneUniform() and rd_val.isLaneUniform()) Dep{ .loop_var = true } else if (cur.collapsed or !rd_val.isInvariant()) Dep.COLLAPSED else if (cur.unique) Dep{ .unique = true, .unique_scaled = cur.unique_scaled or !isLit(source, tokens, rhs_r, 0) } else if (cur.axes != 0 and !isLit(source, tokens, rhs_r, 0)) scaleAxisByConst(cur, shiftStride(parseConstInt(source, tokens, rhs_r)), false, true) else cur,
    }).withoutSrc();
}

pub fn shiftStride(k_opt: ?i128) ?i128 {
    const k = k_opt orelse return null;
    if (k <= 0 or k >= 31) return null;
    return @as(i128, 1) << @intCast(k);
}

pub const OpHit = struct { idx: usize, tag: Tag };
pub fn findTopOp(source: []const u8, tokens: *const TokenList, range: aw.TokRange, mode: enum { bit_or_xor, shift, mul_div }) ?OpHit {
    const tags = tokens.items(.tag);
    var depth: usize = 0;
    var found: ?OpHit = null;
    for (range.start..range.end) |i| {
        if (tags[i] == .l_paren or tags[i] == .l_bracket or tags[i] == .l_brace) {
            depth += 1;
            continue;
        }
        if (tags[i] == .r_paren or tags[i] == .r_bracket or tags[i] == .r_brace) {
            depth -|= 1;
            continue;
        }
        if (depth != 0) continue;
        switch (mode) {
            .bit_or_xor => if (tags[i] == .pipe or tags[i] == .caret) return .{ .idx = i, .tag = tags[i] },
            .shift => if (ts.isShiftLeft(tokens, i, range.end)) return .{ .idx = i, .tag = .lt } else if (ts.isShiftRight(tokens, i, range.end)) return .{ .idx = i, .tag = .gt },
            .mul_div => if (tags[i] == .star or tags[i] == .slash or ts.isModTok(source, tokens, i, range.end)) {
                found = .{ .idx = i, .tag = tags[i] };
            },
        }
    }
    return found;
}
