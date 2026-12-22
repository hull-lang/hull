//! Pure Layer 1 Advisory GPU Write-Injectivity Warning Checker (`race_check.zig`).
//! Emits non-blocking advisory warning `W_PROVER_COMPUTE_RACE` when a non-atomic table
//! write in a `@compute fn` appears non-injective across invocation ids (constant, scalar,
//! loop-only, masked `&`, modulo `%`, `abs`/`min`/`max`/`clamp`, unscaled 2D/3D `x + y`,
//! missing axis, or collapsed `/` / `>>`), while allowing single-lane guards (`if gid == 0`)
//! and `atomic_add`. This is an advisory heuristic, not a formal race-freedom proof: it does
//! not analyze read/write races, aliasing across multiple stores, indirect permutation
//! uniqueness, or writes inside helper calls. Zero I/O, zero external deps.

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
const Err = error{OutOfMemory};

const Dep = struct {
    /// Bitmask of gid axes (bit 0 = x, bit 1 = y, bit 2 = z) represented injectively.
    axes: u3 = 0,
    /// Subset of `axes` scaled by a non-unit factor (stride != 0, 1 or left shift > 0).
    scaled: u3 = 0,
    /// Set when a many-to-one op (`%`, `&`, `/`, `>>`, `abs`, `x + y`, `x * y`, ...) collapses lanes.
    collapsed: bool = false,

    const INV: Dep = .{};
    const COLLAPSED: Dep = .{ .collapsed = true };

    fn isInvariant(self: Dep) bool {
        return self.axes == 0 and !self.collapsed;
    }
};

const RaceCtx = struct {
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    act: *const aw.ActionView,
    proof: *report_mod.ActionProof,
    report: *report_mod.ProofReport,
    deps: [aw.MAX_VARS]Dep,
    required_axes: u3 = 0,
    fixed_axes: u3 = 0,

    fn isInjectiveForScope(self: *const RaceCtx, dep: Dep) bool {
        const req = self.required_axes & ~self.fixed_axes;
        if (req == 0) return true;
        return !dep.collapsed and (dep.axes & req) == req;
    }

    fn evalDep(self: *const RaceCtx, range: aw.TokRange) Dep {
        const tags = self.tokens.items(.tag);
        const r = ts.stripOuterParens(tags, range);
        if (r.isEmpty()) return Dep.INV;

        if (findTopOp(self.source, self.tokens, r, .bit_or_xor)) |op| {
            const l = ts.trimRange(tags, .{ .start = r.start, .end = op.idx });
            const rhs = ts.trimRange(tags, .{ .start = op.idx + 1, .end = r.end });
            if (tags[op.idx] == .caret and sameIdent(self.source, self.tokens, l, rhs)) return Dep.INV;
            return combineAdd(self.evalDep(l), self.evalDep(rhs));
        }
        if (ts.findTopLevelTag(tags, r, .amp)) |op_i| {
            const l = ts.trimRange(tags, .{ .start = r.start, .end = op_i });
            const rhs = ts.trimRange(tags, .{ .start = op_i + 1, .end = r.end });
            if (isLit(self.source, self.tokens, l, 0) or isLit(self.source, self.tokens, rhs, 0)) return Dep.INV;
            const ld = self.evalDep(l);
            const rd = self.evalDep(rhs);
            return if (!ld.isInvariant() or !rd.isInvariant()) Dep.COLLAPSED else Dep.INV;
        }
        if (findTopOp(self.source, self.tokens, r, .shift)) |op| {
            const l = ts.trimRange(tags, .{ .start = r.start, .end = op.idx });
            const rhs = ts.trimRange(tags, .{ .start = op.idx + 2, .end = r.end });
            const ld = self.evalDep(l);
            if (ld.collapsed) return Dep.COLLAPSED;
            if (op.tag == .gt) {
                return if (ld.axes != 0 and !isLit(self.source, self.tokens, rhs, 0)) Dep.COLLAPSED else ld;
            }
            if (ld.axes != 0 and !isLit(self.source, self.tokens, rhs, 0)) {
                return .{ .axes = ld.axes, .scaled = ld.axes };
            }
            return ld;
        }
        if (ts.findTopLevelAddSub(self.tokens, r)) |as| {
            const l = ts.trimRange(tags, .{ .start = r.start, .end = as.idx });
            const rhs = ts.trimRange(tags, .{ .start = as.idx + 1, .end = r.end });
            if (!as.is_add and sameIdent(self.source, self.tokens, l, rhs)) return Dep.INV;
            return combineAdd(self.evalDep(l), self.evalDep(rhs));
        }
        if (findTopOp(self.source, self.tokens, r, .mul_div)) |op| {
            const l = ts.trimRange(tags, .{ .start = r.start, .end = op.idx });
            const rhs = ts.trimRange(tags, .{ .start = op.idx + 1, .end = r.end });
            const ld = self.evalDep(l);
            return switch (op.tag) {
                .star => blk: {
                    if (isLit(self.source, self.tokens, l, 0) or isLit(self.source, self.tokens, rhs, 0)) break :blk Dep.INV;
                    break :blk combineMul(
                        ld,
                        self.evalDep(rhs),
                        isLit(self.source, self.tokens, l, 1),
                        isLit(self.source, self.tokens, rhs, 1),
                    );
                },
                .slash => if (ld.collapsed or (ld.axes != 0 and !isLit(self.source, self.tokens, rhs, 1))) Dep.COLLAPSED else ld,
                else => if (isLit(self.source, self.tokens, rhs, 1)) Dep.INV else if (!ld.isInvariant()) Dep.COLLAPSED else Dep.INV,
            };
        }
        if (tags[r.start] == .minus or tags[r.start] == .plus) return self.evalDep(.{ .start = r.start + 1, .end = r.end });
        if (!tu.isWordTag(tags[r.start])) return Dep.INV;

        const n1 = ts.skipComments(tags, r.start + 1, r.end);
        if (n1 < r.end and tags[n1] == .l_paren) {
            if (tu.findMatchingParen(tags, n1, r.end)) |rp| {
                if (ts.skipComments(tags, rp + 1, r.end) == r.end) {
                    const fname = lexer.sliceOf(self.source, self.tokens, r.start);
                    return self.evalCallDep(fname, .{ .start = n1 + 1, .end = rp });
                }
            }
        }
        if (n1 < r.end and tags[n1] == .dot) {
            const n2 = ts.skipComments(tags, n1 + 1, r.end);
            if (n2 < r.end and tu.isWordTag(tags[n2])) {
                const n3 = ts.skipComments(tags, n2 + 1, r.end);
                if (n3 < r.end and tags[n3] == .l_bracket) {
                    if (ts.findMatchingBracket(tags, n3, r.end)) |rb| {
                        return self.evalDep(.{ .start = n3 + 1, .end = rb });
                    }
                }
            }
            return Dep.INV;
        }
        if (n1 == r.end and tags[r.start] == .ident) {
            if (self.act.findVar(lexer.sliceOf(self.source, self.tokens, r.start))) |vid| return self.deps[vid];
        }
        return Dep.INV;
    }

    fn evalCallDep(self: *const RaceCtx, fname: []const u8, args: aw.TokRange) Dep {
        const tags = self.tokens.items(.tag);
        const collapsing = isCollapsingCall(fname);
        var axes: u3 = 0;
        var scaled: u3 = 0;
        var gid_args: u32 = 0;
        var pos = args.start;
        while (pos < args.end) {
            const comma = ts.findTopLevelTag(tags, .{ .start = pos, .end = args.end }, .comma) orelse args.end;
            const arg_dep = self.evalDep(.{ .start = pos, .end = comma });
            if (arg_dep.collapsed) return Dep.COLLAPSED;
            if (arg_dep.axes != 0) {
                if (collapsing) return Dep.COLLAPSED;
                axes |= arg_dep.axes;
                scaled |= arg_dep.scaled;
                gid_args += 1;
            }
            pos = if (comma < args.end) comma + 1 else args.end;
        }
        if (gid_args >= 2) scaled = axes;
        return .{ .axes = axes, .scaled = scaled };
    }

    fn extractFixedAxes(self: *const RaceCtx, cond_raw: aw.TokRange) u3 {
        const tags = self.tokens.items(.tag);
        const cond = ts.stripOuterParens(tags, cond_raw);
        if (cond.isEmpty()) return 0;
        if (ts.findTopLevelTag(tags, cond, .kw_or) != null) return 0;
        var fixed: u3 = 0;
        var pos = cond.start;
        while (pos < cond.end) {
            const sep = ts.findTopLevelTag(tags, .{ .start = pos, .end = cond.end }, .kw_and) orelse cond.end;
            const clause = ts.stripOuterParens(tags, .{ .start = pos, .end = sep });
            if (ts.findTopLevelCmp(self.tokens, clause)) |cmp| {
                if (cmp.op == .eq) {
                    const ld = self.evalDep(.{ .start = clause.start, .end = cmp.idx });
                    const rd = self.evalDep(.{ .start = cmp.idx + 1, .end = clause.end });
                    if (!ld.collapsed and @popCount(ld.axes) == 1 and rd.isInvariant()) fixed |= ld.axes;
                    if (!rd.collapsed and @popCount(rd.axes) == 1 and ld.isInvariant()) fixed |= rd.axes;
                }
            }
            pos = if (sep < cond.end) sep + 1 else cond.end;
        }
        return fixed;
    }

    fn emitRace(self: *RaceCtx, tbl_raw: []const u8, col_raw: []const u8, sp: aw.Span, scalar: bool, dep: Dep) Err!void {
        const tbl = self.act.findTableParam(tbl_raw);
        const tname = try self.report.dupeStr(self.gpa, if (tbl) |t| t.name else tbl_raw);
        const cname = try self.report.dupeStr(self.gpa, col_raw);
        const kind: []const u8 = if (scalar) "scalar " else "";
        const msg = try self.report.allocStr(
            self.gpa,
            "advisory: non-atomic {s}write to `{s}.{s}` in `@compute fn {s}` may race across GPU invocations",
            .{ kind, tname, cname, self.proof.name },
        );
        const ce = if (scalar)
            "all GPU invocations write the same scalar storage address"
        else if (dep.collapsed)
            "write index collapses multiple invocation ids onto the same slot"
        else if (dep.axes != 0)
            "write index does not cover every invocation-id axis in this multi-dimensional kernel"
        else
            "write index does not depend on invocation id (shared across all GPU threads)";
        try self.report.emitDiag(
            self.gpa,
            self.source,
            self.proof,
            sp,
            "W_PROVER_COMPUTE_RACE",
            msg,
            ce,
            "Index the store injectively across all invocation-id axes (e.g. `gid`, `x + y * W`), guard with `if gid == 0`, or use `atomic_add`.",
        );
    }

    fn walkRange(self: *RaceCtx, range: aw.TokRange) Err!void {
        const tags = self.tokens.items(.tag);
        var pos = range.start;
        while (pos < range.end) {
            pos = ts.skipComments(tags, pos, range.end);
            if (pos >= range.end) break;
            switch (tags[pos]) {
                .kw_let, .kw_mut => pos = self.scanLet(pos, range.end),
                .kw_for => pos = try self.scanFor(pos, range.end),
                .kw_if => pos = try self.scanIf(pos, range.end),
                .ident => pos = try self.scanIdent(pos, range.end),
                .l_brace => {
                    const rb = tu.findMatchingBrace(tags, pos, range.end) orelse {
                        pos += 1;
                        continue;
                    };
                    try self.walkRange(.{ .start = pos + 1, .end = rb });
                    pos = rb + 1;
                },
                else => pos += 1,
            }
        }
    }

    fn scanLet(self: *RaceCtx, start: usize, limit: usize) usize {
        const tags = self.tokens.items(.tag);
        var p = ts.skipComments(tags, start + 1, limit);
        if (tags[start] == .kw_let and p < limit and tags[p] == .kw_mut) p = ts.skipComments(tags, p + 1, limit);
        if (p >= limit or tags[p] != .ident) return p;
        const vname = lexer.sliceOf(self.source, self.tokens, p);
        p = ts.skipComments(tags, p + 1, limit);
        if (p < limit and tags[p] == .colon) {
            p = ts.skipComments(tags, p + 1, limit);
            if (p < limit and tu.isWordTag(tags[p])) p = ts.skipComments(tags, p + 1, limit);
        }
        if (p >= limit or tags[p] != .eq) return p;
        const rhs = ts.skipComments(tags, p + 1, limit);
        const end = ts.findLineEnd(self.source, self.tokens, rhs, limit);
        if (self.act.findVar(vname)) |vid| self.deps[vid] = self.evalDep(.{ .start = rhs, .end = end });
        return end;
    }

    fn scanFor(self: *RaceCtx, start: usize, limit: usize) Err!usize {
        const tags = self.tokens.items(.tag);
        const iv_tok = ts.skipComments(tags, start + 1, limit);
        const lb = ts.findBraceAtDepth0(tags, iv_tok, limit) orelse return limit;
        const rb = tu.findMatchingBrace(tags, lb, limit) orelse return limit;
        if (iv_tok < lb and tags[iv_tok] == .ident) {
            if (self.act.findVar(lexer.sliceOf(self.source, self.tokens, iv_tok))) |vid| {
                self.deps[vid] = self.evalDep(.{ .start = iv_tok + 1, .end = lb });
            }
        }
        try self.walkRange(.{ .start = lb + 1, .end = rb });
        return rb + 1;
    }

    fn scanIf(self: *RaceCtx, start: usize, limit: usize) Err!usize {
        const tags = self.tokens.items(.tag);
        const lb = ts.findBraceAtDepth0(tags, start + 1, limit) orelse return limit;
        const rb = tu.findMatchingBrace(tags, lb, limit) orelse return limit;
        const cond_fixed = self.extractFixedAxes(.{ .start = start + 1, .end = lb });
        const prev_fixed = self.fixed_axes;
        self.fixed_axes |= cond_fixed;
        try self.walkRange(.{ .start = lb + 1, .end = rb });
        self.fixed_axes = prev_fixed;
        var p = ts.skipComments(tags, rb + 1, limit);
        if (p >= limit or tags[p] != .kw_else) return p;
        p = ts.skipComments(tags, p + 1, limit);
        if (p < limit and tags[p] == .kw_if) return self.scanIf(p, limit);
        if (p < limit and tags[p] == .l_brace) {
            const erb = tu.findMatchingBrace(tags, p, limit) orelse return limit;
            try self.walkRange(.{ .start = p + 1, .end = erb });
            return erb + 1;
        }
        return p;
    }

    fn scanIdent(self: *RaceCtx, tok: usize, limit: usize) Err!usize {
        const tags = self.tokens.items(.tag);
        const name = lexer.sliceOf(self.source, self.tokens, tok);
        const n1 = ts.skipComments(tags, tok + 1, limit);
        if (std.mem.eql(u8, name, "while") and n1 < limit and tags[n1] != .dot) {
            if (ts.findBraceAtDepth0(tags, n1, limit)) |lb| {
                const rb = tu.findMatchingBrace(tags, lb, limit) orelse return limit;
                try self.walkRange(.{ .start = lb + 1, .end = rb });
                return rb + 1;
            }
        }
        if (n1 < limit and tags[n1] == .dot) {
            const n2 = ts.skipComments(tags, n1 + 1, limit);
            if (n2 < limit and tu.isWordTag(tags[n2])) {
                const col_name = lexer.sliceOf(self.source, self.tokens, n2);
                const n3 = ts.skipComments(tags, n2 + 1, limit);
                if (n3 < limit and tags[n3] == .l_bracket) {
                    if (ts.findMatchingBracket(tags, n3, limit)) |rb| {
                        var op_i = ts.skipComments(tags, rb + 1, limit);
                        if (aw.skipVecField(tags, op_i, limit)) |vf| op_i = ts.skipComments(tags, vf + 1, limit);
                        if (ts.matchAssignOp(self.source, self.tokens, op_i, limit)) |am| {
                            const idx_r: aw.TokRange = .{ .start = n3 + 1, .end = rb };
                            const dep = self.evalDep(idx_r);
                            if (!self.isInjectiveForScope(dep)) {
                                try self.emitRace(name, col_name, ts.spanOfRange(self.source, self.tokens, idx_r), false, dep);
                            }
                            return ts.findLineEnd(self.source, self.tokens, am.next_tok, limit);
                        }
                    }
                } else {
                    const op_i = if (aw.skipVecField(tags, n3, limit)) |vf| ts.skipComments(tags, vf + 1, limit) else n3;
                    if (ts.matchAssignOp(self.source, self.tokens, op_i, limit)) |am| {
                        if ((self.required_axes & ~self.fixed_axes) != 0) {
                            try self.emitRace(name, col_name, ts.spanOfTok(self.source, self.tokens, n2), true, Dep.INV);
                        }
                        return ts.findLineEnd(self.source, self.tokens, am.next_tok, limit);
                    }
                }
            }
        }
        if (ts.matchAssignOp(self.source, self.tokens, n1, limit)) |am| {
            const end = ts.findLineEnd(self.source, self.tokens, am.next_tok, limit);
            if (self.act.findVar(name)) |vid| {
                const rhs_r: aw.TokRange = .{ .start = am.next_tok, .end = end };
                const cur = self.deps[vid];
                const rd = self.evalDep(rhs_r);
                self.deps[vid] = switch (am.kind) {
                    .eq => rd,
                    .add, .sub, .bit_or, .bit_xor => combineAdd(cur, rd),
                    .mul => if (isLit(self.source, self.tokens, rhs_r, 0)) Dep.INV else combineMul(cur, rd, false, isLit(self.source, self.tokens, rhs_r, 1)),
                    .div => if (cur.collapsed or (cur.axes != 0 and !isLit(self.source, self.tokens, rhs_r, 1))) Dep.COLLAPSED else cur,
                    .rem => if (isLit(self.source, self.tokens, rhs_r, 1)) Dep.INV else if (!cur.isInvariant()) Dep.COLLAPSED else Dep.INV,
                    .bit_and => if (isLit(self.source, self.tokens, rhs_r, 0)) Dep.INV else if (!cur.isInvariant() or !rd.isInvariant()) Dep.COLLAPSED else Dep.INV,
                    .shr => if (cur.collapsed or (cur.axes != 0 and !isLit(self.source, self.tokens, rhs_r, 0))) Dep.COLLAPSED else cur,
                    .shl => if (cur.collapsed) Dep.COLLAPSED else if (cur.axes != 0 and !isLit(self.source, self.tokens, rhs_r, 0)) .{ .axes = cur.axes, .scaled = cur.axes } else cur,
                };
            }
            return end;
        }
        return ts.findLineEnd(self.source, self.tokens, tok + 1, limit);
    }
};

pub fn checkComputeRaces(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, act: *const aw.ActionView, proof: *report_mod.ActionProof, report: *report_mod.ProofReport) Err!void {
    var ctx: RaceCtx = .{
        .gpa = gpa,
        .source = source,
        .tokens = &unit.tokens,
        .act = act,
        .proof = proof,
        .report = report,
        .deps = [_]Dep{Dep.INV} ** aw.MAX_VARS,
    };
    var gid_bit: u3 = 1;
    for (0..act.var_count) |vi| {
        if (!act.isGidVar(@intCast(vi))) continue;
        ctx.deps[vi] = .{ .axes = gid_bit };
        ctx.required_axes |= gid_bit;
        if (gid_bit == 4) break;
        gid_bit <<= 1;
    }
    try ctx.walkRange(act.body);
}

fn isCollapsingCall(name: []const u8) bool {
    const fns = [_][]const u8{ "abs", "min", "max", "clamp", "sign", "floor", "ceil", "round", "trunc" };
    for (fns) |f| if (std.mem.eql(u8, name, f)) return true;
    return false;
}

fn combineAdd(a: Dep, b: Dep) Dep {
    if (a.collapsed or b.collapsed) return Dep.COLLAPSED;
    if (a.axes == 0) return b;
    if (b.axes == 0) return a;
    if ((a.axes & b.axes) != 0) return Dep.COLLAPSED;
    const axes = a.axes | b.axes;
    const scaled = a.scaled | b.scaled;
    const unscaled = axes & ~scaled;
    if (@popCount(unscaled) > 1) return Dep.COLLAPSED;
    return .{ .axes = axes, .scaled = scaled };
}

fn combineMul(a: Dep, b: Dep, l_is_one: bool, r_is_one: bool) Dep {
    if (a.collapsed or b.collapsed) return Dep.COLLAPSED;
    if (a.axes != 0 and b.axes != 0) return Dep.COLLAPSED;
    if (a.axes != 0) return .{ .axes = a.axes, .scaled = if (r_is_one) a.scaled else a.axes };
    if (b.axes != 0) return .{ .axes = b.axes, .scaled = if (l_is_one) b.scaled else b.axes };
    return Dep.INV;
}

fn sameIdent(source: []const u8, tokens: *const TokenList, a: aw.TokRange, b: aw.TokRange) bool {
    const tags = tokens.items(.tag);
    return a.start + 1 == a.end and b.start + 1 == b.end and tags[a.start] == .ident and tags[b.start] == .ident and
        std.mem.eql(u8, lexer.sliceOf(source, tokens, a.start), lexer.sliceOf(source, tokens, b.start));
}

fn isLit(source: []const u8, tokens: *const TokenList, range: aw.TokRange, want: i128) bool {
    const tags = tokens.items(.tag);
    const r = ts.stripOuterParens(tags, range);
    return r.start + 1 == r.end and tags[r.start] == .number and
        (ts.parseIntLiteral(lexer.sliceOf(source, tokens, r.start), false) orelse return false) == want;
}

const OpHit = struct { idx: usize, tag: Tag };
fn findTopOp(source: []const u8, tokens: *const TokenList, range: aw.TokRange, mode: enum { bit_or_xor, shift, mul_div }) ?OpHit {
    const tags = tokens.items(.tag);
    var depth: usize = 0;
    var found: ?OpHit = null;
    for (range.start..range.end) |i| {
        if (tags[i] == .l_paren or tags[i] == .l_bracket) {
            depth += 1;
            continue;
        }
        if (tags[i] == .r_paren or tags[i] == .r_bracket) {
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
