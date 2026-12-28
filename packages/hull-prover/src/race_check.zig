//! Pure Layer 1 Advisory GPU Write-Injectivity Warning Checker (`race_check.zig`).
//! Emits non-blocking advisory warning `W_PROVER_COMPUTE_RACE` when a non-atomic table
//! write in a `@compute fn` appears non-injective across invocation ids (constant, scalar,
//! loop-only, masked `&`, modulo `%`, `abs`/`min`/`max`/`clamp`, unscaled 2D/3D `x + y`,
//! missing axis, or collapsed `/` / `>>`), while allowing single-lane guards (`if gid == 0`),
//! `atomic_add`, globally unique `atomic_add(..., k>=1)` slots (`slot`, `base + slot`),
//! and per-batch keyed compaction (`batch * stride + local_slot`). Zero I/O, zero external deps.

const std = @import("std");
const syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");
const aw = @import("ast_walk.zig");
const rd = @import("race_dep.zig");
const re = @import("race_eval.zig");
const rl = @import("race_loops.zig");
const report_mod = @import("report.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const tu = slab_ir.tok_util;
const ts = aw.ts;
const Dep = rd.Dep;
const FloatMask = report_mod.FloatMask;
const Err = error{OutOfMemory};

const ScopeEntry = struct { vid: aw.VarId, dep: Dep };

inline fn setMaskBit(mask: *FloatMask, vid: aw.VarId) void {
    mask[vid >> 6] |= (@as(u64, 1) << @intCast(vid & 63));
}

inline fn hasMaskBit(mask: FloatMask, vid: usize) bool {
    return (mask[vid >> 6] & (@as(u64, 1) << @intCast(vid & 63))) != 0;
}

const RaceCtx = struct {
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    act: *const aw.ActionView,
    proof: *report_mod.ActionProof,
    report: *report_mod.ProofReport,
    deps: [aw.MAX_VARS]Dep,
    axis_domain: [3]u32 = .{ 0, 0, 0 },
    required_axes: u3 = 0,
    fixed_axes: u3 = 0,
    unbounded_wg: bool = false,
    written_mask: ?*FloatMask = null,
    emit_warnings: bool = true,
    scope_stack: [aw.MAX_VARS * 2]ScopeEntry = undefined,
    scope_len: usize = 0,
    scope_depth: u16 = 0,
    cur_scope_mark: usize = 0,
    written_scope_mark: usize = 0,
    loop_scope_mark: usize = 0,
    scope_overflowed: bool = false,
    loop_depth: u16 = 0,
    nonuniform_depth: u16 = 0,
    loop_nonuniform_break: bool = false,
    loop_break_deps: ?*[aw.MAX_VARS]Dep = null,
    loop_break_has: bool = false,
    loop_cont_deps: ?*[aw.MAX_VARS]Dep = null,
    loop_cont_has: bool = false,

    pub fn isInjectiveForScope(self: *const RaceCtx, dep: Dep, is_workgroup_tbl: bool) bool {
        if (!is_workgroup_tbl) {
            if (self.unbounded_wg) return dep.unique and !dep.collapsed;
            if (dep.strided_limit > 0) return false;
        }
        const req = self.required_axes & ~self.fixed_axes;
        if (req == 0) return true;
        if (dep.unique and !dep.collapsed) return true;
        return !dep.collapsed and (dep.axes & req) == req;
    }

    fn isShadowedSince(self: *const RaceCtx, mark: usize, vid: aw.VarId) bool {
        for (self.scope_stack[mark..self.scope_len]) |e| if (e.vid == vid) return true;
        return false;
    }

    pub fn markWritten(self: *RaceCtx, vid: aw.VarId) void {
        if (self.written_mask) |m| {
            if (!self.isShadowedSince(self.written_scope_mark, vid)) setMaskBit(m, vid);
        }
    }

    pub fn invalidateKey(self: *RaceCtx, vid: aw.VarId) void {
        _ = rd.invalidateDepsKey(&self.deps, self.act.var_count, vid);
    }

    fn invalidateSavedKey(self: *RaceCtx, vid: aw.VarId) void {
        var i = self.scope_len;
        while (i > 0) {
            i -= 1;
            if (self.scope_stack[i].vid == vid) break;
            if (self.scope_stack[i].dep.atomic_key == vid) self.scope_stack[i].dep = Dep.COLLAPSED;
            if (self.scope_stack[i].dep.scaled_key == vid) {
                self.scope_stack[i].dep.scaled_key = null;
                self.scope_stack[i].dep.scaled_key_pow2 = false;
            }
        }
    }

    fn saveShadowedDep(self: *RaceCtx, vid: aw.VarId) void {
        if (self.scope_depth == 0) return;
        for (self.scope_stack[self.cur_scope_mark..self.scope_len]) |e| if (e.vid == vid) return;
        if (self.scope_len < self.scope_stack.len) {
            self.scope_stack[self.scope_len] = .{ .vid = vid, .dep = self.deps[vid] };
            self.scope_len += 1;
        } else {
            self.scope_overflowed = true;
        }
    }

    pub fn walkScopedRange(self: *RaceCtx, range: aw.TokRange) Err!void {
        const mark = self.scope_len;
        const prev_mark = self.cur_scope_mark;
        self.cur_scope_mark = mark;
        self.scope_depth += 1;
        defer {
            if (self.scope_overflowed) {
                for (0..self.act.var_count) |vi| self.deps[vi] = Dep.COLLAPSED;
            } else {
                var i = self.scope_len;
                while (i > mark) {
                    i -= 1;
                    const e = self.scope_stack[i];
                    self.invalidateKey(e.vid);
                    self.deps[e.vid] = e.dep;
                }
            }
            self.scope_len = mark;
            self.cur_scope_mark = prev_mark;
            self.scope_depth -= 1;
        }
        try self.walkRange(range);
    }

    fn walkRange(self: *RaceCtx, range: aw.TokRange) Err!void {
        const tags = self.tokens.items(.tag);
        var pos = range.start;
        while (pos < range.end) {
            pos = ts.skipComments(tags, pos, range.end);
            if (pos >= range.end) break;
            switch (tags[pos]) {
                .kw_let, .kw_mut => pos = try self.scanLet(pos, range.end),
                .kw_for => pos = try self.scanFor(pos, range.end),
                .kw_if => pos = try self.scanIf(pos, range.end),
                .l_brace => {
                    const rb = tu.findMatchingBrace(tags, pos, range.end) orelse { pos += 1; continue; };
                    try self.walkScopedRange(.{ .start = pos + 1, .end = rb });
                    pos = rb + 1;
                },
                else => if (syntax.isContextualIdent(tags[pos])) {
                    pos = try self.scanIdent(pos, range.end);
                } else {
                    pos += 1;
                },
            }
        }
    }

    fn scanLet(self: *RaceCtx, start: usize, limit: usize) Err!usize {
        const tags = self.tokens.items(.tag);
        var p = ts.skipComments(tags, start + 1, limit);
        if (tags[start] == .kw_let and p < limit and tags[p] == .kw_mut) p = ts.skipComments(tags, p + 1, limit);
        if (p >= limit or !syntax.isContextualIdent(tags[p])) return p;
        const vname = lexer.sliceOf(self.source, self.tokens, p);
        p = ts.skipComments(tags, p + 1, limit);
        if (p < limit and tags[p] == .colon) {
            p = ts.skipComments(tags, p + 1, limit);
            if (p < limit and tu.isWordTag(tags[p])) p = ts.skipComments(tags, p + 1, limit);
        }
        if (p >= limit or tags[p] != .eq) return p;
        const rhs = ts.skipComments(tags, p + 1, limit);
        const end = ts.findLineEnd(self.source, self.tokens, rhs, limit);
        try rl.checkExprGpuFnCalls(self, .{ .start = rhs, .end = end });
        if (self.act.findVar(vname)) |vid| {
            const rhs_dep = re.evalDep(self, .{ .start = rhs, .end = end }).withoutSrc();
            if (self.scope_depth > 0) self.saveShadowedDep(vid) else self.markWritten(vid);
            self.invalidateKey(vid);
            self.deps[vid] = rhs_dep;
        }
        return end;
    }

    fn scanFor(self: *RaceCtx, start: usize, limit: usize) Err!usize {
        const tags = self.tokens.items(.tag);
        const iv_tok = ts.skipComments(tags, start + 1, limit);
        const lb = ts.findBraceAtDepth0(tags, iv_tok, limit) orelse return limit;
        const rb = tu.findMatchingBrace(tags, lb, limit) orelse return limit;
        var iter_vid: ?aw.VarId = null;
        var iter_dep: Dep = .{ .loop_var = true };
        var range_cond: ?aw.TokRange = null;
        var init_uniform = false;
        if (iv_tok < lb and syntax.isContextualIdent(tags[iv_tok])) {
            iter_vid = self.act.findVar(lexer.sliceOf(self.source, self.tokens, iv_tok));
            const in_tok = ts.skipComments(tags, iv_tok + 1, lb);
            const rng_start = if (in_tok < lb and tags[in_tok] == .kw_in) in_tok + 1 else iv_tok + 1;
            if (ts.findTopLevelTag(tags, .{ .start = rng_start, .end = lb }, .dot_dot)) |d| {
                const s_dep = re.evalDep(self, .{ .start = rng_start, .end = d });
                init_uniform = s_dep.isLaneUniform();
                range_cond = .{ .start = d + 1, .end = lb };
                iter_dep = if (!s_dep.collapsed and s_dep.axes != 0 and (s_dep.axes & ~s_dep.scaled) == 0)
                    s_dep.withoutSrc()
                else if (s_dep.collapsed)
                    Dep.COLLAPSED
                else
                    .{ .loop_var = true };
            }
        }
        try rl.walkLoop(self, .{ .start = lb + 1, .end = rb }, range_cond, init_uniform, iter_vid, iter_dep);
        return rb + 1;
    }

    fn scanIf(self: *RaceCtx, start: usize, limit: usize) Err!usize {
        const tags = self.tokens.items(.tag);
        const lb = ts.findBraceAtDepth0(tags, start + 1, limit) orelse return limit;
        const rb = tu.findMatchingBrace(tags, lb, limit) orelse return limit;
        const cond_r: aw.TokRange = .{ .start = start + 1, .end = lb };
        try rl.checkExprGpuFnCalls(self, cond_r);
        const cond_dep = re.evalDep(self, cond_r);
        const cond_uniform = cond_dep.isLaneUniform();
        const cond_fixed = re.extractFixedAxes(self, cond_r);
        const prev_fixed = self.fixed_axes;
        const prev_written = self.written_mask;
        const prev_wmark = self.written_scope_mark;
        var before_deps: [aw.MAX_VARS]Dep = undefined;
        @memcpy(before_deps[0..self.act.var_count], self.deps[0..self.act.var_count]);

        var then_written: FloatMask = report_mod.ZERO_FLOAT_MASK;
        self.fixed_axes |= cond_fixed;
        if (!cond_uniform) self.nonuniform_depth += 1;
        self.written_mask = &then_written;
        self.written_scope_mark = self.scope_len;
        try self.walkScopedRange(.{ .start = lb + 1, .end = rb });
        self.fixed_axes = prev_fixed;
        var then_deps: [aw.MAX_VARS]Dep = undefined;
        @memcpy(then_deps[0..self.act.var_count], self.deps[0..self.act.var_count]);
        @memcpy(self.deps[0..self.act.var_count], before_deps[0..self.act.var_count]);

        var else_written: FloatMask = report_mod.ZERO_FLOAT_MASK;
        self.written_mask = &else_written;
        self.written_scope_mark = self.scope_len;
        var p = ts.skipComments(tags, rb + 1, limit);
        if (p < limit and tags[p] == .kw_else) {
            p = ts.skipComments(tags, p + 1, limit);
            if (p < limit and tags[p] == .kw_if) {
                p = try self.scanIf(p, limit);
            } else if (p < limit and tags[p] == .l_brace) {
                const erb = tu.findMatchingBrace(tags, p, limit) orelse return limit;
                try self.walkScopedRange(.{ .start = p + 1, .end = erb });
                p = erb + 1;
            }
        }
        if (!cond_uniform) self.nonuniform_depth -= 1;
        self.written_mask = prev_written;
        self.written_scope_mark = prev_wmark;
        for (0..self.act.var_count) |vi| {
            if (!hasMaskBit(then_written, vi) and !hasMaskBit(else_written, vi)) {
                self.deps[vi] = before_deps[vi];
                continue;
            }
            self.markWritten(@intCast(vi));
            self.deps[vi] = rd.joinBranchDep(cond_dep, then_deps[vi], self.deps[vi]);
        }
        for (0..self.act.var_count) |vi| {
            if (hasMaskBit(then_written, vi) or hasMaskBit(else_written, vi)) self.invalidateKey(@intCast(vi));
        }
        if (self.scope_overflowed) {
            for (0..self.act.var_count) |vi| self.deps[vi] = Dep.COLLAPSED;
        }
        return p;
    }

    fn scanIdent(self: *RaceCtx, tok: usize, limit: usize) Err!usize {
        const tags = self.tokens.items(.tag);
        const name = lexer.sliceOf(self.source, self.tokens, tok);
        const n1 = ts.skipComments(tags, tok + 1, limit);
        const is_break = std.mem.eql(u8, name, "break");
        if ((is_break or std.mem.eql(u8, name, "continue")) and (n1 >= limit or (tags[n1] != .dot and tags[n1] != .l_paren and ts.matchAssignOp(self.source, self.tokens, n1, limit) == null))) {
            rl.recordLoopJump(self, is_break);
            return n1;
        }
        if (std.mem.eql(u8, name, "while") and n1 < limit and tags[n1] != .dot) {
            if (ts.findBraceAtDepth0(tags, n1, limit)) |lb| {
                const rb = tu.findMatchingBrace(tags, lb, limit) orelse return limit;
                try rl.walkLoop(self, .{ .start = lb + 1, .end = rb }, .{ .start = n1, .end = lb }, true, null, Dep.INV);
                return rb + 1;
            }
        }
        if (n1 < limit and tags[n1] == .l_paren) {
            const end = ts.findLineEnd(self.source, self.tokens, tok + 1, limit);
            try rl.checkExprGpuFnCalls(self, .{ .start = tok, .end = end });
            return end;
        }
        if (n1 < limit and tags[n1] == .dot) {
            const tbl_opt = self.act.findTableParam(name);
            const is_wg = if (tbl_opt) |t| t.is_workgroup else false;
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
                            const end = ts.findLineEnd(self.source, self.tokens, am.next_tok, limit);
                            try rl.checkExprGpuFnCalls(self, .{ .start = am.next_tok, .end = end });
                            const dep = re.evalDep(self, idx_r);
                            if (self.emit_warnings and !self.isInjectiveForScope(dep, is_wg)) {
                                try rd.emitRace(self.gpa, self.source, self.act, self.proof, self.report, name, col_name, ts.spanOfRange(self.source, self.tokens, idx_r), false, dep);
                            }
                            return end;
                        }
                    }
                } else {
                    const op_i = if (aw.skipVecField(tags, n3, limit)) |vf| ts.skipComments(tags, vf + 1, limit) else n3;
                    if (ts.matchAssignOp(self.source, self.tokens, op_i, limit)) |am| {
                        if (self.emit_warnings and ((!is_wg and self.unbounded_wg) or (self.required_axes & ~self.fixed_axes) != 0)) {
                            try rd.emitRace(self.gpa, self.source, self.act, self.proof, self.report, name, col_name, ts.spanOfTok(self.source, self.tokens, n2), true, Dep.INV);
                        }
                        return ts.findLineEnd(self.source, self.tokens, am.next_tok, limit);
                    }
                }
            }
        }
        if (ts.matchAssignOp(self.source, self.tokens, n1, limit)) |am| {
            const end = ts.findLineEnd(self.source, self.tokens, am.next_tok, limit);
            try rl.checkExprGpuFnCalls(self, .{ .start = am.next_tok, .end = end });
            if (self.act.findVar(name)) |vid| {
                const rhs_r: aw.TokRange = .{ .start = am.next_tok, .end = end };
                var cur = self.deps[vid];
                cur.src_var = vid;
                const rd_val = re.evalDep(self, rhs_r);
                self.markWritten(vid);
                self.invalidateKey(vid);
                self.invalidateSavedKey(vid);
                self.deps[vid] = rd.applyCompoundAssign(self.source, self.tokens, am.kind, cur, rd_val, rhs_r);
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
        .unbounded_wg = act.unbounded_wg,
    };
    var gid_bit: u3 = 1;
    for (0..act.var_count) |vi| {
        if (!act.isGidVar(@intCast(vi))) continue;
        ctx.deps[vi] = .{ .axes = gid_bit };
        ctx.axis_domain[@ctz(gid_bit)] = act.var_domain[vi];
        ctx.required_axes |= gid_bit;
        if (gid_bit == 4) break;
        gid_bit <<= 1;
    }
    try ctx.walkRange(act.body);
}
