//! Pure Layer 1 Abstract Interpretation Checker (Pass 18 BCE + Div-Zero + Overflow).
//! Consumes `slab_syntax.ParsedUnit` and `slab_ir.IrModule` directly ("one parse,
//! shared `hull-ir`") with a stack-only `Env` (zero heap allocations during fixed-point
//! iteration) to prove `E_PROVER_OOB`, `E_PROVER_DIV_ZERO`, `E_PROVER_OVERFLOW`,
//! and `E_PROVER_INVARIANT`.

const std = @import("std");
const syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");
const iv = @import("interval.zig");
const aw = @import("ast_walk.zig");
const ts = aw.ts;
const ee = @import("expr_eval.zig");
const typed = @import("typed_ops.zig");
const race = @import("race_check.zig");
const cdiag = @import("checker_diag.zig");
const cloops = @import("checker_loops.zig");
pub const report_mod = @import("report.zig");

const lexer = syntax.lexer;
const tu = slab_ir.tok_util;

pub const Span = report_mod.Span;
pub const Diagnostic = report_mod.Diagnostic;
pub const BceSite = report_mod.BceSite;
pub const ActionProof = report_mod.ActionProof;
pub const ProofOptions = report_mod.ProofOptions;
pub const ProofReport = report_mod.ProofReport;
pub const Env = report_mod.Env;

pub const MAX_WIDEN_STEPS = cloops.MAX_WIDEN_STEPS;
pub const MAX_NARROW_STEPS = cloops.MAX_NARROW_STEPS;

pub fn verifySource(gpa: std.mem.Allocator, source: []const u8) !ProofReport { return verifySourceWithOptions(gpa, source, .{}); }

pub fn verifySourceWithOptions(gpa: std.mem.Allocator, source: []const u8, options: ProofOptions) !ProofReport {
    var unit = try syntax.parseUnit(gpa, source); defer unit.deinit(gpa);
    var ir_mod = try slab_ir.lower(gpa, source, &unit); defer ir_mod.deinit(gpa);
    return verifyModuleWithOptions(gpa, source, &unit, &ir_mod, options);
}

pub fn verifyModule(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, ir_mod: *const slab_ir.IrModule) !ProofReport { return verifyModuleWithOptions(gpa, source, unit, ir_mod, .{}); }

pub fn verifyModuleWithOptions(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, ir_mod: *const slab_ir.IrModule, options: ProofOptions) !ProofReport {
    var report: ProofReport = .{};
    errdefer report.deinit(gpa);
    const kinds = unit.parse.decls.items(.kind);
    const body_starts = unit.parse.decls.items(.body_start_tok);
    var action_idx: usize = 0;
    for (kinds, 0..) |k, di| {
        if (k != .action) continue;
        const air: ?*const slab_ir.dataflow.ActionIr = if (action_idx < ir_mod.actions.items.len and ir_mod.actions.items[action_idx].body_start_tok == body_starts[di]) &ir_mod.actions.items[action_idx] else null;
        action_idx += 1;
        const act = aw.ActionView.fromDecl(source, unit, ir_mod, di, air);
        try report.actions.append(gpa, try proveAction(gpa, source, unit, &act, options, &report));
    }
    return report;
}

pub fn proveAction(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, act: *const aw.ActionView, options: ProofOptions, report: *ProofReport) !ActionProof {
    const owned_name = try report.dupeStr(gpa, act.name);
    var proof: ActionProof = .{ .name = owned_name };
    var ctx: Ctx = .{ .gpa = gpa, .source = source, .tokens = &unit.tokens, .act = act, .options = options, .report = report, .proof = &proof };
    var env: Env = undefined;
    env.reset(act.var_count, &act.param_inits, &act.var_types, act.param_float_mask, act.param_vec3u_mask);
    for (act.requires[0..act.requires_len]) |req| {
        ee.refineContract(&ctx, &env, req);
        if (!env.reachable) break;
    }
    if (env.reachable) try ctx.execBlock(&env, act.body, true);
    if (env.reachable and act.ensures_len > 0) try ctx.verifyEnsures(&env, act.span);
    if (act.is_compute and !act.skip_race_check) try race.checkComputeRaces(gpa, source, unit, act, &proof, report);
    return proof;
}

const Ctx = struct {
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const lexer.TokenList,
    act: *const aw.ActionView,
    options: ProofOptions,
    report: *ProofReport,
    proof: *ActionProof,
    break_env: ?*Env = null,
    continue_env: ?*Env = null,
    scope_stack: [report_mod.MAX_VARS * 2]report_mod.ScopeEntry = undefined,
    scope_len: usize = 0,
    scope_depth: u16 = 0,
    cur_scope_mark: usize = 0,
    loop_scope_mark: usize = 0,
    scope_overflowed: bool = false,

    fn saveShadowedVar(self: *Ctx, env: *const Env, vid: aw.VarId) void {
        if (self.scope_depth == 0) return;
        for (self.scope_stack[self.cur_scope_mark..self.scope_len]) |e| if (e.vid == vid) return;
        if (self.scope_len < self.scope_stack.len) {
            self.scope_stack[self.scope_len] = report_mod.ScopeEntry.capture(env, vid);
            self.scope_len += 1;
        } else {
            self.scope_overflowed = true;
        }
    }

    fn restoreScopesSince(self: *const Ctx, mark: usize, env: *Env) void {
        if (!env.reachable) return;
        if (self.scope_overflowed) {
            for (0..env.len) |vi| {
                const vid: aw.VarId = @intCast(vi);
                env.vars[vi] = iv.AbsVal.TOP;
                env.setDeclFloat(vid, false);
                env.setDeclInt(vid, false);
                env.setVec3u(vid, false);
                env.setType(vid, false, null);
            }
            return;
        }
        var i = self.scope_len;
        while (i > mark) {
            i -= 1;
            self.scope_stack[i].restore(env);
        }
    }

    pub fn evalDivRem(self: *Ctx, a: iv.AbsVal, b: iv.AbsVal, rhs_is_lit_zero: bool, span: Span, is_rem: bool, int_ty: ?iv.IntType, emit_checks: bool) !iv.AbsVal {
        return cdiag.evalDivRem(self, a, b, rhs_is_lit_zero, span, is_rem, int_ty, emit_checks);
    }

    pub fn checkForBound(self: *Ctx, start_iv: iv.Interval, end_iv: iv.Interval, inclusive: bool, span: Span) !void {
        return cdiag.checkForBound(self, start_iv, end_iv, inclusive, span);
    }

    pub fn checkBounds(self: *Ctx, table_name: []const u8, col_name: []const u8, cap: i64, idx: iv.Interval, span: Span) !void {
        return cdiag.checkBounds(self, table_name, col_name, cap, idx, span);
    }

    pub fn checkOverflow(self: *Ctx, target: iv.IntType, label: []const u8, actual: iv.Interval, span: Span) !void {
        return cdiag.checkOverflow(self, target, label, actual, span);
    }

    fn verifyEnsures(self: *Ctx, env: *const Env, span: Span) !void {
        return cdiag.verifyEnsures(self, env, span);
    }

    fn execBlock(self: *Ctx, env: *Env, block: aw.TokRange, emit_checks: bool) anyerror!void {
        const tags = self.tokens.items(.tag);
        var pos = block.start;
        while (env.reachable) {
            pos = ts.skipComments(tags, pos, block.end);
            if (pos >= block.end) break;
            const before = pos;
            try self.execStmt(env, &pos, block.end, emit_checks);
            if (pos == before) pos += 1;
        }
    }

    pub fn execScopedBlock(self: *Ctx, env: *Env, block: aw.TokRange, emit_checks: bool) anyerror!void {
        const mark = self.scope_len;
        const prev_mark = self.cur_scope_mark;
        self.cur_scope_mark = mark;
        self.scope_depth += 1;
        defer {
            self.scope_depth -= 1;
            self.cur_scope_mark = prev_mark;
            self.scope_len = mark;
        }
        try self.execBlock(env, block, emit_checks);
        self.restoreScopesSince(mark, env);
    }

    fn execStmt(self: *Ctx, env: *Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!void {
        const tags = self.tokens.items(.tag);
        pos.* = ts.skipComments(tags, pos.*, limit);
        if (pos.* >= limit) return;
        switch (tags[pos.*]) {
            .kw_let, .kw_mut => try self.execLet(env, pos, limit, emit_checks),
            .kw_if => try self.execIf(env, pos, limit, emit_checks),
            .kw_for => try cloops.execFor(self, env, pos, limit, emit_checks),
            .kw_return => try self.execReturn(env, pos, limit, emit_checks),
            .kw_assert => try self.execAssert(env, pos, limit, emit_checks),
            .l_brace => {
                const rb = tu.findMatchingBrace(tags, pos.*, limit) orelse limit;
                const inner: aw.TokRange = .{ .start = pos.* + 1, .end = rb };
                pos.* = ts.skipComments(tags, if (rb < limit) rb + 1 else limit, limit);
                try self.execScopedBlock(env, inner, emit_checks);
            },
            else => {
                if (syntax.isContextualIdent(tags[pos.*])) {
                    try self.execIdent(env, pos, limit, emit_checks);
                } else {
                    pos.* = ts.skipComments(tags, pos.* + 1, limit);
                }
            },
        }
    }

    fn execLet(self: *Ctx, env: *Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!void {
        const tags = self.tokens.items(.tag);
        const is_let = tags[pos.*] == .kw_let;
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        if (is_let and pos.* < limit and tags[pos.*] == .kw_mut) pos.* = ts.skipComments(tags, pos.* + 1, limit);
        if (pos.* >= limit or !syntax.isContextualIdent(tags[pos.*])) return;
        const vname = lexer.sliceOf(self.source, self.tokens, pos.*);
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        var target_ty: ?iv.IntType = null;
        var target_is_float = false;
        var target_is_vec3u = false;
        if (pos.* < limit and tags[pos.*] == .colon) {
            pos.* = ts.skipComments(tags, pos.* + 1, limit);
            if (pos.* < limit and tu.isWordTag(tags[pos.*])) {
                const tslice = lexer.sliceOf(self.source, self.tokens, pos.*);
                target_ty = iv.IntType.fromSlice(tslice);
                target_is_float = aw.isFloatTypeName(tslice);
                target_is_vec3u = std.mem.eql(u8, tslice, "Vec3u");
                pos.* = ts.skipComments(tags, pos.* + 1, limit);
            }
        }
        if (pos.* >= limit or tags[pos.*] != .eq) return;
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        const rhs = try ee.evalExprCursor(self, env, pos, limit, emit_checks);
        var v = rhs.val;
        if (target_ty) |ty| {
            if (emit_checks and !v.isBottom()) try self.checkOverflow(ty, vname, v.iv, rhs.span);
            v = if (v.isBottom() or v.iv.isSubsetOf(ty.range())) v else iv.AbsVal.fromInterval(ty.range());
        }
        if (self.act.findVar(vname)) |vid| {
            self.saveShadowedVar(env, vid);
            env.vars[vid] = v;
            env.setDeclFloat(vid, target_is_float);
            env.setDeclInt(vid, target_ty != null);
            const is_v3u = !target_is_float and target_ty == null and (target_is_vec3u or rhs.is_vec3u);
            env.setVec3u(vid, is_v3u);
            env.setVec3uParam(vid, false);
            if (target_is_float) {
                env.setType(vid, true, null);
            } else if (target_ty != null) {
                env.setType(vid, false, target_ty);
            } else if (is_v3u) {
                env.setType(vid, false, null);
            } else if (rhs.is_float) {
                env.setType(vid, true, null);
            } else {
                env.setType(vid, false, rhs.int_ty orelse .i32);
            }
        }
        if (v.isBottom()) env.reachable = false;
    }

    fn execIf(self: *Ctx, env: *Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!void {
        const tags = self.tokens.items(.tag);
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        const lb = ts.findBraceAtDepth0(tags, pos.*, limit) orelse { pos.* = limit; return; };
        const rb = tu.findMatchingBrace(tags, lb, limit) orelse { pos.* = limit; return; };
        const cond_r = ts.trimRange(tags, .{ .start = pos.*, .end = lb });
        const then_r: aw.TokRange = .{ .start = lb + 1, .end = rb };
        pos.* = ts.skipComments(tags, rb + 1, limit);
        if (emit_checks and env.reachable) try ee.checkCondExprs(self, env, cond_r);
        var else_env: Env = undefined;
        else_env.copyFrom(env);
        ee.refineCond(self, env, cond_r, true);
        ee.refineCond(self, &else_env, cond_r, false);
        if (env.reachable) try self.execScopedBlock(env, then_r, emit_checks);
        if (pos.* < limit and tags[pos.*] == .kw_else) {
            pos.* = ts.skipComments(tags, pos.* + 1, limit);
            if (pos.* < limit and tags[pos.*] == .kw_if) {
                try self.execIf(&else_env, pos, limit, emit_checks);
            } else if (pos.* < limit and tags[pos.*] == .l_brace) {
                const erb = tu.findMatchingBrace(tags, pos.*, limit) orelse limit;
                const else_r: aw.TokRange = .{ .start = pos.* + 1, .end = erb };
                pos.* = ts.skipComments(tags, if (erb < limit) erb + 1 else limit, limit);
                if (else_env.reachable) try self.execScopedBlock(&else_env, else_r, emit_checks);
            }
        }
        env.joinWith(&else_env);
    }

    fn execReturn(self: *Ctx, env: *Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!void {
        const tags = self.tokens.items(.tag);
        const ret_tok = pos.*;
        const ret_span = ts.spanOfTok(self.source, self.tokens, ret_tok);
        pos.* = ts.skipComments(tags, ret_tok + 1, limit);
        if (pos.* >= limit or tags[pos.*] == .r_brace or lexer.hasNewlineBetween(self.source, self.tokens, ret_tok, pos.*)) {
            if (emit_checks and self.act.ensures_len > 0) try self.verifyEnsures(env, ret_span);
            env.reachable = false;
            return;
        }
        const ev = try ee.evalExprCursor(self, env, pos, limit, emit_checks);
        if (emit_checks and !ev.val.isBottom()) {
            // `ensures` refinement is integer-only: a float result has no usable bounds.
            const ret_val = if (ev.is_float) iv.AbsVal.TOP else ev.val;
            self.proof.return_interval = self.proof.return_interval.join(ret_val.iv);
            if (self.act.ret_type) |rt| try self.checkOverflow(rt, "return", ret_val.iv, ev.span);
            if (self.act.ensures_len > 0) {
                env.vars[self.act.result_var] = ret_val;
                try self.verifyEnsures(env, ev.span);
            }
        }
        env.reachable = false;
    }

    fn execAssert(self: *Ctx, env: *Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!void {
        const tags = self.tokens.items(.tag);
        const tok = pos.*;
        const line_end = ts.findLineEnd(self.source, self.tokens, tok + 1, limit);
        const cond_r = ts.trimRange(tags, .{ .start = tok + 1, .end = line_end });
        const sp: Span = .{ .start = self.tokens.items(.start)[tok], .end = ts.spanOfRange(self.source, self.tokens, cond_r).end };
        pos.* = ts.skipComments(tags, line_end, limit);
        if (emit_checks) {
            try ee.checkCondExprs(self, env, cond_r);
            if (!ee.mayHold(self, env, cond_r, false)) {
                self.proof.invariants_proven += 1;
            } else {
                const msg = try self.report.allocStr(self.gpa, "assertion not proven in action `{s}`", .{self.proof.name});
                try self.report.emitDiag(self.gpa, self.source, self.proof, sp, "E_PROVER_INVARIANT", msg, "negated assertion remains reachable", "Strengthen `requires` or clamp inputs before `assert`.");
            }
        }
        ee.refineCond(self, env, cond_r, true);
    }

    fn execIdent(self: *Ctx, env: *Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!void {
        const tags = self.tokens.items(.tag);
        const tok = pos.*;
        const name = lexer.sliceOf(self.source, self.tokens, tok);
        const n1 = ts.skipComments(tags, tok + 1, limit);
        const n1_is_assign = ts.matchAssignOp(self.source, self.tokens, n1, limit) != null;

        if (!n1_is_assign and (n1 >= limit or (tags[n1] != .dot and tags[n1] != .l_paren))) {
            if (std.mem.eql(u8, name, "break")) {
                if (self.break_env) |be| { var tmp: Env = undefined; tmp.copyFrom(env); self.restoreScopesSince(self.loop_scope_mark, &tmp); be.joinWith(&tmp); }
                env.reachable = false; pos.* = n1; return;
            }
            if (std.mem.eql(u8, name, "continue")) {
                if (self.continue_env) |ce| { var tmp: Env = undefined; tmp.copyFrom(env); self.restoreScopesSince(self.loop_scope_mark, &tmp); ce.joinWith(&tmp); }
                env.reachable = false; pos.* = n1; return;
            }
        }
        if (std.mem.eql(u8, name, "while") and n1 < limit and !n1_is_assign and tags[n1] != .dot) {
            if (ts.findBraceAtDepth0(tags, n1, limit)) |lb| {
                const rb = tu.findMatchingBrace(tags, lb, limit) orelse { pos.* = limit; return; };
                pos.* = ts.skipComments(tags, rb + 1, limit);
                try cloops.execWhile(self, env, ts.trimRange(tags, .{ .start = n1, .end = lb }), .{ .start = lb + 1, .end = rb }, emit_checks);
                return;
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
                            pos.* = ts.skipComments(tags, am.next_tok, limit);
                            const idx_ev = try ee.evalExprRange(self, env, .{ .start = n3 + 1, .end = rb }, emit_checks);
                            const rhs_ev = try ee.evalExprCursor(self, env, pos, limit, emit_checks);
                            const tbl = self.act.findTableParam(name);
                            const col = if (tbl) |t| t.findColumn(col_name) else null;
                            const ety = aw.colIntType(col);
                            const cur: aw.ExprVal = .{ .val = if (ety) |et| iv.AbsVal.fromInterval(et.range()) else iv.AbsVal.TOP, .span = rhs_ev.span, .is_float = aw.colIsFloat(col), .int_ty = ety };
                            const val = try typed.applyAssign(self, am.kind, cur, rhs_ev, emit_checks);
                            if (emit_checks and !idx_ev.val.isBottom()) try self.checkBounds(if (tbl) |t| t.name else name, col_name, aw.colCapacity(tbl, col), idx_ev.val.iv, idx_ev.span);
                            if (emit_checks and !val.isBottom()) if (ety) |et| try self.checkOverflow(et, col_name, val.iv, rhs_ev.span);
                            return;
                        }
                    }
                } else {
                    const op_i = if (aw.skipVecField(tags, n3, limit)) |vf| ts.skipComments(tags, vf + 1, limit) else n3;
                    if (ts.matchAssignOp(self.source, self.tokens, op_i, limit)) |am| {
                        pos.* = ts.skipComments(tags, am.next_tok, limit);
                        const rhs_ev = try ee.evalExprCursor(self, env, pos, limit, emit_checks);
                        const tbl = self.act.findTableParam(name);
                        const col = if (tbl) |t| t.findColumn(col_name) else null;
                        const ety = aw.colIntType(col);
                        const fkey = self.source[self.tokens.items(.start)[tok]..ts.spanOfTok(self.source, self.tokens, n2).end];
                        if (self.act.findVar(fkey)) |vid| {
                            var v = try typed.applyAssign(self, am.kind, .{ .val = env.vars[vid], .span = rhs_ev.span, .is_float = env.isFloat(vid) or aw.colIsFloat(col), .int_ty = ety }, rhs_ev, emit_checks);
                            if (ety) |ty| {
                                if (emit_checks and !v.isBottom()) try self.checkOverflow(ty, fkey, v.iv, rhs_ev.span);
                                v = v.meet(iv.AbsVal.fromInterval(ty.range()));
                            }
                            env.vars[vid] = v;
                            if (v.isBottom()) env.reachable = false;
                        }
                        return;
                    }
                }
            }
        }
        if (ts.matchAssignOp(self.source, self.tokens, n1, limit)) |am| {
            pos.* = ts.skipComments(tags, am.next_tok, limit);
            const rhs_ev = try ee.evalExprCursor(self, env, pos, limit, emit_checks);
            if (self.act.findVar(name)) |vid| {
                const flt = if (am.kind == .eq) ((rhs_ev.is_float or env.isDeclFloat(vid)) and !env.isDeclInt(vid)) else (env.isFloat(vid) or rhs_ev.is_float);
                var v = try typed.applyAssign(self, am.kind, .{ .val = env.vars[vid], .span = rhs_ev.span, .is_float = env.isFloat(vid), .int_ty = env.int_tys[vid] }, rhs_ev, emit_checks);
                if (env.int_tys[vid]) |ty| {
                    if (env.isDeclInt(vid)) {
                        if (emit_checks and !v.isBottom()) try self.checkOverflow(ty, name, v.iv, rhs_ev.span);
                        v = v.meet(iv.AbsVal.fromInterval(ty.range()));
                    } else if (!flt and !v.isBottom() and !v.iv.isSubsetOf(ty.range())) {
                        // Inferred local keeps its static Wasm integer type across assignments;
                        // out-of-range values wrap/reinterpret into `ty.range()`.
                        v = iv.AbsVal.fromInterval(ty.range());
                    }
                }
                env.vars[vid] = v;
                const is_v3u = am.kind == .eq and rhs_ev.is_vec3u and !env.isDeclFloat(vid) and !env.isDeclInt(vid);
                env.setVec3u(vid, is_v3u);
                const next_ty = if (flt or is_v3u) null else (env.int_tys[vid] orelse if (am.kind == .eq) rhs_ev.int_ty else null);
                env.setType(vid, flt, next_ty);
                if (v.isBottom()) env.reachable = false;
            }
            return;
        }
        _ = try ee.evalExprCursor(self, env, pos, limit, emit_checks);
    }
};
