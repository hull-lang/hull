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

pub const MAX_WIDEN_STEPS: u32 = 64;
pub const MAX_NARROW_STEPS: u32 = 8;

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
    var env = Env.init(act.var_count, &act.param_inits, act.param_float_mask);
    for (act.requires[0..act.requires_len]) |req| {
        env = ee.refineCond(&ctx, &env, req, true);
        if (!env.reachable) break;
    }
    if (env.reachable) try ctx.execBlock(&env, act.body, true);
    if (env.reachable and act.ensures_len > 0) try ctx.verifyEnsures(&env, act.span);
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

    pub fn evalDivRem(self: *Ctx, a: iv.AbsVal, b: iv.AbsVal, rhs_is_lit_zero: bool, span: Span, is_rem: bool, emit_checks: bool) !iv.AbsVal {
        const dr = if (is_rem) a.iv.rem(b.iv) else a.iv.div(b.iv);
        if (emit_checks) {
            if (dr.div_by_zero) {
                if (!(self.options.skip_literal_div_zero and rhs_is_lit_zero)) {
                    const msg = try self.report.allocStr(self.gpa, "potential {s} by zero in action `{s}`", .{ if (is_rem) "modulo" else "division", self.proof.name });
                    const ce = try self.report.allocStr(self.gpa, "divisor [{d}, {d}] contains 0", .{ b.iv.lo, b.iv.hi });
                    try self.report.emitDiag(self.gpa, self.source, self.proof, span, "E_PROVER_DIV_ZERO", msg, ce, "Guard the divisor with `if d != 0`, `clamp(d, 1, ...)`, or `requires d >= 1`.");
                }
            } else if (!a.isBottom() and !b.isBottom()) {
                self.proof.div_checks_eliminated += 1;
            }
        }
        return iv.AbsVal.fromInterval(dr.value);
    }

    pub fn checkBounds(self: *Ctx, table_name: []const u8, col_name: []const u8, cap: i64, idx: iv.Interval, span: Span) !void {
        const expected = iv.Interval.range(0, iv.Interval.satSub1(cap));
        const in_bounds = cap > 0 and idx.isSubsetOf(expected);
        const owned_tbl = try self.report.dupeStr(self.gpa, table_name);
        const owned_col = try self.report.dupeStr(self.gpa, col_name);
        try self.report.bce_sites.append(self.gpa, .{ .action_name = self.proof.name, .table_name = owned_tbl, .col_name = owned_col, .capacity = cap, .span = span, .index_interval = idx, .in_bounds = in_bounds });
        if (in_bounds) {
            self.proof.bounds_checks_eliminated += 1;
        } else {
            const msg = try self.report.allocStr(self.gpa, "array index on `{s}.{s}` may be out of bounds (capacity {d})", .{ owned_tbl, owned_col, cap });
            const ce = try self.report.allocStr(self.gpa, "index [{d}, {d}] exceeds [0, {d}]", .{ idx.lo, idx.hi, expected.hi });
            try self.report.emitDiag(self.gpa, self.source, self.proof, span, "E_PROVER_OOB", msg, ce, "Clamp index, mask with `& (CAP - 1)` for power-of-two capacity, or guard with `if idx >= 0 and idx < CAP`.");
        }
    }

    pub fn checkOverflow(self: *Ctx, target: iv.IntType, label: []const u8, actual: iv.Interval, span: Span) !void {
        const expected = target.range();
        if (actual.isSubsetOf(expected)) {
            self.proof.overflow_checks_eliminated += 1;
        } else {
            const msg = try self.report.allocStr(self.gpa, "integer store to `{s}` ({s}) may overflow", .{ label, target.name() });
            const ce = try self.report.allocStr(self.gpa, "{s} overflow [{d}, {d}] exceeds [{d}, {d}]", .{ target.name(), actual.lo, actual.hi, expected.lo, expected.hi });
            try self.report.emitDiag(self.gpa, self.source, self.proof, span, "E_PROVER_OVERFLOW", msg, ce, "Clamp the value within the column type bounds before storing or widen the column type.");
        }
    }

    fn verifyEnsures(self: *Ctx, env: *const Env, span: Span) !void {
        for (self.act.ensures[0..self.act.ensures_len]) |ens| {
            const neg = ee.refineCond(self, env, ens, false);
            if (!neg.reachable) {
                self.proof.invariants_proven += 1;
            } else {
                const msg = try self.report.allocStr(self.gpa, "postcondition `ensures` not proven in action `{s}`", .{self.proof.name});
                const rv = env.vars[self.act.result_var].iv;
                const ce = try self.report.allocStr(self.gpa, "return interval [{d}, {d}] violates `ensures` clause", .{ rv.lo, rv.hi });
                try self.report.emitDiag(self.gpa, self.source, self.proof, span, "E_PROVER_INVARIANT", msg, ce, "Clamp or guard the returned value so the `ensures` predicate holds on all paths.");
            }
        }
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

    fn execStmt(self: *Ctx, env: *Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!void {
        const tags = self.tokens.items(.tag);
        pos.* = ts.skipComments(tags, pos.*, limit);
        if (pos.* >= limit) return;
        switch (tags[pos.*]) {
            .kw_let, .kw_mut => try self.execLet(env, pos, limit, emit_checks),
            .kw_if => try self.execIf(env, pos, limit, emit_checks),
            .kw_for => try self.execFor(env, pos, limit, emit_checks),
            .kw_return => try self.execReturn(env, pos, limit, emit_checks),
            .kw_assert => try self.execAssert(env, pos, limit, emit_checks),
            .ident => try self.execIdent(env, pos, limit, emit_checks),
            else => pos.* = ts.skipComments(tags, pos.* + 1, limit),
        }
    }

    fn execLet(self: *Ctx, env: *Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!void {
        const tags = self.tokens.items(.tag);
        const is_let = tags[pos.*] == .kw_let;
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        if (is_let and pos.* < limit and tags[pos.*] == .kw_mut) pos.* = ts.skipComments(tags, pos.* + 1, limit);
        if (pos.* >= limit or tags[pos.*] != .ident) return;
        const vname = lexer.sliceOf(self.source, self.tokens, pos.*);
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        var target_ty: ?iv.IntType = null;
        if (pos.* < limit and tags[pos.*] == .colon) {
            pos.* = ts.skipComments(tags, pos.* + 1, limit);
            if (pos.* < limit and tu.isWordTag(tags[pos.*])) {
                target_ty = iv.IntType.fromSlice(lexer.sliceOf(self.source, self.tokens, pos.*));
                pos.* = ts.skipComments(tags, pos.* + 1, limit);
            }
        }
        if (pos.* >= limit or tags[pos.*] != .eq) return;
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        const rhs = try ee.evalExprCursor(self, env, pos, limit, emit_checks);
        var v = rhs.val;
        if (target_ty) |ty| {
            if (emit_checks and !v.isBottom()) try self.checkOverflow(ty, vname, v.iv, rhs.span);
            v = v.meet(iv.AbsVal.fromInterval(ty.range()));
        }
        if (self.act.findVar(vname)) |vid| {
            env.vars[vid] = v;
            if (target_ty == null) env.setFloat(vid, rhs.is_float);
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
        var then_env = ee.refineCond(self, env, cond_r, true);
        var else_env = ee.refineCond(self, env, cond_r, false);
        if (then_env.reachable) try self.execBlock(&then_env, then_r, emit_checks);
        if (pos.* < limit and tags[pos.*] == .kw_else) {
            pos.* = ts.skipComments(tags, pos.* + 1, limit);
            if (pos.* < limit and tags[pos.*] == .kw_if) {
                try self.execIf(&else_env, pos, limit, emit_checks);
            } else if (pos.* < limit and tags[pos.*] == .l_brace) {
                const erb = tu.findMatchingBrace(tags, pos.*, limit) orelse limit;
                const else_r: aw.TokRange = .{ .start = pos.* + 1, .end = erb };
                pos.* = ts.skipComments(tags, if (erb < limit) erb + 1 else limit, limit);
                if (else_env.reachable) try self.execBlock(&else_env, else_r, emit_checks);
            }
        }
        if (env.reachable) env.* = then_env.join(&else_env);
    }

    fn runLoopBody(self: *Ctx, body_env: *Env, body_r: aw.TokRange, out_break: *Env, out_cont: *Env, emit_checks: bool) anyerror!void {
        self.break_env = out_break;
        self.continue_env = out_cont;
        try self.execBlock(body_env, body_r, emit_checks);
    }

    fn execFor(self: *Ctx, env: *Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!void {
        const tags, const starts = .{ self.tokens.items(.tag), self.tokens.items(.start) };
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        if (pos.* >= limit or tags[pos.*] != .ident) return;
        const iter_name = lexer.sliceOf(self.source, self.tokens, pos.*);
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        if (pos.* >= limit or tags[pos.*] != .kw_in) return;
        pos.* = ts.skipComments(tags, pos.* + 1, limit);
        const lb = ts.findBraceAtDepth0(tags, pos.*, limit) orelse { pos.* = limit; return; };
        const rb = tu.findMatchingBrace(tags, lb, limit) orelse { pos.* = limit; return; };
        const range_r = ts.trimRange(tags, .{ .start = pos.*, .end = lb });
        const body_r: aw.TokRange = .{ .start = lb + 1, .end = rb };
        pos.* = ts.skipComments(tags, rb + 1, limit);
        const dd = ts.findTopLevelTag(tags, range_r, .dot_dot) orelse return;
        const inclusive = dd + 1 < range_r.end and tags[dd + 1] == .eq and starts[dd + 1] == starts[dd] + 2;
        const s_val = (try ee.evalExprRange(self, env, .{ .start = range_r.start, .end = dd }, emit_checks)).val;
        const e_val = (try ee.evalExprRange(self, env, .{ .start = if (inclusive) dd + 2 else dd + 1, .end = range_r.end }, emit_checks)).val;
        if (s_val.isBottom() or e_val.isBottom()) { env.reachable = false; return; }
        const iter_iv = iv.Interval.range(s_val.iv.lo, if (inclusive) e_val.iv.hi else iv.Interval.satSub1(e_val.iv.hi));
        if (iter_iv.isBottom()) return;
        const iter_abs = iv.AbsVal.fromInterval(iter_iv);
        const iter_vid = self.act.findVar(iter_name) orelse return;
        const may_skip = if (inclusive) s_val.iv.hi > e_val.iv.lo else s_val.iv.hi >= e_val.iv.lo;
        const entry_env = env.clone();
        var inv = entry_env.clone();
        const prev_break, const prev_cont = .{ self.break_env, self.continue_env };
        defer { self.break_env = prev_break; self.continue_env = prev_cont; }

        for ([2]bool{ true, false }) |is_widen| {
            const cap: u32 = if (is_widen) MAX_WIDEN_STEPS else MAX_NARROW_STEPS;
            var steps: u32 = 0;
            while (steps < cap) : (steps += 1) {
                var body_env = inv.clone();
                body_env.vars[iter_vid] = iter_abs;
                var ib, var ic = .{ Env.unreachableEnv(env.len), Env.unreachableEnv(env.len) };
                try self.runLoopBody(&body_env, body_r, &ib, &ic, false);
                const joined = entry_env.join(&body_env.join(&ic));
                const next_inv = if (is_widen) inv.widen(&joined) else inv.narrow(&joined);
                if (next_inv.eql(&inv)) break;
                inv = next_inv;
            }
            if (emit_checks) if (is_widen) { self.proof.widen_iterations += steps; } else { self.proof.narrow_iterations += steps; };
        }
        var final_body = inv.clone();
        final_body.vars[iter_vid] = iter_abs;
        var fb, var fc = .{ Env.unreachableEnv(env.len), Env.unreachableEnv(env.len) };
        try self.runLoopBody(&final_body, body_r, &fb, &fc, emit_checks);
        const after_body = final_body.join(&fc);
        env.* = (if (may_skip) entry_env.join(&after_body) else after_body).join(&fb);
    }

    fn execWhile(self: *Ctx, env: *Env, cond_r: aw.TokRange, body_r: aw.TokRange, emit_checks: bool) anyerror!void {
        const entry_env = env.clone();
        var inv = entry_env.clone();
        const prev_break, const prev_cont = .{ self.break_env, self.continue_env };
        defer { self.break_env = prev_break; self.continue_env = prev_cont; }
        for ([2]bool{ true, false }) |is_widen| {
            const cap: u32 = if (is_widen) MAX_WIDEN_STEPS else MAX_NARROW_STEPS;
            var steps: u32 = 0;
            while (steps < cap) : (steps += 1) {
                var body_env = ee.refineCond(self, &inv, cond_r, true);
                if (!body_env.reachable) break;
                var ib, var ic = .{ Env.unreachableEnv(env.len), Env.unreachableEnv(env.len) };
                try self.runLoopBody(&body_env, body_r, &ib, &ic, false);
                const joined = entry_env.join(&body_env.join(&ic));
                const next_inv = if (is_widen) inv.widen(&joined) else inv.narrow(&joined);
                if (next_inv.eql(&inv)) break;
                inv = next_inv;
            }
            if (emit_checks) if (is_widen) { self.proof.widen_iterations += steps; } else { self.proof.narrow_iterations += steps; };
        }
        if (emit_checks) try ee.checkCondExprs(self, &inv, cond_r);
        var fb, var fc = .{ Env.unreachableEnv(env.len), Env.unreachableEnv(env.len) };
        var body_env = ee.refineCond(self, &inv, cond_r, true);
        if (body_env.reachable) try self.runLoopBody(&body_env, body_r, &fb, &fc, emit_checks);
        env.* = ee.refineCond(self, &inv, cond_r, false).join(&fb);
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
            self.proof.return_interval = self.proof.return_interval.join(ev.val.iv);
            if (self.act.ret_type) |rt| try self.checkOverflow(rt, "return", ev.val.iv, ev.span);
            if (self.act.ensures_len > 0) {
                var ret_env = env.clone();
                ret_env.vars[self.act.result_var] = ev.val;
                try self.verifyEnsures(&ret_env, ev.span);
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
            if (!ee.refineCond(self, env, cond_r, false).reachable) {
                self.proof.invariants_proven += 1;
            } else {
                const msg = try self.report.allocStr(self.gpa, "assertion not proven in action `{s}`", .{self.proof.name});
                try self.report.emitDiag(self.gpa, self.source, self.proof, sp, "E_PROVER_INVARIANT", msg, "negated assertion remains reachable", "Strengthen `requires` or clamp inputs before `assert`.");
            }
        }
        env.* = ee.refineCond(self, env, cond_r, true);
    }

    fn applyAssign(self: *Ctx, kind: ts.AssignKind, cur: iv.AbsVal, cur_flt: bool, rhs: aw.ExprVal, emit_checks: bool) !iv.AbsVal {
        if ((cur_flt or rhs.is_float) and (kind == .eq or kind == .add or kind == .sub or kind == .mul or kind == .div)) return iv.AbsVal.TOP;
        return switch (kind) {
            .eq => rhs.val, .add => cur.add(rhs.val), .sub => cur.sub(rhs.val), .mul => cur.mul(rhs.val),
            .div => try self.evalDivRem(cur, rhs.val, rhs.is_literal_zero, rhs.span, false, emit_checks),
            .rem => try self.evalDivRem(cur, rhs.val, rhs.is_literal_zero, rhs.span, true, emit_checks),
            .bit_xor => cur.bitXor(rhs.val), .bit_or => cur.bitOr(rhs.val), .bit_and => cur.bitAnd(rhs.val),
            .shl => cur.bitShl(rhs.val), .shr => cur.bitShr(rhs.val),
        };
    }

    fn execIdent(self: *Ctx, env: *Env, pos: *usize, limit: usize, emit_checks: bool) anyerror!void {
        const tags = self.tokens.items(.tag);
        const tok = pos.*;
        const name = lexer.sliceOf(self.source, self.tokens, tok);
        const n1 = ts.skipComments(tags, tok + 1, limit);
        const n1_is_assign = ts.matchAssignOp(self.source, self.tokens, n1, limit) != null;

        if (!n1_is_assign and (n1 >= limit or (tags[n1] != .dot and tags[n1] != .l_paren))) {
            if (std.mem.eql(u8, name, "break")) { if (self.break_env) |be| be.* = be.join(env); env.reachable = false; pos.* = n1; return; }
            if (std.mem.eql(u8, name, "continue")) { if (self.continue_env) |ce| ce.* = ce.join(env); env.reachable = false; pos.* = n1; return; }
        }
        if (std.mem.eql(u8, name, "while") and n1 < limit and !n1_is_assign and tags[n1] != .dot) {
            if (ts.findBraceAtDepth0(tags, n1, limit)) |lb| {
                const rb = tu.findMatchingBrace(tags, lb, limit) orelse { pos.* = limit; return; };
                pos.* = ts.skipComments(tags, rb + 1, limit);
                try self.execWhile(env, ts.trimRange(tags, .{ .start = n1, .end = lb }), .{ .start = lb + 1, .end = rb }, emit_checks);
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
                            const cur_v = if (ety) |et| iv.AbsVal.fromInterval(et.range()) else iv.AbsVal.TOP;
                            const val = try self.applyAssign(am.kind, cur_v, aw.colIsFloat(col), rhs_ev, emit_checks);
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
                            var v = try self.applyAssign(am.kind, env.vars[vid], env.isFloat(vid) or aw.colIsFloat(col), rhs_ev, emit_checks);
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
                const flt = if (am.kind == .eq) (rhs_ev.is_float and self.act.var_types[vid] == null) else (env.isFloat(vid) or rhs_ev.is_float);
                var v = try self.applyAssign(am.kind, env.vars[vid], env.isFloat(vid), rhs_ev, emit_checks);
                if (self.act.var_types[vid]) |ty| {
                    if (emit_checks and !v.isBottom()) try self.checkOverflow(ty, name, v.iv, rhs_ev.span);
                    v = v.meet(iv.AbsVal.fromInterval(ty.range()));
                }
                env.vars[vid] = v;
                env.setFloat(vid, flt);
                if (v.isBottom()) env.reachable = false;
            }
            return;
        }
        _ = try ee.evalExprCursor(self, env, pos, limit, emit_checks);
    }
};
