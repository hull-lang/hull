//! Pure Layer 1 `@gpu_fn` helper call race-checker for `race_check.zig`.
//! Maps caller argument `Dep`s strictly within the active lexical scope and fails closed
//! with `W_PROVER_COMPUTE_RACE` when recursion depth or parameter count exceeds stack bounds.
//! Zero heap allocations, zero I/O, zero external deps.

const std = @import("std");
const syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");
const aw = @import("ast_walk.zig");
const rd = @import("race_dep.zig");
const re = @import("race_eval.zig");

const lexer = syntax.lexer;
const ts = aw.ts;
const Dep = rd.Dep;
const Err = error{OutOfMemory};

/// Scans an expression range for `@gpu_fn` calls (e.g. inside `let x = put(i, b)` or `if`).
pub fn checkExprGpuFnCalls(ctx: anytype, range: aw.TokRange) Err!void {
    if (!ctx.emit_warnings) return;
    const tags = ctx.tokens.items(.tag);
    const decls = &ctx.act.unit.parse.decls;
    for (range.start..range.end) |i| {
        if (!syntax.isContextualIdent(tags[i])) continue;
        if (ts.prevNonComment(tags, i, range.start)) |pr| if (tags[pr] == .dot) continue;
        const nxt = ts.skipComments(tags, i + 1, range.end);
        if (nxt >= range.end or tags[nxt] != .l_paren) continue;
        const name = lexer.sliceOf(ctx.source, ctx.tokens, i);
        for (decls.items(.is_gpu_fn), decls.items(.name_id), 0..) |is_gf, nid, di| {
            if (is_gf and std.mem.eql(u8, ctx.act.unit.pool.slice(nid), name)) {
                try checkGpuFnCallRaces(ctx, di, i, nxt, range.end, &.{}, &.{}, 0);
                break;
            }
        }
    }
}

fn evalHelperArgDep(ctx: anytype, r_raw: aw.TokRange, caller_names: []const []const u8, caller_deps: []const Dep, depth: u8) Dep {
    if (depth == 0) return re.evalDep(ctx, r_raw);
    const tags = ctx.tokens.items(.tag);
    const r = ts.stripOuterParens(tags, r_raw);
    if (r.isEmpty() or rd.parseConstInt(ctx.source, ctx.tokens, r) != null) return Dep.INV;
    if (r.start + 1 == r.end and syntax.isContextualIdent(tags[r.start])) {
        const w = lexer.sliceOf(ctx.source, ctx.tokens, r.start);
        for (caller_names, 0..) |cn, ci| if (std.mem.eql(u8, cn, w)) return caller_deps[ci];
    }
    return Dep.COLLAPSED;
}

/// Checks a `@gpu_fn` call inside `@compute` for non-atomic races on `mut` storage tables.
pub fn checkGpuFnCallRaces(
    ctx: anytype,
    callee_di: usize,
    call_tok: usize,
    lparen: usize,
    limit: usize,
    caller_names: []const []const u8,
    caller_deps: []const Dep,
    depth: u8,
) Err!void {
    if (!ctx.emit_warnings) return;
    const ir_cs = slab_ir.compute_sig;
    const tags = ctx.tokens.items(.tag);
    const decls = &ctx.act.unit.parse.decls;
    const tables = ctx.act.ir_mod.tables.items;
    var p_names: [16][]const u8 = undefined;
    var p_is_mut_storage: [16]bool = .{false} ** 16;
    var p_tbl_name: [16][]const u8 = undefined;
    var p_len: usize = 0;
    var first_mut_tbl: ?[]const u8 = null;
    var pit = ir_cs.params(ctx.act.unit, callee_di);
    while (pit.next()) |pr| {
        const tname = lexer.sliceOf(ctx.source, ctx.tokens, pr.type_tok);
        const is_mut_st = pr.is_mut and if (ir_cs.findTable(tables, tname)) |ti| (!tables[ti].is_workgroup and !tables[ti].is_uniform) else false;
        if (is_mut_st and first_mut_tbl == null) first_mut_tbl = tname;
        if (p_len < 16) {
            p_names[p_len] = lexer.sliceOf(ctx.source, ctx.tokens, pr.name_tok);
            p_tbl_name[p_len] = tname;
            p_is_mut_storage[p_len] = is_mut_st;
        }
        p_len += 1;
    }
    if (first_mut_tbl == null) return;
    if (depth >= 8 or p_len > 16) {
        return rd.emitRace(ctx.gpa, ctx.source, ctx.act, ctx.proof, ctx.report, first_mut_tbl.?, "*", ts.spanOfTok(ctx.source, ctx.tokens, call_tok), false, Dep.COLLAPSED);
    }
    const rp = slab_ir.tok_util.findMatchingParen(tags, lparen, limit) orelse return;
    var arg_deps: [16]Dep = [_]Dep{Dep.COLLAPSED} ** 16;
    var arg_n: usize = 0;
    var p = ts.skipComments(tags, lparen + 1, rp);
    while (p < rp and arg_n < 16) {
        const comma = ts.findTopLevelTag(tags, .{ .start = p, .end = rp }, .comma) orelse rp;
        arg_deps[arg_n] = evalHelperArgDep(ctx, .{ .start = p, .end = comma }, caller_names, caller_deps, depth);
        arg_n += 1;
        p = if (comma < rp) ts.skipComments(tags, comma + 1, rp) else rp;
    }
    const bstart: usize = @as(usize, decls.items(.body_start_tok)[callee_di]) + 1;
    const bend: usize = @as(usize, decls.items(.end_tok)[callee_di]) -| 1;
    const starts = ctx.tokens.items(.start);
    // Conservatively collapse any parameter shadowed by `let`/`for` or mutated anywhere in the callee.
    for (bstart..bend) |si| {
        const st = tags[si];
        if (st == .kw_let or st == .kw_mut or st == .kw_for) {
            var nt = ts.skipComments(tags, si + 1, bend);
            if (st == .kw_let and nt < bend and tags[nt] == .kw_mut) nt = ts.skipComments(tags, nt + 1, bend);
            if (nt < bend and syntax.isContextualIdent(tags[nt])) {
                const sw = lexer.sliceOf(ctx.source, ctx.tokens, nt);
                for (0..@min(p_len, arg_n)) |ai| if (std.mem.eql(u8, p_names[ai], sw)) { arg_deps[ai] = Dep.COLLAPSED; };
            }
        }
    }
    var i = bstart;
    while (i < bend) : (i += 1) {
        if (!syntax.isContextualIdent(tags[i])) continue;
        if (ts.prevNonComment(tags, i, bstart)) |pr| if (tags[pr] == .dot) continue;
        const w = lexer.sliceOf(ctx.source, ctx.tokens, i);
        const nxt = ts.skipComments(tags, i + 1, bend);
        if (nxt < bend and tags[nxt] == .l_paren) {
            for (decls.items(.is_gpu_fn), decls.items(.name_id), 0..) |is_gf, nid, ndi| {
                if (is_gf and std.mem.eql(u8, ctx.act.unit.pool.slice(nid), w)) {
                    try checkGpuFnCallRaces(ctx, ndi, call_tok, nxt, bend, p_names[0..p_len], arg_deps[0..arg_n], depth + 1);
                    break;
                }
            }
            continue;
        }
        if (nxt >= bend or tags[nxt] != .dot) continue;
        const pi = for (0..p_len) |idx| {
            if (p_is_mut_storage[idx] and std.mem.eql(u8, p_names[idx], w)) break idx;
        } else continue;
        if (!ir_cs.isWrite(tags, starts, nxt, bend)) continue;
        const ftok = ts.skipComments(tags, nxt + 1, bend);
        if (ftok >= bend) continue;
        const col = lexer.sliceOf(ctx.source, ctx.tokens, ftok);
        const br = ts.skipComments(tags, ftok + 1, bend);
        var dep = Dep.INV;
        var is_scalar = true;
        if (br < bend and tags[br] == .l_bracket) {
            is_scalar = false;
            dep = if (ts.findMatchingBracket(tags, br, bend)) |rb|
                evalHelperArgDep(ctx, .{ .start = br + 1, .end = rb }, p_names[0..@min(p_len, arg_n)], arg_deps[0..@min(p_len, arg_n)], 1)
            else
                Dep.COLLAPSED;
        }
        if (!ctx.isInjectiveForScope(dep, false)) {
            return rd.emitRace(ctx.gpa, ctx.source, ctx.act, ctx.proof, ctx.report, p_tbl_name[pi], col, ts.spanOfTok(ctx.source, ctx.tokens, call_tok), is_scalar, dep);
        }
    }
}
