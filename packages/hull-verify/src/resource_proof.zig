//! Control-flow linear resource handle verifier (Pass 12 in `hull-verify`):
//! Path-sensitive proof over `action` blocks handling linear host resources
//! (`VideoFrame`, `WebSocket`, `EventSource`, `GPUDevice`, `GPUBuffer`,
//! `ReadableStream`, `AudioContext`, or any `consume`/`borrow` local):
//! - `E_RESOURCE_LEAK`: return or block exit leaves an owned handle open
//! - `E_USE_AFTER_CLOSE`: reading, passing, or double-closing a closed handle
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `layout`, and `scan`.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const scan = @import("scan.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const State = enum(u8) { open, closed, maybe_closed };
const Entry = struct { name: []const u8, decl_tok: u32, state: State, must_close: bool };
const Ctx = struct { gpa: std.mem.Allocator, source: []const u8, tokens: *const lexer.TokenList, tags: []const Tag, starts: []const u32, action_name: []const u8, sink: layout.DiagSink };

const Env = struct {
    items: [32]Entry = undefined,
    len: usize = 0,
    fn find(self: *Env, name: []const u8) ?*Entry {
        var idx = self.len;
        while (idx > 0) { idx -= 1; if (std.mem.eql(u8, self.items[idx].name, name)) return &self.items[idx]; }
        return null;
    }
    fn put(self: *Env, name: []const u8, decl_tok: u32, state: State, must_close: bool) void {
        if (self.find(name)) |e| { e.* = .{ .name = name, .decl_tok = decl_tok, .state = state, .must_close = must_close }; return; }
        if (self.len < self.items.len) { self.items[self.len] = .{ .name = name, .decl_tok = decl_tok, .state = state, .must_close = must_close }; self.len += 1; }
    }
};

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, sink: layout.DiagSink) !void {
    const tokens = &unit.tokens;
    const decls = &unit.parse.decls;
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);
    for (decls.items(.kind), 0..) |k, di| {
        if (k != .action or body_starts[di] + 1 >= end_toks[di]) continue;
        const ctx: Ctx = .{ .gpa = gpa, .source = source, .tokens = tokens, .tags = tokens.items(.tag), .starts = tokens.items(.start), .action_name = unit.pool.slice(decls.items(.name_id)[di]), .sink = sink };
        var env: Env = .{};
        collectActionParams(&ctx, decls.items(.name_tok)[di] + 1, body_starts[di], &env);
        _ = try analyzeBlock(&ctx, body_starts[di] + 1, end_toks[di] - 1, &env, 0, 0);
    }
}

fn collectActionParams(ctx: *const Ctx, start: usize, end: usize, env: *Env) void {
    const lim = @min(end, ctx.tags.len);
    const lp = scan.skipComments(ctx.tags, start, lim);
    if (lp >= lim or ctx.tags[lp] != .l_paren) return;
    const rp = scan.findMatchingParen(ctx.tags, lp, lim) orelse lim;
    for (lp + 1..rp) |i| {
        if (ctx.tags[i] != .ident) continue;
        const c = scan.skipComments(ctx.tags, i + 1, rp);
        if (c >= rp or ctx.tags[c] != .colon) continue;
        var t = scan.skipComments(ctx.tags, c + 1, rp);
        const mode: ?Tag = if (t < rp and (ctx.tags[t] == .kw_mut or ctx.tags[t] == .kw_consume or ctx.tags[t] == .kw_borrow)) ctx.tags[t] else null;
        if (mode != null) t = scan.skipComments(ctx.tags, t + 1, rp);
        const tname = if (t < rp and ctx.tags[t] == .ident) lexer.sliceOf(ctx.source, ctx.tokens, t) else "";
        const pname = lexer.sliceOf(ctx.source, ctx.tokens, i);
        if (mode == .kw_consume or (mode != .kw_borrow and isLinearType(tname))) env.put(pname, @intCast(i), .open, true)
        else if (mode == .kw_borrow) env.put(pname, @intCast(i), .open, false);
    }
}

fn analyzeBlock(ctx: *const Ctx, start: usize, end: usize, env: *Env, scope_base: usize, depth: u8) anyerror!bool {
    if (depth >= 32 or start >= end) return false;
    const lim = @min(end, ctx.tags.len);
    var i = start;
    while (i < lim) switch (ctx.tags[i]) {
        .comment => i += 1,
        .kw_let => i = try handleLet(ctx, i, lim, env),
        .kw_return => { try handleReturn(ctx, i, findStmtEnd(ctx, i, lim), env); return true; },
        .kw_if => { const r = try analyzeIf(ctx, i, lim, env, depth); if (r.terminated) return true; i = r.next_i; },
        .l_brace => {
            const rb = scan.findMatchingBrace(ctx.tags, i, lim) orelse { i += 1; continue; };
            const base = env.len;
            _ = try analyzeBlock(ctx, i + 1, rb, env, base, depth + 1);
            env.len = @min(env.len, base);
            i = rb + 1;
        },
        else => i = try scanExprStep(ctx, i, lim, env),
    };
    try checkLeaks(ctx, env, scope_base, null);
    env.len = @min(env.len, scope_base);
    return false;
}

const IfResult = struct { next_i: usize, terminated: bool };
fn analyzeIf(ctx: *const Ctx, if_tok: usize, lim: usize, env: *Env, depth: u8) anyerror!IfResult {
    var cur = if_tok + 1;
    var pd: usize = 0;
    while (cur < lim) : (cur += 1) if (ctx.tags[cur] == .l_paren) { pd += 1; } else if (ctx.tags[cur] == .r_paren) { pd -|= 1; } else if (ctx.tags[cur] == .l_brace and pd == 0) break;
    var c = if_tok + 1;
    while (c < cur) c = try scanExprStep(ctx, c, cur, env);
    if (cur >= lim or ctx.tags[cur] != .l_brace) return .{ .next_i = cur, .terminated = false };
    const then_end = scan.findMatchingBrace(ctx.tags, cur, lim) orelse return .{ .next_i = lim, .terminated = false };
    const base = env.len;
    var then_env = env.*;
    const then_term = try analyzeBlock(ctx, cur + 1, then_end, &then_env, base, depth + 1);
    var else_env = env.*;
    var else_term = false;
    var next_i = then_end + 1;
    const maybe_else = scan.skipComments(ctx.tags, then_end + 1, lim);
    if (maybe_else < lim and ctx.tags[maybe_else] == .kw_else) {
        const after = scan.skipComments(ctx.tags, maybe_else + 1, lim);
        if (after < lim and ctx.tags[after] == .kw_if) { const r = try analyzeIf(ctx, after, lim, &else_env, depth + 1); else_term = r.terminated; next_i = r.next_i; }
        else if (after < lim and ctx.tags[after] == .l_brace) if (scan.findMatchingBrace(ctx.tags, after, lim)) |eb| { else_term = try analyzeBlock(ctx, after + 1, eb, &else_env, base, depth + 1); next_i = eb + 1; };
    }
    if (then_term and else_term) return .{ .next_i = next_i, .terminated = true };
    if (then_term or else_term) { env.* = if (then_term) else_env else then_env; env.len = @min(env.len, base); return .{ .next_i = next_i, .terminated = false }; }
    for (0..base) |idx| env.items[idx].state = if (then_env.items[idx].state == else_env.items[idx].state) then_env.items[idx].state else .maybe_closed;
    env.len = base;
    return .{ .next_i = next_i, .terminated = false };
}

fn handleLet(ctx: *const Ctx, let_tok: usize, lim: usize, env: *Env) !usize {
    const se = findStmtEnd(ctx, let_tok, lim);
    const name_i = scan.skipComments(ctx.tags, let_tok + 1, se);
    if (name_i >= se or ctx.tags[name_i] != .ident) return se;
    var tracked = false;
    var must_close = false;
    var saw_borrow = false;
    var eq_i: ?usize = null;
    for (name_i + 1..se) |k| {
        if (ctx.tags[k] == .eq) { eq_i = k; break; }
        if (ctx.tags[k] == .kw_consume) { tracked = true; must_close = true; }
        else if (ctx.tags[k] == .kw_borrow) { tracked = true; saw_borrow = true; }
        else if (ctx.tags[k] == .ident and isLinearType(lexer.sliceOf(ctx.source, ctx.tokens, k))) { tracked = true; if (!saw_borrow) must_close = true; }
    }
    if (eq_i) |eq| {
        var j = eq + 1;
        while (j < se) j = try scanExprStep(ctx, j, se, env);
        for (eq + 1..se) |k| if (ctx.tags[k] == .kw_consume or (ctx.tags[k] == .ident and isLinearType(lexer.sliceOf(ctx.source, ctx.tokens, k)))) { tracked = true; must_close = true; } else if (ctx.tags[k] == .kw_borrow and !tracked) { tracked = true; };
    }
    if (tracked) env.put(lexer.sliceOf(ctx.source, ctx.tokens, name_i), @intCast(name_i), .open, must_close);
    return se;
}

fn handleReturn(ctx: *const Ctx, ret_tok: usize, se: usize, env: *Env) !void {
    const v = scan.skipComments(ctx.tags, ret_tok + 1, se);
    if (v < se and ctx.tags[v] == .ident and scan.skipComments(ctx.tags, v + 1, se) >= se) if (env.find(lexer.sliceOf(ctx.source, ctx.tokens, v))) |e| {
        if (e.state != .open) try emitUseAfterClose(ctx, v, e.name, false) else e.state = .closed;
        try checkLeaks(ctx, env, 0, @intCast(ret_tok));
        return;
    };
    var j = ret_tok + 1;
    while (j < se) j = try scanExprStep(ctx, j, se, env);
    try checkLeaks(ctx, env, 0, @intCast(ret_tok));
}

fn scanExprStep(ctx: *const Ctx, i: usize, lim: usize, env: *Env) !usize {
    if (ctx.tags[i] == .kw_consume) {
        const lp = scan.skipComments(ctx.tags, i + 1, lim);
        const arg = if (lp < lim and ctx.tags[lp] == .l_paren) scan.skipComments(ctx.tags, lp + 1, lim) else lim;
        if (arg < lim and ctx.tags[arg] == .ident) {
            try closeHandle(ctx, arg, lexer.sliceOf(ctx.source, ctx.tokens, arg), env);
            return (scan.findMatchingParen(ctx.tags, lp, lim) orelse arg) + 1;
        }
        return i + 1;
    }
    if (ctx.tags[i] != .ident) return i + 1;
    if (scan.prevNonComment(ctx.tags, i, 0)) |p| if (ctx.tags[p] == .dot) return i + 1;
    const nxt = scan.skipComments(ctx.tags, i + 1, lim);
    if (nxt < lim and ctx.tags[nxt] == .colon) return i + 1;
    const name = lexer.sliceOf(ctx.source, ctx.tokens, i);
    if (nxt < lim and ctx.tags[nxt] == .dot) {
        const meth = scan.skipComments(ctx.tags, nxt + 1, lim);
        if (meth < lim and ctx.tags[meth] == .ident) {
            const m = lexer.sliceOf(ctx.source, ctx.tokens, meth);
            if (std.mem.eql(u8, m, "close") or std.mem.eql(u8, m, "destroy")) {
                try closeHandle(ctx, i, name, env);
                const lp = scan.skipComments(ctx.tags, meth + 1, lim);
                return if (lp < lim and ctx.tags[lp] == .l_paren) (scan.findMatchingParen(ctx.tags, lp, lim) orelse meth) + 1 else meth + 1;
            }
        }
    }
    if (env.find(name)) |e| if (e.state != .open) try emitUseAfterClose(ctx, i, name, false);
    return i + 1;
}

fn closeHandle(ctx: *const Ctx, tok_i: usize, name: []const u8, env: *Env) !void {
    if (env.find(name)) |e| { if (e.state != .open) try emitUseAfterClose(ctx, tok_i, name, true) else e.state = .closed; }
    else env.put(name, @intCast(tok_i), .closed, false);
}

fn checkLeaks(ctx: *const Ctx, env: *const Env, from_idx: usize, at_tok: ?u32) !void {
    for (env.items[from_idx..env.len]) |e| {
        if (!e.must_close or e.state == .closed) continue;
        const ti = at_tok orelse e.decl_tok;
        const bs = ctx.starts[ti];
        const ce = try ctx.sink.allocPrint(ctx.gpa, "action '{s}' exits with linear resource '{s}' still open", .{ ctx.action_name, e.name });
        const tip = try ctx.sink.allocPrint(ctx.gpa, "Call `{s}.close()` or `consume({s})` on every path before returning.", .{ e.name, e.name });
        try ctx.sink.emit(ctx.gpa, ctx.source, bs, @intCast(lexer.tokenEnd(ctx.source, ctx.tags[ti], bs)), "E_RESOURCE_LEAK", "linear resource handle leaked without `.close()` or `consume(...)`", ce, tip, null);
    }
}

fn emitUseAfterClose(ctx: *const Ctx, tok_i: usize, name: []const u8, double_close: bool) !void {
    const bs = ctx.starts[tok_i];
    const ce = if (double_close) try ctx.sink.allocPrint(ctx.gpa, "action '{s}' closes '{s}' more than once", .{ ctx.action_name, name }) else try ctx.sink.allocPrint(ctx.gpa, "action '{s}' uses '{s}' after `.close()`", .{ ctx.action_name, name });
    try ctx.sink.emit(ctx.gpa, ctx.source, bs, @intCast(lexer.tokenEnd(ctx.source, ctx.tags[tok_i], bs)), "E_USE_AFTER_CLOSE", "linear resource handle used or closed after already being closed", ce, "Move all uses before `.close()` and close each handle at most once.", null);
}

fn findStmtEnd(ctx: *const Ctx, start: usize, lim: usize) usize {
    var k = start + 1;
    var d: usize = 0;
    while (k < lim) : (k += 1) {
        if (ctx.tags[k] == .l_paren or ctx.tags[k] == .l_bracket or ctx.tags[k] == .l_brace) d += 1
        else if (ctx.tags[k] == .r_paren or ctx.tags[k] == .r_bracket) d -|= 1
        else if (ctx.tags[k] == .r_brace) { if (d == 0) return k; d -= 1; }
        if (d == 0 and k > start and ctx.tags[k - 1] != .eq and lexer.hasNewlineBetween(ctx.source, ctx.tokens, k - 1, k)) return k;
    }
    return lim;
}

fn isLinearType(name: []const u8) bool {
    for ([_][]const u8{ "VideoFrame", "WebSocket", "EventSource", "GPUDevice", "GPUBuffer", "ReadableStream", "AudioContext" }) |t| if (std.mem.eql(u8, name, t)) return true;
    return false;
}

test "resource_proof: clean open->importExternalTexture->close passes; early-return leak & use-after-close fail" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");
    const clean = "action ok_frame(skip: u8) effects pure { let frame = VideoFrame(0)\n if skip == 1 { frame.close()\n return }\n let tex = importExternalTexture(frame)\n frame.close() }";
    var u_ok = try syntax.parseUnit(gpa, clean);
    defer u_ok.deinit(gpa);
    var r_ok = try root.verify(gpa, clean, &u_ok);
    defer r_ok.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r_ok.diagnostics.items.len);
    for ([_]struct { src: []const u8, code: []const u8 }{
        .{ .src = "action leak_early(skip: u8) effects pure { let frame = VideoFrame(0)\n if skip == 1 { return }\n let tex = importExternalTexture(frame)\n frame.close() }", .code = "E_RESOURCE_LEAK" },
        .{ .src = "action leak_branch(c: u8) effects pure { let buf: GPUBuffer = alloc(64)\n if c == 1 { buf.close() } }", .code = "E_RESOURCE_LEAK" },
        .{ .src = "action dbl_close(frame: VideoFrame) effects pure { frame.close()\n frame.close() }", .code = "E_USE_AFTER_CLOSE" },
        .{ .src = "action uac(frame: consume VideoFrame) effects pure { frame.close()\n let tex = importExternalTexture(frame) }", .code = "E_USE_AFTER_CLOSE" },
    }) |c| {
        var u = try syntax.parseUnit(gpa, c.src);
        defer u.deinit(gpa);
        var r = try root.verify(gpa, c.src, &u);
        defer r.deinit(gpa);
        try std.testing.expect(r.hasCode(c.code));
    }
}

test "resource_proof: consume transfer and borrow parameter pass cleanly" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");
    const src = "action use_borrow(frame: borrow VideoFrame) effects pure { let t = importExternalTexture(frame) }\naction move_ws() effects pure { let ws = WebSocket(0)\n consume(ws) }";
    var u = try syntax.parseUnit(gpa, src);
    defer u.deinit(gpa);
    var r = try root.verify(gpa, src, &u);
    defer r.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r.diagnostics.items.len);
}
