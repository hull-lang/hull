//! Temporal bounded model checker for `machine` declarations (Pass 10 in `hull-verify`):
//! - `E_MACHINE_SAFETY_VIOLATION`: transition violates `@never(State, EVENT -> Target)`
//!   or `never(State: EVENT -> Target)` safety invariant (in block or comments)
//! - `E_MACHINE_INVALID_NEVER`: malformed `@never(...)` syntax or unknown state in `@never(...)`
//! - `E_MACHINE_UNKNOWN_HOOK`: `entry:`, `exit:`, or `do` references an undeclared action
//! - `E_MACHINE_LIMIT_EXCEEDED`: machine declares > 255 states or > 255 distinct events
//! - `E_MACHINE_LIVELOCK`: multi-state machine contains a reachable non-`@terminal` trap SCC
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `slab_ir`, `layout`, `scan`, `suggest`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const layout = @import("layout.zig");
const scan = @import("scan.zig");
const suggest = @import("suggest.zig");
const liveness = @import("machine_bmc_liveness.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const machine_ir = ir_mod.machine_ir;
const DiagSink = layout.DiagSink;
const tokSpan = liveness.tokSpan;

const NeverRule = struct {
    from: []const u8,
    event: ?[]const u8,
    to: []const u8,
    tok_idx: u32,
};

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, sink: DiagSink) !void {
    var machines: std.ArrayList(machine_ir.MachineSpec) = .empty;
    defer {
        for (machines.items) |*m| m.deinit(gpa);
        machines.deinit(gpa);
    }
    try machine_ir.extract(gpa, source, unit, &machines);
    if (machines.items.len == 0) return;

    const decls = &unit.parse.decls;
    var action_names: std.ArrayList([]const u8) = .empty;
    defer action_names.deinit(gpa);
    for (decls.items(.kind), decls.items(.name_id)) |k, nid| {
        if (k == .action) {
            const an = unit.pool.slice(nid);
            if (an.len > 0) try action_names.append(gpa, an);
        }
    }

    var mi: usize = 0;
    for (decls.items(.kind), 0..) |k, di| {
        if (k != .machine) continue;
        if (mi >= machines.items.len) break;
        const m = &machines.items[mi];
        mi += 1;
        const st = decls.items(.start_tok)[di];
        const bs = decls.items(.body_start_tok)[di];
        const et = decls.items(.end_tok)[di];
        try liveness.checkLimits(gpa, source, unit, m, bs, et, sink);
        try checkActionHooks(gpa, source, unit, m, action_names.items, sink);
        try checkSafetyRules(gpa, source, unit, m, st, bs, et, sink);
        try liveness.checkLiveness(gpa, source, unit, m, sink);
    }
}

fn checkActionHooks(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    m: *const machine_ir.MachineSpec,
    actions: []const []const u8,
    sink: DiagSink,
) !void {
    const tags = unit.tokens.items(.tag);
    const starts = unit.tokens.items(.start);
    for (m.states.items) |st| {
        if (st.entry_action.len > 0 and !hasName(actions, st.entry_action)) {
            try emitUnknownHook(gpa, source, tags, starts, m.name, "entry", st.entry_action, st.tok_idx, actions, sink);
        }
        if (st.exit_action.len > 0 and !hasName(actions, st.exit_action)) {
            try emitUnknownHook(gpa, source, tags, starts, m.name, "exit", st.exit_action, st.tok_idx, actions, sink);
        }
    }
    for (m.transitions.items) |tr| {
        if (tr.action_name.len > 0 and !hasName(actions, tr.action_name)) {
            try emitUnknownHook(gpa, source, tags, starts, m.name, "do", tr.action_name, tr.tok_idx, actions, sink);
        }
    }
}

fn emitUnknownHook(
    gpa: std.mem.Allocator,
    source: []const u8,
    tags: []const Tag,
    starts: []const u32,
    machine_name: []const u8,
    hook_kind: []const u8,
    hook_name: []const u8,
    tok_idx: u32,
    actions: []const []const u8,
    sink: DiagSink,
) !void {
    const sp = tokSpan(source, tags, starts, tok_idx);
    const match = suggest.findClosest(hook_name, actions);
    const ce = try sink.allocPrint(gpa, "machine '{s}' `{s}` hook references undeclared action '{s}'", .{ machine_name, hook_kind, hook_name });
    const tip = try suggest.tipWithSuggestion(gpa, sink, "", "Declare `action <name>(...)` or fix the hook action name.", match);
    try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_UNKNOWN_HOOK", "state machine hook references an undeclared action", ce, tip, null);
}

fn checkSafetyRules(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    m: *const machine_ir.MachineSpec,
    start_tok: u32,
    body_start: u32,
    end_tok: u32,
    sink: DiagSink,
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    var rules: std.ArrayList(NeverRule) = .empty;
    defer rules.deinit(gpa);

    var pre: usize = start_tok;
    while (pre > 0 and tags[pre - 1] == .comment) : (pre -= 1) {
        try parseNeverInComment(gpa, source, tags, starts, @intCast(pre - 1), lexer.sliceOf(source, tokens, pre - 1), m.name, &rules, sink);
    }

    const lim = @min(@as(usize, end_tok), tags.len);
    var i: usize = @min(@as(usize, body_start) + 1, lim);
    while (i < lim) : (i += 1) {
        if (tags[i] == .comment) {
            try parseNeverInComment(gpa, source, tags, starts, @intCast(i), lexer.sliceOf(source, tokens, i), m.name, &rules, sink);
            continue;
        }
        const lex = lexer.sliceOf(source, tokens, i);
        const is_never = (tags[i] == .annotation and std.mem.eql(u8, lex, "@never")) or
            (tags[i] == .ident and std.mem.eql(u8, lex, "never"));
        if (!is_never) continue;
        const lp = scan.skipComments(tags, i + 1, lim);
        if (lp >= lim or tags[lp] != .l_paren) {
            const sp = tokSpan(source, tags, starts, @intCast(i));
            const ce = try sink.allocPrint(gpa, "machine '{s}' has malformed `{s}` rule missing '('", .{ m.name, lex });
            try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_INVALID_NEVER", "malformed `@never` safety invariant", ce, "Use `@never(FromState, EVENT -> ToState)` or `@never(FromState -> ToState)`.", null);
            continue;
        }
        const rp = scan.findMatchingParen(tags, lp, lim) orelse {
            const sp = tokSpan(source, tags, starts, @intCast(i));
            const ce = try sink.allocPrint(gpa, "machine '{s}' has unclosed `{s}(` rule", .{ m.name, lex });
            try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_INVALID_NEVER", "malformed `@never` safety invariant", ce, "Close the `@never(...)` parenthesis.", null);
            continue;
        };
        if (parseNeverTokens(source, tokens, lp + 1, rp, @intCast(i))) |rule| {
            try rules.append(gpa, rule);
        } else {
            const sp = tokSpan(source, tags, starts, @intCast(i));
            const ce = try sink.allocPrint(gpa, "machine '{s}' has invalid `@never(...)` syntax", .{m.name});
            try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_INVALID_NEVER", "malformed `@never` safety invariant", ce, "Use `@never(FromState, EVENT -> ToState)` or `@never(FromState -> ToState)`.", null);
        }
        i = rp;
    }

    var state_names: std.ArrayList([]const u8) = .empty;
    defer state_names.deinit(gpa);
    for (m.states.items) |st| try state_names.append(gpa, st.name);

    for (rules.items) |rule| {
        if (!std.mem.eql(u8, rule.from, "*") and m.findState(rule.from) == null) {
            const sp = tokSpan(source, tags, starts, rule.tok_idx);
            const match = suggest.findClosest(rule.from, state_names.items);
            const ce = try sink.allocPrint(gpa, "machine '{s}' `@never` rule references undeclared source state '{s}'", .{ m.name, rule.from });
            const tip = try suggest.tipWithSuggestion(gpa, sink, "", "Use a declared state name or `*` in `@never(...)`.", match);
            try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_INVALID_NEVER", "`@never` safety invariant references an undeclared state", ce, tip, null);
            continue;
        }
        if (!std.mem.eql(u8, rule.to, "*") and m.findState(rule.to) == null) {
            const sp = tokSpan(source, tags, starts, rule.tok_idx);
            const match = suggest.findClosest(rule.to, state_names.items);
            const ce = try sink.allocPrint(gpa, "machine '{s}' `@never` rule references undeclared target state '{s}'", .{ m.name, rule.to });
            const tip = try suggest.tipWithSuggestion(gpa, sink, "", "Use a declared state name or `*` in `@never(...)`.", match);
            try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_INVALID_NEVER", "`@never` safety invariant references an undeclared state", ce, tip, null);
            continue;
        }
        for (m.transitions.items) |tr| {
            if (tr.from_state >= m.states.items.len or tr.event_idx >= m.events.items.len) continue;
            const from_name = m.states.items[tr.from_state].name;
            const ev_name = m.events.items[tr.event_idx];
            if (!patMatch(rule.from, from_name) or !patMatch(rule.to, tr.to_state_name)) continue;
            if (rule.event) |ev| if (!patMatch(ev, ev_name)) continue;
            const sp = tokSpan(source, tags, starts, tr.tok_idx);
            const ce = try sink.allocPrint(gpa, "machine '{s}' violates `@never({s}, {s} -> {s})` via `{s} --{s}--> {s}`", .{ m.name, rule.from, rule.event orelse "*", rule.to, from_name, ev_name, tr.to_state_name });
            try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_SAFETY_VIOLATION", "state machine transition violates `@never` safety invariant", ce, "Remove the forbidden transition or update the `@never(...)` safety contract.", null);
        }
    }
}

fn parseNeverTokens(source: []const u8, tokens: *const TokenList, start: usize, end: usize, tok_idx: u32) ?NeverRule {
    const tags = tokens.items(.tag);
    const a = scan.skipComments(tags, start, end);
    if (a >= end or (!scan.isWordTag(tags[a]) and tags[a] != .star)) return null;
    const sep = scan.skipComments(tags, a + 1, end);
    if (sep >= end) return null;
    if (tags[sep] == .arrow) {
        const tgt = scan.skipComments(tags, sep + 1, end);
        if (tgt >= end or (!scan.isWordTag(tags[tgt]) and tags[tgt] != .star)) return null;
        if (scan.skipComments(tags, tgt + 1, end) != end) return null;
        return .{ .from = lexer.sliceOf(source, tokens, a), .event = null, .to = lexer.sliceOf(source, tokens, tgt), .tok_idx = tok_idx };
    }
    if (tags[sep] != .comma and tags[sep] != .colon) return null;
    const ev = scan.skipComments(tags, sep + 1, end);
    const arr = if (ev < end and (scan.isWordTag(tags[ev]) or tags[ev] == .star)) scan.skipComments(tags, ev + 1, end) else end;
    const tgt = if (arr < end and tags[arr] == .arrow) scan.skipComments(tags, arr + 1, end) else end;
    if (tgt >= end or (!scan.isWordTag(tags[tgt]) and tags[tgt] != .star)) return null;
    if (scan.skipComments(tags, tgt + 1, end) != end) return null;
    return .{ .from = lexer.sliceOf(source, tokens, a), .event = lexer.sliceOf(source, tokens, ev), .to = lexer.sliceOf(source, tokens, tgt), .tok_idx = tok_idx };
}

fn parseNeverInComment(
    gpa: std.mem.Allocator,
    source: []const u8,
    tags: []const Tag,
    starts: []const u32,
    tok_idx: u32,
    text: []const u8,
    machine_name: []const u8,
    out: *std.ArrayList(NeverRule),
    sink: DiagSink,
) !void {
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, text, pos, "never(")) |idx| {
        pos = idx + 6;
        if (idx > 0 and (std.ascii.isAlphanumeric(text[idx - 1]) or text[idx - 1] == '_')) continue;
        const close = std.mem.indexOfScalarPos(u8, text, pos, ')') orelse {
            const sp = tokSpan(source, tags, starts, tok_idx);
            const ce = try sink.allocPrint(gpa, "machine '{s}' has unclosed `never(` comment rule", .{machine_name});
            try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_INVALID_NEVER", "malformed `@never` safety invariant in comment", ce, "Close `never(FromState, EVENT -> ToState)`.", null);
            break;
        };
        const inner = std.mem.trim(u8, text[pos..close], " \t");
        pos = close + 1;
        const arr = std.mem.indexOf(u8, inner, "->") orelse {
            const sp = tokSpan(source, tags, starts, tok_idx);
            const ce = try sink.allocPrint(gpa, "machine '{s}' comment `never({s})` is missing `->`", .{ machine_name, inner });
            try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_INVALID_NEVER", "malformed `@never` safety invariant in comment", ce, "Use `never(FromState, EVENT -> ToState)`.", null);
            continue;
        };
        const lhs = std.mem.trim(u8, inner[0..arr], " \t");
        const rhs = std.mem.trim(u8, inner[arr + 2 ..], " \t");
        if (lhs.len == 0 or rhs.len == 0) {
            const sp = tokSpan(source, tags, starts, tok_idx);
            const ce = try sink.allocPrint(gpa, "machine '{s}' comment `never({s})` has empty state", .{ machine_name, inner });
            try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_INVALID_NEVER", "malformed `@never` safety invariant in comment", ce, "Use `never(FromState, EVENT -> ToState)`.", null);
            continue;
        }
        if (std.mem.indexOfAny(u8, lhs, ",:")) |sep| {
            const from = std.mem.trim(u8, lhs[0..sep], " \t");
            const ev = std.mem.trim(u8, lhs[sep + 1 ..], " \t");
            if (from.len > 0 and ev.len > 0) try out.append(gpa, .{ .from = from, .event = ev, .to = rhs, .tok_idx = tok_idx }) else {
                const sp = tokSpan(source, tags, starts, tok_idx);
                const ce = try sink.allocPrint(gpa, "machine '{s}' comment `never({s})` has empty state or event", .{ machine_name, inner });
                try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_INVALID_NEVER", "malformed `@never` safety invariant in comment", ce, "Use `never(FromState, EVENT -> ToState)`.", null);
            }
        } else {
            try out.append(gpa, .{ .from = lhs, .event = null, .to = rhs, .tok_idx = tok_idx });
        }
    }
}

fn hasName(list: []const []const u8, target: []const u8) bool {
    for (list) |s| if (std.mem.eql(u8, s, target)) return true;
    return false;
}

fn patMatch(pat: []const u8, val: []const u8) bool {
    return std.mem.eql(u8, pat, "*") or std.mem.eql(u8, pat, val);
}

test "machine_bmc catches E_MACHINE_SAFETY_VIOLATION, E_MACHINE_LIVELOCK, invalid @never, unknown hooks, >255 states" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");
    for ([_]struct { src: []const u8, code: []const u8 }{
        .{ .src = "machine Alert { initial: Closed\n @never(Open, OUTSIDE_CLICK -> Closed)\n state Closed { on OPEN -> Open }\n state Open { on OUTSIDE_CLICK -> Closed } }", .code = "E_MACHINE_SAFETY_VIOLATION" },
        .{ .src = "// never(Open: OUTSIDE_CLICK -> Closed)\nmachine AlertC { initial: Closed\n state Closed { on OPEN -> Open }\n state Open { on OUTSIDE_CLICK -> Closed } }", .code = "E_MACHINE_SAFETY_VIOLATION" },
        .{ .src = "machine LoopPair { initial: Idle\n state Idle { on GO -> Ping }\n state Ping { on T -> Pong }\n state Pong { on T -> Ping } }", .code = "E_MACHINE_LIVELOCK" },
        .{ .src = "machine LoopSelf { initial: Start\n state Start { on FAIL -> Spin }\n state Spin { on RETRY -> Spin } }", .code = "E_MACHINE_LIVELOCK" },
        .{ .src = "machine TypoNever { initial: Closed\n @never(Opne, EV -> Closed)\n state Closed { on OPEN -> Open }\n state Open { on CLOSE -> Closed } }", .code = "E_MACHINE_INVALID_NEVER" },
        .{ .src = "machine BadNever { initial: Closed\n @never(Open CLOSED)\n state Closed { on OPEN -> Open }\n state Open { on CLOSE -> Closed } }", .code = "E_MACHINE_INVALID_NEVER" },
        .{ .src = "machine BadHook { initial: Closed\n state Closed { on OPEN -> Open do missing_act }\n state Open { on CLOSE -> Closed } }", .code = "E_MACHINE_UNKNOWN_HOOK" },
    }) |c| {
        var u = try syntax.parseUnit(gpa, c.src);
        defer u.deinit(gpa);
        var r = try root.verify(gpa, c.src, &u);
        defer r.deinit(gpa);
        try std.testing.expect(r.hasCode(c.code));
    }

    var big: std.ArrayList(u8) = .empty;
    defer big.deinit(gpa);
    try big.appendSlice(gpa, "machine Huge {\n  initial: S0\n");
    for (0..256) |idx| {
        try big.print(gpa, "  state S{d} {{ on NEXT -> S{d} }}\n", .{ idx, (idx + 1) % 256 });
    }
    try big.appendSlice(gpa, "}\n");
    var u_big = try syntax.parseUnit(gpa, big.items);
    defer u_big.deinit(gpa);
    var r_big = try root.verify(gpa, big.items, &u_big);
    defer r_big.deinit(gpa);
    try std.testing.expect(r_big.hasCode("E_MACHINE_LIMIT_EXCEEDED"));
}

test "machine_bmc passes valid safety invariants and self-loops with @terminal escape" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");
    const ok_src =
        \\machine AlertDialog { initial: Closed, @never(Open, OUTSIDE_CLICK -> Closed), state Closed { on OPEN -> Open }, state Open { on CONFIRM -> Closed, on CANCEL -> Closed } }
        \\machine RetryJob { initial: Queued, never(Done: * -> Queued), state Queued { on START -> Running }, state Running { on RETRY -> Running, on OK -> Done }, @terminal state Done {} }
    ;
    var u = try syntax.parseUnit(gpa, ok_src);
    defer u.deinit(gpa);
    var r = try root.verify(gpa, ok_src, &u);
    defer r.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), r.diagnostics.items.len);
}
