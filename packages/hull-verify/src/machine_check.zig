//! Compile-time finite state machine proofs (Pass 9 in `hull-verify`):
//! - `E_MACHINE_EMPTY`: machine declares 0 states
//! - `E_MACHINE_UNKNOWN_INITIAL`: `initial:` references an undeclared state
//! - `E_MACHINE_UNKNOWN_STATE`: `on EVENT -> Target` references an undeclared state
//! - `E_MACHINE_DUP_TRANSITION`: duplicate `(state, event)` transition (non-determinism forbidden)
//! - `E_MACHINE_UNREACHABLE`: BFS from `initial_idx` finds an unreachable declared state
//! - `E_MACHINE_DEADLOCK`: non-`@terminal` state has 0 outgoing transitions (when > 1 state)
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `slab_ir`, and `layout`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const layout = @import("layout.zig");
const scan = @import("scan.zig");
const suggest = @import("suggest.zig");

const lexer = syntax.lexer;
const machine_ir = ir_mod.machine_ir;
const DiagSink = layout.DiagSink;

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, sink: DiagSink) !void {
    var machines: std.ArrayList(machine_ir.MachineSpec) = .empty;
    defer {
        for (machines.items) |*m| m.deinit(gpa);
        machines.deinit(gpa);
    }
    try machine_ir.extract(gpa, source, unit, &machines);
    if (machines.items.len == 0) return;

    const tags = unit.tokens.items(.tag);
    const starts = unit.tokens.items(.start);

    for (machines.items) |*m| {
        if (m.states.items.len == 0) {
            const sp = tokSpan(source, tags, starts, m.name_tok);
            const ce = try sink.allocPrint(gpa, "machine '{s}' declares 0 states", .{m.name});
            try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_EMPTY", "state machine declares zero states", ce, "Declare at least one `state <Name> { ... }` block inside the machine.", null);
            continue;
        }

        var state_names: std.ArrayList([]const u8) = .empty;
        defer state_names.deinit(gpa);
        for (m.states.items) |st| try state_names.append(gpa, st.name);

        if (m.initial_state.len > 0 and !m.initial_found) {
            const sp = tokSpan(source, tags, starts, m.initial_tok);
            const match = suggest.findClosest(m.initial_state, state_names.items);
            const fix = try suggest.makeFix(gpa, sink, sp.bs, sp.be, match);
            const ce = try sink.allocPrint(gpa, "machine '{s}' initial state '{s}' is not declared", .{ m.name, m.initial_state });
            const tip = try suggest.tipWithSuggestion(gpa, sink, "", "Set `initial:` to one of the states declared in this machine.", match);
            try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_UNKNOWN_INITIAL", "machine `initial` references an undeclared state", ce, tip, fix);
        }

        for (m.transitions.items, 0..) |tr, ti| {
            const from_name = if (tr.from_state < m.states.items.len) m.states.items[tr.from_state].name else "?";
            const ev_name = if (tr.event_idx < m.events.items.len) m.events.items[tr.event_idx] else "?";
            if (tr.to_state == null) {
                const tgt_tok = findTransitionTargetTok(tags, tr.tok_idx);
                const sp = tokSpan(source, tags, starts, tgt_tok);
                const match = suggest.findClosest(tr.to_state_name, state_names.items);
                const fix = try suggest.makeFix(gpa, sink, sp.bs, sp.be, match);
                const ce = try sink.allocPrint(gpa, "machine '{s}' transition '{s} --{s}--> {s}' targets undeclared state", .{ m.name, from_name, ev_name, tr.to_state_name });
                const tip = try suggest.tipWithSuggestion(gpa, sink, "", "Declare the target state or fix the transition target name.", match);
                try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_UNKNOWN_STATE", "state machine transition targets an undeclared state", ce, tip, fix);
            }
            for (m.transitions.items[0..ti]) |prev| {
                if (prev.from_state == tr.from_state and prev.event_idx == tr.event_idx) {
                    const sp = tokSpan(source, tags, starts, tr.tok_idx);
                    const ce = try sink.allocPrint(gpa, "machine '{s}' state '{s}' handles event '{s}' multiple times", .{ m.name, from_name, ev_name });
                    try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_DUP_TRANSITION", "duplicate (state, event) transition — non-determinism is forbidden", ce, "Keep a single deterministic `on <EVENT> -> <Target>` transition per state.", null);
                    break;
                }
            }
        }

        if (m.initial_found and m.initial_idx < m.states.items.len) {
            var visited = [_]bool{false} ** 256;
            var queue: [256]u8 = undefined;
            var head: usize = 0;
            var tail: usize = 0;
            visited[m.initial_idx] = true;
            queue[tail] = m.initial_idx;
            tail += 1;

            while (head < tail) : (head += 1) {
                const cur = queue[head];
                for (m.transitions.items) |tr| {
                    if (tr.from_state != cur) continue;
                    const nxt = tr.to_state orelse continue;
                    if (nxt < m.states.items.len and !visited[nxt] and tail < queue.len) {
                        visited[nxt] = true;
                        queue[tail] = nxt;
                        tail += 1;
                    }
                }
            }

            for (m.states.items) |st| {
                if (!visited[st.ordinal]) {
                    const sp = tokSpan(source, tags, starts, st.tok_idx);
                    const ce = try sink.allocPrint(gpa, "machine '{s}' state '{s}' is unreachable from '{s}'", .{ m.name, st.name, m.initial_state });
                    try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_UNREACHABLE", "state is unreachable from machine `initial` state", ce, "Add a transition path from `initial` to this state or remove the dead state.", null);
                }
            }
        }

        if (m.states.items.len > 1) {
            for (m.states.items) |st| {
                if (st.is_terminal) continue;
                var outgoing: u32 = 0;
                for (m.transitions.items) |tr| {
                    if (tr.from_state == st.ordinal) outgoing += 1;
                }
                if (outgoing == 0) {
                    const sp = tokSpan(source, tags, starts, st.tok_idx);
                    const ce = try sink.allocPrint(gpa, "machine '{s}' non-terminal state '{s}' has 0 outgoing transitions", .{ m.name, st.name });
                    try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_DEADLOCK", "non-terminal state has zero outgoing transitions (deadlock)", ce, "Add an outgoing `on <EVENT> -> <Target>` transition or mark the state `@terminal`.", null);
                }
            }
        }
    }
}

fn findTransitionTargetTok(tags: []const lexer.Tag, on_tok: u32) u32 {
    const ev_i = scan.skipComments(tags, @as(usize, on_tok) + 1, tags.len);
    const arr_i = if (ev_i < tags.len) scan.skipComments(tags, ev_i + 1, tags.len) else tags.len;
    const tgt_i = if (arr_i < tags.len and tags[arr_i] == .arrow) scan.skipComments(tags, arr_i + 1, tags.len) else tags.len;
    return if (tgt_i < tags.len and scan.isWordTag(tags[tgt_i])) @intCast(tgt_i) else on_tok;
}

fn tokSpan(source: []const u8, tags: []const lexer.Tag, starts: []const u32, tok_idx: u32) struct { bs: u32, be: u32 } {
    if (starts.len == 0) return .{ .bs = 0, .be = 0 };
    const idx = @min(@as(usize, tok_idx), starts.len - 1);
    const bs = starts[idx];
    const be: u32 = @intCast(lexer.tokenEnd(source, tags[idx], bs));
    return .{ .bs = bs, .be = be };
}

test "machine_check catches all 6 negative state machine proofs" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");
    const cases = [_]struct { src: []const u8, code: []const u8 }{
        .{ .src = "machine Empty {}", .code = "E_MACHINE_EMPTY" },
        .{
            .src =
            \\machine BadInit {
            \\  initial: Ghost
            \\  state Idle { on GO -> Idle }
            \\}
            ,
            .code = "E_MACHINE_UNKNOWN_INITIAL",
        },
        .{
            .src =
            \\machine BadTarget {
            \\  initial: Idle
            \\  state Idle { on GO -> Nowhere }
            \\}
            ,
            .code = "E_MACHINE_UNKNOWN_STATE",
        },
        .{
            .src =
            \\machine NonDet {
            \\  initial: A
            \\  state A {
            \\    on STEP -> B
            \\    on STEP -> A
            \\  }
            \\  state B { on BACK -> A }
            \\}
            ,
            .code = "E_MACHINE_DUP_TRANSITION",
        },
        .{
            .src =
            \\machine Orphan {
            \\  initial: Closed
            \\  state Closed { on OPEN -> Open }
            \\  state Open { on CLOSE -> Closed }
            \\  state NeverReached { on RESET -> Closed }
            \\}
            ,
            .code = "E_MACHINE_UNREACHABLE",
        },
        .{
            .src =
            \\machine Deadlock {
            \\  initial: Running
            \\  state Running { on FAIL -> Stuck }
            \\  state Stuck {}
            \\}
            ,
            .code = "E_MACHINE_DEADLOCK",
        },
    };

    for (cases) |c| {
        var unit = try syntax.parseUnit(gpa, c.src);
        defer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

        var report = try root.verify(gpa, c.src, &unit);
        defer report.deinit(gpa);
        try std.testing.expect(report.hasCode(c.code));
    }
}

test "machine_check passes valid cyclic DialogState and @terminal workflow with 0 diagnostics" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");
    const src =
        \\action on_open() effects pure { assert true }
        \\action focus_first() effects pure { assert true }
        \\action restore_focus() effects pure { assert true }
        \\machine DialogState {
        \\  initial: Closed
        \\  state Closed {
        \\    on OPEN -> Open do on_open
        \\  }
        \\  state Open {
        \\    entry: focus_first
        \\    exit: restore_focus
        \\    on CLOSE -> Closed
        \\    on ESC -> Closed
        \\  }
        \\}
        \\machine CheckoutFlow {
        \\  initial: Cart
        \\  state Cart {
        \\    on SUBMIT -> Paying
        \\    on ABORT -> Cancelled
        \\  }
        \\  state Paying {
        \\    on PAID -> Done
        \\    on RETRY -> Cart
        \\  }
        \\  @terminal state Done {}
        \\  terminal state Cancelled {}
        \\}
        \\machine Singleton {
        \\  initial: Only
        \\  state Only {}
        \\}
    ;

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var report = try root.verify(gpa, src, &unit);
    defer report.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), report.diagnostics.items.len);
}
