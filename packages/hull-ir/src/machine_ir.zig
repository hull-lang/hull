//! Pure Layer 1 state machine IR lowering (`machine` declarations -> `MachineSpec`).
//! Imports ONLY `std`, `slab_syntax`, and `tok_util` (NEVER `slab_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");
const tu = @import("tok_util.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;

pub const MachineState = struct {
    name: []const u8,
    ordinal: u8,
    is_terminal: bool = false,
    entry_action: []const u8 = "",
    exit_action: []const u8 = "",
    tok_idx: u32,
};

pub const MachineTransition = struct {
    from_state: u8,
    event_idx: u8,
    to_state_name: []const u8,
    to_state: ?u8 = null,
    action_name: []const u8 = "",
    tok_idx: u32,
};

pub const MachineSpec = struct {
    name: []const u8,
    name_tok: u32 = 0,
    initial_state: []const u8 = "",
    initial_tok: u32 = 0,
    initial_found: bool = false,
    initial_idx: u8 = 0,
    states: std.ArrayList(MachineState) = .empty,
    events: std.ArrayList([]const u8) = .empty,
    transitions: std.ArrayList(MachineTransition) = .empty,

    pub fn deinit(self: *MachineSpec, gpa: std.mem.Allocator) void {
        self.states.deinit(gpa);
        self.events.deinit(gpa);
        self.transitions.deinit(gpa);
    }

    pub fn findState(self: *const MachineSpec, state_name: []const u8) ?u8 {
        for (self.states.items) |s| if (std.mem.eql(u8, s.name, state_name)) return s.ordinal;
        return null;
    }

    pub fn findEvent(self: *const MachineSpec, event_name: []const u8) ?u8 {
        for (self.events.items, 0..) |ev, idx| if (std.mem.eql(u8, ev, event_name)) return @intCast(idx);
        return null;
    }

    pub fn findTransition(self: *const MachineSpec, from_state: u8, event_idx: u8) ?*const MachineTransition {
        for (self.transitions.items) |*tr| if (tr.from_state == from_state and tr.event_idx == event_idx) return tr;
        return null;
    }

    fn internEvent(self: *MachineSpec, gpa: std.mem.Allocator, event_name: []const u8) !?u8 {
        if (self.findEvent(event_name)) |idx| return idx;
        if (self.events.items.len >= 255) return null;
        const idx: u8 = @intCast(self.events.items.len);
        try self.events.append(gpa, event_name);
        return idx;
    }
};

pub fn extract(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, out_machines: *std.ArrayList(MachineSpec)) !void {
    const tokens = &unit.tokens;
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const name_toks = decls.items(.name_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);

    for (kinds, 0..) |k, di| {
        if (k != .machine) continue;
        var spec: MachineSpec = .{ .name = unit.pool.slice(name_ids[di]), .name_tok = name_toks[di] };
        errdefer spec.deinit(gpa);
        if (body_starts[di] + 1 < end_toks[di]) {
            try parseMachineBody(gpa, source, tokens, body_starts[di] + 1, end_toks[di] - 1, &spec);
        }
        resolveReferences(&spec);
        try out_machines.append(gpa, spec);
    }
}

fn parseMachineBody(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, spec: *MachineSpec) !void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) {
        i = tu.skipComments(tags, i, end);
        if (i >= end) break;
        const lexeme = lexer.sliceOf(source, tokens, i);

        // `initial: <StateName>`
        if (tags[i] == .ident and std.mem.eql(u8, lexeme, "initial")) {
            const c = tu.skipComments(tags, i + 1, end);
            if (c < end and tags[c] == .colon) {
                const v = tu.skipComments(tags, c + 1, end);
                if (v < end and tu.isWordTag(tags[v])) {
                    spec.initial_state = lexer.sliceOf(source, tokens, v);
                    spec.initial_tok = @intCast(v);
                    i = v + 1;
                    continue;
                }
            }
        }

        // `[@terminal | terminal] state <Name> [@terminal] { ... }`
        var is_terminal = false;
        var state_kw = i;
        const is_term_prefix = (tags[i] == .annotation and std.mem.eql(u8, lexeme, "@terminal")) or
            (tags[i] == .ident and std.mem.eql(u8, lexeme, "terminal"));
        if (is_term_prefix) {
            const nxt = tu.skipComments(tags, i + 1, end);
            if (nxt < end and isStateKeyword(source, tokens, nxt)) {
                is_terminal = true;
                state_kw = nxt;
            }
        }

        if (isStateKeyword(source, tokens, state_kw)) {
            const name_i = tu.skipComments(tags, state_kw + 1, end);
            if (name_i >= end or !tu.isWordTag(tags[name_i])) {
                i = state_kw + 1;
                continue;
            }
            var cur = tu.skipComments(tags, name_i + 1, end);
            if (cur < end and tags[cur] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, cur), "@terminal")) {
                is_terminal = true;
                cur = tu.skipComments(tags, cur + 1, end);
            }
            if (cur >= end or tags[cur] != .l_brace) {
                i = cur;
                continue;
            }
            const r_brace = tu.findMatchingBrace(tags, cur, end) orelse break;
            if (spec.states.items.len < 255) {
                var st: MachineState = .{
                    .name = lexer.sliceOf(source, tokens, name_i),
                    .ordinal = @intCast(spec.states.items.len),
                    .is_terminal = is_terminal,
                    .tok_idx = @intCast(name_i),
                };
                try parseStateBody(gpa, source, tokens, cur + 1, r_brace, &st, spec);
                try spec.states.append(gpa, st);
            }
            i = r_brace + 1;
            continue;
        }
        i += 1;
    }
}

fn parseStateBody(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, st: *MachineState, spec: *MachineSpec) !void {
    const tags = tokens.items(.tag);
    var j = start;
    while (j < end) {
        j = tu.skipComments(tags, j, end);
        if (j >= end) break;

        if (tags[j] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, j), "@terminal")) {
            st.is_terminal = true;
            j += 1;
            continue;
        }
        if (tags[j] == .ident) {
            const w = lexer.sliceOf(source, tokens, j);
            if (std.mem.eql(u8, w, "entry") or std.mem.eql(u8, w, "exit")) {
                const c = tu.skipComments(tags, j + 1, end);
                if (c < end and tags[c] == .colon) {
                    const act = tu.skipComments(tags, c + 1, end);
                    if (act < end and tu.isWordTag(tags[act])) {
                        if (w[1] == 'n') st.entry_action = lexer.sliceOf(source, tokens, act) else st.exit_action = lexer.sliceOf(source, tokens, act);
                        j = act + 1;
                        continue;
                    }
                }
            }
        }
        // `on <EVENT> -> <Target> [do <action>]`
        if (tags[j] == .kw_on) {
            const ev_i = tu.skipComments(tags, j + 1, end);
            const arr_i = if (ev_i < end and tu.isWordTag(tags[ev_i])) tu.skipComments(tags, ev_i + 1, end) else end;
            const tgt_i = if (arr_i < end and tags[arr_i] == .arrow) tu.skipComments(tags, arr_i + 1, end) else end;
            if (tgt_i < end and tu.isWordTag(tags[tgt_i])) {
                var action_name: []const u8 = "";
                var next_j = tgt_i + 1;
                const do_i = tu.skipComments(tags, tgt_i + 1, end);
                if (do_i < end and !lexer.hasNewlineBetween(source, tokens, tgt_i, do_i) and tags[do_i] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, do_i), "do")) {
                    const act_i = tu.skipComments(tags, do_i + 1, end);
                    if (act_i < end and tu.isWordTag(tags[act_i])) {
                        action_name = lexer.sliceOf(source, tokens, act_i);
                        next_j = act_i + 1;
                    }
                }
                if (try spec.internEvent(gpa, lexer.sliceOf(source, tokens, ev_i))) |ev_idx| {
                    try spec.transitions.append(gpa, .{
                        .from_state = st.ordinal,
                        .event_idx = ev_idx,
                        .to_state_name = lexer.sliceOf(source, tokens, tgt_i),
                        .action_name = action_name,
                        .tok_idx = @intCast(j),
                    });
                }
                j = next_j;
                continue;
            }
        }
        j += 1;
    }
}

fn resolveReferences(spec: *MachineSpec) void {
    if (spec.initial_state.len > 0) {
        if (spec.findState(spec.initial_state)) |idx| {
            spec.initial_idx = idx;
            spec.initial_found = true;
        } else spec.initial_found = false;
    } else if (spec.states.items.len > 0) {
        spec.initial_state = spec.states.items[0].name;
        spec.initial_idx = 0;
        spec.initial_found = true;
    }
    for (spec.transitions.items) |*tr| tr.to_state = spec.findState(tr.to_state_name);
}

fn isStateKeyword(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return tokens.items(.tag)[idx] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, idx), "state");
}

test "machine_ir lowers cyclic dialog and terminal workflow machines with hooks" {
    const gpa = std.testing.allocator;
    const src =
        \\machine DialogState {
        \\  initial: Closed
        \\  state Closed { on OPEN -> Open do on_open }
        \\  state Open {
        \\    entry: focus_first
        \\    exit: restore_focus
        \\    on CLOSE -> Closed
        \\    on ESC -> Closed
        \\  }
        \\}
        \\machine JobFlow {
        \\  initial: Pending
        \\  state Pending { on START -> Running, on CANCEL -> Cancelled }
        \\  state Running { on FINISH -> Done, on CANCEL -> Cancelled }
        \\  @terminal state Done {}
        \\  terminal state Cancelled {}
        \\}
    ;

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var ir = try @import("root.zig").lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), ir.machines.items.len);

    const dlg = ir.findMachine("DialogState").?;
    try std.testing.expect(dlg.initial_found and dlg.initial_idx == 0);
    try std.testing.expectEqual(@as(usize, 2), dlg.states.items.len);
    try std.testing.expectEqual(@as(usize, 3), dlg.events.items.len);
    try std.testing.expectEqualStrings("focus_first", dlg.states.items[1].entry_action);
    try std.testing.expectEqualStrings("restore_focus", dlg.states.items[1].exit_action);
    try std.testing.expectEqualStrings("on_open", dlg.transitions.items[0].action_name);
    try std.testing.expectEqual(@as(?u8, 1), dlg.transitions.items[0].to_state);

    const flow = ir.findMachine("JobFlow").?;
    try std.testing.expectEqual(@as(usize, 4), flow.states.items.len);
    try std.testing.expectEqual(@as(usize, 3), flow.events.items.len); // CANCEL deduplicated
    try std.testing.expect(flow.states.items[2].is_terminal and flow.states.items[3].is_terminal);
    try std.testing.expectEqual(@as(?u8, 3), flow.findTransition(1, flow.findEvent("CANCEL").?).?.to_state);
    try std.testing.expect(ir.findMachine("Missing") == null);
}
