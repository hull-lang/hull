//! Tarjan SCC livelock prover and state/event limit checker for `machine_bmc`.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `slab_ir`, `layout`, `scan`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const layout = @import("layout.zig");
const scan = @import("scan.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const machine_ir = ir_mod.machine_ir;
const DiagSink = layout.DiagSink;

pub fn tokSpan(source: []const u8, tags: []const Tag, starts: []const u32, tok_idx: u32) struct { bs: u32, be: u32 } {
    if (starts.len == 0) return .{ .bs = 0, .be = 0 };
    const idx = @min(@as(usize, tok_idx), starts.len - 1);
    const bs = starts[idx];
    return .{ .bs = bs, .be = @intCast(lexer.tokenEnd(source, tags[idx], bs)) };
}

pub fn checkLimits(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    m: *const machine_ir.MachineSpec,
    body_start: u32,
    end_tok: u32,
    sink: DiagSink,
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const lim = @min(@as(usize, end_tok) -| 1, tags.len);
    var i: usize = @min(@as(usize, body_start) + 1, lim);
    var state_count: usize = 0;
    var overflow_state_tok: ?u32 = null;
    var seen_events: std.StringHashMapUnmanaged(void) = .empty;
    defer seen_events.deinit(gpa);
    var overflow_event_tok: ?u32 = null;

    while (i < lim) : (i += 1) {
        if (tags[i] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "state")) {
            const name_i = scan.skipComments(tags, i + 1, lim);
            if (name_i < lim and scan.isWordTag(tags[name_i])) {
                var cur = scan.skipComments(tags, name_i + 1, lim);
                if (cur < lim and tags[cur] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, cur), "@terminal")) {
                    cur = scan.skipComments(tags, cur + 1, lim);
                }
                if (cur < lim and tags[cur] == .l_brace) {
                    const rb = scan.findMatchingBrace(tags, cur, lim) orelse lim;
                    state_count += 1;
                    if (state_count == 256 and overflow_state_tok == null) overflow_state_tok = @intCast(name_i);
                    var j = cur + 1;
                    while (j < rb) : (j += 1) {
                        if (tags[j] != .kw_on) continue;
                        const ev_i = scan.skipComments(tags, j + 1, rb);
                        const arr_i = if (ev_i < rb and scan.isWordTag(tags[ev_i])) scan.skipComments(tags, ev_i + 1, rb) else rb;
                        if (arr_i < rb and tags[arr_i] == .arrow) {
                            const ev = lexer.sliceOf(source, tokens, ev_i);
                            try seen_events.put(gpa, ev, {});
                            if (seen_events.count() == 256 and overflow_event_tok == null) overflow_event_tok = @intCast(ev_i);
                        }
                    }
                    i = rb;
                }
            }
        }
    }

    if (state_count > 255) {
        const sp = tokSpan(source, tags, starts, overflow_state_tok orelse m.name_tok);
        const ce = try sink.allocPrint(gpa, "machine '{s}' declares {d} states (max 255)", .{ m.name, state_count });
        try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_LIMIT_EXCEEDED", "state machine exceeds maximum of 255 states", ce, "Split the machine into smaller hierarchical machines with <= 255 states each.", null);
    }
    if (seen_events.count() > 255) {
        const sp = tokSpan(source, tags, starts, overflow_event_tok orelse m.name_tok);
        const ce = try sink.allocPrint(gpa, "machine '{s}' declares {d} distinct events (max 255)", .{ m.name, seen_events.count() });
        try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_LIMIT_EXCEEDED", "state machine exceeds maximum of 255 distinct events", ce, "Reduce distinct events to <= 255 or split into multiple state machines.", null);
    }
}

pub fn checkLiveness(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, m: *const machine_ir.MachineSpec, sink: DiagSink) !void {
    const n = m.states.items.len;
    if (n <= 1 or n > 255 or !m.initial_found or m.initial_idx >= n) return;

    var reachable = [_]bool{false} ** 256;
    var can_escape = [_]bool{false} ** 256;
    var q: [256]u8 = undefined;
    var head: usize = 0;
    var tail: usize = 1;
    reachable[m.initial_idx] = true;
    q[0] = m.initial_idx;
    while (head < tail) : (head += 1) {
        for (m.transitions.items) |tr| if (tr.from_state == q[head]) {
            const nxt = tr.to_state orelse continue;
            if (nxt < n and !reachable[nxt] and tail < q.len) {
                reachable[nxt] = true;
                q[tail] = nxt;
                tail += 1;
            }
        };
    }

    head = 0;
    tail = 1;
    can_escape[m.initial_idx] = true;
    q[0] = m.initial_idx;
    for (m.states.items) |st| if (st.is_terminal and !can_escape[st.ordinal] and tail < q.len) {
        can_escape[st.ordinal] = true;
        q[tail] = st.ordinal;
        tail += 1;
    };
    while (head < tail) : (head += 1) {
        for (m.transitions.items) |tr| if ((tr.to_state orelse 255) == q[head] and tr.from_state < n and !can_escape[tr.from_state] and tail < q.len) {
            can_escape[tr.from_state] = true;
            q[tail] = tr.from_state;
            tail += 1;
        };
    }

    var tj: Tarjan = .{ .m = m };
    for (0..n) |idx| {
        const u: u8 = @intCast(idx);
        if (reachable[u] and tj.index[u] == 0) tj.visit(u);
    }

    const tags = unit.tokens.items(.tag);
    const starts = unit.tokens.items(.start);
    for (0..tj.num_comps) |cid| {
        const first = tj.comp_first[cid];
        if (!reachable[first] or can_escape[first]) continue;
        var has_self = false;
        var has_exit = false;
        for (m.transitions.items) |tr| {
            const to = tr.to_state orelse continue;
            if (tr.from_state >= n or to >= n or tj.comp_id[tr.from_state] != cid) continue;
            if (to == tr.from_state) has_self = true;
            if (tj.comp_id[to] != cid) has_exit = true;
        }
        if ((tj.comp_size[cid] < 2 and !has_self) or has_exit) continue;
        const st = m.states.items[first];
        const sp = tokSpan(source, tags, starts, st.tok_idx);
        const ce = try sink.allocPrint(gpa, "machine '{s}' trap cycle at state '{s}' (size {d}) cannot reach initial '{s}' or any `@terminal` state", .{ m.name, st.name, tj.comp_size[cid], m.initial_state });
        try sink.emit(gpa, source, sp.bs, sp.be, "E_MACHINE_LIVELOCK", "non-terminal state cycle cannot escape to `initial` or any `@terminal` state (livelock)", ce, "Add an escape transition back to `initial` or to a `@terminal` state.", null);
    }
}

const Tarjan = struct {
    m: *const machine_ir.MachineSpec,
    next_idx: u16 = 1,
    sp: usize = 0,
    num_comps: u16 = 0,
    index: [256]u16 = [_]u16{0} ** 256,
    lowlink: [256]u16 = [_]u16{0} ** 256,
    on_stack: [256]bool = [_]bool{false} ** 256,
    stack: [256]u8 = undefined,
    comp_id: [256]u16 = [_]u16{0} ** 256,
    comp_size: [256]u16 = [_]u16{0} ** 256,
    comp_first: [256]u8 = [_]u8{0} ** 256,

    fn visit(self: *Tarjan, v: u8) void {
        self.index[v] = self.next_idx;
        self.lowlink[v] = self.next_idx;
        self.next_idx += 1;
        self.stack[self.sp] = v;
        self.sp += 1;
        self.on_stack[v] = true;
        for (self.m.transitions.items) |tr| {
            if (tr.from_state != v) continue;
            const w = tr.to_state orelse continue;
            if (w >= self.m.states.items.len) continue;
            if (self.index[w] == 0) {
                self.visit(w);
                self.lowlink[v] = @min(self.lowlink[v], self.lowlink[w]);
            } else if (self.on_stack[w]) {
                self.lowlink[v] = @min(self.lowlink[v], self.index[w]);
            }
        }
        if (self.lowlink[v] == self.index[v]) {
            const cid = self.num_comps;
            self.num_comps += 1;
            var first: u8 = v;
            while (self.sp > 0) {
                self.sp -= 1;
                const w = self.stack[self.sp];
                self.on_stack[w] = false;
                self.comp_id[w] = cid;
                self.comp_size[cid] += 1;
                if (w < first) first = w;
                if (w == v) break;
            }
            self.comp_first[cid] = first;
        }
    }
};
