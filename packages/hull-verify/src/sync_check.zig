//! Pass 14: Compile-Time Sync Mode Safety Verifier (`E_SYNC_CRDT_INVARIANT`).
//! Rejects `@crdt(lww)` tables that participate in a state `machine`, declare a
//! multi-column `invariant`, or are mutated by actions with `requires`/`ensures`
//! contracts. Pure Layer 1: imports ONLY `std`, `slab_syntax`, `slab_ir`, `layout`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const layout = @import("layout.zig");
const scan = @import("scan.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;

pub const FIX_TIP = "Use Mode 1 authoritative rebase (remove @crdt(lww)) to preserve cross-column invariants and machine transitions; reserve @crdt(lww) for ephemeral presence/cursors.";

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, sink: DiagSink) !void {
    if (!hasAnyCrdtAnnotation(source, &unit.tokens)) return;
    var ir = try ir_mod.lower(gpa, source, unit);
    defer ir.deinit(gpa);
    try checkWithIr(gpa, source, unit, &ir, sink);
}

pub fn checkWithIr(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, ir: *const ir_mod.IrModule, sink: DiagSink) !void {
    const tokens, const decls = .{ &unit.tokens, &unit.parse.decls };
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const kinds, const name_ids = .{ decls.items(.kind), decls.items(.name_id) };
    const start_toks, const body_starts, const end_toks = .{ decls.items(.start_tok), decls.items(.body_start_tok), decls.items(.end_tok) };

    for (ir.tables.items) |*tbl| {
        const lww_tok = findCrdtLwwToken(source, unit, ir, tbl.name) orelse continue;
        const bs = starts[lww_tok];
        const be: u32 = @intCast(lexer.tokenEnd(source, tags[lww_tok + 3], starts[lww_tok + 3]));

        if (tableParticipatesInMachine(ir, tbl)) {
            const ce = try sink.allocPrint(gpa, "slab '{s}' is marked @crdt(lww) while participating in a state machine", .{tbl.name});
            try sink.emit(gpa, source, bs, be, "E_SYNC_CRDT_INVARIANT", "`@crdt(lww)` table participates in a state `machine`; per-cell LWW can skip or corrupt legal transitions", ce, FIX_TIP, null);
            continue;
        }

        var flagged = false;
        for (kinds, 0..) |k, di| {
            if (k == .hull and std.mem.eql(u8, unit.pool.slice(name_ids[di]), tbl.name)) {
                if (hasMultiColInvariant(source, tokens, tbl, body_starts[di] + 1, end_toks[di] -| 1)) {
                    const ce = try sink.allocPrint(gpa, "slab '{s}' is marked @crdt(lww) with a multi-column invariant", .{tbl.name});
                    try sink.emit(gpa, source, bs, be, "E_SYNC_CRDT_INVARIANT", "`@crdt(lww)` table declares a multi-column `invariant`; per-cell LWW cannot preserve cross-column invariants", ce, FIX_TIP, null);
                    flagged = true;
                    break;
                }
            }
        }
        if (flagged) continue;

        for (kinds, 0..) |k, di| {
            if (k != .action) continue;
            const act = ir.findAction(unit.pool.slice(name_ids[di])) orelse continue;
            if (!actionMutatesTable(act, tbl.name)) continue;
            if (hasContractClause(tags, start_toks[di], body_starts[di])) {
                const ce = try sink.allocPrint(gpa, "slab '{s}' is marked @crdt(lww) and mutated by contracted action '{s}'", .{ tbl.name, act.name });
                try sink.emit(gpa, source, bs, be, "E_SYNC_CRDT_INVARIANT", "`@crdt(lww)` table is mutated by an action with `requires`/`ensures` contracts; per-cell LWW can violate them", ce, FIX_TIP, null);
                break;
            }
        }
    }
}

fn hasAnyCrdtAnnotation(source: []const u8, tokens: *const TokenList) bool {
    for (tokens.items(.tag), 0..) |tag, i| {
        if (tag == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "@crdt")) return true;
    }
    return false;
}

fn findCrdtLwwToken(source: []const u8, unit: *const syntax.ParsedUnit, ir: *const ir_mod.IrModule, table_name: []const u8) ?usize {
    const decls = &unit.parse.decls;
    const kinds, const name_ids = .{ decls.items(.kind), decls.items(.name_id) };
    const start_toks, const end_toks = .{ decls.items(.start_tok), decls.items(.end_tok) };
    for (kinds, 0..) |k, di| {
        if (k == .hull and std.mem.eql(u8, unit.pool.slice(name_ids[di]), table_name)) {
            if (scanCrdtLww(source, &unit.tokens, start_toks[di], end_toks[di])) |tok| return tok;
        } else if (k == .stream) {
            const sname = unit.pool.slice(name_ids[di]);
            for (ir.streams.items) |st| {
                if (std.mem.eql(u8, st.name, sname) and std.mem.eql(u8, st.target_table, table_name)) {
                    if (scanCrdtLww(source, &unit.tokens, start_toks[di], end_toks[di])) |tok| return tok;
                }
            }
        }
    }
    return null;
}

fn scanCrdtLww(source: []const u8, tokens: *const TokenList, start: usize, end: usize) ?usize {
    const tags = tokens.items(.tag);
    const lim = @min(end, tags.len);
    for (start..lim) |i| {
        if (tags[i] != .annotation or !std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "@crdt")) continue;
        if (i + 3 < lim and tags[i + 1] == .l_paren and tags[i + 2] == .ident and tags[i + 3] == .r_paren) {
            if (std.mem.eql(u8, lexer.sliceOf(source, tokens, i + 2), "lww")) return i;
        }
    }
    return null;
}

fn tableParticipatesInMachine(ir: *const ir_mod.IrModule, tbl: *const ir_mod.schema.SlabTable) bool {
    if (ir.machines.items.len == 0) return false;
    for (tbl.columns.items) |col| if (ir.findMachine(col.type_name) != null) return true;
    for (ir.machines.items) |*m| {
        for (m.states.items) |st| {
            for ([_][]const u8{ st.entry_action, st.exit_action }) |an| {
                if (an.len > 0) if (ir.findAction(an)) |act| if (actionTargetsTable(act, tbl.name)) return true;
            }
        }
        for (m.transitions.items) |tr| {
            if (tr.action_name.len > 0) if (ir.findAction(tr.action_name)) |act| if (actionTargetsTable(act, tbl.name)) return true;
        }
    }
    return false;
}

fn actionTargetsTable(act: *const ir_mod.dataflow.ActionIr, table_name: []const u8) bool {
    if (std.mem.eql(u8, act.target_table, table_name)) return true;
    for (act.params.items) |p| if (std.mem.eql(u8, p.type_name, table_name)) return true;
    return false;
}

fn actionMutatesTable(act: *const ir_mod.dataflow.ActionIr, table_name: []const u8) bool {
    if (std.mem.eql(u8, act.target_table, table_name)) return true;
    for (act.params.items) |p| if (p.is_mut and std.mem.eql(u8, p.type_name, table_name)) return true;
    return false;
}

fn hasContractClause(tags: []const Tag, start: usize, end: usize) bool {
    for (tags[start..@min(end, tags.len)]) |t| if (t == .kw_requires or t == .kw_ensures) return true;
    return false;
}

fn hasMultiColInvariant(source: []const u8, tokens: *const TokenList, tbl: *const ir_mod.schema.SlabTable, start: usize, end: usize) bool {
    const tags = tokens.items(.tag);
    const lim = @min(end, tags.len);
    var i = start;
    while (i < lim) : (i += 1) {
        if (tags[i] != .ident or !std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "invariant")) continue;
        var first_col: ?[]const u8 = null;
        var depth: usize = 0;
        var j = i + 1;
        while (j < lim) : (j += 1) {
            const t = tags[j];
            if (t == .comment) continue;
            if (t == .l_paren or t == .l_bracket or t == .l_brace) {
                depth += 1;
                continue;
            }
            if (t == .r_paren or t == .r_bracket or t == .r_brace) {
                if (depth == 0) break;
                depth -= 1;
                continue;
            }
            if (depth == 0) {
                if (t == .comma or t == .kw_index or t == .kw_derived) break;
                if (t == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, j), "invariant")) break;
                if (scan.isWordTag(t)) {
                    const nxt = scan.skipComments(tags, j + 1, lim);
                    if (nxt < lim and tags[nxt] == .colon) break;
                }
            }
            if (t != .ident) continue;
            const w = lexer.sliceOf(source, tokens, j);
            if (tbl.findColumn(w) != null) {
                if (first_col == null) first_col = w else if (!std.mem.eql(u8, first_col.?, w)) return true;
            }
        }
        i = j -| 1;
    }
    return false;
}

test "Pass 14 negative oracles: E_SYNC_CRDT_INVARIANT on machine, multi-column invariant, and contracted action" {
    const root = @import("root.zig");
    const gpa = std.testing.allocator;
    const cases = [_]struct { src: []const u8, line: u32, col: u32 }{
        .{ .src = "machine OrderState { initial: Draft state Draft { on OPEN -> Open } @terminal state Open {} }\nhull Orders[64, ring] @crdt(lww) { status: OrderState  amount: u32 }", .line = 2, .col = 23 },
        .{ .src = "hull Ledger[64, ring] @crdt(lww) {\n  checking: u32\n  savings: u32\n  invariant checking + savings == 1000\n}", .line = 1, .col = 23 },
        .{ .src = "hull LedgerMulti[64, ring] @crdt(lww) {\n  checking: u32\n  savings: u32\n  invariant\n    checking +\n    savings == 1000\n}", .line = 1, .col = 28 },
        .{ .src = "hull LedgerParen[64, ring] @crdt(lww) {\n  checking: u32\n  savings: u32\n  invariant (\n    checking >= 0\n    and savings >= 0\n  )\n}", .line = 1, .col = 28 },
        .{ .src = "hull Vault[32, ring] @crdt(lww) { balance: u32 }\naction withdraw(v: mut Vault, amt: u32) requires v.balance >= amt ensures v.balance <= old(v.balance) effects pure { v.balance -= amt }", .line = 1, .col = 22 },
    };
    for (cases) |c| {
        var unit = try syntax.parseUnit(gpa, c.src);
        defer unit.deinit(gpa);
        var rep = try root.verify(gpa, c.src, &unit);
        defer rep.deinit(gpa);
        try std.testing.expect(rep.hasCode("E_SYNC_CRDT_INVARIANT"));
        const d = rep.diagnostics.items[0];
        try std.testing.expectEqual(c.line, d.line);
        try std.testing.expectEqual(c.col, d.col);
        try std.testing.expectEqualStrings(FIX_TIP, d.tip);
    }
}

test "Pass 14 positive oracles: ephemeral @crdt(lww) presence and Mode 1 authoritative tables pass" {
    const root = @import("root.zig");
    const gpa = std.testing.allocator;
    const ok_cases = [_][]const u8{
        "hull Cursors[64, ring] @crdt(lww) { x: [64]f32  y: [64]f32  active: [64]u8 }",
        "machine OrderState { initial: Draft state Draft { on OPEN -> Open } @terminal state Open {} }\n" ++
            "hull Orders[64, ring] { status: OrderState  checking: u32  savings: u32\n" ++
            "  invariant checking + savings == 1000\n}\n" ++
            "action open_order(o: mut Orders) requires o.checking >= 10 effects pure { o.checking -= 10 }",
    };
    for (ok_cases) |src| {
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        var rep = try root.verify(gpa, src, &unit);
        defer rep.deinit(gpa);
        try std.testing.expect(!rep.hasCode("E_SYNC_CRDT_INVARIANT"));
    }
}
