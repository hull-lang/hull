//! Zero-cost compile-time dimensional unit verifier (`@unit(Knots)`, `@unit(Meters)`, ...).
//! Tracks full dimensional exponent vectors (`Seconds * Seconds` -> `Seconds^2`,
//! `Meters / Seconds` -> `Meters/Seconds`, `(Meters / Seconds) * Seconds` -> `Meters`)
//! so compound units are never silently collapsed to unitless scalars.
//! Erased completely in SoA slab layouts (0 runtime bytes). Pure Layer 1 (zero `slab_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const scan = @import("scan.zig");
const unit_dim = @import("unit_dim.zig");
const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

pub const DimUnit = unit_dim.DimUnit;
pub const DimVec = unit_dim.DimVec;

const FieldUnit = struct { table: []const u8, field: []const u8, unit: DimVec };
const VarBinding = struct { name: []const u8, table: []const u8 = "", unit: DimVec = DimVec.NONE };

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, sink: layout.DiagSink) !void {
    const tokens, const tags, const decls = .{ &unit.tokens, unit.tokens.items(.tag), &unit.parse.decls };
    const kinds, const name_ids, const starts, const bodies, const ends = .{
        decls.items(.kind), decls.items(.name_id), decls.items(.start_tok), decls.items(.body_start_tok), decls.items(.end_tok),
    };
    var fields: std.ArrayList(FieldUnit) = .empty;
    defer fields.deinit(gpa);
    var tables: std.ArrayList([]const u8) = .empty;
    defer tables.deinit(gpa);
    for (kinds, 0..) |k, di| if (k == .hull) {
        const tn = unit.pool.slice(name_ids[di]);
        try tables.append(gpa, tn);
        try collectDecls(gpa, source, tokens, tn, bodies[di] + 1, ends[di] -| 1, &.{}, &fields, null);
    };
    for (kinds, 0..) |k, di| {
        switch (k) {
            .action, .view, .test_block, .fuzz_block, .bench_block, .style => {},
            else => continue,
        }
        var env: std.ArrayList(VarBinding) = .empty;
        defer env.deinit(gpa);
        var pi: usize = starts[di];
        while (pi < bodies[di] and tags[pi] != .l_paren) : (pi += 1) {}
        if (pi < bodies[di]) if (scan.findMatchingParen(tags, pi, bodies[di])) |rp| {
            try collectDecls(gpa, source, tokens, "", pi + 1, rp, tables.items, null, &env);
        };
        var ctx: EvalCtx = .{
            .gpa = gpa,
            .source = source,
            .tokens = tokens,
            .tags = tags,
            .starts = tokens.items(.start),
            .fields = fields.items,
            .tables = tables.items,
            .env = &env,
            .sink = sink,
        };
        var hi: usize = starts[di];
        while (hi < bodies[di]) : (hi += 1) if (tags[hi] == .kw_requires or tags[hi] == .kw_ensures) {
            var hj = hi + 1;
            while (hj < bodies[di] and tags[hj] != .kw_requires and tags[hj] != .kw_ensures and tags[hj] != .kw_effects) : (hj += 1) {}
            var pos = hi + 1;
            _ = try evalPrec(&ctx, &pos, hj, 1, 0);
            hi = hj -| 1;
        };
        var bi: usize = bodies[di] + 1;
        while (bi < ends[di] -| 1) {
            if (tags[bi] == .comment or tags[bi] == .l_brace or tags[bi] == .r_brace) {
                bi += 1;
                continue;
            }
            const se = findStmtEnd(source, tokens, bi, ends[di] -| 1);
            try checkStmt(&ctx, bi, se);
            bi = @max(se, bi + 1);
        }
    }
}

fn collectDecls(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    table: []const u8,
    start: usize,
    limit: usize,
    tables: []const []const u8,
    out_f: ?*std.ArrayList(FieldUnit),
    out_v: ?*std.ArrayList(VarBinding),
) !void {
    const tags = tokens.items(.tag);
    var i = start;
    var pending: DimUnit = .none;
    while (i < limit) {
        if (tags[i] == .comment or tags[i] == .comma) { pending = .none; i += 1; continue; }
        if (parseUnitAnn(source, tokens, i, limit)) |ann| { pending = ann.unit; i = ann.next; continue; }
        const col = scan.skipComments(tags, i + 1, limit);
        if (!scan.isWordTag(tags[i]) or col >= limit or tags[col] != .colon) { pending = .none; i += 1; continue; }
        var u = pending;
        var tbl: []const u8 = "";
        pending = .none;
        var j = scan.skipComments(tags, col + 1, limit);
        var d: usize = 0;
        while (j < limit) {
            if (out_f != null and d == 0 and j > col + 1 and lexer.hasNewlineBetween(source, tokens, j - 1, j)) break;
            if (tags[j] == .comma and d == 0) { j += 1; break; }
            if (tags[j] == .l_paren or tags[j] == .l_bracket) { d += 1; j += 1; continue; }
            if (tags[j] == .r_paren or tags[j] == .r_bracket) { d -|= 1; j += 1; continue; }
            if (d == 0) {
                if (parseUnitAnn(source, tokens, j, limit)) |ann| { u = ann.unit; j = ann.next; continue; }
                if (tags[j] == .ident) {
                    const w = lexer.sliceOf(source, tokens, j);
                    if (u == .none) u = DimUnit.fromName(w);
                    if (tbl.len == 0 and hasTable(tables, w)) tbl = w;
                }
            }
            j += 1;
        }
        const nm = lexer.sliceOf(source, tokens, i);
        const dv = DimVec.fromUnit(u);
        if (out_f) |of| if (!dv.isNone()) try of.append(gpa, .{ .table = table, .field = nm, .unit = dv });
        if (out_v) |ov| if (!dv.isNone() or tbl.len > 0) try ov.append(gpa, .{ .name = nm, .table = tbl, .unit = dv });
        i = j;
    }
}

const EvalCtx = struct {
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    tags: []const Tag,
    starts: []const u32,
    fields: []const FieldUnit,
    tables: []const []const u8,
    env: *std.ArrayList(VarBinding),
    sink: layout.DiagSink,

    fn lookupVar(self: *const EvalCtx, name: []const u8) ?VarBinding {
        var idx = self.env.items.len;
        while (idx > 0) {
            idx -= 1;
            if (eql(self.env.items[idx].name, name)) return self.env.items[idx];
        }
        return null;
    }
    fn resolveTable(self: *const EvalCtx, name: []const u8) ?[]const u8 {
        if (self.lookupVar(name)) |v| if (v.table.len > 0) return v.table;
        return if (hasTable(self.tables, name)) name else null;
    }
    fn lookupField(self: *const EvalCtx, table: []const u8, field: []const u8) DimVec {
        for (self.fields) |f| if (eql(f.table, table) and eql(f.field, field)) return f.unit;
        return DimVec.NONE;
    }
    fn emitMismatch(self: *EvalCtx, s_tok: usize, e_tok: usize, op: []const u8, lhs: DimVec, rhs: DimVec, assign: bool) !void {
        const bs = self.starts[s_tok];
        const et = @min(e_tok, self.starts.len - 1);
        const be: u32 = @intCast(lexer.tokenEnd(self.source, self.tags[et], self.starts[et]));
        for (self.sink.list.items) |d| if (eql(d.code, "E_UNIT_MISMATCH") and d.byte_start <= be and bs <= d.byte_end) return;
        var lb: [96]u8 = undefined;
        var rb: [96]u8 = undefined;
        const l_lbl = lhs.formatLabel(&lb);
        const r_lbl = rhs.formatLabel(&rb);
        const ce = if (assign)
            try self.sink.allocPrint(self.gpa, "cannot assign {s} to {s} with '{s}'", .{ r_lbl, l_lbl, op })
        else
            try self.sink.allocPrint(self.gpa, "cannot combine {s} and {s} with '{s}'", .{ l_lbl, r_lbl, op });
        const tip = try self.sink.allocPrint(self.gpa, "Convert {s} to {s} or match @unit({s}) on both operands.", .{ r_lbl, l_lbl, l_lbl });
        try self.sink.emit(self.gpa, self.source, bs, be, "E_UNIT_MISMATCH", "incompatible dimensional units", ce, tip, null);
    }
};

fn checkStmt(ctx: *EvalCtx, start: usize, limit: usize) !void {
    var i = scan.skipComments(ctx.tags, start, limit);
    var lead_u: DimUnit = .none;
    if (parseUnitAnn(ctx.source, ctx.tokens, i, limit)) |ann| {
        lead_u = ann.unit;
        i = scan.skipComments(ctx.tags, ann.next, limit);
    }
    if (i >= limit) return;
    const t = ctx.tags[i];
    if (t == .kw_each) {
        const iv = scan.skipComments(ctx.tags, i + 1, limit);
        const ink = scan.skipComments(ctx.tags, iv + 1, limit);
        const si = scan.skipComments(ctx.tags, ink + 1, limit);
        if (iv < limit and si < limit and ctx.tags[iv] == .ident and ctx.tags[ink] == .kw_in and ctx.tags[si] == .ident) {
            if (ctx.resolveTable(lexer.sliceOf(ctx.source, ctx.tokens, si))) |tbl| {
                try ctx.env.append(ctx.gpa, .{ .name = lexer.sliceOf(ctx.source, ctx.tokens, iv), .table = tbl });
            }
        }
        return;
    }
    if (t == .kw_let) {
        var cur = scan.skipComments(ctx.tags, i + 1, limit);
        var du_base = lead_u;
        if (parseUnitAnn(ctx.source, ctx.tokens, cur, limit)) |ann| {
            du_base = ann.unit;
            cur = scan.skipComments(ctx.tags, ann.next, limit);
        }
        if (cur < limit and ctx.tags[cur] == .kw_mut) cur = scan.skipComments(ctx.tags, cur + 1, limit);
        if (cur >= limit or ctx.tags[cur] != .ident) return;
        const nt = cur;
        cur = scan.skipComments(ctx.tags, cur + 1, limit);
        while (cur < limit and ctx.tags[cur] != .eq) {
            if (parseUnitAnn(ctx.source, ctx.tokens, cur, limit)) |ann| {
                du_base = ann.unit;
                cur = ann.next;
                continue;
            }
            if (ctx.tags[cur] == .ident and du_base == .none) du_base = DimUnit.fromName(lexer.sliceOf(ctx.source, ctx.tokens, cur));
            cur += 1;
        }
        const du = DimVec.fromUnit(du_base);
        var ru = DimVec.NONE;
        if (cur < limit and ctx.tags[cur] == .eq) {
            var pos = scan.skipComments(ctx.tags, cur + 1, limit);
            ru = try evalPrec(ctx, &pos, limit, 1, 0);
            if (!du.isNone() and !ru.isNone() and !du.eql(ru)) try ctx.emitMismatch(nt, limit -| 1, "=", du, ru, true);
        }
        if (!du.isNone() or !ru.isNone()) {
            try ctx.env.append(ctx.gpa, .{ .name = lexer.sliceOf(ctx.source, ctx.tokens, nt), .unit = if (!du.isNone()) du else ru });
        }
        return;
    }
    if (t == .kw_if or t == .kw_when or t == .kw_assert or t == .kw_return) {
        var p = scan.skipComments(ctx.tags, i + 1, limit);
        _ = try evalPrec(ctx, &p, limit, 1, 0);
        return;
    }
    if (findTopAssign(ctx.tags, i, limit)) |asg| {
        var lp, var rp = .{ i, scan.skipComments(ctx.tags, asg + 1, limit) };
        const lu, const ru = .{ try evalPrec(ctx, &lp, asg, 1, 0), try evalPrec(ctx, &rp, limit, 1, 0) };
        if (!lu.isNone() and !ru.isNone() and !lu.eql(ru)) {
            try ctx.emitMismatch(i, limit -| 1, lexer.sliceOf(ctx.source, ctx.tokens, asg), lu, ru, true);
        }
        return;
    }
    var pos = i;
    _ = try evalPrec(ctx, &pos, limit, 1, 0);
}

fn evalPrec(ctx: *EvalCtx, pos: *usize, limit: usize, min_p: u8, depth: u8) anyerror!DimVec {
    if (depth >= 24) return DimVec.NONE;
    const ls = scan.skipComments(ctx.tags, pos.*, limit);
    var lhs = try evalPrimary(ctx, pos, limit, depth + 1);
    while (true) {
        pos.* = scan.skipComments(ctx.tags, pos.*, limit);
        if (pos.* >= limit) break;
        const op = ctx.tags[pos.*];
        const p: u8 = switch (op) {
            .kw_and, .kw_or => 1,
            .eq_eq, .bang_eq, .lt, .gt, .lt_eq, .gt_eq => 2,
            .plus, .minus => 3,
            .star, .slash => 4,
            else => 0,
        };
        if (p < min_p) break;
        const ot = pos.*;
        pos.* += 1;
        const rhs = try evalPrec(ctx, pos, limit, p + 1, depth + 1);
        if (p == 2 or p == 3) {
            if (!lhs.isNone() and !rhs.isNone() and !lhs.eql(rhs)) {
                try ctx.emitMismatch(ls, pos.* -| 1, lexer.sliceOf(ctx.source, ctx.tokens, ot), lhs, rhs, false);
            }
            lhs = if (p == 2) DimVec.NONE else if (!lhs.isNone()) lhs else rhs;
        } else if (p == 4) {
            lhs = if (op == .star) lhs.mul(rhs) else lhs.div(rhs);
        } else {
            lhs = DimVec.NONE;
        }
    }
    return lhs;
}

fn evalPrimary(ctx: *EvalCtx, pos: *usize, limit: usize, depth: u8) anyerror!DimVec {
    if (depth >= 24) return DimVec.NONE;
    pos.* = scan.skipComments(ctx.tags, pos.*, limit);
    if (pos.* >= limit) return DimVec.NONE;
    const t = ctx.tags[pos.*];
    if (t == .minus or t == .plus or t == .kw_not) {
        pos.* += 1;
        return evalPrimary(ctx, pos, limit, depth + 1);
    }
    if (t == .l_paren) {
        const rp = scan.findMatchingParen(ctx.tags, pos.*, limit) orelse {
            pos.* += 1;
            return DimVec.NONE;
        };
        var inner = pos.* + 1;
        const u = try evalPrec(ctx, &inner, rp, 1, depth + 1);
        pos.* = rp + 1;
        return u;
    }
    if (t == .number) {
        const u = DimVec.fromUnit(DimUnit.fromLiteral(lexer.sliceOf(ctx.source, ctx.tokens, pos.*)));
        pos.* += 1;
        return u;
    }
    if (t != .ident) {
        pos.* += 1;
        return DimVec.NONE;
    }
    const s_tok, const name = .{ pos.*, lexer.sliceOf(ctx.source, ctx.tokens, pos.*) };
    pos.* += 1;
    var cur = scan.skipComments(ctx.tags, pos.*, limit);
    if (cur < limit and ctx.tags[cur] == .l_paren) {
        const rp = scan.findMatchingParen(ctx.tags, cur, limit) orelse {
            pos.* = cur + 1;
            return DimVec.NONE;
        };
        const keep = eql(name, "abs") or eql(name, "min") or eql(name, "max") or eql(name, "clamp");
        var ret = DimVec.NONE;
        var ai = cur + 1;
        while (ai < rp) {
            ai = scan.skipComments(ctx.tags, ai, rp);
            if (ai >= rp or ctx.tags[ai] == .comma) {
                ai += 1;
                continue;
            }
            const ae = scan.findPropValueEnd(ctx.tags, ai, rp);
            var vs = ai;
            const col = scan.skipComments(ctx.tags, vs + 1, ae);
            if (scan.isWordTag(ctx.tags[vs]) and col < ae and ctx.tags[col] == .colon) vs = scan.skipComments(ctx.tags, col + 1, ae);
            const au = try evalPrec(ctx, &vs, ae, 1, depth + 1);
            if (keep and !au.isNone()) {
                if (!ret.isNone() and !ret.eql(au)) try ctx.emitMismatch(s_tok, rp, name, ret, au, false) else ret = au;
            }
            ai = if (ae < rp) ae + 1 else rp;
        }
        pos.* = rp + 1;
        return ret;
    }
    var u = if (ctx.lookupVar(name)) |v| v.unit else DimVec.NONE;
    if (cur < limit and ctx.tags[cur] == .dot) {
        const fi = scan.skipComments(ctx.tags, cur + 1, limit);
        if (fi < limit and ctx.tags[fi] == .ident) {
            if (ctx.resolveTable(name)) |tbl| u = ctx.lookupField(tbl, lexer.sliceOf(ctx.source, ctx.tokens, fi));
            pos.* = fi + 1;
        }
    }
    cur = scan.skipComments(ctx.tags, pos.*, limit);
    if (cur < limit and ctx.tags[cur] == .l_bracket) {
        var k, var bd: usize = .{ cur + 1, 1 };
        while (k < limit and bd > 0) : (k += 1) {
            if (ctx.tags[k] == .l_bracket) bd += 1 else if (ctx.tags[k] == .r_bracket) bd -= 1;
        }
        var inner = cur + 1;
        _ = try evalPrec(ctx, &inner, k -| 1, 1, depth + 1);
        pos.* = k;
    }
    return u;
}

fn parseUnitAnn(source: []const u8, tokens: *const TokenList, idx: usize, limit: usize) ?struct { unit: DimUnit, next: usize } {
    const tags = tokens.items(.tag);
    if (idx >= limit or tags[idx] != .annotation or !eql(lexer.sliceOf(source, tokens, idx), "@unit")) return null;
    const lp = scan.skipComments(tags, idx + 1, limit);
    const ni = if (lp < limit and tags[lp] == .l_paren) scan.skipComments(tags, lp + 1, limit) else return null;
    if (ni >= limit or tags[ni] != .ident) return null;
    const rp = scan.findMatchingParen(tags, lp, limit) orelse return null;
    const u = DimUnit.fromName(lexer.sliceOf(source, tokens, ni));
    return if (u == .none) null else .{ .unit = u, .next = rp + 1 };
}

fn findStmtEnd(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) usize {
    const tags = tokens.items(.tag);
    var d: usize = 0;
    for (start..limit) |i| {
        if (tags[i] == .l_paren or tags[i] == .l_bracket) d += 1 else if (tags[i] == .r_paren or tags[i] == .r_bracket) d -|= 1 else if (d == 0 and (tags[i] == .l_brace or tags[i] == .r_brace or (i > start and lexer.hasNewlineBetween(source, tokens, i - 1, i)))) return i;
    }
    return limit;
}

fn findTopAssign(tags: []const Tag, start: usize, limit: usize) ?usize {
    var d: usize = 0;
    for (start..limit) |i| {
        if (tags[i] == .l_paren or tags[i] == .l_bracket) d += 1 else if (tags[i] == .r_paren or tags[i] == .r_bracket) d -|= 1 else if (d == 0 and (tags[i] == .eq or tags[i] == .plus_eq or tags[i] == .minus_eq)) return i;
    }
    return null;
}

fn hasTable(tables: []const []const u8, name: []const u8) bool {
    for (tables) |t| if (eql(t, name)) return true;
    return false;
}
fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

test "unit_check positive: @unit erasure is 0B, scalar mul/div, and dimensional cancellation" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");
    const plain = "hull Ships[8] {\n  speed: [8]f32\n  heading: [8]f32\n}\n";
    const tagged =
        \\hull Ships[8] { speed: [8]f32 @unit(Knots), @unit(Rad) heading: [8]f32, dist: @unit(Meters) [8]f32, elapsed: [8]@unit(Seconds) f32, pct: [8]f32 @unit(Percent), ratio: [8]f32 @unit(Ratio) }
        \\action step(ships: mut Ships, boost: f32 @unit(Knots), @unit(Rad) delta: f32, dt: f32 @unit(Seconds)) effects pure {
        \\  let half = ships.speed[0] * 0.5
        \\  let scaled = 0.25 * boost + half / 2.0
        \\  let vel = ships.dist[0] / dt
        \\  ships.dist[0] = vel * dt
        \\  ships.speed[0] = scaled
        \\  ships.heading[0] += delta * 0.5
        \\  if ships.speed[0] >= boost { ships.dist[0] = ships.dist[0] + ships.dist[1] * 2.0 }
        \\}
    ;
    var up = try syntax.parseUnit(gpa, plain);
    defer up.deinit(gpa);
    var rp = try root.verify(gpa, plain, &up);
    defer rp.deinit(gpa);
    var ut = try syntax.parseUnit(gpa, tagged);
    defer ut.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), ut.parse.diagnostics.items.len);
    var rt = try root.verify(gpa, tagged, &ut);
    defer rt.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), rt.diagnostics.items.len);
    try std.testing.expectEqual(rp.slabs.items[0].findField("speed").?.byte_size, rt.slabs.items[0].findField("speed").?.byte_size);
    try std.testing.expectEqual(rp.slabs.items[0].findField("heading").?.byte_size, rt.slabs.items[0].findField("heading").?.byte_size);
}

test "unit_check negative oracles: Knots+Rad, Meters==Ms, heading=deg, +=, and Seconds*Seconds -> Meters" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");
    const src =
        \\hull Fleet[4] { speed: [4]f32 @unit(Knots), heading: [4]f32 @unit(Rad), dist: [4]f32 @unit(Meters) }
        \\action bad(f: mut Fleet, wind_deg: f32 @unit(Deg), dt_ms: f32 @unit(Ms), dt: f32 @unit(Seconds)) effects pure {
        \\  let mixed = f.speed[0] * 0.5 + f.heading[0]
        \\  if f.dist[0] == dt_ms {
        \\    f.heading[0] = wind_deg
        \\    f.speed[0] += dt_ms
        \\  }
        \\  f.dist[0] = dt * dt
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var rep = try root.verify(gpa, src, &unit);
    defer rep.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 5), rep.diagnostics.items.len);
    for (rep.diagnostics.items, [_]u32{ 3, 4, 5, 6, 8 }) |d, ln| try std.testing.expect(eql(d.code, "E_UNIT_MISMATCH") and d.line == ln and d.col > 0);
    try std.testing.expect(std.mem.indexOf(u8, rep.diagnostics.items[0].counterexample, "Knots") != null and std.mem.indexOf(u8, rep.diagnostics.items[0].counterexample, "Rad") != null);
    try std.testing.expect(std.mem.indexOf(u8, rep.diagnostics.items[1].counterexample, "Meters") != null and std.mem.indexOf(u8, rep.diagnostics.items[1].counterexample, "Ms") != null);
    try std.testing.expect(std.mem.indexOf(u8, rep.diagnostics.items[2].tip, "Convert Deg to Rad") != null);
    try std.testing.expect(std.mem.indexOf(u8, rep.diagnostics.items[3].counterexample, "Ms") != null and std.mem.indexOf(u8, rep.diagnostics.items[3].counterexample, "Knots") != null);
    try std.testing.expect(std.mem.indexOf(u8, rep.diagnostics.items[4].counterexample, "Seconds^2") != null and std.mem.indexOf(u8, rep.diagnostics.items[4].counterexample, "Meters") != null);
}
