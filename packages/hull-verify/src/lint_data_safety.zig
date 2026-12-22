//! Pass 17f: Data, Machine & Arithmetic Safety Prover (`lint_data_safety`):
//! - `E_DIV_BY_ZERO`: literal division/modulo by zero (`/ 0`, `/ 0.0`, `% 0`, `/ (0)`) in
//!   `action`, `derived`, `requires`, `ensures`, or `view` expressions
//! - `E_EMPTY_ENUM` & `E_DUPLICATE_ENUM_VARIANT`: empty `enum Name {}` or duplicate variant name
//! - `E_UNUSED_MACHINE`: private `machine` in a view/route entry module with zero external
//!   identifier or string-binding (`"Name"`, `"Name:EVENT"`) references
//! - `E_UNUSED_TABLE`: private `slab` table in a view/route entry module with zero external
//!   references (action/view params, `@canvas`, `wire`/`query`/`stream`, `test`/`bench`/`fuzz`)
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, `layout.zig`, `scan.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const scan = @import("scan.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, sink: DiagSink) !void {
    const tokens, const decls = .{ &unit.tokens, &unit.parse.decls };
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const kinds, const is_pubs = .{ decls.items(.kind), decls.items(.is_pub) };
    const name_ids, const name_toks = .{ decls.items(.name_id), decls.items(.name_tok) };
    const start_toks, const body_starts, const end_toks = .{ decls.items(.start_tok), decls.items(.body_start_tok), decls.items(.end_tok) };

    var entry_start: usize = 0;
    for (tags, 0..) |tag, i| {
        if (tag == .comment and std.mem.startsWith(u8, lexer.sliceOf(source, tokens, i), "// @module ")) entry_start = i + 1;
    }
    var has_entry_ui = false;
    for (kinds, 0..) |k, di| {
        if (start_toks[di] >= entry_start and (k == .route or k == .view)) { has_entry_ui = true; break; }
    }

    for (kinds, 0..) |kind, di| {
        const st: usize, const bs: usize = .{ start_toks[di], body_starts[di] };
        const et: usize = @min(@as(usize, end_toks[di]), tags.len);
        const nt: usize = @min(@as(usize, name_toks[di]), tags.len -| 1);
        const dname = unit.pool.slice(name_ids[di]);
        const in_entry = st >= entry_start;
        const has_body = bs < et and tags[bs] == .l_brace and et >= bs + 2;

        if (kind == .action) {
            try checkDivByZeroRange(gpa, source, tokens, st, et, sink);
        } else if (kind == .view and has_body) {
            try checkDivByZeroRange(gpa, source, tokens, bs + 1, et - 1, sink);
        } else if (kind == .hull and has_body) {
            try checkClauseDivZero(gpa, source, tokens, bs + 1, et - 1, true, sink);
        } else if ((kind == .spec or kind == .hitch) and has_body) {
            try checkClauseDivZero(gpa, source, tokens, bs + 1, et - 1, false, sink);
        } else if (kind == .enum_decl and has_body) {
            try checkEnumDecl(gpa, source, tokens, dname, nt, bs + 1, et - 1, sink);
        }

        if (kind == .machine and in_entry and has_entry_ui and !is_pubs[di] and dname.len > 0) {
            if (!isReferencedOutside(source, tokens, dname, st, et, true)) {
                const byte_s = starts[nt];
                const byte_e: u32 = @intCast(lexer.tokenEnd(source, tags[nt], byte_s));
                const msg = try sink.allocPrint(gpa, "unused state machine `{s}` is never referenced in this app module", .{dname});
                const ce = try sink.allocPrint(gpa, "private machine '{s}' has 0 identifier or string-binding references outside its declaration", .{dname});
                const tip = try sink.allocPrint(gpa, "Bind `{s}` via `data_hull_machine: \"{s}\"` / `data_hull_send: \"{s}:EVENT\"`, mark `pub machine {s}`, or delete it.", .{ dname, dname, dname, dname });
                try sink.emit(gpa, source, byte_s, byte_e, "E_UNUSED_MACHINE", msg, ce, tip, null);
            }
        } else if (kind == .hull and in_entry and has_entry_ui and !is_pubs[di] and dname.len > 0) {
            if (!slabHasCrdt(source, tokens, st, @min(bs, et)) and !isReferencedOutside(source, tokens, dname, st, et, false)) {
                const byte_s = starts[nt];
                const byte_e: u32 = @intCast(lexer.tokenEnd(source, tags[nt], byte_s));
                const msg = try sink.allocPrint(gpa, "unused slab table `{s}` is never referenced in any action, view, query, or test", .{dname});
                const ce = try sink.allocPrint(gpa, "private slab '{s}' allocates static SoA slab storage with 0 external references", .{dname});
                const tip = try sink.allocPrint(gpa, "Pass `{s}` to an action/view/query/GPU pass, mark it `pub slab {s}`, or delete the dead table.", .{ dname, dname });
                try sink.emit(gpa, source, byte_s, byte_e, "E_UNUSED_TABLE", msg, ce, tip, null);
            }
        }
    }
}

fn checkClauseDivZero(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, derived_mode: bool, sink: DiagSink) !void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) : (i += 1) {
        var expr_start: usize = 0;
        if (derived_mode) {
            if (tags[i] != .kw_derived) continue;
            var eq_tok = i + 1;
            while (eq_tok < end and tags[eq_tok] != .eq and tags[eq_tok] != .kw_derived and tags[eq_tok] != .kw_index) : (eq_tok += 1) {}
            if (eq_tok >= end or tags[eq_tok] != .eq) continue;
            expr_start = eq_tok + 1;
        } else {
            if (tags[i] != .kw_requires and tags[i] != .kw_ensures) continue;
            expr_start = i + 1;
        }
        const expr_end = findClauseEnd(source, tokens, expr_start, end);
        try checkDivByZeroRange(gpa, source, tokens, expr_start, expr_end, sink);
        i = expr_end -| 1;
    }
}

fn findClauseEnd(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) usize {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var pdepth: usize, var kdepth: usize, var bdepth: usize = .{ 0, 0, 0 };
    var prev: ?usize = null;
    for (start..limit) |i| {
        const t = tags[i];
        if (t == .comment) continue;
        if (pdepth == 0 and kdepth == 0 and bdepth == 0) {
            switch (t) {
                .kw_derived, .kw_index, .kw_requires, .kw_ensures, .kw_effects, .kw_op, .kw_capability => return i,
                else => {},
            }
            if (prev) |p| if (lexer.hasNewlineBetween(source, tokens, p, i) and !isExprCont(source, tags[p], starts[p]) and !isExprCont(source, t, starts[i])) return i;
        }
        switch (t) {
            .l_paren => pdepth += 1, .r_paren => if (pdepth > 0) { pdepth -= 1; },
            .l_bracket => kdepth += 1, .r_bracket => if (kdepth > 0) { kdepth -= 1; },
            .l_brace => bdepth += 1, .r_brace => if (bdepth > 0) { bdepth -= 1; },
            else => {},
        }
        prev = i;
    }
    return limit;
}

fn isModToken(source: []const u8, tag: Tag, byte_start: u32) bool {
    return tag == .percent or (tag == .invalid and byte_start < source.len and source[byte_start] == '%');
}

fn isExprCont(source: []const u8, t: Tag, byte_start: u32) bool {
    return isModToken(source, t, byte_start) or switch (t) {
        .plus, .minus, .star, .slash, .kw_and, .kw_or, .eq_eq, .bang_eq, .lt, .gt, .lt_eq, .gt_eq, .comma => true,
        else => false,
    };
}

fn checkDivByZeroRange(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, sink: DiagSink) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var i = start;
    while (i < end) : (i += 1) {
        const is_mod = isModToken(source, tags[i], starts[i]);
        if (tags[i] != .slash and !is_mod) continue;
        if (matchZeroDivisor(source, tokens, i, end)) |rhs_end| {
            const bs = starts[i];
            const be: u32 = @intCast(lexer.tokenEnd(source, tags[rhs_end], starts[rhs_end]));
            const raw = source[bs..be];
            const op_name = if (is_mod) "modulo" else "division";
            const msg = try sink.allocPrint(gpa, "literal {s} by zero `{s}` will trap or produce NaN/Inf at runtime", .{ op_name, raw });
            const ce = try sink.allocPrint(gpa, "arithmetic expression `{s}` evaluates a static zero divisor", .{raw});
            const tip = try sink.allocPrint(gpa, "Guard the denominator against zero or replace `{s}` with a non-zero divisor.", .{raw});
            try sink.emit(gpa, source, bs, be, "E_DIV_BY_ZERO", msg, ce, tip, null);
            i = rhs_end;
        }
    }
}

fn matchZeroDivisor(source: []const u8, tokens: *const TokenList, op_idx: usize, limit: usize) ?usize {
    const tags = tokens.items(.tag);
    var cur = scan.skipComments(tags, op_idx + 1, limit);
    if (cur < limit and (tags[cur] == .minus or tags[cur] == .plus)) cur = scan.skipComments(tags, cur + 1, limit);
    if (cur >= limit) return null;
    if (tags[cur] == .l_paren) {
        const rp = scan.findMatchingParen(tags, cur, limit) orelse return null;
        return if (isZeroExpr(source, tokens, cur + 1, rp)) rp else null;
    }
    return if (tags[cur] == .number and isZeroNumberToken(source, tokens, cur)) cur else null;
}

fn isZeroExpr(source: []const u8, tokens: *const TokenList, start: usize, end: usize) bool {
    const tags = tokens.items(.tag);
    var s, var e = .{ scan.skipComments(tags, start, end), end };
    while (s < e) {
        if (tags[s] == .plus or tags[s] == .minus) {
            s = scan.skipComments(tags, s + 1, e);
        } else if (tags[s] == .l_paren) {
            const last = scan.prevNonComment(tags, e, s) orelse return false;
            if (tags[last] != .r_paren or scan.findMatchingParen(tags, s, e) != last) return false;
            s = scan.skipComments(tags, s + 1, last);
            e = last;
        } else break;
    }
    return s < e and tags[s] == .number and scan.skipComments(tags, s + 1, e) >= e and isZeroNumberToken(source, tokens, s);
}

fn isZeroNumberToken(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    const raw = lexer.sliceOf(source, tokens, idx);
    var nend = raw.len;
    while (nend > 0 and std.ascii.isAlphabetic(raw[nend - 1])) : (nend -= 1) {}
    if (nend < raw.len and (raw[nend] == 'x' or raw[nend] == 'X')) return false;
    var saw_digit = false;
    for (raw[0..nend]) |c| {
        if (c == '_' or c == '.') continue;
        if (c != '0') return false;
        saw_digit = true;
    }
    return saw_digit;
}

fn checkEnumDecl(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, ename: []const u8, name_tok: usize, start: usize, end: usize, sink: DiagSink) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var seen: std.StringHashMapUnmanaged(u32) = .empty;
    defer seen.deinit(gpa);
    var variant_count: usize = 0;
    var i = start;
    while (i < end) {
        const tag = tags[i];
        if (tag == .comment or tag == .comma) { i += 1; continue; }
        if (tag == .annotation) {
            const nxt = scan.skipComments(tags, i + 1, end);
            i = if (nxt < end and tags[nxt] == .l_paren) (scan.findMatchingParen(tags, nxt, end) orelse nxt) + 1 else nxt;
            continue;
        }
        if (tag == .l_paren) { i = (scan.findMatchingParen(tags, i, end) orelse break) + 1; continue; }
        if (tag == .l_brace) { i = (scan.findMatchingBrace(tags, i, end) orelse break) + 1; continue; }
        if (tag == .eq) {
            const eq_i = i;
            i += 1;
            while (i < end and tags[i] != .comma and !lexer.hasNewlineBetween(source, tokens, eq_i, i)) : (i += 1) {}
            continue;
        }
        if (scan.isWordTag(tag)) {
            const vname = lexer.sliceOf(source, tokens, i);
            variant_count += 1;
            const gop = try seen.getOrPut(gpa, vname);
            if (gop.found_existing) {
                const bs = starts[i];
                const first_line = lexer.lineCol(source, gop.value_ptr.*).line;
                const msg = try sink.allocPrint(gpa, "duplicate enum variant `{s}` in `enum {s}`", .{ vname, ename });
                const ce = try sink.allocPrint(gpa, "variant '{s}' in enum '{s}' duplicates earlier declaration on line {d}", .{ vname, ename, first_line });
                const tip = try sink.allocPrint(gpa, "Remove or rename the duplicate variant `{s}` in `enum {s}`.", .{ vname, ename });
                try sink.emit(gpa, source, bs, @intCast(lexer.tokenEnd(source, tag, bs)), "E_DUPLICATE_ENUM_VARIANT", msg, ce, tip, null);
            } else gop.value_ptr.* = starts[i];
        }
        i += 1;
    }
    if (variant_count == 0) {
        const bs = starts[name_tok];
        const msg = try sink.allocPrint(gpa, "empty enum `{s}` declares zero variants", .{ename});
        const ce = try sink.allocPrint(gpa, "enum '{s}' has 0 variants and cannot be constructed or exhaustively matched", .{ename});
        const tip = try sink.allocPrint(gpa, "Add at least one variant to `enum {s}` or delete the unused empty enum.", .{ename});
        try sink.emit(gpa, source, bs, @intCast(lexer.tokenEnd(source, tags[name_tok], bs)), "E_EMPTY_ENUM", msg, ce, tip, null);
    }
}

fn slabHasCrdt(source: []const u8, tokens: *const TokenList, start: usize, body_start: usize) bool {
    const tags = tokens.items(.tag);
    for (start..@min(body_start, tags.len)) |i| if (tags[i] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "@crdt")) return true;
    return false;
}

fn isReferencedOutside(source: []const u8, tokens: *const TokenList, name: []const u8, skip_start: usize, skip_end: usize, allow_machine_strings: bool) bool {
    const tags = tokens.items(.tag);
    for (tags, 0..) |tag, i| {
        if (i >= skip_start and i < skip_end) continue;
        if (tag == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), name)) {
            if (scan.prevNonComment(tags, i, 0)) |prev| if (tags[prev] == .dot) continue;
            const nxt = scan.skipComments(tags, i + 1, tags.len);
            if (nxt < tags.len and tags[nxt] == .colon) continue;
            return true;
        }
        if (allow_machine_strings and tag == .string) {
            if (scan.prevNonComment(tags, i, 0)) |p| {
                if (tags[p] == .kw_test or tags[p] == .kw_bench or tags[p] == .kw_fuzz or tags[p] == .kw_route) continue;
            }
            const unq = std.mem.trim(u8, scan.unquote(lexer.sliceOf(source, tokens, i)), " \t\r\n");
            if (std.mem.eql(u8, unq, name)) return true;
            if (unq.len > name.len + 1 and std.mem.startsWith(u8, unq, name) and unq[name.len] == ':' and std.mem.indexOfAny(u8, unq, " \t\r\n") == null) return true;
        }
    }
    return false;
}

test "lint_data_safety: E_DIV_BY_ZERO, E_EMPTY_ENUM, E_DUPLICATE_ENUM_VARIANT, E_UNUSED_MACHINE, E_UNUSED_TABLE & strict_lint" {
    const gpa, const root = .{ std.testing.allocator, @import("root.zig") };
    for ([_]struct { src: []const u8, code: []const u8 }{
        .{ .src = "hull S { x: u32 }\naction a(s: mut S) effects pure { s.x = s.x / 0 }", .code = "E_DIV_BY_ZERO" },
        .{ .src = "hull S { x: f32 }\naction a(s: mut S) effects pure { s.x = s.x / 0.0 }", .code = "E_DIV_BY_ZERO" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S) effects pure { s.x = s.x % 0 }", .code = "E_DIV_BY_ZERO" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S) effects pure { s.x = s.x / (0) }", .code = "E_DIV_BY_ZERO" },
        .{ .src = "hull S { x: f32 }\naction a(s: mut S) effects pure { s.x = s.x / ((-0.0)) }", .code = "E_DIV_BY_ZERO" },
        .{ .src = "hull S { x: u32\n derived d: u32 = x / 0 }", .code = "E_DIV_BY_ZERO" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S) requires s.x / 0 > 1 effects pure { s.x += 1 }", .code = "E_DIV_BY_ZERO" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S) ensures s.x == old(s.x) % 0 effects pure { s.x += 1 }", .code = "E_DIV_BY_ZERO" },
        .{ .src = "hitch H { op run(n: u32) -> u32\n requires n / 0 > 0 }", .code = "E_DIV_BY_ZERO" },
        .{ .src = "hull S { x: u32 }\nview V(s: S) { @dom Stack(role: Main) { Text(value: s.x / 0) } }", .code = "E_DIV_BY_ZERO" },
        .{ .src = "enum Empty {}", .code = "E_EMPTY_ENUM" },
        .{ .src = "enum OnlyComment { // nothing here\n }", .code = "E_EMPTY_ENUM" },
        .{ .src = "enum Mode { A, B, A }", .code = "E_DUPLICATE_ENUM_VARIANT" },
        .{ .src = "enum Mode {\n  Idle\n  Active\n  Idle\n}", .code = "E_DUPLICATE_ENUM_VARIANT" },
        .{ .src = "machine Ghost { initial: Idle\n state Idle { on GO -> Done }\n @terminal state Done {} }\nview V() { @dom Stack(role: Main) { Text(value: \"Ghost settings\") } }\ntest \"Ghost\" { assert true }", .code = "E_UNUSED_MACHINE" },
        .{ .src = "// @module lib/m.hull\nmachine LibM { initial: A\n @terminal state A {} }\n// @module app/main.hull\nmachine EntryDead { initial: A\n @terminal state A {} }\nview V() { @dom Stack(role: Main) { Text(value: \"Hi\") } }\nroute \"/\" { view: V }", .code = "E_UNUSED_MACHINE" },
        .{ .src = "hull DeadTbl[16, ring] { x: [16]u32 }\nview V() { @dom Stack(role: Main) { Text(value: \"Hi\") } }", .code = "E_UNUSED_TABLE" },
        .{ .src = "hull SelfDead[4] { next: ?Handle(SelfDead) }\nview V() { @dom Stack(role: Main) { Text(value: \"Hi\") } }", .code = "E_UNUSED_TABLE" },
        .{ .src = "// @module lib/t.hull\nhull LibTbl[8] { x: [8]u32 }\n// @module app/main.hull\nhull DeadEntry[8] { x: [8]u32 }\nview V() { @dom Stack(role: Main) { Text(value: \"Hi\") } }\nroute \"/\" { view: V }", .code = "E_UNUSED_TABLE" },
    }) |c| {
        var u = try syntax.parseUnit(gpa, c.src); defer u.deinit(gpa);
        var r = try root.verify(gpa, c.src, &u); defer r.deinit(gpa);
        try std.testing.expect(r.hasCode(c.code));
        var r_off = try root.verifyWithOptions(gpa, c.src, &u, .{ .strict_lint = false }); defer r_off.deinit(gpa);
        try std.testing.expect(!r_off.hasCode(c.code));
    }
    for ([_][]const u8{
        "hull S { x: f32 }\naction ok(s: mut S) effects pure {\n  // s.x / 0\n  s.x = s.x / 2.0 + s.x / (0 + 1) + s.x / 0.5\n}\nstyle Card { gap: 8px }\nview V(s: S) { @dom Stack(role: Main, style: Card) { Button(action: ok, label: \"1 / 0\") Text(value: \"/api/0\") } }\nroute \"/0\" { view: V }",
        "enum Color { Red, Green, Blue }\nenum Msg { Ping(u32), Pong(u32) }\nenum Code { Ok = 0, Err = 1 }",
        "machine Door { initial: Closed\n state Closed { on OPEN -> Open }\n state Open { on CLOSE -> Closed } }\nmachine Lock { initial: Locked\n state Locked { on UNLOCK -> Unlocked }\n state Unlocked { on LOCK -> Locked } }\npub machine PubM { initial: A\n @terminal state A {} }\npub slab PubTbl[8] { x: [8]u32 }\nhull Presence[8, ring] @crdt(lww) { x: [8]f32 }\nview V() { @dom Stack(role: Main) { Text(data_hull_machine: \"Lock\", value: \"L\") Button(data_hull_send: \"Door:OPEN\", label: \"Open\") } }\nroute \"/\" { view: V }",
        "// @module acme-kit/lib.hull\nmachine LibMachine { initial: A\n @terminal state A {} }\nhull LibTable[8] { x: [8]u32 }\n// @module app/main.hull\nview V() { @dom Stack(role: Main) { Text(value: \"App\") } }\nroute \"/\" { view: V }",
        "hull Ships[4, ring] { x: [4]f32 }\nhull GpuTbl[4, ring] { x: [4]f32 }\nhull QueryTbl[4] { id: [4]u32 }\nhull StreamTbl[4, ring] { v: [4]u32 }\nhull TestTbl[4] { n: [4]u32 }\nhull BenchTbl[4] { n: [4]u32 }\nhull FuzzTbl[4] { n: [4]u32 }\nwire Api { get list \"/api/q\" -> QueryTbl\n ws feed \"/ws/s\" -> StreamTbl }\nquery Q from Api.list -> QueryTbl { key_by: id }\nstream S from Api.feed -> StreamTbl { decode: Ev }\naction step(ships: mut Ships) effects pure { ships.x[0] = 1.0 }\nview V(ships: Ships) { @dom Stack(role: Main) { Button(action: step, label: \"Go\") @canvas Canvas(label: \"Map\", role: Img, table: GpuTbl) { Path(data: ships.x) } } }\nroute \"/\" { view: V }\ntest \"t\" { let t = TestTbl { n: 0 }\n assert t.n[0] == 0 }\nbench \"b\" { let b = BenchTbl { n: 0 }\n assert b.n[0] == 0 }\nfuzz \"f\" (n: u32) { let f = FuzzTbl { n: n }\n assert f.n[0] == n }",
    }) |src| {
        var u = try syntax.parseUnit(gpa, src); defer u.deinit(gpa);
        var r = try root.verify(gpa, src, &u); defer r.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), r.diagnostics.items.len);
    }
}
