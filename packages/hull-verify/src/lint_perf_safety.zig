//! Pass 17e: Oxlint-Grade Perf & Logic Safety Prover (`lint_perf_safety`):
//! - `E_INFINITE_WHILE`: `while true { ... }` inside an `action` with zero `break`/`return` exits
//! - `E_REDECLARED_VAR`: duplicate `let x` / `mut x` in the same lexical `{ ... }` block in an `action`
//! - `E_INVALID_WINDOW`: `@window(...)` with `slots <= 0` or `row_height <= 0`
//! - `E_CONFLICTING_LAYOUT`: `style` setting `display: Grid` with `dir: Row`/`Col`, or `w: 0px`/`h: 0px`
//!   on a non-separator style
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
    const tags, const decls = .{ unit.tokens.items(.tag), &unit.parse.decls };
    const kinds, const name_ids, const body_starts, const end_toks = .{ decls.items(.kind), decls.items(.name_id), decls.items(.body_start_tok), decls.items(.end_tok) };
    for (kinds, 0..) |kind, di| {
        const bs: usize, const et: usize = .{ body_starts[di], @min(@as(usize, end_toks[di]), tags.len) };
        if (bs >= et or tags[bs] != .l_brace or et < bs + 2) continue;
        if (kind == .action) try checkActionBlock(gpa, source, &unit.tokens, bs + 1, et - 1, 0, sink)
        else if (kind == .style) {
            const dname = unit.pool.slice(name_ids[di]);
            try checkStyleScope(gpa, source, &unit.tokens, dname, isSeparatorStyle(dname), bs + 1, et - 1, false, 0, sink);
        }
    }
    try checkWindows(gpa, source, &unit.tokens, sink);
}

fn checkActionBlock(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, depth: usize, sink: DiagSink) std.mem.Allocator.Error!void {
    if (depth >= 64 or start >= end) return;
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var declared: std.StringHashMapUnmanaged(u32) = .empty;
    defer declared.deinit(gpa);

    var d: [3]usize = .{ 0, 0, 0 };
    var i = start;
    while (i < end) {
        const tag = tags[i];
        if (tag == .l_brace and d[0] == 0 and d[2] == 0) {
            const rb = scan.findMatchingBrace(tags, i, end) orelse break;
            try checkActionBlock(gpa, source, tokens, i + 1, rb, depth + 1, sink);
            i = rb + 1;
            continue;
        }
        if (tag == .comment or stepDepth(tag, &d) or d[0] != 0 or d[2] != 0) { i += 1; continue; }

        if (tag == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "while")) {
            const prev_ok = if (scan.prevNonComment(tags, i, start)) |p| (tags[p] != .dot and tags[p] != .colon and tags[p] != .kw_let and tags[p] != .kw_mut) else true;
            if (prev_ok) if (findBlockOpen(tags, i + 1, end)) |lb| {
                var cs, var ce = .{ scan.skipComments(tags, i + 1, lb), lb };
                while (cs < ce and tags[cs] == .l_paren) {
                    const last = scan.prevNonComment(tags, ce, cs) orelse break;
                    if (tags[last] == .r_paren and scan.findMatchingParen(tags, cs, ce) == last) { cs = scan.skipComments(tags, cs + 1, last); ce = last; } else break;
                }
                if (cs < ce and tags[cs] == .kw_true and scan.skipComments(tags, cs + 1, ce) >= ce) if (scan.findMatchingBrace(tags, lb, end)) |rb| if (!loopBodyHasExit(source, tokens, lb + 1, rb)) {
                    try sink.emit(gpa, source, starts[i], @intCast(lexer.tokenEnd(source, .kw_true, starts[cs])), "E_INFINITE_WHILE", "infinite `while true` loop has no `break` or `return` exit", "`while true { ... }` contains zero `break` and zero `return` statements", "Add a terminating condition, a guarded `break`, or a `return` inside the loop body.", null);
                };
            };
        } else if (tag == .kw_let or tag == .kw_mut) {
            const is_decl = tag == .kw_let or if (scan.prevNonComment(tags, i, start)) |p| (tags[p] != .colon and tags[p] != .dot and tags[p] != .amp and tags[p] != .kw_let) else true;
            if (is_decl) {
                var nt = scan.skipComments(tags, i + 1, end);
                if (tag == .kw_let and nt < end and tags[nt] == .kw_mut) nt = scan.skipComments(tags, nt + 1, end);
                const after = if (nt < end and tags[nt] == .ident) scan.skipComments(tags, nt + 1, end) else end;
                if (after < end and (tags[after] == .eq or tags[after] == .colon)) {
                    const vname = lexer.sliceOf(source, tokens, nt);
                    if (!std.mem.eql(u8, vname, "_")) {
                        const gop = try declared.getOrPut(gpa, vname);
                        if (gop.found_existing) {
                            const bs = starts[nt];
                            const first_line = lexer.lineCol(source, gop.value_ptr.*).line;
                            const msg = try sink.allocPrint(gpa, "redeclared local variable `{s}` in the same lexical block", .{vname});
                            const ce = try sink.allocPrint(gpa, "`{s}` is already declared on line {d} in this `{{ ... }}` block", .{ vname, first_line });
                            const tip = try sink.allocPrint(gpa, "Rename `{s}`, reassign it without `let`/`mut` (if mutable), or narrow its scope.", .{vname});
                            try sink.emit(gpa, source, bs, @intCast(lexer.tokenEnd(source, .ident, bs)), "E_REDECLARED_VAR", msg, ce, tip, null);
                        } else gop.value_ptr.* = starts[nt];
                    }
                    i = nt + 1; continue;
                }
            }
        }
        i += 1;
    }
}

fn loopBodyHasExit(source: []const u8, tokens: *const TokenList, start: usize, end: usize) bool {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) : (i += 1) {
        const t = tags[i];
        if (t == .comment) continue;
        if (t == .kw_return) return true;
        const after_dot = if (scan.prevNonComment(tags, i, start)) |p| tags[p] == .dot else false;
        if (t == .ident and !after_dot and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "break")) {
            const nxt = scan.skipComments(tags, i + 1, end);
            if (!(nxt < end and tags[nxt] == .colon)) return true;
        }
        if (t == .kw_for or t == .kw_each or (t == .ident and !after_dot and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "while"))) {
            if (findBlockOpen(tags, i + 1, end)) |nlb| if (scan.findMatchingBrace(tags, nlb, end)) |nrb| {
                for ((nlb + 1)..nrb) |k| if (tags[k] == .kw_return) return true;
                i = nrb;
            };
        }
    }
    return false;
}

fn checkWindows(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, sink: DiagSink) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var i: usize = 0;
    while (i < tags.len) : (i += 1) {
        if (tags[i] != .annotation or !std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "@window")) continue;
        const lp = scan.skipComments(tags, i + 1, tags.len);
        if (lp >= tags.len or tags[lp] != .l_paren) continue;
        const rp = scan.findMatchingParen(tags, lp, tags.len) orelse continue;

        var d: [3]usize = .{ 0, 0, 0 };
        var j = lp + 1;
        while (j < rp) {
            if (tags[j] == .comment or stepDepth(tags[j], &d)) { j += 1; continue; }
            if (d[0] == 0 and d[1] == 0 and d[2] == 0 and scan.isWordTag(tags[j])) {
                const col = scan.skipComments(tags, j + 1, rp);
                if (col < rp and tags[col] == .colon) {
                    const prop, const vs = .{ lexer.sliceOf(source, tokens, j), scan.skipComments(tags, col + 1, rp) };
                    const ve = findValueEnd(source, tokens, vs, rp);
                    if (std.mem.eql(u8, prop, "slots") or std.mem.eql(u8, prop, "row_height")) {
                        if (parseStaticNumber(source, tokens, vs, ve)) |val| if (val <= 0.0) {
                            const last = scan.prevNonComment(tags, ve, vs) orelse vs;
                            const be: u32 = @intCast(lexer.tokenEnd(source, tags[last], starts[last]));
                            const raw = source[starts[vs]..be];
                            const msg = try sink.allocPrint(gpa, "invalid `@window` parameter `{s}: {s}` must be > 0", .{ prop, raw });
                            const ce = try sink.allocPrint(gpa, "@window({s}: {s}) causes zero-slot or division-by-zero virtualizer failure", .{ prop, raw });
                            const tip = if (std.mem.eql(u8, prop, "slots")) "Set `slots:` to a positive integer (e.g. `slots: 16`)." else "Set `row_height:` to a positive pixel height (e.g. `row_height: 36px`).";
                            try sink.emit(gpa, source, starts[j], be, "E_INVALID_WINDOW", msg, ce, tip, null);
                        };
                    }
                    j = if (ve < rp and tags[ve] == .comma) ve + 1 else ve;
                    continue;
                }
            }
            j += 1;
        }
        i = rp;
    }
}

fn checkStyleScope(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, style_name: []const u8, is_sep: bool, start: usize, end: usize, parent_is_grid: bool, depth: usize, sink: DiagSink) std.mem.Allocator.Error!void {
    if (depth >= 32 or start >= end) return;
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var local_display_set, var local_is_grid, var saw_sub = .{ false, false, false };
    var dir_tok: ?usize, var dir_end: usize, var dir_val: []const u8 = .{ null, 0, "" };

    var i = start;
    while (i < end) {
        if (tags[i] == .comment) { i += 1; continue; }
        if (tags[i] == .l_brace) { saw_sub = true; i = (scan.findMatchingBrace(tags, i, end) orelse break) + 1; continue; }
        if (scan.isWordTag(tags[i])) {
            const col = scan.skipComments(tags, i + 1, end);
            if (col < end and tags[col] == .colon) {
                const vs = scan.skipComments(tags, col + 1, end);
                if (vs < end and tags[vs] == .l_brace) { saw_sub = true; i = (scan.findMatchingBrace(tags, vs, end) orelse break) + 1; continue; }
                const ve, const prop = .{ findValueEnd(source, tokens, vs, end), lexer.sliceOf(source, tokens, i) };
                if (std.mem.eql(u8, prop, "display")) {
                    if (extractEnumWord(source, tokens, vs, ve)) |v| { local_display_set = true; local_is_grid = std.mem.eql(u8, v, "Grid") or std.mem.eql(u8, v, "InlineGrid"); }
                } else if (std.mem.eql(u8, prop, "dir")) {
                    if (extractEnumWord(source, tokens, vs, ve)) |v| if (isFlexDir(v)) { dir_tok = i; dir_end = ve; dir_val = v; };
                } else if (!is_sep and (std.mem.eql(u8, prop, "w") or std.mem.eql(u8, prop, "h"))) {
                    if (parseStaticNumber(source, tokens, vs, ve)) |val| if (val <= 0.0) {
                        const last = scan.prevNonComment(tags, ve, vs) orelse vs;
                        const be: u32 = @intCast(lexer.tokenEnd(source, tags[last], starts[last]));
                        const msg = try sink.allocPrint(gpa, "zero-dimension `{s}: {s}` in non-separator style `{s}` collapses layout box", .{ prop, source[starts[vs]..be], style_name });
                        const ce = try sink.allocPrint(gpa, "style '{s}' sets `{s}: {s}`, causing E_LAYOUT_ZERO_BOX collapse", .{ style_name, prop, source[starts[vs]..be] });
                        const tip = try sink.allocPrint(gpa, "Use a positive `{s}:` size, remove `{s}: 0px`, or rename to a separator style if drawing a rule.", .{ prop, prop });
                        try sink.emit(gpa, source, starts[i], be, "E_CONFLICTING_LAYOUT", msg, ce, tip, null);
                    };
                }
                i = if (ve < end and tags[ve] == .comma) ve + 1 else ve;
                continue;
            }
        }
        i += 1;
    }

    const eff_grid = if (local_display_set) local_is_grid else parent_is_grid;
    if (eff_grid) if (dir_tok) |dt| {
        const last = scan.prevNonComment(tags, dir_end, dt) orelse dt;
        const be: u32 = @intCast(lexer.tokenEnd(source, tags[last], starts[last]));
        const msg = try sink.allocPrint(gpa, "conflicting `dir: {s}` on Grid container in style `{s}`", .{ dir_val, style_name });
        const ce = try sink.allocPrint(gpa, "style '{s}' combines `display: Grid` with flex-only `dir: {s}`", .{ style_name, dir_val });
        try sink.emit(gpa, source, starts[dt], be, "E_CONFLICTING_LAYOUT", msg, ce, "Remove `dir:` on Grid containers (use `grid_cols:` / `grid_rows:`) or switch to `display: Flex`.", null);
    };
    if (!saw_sub) return;
    var j = start;
    while (j < end) {
        if (tags[j] == .kw_match) {
            if (findBlockOpen(tags, j + 1, end)) |lb| {
                const rb = scan.findMatchingBrace(tags, lb, end) orelse break;
                var a = lb + 1;
                while (a < rb) : (a += 1) if (tags[a] == .fat_arrow) {
                    const alb = scan.skipComments(tags, a + 1, rb);
                    if (alb < rb and tags[alb] == .l_brace) {
                        const arb = scan.findMatchingBrace(tags, alb, rb) orelse break;
                        try checkStyleScope(gpa, source, tokens, style_name, is_sep, alb + 1, arb, eff_grid, depth + 1, sink);
                        a = arb;
                    }
                };
                j = rb + 1; continue;
            }
        } else if (tags[j] == .l_brace) {
            const rb = scan.findMatchingBrace(tags, j, end) orelse break;
            try checkStyleScope(gpa, source, tokens, style_name, is_sep, j + 1, rb, eff_grid, depth + 1, sink);
            j = rb + 1; continue;
        }
        j += 1;
    }
}

fn stepDepth(t: Tag, d: *[3]usize) bool {
    switch (t) {
        .l_paren => d[0] += 1, .r_paren => if (d[0] > 0) { d[0] -= 1; },
        .l_brace => d[1] += 1, .r_brace => if (d[1] > 0) { d[1] -= 1; },
        .l_bracket => d[2] += 1, .r_bracket => if (d[2] > 0) { d[2] -= 1; },
        else => return false,
    }
    return true;
}

fn findValueEnd(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) usize {
    const tags = tokens.items(.tag);
    var d: [3]usize = .{ 0, 0, 0 };
    for (start..limit) |i| {
        if (stepDepth(tags[i], &d) or d[0] != 0 or d[1] != 0 or d[2] != 0) continue;
        if (tags[i] == .comma or (i > start and lexer.hasNewlineBetween(source, tokens, i - 1, i))) return i;
        if (i > start and scan.isWordTag(tags[i])) { const nxt = scan.skipComments(tags, i + 1, limit); if (nxt < limit and (tags[nxt] == .colon or tags[nxt] == .l_brace)) return i; }
    }
    return limit;
}

fn parseStaticNumber(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) ?f64 {
    const tags = tokens.items(.tag);
    var t = scan.skipComments(tags, vs, ve);
    if (t >= ve) return null;
    const neg = tags[t] == .minus;
    if (neg or tags[t] == .plus) t = scan.skipComments(tags, t + 1, ve);
    if (t >= ve or tags[t] != .number or scan.skipComments(tags, t + 1, ve) < ve) return null;
    const raw = lexer.sliceOf(source, tokens, t);
    var nend = raw.len;
    while (nend > 0 and std.ascii.isAlphabetic(raw[nend - 1])) : (nend -= 1) {}
    var buf: [64]u8 = undefined;
    var blen: usize = 0;
    for (raw[0..nend]) |c| if (c != '_') { if (blen >= buf.len) return null; buf[blen] = c; blen += 1; };
    const val = if (blen > 0) std.fmt.parseFloat(f64, buf[0..blen]) catch return null else return null;
    return if (neg) -val else val;
}

fn extractEnumWord(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) ?[]const u8 {
    const tags = tokens.items(.tag);
    const t0 = scan.skipComments(tags, vs, ve);
    if (t0 >= ve or tags[t0] != .ident) return null;
    const nxt = scan.skipComments(tags, t0 + 1, ve);
    if (nxt >= ve) return lexer.sliceOf(source, tokens, t0);
    if (tags[nxt] == .dot) { const rhs = scan.skipComments(tags, nxt + 1, ve); if (rhs < ve and tags[rhs] == .ident and scan.skipComments(tags, rhs + 1, ve) >= ve) return lexer.sliceOf(source, tokens, rhs); }
    return null;
}

fn findBlockOpen(tags: []const Tag, start: usize, limit: usize) ?usize {
    var pdepth: usize = 0;
    for (start..limit) |i| { if (tags[i] == .l_paren) pdepth += 1 else if (tags[i] == .r_paren and pdepth > 0) pdepth -= 1 else if (tags[i] == .l_brace and pdepth == 0) return i else if (tags[i] == .r_brace and pdepth == 0) return null; }
    return null;
}

fn isFlexDir(v: []const u8) bool { return std.mem.eql(u8, v, "Row") or std.mem.eql(u8, v, "Col") or std.mem.eql(u8, v, "RowReverse") or std.mem.eql(u8, v, "ColReverse"); }
fn containsCI(h: []const u8, n: []const u8) bool { if (n.len > h.len) return false; for (0..(h.len - n.len + 1)) |i| if (std.ascii.eqlIgnoreCase(h[i .. i + n.len], n)) return true; return false; }
fn isSeparatorStyle(name: []const u8) bool {
    if (containsCI(name, "separator") or containsCI(name, "divider")) return true;
    for (0..(name.len -| 2)) |i| if (std.ascii.eqlIgnoreCase(name[i .. i + 3], "sep")) {
        if ((i == 0 or name[i - 1] == '_' or (std.ascii.isLower(name[i - 1]) and std.ascii.isUpper(name[i]))) and (i + 3 == name.len or name[i + 3] == '_' or std.ascii.isUpper(name[i + 3]))) return true;
    };
    return false;
}

test "lint_perf_safety: E_INFINITE_WHILE, E_REDECLARED_VAR, E_INVALID_WINDOW, E_CONFLICTING_LAYOUT & strict_lint" {
    const gpa, const root = .{ std.testing.allocator, @import("root.zig") };
    for ([_]struct { src: []const u8, code: []const u8 }{
        .{ .src = "hull S { x: u32 }\naction spin(s: mut S) effects pure { while true { s.x += 1 } }", .code = "E_INFINITE_WHILE" },
        .{ .src = "hull S { x: u32 }\naction spin(s: mut S) effects pure { while (true) { s.x += 1 } }", .code = "E_INFINITE_WHILE" },
        .{ .src = "hull S { x: u32 }\naction spin(s: mut S) effects pure { while true { for i in 0..4 { break } } }", .code = "E_INFINITE_WHILE" },
        .{ .src = "hull S { x: u32 }\naction dup(s: mut S) effects pure { let a = 1\n let a = 2\n s.x = a }", .code = "E_REDECLARED_VAR" },
        .{ .src = "hull S { x: u32 }\naction dup(s: mut S) effects pure { mut a = 1\n mut a = 2\n s.x = a }", .code = "E_REDECLARED_VAR" },
        .{ .src = "hull S { x: u32 }\naction dup(s: mut S) effects pure { let a: u32 = 1\n mut a: u32 = 2\n s.x = a }", .code = "E_REDECLARED_VAR" },
        .{ .src = "hull S { x: u32 }\naction dup(s: mut S) effects pure { mut a = 1\n let a = 2\n s.x = a }", .code = "E_REDECLARED_VAR" },
        .{ .src = "hull S { x: u32 }\naction dup(s: mut S, c: bool) effects pure { if c { let k = 1\n let k = 2\n s.x = k } }", .code = "E_REDECLARED_VAR" },
        .{ .src = "hull R[8, ring] { x: [8]u32 }\nview V(r: R) { @dom Stack(role: Main) { each row in r @window(slots: 0, row_height: 36px) { Text(value: r.x[row.slot]) } } }", .code = "E_INVALID_WINDOW" },
        .{ .src = "hull R[8, ring] { x: [8]u32 }\nview V(r: R) { @dom Stack(role: Main) { each row in r @window(slots: 8, row_height: 0px) { Text(value: r.x[row.slot]) } } }", .code = "E_INVALID_WINDOW" },
        .{ .src = "hull R[8, ring] { x: [8]u32 }\nview V(r: R) { @dom Stack(role: Main) { each row in r @window(slots: 8\n row_height: 0) { Text(value: r.x[row.slot]) } } }", .code = "E_INVALID_WINDOW" },
        .{ .src = "hull R[8, ring] { x: [8]u32 }\nview V(r: R) { @dom Stack(role: Main) { each row in r @window(slots: -2, row_height: 36px) { Text(value: r.x[row.slot]) } } }", .code = "E_INVALID_WINDOW" },
        .{ .src = "style BadGrid { display: Grid\n dir: Row }", .code = "E_CONFLICTING_LAYOUT" },
        .{ .src = "style BadGrid2 { dir: Col\n display: Grid }", .code = "E_CONFLICTING_LAYOUT" },
        .{ .src = "style BadSub { display: Grid\n hover { dir: Row } }", .code = "E_CONFLICTING_LAYOUT" },
        .{ .src = "style ZeroW { w: 0px\n h: 24px }", .code = "E_CONFLICTING_LAYOUT" },
        .{ .src = "style ZeroH { w: 24px\n h: 0px }", .code = "E_CONFLICTING_LAYOUT" },
    }) |c| {
        var u = try syntax.parseUnit(gpa, c.src); defer u.deinit(gpa);
        var r = try root.verify(gpa, c.src, &u); defer r.deinit(gpa);
        try std.testing.expect(r.hasCode(c.code));
        var r_off = try root.verifyWithOptions(gpa, c.src, &u, .{ .strict_lint = false }); defer r_off.deinit(gpa);
        try std.testing.expect(!r_off.hasCode(c.code));
    }
    for ([_][]const u8{
        "hull S { x: u32 }\naction ok_w(s: mut S) effects pure {\n  while true { if s.x > 4 { break }\n s.x += 1 }\n  while true { if s.x > 8 { return }\n s.x += 1 }\n  while s.x > 0 { s.x -= 1 }\n}",
        "hull S { x: u32 }\naction ok_scope(s: mut S, c: bool) effects pure {\n  let _ = s.x\n  let _ = s.x\n  let mut z = 0\n  if c { let z = 1\n let x = 1\n s.x = x + z } else { let x = 2\n s.x = x }\n  match s.x { 0 => { let m = 1\n z = m } _ => { let m = 2\n z = m } }\n  s.x = z\n}",
        "hull R[8, ring] { x: [8]u32 }\nview V(r: R) { @dom Stack(role: Main) { each row in r @window(overscan: 0, row_height: 36px, slots: 8) { Text(value: r.x[row.slot]) } } }",
        "enum Mode { FlexM, GridM }\nstyle FlexS { display: Flex\n dir: Col\n min_w: 0px\n at (min_w >= 768px) { display: Grid } }\nstyle GridS { display: Grid\n grid_cols: \"1fr 1fr\" }\nstyle SwitchS(m: Mode) { match m { Mode.FlexM => { display: Flex\n dir: Row } Mode.GridM => { display: Grid } } }\nstyle SeparatorStyle { w: 0px\n h: 1px }\nstyle DropdownSepStyle { h: 0px\n w: 1px }\nstyle RowDivider { h: 0px }",
    }) |src| {
        var u = try syntax.parseUnit(gpa, src); defer u.deinit(gpa);
        var r = try root.verify(gpa, src, &u); defer r.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), r.diagnostics.items.len);
    }
}
