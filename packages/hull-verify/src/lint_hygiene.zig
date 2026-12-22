//! Pass 17b: oxlint / jsx-a11y Hygiene Guardrail Linter (`lint_hygiene`):
//! - `E_UNUSED_STYLE`: private `style` in a routed entry module never referenced elsewhere
//! - `E_UNKNOWN_STYLE`: `style: Ident` / `style: Ident(...)` in a `view` referencing an undeclared style
//! - `E_UNUSED_ACTION`: private `action` in a view/route entry module never referenced elsewhere
//! - `E_MISSING_LABEL`: `@canvas Canvas`, `Input`, `Textarea`, or `Select` missing `label:` / `aria_label:` / `aria_labelledby:`
//! - `E_UNREACHABLE_CODE`: statement after an unconditional `return` in the same `{ ... }` block
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, `layout.zig`, `scan.zig`, `lint_hygiene_styles.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const scan = @import("scan.zig");
const lint_hygiene_styles = @import("lint_hygiene_styles.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, sink: DiagSink) !void {
    const tokens = &unit.tokens;
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const decls = &unit.parse.decls;
    const kinds, const is_pubs = .{ decls.items(.kind), decls.items(.is_pub) };
    const name_ids, const name_toks = .{ decls.items(.name_id), decls.items(.name_tok) };
    const start_toks, const body_starts, const end_toks = .{
        decls.items(.start_tok), decls.items(.body_start_tok), decls.items(.end_tok),
    };

    const entry_start = findEntryModuleStart(source, tokens);
    var has_entry_route = false;
    var has_entry_view = false;
    for (kinds, 0..) |k, di| {
        if (start_toks[di] < entry_start) continue;
        if (k == .route) has_entry_route = true;
        if (k == .view) has_entry_view = true;
    }

    for (kinds, 0..) |kind, di| {
        const st: usize = start_toks[di];
        const bs: usize = body_starts[di];
        const et: usize = @min(@as(usize, end_toks[di]), tags.len);
        const nt: usize = @min(@as(usize, name_toks[di]), tags.len -| 1);
        const dname = unit.pool.slice(name_ids[di]);
        const in_entry = st >= entry_start;

        if (kind == .style and in_entry and has_entry_route and !is_pubs[di] and dname.len > 0) {
            if (!isIdentReferencedOutside(source, tokens, dname, st, et)) {
                const byte_s = starts[nt];
                const byte_e: u32 = @intCast(lexer.tokenEnd(source, tags[nt], byte_s));
                const msg = try sink.allocPrint(gpa, "unused style `{s}` is never referenced in this app module", .{dname});
                const ce = try sink.allocPrint(gpa, "private style '{s}' has 0 references outside its declaration", .{dname});
                const tip = try sink.allocPrint(gpa, "Reference `style: {s}` in a view, mark it `pub style {s}` if exported, or delete the dead style.", .{ dname, dname });
                try sink.emit(gpa, source, byte_s, byte_e, "E_UNUSED_STYLE", msg, ce, tip, null);
            }
        }

        if (kind == .action and in_entry and (has_entry_route or has_entry_view) and !is_pubs[di] and dname.len > 0) {
            const is_host_api = !has_entry_route and actionHasReturnType(tags, st, @min(bs, et));
            if (!is_host_api and !isIdentReferencedOutside(source, tokens, dname, st, et)) {
                const byte_s = starts[nt];
                const byte_e: u32 = @intCast(lexer.tokenEnd(source, tags[nt], byte_s));
                const msg = try sink.allocPrint(gpa, "unused action `{s}` is never referenced in any view, handler, or test", .{dname});
                const ce = try sink.allocPrint(gpa, "private action '{s}' has 0 references outside its declaration", .{dname});
                const tip = try sink.allocPrint(gpa, "Wire `{s}` to an event handler (`action: {s}` / `on_click: {s}`), mark it `pub action {s}`, or remove it.", .{ dname, dname, dname, dname });
                try sink.emit(gpa, source, byte_s, byte_e, "E_UNUSED_ACTION", msg, ce, tip, null);
            }
        }

        const has_body = bs < et and tags[bs] == .l_brace and et >= bs + 2;
        if (has_body and kind == .view) {
            try checkViewLabels(gpa, source, tokens, bs + 1, et - 1, sink);
        }
        if (has_body and kind == .action) {
            try checkUnreachableBlock(gpa, source, tokens, bs + 1, et - 1, 0, sink);
        }
    }

    try lint_hygiene_styles.check(gpa, source, unit, sink);
}

fn findEntryModuleStart(source: []const u8, tokens: *const TokenList) usize {
    const tags = tokens.items(.tag);
    var entry_start: usize = 0;
    for (tags, 0..) |tag, i| {
        if (tag == .comment and std.mem.startsWith(u8, lexer.sliceOf(source, tokens, i), "// @module ")) {
            entry_start = i + 1;
        }
    }
    return entry_start;
}

fn actionHasReturnType(tags: []const Tag, start: usize, body_start: usize) bool {
    var pdepth: usize = 0;
    for (start..@min(body_start, tags.len)) |i| {
        if (tags[i] == .l_paren) {
            pdepth += 1;
        } else if (tags[i] == .r_paren and pdepth > 0) {
            pdepth -= 1;
        } else if (tags[i] == .arrow and pdepth == 0) {
            return true;
        }
    }
    return false;
}

fn isIdentReferencedOutside(source: []const u8, tokens: *const TokenList, name: []const u8, skip_start: usize, skip_end: usize) bool {
    const tags = tokens.items(.tag);
    var i: usize = 0;
    while (i < tags.len) : (i += 1) {
        if (i >= skip_start and i < skip_end) continue;
        if (tags[i] != .ident) continue;
        if (!std.mem.eql(u8, lexer.sliceOf(source, tokens, i), name)) continue;
        if (scan.prevNonComment(tags, i, 0)) |prev| if (tags[prev] == .dot) continue;
        const nxt = scan.skipComments(tags, i + 1, tags.len);
        if (nxt < tags.len and tags[nxt] == .colon) continue;
        return true;
    }
    return false;
}

fn checkViewLabels(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, sink: DiagSink) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] != .ident) continue;
        const elem = lexer.sliceOf(source, tokens, i);
        const is_canvas = std.mem.eql(u8, elem, "Canvas");
        const is_form = !is_canvas and (std.mem.eql(u8, elem, "Input") or std.mem.eql(u8, elem, "Textarea") or std.mem.eql(u8, elem, "Select"));
        if (!is_canvas and !is_form) continue;

        var report_tok = i;
        if (is_canvas) {
            const prev = scan.prevNonComment(tags, i, start) orelse continue;
            if (tags[prev] != .annotation or !std.mem.eql(u8, lexer.sliceOf(source, tokens, prev), "@canvas")) continue;
            report_tok = prev;
        } else if (scan.prevNonComment(tags, i, start)) |prev| {
            if (tags[prev] == .dot) continue;
        }

        const lp = scan.skipComments(tags, i + 1, end);
        if (lp >= end or tags[lp] != .l_paren) continue;
        const rp = scan.findMatchingParen(tags, lp, end) orelse continue;

        if (!propsHaveAccessibleLabel(source, tokens, lp + 1, rp)) {
            const display = if (is_canvas) "@canvas Canvas" else elem;
            const bs = starts[report_tok];
            const be: u32 = @intCast(lexer.tokenEnd(source, .ident, starts[i]));
            const msg = try sink.allocPrint(gpa, "{s} is missing an accessible label (`label:`, `aria_label:`, or `aria_labelledby:`)", .{display});
            const ce = try sink.allocPrint(gpa, "{s}(...) has no non-empty label, aria_label, or aria_labelledby prop", .{display});
            const tip = try sink.allocPrint(gpa, "Add `label: \"...\"`, `aria_label: \"...\"`, or `aria_labelledby: \"<id>\"` to `{s}` for screen-reader accessibility.", .{display});
            try sink.emit(gpa, source, bs, be, "E_MISSING_LABEL", msg, ce, tip, null);
        }
        i = rp;
    }
}

fn propsHaveAccessibleLabel(source: []const u8, tokens: *const TokenList, start: usize, end: usize) bool {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var pdepth: usize, var bdepth: usize, var kdepth: usize = .{ 0, 0, 0 };
    var j = start;
    while (j < end) {
        switch (tags[j]) {
            .comment => { j += 1; continue; },
            .l_paren => { pdepth += 1; j += 1; continue; },
            .r_paren => { if (pdepth > 0) pdepth -= 1; j += 1; continue; },
            .l_brace => { bdepth += 1; j += 1; continue; },
            .r_brace => { if (bdepth > 0) bdepth -= 1; j += 1; continue; },
            .l_bracket => { kdepth += 1; j += 1; continue; },
            .r_bracket => { if (kdepth > 0) kdepth -= 1; j += 1; continue; },
            else => {},
        }
        if (pdepth == 0 and bdepth == 0 and kdepth == 0 and scan.isWordTag(tags[j])) {
            var name_end = j;
            var col = scan.skipComments(tags, j + 1, end);
            while (col + 1 < end and tags[col] == .minus and scan.isWordTag(tags[col + 1])) {
                name_end = col + 1;
                col = scan.skipComments(tags, name_end + 1, end);
            }
            if (col < end and tags[col] == .colon) {
                const raw_prop = source[starts[j]..lexer.tokenEnd(source, tags[name_end], starts[name_end])];
                const vs = scan.skipComments(tags, col + 1, end);
                const ve = scan.findPropValueEnd(tags, vs, end);
                if (propEqlNorm(raw_prop, "label") or propEqlNorm(raw_prop, "aria_label") or propEqlNorm(raw_prop, "aria_labelledby")) {
                    if (hasNonEmptyValue(source, tokens, vs, ve)) return true;
                }
                j = if (ve < end and tags[ve] == .comma) ve + 1 else ve;
                continue;
            }
        }
        j += 1;
    }
    return false;
}

fn checkUnreachableBlock(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, depth: usize, sink: DiagSink) std.mem.Allocator.Error!void {
    if (depth >= 64 or start >= end) return;
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var i = start;
    while (i < end) {
        if (tags[i] == .comment) { i += 1; continue; }
        if (tags[i] == .l_brace) {
            const rb = scan.findMatchingBrace(tags, i, end) orelse break;
            try checkUnreachableBlock(gpa, source, tokens, i + 1, rb, depth + 1, sink);
            i = rb + 1;
            continue;
        }
        if (tags[i] == .kw_return) {
            const is_match_arm = if (scan.prevNonComment(tags, i, start)) |p| tags[p] == .fat_arrow else false;
            const after = advanceReturnStmt(source, tokens, i, end);
            if (is_match_arm) { i = after; continue; }
            const dead = scan.skipComments(tags, after, end);
            if (dead < end) {
                const bs = starts[dead];
                const be: u32 = @intCast(lexer.tokenEnd(source, tags[dead], bs));
                const ret_lc = lexer.lineCol(source, starts[i]);
                const ce = try sink.allocPrint(gpa, "statement `{s}` is unreachable after unconditional `return` on line {d}", .{ lexer.sliceOf(source, tokens, dead), ret_lc.line });
                try sink.emit(gpa, source, bs, be, "E_UNREACHABLE_CODE", "unreachable code after unconditional `return`", ce, "Remove the dead statement after `return`, or guard `return` inside an `if` / `match` branch.", null);
            }
            return;
        }
        i += 1;
    }
}

fn advanceReturnStmt(source: []const u8, tokens: *const TokenList, ret_tok: usize, limit: usize) usize {
    const tags = tokens.items(.tag);
    const first = scan.skipComments(tags, ret_tok + 1, limit);
    if (first >= limit or lexer.hasNewlineBetween(source, tokens, ret_tok, first)) return first;
    var pdepth: usize, var kdepth: usize, var bdepth: usize = .{ 0, 0, 0 };
    var prev = ret_tok;
    var j = first;
    while (j < limit) : (j += 1) {
        const t = tags[j];
        if (t == .comment) continue;
        if (pdepth == 0 and kdepth == 0 and bdepth == 0 and j > first) {
            if (lexer.hasNewlineBetween(source, tokens, prev, j) and !isExprContBefore(tags[prev]) and !isExprContAfter(t)) return j;
            if (isStmtStartKw(t)) return j;
        }
        switch (t) {
            .l_paren => pdepth += 1,
            .r_paren => if (pdepth > 0) { pdepth -= 1; },
            .l_bracket => kdepth += 1,
            .r_bracket => if (kdepth > 0) { kdepth -= 1; },
            .l_brace => bdepth += 1,
            .r_brace => if (bdepth > 0) { bdepth -= 1; },
            else => {},
        }
        prev = j;
    }
    return limit;
}

fn isExprContBefore(t: Tag) bool {
    return switch (t) {
        .plus, .minus, .star, .slash, .dot, .comma, .kw_and, .kw_or, .eq_eq, .bang_eq, .lt, .gt, .lt_eq, .gt_eq, .amp, .pipe, .caret => true,
        else => false,
    };
}

fn isExprContAfter(t: Tag) bool {
    return switch (t) {
        .plus, .star, .slash, .dot, .kw_and, .kw_or, .eq_eq, .bang_eq, .lt, .gt, .lt_eq, .gt_eq, .amp, .pipe, .caret => true,
        else => false,
    };
}

fn isStmtStartKw(t: Tag) bool {
    return switch (t) {
        .kw_let, .kw_if, .kw_for, .kw_each, .kw_match, .kw_return, .kw_emit, .kw_dispatch, .kw_assert => true,
        else => false,
    };
}

fn propEqlNorm(raw: []const u8, canonical: []const u8) bool {
    if (raw.len != canonical.len) return false;
    for (raw, canonical) |a, b| if ((if (a == '-') '_' else a) != b) return false;
    return true;
}

fn hasNonEmptyValue(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) bool {
    const tags = tokens.items(.tag);
    const t0 = scan.skipComments(tags, vs, ve);
    if (t0 >= ve) return false;
    if (tags[t0] == .string) return std.mem.trim(u8, scan.unquote(lexer.sliceOf(source, tokens, t0)), " \t\r\n").len > 0;
    return true;
}

test "lint_hygiene: positive + negative for E_UNUSED_STYLE, E_UNUSED_ACTION, E_MISSING_LABEL, E_UNREACHABLE_CODE & strict_lint toggle" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");

    for ([_]struct { src: []const u8, code: []const u8 }{
        // 1. E_UNUSED_STYLE: unused private style in routed app (incl. bundled entry module)
        .{ .src = "style DeadCard { gap: 8px }\nview H() { @dom Stack(role: Main) { Text(label: \"A\", value: 1) } }\nroute \"/\" { view: H }", .code = "E_UNUSED_STYLE" },
        .{ .src = "// @module acme-kit/tokens.hull\nstyle LibStyle { gap: 4px }\n// @module app/main.hull\nstyle EntryDead { gap: 8px }\nview H() { @dom Stack(role: Main) { Text(label: \"A\", value: 1) } }\nroute \"/\" { view: H }", .code = "E_UNUSED_STYLE" },
        // 2. E_UNUSED_ACTION: unused private action (incl. dead self-recursive action & same-named field)
        .{ .src = "hull S { x: u32 }\naction ghost(s: mut S) effects pure { s.x += 1 }\nview V(s: S) { @dom Stack(role: Main) { Text(label: \"X\", value: s.x) } }", .code = "E_UNUSED_ACTION" },
        .{ .src = "hull S { x: u32 }\naction dead_rec(s: mut S, n: u32) effects pure { if n > 0 { dead_rec(s, n - 1) } }\nview V(s: S) { @dom Stack(role: Main) { Text(label: \"X\", value: s.x) } }\nroute \"/\" { view: V }", .code = "E_UNUSED_ACTION" },
        .{ .src = "hull S { filter: u32 }\naction filter(s: mut S) effects pure { s.filter += 1 }\nview V(s: S) { @dom Stack(role: Main) { Text(label: \"F\", value: s.filter) } }\nroute \"/\" { view: V }", .code = "E_UNUSED_ACTION" },
        // 3. E_MISSING_LABEL: @canvas Canvas, Input, Textarea, Select (including placeholder-only and empty "")
        .{ .src = "hull M[4, ring] { x: [4]f32 }\nview V(m: M) { @dom Stack(role: Main) { @canvas Canvas(role: Img) { Path(data: m.x) } } }", .code = "E_MISSING_LABEL" },
        .{ .src = "hull M[4, ring] { x: [4]f32 }\nview V(m: M) { @dom Stack(role: Main) { @canvas Canvas(placeholder: \"nope\", role: Img) { Path(data: m.x) } } }", .code = "E_MISSING_LABEL" },
        .{ .src = "view V() { @dom Stack(role: Main) { Input(placeholder: \"Email\", type: \"email\") } }", .code = "E_MISSING_LABEL" },
        .{ .src = "view V() { @dom Stack(role: Main) { Input(label: \"   \", type: \"text\") } }", .code = "E_MISSING_LABEL" },
        .{ .src = "view V() { @dom Stack(role: Main) { Textarea(placeholder: \"Bio\") } }", .code = "E_MISSING_LABEL" },
        .{ .src = "view V() { @dom Stack(role: Main) { Select(id: \"country\") } }", .code = "E_MISSING_LABEL" },
        // 4. E_UNREACHABLE_CODE: bare return, value return, nested if return, match arm block return
        .{ .src = "hull S { x: u32 }\naction a(s: mut S) effects pure { return\n s.x = 1 }", .code = "E_UNREACHABLE_CODE" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S) -> u32 effects pure { return s.x\n s.x = 2 }", .code = "E_UNREACHABLE_CODE" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S, n: u32) effects pure { if n > 0 { return\n s.x = 3 } }", .code = "E_UNREACHABLE_CODE" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S, n: u32) -> u32 effects pure { match n { 0 => { return 1\n s.x = 4 } } }", .code = "E_UNREACHABLE_CODE" },
    }) |c| {
        var u = try syntax.parseUnit(gpa, c.src);
        defer u.deinit(gpa);
        var r = try root.verify(gpa, c.src, &u);
        defer r.deinit(gpa);
        try std.testing.expect(r.hasCode(c.code));
        var r_off = try root.verifyWithOptions(gpa, c.src, &u, .{ .strict_lint = false });
        defer r_off.deinit(gpa);
        try std.testing.expect(!r_off.hasCode(c.code));
    }

    const clean = [_][]const u8{
        // pub style & pub action + non-routed library styles + bundled imported library styles/actions
        "pub style ExportedS { gap: 8px }\npub action exported_a() effects pure { let x = 1 }\nview H() { @dom Stack(role: Main) { Text(label: \"A\", value: 1) } }\nroute \"/\" { view: H }",
        "style LibOnly { gap: 8px }\nview Card() { @dom Stack(role: Main) { Text(label: \"C\", value: 1) } }",
        "// @module acme-kit/tokens.hull\nstyle UnusedLibToken { gap: 4px }\naction unused_lib_act() effects pure { let x = 1 }\n// @module app/main.hull\nstyle UsedApp { gap: 8px }\nview H() { @dom Stack(role: Main, style: UsedApp) { Text(label: \"A\", value: 1) } }\nroute \"/\" { view: H }",
        // Live recursive action + helper action + handler props (on_click/on_press/on_change/on_submit) + test/bench/fuzz + host-API returning action
        "hull S { n: u32 }\naction helper(s: mut S) effects pure { s.n += 1 }\naction live_rec(s: mut S) effects pure { helper(s)\n if s.n < 5 { live_rec(s) } }\naction on_c(s: mut S) effects pure { s.n += 1 }\naction on_p(s: mut S) effects pure { s.n += 1 }\naction on_ch(s: mut S) effects pure { s.n += 1 }\naction on_sub(s: mut S) effects pure { s.n += 1 }\naction tested(s: mut S) effects pure { s.n = 0 }\naction benched(s: mut S) effects pure { s.n += 1 }\naction fuzzed(s: mut S) effects pure { s.n += 1 }\nview V(s: S) { @dom Stack(role: Main) { Button(action: live_rec, label: \"Go\") Button(on_click: on_c, label: \"C\") Button(on_press: on_p, label: \"P\") Button(on_change: on_ch, label: \"Ch\") Button(on_submit: on_sub, label: \"Sub\") } }\nroute \"/\" { view: V }\ntest \"t\" { let s = S { n: 1 }\n dispatch tested(s) }\nbench \"b\" { let s = S { n: 1 }\n dispatch benched(s) }\nfuzz \"f\" (n: u32) { let s = S { n: n }\n dispatch fuzzed(s) }",
        "hull S { n: u32 }\naction ingest(s: mut S) -> u32 effects pure { return s.n }\nview V(s: S) { @dom Stack(role: Main) { Text(label: \"N\", value: s.n) } }",
        // Accessible Canvas, Input, Textarea, Select with label / aria_label / aria-labelledby
        "hull M[4, ring] { x: [4]f32 }\nview V(m: M) { @dom Stack(role: Main) {\n  @canvas Canvas(aria_label: \"Chart\", role: Img) { Path(data: m.x) }\n  Input(aria-label: \"Email\", type: \"email\")\n  Text(id: \"bio-lbl\", value: \"Bio\")\n  Textarea(aria_labelledby: \"bio-lbl\")\n  Select(label: \"Country\")\n} }",
        // Reachable code after guarded return, multi-line return expr, and match-arm returns
        "hull S { x: u32 }\naction ok(s: mut S, n: u32) -> u32 effects pure {\n  if n == 0 { return 0 }\n  match n {\n    1 => return 1\n    2 => { return 2 }\n  }\n  return s.x +\n    n\n}",
    };
    for (clean) |src| {
        var u = try syntax.parseUnit(gpa, src);
        defer u.deinit(gpa);
        var r = try root.verify(gpa, src, &u);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), r.diagnostics.items.len);
    }
}

test {
    _ = lint_hygiene_styles;
}
