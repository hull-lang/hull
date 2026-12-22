//! Pass 17: oxlint-grade Agent Guardrail Linter (`lint_agent`):
//! - `E_EMPTY_BLOCK`: empty `action`, `style`, `view`, or `theme` body
//! - `E_DUPLICATE_PROP`: duplicate key inside same `theme`, `style`, or `route` scope
//! - `E_DUPLICATE_ROUTE` & `E_SHADOWED_ROUTE`: duplicate routes or wildcard shadowing siblings
//! - `E_CONSTANT_CONDITION` & `E_SELF_COMPARE`: `if`/`when` with `true`/`false` or `x == x`
//! - `E_FIXED_MOBILE_WIDTH`: `w:` / `min_w:` > 340px in `style` without responsive clamp
//! - `E_HARDCODED_COLOR`: raw `#hex`/`rgb`/`rgba`/`hsl` on `bg`/`fg`/`color`/`border` in `style`
//! - `E_MAX_NESTING`: brace nesting depth > 10 inside a `view` or `action` block
//! - `W_BOOL_STATE_SOUP`: multi-row `hull` table (Cap > 1) with >= 3 `bool` columns
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, `layout.zig`, `scan.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const scan = @import("scan.zig");
const float_ty = @import("lint_float_type.zig");
const bool_soup = @import("lint_bool_soup.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const DeclKind = syntax.ast.DeclKind;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;
const MAX_NESTING_DEPTH: usize = 10;
const MOBILE_WIDTH_LIMIT_PX: f64 = 340.0;
const SeenRoute = struct { norm_path: []const u8, raw_path: []const u8, wc_prefix: ?[]const u8 };

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, sink: DiagSink) !void {
    const tokens = &unit.tokens;
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const decls = &unit.parse.decls;
    const kinds, const name_ids = .{ decls.items(.kind), decls.items(.name_id) };
    const start_toks, const name_toks = .{ decls.items(.start_tok), decls.items(.name_tok) };
    const body_starts, const end_toks = .{ decls.items(.body_start_tok), decls.items(.end_tok) };

    var seen_routes: std.ArrayList(SeenRoute) = .empty;
    defer seen_routes.deinit(gpa);

    for (kinds, 0..) |kind, di| {
        const dname = unit.pool.slice(name_ids[di]);
        const bs: usize = body_starts[di];
        const et: usize = @min(@as(usize, end_toks[di]), tags.len);
        const has_body = bs < et and tags[bs] == .l_brace and et >= bs + 2;
        const b_start: usize = if (has_body) bs + 1 else 0;
        const b_end: usize = if (has_body) et - 1 else 0;

        if (has_body and (kind == .action or kind == .style or kind == .view or kind == .theme)) {
            if (scan.skipComments(tags, b_start, b_end) >= b_end) {
                const klabel = declKindLabel(kind);
                const ce = try sink.allocPrint(gpa, "empty {s} '{s}' body has 0 statements or properties", .{ klabel, dname });
                const tip = try sink.allocPrint(gpa, "Implement `{s} {s}` or delete the unused stub declaration.", .{ klabel, dname });
                try sink.emit(gpa, source, starts[bs], @intCast(@min(@as(usize, starts[b_end]) + 1, source.len)), "E_EMPTY_BLOCK", "empty declaration body is not allowed", ce, tip, null);
                continue;
            }
        }
        if (has_body and (kind == .theme or kind == .style or kind == .route)) {
            try checkDupProps(gpa, source, tokens, b_start, b_end, kind, 0, sink);
        }
        if (kind == .route) try checkRouteOrder(gpa, source, tokens, start_toks[di], name_toks[di], et, &seen_routes, sink);
        if (has_body and (kind == .action or kind == .view or kind == .test_block or kind == .fuzz_block or kind == .bench_block or kind == .spec or kind == .machine or kind == .hull)) {
            try checkConditions(gpa, source, unit, di, b_start, b_end, sink);
        }
        if (has_body and kind == .hull) try bool_soup.checkHull(gpa, source, tokens, dname, decls.items(.capacity)[di], name_toks[di], b_start, b_end, sink);
        if (has_body and kind == .style) try checkStyleLints(gpa, source, tokens, dname, b_start, b_end, sink);
        if (has_body and (kind == .view or kind == .action)) try checkMaxNesting(gpa, source, tokens, kind, dname, b_start, b_end, sink);
    }
}

fn checkDupProps(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, kind: DeclKind, depth: usize, sink: DiagSink) !void {
    if (depth >= 32 or start >= end) return;
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var seen: std.ArrayList([]const u8) = .empty;
    defer seen.deinit(gpa);

    var i = start;
    while (i < end) {
        const tag = tags[i];
        if (tag == .comment) { i += 1; continue; }
        var sub_lb: ?usize = null;
        if (kind == .theme and tag == .kw_dark) {
            const lb = scan.skipComments(tags, i + 1, end);
            if (lb < end and tags[lb] == .l_brace) sub_lb = lb;
        } else if (kind == .style and (tag == .kw_at or tag == .kw_container or isMediaAnno(source, tokens, i))) {
            sub_lb = findBlockOpen(tags, i + 1, end);
        } else if (kind == .style and tag == .kw_match) {
            if (findBlockOpen(tags, i + 1, end)) |lb| {
                const rb = scan.findMatchingBrace(tags, lb, end) orelse break;
                var a = lb + 1;
                while (a < rb) : (a += 1) if (tags[a] == .fat_arrow) {
                    const alb = scan.skipComments(tags, a + 1, rb);
                    if (alb < rb and tags[alb] == .l_brace) {
                        const arb = scan.findMatchingBrace(tags, alb, rb) orelse break;
                        try checkDupProps(gpa, source, tokens, alb + 1, arb, kind, depth + 1, sink);
                        a = arb;
                    }
                };
                i = rb + 1;
                continue;
            }
        } else if (kind == .style and isStyleSubScopeTag(tag)) {
            var nxt = scan.skipComments(tags, i + 1, end);
            if (nxt < end and tags[nxt] == .colon) nxt = scan.skipComments(tags, nxt + 1, end);
            if (nxt < end and tags[nxt] == .l_brace) sub_lb = nxt;
        } else if (kind == .route and scan.isWordTag(tag)) {
            const lb = scan.skipComments(tags, i + 1, end);
            if (lb < end and tags[lb] == .l_brace) sub_lb = lb;
        }
        if (sub_lb) |lb| {
            const rb = scan.findMatchingBrace(tags, lb, end) orelse break;
            try checkDupProps(gpa, source, tokens, lb + 1, rb, kind, depth + 1, sink);
            i = rb + 1;
            continue;
        }
        if (scan.isWordTag(tag)) {
            const col = scan.skipComments(tags, i + 1, end);
            if (col < end and tags[col] == .colon) {
                const after_col = scan.skipComments(tags, col + 1, end);
                if (after_col < end and tags[after_col] == .l_brace) {
                    const rb = scan.findMatchingBrace(tags, after_col, end) orelse break;
                    try checkDupProps(gpa, source, tokens, after_col + 1, rb, kind, depth + 1, sink);
                    i = rb + 1;
                    continue;
                }
                const key = lexer.sliceOf(source, tokens, i);
                if (containsStr(seen.items, key)) {
                    const byte_s = starts[i];
                    const ce = try sink.allocPrint(gpa, "duplicate property '{s}' in {s} scope", .{ key, declKindLabel(kind) });
                    const tip = try sink.allocPrint(gpa, "Remove or merge the duplicate `{s}:` key so each property is defined once per scope.", .{key});
                    try sink.emit(gpa, source, byte_s, @intCast(lexer.tokenEnd(source, tag, byte_s)), "E_DUPLICATE_PROP", "duplicate property key in same scope", ce, tip, null);
                } else try seen.append(gpa, key);
                i = advancePropValue(source, tokens, after_col, end);
                continue;
            }
        }
        i += 1;
    }
}

fn checkRouteOrder(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start_tok: u32, name_tok: u32, end_tok: usize, seen: *std.ArrayList(SeenRoute), sink: DiagSink) !void {
    const pt = findRoutePathTok(source, tokens, start_tok, name_tok, end_tok) orelse return;
    const raw = scan.unquote(lexer.sliceOf(source, tokens, pt));
    const norm = trimTrailingSlash(raw);
    const cur_wc = wildcardPrefix(norm);
    const byte_s = tokens.items(.start)[pt];
    const byte_e: u32 = @intCast(lexer.tokenEnd(source, .string, byte_s));

    for (seen.items) |prev| if (std.mem.eql(u8, prev.norm_path, norm)) {
        const ce = try sink.allocPrint(gpa, "route path '{s}' is already declared as '{s}'", .{ raw, prev.raw_path });
        try sink.emit(gpa, source, byte_s, byte_e, "E_DUPLICATE_ROUTE", "duplicate route path declaration", ce, "Remove the duplicate route or assign a distinct path.", null);
        return;
    };
    for (seen.items) |prev| {
        const pfx = prev.wc_prefix orelse continue;
        const shadowed = if (cur_wc) |c_pfx| (pfx.len < c_pfx.len and std.mem.startsWith(u8, c_pfx, pfx)) else std.mem.startsWith(u8, norm, pfx);
        if (shadowed) {
            const ce = try sink.allocPrint(gpa, "route '{s}' is shadowed by earlier wildcard route '{s}'", .{ raw, prev.raw_path });
            const tip = try sink.allocPrint(gpa, "Declare concrete route `{s}` before catch-all wildcard `{s}`.", .{ raw, prev.raw_path });
            try sink.emit(gpa, source, byte_s, byte_e, "E_SHADOWED_ROUTE", "route is unreachable because an earlier wildcard shadows it", ce, tip, null);
            break;
        }
    }
    try seen.append(gpa, .{ .norm_path = norm, .raw_path = raw, .wc_prefix = cur_wc });
}

fn checkConditions(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize, start: usize, end: usize, sink: DiagSink) !void {
    const tokens = &unit.tokens;
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] != .kw_if and tags[i] != .kw_when) continue;
        const is_when = tags[i] == .kw_when;
        var cs = scan.skipComments(tags, i + 1, end);
        var ce = cs;
        var pdepth: usize = 0;
        while (ce < end) : (ce += 1) {
            if (tags[ce] == .l_paren) { pdepth += 1; continue; }
            if (tags[ce] == .r_paren) { if (pdepth > 0) pdepth -= 1; continue; }
            if (pdepth == 0) {
                if (tags[ce] == .l_brace or tags[ce] == .r_brace) break;
                if (is_when and ce > cs and lexer.hasNewlineBetween(source, tokens, ce - 1, ce) and tags[ce] != .kw_and and tags[ce] != .kw_or and tags[ce - 1] != .kw_and and tags[ce - 1] != .kw_or) break;
            }
        }
        while (cs < ce and tags[cs] == .l_paren) {
            const last = scan.prevNonComment(tags, ce, cs) orelse break;
            if (tags[last] == .r_paren and scan.findMatchingParen(tags, cs, ce) == last) { cs = scan.skipComments(tags, cs + 1, last); ce = last; } else break;
        }
        if (cs >= ce) continue;

        if ((tags[cs] == .kw_true or tags[cs] == .kw_false) and scan.skipComments(tags, cs + 1, ce) >= ce) {
            const ce_msg = try sink.allocPrint(gpa, "condition is always {s}", .{lexer.sliceOf(source, tokens, cs)});
            try sink.emit(gpa, source, starts[i], @intCast(lexer.tokenEnd(source, tags[cs], starts[cs])), "E_CONSTANT_CONDITION", "constant boolean condition in branch", ce_msg, "Replace the constant condition with a dynamic check or remove the dead branch.", null);
            continue;
        }
        for (cs..ce) |k| {
            if (!isCompareOp(tags[k])) continue;
            const lhs = scan.prevNonComment(tags, k, cs) orelse continue;
            const rhs = scan.skipComments(tags, k + 1, ce);
            if (rhs >= ce or tags[lhs] != .ident or tags[rhs] != .ident) continue;
            if (scan.prevNonComment(tags, lhs, cs)) |p| if (tags[p] == .dot or tags[p] == .r_bracket) continue;
            const after_r = scan.skipComments(tags, rhs + 1, ce);
            if (after_r < ce and (tags[after_r] == .dot or tags[after_r] == .l_paren or tags[after_r] == .l_bracket)) continue;
            const lname = lexer.sliceOf(source, tokens, lhs);
            if (!std.mem.eql(u8, lname, lexer.sliceOf(source, tokens, rhs))) continue;
            if (tags[k] == .bang_eq and float_ty.isKnownFloatIdent(source, unit, decl_idx, lhs, lname)) continue;
            const ce_msg = try sink.allocPrint(gpa, "self-comparison '{s} {s} {s}' compares an identifier to itself", .{ lname, lexer.sliceOf(source, tokens, k), lname });
            const tip = try sink.allocPrint(gpa, "Compare `{s}` against a different value or remove the tautological check.", .{lname});
            try sink.emit(gpa, source, starts[lhs], @intCast(lexer.tokenEnd(source, .ident, starts[rhs])), "E_SELF_COMPARE", "comparing an identifier against itself", ce_msg, tip, null);
        }
    }
}

fn checkStyleLints(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, style_name: []const u8, start: usize, end: usize, sink: DiagSink) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    const mobile_guarded = styleHasMobileGuard(source, tokens, start, end);

    var i = start;
    while (i < end) {
        if (tags[i] == .comment or !scan.isWordTag(tags[i])) { i += 1; continue; }
        const col = scan.skipComments(tags, i + 1, end);
        if (col >= end or tags[col] != .colon) { i += 1; continue; }
        const vs = scan.skipComments(tags, col + 1, end);
        if (vs < end and tags[vs] == .l_brace) { i = vs + 1; continue; }
        const ve = advancePropValue(source, tokens, vs, end);
        const prop = lexer.sliceOf(source, tokens, i);

        if (!mobile_guarded and (std.mem.eql(u8, prop, "w") or std.mem.eql(u8, prop, "min_w")) and vs < ve and tags[vs] == .number) {
            const raw_val = lexer.sliceOf(source, tokens, vs);
            if (parsePxLiteral(raw_val)) |px| if (px > MOBILE_WIDTH_LIMIT_PX) {
                const ce = try sink.allocPrint(gpa, "fixed '{s}: {s}' in style '{s}' exceeds 340px mobile viewport without responsive clamp", .{ prop, raw_val, style_name });
                try sink.emit(gpa, source, starts[i], @intCast(lexer.tokenEnd(source, .number, starts[vs])), "E_FIXED_MOBILE_WIDTH", "fixed width > 340px causes horizontal overflow on 375px mobile viewports", ce, "Add `max_w: \"100%\"` (or `max_w: 100vw`), use fluid sizing, or add an `at (min_w >= 768px)` override.", null);
            };
        }
        if (isColorLintProp(prop)) {
            var j = vs;
            while (j < ve) {
                if (tags[j] == .ident) {
                    const w = lexer.sliceOf(source, tokens, j);
                    const lp = scan.skipComments(tags, j + 1, ve);
                    if (lp < ve and tags[lp] == .l_paren) {
                        const rp = scan.findMatchingParen(tags, lp, ve) orelse (ve - 1);
                        if (std.mem.eql(u8, w, "raw") or std.mem.eql(u8, w, "shadow")) { j = rp + 1; continue; }
                        if (isColorFunc(w)) {
                            if (!(std.mem.eql(u8, w, "rgba") and isTransparentRgba(source, tokens, lp + 1, rp))) {
                                const ce = try sink.allocPrint(gpa, "hardcoded {s}(...) color on '{s}:' in style '{s}'", .{ w, prop, style_name });
                                try sink.emit(gpa, source, starts[j], @intCast(@min(@as(usize, starts[rp]) + 1, source.len)), "E_HARDCODED_COLOR", "hardcoded color literal in style declaration", ce, "Reference a WCAG-checked `Theme.token` value instead of a raw color literal.", null);
                            }
                            j = rp + 1;
                            continue;
                        }
                    }
                } else if (tags[j] == .hex_color) {
                    const bs = starts[j];
                    if (!hasDiagAt(sink.list.items, "E_RAW_STYLE_TOKEN", bs)) {
                        const ce = try sink.allocPrint(gpa, "hardcoded hex color '{s}' on '{s}:' in style '{s}'", .{ lexer.sliceOf(source, tokens, j), prop, style_name });
                        try sink.emit(gpa, source, bs, @intCast(lexer.tokenEnd(source, .hex_color, bs)), "E_HARDCODED_COLOR", "hardcoded color literal in style declaration", ce, "Reference a WCAG-checked `Theme.token` value instead of a raw hex color.", null);
                    }
                }
                j += 1;
            }
        }
        i = ve;
    }
}

fn checkMaxNesting(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, kind: DeclKind, dname: []const u8, start: usize, end: usize, sink: DiagSink) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var depth: usize, var max_depth: usize, var exceed_tok: ?usize = .{ 0, 0, null };
    for (start..end) |i| {
        if (tags[i] == .l_brace) {
            depth += 1;
            if (depth > max_depth) max_depth = depth;
            if (depth > MAX_NESTING_DEPTH and exceed_tok == null) exceed_tok = i;
        } else if (tags[i] == .r_brace and depth > 0) depth -= 1;
    }
    if (exceed_tok) |etok| {
        const bs, const klabel = .{ starts[etok], declKindLabel(kind) };
        const ce = try sink.allocPrint(gpa, "{s} '{s}' reaches brace nesting depth {d} (max {d})", .{ klabel, dname, max_depth, MAX_NESTING_DEPTH });
        const tip = try sink.allocPrint(gpa, "Extract deeply nested blocks in `{s} {s}` into helper views or actions (depth <= {d}).", .{ klabel, dname, MAX_NESTING_DEPTH });
        try sink.emit(gpa, source, bs, @intCast(@min(@as(usize, bs) + 1, source.len)), "E_MAX_NESTING", "block nesting depth exceeds limit (10)", ce, tip, null);
    }
}

fn styleHasMobileGuard(source: []const u8, tokens: *const TokenList, start: usize, end: usize) bool {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    for (start..end) |i| {
        if (tags[i] == .kw_at or tags[i] == .kw_container or isMediaAnno(source, tokens, i)) return true;
        if (!scan.isWordTag(tags[i]) or !std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "max_w")) continue;
        const col = scan.skipComments(tags, i + 1, end);
        if (col >= end or tags[col] != .colon) continue;
        const vs = scan.skipComments(tags, col + 1, end);
        const ve = advancePropValue(source, tokens, vs, end);
        if (vs >= ve) continue;
        const last = scan.prevNonComment(tags, ve, vs) orelse vs;
        const span_end = lexer.tokenEnd(source, tags[last], starts[last]);
        if (starts[vs] <= span_end and span_end <= source.len and std.mem.indexOfScalar(u8, source[starts[vs]..span_end], '%') != null) return true;
        const raw = lexer.sliceOf(source, tokens, vs);
        if (tags[vs] == .ident and std.mem.eql(u8, raw, "Full")) return true;
        if (tags[vs] == .number and (std.mem.endsWith(u8, raw, "vw") or std.mem.endsWith(u8, raw, "pct") or std.mem.endsWith(u8, raw, "cqw") or (parsePxLiteral(raw) orelse 9999.0) <= MOBILE_WIDTH_LIMIT_PX)) return true;
    }
    return false;
}

fn advancePropValue(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) usize {
    const tags = tokens.items(.tag);
    var pdepth: usize, var kdepth: usize, var bdepth: usize = .{ 0, 0, 0 };
    for (start..limit) |i| {
        switch (tags[i]) {
            .l_paren => { pdepth += 1; continue; }, .r_paren => { if (pdepth > 0) pdepth -= 1; continue; },
            .l_bracket => { kdepth += 1; continue; }, .r_bracket => { if (kdepth > 0) kdepth -= 1; continue; },
            .l_brace => { bdepth += 1; continue; }, .r_brace => { if (bdepth > 0) bdepth -= 1; continue; },
            else => {},
        }
        if (pdepth != 0 or kdepth != 0 or bdepth != 0) continue;
        if (tags[i] == .comma) return i + 1;
        if (i > start and lexer.hasNewlineBetween(source, tokens, i - 1, i)) return i;
        if (i > start) {
            if (tags[i] == .kw_match or tags[i] == .kw_at or tags[i] == .kw_container or tags[i] == .kw_dark or isMediaAnno(source, tokens, i)) return i;
            if (scan.isWordTag(tags[i])) { const nxt = scan.skipComments(tags, i + 1, limit); if (nxt < limit and (tags[nxt] == .colon or tags[nxt] == .l_brace)) return i; }
        }
    }
    return limit;
}

fn findBlockOpen(tags: []const Tag, start: usize, limit: usize) ?usize {
    var pdepth: usize = 0;
    for (start..limit) |i| if (tags[i] == .l_paren) { pdepth += 1; } else if (tags[i] == .r_paren and pdepth > 0) { pdepth -= 1; } else if (tags[i] == .l_brace and pdepth == 0) return i;
    return null;
}

fn findRoutePathTok(source: []const u8, tokens: *const TokenList, start_tok: u32, name_tok: u32, end_tok: usize) ?usize {
    const tags = tokens.items(.tag);
    if (name_tok < end_tok and tags[name_tok] == .string) return name_tok;
    for (@min(name_tok + 1, end_tok)..end_tok) |i| if (tags[i] == .string) return i else if (tags[i] == .l_brace) break;
    for (@min(start_tok, end_tok)..end_tok) |j| if (tags[j] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, j), "path")) {
        const c = scan.skipComments(tags, j + 1, end_tok);
        const v = if (c < end_tok and tags[c] == .colon) scan.skipComments(tags, c + 1, end_tok) else c;
        if (v < end_tok and tags[v] == .string) return v;
    };
    return null;
}

fn isTransparentRgba(source: []const u8, tokens: *const TokenList, start: usize, end: usize) bool {
    const tags = tokens.items(.tag);
    var commas: usize = 0;
    for (start..end) |i| {
        if (tags[i] == .comma) commas += 1;
        if ((tags[i] == .comma and commas == 3) or tags[i] == .slash) {
            const a = scan.skipComments(tags, i + 1, end);
            if (a < end and tags[a] == .number) return (std.fmt.parseFloat(f64, lexer.sliceOf(source, tokens, a)) catch 1.0) == 0.0;
        }
    }
    return false;
}

fn trimTrailingSlash(p: []const u8) []const u8 { var out = p; while (out.len > 1 and out[out.len - 1] == '/') out = out[0 .. out.len - 1]; return out; }
fn wildcardPrefix(p: []const u8) ?[]const u8 { if (std.mem.indexOf(u8, p, "/*")) |idx| return p[0 .. idx + 1]; return if (std.mem.startsWith(u8, p, "*")) "" else null; }
fn parsePxLiteral(raw: []const u8) ?f64 { return if (raw.len > 2 and std.mem.endsWith(u8, raw, "px")) std.fmt.parseFloat(f64, raw[0 .. raw.len - 2]) catch null else null; }
fn isMediaAnno(source: []const u8, tokens: *const TokenList, i: usize) bool { return tokens.items(.tag)[i] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "@media"); }
fn hasDiagAt(list: []const syntax.ast.Diagnostic, code: []const u8, bs: u32) bool { for (list) |d| if (d.byte_start == bs and std.mem.eql(u8, d.code, code)) return true; return false; }
fn containsStr(list: []const []const u8, needle: []const u8) bool { for (list) |s| if (std.mem.eql(u8, s, needle)) return true; return false; }
fn isStyleSubScopeTag(t: Tag) bool { return t == .kw_hover or t == .kw_focus_visible or t == .kw_active or t == .kw_disabled or t == .kw_checked or t == .kw_selected or t == .kw_open or t == .kw_group_hover or t == .kw_dark; }
fn isCompareOp(t: Tag) bool { return t == .eq_eq or t == .bang_eq or t == .lt or t == .gt or t == .lt_eq or t == .gt_eq; }
fn isColorLintProp(p: []const u8) bool { return std.mem.eql(u8, p, "bg") or std.mem.eql(u8, p, "fg") or std.mem.eql(u8, p, "color") or std.mem.eql(u8, p, "border"); }
fn isColorFunc(w: []const u8) bool { return std.mem.eql(u8, w, "rgb") or std.mem.eql(u8, w, "rgba") or std.mem.eql(u8, w, "hsl") or std.mem.eql(u8, w, "hsla"); }
fn declKindLabel(k: DeclKind) []const u8 { return switch (k) { .action => "action", .style => "style", .view => "view", .theme => "theme", .route => "route", else => "block" }; }

test "lint_agent: all 7 oxlint-grade rules (positive + negative) and strict_lint toggle" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");
    const H = "view H() { @dom Stack(role: Main) { Text(label: \"A\", value: 1) } }\n";

    for ([_]struct { src: []const u8, code: []const u8 }{
        .{ .src = "action stub() {}", .code = "E_EMPTY_BLOCK" }, .{ .src = "style EmptyS { // comment only\n}", .code = "E_EMPTY_BLOCK" },
        .{ .src = "view EmptyV() {}", .code = "E_EMPTY_BLOCK" }, .{ .src = "theme EmptyT {}", .code = "E_EMPTY_BLOCK" },
        .{ .src = "theme T { bg: #ffffff\n bg: #fafafa }", .code = "E_DUPLICATE_PROP" },
        .{ .src = "theme T { bg: #ffffff\n dark { bg: #09090b\n bg: #111114 } }", .code = "E_DUPLICATE_PROP" },
        .{ .src = "style S { gap: 8px\n gap: 12px }", .code = "E_DUPLICATE_PROP" },
        .{ .src = "style S { gap: 8px\n hover { opacity: 0.8\n opacity: 0.9 } }", .code = "E_DUPLICATE_PROP" },
        .{ .src = "enum K { A }\nstyle S(k: K) { match k { K.A => { gap: 4px\n gap: 8px } } }", .code = "E_DUPLICATE_PROP" },
        .{ .src = H ++ "route \"/a\" { view: H\n view: H }", .code = "E_DUPLICATE_PROP" },
        .{ .src = H ++ "route \"/docs\" { view: H }\nroute \"/docs\" { view: H }", .code = "E_DUPLICATE_ROUTE" },
        .{ .src = H ++ "route \"/*\" { view: H }\nroute \"/about\" { view: H }", .code = "E_SHADOWED_ROUTE" },
        .{ .src = H ++ "route \"/docs/*rest\" { view: H }\nroute \"/docs/api\" { view: H }", .code = "E_SHADOWED_ROUTE" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S) { if true { s.x = 1 } }", .code = "E_CONSTANT_CONDITION" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S) { if (false) { s.x = 1 } }", .code = "E_CONSTANT_CONDITION" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S) { when true { s.x = 1 } }", .code = "E_CONSTANT_CONDITION" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S, n: u32) { if n == n { s.x = 1 } }", .code = "E_SELF_COMPARE" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S, n: u32) { if n != n { s.x = 1 } }", .code = "E_SELF_COMPARE" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S, n: u32) { if n < n { s.x = 1 } }", .code = "E_SELF_COMPARE" },
        .{ .src = "hull S { x: u32 }\naction a(s: mut S, n: u32) { when n > n { s.x = 1 } }", .code = "E_SELF_COMPARE" },
        .{ .src = "hull S { x: f32 }\naction a(s: mut S, x: u32) { if x != x { s.x = 0.0 } }", .code = "E_SELF_COMPARE" },
        .{ .src = "hull S { x: f32 }\naction a(s: mut S, x: f32) { if x == x { s.x = 0.0 } }", .code = "E_SELF_COMPARE" },
        .{ .src = "style Wide { w: 480px }", .code = "E_FIXED_MOBILE_WIDTH" }, .{ .src = "style WideMin { min_w: 720px }", .code = "E_FIXED_MOBILE_WIDTH" },
        .{ .src = "style RawHex { bg: #ff0000 }", .code = "E_HARDCODED_COLOR" }, .{ .src = "style RawRgb { fg: rgb(12, 34, 56) }", .code = "E_HARDCODED_COLOR" },
        .{ .src = "style RawRgba { color: rgba(0, 0, 0, 0.5) }", .code = "E_HARDCODED_COLOR" }, .{ .src = "style RawHsl { border: 1px Solid hsl(210, 50, 40) }", .code = "E_HARDCODED_COLOR" },
        .{ .src = "view God() { @dom Stack(role: Main) { Stack { Stack { Stack { Stack { Stack { Stack { Stack { Stack { Stack { Stack { Text(label: \"D\", value: 1) } } } } } } } } } } } }", .code = "E_MAX_NESTING" },
        .{ .src = "hull S { x: u32 }\naction deep(s: mut S, n: u32) { if n > 0 { if n > 1 { if n > 2 { if n > 3 { if n > 4 { if n > 5 { if n > 6 { if n > 7 { if n > 8 { if n > 9 { if n > 10 { s.x = 1 } } } } } } } } } } } }", .code = "E_MAX_NESTING" },
    }) |c| {
        var u = try syntax.parseUnit(gpa, c.src); defer u.deinit(gpa);
        var r = try root.verify(gpa, c.src, &u); defer r.deinit(gpa);
        try std.testing.expect(r.hasCode(c.code));
        var r_off = try root.verifyWithOptions(gpa, c.src, &u, .{ .strict_lint = false }); defer r_off.deinit(gpa);
        try std.testing.expect(!r_off.hasCode(c.code));
    }

    const clean = [_][]const u8{
        "theme T { bg: #ffffff, fg: #09090b, border: #e4e4e7, dark { bg: #09090b, fg: #fafafa } }\nstyle S uses T { bg: T.bg, fg: T.fg, border: 1px Solid T.border, shadow: shadow(0px, 1px, 2px, 0px, rgba(0, 0, 0, 0.1))\n hover { bg: T.fg }\n at (min_w >= 768px) { bg: T.bg } }",
        "style Clear { bg: rgba(0, 0, 0, 0), border: 1px Solid raw(#18181b) }",
        H ++ "route \"/about\" { view: H }\nroute \"/docs/*\" { view: H }\nroute \"/pricing\" { view: H }\nroute \"/*\" { view: H }",
        "hull S { n: u32 }\naction a(s: mut S, n: u32) { if s.n == n { s.n += 1 } }",
        "hull S { vel: [4]f32\n err: u32 }\naction check_nan(s: mut S, a: f32, b: f64) { let c: f32 = a\n let d = s.vel[0]\n if a != a { s.err = 1 }\n if b != b { s.err = 2 }\n if c != c { s.err = 3 }\n if d != d { s.err = 4 } }",
        "hull FloatCol { x: f32\n when x != x { x = 0.0 } }",
        "style SafePct { w: 480px\n max_w: \"100%\" }\nstyle SafeVw { min_w: 480px\n max_w: 100vw }\nstyle SafeMedia { w: 480px\n at (min_w >= 768px) { w: 640px } }\nstyle SafeSmall { w: 340px\n min_w: 320px }",
        "view Ok10() { @dom Stack(role: Main) { Stack { Stack { Stack { Stack { Stack { Stack { Stack { Stack { Stack { Text(label: \"Ok\", value: 1) } } } } } } } } } } }",
    };
    for (clean) |src| {
        var u = try syntax.parseUnit(gpa, src); defer u.deinit(gpa);
        var r = try root.verify(gpa, src, &u); defer r.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), r.diagnostics.items.len);
    }
}
