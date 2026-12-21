//! CSS State Selectors, `@container` / `@media` Query Condition Lowering,
//! and Structured Style Property Formatters (`emit_css_state.zig`).
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, `emit_util`, and `emit_css_tokens`.

const std = @import("std");
const syntax = @import("hull_syntax");
const u = @import("emit_util.zig");
const tok = @import("emit_css_tokens.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const StateKind = tok.StateKind;

pub fn emitRuleWithWrapper(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    state: StateKind,
    wrapper: []const u8,
    cls: []const u8,
    decl: []const u8,
) !void {
    if (wrapper.len > 0) {
        try out.appendSlice(gpa, wrapper);
        try out.append(gpa, '{');
    }
    switch (state) {
        .none => try out.appendSlice(gpa, cls),
        .hover => try u.appendFmt(gpa, out, "{s}:hover", .{cls}),
        .focus_visible => try u.appendFmt(gpa, out, "{s}:focus-visible", .{cls}),
        .disabled => try u.appendFmt(gpa, out, "{s}:disabled,{s}[aria-disabled=\"true\"]", .{ cls, cls }),
        .active => try u.appendFmt(gpa, out, "{s}:active", .{cls}),
        .checked => try u.appendFmt(gpa, out, "{s}:checked,{s}[aria-checked=\"true\"]", .{ cls, cls }),
        .selected => try u.appendFmt(gpa, out, "{s}[aria-selected=\"true\"],{s}.b-sel", .{ cls, cls }),
        .open => try u.appendFmt(gpa, out, "{s}[open],{s}:popover-open", .{ cls, cls }),
        .dark => try u.appendFmt(gpa, out, "[data-theme=\"dark\"] {s}", .{cls}),
        .group_hover => try u.appendFmt(gpa, out, ".b-grp:hover {s}", .{cls}),
        .current => try u.appendFmt(gpa, out, "{s}[aria-current=\"page\"]", .{cls}),
    }
    try u.appendFmt(gpa, out, "{{{s}}}", .{decl});
    if (wrapper.len > 0) try out.append(gpa, '}');
    try out.append(gpa, '\n');
}

pub const ParsedQueryBlock = struct {
    wrapper: []u8,
    body_start: usize,
    body_end: usize,
};

fn isQueryFeatureWord(w: []const u8) bool {
    return std.mem.eql(u8, w, "min_w") or std.mem.eql(u8, w, "max_w") or
        std.mem.eql(u8, w, "min_h") or std.mem.eql(u8, w, "max_h") or
        std.mem.eql(u8, w, "w") or std.mem.eql(u8, w, "h");
}

fn mapQueryFeature(name: []const u8, op: ?Tag) []const u8 {
    if (std.mem.eql(u8, name, "min_w")) return "min-width";
    if (std.mem.eql(u8, name, "max_w")) return "max-width";
    if (std.mem.eql(u8, name, "min_h")) return "min-height";
    if (std.mem.eql(u8, name, "max_h")) return "max-height";
    if (std.mem.eql(u8, name, "w")) {
        if (op) |o| {
            if (o == .gt_eq or o == .gt) return "min-width";
            if (o == .lt_eq or o == .lt) return "max-width";
        }
        return "width";
    }
    if (std.mem.eql(u8, name, "h")) {
        if (op) |o| {
            if (o == .gt_eq or o == .gt) return "min-height";
            if (o == .lt_eq or o == .lt) return "max-height";
        }
        return "height";
    }
    return name;
}

fn appendConditionClause(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
) !void {
    const tags = tokens.items(.tag);
    const i = u.skipComments(tags, start, end);
    if (i >= end) return;

    // Form: `min_w(480px)` or `max_w(640px)`
    if (tags[i] == .ident) {
        const w = lexer.sliceOf(source, tokens, i);
        const nxt = u.skipComments(tags, i + 1, end);
        if (nxt < end and tags[nxt] == .l_paren) {
            const rp = u.findMatchingParen(tags, nxt, end) orelse end;
            const vs = u.skipComments(tags, nxt + 1, rp);
            if (vs < rp) {
                try u.appendFmt(gpa, out, "({s}:{s})", .{ mapQueryFeature(w, null), lexer.sliceOf(source, tokens, vs) });
                return;
            }
        }
        // Form: `min_w >= 480px`, `max_w <= 640px`, `min_w: 480px`, `w >= 480px`
        if (nxt < end and (tags[nxt] == .gt_eq or tags[nxt] == .lt_eq or tags[nxt] == .gt or tags[nxt] == .lt or tags[nxt] == .colon)) {
            const val_i = u.skipComments(tags, nxt + 1, end);
            if (val_i < end) {
                try u.appendFmt(gpa, out, "({s}:{s})", .{ mapQueryFeature(w, tags[nxt]), lexer.sliceOf(source, tokens, val_i) });
                return;
            }
        }
    }

    // Fallback: emit raw condition tokens inside parens
    try out.append(gpa, '(');
    const expr = try formatCssExpr(gpa, source, tokens, i, end);
    defer gpa.free(expr);
    try out.appendSlice(gpa, expr);
    try out.append(gpa, ')');
}

/// Parses `container [name] (min_w >= 480px) { ... }`, `container min_w(480px) { ... }`,
/// or `at (min_w >= 768px) { ... }` / `at min_w(768px) { ... }`.
pub fn parseQueryBlock(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    kw_idx: usize,
    limit: usize,
    at_rule: []const u8,
) !?ParsedQueryBlock {
    const tags = tokens.items(.tag);
    var cur = u.skipComments(tags, kw_idx + 1, limit);
    if (cur >= limit or tags[cur] == .colon) return null;

    // Locate the opening `{` of the query body
    var brace = cur;
    var pdepth: usize = 0;
    while (brace < limit) : (brace += 1) {
        if (tags[brace] == .l_paren) pdepth += 1 else if (tags[brace] == .r_paren) {
            if (pdepth > 0) pdepth -= 1;
        } else if (tags[brace] == .l_brace and pdepth == 0) break;
    }
    if (brace >= limit or tags[brace] != .l_brace) return null;
    const close = u.findMatchingBrace(tags, brace, limit) orelse return null;

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.appendSlice(gpa, at_rule);

    // Optional container name before condition (e.g. `container card (min_w >= 480px)`)
    if (cur < brace and tags[cur] == .ident) {
        const w = lexer.sliceOf(source, tokens, cur);
        const nxt = u.skipComments(tags, cur + 1, brace);
        if (!isQueryFeatureWord(w) and nxt < brace and (tags[nxt] == .l_paren or tags[nxt] == .ident)) {
            try out.append(gpa, ' ');
            try out.appendSlice(gpa, w);
            cur = nxt;
        }
    }

    // Strip outer `(...)` if entire condition is wrapped in one paren pair
    var cond_start = cur;
    var cond_end = brace;
    if (cond_start < cond_end and tags[cond_start] == .l_paren) {
        if (u.findMatchingParen(tags, cond_start, cond_end)) |rp| {
            if (u.skipComments(tags, rp + 1, cond_end) >= cond_end) {
                cond_start += 1;
                cond_end = rp;
            }
        }
    }

    // Split top-level clauses on `and` / `or`
    var seg_start = cond_start;
    var i = cond_start;
    var d: usize = 0;
    var first = true;
    while (i <= cond_end) : (i += 1) {
        const at_end = i == cond_end;
        const is_conj = !at_end and d == 0 and (tags[i] == .kw_and or tags[i] == .kw_or);
        if (!at_end) {
            if (tags[i] == .l_paren) d += 1 else if (tags[i] == .r_paren and d > 0) d -= 1;
        }
        if (at_end or is_conj) {
            const s0 = u.skipComments(tags, seg_start, i);
            if (s0 < i) {
                if (first) try out.append(gpa, ' ');
                first = false;
                try appendConditionClause(gpa, &out, source, tokens, s0, i);
            }
            if (is_conj) {
                try out.appendSlice(gpa, if (tags[i] == .kw_and) " and " else " or ");
                seg_start = i + 1;
            }
        }
    }

    return .{
        .wrapper = try out.toOwnedSlice(gpa),
        .body_start = brace + 1,
        .body_end = close,
    };
}

fn isPureUnsignedInt(raw: []const u8) bool {
    if (raw.len == 0) return false;
    for (raw) |c| if (c < '0' or c > '9') return false;
    return true;
}

/// General-purpose CSS expression formatter preserving functions (`translateY(-2px)`),
/// hyphenated CSS identifiers (`linear-gradient`, `auto-fill`), theme refs (`Ui.bg`), and strings.
pub fn formatCssExpr(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
) ![]u8 {
    const tags = tokens.items(.tag);
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    var i = start;
    var no_space_next = true;
    while (i < end) {
        if (tags[i] == .comment) {
            i += 1;
            continue;
        }
        const t = tags[i];
        if (t == .l_paren) {
            try out.append(gpa, '(');
            no_space_next = true;
            i += 1;
            continue;
        }
        if (t == .r_paren) {
            try out.append(gpa, ')');
            no_space_next = false;
            i += 1;
            continue;
        }
        if (t == .comma) {
            try out.append(gpa, ',');
            no_space_next = true;
            i += 1;
            continue;
        }
        if (t == .minus) {
            // Hyphenated identifier (e.g. `linear-gradient`, `auto-fill`)
            if (out.items.len > 0 and i > start and tags[i - 1] == .ident and i + 1 < end and tags[i + 1] == .ident) {
                try out.append(gpa, '-');
                no_space_next = true;
                i += 1;
                continue;
            }
            // Unary negative value (e.g. `-2px`, `-50%`)
            if (i + 1 < end and tags[i + 1] == .number) {
                if (!no_space_next and out.items.len > 0) try out.append(gpa, ' ');
                try out.append(gpa, '-');
                no_space_next = true;
                i += 1;
                continue;
            }
        }
        if (t == .ident and i + 2 < end and tags[i + 1] == .dot and tags[i + 2] == .ident) {
            if (!no_space_next and out.items.len > 0) try out.append(gpa, ' ');
            const vref = try u.toCssVarRef(gpa, lexer.sliceOf(source, tokens, i + 2));
            defer gpa.free(vref);
            try out.appendSlice(gpa, vref);
            no_space_next = false;
            i += 3;
            continue;
        }
        if (!no_space_next and out.items.len > 0) try out.append(gpa, ' ');
        if (t == .string) {
            try out.appendSlice(gpa, u.unquote(lexer.sliceOf(source, tokens, i)));
        } else {
            const mapped = try tok.mapStyleKeywordOrRaw(gpa, lexer.sliceOf(source, tokens, i));
            defer gpa.free(mapped);
            try out.appendSlice(gpa, mapped);
        }
        no_space_next = false;
        i += 1;
    }
    return out.toOwnedSlice(gpa);
}

/// Formats structured or shorthand style properties into exact CSS `prop:val` declarations.
/// Returns `null` if `prop` is a standard property handled by `emit_css_tokens`.
pub fn formatSpecialPropDecl(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    prop: []const u8,
    vs: usize,
    ve: usize,
) !?[]u8 {
    const tags = tokens.items(.tag);
    const t0 = u.skipComments(tags, vs, ve);
    if (t0 >= ve) return null;

    if (std.mem.eql(u8, prop, "ring") or std.mem.eql(u8, prop, "ring_offset")) {
        var parts: std.ArrayList([]u8) = .empty;
        defer {
            for (parts.items) |p| gpa.free(p);
            parts.deinit(gpa);
        }
        try tok.collectStyleAtoms(gpa, source, tokens, vs, ve, &parts);
        const w = if (parts.items.len >= 1) parts.items[0] else "2px";
        const c = if (parts.items.len >= 2) parts.items[1] else (if (prop.len == 4) "var(--ring)" else "var(--bg)");
        return if (prop.len == 4)
            try std.fmt.allocPrint(gpa, "box-shadow:0 0 0 var(--b-ring-off,0px) var(--b-ring-off-c,transparent),0 0 0 calc({s} + var(--b-ring-off,0px)) color-mix(in srgb,{s} 32%,transparent),inset 0 0 0 1px {s}", .{ w, c, c })
        else
            try std.fmt.allocPrint(gpa, "--b-ring-off:{s};--b-ring-off-c:{s}", .{ w, c });
    }

    if (std.mem.eql(u8, prop, "transition")) {
        const decl = try tok.formatTransitionDecl(gpa, source, tokens, vs, ve);
        if (decl.len == 0) {
            gpa.free(decl);
            return null;
        }
        return decl;
    }

    if (std.mem.eql(u8, prop, "grid_cols") or std.mem.eql(u8, prop, "grid_rows")) {
        const css_p: []const u8 = if (prop[5] == 'c') "grid-template-columns" else "grid-template-rows";
        const raw0 = lexer.sliceOf(source, tokens, t0);
        const next_i = u.skipComments(tags, t0 + 1, ve);
        if (next_i >= ve and tags[t0] == .number and isPureUnsignedInt(raw0)) {
            return try std.fmt.allocPrint(gpa, "{s}:repeat({s},minmax(0,1fr))", .{ css_p, raw0 });
        }
        if (next_i >= ve and tags[t0] == .string) {
            return try std.fmt.allocPrint(gpa, "{s}:{s}", .{ css_p, u.unquote(raw0) });
        }
        const expr = try formatCssExpr(gpa, source, tokens, t0, ve);
        defer gpa.free(expr);
        return try std.fmt.allocPrint(gpa, "{s}:{s}", .{ css_p, expr });
    }

    if (std.mem.eql(u8, prop, "col_span") or std.mem.eql(u8, prop, "row_span")) {
        const css_p: []const u8 = if (prop[0] == 'c') "grid-column" else "grid-row";
        const raw0 = lexer.sliceOf(source, tokens, t0);
        const next_i = u.skipComments(tags, t0 + 1, ve);
        if (next_i >= ve and tags[t0] == .number and isPureUnsignedInt(raw0)) {
            return try std.fmt.allocPrint(gpa, "{s}:span {s} / span {s}", .{ css_p, raw0, raw0 });
        }
        if (next_i >= ve and std.mem.eql(u8, raw0, "Full")) {
            return try std.fmt.allocPrint(gpa, "{s}:1 / -1", .{css_p});
        }
        const expr = try formatCssExpr(gpa, source, tokens, t0, ve);
        defer gpa.free(expr);
        return try std.fmt.allocPrint(gpa, "{s}:{s}", .{ css_p, expr });
    }

    if (std.mem.eql(u8, prop, "backdrop_blur")) {
        const raw0 = lexer.sliceOf(source, tokens, t0);
        if (std.mem.eql(u8, raw0, "None") or std.mem.eql(u8, raw0, "none")) {
            return try gpa.dupe(u8, "backdrop-filter:none;-webkit-backdrop-filter:none");
        }
        const expr = try formatCssExpr(gpa, source, tokens, t0, ve);
        defer gpa.free(expr);
        if (std.mem.startsWith(u8, expr, "blur(")) {
            return try std.fmt.allocPrint(gpa, "backdrop-filter:{s};-webkit-backdrop-filter:{s}", .{ expr, expr });
        }
        return try std.fmt.allocPrint(gpa, "backdrop-filter:blur({s});-webkit-backdrop-filter:blur({s})", .{ expr, expr });
    }

    if (std.mem.eql(u8, prop, "bg_gradient") or std.mem.eql(u8, prop, "gradient")) {
        const raw0 = lexer.sliceOf(source, tokens, t0);
        if (std.mem.eql(u8, raw0, "None") or std.mem.eql(u8, raw0, "none")) {
            return try gpa.dupe(u8, "background-image:none");
        }
        const nxt = u.skipComments(tags, t0 + 1, ve);
        if (tags[t0] == .ident and nxt < ve and tags[nxt] == .l_paren and
            (std.mem.eql(u8, raw0, "linear") or std.mem.eql(u8, raw0, "radial") or std.mem.eql(u8, raw0, "conic")))
        {
            const rest = try formatCssExpr(gpa, source, tokens, nxt, ve);
            defer gpa.free(rest);
            return try std.fmt.allocPrint(gpa, "background-image:{s}-gradient{s}", .{ raw0, rest });
        }
        const expr = try formatCssExpr(gpa, source, tokens, t0, ve);
        defer gpa.free(expr);
        return try std.fmt.allocPrint(gpa, "background-image:{s}", .{expr});
    }

    if (std.mem.eql(u8, prop, "transform")) {
        const expr = try formatCssExpr(gpa, source, tokens, t0, ve);
        defer gpa.free(expr);
        return try std.fmt.allocPrint(gpa, "transform:{s}", .{expr});
    }

    return null;
}

pub fn formatStyleDecl(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    prop: []const u8,
    vs: usize,
    ve: usize,
) !?[]u8 {
    if (vs >= ve) return null;
    if (try formatSpecialPropDecl(gpa, source, tokens, prop, vs, ve)) |decl| return decl;
    const css_prop = tok.mapStylePropName(prop) orelse return null;
    const val = if (tok.isMultiTokenStyleProp(prop))
        try tok.formatStyleValueList(gpa, source, tokens, vs, ve)
    else
        try tok.formatSingleStyleValue(gpa, source, tokens, prop, vs, ve);
    defer gpa.free(val);
    if (val.len == 0) return null;
    return try std.fmt.allocPrint(gpa, "{s}:{s}", .{ css_prop, val });
}

pub fn formatViewPropDecl(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    prop: []const u8,
    vs: usize,
    ve: usize,
) !?[]u8 {
    if (!tok.isViewStyleProp(prop)) return null;
    return formatStyleDecl(gpa, source, tokens, prop, vs, ve);
}
