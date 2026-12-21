//! View-level `preventer` checks:
//! - `@dom` `each` virtualization enforcement (`E_UNBOUNDED_DOM_FANOUT` with auto-fix)
//! - `Untrusted` taint non-interference into forbidden sinks (`html:` / `href:` / `src:` / `inner_html:` -> `E_TAINT_UNESCAPED`)
//! - Duplicate named prop detection inside view elements (`E_PROP_DUPLICATE`)

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const preventer = @import("preventer.zig");
const scan = @import("scan.zig");
const lexer = syntax.lexer;
const ast = syntax.ast;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;
const SlabLayout = layout.SlabLayout;
const Budget = preventer.Budget;
const ParamBinding = preventer.ParamBinding;

pub fn checkViews(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    slabs: []const SlabLayout,
    budget: Budget,
    sink: DiagSink,
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const start_toks = decls.items(.start_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);

    for (kinds, 0..) |k, di| {
        if (k != .view) continue;

        var params: std.ArrayList(ParamBinding) = .empty;
        defer params.deinit(gpa);
        try preventer.parseDeclParams(gpa, source, tokens, start_toks[di], body_starts[di], &params);

        var tainted_locals: std.ArrayList([]const u8) = .empty;
        defer tainted_locals.deinit(gpa);
        for (params.items) |p| {
            if (p.is_untrusted) try tainted_locals.append(gpa, p.param_name);
        }

        const b_start: usize = body_starts[di] + 1;
        const b_end: usize = if (end_toks[di] > 0) end_toks[di] - 1 else 0;

        // Track @dom scope brace depth (`dom_end_brace` holds the closing token index of the active @dom block).
        var dom_end_tok: usize = 0;

        var ti: usize = b_start;
        while (ti < b_end) : (ti += 1) {
            const tag = tags[ti];
            if (tag == .comment) continue;

            if (tag == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, ti), "@dom")) {
                // Find the `{` opening the @dom subtree and mark its balanced range.
                var scan_i = ti + 1;
                var pdepth: usize = 0;
                while (scan_i < b_end) : (scan_i += 1) {
                    if (tags[scan_i] == .l_paren) pdepth += 1 else if (tags[scan_i] == .r_paren and pdepth > 0) pdepth -= 1 else if (tags[scan_i] == .l_brace and pdepth == 0) {
                        if (scan.findMatchingBrace(tags, scan_i, b_end + 1)) |close_i| {
                            if (close_i > dom_end_tok) dom_end_tok = close_i;
                        }
                        break;
                    }
                }
                continue;
            }

            // Track local `let x = <expr>` taint propagation
            if (tag == .kw_let) {
                const name_i = scan.skipComments(tags, ti + 1, b_end);
                if (name_i < b_end and tags[name_i] == .ident) {
                    const local_name = lexer.sliceOf(source, tokens, name_i);
                    const eq_i = scan.skipComments(tags, name_i + 1, b_end);
                    if (eq_i < b_end and tags[eq_i] == .eq) {
                        const expr_end = findLineExprEnd(source, tokens, eq_i + 1, b_end);
                        if (exprIsTainted(source, tokens, eq_i + 1, expr_end, params.items, slabs, tainted_locals.items)) {
                            try tainted_locals.append(gpa, local_name);
                        }
                    }
                }
                continue;
            }

            // Check `each row in target [@window(...)] { ... }` inside @dom
            if (tag == .kw_each) {
                const in_dom = ti <= dom_end_tok;
                if (in_dom) {
                    try checkEachDomFanout(gpa, source, tokens, ti, b_end, params.items, slabs, budget, sink);
                }
                continue;
            }

            // Check element prop lists: `UpperIdent( prop: val, ... )`
            if (tag == .ident) {
                const elem_name = lexer.sliceOf(source, tokens, ti);
                if (elem_name.len > 0 and elem_name[0] >= 'A' and elem_name[0] <= 'Z') {
                    const lp = scan.skipComments(tags, ti + 1, b_end);
                    if (lp < b_end and tags[lp] == .l_paren) {
                        if (scan.findMatchingParen(tags, lp, b_end)) |rp| {
                            try checkElementProps(gpa, source, tokens, lp + 1, rp, params.items, slabs, tainted_locals.items, sink);
                        }
                    }
                }
            }
        }
    }
    _ = starts;
}

fn checkEachDomFanout(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    each_tok: usize,
    limit: usize,
    params: []const ParamBinding,
    slabs: []const SlabLayout,
    budget: Budget,
    sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const max_nodes = budget.max_dom_nodes orelse return;

    // Syntax: `each <item> in <base>[.<field>] [@window(...)] {`
    var i = scan.skipComments(tags, each_tok + 1, limit);
    if (i >= limit) return;
    i = scan.skipComments(tags, i + 1, limit); // skip item ident
    if (i >= limit or tags[i] != .kw_in) return;
    i = scan.skipComments(tags, i + 1, limit);
    if (i >= limit or tags[i] != .ident) return;

    const base_name = lexer.sliceOf(source, tokens, i);
    const target_slab = preventer.resolveSlabForIdent(base_name, params, slabs) orelse return;

    if (target_slab.capacity <= max_nodes) return;

    // Scan until `{` at paren depth 0 looking for `@window`
    var has_window = false;
    var brace_tok: ?usize = null;
    var pdepth: usize = 0;
    var scan_i = i + 1;
    while (scan_i < limit) : (scan_i += 1) {
        if (tags[scan_i] == .l_paren) {
            pdepth += 1;
        } else if (tags[scan_i] == .r_paren and pdepth > 0) {
            pdepth -= 1;
        } else if (tags[scan_i] == .annotation and pdepth == 0) {
            if (std.mem.eql(u8, lexer.sliceOf(source, tokens, scan_i), "@window")) {
                has_window = true;
            }
        } else if (tags[scan_i] == .l_brace and pdepth == 0) {
            brace_tok = scan_i;
            break;
        }
    }

    if (!has_window) {
        const bs = starts[each_tok];
        const be: u32 = @intCast(lexer.tokenEnd(source, tags[i], starts[i]));
        const suggested_slots: u32 = @max(1, @min(@as(u32, 24), if (max_nodes > 8) max_nodes - 8 else max_nodes));
        const ce = try sink.allocPrint(gpa, "hull {s} capacity = {d} > budget.max_dom_nodes = {d}", .{
            target_slab.name,
            target_slab.capacity,
            max_nodes,
        });
        const tip = try sink.allocPrint(gpa, "Add `@window(overscan: 4, row_height: 40px, slots: {d})` before `{{` to recycle a fixed DOM row pool.", .{suggested_slots});

        var fix: ?ast.Fix = null;
        if (brace_tok) |bt| {
            const insert_pos = starts[bt];
            const repl = try sink.allocPrint(gpa, "@window(overscan: 4, row_height: 40px, slots: {d}) ", .{suggested_slots});
            fix = .{
                .start_byte = insert_pos,
                .end_byte = insert_pos,
                .replacement = repl,
            };
        }

        try sink.emit(gpa, source, bs, be, "E_UNBOUNDED_DOM_FANOUT", "unbounded @dom `each` over slab exceeding budget.max_dom_nodes", ce, tip, fix);
    }
}

fn checkElementProps(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    params: []const ParamBinding,
    slabs: []const SlabLayout,
    tainted_locals: []const []const u8,
    sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);

    var seen_props: std.ArrayList([]const u8) = .empty;
    defer seen_props.deinit(gpa);

    var depth_paren: usize = 0;
    var depth_brace: usize = 0;
    var depth_bracket: usize = 0;
    var i = start;

    while (i < end) {
        const tag = tags[i];
        if (tag == .comment) {
            i += 1;
            continue;
        }
        if (tag == .l_paren) {
            depth_paren += 1;
            i += 1;
            continue;
        }
        if (tag == .r_paren) {
            if (depth_paren > 0) depth_paren -= 1;
            i += 1;
            continue;
        }
        if (tag == .l_brace) {
            depth_brace += 1;
            i += 1;
            continue;
        }
        if (tag == .r_brace) {
            if (depth_brace > 0) depth_brace -= 1;
            i += 1;
            continue;
        }
        if (tag == .l_bracket) {
            depth_bracket += 1;
            i += 1;
            continue;
        }
        if (tag == .r_bracket) {
            if (depth_bracket > 0) depth_bracket -= 1;
            i += 1;
            continue;
        }

        if (depth_paren == 0 and depth_brace == 0 and depth_bracket == 0 and scan.isWordTag(tag)) {
            const colon_i = scan.skipComments(tags, i + 1, end);
            if (colon_i < end and tags[colon_i] == .colon) {
                const prop_name = lexer.sliceOf(source, tokens, i);

                // Check duplicate prop name
                var is_dup = false;
                for (seen_props.items) |prev| {
                    if (std.mem.eql(u8, prev, prop_name)) {
                        is_dup = true;
                        break;
                    }
                }
                if (is_dup) {
                    const bs = starts[i];
                    const be: u32 = @intCast(lexer.tokenEnd(source, tag, bs));
                    const ce = try sink.allocPrint(gpa, "duplicate prop '{s}' in element", .{prop_name});
                    try sink.emit(gpa, source, bs, be, "E_PROP_DUPLICATE", "duplicate named prop in view element", ce, "Remove the duplicate prop — each prop name may appear once per element.", null);
                } else {
                    try seen_props.append(gpa, prop_name);
                }

                // Find end of prop value expression (next top-level comma or end)
                const val_start = colon_i + 1;
                const val_end = scan.findPropValueEnd(tags, val_start, end);

                // Check taint flow into forbidden raw sinks (`html:`, `href:`, `src:`, `inner_html:`)
                if (isForbiddenTaintSink(prop_name)) {
                    if (exprIsTainted(source, tokens, val_start, val_end, params, slabs, tainted_locals)) {
                        const bs = starts[i];
                        const last_tok = scan.prevNonComment(tags, val_end, val_start);
                        const be: u32 = if (last_tok) |lt|
                            @intCast(lexer.tokenEnd(source, tags[lt], starts[lt]))
                        else
                            @intCast(lexer.tokenEnd(source, tag, bs));
                        const ce = try sink.allocPrint(gpa, "Untrusted data flows unescaped into forbidden sink '{s}:'", .{prop_name});
                        try sink.emit(
                            gpa,
                            source,
                            bs,
                            be,
                            "E_TAINT_UNESCAPED",
                            "Untrusted value flows into unescaped markup/URL sink",
                            ce,
                            "Bind to a safe text prop (`label:` / `value:`) or sanitize explicitly with `escape(...)` / `safe_url(...)`.",
                            null,
                        );
                    }
                }

                i = if (val_end < end and tags[val_end] == .comma) val_end + 1 else val_end;
                continue;
            }
        }
        i += 1;
    }
}

fn isForbiddenTaintSink(prop_name: []const u8) bool {
    return std.mem.eql(u8, prop_name, "html") or
        std.mem.eql(u8, prop_name, "href") or
        std.mem.eql(u8, prop_name, "src") or
        std.mem.eql(u8, prop_name, "inner_html");
}

fn isSanitizerName(name: []const u8) bool {
    return std.mem.eql(u8, name, "escape") or
        std.mem.eql(u8, name, "sanitize") or
        std.mem.eql(u8, name, "safe_url") or
        std.mem.eql(u8, name, "text");
}

fn exprIsTainted(
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    params: []const ParamBinding,
    slabs: []const SlabLayout,
    tainted_locals: []const []const u8,
) bool {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) {
        if (tags[i] == .comment) {
            i += 1;
            continue;
        }
        if (tags[i] == .ident) {
            const word = lexer.sliceOf(source, tokens, i);

            // Skip sanitizer call arguments (`escape(...)`, `sanitize(...)`, `safe_url(...)`, `text(...)`)
            const after = scan.skipComments(tags, i + 1, end);
            if (isSanitizerName(word) and after < end and tags[after] == .l_paren) {
                if (scan.findMatchingParen(tags, after, end)) |rp| {
                    i = rp + 1;
                    continue;
                }
            }

            // Check `base.field` where `field.is_untrusted`
            if (after < end and tags[after] == .dot) {
                const fld_i = scan.skipComments(tags, after + 1, end);
                if (fld_i < end and tags[fld_i] == .ident) {
                    const fld = lexer.sliceOf(source, tokens, fld_i);
                    if (preventer.resolveSlabForIdent(word, params, slabs)) |slab| {
                        if (slab.findField(fld)) |f| {
                            if (f.is_untrusted) return true;
                        }
                    }
                    i = fld_i + 1;
                    continue;
                }
            }

            // Check tainted local or param
            for (tainted_locals) |tl| {
                if (std.mem.eql(u8, tl, word)) return true;
            }
        }
        i += 1;
    }
    return false;
}

fn findLineExprEnd(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) usize {
    const tags = tokens.items(.tag);
    var i = start;
    var pdepth: usize = 0;
    var bdepth: usize = 0;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_paren) pdepth += 1 else if (tags[i] == .r_paren and pdepth > 0) pdepth -= 1 else if (tags[i] == .l_brace) bdepth += 1 else if (tags[i] == .r_brace and bdepth > 0) bdepth -= 1;
        if (pdepth == 0 and bdepth == 0 and i > start and lexer.hasNewlineBetween(source, tokens, i - 1, i)) {
            return i;
        }
    }
    return limit;
}
