//! Static `preventer` verifier pass:
//! - `budget` parsing and `total_hull_bytes <= budget.hull_bytes` (`E_BUDGET_EXCEEDED`)
//! - `@dom` `each` virtualization enforcement (`Cap > budget.max_dom_nodes` without `@window(...)` -> `E_UNBOUNDED_DOM_FANOUT` with auto-fix)
//! - Dimensional unit safety (`12px + 150ms` -> `E_UNIT_MISMATCH`)
//! - `Untrusted` taint non-interference into forbidden sinks (`html:` / `href:` -> `E_TAINT_UNESCAPED`)
//! - Duplicate named prop detection inside view elements (`E_PROP_DUPLICATE`)

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const preventer_view = @import("preventer_view.zig");
const preventer_units = @import("preventer_units.zig");
const scan = @import("scan.zig");
const lexer = syntax.lexer;
const ast = syntax.ast;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;
const SlabLayout = layout.SlabLayout;

pub const Budget = struct {
    has_budget: bool = false,
    budget_tok: u32 = 0,
    hull_bytes_tok: u32 = 0,
    cold_bytes: ?u64 = null,
    hull_bytes: ?u64 = null,
    tables: ?u32 = null,
    gpu_canvases: ?u32 = null,
    view_nodes: ?u32 = null,
    machines: ?u32 = null,
    max_dom_nodes: ?u32 = null,
    max_dirty_ops: ?u32 = null,
};

pub const Unit = enum {
    none,
    px,
    ms,
    bytes,
    frames,

    pub fn label(self: Unit) []const u8 {
        return switch (self) {
            .none => "Scalar",
            .px => "Px",
            .ms => "Ms",
            .bytes => "Bytes",
            .frames => "Frames",
        };
    }
};

pub const ParamBinding = struct {
    param_name: []const u8,
    type_name: []const u8,
    unit: Unit = .none,
    is_untrusted: bool = false,
};

pub const unitFromNumberLiteral = preventer_units.unitFromNumberLiteral;

pub fn check(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    slabs: []const SlabLayout,
    total_hull_bytes: u64,
    sink: DiagSink,
) !Budget {
    const budget = parseBudget(source, unit);

    // 1. Slab memory ceiling check
    if (budget.hull_bytes) |limit| {
        if (total_hull_bytes > limit) {
            const tokens = &unit.tokens;
            const tags = tokens.items(.tag);
            const starts = tokens.items(.start);
            const tok_idx = if (budget.hull_bytes_tok < starts.len) budget.hull_bytes_tok else budget.budget_tok;
            const bs = starts[tok_idx];
            const be: u32 = @intCast(lexer.tokenEnd(source, tags[tok_idx], bs));
            const ce = try sink.allocPrint(gpa, "total_hull_bytes = {d}B > budget.hull_bytes = {d}B (over by {d}B)", .{
                total_hull_bytes,
                limit,
                total_hull_bytes - limit,
            });
            const tip = try sink.allocPrint(gpa, "Raise budget.hull_bytes to at least {d}B or reduce slab capacity/arena size.", .{total_hull_bytes});
            try sink.emit(gpa, source, bs, be, "E_BUDGET_EXCEEDED", "computed SoA slab size exceeds declared budget.hull_bytes", ce, tip, null);
        }
    }

    // 2. View checks: @dom fanout, taint flow, duplicate named props
    try preventer_view.checkViews(gpa, source, unit, slabs, budget, sink);

    // 3. Dimensional unit mixing across actions, views, tests, fuzzers, benches
    try preventer_units.checkUnitMixing(gpa, source, unit, slabs, sink);

    return budget;
}

pub fn parseBudget(source: []const u8, unit: *const syntax.ParsedUnit) Budget {
    var budget: Budget = .{};
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const start_toks = decls.items(.start_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);

    for (kinds, 0..) |k, di| {
        if (k != .budget) continue;
        budget.has_budget = true;
        budget.budget_tok = start_toks[di];
        var ti: usize = body_starts[di] + 1;
        const limit: usize = if (end_toks[di] > 0) end_toks[di] - 1 else 0;
        while (ti < limit) : (ti += 1) {
            if (tags[ti] != .ident) continue;
            const key = lexer.sliceOf(source, tokens, ti);
            const colon_i = scan.skipComments(tags, ti + 1, limit);
            if (colon_i >= limit or tags[colon_i] != .colon) continue;
            const val_i = scan.skipComments(tags, colon_i + 1, limit);
            if (val_i >= limit or tags[val_i] != .number) continue;
            const val_text = lexer.sliceOf(source, tokens, val_i);
            if (std.mem.eql(u8, key, "cold_bytes")) {
                budget.cold_bytes = layout.parseByteSize(val_text);
            } else if (std.mem.eql(u8, key, "hull_bytes")) {
                budget.hull_bytes = layout.parseByteSize(val_text);
                budget.hull_bytes_tok = @intCast(val_i);
            } else if (std.mem.eql(u8, key, "hull_kb")) {
                if (ast.parseUnsignedStripUnderscore(val_text)) |kb| {
                    budget.hull_bytes = std.math.mul(u64, kb, 1024) catch null;
                    budget.hull_bytes_tok = @intCast(val_i);
                }
            } else if (std.mem.eql(u8, key, "tables")) {
                budget.tables = ast.parseUnsignedStripUnderscore(val_text);
            } else if (std.mem.eql(u8, key, "gpu_canvases")) {
                budget.gpu_canvases = ast.parseUnsignedStripUnderscore(val_text);
            } else if (std.mem.eql(u8, key, "view_nodes")) {
                budget.view_nodes = ast.parseUnsignedStripUnderscore(val_text);
            } else if (std.mem.eql(u8, key, "machines")) {
                budget.machines = ast.parseUnsignedStripUnderscore(val_text);
            } else if (std.mem.eql(u8, key, "max_dom_nodes")) {
                budget.max_dom_nodes = ast.parseUnsignedStripUnderscore(val_text);
            } else if (std.mem.eql(u8, key, "max_dirty_ops")) {
                budget.max_dirty_ops = ast.parseUnsignedStripUnderscore(val_text);
            }
            ti = val_i;
        }
    }
    return budget;
}

pub fn parseDeclParams(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start_tok: u32,
    body_start_tok: u32,
    out: *std.ArrayList(ParamBinding),
) !void {
    const tags = tokens.items(.tag);
    var i: usize = start_tok;
    while (i < body_start_tok and tags[i] != .l_paren) : (i += 1) {
        if (tags[i] == .annotation) {
            const nxt = scan.skipComments(tags, i + 1, body_start_tok);
            if (nxt < body_start_tok and tags[nxt] == .l_paren) {
                i = scan.findMatchingParen(tags, nxt, body_start_tok) orelse body_start_tok;
            }
        }
    }
    if (i >= body_start_tok) return;
    const rp = scan.findMatchingParen(tags, i, body_start_tok) orelse return;
    i += 1;
    var depth: usize = 0;
    while (i < rp) : (i += 1) {
        if (tags[i] == .l_paren or tags[i] == .l_bracket) {
            depth += 1;
            continue;
        }
        if (tags[i] == .r_paren or tags[i] == .r_bracket) {
            if (depth > 0) depth -= 1;
            continue;
        }
        if (depth == 0 and tags[i] == .ident) {
            const colon_i = scan.skipComments(tags, i + 1, rp);
            if (colon_i < rp and tags[colon_i] == .colon) {
                const pname = lexer.sliceOf(source, tokens, i);
                var t_i = scan.skipComments(tags, colon_i + 1, rp);
                if (t_i < rp and (tags[t_i] == .kw_mut or tags[t_i] == .kw_borrow or tags[t_i] == .kw_consume)) {
                    t_i = scan.skipComments(tags, t_i + 1, rp);
                }
                if (t_i < rp and tags[t_i] == .question) {
                    t_i = scan.skipComments(tags, t_i + 1, rp);
                }
                if (t_i < rp and tags[t_i] == .ident) {
                    const tname = lexer.sliceOf(source, tokens, t_i);
                    const is_untrusted = std.mem.eql(u8, tname, "Untrusted");
                    try out.append(gpa, .{
                        .param_name = pname,
                        .type_name = tname,
                        .unit = preventer_units.unitFromTypeName(tname),
                        .is_untrusted = is_untrusted,
                    });
                }
            }
        }
    }
}

pub fn resolveSlabForIdent(ident: []const u8, params: []const ParamBinding, slabs: []const SlabLayout) ?*const SlabLayout {
    for (params) |p| {
        if (std.mem.eql(u8, p.param_name, ident)) {
            for (slabs) |*s| {
                if (std.mem.eql(u8, s.name, p.type_name)) return s;
            }
        }
    }
    for (slabs) |*s| {
        if (std.mem.eql(u8, s.name, ident)) return s;
    }
    return null;
}
