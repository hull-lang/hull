//! Static dependency & dirty-bit dataflow analysis.
//! - Assigns collision-free per-column dirty bits across two 32-bit words:
//!   word 0 (`meta[2]`, bits `0..26`) + 5 special bits (`27..31`), and
//!   word 1 (`meta[3]`, bits `0..31`) for columns `27..58` (59 unique column bits).
//! - Detects O(1) selection predicates (`table.selected == some(row)` / `table.selected == row.id`)
//! - Delegates action body/effect/swap analysis to `action_ir.zig`
//! - Maps each `ViewNode` prop, condition, and `{expr}` template to `(depends_mask, depends_mask_hi)`.
//! Pure Layer 1 module: imports ONLY `std` and `slab_syntax`.

const std = @import("std");
const syntax = @import("hull_syntax");
const schema = @import("schema.zig");
const view_tree = @import("view_tree.zig");
const action_ir = @import("action_ir.zig");
const tu = @import("tok_util.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;

pub const SwapOp = action_ir.SwapOp;
pub const ActionIr = action_ir.ActionIr;

pub const LOW_COL_BITS: usize = 27;
pub const HI_COL_BITS: usize = 32;
pub const MAX_UNIQUE_COL_BITS: usize = LOW_COL_BITS + HI_COL_BITS;

pub const DIRTY_COUNTS: u32 = 1 << 27;
pub const DIRTY_SELECT: u32 = 1 << 28;
pub const DIRTY_WINDOW_RANGE: u32 = 1 << 29;
pub const DIRTY_ROW_ORDER: u32 = 1 << 30;
pub const DIRTY_FILTER: u32 = 1 << 31;

pub const ColumnDirtyBit = struct { word: u1, bit: u32 };

pub const DirtyMask = struct {
    lo: u32 = 0,
    hi: u32 = 0,
    pub fn orAssign(self: *DirtyMask, other: DirtyMask) void {
        self.lo |= other.lo;
        self.hi |= other.hi;
    }
    pub fn toU64(self: DirtyMask) u64 {
        return @as(u64, self.lo) | (@as(u64, self.hi) << 32);
    }
};

pub fn bitOfCol(ci: usize) ColumnDirtyBit {
    return if (ci < LOW_COL_BITS)
        .{ .word = 0, .bit = @as(u32, 1) << @intCast(ci) }
    else
        .{ .word = 1, .bit = @as(u32, 1) << @intCast((ci - LOW_COL_BITS) % HI_COL_BITS) };
}

pub fn colDirtyBit(col: *const schema.ColumnSpec) ColumnDirtyBit {
    return .{ .word = col.dirty_word, .bit = @as(u32, 1) << col.dirty_bit };
}

pub fn maskOfCol(col: *const schema.ColumnSpec) DirtyMask {
    const b = colDirtyBit(col);
    return if (b.word == 0) .{ .lo = b.bit, .hi = 0 } else .{ .lo = 0, .hi = b.bit };
}

const LocalMask = struct { name: []const u8, mask: DirtyMask };

pub fn analyze(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, tables: []schema.SlabTable, views: *view_tree.ViewTree, out_actions: *std.ArrayList(ActionIr)) !void {
    for (tables) |*tbl| {
        tbl.has_overflow_cols = tbl.columns.items.len > LOW_COL_BITS;
        for (tbl.columns.items, 0..) |*col, ci| {
            col.dirty_word = if (ci < LOW_COL_BITS) 0 else 1;
            col.dirty_bit = if (ci < LOW_COL_BITS) @intCast(ci) else @intCast((ci - LOW_COL_BITS) % HI_COL_BITS);
        }
    }

    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const start_toks = decls.items(.start_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);
    const is_opts = decls.items(.is_optimistic);

    var action_id: u32 = 0;
    for (kinds, 0..) |k, di| {
        if (k != .action) continue;
        try out_actions.ensureUnusedCapacity(gpa, 1);
        out_actions.appendAssumeCapacity(try action_ir.analyzeAction(gpa, source, &unit.tokens, action_id, unit.pool.slice(name_ids[di]), start_toks[di], body_starts[di], end_toks[di], is_opts[di], tables));
        action_id += 1;
    }

    for (views.views.items) |*vspec| {
        try analyzeView(gpa, source, &unit.tokens, vspec, tables, views);
    }
}

fn analyzeView(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, vspec: *const view_tree.ViewSpec, tables: []const schema.SlabTable, views: *view_tree.ViewTree) !void {
    var locals: std.ArrayList(LocalMask) = .empty;
    defer locals.deinit(gpa);
    const tags = tokens.items(.tag);
    var ti: usize = vspec.body_start_tok + 1;
    const tend: usize = vspec.end_tok -| 1;
    while (ti < tend) : (ti += 1) {
        if (tags[ti] != .kw_let) continue;
        const n = tu.skipComments(tags, ti + 1, tend);
        const eq = tu.skipComments(tags, n + 1, tend);
        if (eq < tend and tags[n] == .ident and tags[eq] == .eq) {
            const lname = lexer.sliceOf(source, tokens, n);
            var end_e = eq + 1;
            var bdepth: usize = 0;
            while (end_e < tend) : (end_e += 1) {
                if (tags[end_e] == .l_brace) bdepth += 1 else if (tags[end_e] == .r_brace and bdepth > 0) {
                    bdepth -= 1;
                    if (bdepth == 0) {
                        end_e += 1;
                        break;
                    }
                } else if (bdepth == 0 and end_e > eq + 1 and lexer.hasNewlineBetween(source, tokens, end_e - 1, end_e)) break;
            }
            const mask = exprDependsMask(source, tokens, eq + 1, end_e, vspec.params.items, tables, locals.items);
            try locals.append(gpa, .{ .name = lname, .mask = mask });
        }
    }

    const start_node = vspec.node_start;
    const end_node = vspec.node_start + vspec.node_count;
    for (views.nodes.items[start_node..end_node]) |*node| {
        var mask: DirtyMask = .{};
        if (node.window) |win| {
            mask.lo |= DIRTY_ROW_ORDER | DIRTY_WINDOW_RANGE;
            mask.orAssign(textExprMask(win.source_expr, vspec.params.items, tables, locals.items));
        }
        if (node.condition_raw.len > 0) mask.orAssign(textExprMask(node.condition_raw, vspec.params.items, tables, locals.items));

        for (views.nodePropsMut(node)) |*prop| {
            const pmask = exprDependsMask(source, tokens, prop.tok_start, prop.tok_end, vspec.params.items, tables, locals.items);
            prop.depends_mask = pmask.lo;
            prop.depends_mask_hi = pmask.hi;
            mask.orAssign(pmask);
            if (detectO1Selector(source, tokens, prop.tok_start, prop.tok_end)) |sel_field| {
                node.has_o1_selector = true;
                node.selector_field = sel_field;
                prop.depends_mask |= DIRTY_SELECT;
                mask.lo |= DIRTY_SELECT;
            }
        }
        for (views.nodeTextParts(node)) |part| {
            if (part.is_expr) mask.orAssign(textExprMask(part.text, vspec.params.items, tables, locals.items));
        }
        node.depends_mask = mask.lo;
        node.depends_mask_hi = mask.hi;
    }
}

fn detectO1Selector(source: []const u8, tokens: *const TokenList, start: usize, end: usize) ?[]const u8 {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] != .eq_eq) continue;
        const lhs_field = dotFieldBefore(source, tokens, start, i);
        if (lhs_field != null and (isSomeCall(source, tokens, i + 1, end) or isRowIdAccess(source, tokens, i + 1, end))) return lhs_field;
        const rhs_field = dotFieldAfter(source, tokens, i + 1, end);
        if (rhs_field != null and (isSomeCall(source, tokens, start, i) or isRowIdAccess(source, tokens, start, i))) return rhs_field;
    }
    return null;
}

fn dotFieldBefore(source: []const u8, tokens: *const TokenList, start: usize, eq_i: usize) ?[]const u8 {
    const tags = tokens.items(.tag);
    var cur = eq_i;
    while (cur > start) {
        cur -= 1;
        if (tags[cur] != .comment) break;
    }
    if (!tu.isWordTag(tags[cur]) or cur < start + 2) return null;
    return if (tags[cur - 1] == .dot and tags[cur - 2] == .ident) lexer.sliceOf(source, tokens, cur) else null;
}

fn dotFieldAfter(source: []const u8, tokens: *const TokenList, start: usize, end: usize) ?[]const u8 {
    const tags = tokens.items(.tag);
    const b = tu.skipComments(tags, start, end);
    return if (b + 2 < end and tags[b] == .ident and tags[b + 1] == .dot and tu.isWordTag(tags[b + 2])) lexer.sliceOf(source, tokens, b + 2) else null;
}

fn isSomeCall(source: []const u8, tokens: *const TokenList, start: usize, end: usize) bool {
    const tags = tokens.items(.tag);
    const i = tu.skipComments(tags, start, end);
    if (i < end and tags[i] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "some")) {
        const lp = tu.skipComments(tags, i + 1, end);
        return lp < end and tags[lp] == .l_paren;
    }
    return false;
}

fn isRowIdAccess(source: []const u8, tokens: *const TokenList, start: usize, end: usize) bool {
    const tags = tokens.items(.tag);
    const i = tu.skipComments(tags, start, end);
    if (i + 2 < end and tags[i] == .ident and tags[i + 1] == .dot and tags[i + 2] == .ident) {
        const f = lexer.sliceOf(source, tokens, i + 2);
        return std.mem.eql(u8, f, "id") or std.mem.eql(u8, f, "slot");
    }
    return false;
}

fn exprDependsMask(source: []const u8, tokens: *const TokenList, start: usize, end: usize, params: []const tu.ParamSpec, tables: []const schema.SlabTable, locals: []const LocalMask) DirtyMask {
    const tags = tokens.items(.tag);
    var mask: DirtyMask = .{};
    var i = start;
    while (i < end) : (i += 1) {
        if (!tu.isWordTag(tags[i])) continue;
        const word = lexer.sliceOf(source, tokens, i);
        const nxt = tu.skipComments(tags, i + 1, end);
        if (nxt < end and tags[nxt] == .dot) {
            const fld_i = tu.skipComments(tags, nxt + 1, end);
            if (fld_i < end and tu.isWordTag(tags[fld_i])) {
                if (resolveTable(word, params, tables)) |tbl| mask.orAssign(fieldDirtyMaskSplit(tbl, lexer.sliceOf(source, tokens, fld_i)));
                i = fld_i;
                continue;
            }
        }
        for (locals) |loc| {
            if (std.mem.eql(u8, loc.name, word)) mask.orAssign(loc.mask);
        }
    }
    return mask;
}

fn textExprMask(expr: []const u8, params: []const tu.ParamSpec, tables: []const schema.SlabTable, locals: []const LocalMask) DirtyMask {
    var mask: DirtyMask = .{};
    var i: usize = 0;
    while (i < expr.len) {
        if (isIdentChar(expr[i])) {
            const s = i;
            while (i < expr.len and isIdentChar(expr[i])) : (i += 1) {}
            const word = expr[s..i];
            if (i < expr.len and expr[i] == '.') {
                i += 1;
                const fs = i;
                while (i < expr.len and isIdentChar(expr[i])) : (i += 1) {}
                if (resolveTable(word, params, tables)) |tbl| mask.orAssign(fieldDirtyMaskSplit(tbl, expr[fs..i]));
                continue;
            }
            for (locals) |loc| {
                if (std.mem.eql(u8, loc.name, word)) mask.orAssign(loc.mask);
            }
        } else i += 1;
    }
    return mask;
}

pub fn fieldDirtyMask(tbl: *const schema.SlabTable, field: []const u8) u32 {
    return fieldDirtyMaskSplit(tbl, field).lo;
}

pub fn fieldDirtyMaskSplit(tbl: *const schema.SlabTable, field: []const u8) DirtyMask {
    return fieldDirtyMaskDepth(tbl, field, 0);
}

fn fieldDirtyMaskDepth(tbl: *const schema.SlabTable, field: []const u8, depth: u8) DirtyMask {
    if (depth >= 8) return .{};
    var mask: DirtyMask = .{};
    if (std.mem.eql(u8, field, "count")) return .{ .lo = DIRTY_COUNTS };
    if (std.mem.eql(u8, field, "order")) return .{ .lo = DIRTY_ROW_ORDER | DIRTY_WINDOW_RANGE };
    if (tbl.findColumn(field)) |col| {
        mask.orAssign(maskOfCol(col));
        if (std.mem.eql(u8, field, "selected") or col.elem_type == .handle_t) mask.lo |= DIRTY_SELECT;
        if (std.mem.eql(u8, field, "filter") or std.mem.eql(u8, field, "search")) mask.lo |= DIRTY_FILTER;
        for (tbl.indexes.items) |ix| {
            if (std.mem.eql(u8, ix.where_col, field)) mask.lo |= DIRTY_COUNTS | DIRTY_FILTER;
            if (std.mem.eql(u8, ix.order_col, field) or std.mem.eql(u8, ix.secondary_col, field)) mask.lo |= DIRTY_ROW_ORDER;
        }
        for (tbl.derived.items) |d| {
            if (std.mem.eql(u8, d.target, field)) mask.lo |= DIRTY_COUNTS;
        }
        return mask;
    }
    for (tbl.indexes.items) |ix| {
        if (std.mem.eql(u8, ix.name, field)) {
            mask.lo |= DIRTY_ROW_ORDER | DIRTY_WINDOW_RANGE;
            if (ix.where_col.len > 0) mask.orAssign(fieldDirtyMaskDepth(tbl, ix.where_col, depth + 1));
            if (ix.order_col.len > 0) mask.orAssign(fieldDirtyMaskDepth(tbl, ix.order_col, depth + 1));
            return mask;
        }
    }
    for (tbl.derived.items) |d| {
        if (std.mem.eql(u8, d.name, field)) {
            mask.lo |= DIRTY_COUNTS;
            if (d.target.len > 0) {
                for (tbl.indexes.items) |ix| {
                    if (std.mem.eql(u8, ix.name, d.target) and ix.where_col.len > 0) {
                        if (tbl.findColumn(ix.where_col)) |c| mask.orAssign(maskOfCol(c));
                    }
                }
                if (tbl.findColumn(d.target)) |c| mask.orAssign(maskOfCol(c));
            }
            return mask;
        }
    }
    return .{};
}

pub fn resolveTable(ident: []const u8, params: []const tu.ParamSpec, tables: []const schema.SlabTable) ?*const schema.SlabTable {
    for (params) |p| {
        if (std.mem.eql(u8, p.name, ident)) return findTable(tables, p.type_name);
    }
    return findTable(tables, ident);
}

pub fn findTable(tables: []const schema.SlabTable, name: []const u8) ?*const schema.SlabTable {
    for (tables) |*t| {
        if (std.mem.eql(u8, t.name, name)) return t;
    }
    return null;
}

fn isIdentChar(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9') or c == '_';
}

test "40-column slab table assigns unique collision-free (word, bit) dirty masks" {
    const gpa = std.testing.allocator;
    const ir = @import("root.zig");
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(gpa);
    try buf.appendSlice(gpa, "hull Wide40[16, ring] {\n");
    for (0..40) |i| try buf.print(gpa, "  c{d:0>2}: u32\n", .{i});
    try buf.appendSlice(gpa, "}\nhull Exact27[8, ring] {\n");
    for (0..27) |i| try buf.print(gpa, "  k{d:0>2}: u32\n", .{i});
    try buf.appendSlice(gpa,
        \\}
        \\action write_c00(t: mut Wide40) effects pure { t.c00 = 1 }
        \\action write_c27(t: mut Wide40) effects pure { t.c27 = 2 }
        \\action write_c39(t: mut Wide40) effects pure { t.c39 = 3 }
        \\action write_both(t: mut Wide40) effects pure {
        \\  t.c00 = 4
        \\  t.c27 = 5
        \\}
        \\view WideView(t: Wide40) {
        \\  @dom Stack(dir: Col) {
        \\    let hi_val = t.c27
        \\    Heading(label: "Low {t.c00}")
        \\    Button(pressed: hi_val, label: "Hi27")
        \\    Text(label: "Tail {t.c39}")
        \\    when t.c27 == 1 { Badge(label: "Flagged") }
        \\  }
        \\}
    );

    var unit = try syntax.parseUnit(gpa, buf.items);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var mod = try ir.lower(gpa, buf.items, &unit);
    defer mod.deinit(gpa);

    const exact27 = mod.findTable("Exact27").?;
    try std.testing.expect(!exact27.has_overflow_cols and exact27.columns.items.len == 27);
    for (exact27.columns.items, 0..) |*col, ci| try std.testing.expectEqual(bitOfCol(ci), colDirtyBit(col));

    const wide = mod.findTable("Wide40").?;
    try std.testing.expect(wide.has_overflow_cols and wide.columns.items.len == 40);

    const special_bits = DIRTY_COUNTS | DIRTY_SELECT | DIRTY_WINDOW_RANGE | DIRTY_ROW_ORDER | DIRTY_FILTER;
    var seen_lo: u32 = 0;
    var seen_hi: u32 = 0;
    for (wide.columns.items, 0..) |*col, ci| {
        const actual = colDirtyBit(col);
        try std.testing.expectEqual(bitOfCol(ci), actual);
        try std.testing.expectEqual(@as(u32, 1), @popCount(actual.bit));
        if (actual.word == 0) {
            try std.testing.expect(ci < LOW_COL_BITS and (actual.bit & special_bits) == 0 and (seen_lo & actual.bit) == 0);
            seen_lo |= actual.bit;
        } else {
            try std.testing.expect(ci >= LOW_COL_BITS and (seen_hi & actual.bit) == 0);
            seen_hi |= actual.bit;
        }
    }
    try std.testing.expect(@popCount(seen_lo) == 27 and @popCount(seen_hi) == 13);

    // Zero aliasing between col 0 and col 27 (and col 39)
    const c00 = wide.findColumn("c00").?;
    const c27 = wide.findColumn("c27").?;
    const c39 = wide.findColumn("c39").?;
    try std.testing.expectEqual(ColumnDirtyBit{ .word = 0, .bit = 1 << 0 }, colDirtyBit(c00));
    try std.testing.expectEqual(ColumnDirtyBit{ .word = 1, .bit = 1 << 0 }, colDirtyBit(c27));
    try std.testing.expectEqual(ColumnDirtyBit{ .word = 1, .bit = 1 << 12 }, colDirtyBit(c39));
    try std.testing.expect(maskOfCol(c00).toU64() != maskOfCol(c27).toU64());

    // Action write masks separate word 0 and word 1 cleanly
    const a0 = mod.findAction("write_c00").?;
    const a27 = mod.findAction("write_c27").?;
    const a39 = mod.findAction("write_c39").?;
    const aboth = mod.findAction("write_both").?;
    try std.testing.expect(a0.writes_mask == (1 << 0) and a0.writes_mask_hi == 0);
    try std.testing.expect(a27.writes_mask == 0 and a27.writes_mask_hi == (1 << 0));
    try std.testing.expect(a39.writes_mask == 0 and a39.writes_mask_hi == (1 << 12));
    try std.testing.expect(aboth.writes_mask == (1 << 0) and aboth.writes_mask_hi == (1 << 0));

    // ViewNode & PropBinding depends_mask / depends_mask_hi propagation
    var hits: u8 = 0;
    for (mod.views.nodes.items) |*n| switch (n.kind) {
        .heading => {
            try std.testing.expect(n.depends_mask == (1 << 0) and n.depends_mask_hi == 0);
            hits |= 1;
        },
        .button => {
            try std.testing.expect(n.depends_mask == 0 and n.depends_mask_hi == (1 << 0));
            var saw_prop = false;
            for (mod.views.nodeProps(n)) |p| if (std.mem.eql(u8, p.name, "pressed")) {
                try std.testing.expect(p.depends_mask == 0 and p.depends_mask_hi == (1 << 0));
                saw_prop = true;
            };
            try std.testing.expect(saw_prop);
            hits |= 2;
        },
        .text => {
            try std.testing.expect(n.depends_mask == 0 and n.depends_mask_hi == (1 << 12));
            hits |= 4;
        },
        .when => {
            try std.testing.expect(n.depends_mask == 0 and n.depends_mask_hi == (1 << 0));
            hits |= 8;
        },
        else => {},
    };
    try std.testing.expectEqual(@as(u8, 0b1111), hits);

    // All 59 column slots (0..58) are collision-free
    var all64: u64 = 0;
    for (0..MAX_UNIQUE_COL_BITS) |ci| {
        const b = bitOfCol(ci);
        const m: u64 = if (b.word == 0) b.bit else (@as(u64, b.bit) << 32);
        try std.testing.expectEqual(@as(u64, 0), all64 & m);
        all64 |= m;
    }
    try std.testing.expect(@popCount(all64) == MAX_UNIQUE_COL_BITS and (all64 & special_bits) == 0);
}
