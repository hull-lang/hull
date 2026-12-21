//! Action mutation, effect clause, and `order[a] <-> order[b]` swap analysis.
//! Pure Layer 1 module imported by `dataflow.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const schema = @import("schema.zig");
const dataflow = @import("dataflow.zig");
const tu = @import("tok_util.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

pub const SwapOp = struct {
    lhs_idx: []const u8,
    rhs_idx: []const u8,
};

pub const ActionIr = struct {
    id: u32,
    name: []const u8,
    params: std.ArrayList(tu.ParamSpec) = .empty,
    target_table: []const u8 = "",
    target_param: []const u8 = "",
    writes_mask: u32 = 0,
    writes_mask_hi: u32 = 0,
    touches_order: bool = false,
    is_optimistic: bool = false,
    is_pure: bool = false,
    effect_target: []const u8 = "",
    serial_by: []const u8 = "",
    latest: bool = false,
    on_err_action: []const u8 = "",
    swap_op: ?SwapOp = null,
    has_for_loop: bool = false,
    body_start_tok: u32 = 0,
    end_tok: u32 = 0,

    pub fn deinit(self: *ActionIr, gpa: std.mem.Allocator) void {
        self.params.deinit(gpa);
    }
};

pub fn analyzeAction(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    id: u32,
    name: []const u8,
    start_tok: u32,
    body_start: u32,
    end_tok: u32,
    is_optimistic: bool,
    tables: []const schema.SlabTable,
) !ActionIr {
    const tags = tokens.items(.tag);
    var act: ActionIr = .{ .id = id, .name = name, .is_optimistic = is_optimistic, .body_start_tok = body_start, .end_tok = end_tok };
    errdefer act.deinit(gpa);

    var hi: usize = start_tok;
    while (hi < body_start) : (hi += 1) {
        if (tags[hi] == .annotation) {
            const nxt = tu.skipComments(tags, hi + 1, body_start);
            if (nxt < body_start and tags[nxt] == .l_paren) {
                hi = tu.findMatchingParen(tags, nxt, body_start) orelse body_start;
            }
        } else if (tags[hi] == .l_paren) {
            const rp = tu.findMatchingParen(tags, hi, body_start) orelse body_start;
            try tu.parseParams(gpa, source, tokens, hi + 1, rp, &act.params);
            hi = rp;
        } else if (tags[hi] == .kw_effects) {
            parseActionEffects(source, tokens, hi + 1, body_start, &act);
        }
    }

    var target_tbl: ?*const schema.SlabTable = null;
    for (act.params.items) |p| {
        if (dataflow.findTable(tables, p.type_name)) |tbl| {
            act.target_table = tbl.name;
            act.target_param = p.name;
            target_tbl = tbl;
            if (p.is_mut) break;
        }
    }

    const b_start: usize = body_start + 1;
    const b_end: usize = end_tok -| 1;
    act.swap_op = detectOrderSwap(source, tokens, b_start, b_end, act.target_param);
    if (act.swap_op != null) {
        act.touches_order = true;
        act.writes_mask |= dataflow.DIRTY_ROW_ORDER | dataflow.DIRTY_WINDOW_RANGE;
    }

    var i = b_start;
    while (i < b_end) : (i += 1) {
        const tag = tags[i];
        if (tag == .kw_for) {
            act.has_for_loop = true;
            continue;
        }
        if (tag == .ident) {
            const w = lexer.sliceOf(source, tokens, i);
            if (std.mem.eql(u8, w, "insert") or std.mem.eql(u8, w, "remove") or std.mem.eql(u8, w, "delete") or std.mem.eql(u8, w, "clear")) {
                const lp = tu.skipComments(tags, i + 1, b_end);
                if (lp < b_end and tags[lp] == .l_paren) {
                    act.touches_order = true;
                    act.writes_mask |= dataflow.DIRTY_COUNTS | dataflow.DIRTY_ROW_ORDER | dataflow.DIRTY_WINDOW_RANGE;
                }
            }
        }
        if (tag == .eq or tag == .plus_eq or tag == .minus_eq or tag == .caret_eq) {
            if (findAssignedField(source, tokens, b_start, i)) |ref| {
                const tbl = dataflow.resolveTable(ref.base, act.params.items, tables) orelse target_tbl;
                if (std.mem.eql(u8, ref.field, "order")) {
                    act.touches_order = true;
                    act.writes_mask |= dataflow.DIRTY_ROW_ORDER | dataflow.DIRTY_WINDOW_RANGE;
                } else if (std.mem.eql(u8, ref.field, "count")) {
                    act.writes_mask |= dataflow.DIRTY_COUNTS | dataflow.DIRTY_WINDOW_RANGE;
                    if (tbl) |t| if (t.findColumn("count")) |c| {
                        const cm = dataflow.maskOfCol(c);
                        act.writes_mask |= cm.lo;
                        act.writes_mask_hi |= cm.hi;
                    };
                } else if (tbl) |t| {
                    const fm = dataflow.fieldDirtyMaskSplit(t, ref.field);
                    act.writes_mask |= fm.lo;
                    act.writes_mask_hi |= fm.hi;
                }
            }
        }
    }
    return act;
}

fn parseActionEffects(source: []const u8, tokens: *const TokenList, start: usize, end: usize, act: *ActionIr) void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) : (i += 1) {
        const t = tags[i];
        if (t == .kw_requires or t == .kw_ensures or t == .kw_optimistic) break;
        if (t == .kw_pure) {
            act.is_pure = true;
        } else if (t == .annotation) {
            const ann = lexer.sliceOf(source, tokens, i);
            if (std.mem.eql(u8, ann, "@latest")) {
                act.latest = true;
            } else if (std.mem.eql(u8, ann, "@serial")) {
                const lp = tu.skipComments(tags, i + 1, end);
                if (lp < end and tags[lp] == .l_paren) {
                    const rp = tu.findMatchingParen(tags, lp, end) orelse end;
                    act.serial_by = tu.sliceRange(source, tokens, lp + 1, rp);
                    i = rp;
                } else act.serial_by = "*";
            }
        } else if (t == .ident) {
            const w = lexer.sliceOf(source, tokens, i);
            if (std.mem.eql(u8, w, "on_err")) {
                const c = tu.skipComments(tags, i + 1, end);
                if (c < end and tags[c] == .colon) {
                    const a = tu.skipComments(tags, c + 1, end);
                    if (a < end and tags[a] == .ident) {
                        act.on_err_action = lexer.sliceOf(source, tokens, a);
                        i = a;
                    }
                }
            } else if (act.effect_target.len == 0) {
                const d = tu.skipComments(tags, i + 1, end);
                if (d < end and tags[d] == .dot) {
                    const m = tu.skipComments(tags, d + 1, end);
                    if (m < end and tags[m] == .ident) {
                        act.effect_target = tu.sliceRange(source, tokens, i, m + 1);
                        i = m;
                    }
                }
            }
        }
    }
}

fn detectOrderSwap(source: []const u8, tokens: *const TokenList, start: usize, end: usize, param_name: []const u8) ?SwapOp {
    const tags = tokens.items(.tag);
    var tmp_name: []const u8 = "";
    var lhs_idx: []const u8 = "";
    var rhs_idx: []const u8 = "";
    var seen_tmp_write = false;

    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] == .kw_let and tmp_name.len == 0) {
            const n = tu.skipComments(tags, i + 1, end);
            const eq = tu.skipComments(tags, n + 1, end);
            if (eq < end and tags[n] == .ident and tags[eq] == .eq) {
                if (matchOrderIndex(source, tokens, eq + 1, end, param_name)) |idx_expr| {
                    tmp_name = lexer.sliceOf(source, tokens, n);
                    lhs_idx = idx_expr.slice;
                    i = idx_expr.after;
                }
            }
        } else if (tmp_name.len > 0 and tags[i] == .eq) {
            if (matchOrderIndexBeforeEq(source, tokens, start, i, param_name)) |left_idx| {
                const rhs_start = tu.skipComments(tags, i + 1, end);
                if (std.mem.eql(u8, left_idx, lhs_idx)) {
                    if (matchOrderIndex(source, tokens, rhs_start, end, param_name)) |right_idx| rhs_idx = right_idx.slice;
                } else if (rhs_idx.len > 0 and std.mem.eql(u8, left_idx, rhs_idx)) {
                    if (rhs_start < end and tags[rhs_start] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, rhs_start), tmp_name)) seen_tmp_write = true;
                }
            }
        }
    }
    return if (lhs_idx.len > 0 and rhs_idx.len > 0 and seen_tmp_write) .{ .lhs_idx = lhs_idx, .rhs_idx = rhs_idx } else null;
}

const IdxSlice = struct { slice: []const u8, after: usize };

fn matchOrderIndex(source: []const u8, tokens: *const TokenList, start: usize, end: usize, param_name: []const u8) ?IdxSlice {
    const tags = tokens.items(.tag);
    const b = tu.skipComments(tags, start, end);
    if (b >= end or tags[b] != .ident) return null;
    if (param_name.len > 0 and !std.mem.eql(u8, lexer.sliceOf(source, tokens, b), param_name)) return null;
    const d = tu.skipComments(tags, b + 1, end);
    if (d >= end or tags[d] != .dot) return null;
    const f = tu.skipComments(tags, d + 1, end);
    if (f >= end or !std.mem.eql(u8, lexer.sliceOf(source, tokens, f), "order")) return null;
    const lb = tu.skipComments(tags, f + 1, end);
    if (lb >= end or tags[lb] != .l_bracket) return null;
    var rb = lb + 1;
    while (rb < end and tags[rb] != .r_bracket) : (rb += 1) {}
    return if (rb < end) .{ .slice = tu.sliceRange(source, tokens, lb + 1, rb), .after = rb } else null;
}

fn matchOrderIndexBeforeEq(source: []const u8, tokens: *const TokenList, min_i: usize, eq_i: usize, param_name: []const u8) ?[]const u8 {
    const tags = tokens.items(.tag);
    var rb = eq_i;
    while (rb > min_i) {
        rb -= 1;
        if (tags[rb] != .comment) break;
    }
    if (tags[rb] != .r_bracket) return null;
    var lb = rb;
    while (lb > min_i and tags[lb] != .l_bracket) : (lb -= 1) {}
    if (tags[lb] != .l_bracket) return null;
    var f = lb;
    while (f > min_i) {
        f -= 1;
        if (tags[f] != .comment) break;
    }
    if (!std.mem.eql(u8, lexer.sliceOf(source, tokens, f), "order") or f < 2 or tags[f - 1] != .dot) return null;
    if (param_name.len > 0 and !std.mem.eql(u8, lexer.sliceOf(source, tokens, f - 2), param_name)) return null;
    return tu.sliceRange(source, tokens, lb + 1, rb);
}

const FieldRef = struct { base: []const u8, field: []const u8 };

fn findAssignedField(source: []const u8, tokens: *const TokenList, min_i: usize, op_i: usize) ?FieldRef {
    const tags = tokens.items(.tag);
    var cur = op_i;
    while (cur > min_i) {
        cur -= 1;
        if (tags[cur] != .comment) break;
    }
    if (tags[cur] == .r_bracket) {
        var depth: usize = 1;
        while (cur > min_i and depth > 0) {
            cur -= 1;
            if (tags[cur] == .r_bracket) depth += 1 else if (tags[cur] == .l_bracket) depth -= 1;
        }
        while (cur > min_i) {
            cur -= 1;
            if (tags[cur] != .comment) break;
        }
    }
    if (!tu.isWordTag(tags[cur]) or cur < min_i + 2) return null;
    if (tags[cur - 1] == .dot and tags[cur - 2] == .ident) {
        return .{ .base = lexer.sliceOf(source, tokens, cur - 2), .field = lexer.sliceOf(source, tokens, cur) };
    }
    return null;
}
