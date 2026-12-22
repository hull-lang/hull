//! Thin Layer 1 adapter binding `slab_syntax.ParsedUnit` action declarations to
//! `slab_ir.IrModule` table/column schemas and action params.
//! Zero duplicate lexing/parsing, zero intermediate IR allocations, zero I/O.

const std = @import("std");
const syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");
const iv = @import("interval.zig");
const report_mod = @import("report.zig");
pub const ts = @import("tok_scan.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const tu = slab_ir.tok_util;
const schema = slab_ir.schema;

pub const MAX_VARS = report_mod.MAX_VARS;
pub const VarId = report_mod.VarId;
pub const Span = report_mod.Span;
pub const Env = report_mod.Env;
pub const TokRange = ts.TokRange;

pub const TableParam = struct {
    param_name: []const u8,
    table: *const schema.SlabTable,
};

pub const ExprVal = struct {
    val: iv.AbsVal,
    span: Span,
    is_literal_zero: bool = false,
    is_float: bool = false,
    int_ty: ?iv.IntType = null,
    complete: bool = true,
};

pub const ActionView = struct {
    name: []const u8,
    span: Span,
    ir_mod: *const slab_ir.IrModule,
    unit: *const syntax.ParsedUnit,
    var_count: u16 = 0,
    result_var: VarId = 0,
    var_names: [MAX_VARS][]const u8 = [_][]const u8{""} ** MAX_VARS,
    var_types: [MAX_VARS]?iv.IntType = [_]?iv.IntType{null} ** MAX_VARS,
    param_inits: [MAX_VARS]iv.AbsVal = [_]iv.AbsVal{iv.AbsVal.BOTTOM} ** MAX_VARS,
    param_float_mask: report_mod.FloatMask = report_mod.ZERO_FLOAT_MASK,
    is_compute: bool = false,
    gid_var_mask: report_mod.FloatMask = report_mod.ZERO_FLOAT_MASK,
    table_params: [16]TableParam = undefined,
    table_param_len: usize = 0,
    ret_type: ?iv.IntType = null,
    requires: [8]TokRange = undefined,
    requires_len: usize = 0,
    ensures: [8]TokRange = undefined,
    ensures_len: usize = 0,
    body: TokRange = TokRange.EMPTY,

    pub fn fromDecl(
        source: []const u8,
        unit: *const syntax.ParsedUnit,
        ir_mod: *const slab_ir.IrModule,
        decl_idx: usize,
        action_ir: ?*const slab_ir.dataflow.ActionIr,
    ) ActionView {
        const tokens = &unit.tokens;
        const tags = tokens.items(.tag);
        const decls = &unit.parse.decls;
        const name_tok: usize = decls.items(.name_tok)[decl_idx];
        const body_start: usize = decls.items(.body_start_tok)[decl_idx];
        const end_tok: usize = decls.items(.end_tok)[decl_idx];

        var act: ActionView = .{
            .name = unit.pool.slice(decls.items(.name_id)[decl_idx]),
            .span = ts.spanOfTok(source, tokens, name_tok),
            .ir_mod = ir_mod,
            .unit = unit,
            .body = if (body_start < end_tok) .{ .start = body_start + 1, .end = end_tok -| 1 } else TokRange.EMPTY,
        };

        if (action_ir) |air| {
            for (air.params.items) |p| act.bindParam(ir_mod, p.name, p.type_name);
        } else {
            act.scanHeaderParams(source, tokens, ir_mod, name_tok + 1, body_start);
        }

        // `@compute` functions emit an automatic `if (gid >= primary_table._len) { return; }`
        // guard on both WGSL and Wasm32, soundly bounding `gid` to `[0, primary_cap - 1]`.
        // A 2D or 3D kernel has no guard, so its ids keep the full type range.
        if (decls.items(.is_compute)[decl_idx]) {
            act.is_compute = true;
            var gid_seen: u8 = 0;
            for (0..act.var_count) |vi| {
                if (act.var_types[vi] == null) continue;
                act.gid_var_mask[vi >> 6] |= (@as(u64, 1) << @intCast(vi & 63));
                gid_seen += 1;
                if (gid_seen >= 3) break;
            }
            if (slab_ir.compute_sig.guardTable(ir_mod.tables.items, source, unit, decl_idx)) |ti| {
                const cap = ir_mod.tables.items[ti].capacity;
                for (0..act.var_count) |vi| {
                    if (act.var_types[vi] == null) continue;
                    act.param_inits[vi] = iv.AbsVal.fromInterval(iv.Interval.range(0, @as(i64, cap) - 1));
                    break;
                }
            }
        }

        var hi = ts.skipComments(tags, name_tok + 1, body_start);
        if (hi < body_start and tags[hi] == .l_paren) {
            hi = (tu.findMatchingParen(tags, hi, body_start) orelse body_start) + 1;
        }
        while (hi < body_start) {
            hi = ts.skipComments(tags, hi, body_start);
            if (hi >= body_start) break;
            switch (tags[hi]) {
                .arrow => {
                    const ti = ts.skipComments(tags, hi + 1, body_start);
                    if (ti < body_start and tu.isWordTag(tags[ti])) {
                        act.ret_type = iv.IntType.fromSlice(lexer.sliceOf(source, tokens, ti));
                        hi = ti + 1;
                    } else hi += 1;
                },
                .kw_requires => {
                    const cs = ts.skipComments(tags, hi + 1, body_start);
                    const ce = ts.findClauseEnd(tags, cs, body_start);
                    if (act.requires_len < act.requires.len) {
                        act.requires[act.requires_len] = ts.trimRange(tags, .{ .start = cs, .end = ce });
                        act.requires_len += 1;
                    }
                    hi = ce;
                },
                .kw_ensures => {
                    const cs = ts.skipComments(tags, hi + 1, body_start);
                    const ce = ts.findClauseEnd(tags, cs, body_start);
                    if (act.ensures_len < act.ensures.len) {
                        act.ensures[act.ensures_len] = ts.trimRange(tags, .{ .start = cs, .end = ce });
                        act.ensures_len += 1;
                    }
                    hi = ce;
                },
                .kw_effects => hi = ts.findClauseEnd(tags, hi + 1, body_start),
                else => hi += 1,
            }
        }

        act.result_var = act.internVar("result", if (act.ensures_len > 0) iv.AbsVal.TOP else iv.AbsVal.BOTTOM) orelse 0;
        for (act.requires[0..act.requires_len]) |r| act.preScanVars(source, tokens, r);
        for (act.ensures[0..act.ensures_len]) |r| act.preScanVars(source, tokens, r);
        act.preScanVars(source, tokens, act.body);
        return act;
    }

    inline fn markParamFloat(self: *ActionView, vid: VarId) void {
        self.param_float_mask[vid >> 6] |= (@as(u64, 1) << @intCast(vid & 63));
    }

    fn bindParam(self: *ActionView, ir_mod: *const slab_ir.IrModule, pname: []const u8, tname: []const u8) void {
        if (ir_mod.findTable(tname)) |tbl| {
            if (self.table_param_len < self.table_params.len) {
                self.table_params[self.table_param_len] = .{ .param_name = pname, .table = tbl };
                self.table_param_len += 1;
            }
        } else if (iv.IntType.fromSlice(tname)) |it| {
            if (self.internVar(pname, it.paramVal())) |vid| self.var_types[vid] = it;
        } else {
            if (self.internVar(pname, iv.AbsVal.TOP)) |vid| {
                if (isFloatTypeName(tname)) self.markParamFloat(vid);
            }
        }
    }

    fn scanHeaderParams(self: *ActionView, source: []const u8, tokens: *const TokenList, ir_mod: *const slab_ir.IrModule, start: usize, limit: usize) void {
        const tags = tokens.items(.tag);
        const lp = ts.skipComments(tags, start, limit);
        if (lp >= limit or tags[lp] != .l_paren) return;
        const rp = tu.findMatchingParen(tags, lp, limit) orelse limit;
        var i = lp + 1;
        var depth: usize = 0;
        while (i < rp) : (i += 1) {
            if (tags[i] == .l_paren or tags[i] == .l_bracket) {
                depth += 1;
            } else if (tags[i] == .r_paren or tags[i] == .r_bracket) {
                depth -|= 1;
            } else if (depth == 0 and tu.isWordTag(tags[i])) {
                const c = ts.skipComments(tags, i + 1, rp);
                if (c < rp and tags[c] == .colon) {
                    var t = ts.skipComments(tags, c + 1, rp);
                    if (t < rp and tags[t] == .kw_mut) t = ts.skipComments(tags, t + 1, rp);
                    if (t < rp and tags[t] == .question) t = ts.skipComments(tags, t + 1, rp);
                    if (t < rp and tu.isWordTag(tags[t])) {
                        self.bindParam(ir_mod, lexer.sliceOf(source, tokens, i), lexer.sliceOf(source, tokens, t));
                        i = t;
                    }
                }
            }
        }
    }

    fn preScanVars(self: *ActionView, source: []const u8, tokens: *const TokenList, range: TokRange) void {
        const tags = tokens.items(.tag);
        const starts = tokens.items(.start);
        var i = range.start;
        while (i < range.end) : (i += 1) {
            switch (tags[i]) {
                .comment => {},
                .kw_let, .kw_mut => {
                    const is_let = tags[i] == .kw_let;
                    var n = ts.skipComments(tags, i + 1, range.end);
                    if (is_let and n < range.end and tags[n] == .kw_mut) n = ts.skipComments(tags, n + 1, range.end);
                    if (n < range.end and tags[n] == .ident) {
                        if (self.internVar(lexer.sliceOf(source, tokens, n), iv.AbsVal.BOTTOM)) |vid| {
                            const col = ts.skipComments(tags, n + 1, range.end);
                            if (col < range.end and tags[col] == .colon) {
                                const ty_i = ts.skipComments(tags, col + 1, range.end);
                                if (ty_i < range.end and tu.isWordTag(tags[ty_i])) {
                                    const tslice = lexer.sliceOf(source, tokens, ty_i);
                                    if (iv.IntType.fromSlice(tslice)) |it| {
                                        self.var_types[vid] = it;
                                    } else if (isFloatTypeName(tslice)) {
                                        self.markParamFloat(vid);
                                    }
                                }
                            }
                        }
                        i = n;
                    }
                },
                .kw_for => {
                    const n = ts.skipComments(tags, i + 1, range.end);
                    if (n < range.end and tags[n] == .ident) {
                        _ = self.internVar(lexer.sliceOf(source, tokens, n), iv.AbsVal.BOTTOM);
                        i = n;
                    }
                },
                .ident => {
                    const name = lexer.sliceOf(source, tokens, i);
                    const n1 = ts.skipComments(tags, i + 1, range.end);
                    if (n1 < range.end and tags[n1] == .dot) {
                        const n2 = ts.skipComments(tags, n1 + 1, range.end);
                        if (n2 < range.end and tu.isWordTag(tags[n2])) {
                            const n3 = ts.skipComments(tags, n2 + 1, range.end);
                            if (n3 >= range.end or tags[n3] != .l_bracket) {
                                if (self.findTableParam(name)) |tbl| {
                                    const fkey = source[starts[i]..lexer.tokenEnd(source, tags[n2], starts[n2])];
                                    const cname = lexer.sliceOf(source, tokens, n2);
                                    const col = tbl.findColumn(cname);
                                    const init_v = if (colIntType(col)) |it|
                                        iv.AbsVal.fromInterval(it.range())
                                    else if (col == null)
                                        (tableMetaVal(tbl, cname) orelse iv.AbsVal.TOP)
                                    else
                                        iv.AbsVal.TOP;
                                    if (self.internVar(fkey, init_v)) |vid| {
                                        if (colIsFloat(col)) self.markParamFloat(vid);
                                    }
                                }
                            }
                            i = n2;
                        }
                    } else if (ts.matchAssignOp(source, tokens, n1, range.end) != null) {
                        _ = self.internVar(name, iv.AbsVal.TOP);
                    }
                },
                else => {},
            }
        }
    }

    pub fn findTableParam(self: *const ActionView, name: []const u8) ?*const schema.SlabTable {
        for (self.table_params[0..self.table_param_len]) |tp| {
            if (std.mem.eql(u8, tp.param_name, name)) return tp.table;
        }
        return self.ir_mod.findTable(name);
    }

    pub fn findVar(self: *const ActionView, name: []const u8) ?VarId {
        for (0..self.var_count) |i| {
            if (std.mem.eql(u8, self.var_names[i], name)) return @intCast(i);
        }
        return null;
    }

    pub inline fn isGidVar(self: *const ActionView, vid: VarId) bool {
        return (self.gid_var_mask[vid >> 6] & (@as(u64, 1) << @intCast(vid & 63))) != 0;
    }

    pub fn internVar(self: *ActionView, name: []const u8, init_val: iv.AbsVal) ?VarId {
        if (self.findVar(name)) |id| return id;
        if (self.var_count >= MAX_VARS) return null;
        const id = self.var_count;
        self.var_count += 1;
        self.var_names[id] = name;
        self.param_inits[id] = init_val;
        return id;
    }
};

pub fn isFloatTypeName(name: []const u8) bool {
    const names = [_][]const u8{ "f32", "f64", "Vec2", "Vec3", "Vec4", "Quat", "Mat4", "Aabb" };
    for (names) |n| if (std.mem.eql(u8, name, n)) return true;
    return false;
}

pub fn colIsFloat(col: ?*const schema.ColumnSpec) bool {
    const c = col orelse return false;
    return switch (c.elem_type) {
        .f32_t, .f64_t, .vec2_t, .vec3_t, .vec4_t, .quat_t, .mat4_t, .aabb_t => true,
        else => false,
    };
}

pub fn tableMetaVal(tbl: *const schema.SlabTable, field: []const u8) ?iv.AbsVal {
    if (std.mem.eql(u8, field, "len") or std.mem.eql(u8, field, "count")) {
        return iv.AbsVal.fromInterval(iv.Interval.range(0, @intCast(tbl.capacity)));
    }
    if (std.mem.eql(u8, field, "cap")) return iv.AbsVal.constVal(@intCast(tbl.capacity));
    return null;
}

pub fn skipVecField(tags: []const lexer.Tag, pos: usize, limit: usize) ?usize {
    if (pos >= limit or tags[pos] != .dot) return null;
    const f = ts.skipComments(tags, pos + 1, limit);
    return if (f < limit and tu.isWordTag(tags[f])) f else null;
}

pub fn isFloatBuiltinCall(name: []const u8) bool {
    const fns = [_][]const u8{
        "f32", "f64", "sin", "cos", "tan", "asin", "acos", "atan", "atan2",
        "sqrt", "exp", "ln", "log", "log2", "pow", "floor", "ceil", "round",
        "fract", "sign", "lerp", "mix", "smoothstep", "fma", "hypot", "rand_f32",
    };
    for (fns) |f| if (std.mem.eql(u8, name, f)) return true;
    return false;
}

pub fn findActionRetType(source: []const u8, unit: *const syntax.ParsedUnit, name: []const u8) ?[]const u8 {
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const name_toks = decls.items(.name_tok);
    const body_starts = decls.items(.body_start_tok);
    const tags = unit.tokens.items(.tag);
    for (kinds, name_ids, name_toks, body_starts) |k, nid, nt, bs| {
        if (k != .action or !std.mem.eql(u8, unit.pool.slice(nid), name)) continue;
        var hi = ts.skipComments(tags, nt + 1, bs);
        if (hi < bs and tags[hi] == .l_paren) hi = (tu.findMatchingParen(tags, hi, bs) orelse bs) + 1;
        while (hi < bs) : (hi += 1) {
            if (tags[hi] == .arrow) {
                const ti = ts.skipComments(tags, hi + 1, bs);
                if (ti < bs and tu.isWordTag(tags[ti])) return lexer.sliceOf(source, &unit.tokens, ti);
                return null;
            }
        }
        return null;
    }
    return null;
}

pub fn scalarToIntType(st: schema.ScalarType) ?iv.IntType {
    return switch (st) {
        .u8_t => .u8,
        .i8_t => .i8,
        .u16_t => .u16,
        .i16_t => .i16,
        .u32_t => .u32,
        .i32_t => .i32,
        .u64_t => .u64,
        .i64_t => .i64,
        else => null,
    };
}

pub fn colIntType(col: ?*const schema.ColumnSpec) ?iv.IntType {
    return if (col) |c| scalarToIntType(c.elem_type) else null;
}

pub fn colCapacity(tbl: ?*const schema.SlabTable, col: ?*const schema.ColumnSpec) i64 {
    if (col) |c| if (c.kind == .array) return @intCast(c.len);
    if (tbl) |t| return @intCast(t.capacity);
    return 0;
}

pub fn resolveVarInRange(source: []const u8, tokens: *const TokenList, act: *const ActionView, range: TokRange) ?VarId {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const r = ts.stripOuterParens(tags, range);
    if (r.isEmpty()) return null;
    if (r.start + 1 == r.end and tags[r.start] == .ident) {
        return act.findVar(lexer.sliceOf(source, tokens, r.start));
    }
    if (tags[r.start] == .ident) {
        const d = ts.skipComments(tags, r.start + 1, r.end);
        if (d < r.end and tags[d] == .dot) {
            const f = ts.skipComments(tags, d + 1, r.end);
            if (f < r.end and tu.isWordTag(tags[f]) and ts.skipComments(tags, f + 1, r.end) == r.end) {
                const fkey = source[starts[r.start]..lexer.tokenEnd(source, tags[f], starts[f])];
                return act.findVar(fkey);
            }
        }
    }
    return null;
}
