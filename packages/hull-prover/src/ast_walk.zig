//! Thin Layer 1 adapter binding `slab_syntax.ParsedUnit` action declarations to
//! `slab_ir.IrModule` table/column schemas and action params.
//! Zero duplicate lexing/parsing, zero intermediate IR allocations, zero I/O.

const std = @import("std");
const syntax = @import("hull_syntax");
const slab_ir = @import("hull_ir");
const iv = @import("interval.zig");
const report_mod = @import("report.zig");
pub const ts = @import("tok_scan.zig");
pub const tinfo = @import("type_info.zig");

pub const isFloatTypeName = tinfo.isFloatTypeName;
pub const isVec3uComponent = tinfo.isVec3uComponent;
pub const colIsFloat = tinfo.colIsFloat;
pub const tableMetaVal = tinfo.tableMetaVal;
pub const skipVecField = tinfo.skipVecField;
pub const isMultiCharVecSwizzle = tinfo.isMultiCharVecSwizzle;
pub const isFloatBuiltinCall = tinfo.isFloatBuiltinCall;
pub const lookupActionRetType = tinfo.lookupActionRetType;
pub const findActionRetType = tinfo.findActionRetType;
pub const findVaryingStructDecl = tinfo.findVaryingStructDecl;
pub const findVaryingFieldType = tinfo.findVaryingFieldType;
pub const scalarToIntType = tinfo.scalarToIntType;
pub const colIntType = tinfo.colIntType;
pub const colCapacity = tinfo.colCapacity;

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

pub const StructParam = struct {
    param_name: []const u8,
    decl_idx: usize,
};

pub const ExprVal = struct {
    val: iv.AbsVal,
    span: Span,
    is_literal_zero: bool = false,
    is_float: bool = false,
    is_vec3u: bool = false,
    vec3u_var: ?VarId = null,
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
    param_vec3u_mask: report_mod.FloatMask = report_mod.ZERO_FLOAT_MASK,
    var_domain: [MAX_VARS]u32 = [_]u32{0} ** MAX_VARS,
    local_id_vec3u: ?VarId = null,
    wg_size: [3]u32 = .{ 1, 1, 1 },
    is_compute: bool = false,
    skip_race_check: bool = false,
    unbounded_wg: bool = false,
    gid_var_mask: report_mod.FloatMask = report_mod.ZERO_FLOAT_MASK,
    table_params: [16]TableParam = undefined,
    table_param_len: usize = 0,
    struct_params: [8]StructParam = undefined,
    struct_param_len: usize = 0,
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
        // `@builtin(...)` kernels seed hardware-guaranteed ranges (`local_invocation_index`,
        // `local_invocation_id`, `subgroup_invocation_id`, `subgroup_size`) directly.
        if (decls.items(.is_compute)[decl_idx]) {
            act.is_compute = true;
            if (slab_ir.compute_sig.hasComputeBuiltins(unit, decl_idx)) {
                act.skip_race_check = ir_mod.tables.items.len > 0 and slab_ir.compute_sig.hasBarrierOrWorkgroup(ir_mod.tables.items, source, unit, decl_idx);
                const wg = decls.items(.workgroup_size)[decl_idx];
                act.wg_size = wg;
                const wg_total: i64 = @as(i64, wg[0]) * @as(i64, wg[1]) * @as(i64, wg[2]);
                var has_global_or_wid = false;
                var has_local_only = false;
                var pit = slab_ir.compute_sig.params(unit, decl_idx);
                while (pit.next()) |p| {
                    const btok = p.builtin_tok orelse continue;
                    const attr = lexer.sliceOf(source, tokens, btok);
                    const vid = act.findVar(lexer.sliceOf(source, tokens, p.name_tok)) orelse continue;
                    if (std.mem.eql(u8, attr, "global_invocation_id")) {
                        has_global_or_wid = true;
                        act.gid_var_mask[vid >> 6] |= (@as(u64, 1) << @intCast(vid & 63));
                        continue;
                    }
                    if (std.mem.eql(u8, attr, "workgroup_id")) has_global_or_wid = true;
                    const is_local_id = std.mem.eql(u8, attr, "local_invocation_id");
                    const is_local_idx = std.mem.eql(u8, attr, "local_invocation_index");
                    if (is_local_id or is_local_idx) has_local_only = true;
                    const scalar_local_2d = is_local_id and act.var_types[vid] != null and (wg[1] > 1 or wg[2] > 1);
                    if (scalar_local_2d) act.unbounded_wg = true;
                    if (!std.mem.eql(u8, attr, "num_workgroups") and !std.mem.eql(u8, attr, "subgroup_size") and !scalar_local_2d) {
                        act.gid_var_mask[vid >> 6] |= (@as(u64, 1) << @intCast(vid & 63));
                    }
                    if (act.var_types[vid] == null) {
                        if (is_local_id and act.isParamVec3u(vid)) act.local_id_vec3u = vid;
                        continue;
                    }
                    if (is_local_idx and wg_total > 0) {
                        act.param_inits[vid] = iv.AbsVal.fromInterval(iv.Interval.range(0, wg_total - 1));
                        act.var_domain[vid] = @intCast(@min(wg_total, std.math.maxInt(u32)));
                    } else if (is_local_id and wg[0] > 0) {
                        act.param_inits[vid] = iv.AbsVal.fromInterval(iv.Interval.range(0, @as(i64, wg[0]) - 1));
                        if (!scalar_local_2d) act.var_domain[vid] = wg[0];
                    } else if (std.mem.eql(u8, attr, "subgroup_invocation_id")) {
                        act.param_inits[vid] = iv.AbsVal.fromInterval(iv.Interval.range(0, 127));
                    } else if (std.mem.eql(u8, attr, "subgroup_size")) {
                        act.param_inits[vid] = iv.AbsVal.fromInterval(iv.Interval.range(4, 128));
                    }
                }
                if (has_local_only and !has_global_or_wid) act.unbounded_wg = true;
            } else {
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

    inline fn markParamVec3u(self: *ActionView, vid: VarId) void {
        self.param_vec3u_mask[vid >> 6] |= (@as(u64, 1) << @intCast(vid & 63));
    }

    pub inline fn isParamVec3u(self: *const ActionView, vid: VarId) bool {
        return (self.param_vec3u_mask[vid >> 6] & (@as(u64, 1) << @intCast(vid & 63))) != 0;
    }

    pub fn vec3uCompInit(self: *const ActionView, base_vid: VarId, axis: u2) iv.AbsVal {
        if (self.local_id_vec3u == base_vid and self.wg_size[axis] > 0) {
            return iv.AbsVal.fromInterval(iv.Interval.range(0, @as(i64, self.wg_size[axis]) - 1));
        }
        return iv.AbsVal.fromInterval(iv.IntType.u32.range());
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
            if (findVaryingStructDecl(self.unit, tname)) |sdi| {
                if (self.struct_param_len < self.struct_params.len) {
                    self.struct_params[self.struct_param_len] = .{ .param_name = pname, .decl_idx = sdi };
                    self.struct_param_len += 1;
                }
            }
            if (self.internVar(pname, iv.AbsVal.TOP)) |vid| {
                if (isFloatTypeName(tname)) self.markParamFloat(vid);
                if (std.mem.eql(u8, tname, "Vec3u")) self.markParamVec3u(vid);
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
                    if (n < range.end and syntax.isContextualIdent(tags[n])) {
                        _ = self.internVar(lexer.sliceOf(source, tokens, n), iv.AbsVal.BOTTOM);
                        i = n;
                    }
                },
                .kw_for => {
                    const n = ts.skipComments(tags, i + 1, range.end);
                    if (n < range.end and syntax.isContextualIdent(tags[n])) {
                        _ = self.internVar(lexer.sliceOf(source, tokens, n), iv.AbsVal.BOTTOM);
                        i = n;
                    }
                },
                else => if (syntax.isContextualIdent(tags[i])) {
                    const name = lexer.sliceOf(source, tokens, i);
                    const n1 = ts.skipComments(tags, i + 1, range.end);
                    if (n1 < range.end and tags[n1] == .dot) {
                        const n2 = ts.skipComments(tags, n1 + 1, range.end);
                        if (n2 < range.end and tu.isWordTag(tags[n2])) {
                            const n3 = ts.skipComments(tags, n2 + 1, range.end);
                            if (n3 >= range.end or tags[n3] != .l_bracket) {
                                const cname = lexer.sliceOf(source, tokens, n2);
                                const fkey = source[starts[i]..lexer.tokenEnd(source, tags[n2], starts[n2])];
                                if (self.findTableParam(name)) |tbl| {
                                    const col = tbl.findColumn(cname);
                                    const init_v = if (colIntType(col)) |it|
                                        iv.AbsVal.fromInterval(it.range())
                                    else if (col == null)
                                        (tableMetaVal(tbl, cname) orelse iv.AbsVal.TOP)
                                    else
                                        iv.AbsVal.TOP;
                                    if (self.internVar(fkey, init_v)) |vid| {
                                        if (colIsFloat(col)) self.markParamFloat(vid);
                                        if (colIntType(col)) |it| self.var_types[vid] = it;
                                    }
                                } else if (self.findVar(name)) |pvid| {
                                    if (self.isParamVec3u(pvid)) if (isVec3uComponent(cname)) |axis| {
                                        if (self.internVar(fkey, self.vec3uCompInit(pvid, axis))) |vid| self.var_types[vid] = .u32;
                                    };
                                }
                            }
                            i = n2;
                        }
                    } else if (ts.matchAssignOp(source, tokens, n1, range.end) != null) {
                        _ = self.internVar(name, iv.AbsVal.TOP);
                    }
                },
            }
        }
    }

    pub fn findTableParam(self: *const ActionView, name: []const u8) ?*const schema.SlabTable {
        for (self.table_params[0..self.table_param_len]) |tp| {
            if (std.mem.eql(u8, tp.param_name, name)) return tp.table;
        }
        return self.ir_mod.findTable(name);
    }

    pub fn findStructParam(self: *const ActionView, name: []const u8) ?usize {
        for (self.struct_params[0..self.struct_param_len]) |sp| {
            if (std.mem.eql(u8, sp.param_name, name)) return sp.decl_idx;
        }
        return null;
    }

    pub inline fn isDeclaredFloat(self: *const ActionView, vid: VarId) bool {
        return (self.param_float_mask[vid >> 6] & (@as(u64, 1) << @intCast(vid & 63))) != 0;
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

pub fn resolveVarInRange(source: []const u8, tokens: *const TokenList, act: *const ActionView, env: *const Env, range: TokRange) ?VarId {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const r = ts.stripOuterParens(tags, range);
    if (r.isEmpty()) return null;
    if (r.start + 1 == r.end and syntax.isContextualIdent(tags[r.start])) {
        return act.findVar(lexer.sliceOf(source, tokens, r.start));
    }
    if (syntax.isContextualIdent(tags[r.start])) {
        const d = ts.skipComments(tags, r.start + 1, r.end);
        if (d < r.end and tags[d] == .dot) {
            const f = ts.skipComments(tags, d + 1, r.end);
            if (f < r.end and tu.isWordTag(tags[f]) and ts.skipComments(tags, f + 1, r.end) == r.end) {
                const bname = lexer.sliceOf(source, tokens, r.start);
                if (act.findVar(bname)) |pvid| if (act.isParamVec3u(pvid) and !env.isVec3uParam(pvid)) return null;
                const fkey = source[starts[r.start]..lexer.tokenEnd(source, tags[f], starts[f])];
                return act.findVar(fkey);
            }
        }
    }
    return null;
}
