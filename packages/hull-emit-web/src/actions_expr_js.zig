//! Action statement & expression JS emitter (`actions_expr_js.zig`).
//! Imported by `actions_js.zig`. Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, and `slab_ir`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const u = @import("emit_util.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const df = ir_mod.dataflow;
const isWordTag = ir_mod.tok_util.isWordTag;

pub fn emitBlock(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    tokens: *const TokenList,
    tags: []const Tag,
    start: usize,
    limit: usize,
    act: *const df.ActionIr,
    ir: *const ir_mod.IrModule,
    locals: *std.ArrayList([]const u8),
    card_table: []const u8,
) std.mem.Allocator.Error!void {
    var i = start;
    while (i < limit) {
        i = u.skipComments(tags, i, limit);
        if (i >= limit) break;

        if (tags[i] == .kw_match) {
            const brace = u.findToken(tags, i + 1, limit, .l_brace) orelse break;
            const close = u.findMatchingBrace(tags, brace, limit) orelse break;
            try out.appendSlice(gpa, "      {const _sl=allocSlot(t);if(_sl>=0){if(t.title_len&&p!=null)t.title_len[_sl]=+p;d|=DIRTY_COUNTS|DIRTY_ORDER|DIRTY_WINDOW;}}\n");
            i = close + 1;
            continue;
        }
        if (tags[i] == .kw_emit or tags[i] == .kw_return) {
            i = u.advanceToNextLine(source, tokens, tags, i + 1, limit);
            continue;
        }
        if (tags[i] == .kw_optimistic) {
            const brace = u.skipComments(tags, i + 1, limit);
            if (brace < limit and tags[brace] == .l_brace) {
                const close = u.findMatchingBrace(tags, brace, limit) orelse break;
                try emitBlock(gpa, out, source, tokens, tags, brace + 1, close, act, ir, locals, card_table);
                i = close + 1;
                continue;
            }
        }
        if (tags[i] == .kw_for or tags[i] == .kw_each) {
            const vtok = u.skipComments(tags, i + 1, limit);
            const in_tok = u.skipComments(tags, vtok + 1, limit);
            const brace = u.findToken(tags, in_tok + 1, limit, .l_brace) orelse break;
            const close = u.findMatchingBrace(tags, brace, limit) orelse break;
            if (vtok < limit and in_tok < brace and tags[in_tok] == .kw_in) {
                const vname = lexer.sliceOf(source, tokens, vtok);
                const dd = u.findToken(tags, in_tok + 1, brace, .dot_dot);
                try u.appendFmt(gpa, out, "      for(let {s}=", .{vname});
                if (dd) |dpos| {
                    try emitJsExpr(gpa, out, source, tokens, tags, in_tok + 1, dpos, act, ir, locals.items);
                    try u.appendFmt(gpa, out, ";{s}<", .{vname});
                    try emitJsExpr(gpa, out, source, tokens, tags, dpos + 1, brace, act, ir, locals.items);
                    try u.appendFmt(gpa, out, ";{s}++){{\n", .{vname});
                } else {
                    try u.appendFmt(gpa, out, "0;{s}<t.count;{s}++){{\n", .{ vname, vname });
                }
                try locals.append(gpa, vname);
                try emitBlock(gpa, out, source, tokens, tags, brace + 1, close, act, ir, locals, card_table);
                try out.appendSlice(gpa, "      }\n");
            }
            i = close + 1;
            continue;
        }
        if (tags[i] == .kw_if) {
            const brace = u.findToken(tags, i + 1, limit, .l_brace) orelse break;
            const close = u.findMatchingBrace(tags, brace, limit) orelse break;
            try out.appendSlice(gpa, "      if(");
            try emitJsExpr(gpa, out, source, tokens, tags, i + 1, brace, act, ir, locals.items);
            try out.appendSlice(gpa, "){\n");
            try emitBlock(gpa, out, source, tokens, tags, brace + 1, close, act, ir, locals, card_table);
            try out.appendSlice(gpa, "      }");
            var next_i = u.skipComments(tags, close + 1, limit);
            if (next_i < limit and tags[next_i] == .kw_else) {
                const eb = u.skipComments(tags, next_i + 1, limit);
                if (eb < limit and tags[eb] == .l_brace) {
                    const ec = u.findMatchingBrace(tags, eb, limit) orelse break;
                    try out.appendSlice(gpa, "else{\n");
                    try emitBlock(gpa, out, source, tokens, tags, eb + 1, ec, act, ir, locals, card_table);
                    try out.appendSlice(gpa, "      }");
                    next_i = ec + 1;
                }
            }
            try out.append(gpa, '\n');
            i = next_i;
            continue;
        }
        if (tags[i] == .kw_let) {
            const n_i = u.skipComments(tags, i + 1, limit);
            const eq_i = u.skipComments(tags, n_i + 1, limit);
            if (eq_i < limit and tags[eq_i] == .eq) {
                const vname = lexer.sliceOf(source, tokens, n_i);
                const es = u.skipComments(tags, eq_i + 1, limit);
                const le = u.advanceToNextLine(source, tokens, tags, es, limit);
                try locals.append(gpa, vname);
                try u.appendFmt(gpa, out, "      const {s}=", .{vname});
                try emitJsExpr(gpa, out, source, tokens, tags, es, le, act, ir, locals.items);
                try out.appendSlice(gpa, ";\n");
                i = le;
                continue;
            }
        }
        if (tags[i] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "touch")) {
            const lp = u.skipComments(tags, i + 1, limit);
            if (lp < limit and tags[lp] == .l_paren) {
                const rp = u.findMatchingParen(tags, lp, limit) orelse limit;
                const comma = u.findToken(tags, lp + 1, rp, .comma);
                try out.appendSlice(gpa, "      touchSlot(t,");
                if (comma) |cpos| {
                    try emitJsExpr(gpa, out, source, tokens, tags, cpos + 1, rp, act, ir, locals.items);
                } else try out.append(gpa, '0');
                try out.appendSlice(gpa, ");\n");
                i = rp + 1;
                continue;
            }
        }
        if (tags[i] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "sort")) {
            const lp = u.skipComments(tags, i + 1, limit);
            if (lp < limit and tags[lp] == .l_paren) {
                const rp = u.findMatchingParen(tags, lp, limit) orelse limit;
                var sort_col: []const u8 = "priority";
                var sort_desc = false;
                if (ir.findTable(act.target_table)) |tbl| {
                    for (tbl.indexes.items) |ix| {
                        if (ix.order_col.len > 0) {
                            sort_col = ix.order_col;
                            sort_desc = ix.order_desc;
                            break;
                        }
                    }
                }
                try u.appendFmt(gpa, out, "      sortIndex(t,\"{s}\",{s});\n", .{ sort_col, if (sort_desc) "true" else "false" });
                i = rp + 1;
                continue;
            }
        }
        if (tags[i] == .ident) {
            const lhs = lexer.sliceOf(source, tokens, i);
            const target_tbl_opt = resolveActionTableParam(act, ir, lhs);
            if (target_tbl_opt != null and i + 2 < limit and tags[i + 1] == .dot and isWordTag(tags[i + 2])) {
                const target_tbl = target_tbl_opt.?;
                const is_primary = std.mem.eql(u8, lhs, act.target_param);
                const fname = lexer.sliceOf(source, tokens, i + 2);
                const le = u.advanceToNextLine(source, tokens, tags, i, limit);
                var op_i = i + 3;
                var idx_s: ?usize = null;
                var idx_e: ?usize = null;
                if (op_i < le and tags[op_i] == .l_bracket) {
                    if (u.findToken(tags, op_i + 1, le, .r_bracket)) |rb| {
                        idx_s = op_i + 1;
                        idx_e = rb;
                        op_i = rb + 1;
                    }
                }
                op_i = u.skipComments(tags, op_i, le);
                if (op_i < le and isAssignOp(tags[op_i])) {
                    const is_card_arr = idx_s != null and card_table.len > 0 and std.mem.eql(u8, target_tbl.name, card_table);
                    if (is_card_arr) {
                        try out.appendSlice(gpa, "      {const _ci=");
                        try emitJsExpr(gpa, out, source, tokens, tags, idx_s.?, idx_e.?, act, ir, locals.items);
                        try emitTableRef(gpa, out, target_tbl.name, is_primary);
                        try u.appendFmt(gpa, out, ".{s}[_ci]{s}", .{ fname, assignOpStr(tags[op_i]) });
                        try emitJsExpr(gpa, out, source, tokens, tags, op_i + 1, le, act, ir, locals.items);
                        try out.appendSlice(gpa, ";markCardDirty(_ci);}\n");
                    } else {
                        try emitTableRef(gpa, out, target_tbl.name, is_primary);
                        try u.appendFmt(gpa, out, ".{s}[", .{fname});
                        if (idx_s) |is| try emitJsExpr(gpa, out, source, tokens, tags, is, idx_e.?, act, ir, locals.items) else try out.append(gpa, '0');
                        try u.appendFmt(gpa, out, "]{s}", .{assignOpStr(tags[op_i])});
                        const rhs_s = u.skipComments(tags, op_i + 1, le);
                        if (!(tags[op_i] == .eq and idx_s == null and try emitTypedScalarParam(gpa, out, source, tokens, tags, rhs_s, le, act, ir, locals.items, target_tbl, fname))) {
                            try emitJsExpr(gpa, out, source, tokens, tags, op_i + 1, le, act, ir, locals.items);
                        }
                        try out.append(gpa, ';');
                    }
                    if (!is_primary) {
                        const fm = df.fieldDirtyMask(target_tbl, fname);
                        const mask: u32 = if (fm != 0) fm else 1;
                        try u.appendFmt(gpa, out, "TABLES[\"{s}\"].dirty0|={d};TABLES[\"{s}\"].state_rev++;", .{ target_tbl.name, mask, target_tbl.name });
                    }
                    i = le;
                    continue;
                }
            }
        }
        i = u.advanceToNextLine(source, tokens, tags, i + 1, limit);
    }
}

pub fn emitJsExpr(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    tokens: *const TokenList,
    tags: []const Tag,
    start: usize,
    end: usize,
    act: *const df.ActionIr,
    ir: *const ir_mod.IrModule,
    locals: []const []const u8,
) std.mem.Allocator.Error!void {
    var i = u.skipComments(tags, start, end);
    if (i >= end) {
        try out.append(gpa, '0');
        return;
    }
    if (tags[i] == .kw_not) {
        try out.append(gpa, '(');
        try emitJsExpr(gpa, out, source, tokens, tags, i + 1, end, act, ir, locals);
        try out.appendSlice(gpa, "?0:1)");
        return;
    }
    if (tags[i] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "insert")) {
        const lp = u.skipComments(tags, i + 1, end);
        var ins_tbl: ?*const ir_mod.schema.SlabTable = null;
        var is_prim = true;
        if (lp < end and tags[lp] == .l_paren) {
            const arg = u.skipComments(tags, lp + 1, end);
            if (arg < end and tags[arg] == .ident) {
                const aname = lexer.sliceOf(source, tokens, arg);
                ins_tbl = resolveActionTableParam(act, ir, aname);
                is_prim = std.mem.eql(u8, aname, act.target_param);
            }
        }
        try out.appendSlice(gpa, "({slot:allocSlot(");
        if (ins_tbl) |it| try emitTableRef(gpa, out, it.name, is_prim) else try out.append(gpa, 't');
        try out.appendSlice(gpa, ")})");
        return;
    }
    if (tags[i] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "some")) {
        const lp = u.skipComments(tags, i + 1, end);
        if (lp < end and tags[lp] == .l_paren) {
            const rp = u.findMatchingParen(tags, lp, end) orelse end;
            try emitJsExpr(gpa, out, source, tokens, tags, lp + 1, rp, act, ir, locals);
            return;
        }
    }
    while (i < end) {
        if (tags[i] == .comment) {
            i += 1;
            continue;
        }
        const tok = tags[i];
        switch (tok) {
            .kw_true => { try out.append(gpa, '1'); i += 1; continue; },
            .kw_false => { try out.append(gpa, '0'); i += 1; continue; },
            .kw_none => { try out.appendSlice(gpa, "-1"); i += 1; continue; },
            .kw_and => { try out.appendSlice(gpa, "&&"); i += 1; continue; },
            .kw_or => { try out.appendSlice(gpa, "||"); i += 1; continue; },
            .eq_eq => { try out.appendSlice(gpa, "==="); i += 1; continue; },
            .bang_eq => { try out.appendSlice(gpa, "!=="); i += 1; continue; },
            else => {},
        }
        if (tok == .ident and i + 2 < end and tags[i + 1] == .dot and isWordTag(tags[i + 2])) {
            const lhs = lexer.sliceOf(source, tokens, i);
            const rhs = lexer.sliceOf(source, tokens, i + 2);
            if (lookupEnumOrdinal(ir, lhs, rhs)) |ord| {
                try u.appendFmt(gpa, out, "{d}", .{ord});
                i += 3;
                continue;
            }
            if (std.mem.eql(u8, rhs, "slot")) {
                if (isLocal(locals, lhs)) {
                    try u.appendFmt(gpa, out, "({s}&&typeof {s}==='object'?{s}.slot:+{s})", .{ lhs, lhs, lhs, lhs });
                } else {
                    try out.appendSlice(gpa, "(p&&typeof p==='object'&&p.slot!=null?+p.slot:+p)||0");
                }
                i += 3;
                continue;
            }
            if (resolveActionTableParam(act, ir, lhs)) |rtbl| {
                const is_prim = std.mem.eql(u8, lhs, act.target_param);
                if (i + 3 < end and tags[i + 3] == .l_bracket) {
                    const rb = u.findToken(tags, i + 4, end, .r_bracket) orelse end;
                    try emitTableRef(gpa, out, rtbl.name, is_prim);
                    try u.appendFmt(gpa, out, ".{s}[", .{rhs});
                    try emitJsExpr(gpa, out, source, tokens, tags, i + 4, rb, act, ir, locals);
                    try out.append(gpa, ']');
                    i = @min(rb + 1, end);
                    continue;
                }
                try emitTableRef(gpa, out, rtbl.name, is_prim);
                if (std.mem.eql(u8, rhs, "count") or std.mem.eql(u8, rhs, "state_rev")) {
                    try u.appendFmt(gpa, out, ".{s}", .{rhs});
                } else try u.appendFmt(gpa, out, ".{s}[0]", .{rhs});
                i += 3;
                continue;
            }
        }
        if (tok == .ident) {
            const name = lexer.sliceOf(source, tokens, i);
            if (!isLocal(locals, name)) {
                if (nonTableParamIndex(act, ir, name)) |pidx| {
                    try emitParamRef(gpa, out, act, ir, name, pidx, isStrParam(act, name), isBoolParam(act, name));
                    i += 1;
                    continue;
                }
            }
            try out.appendSlice(gpa, name);
            i += 1;
            continue;
        }
        if (tok == .number) {
            for (lexer.sliceOf(source, tokens, i)) |c| if (c != '_') try out.append(gpa, c);
            i += 1;
            continue;
        }
        try out.appendSlice(gpa, lexer.sliceOf(source, tokens, i));
        i += 1;
    }
}

pub fn emitSwapIdxExpr(gpa: std.mem.Allocator, out: *std.ArrayList(u8), expr: []const u8, act: *const df.ActionIr, ir: *const ir_mod.IrModule) !void {
    if (nonTableParamIndex(act, ir, expr)) |pidx| {
        try u.appendFmt(gpa, out, "(Array.isArray(p)?+p[{d}]:p&&p.{s}!=null?+p.{s}:0)", .{ pidx, expr, expr });
    } else try out.appendSlice(gpa, expr);
}

pub fn lookupEnumOrdinal(ir: *const ir_mod.IrModule, ename: []const u8, vname: []const u8) ?u32 {
    for (ir.enums.items) |e| {
        if (!std.mem.eql(u8, e.name, ename)) continue;
        for (e.variants.items, 0..) |v, ord| if (std.mem.eql(u8, v, vname)) return @intCast(ord);
    }
    return null;
}

pub fn resolveEnumOrRaw(ir: *const ir_mod.IrModule, raw: []const u8) []const u8 {
    if (std.mem.indexOfScalar(u8, raw, '.')) |dot| {
        if (lookupEnumOrdinal(ir, raw[0..dot], raw[dot + 1 ..])) |ord| {
            return switch (ord) {
                0 => "0",
                1 => "1",
                2 => "2",
                3 => "3",
                else => "0",
            };
        }
    }
    return if (raw.len > 0) raw else "0";
}

fn resolveActionTableParam(act: *const df.ActionIr, ir: *const ir_mod.IrModule, name: []const u8) ?*const ir_mod.schema.SlabTable {
    for (act.params.items) |pr| {
        if (std.mem.eql(u8, pr.name, name)) return ir.findTable(pr.type_name);
    }
    return null;
}

fn emitTableRef(gpa: std.mem.Allocator, out: *std.ArrayList(u8), tbl_name: []const u8, is_primary: bool) !void {
    if (is_primary) try out.append(gpa, 't') else try u.appendFmt(gpa, out, "TABLES[\"{s}\"]", .{tbl_name});
}

fn nonTableParamIndex(act: *const df.ActionIr, ir: *const ir_mod.IrModule, name: []const u8) ?usize {
    var idx: usize = 0;
    for (act.params.items) |pr| {
        if (std.mem.eql(u8, pr.name, act.target_param) or ir.findTable(pr.type_name) != null) continue;
        if (std.mem.eql(u8, pr.name, name)) return idx;
        idx += 1;
    }
    return null;
}

fn isStrType(tn: []const u8) bool {
    return std.mem.eql(u8, tn, "Str") or std.mem.eql(u8, tn, "String") or std.mem.eql(u8, tn, "str");
}

fn isStrParam(act: *const df.ActionIr, name: []const u8) bool {
    for (act.params.items) |pr| if (std.mem.eql(u8, pr.name, name)) return isStrType(pr.type_name);
    return false;
}

fn isBoolParam(act: *const df.ActionIr, name: []const u8) bool {
    for (act.params.items) |pr| if (std.mem.eql(u8, pr.name, name)) return std.mem.eql(u8, pr.type_name, "bool");
    return false;
}

fn emitParamRef(gpa: std.mem.Allocator, out: *std.ArrayList(u8), act: *const df.ActionIr, ir: *const ir_mod.IrModule, name: []const u8, pidx: usize, is_str: bool, is_bool: bool) !void {
    if (nonTableParamCount(act, ir) == 1) {
        if (is_str) {
            try out.appendSlice(gpa, "(p!=null?''+p:'')");
        } else if (is_bool) {
            try out.appendSlice(gpa, "(p&&p!=='false'?1:0)");
        } else {
            try out.appendSlice(gpa, "(p&&typeof p==='object'&&p.slot!=null?+p.slot:+p)||0");
        }
    } else if (is_str) {
        try u.appendFmt(gpa, out, "(Array.isArray(p)?''+(p[{d}]??''):p&&p.{s}!=null?''+p.{s}:'')", .{ pidx, name, name });
    } else if (is_bool) {
        try u.appendFmt(gpa, out, "(Array.isArray(p)?(p[{d}]&&p[{d}]!=='false'?1:0):(p&&p.{s}&&p.{s}!=='false'?1:0))", .{ pidx, pidx, name, name });
    } else {
        try u.appendFmt(gpa, out, "(Array.isArray(p)?+p[{d}]:p&&p.{s}!=null?+p.{s}:0)", .{ pidx, name, name });
    }
}

fn emitTypedScalarParam(gpa: std.mem.Allocator, out: *std.ArrayList(u8), source: []const u8, tokens: *const TokenList, tags: []const Tag, start: usize, end: usize, act: *const df.ActionIr, ir: *const ir_mod.IrModule, locals: []const []const u8, tbl: *const ir_mod.schema.SlabTable, fname: []const u8) !bool {
    if (start >= end or tags[start] != .ident or u.skipComments(tags, start + 1, end) < end) return false;
    const name = lexer.sliceOf(source, tokens, start);
    if (isLocal(locals, name)) return false;
    const pidx = nonTableParamIndex(act, ir, name) orelse return false;
    const col = tbl.findColumn(fname);
    const as_str = isStrParam(act, name) or (col != null and isStrType(col.?.type_name));
    const as_bool = !as_str and (isBoolParam(act, name) or (col != null and col.?.elem_type == .bool_t));
    try emitParamRef(gpa, out, act, ir, name, pidx, as_str, as_bool);
    return true;
}

fn nonTableParamCount(act: *const df.ActionIr, ir: *const ir_mod.IrModule) usize {
    var n: usize = 0;
    for (act.params.items) |pr| if (!std.mem.eql(u8, pr.name, act.target_param) and ir.findTable(pr.type_name) == null) {
        n += 1;
    };
    return n;
}

fn isLocal(locals: []const []const u8, name: []const u8) bool {
    for (locals) |l| if (std.mem.eql(u8, l, name)) return true;
    return false;
}

fn isAssignOp(tag: Tag) bool {
    return tag == .eq or tag == .plus_eq or tag == .minus_eq or tag == .caret_eq;
}

fn assignOpStr(tag: Tag) []const u8 {
    return switch (tag) {
        .eq => "=",
        .plus_eq => "+=",
        .minus_eq => "-=",
        .caret_eq => "^=",
        else => "=",
    };
}
