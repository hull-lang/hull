//! Top-level `.hull` `action`/`fn` signature & parameter collection for Wasm32 programs.
//! Pure Layer 1: imports ONLY `std`, `hull_syntax`, `hull_ir`, and `wasm_prog_ir.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const pir = @import("wasm_prog_ir.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const ProgFunc = pir.ProgFunc;
const SlabType = pir.SlabType;

/// Returns true if `unit` contains at least one top-level `action` or `fn` declaration with a `{ ... }` body.
pub fn hasProgramFunctions(source: []const u8, unit: *const syntax.ParsedUnit) bool {
    const tags = unit.tokens.items(.tag);
    var depth: usize = 0;
    var i: usize = 0;
    while (i < tags.len and tags[i] != .eof) : (i += 1) {
        if (tags[i] == .l_brace) {
            depth += 1;
            continue;
        }
        if (tags[i] == .r_brace) {
            depth -|= 1;
            continue;
        }
        if (depth == 0) {
            if (tags[i] == .kw_action) return true;
            if (tags[i] == .ident and std.mem.eql(u8, lexer.sliceOf(source, &unit.tokens, i), "fn")) {
                const nxt = pir.skipComments(tags, i + 1, tags.len);
                if (nxt < tags.len and tags[nxt] == .ident) return true;
            }
        }
    }
    return false;
}

const FnPrefix = struct { is_pub: bool = false, is_shared: bool = false, is_compute: bool = false, is_render: bool = false };

fn scanFnPrefix(source: []const u8, tokens: *const TokenList, pos: usize) FnPrefix {
    const tags = tokens.items(.tag);
    var res: FnPrefix = .{};
    var i = pos;
    var steps: usize = 0;
    while (i > 0 and steps < 6) {
        i -= 1;
        if (tags[i] == .comment) continue;
        if (tags[i] == .kw_pub) {
            res.is_pub = true;
            steps += 1;
        } else if (tags[i] == .r_paren) {
            var depth: usize = 1;
            while (i > 0 and depth > 0) {
                i -= 1;
                if (tags[i] == .r_paren) depth += 1 else if (tags[i] == .l_paren) depth -= 1;
            }
            while (i > 0 and tags[i - 1] == .comment) : (i -= 1) {}
            if (i > 0 and tags[i - 1] == .annotation) {
                const ann = lexer.sliceOf(source, tokens, i - 1);
                if (std.mem.eql(u8, ann, "@compute")) {
                    i -= 1;
                    res.is_compute = true;
                    steps += 1;
                } else if (std.mem.eql(u8, ann, "@tune")) {
                    i -= 1;
                    steps += 1;
                } else break;
            } else break;
        } else if (tags[i] == .annotation) {
            const ann = lexer.sliceOf(source, tokens, i);
            if (std.mem.eql(u8, ann, "@shared")) {
                res.is_shared = true;
                steps += 1;
            } else if (std.mem.eql(u8, ann, "@diff")) {
                steps += 1;
            } else if (std.mem.eql(u8, ann, "@compute")) {
                res.is_compute = true;
                steps += 1;
            } else if (std.mem.eql(u8, ann, "@tune")) {
                steps += 1;
            } else if (std.mem.eql(u8, ann, "@vertex") or std.mem.eql(u8, ann, "@fragment") or std.mem.eql(u8, ann, "@gpu_fn")) {
                res.is_render = true;
                steps += 1;
            } else break;
        } else break;
    }
    return res;
}

/// Scans top-level `action` and `fn` declarations from `unit.tokens`.
pub fn collectFunctions(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir_mod: *const ir.IrModule,
) !std.ArrayList(ProgFunc) {
    var funcs: std.ArrayList(ProgFunc) = .empty;
    errdefer {
        for (funcs.items) |*f| f.deinit(gpa);
        funcs.deinit(gpa);
    }

    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    var i: usize = 0;
    var depth: usize = 0;

    while (i < tags.len and tags[i] != .eof) : (i += 1) {
        if (tags[i] == .l_brace) {
            depth += 1;
            continue;
        }
        if (tags[i] == .r_brace) {
            depth -|= 1;
            continue;
        }
        if (depth != 0) continue;

        const is_action = tags[i] == .kw_action;
        const is_fn = !is_action and tags[i] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "fn");
        if (!is_action and !is_fn) continue;

        const prefix = scanFnPrefix(source, tokens, i);
        if (prefix.is_render) continue;
        const name_i = pir.skipComments(tags, i + 1, tags.len);
        if (name_i >= tags.len or tags[name_i] != .ident) continue;
        const name = lexer.sliceOf(source, tokens, name_i);

        var hi = pir.skipComments(tags, name_i + 1, tags.len);
        var p_start: usize = 0;
        var p_end: usize = 0;
        var has_parens = false;
        var ret_type: SlabType = .void_t;
        var ret_is_handle = false;
        var ret_handle_target: ?[]const u8 = null;
        var ret_enum_name: ?[]const u8 = null;
        var ret_is_vec = false;
        var body_open: ?usize = null;

        while (hi < tags.len and tags[hi] != .eof) : (hi += 1) {
            if (tags[hi] == .l_paren and !has_parens) {
                const rp = pir.findMatching(tags, hi, tags.len, .l_paren, .r_paren) orelse break;
                p_start = hi + 1;
                p_end = rp;
                has_parens = true;
                hi = rp;
            } else if (tags[hi] == .arrow) {
                var rt = pir.skipComments(tags, hi + 1, tags.len);
                if (rt < tags.len and tags[rt] == .question) rt = pir.skipComments(tags, rt + 1, tags.len);
                if (rt < tags.len and pir.isWordTag(tags[rt])) {
                    const rt_name = lexer.sliceOf(source, tokens, rt);
                    ret_is_handle = std.mem.eql(u8, rt_name, "Handle");
                    ret_enum_name = findEnumName(ir_mod, rt_name);
                    ret_type = if (ret_enum_name != null) .u32_t else pir.parseScalarTypeName(rt_name);
                    ret_is_vec = pir.isVectorTypeName(rt_name);
                    hi = rt;
                    const after_rt = pir.skipComments(tags, rt + 1, tags.len);
                    if (ret_is_handle and after_rt < tags.len and tags[after_rt] == .l_paren) {
                        const inner = pir.skipComments(tags, after_rt + 1, tags.len);
                        if (inner < tags.len and pir.isWordTag(tags[inner])) ret_handle_target = lexer.sliceOf(source, tokens, inner);
                        if (pir.findMatching(tags, after_rt, tags.len, .l_paren, .r_paren)) |rp| hi = rp;
                    }
                }
            } else if (tags[hi] == .l_brace) {
                body_open = hi;
                break;
            }
        }
        const open_tok = body_open orelse continue;
        const close_tok = pir.findMatching(tags, open_tok, tags.len, .l_brace, .r_brace) orelse continue;

        var pf: ProgFunc = .{
            .name = name,
            .is_action = is_action,
            .is_pub = prefix.is_pub,
            .is_shared = prefix.is_shared,
            .is_compute = prefix.is_compute,
            .tune_spec = tuneSpecForNameTok(unit, name_i),
            .guard_table_idx = if (prefix.is_compute) guardTableIdx(source, unit, ir_mod, name_i) else null,
            .has_vec_sig = ret_is_vec,
            .ret_is_handle = ret_is_handle,
            .ret_handle_target = ret_handle_target,
            .ret_enum_name = ret_enum_name,
            .wasm_func_idx = @intCast(funcs.items.len),
            .ret_type = ret_type,
            .name_tok = @intCast(name_i),
            .body_start_tok = @intCast(open_tok),
            .end_tok = @intCast(close_tok + 1),
        };
        errdefer pf.deinit(gpa);

        if (has_parens) {
            try parseFuncParams(gpa, source, tokens, p_start, p_end, ir_mod, &pf);
        }
        try funcs.append(gpa, pf);
        i = close_tok;
    }

    return funcs;
}

fn findEnumName(ir_mod: *const ir.IrModule, name: []const u8) ?[]const u8 {
    for (ir_mod.enums.items) |*e| {
        if (std.mem.eql(u8, e.name, name)) return e.name;
    }
    return null;
}

fn guardTableIdx(source: []const u8, unit: *const syntax.ParsedUnit, ir_mod: *const ir.IrModule, name_tok: usize) ?u32 {
    const decl_idx = std.mem.indexOfScalar(u32, unit.parse.decls.items(.name_tok), @intCast(name_tok)) orelse return null;
    const table_idx = ir.compute_sig.guardTable(ir_mod.tables.items, source, unit, decl_idx) orelse return null;
    return @intCast(table_idx);
}

fn tuneSpecForNameTok(unit: *const syntax.ParsedUnit, name_tok: usize) syntax.ast.TuneSpec {
    const decl_idx = std.mem.indexOfScalar(u32, unit.parse.decls.items(.name_tok), @intCast(name_tok)) orelse return .{};
    return unit.parse.decls.items(.tune)[decl_idx];
}

fn parseFuncParams(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    ir_mod: *const ir.IrModule,
    pf: *ProgFunc,
) !void {
    const tags = tokens.items(.tag);
    var i = start;
    var pdepth: usize = 0;
    while (i < end) : (i += 1) {
        if (tags[i] == .l_paren or tags[i] == .l_bracket) {
            pdepth += 1;
            continue;
        }
        if (tags[i] == .r_paren or tags[i] == .r_bracket) {
            pdepth -|= 1;
            continue;
        }
        if (pdepth != 0 or !pir.isWordTag(tags[i])) continue;

        const col_i = pir.skipComments(tags, i + 1, end);
        if (col_i >= end or tags[col_i] != .colon) continue;

        var t_i = pir.skipComments(tags, col_i + 1, end);
        var is_mut = false;
        if (t_i < end and tags[t_i] == .kw_mut) {
            is_mut = true;
            t_i = pir.skipComments(tags, t_i + 1, end);
        }
        if (t_i < end and tags[t_i] == .question) {
            t_i = pir.skipComments(tags, t_i + 1, end);
        }
        if (t_i >= end or !pir.isWordTag(tags[t_i])) continue;

        const pname = lexer.sliceOf(source, tokens, i);
        const tname = lexer.sliceOf(source, tokens, t_i);
        var tbl_idx: ?u32 = null;
        for (ir_mod.tables.items, 0..) |*t, ti| {
            if (std.mem.eql(u8, t.name, tname)) {
                tbl_idx = @intCast(ti);
                break;
            }
        }
        const is_handle = tbl_idx == null and std.mem.eql(u8, tname, "Handle");
        var handle_target: ?[]const u8 = null;
        const enum_name: ?[]const u8 = if (tbl_idx == null and !is_handle) findEnumName(ir_mod, tname) else null;
        if (tbl_idx == null and pir.isVectorTypeName(tname)) pf.has_vec_sig = true;
        const st: SlabType = if (tbl_idx != null) .i32_t else if (enum_name != null) .u32_t else pir.parseScalarTypeName(tname);
        const wp_idx: u32 = if (tbl_idx == null) pf.scalar_param_count else 0;
        if (tbl_idx == null) pf.scalar_param_count += 1;

        i = t_i;
        if (is_handle) {
            const after = pir.skipComments(tags, t_i + 1, end);
            if (after < end and tags[after] == .l_paren) {
                const inner = pir.skipComments(tags, after + 1, end);
                if (inner < end and pir.isWordTag(tags[inner])) handle_target = lexer.sliceOf(source, tokens, inner);
                if (pir.findMatching(tags, after, end, .l_paren, .r_paren)) |rp| i = rp;
            }
        }
        try pf.params.append(gpa, .{
            .name = pname,
            .type_name = tname,
            .is_mut = is_mut,
            .is_handle = is_handle,
            .handle_target = handle_target,
            .enum_name = enum_name,
            .table_idx = tbl_idx,
            .scalar_type = st,
            .wasm_param_idx = wp_idx,
        });
    }
}
