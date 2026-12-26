//! Float-identifier resolution helper for `lint_agent.zig` IEEE-754 NaN checks (`x != x`).
//! Pure Layer 1: imports ONLY `std`, `hull_syntax`, and `scan.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const scan = @import("scan.zig");

const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

fn isFloatTypeName(name: []const u8) bool {
    return std.mem.eql(u8, name, "f32") or std.mem.eql(u8, name, "f64");
}

fn isFloatOrVecTypeName(name: []const u8) bool {
    return isFloatTypeName(name) or std.mem.eql(u8, name, "Vec2") or std.mem.eql(u8, name, "Vec3") or
        std.mem.eql(u8, name, "Vec4") or std.mem.eql(u8, name, "Quat") or std.mem.eql(u8, name, "Mat4");
}

fn isFloatBuiltin(name: []const u8) bool {
    const fns = [_][]const u8{
        "f32",   "f64", "sqrt",  "floor", "ceil", "round", "trunc",      "sin",         "cos",        "exp",
        "exp2",  "log", "log2",  "tanh",  "atan2", "pow",  "fract",      "sign",        "fma",        "mix",
        "smoothstep",   "rand_f32",       "bitcast_f32",   "f16_to_f32",
    };
    for (fns) |f| if (std.mem.eql(u8, name, f)) return true;
    return false;
}

fn isFloatLiteralText(raw: []const u8) bool {
    if (raw.len >= 2 and raw[0] == '0' and (raw[1] == 'x' or raw[1] == 'X' or raw[1] == 'b' or raw[1] == 'B')) return false;
    for (raw) |c| if (c == '.' or c == 'e' or c == 'E') return true;
    return false;
}

fn isKnownFloatHullCol(source: []const u8, unit: *const syntax.ParsedUnit, col_name: []const u8, allow_vec: bool) bool {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const decls = &unit.parse.decls;
    const kinds, const bstarts, const ends = .{ decls.items(.kind), decls.items(.body_start_tok), decls.items(.end_tok) };
    for (kinds, 0..) |k, di| {
        if (k != .hull) continue;
        const bs: usize = bstarts[di];
        const et: usize = @min(@as(usize, ends[di]), tags.len);
        if (bs >= et or tags[bs] != .l_brace or et < bs + 2) continue;
        var i = bs + 1;
        while (i < et - 1) : (i += 1) {
            if (!scan.isWordTag(tags[i]) or !std.mem.eql(u8, lexer.sliceOf(source, tokens, i), col_name)) continue;
            const col = scan.skipComments(tags, i + 1, et - 1);
            if (col >= et - 1 or tags[col] != .colon) continue;
            var ty = scan.skipComments(tags, col + 1, et - 1);
            if (ty < et - 1 and tags[ty] == .question) ty = scan.skipComments(tags, ty + 1, et - 1);
            if (ty < et - 1 and tags[ty] == .l_bracket) {
                while (ty < et - 1 and tags[ty] != .r_bracket) : (ty += 1) {}
                if (ty < et - 1) ty = scan.skipComments(tags, ty + 1, et - 1);
            }
            if (ty < et - 1 and scan.isWordTag(tags[ty])) {
                const tname = lexer.sliceOf(source, tokens, ty);
                if (if (allow_vec) isFloatOrVecTypeName(tname) else isFloatTypeName(tname)) return true;
            }
        }
    }
    return false;
}

/// Returns true if the initializer in `[start, end)` contains a float operand. `x as i32` and `i32(x)`
/// are integer operands even when `x` is a float.
fn exprLooksFloat(source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize, start: usize, end: usize) bool {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    var any_float = false;
    var operand_float = false;
    var i = start;
    while (i < end) : (i += 1) {
        if (i > start and lexer.hasNewlineBetween(source, tokens, i - 1, i)) break;
        switch (tags[i]) {
            .comment => continue,
            .r_brace, .kw_let, .kw_if, .kw_for, .kw_return => break,
            .plus, .minus, .star, .slash, .percent => {
                any_float = any_float or operand_float;
                operand_float = false;
            },
            .number => if (isFloatLiteralText(lexer.sliceOf(source, tokens, i))) {
                operand_float = true;
            },
            else => |tag| if (syntax.isContextualIdent(tag)) {
                const w = lexer.sliceOf(source, tokens, i);
                const nxt = scan.skipComments(tags, i + 1, end);
                if (nxt < end and std.mem.eql(u8, w, "as")) {
                    operand_float = isFloatTypeName(lexer.sliceOf(source, tokens, nxt));
                    i = nxt;
                } else if (nxt < end and tags[nxt] == .l_paren and isIntCast(w)) {
                    i = scan.findMatchingParen(tags, nxt, end) orelse break;
                } else if (isFloatOperand(source, unit, decl_idx, start, i, nxt, end)) {
                    operand_float = true;
                }
            },
        }
    }
    return any_float or operand_float;
}

fn isIntCast(name: []const u8) bool {
    return std.mem.eql(u8, name, "i32") or std.mem.eql(u8, name, "u32") or
        std.mem.eql(u8, name, "i64") or std.mem.eql(u8, name, "u64") or std.mem.eql(u8, name, "bool") or
        std.mem.eql(u8, name, "bitcast_u32") or std.mem.eql(u8, name, "f32_to_f16");
}

/// Checks one identifier: a float builtin call, a `table.column` read, or a parameter or local.
fn isFloatOperand(source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize, start: usize, tok: usize, next: usize, end: usize) bool {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const name = lexer.sliceOf(source, tokens, tok);
    if (scan.prevNonComment(tags, tok, start)) |prev| if (tags[prev] == .dot) return false;
    if (next < end and tags[next] == .l_paren) return isFloatBuiltin(name);
    if (next < end and tags[next] == .dot) {
        const field = scan.skipComments(tags, next + 1, end);
        return field < end and scan.isWordTag(tags[field]) and isKnownFloatHullCol(source, unit, lexer.sliceOf(source, tokens, field), true);
    }
    return isKnownFloatParamOrLocal(source, unit, decl_idx, start, name) == true;
}

fn isKnownFloatParamOrLocal(source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize, ref_tok: usize, name: []const u8) ?bool {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const decls = &unit.parse.decls;
    const nt: usize = decls.items(.name_tok)[decl_idx];
    const bs: usize = decls.items(.body_start_tok)[decl_idx];
    var known: ?bool = null;

    // 1. Check declaration header parameters: `(..., name: [mut] [?]Type, ...)`
    var lp: ?usize = null;
    for (@min(nt + 1, bs)..@min(bs, tags.len)) |j| if (tags[j] == .l_paren) {
        lp = j;
        break;
    };
    if (lp) |p_open| {
        const p_close = scan.findMatchingParen(tags, p_open, @min(bs, tags.len)) orelse p_open;
        var p = p_open + 1;
        while (p < p_close) : (p += 1) {
            if (!scan.isWordTag(tags[p]) or !std.mem.eql(u8, lexer.sliceOf(source, tokens, p), name)) continue;
            const col = scan.skipComments(tags, p + 1, p_close);
            if (col >= p_close or tags[col] != .colon) continue;
            var ty = scan.skipComments(tags, col + 1, p_close);
            if (ty < p_close and tags[ty] == .kw_mut) ty = scan.skipComments(tags, ty + 1, p_close);
            if (ty < p_close and tags[ty] == .question) ty = scan.skipComments(tags, ty + 1, p_close);
            if (ty < p_close and scan.isWordTag(tags[ty])) {
                known = isFloatTypeName(lexer.sliceOf(source, tokens, ty));
            }
        }
    }

    // 2. Check prior `let [mut] name [: Type] [= expr]` locals inside the declaration body
    const lim = @min(ref_tok, tags.len);
    var i = bs + 1;
    while (i < lim) : (i += 1) {
        if (tags[i] != .kw_let) continue;
        var n = scan.skipComments(tags, i + 1, lim);
        if (n < lim and tags[n] == .kw_mut) n = scan.skipComments(tags, n + 1, lim);
        if (n >= lim or !scan.isWordTag(tags[n]) or !std.mem.eql(u8, lexer.sliceOf(source, tokens, n), name)) continue;
        const after = scan.skipComments(tags, n + 1, lim);
        if (after < lim and tags[after] == .colon) {
            var ty = scan.skipComments(tags, after + 1, lim);
            if (ty < lim and tags[ty] == .question) ty = scan.skipComments(tags, ty + 1, lim);
            if (ty < lim and scan.isWordTag(tags[ty])) {
                known = isFloatTypeName(lexer.sliceOf(source, tokens, ty));
            }
        } else if (after < lim and tags[after] == .eq) {
            known = exprLooksFloat(source, unit, decl_idx, after + 1, lim);
        }
    }
    return known;
}

/// Returns true iff `name` at `ref_tok` inside `decl_idx` resolves to a known `f32`/`f64`
/// parameter, local variable, or (when not locally shadowed) hull column.
pub fn isKnownFloatIdent(source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize, ref_tok: usize, name: []const u8) bool {
    if (isKnownFloatParamOrLocal(source, unit, decl_idx, ref_tok, name)) |is_f| return is_f;
    return isKnownFloatHullCol(source, unit, name, false);
}
