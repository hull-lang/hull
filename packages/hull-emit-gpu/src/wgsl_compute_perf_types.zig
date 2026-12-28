//! Pure Layer 1 type-width and initializer-expression inference helpers for
//! `wgsl_compute_perf.zig`. Zero external dependencies (imports ONLY `std`,
//! `wgsl_layout.zig`, and `wgsl_bindings.zig`).

const std = @import("std");
const layout = @import("wgsl_layout.zig");
const bnd = @import("wgsl_bindings.zig");

const Token = layout.Token;
const StructInfo = layout.StructInfo;
pub const StrMap = std.StringHashMapUnmanaged([]const u8);
pub const StructMap = std.StringHashMapUnmanaged(StructInfo);

pub const LocalLive = struct {
    name: []const u8,
    decl_tok: usize,
    last_use: usize,
    scope_end: usize,
    width: u32,
    type_str: []const u8,
};

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

pub fn isDot(t: Token) bool {
    return t.kind == .punct and eql(t.text, ".");
}

pub fn isAluBuiltin(name: []const u8) bool {
    const fns = [_][]const u8{
        "abs", "acos", "asin", "atan", "atan2", "ceil", "clamp", "cos", "cosh", "cross", "degrees",
        "determinant", "distance", "dot", "exp", "exp2", "floor", "fma", "fract", "inverseSqrt",
        "length", "log", "log2", "max", "min", "mix", "normalize", "pow", "radians", "reflect",
        "refract", "round", "saturate", "select", "sign", "sin", "sinh", "smoothstep", "sqrt", "step",
        "tan", "tanh", "transpose", "trunc",
        "subgroupAdd", "subgroupExclusiveAdd", "subgroupInclusiveAdd", "subgroupMul", "subgroupMin",
        "subgroupMax", "subgroupBroadcast", "subgroupBroadcastFirst", "subgroupShuffle",
    };
    for (fns) |f| if (eql(name, f)) return true;
    return false;
}

pub fn isMemBuiltin(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "textureLoad") or
        std.mem.startsWith(u8, name, "textureStore") or
        std.mem.startsWith(u8, name, "textureSample") or
        std.mem.startsWith(u8, name, "atomic");
}

pub fn isAluPunct(txt: []const u8) bool {
    const ops = [_][]const u8{ "+", "-", "*", "/", "%", "&", "|", "^", "<", ">" };
    for (ops) |op| if (eql(txt, op)) return true;
    return false;
}

pub fn findLoopBodyL(toks: []const Token, kw_tok: usize, limit: usize) ?usize {
    var p = kw_tok + 1;
    while (p < limit) : (p += 1) {
        if (toks[p].kind == .l_paren) {
            p = layout.findClose(toks, p, .l_paren, .r_paren) orelse return null;
            continue;
        }
        if (toks[p].kind == .l_brace) return p;
        if (toks[p].kind == .semi or toks[p].kind == .r_brace) return null;
    }
    return null;
}

pub fn typeScalarWidth(raw: []const u8, aliases: *const StrMap, structs: *const StructMap, depth: u8) u32 {
    if (depth > 8) return 1;
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (t.len == 0) return 1;
    if (aliases.get(t)) |target| return typeScalarWidth(target, aliases, structs, depth + 1);
    if (std.mem.startsWith(u8, t, "ptr<") or std.mem.startsWith(u8, t, "atomic<")) return 1;
    // Packed f16 types occupy half as many 32-bit scalar registers (2x f16 per 32-bit lane)
    if (eql(t, "f16") or eql(t, "vec2h")) return 1;
    if (eql(t, "vec3h") or eql(t, "vec4h")) return 2;
    if (std.mem.indexOfScalar(u8, t, '<')) |lt| {
        if (t[t.len - 1] == '>') {
            const head = std.mem.trim(u8, t[0..lt], " \t\r\n");
            const inner = std.mem.trim(u8, t[lt + 1 .. t.len - 1], " \t\r\n");
            const is_half = eql(inner, "f16");
            if (eql(head, "vec2")) return if (is_half) 1 else 2;
            if (eql(head, "vec3")) return if (is_half) 2 else 3;
            if (eql(head, "vec4")) return if (is_half) 2 else 4;
            if (std.mem.startsWith(u8, head, "mat") and head.len == 6 and head[4] == 'x') {
                const c: u32 = head[3] -| '0';
                const r: u32 = head[5] -| '0';
                if (c >= 2 and c <= 4 and r >= 2 and r <= 4) return if (is_half) (c * r + 1) / 2 else c * r;
            }
        }
    }
    if (std.mem.startsWith(u8, t, "vec2")) return 2;
    if (std.mem.startsWith(u8, t, "vec3")) return 3;
    if (std.mem.startsWith(u8, t, "vec4")) return 4;
    if (std.mem.startsWith(u8, t, "mat") and t.len >= 6 and t[4] == 'x') {
        const c: u32 = t[3] -| '0';
        const r: u32 = t[5] -| '0';
        if (c >= 2 and c <= 4 and r >= 2 and r <= 4) {
            const is_half = (t.len == 7 and t[6] == 'h');
            return if (is_half) (c * r + 1) / 2 else c * r;
        }
    }
    if (std.mem.startsWith(u8, t, "array<") and t[t.len - 1] == '>') {
        const inner = t[6 .. t.len - 1];
        if (std.mem.lastIndexOfScalar(u8, inner, ',')) |comma| {
            const elem_w = typeScalarWidth(inner[0..comma], aliases, structs, depth + 1);
            const cnt_str = std.mem.trim(u8, inner[comma + 1 ..], " \t\r\nuUiI");
            const cnt = std.fmt.parseInt(u32, cnt_str, 10) catch 1;
            return @min(cnt, 64) * elem_w;
        }
        return 1;
    }
    if (structs.get(t)) |st| {
        var sum: u32 = 0;
        for (st.members) |m| sum +|= typeScalarWidth(m.type_str, aliases, structs, depth + 1);
        return @max(sum, 1);
    }
    return 1;
}

pub fn unwrapIndexType(raw: []const u8) []const u8 {
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (std.mem.startsWith(u8, t, "array<") and t[t.len - 1] == '>') {
        const inner = t[6 .. t.len - 1];
        const end = std.mem.lastIndexOfScalar(u8, inner, ',') orelse inner.len;
        return std.mem.trim(u8, inner[0..end], " \t\r\n");
    }
    if (std.mem.startsWith(u8, t, "mat") and t.len >= 6 and t[4] == 'x') {
        return switch (t[5]) {
            '2' => "vec2<f32>",
            '3' => "vec3<f32>",
            '4' => "vec4<f32>",
            else => "f32",
        };
    }
    return t;
}

/// Extracts the declared return type string of `f` (`-> [@attr] Type`), or `""` for void.
pub fn parseFuncRetType(wgsl: []const u8, toks: []const Token, f: bnd.FuncSpan) []const u8 {
    if (f.fn_kw + 2 >= f.body_l or toks[f.fn_kw + 2].kind != .l_paren) return "";
    const rp = layout.findClose(toks, f.fn_kw + 2, .l_paren, .r_paren) orelse return "";
    var p = rp + 1;
    while (p + 1 < f.body_l) : (p += 1) {
        if (toks[p].kind == .punct and eql(toks[p].text, "-") and toks[p + 1].kind == .gt) {
            var rt = p + 2;
            while (rt < f.body_l and toks[rt].kind == .at) {
                rt += 1;
                if (rt < f.body_l and toks[rt].kind == .ident) rt += 1;
                if (rt < f.body_l and toks[rt].kind == .l_paren) {
                    rt = (layout.findClose(toks, rt, .l_paren, .r_paren) orelse rt) + 1;
                }
            }
            if (rt < f.body_l and toks[rt].kind == .ident) {
                return layout.parseTypeSpan(wgsl, toks, rt).text;
            }
            return "";
        }
    }
    return "";
}

fn isTypePreservingBuiltin(name: []const u8) bool {
    const fns = [_][]const u8{
        "abs", "acos", "asin", "atan", "atan2", "ceil", "clamp", "cos", "cosh", "cross", "degrees",
        "exp", "exp2", "floor", "fma", "fract", "inverseSqrt", "log", "log2", "max", "min",
        "mix", "normalize", "pow", "radians", "reflect", "refract", "round", "saturate",
        "select", "sign", "sin", "sinh", "smoothstep", "sqrt", "step", "tan", "tanh", "transpose", "trunc",
        "subgroupAdd", "subgroupExclusiveAdd", "subgroupInclusiveAdd", "subgroupMul", "subgroupMin",
        "subgroupMax", "subgroupBroadcast", "subgroupBroadcastFirst", "subgroupShuffle", "subgroupShuffleXor",
        "subgroupShuffleUp", "subgroupShuffleDown", "quadBroadcast", "quadSwapX", "quadSwapY", "quadSwapDiagonal",
    };
    for (fns) |f| if (eql(name, f)) return true;
    return false;
}

fn findExprEnd(toks: []const Token, start: usize, limit: usize) usize {
    var depth: usize = 0;
    var i = start;
    while (i < limit) : (i += 1) {
        switch (toks[i].kind) {
            .l_paren, .l_bracket => depth += 1,
            .r_paren, .r_bracket => {
                if (depth == 0) return i;
                depth -= 1;
            },
            .semi, .r_brace => if (depth == 0) return i,
            else => {},
        }
    }
    return limit;
}

fn findArgEnd(toks: []const Token, start: usize, limit: usize) usize {
    var depth: usize = 0;
    var i = start;
    while (i < limit) : (i += 1) {
        switch (toks[i].kind) {
            .l_paren, .l_bracket => depth += 1,
            .r_paren, .r_bracket => {
                if (depth == 0) return i;
                depth -= 1;
            },
            .comma => if (depth == 0) return i,
            else => {},
        }
    }
    return limit;
}

fn isMatType(t: []const u8) bool {
    return std.mem.startsWith(u8, t, "mat") and t.len >= 6 and t[4] == 'x';
}

fn vecOfDim(dim: u8) []const u8 {
    return switch (dim) {
        '2' => "vec2<f32>",
        '3' => "vec3<f32>",
        '4' => "vec4<f32>",
        else => "f32",
    };
}

fn combineExprTypes(
    a_raw: []const u8,
    b_raw: []const u8,
    is_mul: bool,
    aliases: *const StrMap,
    structs: *const StructMap,
) []const u8 {
    if (a_raw.len == 0) return b_raw;
    if (b_raw.len == 0) return a_raw;
    const a = aliases.get(a_raw) orelse a_raw;
    const b = aliases.get(b_raw) orelse b_raw;
    if (is_mul) {
        if (isMatType(a) and std.mem.startsWith(u8, b, "vec")) return vecOfDim(a[5]);
        if (std.mem.startsWith(u8, a, "vec") and isMatType(b)) return vecOfDim(b[3]);
    }
    const wa = typeScalarWidth(a, aliases, structs, 0);
    const wb = typeScalarWidth(b, aliases, structs, 0);
    return if (wb > wa) b_raw else a_raw;
}

const AtomRes = struct { ty: []const u8, next: usize };

fn applyPostfix(
    toks: []const Token,
    start: usize,
    end: usize,
    init_ty: []const u8,
    aliases: *const StrMap,
    structs: *const StructMap,
) AtomRes {
    var cur_ty = init_ty;
    var p = start;
    while (p < end) {
        if (isDot(toks[p]) and p + 1 < end and toks[p + 1].kind == .ident) {
            if (cur_ty.len > 0) {
                const fld = toks[p + 1].text;
                const resolved = aliases.get(cur_ty) orelse cur_ty;
                if (structs.get(resolved)) |st| {
                    cur_ty = "";
                    for (st.members) |m| if (eql(m.name, fld)) {
                        cur_ty = m.type_str;
                        break;
                    };
                } else if (std.mem.startsWith(u8, resolved, "vec")) {
                    cur_ty = switch (fld.len) {
                        1 => "f32",
                        2 => "vec2<f32>",
                        3 => "vec3<f32>",
                        4 => "vec4<f32>",
                        else => "f32",
                    };
                }
            }
            p += 2;
        } else if (toks[p].kind == .l_bracket) {
            const rb = layout.findClose(toks, p, .l_bracket, .r_bracket) orelse break;
            if (cur_ty.len > 0) cur_ty = unwrapIndexType(aliases.get(cur_ty) orelse cur_ty);
            p = rb + 1;
        } else break;
    }
    return .{ .ty = cur_ty, .next = p };
}

fn inferAtom(
    wgsl: []const u8,
    toks: []const Token,
    start: usize,
    end: usize,
    locals: []const LocalLive,
    globals: *const StrMap,
    fn_rets: *const StrMap,
    aliases: *const StrMap,
    structs: *const StructMap,
    depth: u8,
) AtomRes {
    if (depth > 8 or start >= end) return .{ .ty = "", .next = end };
    var p = start;
    while (p < end and toks[p].kind == .punct and (eql(toks[p].text, "-") or eql(toks[p].text, "!") or eql(toks[p].text, "~") or eql(toks[p].text, "*") or eql(toks[p].text, "&"))) {
        p += 1;
    }
    if (p >= end) return .{ .ty = "", .next = end };

    if (toks[p].kind == .l_paren) {
        const rp = layout.findClose(toks, p, .l_paren, .r_paren) orelse return .{ .ty = "", .next = end };
        const inner = inferRange(wgsl, toks, p + 1, rp, locals, globals, fn_rets, aliases, structs, depth + 1);
        return applyPostfix(toks, rp + 1, end, inner, aliases, structs);
    }
    if (toks[p].kind != .ident) return .{ .ty = "", .next = p + 1 };

    const txt = toks[p].text;
    const tsp = layout.parseTypeSpan(wgsl, toks, p);
    if (tsp.next < end and toks[tsp.next].kind == .l_paren) {
        const lp = tsp.next;
        const rp = layout.findClose(toks, lp, .l_paren, .r_paren) orelse end;
        const after = @min(rp + 1, end);
        var call_ty: []const u8 = "";
        if (std.mem.startsWith(u8, tsp.text, "vec") or std.mem.startsWith(u8, tsp.text, "mat") or
            structs.contains(tsp.text) or aliases.contains(tsp.text))
        {
            call_ty = tsp.text;
        } else if (std.mem.startsWith(u8, txt, "textureLoad") or std.mem.startsWith(u8, txt, "textureSample")) {
            call_ty = "vec4<f32>";
        } else if (fn_rets.get(txt)) |ret_ty| {
            call_ty = ret_ty;
        } else if (isTypePreservingBuiltin(txt) and lp + 1 < rp) {
            const arg0_end = findArgEnd(toks, lp + 1, rp);
            call_ty = inferRange(wgsl, toks, lp + 1, arg0_end, locals, globals, fn_rets, aliases, structs, depth + 1);
        }
        return applyPostfix(toks, after, end, call_ty, aliases, structs);
    }

    var cur_ty: []const u8 = "";
    var k = locals.len;
    while (k > 0) {
        k -= 1;
        if (eql(locals[k].name, txt)) {
            cur_ty = locals[k].type_str;
            break;
        }
    }
    if (cur_ty.len == 0) cur_ty = globals.get(txt) orelse "";
    return applyPostfix(toks, p + 1, end, cur_ty, aliases, structs);
}

fn inferRange(
    wgsl: []const u8,
    toks: []const Token,
    start: usize,
    end: usize,
    locals: []const LocalLive,
    globals: *const StrMap,
    fn_rets: *const StrMap,
    aliases: *const StrMap,
    structs: *const StructMap,
    depth: u8,
) []const u8 {
    if (depth > 8 or start >= end) return "";
    const first = inferAtom(wgsl, toks, start, end, locals, globals, fn_rets, aliases, structs, depth + 1);
    var cur_ty = first.ty;
    var p = first.next;
    while (p < end) {
        if (toks[p].kind == .punct and (eql(toks[p].text, "+") or eql(toks[p].text, "-") or eql(toks[p].text, "*") or eql(toks[p].text, "/") or eql(toks[p].text, "%"))) {
            const is_mul = eql(toks[p].text, "*");
            const rhs = inferAtom(wgsl, toks, p + 1, end, locals, globals, fn_rets, aliases, structs, depth + 1);
            cur_ty = combineExprTypes(cur_ty, rhs.ty, is_mul, aliases, structs);
            if (rhs.next <= p + 1) break;
            p = rhs.next;
        } else break;
    }
    return cur_ty;
}

pub fn inferInitType(
    wgsl: []const u8,
    toks: []const Token,
    rhs: usize,
    limit: usize,
    locals: []const LocalLive,
    globals: *const StrMap,
    fn_rets: *const StrMap,
    aliases: *const StrMap,
    structs: *const StructMap,
) []const u8 {
    const end = findExprEnd(toks, rhs, limit);
    return inferRange(wgsl, toks, rhs, end, locals, globals, fn_rets, aliases, structs, 0);
}
