//! Pure Layer 1 token & builtin predicates for `wgsl_uniformity.zig`.
//! Zero external dependencies (imports ONLY `std`, `wgsl_layout.zig`, `wgsl_bindings.zig`).

const std = @import("std");
const layout = @import("wgsl_layout.zig");
const bnd = @import("wgsl_bindings.zig");

const Token = layout.Token;
const FuncSpan = bnd.FuncSpan;
const findClose = layout.findClose;

pub fn eql(t: Token, text: []const u8) bool {
    return std.mem.eql(u8, t.text, text);
}

pub fn inList(list: []const []const u8, name: []const u8) bool {
    for (list) |item| if (std.mem.eql(u8, item, name)) return true;
    return false;
}

pub fn isDerivativeCall(name: []const u8) bool {
    return inList(&.{
        "dpdx",   "dpdxCoarse",   "dpdxFine",   "dpdy",          "dpdyCoarse",           "dpdyFine",
        "fwidth", "fwidthCoarse", "fwidthFine", "textureSample", "textureSampleCompare", "textureSampleBias",
    }, name);
}

pub fn isBarrierCall(name: []const u8) bool {
    return inList(&.{ "workgroupBarrier", "storageBarrier", "textureBarrier", "workgroupUniformLoad" }, name);
}

/// Returns true for `(off, derivative_uniformity)` at `lparen`.
pub fn isDiagOffDeriv(toks: []const Token, lparen: usize) bool {
    const rp = findClose(toks, lparen, .l_paren, .r_paren) orelse return false;
    var has_off = false;
    var has_deriv = false;
    for (toks[lparen + 1 .. rp]) |t| {
        if (t.kind == .ident and eql(t, "off")) has_off = true;
        if (t.kind == .ident and eql(t, "derivative_uniformity")) has_deriv = true;
    }
    return has_off and has_deriv;
}

pub fn paramTokens(arena: std.mem.Allocator, toks: []const Token, span: FuncSpan) ![]const usize {
    var names: std.ArrayList(usize) = .empty;
    const open = span.fn_kw + 2;
    const close = findClose(toks, open, .l_paren, .r_paren) orelse return names.items;
    for (open + 1..close) |i| {
        if (toks[i].kind == .colon and toks[i - 1].kind == .ident) try names.append(arena, i - 1);
    }
    return names.items;
}

pub fn isUniformComputeParam(toks: []const Token, name_tok: usize, open: usize) bool {
    var i = name_tok;
    while (i > open + 1) {
        i -= 1;
        if (toks[i].kind == .comma) break;
        if (toks[i].kind == .ident and eql(toks[i], "builtin") and i + 2 < name_tok and toks[i + 1].kind == .l_paren) {
            return inList(&.{ "workgroup_id", "num_workgroups", "subgroup_size" }, toks[i + 2].text);
        }
    }
    return false;
}

/// Checks that no `@vertex` or `@compute` entry point (or helper reachable from one) calls a
/// fragment-only derivative builtin (`dpdx`, `dpdy`, `fwidth`, `textureSample`, ...).
pub fn checkNonFragmentDerivatives(
    gpa: std.mem.Allocator,
    toks: []const Token,
    spans: []const FuncSpan,
    rep: anytype,
    addDiag: anytype,
) !void {
    if (spans.len == 0) return;
    const n = spans.len;
    const non_frag = try gpa.alloc(bool, n);
    defer gpa.free(non_frag);
    var has_seed = false;
    for (spans, 0..) |s, i| {
        const is_non_frag_entry = s.is_entry and !s.is_fragment;
        non_frag[i] = is_non_frag_entry;
        if (is_non_frag_entry) has_seed = true;
    }
    if (!has_seed) return;

    // Fixed-point call reachability from @vertex / @compute entry points into helpers.
    var changed = true;
    while (changed) {
        changed = false;
        for (spans, 0..) |s, fi| {
            if (!non_frag[fi]) continue;
            var k = s.body_l + 1;
            while (k + 1 < s.body_r) : (k += 1) {
                if (toks[k].kind != .ident or toks[k + 1].kind != .l_paren) continue;
                if (k > s.body_l and toks[k - 1].kind == .punct and eql(toks[k - 1], ".")) continue;
                for (spans, 0..) |callee, ci| {
                    if (!non_frag[ci] and !callee.is_entry and eql(toks[k], callee.name)) {
                        non_frag[ci] = true;
                        changed = true;
                    }
                }
            }
        }
    }

    for (spans, 0..) |s, fi| {
        if (!non_frag[fi]) continue;
        var k = s.body_l + 1;
        while (k < s.body_r) : (k += 1) {
            if (toks[k].kind != .ident) continue;
            if (k > s.body_l and toks[k - 1].kind == .punct and eql(toks[k - 1], ".")) continue;
            if (eql(toks[k], "discard")) {
                try addDiag(gpa, rep, .derivative_uniformity, .err, toks[k].loc(), "'discard' cannot be used in a vertex or compute pipeline stage", .{});
                continue;
            }
            if (k + 1 >= s.body_r or toks[k + 1].kind != .l_paren) continue;
            if (!isDerivativeCall(toks[k].text)) continue;
            const user_defined = for (spans) |sp| {
                if (eql(toks[k], sp.name)) break true;
            } else false;
            if (user_defined) continue;
            try addDiag(gpa, rep, .derivative_uniformity, .err, toks[k].loc(), "'{s}' cannot be used in a vertex or compute pipeline stage", .{toks[k].text});
        }
    }
}
