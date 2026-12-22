//! Top-level declaration prefix/attribute parser (`pub`, `gpu`, `@shared`, `@compute`,
//! `@compute(x)`, `@compute(x, y)`, `@compute(x, y, z)`, and the `workgroup:` label form).
//! Pure Layer 1: imports ONLY `std`, `lexer.zig`, and `ast.zig`.

const std = @import("std");
const lexer = @import("lexer.zig");
const ast = @import("ast.zig");

const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const ParseResult = ast.ParseResult;

/// WebGPU Core limits: `maxComputeWorkgroupSizeX/Y/Z` and `maxComputeInvocationsPerWorkgroup`.
pub const MAX_WORKGROUP_AXES = [3]u32{ 256, 256, 64 };
pub const MAX_WORKGROUP_INVOCATIONS: u32 = 256;

const COMPUTE_FORMS = "Write `@compute`, `@compute(64)`, `@compute(8, 8)`, `@compute(4, 4, 4)`, or `@compute(workgroup: 64)`.";

pub const DeclPrefix = struct {
    is_pub: bool = false,
    is_shared: bool = false,
    is_compute: bool = false,
    is_gpu_only: bool = false,
    workgroup_size: [3]u32 = ast.DEFAULT_WORKGROUP_SIZE,
    shared_tok: u32 = 0,
    compute_tok: u32 = 0,
    gpu_tok: u32 = 0,
    next_idx: usize = 0,
};

pub fn isSharedAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return tokens.items(.tag)[idx] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, idx), "@shared");
}

pub fn isComputeAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return tokens.items(.tag)[idx] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, idx), "@compute");
}

/// True for the contextual `gpu` word of `gpu hull Name[Cap] { ... }`.
pub fn isGpuHullPrefix(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    const tags = tokens.items(.tag);
    if (tags[idx] != .ident or !std.mem.eql(u8, lexer.sliceOf(source, tokens, idx), "gpu")) return false;
    const next = skipComments(tags, idx + 1);
    return next < tags.len and tags[next] == .kw_hull;
}

fn skipComments(tags: []const Tag, start: usize) usize {
    var i = start;
    while (i < tags.len and tags[i] == .comment) : (i += 1) {}
    return i;
}

fn consumeBalanced(tags: []const Tag, start: usize, open: Tag, close: Tag) ?u32 {
    if (start >= tags.len or tags[start] != open) return null;
    var depth: usize = 0;
    var i = start;
    while (i < tags.len and tags[i] != .eof) : (i += 1) {
        if (tags[i] == open) depth += 1 else if (tags[i] == close) {
            depth -= 1;
            if (depth == 0) return @intCast(i + 1);
        }
    }
    return null;
}

fn emitDiag(gpa: std.mem.Allocator, result: *ParseResult, source: []const u8, bs: u32, be: u32, code: []const u8, msg: []const u8, ce: []const u8, tip: []const u8) !void {
    const lc = lexer.lineCol(source, bs);
    try result.diagnostics.append(gpa, .{
        .code = code,
        .message = msg,
        .counterexample = ce,
        .tip = tip,
        .byte_start = bs,
        .byte_end = be,
        .line = lc.line,
        .col = lc.col,
        .fix = null,
    });
}

/// Parses `(x)`, `(x, y)`, `(x, y, z)`, each with an optional `workgroup:` label.
fn parseComputeArgs(
    gpa: std.mem.Allocator,
    result: *ParseResult,
    source: []const u8,
    tokens: *const TokenList,
    lp_idx: usize,
    workgroup_out: *[3]u32,
) !usize {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const after_rp: usize = consumeBalanced(tags, lp_idx, .l_paren, .r_paren) orelse {
        try emitDiag(gpa, result, source, starts[lp_idx], starts[lp_idx] + 1, "E_SYNTAX_COMPUTE", "unclosed `(` in `@compute(...)` attribute", "", COMPUTE_FORMS);
        return lp_idx + 1;
    };
    const rp_idx = after_rp - 1;
    const args_end = starts[rp_idx] + 1;

    var cur = skipComments(tags, lp_idx + 1);
    if (cur >= rp_idx) {
        try emitDiag(gpa, result, source, starts[lp_idx], args_end, "E_SYNTAX_COMPUTE", "`@compute(...)` requires one to three workgroup dimensions", "", COMPUTE_FORMS);
        return after_rp;
    }
    if (tags[cur] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, cur), "workgroup")) {
        const colon = skipComments(tags, cur + 1);
        if (tags[colon] == .colon) cur = skipComments(tags, colon + 1);
    }

    var size: [3]u32 = .{ 1, 1, 1 };
    var axis: usize = 0;
    while (axis < size.len and tags[cur] == .number) {
        const raw = lexer.sliceOf(source, tokens, cur);
        const is_decimal = std.mem.indexOfNone(u8, raw, "0123456789_") == null;
        const value = if (is_decimal) ast.parseUnsignedStripUnderscore(raw) orelse 0 else 0;
        if (value < 1 or value > MAX_WORKGROUP_AXES[axis]) {
            const end_b: u32 = @intCast(lexer.tokenEnd(source, .number, starts[cur]));
            const msg = if (axis == 2) "`@compute` workgroup size z must be an integer between 1 and 64" else "`@compute` workgroup size must be an integer between 1 and 256";
            try emitDiag(gpa, result, source, starts[cur], end_b, "E_SYNTAX_COMPUTE", msg, raw, "WebGPU Core limits are x <= 256, y <= 256, and z <= 64.");
            return after_rp;
        }
        size[axis] = value;
        axis += 1;
        cur = skipComments(tags, cur + 1);
        if (tags[cur] != .comma) break;
        cur = skipComments(tags, cur + 1);
        if (cur == rp_idx) break;
    }
    if (axis == 0 or cur != rp_idx) {
        try emitDiag(gpa, result, source, starts[lp_idx], args_end, "E_SYNTAX_COMPUTE", "invalid `@compute(...)` argument syntax", "", COMPUTE_FORMS);
        return after_rp;
    }
    if (size[0] * size[1] * size[2] > MAX_WORKGROUP_INVOCATIONS) {
        try emitDiag(gpa, result, source, starts[lp_idx], args_end, "E_SYNTAX_COMPUTE", "`@compute` workgroup has more than 256 invocations", source[starts[lp_idx]..args_end], "Keep x * y * z <= 256, for example `@compute(8, 8, 4)`.");
        return after_rp;
    }
    workgroup_out.* = size;
    return after_rp;
}

pub fn parsePrefix(
    gpa: std.mem.Allocator,
    result: *ParseResult,
    source: []const u8,
    tokens: *const TokenList,
    start_idx: usize,
) !DeclPrefix {
    const tags = tokens.items(.tag);
    var pref: DeclPrefix = .{ .shared_tok = @intCast(start_idx), .compute_tok = @intCast(start_idx), .next_idx = start_idx };
    var idx = start_idx;
    while (idx < tags.len and tags[idx] != .eof) {
        if (!pref.is_pub and tags[idx] == .kw_pub) {
            pref.is_pub = true;
            idx = skipComments(tags, idx + 1);
        } else if (!pref.is_gpu_only and isGpuHullPrefix(source, tokens, idx)) {
            pref.is_gpu_only = true;
            pref.gpu_tok = @intCast(idx);
            idx = skipComments(tags, idx + 1);
        } else if (!pref.is_shared and isSharedAnnotation(source, tokens, idx)) {
            pref.is_shared = true;
            pref.shared_tok = @intCast(idx);
            idx = skipComments(tags, idx + 1);
        } else if (!pref.is_compute and isComputeAnnotation(source, tokens, idx)) {
            pref.is_compute = true;
            pref.compute_tok = @intCast(idx);
            idx = skipComments(tags, idx + 1);
            if (idx < tags.len and tags[idx] == .l_paren) {
                idx = try parseComputeArgs(gpa, result, source, tokens, idx, &pref.workgroup_size);
                idx = skipComments(tags, idx);
            }
        } else break;
    }
    pref.next_idx = idx;
    return pref;
}

pub fn validatePrefixTarget(
    gpa: std.mem.Allocator,
    result: *ParseResult,
    source: []const u8,
    tokens: *const TokenList,
    start_tok: u32,
    pref: *DeclPrefix,
) !bool {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const idx = pref.next_idx;
    if (idx >= tags.len or tags[idx] == .eof) {
        if (pref.is_compute) {
            try emitDiag(gpa, result, source, starts[pref.compute_tok], starts[pref.compute_tok] + 8, "E_SYNTAX_COMPUTE", "dangling `@compute` annotation with no `fn` declaration", "", "Follow `@compute` with `fn name(gid: u32, ...) { ... }`.");
        } else if (pref.is_shared) {
            try emitDiag(gpa, result, source, starts[pref.shared_tok], starts[pref.shared_tok] + 7, "E_SYNTAX_SHARED", "dangling `@shared` annotation with no `fn` declaration", "", "Follow `@shared` with `fn name(...) -> Ret { ... }`.");
        } else {
            try emitDiag(gpa, result, source, starts[start_tok], starts[start_tok] + 3, "E_SYNTAX_PUB", "dangling `pub` modifier with no declaration", "", "Follow `pub` with hull, action, fn, view, route, wire, query, stream, theme, style, enum, machine, hitch, or spec.");
        }
        return false;
    }
    const is_fn = tags[idx] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, idx), "fn");
    if (pref.is_shared and !is_fn) {
        try emitDiag(gpa, result, source, starts[pref.shared_tok], starts[pref.shared_tok] + 7, "E_SYNTAX_SHARED", "`@shared` can only annotate a `fn` declaration", "", "Place `@shared` directly before `fn name(...) -> Ret { ... }`.");
        pref.is_shared = false;
    }
    if (pref.is_compute and !is_fn) {
        try emitDiag(gpa, result, source, starts[pref.compute_tok], starts[pref.compute_tok] + 8, "E_SYNTAX_COMPUTE", "`@compute` can only annotate a `fn` declaration", "", "Place `@compute` directly before `fn name(gid: u32, ...) { ... }`.");
        pref.is_compute = false;
    }
    if (pref.is_compute and pref.is_shared) {
        try emitDiag(gpa, result, source, starts[pref.compute_tok], starts[pref.compute_tok] + 8, "E_SYNTAX_COMPUTE", "`@compute` and `@shared` cannot be combined on the same `fn`", "", "Use `@shared fn` for pure helper functions and `@compute fn` for GPU/CPU compute kernels.");
        pref.is_compute = false;
    }
    return true;
}
