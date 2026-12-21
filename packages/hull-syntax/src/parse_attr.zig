//! Top-level declaration prefix/attribute parser (`pub`, `@shared`, `@compute`,
//! `@compute(N)`, `@compute(workgroup: N)`).
//! Pure Layer 1: imports ONLY `std`, `lexer.zig`, and `ast.zig`.

const std = @import("std");
const lexer = @import("lexer.zig");
const ast = @import("ast.zig");

const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const ParseResult = ast.ParseResult;

pub const DEFAULT_WORKGROUP_SIZE: u32 = 64;
pub const MAX_WORKGROUP_SIZE: u32 = 256;

pub const DeclPrefix = struct {
    is_pub: bool = false,
    is_shared: bool = false,
    is_compute: bool = false,
    workgroup_size: u32 = DEFAULT_WORKGROUP_SIZE,
    shared_tok: u32 = 0,
    compute_tok: u32 = 0,
    next_idx: usize = 0,
};

pub fn isSharedAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return tokens.items(.tag)[idx] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, idx), "@shared");
}

pub fn isComputeAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return tokens.items(.tag)[idx] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, idx), "@compute");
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

fn parseComputeArgs(
    gpa: std.mem.Allocator,
    result: *ParseResult,
    source: []const u8,
    tokens: *const TokenList,
    lp_idx: usize,
    workgroup_out: *u32,
) !usize {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const after_opt = consumeBalanced(tags, lp_idx, .l_paren, .r_paren);
    if (after_opt == null) {
        try emitDiag(gpa, result, source, starts[lp_idx], starts[lp_idx] + 1, "E_SYNTAX_COMPUTE", "unclosed `(` in `@compute(...)` attribute", "", "Write `@compute`, `@compute(64)`, or `@compute(workgroup: 64)` with `1 <= N <= 256`.");
        return lp_idx + 1;
    }
    const after_rp: usize = after_opt.?;
    const rp_idx = after_rp - 1;

    var cur = skipComments(tags, lp_idx + 1);
    if (cur >= rp_idx) {
        try emitDiag(gpa, result, source, starts[lp_idx], starts[rp_idx] + 1, "E_SYNTAX_COMPUTE", "`@compute(...)` requires a workgroup size between 1 and 256", "", "Write `@compute` (default 64), `@compute(64)`, or `@compute(workgroup: 64)`.");
        return after_rp;
    }

    var num_tok: ?usize = null;
    if (tags[cur] == .number) {
        num_tok = cur;
        cur = skipComments(tags, cur + 1);
    } else if (tags[cur] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, cur), "workgroup")) {
        const col = skipComments(tags, cur + 1);
        if (col < rp_idx and tags[col] == .colon) {
            const val = skipComments(tags, col + 1);
            if (val < rp_idx and tags[val] == .number) {
                num_tok = val;
                cur = skipComments(tags, val + 1);
            }
        }
    }

    if (num_tok == null or cur != rp_idx) {
        try emitDiag(gpa, result, source, starts[lp_idx], starts[rp_idx] + 1, "E_SYNTAX_COMPUTE", "invalid `@compute(...)` argument syntax", "", "Write `@compute(64)` or `@compute(workgroup: 64)` with an integer `1 <= N <= 256`.");
        return after_rp;
    }

    const nt = num_tok.?;
    const raw = lexer.sliceOf(source, tokens, nt);
    const end_b: u32 = @intCast(lexer.tokenEnd(source, .number, starts[nt]));
    const parsed = ast.parseUnsignedStripUnderscore(raw);
    const has_non_digit = blk: {
        for (raw) |c| if (c != '_' and (c < '0' or c > '9')) break :blk true;
        break :blk false;
    };
    if (has_non_digit or parsed == null or parsed.? < 1 or parsed.? > MAX_WORKGROUP_SIZE) {
        try emitDiag(gpa, result, source, starts[nt], end_b, "E_SYNTAX_COMPUTE", "`@compute` workgroup size must be an integer between 1 and 256", raw, "Use a workgroup size from 1 to 256, e.g. `@compute(64)` or `@compute(workgroup: 64)`.");
        return after_rp;
    }
    workgroup_out.* = parsed.?;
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
