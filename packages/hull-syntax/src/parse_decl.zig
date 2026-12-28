//! Top-level declaration parser producing 8-byte flat postorder `ParseNode`s,
//! SoA `Decl` records, and BLAKE3 early-cutoff `sig_hash` / `body_hash`.

const std = @import("std");
const lexer = @import("lexer.zig");
const intern_mod = @import("intern.zig");
const ast = @import("ast.zig");
const hints = @import("syntax_hints.zig");
const parse_attr = @import("parse_attr.zig");

const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const InternPool = intern_mod.InternPool;
const Blake3 = std.crypto.hash.Blake3;
const NodeKind = ast.NodeKind;
const DeclKind = ast.DeclKind;
const OverflowPolicy = ast.OverflowPolicy;
const ParseResult = ast.ParseResult;

pub fn parseDecls(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, pool: *InternPool) !ParseResult {
    var result: ParseResult = .{};
    errdefer result.deinit(gpa);
    try result.nodes.ensureTotalCapacity(gpa, @max(32, tokens.len / 2 + 8));

    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    try hints.flagInvalidTokens(gpa, &result, source, tags, starts);

    var file_sig = Blake3.init(.{});
    var file_body = Blake3.init(.{});

    var idx: usize = 0;
    while (idx < tags.len and tags[idx] != .eof) {
        if (tags[idx] == .comment) {
            idx += 1;
            continue;
        }
        if (tags[idx] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, idx), "@budget")) {
            const ann_start = idx;
            const next = skipComments(tags, idx + 1);
            const ann_end = if (next < tags.len and tags[next] == .l_paren)
                consumeBalanced(tags, next, .l_paren, .r_paren) orelse next + 1
            else
                next;
            const h = hashRange(source, tokens, @intCast(ann_start), @intCast(ann_end));
            file_sig.update(&h);
            file_body.update(&h);
            idx = ann_end;
            continue;
        }
        const start_tok: u32 = @intCast(idx);
        var pref = try parse_attr.parsePrefix(gpa, &result, source, tokens, idx);
        if (!try parse_attr.validatePrefixTarget(gpa, &result, source, tokens, start_tok, &pref)) break;
        idx = pref.next_idx;
        const kw = tags[idx];
        if (kw == .kw_use) { idx = try parseUseDecl(gpa, &result, source, tokens, pool, start_tok, idx, pref.is_pub); continue; }
        if (kw == .kw_budget) { idx = (try parseBudgetDecl(gpa, &result, source, tokens, pool, start_tok, idx, pref.is_pub)) orelse break; continue; }
        const decl_kind = declKindAt(source, tokens, idx, pref.is_varying) orelse {
            const bs = starts[idx];
            const tok_end: u32 = @intCast(lexer.tokenEnd(source, kw, bs));
            const h = hints.diagnoseTopLevel(source, tokens, idx, bs, tok_end);
            try emitDiagFix(gpa, &result, source, bs, tok_end, "E_SYNTAX_TOP_LEVEL", h.message, lexer.sliceOf(source, tokens, idx), h.tip, h.fix);
            idx += 1;
            if (h.skip_extra_tok) {
                idx = skipComments(tags, idx);
                if (idx < tags.len and tags[idx] == .string) idx += 1;
            } else if (h.skip_decl_body) {
                idx = syncAfterBadName(source, tokens, idx) orelse break;
            }
            continue;
        };
        idx = (try parseNamedDecl(gpa, &result, source, tokens, pool, decl_kind, start_tok, idx, pref)) orelse break;
    }

    try result.nodes.append(gpa, .{ .kind = .root, .extra = @intCast(@min(result.decls.len, std.math.maxInt(u16))), .payload = 0 });

    for (result.decls.items(.sig_hash)) |h| file_sig.update(&h);
    for (result.decls.items(.body_hash)) |h| file_body.update(&h);
    file_sig.final(&result.file_sig_hash);
    file_body.final(&result.file_body_hash);
    return result;
}

fn parseUseDecl(gpa: std.mem.Allocator, result: *ParseResult, source: []const u8, tokens: *const TokenList, pool: *InternPool, start_tok: u32, use_start: usize, is_pub: bool) !usize {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    var idx = use_start + 1;
    var first_arg: ?usize = null;
    var last_arg: ?usize = null;
    var has_star = false;
    var has_gap_in_path = false;
    var extra_after_string = false;
    while (idx < tags.len and tags[idx] != .eof and !lexer.hasNewlineBetween(source, tokens, idx - 1, idx)) : (idx += 1) {
        if (tags[idx] == .comment) continue;
        if (tags[idx] == .star) {
            has_star = true;
            try emitDiag(gpa, result, source, starts[idx], starts[idx] + 1, "E_NO_BARREL_WILDCARD", "wildcard / barrel imports (`*`) are forbidden in Hull", "", "Import the exact owning module directly (systems over conventions).");
        }
        if (first_arg == null) {
            first_arg = idx;
        } else if (tags[first_arg.?] == .string) {
            extra_after_string = true;
        } else if (last_arg) |prev| {
            if (lexer.tokenEnd(source, tags[prev], starts[prev]) != starts[idx]) has_gap_in_path = true;
        }
        last_arg = idx;
    }
    const use_pos = starts[use_start];
    const use_end: u32 = @min(use_pos + 3, @as(u32, @intCast(source.len)));
    if (!has_star) {
        if (first_arg == null) {
            try emitDiag(gpa, result, source, use_pos, use_end, "E_USE_SYNTAX", "missing module path after `use`", "", "Write `use \"./module\"` or `use ./module`.");
        } else {
            const fa = first_arg.?;
            const la = last_arg.?;
            const arg_end: u32 = @intCast(lexer.tokenEnd(source, tags[la], starts[la]));
            if (starts[fa] <= use_end) {
                try emitDiag(gpa, result, source, use_pos, arg_end, "E_USE_SYNTAX", "expected whitespace between `use` and module path", "", "Separate `use` from the path with a space, e.g. `use ./dom`.");
            } else if (tags[fa] == .string) {
                const raw_str = lexer.sliceOf(source, tokens, fa);
                if (raw_str.len < 3 or raw_str[raw_str.len - 1] != '"') {
                    try emitDiag(gpa, result, source, starts[fa], arg_end, "E_USE_SYNTAX", "malformed or empty string path in `use` declaration", raw_str, "Provide a non-empty quoted module path, e.g. `use \"./tokens\"`.");
                } else if (extra_after_string) {
                    try emitDiag(gpa, result, source, starts[fa], arg_end, "E_USE_SYNTAX", "unexpected trailing tokens in `use` declaration", "", "Put each `use` import on its own line with a single module path.");
                }
            } else if (has_gap_in_path) {
                try emitDiag(gpa, result, source, starts[fa], arg_end, "E_USE_SYNTAX", "malformed `use` path contains unexpected whitespace", "", "Write a contiguous path like `use ./dom` or a quoted path `use \"./dom\"`.");
            }
        }
    }
    const end_tok: u32 = @intCast(idx);
    const node_idx: u32 = @intCast(result.nodes.items.len);
    try result.nodes.append(gpa, .{ .kind = .use_decl, .flags = if (is_pub) 1 else 0, .payload = start_tok });
    const h = hashRange(source, tokens, start_tok, end_tok);
    const name_id = if (first_arg) |fa| try pool.intern(gpa, lexer.sliceOf(source, tokens, fa)) else .empty;
    try result.decls.append(gpa, .{ .kind = .use_decl, .is_pub = is_pub, .name_id = name_id, .name_tok = @intCast(first_arg orelse @min(use_start + 1, tags.len - 1)), .start_tok = start_tok, .body_start_tok = end_tok, .end_tok = end_tok, .node_idx = node_idx, .sig_hash = h, .body_hash = h });
    return idx;
}

fn parseBudgetDecl(gpa: std.mem.Allocator, result: *ParseResult, source: []const u8, tokens: *const TokenList, pool: *InternPool, start_tok: u32, kw_idx: usize, is_pub: bool) !?usize {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const idx = skipComments(tags, kw_idx + 1);
    if (idx >= tags.len or tags[idx] != .l_brace) {
        const kw_pos = starts[kw_idx];
        try emitDiag(gpa, result, source, kw_pos, @min(kw_pos + 6, @as(u32, @intCast(source.len))), "E_SYNTAX_BODY", "expected `{` after `budget`", "", "Write `budget { cold_bytes: 4KB, hull_bytes: 64B }`.");
        return idx;
    }
    const body_start: u32 = @intCast(idx);
    const end_tok = consumeBalanced(tags, idx, .l_brace, .r_brace) orelse {
        try emitDiag(gpa, result, source, starts[body_start], starts[body_start] + 1, "E_SYNTAX_UNCLOSED", "unclosed `{` in `budget` block", "", "Add matching `}` to close the budget block.");
        return null;
    };
    const children = try emitBlockChildren(gpa, result, tags, body_start + 1, end_tok - 1);
    const node_idx: u32 = @intCast(result.nodes.items.len);
    try result.nodes.append(gpa, .{ .kind = .budget_decl, .extra = children, .payload = start_tok });
    const h = hashRange(source, tokens, start_tok, end_tok);
    try result.decls.append(gpa, .{ .kind = .budget, .is_pub = is_pub, .name_id = try pool.intern(gpa, "budget"), .name_tok = start_tok, .start_tok = start_tok, .body_start_tok = body_start, .end_tok = end_tok, .node_idx = node_idx, .sig_hash = h, .body_hash = h });
    return end_tok;
}

fn parseNamedDecl(gpa: std.mem.Allocator, result: *ParseResult, source: []const u8, tokens: *const TokenList, pool: *InternPool, decl_kind: DeclKind, start_tok: u32, kw_idx: usize, pref: parse_attr.DeclPrefix) !?usize {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    var idx = skipComments(tags, kw_idx + 1);

    const name_valid = idx < tags.len and switch (decl_kind) {
        .test_block, .fuzz_block, .bench_block => tags[idx] == .string,
        .route => tags[idx] == .string or tags[idx] == .ident,
        else => tags[idx] == .ident,
    };
    if (!name_valid) {
        const err_pos = starts[@min(idx, starts.len - 1)];
        const tip = switch (decl_kind) {
            .test_block, .fuzz_block, .bench_block => "Add a quoted string name after `test`, `fuzz`, or `bench`.",
            .route => "Add a quoted route path (e.g. `\"/tasks/:id\"`) or identifier name after `route`.",
            else => "Add an identifier name after the declaration keyword.",
        };
        try emitDiag(gpa, result, source, err_pos, @min(err_pos + 1, @as(u32, @intCast(source.len))), "E_SYNTAX_NAME", "missing declaration name", "", tip);
        return syncAfterBadName(source, tokens, idx);
    }
    const name_tok: u32 = @intCast(idx);
    const name_tag = tags[name_tok];
    const name_id = try pool.intern(gpa, lexer.sliceOf(source, tokens, name_tok));
    idx += 1;

    var capacity: u32 = 1;
    var policy: OverflowPolicy = .reject;
    var persist = false;
    var is_optimistic = false;
    if (decl_kind == .hull) idx = try parseSlabCapacity(gpa, result, source, tokens, idx, &capacity, &policy);

    const allow_bodiless = decl_kind == .route or decl_kind == .query or decl_kind == .stream;
    var pdepth: usize = 0;
    var bdepth: usize = 0;
    while (idx < tags.len and tags[idx] != .eof) : (idx += 1) {
        const t = tags[idx];
        switch (t) {
            .l_paren => pdepth += 1,
            .r_paren => if (pdepth == 0) {
                try emitDiag(gpa, result, source, starts[idx], starts[idx] + 1, "E_SYNTAX_DELIM", "unmatched `)` in declaration header", "", "Remove the extra `)` or balance opening `(`.");
            } else {
                pdepth -= 1;
            },
            .l_bracket => bdepth += 1,
            .r_bracket => if (bdepth > 0) {
                bdepth -= 1;
            },
            .l_brace => if (pdepth == 0 and bdepth == 0) break,
            .kw_persist => if (decl_kind == .hull and pdepth == 0 and bdepth == 0) {
                persist = true;
            },
            .kw_optimistic => if (decl_kind == .action and pdepth == 0 and bdepth == 0) {
                is_optimistic = true;
            },
            else => if (allow_bodiless and pdepth == 0 and bdepth == 0 and isTopLevelStartAt(source, tokens, idx)) {
                if (!(decl_kind == .route and t == .kw_view)) break;
            },
        }
    }

    if (pref.is_gpu_only and (persist or policy != .reject)) {
        try emitDiag(gpa, result, source, starts[pref.gpu_tok], starts[pref.gpu_tok] + 3, "E_SYNTAX_GPU_HULL", "`gpu hull` cannot have `persist` or an overflow policy", "", "These features need table data in CPU memory. Remove them, or remove `gpu`.");
    }

    var body_start_tok: u32 = @intCast(idx);
    var end_tok: u32 = @intCast(idx);
    var child_count: u16 = 0;
    if (idx < tags.len and tags[idx] == .l_brace) {
        body_start_tok = @intCast(idx);
        end_tok = consumeBalanced(tags, idx, .l_brace, .r_brace) orelse {
            try emitDiag(gpa, result, source, starts[body_start_tok], starts[body_start_tok] + 1, "E_SYNTAX_UNCLOSED", "unclosed `{` in declaration body", "", "Add matching `}` to close this block.");
            return null;
        };
        child_count = try emitBlockChildren(gpa, result, tags, body_start_tok + 1, end_tok - 1);
        try hints.scanBodySlips(gpa, result, source, tokens, decl_kind, body_start_tok + 1, end_tok - 1);
    } else if (!allow_bodiless) {
        try emitDiag(gpa, result, source, starts[name_tok], @intCast(lexer.tokenEnd(source, name_tag, starts[name_tok])), "E_SYNTAX_BODY", "expected `{` to start declaration body", "", "Add a `{ ... }` block for this declaration.");
        return null;
    }

    const node_idx: u32 = @intCast(result.nodes.items.len);
    const flags: u8 = (@as(u8, @intFromBool(pref.is_pub))) | (if (policy != .reject) @as(u8, 4) else 0) | (if (persist) @as(u8, 8) else 0) | (if (is_optimistic) @as(u8, 16) else 0) | (if (pref.is_shared) @as(u8, 32) else 0) | (if (pref.is_compute) @as(u8, 64) else 0) | (if (pref.is_gpu_only) @as(u8, 128) else 0);
    try result.nodes.append(gpa, .{ .kind = ast.declToNodeKind(decl_kind), .flags = flags, .extra = child_count, .payload = @intFromEnum(name_id) });

    const sig_end: u32 = switch (decl_kind) {
        .action, .view, .test_block, .fuzz_block, .bench_block => body_start_tok,
        else => end_tok,
    };
    var hasher = Blake3.init(.{});
    hashRangeInto(&hasher, source, tokens, start_tok, sig_end);
    var sig_hash: [32]u8 = undefined;
    var body_hash: [32]u8 = undefined;
    if (sig_end < end_tok) {
        var sig_clone = hasher;
        sig_clone.final(&sig_hash);
        hashRangeInto(&hasher, source, tokens, sig_end, end_tok);
        hasher.final(&body_hash);
    } else {
        hasher.final(&sig_hash);
        body_hash = sig_hash;
    }
    try result.decls.append(gpa, .{
        .kind = decl_kind,
        .is_pub = pref.is_pub,
        .persist = persist,
        .is_optimistic = is_optimistic,
        .is_shared = pref.is_shared,
        .is_diff = pref.is_diff,
        .is_compute = pref.is_compute,
        .is_gpu_only = pref.is_gpu_only,
        .is_uniform = pref.is_uniform,
        .is_workgroup = pref.is_workgroup,
        .is_ephemeral = pref.is_ephemeral,
        .layout_kind = pref.layout_kind,
        .is_varying = pref.is_varying,
        .is_vertex = pref.is_vertex,
        .is_fragment = pref.is_fragment,
        .is_gpu_fn = pref.is_gpu_fn,
        .workgroup_size = pref.workgroup_size,
        .tune = pref.tune,
        .name_id = name_id,
        .name_tok = name_tok,
        .start_tok = start_tok,
        .body_start_tok = body_start_tok,
        .end_tok = end_tok,
        .node_idx = node_idx,
        .capacity = capacity,
        .policy = policy,
        .sig_hash = sig_hash,
        .body_hash = body_hash,
    });
    return end_tok;
}

fn parseSlabCapacity(gpa: std.mem.Allocator, result: *ParseResult, source: []const u8, tokens: *const TokenList, start_idx: usize, capacity: *u32, policy: *OverflowPolicy) !usize {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    var idx = start_idx;
    if (idx >= tags.len or tags[idx] != .l_bracket) return idx;
    idx = skipComments(tags, idx + 1);
    if (idx < tags.len and tags[idx] == .number) {
        capacity.* = ast.parseUnsignedStripUnderscore(lexer.sliceOf(source, tokens, idx)) orelse 0;
        if (capacity.* == 0) try emitDiag(gpa, result, source, starts[idx], @intCast(lexer.tokenEnd(source, .number, starts[idx])), "E_INVALID_CAPACITY", "slab table capacity must be a positive integer", lexer.sliceOf(source, tokens, idx), "Use an integer capacity >= 1, e.g. `hull Tasks[1024]`.");
        idx = skipComments(tags, idx + 1);
        if (idx < tags.len and tags[idx] == .comma) {
            idx = skipComments(tags, idx + 1);
            if (idx < tags.len and tags[idx] == .ident) {
                const p_word = lexer.sliceOf(source, tokens, idx);
                if (std.mem.eql(u8, p_word, "reject")) policy.* = .reject else if (std.mem.eql(u8, p_word, "ring")) policy.* = .ring else if (std.mem.eql(u8, p_word, "lru")) policy.* = .lru else if (std.mem.eql(u8, p_word, "drop_newest")) policy.* = .drop_newest else {
                    const bs = starts[idx];
                    const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
                    const ph = hints.diagnoseOverflowPolicy(p_word, bs, be);
                    try emitDiagFix(gpa, result, source, bs, be, "E_UNKNOWN_POLICY", "unknown slab overflow policy", p_word, ph.tip, ph.fix);
                }
                idx = skipComments(tags, idx + 1);
            }
        }
    }
    if (idx < tags.len and tags[idx] == .r_bracket) return idx + 1;
    const err_pos = starts[@min(idx, starts.len - 1)];
    try emitDiag(gpa, result, source, err_pos, @min(err_pos + 1, @as(u32, @intCast(source.len))), "E_SYNTAX_DELIM", "expected `]` after slab capacity/policy", "", "Close table capacity with `]`, e.g. `hull Logs[1024, ring]`.");
    return idx;
}

fn keywordToDeclKind(kw: Tag) ?DeclKind {
    return switch (kw) {
        .kw_theme => .theme, .kw_style => .style, .kw_enum => .enum_decl, .kw_machine => .machine, .kw_hitch => .hitch, .kw_spec => .spec,
        .kw_hull => .hull, .kw_route => .route, .kw_wire => .wire, .kw_query => .query, .kw_stream => .stream,
        .kw_action => .action, .kw_view => .view, .kw_test => .test_block, .kw_fuzz => .fuzz_block, .kw_bench => .bench_block,
        else => null,
    };
}

fn declKindAt(source: []const u8, tokens: *const TokenList, idx: usize, is_varying: bool) ?DeclKind {
    const kw = tokens.items(.tag)[idx];
    if (keywordToDeclKind(kw)) |dk| return dk;
    if (kw == .ident) {
        const w = lexer.sliceOf(source, tokens, idx);
        if (std.mem.eql(u8, w, "fn")) return .action;
        if (is_varying and std.mem.eql(u8, w, "struct")) return .spec;
    }
    return null;
}

fn isTopLevelStartAt(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    const t = tokens.items(.tag)[idx];
    return t == .kw_pub or t == .kw_use or t == .kw_budget or parse_attr.isGpuHullPrefix(source, tokens, idx) or parse_attr.isUniformHullPrefix(source, tokens, idx) or parse_attr.isWorkgroupAnnotation(source, tokens, idx) or parse_attr.isEphemeralAnnotation(source, tokens, idx) or parse_attr.isLayoutAnnotation(source, tokens, idx) or parse_attr.isVaryingAnnotation(source, tokens, idx) or parse_attr.isVertexAnnotation(source, tokens, idx) or parse_attr.isFragmentAnnotation(source, tokens, idx) or parse_attr.isGpuFnAnnotation(source, tokens, idx) or parse_attr.isSharedAnnotation(source, tokens, idx) or parse_attr.isDiffAnnotation(source, tokens, idx) or parse_attr.isComputeAnnotation(source, tokens, idx) or parse_attr.isTuneAnnotation(source, tokens, idx) or declKindAt(source, tokens, idx, false) != null;
}

fn emitBlockChildren(gpa: std.mem.Allocator, result: *ParseResult, tags: []const Tag, start: usize, end: usize) !u16 {
    var count: u16 = 0;
    for (start..end) |i| {
        const nk: ?NodeKind = switch (tags[i]) {
            .kw_let => .stmt_let, .kw_emit => .stmt_emit, .kw_dispatch => .stmt_dispatch, .kw_assert => .stmt_assert,
            .kw_return => .stmt_return, .kw_if => .stmt_if, .kw_match => .stmt_match, .kw_each => .stmt_each,
            .kw_for => .stmt_for, .kw_index => .index_entry, .kw_derived => .derived_entry, .kw_capability => .capability_entry,
            .kw_op => .op_entry, else => null,
        };
        if (nk) |k| {
            try result.nodes.append(gpa, .{ .kind = k, .payload = @intCast(i) });
            count +|= 1;
        }
    }
    return count;
}

fn emitDiag(gpa: std.mem.Allocator, result: *ParseResult, source: []const u8, bs: u32, be: u32, code: []const u8, msg: []const u8, ce: []const u8, tip: []const u8) !void {
    return emitDiagFix(gpa, result, source, bs, be, code, msg, ce, tip, null);
}

fn emitDiagFix(gpa: std.mem.Allocator, result: *ParseResult, source: []const u8, bs: u32, be: u32, code: []const u8, msg: []const u8, ce: []const u8, tip: []const u8, fix: ?ast.Fix) !void {
    const lc = lexer.lineCol(source, bs);
    try result.diagnostics.append(gpa, .{ .code = code, .message = msg, .counterexample = ce, .tip = tip, .byte_start = bs, .byte_end = be, .line = lc.line, .col = lc.col, .fix = fix });
}

fn skipComments(tags: []const Tag, start: usize) usize {
    var i = start;
    while (i < tags.len and tags[i] == .comment) : (i += 1) {}
    return i;
}

fn syncAfterBadName(source: []const u8, tokens: *const TokenList, bad_idx: usize) ?usize {
    const tags = tokens.items(.tag);
    var i = bad_idx;
    if (i < tags.len and tags[i] == .l_brace) return if (consumeBalanced(tags, i, .l_brace, .r_brace)) |e| @as(usize, e) else null;
    if (i < tags.len and tags[i] != .eof and !isTopLevelStartAt(source, tokens, i)) i += 1;
    while (i < tags.len and tags[i] != .eof) : (i += 1) {
        if (tags[i] == .l_brace) return if (consumeBalanced(tags, i, .l_brace, .r_brace)) |e| @as(usize, e) else null;
        if (isTopLevelStartAt(source, tokens, i)) return i;
    }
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

fn hashRangeInto(hasher: *Blake3, source: []const u8, tokens: *const TokenList, start: u32, end: u32) void {
    const tags = tokens.items(.tag);
    var buf: [4096]u8 = undefined;
    var blen: usize = 0;
    for (start..end) |i| {
        const t = tags[i];
        if (t == .comment or t == .eof) continue;
        const lexeme = lexer.sliceOf(source, tokens, i);
        const need = 5 + lexeme.len;
        if (need > buf.len) {
            if (blen > 0) {
                hasher.update(buf[0..blen]);
                blen = 0;
            }
            buf[0] = @intFromEnum(t);
            std.mem.writeInt(u32, buf[1..5], @intCast(lexeme.len), .little);
            hasher.update(buf[0..5]);
            hasher.update(lexeme);
            continue;
        }
        if (blen + need > buf.len) {
            hasher.update(buf[0..blen]);
            blen = 0;
        }
        buf[blen] = @intFromEnum(t);
        std.mem.writeInt(u32, buf[blen + 1 ..][0..4], @intCast(lexeme.len), .little);
        @memcpy(buf[blen + 5 ..][0..lexeme.len], lexeme);
        blen += need;
    }
    if (blen > 0) hasher.update(buf[0..blen]);
}

fn hashRange(source: []const u8, tokens: *const TokenList, start: u32, end: u32) [32]u8 {
    var hasher = Blake3.init(.{});
    hashRangeInto(&hasher, source, tokens, start, end);
    var out: [32]u8 = undefined;
    hasher.final(&out);
    return out;
}
