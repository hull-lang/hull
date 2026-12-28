//! Top-level declaration prefix/attribute parser (`pub`, `gpu`, `@shared`, `@compute`,
//! `@compute(x)`, `@compute(x, y)`, `@compute(x, y, z)`, and the `workgroup:` label form).
//! Pure Layer 1: imports ONLY `std`, `lexer.zig`, and `ast.zig`.

const std = @import("std");
const lexer = @import("lexer.zig");
const ast = @import("ast.zig");
const parse_tune = @import("parse_tune.zig");
const parse_layout = @import("parse_layout.zig");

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
    is_diff: bool = false,
    is_compute: bool = false,
    is_gpu_only: bool = false,
    is_uniform: bool = false,
    is_workgroup: bool = false,
    is_ephemeral: bool = false,
    is_varying: bool = false,
    is_vertex: bool = false,
    is_fragment: bool = false,
    is_gpu_fn: bool = false,
    has_layout: bool = false,
    layout_kind: ast.LayoutKind = .soa,
    workgroup_size: [3]u32 = ast.DEFAULT_WORKGROUP_SIZE,
    tune: ast.TuneSpec = .{},
    shared_tok: u32 = 0,
    diff_tok: u32 = 0,
    compute_tok: u32 = 0,
    tune_tok: u32 = 0,
    layout_tok: u32 = 0,
    gpu_tok: u32 = 0,
    workgroup_tok: u32 = 0,
    ephemeral_tok: u32 = 0,
    varying_tok: u32 = 0,
    stage_tok: u32 = 0,
    gpu_fn_tok: u32 = 0,
    next_idx: usize = 0,
};

pub fn isSharedAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return isAnn(source, tokens, idx, "@shared");
}

pub fn isDiffAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return isAnn(source, tokens, idx, "@diff");
}

pub fn isComputeAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return isAnn(source, tokens, idx, "@compute");
}

pub fn isEphemeralAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return isAnn(source, tokens, idx, "@ephemeral");
}

pub fn isWorkgroupAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return isAnn(source, tokens, idx, "@workgroup");
}

pub fn isVaryingAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return isAnn(source, tokens, idx, "@varying");
}

pub fn isVertexAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return isAnn(source, tokens, idx, "@vertex");
}

pub fn isFragmentAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return isAnn(source, tokens, idx, "@fragment");
}

pub fn isGpuFnAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return isAnn(source, tokens, idx, "@gpu_fn");
}

pub fn isTuneAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return parse_tune.isTuneAnnotation(source, tokens, idx);
}

pub fn isLayoutAnnotation(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return parse_layout.isLayoutAnnotation(source, tokens, idx);
}

fn isAnn(source: []const u8, tokens: *const TokenList, idx: usize, name: []const u8) bool {
    return tokens.items(.tag)[idx] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, idx), name);
}

/// True for the contextual `gpu` word of `gpu hull Name[Cap] { ... }`.
pub fn isGpuHullPrefix(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return isHullPrefixWord(source, tokens, idx, "gpu");
}

/// True for the contextual `uniform` word of `uniform hull Name[1] { ... }`.
pub fn isUniformHullPrefix(source: []const u8, tokens: *const TokenList, idx: usize) bool {
    return isHullPrefixWord(source, tokens, idx, "uniform");
}

fn isHullPrefixWord(source: []const u8, tokens: *const TokenList, idx: usize, word: []const u8) bool {
    const tags = tokens.items(.tag);
    if (tags[idx] != .ident or !std.mem.eql(u8, lexer.sliceOf(source, tokens, idx), word)) return false;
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
        } else if (!pref.is_uniform and isUniformHullPrefix(source, tokens, idx)) {
            pref.is_uniform = true;
            pref.is_gpu_only = true;
            pref.gpu_tok = @intCast(idx);
            idx = skipComments(tags, idx + 1);
        } else if (!pref.is_workgroup and isWorkgroupAnnotation(source, tokens, idx)) {
            pref.is_workgroup = true;
            pref.is_gpu_only = true;
            pref.workgroup_tok = @intCast(idx);
            idx = skipComments(tags, idx + 1);
        } else if (!pref.is_ephemeral and isEphemeralAnnotation(source, tokens, idx)) {
            pref.is_ephemeral = true;
            pref.ephemeral_tok = @intCast(idx);
            idx = skipComments(tags, idx + 1);
        } else if (!pref.is_varying and isVaryingAnnotation(source, tokens, idx)) {
            pref.is_varying = true;
            pref.varying_tok = @intCast(idx);
            idx = skipComments(tags, idx + 1);
        } else if (!pref.is_vertex and isVertexAnnotation(source, tokens, idx)) {
            pref.is_vertex = true;
            pref.stage_tok = @intCast(idx);
            idx = skipComments(tags, idx + 1);
        } else if (!pref.is_fragment and isFragmentAnnotation(source, tokens, idx)) {
            pref.is_fragment = true;
            pref.stage_tok = @intCast(idx);
            idx = skipComments(tags, idx + 1);
        } else if (!pref.is_gpu_fn and isGpuFnAnnotation(source, tokens, idx)) {
            pref.is_gpu_fn = true;
            pref.gpu_fn_tok = @intCast(idx);
            idx = skipComments(tags, idx + 1);
        } else if (!pref.is_shared and isSharedAnnotation(source, tokens, idx)) {
            pref.is_shared = true;
            pref.shared_tok = @intCast(idx);
            idx = skipComments(tags, idx + 1);
        } else if (!pref.is_diff and isDiffAnnotation(source, tokens, idx)) {
            pref.is_diff = true;
            pref.diff_tok = @intCast(idx);
            idx = skipComments(tags, idx + 1);
        } else if (!pref.is_compute and isComputeAnnotation(source, tokens, idx)) {
            pref.is_compute = true;
            pref.compute_tok = @intCast(idx);
            idx = skipComments(tags, idx + 1);
            if (idx < tags.len and tags[idx] == .l_paren) {
                idx = try parseComputeArgs(gpa, result, source, tokens, idx, &pref.workgroup_size);
                idx = skipComments(tags, idx);
            }
        } else if (parse_tune.isTuneAnnotation(source, tokens, idx)) {
            if (pref.tune.has_tune) {
                const bs = tokens.items(.start)[idx];
                try parse_tune.emitTuneDiag(gpa, result, source, bs, bs + 5, "duplicate `@tune` annotation on declaration", "@tune", "Specify `@tune` at most once per declaration.");
                idx = skipComments(tags, idx + 1);
                if (idx < tags.len and tags[idx] == .l_paren) {
                    idx = consumeBalanced(tags, idx, .l_paren, .r_paren) orelse idx + 1;
                    idx = skipComments(tags, idx);
                }
            } else {
                pref.tune.has_tune = true;
                pref.tune_tok = @intCast(idx);
                idx = skipComments(tags, idx + 1);
                if (idx < tags.len and tags[idx] == .l_paren) {
                    idx = try parse_tune.parseTuneArgs(gpa, result, source, tokens, idx, &pref.tune);
                    idx = skipComments(tags, idx);
                }
            }
        } else if (parse_layout.isLayoutAnnotation(source, tokens, idx)) {
            const bs = tokens.items(.start)[idx];
            if (pref.has_layout) {
                try parse_layout.emitLayoutDiag(gpa, result, source, bs, bs + 7, "duplicate `@layout` annotation on declaration", "@layout", "Specify `@layout(...)` at most once per `hull` declaration.");
                idx = skipComments(tags, idx + 1);
                if (idx < tags.len and tags[idx] == .l_paren) {
                    idx = consumeBalanced(tags, idx, .l_paren, .r_paren) orelse idx + 1;
                    idx = skipComments(tags, idx);
                }
            } else {
                pref.has_layout = true;
                pref.layout_tok = @intCast(idx);
                idx = skipComments(tags, idx + 1);
                if (idx < tags.len and tags[idx] == .l_paren) {
                    idx = try parse_layout.parseLayoutArgs(gpa, result, source, tokens, idx, &pref.layout_kind);
                    idx = skipComments(tags, idx);
                } else {
                    try parse_layout.emitLayoutDiag(gpa, result, source, bs, bs + 7, "`@layout` requires an argument (`soa` or `aosoa4`)", "@layout", "Write `@layout(soa)` or `@layout(aosoa4)` directly before `hull Name[Cap] { ... }`.");
                }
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
        } else if (pref.is_diff) {
            try emitDiag(gpa, result, source, starts[pref.diff_tok], starts[pref.diff_tok] + 5, "E_SYNTAX_DIFF", "dangling `@diff` annotation with no `fn` declaration", "", "Follow `@shared @diff` with `fn name(x: f32, ...) -> f32 { ... }`.");
        } else if (pref.is_vertex or pref.is_fragment) {
            const len: u32 = if (pref.is_vertex) 7 else 9;
            try emitDiag(gpa, result, source, starts[pref.stage_tok], starts[pref.stage_tok] + len, "E_SYNTAX_RENDER", "dangling render stage annotation with no `fn` declaration", "", "Follow `@vertex` or `@fragment` with `fn name(...) -> Ret { ... }`.");
        } else if (pref.is_gpu_fn) {
            try emitDiag(gpa, result, source, starts[pref.gpu_fn_tok], starts[pref.gpu_fn_tok] + 7, "E_SYNTAX_GPU_FN", "dangling `@gpu_fn` annotation with no `fn` declaration", "", "Follow `@gpu_fn` with `fn name(...) -> Ret { ... }`.");
        } else if (pref.is_varying) {
            try emitDiag(gpa, result, source, starts[pref.varying_tok], starts[pref.varying_tok] + 8, "E_SYNTAX_VARYING", "dangling `@varying` annotation with no `struct` declaration", "", "Follow `@varying` with `struct Name { @builtin(position) ... }`.");
        } else if (pref.is_workgroup) {
            try emitDiag(gpa, result, source, starts[pref.workgroup_tok], starts[pref.workgroup_tok] + 10, "E_SYNTAX_WORKGROUP", "dangling `@workgroup` annotation with no `hull` declaration", "", "Follow `@workgroup` with `hull Name { ... }`.");
        } else if (pref.is_ephemeral) {
            try emitDiag(gpa, result, source, starts[pref.ephemeral_tok], starts[pref.ephemeral_tok] + 10, "E_SYNTAX_EPHEMERAL", "dangling `@ephemeral` annotation with no `hull` declaration", "", "Follow `@ephemeral` with `hull Name[Cap] { ... }`.");
        } else if (pref.has_layout) {
            try parse_layout.emitLayoutDiag(gpa, result, source, starts[pref.layout_tok], starts[pref.layout_tok] + 7, "dangling `@layout` annotation with no `hull` declaration", "@layout", "Follow `@layout(aosoa4)` with `hull Name[Cap] { ... }`.");
        } else if (pref.tune.has_tune) {
            try parse_tune.emitTuneDiag(gpa, result, source, starts[pref.tune_tok], starts[pref.tune_tok] + 5, "dangling `@tune` annotation with no `action` or `fn` declaration", "@tune", "Follow `@tune` with `action`, `fn`, or `@compute fn`.");
        } else {
            try emitDiag(gpa, result, source, starts[start_tok], starts[start_tok] + 3, "E_SYNTAX_PUB", "dangling `pub` modifier with no declaration", "", "Follow `pub` with hull, action, fn, view, route, wire, query, stream, theme, style, enum, machine, hitch, or spec.");
        }
        return false;
    }
    const is_fn = tags[idx] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, idx), "fn");
    const is_struct = tags[idx] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, idx), "struct");
    if (pref.is_shared and !is_fn) {
        try emitDiag(gpa, result, source, starts[pref.shared_tok], starts[pref.shared_tok] + 7, "E_SYNTAX_SHARED", "`@shared` can only annotate a `fn` declaration", "", "Place `@shared` directly before `fn name(...) -> Ret { ... }`.");
        pref.is_shared = false;
    }
    if (pref.is_diff and (!is_fn or !pref.is_shared)) {
        try emitDiag(gpa, result, source, starts[pref.diff_tok], starts[pref.diff_tok] + 5, "E_SYNTAX_DIFF", "`@diff` can only annotate a `@shared fn` declaration", "", "Write `@shared @diff fn name(x: f32, ...) -> f32 { ... }`.");
        pref.is_diff = false;
    }
    if (pref.is_compute and !is_fn) {
        try emitDiag(gpa, result, source, starts[pref.compute_tok], starts[pref.compute_tok] + 8, "E_SYNTAX_COMPUTE", "`@compute` can only annotate a `fn` declaration", "", "Place `@compute` directly before `fn name(gid: u32, ...) { ... }`.");
        pref.is_compute = false;
    }
    if (pref.is_compute and pref.is_shared) {
        try emitDiag(gpa, result, source, starts[pref.compute_tok], starts[pref.compute_tok] + 8, "E_SYNTAX_COMPUTE", "`@compute` and `@shared` cannot be combined on the same `fn`", "", "Use `@shared fn` for pure helper functions and `@compute fn` for GPU/CPU compute kernels.");
        pref.is_compute = false;
    }
    if ((pref.is_vertex or pref.is_fragment) and !is_fn) {
        const len: u32 = if (pref.is_vertex) 7 else 9;
        try emitDiag(gpa, result, source, starts[pref.stage_tok], starts[pref.stage_tok] + len, "E_SYNTAX_RENDER", "`@vertex` and `@fragment` can only annotate a `fn` declaration", "", "Place `@vertex` or `@fragment` directly before `fn name(...) -> Ret { ... }`.");
        pref.is_vertex = false;
        pref.is_fragment = false;
    }
    if ((pref.is_vertex and pref.is_fragment) or ((pref.is_vertex or pref.is_fragment) and (pref.is_compute or pref.is_shared or pref.is_gpu_fn))) {
        try emitDiag(gpa, result, source, starts[pref.stage_tok], starts[pref.stage_tok] + 7, "E_SYNTAX_RENDER", "cannot combine multiple GPU stage annotations on the same `fn`", "", "Use one of `@shared`, `@gpu_fn`, `@compute`, `@vertex`, or `@fragment` per `fn`.");
        pref.is_vertex = false;
        pref.is_fragment = false;
        pref.is_gpu_fn = false;
    }
    if (pref.is_gpu_fn and !is_fn) {
        try emitDiag(gpa, result, source, starts[pref.gpu_fn_tok], starts[pref.gpu_fn_tok] + 7, "E_SYNTAX_GPU_FN", "`@gpu_fn` can only annotate a `fn` declaration", "", "Place `@gpu_fn` directly before `fn name(...) -> Ret { ... }`.");
        pref.is_gpu_fn = false;
    }
    if (pref.is_gpu_fn and (pref.is_compute or pref.is_shared)) {
        try emitDiag(gpa, result, source, starts[pref.gpu_fn_tok], starts[pref.gpu_fn_tok] + 7, "E_SYNTAX_GPU_FN", "`@gpu_fn` cannot be combined with `@shared` or `@compute`", "", "Use `@gpu_fn` for GPU-only helpers reading hull tables, `@shared` for CPU+GPU math, or `@compute` for compute kernels.");
        pref.is_gpu_fn = false;
    }
    if (pref.is_varying and !is_struct) {
        try emitDiag(gpa, result, source, starts[pref.varying_tok], starts[pref.varying_tok] + 8, "E_SYNTAX_VARYING", "`@varying` can only annotate a `struct` declaration", "", "Write `@varying struct VsOut { @builtin(position) clip_pos: Vec4 }`.");
        pref.is_varying = false;
    }
    if (pref.is_workgroup and tags[idx] != .kw_hull) {
        try emitDiag(gpa, result, source, starts[pref.workgroup_tok], starts[pref.workgroup_tok] + 10, "E_SYNTAX_WORKGROUP", "`@workgroup` can only annotate a `hull` declaration", "", "Write `@workgroup hull Name { ... }`.");
        pref.is_workgroup = false;
    }
    if (pref.is_workgroup and (pref.is_uniform or pref.is_ephemeral or pref.has_layout)) {
        try emitDiag(gpa, result, source, starts[pref.workgroup_tok], starts[pref.workgroup_tok] + 10, "E_SYNTAX_WORKGROUP", "`@workgroup hull` cannot combine with `uniform`, `@ephemeral`, or `@layout`", "", "Declare workgroup SRAM tables simply as `@workgroup hull Name { ... }`.");
        pref.is_uniform = false;
        pref.is_ephemeral = false;
        pref.has_layout = false;
    }
    if (pref.is_ephemeral and tags[idx] != .kw_hull) {
        try emitDiag(gpa, result, source, starts[pref.ephemeral_tok], starts[pref.ephemeral_tok] + 10, "E_SYNTAX_EPHEMERAL", "`@ephemeral` can only annotate a `hull` declaration", "", "Write `@ephemeral hull Name[Cap] { ... }`.");
        pref.is_ephemeral = false;
    }
    if (pref.has_layout and tags[idx] != .kw_hull) {
        const ls = starts[pref.layout_tok];
        try parse_layout.emitLayoutDiag(gpa, result, source, ls, ls + 7, "`@layout(...)` can only annotate a `hull` declaration", lexer.sliceOf(source, tokens, idx), "Place `@layout(aosoa4)` directly before `hull Name[Cap] { ... }`.");
        pref.layout_kind = .soa;
        pref.has_layout = false;
    }
    if (pref.tune.has_tune) {
        const ts = starts[pref.tune_tok];
        const valid_decl = (tags[idx] == .kw_action or is_fn) and
            !pref.is_shared and !pref.is_vertex and !pref.is_fragment and !pref.is_gpu_fn and
            !pref.is_varying and !pref.is_ephemeral and !pref.is_gpu_only and !pref.has_layout;
        if (!valid_decl) {
            try parse_tune.emitTuneDiag(gpa, result, source, ts, ts + 5, "`@tune` can only annotate `action`, `fn`, or `@compute fn`", lexer.sliceOf(source, tokens, idx), "Place `@tune` before a CPU `action`/`fn` or a GPU `@compute fn`.");
            pref.tune = .{};
        } else if (pref.is_compute and pref.tune.hasCpuKeys()) {
            try parse_tune.emitTuneDiag(gpa, result, source, ts, ts + 5, "CPU tuning keys (`tile`, `unroll`) cannot be used on `@compute fn`", "@tune", "Use GPU keys (`workgroup`, `items`, `vec`) on `@compute fn`, or remove `@compute`.");
            pref.tune = .{};
        } else if (!pref.is_compute and pref.tune.hasGpuKeys()) {
            try parse_tune.emitTuneDiag(gpa, result, source, ts, ts + 5, "GPU tuning keys (`workgroup`, `items`, `vec`) can only be used on `@compute fn`", "@tune", "Use CPU keys (`tile`, `unroll`) on `action`/`fn`, or add `@compute`.");
            pref.tune = .{};
        }
    }
    return true;
}
