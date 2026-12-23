//! Pass 22: Fail-closed static verifier for `@layout(aosoa4)` CPU-only hot tables (`E_LAYOUT_INVALID`).
//! Enforces:
//! - Prohibited on `gpu hull`, `uniform hull`, `persist hull`, and tables with `index` / `derived`.
//! - Requires `capacity >= 4` and `capacity % 4 == 0`.
//! - Requires at least one column, and every column must be `[Cap]f32`, `[Cap]i32`, `[Cap]u32`,
//!   or shorthand `f32`/`i32`/`u32` (no `f64`, `u8`, `u16`, `Vec3`, `Arena`, `Utf8`, `Handle`, `?T`,
//!   `bool`, enums, or mismatched array lengths).
//! - Rejects any reference to an `@layout(aosoa4)` table from `@compute`, `@vertex`, `@fragment`,
//!   or `@gpu_fn`.
//! Pure Layer 1: imports ONLY `std`, `hull_syntax`, `hull_ir`, `layout.zig`, `scan.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const layout = @import("layout.zig");
const scan = @import("scan.zig");

const lexer = syntax.lexer;
const ast = syntax.ast;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;
const compute_sig = ir.compute_sig;

fn emitErr(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    tok_idx: usize,
    msg: []const u8,
    ce: []const u8,
    tip: []const u8,
    sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const ti = @min(tok_idx, starts.len - 1);
    const bs = starts[ti];
    const be: u32 = @intCast(lexer.tokenEnd(source, tags[ti], bs));
    try sink.emit(gpa, source, bs, be, "E_LAYOUT_INVALID", msg, ce, tip, null);
}

fn isAllowedScalar(word: []const u8) bool {
    return std.mem.eql(u8, word, "f32") or std.mem.eql(u8, word, "i32") or std.mem.eql(u8, word, "u32");
}

fn skipLineEntry(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) usize {
    const tags = tokens.items(.tag);
    var i = start;
    var paren_depth: usize = 0;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_paren) {
            paren_depth += 1;
            continue;
        }
        if (tags[i] == .r_paren) {
            if (paren_depth > 0) paren_depth -= 1;
            continue;
        }
        if (paren_depth == 0 and i > start and lexer.hasNewlineBetween(source, tokens, i - 1, i)) {
            if (tags[i] == .kw_index or tags[i] == .kw_derived or tags[i] == .comment) return i;
            if (scan.isWordTag(tags[i])) {
                const nxt = scan.skipComments(tags, i + 1, limit);
                if (nxt < limit and tags[nxt] == .colon) return i;
            }
        }
    }
    return limit;
}

fn skipFieldType(tags: []const Tag, start: usize, limit: usize) usize {
    var i = scan.skipComments(tags, start, limit);
    while (i < limit and tags[i] == .annotation) {
        i = scan.skipComments(tags, i + 1, limit);
        if (i < limit and tags[i] == .l_paren) i = scan.skipBalancedParens(tags, i, limit);
        i = scan.skipComments(tags, i, limit);
    }
    while (i < limit and (tags[i] == .question or tags[i] == .l_bracket)) {
        if (tags[i] == .question) {
            i = scan.skipComments(tags, i + 1, limit);
        } else {
            var depth: usize = 0;
            while (i < limit) : (i += 1) {
                if (tags[i] == .l_bracket) depth += 1 else if (tags[i] == .r_bracket) {
                    depth -= 1;
                    if (depth == 0) {
                        i += 1;
                        break;
                    }
                }
            }
            i = scan.skipComments(tags, i, limit);
        }
    }
    if (i < limit) i += 1;
    const nxt = scan.skipComments(tags, i, limit);
    if (nxt < limit and tags[nxt] == .l_paren) return scan.skipBalancedParens(tags, nxt, limit);
    return i;
}

fn checkAosoaColumn(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    table_name: []const u8,
    col_name: []const u8,
    capacity: u32,
    type_start: usize,
    limit: usize,
    sink: DiagSink,
) !usize {
    const tags = tokens.items(.tag);
    var i = scan.skipComments(tags, type_start, limit);
    const next_ti = skipFieldType(tags, type_start, limit);
    if (i >= limit) {
        const ce = try sink.allocPrint(gpa, "{s}.{s}", .{ table_name, col_name });
        try emitErr(gpa, source, tokens, type_start, "`@layout(aosoa4)` column is missing a type", ce, "Use `[Cap]f32`, `[Cap]i32`, `[Cap]u32`, or shorthand `f32`/`i32`/`u32`.", sink);
        return next_ti;
    }

    if (tags[i] == .l_bracket) {
        const num_tok = scan.skipComments(tags, i + 1, limit);
        if (num_tok >= limit or tags[num_tok] != .number) {
            const ce = try sink.allocPrint(gpa, "{s}.{s}", .{ table_name, col_name });
            try emitErr(gpa, source, tokens, i, "`@layout(aosoa4)` array column requires an explicit capacity matching the table", ce, "Declare the column as `[Cap]f32`, `[Cap]i32`, or `[Cap]u32`.", sink);
            return next_ti;
        }
        const parsed_len = ast.parseUnsignedStripUnderscore(lexer.sliceOf(source, tokens, num_tok)) orelse 0;
        const rb = scan.skipComments(tags, num_tok + 1, limit);
        if (rb >= limit or tags[rb] != .r_bracket) {
            const ce = try sink.allocPrint(gpa, "{s}.{s}", .{ table_name, col_name });
            try emitErr(gpa, source, tokens, num_tok, "malformed array length in `@layout(aosoa4)` column", ce, "Declare the column as `[Cap]f32`, `[Cap]i32`, or `[Cap]u32`.", sink);
            return next_ti;
        }
        if (parsed_len != capacity) {
            const ce = try sink.allocPrint(gpa, "{s}.{s} has length {d}, expected table capacity {d}", .{ table_name, col_name, parsed_len, capacity });
            const tip = try sink.allocPrint(gpa, "Match the column length to table capacity `[{d}]` or use shorthand scalar `f32`/`i32`/`u32`.", .{capacity});
            try emitErr(gpa, source, tokens, num_tok, "`@layout(aosoa4)` column length must match table capacity", ce, tip, sink);
            return next_ti;
        }
        i = scan.skipComments(tags, rb + 1, limit);
    }

    if (i >= limit or tags[i] != .ident or !isAllowedScalar(lexer.sliceOf(source, tokens, i))) {
        const err_tok = if (i < limit) i else type_start;
        const raw = if (i < limit) lexer.sliceOf(source, tokens, i) else "<eof>";
        const ce = try sink.allocPrint(gpa, "{s}.{s}: `{s}`", .{ table_name, col_name, raw });
        try emitErr(gpa, source, tokens, err_tok, "`@layout(aosoa4)` supports only 4-byte scalar columns (`f32`, `i32`, `u32`)", ce, "Use `[Cap]f32`, `[Cap]i32`, `[Cap]u32`, or shorthand `f32`/`i32`/`u32`, or remove `@layout(aosoa4)`.", sink);
        return next_ti;
    }

    const after_elem = scan.skipComments(tags, i + 1, limit);
    if (after_elem < limit and (tags[after_elem] == .l_paren or tags[after_elem] == .l_bracket)) {
        const ce = try sink.allocPrint(gpa, "{s}.{s}", .{ table_name, col_name });
        try emitErr(gpa, source, tokens, after_elem, "`@layout(aosoa4)` columns must be flat 4-byte scalars (`f32`, `i32`, `u32`)", ce, "Remove nested array/generic modifiers or remove `@layout(aosoa4)`.", sink);
    }
    return next_ti;
}

pub fn check(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    sink: DiagSink,
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const layout_kinds = decls.items(.layout_kind);
    const name_ids = decls.items(.name_id);
    const name_toks = decls.items(.name_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);
    const caps = decls.items(.capacity);
    const persists = decls.items(.persist);
    const gpu_onlys = decls.items(.is_gpu_only);
    const uniforms = decls.items(.is_uniform);

    var aosoa_names: std.ArrayList([]const u8) = .empty;
    defer aosoa_names.deinit(gpa);

    for (kinds, layout_kinds, 0..) |k, lk, di| {
        if (k != .hull or lk != .aosoa4) continue;
        const tname = unit.pool.slice(name_ids[di]);
        try aosoa_names.append(gpa, tname);
        const name_tok: usize = name_toks[di];

        if (uniforms[di]) {
            const ce = try sink.allocPrint(gpa, "@layout(aosoa4) uniform hull {s}", .{tname});
            try emitErr(gpa, source, tokens, name_tok, "`@layout(aosoa4)` cannot be used on `uniform hull` tables", ce, "Remove `@layout(aosoa4)`; uniform buffers are GPU std140 structs.", sink);
        } else if (gpu_onlys[di]) {
            const ce = try sink.allocPrint(gpa, "@layout(aosoa4) gpu hull {s}", .{tname});
            try emitErr(gpa, source, tokens, name_tok, "`@layout(aosoa4)` cannot be used on `gpu hull` tables (CPU-only layout)", ce, "Remove `@layout(aosoa4)` for GPU tables, or remove `gpu` for a CPU-only AoSoA-4 table.", sink);
        }
        if (persists[di]) {
            const ce = try sink.allocPrint(gpa, "@layout(aosoa4) hull {s} persist", .{tname});
            try emitErr(gpa, source, tokens, name_tok, "`@layout(aosoa4)` cannot be combined with `persist`", ce, "Remove `persist` or remove `@layout(aosoa4)`.", sink);
        }
        const cap = caps[di];
        if (cap < 4 or (cap % 4) != 0) {
            const ce = try sink.allocPrint(gpa, "@layout(aosoa4) hull {s}[{d}]", .{ tname, cap });
            const rounded: u32 = if (cap < 4) 4 else if (cap > 0xFFFF_FFFC) 0xFFFF_FFFC else ((cap + 3) & ~@as(u32, 3));
            const tip = try sink.allocPrint(gpa, "Set table capacity to a multiple of 4 >= 4, such as `{d}`.", .{rounded});
            try emitErr(gpa, source, tokens, name_tok, "`@layout(aosoa4)` table capacity must be >= 4 and a multiple of 4", ce, tip, sink);
        }

        const b_start: usize = body_starts[di] + 1;
        const b_end: usize = end_toks[di] -| 1;
        var ti: usize = b_start;
        var col_count: u32 = 0;
        while (ti < b_end) {
            if (tags[ti] == .comment) {
                ti += 1;
                continue;
            }
            if (tags[ti] == .kw_index or tags[ti] == .kw_derived) {
                const ce = try sink.allocPrint(gpa, "`{s}` in @layout(aosoa4) hull {s}", .{ lexer.sliceOf(source, tokens, ti), tname });
                try emitErr(gpa, source, tokens, ti, "`@layout(aosoa4)` tables cannot have `index` or `derived` entries", ce, "Remove the `index`/`derived` entry or remove `@layout(aosoa4)`.", sink);
                ti = skipLineEntry(source, tokens, ti + 1, b_end);
                continue;
            }
            if (scan.isWordTag(tags[ti])) {
                const colon_i = scan.skipComments(tags, ti + 1, b_end);
                if (colon_i < b_end and tags[colon_i] == .colon) {
                    const cname = lexer.sliceOf(source, tokens, ti);
                    col_count += 1;
                    ti = try checkAosoaColumn(gpa, source, tokens, tname, cname, cap, colon_i + 1, b_end, sink);
                    continue;
                }
            }
            ti += 1;
        }
        if (col_count == 0) {
            const ce = try sink.allocPrint(gpa, "@layout(aosoa4) hull {s}", .{tname});
            try emitErr(gpa, source, tokens, name_tok, "`@layout(aosoa4)` table must declare at least one 4-byte scalar column", ce, "Add at least one `[Cap]f32`, `[Cap]i32`, or `[Cap]u32` column, or remove `@layout(aosoa4)`.", sink);
        }
    }

    if (aosoa_names.items.len == 0) return;

    // Reject any GPU stage (`@compute`, `@vertex`, `@fragment`, `@gpu_fn`) referencing an `@layout(aosoa4)` table.
    const is_compute = decls.items(.is_compute);
    const is_vertex = decls.items(.is_vertex);
    const is_fragment = decls.items(.is_fragment);
    const is_gpu_fn = decls.items(.is_gpu_fn);
    for (0..decls.len) |di| {
        if (!is_compute[di] and !is_vertex[di] and !is_fragment[di] and !is_gpu_fn[di]) continue;
        const fn_name = unit.pool.slice(name_ids[di]);
        var pit = compute_sig.params(unit, di);
        while (pit.next()) |p| {
            const tn = lexer.sliceOf(source, tokens, p.type_tok);
            if (inNames(aosoa_names.items, tn)) {
                const ce = try sink.allocPrint(gpa, "GPU function `{s}` references `@layout(aosoa4)` table `{s}`", .{ fn_name, tn });
                try emitErr(gpa, source, tokens, p.type_tok, "GPU functions (`@compute`, `@vertex`, `@fragment`, `@gpu_fn`) cannot access CPU-only `@layout(aosoa4)` tables", ce, "Remove `@layout(aosoa4)` to share the table with GPU shaders, or process it in a CPU `action`/`fn`.", sink);
            }
        }
        var after_dot = false;
        for (body_starts[di]..end_toks[di]) |tok| {
            if (tags[tok] == .comment) continue;
            defer after_dot = tags[tok] == .dot;
            if (after_dot or !scan.isWordTag(tags[tok])) continue;
            const w = lexer.sliceOf(source, tokens, tok);
            if (inNames(aosoa_names.items, w) and !compute_sig.isParamName(source, unit, di, w)) {
                const ce = try sink.allocPrint(gpa, "GPU function `{s}` references `@layout(aosoa4)` table `{s}`", .{ fn_name, w });
                try emitErr(gpa, source, tokens, tok, "GPU functions (`@compute`, `@vertex`, `@fragment`, `@gpu_fn`) cannot access CPU-only `@layout(aosoa4)` tables", ce, "Remove `@layout(aosoa4)` to share the table with GPU shaders, or process it in a CPU `action`/`fn`.", sink);
            }
        }
    }
}

fn inNames(names: []const []const u8, target: []const u8) bool {
    for (names) |n| if (std.mem.eql(u8, n, target)) return true;
    return false;
}
