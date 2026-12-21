//! Temporal & algebraic effect verifier (`telltale`):
//! - Rejects `emit` inside actions declared `effects pure` (`E_PURE_EMIT`)
//! - Verifies emitting a `hitch` op returning `Result(...)` declares `on_err:` in `effects` (`E_MISSING_ON_ERR`)
//! - Verifies async effects (`@after` / `@debounce`) declare `@latest` or `@serial` (`E_ASYNC_RACE`)

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;

pub const HitchOpInfo = struct {
    host: []const u8,
    op_name: []const u8,
    returns_result: bool,
};

const EffectsClause = struct {
    present: bool = false,
    is_pure: bool = false,
    has_after: bool = false,
    has_debounce: bool = false,
    has_latest: bool = false,
    has_serial: bool = false,
    has_on_err: bool = false,
    async_tok: u32 = 0,
    effects_tok: u32 = 0,
};

pub fn check(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    sink: DiagSink,
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const start_toks = decls.items(.start_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);

    // 1. Collect all `hitch` op signatures (top-level `hitch` and nested inside `spec`).
    var ops: std.ArrayList(HitchOpInfo) = .empty;
    defer ops.deinit(gpa);

    for (kinds, 0..) |k, di| {
        if (k == .hitch) {
            const host = unit.pool.slice(name_ids[di]);
            try collectHitchOps(gpa, source, tokens, host, body_starts[di] + 1, end_toks[di] -| 1, &ops);
        } else if (k == .spec) {
            var ti: usize = body_starts[di] + 1;
            const limit: usize = end_toks[di] -| 1;
            while (ti < limit) : (ti += 1) {
                if (tags[ti] != .kw_hitch) continue;
                const h_name_i = skipComments(tags, ti + 1, limit);
                if (h_name_i >= limit or tags[h_name_i] != .ident) continue;
                const host = lexer.sliceOf(source, tokens, h_name_i);
                var brace_i = h_name_i + 1;
                while (brace_i < limit and tags[brace_i] != .l_brace) : (brace_i += 1) {}
                if (brace_i >= limit) continue;
                const close_i = findMatchingBrace(tags, brace_i, limit + 1) orelse continue;
                try collectHitchOps(gpa, source, tokens, host, brace_i + 1, close_i, &ops);
                ti = close_i;
            }
        }
    }

    // 2. Verify every `action` declaration's `effects` clause and body `emit` statements.
    for (kinds, 0..) |k, di| {
        if (k != .action) continue;
        const action_name = unit.pool.slice(name_ids[di]);
        const eff = parseEffectsClause(source, tokens, start_toks[di], body_starts[di]);

        // Rule: async effects (`@after` / `@debounce`) must declare `@latest` or `@serial`
        if ((eff.has_after or eff.has_debounce) and !(eff.has_latest or eff.has_serial)) {
            const tok_i = eff.async_tok;
            const bs = starts[tok_i];
            const be: u32 = @intCast(lexer.tokenEnd(source, tags[tok_i], bs));
            const ann = lexer.sliceOf(source, tokens, tok_i);
            const ce = try sink.allocPrint(gpa, "action '{s}' uses {s} without '@latest' or '@serial'", .{ action_name, ann });
            try sink.emit(
                gpa,
                source,
                bs,
                be,
                "E_ASYNC_RACE",
                "unguarded async effect can race across overlapping dispatches",
                ce,
                "Add `@latest` (supersede in-flight work) or `@serial` (queue in order) to the `effects` clause.",
                null,
            );
        }

        // Scan body for `emit` statements
        const b_start: usize = body_starts[di] + 1;
        const b_end: usize = end_toks[di] -| 1;
        var ti = b_start;
        while (ti < b_end) : (ti += 1) {
            if (tags[ti] != .kw_emit) continue;
            const bs = starts[ti];
            const be: u32 = @intCast(lexer.tokenEnd(source, .kw_emit, bs));

            // Rule: `emit` forbidden inside `effects pure`
            if (eff.is_pure) {
                const ce = try sink.allocPrint(gpa, "`emit` inside pure action '{s}' (declared `effects pure`)", .{action_name});
                try sink.emit(
                    gpa,
                    source,
                    bs,
                    be,
                    "E_PURE_EMIT",
                    "`emit` is forbidden inside an action declared `effects pure`",
                    ce,
                    "Replace `effects pure` with the emitted `Host.op` effect declaration.",
                    null,
                );
            }

            // Parse `emit Host.op(...)` and check `Result(...)` -> `on_err:` requirement
            const host_i = skipComments(tags, ti + 1, b_end);
            if (host_i < b_end and tags[host_i] == .ident) {
                const dot_i = skipComments(tags, host_i + 1, b_end);
                if (dot_i < b_end and tags[dot_i] == .dot) {
                    const op_i = skipComments(tags, dot_i + 1, b_end);
                    if (op_i < b_end and tags[op_i] == .ident) {
                        const host_name = lexer.sliceOf(source, tokens, host_i);
                        const op_name = lexer.sliceOf(source, tokens, op_i);
                        if (findHitchOp(ops.items, host_name, op_name)) |op_info| {
                            if (op_info.returns_result and !eff.has_on_err) {
                                const end_byte: u32 = @intCast(lexer.tokenEnd(source, .ident, starts[op_i]));
                                const ce = try sink.allocPrint(gpa, "emitted '{s}.{s}' returns Result(...) without `on_err:` handler in action '{s}'", .{
                                    host_name,
                                    op_name,
                                    action_name,
                                });
                                try sink.emit(
                                    gpa,
                                    source,
                                    bs,
                                    end_byte,
                                    "E_MISSING_ON_ERR",
                                    "fallible hitch effect emitted without `on_err:` handler",
                                    ce,
                                    "Add `on_err: <error_action>` to the action's `effects` clause.",
                                    null,
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

fn collectHitchOps(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    host: []const u8,
    start: usize,
    limit: usize,
    out: *std.ArrayList(HitchOpInfo),
) !void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < limit) : (i += 1) {
        if (tags[i] != .kw_op) continue;
        const name_i = skipComments(tags, i + 1, limit);
        if (name_i >= limit or tags[name_i] != .ident) continue;
        const op_name = lexer.sliceOf(source, tokens, name_i);

        // Skip parameter list `(...)`
        var cur = skipComments(tags, name_i + 1, limit);
        if (cur < limit and tags[cur] == .l_paren) {
            cur = skipBalancedParens(tags, cur, limit);
        }

        // Check `-> ReturnType`
        var returns_result = false;
        cur = skipComments(tags, cur, limit);
        if (cur < limit and tags[cur] == .arrow) {
            const ret_i = skipComments(tags, cur + 1, limit);
            if (ret_i < limit and tags[ret_i] == .ident) {
                if (std.mem.eql(u8, lexer.sliceOf(source, tokens, ret_i), "Result")) {
                    returns_result = true;
                }
            }
        }

        try out.append(gpa, .{
            .host = host,
            .op_name = op_name,
            .returns_result = returns_result,
        });
    }
}

fn parseEffectsClause(
    source: []const u8,
    tokens: *const TokenList,
    header_start: u32,
    header_end: u32,
) EffectsClause {
    const tags = tokens.items(.tag);
    var eff: EffectsClause = .{};

    var i: usize = header_start;
    while (i < header_end) : (i += 1) {
        if (tags[i] != .kw_effects) continue;
        eff.present = true;
        eff.effects_tok = @intCast(i);
        var j = i + 1;
        while (j < header_end) : (j += 1) {
            const t = tags[j];
            if (t == .kw_requires or t == .kw_ensures or t == .kw_optimistic) break;
            if (t == .kw_pure) {
                eff.is_pure = true;
            } else if (t == .annotation) {
                const ann = lexer.sliceOf(source, tokens, j);
                if (std.mem.eql(u8, ann, "@after")) {
                    eff.has_after = true;
                    eff.async_tok = @intCast(j);
                } else if (std.mem.eql(u8, ann, "@debounce")) {
                    eff.has_debounce = true;
                    eff.async_tok = @intCast(j);
                } else if (std.mem.eql(u8, ann, "@latest")) {
                    eff.has_latest = true;
                } else if (std.mem.eql(u8, ann, "@serial")) {
                    eff.has_serial = true;
                }
            } else if (t == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, j), "on_err")) {
                const colon_i = skipComments(tags, j + 1, header_end);
                if (colon_i < header_end and tags[colon_i] == .colon) {
                    eff.has_on_err = true;
                }
            }
        }
        break;
    }

    return eff;
}

fn findHitchOp(ops: []const HitchOpInfo, host: []const u8, op_name: []const u8) ?HitchOpInfo {
    for (ops) |o| {
        if (std.mem.eql(u8, o.host, host) and std.mem.eql(u8, o.op_name, op_name)) return o;
    }
    return null;
}

fn skipComments(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit and tags[i] == .comment) : (i += 1) {}
    return i;
}

fn skipBalancedParens(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    var depth: usize = 0;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_paren) depth += 1 else if (tags[i] == .r_paren) {
            if (depth <= 1) return i + 1;
            depth -= 1;
        }
    }
    return limit;
}

fn findMatchingBrace(tags: []const Tag, start: usize, limit: usize) ?usize {
    if (start >= limit or tags[start] != .l_brace) return null;
    var depth: usize = 0;
    var i = start;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_brace) depth += 1 else if (tags[i] == .r_brace) {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}
