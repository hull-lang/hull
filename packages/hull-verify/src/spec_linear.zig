//! Linear resource (`consume` / `ensures released(...)`) and HTTP response header
//! precondition checks for `spec_check`.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, and sibling `hull-verify` modules.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const spec_check = @import("spec_check.zig");
const scan = @import("scan.zig");
const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;
const SpecOptions = spec_check.SpecOptions;

const ConsumeParam = struct {
    name: []const u8,
    tok: u32,
};

pub fn checkHitchBody(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    options: SpecOptions,
    sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);

    var i = start;
    while (i < end) {
        if (tags[i] != .kw_op) {
            i += 1;
            continue;
        }

        const op_name_i = scan.skipComments(tags, i + 1, end);
        const op_name = if (op_name_i < end and tags[op_name_i] == .ident)
            lexer.sliceOf(source, tokens, op_name_i)
        else
            "";

        // Find end of this `op` (next `kw_op` or `end`)
        var op_end = op_name_i + 1;
        while (op_end < end and tags[op_end] != .kw_op) : (op_end += 1) {}

        // Collect `consume` parameters inside `op name(...)`
        var consumed: std.ArrayList(ConsumeParam) = .empty;
        defer consumed.deinit(gpa);

        const lp = scan.skipComments(tags, op_name_i + 1, op_end);
        var clauses_start = lp;
        if (lp < op_end and tags[lp] == .l_paren) {
            const rp = scan.findMatchingParen(tags, lp, op_end) orelse op_end;
            clauses_start = if (rp < op_end) rp + 1 else op_end;

            var p = lp + 1;
            while (p < rp) : (p += 1) {
                if (tags[p] == .ident) {
                    const colon_i = scan.skipComments(tags, p + 1, rp);
                    if (colon_i < rp and tags[colon_i] == .colon) {
                        const mode_i = scan.skipComments(tags, colon_i + 1, rp);
                        if (mode_i < rp and tags[mode_i] == .kw_consume) {
                            try consumed.append(gpa, .{
                                .name = lexer.sliceOf(source, tokens, p),
                                .tok = @intCast(mode_i),
                            });
                        }
                    }
                }
            }
        }

        // Verify each `consume` parameter has matching `ensures released(<param>)`
        for (consumed.items) |cp| {
            if (!hasEnsuresReleased(source, tokens, clauses_start, op_end, cp.name)) {
                const bs = starts[cp.tok];
                const be: u32 = @intCast(lexer.tokenEnd(source, tags[cp.tok], bs));
                const ce = try sink.allocPrint(gpa, "op '{s}' consumes '{s}' without `ensures released({s})`", .{ op_name, cp.name, cp.name });
                const tip = try sink.allocPrint(gpa, "Add `ensures released({s})` to prove linear resource release on '{s}'.", .{ cp.name, op_name });
                try sink.emit(gpa, source, bs, be, "E_RESOURCE_LEAK", "consumed linear resource lacks matching release postcondition", ce, tip, null);
            }
        }

        // Check `response_header(...)` preconditions in `requires`
        try checkResponseHeaders(gpa, source, tokens, op_name, clauses_start, op_end, options, sink);

        i = op_end;
    }
}

fn hasEnsuresReleased(
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    param_name: []const u8,
) bool {
    const tags = tokens.items(.tag);
    var in_ensures = false;
    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] == .kw_ensures) {
            in_ensures = true;
            continue;
        }
        if (tags[i] == .kw_requires) {
            in_ensures = false;
            continue;
        }
        if (in_ensures and tags[i] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "released")) {
            const lp = scan.skipComments(tags, i + 1, end);
            if (lp < end and tags[lp] == .l_paren) {
                const arg = scan.skipComments(tags, lp + 1, end);
                if (arg < end and tags[arg] == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, arg), param_name)) {
                    return true;
                }
            }
        }
    }
    return false;
}

fn checkResponseHeaders(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    op_name: []const u8,
    start: usize,
    end: usize,
    options: SpecOptions,
    sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);

    var has_coop = false;
    var has_coep = false;
    var coop_tok: u32 = 0;
    var coep_tok: u32 = 0;

    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] != .ident) continue;
        if (!std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "response_header")) continue;

        const lp = scan.skipComments(tags, i + 1, end);
        if (lp >= end or tags[lp] != .l_paren) {
            const bs = starts[i];
            const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
            try sink.emit(gpa, source, bs, be, "E_HEADER_PRECONDITION", "malformed `response_header` precondition", "missing `(name, value)` arguments", "Write `response_header(\"Header-Name\", \"expected-value\")`.", null);
            continue;
        }
        const rp = scan.findMatchingParen(tags, lp, end) orelse end;
        const arg1_i = scan.skipComments(tags, lp + 1, rp);
        const comma_i = if (arg1_i < rp) scan.skipComments(tags, arg1_i + 1, rp) else rp;
        const arg2_i = if (comma_i < rp and tags[comma_i] == .comma) scan.skipComments(tags, comma_i + 1, rp) else rp;

        if (arg1_i >= rp or tags[arg1_i] != .string or arg2_i >= rp or tags[arg2_i] != .string) {
            const bs = starts[i];
            const be: u32 = if (rp < starts.len and tags[rp] == .r_paren)
                @intCast(lexer.tokenEnd(source, .r_paren, starts[rp]))
            else
                @intCast(lexer.tokenEnd(source, .ident, bs));
            try sink.emit(gpa, source, bs, be, "E_HEADER_PRECONDITION", "`response_header` requires two quoted string literals", "non-string header name or value", "Write `response_header(\"Cross-Origin-Opener-Policy\", \"same-origin\")`.", null);
            continue;
        }

        const hdr_name = scan.unquote(lexer.sliceOf(source, tokens, arg1_i));
        const hdr_val = scan.unquote(lexer.sliceOf(source, tokens, arg2_i));
        if (hdr_name.len == 0 or hdr_val.len == 0) {
            const bs = starts[i];
            const be: u32 = if (rp < starts.len and tags[rp] == .r_paren)
                @intCast(lexer.tokenEnd(source, .r_paren, starts[rp]))
            else
                @intCast(lexer.tokenEnd(source, .ident, bs));
            try sink.emit(gpa, source, bs, be, "E_HEADER_PRECONDITION", "`response_header` name and value must be non-empty", "empty header name or value", "Provide both a non-empty HTTP header name and expected value.", null);
            continue;
        }

        if (std.ascii.eqlIgnoreCase(hdr_name, "Cross-Origin-Opener-Policy")) {
            has_coop = true;
            coop_tok = @intCast(i);
        } else if (std.ascii.eqlIgnoreCase(hdr_name, "Cross-Origin-Embedder-Policy")) {
            has_coep = true;
            coep_tok = @intCast(i);
        }

        if (options.response_headers) |configured| {
            var matched = false;
            for (configured) |pair| {
                if (std.ascii.eqlIgnoreCase(pair.name, hdr_name) and std.mem.eql(u8, pair.value, hdr_val)) {
                    matched = true;
                    break;
                }
            }
            if (!matched) {
                const bs = starts[i];
                const be: u32 = if (rp < starts.len and tags[rp] == .r_paren)
                    @intCast(lexer.tokenEnd(source, .r_paren, starts[rp]))
                else
                    @intCast(lexer.tokenEnd(source, .ident, bs));
                const ce = try sink.allocPrint(gpa, "op '{s}' requires HTTP header '{s}: {s}' (not present in target headers)", .{ op_name, hdr_name, hdr_val });
                const tip = try sink.allocPrint(gpa, "Configure your server/host to emit `{s}: {s}`.", .{ hdr_name, hdr_val });
                try sink.emit(gpa, source, bs, be, "E_HEADER_PRECONDITION", "required HTTP response header precondition not satisfied", ce, tip, null);
            }
        }
    }

    // Cross-origin isolation requires both COOP and COEP together.
    if (has_coop != has_coep) {
        const tok_i = if (has_coop) coop_tok else coep_tok;
        const bs = starts[tok_i];
        const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
        const missing = if (has_coop) "Cross-Origin-Embedder-Policy" else "Cross-Origin-Opener-Policy";
        const ce = try sink.allocPrint(gpa, "op '{s}' declares incomplete cross-origin isolation (missing '{s}')", .{ op_name, missing });
        try sink.emit(
            gpa,
            source,
            bs,
            be,
            "E_HEADER_PRECONDITION",
            "incomplete cross-origin isolation header precondition",
            ce,
            "Require both `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`.",
            null,
        );
    }
}
