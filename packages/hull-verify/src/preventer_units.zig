//! Dimensional unit safety pass for `preventer` (`12px + 150ms` -> `E_UNIT_MISMATCH`).
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, and sibling `hull-verify` modules.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const preventer = @import("preventer.zig");
const scan = @import("scan.zig");
const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;
const SlabLayout = layout.SlabLayout;
const Unit = preventer.Unit;
const ParamBinding = preventer.ParamBinding;

pub fn checkUnitMixing(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    slabs: []const SlabLayout,
    sink: DiagSink,
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const start_toks = decls.items(.start_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);

    for (kinds, 0..) |k, di| {
        switch (k) {
            .action, .view, .test_block, .fuzz_block, .bench_block, .style => {},
            else => continue,
        }

        var params: std.ArrayList(ParamBinding) = .empty;
        defer params.deinit(gpa);
        try preventer.parseDeclParams(gpa, source, tokens, start_toks[di], body_starts[di], &params);

        // Scan header contracts (`requires` / `ensures`) and body for unit-mixing binary ops
        const scan_start: usize = start_toks[di];
        const scan_end: usize = end_toks[di];

        var i = scan_start;
        while (i < scan_end) : (i += 1) {
            if (!isUnitBinaryOp(tags[i])) continue;

            const lhs_end = scan.prevNonComment(tags, i, scan_start) orelse continue;
            const rhs_start = scan.skipComments(tags, i + 1, scan_end);
            if (rhs_start >= scan_end) continue;

            const lhs_unit = inferLeftUnit(source, tokens, scan_start, lhs_end, params.items, slabs);
            const rhs_unit = inferRightUnit(source, tokens, rhs_start, scan_end, params.items, slabs);

            if (lhs_unit != .none and rhs_unit != .none and lhs_unit != rhs_unit) {
                const bs = starts[lhs_end];
                const be: u32 = @intCast(lexer.tokenEnd(source, tags[rhs_start], starts[rhs_start]));
                const lhs_slice = lexer.sliceOf(source, tokens, lhs_end);
                const rhs_slice = lexer.sliceOf(source, tokens, rhs_start);
                const ce = try sink.allocPrint(gpa, "cannot combine {s} ('{s}') with {s} ('{s}')", .{
                    lhs_unit.label(),
                    lhs_slice,
                    rhs_unit.label(),
                    rhs_slice,
                });
                try sink.emit(
                    gpa,
                    source,
                    bs,
                    be,
                    "E_UNIT_MISMATCH",
                    "incompatible dimensional units in binary expression",
                    ce,
                    "Use matching dimensional units (`Px`, `Ms`, `Bytes`, `Frames`) or convert explicitly.",
                    null,
                );
            }
        }
    }
}

fn inferLeftUnit(
    source: []const u8,
    tokens: *const TokenList,
    min_i: usize,
    tok_i: usize,
    params: []const ParamBinding,
    slabs: []const SlabLayout,
) Unit {
    const tags = tokens.items(.tag);
    const t = tags[tok_i];
    if (t == .number) return unitFromNumberLiteral(lexer.sliceOf(source, tokens, tok_i));

    // Handle `base.field[idx]` -> walk back past `[...]`
    var cur = tok_i;
    if (t == .r_bracket) {
        var depth: usize = 1;
        while (cur > min_i and depth > 0) {
            cur -= 1;
            if (tags[cur] == .r_bracket) depth += 1 else if (tags[cur] == .l_bracket) depth -= 1;
        }
        cur = scan.prevNonComment(tags, cur, min_i) orelse return .none;
    }

    if (tags[cur] == .ident) {
        const name = lexer.sliceOf(source, tokens, cur);
        if (scan.prevNonComment(tags, cur, min_i)) |dot_i| {
            if (tags[dot_i] == .dot) {
                if (scan.prevNonComment(tags, dot_i, min_i)) |base_i| {
                    if (tags[base_i] == .ident) {
                        const base = lexer.sliceOf(source, tokens, base_i);
                        if (preventer.resolveSlabForIdent(base, params, slabs)) |slab| {
                            if (slab.findField(name)) |f| return unitFromTypeName(f.type_name);
                        }
                    }
                }
            }
        }
        for (params) |p| {
            if (std.mem.eql(u8, p.param_name, name)) return p.unit;
        }
    }
    return .none;
}

fn inferRightUnit(
    source: []const u8,
    tokens: *const TokenList,
    tok_i: usize,
    limit: usize,
    params: []const ParamBinding,
    slabs: []const SlabLayout,
) Unit {
    const tags = tokens.items(.tag);
    const t = tags[tok_i];
    if (t == .number) return unitFromNumberLiteral(lexer.sliceOf(source, tokens, tok_i));

    if (t == .ident) {
        const base = lexer.sliceOf(source, tokens, tok_i);
        const next_i = scan.skipComments(tags, tok_i + 1, limit);
        if (next_i < limit and tags[next_i] == .dot) {
            const fld_i = scan.skipComments(tags, next_i + 1, limit);
            if (fld_i < limit and tags[fld_i] == .ident) {
                const fld = lexer.sliceOf(source, tokens, fld_i);
                if (preventer.resolveSlabForIdent(base, params, slabs)) |slab| {
                    if (slab.findField(fld)) |f| return unitFromTypeName(f.type_name);
                }
            }
        }
        for (params) |p| {
            if (std.mem.eql(u8, p.param_name, base)) return p.unit;
        }
    }
    return .none;
}

pub fn unitFromNumberLiteral(text: []const u8) Unit {
    var i: usize = 0;
    while (i < text.len and ((text[i] >= '0' and text[i] <= '9') or text[i] == '_' or text[i] == '.')) : (i += 1) {}
    const suffix = text[i..];
    if (suffix.len == 0) return .none;
    if (std.mem.eql(u8, suffix, "px")) return .px;
    if (std.mem.eql(u8, suffix, "ms")) return .ms;
    if (std.mem.eql(u8, suffix, "r")) return .frames;
    if (std.mem.eql(u8, suffix, "B") or std.mem.eql(u8, suffix, "KB") or std.mem.eql(u8, suffix, "MB") or std.mem.eql(u8, suffix, "GB")) {
        return .bytes;
    }
    return .none;
}

pub fn unitFromTypeName(type_name: []const u8) Unit {
    if (std.mem.eql(u8, type_name, "Px")) return .px;
    if (std.mem.eql(u8, type_name, "Ms")) return .ms;
    if (std.mem.eql(u8, type_name, "Bytes")) return .bytes;
    if (std.mem.eql(u8, type_name, "Frames")) return .frames;
    return .none;
}

fn isUnitBinaryOp(tag: Tag) bool {
    return switch (tag) {
        .plus, .minus, .plus_eq, .minus_eq, .eq_eq, .bang_eq, .lt, .gt, .lt_eq, .gt_eq => true,
        else => false,
    };
}
