//! Synthesized LSP `WorkspaceEdit` quick-fixes for `hull-lsp`:
//! - `E_SYNC_CRDT_INVARIANT`: `"Remove @crdt(lww) to use Mode 1 authoritative rebase"`
//! - `E_UNIT_MISMATCH`: `"Convert <Src> operand to <Target>"` (`to_<unit>(<rhs>)`)
//! - `E_BUDGET_*_EXCEEDED`: raise `@budget(...)` limit or tighten largest table to `[Cap, ring]`

const std = @import("std");
const syntax = @import("hull_syntax");
const verify_mod = @import("hull_verify");
const lsp_budget = @import("lsp_budget.zig");
const lsp_lint_fixes = @import("lsp_lint_fixes.zig");
const lsp_data_fixes = @import("lsp_data_fixes.zig");
const lsp_style_fixes = @import("lsp_style_fixes.zig");
const lsp_a11y_color = @import("lsp_a11y_color.zig");

const lexer = syntax.lexer;
const ast = syntax.ast;

pub const JsonEscapeFn = fn (std.mem.Allocator, *std.ArrayList(u8), []const u8) anyerror!void;

pub fn appendSynthesizedCodeAction(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    count: *usize,
    doc_uri: []const u8,
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    vrep: *const verify_mod.VerifyReport,
    diag: ast.Diagnostic,
    sline: u32,
    eline: u32,
    emitted: *std.ArrayList(lsp_a11y_color.EmittedEditKey),
    appendJsonEscaped: JsonEscapeFn,
) !void {
    if (try lsp_a11y_color.appendContrastCodeAction(gpa, out, count, doc_uri, src, unit, diag, sline, eline, emitted, appendJsonEscaped)) {
        return;
    }
    if (try lsp_budget.appendBudgetCodeActions(gpa, out, count, doc_uri, src, unit, vrep, diag, sline, eline, appendJsonEscaped)) {
        return;
    }
    if (try lsp_lint_fixes.appendLintCodeActions(gpa, out, count, doc_uri, src, unit, diag, sline, eline, appendJsonEscaped)) {
        return;
    }
    if (try lsp_data_fixes.appendDataLintCodeActions(gpa, out, count, doc_uri, src, unit, diag, sline, eline, appendJsonEscaped)) {
        return;
    }
    if (try lsp_style_fixes.appendStyleCodeActions(gpa, out, count, doc_uri, src, unit, diag, sline, eline, appendJsonEscaped)) {
        return;
    }
    if (std.mem.eql(u8, diag.code, "E_SYNC_CRDT_INVARIANT")) {
        var bs: usize = @min(diag.byte_start, src.len);
        var be: usize = @min(diag.byte_end, src.len);
        if (bs > 0 and (src[bs - 1] == ' ' or src[bs - 1] == '\t')) {
            bs -= 1;
        } else if (be < src.len and (src[be] == ' ' or src[be] == '\t')) {
            be += 1;
        }
        try emitQuickFix(
            gpa,
            out,
            count,
            doc_uri,
            src,
            bs,
            be,
            "Remove @crdt(lww) to use Mode 1 authoritative rebase",
            "",
            sline,
            eline,
            appendJsonEscaped,
        );
        return;
    }
    if (std.mem.eql(u8, diag.code, "E_UNIT_MISMATCH")) {
        const bs: usize = @min(diag.byte_start, src.len);
        const be: usize = @min(diag.byte_end, src.len);
        if (bs >= be) return;
        const units = extractUnitPair(diag.tip, diag.counterexample) orelse return;
        const rhs = findRhsOperandSpan(src, bs, be) orelse return;
        var low_buf: [32]u8 = undefined;
        const low_len = @min(units.target.len, low_buf.len);
        for (units.target[0..low_len], 0..) |c, idx| low_buf[idx] = std.ascii.toLower(c);
        const title = try std.fmt.allocPrint(gpa, "Convert {s} operand to {s}", .{ units.source, units.target });
        defer gpa.free(title);
        const repl = try std.fmt.allocPrint(gpa, "to_{s}({s})", .{ low_buf[0..low_len], src[rhs.start..rhs.end] });
        defer gpa.free(repl);
        try emitQuickFix(gpa, out, count, doc_uri, src, rhs.start, rhs.end, title, repl, sline, eline, appendJsonEscaped);
    }
}

fn emitQuickFix(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    count: *usize,
    doc_uri: []const u8,
    src: []const u8,
    bs: usize,
    be: usize,
    title: []const u8,
    replacement: []const u8,
    sline: u32,
    eline: u32,
    appendJsonEscaped: JsonEscapeFn,
) !void {
    const slc, const elc = .{ lexer.lineCol(src, @intCast(bs)), lexer.lineCol(src, @intCast(be)) };
    const fl0, const fl1 = .{ slc.line -| 1, elc.line -| 1 };
    if (fl1 < sline or fl0 > eline) return;
    if (count.* > 0) try out.append(gpa, ',');
    count.* += 1;
    try out.appendSlice(gpa, "{\"title\":");
    try appendJsonEscaped(gpa, out, title);
    try out.appendSlice(gpa, ",\"kind\":\"quickfix\",\"isPreferred\":true,\"edit\":{\"changes\":{");
    try appendJsonEscaped(gpa, out, doc_uri);
    try out.print(gpa, ":[{{\"range\":{{\"start\":{{\"line\":{d},\"character\":{d}}},\"end\":{{\"line\":{d},\"character\":{d}}}}},\"newText\":", .{
        fl0, slc.col -| 1, fl1, elc.col -| 1,
    });
    try appendJsonEscaped(gpa, out, replacement);
    try out.appendSlice(gpa, "}]}}}");
}

fn extractUnitPair(tip: []const u8, ce: []const u8) ?struct { source: []const u8, target: []const u8 } {
    if (std.mem.startsWith(u8, tip, "Convert ")) {
        const rest = tip["Convert ".len..];
        if (std.mem.indexOf(u8, rest, " to ")) |to_i| {
            const after_to = rest[to_i + 4 ..];
            const end_i = std.mem.indexOfScalar(u8, after_to, ' ') orelse after_to.len;
            if (to_i > 0 and end_i > 0) return .{ .source = rest[0..to_i], .target = after_to[0..end_i] };
        }
    }
    if (std.mem.startsWith(u8, ce, "cannot combine ")) {
        const rest = ce["cannot combine ".len..];
        if (std.mem.indexOf(u8, rest, " with ")) |wi| {
            const t_end = std.mem.indexOfScalar(u8, rest[0..wi], ' ') orelse wi;
            const after_w = rest[wi + 6 ..];
            const s_end = std.mem.indexOfScalar(u8, after_w, ' ') orelse after_w.len;
            if (t_end > 0 and s_end > 0) return .{ .source = after_w[0..s_end], .target = rest[0..t_end] };
        }
    }
    return null;
}

fn findRhsOperandSpan(src: []const u8, bs: usize, be: usize) ?struct { start: usize, end: usize } {
    var depth: usize = 0;
    var op_end: ?usize = null;
    var i = bs;
    while (i < be) : (i += 1) {
        const c = src[i];
        if (c == '(' or c == '[') {
            depth += 1;
        } else if (c == ')' or c == ']') {
            depth -|= 1;
        } else if (depth == 0) {
            if (i + 1 < be and ((c == '+' or c == '-' or c == '=' or c == '!' or c == '<' or c == '>') and src[i + 1] == '=')) {
                op_end = i + 2;
                i += 1;
            } else if (c == '=' or c == '+' or c == '-' or c == '<' or c == '>') {
                op_end = i + 1;
            }
        }
    }
    var rs = op_end orelse return null;
    var re = be;
    while (rs < re and (src[rs] == ' ' or src[rs] == '\t')) : (rs += 1) {}
    while (re > rs and (src[re - 1] == ' ' or src[re - 1] == '\t')) : (re -= 1) {}
    return if (rs < re) .{ .start = rs, .end = re } else null;
}
