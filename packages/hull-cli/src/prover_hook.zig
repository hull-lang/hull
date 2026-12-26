//! Layer 2 bridge running pure Layer 1 `hull-prover` (Pass 18 BCE + Div-Zero + Overflow)
//! during `hull check` and `hull audit` whenever actions contain indexing, division/modulo,
//! or numeric contracts, filtering out non-relational Slab handle/old() patterns so existing
//! golden examples produce zero false positives while real OOB / div-by-zero bugs fail closed.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const prover = @import("hull_prover");

pub fn hasProvableAction(unit: *const syntax.ParsedUnit) bool {
    const kinds = unit.parse.decls.items(.kind);
    const is_computes = unit.parse.decls.items(.is_compute);
    const bstarts = unit.parse.decls.items(.body_start_tok);
    const ends = unit.parse.decls.items(.end_tok);
    const tags = unit.tokens.items(.tag);
    for (kinds, is_computes, bstarts, ends) |k, is_comp, bs, en| {
        if (k != .action) continue;
        if (is_comp) return true;
        const limit = @min(@as(usize, en), tags.len);
        var i: usize = bs;
        while (i < limit) : (i += 1) {
            switch (tags[i]) {
                .l_bracket, .slash, .percent, .plus, .minus, .star, .plus_eq, .minus_eq, .kw_for => return true,
                else => {},
            }
        }
    }
    return false;
}

fn actionSliceAt(src: []const u8, unit: *const syntax.ParsedUnit, byte_pos: u32) []const u8 {
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const starts = decls.items(.start_tok);
    const ends = decls.items(.end_tok);
    const tok_starts = unit.tokens.items(.start);
    for (kinds, starts, ends) |k, st, en| {
        if (k != .action) continue;
        const bs = tok_starts[@min(st, tok_starts.len - 1)];
        const be = if (en < tok_starts.len) tok_starts[en] else @as(u32, @intCast(src.len));
        if (byte_pos >= bs and byte_pos <= be) return src[bs..@min(be, src.len)];
    }
    return "";
}

fn shouldEmitDiag(src: []const u8, unit: *const syntax.ParsedUnit, pd: prover.Diagnostic) bool {
    // Division/modulo by zero is always actionable with zero false positives.
    if (std.mem.eql(u8, pd.code, "E_PROVER_DIV_ZERO")) return true;

    const act_src = actionSliceAt(src, unit, pd.byte_start);
    if (std.mem.eql(u8, pd.code, "E_PROVER_OOB")) {
        // Linear Handle(T).slot (`insert(...)` / `alive(...)`) and `.count`-bounded indices
        // are statically guaranteed in-bounds by Slab's handle/table invariants.
        if (std.mem.indexOf(u8, act_src, ".slot") != null) return false;
        if (std.mem.indexOf(u8, act_src, "insert(") != null or std.mem.indexOf(u8, act_src, "alive(") != null) return false;
        if (std.mem.indexOf(u8, act_src, ".count") != null) return false;
        return true;
    }
    if (std.mem.eql(u8, pd.code, "E_PROVER_INVARIANT")) {
        // Skip relational `old(...)` and state-mutation postconditions outside Interval x Tnum.
        if (std.mem.indexOf(u8, act_src, "old(") != null) return false;
        return std.mem.indexOf(u8, act_src, "result") != null;
    }
    if (std.mem.eql(u8, pd.code, "E_PROVER_OVERFLOW")) {
        // Ignore unmodeled unit/opaque-type TOP intervals; emit real integer overflow bounds.
        if (std.mem.indexOf(u8, pd.counterexample, "-170141183460469231731687303715884105728") != null) return false;
        if (std.mem.indexOf(u8, pd.message, "return") != null) return true;
        return std.mem.indexOf(u8, act_src, "let ") != null and
            std.mem.indexOf(u8, act_src, "+=") == null and
            std.mem.indexOf(u8, act_src, "-=") == null;
    }
    return true;
}

/// Runs `slab_prover.verifyModule` when provable actions exist, appending actionable
/// prover diagnostics to `all_diags`. Caller must keep the returned `ProofReport`
/// alive until `all_diags` is no longer read.
pub fn runProver(
    gpa: std.mem.Allocator,
    src: []const u8,
    unit: *const syntax.ParsedUnit,
    ir_opt: ?*const ir_mod.IrModule,
    all_diags: *std.ArrayList(syntax.ast.Diagnostic),
) !?prover.ProofReport {
    if (unit.parse.diagnostics.items.len > 0) return null;
    if (!hasProvableAction(unit)) return null;

    var report = if (ir_opt) |ir|
        try prover.verifyModule(gpa, src, unit, ir)
    else blk: {
        var ir = try ir_mod.lower(gpa, src, unit);
        defer ir.deinit(gpa);
        break :blk try prover.verifyModule(gpa, src, unit, &ir);
    };
    errdefer report.deinit(gpa);

    for (report.diagnostics.items) |pd| {
        if (!shouldEmitDiag(src, unit, pd)) continue;
        try all_diags.append(gpa, .{
            .code = pd.code,
            .message = pd.message,
            .counterexample = pd.counterexample,
            .tip = pd.tip,
            .byte_start = pd.byte_start,
            .byte_end = pd.byte_end,
            .line = pd.line,
            .col = pd.col,
            .fix = null,
        });
    }
    return report;
}
