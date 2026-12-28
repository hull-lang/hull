//! Transitive barrier and `@workgroup hull` detection for `@compute fn` guard suppression.
//! Pure Layer 1: imports ONLY `std`, `hull_syntax`, `tok_util.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const tu = @import("tok_util.zig");

const lexer = syntax.lexer;

fn bodyCallsWord(source: []const u8, unit: *const syntax.ParsedUnit, start: usize, end: usize, name: []const u8) bool {
    const tags = unit.tokens.items(.tag);
    for (start..end) |i| {
        if (!tu.isWordTag(tags[i]) or !std.mem.eql(u8, lexer.sliceOf(source, &unit.tokens, i), name)) continue;
        const n = tu.skipComments(tags, i + 1, end);
        if (n < end and tags[n] == .l_paren) return true;
    }
    return false;
}

fn declHasBarrier(source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize) bool {
    const start: usize = unit.parse.decls.items(.body_start_tok)[decl_idx];
    const end: usize = unit.parse.decls.items(.end_tok)[decl_idx];
    return bodyCallsWord(source, unit, start, end, "workgroup_barrier") or
        bodyCallsWord(source, unit, start, end, "storage_barrier");
}

/// Returns true if `decl_idx` calls a barrier directly or transitively via any `@gpu_fn`.
pub fn callsBarrierTransitively(source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize) bool {
    if (declHasBarrier(source, unit, decl_idx)) return true;
    const decls = &unit.parse.decls;
    var gfns: [64]usize = undefined;
    var gnames: [64][]const u8 = undefined;
    var gn: usize = 0;
    var bmask: u64 = 0;
    for (decls.items(.is_gpu_fn), decls.items(.name_id), 0..) |is_g, nid, di| {
        if (!is_g) continue;
        if (gn == gfns.len) return true;
        gfns[gn] = di;
        gnames[gn] = unit.pool.slice(nid);
        if (declHasBarrier(source, unit, di)) bmask |= (@as(u64, 1) << @intCast(gn));
        gn += 1;
    }
    if (bmask == 0) return false;
    var changed = true;
    while (changed) {
        changed = false;
        for (0..gn) |i| {
            const bit = @as(u64, 1) << @intCast(i);
            if ((bmask & bit) != 0) continue;
            const s: usize = decls.items(.body_start_tok)[gfns[i]];
            const e: usize = decls.items(.end_tok)[gfns[i]];
            for (0..gn) |j| if ((bmask & (@as(u64, 1) << @intCast(j))) != 0 and bodyCallsWord(source, unit, s, e, gnames[j])) {
                bmask |= bit;
                changed = true;
                break;
            };
        }
    }
    const ks: usize = decls.items(.body_start_tok)[decl_idx];
    const ke: usize = decls.items(.end_tok)[decl_idx];
    for (0..gn) |j| if ((bmask & (@as(u64, 1) << @intCast(j))) != 0 and bodyCallsWord(source, unit, ks, ke, gnames[j])) return true;
    return false;
}
