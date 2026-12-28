//! Eligibility checks, row-independence proof, and search-space resolution
//! for GPU `@tune` `@compute fn` kernels (`E_TUNE_INELIGIBLE`).
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const pir = @import("wasm_prog_ir.zig");
const low_mod = @import("wgsl_lower.zig");

const compute_sig = ir.compute_sig;
const lexer = syntax.lexer;
const CompileError = low_mod.CompileError;
const Lowerer = low_mod.Lowerer;
const TableAlias = low_mod.TableAlias;

const DEFAULT_WORKGROUPS = [_]u32{ 32, 64, 128, 256 };
const DEFAULT_ITEMS = [_]u8{ 1, 2, 4 };

pub const ResolvedGpuTune = struct {
    name: []const u8,
    guard_table: *const pir.TableLayout,
    workgroups: [8]u32 = @splat(0),
    workgroups_len: u8 = 0,
    items: [4]u8 = @splat(0),
    items_len: u8 = 0,
    vecs: [2]u8 = @splat(0),
    vecs_len: u8 = 0,
    default_wg: u32 = 64,
    default_items: u8 = 1,
    default_vec: u8 = 1,
    has_items_companion: bool = false,
    has_vec4: bool = false,

    pub fn wgSlice(self: *const ResolvedGpuTune) []const u32 {
        return self.workgroups[0..self.workgroups_len];
    }
    pub fn itemSlice(self: *const ResolvedGpuTune) []const u8 {
        return self.items[0..self.items_len];
    }
    pub fn vecSlice(self: *const ResolvedGpuTune) []const u8 {
        return self.vecs[0..self.vecs_len];
    }
};

const WrittenCol = struct {
    table: *const pir.TableLayout,
    col_name: []const u8,
    is_atomic_write: bool,
};

fn appendSorted(comptime T: type, dst: []T, len: *u8, src: []const T) void {
    for (src) |v| {
        dst[len.*] = v;
        len.* += 1;
    }
    std.mem.sort(T, dst[0..len.*], {}, std.sort.asc(T));
}

fn containsVal(comptime T: type, slice: []const T, needle: T) bool {
    for (slice) |v| if (v == needle) return true;
    return false;
}

fn findAlias(aliases: []const TableAlias, name: []const u8) ?TableAlias {
    for (aliases) |a| if (std.mem.eql(u8, a.name, name)) return a;
    return null;
}

fn findGpuFnDecl(unit: *const syntax.ParsedUnit, name: []const u8) ?usize {
    const is_gpu_fn = unit.parse.decls.items(.is_gpu_fn);
    const name_ids = unit.parse.decls.items(.name_id);
    for (is_gpu_fn, name_ids, 0..) |gf, nid, di| {
        if (gf and std.mem.eql(u8, unit.pool.slice(nid), name)) return di;
    }
    return null;
}

fn hasDeclNamed(unit: *const syntax.ParsedUnit, name: []const u8) bool {
    const decls = &unit.parse.decls;
    for (decls.items(.kind), decls.items(.is_varying), decls.items(.is_gpu_fn), decls.items(.name_id)) |kind, is_var, is_gf, nid| {
        if ((kind == .action or is_var or is_gf) and std.mem.eql(u8, unit.pool.slice(nid), name)) return true;
    }
    return false;
}

fn findMatchingBracket(tags: []const lexer.Tag, open: usize, limit: usize) ?usize {
    var depth: usize = 0;
    for (open..limit) |i| {
        if (tags[i] == .l_bracket) depth += 1 else if (tags[i] == .r_bracket) {
            depth -= 1;
            if (depth == 0) return i;
        }
    }
    return null;
}

fn prevNonComment(tags: []const lexer.Tag, idx: usize, start: usize) ?usize {
    var i = idx;
    while (i > start) {
        i -= 1;
        if (tags[i] != .comment) return i;
    }
    return null;
}

/// True when `after_field` is `[<gid_name>]` (single token matching `gid_name`).
fn isStrictGidIndex(
    source: []const u8,
    tokens: *const lexer.TokenList,
    after_field: usize,
    limit: usize,
    gid_name: []const u8,
) bool {
    const tags = tokens.items(.tag);
    if (after_field >= limit or tags[after_field] != .l_bracket) return false;
    const close_br = findMatchingBracket(tags, after_field, limit) orelse return false;
    const first_in = pir.skipComments(tags, after_field + 1, close_br);
    if (first_in >= close_br or !pir.isWordTag(tags[first_in])) return false;
    if (!std.mem.eql(u8, lexer.sliceOf(source, tokens, first_in), gid_name)) return false;
    return pir.skipComments(tags, first_in + 1, close_br) == close_br;
}

fn canEndPrevStmt(source: []const u8, tokens: *const lexer.TokenList, idx: usize) bool {
    return switch (tokens.items(.tag)[idx]) {
        .r_paren, .r_bracket, .r_brace, .number, .string, .kw_true, .kw_false => true,
        .ident => !std.mem.eql(u8, lexer.sliceOf(source, tokens, idx), "while"),
        else => |t| pir.isContextualIdentTag(t),
    };
}

/// True when `atomic_add` at `call_tok` discards its return value: either a standalone statement
/// or `let [mut] <local> [: <ty>] = atomic_add(...)` where `<local>` is never referenced again.
fn isAtomicResultDiscarded(
    source: []const u8,
    tokens: *const lexer.TokenList,
    call_tok: usize,
    start: usize,
    limit: usize,
) bool {
    const tags = tokens.items(.tag);
    const prev = prevNonComment(tags, call_tok, start) orelse return true;
    if (tags[prev] == .l_brace or tags[prev] == .r_brace) return true;
    if (tags[prev] != .eq) {
        return lexer.hasNewlineBetween(source, tokens, prev, call_tok) and canEndPrevStmt(source, tokens, prev);
    }
    var cur = prevNonComment(tags, prev, start) orelse return false;
    const before_cur = prevNonComment(tags, cur, start) orelse return false;
    if (tags[before_cur] == .colon) cur = prevNonComment(tags, before_cur, start) orelse return false;
    if (!pir.isWordTag(tags[cur])) return false;
    const name_tok = cur;
    const local_name = lexer.sliceOf(source, tokens, name_tok);
    var kw = prevNonComment(tags, name_tok, start) orelse return false;
    if (tags[kw] == .kw_mut) kw = prevNonComment(tags, kw, start) orelse return false;
    if (tags[kw] != .kw_let) return false;
    var i = start;
    while (i < limit) : (i += 1) {
        if (i == name_tok) continue;
        if (tags[i] == .dot) { i = pir.skipComments(tags, i + 1, limit); continue; }
        if (pir.isWordTag(tags[i]) and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), local_name)) return false;
    }
    return true;
}

fn findWrittenCol(written: []const WrittenCol, table: *const pir.TableLayout, col_name: []const u8) ?WrittenCol {
    for (written) |w| if (w.table == table and std.mem.eql(u8, w.col_name, col_name)) return w;
    return null;
}

fn isTableWritten(written: []const WrittenCol, table: *const pir.TableLayout) bool {
    for (written) |w| if (w.table == table) return true;
    return false;
}

fn recordWrittenCol(
    arena: std.mem.Allocator,
    written: *std.ArrayList(WrittenCol),
    table: *const pir.TableLayout,
    col_name: []const u8,
    is_atomic_write: bool,
) CompileError!void {
    for (written.items) |*w| {
        if (w.table == table and std.mem.eql(u8, w.col_name, col_name)) {
            w.is_atomic_write = w.is_atomic_write or is_atomic_write;
            return;
        }
    }
    try written.append(arena, .{ .table = table, .col_name = col_name, .is_atomic_write = is_atomic_write });
}

fn anyGpuFnReadsWrittenTable(
    arena: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    roots: []const usize,
    written: []const WrittenCol,
) CompileError!bool {
    if (roots.len == 0) return false;
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    var queue: std.ArrayList(usize) = .empty;
    var visited: std.ArrayList(usize) = .empty;
    for (roots) |r| {
        if (std.mem.indexOfScalar(usize, visited.items, r) == null) {
            try visited.append(arena, r);
            try queue.append(arena, r);
        }
    }
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const fn_decl = queue.items[head];
        var pit = compute_sig.params(unit, fn_decl);
        while (pit.next()) |p| {
            if (p.is_mut) return true;
            const tn = lexer.sliceOf(source, tokens, p.type_tok);
            for (written) |w| if (std.mem.eql(u8, w.table.name, tn)) return true;
        }
        const start: usize = @as(usize, unit.parse.decls.items(.body_start_tok)[fn_decl]) + 1;
        const limit: usize = @as(usize, unit.parse.decls.items(.end_tok)[fn_decl]) -| 1;
        for (start..limit) |i| {
            if (!pir.isWordTag(tags[i])) continue;
            const word = lexer.sliceOf(source, tokens, i);
            for (written) |w| if (std.mem.eql(u8, w.table.name, word)) return true;
            const nxt = pir.skipComments(tags, i + 1, limit);
            if (nxt < limit and tags[nxt] == .l_paren) {
                if (findGpuFnDecl(unit, word)) |callee| {
                    if (std.mem.indexOfScalar(usize, visited.items, callee) == null) {
                        try visited.append(arena, callee);
                        try queue.append(arena, callee);
                    }
                }
            }
        }
    }
    return false;
}

const TuneEligibility = struct {
    vec4_eligible: bool,
};

/// Proves whole-kernel row-independence for `bitExact: true` GPU `@tune` across all
/// `(workgroup, items, vec)` schedules, and reports whether 4-wide (`vec: 4`) chunking is eligible.
fn checkKernelEligibility(
    low: *Lowerer,
    unit: *const syntax.ParsedUnit,
    decl_idx: usize,
    gid_name: []const u8,
    guard_table: *const pir.TableLayout,
    aliases: []const TableAlias,
) CompileError!TuneEligibility {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const start: usize = @as(usize, unit.parse.decls.items(.body_start_tok)[decl_idx]) + 1;
    const limit: usize = @as(usize, unit.parse.decls.items(.end_tok)[decl_idx]) -| 1;

    var written: std.ArrayList(WrittenCol) = .empty;
    var gpu_fn_calls: std.ArrayList(usize) = .empty;
    var vec4_ok = guard_table.capacity >= 4;

    // Pass 1: collect written storage columns, reject gid shadowing & result-bearing atomic_add.
    var i = start;
    while (i < limit) : (i += 1) {
        const tag = tags[i];
        if (tag == .comment) continue;
        if (tag == .kw_let or tag == .kw_for) {
            var nt = pir.skipComments(tags, i + 1, limit);
            if (tag == .kw_let and nt < limit and tags[nt] == .kw_mut) nt = pir.skipComments(tags, nt + 1, limit);
            if (nt < limit and pir.isWordTag(tags[nt]) and std.mem.eql(u8, lexer.sliceOf(low.source, tokens, nt), gid_name)) {
                return low.failWith(nt, error.TuneIneligible, "GPU `@tune` kernel shadows its invocation-id parameter", "Rename the local variable so every storage index proves row independence.");
            }
            continue;
        }
        if (tag == .dot) {
            i = pir.skipComments(tags, i + 1, limit);
            continue;
        }
        if (!pir.isWordTag(tag)) continue;
        const word = lexer.sliceOf(low.source, tokens, i);
        const nxt = pir.skipComments(tags, i + 1, limit);
        if (nxt < limit and tags[nxt] == .l_paren) {
            if (std.mem.eql(u8, word, "atomic_add")) {
                vec4_ok = false;
                if (!isAtomicResultDiscarded(low.source, tokens, i, start, limit)) {
                    return low.failWith(i, error.TuneIneligible, "GPU `@tune` kernel uses the return value of `atomic_add` (schedule-dependent order)", "Discard the `atomic_add` result for commutative accumulation, or remove `@tune`.");
                }
            } else if (findGpuFnDecl(unit, word)) |gfn_decl| {
                vec4_ok = false;
                try gpu_fn_calls.append(low.arena, gfn_decl);
            }
            continue;
        }
        if (nxt >= limit or tags[nxt] != .dot) continue;
        const alias = findAlias(aliases, word) orelse continue;
        if (alias.table.is_uniform) continue;
        const field_tok = pir.skipComments(tags, nxt + 1, limit);
        if (field_tok >= limit or !pir.isWordTag(tags[field_tok])) continue;
        const field = lexer.sliceOf(low.source, tokens, field_tok);
        if (std.mem.eql(u8, field, "len") or std.mem.eql(u8, field, "count") or std.mem.eql(u8, field, "cap")) continue;
        const col = alias.table.findColumn(field) orelse continue;
        const is_atomic_target = compute_sig.isAtomicTarget(low.source, unit, i);
        const is_write = compute_sig.isWrite(tags, starts, nxt, limit);
        if (is_atomic_target or is_write) {
            try recordWrittenCol(low.arena, &written, alias.table, col.name, is_atomic_target);
        }
    }

    if (try anyGpuFnReadsWrittenTable(low.arena, low.source, unit, gpu_fn_calls.items, written.items)) {
        return low.failWith(unit.parse.decls.items(.name_tok)[decl_idx], error.TuneIneligible, "GPU `@tune` kernel calls a `@gpu_fn` that mutates tables or transitively reads a written table", "Separate reads and writes into distinct ping-pong tables, inline row-independent writes, or remove `@tune`.");
    }

    // Pass 2: verify every storage access is row-independent & classify vec4 eligibility.
    i = start;
    while (i < limit) : (i += 1) {
        const tag = tags[i];
        if (tag == .comment) continue;
        if (tag == .dot) {
            i = pir.skipComments(tags, i + 1, limit);
            continue;
        }
        if (!pir.isWordTag(tag)) continue;
        const nxt = pir.skipComments(tags, i + 1, limit);
        if (nxt >= limit or tags[nxt] != .dot) continue;
        const alias = findAlias(aliases, lexer.sliceOf(low.source, tokens, i)) orelse continue;
        const field_tok = pir.skipComments(tags, nxt + 1, limit);
        if (field_tok >= limit or !pir.isWordTag(tags[field_tok])) continue;
        const field = lexer.sliceOf(low.source, tokens, field_tok);
        if (std.mem.eql(u8, field, "len") or std.mem.eql(u8, field, "count") or std.mem.eql(u8, field, "cap")) continue;
        const col = alias.table.findColumn(field) orelse {
            vec4_ok = false;
            continue;
        };
        if (col.is_atomic) vec4_ok = false;
        if (alias.table.is_uniform) continue;

        const is_array = col.is_array or col.len > 1;
        const after_field = pir.skipComments(tags, field_tok + 1, limit);
        const is_atomic_target = compute_sig.isAtomicTarget(low.source, unit, i);
        const is_write = compute_sig.isWrite(tags, starts, nxt, limit);
        const winfo = findWrittenCol(written.items, alias.table, col.name);

        if (is_atomic_target) {
            vec4_ok = false;
            continue;
        }
        if (!is_array) {
            if (is_write) {
                return low.failWith(field_tok, error.TuneIneligible, "GPU `@tune` kernel writes a scalar storage column across parallel invocations", "Write per-invocation array columns (`col[gid]`) or use discarded `atomic_add`, or remove `@tune`.");
            }
            if (winfo != null and winfo.?.is_atomic_write) {
                return low.failWith(field_tok, error.TuneIneligible, "GPU `@tune` kernel reads a storage column mutated by `atomic_add` in the same kernel", "Read atomic sums in a subsequent pass, or remove `@tune`.");
            }
            continue;
        }

        const strict_gid = isStrictGidIndex(low.source, tokens, after_field, limit, gid_name);
        if (isTableWritten(written.items, alias.table) and (!strict_gid or alias.table.capacity < 4)) vec4_ok = false;

        if (is_write and !strict_gid) {
            return low.failWith(field_tok, error.TuneIneligible, "GPU `@tune` kernel writes a storage array column at an index other than `[gid]`", "Write strictly to `table.col[gid]` so all `(workgroup, items, vec)` schedules stay bit-exact, or remove `@tune`.");
        }
        if (winfo) |w| {
            if (w.is_atomic_write) {
                return low.failWith(field_tok, error.TuneIneligible, "GPU `@tune` kernel reads a storage column mutated by `atomic_add` in the same kernel", "Read atomic counters in a separate kernel pass, or remove `@tune`.");
            }
            if (!strict_gid) {
                return low.failWith(field_tok, error.TuneIneligible, "GPU `@tune` kernel reads a written storage column at an index other than `[gid]` (cross-row data hazard)", "Use ping-pong tables (read from an unmodified input table, write to output `[gid]`), or remove `@tune`.");
            }
        }
    }
    return .{ .vec4_eligible = vec4_ok };
}

pub fn resolveGpuTune(
    low: *Lowerer,
    layout: *const pir.SlabLayout,
    unit: *const syntax.ParsedUnit,
    decl_idx: usize,
    gids: compute_sig.GidParams,
    aliases: []const TableAlias,
) CompileError!ResolvedGpuTune {
    const name_tok: usize = unit.parse.decls.items(.name_tok)[decl_idx];
    const name = unit.pool.slice(unit.parse.decls.items(.name_id)[decl_idx]);
    const size = unit.parse.decls.items(.workgroup_size)[decl_idx];
    const spec = unit.parse.decls.items(.tune)[decl_idx];

    if (gids.total != 1 or size[1] != 1 or size[2] != 1) {
        return low.failWith(name_tok, error.TuneIneligible, "GPU `@tune` requires a 1D `@compute` kernel", "Use a single `u32`/`i32` invocation-id parameter and 1D workgroup size (e.g. `@compute(64)`), or remove `@tune`.");
    }
    const tables = layout.tables.items;
    const guard_idx = compute_sig.guardTable(tables, low.source, unit, decl_idx) orelse {
        return low.failWith(name_tok, error.TuneIneligible, "GPU `@tune` kernel has no storage `hull` table for bounds guarding", "Pass or reference a non-uniform storage `hull` table, or remove `@tune`.");
    };
    const guard_tbl = &tables[guard_idx];
    if (guard_tbl.is_uniform) {
        return low.failWith(name_tok, error.TuneIneligible, "GPU `@tune` kernel cannot use a `uniform hull` as its guard table", "Operate on a storage `hull` table (`hull Name[Cap] { ... }`), or remove `@tune`.");
    }

    const gid_name = low.sliceAt(gids.axes[0].name_tok);
    const elig = try checkKernelEligibility(low, unit, decl_idx, gid_name, guard_tbl, aliases);

    var res: ResolvedGpuTune = .{ .name = name, .guard_table = guard_tbl, .default_wg = size[0] };
    if (spec.workgroups_len == 0) {
        appendSorted(u32, &res.workgroups, &res.workgroups_len, &DEFAULT_WORKGROUPS);
        if (!containsVal(u32, res.wgSlice(), size[0])) appendSorted(u32, &res.workgroups, &res.workgroups_len, &.{size[0]});
    } else {
        if (!containsVal(u32, spec.workgroupSlice(), size[0])) {
            return low.failWith(name_tok, error.TuneIneligible, "default `@compute` workgroup size is not included in `@tune(workgroup: [...])`", "Include the `@compute(...)` workgroup size in `workgroup: [...]` or update `@compute(...)` to match.");
        }
        appendSorted(u32, &res.workgroups, &res.workgroups_len, spec.workgroupSlice());
    }

    appendSorted(u8, &res.items, &res.items_len, if (spec.items_len == 0) &DEFAULT_ITEMS else spec.itemSlice());
    res.default_items = if (containsVal(u8, res.itemSlice(), 1)) 1 else res.items[0];
    res.has_items_companion = res.default_items == 1 and res.items_len > 1;

    if (spec.vecs_len == 0) {
        appendSorted(u8, &res.vecs, &res.vecs_len, if (elig.vec4_eligible) &.{ 1, 4 } else &.{1});
    } else {
        if (containsVal(u8, spec.vecSlice(), 4) and !elig.vec4_eligible) {
            return low.failWith(name_tok, error.TuneIneligible, "GPU `@tune` requested `vec: 4` on a kernel that is not eligible for 4-wide chunking", "Ensure guard table capacity >= 4, avoid `atomic_add`/`@gpu_fn`, and index written storage tables strictly by `[gid]`, or set `vec: [1]`.");
        }
        appendSorted(u8, &res.vecs, &res.vecs_len, spec.vecSlice());
    }
    res.has_vec4 = containsVal(u8, res.vecSlice(), 4);
    res.default_vec = if (containsVal(u8, res.vecSlice(), 1)) 1 else res.vecs[0];

    if (hasDeclNamed(unit, try low.text("_hull_body_{s}", .{name}))) {
        return low.failWith(name_tok, error.TuneIneligible, "GPU `@tune` helper `_hull_body_<name>` collides with an existing declaration", "Rename the conflicting `_hull_body_<name>` function.");
    }
    if (res.has_items_companion and hasDeclNamed(unit, try low.text("{s}_items", .{name}))) {
        return low.failWith(name_tok, error.TuneIneligible, "GPU `@tune` companion entry point `<name>_items` collides with an existing declaration", "Rename the conflicting `<name>_items` function or set `items: [1]`.");
    }
    if (res.has_vec4 and hasDeclNamed(unit, try low.text("{s}_vec4", .{name}))) {
        return low.failWith(name_tok, error.TuneIneligible, "GPU `@tune` companion entry point `<name>_vec4` collides with an existing declaration", "Rename the conflicting `<name>_vec4` function or set `vec: [1]`.");
    }
    return res;
}
