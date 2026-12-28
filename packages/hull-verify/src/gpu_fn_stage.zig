//! Stage reachability and shader-referenced WGSL reserved-column checks for `gpu_fn_check.zig`.
//! Pure Layer 1: imports ONLY `std`, `hull_syntax`, `hull_ir`, `layout.zig`, `scan.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const layout = @import("layout.zig");
const scan = @import("scan.zig");

const compute_sig = ir.compute_sig;
const lexer = syntax.lexer;
const DiagSink = layout.DiagSink;
const SlabLayout = layout.SlabLayout;

const DERIV_BUILTINS = [_][]const u8{ "dpdx", "dpdy", "fwidth" };
const BARRIER_BUILTINS = [_][]const u8{ "workgroup_barrier", "storage_barrier" };
const SUBGROUP_BUILTINS = [_][]const u8{ "subgroup_add", "subgroup_min", "subgroup_max", "subgroup_elect", "subgroup_broadcast" };

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn inList(list: []const []const u8, name: []const u8) bool {
    for (list) |item| if (eql(item, name)) return true;
    return false;
}

fn emitErr(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const lexer.TokenList,
    tok_i: usize,
    code: []const u8,
    msg: []const u8,
    ce: []const u8,
    tip: []const u8,
    sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const ti = @min(tok_i, starts.len - 1);
    const bs = starts[ti];
    const be: u32 = @intCast(lexer.tokenEnd(source, tags[ti], bs));
    try sink.emit(gpa, source, bs, be, code, msg, ce, tip, null);
}

fn markReachableFrom(
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    gpu_fn_decls: []const usize,
    gpu_fn_names: []const []const u8,
    seeds: []const usize,
    out: []bool,
) void {
    const tags = unit.tokens.items(.tag);
    const decls = &unit.parse.decls;
    for (seeds) |sdi| {
        const start: usize = decls.items(.body_start_tok)[sdi];
        const end: usize = decls.items(.end_tok)[sdi];
        for (start..end) |tok| {
            if (!scan.isWordTag(tags[tok])) continue;
            if (scan.prevNonComment(tags, tok, start)) |prev| if (tags[prev] == .dot) continue;
            const nxt = scan.skipComments(tags, tok + 1, end);
            if (nxt >= end or tags[nxt] != .l_paren) continue;
            const callee = lexer.sliceOf(source, &unit.tokens, tok);
            for (gpu_fn_names, 0..) |n, gi| {
                if (eql(n, callee)) out[gi] = true;
            }
        }
    }
    var changed = true;
    while (changed) {
        changed = false;
        for (gpu_fn_decls, 0..) |di, gi| {
            if (!out[gi]) continue;
            const start: usize = decls.items(.body_start_tok)[di];
            const end: usize = decls.items(.end_tok)[di];
            for (start..end) |tok| {
                if (!scan.isWordTag(tags[tok])) continue;
                if (scan.prevNonComment(tags, tok, start)) |prev| if (tags[prev] == .dot) continue;
                const nxt = scan.skipComments(tags, tok + 1, end);
                if (nxt >= end or tags[nxt] != .l_paren) continue;
                const callee = lexer.sliceOf(source, &unit.tokens, tok);
                for (gpu_fn_names, 0..) |n, ti| {
                    if (!out[ti] and eql(n, callee)) {
                        out[ti] = true;
                        changed = true;
                    }
                }
            }
        }
    }
}

/// Checks stage-specific restrictions on `@gpu_fn` helpers:
/// 1. `@vertex` or `@compute` cannot reach `dpdx`/`dpdy`/`fwidth` through a `@gpu_fn`.
/// 2. `@compute` cannot reach a `@gpu_fn` that takes or returns a `@varying struct`.
pub fn checkStageConstraints(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    gpu_fn_decls: []const usize,
    gpu_fn_names: []const []const u8,
    varying_names: []const []const u8,
    sink: DiagSink,
) !void {
    const decls = &unit.parse.decls;
    var vertex_seeds: std.ArrayList(usize) = .empty;
    defer vertex_seeds.deinit(gpa);
    var frag_seeds: std.ArrayList(usize) = .empty;
    defer frag_seeds.deinit(gpa);
    var compute_seeds: std.ArrayList(usize) = .empty;
    defer compute_seeds.deinit(gpa);
    for (decls.items(.is_vertex), decls.items(.is_fragment), decls.items(.is_compute), 0..) |is_v, is_f, is_c, di| {
        if (is_v) try vertex_seeds.append(gpa, di);
        if (is_f) try frag_seeds.append(gpa, di);
        if (is_c) try compute_seeds.append(gpa, di);
    }
    if (vertex_seeds.items.len == 0 and frag_seeds.items.len == 0 and compute_seeds.items.len == 0) return;

    const from_vertex = try gpa.alloc(bool, gpu_fn_decls.len);
    defer gpa.free(from_vertex);
    @memset(from_vertex, false);
    const from_frag = try gpa.alloc(bool, gpu_fn_decls.len);
    defer gpa.free(from_frag);
    @memset(from_frag, false);
    const from_compute = try gpa.alloc(bool, gpu_fn_decls.len);
    defer gpa.free(from_compute);
    @memset(from_compute, false);

    markReachableFrom(source, unit, gpu_fn_decls, gpu_fn_names, vertex_seeds.items, from_vertex);
    markReachableFrom(source, unit, gpu_fn_decls, gpu_fn_names, frag_seeds.items, from_frag);
    markReachableFrom(source, unit, gpu_fn_decls, gpu_fn_names, compute_seeds.items, from_compute);

    const tags = unit.tokens.items(.tag);
    for (gpu_fn_decls, 0..) |di, gi| {
        if (!from_vertex[gi] and !from_frag[gi] and !from_compute[gi]) continue;
        const fn_name = gpu_fn_names[gi];
        const start: usize = decls.items(.body_start_tok)[di];
        const end: usize = @min(@as(usize, decls.items(.end_tok)[di]), tags.len);

        if (from_vertex[gi] or from_frag[gi]) {
            for (start..end) |tok| {
                if (!scan.isWordTag(tags[tok])) continue;
                if (scan.prevNonComment(tags, tok, start)) |prev| if (tags[prev] == .dot) continue;
                const nxt = scan.skipComments(tags, tok + 1, end);
                if (nxt >= end or tags[nxt] != .l_paren) continue;
                const word = lexer.sliceOf(source, &unit.tokens, tok);
                if (inList(&BARRIER_BUILTINS, word)) {
                    const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' calls `{s}` and is reachable from a render stage", .{ fn_name, word });
                    try emitErr(gpa, source, &unit.tokens, tok, "E_GPU_FN_STAGE", "barrier builtins (`workgroup_barrier`, `storage_barrier`) require `@compute`", ce, "Call barriers only inside `@compute fn` or compute-only `@gpu_fn` helpers.", sink);
                } else if (from_vertex[gi] and inList(&SUBGROUP_BUILTINS, word)) {
                    const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' calls `{s}` and is reachable from `@vertex`", .{ fn_name, word });
                    try emitErr(gpa, source, &unit.tokens, tok, "E_GPU_FN_STAGE", "subgroup builtins are not available in `@vertex` shaders", ce, "Call subgroup builtins only in `@compute` or `@fragment` shaders.", sink);
                }
            }
        }
        if (!from_vertex[gi] and !from_compute[gi]) continue;

        // 1. Fragment-only derivative builtins and `discard` cannot be reached from @vertex or @compute.
        for (start..end) |tok| {
            if (!scan.isWordTag(tags[tok])) continue;
            if (scan.prevNonComment(tags, tok, start)) |prev| if (tags[prev] == .dot) continue;
            const word = lexer.sliceOf(source, &unit.tokens, tok);
            const stage_label: []const u8 = if (from_vertex[gi] and from_compute[gi]) "`@vertex`/`@compute`" else if (from_vertex[gi]) "`@vertex`" else "`@compute`";
            if (tags[tok] == .ident and eql(word, "discard")) {
                const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' uses `discard` and is reachable from {s}", .{ fn_name, stage_label });
                try emitErr(gpa, source, &unit.tokens, tok, "E_GPU_FN_STAGE", "`discard` cannot be reached from `@vertex` or `@compute`", ce, "Use `discard` only in `@fragment fn` or fragment-only `@gpu_fn` helpers.", sink);
                continue;
            }
            const nxt = scan.skipComments(tags, tok + 1, end);
            if (nxt >= end or tags[nxt] != .l_paren) continue;
            if (!inList(&DERIV_BUILTINS, word)) continue;
            const user_defined = for (decls.items(.name_id), decls.items(.is_gpu_fn), decls.items(.is_shared)) |name_id, is_g, is_s| {
                if ((is_g or is_s) and eql(unit.pool.slice(name_id), word)) break true;
            } else false;
            if (user_defined) continue;
            const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' calls `{s}` and is reachable from {s}", .{ fn_name, word, stage_label });
            try emitErr(gpa, source, &unit.tokens, tok, "E_GPU_FN_STAGE", "derivative builtins (`dpdx`, `dpdy`, `fwidth`) cannot be reached from `@vertex` or `@compute`", ce, "Call `dpdx`/`dpdy`/`fwidth` only in `@fragment fn` or fragment-only `@gpu_fn` helpers.", sink);
        }

        // 2. `@compute` cannot reach a `@gpu_fn` using `@varying struct` parameters, return types, locals, or constructors.
        if (from_compute[gi] and varying_names.len > 0) {
            var it = compute_sig.params(unit, di);
            while (it.next()) |p| {
                const tname = lexer.sliceOf(source, &unit.tokens, p.type_tok);
                if (!inList(varying_names, tname)) continue;
                const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' uses @varying struct '{s}' and is called from @compute", .{ fn_name, tname });
                try emitErr(gpa, source, &unit.tokens, p.type_tok, "E_GPU_FN_STAGE", "`@gpu_fn` reachable from `@compute` cannot use a `@varying struct` parameter", ce, "Pass scalar/vector values or hull tables instead; `@varying struct` is render-only.", sink);
            }
            const name_tok: usize = decls.items(.name_tok)[di];
            for (name_tok..@min(start, end)) |tok| {
                if (tags[tok] != .arrow) continue;
                const rt = scan.skipComments(tags, tok + 1, @min(start, end));
                if (rt >= @min(start, end)) continue;
                const rname = lexer.sliceOf(source, &unit.tokens, rt);
                if (!inList(varying_names, rname)) continue;
                const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' returns @varying struct '{s}' and is called from @compute", .{ fn_name, rname });
                try emitErr(gpa, source, &unit.tokens, rt, "E_GPU_FN_STAGE", "`@gpu_fn` reachable from `@compute` cannot return a `@varying struct`", ce, "Return a WGSL scalar/vector instead; `@varying struct` is render-only.", sink);
            }
            for (start..end) |tok| {
                if (tags[tok] != .ident) continue;
                if (scan.prevNonComment(tags, tok, start)) |prev| if (tags[prev] == .dot) continue;
                const word = lexer.sliceOf(source, &unit.tokens, tok);
                if (!inList(varying_names, word)) continue;
                const nxt = scan.skipComments(tags, tok + 1, end);
                const prev_colon = if (scan.prevNonComment(tags, tok, start)) |prev| tags[prev] == .colon else false;
                if ((nxt < end and tags[nxt] == .l_paren) or prev_colon) {
                    const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' constructs or types @varying struct '{s}' and is called from @compute", .{ fn_name, word });
                    try emitErr(gpa, source, &unit.tokens, tok, "E_GPU_FN_STAGE", "`@gpu_fn` reachable from `@compute` cannot use a `@varying struct`", ce, "Use WGSL scalars/vectors or hull tables instead; `@varying struct` is render-only.", sink);
                }
            }
        }
    }
}

pub fn checkShaderReservedColumns(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    slabs: []const SlabLayout,
    sink: DiagSink,
) !void {
    const referenced = try gpa.alloc(bool, slabs.len);
    defer gpa.free(referenced);
    @memset(referenced, false);

    const decls = &unit.parse.decls;
    for (
        decls.items(.is_vertex),
        decls.items(.is_fragment),
        decls.items(.is_compute),
        decls.items(.is_gpu_fn),
        0..,
    ) |is_v, is_f, is_c, is_g, di| {
        if (!is_v and !is_f and !is_c and !is_g) continue;
        var pit = compute_sig.params(unit, di);
        while (pit.next()) |p| {
            if (compute_sig.findTable(slabs, lexer.sliceOf(source, &unit.tokens, p.type_tok))) |ti| {
                referenced[ti] = true;
                if ((is_v or is_f) and slabs[ti].is_workgroup) {
                    const ce = try sink.allocPrint(gpa, "render shader binds `@workgroup hull` '{s}'", .{slabs[ti].name});
                    try emitErr(gpa, source, &unit.tokens, p.type_tok, "E_GPU_FN_STAGE", "`@workgroup hull` cannot be referenced from `@vertex` or `@fragment` shaders", ce, "Workgroup SRAM (`var<workgroup>`) is valid only in `@compute fn`.", sink);
                }
            }
        }
        var rit = compute_sig.directRefs(slabs, source, unit, di);
        while (rit.next()) |r| {
            referenced[r.table_idx] = true;
            if ((is_v or is_f) and slabs[r.table_idx].is_workgroup) {
                const ce = try sink.allocPrint(gpa, "render shader references `@workgroup hull` '{s}'", .{slabs[r.table_idx].name});
                try emitErr(gpa, source, &unit.tokens, r.name_tok, "E_GPU_FN_STAGE", "`@workgroup hull` cannot be referenced from `@vertex` or `@fragment` shaders", ce, "Workgroup SRAM (`var<workgroup>`) is valid only in `@compute fn`.", sink);
            }
        }
    }

    for (decls.items(.kind), decls.items(.name_id), decls.items(.body_start_tok), decls.items(.end_tok)) |kind, name_id, bstart, end| {
        if (kind != .hull) continue;
        const tname = unit.pool.slice(name_id);
        const ti = compute_sig.findTable(slabs, tname) orelse continue;
        if (!referenced[ti]) continue;
        const limit = end -| 1;
        var pos: usize = bstart + 1;
        while (compute_sig.nextReservedColumnTok(source, unit, bstart + 1, limit, pos)) |col_tok| {
            const cname = lexer.sliceOf(source, &unit.tokens, col_tok);
            const ce = try sink.allocPrint(gpa, "table '{s}' column '{s}' is a WGSL reserved word", .{ tname, cname });
            const tip = try sink.allocPrint(gpa, "Rename column '{s}' (for example `is_{s}` or `{s}_val`). Tables read by GPU shaders become WGSL structs.", .{ cname, cname, cname });
            try emitErr(gpa, source, &unit.tokens, col_tok, "E_WGSL_RESERVED_COLUMN", "column name is a WGSL reserved word on a shader-referenced table", ce, tip, sink);
            pos = col_tok + 1;
        }
    }
}
