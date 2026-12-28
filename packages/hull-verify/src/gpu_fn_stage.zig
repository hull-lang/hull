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
const ATOMIC_BUILTINS = [_][]const u8{ "atomic_add", "atomic_exchange" };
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
    slabs: []const SlabLayout,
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
            var pit = compute_sig.params(unit, di);
            while (pit.next()) |p| {
                const ti = compute_sig.findTable(slabs, lexer.sliceOf(source, &unit.tokens, p.type_tok)) orelse continue;
                if (p.is_mut) {
                    const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' takes `mut` table '{s}' and is reachable from a render stage", .{ fn_name, slabs[ti].name });
                    try emitErr(gpa, source, &unit.tokens, p.type_tok, "E_GPU_FN_STAGE", "`@gpu_fn` with `mut` table parameter requires `@compute`", ce, "Use `mut` table parameters only in `@compute fn` or compute-only `@gpu_fn` helpers.", sink);
                } else if (slabs[ti].is_workgroup) {
                    const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' binds `@workgroup hull` '{s}' and is reachable from a render stage", .{ fn_name, slabs[ti].name });
                    try emitErr(gpa, source, &unit.tokens, p.type_tok, "E_GPU_FN_STAGE", "`@workgroup hull` cannot be referenced from `@vertex` or `@fragment` shaders", ce, "Workgroup SRAM (`var<workgroup>`) is valid only in `@compute fn`.", sink);
                }
            }
            var rit = compute_sig.directRefs(slabs, source, unit, di);
            while (rit.next()) |r| if (slabs[r.table_idx].is_workgroup) {
                const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' references `@workgroup hull` '{s}' and is reachable from a render stage", .{ fn_name, slabs[r.table_idx].name });
                try emitErr(gpa, source, &unit.tokens, r.name_tok, "E_GPU_FN_STAGE", "`@workgroup hull` cannot be referenced from `@vertex` or `@fragment` shaders", ce, "Workgroup SRAM (`var<workgroup>`) is valid only in `@compute fn`.", sink);
            };
            for (start..end) |tok| {
                if (!scan.isWordTag(tags[tok])) continue;
                if (scan.prevNonComment(tags, tok, start)) |prev| if (tags[prev] == .dot) continue;
                const nxt = scan.skipComments(tags, tok + 1, end);
                if (nxt >= end or tags[nxt] != .l_paren) continue;
                const word = lexer.sliceOf(source, &unit.tokens, tok);
                if (inList(&BARRIER_BUILTINS, word)) {
                    const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' calls `{s}` and is reachable from a render stage", .{ fn_name, word });
                    try emitErr(gpa, source, &unit.tokens, tok, "E_GPU_FN_STAGE", "barrier builtins (`workgroup_barrier`, `storage_barrier`) require `@compute`", ce, "Call barriers only inside `@compute fn` or compute-only `@gpu_fn` helpers.", sink);
                } else if (inList(&ATOMIC_BUILTINS, word)) {
                    const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' calls `{s}` and is reachable from a render stage", .{ fn_name, word });
                    try emitErr(gpa, source, &unit.tokens, tok, "E_GPU_FN_STAGE", "atomic builtins (`atomic_add`, `atomic_exchange`) require `@compute`", ce, "Call atomics only inside `@compute fn` or compute-only `@gpu_fn` helpers.", sink);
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

/// Verifies that every table parameter of `callee_di` receives a matching table type at `call_tok`,
/// and every `mut` table parameter receives an explicit `mut` table parameter from the caller.
pub fn checkMutTableCallArgs(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    slabs: []const SlabLayout,
    caller_di: usize,
    callee_di: usize,
    call_tok: usize,
    _: bool,
    err_code: []const u8,
    sink: DiagSink,
) !void {
    const tags = unit.tokens.items(.tag);
    const limit: usize = @min(@as(usize, unit.parse.decls.items(.end_tok)[caller_di]), tags.len);
    const open = scan.skipComments(tags, call_tok + 1, limit);
    if (open >= limit or tags[open] != .l_paren) return;
    const close = scan.findMatchingParen(tags, open, limit) orelse return;
    var pit = compute_sig.params(unit, callee_di);
    var pos = scan.skipComments(tags, open + 1, close);
    while (pit.next()) |p| {
        if (pos >= close) break;
        const arg_start = pos;
        var depth: usize = 0;
        while (pos < close) : (pos += 1) {
            if (tags[pos] == .l_paren or tags[pos] == .l_bracket or tags[pos] == .l_brace) depth += 1 else if (tags[pos] == .r_paren or tags[pos] == .r_bracket or tags[pos] == .r_brace) depth -|= 1 else if (depth == 0 and tags[pos] == .comma) break;
        }
        const next_pos = if (pos < close and tags[pos] == .comma) scan.skipComments(tags, pos + 1, close) else close;
        const expected_tbl = lexer.sliceOf(source, &unit.tokens, p.type_tok);
        if (compute_sig.findTable(slabs, expected_tbl) != null and scan.isWordTag(tags[arg_start])) {
            const arg_name = lexer.sliceOf(source, &unit.tokens, arg_start);
            var found_param = false;
            var writable = false;
            var actual_tbl: ?[]const u8 = null;
            var cit = compute_sig.params(unit, caller_di);
            while (cit.next()) |cp| {
                if (eql(lexer.sliceOf(source, &unit.tokens, cp.name_tok), arg_name)) {
                    found_param = true;
                    writable = cp.is_mut;
                    actual_tbl = lexer.sliceOf(source, &unit.tokens, cp.type_tok);
                    break;
                }
            }
            if (!found_param and compute_sig.findTable(slabs, arg_name) != null) actual_tbl = arg_name;
            if (actual_tbl == null or !eql(actual_tbl.?, expected_tbl)) {
                const ce = try sink.allocPrint(gpa, "argument '{s}' passed to table parameter '{s}' of '{s}'", .{ arg_name, expected_tbl, unit.pool.slice(unit.parse.decls.items(.name_id)[callee_di]) });
                try emitErr(gpa, source, &unit.tokens, arg_start, "E_GPU_FN_SIGNATURE", "table argument does not match `@gpu_fn` parameter table type", ce, "Pass a table parameter matching the expected table type.", sink);
            } else if (p.is_mut and !writable) {
                const ce = try sink.allocPrint(gpa, "argument '{s}' passed to `mut` table parameter of '{s}'", .{ arg_name, unit.pool.slice(unit.parse.decls.items(.name_id)[callee_di]) });
                try emitErr(gpa, source, &unit.tokens, arg_start, err_code, "cannot pass a read-only or direct table to a `mut` table parameter", ce, "Declare a `mut` table parameter on the caller and pass that parameter.", sink);
            }
        }
        pos = next_pos;
    }
}

fn fieldScalarType(type_name: []const u8) ir.schema.ScalarType {
    if (ir.schema.scalarFromName(type_name)) |t| return t;
    if (std.mem.endsWith(u8, type_name, "Handle")) return .handle_t;
    if (eql(type_name, "Utf8")) return .utf8_t;
    if (eql(type_name, "Arena")) return .arena_t;
    return if (inList(&.{ "index", "Result", "" }, type_name)) .unit_t else .enum_t;
}

/// Validates a table column access (`word.field`) inside a `@gpu_fn`: mutability, `len`/`order`,
/// atomic operator compatibility, and supported 32-bit/f16/vector WGSL column types.
pub fn checkGpuFnTableRef(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    slabs: []const SlabLayout,
    di: usize,
    fn_name: []const u8,
    tok: usize,
    dot: usize,
    end: usize,
    is_mut_param: bool,
    sink: DiagSink,
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const word = lexer.sliceOf(source, tokens, tok);
    const field_tok = scan.skipComments(tags, dot + 1, end);
    if (field_tok >= end) return;
    const field_name = lexer.sliceOf(source, tokens, field_tok);
    var tname = word;
    var pit = compute_sig.params(unit, di);
    while (pit.next()) |p| if (eql(lexer.sliceOf(source, tokens, p.name_tok), word)) {
        tname = lexer.sliceOf(source, tokens, p.type_tok);
    };
    const slab_opt: ?*const SlabLayout = if (compute_sig.findTable(slabs, tname)) |ti| &slabs[ti] else null;
    if (eql(field_name, "order")) {
        const ce = try sink.allocPrint(gpa, "`{s}.order` in @gpu_fn '{s}'", .{ word, fn_name });
        return emitErr(gpa, source, tokens, field_tok, "E_COMPUTE_FN_COLUMN_TYPE", "`order` is not available in `@gpu_fn`", ce, "Copy the order into a u32 column from an `action`.", sink);
    }
    if (compute_sig.isWrite(tags, starts, dot, end)) {
        if (!is_mut_param) {
            const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' writes to non-`mut` table '{s}'", .{ fn_name, word });
            try emitErr(gpa, source, tokens, tok, "E_GPU_FN_MUT_TABLE", "`@gpu_fn` cannot write to a table parameter that is not `mut`", ce, "Declare the table parameter as `mut` (e.g. `t: mut Table`) for compute-only helpers.", sink);
        } else if (eql(field_name, "len") or eql(field_name, "count")) {
            const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' writes to `{s}.{s}`", .{ fn_name, word, field_name });
            try emitErr(gpa, source, tokens, field_tok, "E_GPU_FN_MUT_TABLE", "`@gpu_fn` cannot change the length of a table", ce, "Change `len` in an `action`.", sink);
        } else if (compute_sig.writeOpTok(tags, starts, dot, end)) |op_tok| {
            const op = ir.tok_util.assignOpAt(tags, starts, op_tok, end).?.op;
            if ((op == .mul or op == .div or op == .shl or op == .shr) and slab_opt != null and compute_sig.isAtomicColumn(source, unit, slab_opt.?.name, field_name)) {
                const ce = try sink.allocPrint(gpa, "`{s}.{s}` in @gpu_fn '{s}'", .{ word, field_name, fn_name });
                try emitErr(gpa, source, tokens, field_tok, "E_COMPUTE_FN_ATOMIC", "operator has no atomic form in WGSL", ce, "Use `=`, `+=`, `-=`, `&=`, `|=`, or `^=` on atomic columns.", sink);
            }
        }
    }
    if (slab_opt) |slab| if (slab.findField(field_name)) |f| {
        const st = fieldScalarType(f.type_name);
        if (st != .mat4_t) if (compute_sig.unsupportedColumn(st)) |issue| {
            const ce = try sink.allocPrint(gpa, "`{s}.{s}` in @gpu_fn '{s}'", .{ word, field_name, fn_name });
            try emitErr(gpa, source, tokens, field_tok, "E_COMPUTE_FN_COLUMN_TYPE", issue.message, ce, issue.hint, sink);
        };
    };
}
