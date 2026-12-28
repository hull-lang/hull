//! Pass 21: Fail-closed static verifier for `@gpu_fn` GPU-only shader helpers and
//! shader-referenced WGSL column hygiene.
//! - `E_GPU_FN_NAME`: `@gpu_fn` name, non-table param, or local is a WGSL reserved word or duplicate.
//! - `E_GPU_FN_SIGNATURE`: invalid parameter or return type in `@gpu_fn`.
//! - `E_GPU_FN_MUT_TABLE`: `@gpu_fn` writes to a non-`mut` table, takes `mut uniform hull`, or passes a read-only table to a `mut` parameter.
//! - `E_GPU_FN_IMPURE`: non-pure effects or `emit`/`dispatch`/`assert`/`insert`/`delete`.
//! - `E_GPU_FN_CALL`: `@gpu_fn` calls a non-WGSL / non-`@shared` / non-`@gpu_fn` function.
//! - `E_GPU_FN_RECURSION`: direct or mutual recursion among `@gpu_fn` helpers.
//! - `E_GPU_FN_CPU_CALL`: CPU code (`action`, `fn`, `@shared fn`, `view`, ...) calls a `@gpu_fn`
//!   or a GPU-only `@compute fn` that calls a `@gpu_fn`.
//! - `E_WGSL_RESERVED_COLUMN`: a table referenced by `@vertex`, `@fragment`, `@compute`, or `@gpu_fn`
//!   declares a column whose name is a WGSL §15.2 keyword or §15.3 reserved word.
//! Pure Layer 1: imports ONLY `std`, `hull_syntax`, `hull_ir`, `layout.zig`, `scan.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const layout = @import("layout.zig");
const scan = @import("scan.zig");
const stage_chk = @import("gpu_fn_stage.zig");

const compute_sig = ir.compute_sig;
const lexer = syntax.lexer;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;
const SlabLayout = layout.SlabLayout;

const VALUE_TYPES = [_][]const u8{
    "f32", "i32", "u32", "bool", "Vec2", "Vec3", "Vec4", "Quat", "Mat4",
    "f16", "Vec2h", "Vec3h", "Vec4h", "Vec3u",
};

const GPU_BUILTINS = [_][]const u8{
    "sin",         "cos",          "tan",          "asin",         "acos",        "atan",       "atan2",
    "sinh",        "cosh",         "tanh",         "sqrt",         "abs",         "floor",      "ceil",
    "round",       "trunc",        "min",          "max",          "clamp",       "exp",        "exp2",
    "log",         "log2",         "pow",          "mix",          "smoothstep",  "step",       "dot",
    "cross",       "length",       "distance",     "normalize",    "reflect",     "fract",      "sign",
    "fma",         "saturate",     "select",       "inverseSqrt",  "radians",     "degrees",    "hash_u32",
    "rand_f32",    "wrapping_add", "wrapping_mul", "wrapping_sub", "dpdx",        "dpdy",       "fwidth",
    "bitcast_u32", "bitcast_f32",  "f32_to_f16",   "f16_to_f32",
    "workgroup_barrier", "storage_barrier", "subgroup_add", "subgroup_min", "subgroup_max", "subgroup_elect", "subgroup_broadcast",
    "pack4x8snorm", "unpack4x8snorm", "pack4x8unorm", "unpack4x8unorm",
};

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn inList(list: []const []const u8, name: []const u8) bool {
    for (list) |item| if (eql(item, name)) return true;
    return false;
}

fn isTable(slabs: []const SlabLayout, name: []const u8) bool {
    return compute_sig.findTable(slabs, name) != null;
}

fn emitErr(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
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

pub fn check(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    slabs: []const SlabLayout,
    sink: DiagSink,
) !void {
    const decls = &unit.parse.decls;
    const is_gpu_fn = decls.items(.is_gpu_fn);
    const is_shared = decls.items(.is_shared);
    const is_varying = decls.items(.is_varying);
    const is_vertex = decls.items(.is_vertex);
    const is_fragment = decls.items(.is_fragment);
    const is_compute = decls.items(.is_compute);
    const name_ids = decls.items(.name_id);

    var gpu_fn_decls: std.ArrayList(usize) = .empty;
    defer gpu_fn_decls.deinit(gpa);
    var gpu_fn_names: std.ArrayList([]const u8) = .empty;
    defer gpu_fn_names.deinit(gpa);
    var shared_names: std.ArrayList([]const u8) = .empty;
    defer shared_names.deinit(gpa);
    var varying_names: std.ArrayList([]const u8) = .empty;
    defer varying_names.deinit(gpa);

    var has_any_shader = false;
    for (0..decls.len) |di| {
        const name = unit.pool.slice(name_ids[di]);
        if (is_gpu_fn[di]) {
            has_any_shader = true;
            try gpu_fn_decls.append(gpa, di);
            try gpu_fn_names.append(gpa, name);
        } else if (is_shared[di]) {
            try shared_names.append(gpa, name);
        } else if (is_varying[di]) {
            try varying_names.append(gpa, name);
        }
        if (is_vertex[di] or is_fragment[di] or is_compute[di]) has_any_shader = true;
    }

    if (gpu_fn_decls.items.len > 0) {
        for (gpu_fn_decls.items, 0..) |di, gi| {
            try checkGpuFnDecl(gpa, source, unit, slabs, di, gi, gpu_fn_decls.items, gpu_fn_names.items, shared_names.items, varying_names.items, sink);
        }
        try checkRecursion(gpa, source, unit, gpu_fn_decls.items, gpu_fn_names.items, sink);
        try stage_chk.checkStageConstraints(gpa, source, unit, slabs, gpu_fn_decls.items, gpu_fn_names.items, varying_names.items, sink);
        try checkCpuCalls(gpa, source, unit, sink);
    }

    if (has_any_shader and slabs.len > 0) {
        try stage_chk.checkShaderReservedColumns(gpa, source, unit, slabs, sink);
    }
}

fn checkGpuFnDecl(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    slabs: []const SlabLayout,
    di: usize,
    gi: usize,
    gpu_fn_decls: []const usize,
    gpu_fn_names: []const []const u8,
    shared_names: []const []const u8,
    varying_names: []const []const u8,
    sink: DiagSink,
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const decls = &unit.parse.decls;
    const name_tok: usize = decls.items(.name_tok)[di];
    const body_start: usize = decls.items(.body_start_tok)[di];
    const end_tok: usize = @min(@as(usize, decls.items(.end_tok)[di]), tags.len);
    const fn_name = gpu_fn_names[gi];

    if (ir.wgsl_names.rejectReason(fn_name)) |reason| {
        const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}'", .{fn_name});
        try emitErr(gpa, source, tokens, name_tok, "E_GPU_FN_NAME", reason, ce, "Rename it. `@gpu_fn` names are emitted into WGSL unchanged.", sink);
    } else if (inList(shared_names, fn_name) or inList(gpu_fn_names[0..gi], fn_name) or inList(varying_names, fn_name)) {
        const ce = try sink.allocPrint(gpa, "duplicate GPU identifier '{s}'", .{fn_name});
        try emitErr(gpa, source, tokens, name_tok, "E_GPU_FN_NAME", "name collides with another `@gpu_fn`, `@shared fn`, or `@varying struct`", ce, "Give each GPU helper and varying struct a unique name.", sink);
    }

    var table_params: std.ArrayList([]const u8) = .empty;
    defer table_params.deinit(gpa);
    var mut_table_params: std.ArrayList([]const u8) = .empty;
    defer mut_table_params.deinit(gpa);

    var it = compute_sig.params(unit, di);
    while (it.next()) |p| {
        const pname = lexer.sliceOf(source, tokens, p.name_tok);
        const tname = lexer.sliceOf(source, tokens, p.type_tok);
        const tbl_idx = if (tags[p.type_tok] != .question and tags[p.type_tok] != .l_bracket) compute_sig.findTable(slabs, tname) else null;
        if (p.is_mut) {
            if (tbl_idx) |ti| {
                try table_params.append(gpa, pname);
                if (decls.items(.is_uniform)[slabs[ti].decl_idx]) {
                    const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' param '{s}: mut {s}'", .{ fn_name, pname, tname });
                    try emitErr(gpa, source, tokens, p.type_tok, "E_GPU_FN_MUT_TABLE", "`uniform hull` parameters are read-only and cannot be `mut`", ce, "Remove `mut` from the `uniform hull` parameter.", sink);
                } else {
                    try mut_table_params.append(gpa, pname);
                }
            } else {
                const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' param '{s}' is `mut`", .{ fn_name, pname });
                try emitErr(gpa, source, tokens, p.name_tok, "E_GPU_FN_SIGNATURE", "`@gpu_fn` scalar/vector parameters cannot be `mut`", ce, "Copy the parameter into a `let mut` local inside the function.", sink);
            }
            continue;
        }
        if (tbl_idx != null) {
            try table_params.append(gpa, pname);
            continue;
        }
        if (ir.wgsl_names.rejectReason(pname)) |reason| {
            const ce = try sink.allocPrint(gpa, "param '{s}' in @gpu_fn '{s}'", .{ pname, fn_name });
            try emitErr(gpa, source, tokens, p.name_tok, "E_GPU_FN_NAME", reason, ce, "Rename the parameter. Scalar and vector parameters are emitted into WGSL unchanged.", sink);
        }
        if (tags[p.type_tok] == .question or tags[p.type_tok] == .l_bracket or
            (!inList(&VALUE_TYPES, tname) and !inList(varying_names, tname)))
        {
            const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' param '{s}' has unsupported type '{s}'", .{ fn_name, pname, tname });
            try emitErr(gpa, source, tokens, p.type_tok, "E_GPU_FN_SIGNATURE", "unsupported parameter type in `@gpu_fn`", ce, "Use a `hull`/`gpu hull`/`uniform hull` table, a `@varying struct`, or f32/i32/u32/bool/Vec2/Vec3/Vec4/Quat/Mat4.", sink);
        }
    }

    for (name_tok..@min(body_start, end_tok)) |tok| switch (tags[tok]) {
        .arrow => {
            const rt = scan.skipComments(tags, tok + 1, @min(body_start, end_tok));
            if (rt >= @min(body_start, end_tok)) continue;
            const rname = lexer.sliceOf(source, tokens, rt);
            const ok = tags[rt] != .question and tags[rt] != .l_bracket and
                (eql(rname, "unit") or eql(rname, "void") or inList(&VALUE_TYPES, rname) or inList(varying_names, rname));
            if (!ok) {
                const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' returns unsupported type '{s}'", .{ fn_name, rname });
                try emitErr(gpa, source, tokens, rt, "E_GPU_FN_SIGNATURE", "unsupported return type in `@gpu_fn`", ce, "Return f32, i32, u32, bool, Vec2, Vec3, Vec4, Quat, Mat4, or a `@varying struct`.", sink);
            }
        },
        .kw_effects => {
            const eff = scan.skipComments(tags, tok + 1, @min(body_start, end_tok));
            if (eff < @min(body_start, end_tok) and tags[eff] == .kw_pure) continue;
            const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' declares non-pure effects", .{fn_name});
            try emitErr(gpa, source, tokens, tok, "E_GPU_FN_IMPURE", "`@gpu_fn` cannot declare host effects", ce, "Remove the `effects` clause or use `effects pure`.", sink);
        },
        else => {},
    };

    if (body_start < end_tok and tags[body_start] == .l_brace and end_tok >= body_start + 2) {
        try checkBody(gpa, source, unit, slabs, di, fn_name, body_start + 1, end_tok - 1, table_params.items, mut_table_params.items, gpu_fn_decls, gpu_fn_names, shared_names, varying_names, sink);
    }
}

fn checkBody(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    slabs: []const SlabLayout,
    di: usize,
    fn_name: []const u8,
    start: usize,
    end: usize,
    table_params: []const []const u8,
    mut_table_params: []const []const u8,
    gpu_fn_decls: []const usize,
    gpu_fn_names: []const []const u8,
    shared_names: []const []const u8,
    varying_names: []const []const u8,
    sink: DiagSink,
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    for (start..end) |tok| {
        const tag = tags[tok];
        const next = scan.skipComments(tags, tok + 1, end);
        switch (tag) {
            .kw_let => {
                const name = if (next < end and tags[next] == .kw_mut) scan.skipComments(tags, next + 1, end) else next;
                if (name < end and scan.isWordTag(tags[name])) {
                    const lname = lexer.sliceOf(source, tokens, name);
                    if (ir.wgsl_names.rejectReason(lname)) |reason| {
                        const ce = try sink.allocPrint(gpa, "local '{s}' in @gpu_fn '{s}'", .{ lname, fn_name });
                        try emitErr(gpa, source, tokens, name, "E_GPU_FN_NAME", reason, ce, "Rename the local variable.", sink);
                    } else if (inList(table_params, lname)) {
                        const ce = try sink.allocPrint(gpa, "local '{s}' shadows table parameter in @gpu_fn '{s}'", .{ lname, fn_name });
                        try emitErr(gpa, source, tokens, name, "E_GPU_FN_NAME", "local variable cannot shadow a table parameter in `@gpu_fn`", ce, "Rename the local variable.", sink);
                    }
                }
                continue;
            },
            .kw_for => {
                if (next < end and scan.isWordTag(tags[next])) {
                    const lname = lexer.sliceOf(source, tokens, next);
                    if (ir.wgsl_names.rejectReason(lname)) |reason| {
                        const ce = try sink.allocPrint(gpa, "loop variable '{s}' in @gpu_fn '{s}'", .{ lname, fn_name });
                        try emitErr(gpa, source, tokens, next, "E_GPU_FN_NAME", reason, ce, "Rename the loop variable.", sink);
                    } else if (inList(table_params, lname)) {
                        const ce = try sink.allocPrint(gpa, "loop variable '{s}' shadows table parameter in @gpu_fn '{s}'", .{ lname, fn_name });
                        try emitErr(gpa, source, tokens, next, "E_GPU_FN_NAME", "loop variable cannot shadow a table parameter in `@gpu_fn`", ce, "Rename the loop variable.", sink);
                    }
                }
                continue;
            },
            .kw_emit, .kw_dispatch, .kw_assert => {
                const ce = try sink.allocPrint(gpa, "`{s}` inside @gpu_fn '{s}'", .{ lexer.sliceOf(source, tokens, tok), fn_name });
                try emitErr(gpa, source, tokens, tok, "E_GPU_FN_IMPURE", "`@gpu_fn` cannot emit, dispatch, or assert", ce, "Move host effects and assertions to an `action`.", sink);
                continue;
            },
            else => {},
        }
        if (!syntax.isContextualIdent(tag) or next >= end) continue;
        if (scan.prevNonComment(tags, tok, start)) |prev| if (tags[prev] == .dot) continue;
        const word = lexer.sliceOf(source, tokens, tok);
        if (tags[next] == .l_paren) {
            if (eql(word, "insert") or eql(word, "delete")) {
                const ce = try sink.allocPrint(gpa, "`{s}(...)` inside @gpu_fn '{s}'", .{ word, fn_name });
                try emitErr(gpa, source, tokens, tok, "E_GPU_FN_IMPURE", "`@gpu_fn` cannot insert or delete table rows", ce, "Perform CPU row insertions/deletions in an `action`.", sink);
            } else if (eql(word, "atomic_add") or eql(word, "atomic_exchange")) {
                try checkAtomicCall(gpa, source, unit, slabs, di, fn_name, tok, end, mut_table_params, sink);
            } else if (findGpuFnDecl(gpu_fn_decls, gpu_fn_names, word)) |callee_di| {
                try stage_chk.checkMutTableCallArgs(gpa, source, unit, slabs, di, callee_di, tok, false, "E_GPU_FN_MUT_TABLE", sink);
            } else if (!inList(&VALUE_TYPES, word) and !inList(&GPU_BUILTINS, word) and
                !inList(shared_names, word) and !inList(varying_names, word))
            {
                const ce = try sink.allocPrint(gpa, "@gpu_fn '{s}' calls '{s}'", .{ fn_name, word });
                try emitErr(gpa, source, tokens, tok, "E_GPU_FN_CALL", "`@gpu_fn` can call only WGSL builtins, `@shared fn`s, or other `@gpu_fn`s", ce, "Mark the callee with `@shared` or `@gpu_fn`, or inline its logic.", sink);
            }
        } else if (tags[next] == .dot and (inList(table_params, word) or isTable(slabs, word))) {
            try stage_chk.checkGpuFnTableRef(gpa, source, unit, slabs, di, fn_name, tok, next, end, inList(mut_table_params, word), sink);
        }
    }
}

fn findGpuFnDecl(gpu_fn_decls: []const usize, gpu_fn_names: []const []const u8, name: []const u8) ?usize {
    for (gpu_fn_names, gpu_fn_decls) |n, d| if (eql(n, name)) return d;
    return null;
}

fn resolveTableSlab(source: []const u8, unit: *const syntax.ParsedUnit, slabs: []const SlabLayout, di: usize, word: []const u8) ?*const SlabLayout {
    var tname = word;
    var it = compute_sig.params(unit, di);
    while (it.next()) |p| if (eql(lexer.sliceOf(source, &unit.tokens, p.name_tok), word)) {
        tname = lexer.sliceOf(source, &unit.tokens, p.type_tok);
    };
    return &slabs[compute_sig.findTable(slabs, tname) orelse return null];
}

fn checkAtomicCall(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    slabs: []const SlabLayout,
    di: usize,
    fn_name: []const u8,
    tok: usize,
    end: usize,
    mut_table_params: []const []const u8,
    sink: DiagSink,
) !void {
    const tags = unit.tokens.items(.tag);
    const open = scan.skipComments(tags, tok + 1, end);
    const name_t = scan.skipComments(tags, open + 1, end);
    const dot = scan.skipComments(tags, name_t + 1, end);
    const col = scan.skipComments(tags, dot + 1, end);
    const br = scan.skipComments(tags, col + 1, end);
    if (br < end and tags[dot] == .dot and tags[br] == .l_bracket) {
        const w = lexer.sliceOf(source, &unit.tokens, name_t);
        if (!inList(mut_table_params, w)) {
            const ce = try sink.allocPrint(gpa, "atomic op on non-`mut` table '{s}' in @gpu_fn '{s}'", .{ w, fn_name });
            return emitErr(gpa, source, &unit.tokens, name_t, "E_GPU_FN_MUT_TABLE", "atomic op requires a `mut` table parameter", ce, "Declare the table parameter as `mut`.", sink);
        }
        if (resolveTableSlab(source, unit, slabs, di, w)) |slab| {
            if (slab.findField(lexer.sliceOf(source, &unit.tokens, col))) |f| {
                if (compute_sig.isGidType(f.type_name)) return;
            }
        }
    }
    const ce = try sink.allocPrint(gpa, "invalid atomic target in @gpu_fn '{s}'", .{fn_name});
    try emitErr(gpa, source, &unit.tokens, if (name_t < end) name_t else tok, "E_COMPUTE_FN_ATOMIC", "atomic target is not an indexed u32 or i32 table column", ce, "Write `atomic_add(t.col[i], value)` on a `[N]u32` or `[N]i32` column.", sink);
}

fn checkRecursion(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    gpu_fn_decls: []const usize,
    gpu_fn_names: []const []const u8,
    sink: DiagSink,
) !void {
    const State = enum { unvisited, active, done };
    const state = try gpa.alloc(State, gpu_fn_decls.len);
    defer gpa.free(state);
    @memset(state, .unvisited);

    const Dfs = struct {
        gpa: std.mem.Allocator,
        source: []const u8,
        unit: *const syntax.ParsedUnit,
        decls: []const usize,
        names: []const []const u8,
        state: []State,
        sink: DiagSink,

        fn visit(self: *@This(), gi: usize) !void {
            if (self.state[gi] == .done) return;
            self.state[gi] = .active;
            const tags = self.unit.tokens.items(.tag);
            const di = self.decls[gi];
            const start: usize = self.unit.parse.decls.items(.body_start_tok)[di];
            const end: usize = self.unit.parse.decls.items(.end_tok)[di];
            for (start..end) |tok| {
                if (!scan.isWordTag(tags[tok])) continue;
                if (scan.prevNonComment(tags, tok, start)) |prev| if (tags[prev] == .dot) continue;
                const nxt = scan.skipComments(tags, tok + 1, end);
                if (nxt >= end or tags[nxt] != .l_paren) continue;
                const callee = lexer.sliceOf(self.source, &self.unit.tokens, tok);
                const target = for (self.names, 0..) |n, idx| {
                    if (eql(n, callee)) break idx;
                } else continue;
                if (self.state[target] == .active) {
                    const ce = try self.sink.allocPrint(self.gpa, "@gpu_fn '{s}' recursively calls '{s}'", .{ self.names[gi], callee });
                    try emitErr(self.gpa, self.source, &self.unit.tokens, tok, "E_GPU_FN_RECURSION", "`@gpu_fn` calls itself, directly or through another `@gpu_fn`", ce, "WGSL does not allow recursion. Replace recursion with a bounded `for` loop.", self.sink);
                    continue;
                }
                try self.visit(target);
            }
            self.state[gi] = .done;
        }
    };

    var dfs: Dfs = .{
        .gpa = gpa,
        .source = source,
        .unit = unit,
        .decls = gpu_fn_decls,
        .names = gpu_fn_names,
        .state = state,
        .sink = sink,
    };
    for (0..gpu_fn_decls.len) |gi| try dfs.visit(gi);
}

fn checkCpuCalls(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    sink: DiagSink,
) !void {
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    for (0..decls.len) |di| {
        if (kinds[di] == .hull) continue;
        const tok = ir.gpu_only.cpuGpuFnCallTok(source, unit, di) orelse continue;
        const callee = lexer.sliceOf(source, &unit.tokens, tok);
        const ce = try sink.allocPrint(gpa, "CPU code calls GPU-only function '{s}'", .{callee});
        try emitErr(gpa, source, &unit.tokens, tok, "E_GPU_FN_CPU_CALL", "CPU code cannot call a GPU-only `@gpu_fn` (or a `@compute fn` that calls one)", ce, "Use `@shared fn` for CPU+GPU pure math, or call `@gpu_fn` only from `@vertex`, `@fragment`, `@compute`, or another `@gpu_fn`.", sink);
    }
}
