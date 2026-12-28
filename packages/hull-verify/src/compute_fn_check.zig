//! Pass 19: Fail-closed static verifier for `@compute fn` kernels (Wasm action + `compute.wgsl`).
//! - `E_COMPUTE_FN_SIGNATURE`: needs one to three immutable `u32`/`i32` invocation ids (x, y, z), hull
//!   tables for all other parameters, and no return value or host effects.
//! - `E_COMPUTE_FN_CALL`: a kernel can call only scalar `@shared fn`s and builtins that Wasm and WGSL
//!   both implement. `insert`, `emit`, `dispatch`, and `assert` are rejected.
//! - `E_COMPUTE_FN_NAME`: kernel, local, and column names that WGSL reserves.
//! - `E_COMPUTE_FN_COLUMN_TYPE`: columns that have no exact 32-bit WGSL storage form.
//! - `E_COMPUTE_FN_WRITE`: assignment to a table parameter that is not `mut`, or to `len`.
//! - `E_COMPUTE_FN_ATOMIC`: `atomic_add` target is not `Table.col[i]` with u32 or i32 elements, or an
//!   atomic column is changed with an operator that WGSL has no atomic form for.
//! Pure Layer 1: imports ONLY `std`, `hull_syntax`, `hull_ir`, `layout.zig`, `scan.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const layout = @import("layout.zig");
const scan = @import("scan.zig");
const gpu_stage = @import("gpu_fn_stage.zig");

const compute_sig = ir.compute_sig;
const lexer = syntax.lexer;
const DiagSink = layout.DiagSink;
const SlabLayout = layout.SlabLayout;

/// Casts and math builtins that `hull-emit-wasm` and WGSL both implement for scalars.
const KERNEL_BUILTINS = [_][]const u8{
    "f32",          "i32",          "u32",  "bool",  "sqrt",       "floor",      "ceil",     "round",    "trunc",
    "sin",          "cos",          "exp",  "exp2",  "log",        "log2",       "tanh",     "atan2",    "pow",
    "abs",          "min",          "max",  "clamp", "fma",        "mix",        "sign",     "fract",    "smoothstep",
    "atomic_add",   "hash_u32",     "rand_f32",      "wrapping_add", "wrapping_mul", "wrapping_sub",
    "bitcast_u32",  "bitcast_f32",  "f32_to_f16",    "f16_to_f32",
};

const VECTOR_TYPES = [_][]const u8{ "Vec2", "Vec3", "Vec4", "Quat", "Mat4", "f16", "Vec2h", "Vec3h", "Vec4h", "Vec3u" };

const GPU_EXTRA_BUILTINS = [_][]const u8{
    "tan",       "asin",        "acos",        "atan",    "sinh",      "cosh",
    "step",      "dot",         "cross",       "length",
    "distance",  "normalize",   "reflect",     "saturate", "select",   "inverseSqrt", "radians",
    "degrees",   "workgroup_barrier", "storage_barrier",
    "subgroup_add", "subgroup_min", "subgroup_max", "subgroup_elect", "subgroup_broadcast",
    "atomic_exchange", "pack4x8snorm", "unpack4x8snorm", "pack4x8unorm", "unpack4x8unorm",
};

fn inList(list: []const []const u8, name: []const u8) bool {
    for (list) |item| if (std.mem.eql(u8, item, name)) return true;
    return false;
}

fn fieldScalarType(type_name: []const u8) ir.schema.ScalarType {
    if (ir.schema.scalarFromName(type_name)) |t| return t;
    if (std.mem.endsWith(u8, type_name, "Handle")) return .handle_t;
    if (std.mem.eql(u8, type_name, "Utf8")) return .utf8_t;
    if (std.mem.eql(u8, type_name, "Arena")) return .arena_t;
    return if (inList(&.{ "index", "Result", "" }, type_name)) .unit_t else .enum_t;
}

const Checker = struct {
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    tags: []const lexer.Tag,
    slabs: []const SlabLayout,
    sink: DiagSink,
    decl_idx: usize,
    fn_name: []const u8,

    fn word(self: *const Checker, tok: usize) []const u8 {
        return lexer.sliceOf(self.source, &self.unit.tokens, tok);
    }

    fn emit(self: *const Checker, tok: usize, code: []const u8, msg: []const u8, tip: []const u8) !void {
        const start = self.unit.tokens.items(.start)[tok];
        const end: u32 = @intCast(lexer.tokenEnd(self.source, self.tags[tok], start));
        const detail = try self.sink.allocPrint(self.gpa, "`{s}` in '{s}'", .{ self.word(tok), self.fn_name });
        try self.sink.emit(self.gpa, self.source, start, end, code, msg, detail, tip, null);
    }

    fn checkName(self: *const Checker, tok: usize) !void {
        const reason = ir.wgsl_names.rejectReason(self.word(tok)) orelse return;
        try self.emit(tok, "E_COMPUTE_FN_NAME", reason, "Rename it. Kernel and local names are emitted into WGSL unchanged.");
    }

    fn checkHeader(self: *const Checker) !void {
        const decls = &self.unit.parse.decls;
        const name_tok: usize = decls.items(.name_tok)[self.decl_idx];
        const body_start: usize = decls.items(.body_start_tok)[self.decl_idx];
        try self.checkName(name_tok);
        if (self.tags[name_tok] != .ident or inList(&KERNEL_BUILTINS, self.fn_name)) {
            try self.emit(name_tok, "E_COMPUTE_FN_NAME", "kernel name is a Hull keyword or builtin", "Rename the kernel.");
        } else if (compute_sig.isCalledInGpuCode(self.source, self.unit, self.fn_name)) {
            try self.emit(name_tok, "E_COMPUTE_FN_NAME", "GPU code calls a function that has the kernel name", "Rename the kernel. A WGSL entry point cannot be called, and it hides a builtin with the same name.");
        }

        var gid_count: usize = 0;
        var builtin_count: usize = 0;
        var seen_builtins: [8][]const u8 = undefined;
        var seen_builtin_len: usize = 0;
        var it = compute_sig.params(self.unit, self.decl_idx);
        while (it.next()) |p| {
            const type_name = self.word(p.type_tok);
            if (p.builtin_ann_tok) |ann_tok| {
                if (!std.mem.eql(u8, self.word(ann_tok), "@builtin") or p.builtin_tok == null) {
                    try self.emit(ann_tok, "E_COMPUTE_FN_SIGNATURE", "invalid parameter annotation on `@compute fn`", "Use `@builtin(local_invocation_index)` or another WGSL compute builtin.");
                    continue;
                }
                const bt = p.builtin_tok.?;
                const bname = self.word(bt);
                const valid_ty = std.mem.eql(u8, type_name, "u32") or
                    (compute_sig.isVec3ComputeBuiltin(bname) and std.mem.eql(u8, type_name, "Vec3u"));
                const dup = for (seen_builtins[0..seen_builtin_len]) |prev| {
                    if (std.mem.eql(u8, prev, bname)) break true;
                } else false;
                if (!compute_sig.isComputeBuiltin(bname) or p.is_mut or !valid_ty) {
                    try self.emit(bt, "E_COMPUTE_FN_SIGNATURE", "invalid `@builtin(...)` parameter on `@compute fn`", "Use `@builtin(local_invocation_index) lid: u32`, `@builtin(workgroup_id) wid: u32` (or `Vec3u`), `@builtin(local_invocation_id)`, `@builtin(global_invocation_id)`, `@builtin(num_workgroups)`, `@builtin(subgroup_invocation_id)`, or `@builtin(subgroup_size)`.");
                } else if (dup) {
                    try self.emit(bt, "E_COMPUTE_FN_SIGNATURE", "duplicate `@builtin(...)` parameter on `@compute fn`", "Declare each compute builtin at most once per kernel.");
                } else {
                    if (seen_builtin_len < seen_builtins.len) {
                        seen_builtins[seen_builtin_len] = bname;
                        seen_builtin_len += 1;
                    }
                    builtin_count += 1;
                    try self.checkName(p.name_tok);
                }
                continue;
            }
            if (compute_sig.findTable(self.slabs, type_name) != null) continue;
            if (!compute_sig.isGidType(type_name) or p.is_mut) {
                try self.emit(p.type_tok, "E_COMPUTE_FN_SIGNATURE", "`@compute fn` parameter is not a hull table or an invocation id", "Use one to three immutable `u32` or `i32` parameters, `@builtin(...)` compute parameters, and hull table parameters.");
            } else {
                gid_count += 1;
                if (gid_count == 4) {
                    try self.emit(p.name_tok, "E_COMPUTE_FN_SIGNATURE", "`@compute fn` has more than three invocation-id parameters", "Keep one to three `u32` or `i32` parameters for x, y, and z. Read other numbers from a table.");
                }
                try self.checkName(p.name_tok);
            }
        }
        if (gid_count == 0 and builtin_count == 0) {
            try self.emit(name_tok, "E_COMPUTE_FN_SIGNATURE", "`@compute fn` has no invocation-id parameter", "Add an immutable `u32`/`i32` parameter or `@builtin(local_invocation_index)` / `@builtin(workgroup_id)`.");
        } else if (gid_count > 0 and builtin_count > 0) {
            try self.emit(name_tok, "E_COMPUTE_FN_SIGNATURE", "`@compute fn` cannot mix plain invocation-id parameters with `@builtin(...)` parameters", "Use `@builtin(global_invocation_id)` alongside `@builtin(local_invocation_index)` / `@builtin(workgroup_id)`.");
        }

        for (name_tok..body_start) |tok| switch (self.tags[tok]) {
            .arrow => {
                const ret = scan.skipComments(self.tags, tok + 1, body_start);
                if (ret >= body_start or std.mem.eql(u8, self.word(ret), "unit") or std.mem.eql(u8, self.word(ret), "void")) continue;
                try self.emit(ret, "E_COMPUTE_FN_SIGNATURE", "`@compute fn` cannot return a value", "Write the result to a column of a `mut` table parameter.");
            },
            .kw_effects => {
                const effect = scan.skipComments(self.tags, tok + 1, body_start);
                if (effect < body_start and self.tags[effect] == .kw_pure) continue;
                try self.emit(tok, "E_COMPUTE_FN_SIGNATURE", "`@compute fn` cannot declare host effects", "Remove the `effects` clause or use `effects pure`.");
            },
            else => {},
        };
    }

    fn checkBody(self: *const Checker) !void {
        const decls = &self.unit.parse.decls;
        const start = @as(usize, decls.items(.body_start_tok)[self.decl_idx]) + 1;
        const end = @as(usize, decls.items(.end_tok)[self.decl_idx]) -| 1;
        for (start..end) |tok| {
            const tag = self.tags[tok];
            const next = scan.skipComments(self.tags, tok + 1, end);
            switch (tag) {
                .kw_let => {
                    const name = if (next < end and self.tags[next] == .kw_mut) scan.skipComments(self.tags, next + 1, end) else next;
                    if (name < end and scan.isWordTag(self.tags[name])) try self.checkName(name);
                    continue;
                },
                .kw_for => {
                    if (next < end and scan.isWordTag(self.tags[next])) try self.checkName(next);
                    continue;
                },
                .kw_emit, .kw_dispatch, .kw_assert => {
                    try self.emit(tok, "E_COMPUTE_FN_CALL", "`@compute fn` cannot emit, dispatch, or assert", "Move host effects and assertions to an `action`.");
                    continue;
                },
                else => {},
            }
            if (!syntax.isContextualIdent(tag) or next >= end) continue;
            if (scan.prevNonComment(self.tags, tok, start)) |prev| if (self.tags[prev] == .dot) continue;
            if (self.tags[next] == .l_paren) try self.checkCall(tok);
            if (self.tags[next] == .dot) try self.checkTableRef(tok, next, end);
        }
    }

    fn checkCall(self: *const Checker, tok: usize) !void {
        const callee = self.word(tok);
        if (std.mem.eql(u8, callee, "atomic_add") or std.mem.eql(u8, callee, "atomic_exchange")) return self.checkAtomicTarget(tok);
        const decls = &self.unit.parse.decls;
        const gpu_only = ir.gpu_only.isGpuOnlyKernel(self.slabs, self.source, self.unit, self.decl_idx);
        for (decls.items(.name_id), decls.items(.is_shared), decls.items(.is_gpu_fn), 0..) |name_id, is_shared, is_gpu_fn, di| {
            if ((!is_shared and !is_gpu_fn) or !std.mem.eql(u8, self.unit.pool.slice(name_id), callee)) continue;
            if (is_shared and !gpu_only and self.hasVectorSignature(di)) {
                try self.emit(tok, "E_COMPUTE_FN_CALL", "`@compute fn` calls a `@shared fn` that has a vector signature", "Pass and return scalars. The Wasm action has no vector parameters.");
            }
            if (is_gpu_fn) {
                try gpu_stage.checkMutTableCallArgs(self.gpa, self.source, self.unit, self.slabs, self.decl_idx, di, tok, true, "E_COMPUTE_FN_WRITE", self.sink);
            }
            return;
        }
        if (inList(&KERNEL_BUILTINS, callee)) return;
        if (gpu_only and (inList(&VECTOR_TYPES, callee) or inList(&GPU_EXTRA_BUILTINS, callee))) return;
        try self.emit(tok, "E_COMPUTE_FN_CALL", "`@compute fn` can call only `@shared fn`s, `@gpu_fn`s, and scalar math builtins", "Mark the callee with `@shared` or `@gpu_fn`, or inline its code.");
    }

    /// Checks that the first argument of `atomic_add` at `tok` is `Table.col[i]` with an integer column.
    fn checkAtomicTarget(self: *const Checker, tok: usize) !void {
        const end: usize = self.unit.parse.decls.items(.end_tok)[self.decl_idx];
        const open = scan.skipComments(self.tags, tok + 1, end);
        const name = scan.skipComments(self.tags, open + 1, end);
        const dot = scan.skipComments(self.tags, name + 1, end);
        const col = scan.skipComments(self.tags, dot + 1, end);
        const bracket = scan.skipComments(self.tags, col + 1, end);
        const is_int = bracket < end and self.tags[dot] == .dot and self.tags[bracket] == .l_bracket and blk: {
            const slab = self.tableOf(name) orelse break :blk false;
            const field = slab.findField(self.word(col)) orelse break :blk false;
            break :blk compute_sig.isGidType(field.type_name);
        };
        if (is_int) return;
        try self.emit(if (name < end) name else tok, "E_COMPUTE_FN_ATOMIC", "`atomic_add` target is not an indexed u32 or i32 table column", "Write `atomic_add(Table.col[i], value)`, and declare the column as `[N]u32` or `[N]i32`.");
    }

    /// CPU code has one thread, so a plain `wrapping_add` does the same work there.
    fn checkNoAtomics(self: *const Checker) !void {
        const decls = &self.unit.parse.decls;
        const end: usize = decls.items(.end_tok)[self.decl_idx];
        for (decls.items(.body_start_tok)[self.decl_idx]..end) |tok| {
            if (self.tags[tok] != .ident) continue;
            const w = self.word(tok);
            if (!std.mem.eql(u8, w, "atomic_add") and !std.mem.eql(u8, w, "atomic_exchange")) continue;
            const next = scan.skipComments(self.tags, tok + 1, end);
            if (next >= end or self.tags[next] != .l_paren) continue;
            try self.emit(tok, "E_COMPUTE_FN_ATOMIC", "`atomic_add` and `atomic_exchange` are available only in a `@compute fn`", "Use plain updates or `wrapping_add` in CPU code.");
        }
    }

    fn tableOf(self: *const Checker, tok: usize) ?*const SlabLayout {
        var type_name = self.word(tok);
        var it = compute_sig.params(self.unit, self.decl_idx);
        while (it.next()) |p| if (std.mem.eql(u8, self.word(p.name_tok), self.word(tok))) {
            type_name = self.word(p.type_tok);
        };
        return &self.slabs[compute_sig.findTable(self.slabs, type_name) orelse return null];
    }

    fn hasVectorSignature(self: *const Checker, decl_idx: usize) bool {
        const decls = &self.unit.parse.decls;
        for (decls.items(.name_tok)[decl_idx]..decls.items(.body_start_tok)[decl_idx]) |tok| {
            if (self.tags[tok] == .ident and inList(&VECTOR_TYPES, self.word(tok))) return true;
        }
        return false;
    }

    /// Checks `name.column` when `name` is a table or a table parameter.
    fn checkTableRef(self: *const Checker, tok: usize, dot: usize, end: usize) !void {
        const name = self.word(tok);
        const slab = self.tableOf(tok) orelse return;
        var is_writable = true;
        var it = compute_sig.params(self.unit, self.decl_idx);
        while (it.next()) |p| if (std.mem.eql(u8, self.word(p.name_tok), name)) {
            is_writable = p.is_mut;
        };
        const field_tok = scan.skipComments(self.tags, dot + 1, end);
        if (field_tok >= end) return;
        const field_name = self.word(field_tok);

        const starts = self.unit.tokens.items(.start);
        const is_write = compute_sig.isWrite(self.tags, starts, dot, end) or compute_sig.isAtomicTarget(self.source, self.unit, tok);
        const is_len = std.mem.eql(u8, field_name, "len") or std.mem.eql(u8, field_name, "count");
        if (is_write and is_len) {
            try self.emit(field_tok, "E_COMPUTE_FN_WRITE", "`@compute fn` cannot change the length of a table", "Change `len` in an `action`. Kernel invocations run in parallel.");
        } else if (is_write and !is_writable) {
            try self.emit(tok, "E_COMPUTE_FN_WRITE", "assignment to a table parameter that is not `mut`", "Declare the parameter as `mut`, for example `b: mut Bodies`.");
        }
        if (std.mem.eql(u8, field_name, "order")) {
            return self.emit(field_tok, "E_COMPUTE_FN_COLUMN_TYPE", "`order` is not available in `@compute fn`", "Copy the order into a u32 column from an `action`.");
        }
        const field = slab.findField(field_name) orelse return;
        if (compute_sig.writeOpTok(self.tags, starts, dot, end)) |op_tok| {
            const op = ir.tok_util.assignOpAt(self.tags, starts, op_tok, end).?.op;
            const has_atomic_form = switch (op) {
                .mul, .div, .shl, .shr => false,
                else => true,
            };
            if (!has_atomic_form and compute_sig.isAtomicColumn(self.source, self.unit, slab.name, field_name)) {
                try self.emit(field_tok, "E_COMPUTE_FN_ATOMIC", "operator has no atomic form in WGSL", "This column is atomic because a kernel calls `atomic_add` on it. Use `=`, `+=`, `-=`, `&=`, `|=`, or `^=`.");
            }
        }
        const issue = compute_sig.unsupportedColumn(fieldScalarType(field.type_name)) orelse return;
        try self.emit(field_tok, "E_COMPUTE_FN_COLUMN_TYPE", issue.message, issue.hint);
    }
};

pub fn check(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    slabs: []const SlabLayout,
    sink: DiagSink,
) !void {
    const decls = &unit.parse.decls;
    for (decls.items(.is_compute), 0..) |is_compute, di| {
        if (!is_compute and (decls.items(.is_shared)[di] or decls.items(.is_gpu_fn)[di])) continue;
        const checker: Checker = .{
            .gpa = gpa,
            .source = source,
            .unit = unit,
            .tags = unit.tokens.items(.tag),
            .slabs = slabs,
            .sink = sink,
            .decl_idx = di,
            .fn_name = unit.pool.slice(decls.items(.name_id)[di]),
        };
        if (!is_compute) {
            try checker.checkNoAtomics();
            continue;
        }
        try checker.checkHeader();
        try checker.checkBody();
    }
}
