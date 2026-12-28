//! CPU-side uses of `gpu hull` tables. These tables have no bytes in Wasm linear memory, so only
//! `@compute fn` kernels can name them, and such kernels have no Wasm export.
//! The verifier and the Wasm emitter share this scan, so `hull check` and `hull build` agree.
//! Pure Layer 1: imports ONLY `std`, `hull_syntax`, `compute_sig.zig`, `tok_util.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const compute_sig = @import("compute_sig.zig");
const tu = @import("tok_util.zig");

const lexer = syntax.lexer;

pub const MESSAGE = "CPU code cannot use a `gpu hull` table";
pub const HINT = "A `gpu hull` table has no Wasm memory. Use it in a `@compute fn`, or remove `gpu` from its declaration.";

/// Diagnostic at the first `gpu hull` or `uniform hull` declaration, for targets that keep each table in CPU memory.
pub fn targetDiag(source: []const u8, unit: *const syntax.ParsedUnit) ?syntax.ast.Diagnostic {
    const decls = &unit.parse.decls;
    const di = std.mem.indexOfScalar(bool, decls.items(.is_gpu_only), true) orelse return null;
    const is_uniform = decls.items(.is_uniform)[di];
    const is_workgroup = decls.items(.is_workgroup)[di];
    const tok = decls.items(.name_tok)[di];
    const start = unit.tokens.items(.start)[tok];
    const lc = lexer.lineCol(source, start);
    return .{
        .code = "E_GPU_ONLY_TABLE",
        .byte_start = start,
        .byte_end = start + @as(u32, @intCast(lexer.sliceOf(source, &unit.tokens, tok).len)),
        .line = lc.line,
        .col = lc.col,
        .message = if (is_workgroup)
            "this target cannot build a `@workgroup hull` table"
        else if (is_uniform)
            "this target cannot build a `uniform hull` table"
        else
            "this target cannot build a `gpu hull` table",
        .tip = "Build with `--target=wasm`, `--target=rust`, or `--target=native` (table layouts only). Other targets keep each table in CPU memory.",
    };
}

/// Diagnostic at the first `@compute`, `@vertex`, `@fragment`, or `@gpu_fn` declaration,
/// for `--target=native` which lowers table layouts and `@canvas` passes but not WGSL stages.
pub fn nativeGpuStageDiag(source: []const u8, unit: *const syntax.ParsedUnit) ?syntax.ast.Diagnostic {
    const decls = &unit.parse.decls;
    const is_c = decls.items(.is_compute);
    const is_v = decls.items(.is_vertex);
    const is_f = decls.items(.is_fragment);
    const is_g = decls.items(.is_gpu_fn);
    for (0..decls.len) |di| {
        if (!is_c[di] and !is_v[di] and !is_f[di] and !is_g[di]) continue;
        const tok = decls.items(.name_tok)[di];
        const start = unit.tokens.items(.start)[tok];
        const lc = lexer.lineCol(source, start);
        const msg: []const u8 = if (is_c[di])
            "`--target=native` cannot lower `@compute fn` kernels (only table layouts and `@canvas` passes)"
        else if (is_v[di])
            "`--target=native` cannot lower `@vertex fn` shaders (only table layouts and `@canvas` passes)"
        else if (is_f[di])
            "`--target=native` cannot lower `@fragment fn` shaders (only table layouts and `@canvas` passes)"
        else
            "`--target=native` cannot lower `@gpu_fn` helpers (only table layouts and `@canvas` passes)";
        return .{
            .code = "E_NATIVE_UNSUPPORTED_STAGE",
            .byte_start = start,
            .byte_end = start + @as(u32, @intCast(lexer.sliceOf(source, &unit.tokens, tok).len)),
            .line = lc.line,
            .col = lc.col,
            .message = msg,
            .tip = "Use `--target=wasm` or `--target=rust` for `@compute`/`@vertex`/`@fragment`/`@gpu_fn` stages, or split table declarations into a shared schema file for `--target=native`.",
        };
    }
    return null;
}

/// Diagnostic at the first `@layout(aosoa4)` table declaration, for targets that only support flat SoA.
pub fn aosoaTargetDiag(source: []const u8, unit: *const syntax.ParsedUnit) ?syntax.ast.Diagnostic {
    const decls = &unit.parse.decls;
    const di = std.mem.indexOfScalar(syntax.ast.LayoutKind, decls.items(.layout_kind), .aosoa4) orelse return null;
    const tok = decls.items(.name_tok)[di];
    const start = unit.tokens.items(.start)[tok];
    const lc = lexer.lineCol(source, start);
    return .{
        .code = "E_LAYOUT_INVALID",
        .byte_start = start,
        .byte_end = start + @as(u32, @intCast(lexer.sliceOf(source, &unit.tokens, tok).len)),
        .line = lc.line,
        .col = lc.col,
        .message = "this target does not support `@layout(aosoa4)` tables",
        .tip = "Build with `--target=wasm` (or run with `hull run`), or remove `@layout(aosoa4)` to use default SoA.",
    };
}

/// `tables` is a slice of structs that have `name` and `is_gpu_only`.
pub fn hasTables(tables: anytype) bool {
    for (tables) |*t| if (t.is_gpu_only) return true;
    return false;
}

fn isGpuOnly(tables: anytype, name: []const u8) bool {
    return for (tables) |*t| {
        if (t.is_gpu_only and std.mem.eql(u8, t.name, name)) break true;
    } else false;
}

/// First header or body token of declaration `decl_idx` that names a `gpu hull` table.
pub fn tableRefTok(tables: anytype, source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize) ?usize {
    const tags = unit.tokens.items(.tag);
    const decls = &unit.parse.decls;
    var it = compute_sig.params(unit, decl_idx);
    while (it.next()) |p| if (isGpuOnly(tables, lexer.sliceOf(source, &unit.tokens, p.type_tok))) return p.type_tok;

    var after_dot = false;
    for (decls.items(.body_start_tok)[decl_idx]..decls.items(.end_tok)[decl_idx]) |i| {
        if (tags[i] == .comment) continue;
        defer after_dot = tags[i] == .dot;
        if (after_dot or !tu.isWordTag(tags[i])) continue;
        const word = lexer.sliceOf(source, &unit.tokens, i);
        if (isGpuOnly(tables, word) and !compute_sig.isParamName(source, unit, decl_idx, word)) return i;
    }
    return null;
}

/// Returns true if `unit` declares any `@gpu_fn` helper function.
pub fn hasGpuFns(unit: *const syntax.ParsedUnit) bool {
    return std.mem.indexOfScalar(bool, unit.parse.decls.items(.is_gpu_fn), true) != null;
}

/// Returns the first call-site token in declaration `decl_idx` that calls any `@gpu_fn`.
pub fn gpuFnCallTok(source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize) ?usize {
    if (!hasGpuFns(unit)) return null;
    const decls = &unit.parse.decls;
    const tags = unit.tokens.items(.tag);
    const start: usize = decls.items(.body_start_tok)[decl_idx];
    const end: usize = decls.items(.end_tok)[decl_idx];
    var after_dot = false;
    for (start..end) |i| {
        if (tags[i] == .comment) continue;
        defer after_dot = tags[i] == .dot;
        if (after_dot or !tu.isWordTag(tags[i])) continue;
        const open = tu.skipComments(tags, i + 1, end);
        if (open >= end or tags[open] != .l_paren) continue;
        const callee = lexer.sliceOf(source, &unit.tokens, i);
        for (decls.items(.is_gpu_fn), decls.items(.name_id)) |is_gf, name_id| {
            if (is_gf and std.mem.eql(u8, unit.pool.slice(name_id), callee)) return i;
        }
    }
    return null;
}

const GPU_ONLY_COMPUTE_CALLS = [_][]const u8{
    "workgroup_barrier", "storage_barrier", "subgroup_add", "subgroup_min",
    "subgroup_max",      "subgroup_elect",  "subgroup_broadcast", "atomic_exchange",
    "pack4x8snorm",      "unpack4x8snorm",  "pack4x8unorm",       "unpack4x8unorm",
    "f16",               "Vec2h",           "Vec3h",              "Vec4h", "Vec3u",
};

/// Returns true if a `@compute fn` uses GPU-only compute builtins (`@builtin(...)` params,
/// barriers, subgroups, or `f16`/`Vec*h` types) that have no scalar Wasm32 lowering.
pub fn hasGpuOnlyComputeOps(source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize) bool {
    if (compute_sig.hasComputeBuiltins(unit, decl_idx)) return true;
    const decls = &unit.parse.decls;
    const tags = unit.tokens.items(.tag);
    const start: usize = decls.items(.body_start_tok)[decl_idx];
    const end: usize = decls.items(.end_tok)[decl_idx];
    var after_dot = false;
    for (start..end) |i| {
        if (tags[i] == .comment) continue;
        defer after_dot = tags[i] == .dot;
        if (after_dot or !tu.isWordTag(tags[i])) continue;
        const word = lexer.sliceOf(source, &unit.tokens, i);
        for (GPU_ONLY_COMPUTE_CALLS) |op| {
            if (std.mem.eql(u8, word, op)) return true;
        }
    }
    return false;
}

/// True when a `@compute fn` cannot run in Wasm32 because it uses a `gpu hull`/`@workgroup hull`
/// table, calls a `@gpu_fn`, or uses GPU-only compute builtins (`@builtin`, barriers, subgroups, `f16`).
pub fn isGpuOnlyKernel(tables: anytype, source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize) bool {
    return (hasTables(tables) and tableRefTok(tables, source, unit, decl_idx) != null) or
        gpuFnCallTok(source, unit, decl_idx) != null or
        hasGpuOnlyComputeOps(source, unit, decl_idx);
}

/// Returns true if any `@compute fn` in `unit` uses GPU-only compute builtins.
pub fn hasGpuOnlyComputeKernels(source: []const u8, unit: *const syntax.ParsedUnit) bool {
    const decls = &unit.parse.decls;
    for (decls.items(.is_compute), 0..) |is_c, di| {
        if (is_c and hasGpuOnlyComputeOps(source, unit, di)) return true;
    }
    return false;
}

/// First token of a CPU declaration that names a `gpu hull` table or calls a GPU-only `@compute fn`.
pub fn cpuUseTok(tables: anytype, source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize) ?usize {
    const decls = &unit.parse.decls;
    if (decls.items(.is_compute)[decl_idx] or decls.items(.is_vertex)[decl_idx] or decls.items(.is_fragment)[decl_idx] or decls.items(.is_gpu_fn)[decl_idx]) return null;
    if (hasTables(tables)) {
        if (tableRefTok(tables, source, unit, decl_idx)) |tok| return tok;
    }

    const tags = unit.tokens.items(.tag);
    const end = decls.items(.end_tok)[decl_idx];
    for (decls.items(.body_start_tok)[decl_idx]..end) |i| {
        if (tags[i] != .ident) continue;
        const open = tu.skipComments(tags, i + 1, end);
        if (open >= end or tags[open] != .l_paren) continue;
        const callee = lexer.sliceOf(source, &unit.tokens, i);
        for (decls.items(.is_compute), decls.items(.name_id), 0..) |is_compute, name_id, di| {
            if (!is_compute or !std.mem.eql(u8, unit.pool.slice(name_id), callee)) continue;
            if ((hasTables(tables) and tableRefTok(tables, source, unit, di) != null) or hasGpuOnlyComputeOps(source, unit, di)) return i;
        }
    }
    return null;
}

/// First token of a CPU declaration that calls a `@gpu_fn` or a `@compute fn` that calls a `@gpu_fn`.
pub fn cpuGpuFnCallTok(source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize) ?usize {
    if (!hasGpuFns(unit)) return null;
    const decls = &unit.parse.decls;
    if (decls.items(.is_compute)[decl_idx] or decls.items(.is_vertex)[decl_idx] or decls.items(.is_fragment)[decl_idx] or decls.items(.is_gpu_fn)[decl_idx]) return null;
    if (gpuFnCallTok(source, unit, decl_idx)) |tok| return tok;

    const tags = unit.tokens.items(.tag);
    const end: usize = decls.items(.end_tok)[decl_idx];
    var after_dot = false;
    for (decls.items(.body_start_tok)[decl_idx]..end) |i| {
        if (tags[i] == .comment) continue;
        defer after_dot = tags[i] == .dot;
        if (after_dot or !tu.isWordTag(tags[i])) continue;
        const open = tu.skipComments(tags, i + 1, end);
        if (open >= end or tags[open] != .l_paren) continue;
        const callee = lexer.sliceOf(source, &unit.tokens, i);
        for (decls.items(.is_compute), decls.items(.name_id), 0..) |is_compute, name_id, di| {
            if (!is_compute or !std.mem.eql(u8, unit.pool.slice(name_id), callee)) continue;
            if (gpuFnCallTok(source, unit, di) != null) return i;
        }
    }
    return null;
}

/// Returns true if `@gpu_fn` declaration `target_di` is transitively called by any `@compute fn`.
pub fn isComputeReachableGpuFn(source: []const u8, unit: *const syntax.ParsedUnit, target_di: usize) bool {
    const decls = &unit.parse.decls;
    if (decls.len > 16384) return true;
    var reach: [256]u64 = .{0} ** 256;
    const setBit = struct {
        inline fn get(bits: *const [256]u64, idx: usize) bool {
            return (bits[idx >> 6] & (@as(u64, 1) << @intCast(idx & 63))) != 0;
        }
        inline fn set(bits: *[256]u64, idx: usize) void {
            bits[idx >> 6] |= (@as(u64, 1) << @intCast(idx & 63));
        }
    };
    for (decls.items(.is_compute), 0..) |is_c, di| if (is_c) setBit.set(&reach, di);
    const tags = unit.tokens.items(.tag);
    var changed = true;
    while (changed) {
        changed = false;
        for (0..decls.len) |di| {
            if (!setBit.get(&reach, di)) continue;
            const start: usize = decls.items(.body_start_tok)[di];
            const end: usize = decls.items(.end_tok)[di];
            var after_dot = false;
            for (start..end) |i| {
                if (tags[i] == .comment) continue;
                defer after_dot = tags[i] == .dot;
                if (after_dot or !tu.isWordTag(tags[i])) continue;
                const open = tu.skipComments(tags, i + 1, end);
                if (open >= end or tags[open] != .l_paren) continue;
                const callee = lexer.sliceOf(source, &unit.tokens, i);
                for (decls.items(.is_gpu_fn), decls.items(.name_id), 0..) |is_gf, nid, ndi| {
                    if (is_gf and !setBit.get(&reach, ndi) and std.mem.eql(u8, unit.pool.slice(nid), callee)) {
                        setBit.set(&reach, ndi);
                        if (ndi == target_di) return true;
                        changed = true;
                    }
                }
            }
        }
    }
    return setBit.get(&reach, target_di);
}
