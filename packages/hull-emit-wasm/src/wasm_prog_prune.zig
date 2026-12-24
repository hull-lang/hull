//! Compile-time export pruning and bundle-size options for `.hull` -> WebAssembly 2.0.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const hash_mod = @import("wasm_prog_hash.zig");
const tune_mod = @import("wasm_tune.zig");

const lexer = syntax.lexer;

pub const CompileOptions = struct {
    /// When non-null, ONLY these export names (and their transitive callees) are retained
    /// and exported. Supports exported user actions/functions, `<compute_fn>_dispatch`,
    /// `hull_slab_hash`, and `hull_reset_authoritative`. Fails closed with
    /// `error.UnknownKeepExport` if any requested name is not an export of the module.
    keep_exports: ?[]const []const u8 = null,
    /// When false, omits embedded `SIMD_WASM_BYTES` payload and `_getSimdModule()` from `program.js`.
    include_simd: bool = true,
    /// When false, omits `HULL_LAYOUT.tables[T].columns` reflection metadata from `program.js`
    /// while preserving table offsets, capacities, `layoutHash`, `buildHash`, and runtime views.
    include_layout_columns: bool = true,
    /// When false (e.g. `.config.hull` `tune { enabled: false }` or untuned reference builds),
    /// skips `@tune` runtime global/dispatch emission and emits empty `HULL_TUNE_SPACES`.
    tune_enabled: bool = true,
};

pub const StateHelperFlags = struct {
    emit_slab_hash: bool = false,
    emit_reset_authoritative: bool = false,
};

fn sliceContains(haystack: []const []const u8, needle: []const u8) bool {
    for (haystack) |item| {
        if (std.mem.eql(u8, item, needle)) return true;
    }
    return false;
}

fn sliceContainsDispatch(haystack: []const []const u8, base_name: []const u8) bool {
    const suffix = "_dispatch";
    for (haystack) |item| {
        if (item.len == base_name.len + suffix.len and
            std.mem.startsWith(u8, item, base_name) and
            std.mem.endsWith(u8, item, suffix))
        {
            return true;
        }
    }
    return false;
}

fn markReachable(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    funcs: []const pir.ProgFunc,
    reachable: []bool,
    queue: *std.ArrayList(usize),
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    var head: usize = 0;
    while (head < queue.items.len) : (head += 1) {
        const f = &funcs[queue.items[head]];
        var ti: usize = f.body_start_tok + 1;
        const limit: usize = f.end_tok -| 1;
        while (ti < limit) : (ti += 1) {
            if (tags[ti] != .ident) continue;
            const nxt = pir.skipComments(tags, ti + 1, limit);
            if (nxt >= limit or tags[nxt] != .l_paren) continue;
            const callee_name = lexer.sliceOf(source, tokens, ti);
            for (funcs, 0..) |*cand, ci| {
                if (!reachable[ci] and std.mem.eql(u8, cand.name, callee_name)) {
                    reachable[ci] = true;
                    try queue.append(gpa, ci);
                }
            }
        }
    }
}

fn compactMarked(
    gpa: std.mem.Allocator,
    funcs: *std.ArrayList(pir.ProgFunc),
    reachable: []const bool,
) void {
    var write_i: usize = 0;
    for (funcs.items, 0..) |*f, idx| {
        if (reachable[idx]) {
            f.wasm_func_idx = @intCast(write_i);
            funcs.items[write_i] = f.*;
            write_i += 1;
        } else {
            f.deinit(gpa);
        }
    }
    funcs.shrinkRetainingCapacity(write_i);
}

fn compactReachable(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    funcs: *std.ArrayList(pir.ProgFunc),
    reachable: []bool,
    queue: *std.ArrayList(usize),
) !void {
    try markReachable(gpa, source, unit, funcs.items, reachable, queue);
    compactMarked(gpa, funcs, reachable);
}

/// Applies `pub`-only exports (when at least one function is marked `pub`) and prunes
/// unreachable private functions via call-graph BFS. Reassigns contiguous `wasm_func_idx`.
pub fn pruneDeadFunctions(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    funcs: *std.ArrayList(pir.ProgFunc),
) !void {
    var has_pub = false;
    for (funcs.items) |*f| {
        if (f.is_pub) {
            has_pub = true;
            break;
        }
    }

    const n = funcs.items.len;
    if (n == 0) return;
    if (!has_pub) {
        for (funcs.items, 0..) |*f, idx| {
            f.is_exported = true;
            f.wasm_func_idx = @intCast(idx);
        }
        return;
    }

    const reachable = try gpa.alloc(bool, n);
    defer gpa.free(reachable);
    @memset(reachable, false);

    var queue: std.ArrayList(usize) = .empty;
    defer queue.deinit(gpa);

    for (funcs.items, 0..) |*f, idx| {
        const export_fn = f.is_pub or f.is_compute;
        f.is_exported = export_fn;
        if (export_fn) {
            reachable[idx] = true;
            try queue.append(gpa, idx);
        }
    }

    try compactReachable(gpa, source, unit, funcs, reachable, &queue);
}

/// Resolves which exports and auto-generated state helpers survive when `opts.keep_exports`
/// is applied AFTER `buildSlabLayout` and `dropGpuOnlyKernels` (guaranteeing bit-exact
/// `SlabLayout` and `layoutHash` parity regardless of `--keep`).
pub fn resolveExports(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    layout: *const pir.SlabLayout,
    funcs: *std.ArrayList(pir.ProgFunc),
    keep_exports: ?[]const []const u8,
    tune_enabled: bool,
    diag_out: ?*ctx_mod.CompileDiag,
) ctx_mod.CompileError!StateHelperFlags {
    const has_helpers = hash_mod.hasStateHelpers(layout);
    const can_slab_hash = has_helpers and !hash_mod.hasUserFunc(funcs.items, "hull_slab_hash");
    const can_reset_auth = has_helpers and !hash_mod.hasUserFunc(funcs.items, "hull_reset_authoritative");

    const keep = keep_exports orelse {
        for (funcs.items) |*f| {
            f.export_dispatch = pir.hasBatchDispatch(f, funcs.items);
        }
        return .{
            .emit_slab_hash = can_slab_hash,
            .emit_reset_authoritative = can_reset_auth,
        };
    };

    const n = funcs.items.len;
    const reachable: []bool = if (n > 0) try gpa.alloc(bool, n) else &.{};
    defer if (n > 0) gpa.free(reachable);
    if (n > 0) {
        @memset(reachable, false);
        var queue: std.ArrayList(usize) = .empty;
        defer queue.deinit(gpa);
        for (funcs.items, 0..) |*f, idx| {
            const keep_fn = f.is_exported and sliceContains(keep, f.name);
            const keep_disp = pir.hasBatchDispatch(f, funcs.items) and sliceContainsDispatch(keep, f.name);
            if (keep_fn or keep_disp) {
                reachable[idx] = true;
                try queue.append(gpa, idx);
            }
        }
        try markReachable(gpa, source, unit, funcs.items, reachable, &queue);
    }

    // Validate every requested export name before mutating `funcs`.
    // `@tune` accessors are only valid when their target function is kept (directly or transitively).
    for (keep) |req| {
        if (can_slab_hash and std.mem.eql(u8, req, "hull_slab_hash")) continue;
        if (can_reset_auth and std.mem.eql(u8, req, "hull_reset_authoritative")) continue;
        var matched = false;
        var orphaned_tune = false;
        for (funcs.items, 0..) |*f, idx| {
            if (f.is_exported and std.mem.eql(u8, f.name, req)) {
                matched = true;
                break;
            }
            if (pir.hasBatchDispatch(f, funcs.items)) {
                const suffix = "_dispatch";
                if (req.len == f.name.len + suffix.len and
                    std.mem.startsWith(u8, req, f.name) and
                    std.mem.endsWith(u8, req, suffix))
                {
                    matched = true;
                    break;
                }
            }
            if (tune_enabled and tune_mod.isCpuTunableFunc(f) and tune_mod.isTuneExportFor(req, f.name)) {
                if (reachable[idx]) {
                    matched = true;
                    break;
                }
                orphaned_tune = true;
            }
        }
        if (!matched) {
            if (diag_out) |d| {
                ctx_mod.populateDiag(d, error.UnknownKeepExport, source, &unit.tokens, req, 0);
                d.token_text = req;
                if (orphaned_tune) {
                    d.message = "`@tune` accessor export in `--keep` requires its target `@tune` function to be kept";
                    d.hint = "Include the target `@tune` function (or a caller of it) in `--keep=`, or omit the `__hull_*_tune_*` accessor.";
                }
            }
            return error.UnknownKeepExport;
        }
    }

    if (n > 0) {
        for (funcs.items) |*f| {
            const keep_fn = f.is_exported and sliceContains(keep, f.name);
            const keep_disp = pir.hasBatchDispatch(f, funcs.items) and sliceContainsDispatch(keep, f.name);
            f.is_exported = keep_fn;
            f.export_dispatch = keep_disp;
        }
        compactMarked(gpa, funcs, reachable);
    }

    return .{
        .emit_slab_hash = can_slab_hash and sliceContains(keep, "hull_slab_hash"),
        .emit_reset_authoritative = can_reset_auth and sliceContains(keep, "hull_reset_authoritative"),
    };
}
