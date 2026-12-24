//! Top-level orchestrator for the General-Purpose `.hull` `action`/`fn` -> WebAssembly 2.0
//! binary compiler (`compileProgramWasm`).
//! Performs function validation (duplicate/reserved/builtin collision checks), `pub`-only export
//! gating with call-graph DCE, math-helper tree shaking, and type-section interning.
//! Pure Layer 1: ZERO external deps, ZERO `slab_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const enc = @import("wasm_enc.zig");
const math_helpers = @import("wasm_math_helpers.zig");
const rng = @import("wasm_rng.zig");
const math_pow = @import("wasm_math_pow.zig");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const diag_text = @import("wasm_diag_text.zig");
const stmt = @import("wasm_compile_stmt.zig");
const bridge = @import("wasm_prog_bridge.zig");
const dts_mod = @import("wasm_prog_dts.zig");
const wgsl_structs_mod = @import("wgsl_structs.zig");
const wgsl_compute_mod = @import("wgsl_compute_fn.zig");
const wgsl_render_mod = @import("wgsl_render_fn.zig");
const compute_dispatch = @import("wasm_compute_dispatch.zig");
const hash_mod = @import("wasm_prog_hash.zig");
const prune = @import("wasm_prog_prune.zig");
const tune_mod = @import("wasm_tune.zig");
const aosoa = @import("wasm_aosoa.zig");

const lexer = syntax.lexer;

pub const CompileDiag = ctx_mod.CompileDiag;
pub const CompileOptions = prune.CompileOptions;

pub const ProgramWasmBundle = struct {
    wasm_bytes: []u8,
    bridge_js: []u8,
    dts: []u8,
    wgsl_structs: []u8,
    compute_wgsl: ?[]u8 = null,
    render_wgsl: ?[]u8 = null,
    tune_spaces: []tune_mod.ResolvedTuneSpace = &.{},
    func_count: u32,
    table_count: u32,
    total_hull_bytes: u32,
    min_pages: u32,

    pub fn deinit(self: *ProgramWasmBundle, gpa: std.mem.Allocator) void {
        gpa.free(self.wasm_bytes);
        gpa.free(self.bridge_js);
        gpa.free(self.dts);
        gpa.free(self.wgsl_structs);
        if (self.compute_wgsl) |cw| gpa.free(cw);
        if (self.render_wgsl) |rw| gpa.free(rw);
        for (self.tune_spaces) |*sp| sp.deinit(gpa);
        if (self.tune_spaces.len > 0) gpa.free(self.tune_spaces);
    }
};

const MathUsage = struct {
    uses_sin: bool = false,
    uses_cos: bool = false,
    uses_exp: bool = false,
    uses_atan2: bool = false,
    uses_pow: bool = false,
    uses_hash_u32: bool = false,
    uses_rand_f32: bool = false,
};

fn validateFunctionNames(
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    funcs: []const pir.ProgFunc,
    diag_out: ?*CompileDiag,
) ctx_mod.CompileError!void {
    for (funcs, 0..) |*f, i| {
        const err_opt: ?ctx_mod.CompileError = if (std.mem.eql(u8, f.name, "memory"))
            error.ReservedFunctionName
        else if (pir.isBuiltinName(f.name))
            error.BuiltinShadowing
        else blk: {
            for (funcs[0..i]) |*prev| {
                if (std.mem.eql(u8, prev.name, f.name)) break :blk error.DuplicateFunction;
            }
            break :blk null;
        };
        if (err_opt) |e| {
            if (diag_out) |d| ctx_mod.populateDiag(d, e, source, &unit.tokens, f.name, f.name_tok);
            return e;
        }
    }
}

/// Removes kernels that use a `gpu hull` table or call a `@gpu_fn`: they run on the GPU only and have no Wasm body.
/// Runs after `buildSlabLayout`, because their bodies decide which columns are arrays.
fn dropGpuOnlyKernels(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir_mod: *const ir.IrModule,
    funcs: *std.ArrayList(pir.ProgFunc),
    diag_out: ?*CompileDiag,
) ctx_mod.CompileError!void {
    const tables = ir_mod.tables.items;
    if (!ir.gpu_only.hasTables(tables) and !ir.gpu_only.hasGpuFns(unit)) return;
    var kept: usize = 0;
    const count = funcs.items.len;
    for (0..count) |i| {
        const f = &funcs.items[i];
        const decl_idx = std.mem.indexOfScalar(u32, unit.parse.decls.items(.name_tok), f.name_tok) orelse return error.CompileFailed;
        if (ir.gpu_only.cpuUseTok(tables, source, unit, decl_idx)) |tok| {
            if (diag_out) |d| ctx_mod.populateDiag(d, error.GpuOnlyTable, source, &unit.tokens, f.name, tok);
            // Keep each function in the list one time, so that the caller frees it one time.
            std.mem.copyForwards(pir.ProgFunc, funcs.items[kept..], funcs.items[i..count]);
            funcs.shrinkRetainingCapacity(kept + count - i);
            return error.GpuOnlyTable;
        }
        if (ir.gpu_only.cpuGpuFnCallTok(source, unit, decl_idx)) |tok| {
            if (diag_out) |d| {
                ctx_mod.populateDiag(d, error.UnsupportedWgsl, source, &unit.tokens, f.name, tok);
                d.message = "CPU code cannot call a GPU-only `@gpu_fn`";
                d.hint = "Use `@shared fn` for CPU+GPU pure math, or call `@gpu_fn` only from `@vertex`, `@fragment`, `@compute`, or another `@gpu_fn`.";
            }
            std.mem.copyForwards(pir.ProgFunc, funcs.items[kept..], funcs.items[i..count]);
            funcs.shrinkRetainingCapacity(kept + count - i);
            return error.UnsupportedWgsl;
        }
        if (f.is_compute and ir.gpu_only.isGpuOnlyKernel(tables, source, unit, decl_idx)) {
            f.deinit(gpa);
            continue;
        }
        f.wasm_func_idx = @intCast(kept);
        funcs.items[kept] = f.*;
        kept += 1;
    }
    funcs.shrinkRetainingCapacity(kept);
}

fn scanMathUsage(source: []const u8, unit: *const syntax.ParsedUnit, funcs: []const pir.ProgFunc) MathUsage {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    var u: MathUsage = .{};
    for (funcs) |*f| {
        var i: usize = f.body_start_tok + 1;
        const limit: usize = f.end_tok -| 1;
        while (i < limit) : (i += 1) {
            if (tags[i] != .ident) continue;
            const nxt = pir.skipComments(tags, i + 1, limit);
            if (nxt >= limit or tags[nxt] != .l_paren) continue;
            const w = lexer.sliceOf(source, tokens, i);
            if (std.mem.eql(u8, w, "sin")) {
                u.uses_sin = true;
            } else if (std.mem.eql(u8, w, "cos")) {
                u.uses_sin = true;
                u.uses_cos = true;
            } else if (std.mem.eql(u8, w, "exp")) {
                u.uses_exp = true;
            } else if (std.mem.eql(u8, w, "atan2")) {
                u.uses_atan2 = true;
            } else if (std.mem.eql(u8, w, "pow")) {
                u.uses_pow = true;
            } else if (std.mem.eql(u8, w, "hash_u32")) {
                u.uses_hash_u32 = true;
            } else if (std.mem.eql(u8, w, "rand_f32")) {
                u.uses_hash_u32 = true;
                u.uses_rand_f32 = true;
            }
        }
    }
    return u;
}

/// Compiles all top-level `.hull` `action` and `fn` declarations + SoA `slab` tables
/// directly to a spec-valid WebAssembly 2.0 binary module + zero-dep ESM JS bridge.
pub fn compileProgramWasm(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir_mod: *const ir.IrModule,
) !ProgramWasmBundle {
    return compileProgramWasmWithDiag(gpa, source, unit, ir_mod, null);
}

/// Same as `compileProgramWasm`, populating `diag_out` with exact function name,
/// line/col, token text, and message whenever compilation fails.
pub fn compileProgramWasmWithDiag(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir_mod: *const ir.IrModule,
    diag_out: ?*CompileDiag,
) !ProgramWasmBundle {
    return compileProgramWasmWithOptions(gpa, source, unit, ir_mod, .{}, diag_out);
}

/// Compiles `.hull` `action`/`fn` declarations + SoA tables with explicit export pruning and
/// JS bridge size options (`keep_exports`, `include_simd`, `include_layout_columns`).
pub fn compileProgramWasmWithOptions(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ir_mod: *const ir.IrModule,
    opts: CompileOptions,
    diag_out: ?*CompileDiag,
) !ProgramWasmBundle {
    try aosoa.validateTables(source, unit, ir_mod, diag_out);

    var funcs = try pir.collectFunctions(gpa, source, unit, ir_mod);
    defer {
        for (funcs.items) |*f| f.deinit(gpa);
        funcs.deinit(gpa);
    }

    try validateFunctionNames(source, unit, funcs.items, diag_out);
    // Filter out vector/matrix-signature `@shared fn`s (e.g. `Vec3`/`Mat4`) from scalar Wasm32
    // codegen; they are still emitted into `structs.wgsl` directly from `unit`.
    {
        var wi: usize = 0;
        for (funcs.items) |*f| {
            if (f.is_shared and f.has_vec_sig) {
                f.deinit(gpa);
            } else {
                f.wasm_func_idx = @intCast(wi);
                funcs.items[wi] = f.*;
                wi += 1;
            }
        }
        funcs.shrinkRetainingCapacity(wi);
    }
    try prune.pruneDeadFunctions(gpa, source, unit, &funcs);

    var layout = try pir.buildSlabLayout(gpa, source, unit, ir_mod, funcs.items);
    defer layout.deinit(gpa);

    try dropGpuOnlyKernels(gpa, source, unit, ir_mod, &funcs, diag_out);

    const state_helpers = try prune.resolveExports(gpa, source, unit, &layout, &funcs, opts.keep_exports, opts.tune_enabled, diag_out);

    const math_usage = scanMathUsage(source, unit, funcs.items);
    var helper_ids: ctx_mod.MathHelperIndices = .{};
    var next_helper_idx: u32 = @intCast(funcs.items.len);
    if (math_usage.uses_sin) {
        helper_ids.sin = next_helper_idx;
        next_helper_idx += 1;
    }
    if (math_usage.uses_cos) {
        helper_ids.cos = next_helper_idx;
        next_helper_idx += 1;
    }
    if (math_usage.uses_exp) {
        helper_ids.exp = next_helper_idx;
        next_helper_idx += 1;
    }
    if (math_usage.uses_atan2) {
        helper_ids.atan2 = next_helper_idx;
        next_helper_idx += 1;
    }
    if (math_usage.uses_pow) {
        helper_ids.pow = next_helper_idx;
        next_helper_idx += 1;
    }
    if (math_usage.uses_hash_u32) {
        helper_ids.hash_u32 = next_helper_idx;
        next_helper_idx += 1;
    }
    if (math_usage.uses_rand_f32) {
        helper_ids.rand_f32 = next_helper_idx;
        next_helper_idx += 1;
    }

    var mod = enc.ModuleBuilder.init(gpa);
    defer mod.deinit();

    // Shared / caller-overridable linear memory imported as `env.memory` and re-exported as `memory`
    try mod.importMemory("env", "memory", layout.min_pages, null);
    try mod.addExport("memory", .memory, 0);

    var param_types: std.ArrayList(enc.ValType) = .empty;
    defer param_types.deinit(gpa);

    var tune_spaces_list: std.ArrayList(tune_mod.ResolvedTuneSpace) = .empty;
    errdefer {
        for (tune_spaces_list.items) |*sp| sp.deinit(gpa);
        tune_spaces_list.deinit(gpa);
    }
    var next_tune_global: u32 = 0;
    if (opts.tune_enabled) {
        for (funcs.items) |*f| {
            if (tune_mod.isCpuTunableFunc(f)) {
                f.tune_global_base = next_tune_global;
                next_tune_global += 2;
            }
        }
    }

    for (funcs.items) |*f| {
        param_types.clearRetainingCapacity();
        for (f.params.items) |p| {
            if (p.table_idx == null) {
                const vt = p.scalar_type.toWasm() orelse {
                    if (diag_out) |d| ctx_mod.populateDiag(d, error.TypeMismatch, source, &unit.tokens, f.name, f.name_tok);
                    return error.TypeMismatch;
                };
                try param_types.append(gpa, vt);
            }
        }
        const ret_arr: [1]enc.ValType = .{f.ret_type.toWasm() orelse .i32};
        const results: []const enc.ValType = if (f.ret_type == .void_t) &.{} else &ret_arr;
        const type_idx = try mod.addType(.{ .params = param_types.items, .results = results });

        var fc = try ctx_mod.FuncCompiler.init(gpa, source, unit, ir_mod, &layout, funcs.items, f, helper_ids);
        defer fc.deinit();

        const body = stmt.compileFuncBody(&fc) catch |err| {
            if (diag_out) |d| ctx_mod.populateDiag(d, err, source, &unit.tokens, f.name, fc.err_tok orelse fc.pos);
            return err;
        };
        var body_owned = true;
        errdefer if (body_owned) gpa.free(body);
        if (f.tune_global_base) |gbase| {
            if (fc.tune_state.loops_tuned == 0) {
                if (diag_out) |d| {
                    ctx_mod.populateDiag(d, error.TuneIneligible, source, &unit.tokens, f.name, f.name_tok);
                    diag_text.applyTuneStrideMismatch(d, fc.tune_state.stride_mismatch_a, fc.tune_state.stride_mismatch_b);
                }
                return error.TuneIneligible;
            }
            var sp = try tune_mod.resolveSpace(gpa, f.name, f.tune_spec, fc.tune_state.max_cap, gbase, gbase + 1);
            errdefer sp.deinit(gpa);
            try tune_spaces_list.append(gpa, sp);
        }
        body_owned = false;
        const fn_idx = try mod.addFunction(type_idx, body);
        std.debug.assert(fn_idx == f.wasm_func_idx);
        if (f.is_exported) {
            try mod.addExport(f.name, .func, fn_idx);
        }
    }

    // Tree-shaken pure deterministic internal math helpers (ZERO JS Math imports!)
    if (math_usage.uses_sin or math_usage.uses_cos or math_usage.uses_exp) {
        const t_f32_f32 = try mod.addType(.{ .params = &.{.f32}, .results = &.{.f32} });
        if (math_usage.uses_sin) {
            const sin_body = try math_helpers.emitDetSinBody(gpa);
            const actual_sin = try mod.addFunction(t_f32_f32, sin_body);
            std.debug.assert(actual_sin == helper_ids.sin.?);
        }
        if (math_usage.uses_cos) {
            const cos_body = try math_helpers.emitDetCosBody(gpa, helper_ids.sin.?);
            const actual_cos = try mod.addFunction(t_f32_f32, cos_body);
            std.debug.assert(actual_cos == helper_ids.cos.?);
        }
        if (math_usage.uses_exp) {
            const exp_body = try math_helpers.emitDetExpBody(gpa);
            const actual_exp = try mod.addFunction(t_f32_f32, exp_body);
            std.debug.assert(actual_exp == helper_ids.exp.?);
        }
    }
    if (math_usage.uses_atan2 or math_usage.uses_pow) {
        const t_f32_f32_f32 = try mod.addType(.{ .params = &.{ .f32, .f32 }, .results = &.{.f32} });
        if (math_usage.uses_atan2) {
            const atan2_body = try math_helpers.emitDetAtan2Body(gpa);
            const actual_atan2 = try mod.addFunction(t_f32_f32_f32, atan2_body);
            std.debug.assert(actual_atan2 == helper_ids.atan2.?);
        }
        if (math_usage.uses_pow) {
            const pow_body = try math_pow.emitDetPowBody(gpa);
            const actual_pow = try mod.addFunction(t_f32_f32_f32, pow_body);
            std.debug.assert(actual_pow == helper_ids.pow.?);
        }
    }

    if (helper_ids.hash_u32) |want| {
        const t_u32_u32 = try mod.addType(.{ .params = &.{.i32}, .results = &.{.i32} });
        const got = try mod.addFunction(t_u32_u32, try rng.emitHashBody(gpa));
        std.debug.assert(got == want);
    }
    if (helper_ids.rand_f32) |want| {
        const t_u32_f32 = try mod.addType(.{ .params = &.{.i32}, .results = &.{.f32} });
        const got = try mod.addFunction(t_u32_f32, try rng.emitRandBody(gpa, helper_ids.hash_u32.?));
        std.debug.assert(got == want);
    }

    try compute_dispatch.emitComputeDispatchWrappers(gpa, &mod, &layout, funcs.items);
    try hash_mod.emitStateHelpersFiltered(gpa, &mod, &layout, state_helpers.emit_slab_hash, state_helpers.emit_reset_authoritative);
    try tune_mod.emitTuneAccessors(gpa, &mod, tune_spaces_list.items);

    const wasm_bytes = try mod.finish();
    errdefer gpa.free(wasm_bytes);

    const bridge_js = try bridge.emitProgramBridgeJsWithOptions(gpa, wasm_bytes, &layout, funcs.items, .{
        .include_simd = opts.include_simd,
        .include_layout_columns = opts.include_layout_columns,
        .use_explicit_dispatch = true,
        .state_helpers = state_helpers,
        .tune_spaces = tune_spaces_list.items,
    });
    errdefer gpa.free(bridge_js);

    const dts = try dts_mod.emitProgramDtsWithOptions(gpa, &layout, funcs.items, .{
        .include_simd = opts.include_simd,
        .include_layout_columns = opts.include_layout_columns,
        .use_explicit_dispatch = true,
        .state_helpers = state_helpers,
    });
    errdefer gpa.free(dts);

    const wgsl_structs = try wgsl_structs_mod.emitWgslStructsWithShared(gpa, &layout, source, unit, diag_out);
    errdefer gpa.free(wgsl_structs);

    const compute_wgsl = try wgsl_compute_mod.emitComputeWgsl(gpa, &layout, source, unit, .{ .tune_enabled = opts.tune_enabled }, diag_out);
    errdefer if (compute_wgsl) |cw| gpa.free(cw);

    const render_wgsl = try wgsl_render_mod.emitRenderWgsl(gpa, &layout, source, unit, diag_out);
    errdefer if (render_wgsl) |rw| gpa.free(rw);

    const owned_tune_spaces: []tune_mod.ResolvedTuneSpace = if (tune_spaces_list.items.len > 0)
        try tune_spaces_list.toOwnedSlice(gpa)
    else blk: {
        tune_spaces_list.deinit(gpa);
        break :blk &.{};
    };

    return .{
        .wasm_bytes = wasm_bytes,
        .bridge_js = bridge_js,
        .dts = dts,
        .wgsl_structs = wgsl_structs,
        .compute_wgsl = compute_wgsl,
        .render_wgsl = render_wgsl,
        .tune_spaces = owned_tune_spaces,
        .func_count = @intCast(funcs.items.len),
        .table_count = @intCast(layout.tables.items.len),
        .total_hull_bytes = layout.total_bytes,
        .min_pages = layout.min_pages,
    };
}
