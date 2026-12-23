//! GPU `@tune` WGSL specialization emitter for `@compute fn` kernels:
//!   - Emits `const _hull_items_<name>: u32 = <defaultItems>u;` and `// @hull-tune-meta {...}` JSON.
//!   - Emits coarsened `<name>` (with early `return` lowered cleanly so remaining items still execute)
//!     and, when `4` is in `vecs`, a 4-wide companion `<name>_vec4` with a single-body hoisted-bound
//!     lane loop (`let _hull_lanes = min(4u, _len - _hull_base)`) guaranteeing bit-exact IEEE/Metal
//!     parity with `<name>` across all `(workgroup, items, vec)` configurations and `_len % 4 != 0` tails.
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const shared_fn = @import("wgsl_shared_fn.zig");
const low_mod = @import("wgsl_lower.zig");
const stmt_mod = @import("wgsl_stmt.zig");
const val = @import("wgsl_value.zig");
const chk = @import("wgsl_tune_check.zig");

const compute_sig = ir.compute_sig;
const lexer = syntax.lexer;
const CompileDiag = ctx_mod.CompileDiag;
const CompileError = low_mod.CompileError;
const TableAlias = low_mod.TableAlias;

const ReturnKind = enum { none, top_level, in_nested_loop };

fn classifyReturns(source: []const u8, unit: *const syntax.ParsedUnit, decl_idx: usize) ReturnKind {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const start: usize = @as(usize, unit.parse.decls.items(.body_start_tok)[decl_idx]) + 1;
    const limit: usize = @as(usize, unit.parse.decls.items(.end_tok)[decl_idx]) -| 1;

    var loop_stack: [64]bool = @splat(false);
    var sp: usize = 0;
    var loop_depth: usize = 0;
    var pending_loop = false;
    var saw_top_level = false;

    for (start..limit) |i| {
        const tag = tags[i];
        if (tag == .kw_for or (tag == .ident and std.mem.eql(u8, lexer.sliceOf(source, tokens, i), "while"))) {
            pending_loop = true;
        } else if (tag == .l_brace) {
            if (sp < loop_stack.len) {
                loop_stack[sp] = pending_loop;
                sp += 1;
            }
            if (pending_loop) loop_depth += 1;
            pending_loop = false;
        } else if (tag == .r_brace) {
            if (sp > 0) {
                sp -= 1;
                if (loop_stack[sp]) loop_depth -|= 1;
            }
        } else if (tag == .kw_return) {
            if (loop_depth > 0) return .in_nested_loop;
            saw_top_level = true;
        }
    }
    return if (saw_top_level) .top_level else .none;
}

fn writeTuneMetaComment(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    sp: *const chk.ResolvedGpuTune,
) CompileError!void {
    try out.print(gpa, "// @hull-tune-meta {{\"entryPoint\":\"{s}\"", .{sp.name});
    if (sp.has_vec4) {
        try out.print(gpa, ",\"vec4EntryPoint\":\"{s}_vec4\"", .{sp.name});
    }
    try out.appendSlice(gpa, ",\"workgroups\":[");
    for (sp.wgSlice(), 0..) |w, i| {
        if (i > 0) try out.append(gpa, ',');
        try out.print(gpa, "{d}", .{w});
    }
    try out.appendSlice(gpa, "],\"items\":[");
    for (sp.itemSlice(), 0..) |it, i| {
        if (i > 0) try out.append(gpa, ',');
        try out.print(gpa, "{d}", .{it});
    }
    try out.appendSlice(gpa, "],\"vecs\":[");
    for (sp.vecSlice(), 0..) |v, i| {
        if (i > 0) try out.append(gpa, ',');
        try out.print(gpa, "{d}", .{v});
    }
    try out.print(
        gpa,
        "],\"defaultWorkgroup\":{d},\"defaultItems\":{d},\"defaultVec\":{d},\"wgMarker\":\"@workgroup_size({d}) /* @hull-tune:{s} */\",\"itemsMarker\":\"const _hull_items_{s}: u32 = {d}u;\",\"bitExact\":true}}\n",
        .{ sp.default_wg, sp.default_items, sp.default_vec, sp.default_wg, sp.name, sp.name, sp.default_items },
    );
}

fn emitLoweredBody(
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    decl_idx: usize,
    all_sigs: []const low_mod.FnSig,
    gid_param: compute_sig.Param,
    aliases: []const TableAlias,
    depth: usize,
    ret_mode: low_mod.ReturnMode,
    diag_out: ?*CompileDiag,
    fn_name: []const u8,
) CompileError!void {
    var low = shared_fn.lowererFor(gpa, arena, out, source, unit, decl_idx, all_sigs);
    low.stage = .compute;
    low.tables = aliases;
    low.unroll_loops = true;
    low.return_mode = ret_mode;
    low.declareLocal(gid_param.name_tok, val.Ty.fromHull(low.sliceAt(gid_param.type_tok)).?, false) catch |err|
        return low.report(diag_out, err, fn_name);
    _ = stmt_mod.emitBodyAt(&low, depth) catch |err| return low.report(diag_out, err, fn_name);
}

fn writeGidBinding(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    indent: []const u8,
    gid_name: []const u8,
    is_u32: bool,
    expr_fmt: []const u8,
) CompileError!void {
    if (is_u32) {
        try out.print(gpa, "{s}let {s}: u32 = {s};\n", .{ indent, gid_name, expr_fmt });
    } else {
        try out.print(gpa, "{s}let {s}: i32 = i32({s});\n", .{ indent, gid_name, expr_fmt });
    }
}

fn writeBodyCall(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    indent: []const u8,
    fn_name: []const u8,
    is_u32: bool,
    expr_fmt: []const u8,
) CompileError!void {
    if (is_u32) {
        try out.print(gpa, "{s}_hull_body_{s}({s});\n", .{ indent, fn_name, expr_fmt });
    } else {
        try out.print(gpa, "{s}_hull_body_{s}(i32({s}));\n", .{ indent, fn_name, expr_fmt });
    }
}

/// Validates and emits a GPU `@tune` `@compute fn` kernel (plus `<name>_vec4` when eligible).
pub fn emitTunedKernel(
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    layout: *const pir.SlabLayout,
    all_sigs: []const low_mod.FnSig,
    decl_idx: usize,
    gids: compute_sig.GidParams,
    aliases: []const TableAlias,
    diag_out: ?*CompileDiag,
) CompileError!void {
    const fn_name = unit.pool.slice(unit.parse.decls.items(.name_id)[decl_idx]);
    var probe = shared_fn.lowererFor(gpa, arena, out, source, unit, decl_idx, all_sigs);
    probe.stage = .compute;
    probe.tables = aliases;
    const sp = chk.resolveGpuTune(&probe, layout, unit, decl_idx, gids, aliases) catch |err|
        return probe.report(diag_out, err, fn_name);

    const gid_param = gids.axes[0];
    const gid_name = lexer.sliceOf(source, &unit.tokens, gid_param.name_tok);
    const gid_is_u32 = std.mem.eql(u8, lexer.sliceOf(source, &unit.tokens, gid_param.type_tok), "u32");
    const guard_bind = try std.fmt.allocPrint(arena, "{s}{s}", .{ ir.wgsl_names.TABLE_BINDING_PREFIX, sp.guard_table.name });
    const ret_kind = classifyReturns(source, unit, decl_idx);
    const loop_ret_mode: low_mod.ReturnMode = if (ret_kind == .top_level) .continue_loop else .normal;

    try out.print(gpa, "\nconst _hull_items_{s}: u32 = {d}u;\n", .{ sp.name, sp.default_items });
    if (ret_kind == .in_nested_loop) {
        try out.print(gpa, "fn _hull_body_{s}({s}: {s}) {{\n", .{ sp.name, gid_name, if (gid_is_u32) "u32" else "i32" });
        try emitLoweredBody(gpa, arena, out, source, unit, decl_idx, all_sigs, gid_param, aliases, 1, .normal, diag_out, fn_name);
        try out.appendSlice(gpa, "}\n");
    }

    try writeTuneMetaComment(gpa, out, &sp);
    try out.print(
        gpa,
        "@compute @workgroup_size({d}) /* @hull-tune:{s} */\nfn {s}(@builtin(global_invocation_id) _hull_gid: vec3<u32>) {{\n",
        .{ sp.default_wg, sp.name, sp.name },
    );
    try out.print(
        gpa,
        "  for (var _hull_k: u32 = 0u; _hull_k < _hull_items_{s}; _hull_k = _hull_k + 1u) {{\n",
        .{sp.name},
    );
    try out.print(gpa, "    let _hull_idx: u32 = _hull_gid.x * _hull_items_{s} + _hull_k;\n", .{sp.name});
    try out.print(gpa, "    if (_hull_idx >= {s}._len) {{ break; }}\n", .{guard_bind});
    if (ret_kind == .in_nested_loop) {
        try writeBodyCall(gpa, out, "    ", sp.name, gid_is_u32, "_hull_idx");
    } else {
        try writeGidBinding(gpa, out, "    ", gid_name, gid_is_u32, "_hull_idx");
        try emitLoweredBody(gpa, arena, out, source, unit, decl_idx, all_sigs, gid_param, aliases, 2, loop_ret_mode, diag_out, fn_name);
    }
    try out.appendSlice(gpa, "  }\n}\n");

    if (!sp.has_vec4) return;

    try out.print(
        gpa,
        "\n@compute @workgroup_size({d}) /* @hull-tune:{s} */\nfn {s}_vec4(@builtin(global_invocation_id) _hull_gid: vec3<u32>) {{\n",
        .{ sp.default_wg, sp.name, sp.name },
    );
    try out.print(
        gpa,
        "  for (var _hull_k: u32 = 0u; _hull_k < _hull_items_{s}; _hull_k = _hull_k + 1u) {{\n",
        .{sp.name},
    );
    try out.print(gpa, "    let _hull_base: u32 = (_hull_gid.x * _hull_items_{s} + _hull_k) * 4u;\n", .{sp.name});
    try out.print(gpa, "    if (_hull_base >= {s}._len) {{ break; }}\n", .{guard_bind});
    try out.print(gpa, "    let _hull_lanes: u32 = min(4u, {s}._len - _hull_base);\n", .{guard_bind});
    try out.appendSlice(gpa, "    for (var _hull_lane: u32 = 0u; _hull_lane < _hull_lanes; _hull_lane = _hull_lane + 1u) {\n");
    try out.appendSlice(gpa, "      let _hull_idx: u32 = _hull_base + _hull_lane;\n");
    if (ret_kind == .in_nested_loop) {
        try writeBodyCall(gpa, out, "      ", sp.name, gid_is_u32, "_hull_idx");
    } else {
        try writeGidBinding(gpa, out, "      ", gid_name, gid_is_u32, "_hull_idx");
        try emitLoweredBody(gpa, arena, out, source, unit, decl_idx, all_sigs, gid_param, aliases, 3, loop_ret_mode, diag_out, fn_name);
    }
    try out.appendSlice(gpa, "    }\n  }\n}\n");
}
