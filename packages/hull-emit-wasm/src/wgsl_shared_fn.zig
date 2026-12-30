//! `@shared fn` -> WGSL emitter. Appends each function to `structs.wgsl` in callee-first order.
//! Every construct either lowers exactly or fails with a source span (see `wgsl_lower.zig`).
//! Pure Layer 1: ZERO external deps, ZERO `hull_sys`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("hull_ir");
const pir = @import("wasm_prog_ir.zig");
const ctx_mod = @import("wasm_compile_ctx.zig");
const val = @import("wgsl_value.zig");
const low_mod = @import("wgsl_lower.zig");
const call_mod = @import("wgsl_call.zig");
const rng = @import("wasm_rng.zig");
const math_ext = @import("wasm_math_ext.zig");
const stmt_mod = @import("wgsl_stmt.zig");

const lexer = syntax.lexer;
const CompileDiag = ctx_mod.CompileDiag;
const CompileError = low_mod.CompileError;
pub const FnSig = low_mod.FnSig;
const Lowerer = low_mod.Lowerer;
const Ty = val.Ty;

pub fn hasSharedFunctions(unit: *const syntax.ParsedUnit) bool {
    return std.mem.indexOfScalar(bool, unit.parse.decls.items(.is_shared), true) != null;
}

/// Appends the `hash_u32` / `rand_f32` / `f32_to_f16` / `f16_to_f32` helpers called in GPU code.
pub fn appendRngHelpers(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    unit: *const syntax.ParsedUnit,
) std.mem.Allocator.Error!void {
    const uses_rand = ir.compute_sig.isCalledInGpuCode(source, unit, "rand_f32");
    if (uses_rand or ir.compute_sig.isCalledInGpuCode(source, unit, "hash_u32")) {
        try out.appendSlice(gpa, rng.WGSL_HASH_U32);
        if (uses_rand) try out.appendSlice(gpa, rng.WGSL_RAND_F32);
    }
    if (ir.compute_sig.isCalledInGpuCode(source, unit, "f32_to_f16")) {
        try out.appendSlice(gpa, math_ext.WGSL_F32_TO_F16);
    }
    if (ir.compute_sig.isCalledInGpuCode(source, unit, "f16_to_f32")) {
        try out.appendSlice(gpa, math_ext.WGSL_F16_TO_F32);
    }
}

/// Creates a lowerer that is positioned on the body of declaration `decl_idx`.
pub fn lowererFor(
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    decl_idx: usize,
    fns: []const FnSig,
) Lowerer {
    const decls = &unit.parse.decls;
    return .{
        .gpa = gpa,
        .arena = arena,
        .source = source,
        .tokens = &unit.tokens,
        .tags = unit.tokens.items(.tag),
        .starts = unit.tokens.items(.start),
        .out = out,
        .pos = @as(usize, decls.items(.body_start_tok)[decl_idx]) + 1,
        .limit = @as(usize, decls.items(.end_tok)[decl_idx]) -| 1,
        .fns = fns,
    };
}

/// Signatures of all `@shared fn` declarations in source order. The result lives in `arena`.
pub fn collectSigs(
    arena: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    diag_out: ?*CompileDiag,
) CompileError![]FnSig {
    var sigs: std.ArrayList(FnSig) = .empty;
    var unused_out: std.ArrayList(u8) = .empty;
    for (unit.parse.decls.items(.is_shared), 0..) |is_shared, di| {
        if (!is_shared) continue;
        var low = lowererFor(arena, arena, &unused_out, source, unit, di, sigs.items);
        const sig = parseSig(&low, unit, di) catch |err| return low.report(diag_out, err, declName(unit, di));
        try sigs.append(arena, sig);
    }
    return sigs.items;
}

fn declName(unit: *const syntax.ParsedUnit, decl_idx: usize) []const u8 {
    return unit.pool.slice(unit.parse.decls.items(.name_id)[decl_idx]);
}

/// Checks a function name against WGSL names, generated struct names, and functions in `low.fns`.
pub fn checkFnName(low: *Lowerer, unit: *const syntax.ParsedUnit, name_tok: usize) CompileError!void {
    try low.checkName(name_tok);
    const name = low.sliceAt(name_tok);
    if (low.findFn(name) != null) return low.fail(name_tok, error.DuplicateFunction, "another `@shared fn` has this name");
    if (call_mod.isGeneratedCallee(name)) {
        return low.unsupported(name_tok, "function name hides a WGSL builtin that emitted code calls", "Rename the function.");
    }
    if (std.mem.eql(u8, name, "SlabAabb")) return low.unsupported(name_tok, "function name matches a generated struct", "Rename the function.");
    for (unit.parse.decls.items(.is_varying), 0..) |is_var, di| {
        if (is_var and std.mem.eql(u8, declName(unit, di), name)) {
            return low.fail(name_tok, error.DuplicateFunction, "function name collides with a `@varying struct`");
        }
    }
    const suffix = if (std.mem.endsWith(u8, name, "Slab")) "Slab" else if (std.mem.endsWith(u8, name, "SlabRead")) "SlabRead" else if (std.mem.endsWith(u8, name, "Uniform")) "Uniform" else return;
    const table_name = name[0 .. name.len - suffix.len];
    for (unit.parse.decls.items(.kind), 0..) |kind, di| {
        if (kind == .hull and std.mem.eql(u8, declName(unit, di), table_name)) {
            return low.unsupported(name_tok, "function name matches a generated struct", "Rename the function.");
        }
    }
}

fn parseSig(low: *Lowerer, unit: *const syntax.ParsedUnit, decl_idx: usize) CompileError!FnSig {
    const name_tok: usize = unit.parse.decls.items(.name_tok)[decl_idx];
    try checkFnName(low, unit, name_tok);

    const type_hint = "Use f32, i32, u32, bool, Vec2, Vec3, Vec4, Quat, or Mat4.";
    var params: std.ArrayList(low_mod.FnParam) = .empty;
    var it = ir.compute_sig.params(unit, decl_idx);
    while (it.next()) |p| {
        if (p.is_mut) return low.unsupported(p.name_tok, "`@shared fn` parameter is `mut`", "Copy the parameter into a `let mut` local.");
        const ty = Ty.fromHull(low.sliceAt(p.type_tok)) orelse
            return low.unsupported(p.type_tok, "parameter type does not exist in WGSL", type_hint);
        try params.append(low.arena, .{ .ty = ty });
    }

    const body_start: usize = unit.parse.decls.items(.body_start_tok)[decl_idx];
    const ret = if (returnTypeTok(low.tags, name_tok, body_start)) |tok| blk: {
        const name = low.sliceAt(tok);
        if (std.mem.eql(u8, name, "unit") or std.mem.eql(u8, name, "void")) break :blk Ty.void_t;
        break :blk Ty.fromHull(name) orelse return low.unsupported(tok, "return type does not exist in WGSL", type_hint);
    } else Ty.void_t;
    return .{ .name = low.sliceAt(name_tok), .params = params.items, .ret = ret };
}

/// First token of the `-> Type` clause between `start` and the body.
pub fn returnTypeTok(tags: []const lexer.Tag, start: usize, body_start: usize) ?usize {
    const arrow = std.mem.indexOfScalarPos(lexer.Tag, tags[0..body_start], start, .arrow) orelse return null;
    const tok = pir.skipComments(tags, arrow + 1, body_start);
    return if (tok < body_start) tok else null;
}

/// Appends WGSL definitions for all `@shared fn` declarations in callee-first order.
/// Returns their signatures in source order. The result lives in `arena`.
pub fn appendSharedFnsWgsl(
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    ext_flags: ?*low_mod.ExtFlags,
    diag_out: ?*CompileDiag,
) CompileError![]const FnSig {
    const sigs = try collectSigs(arena, source, unit, diag_out);
    const decl_idxs = try arena.alloc(usize, sigs.len);
    var count: usize = 0;
    for (unit.parse.decls.items(.is_shared), 0..) |is_shared, di| if (is_shared) {
        decl_idxs[count] = di;
        count += 1;
    };

    var order: CalleeOrder = .{ .arena = arena, .source = source, .unit = unit, .sigs = sigs, .decl_idxs = decl_idxs, .state = try arena.alloc(CalleeOrder.State, sigs.len) };
    @memset(order.state, .unvisited);
    for (0..sigs.len) |i| try order.visit(i, diag_out);

    for (order.sorted.items) |i| {
        const start = out.items.len;
        var low = lowererFor(gpa, arena, out, source, unit, decl_idxs[i], sigs);
        if (sigs[i].ret.isHalf()) low.uses_f16 = true;
        emitFn(&low, unit, decl_idxs[i], sigs[i]) catch |err| return low.report(diag_out, err, sigs[i].name);
        if (ext_flags) |ef| {
            if (low.uses_f16) ef.uses_f16 = true;
            if (low.uses_subgroups) ef.uses_subgroups = true;
        }
        sigs[i].inlined_bytes = low.inlined_bytes +| (out.items.len - start);
    }
    return sigs;
}

fn emitFn(low: *Lowerer, unit: *const syntax.ParsedUnit, decl_idx: usize, sig: FnSig) CompileError!void {
    low.ret_ty = sig.ret;
    try low.write("\nfn {s}(", .{sig.name});
    var it = ir.compute_sig.params(unit, decl_idx);
    for (sig.params, 0..) |param, i| {
        const p = it.next().?;
        try low.declareLocal(p.name_tok, param.ty, false);
        try low.write("{s}{s}: {s}", .{ if (i > 0) ", " else "", low.sliceAt(p.name_tok), param.ty.wgsl() });
    }
    try low.write(")", .{});
    if (sig.ret != .void_t) try low.write(" -> {s}", .{sig.ret.wgsl()});
    try low.write(" {{\n", .{});
    try stmt_mod.emitBody(low);
    try low.write("}}\n", .{});
}

const CalleeOrder = struct {
    arena: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    sigs: []const FnSig,
    decl_idxs: []const usize,
    state: []State,
    sorted: std.ArrayList(usize) = .empty,

    const State = enum { unvisited, active, done };

    fn visit(self: *CalleeOrder, idx: usize, diag_out: ?*CompileDiag) CompileError!void {
        if (self.state[idx] == .done) return;
        self.state[idx] = .active;
        var unused_out: std.ArrayList(u8) = .empty;
        var low = lowererFor(self.arena, self.arena, &unused_out, self.source, self.unit, self.decl_idxs[idx], self.sigs);
        for (low.pos..low.limit) |tok| {
            if (!pir.isWordTag(low.tags[tok])) continue;
            const next = pir.skipComments(low.tags, tok + 1, low.limit);
            if (next >= low.limit or low.tags[next] != .l_paren) continue;
            const callee = self.sigIndex(low.sliceAt(tok)) orelse continue;
            if (self.state[callee] == .active) {
                const err = low.unsupported(tok, "`@shared fn` calls itself, directly or through another function", "WGSL has no recursion. Use a bounded `for` loop.");
                return low.report(diag_out, err, self.sigs[idx].name);
            }
            try self.visit(callee, diag_out);
        }
        self.state[idx] = .done;
        try self.sorted.append(self.arena, idx);
    }

    fn sigIndex(self: *const CalleeOrder, name: []const u8) ?usize {
        for (self.sigs, 0..) |s, i| if (std.mem.eql(u8, s.name, name)) return i;
        return null;
    }
};
