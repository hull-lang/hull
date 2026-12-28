//! Pure Layer 1 Compile-Time Reverse-Mode Automatic Differentiation Synthesizer.
//! For every `@shared @diff fn <name>(...) -> f32`, synthesizes a zero-allocation,
//! register-resident `@shared fn grad_<name>(...)` appended at the end of the source
//! (after `// @hull-diff-generated`, preserving 100% of original line numbers and
//! `W_FILE_TOO_LARGE` bounds) so Wasm, WGSL, Rust, `hull-wasm-vm`, and `hull-prover`
//! all get bit-identical analytical gradients.
//! Enforced by `build.zig`: imports ONLY `std`, `hull_syntax`, `compute_sig.zig`, `diff_tape.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const compute_sig = @import("compute_sig.zig");
const tape_mod = @import("diff_tape.zig");

const lexer = syntax.lexer;
pub const DiffError = tape_mod.DiffError;
const Tape = tape_mod.Tape;
const TapeNode = tape_mod.TapeNode;
const ParamInfo = tape_mod.ParamInfo;

pub const MAX_DIFF_PARAMS: usize = 16;

pub const ExpandResult = struct {
    /// Non-null when at least one `@diff` function was synthesized; caller frees with `gpa`.
    source: ?[]u8 = null,
    count: u32 = 0,
};

pub fn hasDiffFunctions(unit: *const syntax.ParsedUnit) bool {
    return std.mem.indexOfScalar(bool, unit.parse.decls.items(.is_diff), true) != null;
}

pub fn expandDiffSource(
    gpa: std.mem.Allocator,
    source: []const u8,
    err_out: ?*DiffError,
) !ExpandResult {
    if (std.mem.indexOf(u8, source, "@diff") == null) return .{};
    var unit = try syntax.parseUnit(gpa, source);
    defer unit.deinit(gpa);
    return expandDiffFromUnit(gpa, source, &unit, err_out);
}

pub fn expandDiffFromUnit(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    err_out: ?*DiffError,
) !ExpandResult {
    if (!hasDiffFunctions(unit)) return .{};

    const decls = &unit.parse.decls;
    const is_diff = decls.items(.is_diff);
    const is_shared = decls.items(.is_shared);
    const is_pub = decls.items(.is_pub);
    const name_ids = decls.items(.name_id);
    const name_toks = decls.items(.name_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);
    const tags = unit.tokens.items(.tag);

    var synth: std.ArrayList(u8) = .empty;
    defer synth.deinit(gpa);
    var count: u32 = 0;

    for (is_diff, 0..) |diff_flag, di| {
        if (!diff_flag) continue;
        const fn_name = unit.pool.slice(name_ids[di]);
        const nt: usize = name_toks[di];
        if (!is_shared[di]) {
            return setErr(source, &unit.tokens, nt, err_out, "E_DIFF_REQUIRES_SHARED", "`@diff` requires `@shared fn`", "Write `@shared @diff fn name(x: f32, ...) -> f32 { ... }`.");
        }

        const bs: usize = body_starts[di];
        const et: usize = @min(@as(usize, end_toks[di]), tags.len);
        const ret_tok = findReturnTypeTok(tags, nt, @min(bs, et));
        if (ret_tok == null or !std.mem.eql(u8, lexer.sliceOf(source, &unit.tokens, ret_tok.?), "f32")) {
            return setErr(source, &unit.tokens, ret_tok orelse nt, err_out, "E_DIFF_UNSUPPORTED_RET", "`@diff` function must return `f32`", "Change the return type to `-> f32`.");
        }

        const grad_name = try std.fmt.allocPrint(gpa, "grad_{s}", .{fn_name});
        defer gpa.free(grad_name);
        const grad_vec_name = try std.fmt.allocPrint(gpa, "grad_vec_{s}", .{fn_name});
        defer gpa.free(grad_vec_name);
        for (name_ids, 0..) |other_id, oi| {
            if (oi == di) continue;
            const oname = unit.pool.slice(other_id);
            if (std.mem.eql(u8, oname, grad_name) or std.mem.eql(u8, oname, grad_vec_name)) {
                return setErr(source, &unit.tokens, nt, err_out, "E_DIFF_NAME_COLLISION", "`@diff` synthesized gradient name collides with an existing declaration", "Rename the conflicting `grad_*` function or the `@diff` function.");
            }
        }

        var params: std.ArrayList(ParamInfo) = .empty;
        defer params.deinit(gpa);
        var f32_count: usize = 0;
        var it = compute_sig.params(unit, di);
        while (it.next()) |p| {
            if (p.is_mut) {
                return setErr(source, &unit.tokens, p.name_tok, err_out, "E_DIFF_UNSUPPORTED_CONSTRUCT", "`@diff` parameters cannot be `mut`", "Remove `mut` from `@shared @diff fn` parameters.");
            }
            const tname = lexer.sliceOf(source, &unit.tokens, p.type_tok);
            const is_f32 = std.mem.eql(u8, tname, "f32");
            if (is_f32) f32_count += 1;
            try params.append(gpa, .{
                .name = lexer.sliceOf(source, &unit.tokens, p.name_tok),
                .type_name = tname,
                .is_f32 = is_f32,
                .tape_id = tape_mod.NONE,
            });
        }
        if (f32_count == 0) {
            return setErr(source, &unit.tokens, nt, err_out, "E_DIFF_NO_F32_PARAM", "`@diff` function must have at least one `f32` parameter", "Add at least one `f32` parameter to differentiate with respect to.");
        }
        if (f32_count > MAX_DIFF_PARAMS) {
            return setErr(source, &unit.tokens, nt, err_out, "E_DIFF_PARAM_LIMIT", "`@diff` supports at most 16 `f32` parameters", "Split the function into smaller composable `@diff` blocks (<= 16 `f32` params).");
        }
        if (bs >= et or tags[bs] != .l_brace or et < bs + 2) {
            return setErr(source, &unit.tokens, nt, err_out, "E_DIFF_UNSUPPORTED_CONSTRUCT", "`@diff` function body is empty or malformed", "Provide a `{ ... return <expr> }` body.");
        }

        var tape = try tape_mod.buildTape(gpa, source, &unit.tokens, bs + 1, et - 1, params.items, err_out);
        defer tape.deinit(gpa);

        var pfx_buf: [24]u8 = undefined;
        const pfx = pickTempPrefix(&pfx_buf, params.items);
        try emitGradFn(gpa, &synth, grad_name, is_pub[di], params.items, f32_count, &tape, false, pfx);
        if (f32_count >= 2 and f32_count <= 4) {
            try emitGradFn(gpa, &synth, grad_vec_name, is_pub[di], params.items, f32_count, &tape, true, pfx);
        }
        count += 1;
    }

    if (count == 0) return .{};
    const marker = "// @hull-diff-generated\n";
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, source.len + marker.len + synth.items.len + 2);
    try out.appendSlice(gpa, source);
    if (source.len > 0 and source[source.len - 1] != '\n') try out.append(gpa, '\n');
    try out.appendSlice(gpa, marker);
    try out.appendSlice(gpa, synth.items);
    return .{ .source = try out.toOwnedSlice(gpa), .count = count };
}

/// Picks a temporary identifier prefix guaranteed not to collide with any user parameter name.
fn pickTempPrefix(buf: *[24]u8, params: []const ParamInfo) []const u8 {
    var n: u32 = 0;
    while (n < 1000) : (n += 1) {
        const cand = if (n == 0) "_had" else std.fmt.bufPrint(buf, "_had{d}", .{n}) catch "_hadx";
        var hit = false;
        for (params) |pm| {
            if (std.mem.startsWith(u8, pm.name, cand)) {
                hit = true;
                break;
            }
        }
        if (!hit) return cand;
    }
    return "_hadz";
}

fn findReturnTypeTok(tags: []const lexer.Tag, start: usize, limit: usize) ?usize {
    var i = start;
    while (i < limit) : (i += 1) {
        if (tags[i] == .arrow) {
            var j = i + 1;
            while (j < limit and tags[j] == .comment) : (j += 1) {}
            if (j < limit) return j;
            return null;
        }
    }
    return null;
}

fn setErr(
    source: []const u8,
    tokens: *const lexer.TokenList,
    tok: usize,
    err_out: ?*DiffError,
    code: []const u8,
    msg: []const u8,
    tip: []const u8,
) error{DiffCompileFailed} {
    if (err_out) |e| {
        const starts = tokens.items(.start);
        const tags = tokens.items(.tag);
        const ti = @min(tok, starts.len - 1);
        const bs = starts[ti];
        const be: u32 = @intCast(lexer.tokenEnd(source, tags[ti], bs));
        const lc = lexer.lineCol(source, bs);
        e.* = .{ .code = code, .message = msg, .tip = tip, .byte_start = bs, .byte_end = be, .line = lc.line, .col = lc.col };
    }
    return error.DiffCompileFailed;
}

fn refBuf(buf: *[48]u8, pfx: []const u8, nodes: []const TapeNode, id: u32) []const u8 {
    const n = nodes[id];
    if (n.op == .param or n.op == .literal or n.op == .bool_lit) return n.text;
    return std.fmt.bufPrint(buf, "{s}_v{d}", .{ pfx, id }) catch unreachable;
}

fn emitForwardNode(gpa: std.mem.Allocator, out: *std.ArrayList(u8), pfx: []const u8, nodes: []const TapeNode, id: u32) !void {
    const n = nodes[id];
    if (n.op == .param or n.op == .literal or n.op == .bool_lit) return;
    var ba: [48]u8 = undefined;
    var bb: [48]u8 = undefined;
    var bc: [48]u8 = undefined;
    const sa = if (n.a != tape_mod.NONE) refBuf(&ba, pfx, nodes, n.a) else "";
    const sb = if (n.b != tape_mod.NONE) refBuf(&bb, pfx, nodes, n.b) else "";
    const sc = if (n.c != tape_mod.NONE) refBuf(&bc, pfx, nodes, n.c) else "";

    try out.print(gpa, "  let {s}_v{d} = ", .{ pfx, id });
    switch (n.op) {
        .bool_not => try out.print(gpa, "(not {s})\n", .{sa}),
        .bool_bin => try out.print(gpa, "({s} {s} {s})\n", .{ sa, n.text, sb }),
        .neg => try out.print(gpa, "(-{s})\n", .{sa}),
        .add => try out.print(gpa, "({s} + {s})\n", .{ sa, sb }),
        .sub => try out.print(gpa, "({s} - {s})\n", .{ sa, sb }),
        .mul => try out.print(gpa, "({s} * {s})\n", .{ sa, sb }),
        .div => try out.print(gpa, "({s} / {s})\n", .{ sa, sb }),
        .b_sin, .b_cos, .b_tan, .b_asin, .b_acos, .b_atan, .b_sinh, .b_cosh, .b_tanh,
        .b_sqrt, .b_inv_sqrt, .b_abs, .b_exp, .b_exp2, .b_log, .b_log2, .b_saturate,
        .b_radians, .b_degrees, .b_fract, .b_const_unary => try out.print(gpa, "{s}({s})\n", .{ n.text, sa }),
        .b_min, .b_max, .b_pow, .b_atan2, .b_const_binary => try out.print(gpa, "{s}({s}, {s})\n", .{ n.text, sa, sb }),
        .b_clamp, .b_mix, .b_fma, .b_smoothstep, .b_select => try out.print(gpa, "{s}({s}, {s}, {s})\n", .{ n.text, sa, sb, sc }),
        .param, .literal, .bool_lit => unreachable,
    }
}

fn emitGradFn(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    grad_name: []const u8,
    is_pub: bool,
    params: []const ParamInfo,
    f32_count: usize,
    tape: *const Tape,
    as_vec: bool,
    pfx: []const u8,
) !void {
    const nodes = tape.nodes.items;
    const ret_ty: []const u8 = if (as_vec) switch (f32_count) {
        2 => "Vec2",
        3 => "Vec3",
        4 => "Vec4",
        else => "f32",
    } else "f32";

    try out.appendSlice(gpa, "\n");
    if (is_pub) try out.appendSlice(gpa, "pub ");
    try out.print(gpa, "@shared fn {s}(", .{grad_name});
    for (params, 0..) |pm, i| {
        if (i > 0) try out.appendSlice(gpa, ", ");
        try out.print(gpa, "{s}: {s}", .{ pm.name, pm.type_name });
    }
    if (!as_vec and f32_count >= 2) try out.print(gpa, ", {s}_wrt: u32", .{pfx});
    try out.print(gpa, ") -> {s} {{\n", .{ret_ty});

    for (0..nodes.len) |i| try emitForwardNode(gpa, out, pfx, nodes, @intCast(i));

    for (nodes, 0..) |n, i| {
        if (!n.active) continue;
        const init_val: []const u8 = if (i == tape.ret_node) "1.0" else "0.0";
        try out.print(gpa, "  let mut {s}_d{d} = {s}\n", .{ pfx, i, init_val });
    }

    var idx = nodes.len;
    while (idx > 0) {
        idx -= 1;
        if (!nodes[idx].active) continue;
        try emitAdjointStep(gpa, out, pfx, nodes, @intCast(idx));
    }

    var p_ids: [MAX_DIFF_PARAMS]u32 = undefined;
    var p_len: usize = 0;
    for (params) |pm| if (pm.is_f32) {
        p_ids[p_len] = pm.tape_id;
        p_len += 1;
    };

    if (as_vec) {
        switch (f32_count) {
            2 => try out.print(gpa, "  return Vec2({s}_d{d}, {s}_d{d})\n", .{ pfx, p_ids[0], pfx, p_ids[1] }),
            3 => try out.print(gpa, "  return Vec3({s}_d{d}, {s}_d{d}, {s}_d{d})\n", .{ pfx, p_ids[0], pfx, p_ids[1], pfx, p_ids[2] }),
            4 => try out.print(gpa, "  return Vec4({s}_d{d}, {s}_d{d}, {s}_d{d}, {s}_d{d})\n", .{ pfx, p_ids[0], pfx, p_ids[1], pfx, p_ids[2], pfx, p_ids[3] }),
            else => unreachable,
        }
    } else if (f32_count == 1) {
        try out.print(gpa, "  return {s}_d{d}\n", .{ pfx, p_ids[0] });
    } else {
        try out.print(gpa, "  let mut {s}_g = {s}_d{d}\n", .{ pfx, pfx, p_ids[0] });
        for (1..p_len) |k| {
            try out.print(gpa, "  {s}_g = select({s}_g, {s}_d{d}, {s}_wrt == {d})\n", .{ pfx, pfx, pfx, p_ids[k], pfx, k });
        }
        try out.print(gpa, "  return {s}_g\n", .{pfx});
    }
    try out.appendSlice(gpa, "}\n");
}

fn emitAdjointStep(gpa: std.mem.Allocator, out: *std.ArrayList(u8), p: []const u8, nodes: []const TapeNode, id: u32) !void {
    const n = nodes[id];
    if (n.op == .param or n.op == .literal or n.op == .bool_lit or n.op == .bool_not or n.op == .bool_bin or n.op == .b_const_unary or n.op == .b_const_binary) return;
    var ba: [48]u8 = undefined;
    var bb: [48]u8 = undefined;
    var bc: [48]u8 = undefined;
    var bv: [48]u8 = undefined;
    const sa = if (n.a != tape_mod.NONE) refBuf(&ba, p, nodes, n.a) else "";
    const sb = if (n.b != tape_mod.NONE) refBuf(&bb, p, nodes, n.b) else "";
    const sc = if (n.c != tape_mod.NONE) refBuf(&bc, p, nodes, n.c) else "";
    const sv = refBuf(&bv, p, nodes, id);
    const act_a = n.a != tape_mod.NONE and nodes[n.a].active;
    const act_b = n.b != tape_mod.NONE and nodes[n.b].active;
    const act_c = n.c != tape_mod.NONE and nodes[n.c].active;

    switch (n.op) {
        .neg => if (act_a) try out.print(gpa, "  {s}_d{d} -= {s}_d{d}\n", .{ p, n.a, p, id }),
        .add => {
            if (act_a) try out.print(gpa, "  {s}_d{d} += {s}_d{d}\n", .{ p, n.a, p, id });
            if (act_b) try out.print(gpa, "  {s}_d{d} += {s}_d{d}\n", .{ p, n.b, p, id });
        },
        .sub => {
            if (act_a) try out.print(gpa, "  {s}_d{d} += {s}_d{d}\n", .{ p, n.a, p, id });
            if (act_b) try out.print(gpa, "  {s}_d{d} -= {s}_d{d}\n", .{ p, n.b, p, id });
        },
        .mul => {
            if (act_a) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d} * {s}, {s}_d{d} != 0.0)\n", .{ p, n.a, p, id, sb, p, id });
            if (act_b) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d} * {s}, {s}_d{d} != 0.0)\n", .{ p, n.b, p, id, sa, p, id });
        },
        .div => {
            // Avoid b*b underflow (use q * (a/b)) and guard zero-adjoint branches from 0*Inf/NaN.
            try out.print(gpa, "  let {s}_ok{d} = ({s}_d{d} != 0.0 and {s} != 0.0)\n", .{ p, id, p, id, sb });
            try out.print(gpa, "  let {s}_q{d} = select(0.0, {s}_d{d} / select(1.0, {s}, {s}_ok{d}), {s}_ok{d})\n", .{ p, id, p, id, sb, p, id, p, id });
            if (act_a) try out.print(gpa, "  {s}_d{d} += {s}_q{d}\n", .{ p, n.a, p, id });
            if (act_b) try out.print(gpa, "  {s}_d{d} -= select(0.0, {s}_q{d} * {s}, {s}_ok{d})\n", .{ p, n.b, p, id, sv, p, id });
        },
        .b_sin => if (act_a) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d} * cos({s}), {s}_d{d} != 0.0)\n", .{ p, n.a, p, id, sa, p, id }),
        .b_cos => if (act_a) try out.print(gpa, "  {s}_d{d} -= select(0.0, {s}_d{d} * sin({s}), {s}_d{d} != 0.0)\n", .{ p, n.a, p, id, sa, p, id }),
        .b_tan => if (act_a) {
            try out.print(gpa, "  let {s}_c{d} = cos({s})\n", .{ p, id, sa });
            try out.print(gpa, "  let {s}_ok{d} = ({s}_d{d} != 0.0 and {s}_c{d} != 0.0)\n", .{ p, id, p, id, p, id });
            try out.print(gpa, "  let {s}_cs{d} = select(1.0, {s}_c{d}, {s}_ok{d})\n", .{ p, id, p, id, p, id });
            try out.print(gpa, "  {s}_d{d} += select(0.0, ({s}_d{d} / {s}_cs{d}) / {s}_cs{d}, {s}_ok{d})\n", .{ p, n.a, p, id, p, id, p, id, p, id });
        },
        .b_asin, .b_acos => if (act_a) {
            const sign = if (n.op == .b_asin) "+=" else "-=";
            try out.print(gpa, "  let {s}_r{d} = 1.0 - {s} * {s}\n", .{ p, id, sa, sa });
            try out.print(gpa, "  let {s}_ok{d} = ({s}_d{d} != 0.0 and {s}_r{d} > 0.0)\n", .{ p, id, p, id, p, id });
            try out.print(gpa, "  {s}_d{d} {s} select(0.0, {s}_d{d} / sqrt(select(1.0, {s}_r{d}, {s}_ok{d})), {s}_ok{d})\n", .{ p, n.a, sign, p, id, p, id, p, id, p, id });
        },
        .b_atan => if (act_a) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d} / (1.0 + {s} * {s}), {s}_d{d} != 0.0)\n", .{ p, n.a, p, id, sa, sa, p, id }),
        .b_sinh => if (act_a) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d} * cosh({s}), {s}_d{d} != 0.0)\n", .{ p, n.a, p, id, sa, p, id }),
        .b_cosh => if (act_a) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d} * sinh({s}), {s}_d{d} != 0.0)\n", .{ p, n.a, p, id, sa, p, id }),
        .b_tanh => if (act_a) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d} * (1.0 - {s} * {s}), {s}_d{d} != 0.0)\n", .{ p, n.a, p, id, sv, sv, p, id }),
        .b_sqrt => if (act_a) {
            try out.print(gpa, "  let {s}_ok{d} = ({s}_d{d} != 0.0 and {s} > 0.0)\n", .{ p, id, p, id, sv });
            try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d} * 0.5 / select(1.0, {s}, {s}_ok{d}), {s}_ok{d})\n", .{ p, n.a, p, id, sv, p, id, p, id });
        },
        .b_inv_sqrt => if (act_a) try out.print(gpa, "  {s}_d{d} -= select(0.0, {s}_d{d} * 0.5 * {s} * {s} * {s}, {s}_d{d} != 0.0)\n", .{ p, n.a, p, id, sv, sv, sv, p, id }),
        .b_abs => if (act_a) try out.print(gpa, "  {s}_d{d} += select(-{s}_d{d}, {s}_d{d}, {s} >= 0.0)\n", .{ p, n.a, p, id, p, id, sa }),
        .b_fract => if (act_a) try out.print(gpa, "  {s}_d{d} += {s}_d{d}\n", .{ p, n.a, p, id }),
        .b_exp => if (act_a) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d} * {s}, {s}_d{d} != 0.0)\n", .{ p, n.a, p, id, sv, p, id }),
        .b_exp2 => if (act_a) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d} * {s} * 0.69314718056, {s}_d{d} != 0.0)\n", .{ p, n.a, p, id, sv, p, id }),
        .b_log => if (act_a) {
            try out.print(gpa, "  let {s}_ok{d} = ({s}_d{d} != 0.0 and {s} != 0.0)\n", .{ p, id, p, id, sa });
            try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d} / select(1.0, {s}, {s}_ok{d}), {s}_ok{d})\n", .{ p, n.a, p, id, sa, p, id, p, id });
        },
        .b_log2 => if (act_a) {
            try out.print(gpa, "  let {s}_ok{d} = ({s}_d{d} != 0.0 and {s} != 0.0)\n", .{ p, id, p, id, sa });
            try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d} / (select(1.0, {s}, {s}_ok{d}) * 0.69314718056), {s}_ok{d})\n", .{ p, n.a, p, id, sa, p, id, p, id });
        },
        .b_saturate => if (act_a) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d}, {s} >= 0.0 and {s} <= 1.0)\n", .{ p, n.a, p, id, sa, sa }),
        .b_radians => if (act_a) try out.print(gpa, "  {s}_d{d} += {s}_d{d} * 0.01745329252\n", .{ p, n.a, p, id }),
        .b_degrees => if (act_a) try out.print(gpa, "  {s}_d{d} += {s}_d{d} * 57.295779513\n", .{ p, n.a, p, id }),
        .b_min => {
            if (act_a) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d}, {s} <= {s})\n", .{ p, n.a, p, id, sa, sb });
            if (act_b) try out.print(gpa, "  {s}_d{d} += select({s}_d{d}, 0.0, {s} <= {s})\n", .{ p, n.b, p, id, sa, sb });
        },
        .b_max => {
            if (act_a) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d}, {s} >= {s})\n", .{ p, n.a, p, id, sa, sb });
            if (act_b) try out.print(gpa, "  {s}_d{d} += select({s}_d{d}, 0.0, {s} >= {s})\n", .{ p, n.b, p, id, sa, sb });
        },
        .b_pow => {
            if (act_a) {
                try out.print(gpa, "  let {s}_pa{d} = ({s}_d{d} != 0.0 and {s} != 0.0)\n", .{ p, id, p, id, sb });
                try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d} * {s} * pow(select(1.0, {s}, {s}_pa{d}), {s} - 1.0), {s}_pa{d})\n", .{ p, n.a, p, id, sb, sa, p, id, sb, p, id });
            }
            if (act_b) {
                try out.print(gpa, "  let {s}_pb{d} = ({s}_d{d} != 0.0 and {s} > 0.0)\n", .{ p, id, p, id, sa });
                try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d} * {s} * log(select(1.0, {s}, {s}_pb{d})), {s}_pb{d})\n", .{ p, n.b, p, id, sv, sa, p, id, p, id });
            }
        },
        .b_atan2 => {
            // Scale by max(|a|, |b|) so small/large magnitudes never underflow or overflow a*a + b*b.
            try out.print(gpa, "  let {s}_m{d} = max(abs({s}), abs({s}))\n", .{ p, id, sa, sb });
            try out.print(gpa, "  let {s}_ok{d} = ({s}_d{d} != 0.0 and {s}_m{d} > 0.0)\n", .{ p, id, p, id, p, id });
            try out.print(gpa, "  let {s}_ms{d} = select(1.0, {s}_m{d}, {s}_ok{d})\n", .{ p, id, p, id, p, id });
            try out.print(gpa, "  let {s}_na{d} = {s} / {s}_ms{d}\n", .{ p, id, sa, p, id });
            try out.print(gpa, "  let {s}_nb{d} = {s} / {s}_ms{d}\n", .{ p, id, sb, p, id });
            try out.print(gpa, "  let {s}_sc{d} = select(0.0, ({s}_d{d} / {s}_ms{d}) / ({s}_na{d} * {s}_na{d} + {s}_nb{d} * {s}_nb{d}), {s}_ok{d})\n", .{ p, id, p, id, p, id, p, id, p, id, p, id, p, id, p, id });
            if (act_a) try out.print(gpa, "  {s}_d{d} += {s}_sc{d} * {s}_nb{d}\n", .{ p, n.a, p, id, p, id });
            if (act_b) try out.print(gpa, "  {s}_d{d} -= {s}_sc{d} * {s}_na{d}\n", .{ p, n.b, p, id, p, id });
        },
        .b_clamp => {
            if (act_a) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d}, {s} >= {s} and {s} <= {s})\n", .{ p, n.a, p, id, sa, sb, sa, sc });
            if (act_b) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d}, {s} < {s})\n", .{ p, n.b, p, id, sa, sb });
            if (act_c) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d}, {s} > {s})\n", .{ p, n.c, p, id, sa, sc });
        },
        .b_mix => {
            if (act_a) try out.print(gpa, "  {s}_d{d} += {s}_d{d} * (1.0 - {s})\n", .{ p, n.a, p, id, sc });
            if (act_b) try out.print(gpa, "  {s}_d{d} += {s}_d{d} * {s}\n", .{ p, n.b, p, id, sc });
            if (act_c) try out.print(gpa, "  {s}_d{d} += {s}_d{d} * ({s} - {s})\n", .{ p, n.c, p, id, sb, sa });
        },
        .b_fma => {
            if (act_a) try out.print(gpa, "  {s}_d{d} += {s}_d{d} * {s}\n", .{ p, n.a, p, id, sb });
            if (act_b) try out.print(gpa, "  {s}_d{d} += {s}_d{d} * {s}\n", .{ p, n.b, p, id, sa });
            if (act_c) try out.print(gpa, "  {s}_d{d} += {s}_d{d}\n", .{ p, n.c, p, id });
        },
        .b_smoothstep => {
            try out.print(gpa, "  let {s}_sp{d} = {s} - {s}\n", .{ p, id, sb, sa });
            try out.print(gpa, "  let {s}_ok{d} = ({s}_d{d} != 0.0 and {s} > {s} and {s} < {s} and {s}_sp{d} != 0.0)\n", .{ p, id, p, id, sc, sa, sc, sb, p, id });
            try out.print(gpa, "  let {s}_sd{d} = select(1.0, {s}_sp{d}, {s}_ok{d})\n", .{ p, id, p, id, p, id });
            try out.print(gpa, "  let {s}_st{d} = clamp(({s} - {s}) / {s}_sd{d}, 0.0, 1.0)\n", .{ p, id, sc, sa, p, id });
            try out.print(gpa, "  let {s}_ds{d} = select(0.0, {s}_d{d} * 6.0 * {s}_st{d} * (1.0 - {s}_st{d}) / {s}_sd{d}, {s}_ok{d})\n", .{ p, id, p, id, p, id, p, id, p, id, p, id });
            if (act_c) try out.print(gpa, "  {s}_d{d} += {s}_ds{d}\n", .{ p, n.c, p, id });
            if (act_a) try out.print(gpa, "  {s}_d{d} += {s}_ds{d} * ({s}_st{d} - 1.0)\n", .{ p, n.a, p, id, p, id });
            if (act_b) try out.print(gpa, "  {s}_d{d} -= {s}_ds{d} * {s}_st{d}\n", .{ p, n.b, p, id, p, id });
        },
        .b_select => {
            if (act_a) try out.print(gpa, "  {s}_d{d} += select({s}_d{d}, 0.0, {s})\n", .{ p, n.a, p, id, sc });
            if (act_b) try out.print(gpa, "  {s}_d{d} += select(0.0, {s}_d{d}, {s})\n", .{ p, n.b, p, id, sc });
        },
        .param, .literal, .bool_lit, .bool_not, .bool_bin, .b_const_unary, .b_const_binary => unreachable,
    }
}
