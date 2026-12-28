//! Pure Layer 1 Static WGSL `@compute` Register-Pressure & ALU/Memory Cost Analyzer.
//! Estimates peak live 32-bit scalar register pressure plus static ALU and memory ops
//! per `@compute` entry point (transitively across helper calls, deduplicating live
//! caller locals passed as helper parameters) in `< 1 ms`.
//! Emits non-blocking warning `compute_reg_pressure` (`W_WGSL_COMPUTE_REG_PRESSURE`)
//! when estimated peak live scalars exceed `MAX_COMPUTE_LIVE_SCALARS` (`64`).
//! Zero external dependencies (imports ONLY `std`, `wgsl_layout.zig`, `wgsl_bindings.zig`,
//! and `wgsl_compute_perf_types.zig`).

const std = @import("std");
const layout = @import("wgsl_layout.zig");
const bnd = @import("wgsl_bindings.zig");
const ty = @import("wgsl_compute_perf_types.zig");
const meta_mod = @import("wgsl_compute_perf_meta.zig");

const Token = layout.Token;
const StrMap = ty.StrMap;
const StructMap = ty.StructMap;
const LocalLive = ty.LocalLive;
const LiveVar = meta_mod.LiveVar;

pub const MAX_COMPUTE_LIVE_SCALARS: u32 = meta_mod.MAX_COMPUTE_LIVE_SCALARS;
pub const MAX_PEAK_LIVE_VARS: usize = meta_mod.MAX_PEAK_LIVE_VARS;
pub const ComputeCostMeta = meta_mod.ComputeCostMeta;
pub const formatRegPressureMessage = meta_mod.formatRegPressureMessage;

const CallSite = struct {
    callee: usize,
    tok: usize,
    live_at_call: u32 = 0,
    overlap_scalars: u32 = 0,
};

const FuncCost = struct {
    own_peak: u32 = 0,
    own_peak_tok: ?usize = null,
    own_peak_line: u32 = 0,
    alu_ops: u32 = 0,
    mem_ops: u32 = 0,
    locals: std.ArrayList(LocalLive) = .empty,
    param_widths: std.ArrayList(u32) = .empty,
    calls: std.ArrayList(CallSite) = .empty,
    fn deinit(self: *FuncCost, gpa: std.mem.Allocator) void {
        self.locals.deinit(gpa);
        self.param_widths.deinit(gpa);
        self.calls.deinit(gpa);
    }
};

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn isAluBuiltin(name: []const u8) bool {
    const fns = [_][]const u8{
        "abs", "acos", "asin", "atan", "atan2", "ceil", "clamp", "cos", "cosh", "cross", "degrees",
        "determinant", "distance", "dot", "exp", "exp2", "floor", "fma", "fract", "inverseSqrt",
        "length", "log", "log2", "max", "min", "mix", "normalize", "pow", "radians", "reflect",
        "refract", "round", "saturate", "select", "sign", "sin", "sinh", "smoothstep", "sqrt", "step",
        "tan", "tanh", "transpose", "trunc",
        "subgroupAdd", "subgroupExclusiveAdd", "subgroupInclusiveAdd", "subgroupMul", "subgroupMin",
        "subgroupMax", "subgroupBroadcast", "subgroupBroadcastFirst", "subgroupShuffle",
    };
    for (fns) |f| if (eql(name, f)) return true;
    return false;
}

fn isMemBuiltin(name: []const u8) bool {
    return std.mem.startsWith(u8, name, "textureLoad") or
        std.mem.startsWith(u8, name, "textureStore") or
        std.mem.startsWith(u8, name, "textureSample") or
        std.mem.startsWith(u8, name, "atomic");
}

fn isAluPunct(txt: []const u8) bool {
    const ops = [_][]const u8{ "+", "-", "*", "/", "%", "&", "|", "^", "<", ">" };
    for (ops) |op| if (eql(txt, op)) return true;
    return false;
}

fn collectGlobals(
    gpa: std.mem.Allocator,
    wgsl: []const u8,
    toks: []const Token,
    globals: *StrMap,
    mem_globals: *std.StringHashMapUnmanaged(void),
) !void {
    var i: usize = 0;
    while (i < toks.len) {
        if (toks[i].kind == .l_brace) {
            i = (layout.findClose(toks, i, .l_brace, .r_brace) orelse break) + 1;
            continue;
        }
        if (toks[i].kind == .ident and eql(toks[i].text, "var")) {
            var is_mem = false;
            var j = i + 1;
            if (j < toks.len and toks[j].kind == .lt) {
                const gt = layout.findClose(toks, j, .lt, .gt) orelse j;
                for (toks[j + 1 .. gt]) |at| {
                    if (at.kind == .ident and (eql(at.text, "storage") or eql(at.text, "uniform") or eql(at.text, "workgroup"))) is_mem = true;
                }
                j = gt + 1;
            }
            if (j + 2 < toks.len and toks[j].kind == .ident and toks[j + 1].kind == .colon) {
                const tsp = layout.parseTypeSpan(wgsl, toks, j + 2);
                if (tsp.text.len > 0) try globals.put(gpa, toks[j].text, tsp.text);
                if (is_mem) try mem_globals.put(gpa, toks[j].text, {});
                i = tsp.next;
                continue;
            }
        }
        i += 1;
    }
}

fn liveSumAt(locals: []const LocalLive, tok: usize) u32 {
    var sum: u32 = 0;
    for (locals) |lv| if (lv.decl_tok <= tok and tok <= lv.last_use) {
        sum +|= lv.width;
    };
    return sum;
}

fn collectParamWidths(
    gpa: std.mem.Allocator,
    wgsl: []const u8,
    toks: []const Token,
    f: bnd.FuncSpan,
    aliases: *const StrMap,
    structs: *const StructMap,
    out: *std.ArrayList(u32),
) !void {
    if (f.fn_kw + 2 >= f.body_l or toks[f.fn_kw + 2].kind != .l_paren) return;
    const rp = layout.findClose(toks, f.fn_kw + 2, .l_paren, .r_paren) orelse f.body_l;
    var p = f.fn_kw + 3;
    while (p + 2 < rp) : (p += 1) {
        if (toks[p].kind == .ident and toks[p + 1].kind == .colon) {
            const tsp = layout.parseTypeSpan(wgsl, toks, p + 2);
            try out.append(gpa, ty.typeScalarWidth(tsp.text, aliases, structs, 0));
            p = tsp.next -| 1;
        }
    }
}

fn analyzeFunc(
    gpa: std.mem.Allocator,
    wgsl: []const u8,
    toks: []const Token,
    f: bnd.FuncSpan,
    fn_index: *const std.StringHashMapUnmanaged(usize),
    fn_rets: *const StrMap,
    globals: *const StrMap,
    mem_globals: *const std.StringHashMapUnmanaged(void),
    aliases: *const StrMap,
    structs: *const StructMap,
    all_costs: []const FuncCost,
    out: *FuncCost,
) !void {
    const locals = &out.locals;
    var scope_ends: std.ArrayList(usize) = .empty;
    defer scope_ends.deinit(gpa);
    var loop_ends: std.ArrayList(usize) = .empty;
    defer loop_ends.deinit(gpa);

    if (f.fn_kw + 2 < f.body_l and toks[f.fn_kw + 2].kind == .l_paren) {
        const rp = layout.findClose(toks, f.fn_kw + 2, .l_paren, .r_paren) orelse f.body_l;
        var p = f.fn_kw + 3;
        while (p + 2 < rp) : (p += 1) {
            if (toks[p].kind == .ident and toks[p + 1].kind == .colon) {
                const tsp = layout.parseTypeSpan(wgsl, toks, p + 2);
                const w = ty.typeScalarWidth(tsp.text, aliases, structs, 0);
                try locals.append(gpa, .{
                    .name = toks[p].text,
                    .decl_tok = f.body_l,
                    .last_use = f.body_l,
                    .scope_end = f.body_r,
                    .width = w,
                    .type_str = tsp.text,
                });
                p = tsp.next -| 1;
            }
        }
    }

    try scope_ends.append(gpa, f.body_r);
    var pending_loop = false;
    var i = f.body_l + 1;
    while (i < f.body_r) : (i += 1) {
        const t = toks[i];
        if (t.kind == .l_brace) {
            const close = layout.findClose(toks, i, .l_brace, .r_brace) orelse f.body_r;
            try scope_ends.append(gpa, close);
            if (pending_loop) {
                try loop_ends.append(gpa, close);
                pending_loop = false;
            }
            continue;
        }
        if (t.kind == .r_brace) {
            if (scope_ends.items.len > 1) _ = scope_ends.pop();
            if (loop_ends.items.len > 0 and loop_ends.items[loop_ends.items.len - 1] == i) _ = loop_ends.pop();
            continue;
        }
        if ((t.kind == .punct and isAluPunct(t.text)) or t.kind == .lt or t.kind == .gt) {
            out.alu_ops += 1;
            continue;
        }
        if (t.kind != .ident) continue;
        if (eql(t.text, "for") or eql(t.text, "while") or eql(t.text, "loop")) {
            pending_loop = true;
            continue;
        }
        if (eql(t.text, "let") or eql(t.text, "var")) {
            var j = i + 1;
            if (j < f.body_r and toks[j].kind == .lt) j = (layout.findClose(toks, j, .lt, .gt) orelse j) + 1;
            if (j < f.body_r and toks[j].kind == .ident) {
                var ty_str: []const u8 = "";
                if (j + 2 < f.body_r and toks[j + 1].kind == .colon) {
                    ty_str = layout.parseTypeSpan(wgsl, toks, j + 2).text;
                } else if (j + 2 < f.body_r and toks[j + 1].kind == .eq) {
                    ty_str = ty.inferInitType(wgsl, toks, j + 2, f.body_r, locals.items, globals, fn_rets, aliases, structs);
                }
                const w = ty.typeScalarWidth(ty_str, aliases, structs, 0);
                try locals.append(gpa, .{
                    .name = toks[j].text,
                    .decl_tok = j,
                    .last_use = j,
                    .scope_end = scope_ends.items[scope_ends.items.len - 1],
                    .width = w,
                    .type_str = ty_str,
                });
                i = j;
            }
            continue;
        }
        if (i > f.body_l and ty.isDot(toks[i - 1])) continue;

        if (i + 1 < f.body_r and toks[i + 1].kind == .l_paren) {
            if (isAluBuiltin(t.text)) out.alu_ops += 1 else if (isMemBuiltin(t.text)) out.mem_ops += 1 else if (fn_index.get(t.text)) |callee| try out.calls.append(gpa, .{ .callee = callee, .tok = i });
            continue;
        }

        var matched_local = false;
        var k = locals.items.len;
        while (k > 0) {
            k -= 1;
            const lv = &locals.items[k];
            if (i <= lv.scope_end and eql(lv.name, t.text)) {
                var end_tok = i;
                for (loop_ends.items) |le| if (lv.decl_tok < le and end_tok < le) {
                    // A local declared in the loop body is dead after its own block.
                    end_tok = @min(le, lv.scope_end);
                };
                if (end_tok > lv.last_use) lv.last_use = end_tok;
                matched_local = true;
                break;
            }
        }
        if (!matched_local and mem_globals.contains(t.text)) out.mem_ops += 1;
    }

    var peak: u32 = 0;
    var peak_tok: ?usize = null;
    for (locals.items) |lv| {
        const s = liveSumAt(locals.items, lv.decl_tok);
        if (s > peak) {
            peak = s;
            peak_tok = lv.decl_tok;
        }
    }
    out.own_peak = peak;
    out.own_peak_tok = peak_tok;
    if (peak_tok) |pt| out.own_peak_line = toks[pt].line;
    for (out.calls.items) |*cs| {
        cs.live_at_call = liveSumAt(locals.items, cs.tok);
        const ov = meta_mod.computeCallOverlap(toks, cs.tok, locals.items, all_costs[cs.callee].param_widths.items);
        cs.overlap_scalars = @min(ov.overlap, cs.live_at_call);
    }
}

const PathStep = struct { caller_fi: usize, call_idx: usize };

const Accum = struct {
    peak_scalars: u32 = 0,
    peak_line: u32 = 0,
    peak_fi: usize = 0,
    peak_path: std.ArrayList(PathStep) = .empty,
    alu_ops: u32 = 0,
    mem_ops: u32 = 0,

    fn deinit(self: *Accum, gpa: std.mem.Allocator) void {
        self.peak_path.deinit(gpa);
    }
};

fn walkCompute(
    gpa: std.mem.Allocator,
    costs: []const FuncCost,
    funcs: []const bnd.FuncSpan,
    visiting: []bool,
    fi: usize,
    caller_live: u32,
    path_stack: *std.ArrayList(PathStep),
    acc: *Accum,
) std.mem.Allocator.Error!void {
    if (visiting[fi]) return;
    visiting[fi] = true;
    defer visiting[fi] = false;

    const c = &costs[fi];
    const total = caller_live +| c.own_peak;
    if (total > acc.peak_scalars or (acc.peak_line == 0 and total == acc.peak_scalars)) {
        acc.peak_scalars = total;
        acc.peak_line = if (c.own_peak_line > 0) c.own_peak_line else funcs[fi].loc.line;
        acc.peak_fi = fi;
        acc.peak_path.clearRetainingCapacity();
        try acc.peak_path.appendSlice(gpa, path_stack.items);
    }
    acc.alu_ops +|= c.alu_ops;
    acc.mem_ops +|= c.mem_ops;
    for (c.calls.items, 0..) |cs, ci| {
        try path_stack.append(gpa, .{ .caller_fi = fi, .call_idx = ci });
        defer _ = path_stack.pop();
        const base_live = caller_live +| (cs.live_at_call -| cs.overlap_scalars);
        try walkCompute(gpa, costs, funcs, visiting, cs.callee, base_live, path_stack, acc);
    }
}

fn resolveWinningPeakVars(
    toks: []const Token,
    costs: []const FuncCost,
    acc: *const Accum,
    out_vars: *[MAX_PEAK_LIVE_VARS][]const u8,
) u8 {
    var top: [MAX_PEAK_LIVE_VARS]LiveVar = undefined;
    var top_len: usize = 0;
    for (acc.peak_path.items) |step| {
        const caller = &costs[step.caller_fi];
        const cs = caller.calls.items[step.call_idx];
        const ov = meta_mod.computeCallOverlap(toks, cs.tok, caller.locals.items, costs[cs.callee].param_widths.items);
        for (caller.locals.items, 0..) |lv, li| {
            if (lv.decl_tok <= cs.tok and cs.tok <= lv.last_use) {
                var is_ov = false;
                for (ov.seen[0..ov.seen_len]) |sidx| if (sidx == li) {
                    is_ov = true;
                    break;
                };
                if (!is_ov) meta_mod.insertTopLiveVar(&top, &top_len, .{ .name = lv.name, .width = lv.width });
            }
        }
    }
    const peak_fn = &costs[acc.peak_fi];
    if (peak_fn.own_peak_tok) |pt| {
        for (peak_fn.locals.items) |lv| if (lv.decl_tok <= pt and pt <= lv.last_use) {
            meta_mod.insertTopLiveVar(&top, &top_len, .{ .name = lv.name, .width = lv.width });
        };
    }
    for (0..top_len) |i| out_vars[i] = top[i].name;
    return @intCast(top_len);
}

pub fn checkComputePerf(
    gpa: std.mem.Allocator,
    wgsl: []const u8,
    toks: []const Token,
    aliases: *const StrMap,
    structs: *const StructMap,
    funcs: []const bnd.FuncSpan,
    rep: anytype,
    addDiagFn: anytype,
) !void {
    var has_compute = false;
    for (funcs) |f| if (f.is_compute) {
        has_compute = true;
        break;
    };
    if (!has_compute) return;

    var globals: StrMap = .empty;
    defer globals.deinit(gpa);
    var mem_globals: std.StringHashMapUnmanaged(void) = .empty;
    defer mem_globals.deinit(gpa);
    try collectGlobals(gpa, wgsl, toks, &globals, &mem_globals);

    var fn_index: std.StringHashMapUnmanaged(usize) = .empty;
    defer fn_index.deinit(gpa);
    var fn_rets: StrMap = .empty;
    defer fn_rets.deinit(gpa);
    for (funcs, 0..) |f, fi| {
        try fn_index.put(gpa, f.name, fi);
        const ret_ty = ty.parseFuncRetType(wgsl, toks, f);
        if (ret_ty.len > 0) try fn_rets.put(gpa, f.name, ret_ty);
    }

    const costs = try gpa.alloc(FuncCost, funcs.len);
    for (costs) |*c| c.* = .{};
    defer {
        for (costs) |*c| c.deinit(gpa);
        gpa.free(costs);
    }
    for (funcs, 0..) |f, fi| {
        try collectParamWidths(gpa, wgsl, toks, f, aliases, structs, &costs[fi].param_widths);
    }
    for (funcs, 0..) |f, fi| {
        try analyzeFunc(gpa, wgsl, toks, f, &fn_index, &fn_rets, &globals, &mem_globals, aliases, structs, costs, &costs[fi]);
    }

    const visiting = try gpa.alloc(bool, funcs.len);
    defer gpa.free(visiting);
    @memset(visiting, false);

    var path_stack: std.ArrayList(PathStep) = .empty;
    defer path_stack.deinit(gpa);
    var acc: Accum = .{};
    defer acc.deinit(gpa);

    for (funcs, 0..) |f, fi| {
        if (!f.is_compute) continue;
        path_stack.clearRetainingCapacity();
        acc.peak_scalars = 0;
        acc.peak_line = 0;
        acc.peak_fi = fi;
        acc.peak_path.clearRetainingCapacity();
        acc.alu_ops = 0;
        acc.mem_ops = 0;
        try walkCompute(gpa, costs, funcs, visiting, fi, 0, &path_stack, &acc);
        var raw_vars: [MAX_PEAK_LIVE_VARS][]const u8 = undefined;
        const var_cnt = resolveWinningPeakVars(toks, costs, &acc, &raw_vars);
        var meta: ComputeCostMeta = .{
            .name = try rep.dupeOwned(gpa, f.name),
            .peak_live_scalars = acc.peak_scalars,
            .peak_line = if (acc.peak_line > 0) acc.peak_line else f.loc.line,
            .peak_fn = try rep.dupeOwned(gpa, funcs[acc.peak_fi].name),
            .peak_live_var_count = var_cnt,
            .alu_ops = acc.alu_ops,
            .mem_ops = acc.mem_ops,
        };
        for (0..var_cnt) |vi| {
            meta.peak_live_vars[vi] = try rep.dupeOwned(gpa, raw_vars[vi]);
        }
        try rep.compute_costs.append(gpa, meta);
        if (meta.peak_live_scalars > MAX_COMPUTE_LIVE_SCALARS) {
            const msg = try formatRegPressureMessage(gpa, &meta, null);
            defer gpa.free(msg);
            try addDiagFn(gpa, rep, .compute_reg_pressure, .warning, f.loc, "{s}", .{msg});
        }
    }
}
