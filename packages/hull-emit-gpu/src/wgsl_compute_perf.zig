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

const Token = layout.Token;
const StrMap = ty.StrMap;
const StructMap = ty.StructMap;
const LocalLive = ty.LocalLive;

pub const MAX_COMPUTE_LIVE_SCALARS: u32 = 64;

pub const ComputeCostMeta = struct {
    name: []const u8,
    peak_live_scalars: u32,
    alu_ops: u32,
    mem_ops: u32,
};

const CallSite = struct {
    callee: usize,
    tok: usize,
    live_at_call: u32 = 0,
    overlap_scalars: u32 = 0,
};

const FuncCost = struct {
    own_peak: u32 = 0,
    alu_ops: u32 = 0,
    mem_ops: u32 = 0,
    param_widths: std.ArrayList(u32) = .empty,
    calls: std.ArrayList(CallSite) = .empty,
    fn deinit(self: *FuncCost, gpa: std.mem.Allocator) void {
        self.param_widths.deinit(gpa);
        self.calls.deinit(gpa);
    }
};

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

fn isAluBuiltin(name: []const u8) bool {
    const fns = [_][]const u8{
        "abs", "acos", "asin", "atan", "atan2", "ceil", "clamp", "cos", "cross", "degrees",
        "determinant", "distance", "dot", "exp", "exp2", "floor", "fma", "fract", "inverseSqrt",
        "length", "log", "log2", "max", "min", "mix", "normalize", "pow", "radians", "reflect",
        "refract", "round", "saturate", "select", "sign", "sin", "smoothstep", "sqrt", "step",
        "tan", "transpose", "trunc",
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

/// Computes how many scalars of `callee`'s parameters are already counted in `locals` at `call_tok`,
/// so inlined calls like `get_dual_corner(e, c)` do not double-count live caller struct locals.
fn computeCallOverlap(
    toks: []const Token,
    call_tok: usize,
    locals: []const LocalLive,
    callee_params: []const u32,
) u32 {
    if (call_tok + 1 >= toks.len or toks[call_tok + 1].kind != .l_paren) return 0;
    const rp = layout.findClose(toks, call_tok + 1, .l_paren, .r_paren) orelse return 0;
    var overlap: u32 = 0;
    var seen: [16]usize = undefined;
    var seen_len: usize = 0;
    var arg_idx: usize = 0;
    var pos = call_tok + 2;
    while (pos < rp and arg_idx < callee_params.len) : (arg_idx += 1) {
        var depth: usize = 0;
        var end = pos;
        while (end < rp) : (end += 1) switch (toks[end].kind) {
            .l_paren, .l_bracket => depth += 1,
            .r_paren, .r_bracket => depth -|= 1,
            .comma => if (depth == 0) break,
            else => {},
        };
        var s = pos;
        var e = end;
        while (s + 1 < e and toks[s].kind == .l_paren and toks[e - 1].kind == .r_paren) {
            if ((layout.findClose(toks, s, .l_paren, .r_paren) orelse 0) != e - 1) break;
            s += 1;
            e -= 1;
        }
        if (s + 1 == e and toks[s].kind == .ident) {
            const arg_name = toks[s].text;
            var k = locals.len;
            while (k > 0) {
                k -= 1;
                const lv = locals[k];
                if (lv.decl_tok <= call_tok and call_tok <= lv.last_use and eql(lv.name, arg_name)) {
                    var dup = false;
                    for (seen[0..seen_len]) |prev| if (prev == k) {
                        dup = true;
                        break;
                    };
                    if (!dup) {
                        if (seen_len < seen.len) {
                            seen[seen_len] = k;
                            seen_len += 1;
                        }
                        overlap +|= @min(lv.width, callee_params[arg_idx]);
                    }
                    break;
                }
            }
        }
        pos = if (end < rp) end + 1 else rp;
    }
    return overlap;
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
    var locals: std.ArrayList(LocalLive) = .empty;
    defer locals.deinit(gpa);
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
    for (locals.items) |lv| peak = @max(peak, liveSumAt(locals.items, lv.decl_tok));
    out.own_peak = peak;
    for (out.calls.items) |*cs| {
        cs.live_at_call = liveSumAt(locals.items, cs.tok);
        const ov = computeCallOverlap(toks, cs.tok, locals.items, all_costs[cs.callee].param_widths.items);
        cs.overlap_scalars = @min(ov, cs.live_at_call);
    }
}

const Accum = struct { peak_scalars: u32 = 0, alu_ops: u32 = 0, mem_ops: u32 = 0 };

fn walkCompute(costs: []const FuncCost, visiting: []bool, fi: usize, caller_live: u32, acc: *Accum) void {
    if (visiting[fi]) return;
    visiting[fi] = true;
    defer visiting[fi] = false;

    const c = &costs[fi];
    acc.peak_scalars = @max(acc.peak_scalars, caller_live +| c.own_peak);
    acc.alu_ops +|= c.alu_ops;
    acc.mem_ops +|= c.mem_ops;
    for (c.calls.items) |cs| {
        const base_live = caller_live +| (cs.live_at_call -| cs.overlap_scalars);
        walkCompute(costs, visiting, cs.callee, base_live, acc);
    }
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

    for (funcs, 0..) |f, fi| {
        if (!f.is_compute) continue;
        var acc: Accum = .{};
        walkCompute(costs, visiting, fi, 0, &acc);
        try rep.compute_costs.append(gpa, .{
            .name = try rep.dupeOwned(gpa, f.name),
            .peak_live_scalars = acc.peak_scalars,
            .alu_ops = acc.alu_ops,
            .mem_ops = acc.mem_ops,
        });
        if (acc.peak_scalars > MAX_COMPUTE_LIVE_SCALARS) {
            try addDiagFn(
                gpa,
                rep,
                .compute_reg_pressure,
                .warning,
                f.loc,
                "@compute '{s}' has estimated peak live scalar pressure {d} (budget <= {d}; alu={d}, mem={d}; risk of GPU occupancy cliff)",
                .{ f.name, acc.peak_scalars, MAX_COMPUTE_LIVE_SCALARS, acc.alu_ops, acc.mem_ops },
            );
        }
    }
}
