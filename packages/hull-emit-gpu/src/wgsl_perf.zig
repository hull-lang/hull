//! Pure Layer 1 Static WGSL Fragment-Cost & Loop-Hazard Analyzer (`wgsl_perf.zig`).
//! Zero external dependencies (imports ONLY `std`, `wgsl_layout.zig`, `wgsl_bindings.zig`).
//! Computes transitive fragment texture tap budgets (`frag_tap_budget`), flags heavy
//! matrix multiplications inside fragment loops (`frag_loop_mat_mul`), and flags
//! implicit-derivative or high-tap texture samples inside loops (`frag_loop_sample`).

const std = @import("std");
const layout = @import("wgsl_layout.zig");
const bnd = @import("wgsl_bindings.zig");

const Token = layout.Token;
const Loc = layout.Loc;
const StructInfo = layout.StructInfo;
const StrMap = std.StringHashMapUnmanaged([]const u8);
const StructMap = std.StringHashMapUnmanaged(StructInfo);

pub const MAX_FRAG_UNCONDITIONAL_TAPS: u32 = 16;
pub const MAX_FRAG_TOTAL_TAPS: u32 = 28;
pub const MAX_FRAG_UNCOND_LOOP_SAMPLES: u32 = 4;

pub const FragCostMeta = struct { name: []const u8, unconditional_taps: u32, total_taps: u32, loop_samples: u32 };
const CallSite = struct { callee: usize, in_branch: bool, in_loop: bool };
const DerivTapSite = struct { name: []const u8, loc: Loc, in_loop: bool };
const MatMulSite = struct { loc: Loc, in_loop: bool };

const FuncPerf = struct {
    taps_plain: u32 = 0, taps_branch: u32 = 0, taps_loop: u32 = 0, taps_branch_loop: u32 = 0,
    calls: std.ArrayList(CallSite) = .empty,
    deriv_taps: std.ArrayList(DerivTapSite) = .empty,
    mat_muls: std.ArrayList(MatMulSite) = .empty,
    fn deinit(self: *FuncPerf, gpa: std.mem.Allocator) void { self.calls.deinit(gpa); self.deriv_taps.deinit(gpa); self.mat_muls.deinit(gpa); }
};

const TypeCtx = struct {
    locals: ?*const StrMap,
    globals: *const StrMap,
    aliases: *const StrMap,
    structs: *const StructMap,

    fn varType(self: TypeCtx, name: []const u8) ?[]const u8 {
        if (self.locals) |l| if (l.get(name)) |v| return v;
        return self.globals.get(name);
    }

    fn fieldType(self: TypeCtx, base: []const u8, field: []const u8) ?[]const u8 {
        const bty = self.varType(base) orelse return null;
        const lay = layout.resolveTypeLayoutDepth(bty, self.aliases, self.structs, 0) orelse return null;
        if (lay.struct_name.len == 0) return null;
        const st = self.structs.get(lay.struct_name) orelse return null;
        for (st.members) |m| if (std.mem.eql(u8, m.name, field)) return m.type_str;
        return null;
    }

    fn isHeavyMat(self: TypeCtx, raw: []const u8, depth: u8) bool {
        if (depth > 8) return false;
        const t = std.mem.trim(u8, raw, " \t\r\n");
        if (t.len == 0) return false;
        if (self.aliases.get(t)) |target| return self.isHeavyMat(target, depth + 1);
        if (!std.mem.startsWith(u8, t, "mat") or t.len < 6 or t[4] != 'x') return false;
        const cols: u8 = t[3] -| '0';
        const rows: u8 = t[5] -| '0';
        if (cols < 2 or cols > 4 or rows < 2 or rows > 4 or (cols < 3 and rows < 3)) return false;
        if (t.len == 7 and (t[6] == 'f' or t[6] == 'h')) return true;
        return t.len > 6 and t[6] == '<' and t[t.len - 1] == '>';
    }
};

fn isTextureTap(name: []const u8) bool {
    const fns = [_][]const u8{
        "textureSample", "textureSampleLevel", "textureSampleGrad", "textureSampleBias",
        "textureSampleCompare", "textureSampleCompareLevel", "textureLoad",
    };
    for (fns) |f| if (std.mem.eql(u8, name, f)) return true;
    return false;
}

fn isImplicitDerivSample(name: []const u8) bool {
    return std.mem.eql(u8, name, "textureSample") or
        std.mem.eql(u8, name, "textureSampleCompare") or
        std.mem.eql(u8, name, "textureSampleBias");
}

fn isDot(t: Token) bool {
    return t.kind == .punct and std.mem.eql(u8, t.text, ".");
}

fn findOpenDelim(toks: []const Token, close_idx: usize, min_idx: usize, open_k: layout.TokKind, close_k: layout.TokKind) ?usize {
    var depth: usize = 0;
    var i = close_idx;
    while (true) {
        if (toks[i].kind == close_k) depth += 1 else if (toks[i].kind == open_k) {
            depth -= 1;
            if (depth == 0) return i;
        }
        if (i == min_idx) break;
        i -= 1;
    }
    return null;
}

fn leftIsHeavyMatrix(wgsl: []const u8, toks: []const Token, mul: usize, min: usize, ctx: TypeCtx) bool {
    if (mul <= min) return false;
    const prev = toks[mul - 1];
    if (prev.kind == .ident) {
        if (mul >= min + 3 and isDot(toks[mul - 2]) and toks[mul - 3].kind == .ident) {
            const fty = ctx.fieldType(toks[mul - 3].text, prev.text) orelse return false;
            return ctx.isHeavyMat(fty, 0);
        }
        return ctx.isHeavyMat(ctx.varType(prev.text) orelse return false, 0);
    }
    if (prev.kind == .r_paren) {
        const lp = findOpenDelim(toks, mul - 1, min, .l_paren, .r_paren) orelse return false;
        if (lp <= min) return false;
        if (toks[lp - 1].kind == .ident) return ctx.isHeavyMat(toks[lp - 1].text, 0);
        if (toks[lp - 1].kind == .gt) {
            const lt = findOpenDelim(toks, lp - 1, min, .lt, .gt) orelse return false;
            if (lt > min and toks[lt - 1].kind == .ident) return ctx.isHeavyMat(layout.parseTypeSpan(wgsl, toks, lt - 1).text, 0);
        }
    }
    return false;
}

fn rightIsHeavyMatrix(wgsl: []const u8, toks: []const Token, mul: usize, max: usize, ctx: TypeCtx) bool {
    var rhs = mul + 1;
    if (rhs < max and toks[rhs].kind == .eq) rhs += 1;
    if (rhs >= max or toks[rhs].kind != .ident) return false;
    if (rhs + 2 < max and isDot(toks[rhs + 1]) and toks[rhs + 2].kind == .ident) {
        const fty = ctx.fieldType(toks[rhs].text, toks[rhs + 2].text) orelse return false;
        return ctx.isHeavyMat(fty, 0);
    }
    const tsp = layout.parseTypeSpan(wgsl, toks, rhs);
    if (tsp.next < max and toks[tsp.next].kind == .l_paren) return ctx.isHeavyMat(tsp.text, 0);
    return ctx.isHeavyMat(ctx.varType(toks[rhs].text) orelse return false, 0);
}

fn recordDeclType(gpa: std.mem.Allocator, wgsl: []const u8, toks: []const Token, j: usize, limit: usize, ctx: TypeCtx, dst: *StrMap) !usize {
    if (j + 2 >= limit or toks[j].kind != .ident) return j;
    const vname = toks[j].text;
    if (toks[j + 1].kind == .colon) {
        const tsp = layout.parseTypeSpan(wgsl, toks, j + 2);
        if (tsp.text.len > 0) try dst.put(gpa, vname, tsp.text);
        return tsp.next;
    }
    if (toks[j + 1].kind == .eq) {
        const rhs = j + 2;
        if (rhs + 2 < limit and toks[rhs].kind == .ident and isDot(toks[rhs + 1]) and toks[rhs + 2].kind == .ident) {
            if (ctx.fieldType(toks[rhs].text, toks[rhs + 2].text)) |fty| try dst.put(gpa, vname, fty);
        } else if (toks[rhs].kind == .ident) {
            const tsp = layout.parseTypeSpan(wgsl, toks, rhs);
            if (tsp.next < limit and toks[tsp.next].kind == .l_paren) {
                if (ctx.isHeavyMat(tsp.text, 0) or ctx.structs.contains(tsp.text)) try dst.put(gpa, vname, tsp.text);
            } else if (ctx.varType(toks[rhs].text)) |vty| {
                try dst.put(gpa, vname, vty);
            }
        }
    }
    return j;
}

fn collectGlobalTypes(gpa: std.mem.Allocator, wgsl: []const u8, toks: []const Token, aliases: *const StrMap, structs: *const StructMap, globals: *StrMap) !void {
    const ctx: TypeCtx = .{ .locals = null, .globals = globals, .aliases = aliases, .structs = structs };
    var i: usize = 0;
    while (i < toks.len) {
        if (toks[i].kind == .l_brace) {
            i = (layout.findClose(toks, i, .l_brace, .r_brace) orelse break) + 1;
            continue;
        }
        if (toks[i].kind == .ident and (std.mem.eql(u8, toks[i].text, "var") or
            std.mem.eql(u8, toks[i].text, "const") or std.mem.eql(u8, toks[i].text, "override")))
        {
            var j = i + 1;
            if (j < toks.len and toks[j].kind == .lt) j = (layout.findClose(toks, j, .lt, .gt) orelse j) + 1;
            const next = try recordDeclType(gpa, wgsl, toks, j, toks.len, ctx, globals);
            if (next > j) { i = next; continue; }
        }
        i += 1;
    }
}

fn analyzeFuncBody(gpa: std.mem.Allocator, wgsl: []const u8, toks: []const Token, f: bnd.FuncSpan, fn_index: *const std.StringHashMapUnmanaged(usize), gctx: TypeCtx, out: *FuncPerf) !void {
    var locals: StrMap = .empty;
    defer locals.deinit(gpa);
    const ctx: TypeCtx = .{ .locals = &locals, .globals = gctx.globals, .aliases = gctx.aliases, .structs = gctx.structs };

    if (f.fn_kw + 2 < f.body_l and toks[f.fn_kw + 2].kind == .l_paren) {
        const rp = layout.findClose(toks, f.fn_kw + 2, .l_paren, .r_paren) orelse f.body_l;
        var p = f.fn_kw + 3;
        while (p + 2 < rp) : (p += 1) {
            if (toks[p].kind == .ident and toks[p + 1].kind == .colon) {
                const tsp = layout.parseTypeSpan(wgsl, toks, p + 2);
                if (tsp.text.len > 0) try locals.put(gpa, toks[p].text, tsp.text);
                p = tsp.next -| 1;
            }
        }
    }

    const Frame = struct { in_branch: bool, in_loop: bool };
    var frames: std.ArrayList(Frame) = .empty;
    defer frames.deinit(gpa);
    try frames.append(gpa, .{ .in_branch = false, .in_loop = false });

    var pend_branch = false;
    var pend_loop = false;
    var i = f.body_l + 1;
    while (i < f.body_r) : (i += 1) {
        const t = toks[i];
        if (t.kind == .l_brace) {
            const top = frames.items[frames.items.len - 1];
            try frames.append(gpa, .{ .in_branch = top.in_branch or pend_branch, .in_loop = top.in_loop or pend_loop });
            pend_branch = false; pend_loop = false;
            continue;
        }
        if (t.kind == .r_brace) { if (frames.items.len > 1) _ = frames.pop(); continue; }
        if (t.kind == .punct and std.mem.eql(u8, t.text, "*")) {
            if (leftIsHeavyMatrix(wgsl, toks, i, f.body_l + 1, ctx) or rightIsHeavyMatrix(wgsl, toks, i, f.body_r, ctx))
                try out.mat_muls.append(gpa, .{ .loc = t.loc(), .in_loop = frames.items[frames.items.len - 1].in_loop });
            continue;
        }
        if (t.kind != .ident) continue;
        if (std.mem.eql(u8, t.text, "if") or std.mem.eql(u8, t.text, "else") or std.mem.eql(u8, t.text, "switch")) { pend_branch = true; continue; }
        if (std.mem.eql(u8, t.text, "for") or std.mem.eql(u8, t.text, "while") or std.mem.eql(u8, t.text, "loop")) { pend_loop = true; continue; }
        if (std.mem.eql(u8, t.text, "let") or std.mem.eql(u8, t.text, "var") or std.mem.eql(u8, t.text, "const")) {
            var j = i + 1;
            if (j < f.body_r and toks[j].kind == .lt) j = (layout.findClose(toks, j, .lt, .gt) orelse j) + 1;
            _ = try recordDeclType(gpa, wgsl, toks, j, f.body_r, ctx, &locals);
            continue;
        }
        if ((i > f.body_l and isDot(toks[i - 1])) or i + 1 >= f.body_r or toks[i + 1].kind != .l_paren) continue;
        const top = frames.items[frames.items.len - 1];
        if (isTextureTap(t.text)) {
            if (top.in_branch and top.in_loop) out.taps_branch_loop += 1
            else if (top.in_branch) out.taps_branch += 1
            else if (top.in_loop) out.taps_loop += 1
            else out.taps_plain += 1;
            if (isImplicitDerivSample(t.text)) try out.deriv_taps.append(gpa, .{ .name = t.text, .loc = t.loc(), .in_loop = top.in_loop });
        } else if (fn_index.get(t.text)) |callee| {
            try out.calls.append(gpa, .{ .callee = callee, .in_branch = top.in_branch, .in_loop = top.in_loop });
        }
    }
}

const Accum = struct { uncond_taps: u32 = 0, total_taps: u32 = 0, loop_samples: u32 = 0, uncond_loop_samples: u32 = 0 };
const WalkState = struct {
    perfs: []const FuncPerf,
    visiting: []bool,
    reported_mat: *std.AutoHashMapUnmanaged(usize, void),
    reported_samp: *std.AutoHashMapUnmanaged(usize, void),
};

fn walkFragment(gpa: std.mem.Allocator, ws: WalkState, fi: usize, in_branch: bool, in_loop: bool, acc: *Accum, rep: anytype, addDiagFn: anytype) !void {
    if (ws.visiting[fi]) return;
    ws.visiting[fi] = true;
    defer ws.visiting[fi] = false;

    const p = &ws.perfs[fi];
    acc.total_taps += p.taps_plain + p.taps_branch + p.taps_loop + p.taps_branch_loop;
    if (!in_branch) acc.uncond_taps += p.taps_plain + p.taps_loop;
    acc.loop_samples += p.taps_loop + p.taps_branch_loop + if (in_loop) (p.taps_plain + p.taps_branch) else 0;
    if (!in_branch) acc.uncond_loop_samples += p.taps_loop + if (in_loop) p.taps_plain else 0;

    for (p.mat_muls.items) |mm| {
        if ((in_loop or mm.in_loop) and !ws.reported_mat.contains(mm.loc.offset)) {
            try ws.reported_mat.put(gpa, mm.loc.offset, {});
            try addDiagFn(gpa, rep, .frag_loop_mat_mul, .warning, mm.loc, "matrix multiplication inside @fragment loop (hoist linear step outside loop)", .{});
        }
    }
    for (p.deriv_taps.items) |dt| {
        if ((in_loop or dt.in_loop) and !ws.reported_samp.contains(dt.loc.offset)) {
            try ws.reported_samp.put(gpa, dt.loc.offset, {});
            try addDiagFn(gpa, rep, .frag_loop_sample, .warning, dt.loc, "implicit-derivative '{s}' inside @fragment loop blocks early-out (use textureSampleLevel/textureSampleGrad)", .{dt.name});
        }
    }
    for (p.calls.items) |cs| try walkFragment(gpa, ws, cs.callee, in_branch or cs.in_branch, in_loop or cs.in_loop, acc, rep, addDiagFn);
}

pub fn checkFragmentPerf(
    gpa: std.mem.Allocator,
    wgsl: []const u8,
    toks: []const Token,
    aliases: *const StrMap,
    structs: *const StructMap,
    funcs: []const bnd.FuncSpan,
    rep: anytype,
    addDiagFn: anytype,
) !void {
    var has_frag = false;
    for (funcs) |f| if (f.is_fragment) { has_frag = true; break; };
    if (!has_frag) return;

    var globals: StrMap = .empty;
    defer globals.deinit(gpa);
    try collectGlobalTypes(gpa, wgsl, toks, aliases, structs, &globals);

    var fn_index: std.StringHashMapUnmanaged(usize) = .empty;
    defer fn_index.deinit(gpa);
    for (funcs, 0..) |f, fi| try fn_index.put(gpa, f.name, fi);

    const perfs = try gpa.alloc(FuncPerf, funcs.len);
    for (perfs) |*p| p.* = .{};
    defer {
        for (perfs) |*p| p.deinit(gpa);
        gpa.free(perfs);
    }
    const gctx: TypeCtx = .{ .locals = null, .globals = &globals, .aliases = aliases, .structs = structs };
    for (funcs, 0..) |f, fi| try analyzeFuncBody(gpa, wgsl, toks, f, &fn_index, gctx, &perfs[fi]);

    const visiting = try gpa.alloc(bool, funcs.len);
    defer gpa.free(visiting);
    @memset(visiting, false);
    var reported_mat: std.AutoHashMapUnmanaged(usize, void) = .empty;
    defer reported_mat.deinit(gpa);
    var reported_samp: std.AutoHashMapUnmanaged(usize, void) = .empty;
    defer reported_samp.deinit(gpa);
    const ws: WalkState = .{ .perfs = perfs, .visiting = visiting, .reported_mat = &reported_mat, .reported_samp = &reported_samp };

    for (funcs, 0..) |f, fi| {
        if (!f.is_fragment) continue;
        var acc: Accum = .{};
        try walkFragment(gpa, ws, fi, false, false, &acc, rep, addDiagFn);
        try rep.frag_costs.append(gpa, .{
            .name = try rep.dupeOwned(gpa, f.name),
            .unconditional_taps = acc.uncond_taps,
            .total_taps = acc.total_taps,
            .loop_samples = acc.loop_samples,
        });
        if (acc.uncond_taps > MAX_FRAG_UNCONDITIONAL_TAPS) {
            try addDiagFn(gpa, rep, .frag_tap_budget, .warning, f.loc, "@fragment '{s}' has {d} unconditional texture taps (budget <= {d}; total={d})", .{ f.name, acc.uncond_taps, MAX_FRAG_UNCONDITIONAL_TAPS, acc.total_taps });
        } else if (acc.total_taps > MAX_FRAG_TOTAL_TAPS) {
            try addDiagFn(gpa, rep, .frag_tap_budget, .warning, f.loc, "@fragment '{s}' has {d} total static texture taps (budget <= {d}; unconditional={d})", .{ f.name, acc.total_taps, MAX_FRAG_TOTAL_TAPS, acc.uncond_taps });
        }
        if (acc.uncond_loop_samples > MAX_FRAG_UNCOND_LOOP_SAMPLES) {
            try addDiagFn(gpa, rep, .frag_loop_sample, .warning, f.loc, "@fragment '{s}' has {d} unconditional texture taps inside loops (budget <= {d})", .{ f.name, acc.uncond_loop_samples, MAX_FRAG_UNCOND_LOOP_SAMPLES });
        }
    }
}
