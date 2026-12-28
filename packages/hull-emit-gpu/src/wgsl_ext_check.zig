//! Pure Layer 1 WGSL Extension (`enable f16;`, `enable subgroups;`) and
//! per-entry-point `var<workgroup>` SRAM Byte-Budget Static Verifier.
//! Enforced by `build.zig`: imports ONLY `std` and local `wgsl_layout.zig`.

const std = @import("std");
const layout = @import("wgsl_layout.zig");
const wconsts = @import("wgsl_consts.zig");

const Token = layout.Token;
const StructInfo = layout.StructInfo;
const StrMap = std.StringHashMapUnmanaged([]const u8);
const StructMap = std.StringHashMapUnmanaged(StructInfo);
pub const ConstMap = wconsts.ConstMap;

/// WebGPU Core default `maxComputeWorkgroupStorageSize` (16 KiB).
pub const MAX_WORKGROUP_STORAGE_BYTES: u32 = 16384;

pub const ExtSummary = struct {
    has_f16: bool = false,
    has_subgroups: bool = false,
    workgroup_bytes: u32 = 0,
};

const WgVar = struct { name: []const u8, size_aligned16: u32, loc: layout.Loc };
const FnBody = struct { name: []const u8, is_compute: bool, body_l: usize, body_r: usize };

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

pub fn isF16TypeIdent(name: []const u8) bool {
    if (eql(name, "f16") or eql(name, "vec2h") or eql(name, "vec3h") or eql(name, "vec4h")) return true;
    if (name.len == 7 and std.mem.startsWith(u8, name, "mat") and name[4] == 'x' and name[6] == 'h') {
        const c = name[3];
        const r = name[5];
        return c >= '2' and c <= '4' and r >= '2' and r <= '4';
    }
    return false;
}

pub fn isSubgroupBuiltin(name: []const u8) bool {
    const fns = [_][]const u8{
        "subgroupAdd",           "subgroupExclusiveAdd",  "subgroupInclusiveAdd",
        "subgroupMul",           "subgroupExclusiveMul",  "subgroupInclusiveMul",
        "subgroupMin",           "subgroupMax",           "subgroupAnd",
        "subgroupOr",            "subgroupXor",           "subgroupBroadcast",
        "subgroupBroadcastFirst","subgroupShuffle",       "subgroupShuffleXor",
        "subgroupShuffleUp",     "subgroupShuffleDown",   "subgroupBallot",
        "subgroupAll",           "subgroupAny",           "subgroupElect",
        "quadBroadcast",         "quadSwapX",             "quadSwapY",
        "quadSwapDiagonal",
    };
    for (fns) |f| if (eql(name, f)) return true;
    return false;
}

/// Resolves a workgroup type's byte size & alignment, evaluating constant array expressions even inside structs.
fn resolveWgTypeLayout(raw: []const u8, aliases: *const StrMap, structs: *const StructMap, consts: *const ConstMap, depth: u8) ?struct { size: u32, align_bytes: u32 } {
    if (depth > 8) return null;
    const t = std.mem.trim(u8, raw, " \t\r\n");
    if (t.len == 0) return null;
    if (aliases.get(t)) |target| return resolveWgTypeLayout(target, aliases, structs, consts, depth + 1);
    if (std.mem.indexOfScalar(u8, t, '<')) |lt| {
        if (t[t.len - 1] == '>' and eql(std.mem.trim(u8, t[0..lt], " \t"), "array")) {
            const inner = std.mem.trim(u8, t[lt + 1 .. t.len - 1], " \t");
            const parts = layout.splitTopComma(inner);
            const elem = resolveWgTypeLayout(parts.a, aliases, structs, consts, depth + 1) orelse return null;
            const stride = layout.roundUp(@max(elem.align_bytes, 1), elem.size);
            if (parts.b) |cnt_s| {
                const cnt_i = wconsts.evalConstExpr(cnt_s, consts) orelse return null;
                if (cnt_i <= 0) return null;
                const cnt: u32 = std.math.cast(u32, cnt_i) orelse std.math.maxInt(u32);
                return .{ .size = stride *| cnt, .align_bytes = elem.align_bytes };
            }
            return .{ .size = 0, .align_bytes = elem.align_bytes };
        }
    }
    if (structs.get(t)) |st| {
        var off: u32 = 0;
        var max_a: u32 = 1;
        for (st.members) |m| {
            const ml = resolveWgTypeLayout(m.type_str, aliases, structs, consts, depth + 1) orelse return null;
            const ma = @max(ml.align_bytes, 1);
            if (ma > max_a) max_a = ma;
            off = layout.roundUp(ma, off) +| ml.size;
        }
        return .{ .size = layout.roundUp(max_a, off), .align_bytes = max_a };
    }
    const lay = layout.resolveTypeLayoutDepth(t, aliases, structs, 0) orelse return null;
    return .{ .size = lay.size, .align_bytes = lay.align_bytes };
}

pub fn checkExtensionsAndWorkgroup(
    gpa: std.mem.Allocator,
    wgsl: []const u8,
    toks: []const Token,
    aliases: *const StrMap,
    structs: *const StructMap,
    consts: *const ConstMap,
    rep: anytype,
    addDiagFn: anytype,
) !ExtSummary {
    var summary: ExtSummary = .{};
    var user_fns: std.StringHashMapUnmanaged(usize) = .{};
    defer user_fns.deinit(gpa);
    var wg_vars: std.ArrayList(WgVar) = .empty;
    defer wg_vars.deinit(gpa);
    var fn_bodies: std.ArrayList(FnBody) = .empty;
    defer fn_bodies.deinit(gpa);

    // Pass 1: collect `enable`, `var<workgroup>`, and `fn` bodies.
    var depth: usize = 0;
    var i: usize = 0;
    var pending_compute = false;
    while (i < toks.len) {
        const t = toks[i];
        if (t.kind == .l_brace) {
            depth += 1;
            i += 1;
            continue;
        }
        if (t.kind == .r_brace) {
            depth -|= 1;
            i += 1;
            continue;
        }
        if (depth == 0 and t.kind == .at and i + 1 < toks.len and toks[i + 1].kind == .ident) {
            if (eql(toks[i + 1].text, "compute")) pending_compute = true;
            i += 2;
            continue;
        }
        if (depth == 0 and t.kind == .ident and eql(t.text, "enable")) {
            pending_compute = false;
            i += 1;
            while (i < toks.len and toks[i].kind != .semi) : (i += 1) {
                if (toks[i].kind == .ident) {
                    if (eql(toks[i].text, "f16")) summary.has_f16 = true;
                    if (eql(toks[i].text, "subgroups")) summary.has_subgroups = true;
                }
            }
            if (i < toks.len and toks[i].kind == .semi) i += 1;
            continue;
        }
        if (depth == 0 and t.kind == .ident and eql(t.text, "var")) {
            pending_compute = false;
            var is_wg = false;
            var j = i + 1;
            if (j < toks.len and toks[j].kind == .lt) {
                const gt = layout.findClose(toks, j, .lt, .gt) orelse j;
                for (toks[j + 1 .. gt]) |at| if (at.kind == .ident and eql(at.text, "workgroup")) {
                    is_wg = true;
                };
                j = gt + 1;
            }
            if (is_wg and j + 2 < toks.len and toks[j].kind == .ident and toks[j + 1].kind == .colon) {
                const tsp = layout.parseTypeSpan(wgsl, toks, j + 2);
                const sz = if (resolveWgTypeLayout(tsp.text, aliases, structs, consts, 0)) |wl| wl.size else 0;
                // WebGPU compute pipeline validation rounds each workgroup variable size up to 16 bytes.
                const aligned16 = layout.roundUp(16, sz);
                try wg_vars.append(gpa, .{ .name = toks[j].text, .size_aligned16 = aligned16, .loc = t.loc() });
                i = tsp.next;
                continue;
            }
        }
        if (depth == 0 and t.kind == .ident and eql(t.text, "fn") and i + 1 < toks.len and toks[i + 1].kind == .ident) {
            const fname = toks[i + 1].text;
            const is_comp = pending_compute;
            pending_compute = false;
            var j = i + 2;
            while (j < toks.len and toks[j].kind != .l_brace) : (j += 1) {}
            if (j < toks.len) {
                const rb = layout.findClose(toks, j, .l_brace, .r_brace) orelse toks.len - 1;
                try user_fns.put(gpa, fname, fn_bodies.items.len);
                try fn_bodies.append(gpa, .{ .name = fname, .is_compute = is_comp, .body_l = j, .body_r = rb });
                i = rb + 1;
                continue;
            }
        }
        if (depth == 0 and t.kind == .semi) pending_compute = false;
        i += 1;
    }

    // Compute per-compute-entry-point reachable workgroup storage (or module sum if no @compute).
    var max_wg: u32 = 0;
    var max_loc: layout.Loc = if (wg_vars.items.len > 0) wg_vars.items[0].loc else .{ .offset = 0, .line = 1, .col = 1 };
    var has_compute_ep = false;
    if (wg_vars.items.len > 0) {
        var visited_fn = try gpa.alloc(bool, fn_bodies.items.len);
        defer gpa.free(visited_fn);
        var used_wg = try gpa.alloc(bool, wg_vars.items.len);
        defer gpa.free(used_wg);
        var stack: std.ArrayList(usize) = .empty;
        defer stack.deinit(gpa);

        for (fn_bodies.items, 0..) |fb, fi| {
            if (!fb.is_compute) continue;
            has_compute_ep = true;
            @memset(visited_fn, false);
            @memset(used_wg, false);
            stack.clearRetainingCapacity();
            visited_fn[fi] = true;
            try stack.append(gpa, fi);
            while (stack.items.len > 0) {
                const cur = stack.pop().?;
                const body = fn_bodies.items[cur];
                var shadowed: std.ArrayList(struct { name: []const u8, depth: usize }) = .empty;
                defer shadowed.deinit(gpa);
                var bdepth: usize = 0;
                var for_hdr_end: usize = 0;
                var ti = body.body_l;
                while (ti <= body.body_r and ti < toks.len) : (ti += 1) {
                    if (toks[ti].kind == .l_brace) {
                        bdepth += 1;
                        continue;
                    }
                    if (toks[ti].kind == .r_brace) {
                        while (shadowed.items.len > 0 and shadowed.items[shadowed.items.len - 1].depth >= bdepth) _ = shadowed.pop();
                        bdepth -|= 1;
                        continue;
                    }
                    if (toks[ti].kind != .ident) continue;
                    const id = toks[ti].text;
                    if (eql(id, "for") and ti + 1 < toks.len and toks[ti + 1].kind == .l_paren) {
                        for_hdr_end = layout.findClose(toks, ti + 1, .l_paren, .r_paren) orelse ti + 1;
                        continue;
                    }
                    if ((eql(id, "let") or eql(id, "var") or eql(id, "const")) and ti + 1 < toks.len) {
                        var ni = ti + 1;
                        if (toks[ni].kind == .lt) ni = (layout.findClose(toks, ni, .lt, .gt) orelse ni) + 1;
                        if (ni < toks.len and toks[ni].kind == .ident) {
                            const scope_d = if (ti < for_hdr_end) bdepth + 1 else bdepth;
                            try shadowed.append(gpa, .{ .name = toks[ni].text, .depth = scope_d });
                            ti = ni;
                            continue;
                        }
                    }
                    if (ti > 0 and toks[ti - 1].kind == .punct and eql(toks[ti - 1].text, ".")) continue;
                    var is_sh = false;
                    for (shadowed.items) |sh| if (eql(sh.name, id)) {
                        is_sh = true;
                        break;
                    };
                    if (!is_sh) {
                        for (wg_vars.items, 0..) |wv, wi| if (eql(wv.name, id)) {
                            used_wg[wi] = true;
                        };
                    }
                    if (ti + 1 < toks.len and toks[ti + 1].kind == .l_paren) {
                        if (user_fns.get(id)) |callee| if (!visited_fn[callee]) {
                            visited_fn[callee] = true;
                            try stack.append(gpa, callee);
                        };
                    }
                }
            }
            var ep_bytes: u32 = 0;
            var ep_loc: ?layout.Loc = null;
            for (wg_vars.items, 0..) |wv, wi| if (used_wg[wi]) {
                ep_bytes +|= wv.size_aligned16;
                if (ep_loc == null) ep_loc = wv.loc;
            };
            if (ep_bytes > max_wg) {
                max_wg = ep_bytes;
                if (ep_loc) |l| max_loc = l;
            }
        }
        if (!has_compute_ep) {
            for (wg_vars.items) |wv| max_wg +|= wv.size_aligned16;
        }
    }
    summary.workgroup_bytes = max_wg;
    if (summary.workgroup_bytes > MAX_WORKGROUP_STORAGE_BYTES) {
        try addDiagFn(
            gpa, rep, .workgroup_storage_limit, .warning, max_loc,
            "entry point uses {d}B of var<workgroup> storage (exceeds WebGPU Core default 16384B; request higher maxComputeWorkgroupStorageSize or shrink tiles)",
            .{summary.workgroup_bytes},
        );
    }

    // Pass 2: verify `enable f16;` (types + `h` literals) and `enable subgroups;` (builtins + `@builtin(subgroup_*)`).
    var reported_f16 = false;
    var reported_sg = false;
    var k: usize = 0;
    while (k < toks.len) : (k += 1) {
        const t = toks[k];
        if (t.kind == .ident and eql(t.text, "enable")) {
            while (k < toks.len and toks[k].kind != .semi) : (k += 1) {}
            continue;
        }
        // f16 numeric literal (e.g. `1.0h`, `0h`)
        if (!summary.has_f16 and !reported_f16 and t.kind == .number and t.text.len > 1 and t.text[t.text.len - 1] == 'h') {
            reported_f16 = true;
            try addDiagFn(gpa, rep, .missing_enable_f16, .err, t.loc(), "f16 literal '{s}' requires top-level `enable f16;` directive", .{t.text});
            continue;
        }
        // `@builtin(subgroup_invocation_id)` / `@builtin(subgroup_size)`
        if (!summary.has_subgroups and !reported_sg and t.kind == .at and k + 3 < toks.len and
            toks[k + 1].kind == .ident and eql(toks[k + 1].text, "builtin") and toks[k + 2].kind == .l_paren and toks[k + 3].kind == .ident)
        {
            const bname = toks[k + 3].text;
            if (eql(bname, "subgroup_invocation_id") or eql(bname, "subgroup_size")) {
                reported_sg = true;
                try addDiagFn(gpa, rep, .missing_enable_subgroups, .err, toks[k + 3].loc(), "@builtin({s}) requires top-level `enable subgroups;` directive", .{bname});
                continue;
            }
        }
        if (t.kind != .ident) continue;
        if (k > 0 and toks[k - 1].kind == .punct and eql(toks[k - 1].text, ".")) continue;
        if (k > 0 and toks[k - 1].kind == .ident and eql(toks[k - 1].text, "fn")) continue;
        if (k + 1 < toks.len and toks[k + 1].kind == .colon) continue;

        if (!summary.has_f16 and !reported_f16 and isF16TypeIdent(t.text)) {
            reported_f16 = true;
            try addDiagFn(gpa, rep, .missing_enable_f16, .err, t.loc(), "type '{s}' requires top-level `enable f16;` directive", .{t.text});
        }
        if (!summary.has_subgroups and !reported_sg and isSubgroupBuiltin(t.text) and
            !user_fns.contains(t.text) and k + 1 < toks.len and toks[k + 1].kind == .l_paren)
        {
            reported_sg = true;
            try addDiagFn(gpa, rep, .missing_enable_subgroups, .err, t.loc(), "builtin '{s}' requires top-level `enable subgroups;` directive", .{t.text});
        }
    }
    return summary;
}
