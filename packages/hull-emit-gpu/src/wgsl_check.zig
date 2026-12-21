//! Pure Layer 1 `5 ms` Offline Static WGSL Validator (`wgsl_check.zig`).
//! Zero external dependencies (imports ONLY `std` and local `wgsl_layout.zig`). Checks:
//! 1. Balanced delimiters (`()`, `{}`, `[]`), valid shader entry points (`@vertex`,
//!    `@fragment`, `@compute` + `@workgroup_size`), and duplicate `@group(g) @binding(b)`.
//! 2. `derivative_uniformity` static check: detects `dpdx*`, `dpdy*`, `fwidth*`,
//!    `textureSample`, `textureSampleCompare`, and `textureSampleBias` inside non-uniform
//!    `if`/`else`/`for`/`while`/`loop`/`switch` blocks (respecting `diagnostic(off, derivative_uniformity)`).
//! 3. `var<uniform>` / `var<storage>` struct & array alignment rules via `wgsl_layout.zig`.

const std = @import("std");
const layout = @import("wgsl_layout.zig");
const bnd_chk = @import("wgsl_bindings.zig");
const perf_chk = @import("wgsl_perf.zig");

pub const TypeLayout = layout.TypeLayout;
pub const StructInfo = layout.StructInfo;
pub const resolveTypeLayout = layout.resolveTypeLayout;

const Token = layout.Token;
const TokKind = layout.TokKind;
const findClose = layout.findClose;

pub const Severity = enum { err, warning };

pub const Code = enum {
    unbalanced_delimiter, invalid_entry_point, duplicate_entry_point, missing_workgroup_size,
    duplicate_binding, duplicate_struct, derivative_uniformity, uniform_array_stride,
    uniform_runtime_array, storage_runtime_array_position, uniform_struct_align, invalid_align_attr,
    invalid_binding_attr, reserved_word, storage_buffer_limit, storage_texture_limit, uniform_buffer_limit,
    unsupported_storage_texture_access, frag_tap_budget, frag_loop_mat_mul, frag_loop_sample,
};

pub const EntryPointMeta = struct { name: []const u8, stage: []const u8 };
pub const BindingMeta = struct { name: []const u8, group: u32, binding: u32, kind: []const u8 };
pub const EntryPointBindingMeta = bnd_chk.EntryPointBindingMeta;
pub const StructMeta = struct { name: []const u8, size: u32, align_bytes: u32 };
pub const FragCostMeta = perf_chk.FragCostMeta;

pub const Diagnostic = struct {
    code: Code,
    severity: Severity = .err,
    line: u32,
    col: u32,
    byte_offset: usize,
    message: []const u8,
};

pub const CheckReport = struct {
    diagnostics: std.ArrayList(Diagnostic) = .empty,
    entry_point_list: std.ArrayList(EntryPointMeta) = .empty,
    binding_list: std.ArrayList(BindingMeta) = .empty,
    entry_point_bindings: std.ArrayList(EntryPointBindingMeta) = .empty,
    struct_list: std.ArrayList(StructMeta) = .empty,
    frag_costs: std.ArrayList(FragCostMeta) = .empty,
    owned_strings: std.ArrayList([]u8) = .empty,
    entry_points: u32 = 0,
    vertex_eps: u32 = 0,
    fragment_eps: u32 = 0,
    compute_eps: u32 = 0,
    bindings: u32 = 0,
    structs: u32 = 0,

    pub fn deinit(self: *CheckReport, gpa: std.mem.Allocator) void {
        for (self.diagnostics.items) |d| gpa.free(d.message);
        self.diagnostics.deinit(gpa);
        for (self.owned_strings.items) |s| gpa.free(s);
        self.owned_strings.deinit(gpa);
        self.entry_point_list.deinit(gpa);
        self.binding_list.deinit(gpa);
        self.entry_point_bindings.deinit(gpa);
        self.struct_list.deinit(gpa);
        self.frag_costs.deinit(gpa);
    }

    pub fn dupeOwned(self: *CheckReport, gpa: std.mem.Allocator, s: []const u8) ![]const u8 {
        const copy = try gpa.dupe(u8, s);
        errdefer gpa.free(copy);
        try self.owned_strings.append(gpa, copy);
        return copy;
    }

    pub fn isOk(self: *const CheckReport) bool {
        for (self.diagnostics.items) |d| if (d.severity == .err) return false;
        return true;
    }

    pub fn hasCode(self: *const CheckReport, code: Code) bool {
        for (self.diagnostics.items) |d| if (d.code == code) return true;
        return false;
    }
};

fn addDiag(gpa: std.mem.Allocator, rep: *CheckReport, code: Code, sev: Severity, loc: layout.Loc, comptime fmt: []const u8, args: anytype) !void {
    const msg = try std.fmt.allocPrint(gpa, fmt, args);
    errdefer gpa.free(msg);
    try rep.diagnostics.append(gpa, .{ .code = code, .severity = sev, .line = loc.line, .col = loc.col, .byte_offset = loc.offset, .message = msg });
}

fn checkDelimiters(gpa: std.mem.Allocator, toks: []const Token, rep: *CheckReport) !void {
    var stack: std.ArrayList(Token) = .empty;
    defer stack.deinit(gpa);
    for (toks) |t| {
        switch (t.kind) {
            .l_brace, .l_paren, .l_bracket => try stack.append(gpa, t),
            .r_brace, .r_paren, .r_bracket => {
                const want: TokKind = switch (t.kind) {
                    .r_brace => .l_brace,
                    .r_paren => .l_paren,
                    .r_bracket => .l_bracket,
                    else => unreachable,
                };
                if (stack.items.len == 0 or stack.items[stack.items.len - 1].kind != want) {
                    try addDiag(gpa, rep, .unbalanced_delimiter, .err, t.loc(), "unexpected closing delimiter '{s}'", .{t.text});
                } else {
                    _ = stack.pop();
                }
            },
            else => {},
        }
    }
    while (stack.items.len > 0) {
        const un = stack.pop().?;
        try addDiag(gpa, rep, .unbalanced_delimiter, .err, un.loc(), "unclosed delimiter '{s}'", .{un.text});
    }
}

fn isDerivativeCall(name: []const u8) bool {
    const fns = [_][]const u8{
        "dpdx", "dpdxCoarse", "dpdxFine", "dpdy", "dpdyCoarse", "dpdyFine",
        "fwidth", "fwidthCoarse", "fwidthFine",
        "textureSample", "textureSampleCompare", "textureSampleBias",
    };
    for (fns) |f| if (std.mem.eql(u8, name, f)) return true;
    return false;
}

fn isControlKeyword(name: []const u8) bool {
    return std.mem.eql(u8, name, "if") or std.mem.eql(u8, name, "else") or
        std.mem.eql(u8, name, "for") or std.mem.eql(u8, name, "while") or
        std.mem.eql(u8, name, "loop") or std.mem.eql(u8, name, "switch");
}

fn isDiagOffDeriv(toks: []const Token, lparen: usize) bool {
    const rp = findClose(toks, lparen, .l_paren, .r_paren) orelse return false;
    var has_off = false;
    var has_deriv = false;
    for (toks[lparen + 1 .. rp]) |t| {
        if (t.kind == .ident and std.mem.eql(u8, t.text, "off")) has_off = true;
        if (t.kind == .ident and std.mem.eql(u8, t.text, "derivative_uniformity")) has_deriv = true;
    }
    return has_off and has_deriv;
}

fn checkFunctionUniformity(
    gpa: std.mem.Allocator,
    toks: []const Token,
    body_l: usize,
    body_r: usize,
    diag_off_init: bool,
    rep: *CheckReport,
) !void {
    const Frame = struct { non_uniform: bool, diag_off: bool };
    var frames: std.ArrayList(Frame) = .empty;
    defer frames.deinit(gpa);
    try frames.append(gpa, .{ .non_uniform = false, .diag_off = diag_off_init });

    var pend_ctrl = false;
    var pend_diag_off = false;
    var i = body_l + 1;
    while (i < body_r) : (i += 1) {
        const t = toks[i];
        if (t.kind == .at and i + 2 < body_r and toks[i + 1].kind == .ident and
            std.mem.eql(u8, toks[i + 1].text, "diagnostic") and toks[i + 2].kind == .l_paren)
        {
            if (isDiagOffDeriv(toks, i + 2)) pend_diag_off = true;
            i = findClose(toks, i + 2, .l_paren, .r_paren) orelse i + 2;
            continue;
        }
        if (t.kind == .ident and isControlKeyword(t.text)) {
            pend_ctrl = true;
            continue;
        }
        if (t.kind == .l_brace) {
            const top = frames.items[frames.items.len - 1];
            try frames.append(gpa, .{
                .non_uniform = top.non_uniform or pend_ctrl,
                .diag_off = top.diag_off or pend_diag_off,
            });
            pend_ctrl = false;
            pend_diag_off = false;
            continue;
        }
        if (t.kind == .r_brace) {
            if (frames.items.len > 1) _ = frames.pop();
            continue;
        }
        if (t.kind == .ident and isDerivativeCall(t.text) and i + 1 < body_r and toks[i + 1].kind == .l_paren) {
            const top = frames.items[frames.items.len - 1];
            if (top.non_uniform and !top.diag_off) {
                try addDiag(gpa, rep, .derivative_uniformity, .err, t.loc(), "'{s}' called in non-uniform control flow (violates derivative_uniformity)", .{t.text});
            }
        }
    }
}

fn parseStructDecl(
    gpa: std.mem.Allocator,
    wgsl: []const u8,
    toks: []const Token,
    idx: usize,
    rb: usize,
    aliases: *const std.StringHashMapUnmanaged([]const u8),
    structs: *std.StringHashMapUnmanaged(StructInfo),
    rep: *CheckReport,
) !void {
    const sname = toks[idx + 1].text;
    try bnd_chk.checkReservedIdent(gpa, toks[idx + 1], rep, addDiag);
    if (structs.contains(sname)) {
        try addDiag(gpa, rep, .duplicate_struct, .err, toks[idx + 1].loc(), "duplicate struct '{s}'", .{sname});
        return;
    }
    var mems: std.ArrayList(layout.MemberInfo) = .empty;
    errdefer mems.deinit(gpa);
    var off: u32 = 0;
    var max_a: u32 = 1;
    var has_rt = false;
    var m = idx + 3;
    while (m < rb) {
        var align_attr: ?u32 = null;
        var size_attr: ?u32 = null;
        var attr_loc = toks[m].loc();
        while (m < rb and toks[m].kind == .at) {
            attr_loc = toks[m].loc();
            m += 1;
            if (m < rb and toks[m].kind == .ident) {
                const an = toks[m].text;
                m += 1;
                if (m < rb and toks[m].kind == .l_paren) {
                    const rp = findClose(toks, m, .l_paren, .r_paren) orelse rb;
                    if (m + 1 < rp) {
                        if (std.mem.eql(u8, an, "align")) align_attr = layout.parseUintTok(toks[m + 1]);
                        if (std.mem.eql(u8, an, "size")) size_attr = layout.parseUintTok(toks[m + 1]);
                    }
                    m = rp + 1;
                }
            }
        }
        if (m + 2 >= rb or toks[m].kind != .ident or toks[m + 1].kind != .colon) {
            m += 1;
            continue;
        }
        const mtok = toks[m];
        try bnd_chk.checkReservedIdent(gpa, mtok, rep, addDiag);
        const tsp = layout.parseTypeSpan(wgsl, toks, m + 2);
        const lay = layout.resolveTypeLayoutDepth(tsp.text, aliases, structs, 0);
        var ma: u32 = if (lay) |l| l.align_bytes else 4;
        const ms: u32 = if (size_attr) |sz| sz else (if (lay) |l| l.size else 4);
        if (align_attr) |aa| {
            if (!layout.isPow2(aa) or aa < ma) {
                try addDiag(gpa, rep, .invalid_align_attr, .err, attr_loc, "@align({d}) must be power of 2 and >= natural alignment {d}", .{ aa, ma });
            } else {
                ma = aa;
            }
        }
        off = layout.roundUp(ma, off);
        max_a = @max(max_a, ma);
        if (lay != null and lay.?.is_runtime_array) has_rt = true;
        try mems.append(gpa, .{ .name = mtok.text, .type_str = tsp.text, .offset = off, .align_attr = align_attr, .loc = mtok.loc() });
        off += ms;
        m = tsp.next;
        if (m < rb and toks[m].kind == .comma) m += 1;
    }
    const owned_mems = try mems.toOwnedSlice(gpa);
    const sz = layout.roundUp(max_a, off);
    try structs.put(gpa, sname, .{ .name = sname, .size = sz, .align_bytes = max_a, .has_runtime_array = has_rt, .members = owned_mems });
    try rep.struct_list.append(gpa, .{ .name = try rep.dupeOwned(gpa, sname), .size = sz, .align_bytes = max_a });
    rep.structs += 1;
}

pub fn check(gpa: std.mem.Allocator, wgsl: []const u8) !CheckReport {
    var rep: CheckReport = .{};
    errdefer rep.deinit(gpa);

    const toks = try layout.tokenize(gpa, wgsl);
    defer gpa.free(toks);
    try checkDelimiters(gpa, toks, &rep);

    var aliases: std.StringHashMapUnmanaged([]const u8) = .empty;
    defer aliases.deinit(gpa);
    try layout.collectTopLevelAliases(gpa, wgsl, toks, &aliases);
    var structs: std.StringHashMapUnmanaged(StructInfo) = .empty;
    defer {
        var it = structs.valueIterator();
        while (it.next()) |si| gpa.free(si.members);
        structs.deinit(gpa);
    }
    var bnd_decls: std.ArrayList(bnd_chk.BindingDecl) = .empty;
    defer bnd_decls.deinit(gpa);
    var fn_spans: std.ArrayList(bnd_chk.FuncSpan) = .empty;
    defer fn_spans.deinit(gpa);
    var entry_pts: std.StringHashMapUnmanaged(void) = .empty;
    defer entry_pts.deinit(gpa);

    var global_deriv_off = false;
    var stage: enum { none, vertex, fragment, compute } = .none;
    var stage_loc: ?layout.Loc = null;
    var has_wg_size = false;
    var fn_diag_off = false;
    var grp_id: ?u32 = null;
    var bnd_id: ?u32 = null;
    var bnd_loc: ?layout.Loc = null;

    var i: usize = 0;
    while (i < toks.len) {
        const t = toks[i];
        if (t.kind == .ident and std.mem.eql(u8, t.text, "diagnostic") and i + 1 < toks.len and toks[i + 1].kind == .l_paren) {
            if (isDiagOffDeriv(toks, i + 1)) global_deriv_off = true;
            i = (findClose(toks, i + 1, .l_paren, .r_paren) orelse i + 1) + 1;
            continue;
        }
        if (t.kind == .ident and std.mem.eql(u8, t.text, "alias") and i + 3 < toks.len and toks[i + 1].kind == .ident and toks[i + 2].kind == .eq) {
            const sp = layout.parseTypeSpan(wgsl, toks, i + 3);
            if (sp.text.len > 0) try aliases.put(gpa, toks[i + 1].text, sp.text);
            i = sp.next + @intFromBool(sp.next < toks.len and toks[sp.next].kind == .semi);
            continue;
        }
        if (t.kind == .at and i + 1 < toks.len and toks[i + 1].kind == .ident) {
            const an = toks[i + 1].text;
            i += 2;
            if (std.mem.eql(u8, an, "vertex")) { stage = .vertex; stage_loc = t.loc(); continue; }
            if (std.mem.eql(u8, an, "fragment")) { stage = .fragment; stage_loc = t.loc(); continue; }
            if (std.mem.eql(u8, an, "compute")) { stage = .compute; stage_loc = t.loc(); continue; }
            if (i < toks.len and toks[i].kind == .l_paren) {
                const rp = findClose(toks, i, .l_paren, .r_paren) orelse i;
                if (std.mem.eql(u8, an, "workgroup_size")) has_wg_size = true;
                if (std.mem.eql(u8, an, "diagnostic") and isDiagOffDeriv(toks, i)) fn_diag_off = true;
                if (std.mem.eql(u8, an, "group")) {
                    grp_id = layout.parseSingleUintAttr(toks, i, rp);
                    if (grp_id == null) try addDiag(gpa, &rep, .invalid_binding_attr, .err, t.loc(), "@group(...) requires a single non-negative integer literal", .{});
                }
                if (std.mem.eql(u8, an, "binding")) {
                    bnd_id = layout.parseSingleUintAttr(toks, i, rp);
                    bnd_loc = t.loc();
                    if (bnd_id == null) try addDiag(gpa, &rep, .invalid_binding_attr, .err, t.loc(), "@binding(...) requires a single non-negative integer literal", .{});
                }
                i = rp + 1;
            } else if (std.mem.eql(u8, an, "group") or std.mem.eql(u8, an, "binding")) {
                try addDiag(gpa, &rep, .invalid_binding_attr, .err, t.loc(), "@{s} requires a single non-negative integer literal argument", .{an});
            }
            continue;
        }
        if (t.kind == .ident and std.mem.eql(u8, t.text, "struct") and i + 2 < toks.len and toks[i + 1].kind == .ident and toks[i + 2].kind == .l_brace) {
            const rb = findClose(toks, i + 2, .l_brace, .r_brace) orelse break;
            try parseStructDecl(gpa, wgsl, toks, i, rb, &aliases, &structs, &rep);
            i = rb + 1;
            continue;
        }
        if (t.kind == .ident and std.mem.eql(u8, t.text, "var")) {
            var is_uniform = false;
            var is_storage = false;
            var j = i + 1;
            if (j < toks.len and toks[j].kind == .lt) {
                const gt = findClose(toks, j, .lt, .gt) orelse j;
                for (toks[j + 1 .. gt]) |at| {
                    if (at.kind == .ident and std.mem.eql(u8, at.text, "uniform")) is_uniform = true;
                    if (at.kind == .ident and std.mem.eql(u8, at.text, "storage")) is_storage = true;
                }
                j = gt + 1;
            }
            const vtok_ok = j < toks.len and toks[j].kind == .ident;
            const vname = if (vtok_ok) toks[j].text else "";
            if (vtok_ok) try bnd_chk.checkReservedIdent(gpa, toks[j], &rep, addDiag);
            var res_kind: bnd_chk.ResourceKind = if (is_uniform) .uniform else if (is_storage) .storage else .other;
            var next_i: ?usize = null;
            if (j + 2 < toks.len and toks[j].kind == .ident and toks[j + 1].kind == .colon) {
                const tsp = layout.parseTypeSpan(wgsl, toks, j + 2);
                const resolved_ty = bnd_chk.resolveAliasType(tsp.text, &aliases);
                res_kind = bnd_chk.classifyResourceType(resolved_ty, is_uniform, is_storage);
                try bnd_chk.checkStorageTextureAccess(gpa, resolved_ty, toks[j].loc(), &rep, addDiag);
                if (is_uniform) try layout.validateUniformType(gpa, &rep, addDiag, tsp.text, toks[j].loc(), &aliases, &structs, 0);
                if (is_storage) {
                    if (layout.resolveTypeLayoutDepth(tsp.text, &aliases, &structs, 0)) |lay| {
                        if (lay.struct_name.len > 0) if (structs.get(lay.struct_name)) |st| {
                            for (st.members, 0..) |mem, mi| {
                                const ml = layout.resolveTypeLayoutDepth(mem.type_str, &aliases, &structs, 0) orelse continue;
                                if (ml.is_runtime_array and mi + 1 != st.members.len) {
                                    try addDiag(gpa, &rep, .storage_runtime_array_position, .err, mem.loc, "runtime-sized array '{s}' must be last member of storage struct '{s}'", .{ mem.name, st.name });
                                }
                            }
                        };
                    }
                }
                next_i = tsp.next;
            }
            if (grp_id != null and bnd_id != null) {
                try bnd_decls.append(gpa, .{ .group = grp_id.?, .binding = bnd_id.?, .name = vname, .kind = res_kind, .loc = bnd_loc orelse t.loc() });
                try rep.binding_list.append(gpa, .{ .name = try rep.dupeOwned(gpa, vname), .group = grp_id.?, .binding = bnd_id.?, .kind = res_kind.label() });
                rep.bindings += 1;
            }
            grp_id = null; bnd_id = null; bnd_loc = null;
            if (next_i) |ni| { i = ni; continue; }
        }
        if (t.kind == .ident and std.mem.eql(u8, t.text, "fn") and i + 1 < toks.len and toks[i + 1].kind == .ident) {
            const fname = toks[i + 1].text;
            if (stage != .none) {
                if (entry_pts.contains(fname)) {
                    try addDiag(gpa, &rep, .duplicate_entry_point, .err, toks[i + 1].loc(), "duplicate entry point '{s}'", .{fname});
                } else {
                    try entry_pts.put(gpa, fname, {});
                    rep.entry_points += 1;
                    const st_label: []const u8 = switch (stage) {
                        .vertex => blk: { rep.vertex_eps += 1; break :blk "vertex"; },
                        .fragment => blk: { rep.fragment_eps += 1; break :blk "fragment"; },
                        .compute => blk: {
                            rep.compute_eps += 1;
                            if (!has_wg_size) try addDiag(gpa, &rep, .missing_workgroup_size, .err, stage_loc orelse toks[i + 1].loc(), "@compute entry point '{s}' missing @workgroup_size", .{fname});
                            break :blk "compute";
                        },
                        .none => unreachable,
                    };
                    try rep.entry_point_list.append(gpa, .{ .name = try rep.dupeOwned(gpa, fname), .stage = st_label });
                }
            }
            var lb = i + 2;
            while (lb < toks.len and toks[lb].kind != .l_brace) : (lb += 1) {}
            if (lb < toks.len) {
                const rb = findClose(toks, lb, .l_brace, .r_brace) orelse break;
                try bnd_chk.checkFunctionDeclsReserved(gpa, toks, i, lb, rb, &rep, addDiag);
                try fn_spans.append(gpa, .{ .name = fname, .is_entry = (stage != .none), .is_fragment = (stage == .fragment), .fn_kw = i, .body_l = lb, .body_r = rb, .loc = toks[i + 1].loc() });
                if (stage == .fragment or stage == .none) {
                    try checkFunctionUniformity(gpa, toks, lb, rb, global_deriv_off or fn_diag_off, &rep);
                }
                stage = .none; stage_loc = null; has_wg_size = false; fn_diag_off = false;
                i = rb + 1;
                continue;
            }
            stage = .none; stage_loc = null; has_wg_size = false; fn_diag_off = false;
        }
        i += 1;
    }
    try bnd_chk.checkBindingsAndLimits(gpa, toks, bnd_decls.items, fn_spans.items, rep.entry_points, &rep, addDiag);
    try perf_chk.checkFragmentPerf(gpa, wgsl, toks, &aliases, &structs, fn_spans.items, &rep, addDiag);
    return rep;
}
