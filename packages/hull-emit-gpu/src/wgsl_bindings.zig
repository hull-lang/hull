//! Pure Layer 1 WGSL §13.3 Per-Entry-Point Binding Conflicts, Core Resource Limits,
//! Core Storage-Texture `read_write` Format Validation, and §15.3 Reserved Word Checks.
//! Zero external dependencies (imports ONLY `std` and local `wgsl_layout.zig`).

const std = @import("std");
const layout = @import("wgsl_layout.zig");

const Token = layout.Token;

pub const ResourceKind = enum {
    uniform,
    storage,
    storage_texture,
    texture,
    external_texture,
    sampler,
    other,

    pub fn label(self: ResourceKind) []const u8 {
        return switch (self) {
            .uniform => "uniform",
            .storage => "storage",
            .storage_texture => "storage_texture",
            .texture => "texture",
            .external_texture => "external_texture",
            .sampler => "sampler",
            .other => "other",
        };
    }
};

pub const BindingDecl = struct {
    group: u32,
    binding: u32,
    name: []const u8,
    kind: ResourceKind = .other,
    loc: layout.Loc,
};

pub const EntryPointBindingMeta = struct {
    entry_point: []const u8,
    name: []const u8,
    group: u32,
    binding: u32,
    kind: []const u8,
};

pub const FuncSpan = struct {
    name: []const u8,
    is_entry: bool,
    is_fragment: bool = false,
    fn_kw: usize = 0,
    body_l: usize,
    body_r: usize,
    loc: layout.Loc,
};

pub const MAX_STORAGE_BUFFERS_PER_STAGE: u32 = 8;
pub const MAX_STORAGE_TEXTURES_PER_STAGE: u32 = 4;
pub const MAX_UNIFORM_BUFFERS_PER_STAGE: u32 = 12;

pub fn resolveAliasType(
    raw: []const u8,
    aliases: *const std.StringHashMapUnmanaged([]const u8),
) []const u8 {
    var cur = std.mem.trim(u8, raw, " \t\r\n");
    var depth: u8 = 0;
    while (depth < 16) : (depth += 1) {
        const next = aliases.get(cur) orelse break;
        cur = std.mem.trim(u8, next, " \t\r\n");
    }
    return cur;
}

pub fn classifyResourceType(type_str: []const u8, is_uniform: bool, is_storage: bool) ResourceKind {
    if (is_uniform) return .uniform;
    if (is_storage) return .storage;
    const t = std.mem.trim(u8, type_str, " \t\r\n");
    if (std.mem.eql(u8, t, "texture_external")) return .external_texture;
    if (std.mem.startsWith(u8, t, "texture_storage_")) return .storage_texture;
    if (std.mem.startsWith(u8, t, "texture_")) return .texture;
    if (std.mem.startsWith(u8, t, "sampler")) return .sampler;
    return .other;
}

pub fn checkStorageTextureAccess(
    gpa: std.mem.Allocator,
    type_str: []const u8,
    loc: layout.Loc,
    rep: anytype,
    addDiagFn: anytype,
) !void {
    const t = std.mem.trim(u8, type_str, " \t\r\n");
    if (!std.mem.startsWith(u8, t, "texture_storage_")) return;
    const lt = std.mem.indexOfScalar(u8, t, '<') orelse return;
    const gt = std.mem.lastIndexOfScalar(u8, t, '>') orelse return;
    if (gt <= lt + 1) return;
    const inner = t[lt + 1 .. gt];
    const comma = std.mem.indexOfScalar(u8, inner, ',') orelse return;
    const fmt = std.mem.trim(u8, inner[0..comma], " \t\r\n");
    const access = std.mem.trim(u8, inner[comma + 1 ..], " \t\r\n");
    if (!std.mem.eql(u8, access, "read_write")) return;
    if (std.mem.eql(u8, fmt, "r32uint") or std.mem.eql(u8, fmt, "r32sint") or std.mem.eql(u8, fmt, "r32float")) return;
    try addDiagFn(
        gpa,
        rep,
        .unsupported_storage_texture_access,
        .err,
        loc,
        "core WebGPU does not support read_write access on texture_storage format '{s}' (only r32uint, r32sint, r32float)",
        .{fmt},
    );
}

pub fn isReservedWord(word: []const u8) bool {
    const reserved = [_][]const u8{
        "NULL", "Self", "abstract", "active", "alignas", "alignof", "as", "asm",
        "assert", "async", "attribute", "auto", "await", "become", "cast", "catch",
        "class", "coherent", "column_major", "common", "compile", "compile_fragment",
        "concept", "const_cast", "consteval", "constexpr", "constinit", "crate",
        "debugger", "decltype", "delete", "demote", "demote_to_helper", "do",
        "dynamic_cast", "enum", "explicit", "export", "extends", "extern", "external",
        "fallthrough", "filter", "final", "fixed", "friend", "from", "generic", "goto",
        "groupshared", "highp", "impl", "implements", "import", "inline", "inout",
        "instanceof", "interface", "layout", "lowp", "macro", "match", "mediump",
        "meta", "mod", "module", "move", "mut", "namespace", "new", "noexcept",
        "noinline", "nointerpolation", "non_coherent", "noncoherent", "noperspective",
        "null", "nullptr", "of", "operator", "package", "partition", "pass", "patch",
        "pixelfragment", "precise", "premerge", "priv", "protected", "pub", "public",
        "range", "readonly", "ref", "register", "reinterpret_cast", "require",
        "resource", "restrict", "row_major", "self", "shared", "signed", "sizeof",
        "specialized", "static", "static_assert", "static_cast", "std", "subroutine",
        "super", "synchronized", "target", "template", "this", "thread_local", "throw",
        "trait", "try", "type", "typedef", "typeid", "typename", "typeof", "unchecked",
        "union", "unless", "unsafe", "unsigned", "unsized", "use", "using", "varying",
        "virtual", "volatile", "wgsl", "where", "with", "writeonly", "yield",
    };
    for (reserved) |r| if (std.mem.eql(u8, word, r)) return true;
    return false;
}

pub fn isWgslKeyword(word: []const u8) bool {
    const keywords = [_][]const u8{
        "alias", "break", "case", "const", "const_assert", "continue", "continuing",
        "default", "diagnostic", "discard", "else", "enable", "false", "fn", "for",
        "if", "let", "loop", "override", "requires", "return", "struct", "switch",
        "true", "var", "while",
    };
    for (keywords) |kw| if (std.mem.eql(u8, word, kw)) return true;
    return false;
}

pub fn checkReservedIdent(
    gpa: std.mem.Allocator,
    tok: Token,
    rep: anytype,
    addDiagFn: anytype,
) !void {
    if (tok.kind == .ident and isWgslKeyword(tok.text)) {
        try addDiagFn(gpa, rep, .reserved_word, .err, tok.loc(), "'{s}' is a WGSL §15.2 keyword and cannot be used as an identifier", .{tok.text});
    } else if (tok.kind == .ident and isReservedWord(tok.text)) {
        try addDiagFn(gpa, rep, .reserved_word, .err, tok.loc(), "'{s}' is a WGSL §15.3 reserved word and cannot be used as an identifier", .{tok.text});
    }
}

pub fn checkFunctionDeclsReserved(
    gpa: std.mem.Allocator,
    toks: []const Token,
    fn_kw_idx: usize,
    body_l: usize,
    body_r: usize,
    rep: anytype,
    addDiagFn: anytype,
) !void {
    if (fn_kw_idx + 1 < toks.len) try checkReservedIdent(gpa, toks[fn_kw_idx + 1], rep, addDiagFn);
    // Parameter names (`ident :`) inside `fn name(...)`
    const p = fn_kw_idx + 2;
    if (p < body_l and toks[p].kind == .l_paren) {
        const rp = layout.findClose(toks, p, .l_paren, .r_paren) orelse body_l;
        var k = p + 1;
        while (k + 1 < rp) : (k += 1) {
            if (toks[k].kind == .ident and toks[k + 1].kind == .colon) {
                try checkReservedIdent(gpa, toks[k], rep, addDiagFn);
            }
        }
    }
    // Local `let` / `var` / `const` declarations inside function body
    var i = body_l + 1;
    while (i + 1 < body_r) : (i += 1) {
        if (toks[i].kind != .ident) continue;
        const kw = toks[i].text;
        if (std.mem.eql(u8, kw, "let") or std.mem.eql(u8, kw, "const")) {
            try checkReservedIdent(gpa, toks[i + 1], rep, addDiagFn);
        } else if (std.mem.eql(u8, kw, "var")) {
            var j = i + 1;
            if (j < body_r and toks[j].kind == .lt) {
                j = (layout.findClose(toks, j, .lt, .gt) orelse j) + 1;
            }
            if (j < body_r) try checkReservedIdent(gpa, toks[j], rep, addDiagFn);
        }
    }
}

fn isShadowed(shadowed: []const []const u8, name: []const u8) bool {
    for (shadowed) |s| if (std.mem.eql(u8, s, name)) return true;
    return false;
}

fn collectParamNames(gpa: std.mem.Allocator, toks: []const Token, f: FuncSpan, out: *std.ArrayList([]const u8)) !void {
    const p = f.fn_kw + 2;
    if (p >= f.body_l or toks[p].kind != .l_paren) return;
    const rp = layout.findClose(toks, p, .l_paren, .r_paren) orelse f.body_l;
    var depth: usize = 0;
    var k = p + 1;
    while (k + 1 < rp) : (k += 1) {
        if (toks[k].kind == .l_paren) { depth += 1; continue; }
        if (toks[k].kind == .r_paren) { if (depth > 0) depth -= 1; continue; }
        if (depth == 0 and toks[k].kind == .ident and toks[k + 1].kind == .colon) {
            try out.append(gpa, toks[k].text);
        }
    }
}

pub fn checkBindingsAndLimits(
    gpa: std.mem.Allocator,
    toks: []const Token,
    decls: []const BindingDecl,
    funcs: []const FuncSpan,
    entry_count: u32,
    rep: anytype,
    addDiagFn: anytype,
) !void {
    if (decls.len == 0) return;

    // Build per-function binding reference bitsets and direct call graph.
    const n_fn = funcs.len;
    const n_bd = decls.len;
    const words = (n_bd + 63) / 64;
    const refs = try gpa.alloc(u64, @max(n_fn, 1) * words);
    defer gpa.free(refs);
    @memset(refs, 0);

    var fn_index: std.StringHashMapUnmanaged(usize) = .empty;
    defer fn_index.deinit(gpa);
    for (funcs, 0..) |f, fi| try fn_index.put(gpa, f.name, fi);

    const edges = try gpa.alloc(bool, @max(n_fn, 1) * @max(n_fn, 1));
    defer gpa.free(edges);
    @memset(edges, false);

    var shadowed: std.ArrayList([]const u8) = .empty;
    defer shadowed.deinit(gpa);
    var scope_marks: std.ArrayList(usize) = .empty;
    defer scope_marks.deinit(gpa);

    for (funcs, 0..) |f, fi| {
        shadowed.clearRetainingCapacity();
        scope_marks.clearRetainingCapacity();
        try collectParamNames(gpa, toks, f, &shadowed);
        try scope_marks.append(gpa, shadowed.items.len);

        var pending_for_scope = false;
        var pending_decl: ?[]const u8 = null;
        var k = f.body_l + 1;
        while (k < f.body_r) : (k += 1) {
            const tk = toks[k];
            if (tk.kind == .l_brace) {
                if (pending_decl) |dn| { try shadowed.append(gpa, dn); pending_decl = null; }
                if (pending_for_scope) {
                    pending_for_scope = false;
                } else {
                    try scope_marks.append(gpa, shadowed.items.len);
                }
                continue;
            }
            if (tk.kind == .r_brace) {
                pending_decl = null;
                if (scope_marks.items.len > 1) {
                    shadowed.shrinkRetainingCapacity(scope_marks.pop().?);
                }
                continue;
            }
            if (tk.kind == .semi) {
                if (pending_decl) |dn| { try shadowed.append(gpa, dn); pending_decl = null; }
                continue;
            }
            if (tk.kind != .ident) continue;
            const prev_dot = k > f.body_l and toks[k - 1].kind == .punct and std.mem.eql(u8, toks[k - 1].text, ".");
            if (prev_dot) continue;
            const txt = tk.text;
            if (std.mem.eql(u8, txt, "for") and k + 1 < f.body_r and toks[k + 1].kind == .l_paren) {
                try scope_marks.append(gpa, shadowed.items.len);
                pending_for_scope = true;
                continue;
            }
            if (std.mem.eql(u8, txt, "let") or std.mem.eql(u8, txt, "const")) {
                if (k + 1 < f.body_r and toks[k + 1].kind == .ident) {
                    pending_decl = toks[k + 1].text;
                    k += 1;
                }
                continue;
            }
            if (std.mem.eql(u8, txt, "var")) {
                var j = k + 1;
                if (j < f.body_r and toks[j].kind == .lt) {
                    j = (layout.findClose(toks, j, .lt, .gt) orelse j) + 1;
                }
                if (j < f.body_r and toks[j].kind == .ident) {
                    pending_decl = toks[j].text;
                    k = j;
                }
                continue;
            }
            if (isShadowed(shadowed.items, txt)) continue;
            if (k + 1 < f.body_r and toks[k + 1].kind == .l_paren) {
                if (fn_index.get(txt)) |callee| edges[fi * n_fn + callee] = true;
            } else {
                for (decls, 0..) |bd, bi| {
                    if (std.mem.eql(u8, bd.name, txt)) {
                        refs[fi * words + (bi / 64)] |= (@as(u64, 1) << @intCast(bi % 64));
                    }
                }
            }
        }
    }

    // Fixed-point transitive closure of binding references along call edges.
    var changed = n_fn > 1;
    while (changed) {
        changed = false;
        for (0..n_fn) |fi| {
            for (0..n_fn) |cj| {
                if (!edges[fi * n_fn + cj]) continue;
                for (0..words) |w| {
                    const before = refs[fi * words + w];
                    const after = before | refs[cj * words + w];
                    if (after != before) {
                        refs[fi * words + w] = after;
                        changed = true;
                    }
                }
            }
        }
    }

    // 0. Per-entry-point binding reflection in deterministic declaration order (funcs then decls).
    for (funcs, 0..) |f, fi| {
        if (!f.is_entry) continue;
        for (decls, 0..) |bd, bi| {
            if ((refs[fi * words + (bi / 64)] & (@as(u64, 1) << @intCast(bi % 64))) == 0) continue;
            try rep.entry_point_bindings.append(gpa, .{
                .entry_point = try rep.dupeOwned(gpa, f.name),
                .name = try rep.dupeOwned(gpa, bd.name),
                .group = bd.group,
                .binding = bd.binding,
                .kind = bd.kind.label(),
            });
        }
    }

    // 1. WGSL §13.3 duplicate @group/@binding check
    if (entry_count <= 1) {
        for (decls, 0..) |a, i| {
            for (decls[0..i]) |prev| {
                if (prev.group == a.group and prev.binding == a.binding) {
                    try addDiagFn(gpa, rep, .duplicate_binding, .err, a.loc, "duplicate @group({d}) @binding({d})", .{ a.group, a.binding });
                    break;
                }
            }
        }
    } else {
        for (decls, 0..) |b, bi| {
            var reported = false;
            for (decls[0..bi], 0..) |a, ai| {
                if (a.group != b.group or a.binding != b.binding) continue;
                var conflict = a.name.len > 0 and std.mem.eql(u8, a.name, b.name);
                if (!conflict) {
                    for (funcs, 0..) |f, fi| {
                        if (!f.is_entry) continue;
                        const has_a = (refs[fi * words + (ai / 64)] & (@as(u64, 1) << @intCast(ai % 64))) != 0;
                        const has_b = (refs[fi * words + (bi / 64)] & (@as(u64, 1) << @intCast(bi % 64))) != 0;
                        if (has_a and has_b) {
                            conflict = true;
                            break;
                        }
                    }
                }
                if (conflict and !reported) {
                    try addDiagFn(gpa, rep, .duplicate_binding, .err, b.loc, "duplicate @group({d}) @binding({d})", .{ b.group, b.binding });
                    reported = true;
                }
            }
        }
    }

    // 2. Per-entry-point WebGPU Core resource limits (8 storage bufs, 4 storage textures, 12 uniform bufs)
    if (entry_count == 0) {
        var n_sb: u32 = 0;
        var n_st: u32 = 0;
        var n_ub: u32 = 0;
        for (decls) |bd| {
            switch (bd.kind) {
                .storage => n_sb += 1,
                .storage_texture => n_st += 1,
                .uniform => n_ub += 1,
                else => {},
            }
        }
        const loc = decls[decls.len - 1].loc;
        if (n_sb > MAX_STORAGE_BUFFERS_PER_STAGE) {
            try addDiagFn(gpa, rep, .storage_buffer_limit, .err, loc, "module declares {d} storage buffers (WebGPU Core per-stage limit is {d})", .{ n_sb, MAX_STORAGE_BUFFERS_PER_STAGE });
        }
        if (n_st > MAX_STORAGE_TEXTURES_PER_STAGE) {
            try addDiagFn(gpa, rep, .storage_texture_limit, .err, loc, "module declares {d} storage textures (WebGPU Core per-stage limit is {d})", .{ n_st, MAX_STORAGE_TEXTURES_PER_STAGE });
        }
        if (n_ub > MAX_UNIFORM_BUFFERS_PER_STAGE) {
            try addDiagFn(gpa, rep, .uniform_buffer_limit, .err, loc, "module declares {d} uniform buffers (WebGPU Core per-stage limit is {d})", .{ n_ub, MAX_UNIFORM_BUFFERS_PER_STAGE });
        }
        return;
    }

    for (funcs, 0..) |f, fi| {
        if (!f.is_entry) continue;
        var n_sb: u32 = 0;
        var n_st: u32 = 0;
        var n_ub: u32 = 0;
        for (decls, 0..) |bd, bi| {
            if ((refs[fi * words + (bi / 64)] & (@as(u64, 1) << @intCast(bi % 64))) == 0) continue;
            switch (bd.kind) {
                .storage => n_sb += 1,
                .storage_texture => n_st += 1,
                .uniform => n_ub += 1,
                else => {},
            }
        }
        if (n_sb > MAX_STORAGE_BUFFERS_PER_STAGE) {
            try addDiagFn(gpa, rep, .storage_buffer_limit, .err, f.loc, "entry point '{s}' uses {d} storage buffers (WebGPU Core limit is {d})", .{ f.name, n_sb, MAX_STORAGE_BUFFERS_PER_STAGE });
        }
        if (n_st > MAX_STORAGE_TEXTURES_PER_STAGE) {
            try addDiagFn(gpa, rep, .storage_texture_limit, .err, f.loc, "entry point '{s}' uses {d} storage textures (WebGPU Core limit is {d})", .{ f.name, n_st, MAX_STORAGE_TEXTURES_PER_STAGE });
        }
        if (n_ub > MAX_UNIFORM_BUFFERS_PER_STAGE) {
            try addDiagFn(gpa, rep, .uniform_buffer_limit, .err, f.loc, "entry point '{s}' uses {d} uniform buffers (WebGPU Core limit is {d})", .{ f.name, n_ub, MAX_UNIFORM_BUFFERS_PER_STAGE });
        }
    }
}
