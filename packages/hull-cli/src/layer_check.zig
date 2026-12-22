//! Layer 2 architectural layer DAG, `deny_libs`, `data_only`, and WGSL `@hull-structs` enforcement.
//! Consumes `[layers]` / `layers { ... }` rules from `.config.hull` and validates:
//! - `E_LAYER_IMPORT`: forbidden cross-layer or cross-subtree (`"self"`) `.hull` `use` or WGSL `// @hull-structs` imports
//! - `E_LAYER_DENY_LIB`: imports resolving into a layer's `deny_libs` prefix
//! - `E_CONTENT_DATA_ONLY`: branching, loops, host effects, or non-`populate_defs` decls in `data_only: true` layers

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const embed_loader = @import("embed_loader.zig");
const mt = @import("module_types.zig");

pub const LayerRule = struct {
    name: []u8,
    dir: []u8,
    allow: [][]u8 = &.{},
    deny_libs: [][]u8 = &.{},
    data_only: bool = false,

    pub fn deinit(self: *LayerRule, gpa: std.mem.Allocator) void {
        gpa.free(self.name);
        gpa.free(self.dir);
        for (self.allow) |a| gpa.free(a);
        if (self.allow.len > 0) gpa.free(self.allow);
        for (self.deny_libs) |d| gpa.free(d);
        if (self.deny_libs.len > 0) gpa.free(self.deny_libs);
        self.* = undefined;
    }
};

pub const LayerMatch = struct {
    rule: *const LayerRule,
    prefix: []const u8,
};

pub const WgslLayerDiag = struct {
    code: []const u8,
    line: u32,
    col: u32,
    message: []u8,
    tip: []u8,

    pub fn deinit(self: WgslLayerDiag, gpa: std.mem.Allocator) void {
        gpa.free(self.message);
        gpa.free(self.tip);
    }
};

fn trimRel(path: []const u8) []const u8 {
    var s = path;
    while (std.mem.startsWith(u8, s, "./")) s = s[2..];
    while (s.len > 0 and s[s.len - 1] == '/') s = s[0 .. s.len - 1];
    return s;
}

pub fn relPathFromRoot(canon: []const u8, ws_root_canon: []const u8) ?[]const u8 {
    if (!embed_loader.isPathWithinRoot(canon, ws_root_canon)) return null;
    if (canon.len <= ws_root_canon.len) return null;
    const start = if (ws_root_canon[ws_root_canon.len - 1] == '/') ws_root_canon.len else ws_root_canon.len + 1;
    if (start >= canon.len) return null;
    return canon[start..];
}

const PatternFit = struct { prefix: []const u8, segs: usize, literals: usize };

fn matchDirPattern(rel_file: []const u8, raw_pattern: []const u8) ?PatternFit {
    const pat = trimRel(raw_pattern);
    const rel = trimRel(rel_file);
    if (pat.len == 0 or rel.len == 0) return null;

    var pat_it = std.mem.splitScalar(u8, pat, '/');
    var pos: usize = 0;
    var segs: usize = 0;
    var literals: usize = 0;
    while (pat_it.next()) |pseg| {
        if (pseg.len == 0) continue;
        if (pos >= rel.len) return null;
        const slash = std.mem.indexOfScalarPos(u8, rel, pos, '/') orelse return null;
        const rseg = rel[pos..slash];
        if (rseg.len == 0) return null;
        if (std.mem.eql(u8, pseg, "*")) {
            if (std.mem.eql(u8, rseg, ".") or std.mem.eql(u8, rseg, "..")) return null;
        } else {
            if (!std.mem.eql(u8, rseg, pseg)) return null;
            literals += 1;
        }
        segs += 1;
        pos = slash + 1;
    }
    if (segs == 0 or pos == 0) return null;
    return .{ .prefix = rel[0 .. pos - 1], .segs = segs, .literals = literals };
}

pub fn matchLayer(layers: []const LayerRule, rel_file: []const u8) ?LayerMatch {
    var best: ?LayerMatch = null;
    var best_segs: usize = 0;
    var best_lits: usize = 0;
    for (layers) |*rule| {
        const fit = matchDirPattern(rel_file, rule.dir) orelse continue;
        if (best == null or fit.segs > best_segs or (fit.segs == best_segs and fit.literals > best_lits)) {
            best = .{ .rule = rule, .prefix = fit.prefix };
            best_segs = fit.segs;
            best_lits = fit.literals;
        }
    }
    return best;
}

pub fn matchLayerCanon(layers: []const LayerRule, ws_root_canon: []const u8, file_canon: []const u8) ?LayerMatch {
    const rel = relPathFromRoot(file_canon, ws_root_canon) orelse return null;
    return matchLayer(layers, rel);
}

fn isWithinPrefix(rel_path: []const u8, prefix: []const u8) bool {
    const p = trimRel(prefix);
    const r = trimRel(rel_path);
    if (p.len == 0) return false;
    if (std.mem.eql(u8, r, p)) return true;
    return r.len > p.len and std.mem.startsWith(u8, r, p) and r[p.len] == '/';
}

fn matchesDenyLib(io: Io, gpa: std.mem.Allocator, ws_root_canon: []const u8, target_canon: []const u8, target_rel: ?[]const u8, raw_deny: []const u8) !bool {
    const deny = trimRel(raw_deny);
    if (deny.len == 0) return false;
    if (target_rel) |rel| {
        if (isWithinPrefix(rel, deny)) return true;
    }
    const resolved = if (std.fs.path.isAbsolute(deny))
        try gpa.dupe(u8, deny)
    else
        try std.fs.path.resolve(gpa, &.{ ws_root_canon, deny });
    defer gpa.free(resolved);
    if (embed_loader.isPathWithinRoot(target_canon, resolved)) return true;
    if (sys.realPathAlloc(io, gpa, resolved)) |canon| {
        defer gpa.free(canon);
        if (embed_loader.isPathWithinRoot(target_canon, canon)) return true;
    } else |_| {}
    return false;
}

fn setLayerErr(
    gpa: std.mem.Allocator,
    err_info: ?*mt.LoadErrorInfo,
    code: []const u8,
    display_path: []const u8,
    line: u32,
    col: u32,
    msg: []const u8,
    tip: []const u8,
) void {
    if (err_info) |info| info.setFull(gpa, code, display_path, line, col, msg, tip);
}

pub fn checkImport(
    io: Io,
    gpa: std.mem.Allocator,
    layers: []const LayerRule,
    ws_root_canon: []const u8,
    importer_canon: []const u8,
    target_canon: []const u8,
    display_path: []const u8,
    import_spec: []const u8,
    line: u32,
    col: u32,
    err_info: ?*mt.LoadErrorInfo,
) !void {
    if (layers.len == 0) return;
    const imp_rel = relPathFromRoot(importer_canon, ws_root_canon);
    const imp = if (imp_rel) |r| matchLayer(layers, r) else null;
    const tgt_rel = relPathFromRoot(target_canon, ws_root_canon);
    const tgt = if (tgt_rel) |r| matchLayer(layers, r) else null;

    // Enforce `deny_libs` across every layer matching the importer (including enclosing and `data_only` layers).
    if (imp_rel) |ir_path| {
        for (layers) |*rule| {
            if (matchDirPattern(ir_path, rule.dir) == null) continue;
            for (rule.deny_libs) |deny| {
                if (try matchesDenyLib(io, gpa, ws_root_canon, target_canon, tgt_rel, deny)) {
                    const msg = try std.fmt.allocPrint(gpa, "layer `{s}` forbids importing `{s}` from denied library prefix `{s}`", .{ rule.name, import_spec, deny });
                    defer gpa.free(msg);
                    const tip = try std.fmt.allocPrint(gpa, "Remove the import of `{s}` from layer `{s}` or route through an allowed layer.", .{ deny, rule.name });
                    defer gpa.free(tip);
                    setLayerErr(gpa, err_info, "E_LAYER_DENY_LIB", display_path, line, col, msg, tip);
                    return error.LayerDenyLibViolation;
                }
            }
        }
    }

    const imp_match = imp orelse {
        if (tgt) |t| {
            const msg = try std.fmt.allocPrint(gpa, "unclassified module cannot import `{s}` from classified layer `{s}`", .{ import_spec, t.rule.name });
            defer gpa.free(msg);
            setLayerErr(gpa, err_info, "E_LAYER_IMPORT", display_path, line, col, msg, "Place this module inside a configured layer in `.config.hull` that allows the target layer.");
            return error.LayerImportViolation;
        }
        return;
    };

    const tgt_match = tgt orelse {
        if (tgt_rel) |r| if (isWithinPrefix(r, imp_match.prefix)) return;
        const msg = try std.fmt.allocPrint(gpa, "layer `{s}` cannot import unclassified target `{s}` outside `{s}`", .{ imp_match.rule.name, import_spec, imp_match.prefix });
        defer gpa.free(msg);
        const tip = try std.fmt.allocPrint(gpa, "Move `{s}` into a configured layer allowed by `{s}` or inside `{s}`.", .{ import_spec, imp_match.rule.name, imp_match.prefix });
        defer gpa.free(tip);
        setLayerErr(gpa, err_info, "E_LAYER_IMPORT", display_path, line, col, msg, tip);
        return error.LayerImportViolation;
    };

    const rel = tgt_rel.?;
    for (imp_match.rule.allow) |allowed| {
        if (std.mem.eql(u8, allowed, "self")) {
            if (isWithinPrefix(rel, imp_match.prefix)) return;
        } else if (std.mem.eql(u8, allowed, tgt_match.rule.name)) {
            return;
        }
    }

    const same_layer = std.mem.eql(u8, imp_match.rule.name, tgt_match.rule.name);
    const msg = if (same_layer)
        try std.fmt.allocPrint(gpa, "layer `{s}` ({s}) cannot import `{s}` from sibling `{s}` subtree `{s}`", .{ imp_match.rule.name, imp_match.prefix, import_spec, tgt_match.rule.name, tgt_match.prefix })
    else
        try std.fmt.allocPrint(gpa, "layer `{s}` cannot import `{s}` from target layer `{s}`", .{ imp_match.rule.name, import_spec, tgt_match.rule.name });
    defer gpa.free(msg);
    const tip = if (same_layer)
        try std.fmt.allocPrint(gpa, "Keep `{s}` imports within `{s}` or move shared code to an allowed lower layer.", .{ imp_match.rule.name, imp_match.prefix })
    else
        try std.fmt.allocPrint(gpa, "Move shared declarations into a layer allowed by `{s}` or update `layers` in `.config.hull`.", .{imp_match.rule.name});
    defer gpa.free(tip);
    setLayerErr(gpa, err_info, "E_LAYER_IMPORT", display_path, line, col, msg, tip);
    return error.LayerImportViolation;
}

fn isPopulateDefsName(name: []const u8) bool {
    return std.mem.eql(u8, name, "populate_defs") or std.mem.startsWith(u8, name, "populate_defs_");
}

fn isAllowedDataOnlyCtor(name: []const u8) bool {
    const allowed = [_][]const u8{
        "u8",   "i8",   "u16", "i16", "u32", "i32", "u64",  "i64",
        "f32",  "f64",  "bool", "Vec2", "Vec3", "Vec4", "Quat", "Mat4", "Handle",
    };
    for (allowed) |a| if (std.mem.eql(u8, name, a)) return true;
    return false;
}

fn failDataOnly(
    gpa: std.mem.Allocator,
    raw: []const u8,
    byte_offset: u32,
    display_path: []const u8,
    msg: []const u8,
    err_info: ?*mt.LoadErrorInfo,
) error{ ContentDataOnlyViolation, OutOfMemory } {
    if (err_info) |info| {
        const lc = syntax.lexer.lineCol(raw, byte_offset);
        info.setFull(
            gpa,
            "E_CONTENT_DATA_ONLY",
            display_path,
            lc.line,
            lc.col,
            msg,
            "Keep `data_only` layer files to `hull` Def tables, `enum` types, and pure literal `populate_defs` assignments (no `if`, `for`, `while`, `match`, or host effects).",
        );
    }
    return error.ContentDataOnlyViolation;
}

pub fn checkDataOnly(
    gpa: std.mem.Allocator,
    raw: []const u8,
    unit: *const syntax.ParsedUnit,
    layer_name: []const u8,
    display_path: []const u8,
    err_info: ?*mt.LoadErrorInfo,
) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const start_toks = decls.items(.start_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);

    for (kinds, 0..) |kind, di| {
        const st_tok: usize = @min(@as(usize, start_toks[di]), starts.len -| 1);
        switch (kind) {
            .use_decl, .hull, .enum_decl => {},
            .action => {
                const name = unit.pool.slice(name_ids[di]);
                if (!isPopulateDefsName(name)) {
                    const msg = try std.fmt.allocPrint(
                        gpa,
                        "non-`populate_defs` action/fn `{s}` is forbidden in `data_only` layer `{s}`",
                        .{ name, layer_name },
                    );
                    defer gpa.free(msg);
                    return failDataOnly(gpa, raw, starts[st_tok], display_path, msg, err_info);
                }
                const bs: usize = @min(@as(usize, body_starts[di]), tags.len);
                var ti: usize = st_tok;
                while (ti < bs) : (ti += 1) {
                    if (tags[ti] != .kw_effects) continue;
                    var nxt = ti + 1;
                    while (nxt < bs and tags[nxt] == .comment) : (nxt += 1) {}
                    if (nxt >= bs or tags[nxt] != .kw_pure) {
                        const msg = try std.fmt.allocPrint(
                            gpa,
                            "host effect clause on `{s}` is forbidden in `data_only` layer `{s}`",
                            .{ name, layer_name },
                        );
                        defer gpa.free(msg);
                        return failDataOnly(gpa, raw, starts[ti], display_path, msg, err_info);
                    }
                }
                const body_end: usize = @min(@as(usize, end_toks[di]), tags.len);
                var bi: usize = bs + 1;
                while (bi < body_end) : (bi += 1) {
                    if (!syntax.isContextualIdent(tags[bi])) continue;
                    var nxt = bi + 1;
                    while (nxt < body_end and tags[nxt] == .comment) : (nxt += 1) {}
                    if (nxt >= body_end or tags[nxt] != .l_paren) continue;
                    const callee = syntax.lexer.sliceOf(raw, tokens, bi);
                    if (isAllowedDataOnlyCtor(callee)) continue;
                    const msg = try std.fmt.allocPrint(gpa, "function call `{s}(...)` is forbidden in `data_only` layer `{s}`", .{ callee, layer_name });
                    defer gpa.free(msg);
                    return failDataOnly(gpa, raw, starts[bi], display_path, msg, err_info);
                }
            },
            else => {
                const msg = try std.fmt.allocPrint(
                    gpa,
                    "`{s}` declaration is forbidden in `data_only` layer `{s}`",
                    .{ @tagName(kind), layer_name },
                );
                defer gpa.free(msg);
                return failDataOnly(gpa, raw, starts[st_tok], display_path, msg, err_info);
            },
        }
    }

    for (tags, 0..) |tag, ti| {
        const forbidden: ?[]const u8 = switch (tag) {
            .kw_if => "if",
            .kw_for => "for",
            .kw_match => "match",
            .kw_each => "each",
            .kw_when => "when",
            .kw_emit => "emit",
            .kw_dispatch => "dispatch",
            .ident => if (std.mem.eql(u8, syntax.lexer.sliceOf(raw, tokens, ti), "while")) "while" else null,
            else => null,
        };
        if (forbidden) |kw| {
            const msg = try std.fmt.allocPrint(
                gpa,
                "control/effect `{s}` is forbidden in `data_only` layer `{s}`",
                .{ kw, layer_name },
            );
            defer gpa.free(msg);
            return failDataOnly(gpa, raw, starts[ti], display_path, msg, err_info);
        }
    }
}

const StructsRef = struct { spec: []const u8, line: u32, col: u32 };

fn parseWgslStructsDirective(line: []const u8, line_no: u32) ?StructsRef {
    var i: usize = 0;
    while (i < line.len and (line[i] == ' ' or line[i] == '\t')) : (i += 1) {}
    if (i + 2 > line.len or line[i] != '/' or line[i + 1] != '/') return null;
    i += 2;
    while (i < line.len and (line[i] == ' ' or line[i] == '\t')) : (i += 1) {}
    const tag = "@hull-structs";
    if (!std.mem.startsWith(u8, line[i..], tag)) return null;
    i += tag.len;
    if (i >= line.len or (line[i] != ' ' and line[i] != '\t')) return null;
    while (i < line.len and (line[i] == ' ' or line[i] == '\t')) : (i += 1) {}
    if (i >= line.len or (line[i] != '"' and line[i] != '\'')) return null;
    const quote = line[i];
    const start = i + 1;
    const close = std.mem.indexOfScalarPos(u8, line, start, quote) orelse return null;
    if (close == start) return null;
    return .{ .spec = line[start..close], .line = line_no, .col = @intCast(start + 1) };
}

pub fn checkWgslStructsLayers(
    io: Io,
    gpa: std.mem.Allocator,
    layers: []const LayerRule,
    config_dir: []const u8,
    shader_path: []const u8,
    raw_wgsl: []const u8,
    out_diags: *std.ArrayList(WgslLayerDiag),
) !void {
    if (layers.len == 0) return;
    const ws_root_canon = sys.realPathAlloc(io, gpa, config_dir) catch try gpa.dupe(u8, config_dir);
    defer gpa.free(ws_root_canon);
    const shader_canon = sys.realPathAlloc(io, gpa, shader_path) catch try gpa.dupe(u8, shader_path);
    defer gpa.free(shader_canon);
    const shader_dir = std.fs.path.dirname(shader_canon) orelse ".";

    var pos: usize = 0;
    var line_no: u32 = 1;
    while (pos < raw_wgsl.len) : (line_no += 1) {
        const nl = std.mem.indexOfScalarPos(u8, raw_wgsl, pos, '\n');
        const raw_line = raw_wgsl[pos..(nl orelse raw_wgsl.len)];
        const line = std.mem.trimEnd(u8, raw_line, "\r");
        pos = if (nl) |n| n + 1 else raw_wgsl.len;

        const ref = parseWgslStructsDirective(line, line_no) orelse continue;
        const resolved = if (std.fs.path.isAbsolute(ref.spec))
            try gpa.dupe(u8, ref.spec)
        else
            try std.fs.path.resolve(gpa, &.{ shader_dir, ref.spec });
        defer gpa.free(resolved);
        const target_canon = sys.realPathAlloc(io, gpa, resolved) catch try gpa.dupe(u8, resolved);
        defer gpa.free(target_canon);

        var err_info: mt.LoadErrorInfo = .{};
        defer err_info.deinit(gpa);
        checkImport(io, gpa, layers, ws_root_canon, shader_canon, target_canon, shader_path, ref.spec, ref.line, ref.col, &err_info) catch |err| switch (err) {
            error.LayerImportViolation, error.LayerDenyLibViolation => {
                const code: []const u8 = if (err == error.LayerDenyLibViolation) "E_LAYER_DENY_LIB" else "E_LAYER_IMPORT";
                const msg = try gpa.dupe(u8, err_info.message orelse "forbidden WGSL @hull-structs layer reference");
                errdefer gpa.free(msg);
                const tip = try gpa.dupe(u8, err_info.tip orelse "Reference structs only from allowed layers.");
                errdefer gpa.free(tip);
                try out_diags.append(gpa, .{ .code = code, .line = ref.line, .col = ref.col, .message = msg, .tip = tip });
            },
            else => return err,
        };
    }
}
