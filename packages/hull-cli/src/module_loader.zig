//! Layer 2 multi-file `use` module linker.
//! Resolves top-level `use` imports in topological order (deps before dependents),
//! parses each imported module independently first, enforces workspace/package
//! containment (matching `@embed`), tracks exact per-module line spans for
//! diagnostic attribution, deduplicates diamond imports, and detects cycles.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const verify_mod = @import("hull_verify");
const config_loader = @import("config_loader.zig");
const capacity_override = @import("capacity_override.zig");
const embed_loader = @import("embed_loader.zig");
const layer_check = @import("layer_check.zig");
const module_resolve = @import("module_resolve.zig");
const mt = @import("module_types.zig");

pub const EmbeddedFile = mt.EmbeddedFile;
pub const ModuleSpan = mt.ModuleSpan;
pub const SourceLoc = mt.SourceLoc;
pub const LinkedSource = mt.LinkedSource;
pub const LoadErrorInfo = mt.LoadErrorInfo;

const VisitState = mt.VisitState;
const ImportRef = struct { spec: []const u8, line: u32, col: u32 };

const Loader = struct {
    io: Io,
    gpa: std.mem.Allocator,
    config: *const config_loader.SlabConfig,
    entry_canon: []const u8,
    ws_root_canon: []u8,
    cwd_canon: ?[]u8,
    pkg_roots: std.StringHashMapUnmanaged([]u8) = .empty,
    err_info: ?*LoadErrorInfo,
    states: std.StringHashMapUnmanaged(VisitState) = .empty,
    canon_cache: std.StringHashMapUnmanaged([]u8) = .empty,
    stack: std.ArrayList([]const u8) = .empty,
    out: std.ArrayList(u8) = .empty,
    out_line: u32 = 1,
    spans: std.ArrayList(ModuleSpan) = .empty,
    external_module_lines: std.ArrayList(u32) = .empty,
    embeds: std.ArrayList(EmbeddedFile) = .empty,
    embed_seen: std.StringHashMapUnmanaged(void) = .empty,
    single_raw: ?[]u8 = null,
    module_count: usize = 0,

    fn deinit(self: *Loader) void {
        self.gpa.free(self.ws_root_canon);
        if (self.cwd_canon) |c| self.gpa.free(c);
        var pit = self.pkg_roots.iterator();
        while (pit.next()) |e| {
            self.gpa.free(e.key_ptr.*);
            self.gpa.free(e.value_ptr.*);
        }
        self.pkg_roots.deinit(self.gpa);
        var it = self.states.keyIterator();
        while (it.next()) |k| self.gpa.free(k.*);
        self.states.deinit(self.gpa);
        var cit = self.canon_cache.iterator();
        while (cit.next()) |e| {
            self.gpa.free(e.key_ptr.*);
            self.gpa.free(e.value_ptr.*);
        }
        self.canon_cache.deinit(self.gpa);
        self.stack.deinit(self.gpa);
        self.out.deinit(self.gpa);
        for (self.spans.items) |sp| self.gpa.free(sp.path);
        self.spans.deinit(self.gpa);
        self.external_module_lines.deinit(self.gpa);
        for (self.embeds.items) |ef| ef.deinit(self.gpa);
        self.embeds.deinit(self.gpa);
        var eit = self.embed_seen.keyIterator();
        while (eit.next()) |k| self.gpa.free(k.*);
        self.embed_seen.deinit(self.gpa);
        if (self.single_raw) |buf| self.gpa.free(buf);
    }

    fn initRoots(self: *Loader) !void {
        var it = self.config.packages.iterator();
        while (it.next()) |e| {
            const canon = sys.realPathAlloc(self.io, self.gpa, e.value_ptr.*) catch try self.gpa.dupe(u8, e.value_ptr.*);
            errdefer self.gpa.free(canon);
            const k = try self.gpa.dupe(u8, e.key_ptr.*);
            errdefer self.gpa.free(k);
            try self.pkg_roots.put(self.gpa, k, canon);
        }
    }

    fn allowedRootForCanon(self: *const Loader, importer_canon: []const u8) []const u8 {
        return module_resolve.allowedRootForCanon(self.ws_root_canon, &self.pkg_roots, importer_canon);
    }

    fn displayPathFor(self: *const Loader, canon: []const u8) ![]u8 {
        if (self.cwd_canon) |cwd| {
            if (embed_loader.isPathWithinRoot(canon, cwd) and canon.len > cwd.len + 1) {
                const start = if (cwd[cwd.len - 1] == '/') cwd.len else cwd.len + 1;
                return self.gpa.dupe(u8, canon[start..]);
            }
        }
        return self.gpa.dupe(u8, canon);
    }

    fn recordCycle(self: *Loader, target: []const u8, file: []const u8, line: u32) !void {
        const info = self.err_info orelse return;
        var msg: std.ArrayList(u8) = .empty;
        errdefer msg.deinit(self.gpa);
        try msg.appendSlice(self.gpa, "import cycle detected: ");
        var start_idx: usize = 0;
        for (self.stack.items, 0..) |item, i| {
            if (std.mem.eql(u8, item, target)) {
                start_idx = i;
                break;
            }
        }
        for (self.stack.items[start_idx..]) |item| {
            try msg.appendSlice(self.gpa, std.fs.path.basename(item));
            try msg.appendSlice(self.gpa, " -> ");
        }
        try msg.appendSlice(self.gpa, std.fs.path.basename(target));
        info.set(self.gpa, try msg.toOwnedSlice(self.gpa));
        info.setFile(self.gpa, file);
        info.line = line;
        info.col = 1;
    }

    fn visit(self: *Loader, canonical_path: []const u8, display_path: []const u8, is_entry: bool, import_line: u32) anyerror!void {
        if (self.states.get(canonical_path)) |st| switch (st) {
            .visited => return,
            .visiting => {
                try self.recordCycle(canonical_path, display_path, import_line);
                return error.ImportCycle;
            },
        };

        const key = try self.gpa.dupe(u8, canonical_path);
        self.states.put(self.gpa, key, .visiting) catch |err| {
            self.gpa.free(key);
            return err;
        };
        try self.stack.append(self.gpa, key);
        defer _ = self.stack.pop();

        const raw_disk = try sys.readFileAlloc(self.io, self.gpa, key);
        const allowed_root = self.allowedRootForCanon(key);
        const err_slot: ?*?[]u8 = if (self.err_info) |info| &info.message else null;
        var embed_loc: embed_loader.ErrorLoc = .{};
        const expanded_opt = embed_loader.expandEmbeds(
            self.io,
            self.gpa,
            raw_disk,
            key,
            allowed_root,
            &self.embeds,
            &self.embed_seen,
            err_slot,
            if (self.err_info != null) &embed_loc else null,
        ) catch |err| {
            if (self.err_info) |info| {
                info.setFile(self.gpa, display_path);
                info.line = embed_loc.line;
                info.col = embed_loc.col;
            }
            self.gpa.free(raw_disk);
            return err;
        };
        const raw = if (expanded_opt) |exp| blk: {
            self.gpa.free(raw_disk);
            break :blk exp;
        } else raw_disk;
        var moved_raw = false;
        defer if (!moved_raw) self.gpa.free(raw);

        const imp_layer = if (self.config.layers.items.len > 0)
            layer_check.matchLayerCanon(self.config.layers.items, self.ws_root_canon, key)
        else
            null;
        const is_data_only = imp_layer != null and imp_layer.?.rule.data_only;

        // Parse each imported module (and any data_only module) independently first so unclosed `{`
        // can NEVER link across file boundaries and data_only rules apply even on single-file entries.
        if (!is_entry or is_data_only) {
            var mod_unit = try syntax.parseUnit(self.gpa, raw);
            defer mod_unit.deinit(self.gpa);
            if (!is_entry and mod_unit.parse.diagnostics.items.len > 0) {
                const d = mod_unit.parse.diagnostics.items[0];
                if (self.err_info) |info| info.setFull(self.gpa, d.code, display_path, d.line, d.col, d.message, d.tip);
                return error.ModuleSyntaxError;
            }
            if (is_data_only and mod_unit.parse.diagnostics.items.len == 0) {
                try layer_check.checkDataOnly(self.gpa, raw, &mod_unit, imp_layer.?.rule.name, display_path, self.err_info);
            }
        }

        var imports: std.ArrayList(ImportRef) = .empty;
        defer imports.deinit(self.gpa);
        var stripped: std.ArrayList(u8) = .empty;
        defer stripped.deinit(self.gpa);
        try stripped.ensureTotalCapacity(self.gpa, raw.len);

        var depth: usize = 0;
        var pos: usize = 0;
        var line_no: u32 = 1;
        while (pos < raw.len) : (line_no += 1) {
            const nl = std.mem.indexOfScalarPos(u8, raw, pos, '\n');
            const line = raw[pos..(nl orelse raw.len)];
            const next_pos = if (nl) |n| n + 1 else raw.len;

            if (depth == 0) {
                switch (mt.parseUseLineStrict(line)) {
                    .ok => |spec| {
                        try imports.append(self.gpa, .{ .spec = spec, .line = line_no, .col = mt.specColumn(line, spec) });
                        if (nl != null) stripped.appendAssumeCapacity('\n');
                        pos = next_pos;
                        continue;
                    },
                    .invalid => |reason| {
                        if (self.err_info) |info| info.setFull(
                            self.gpa,
                            "E_USE_SYNTAX",
                            display_path,
                            line_no,
                            1,
                            reason,
                            "Write `use \"./module\"` or `use ./module` with a space after `use`.",
                        );
                        return error.InvalidUseSyntax;
                    },
                    .wildcard, .none => {},
                }
            }
            mt.updateBraceDepth(line, &depth);
            stripped.appendSliceAssumeCapacity(raw[pos..next_pos]);
            pos = next_pos;
        }

        if (is_entry and imports.items.len == 0) {
            self.single_raw = raw;
            moved_raw = true;
            self.module_count = 1;
            try self.states.put(self.gpa, key, .visited);
            return;
        }
        if (self.out.capacity == 0) try self.out.ensureTotalCapacity(self.gpa, 65536);

        for (imports.items) |imp| {
            const dep = module_resolve.resolveImportPath(
                self.io,
                self.gpa,
                self.ws_root_canon,
                &self.pkg_roots,
                &self.states,
                &self.canon_cache,
                self.err_info,
                key,
                imp.spec,
                display_path,
                imp.line,
            ) catch |err| {
                if (err == error.ModuleNotFound) if (self.err_info) |info| {
                    info.set(self.gpa, try std.fmt.allocPrint(self.gpa, "module `{s}` imported by `{s}` not found", .{ imp.spec, display_path }));
                    info.setFile(self.gpa, display_path);
                    info.line = imp.line;
                    info.col = imp.col;
                };
                return err;
            };
            defer if (dep.owned) self.gpa.free(dep.path);
            if (self.config.layers.items.len > 0) {
                try layer_check.checkImport(self.io, self.gpa, self.config.layers.items, &self.pkg_roots, self.ws_root_canon, key, dep.path, display_path, imp.spec, imp.line, imp.col, self.err_info);
            }
            const dep_disp = try self.displayPathFor(dep.path);
            defer self.gpa.free(dep_disp);
            try self.visit(dep.path, dep_disp, false, imp.line);
        }

        const need_nl = stripped.items.len > 0 and stripped.items[stripped.items.len - 1] != '\n';
        try self.out.ensureUnusedCapacity(self.gpa, 12 + display_path.len + stripped.items.len + @intFromBool(need_nl));
        self.out.appendSliceAssumeCapacity("// @module ");
        self.out.appendSliceAssumeCapacity(display_path);
        self.out.appendAssumeCapacity('\n');
        self.out_line += 1;

        const mod_start_line = self.out_line;
        self.out.appendSliceAssumeCapacity(stripped.items);
        if (need_nl) self.out.appendAssumeCapacity('\n');
        const mod_lines = mt.countLines(stripped.items) + @as(u32, if (need_nl) 1 else 0);
        const mod_end_line = if (mod_lines > 0) mod_start_line + mod_lines - 1 else mod_start_line;
        self.out_line += mod_lines;

        const span_path = try self.gpa.dupe(u8, display_path);
        errdefer self.gpa.free(span_path);
        try self.spans.append(self.gpa, .{
            .path = span_path,
            .linked_start_line = mod_start_line,
            .linked_end_line = mod_end_line,
        });
        if (verify_mod.lint_file_size.isExternalDepPath(key)) {
            try self.external_module_lines.append(self.gpa, mod_start_line);
        }
        self.module_count += 1;
        try self.states.put(self.gpa, key, .visited);
    }
};

/// Loads `entry_path` and links all transitively imported `.hull` modules in
/// topological order. Single-file entries without `use` pass through unchanged
/// unless `.config.hull` `capacities` overrides rewrite table declarations.
pub fn loadLinkedSource(io: Io, gpa: std.mem.Allocator, entry_path: []const u8, err_info: ?*LoadErrorInfo) !LinkedSource {
    return loadLinkedSourceWithCaps(io, gpa, entry_path, null, err_info);
}

pub fn loadLinkedSourceWithCaps(
    io: Io,
    gpa: std.mem.Allocator,
    entry_path: []const u8,
    capacities_config_path: ?[]const u8,
    err_info: ?*LoadErrorInfo,
) !LinkedSource {
    const entry_canon = sys.realPathAlloc(io, gpa, entry_path) catch |err| {
        if (err_info) |info| info.set(gpa, try std.fmt.allocPrint(gpa, "entry module `{s}` not found", .{entry_path}));
        return err;
    };
    defer gpa.free(entry_canon);

    var cfg_err: config_loader.ConfigErrorInfo = .{};
    defer cfg_err.deinit(gpa);
    var cfg = config_loader.loadNearestConfigWithError(io, gpa, entry_canon, if (err_info != null) &cfg_err else null) catch |err| {
        if (err == error.InvalidConfig) if (err_info) |info| {
            info.setFull(gpa, "E_CONFIG", cfg_err.path orelse ".config.hull", cfg_err.line, cfg_err.col, cfg_err.message orelse "invalid .config.hull", "Fix the syntax or value in `.config.hull`.");
        };
        return err;
    };
    defer cfg.deinit(gpa);
    if (capacities_config_path) |cap_path| {
        try capacity_override.mergeCapacitiesFromFile(io, gpa, &cfg, cap_path, err_info);
    }

    const raw_root = cfg.config_dir orelse (std.fs.path.dirname(entry_canon) orelse ".");
    const ws_root_canon = sys.realPathAlloc(io, gpa, raw_root) catch try gpa.dupe(u8, raw_root);
    const cwd_canon = sys.realPathAlloc(io, gpa, ".") catch null;

    var loader: Loader = .{
        .io = io,
        .gpa = gpa,
        .config = &cfg,
        .entry_canon = entry_canon,
        .ws_root_canon = ws_root_canon,
        .cwd_canon = cwd_canon,
        .err_info = err_info,
    };
    defer loader.deinit();
    try loader.initRoots();

    try loader.visit(entry_canon, entry_path, true, 1);
    const embedded_files: []EmbeddedFile = if (loader.embeds.items.len > 0) try loader.embeds.toOwnedSlice(gpa) else &.{};
    errdefer {
        for (embedded_files) |ef| ef.deinit(gpa);
        if (embedded_files.len > 0) gpa.free(embedded_files);
    }
    const spans: []ModuleSpan = if (loader.spans.items.len > 0) try loader.spans.toOwnedSlice(gpa) else &.{};
    errdefer {
        for (spans) |sp| gpa.free(sp.path);
        if (spans.len > 0) gpa.free(spans);
    }
    const ext_lines: []u32 = if (loader.external_module_lines.items.len > 0) try loader.external_module_lines.toOwnedSlice(gpa) else &.{};
    errdefer if (ext_lines.len > 0) gpa.free(ext_lines);
    var final_src: []u8 = if (loader.single_raw) |raw| blk: {
        loader.single_raw = null;
        break :blk raw;
    } else try loader.out.toOwnedSlice(gpa);
    errdefer gpa.free(final_src);

    var applied_caps: u32 = 0;
    var capacity_spans: []mt.CapacitySpan = &.{};
    errdefer if (capacity_spans.len > 0) gpa.free(capacity_spans);
    if (cfg.capacities.count() > 0) {
        const res = try capacity_override.applyOverrides(gpa, final_src, &cfg.capacities, spans, entry_path, err_info);
        applied_caps = res.applied_count;
        capacity_spans = res.capacity_spans;
        if (res.source) |rewritten| {
            gpa.free(final_src);
            final_src = rewritten;
        }
    }
    var diff_synthesized: u32 = 0;
    var user_source_len: ?usize = null;
    var diff_err: ir_mod.diff_synth.DiffError = .{};
    const diff_res = ir_mod.diff_synth.expandDiffSource(gpa, final_src, &diff_err) catch |err| {
        if (err == error.DiffCompileFailed) if (err_info) |info| {
            var tmp_ls: LinkedSource = .{ .source = final_src, .module_count = loader.module_count, .spans = spans };
            const loc = tmp_ls.mapLine(entry_path, diff_err.line);
            info.setFull(gpa, diff_err.code, loc.file, loc.line, diff_err.col, diff_err.message, diff_err.tip);
        };
        return err;
    };
    if (diff_res.source) |expanded_diff| {
        gpa.free(final_src);
        final_src = expanded_diff;
        diff_synthesized = diff_res.count;
        user_source_len = diff_res.user_source_len;
    }
    return .{
        .source = final_src,
        .module_count = loader.module_count,
        .embedded_files = embedded_files,
        .spans = spans,
        .capacity_overrides_applied = applied_caps,
        .capacity_spans = capacity_spans,
        .diff_synthesized = diff_synthesized,
        .user_source_len = user_source_len,
        .entry_is_external = verify_mod.lint_file_size.isExternalDepPath(entry_canon),
        .external_module_lines = ext_lines,
    };
}

test {
    _ = @import("embed_loader.zig");
    _ = @import("tests_embed.zig");
    _ = @import("cmd_test_dev.zig");
    _ = @import("tests_module_loader.zig");
    _ = @import("tests_capacities.zig");
    _ = @import("tests_stagger_parity.zig");
}
