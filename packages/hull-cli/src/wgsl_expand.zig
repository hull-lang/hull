//! Native `// @hull-structs "<target>"` expansion for `hull check --wgsl`.
//! Matches `@hull-lang/vite` (`js/hull-vite/src/wgsl.ts`) 1:1: resolves relative and
//! `.config.hull` package paths, compiles the referenced `.hull` module to `structs.wgsl`
//! (including `@shared fn` helpers and RNG helpers), substitutes inline, and preserves a
//! line-mapping table so diagnostics and `peak_line` map back to original `.wgsl` lines.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const emit_wasm = @import("hull_emit_wasm");
const config_loader = @import("config_loader.zig");
const embed_loader = @import("embed_loader.zig");
const module_loader = @import("module_loader.zig");
const mt = @import("module_types.zig");
const json_out = @import("json_out.zig");
const enables = @import("wgsl_expand_enables.zig");

pub const StructsDirective = struct {
    spec: []const u8,
    line: u32,
    col: u32,
};

pub const ExpandDiag = struct {
    code: []const u8,
    line: u32,
    col: u32,
    message: []u8,
    tip: []u8,

    pub fn deinit(self: ExpandDiag, gpa: std.mem.Allocator) void {
        gpa.free(self.message);
        gpa.free(self.tip);
    }
};

pub const LineSegment = struct {
    exp_start: u32,
    exp_end: u32,
    orig_line: u32,
    injected_spec: ?[]const u8 = null,
};

pub const MappedLine = struct {
    line: u32,
    injected_spec: ?[]const u8 = null,
};

pub const ExpandedWgsl = struct {
    source: []u8,
    segments: []LineSegment,
    specs: [][]u8,

    pub fn deinit(self: *ExpandedWgsl, gpa: std.mem.Allocator) void {
        gpa.free(self.source);
        gpa.free(self.segments);
        for (self.specs) |s| gpa.free(s);
        gpa.free(self.specs);
        self.* = undefined;
    }

    pub fn mapLine(self: *const ExpandedWgsl, exp_line: u32) MappedLine {
        for (self.segments) |seg| {
            if (exp_line >= seg.exp_start and exp_line <= seg.exp_end) {
                if (seg.injected_spec) |spec| {
                    return .{ .line = seg.orig_line, .injected_spec = spec };
                }
                return .{ .line = seg.orig_line + (exp_line - seg.exp_start), .injected_spec = null };
            }
        }
        return .{ .line = exp_line, .injected_spec = null };
    }
};

pub const StructsCache = std.StringHashMapUnmanaged([]u8);

pub fn deinitCache(gpa: std.mem.Allocator, cache: *StructsCache) void {
    var it = cache.iterator();
    while (it.next()) |e| {
        gpa.free(e.key_ptr.*);
        gpa.free(e.value_ptr.*);
    }
    cache.deinit(gpa);
}

/// Parses a standalone `// @hull-structs "<spec>"` or `// @hull-structs '<spec>'` line,
/// matching `HULL_STRUCTS_RE = /^([ \t]*)\/\/\s*@hull-structs\s+["']([^"']+)["'][ \t]*$/gm`.
pub fn parseDirective(raw_line: []const u8, line_no: u32) ?StructsDirective {
    const line = std.mem.trimEnd(u8, raw_line, "\r");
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
    var tail = close + 1;
    while (tail < line.len and (line[tail] == ' ' or line[tail] == '\t')) : (tail += 1) {}
    if (tail != line.len) return null;
    return .{ .spec = line[start..close], .line = line_no, .col = @intCast(start + 1) };
}

pub fn hasDirective(raw_wgsl: []const u8) bool {
    var pos: usize = 0;
    var line_no: u32 = 1;
    var block_depth: usize = 0;
    while (pos < raw_wgsl.len) : (line_no += 1) {
        const nl = std.mem.indexOfScalarPos(u8, raw_wgsl, pos, '\n');
        const line = raw_wgsl[pos..(nl orelse raw_wgsl.len)];
        if (block_depth == 0 and parseDirective(line, line_no) != null) return true;
        block_depth = enables.advanceBlockCommentDepth(line, block_depth);
        pos = if (nl) |n| n + 1 else raw_wgsl.len;
    }
    return false;
}

pub fn resolveSpecPath(
    gpa: std.mem.Allocator,
    packages: *const std.StringHashMapUnmanaged([]u8),
    shader_dir: []const u8,
    spec: []const u8,
) ![]u8 {
    if (std.fs.path.isAbsolute(spec)) return gpa.dupe(u8, spec);
    if (!std.mem.startsWith(u8, spec, "./") and
        !std.mem.startsWith(u8, spec, "../") and
        !std.mem.eql(u8, spec, ".") and
        !std.mem.eql(u8, spec, ".."))
    {
        const sp = mt.splitPackageSpec(spec);
        if (packages.get(sp.pkg)) |pkg_root| {
            const sub = if (sp.sub) |s| (if (s.len > 0) s else "index.hull") else "index.hull";
            return std.fs.path.resolve(gpa, &.{ pkg_root, sub });
        }
    }
    return std.fs.path.resolve(gpa, &.{ shader_dir, spec });
}

fn pushDiag(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(ExpandDiag),
    code: []const u8,
    line: u32,
    col: u32,
    msg: []u8,
    tip: []const u8,
) !void {
    errdefer gpa.free(msg);
    const tip_owned = try gpa.dupe(u8, tip);
    errdefer gpa.free(tip_owned);
    try out.append(gpa, .{ .code = code, .line = line, .col = col, .message = msg, .tip = tip_owned });
}

fn countNewlines(s: []const u8) u32 {
    var n: u32 = 0;
    for (s) |c| if (c == '\n') {
        n += 1;
    };
    return n;
}

fn compileTargetStructs(
    io: Io,
    gpa: std.mem.Allocator,
    resolved_path: []const u8,
    spec: []const u8,
    ref_line: u32,
    ref_col: u32,
    cap_cfg: ?[]const u8,
    shader_cfg: *const config_loader.SlabConfig,
    cache: *StructsCache,
    out_diags: *std.ArrayList(ExpandDiag),
) !?[]const u8 {
    const canon = sys.realPathAlloc(io, gpa, resolved_path) catch {
        const msg = try std.fmt.allocPrint(gpa, "@hull-structs target not found: \"{s}\" ({s})", .{ spec, resolved_path });
        try pushDiag(gpa, out_diags, "E_WGSL_STRUCTS_NOT_FOUND", ref_line, ref_col, msg, "Verify the `.hull` path or `.config.hull` `packages` mapping.");
        return null;
    };
    defer gpa.free(canon);

    if (cache.get(canon)) |cached| return cached;

    var auto_cap_path: ?[]u8 = null;
    defer if (auto_cap_path) |p| gpa.free(p);
    var effective_cap = cap_cfg;
    if (effective_cap == null and shader_cfg.capacities.count() > 0) {
        if (shader_cfg.config_dir) |cdir| {
            const cdir_canon = sys.realPathAlloc(io, gpa, cdir) catch try gpa.dupe(u8, cdir);
            defer gpa.free(cdir_canon);
            if (!embed_loader.isPathWithinRoot(canon, cdir_canon)) {
                auto_cap_path = try std.fs.path.join(gpa, &.{ cdir, ".config.hull" });
                effective_cap = auto_cap_path;
            }
        }
    }

    var load_err: module_loader.LoadErrorInfo = .{};
    defer load_err.deinit(gpa);
    var linked = module_loader.loadLinkedSourceWithCaps(io, gpa, canon, effective_cap, &load_err) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            const meta = json_out.resolveLoadError(err, &load_err);
            const msg = try std.fmt.allocPrint(gpa, "@hull-structs \"{s}\": {s}", .{ spec, meta.message });
            try pushDiag(gpa, out_diags, "E_WGSL_STRUCTS_COMPILE", ref_line, ref_col, msg, meta.tip);
            return null;
        },
    };
    defer linked.deinit(gpa);

    var unit = try syntax.parseUnit(gpa, linked.source);
    defer unit.deinit(gpa);
    if (unit.parse.diagnostics.items.len > 0) {
        const d = unit.parse.diagnostics.items[0];
        const msg = try std.fmt.allocPrint(gpa, "@hull-structs \"{s}\": parse error: {s}", .{ spec, d.message });
        try pushDiag(gpa, out_diags, "E_WGSL_STRUCTS_COMPILE", ref_line, ref_col, msg, "Fix syntax errors in the referenced `.hull` module.");
        return null;
    }

    var ir = try ir_mod.lower(gpa, linked.source, &unit);
    defer ir.deinit(gpa);

    var funcs = try emit_wasm.wasm_prog_ir.collectFunctions(gpa, linked.source, &unit, &ir);
    defer {
        for (funcs.items) |*f| f.deinit(gpa);
        funcs.deinit(gpa);
    }

    var layout = try emit_wasm.wasm_prog_ir.buildSlabLayout(gpa, linked.source, &unit, &ir, funcs.items);
    defer layout.deinit(gpa);

    var diag: emit_wasm.CompileDiag = .{};
    const raw_structs = emit_wasm.emitWgslStructsWithShared(gpa, &layout, linked.source, &unit, &diag) catch |err| switch (err) {
        error.OutOfMemory => return err,
        else => {
            const detail = if (diag.message.len > 0) diag.message else @errorName(err);
            const msg = try std.fmt.allocPrint(gpa, "@hull-structs \"{s}\": {s}", .{ spec, detail });
            try pushDiag(gpa, out_diags, "E_WGSL_STRUCTS_COMPILE", ref_line, ref_col, msg, if (diag.hint.len > 0) diag.hint else "Fix WGSL lowering errors in the referenced `.hull` module.");
            return null;
        },
    };
    defer gpa.free(raw_structs);

    const trimmed = std.mem.trimEnd(u8, raw_structs, "\r\n");
    const val = try gpa.dupe(u8, trimmed);
    errdefer gpa.free(val);
    const key = try gpa.dupe(u8, canon);
    errdefer gpa.free(key);
    try cache.put(gpa, key, val);
    return val;
}

/// Expands all `// @hull-structs "<spec>"` directives in `raw_wgsl`, returning an
/// `ExpandedWgsl` with a line map back to the original `.wgsl` file.
/// Returns `null` if any directive fails (errors are appended to `out_diags`).
pub fn expandWgsl(
    io: Io,
    gpa: std.mem.Allocator,
    shader_path: []const u8,
    raw_wgsl: []const u8,
    shader_cfg: *const config_loader.SlabConfig,
    cap_cfg: ?[]const u8,
    cache: *StructsCache,
    out_diags: *std.ArrayList(ExpandDiag),
) !?ExpandedWgsl {
    const shader_canon = sys.realPathAlloc(io, gpa, shader_path) catch try gpa.dupe(u8, shader_path);
    defer gpa.free(shader_canon);
    const shader_dir = std.fs.path.dirname(shader_canon) orelse ".";

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    var segments: std.ArrayList(LineSegment) = .empty;
    errdefer segments.deinit(gpa);
    var specs: std.ArrayList([]u8) = .empty;
    errdefer {
        for (specs.items) |s| gpa.free(s);
        specs.deinit(gpa);
    }

    var existing_enables: std.StringHashMapUnmanaged(void) = .empty;
    defer existing_enables.deinit(gpa);
    try enables.collectExistingEnables(gpa, raw_wgsl, &existing_enables);

    var hoisted_enables: std.ArrayList([]u8) = .empty;
    defer {
        for (hoisted_enables.items) |h| gpa.free(h);
        hoisted_enables.deinit(gpa);
    }
    var first_hoist_orig_line: u32 = 1;
    var first_hoist_spec: ?[]const u8 = null;

    var failed = false;
    var pos: usize = 0;
    var orig_line: u32 = 1;
    var exp_line: u32 = 1;
    var block_depth: usize = 0;
    var user_exp_start: ?u32 = null;
    var user_orig_start: u32 = 1;

    while (pos < raw_wgsl.len) : (orig_line += 1) {
        const nl = std.mem.indexOfScalarPos(u8, raw_wgsl, pos, '\n');
        const line_end = nl orelse raw_wgsl.len;
        const raw_line = raw_wgsl[pos..line_end];
        const next_pos = if (nl) |n| n + 1 else raw_wgsl.len;

        const dir_opt = if (block_depth == 0) parseDirective(raw_line, orig_line) else null;
        if (dir_opt) |ref| {
            if (user_exp_start) |us| {
                try segments.append(gpa, .{
                    .exp_start = us,
                    .exp_end = exp_line - 1,
                    .orig_line = user_orig_start,
                    .injected_spec = null,
                });
                user_exp_start = null;
            }
            const resolved = try resolveSpecPath(gpa, &shader_cfg.packages, shader_dir, ref.spec);
            defer gpa.free(resolved);

            const structs_opt = try compileTargetStructs(
                io,
                gpa,
                resolved,
                ref.spec,
                ref.line,
                ref.col,
                cap_cfg,
                shader_cfg,
                cache,
                out_diags,
            );
            if (structs_opt) |structs_text| {
                try specs.ensureUnusedCapacity(gpa, 1);
                const spec_owned = try gpa.dupe(u8, ref.spec);
                specs.appendAssumeCapacity(spec_owned);

                var stripped: std.ArrayList(u8) = .empty;
                defer stripped.deinit(gpa);
                if (try enables.stripEnablesFromStructs(gpa, structs_text, &existing_enables, &hoisted_enables, &stripped)) {
                    if (first_hoist_spec == null) {
                        first_hoist_orig_line = orig_line;
                        first_hoist_spec = spec_owned;
                    }
                }
                const inlined_text = std.mem.trimEnd(u8, stripped.items, "\r\n");

                const seg_start = exp_line;
                try out.print(gpa, "// --- begin @hull-structs \"{s}\" ---\n", .{ref.spec});
                exp_line += 1;
                if (inlined_text.len > 0) {
                    try out.appendSlice(gpa, inlined_text);
                    try out.append(gpa, '\n');
                    exp_line += countNewlines(inlined_text) + 1;
                }
                try out.print(gpa, "// --- end @hull-structs \"{s}\" ---", .{ref.spec});
                if (nl != null) try out.append(gpa, '\n');
                const seg_end = exp_line;
                exp_line += 1;

                try segments.append(gpa, .{
                    .exp_start = seg_start,
                    .exp_end = seg_end,
                    .orig_line = orig_line,
                    .injected_spec = spec_owned,
                });
            } else {
                failed = true;
            }
        } else {
            block_depth = enables.advanceBlockCommentDepth(raw_line, block_depth);
            if (user_exp_start == null) {
                user_exp_start = exp_line;
                user_orig_start = orig_line;
            }
            try out.appendSlice(gpa, raw_wgsl[pos..next_pos]);
            exp_line += 1;
        }
        pos = next_pos;
    }

    if (user_exp_start) |us| {
        try segments.append(gpa, .{
            .exp_start = us,
            .exp_end = exp_line - 1,
            .orig_line = user_orig_start,
            .injected_spec = null,
        });
    }

    if (failed) {
        out.deinit(gpa);
        segments.deinit(gpa);
        for (specs.items) |s| gpa.free(s);
        specs.deinit(gpa);
        return null;
    }

    if (hoisted_enables.items.len > 0) {
        var prefixed: std.ArrayList(u8) = .empty;
        errdefer prefixed.deinit(gpa);
        for (hoisted_enables.items) |ext| {
            try prefixed.print(gpa, "enable {s};\n", .{ext});
        }
        try prefixed.appendSlice(gpa, out.items);

        const shift: u32 = @intCast(hoisted_enables.items.len);
        try segments.ensureUnusedCapacity(gpa, 1);
        for (segments.items) |*seg| {
            seg.exp_start += shift;
            seg.exp_end += shift;
        }
        segments.insertAssumeCapacity(0, .{
            .exp_start = 1,
            .exp_end = shift,
            .orig_line = first_hoist_orig_line,
            .injected_spec = first_hoist_spec,
        });

        out.deinit(gpa);
        out = prefixed;
        prefixed = .empty;
    }

    const specs_slice = try specs.toOwnedSlice(gpa);
    errdefer {
        for (specs_slice) |s| gpa.free(s);
        gpa.free(specs_slice);
    }
    const segs_slice = try segments.toOwnedSlice(gpa);
    errdefer gpa.free(segs_slice);
    const src_slice = try out.toOwnedSlice(gpa);
    return .{ .source = src_slice, .segments = segs_slice, .specs = specs_slice };
}
