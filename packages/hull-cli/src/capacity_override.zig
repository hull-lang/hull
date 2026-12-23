//! Token-accurate `.config.hull` `capacities { TableName: N }` override pass.
//! Rewrites matching `hull Name[OldCap]` declarations (and matching `[OldCap]`
//! column lengths) in linked source while preserving exact 1-based line numbers
//! across all `ModuleSpan`s, CAS hashes, verifier/prover bounds, Wasm/WGSL/Sim
//! layouts, and `@budget` proofs.

const std = @import("std");
const Io = std.Io;
const sys = @import("hull_sys");
const syntax = @import("hull_syntax");
const config_loader = @import("config_loader.zig");
const mt = @import("module_types.zig");

const lexer = syntax.lexer;
const ast = syntax.ast;
const Tag = lexer.Tag;
const TokenList = lexer.TokenList;

pub const ApplyResult = struct {
    source: ?[]u8 = null,
    applied_count: u32 = 0,
    capacity_spans: []mt.CapacitySpan = &.{},
};

const Edit = struct {
    start: u32,
    end: u32,
    new_cap: u32,
    wrap_brackets: bool,
};

pub fn applyOverrides(
    gpa: std.mem.Allocator,
    source: []const u8,
    capacities: *const std.StringHashMapUnmanaged(u32),
    spans: []const mt.ModuleSpan,
    default_path: []const u8,
    err_info: ?*mt.LoadErrorInfo,
) !ApplyResult {
    if (capacities.count() == 0) return .{};

    var unit = try syntax.parseUnit(gpa, source);
    defer unit.deinit(gpa);
    if (unit.parse.diagnostics.items.len > 0) return .{};

    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const name_toks = decls.items(.name_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);
    const caps = decls.items(.capacity);
    const policies = decls.items(.policy);
    const uniforms = decls.items(.is_uniform);
    const layouts = decls.items(.layout_kind);

    var edits: std.ArrayList(Edit) = .empty;
    defer edits.deinit(gpa);
    var applied_count: u32 = 0;

    for (kinds, 0..) |k, di| {
        if (k != .hull) continue;
        const name = unit.pool.slice(name_ids[di]);
        const new_cap = capacities.get(name) orelse continue;
        const old_cap = caps[di];

        if (uniforms[di] and new_cap != 1) {
            if (err_info) |info| {
                const pos = lineColAt(source, starts[name_toks[di]]);
                const loc = mapSpanLine(spans, default_path, pos.line);
                const msg = try std.fmt.allocPrint(
                    gpa,
                    "cannot override capacity of `uniform hull` `{s}` to {d} (uniform tables must have capacity 1)",
                    .{ name, new_cap },
                );
                defer gpa.free(msg);
                const tip = try std.fmt.allocPrint(
                    gpa,
                    "Remove `{s}` from `capacities` in `.config.hull` or set it to `1`.",
                    .{name},
                );
                defer gpa.free(tip);
                info.setFull(gpa, "E_CONFIG_CAPACITY", loc.file, loc.line, pos.col, msg, tip);
            }
            return error.CapacityOverrideInvalid;
        }
        if (policies[di] == .ring and !std.math.isPowerOfTwo(new_cap)) {
            if (err_info) |info| {
                const pos = lineColAt(source, starts[name_toks[di]]);
                const loc = mapSpanLine(spans, default_path, pos.line);
                const next_p2 = nextPowerOfTwoU64(new_cap);
                const msg = try std.fmt.allocPrint(
                    gpa,
                    "cannot override `ring` table `{s}` capacity to {d} (ring tables require a power-of-2 capacity)",
                    .{ name, new_cap },
                );
                defer gpa.free(msg);
                const tip = try std.fmt.allocPrint(
                    gpa,
                    "Set `capacities.{s}` in `.config.hull` to a power of 2 such as `{d}`.",
                    .{ name, next_p2 },
                );
                defer gpa.free(tip);
                info.setFull(gpa, "E_CONFIG_CAPACITY", loc.file, loc.line, pos.col, msg, tip);
            }
            return error.CapacityOverrideInvalid;
        }
        if (layouts[di] == .aosoa4 and (new_cap < 4 or (new_cap % 4) != 0)) {
            if (err_info) |info| {
                const pos = lineColAt(source, starts[name_toks[di]]);
                const loc = mapSpanLine(spans, default_path, pos.line);
                const rounded: u32 = if (new_cap < 4) 4 else if (new_cap > 0xFFFF_FFFC) 0xFFFF_FFFC else ((new_cap + 3) & ~@as(u32, 3));
                const msg = try std.fmt.allocPrint(
                    gpa,
                    "cannot override `@layout(aosoa4)` table `{s}` capacity to {d} (must be >= 4 and a multiple of 4)",
                    .{ name, new_cap },
                );
                defer gpa.free(msg);
                const tip = try std.fmt.allocPrint(
                    gpa,
                    "Set `capacities.{s}` in `.config.hull` to a multiple of 4 >= 4 such as `{d}`.",
                    .{ name, rounded },
                );
                defer gpa.free(tip);
                info.setFull(gpa, "E_LAYOUT_INVALID", loc.file, loc.line, pos.col, msg, tip);
            }
            return error.CapacityOverrideInvalid;
        }
        if (new_cap == old_cap) continue;
        applied_count += 1;

        const name_tok = name_toks[di];
        const body_start = body_starts[di];
        const hi = skipComments(tags, name_tok + 1, body_start);
        if (hi < body_start and tags[hi] == .l_bracket) {
            const num_tok = skipComments(tags, hi + 1, body_start);
            if (num_tok < body_start and tags[num_tok] == .number) {
                try edits.append(gpa, .{
                    .start = starts[num_tok],
                    .end = @intCast(lexer.tokenEnd(source, .number, starts[num_tok])),
                    .new_cap = new_cap,
                    .wrap_brackets = false,
                });
            }
        } else {
            const name_end: u32 = @intCast(lexer.tokenEnd(source, tags[name_tok], starts[name_tok]));
            try edits.append(gpa, .{
                .start = name_end,
                .end = name_end,
                .new_cap = new_cap,
                .wrap_brackets = true,
            });
        }

        const limit: usize = end_toks[di] -| 1;
        var ti: usize = body_start + 1;
        while (ti < limit) {
            if (tags[ti] == .comment) {
                ti += 1;
                continue;
            }
            if (tags[ti] == .kw_index or tags[ti] == .kw_derived) {
                ti = skipLineEntry(source, tokens, ti, limit);
                continue;
            }
            if (isWordTag(tags[ti])) {
                const colon_i = skipComments(tags, ti + 1, limit);
                if (colon_i < limit and tags[colon_i] == .colon) {
                    ti = try scanColumnType(gpa, source, tokens, colon_i + 1, limit, old_cap, new_cap, true, &edits);
                    continue;
                }
            }
            ti += 1;
        }
    }

    if (edits.items.len == 0) return .{ .source = null, .applied_count = applied_count };

    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.ensureTotalCapacity(gpa, source.len + edits.items.len * 16);

    var cap_spans = try gpa.alloc(mt.CapacitySpan, edits.items.len);
    errdefer gpa.free(cap_spans);

    var cursor: usize = 0;
    var num_buf: [24]u8 = undefined;
    for (edits.items, 0..) |ed, ei| {
        std.debug.assert(ed.start >= cursor and ed.end >= ed.start and ed.end <= source.len);
        try out.appendSlice(gpa, source[cursor..ed.start]);
        const new_start: u32 = @intCast(out.items.len);
        const repl = if (ed.wrap_brackets)
            std.fmt.bufPrint(&num_buf, "[{d}]", .{ed.new_cap}) catch unreachable
        else
            std.fmt.bufPrint(&num_buf, "{d}", .{ed.new_cap}) catch unreachable;
        try out.appendSlice(gpa, repl);
        const new_end: u32 = @intCast(out.items.len);
        cap_spans[ei] = .{
            .orig_start = ed.start,
            .orig_end = ed.end,
            .new_start = new_start,
            .new_end = new_end,
        };
        cursor = ed.end;
    }
    try out.appendSlice(gpa, source[cursor..]);
    return .{
        .source = try out.toOwnedSlice(gpa),
        .applied_count = applied_count,
        .capacity_spans = cap_spans,
    };
}

/// Reads an explicit `.config.hull` file and merges its `capacities` entries into `cfg`
/// (higher precedence than any package-local `.config.hull` capacities).
pub fn mergeCapacitiesFromFile(
    io: Io,
    gpa: std.mem.Allocator,
    cfg: *config_loader.SlabConfig,
    cap_cfg_path: []const u8,
    err_info: ?*mt.LoadErrorInfo,
) !void {
    const cap_canon = sys.realPathAlloc(io, gpa, cap_cfg_path) catch {
        if (err_info) |info| {
            const msg = try std.fmt.allocPrint(gpa, "capacities config `{s}` not found", .{cap_cfg_path});
            defer gpa.free(msg);
            info.setFull(gpa, "E_CONFIG", cap_cfg_path, 1, 1, msg, "Pass a valid path to `.config.hull` via `--capacities-from=<path>`.");
        }
        return error.InvalidConfig;
    };
    defer gpa.free(cap_canon);

    if (cfg.config_dir) |cdir| {
        const cur_path = try std.fs.path.join(gpa, &.{ cdir, ".config.hull" });
        defer gpa.free(cur_path);
        if (sys.realPathAlloc(io, gpa, cur_path)) |cur_canon| {
            defer gpa.free(cur_canon);
            if (std.mem.eql(u8, cur_canon, cap_canon)) return;
        } else |_| {}
    }

    const raw = sys.readFileAlloc(io, gpa, cap_canon) catch {
        if (err_info) |info| {
            const msg = try std.fmt.allocPrint(gpa, "failed to read capacities config `{s}`", .{cap_cfg_path});
            defer gpa.free(msg);
            info.setFull(gpa, "E_CONFIG", cap_cfg_path, 1, 1, msg, "Ensure the `--capacities-from` file is readable.");
        }
        return error.InvalidConfig;
    };
    defer gpa.free(raw);

    const cfg_dir = std.fs.path.dirname(cap_canon) orelse ".";
    var cfg_err: config_loader.ConfigErrorInfo = .{};
    defer cfg_err.deinit(gpa);
    var extra = config_loader.parseConfigWithError(gpa, raw, cfg_dir, cap_cfg_path, if (err_info != null) &cfg_err else null) catch |err| {
        if (err == error.InvalidConfig) if (err_info) |info| {
            info.setFull(gpa, "E_CONFIG", cfg_err.path orelse cap_cfg_path, cfg_err.line, cfg_err.col, cfg_err.message orelse "invalid .config.hull", "Fix the syntax or value in `.config.hull`.");
        };
        return err;
    };
    defer extra.deinit(gpa);

    var it = extra.capacities.iterator();
    while (it.next()) |e| {
        if (cfg.capacities.getPtr(e.key_ptr.*)) |slot| {
            slot.* = e.value_ptr.*;
            continue;
        }
        const k = try gpa.dupe(u8, e.key_ptr.*);
        errdefer gpa.free(k);
        try cfg.capacities.put(gpa, k, e.value_ptr.*);
    }
}

fn scanColumnType(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    limit: usize,
    old_cap: u32,
    new_cap: u32,
    allow_array_rewrite: bool,
    edits: *std.ArrayList(Edit),
) !usize {
    const tags = tokens.items(.tag);
    const starts = tokens.items(.start);
    var i = skipComments(tags, start, limit);
    if (i >= limit) return i;

    if (tags[i] == .question) {
        return scanColumnType(gpa, source, tokens, i + 1, limit, old_cap, new_cap, allow_array_rewrite, edits);
    }
    if (tags[i] == .l_bracket) {
        i = skipComments(tags, i + 1, limit);
        if (i < limit and tags[i] == .number) {
            if (allow_array_rewrite) {
                const col_len = ast.parseUnsignedStripUnderscore(lexer.sliceOf(source, tokens, i)) orelse 0;
                if (col_len == old_cap) {
                    try edits.append(gpa, .{
                        .start = starts[i],
                        .end = @intCast(lexer.tokenEnd(source, .number, starts[i])),
                        .new_cap = new_cap,
                        .wrap_brackets = false,
                    });
                }
            }
            i = skipComments(tags, i + 1, limit);
        }
        if (i < limit and tags[i] == .r_bracket) i += 1;
        return scanColumnType(gpa, source, tokens, i, limit, old_cap, new_cap, false, edits);
    }

    const word = lexer.sliceOf(source, tokens, i);
    if (std.mem.eql(u8, word, "Untrusted")) {
        const lp = skipComments(tags, i + 1, limit);
        if (lp < limit and tags[lp] == .l_paren) {
            const inner_end = try scanColumnType(gpa, source, tokens, lp + 1, limit, old_cap, new_cap, allow_array_rewrite, edits);
            var end_i = skipComments(tags, inner_end, limit);
            if (end_i < limit and tags[end_i] == .r_paren) end_i += 1;
            return end_i;
        }
    }

    const next_i = skipComments(tags, i + 1, limit);
    if (next_i < limit and tags[next_i] == .l_paren) {
        return skipBalancedParens(tags, next_i, limit);
    }
    return i + 1;
}

fn skipLineEntry(source: []const u8, tokens: *const TokenList, start: usize, limit: usize) usize {
    const tags = tokens.items(.tag);
    var i = start + 1;
    while (i < limit) : (i += 1) {
        if (lexer.hasNewlineBetween(source, tokens, i - 1, i)) break;
        if (tags[i] == .l_paren) {
            i = skipBalancedParens(tags, i, limit);
            if (i >= limit) break;
            i -= 1;
        }
    }
    return i;
}

fn skipBalancedParens(tags: []const Tag, start: usize, limit: usize) usize {
    if (start >= limit or tags[start] != .l_paren) return start;
    var depth: usize = 0;
    var i = start;
    while (i < limit) : (i += 1) {
        if (tags[i] == .l_paren) depth += 1 else if (tags[i] == .r_paren) {
            depth -= 1;
            if (depth == 0) return i + 1;
        }
    }
    return limit;
}

fn skipComments(tags: []const Tag, start: usize, limit: usize) usize {
    var i = start;
    while (i < limit and tags[i] == .comment) : (i += 1) {}
    return i;
}

fn isWordTag(t: Tag) bool {
    return t == .ident or (@intFromEnum(t) >= @intFromEnum(Tag.kw_pub) and @intFromEnum(t) <= @intFromEnum(Tag.kw_none));
}

fn lineColAt(source: []const u8, byte_offset: u32) struct { line: u32, col: u32 } {
    var line: u32 = 1;
    var col: u32 = 1;
    const end = @min(@as(usize, byte_offset), source.len);
    for (source[0..end]) |c| {
        if (c == '\n') {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    return .{ .line = line, .col = col };
}

fn nextPowerOfTwoU64(n: u32) u64 {
    var p: u64 = 1;
    while (p < n) p <<= 1;
    return p;
}

fn mapSpanLine(spans: []const mt.ModuleSpan, default_path: []const u8, linked_line: u32) mt.SourceLoc {
    const ln: u32 = if (linked_line == 0) 1 else linked_line;
    for (spans) |sp| {
        if (ln >= sp.linked_start_line and ln <= sp.linked_end_line) {
            return .{ .file = sp.path, .line = ln - sp.linked_start_line + 1 };
        }
    }
    return .{ .file = default_path, .line = ln };
}
