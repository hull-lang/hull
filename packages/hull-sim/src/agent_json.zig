//! Agent Control Plane JSON Serialization (`uiIndexJson`, `uiQueryJson`, `commitResultJson`).
//! Pure Layer 1 module importing ONLY `std`, `slab_syntax`, and `sim_types`.

const std = @import("std");
const syntax = @import("hull_syntax");
const lexer = syntax.lexer;
const ast = syntax.ast;
const Tag = lexer.Tag;
const types = @import("sim_types.zig");
const Handle = types.Handle;
const TableSlab = types.TableSlab;

pub const CommitResult = struct {
    ok: bool,
    code: []const u8 = "OK",
    dry_run: bool = false,
    state_rev: u32,
    dirty_mask: u32,
    handle: ?Handle = null,
};

/// Generates a compact JSON catalog of tables, fields, actions, views, and `state_rev`.
pub fn uiIndexJson(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit) ![]u8 {
    return uiIndexJsonWithRev(gpa, source, unit, 0);
}

/// Generates the compact UI index JSON catalog stamped with a live `state_rev`.
pub fn uiIndexJsonWithRev(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    state_rev: u32,
) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    const kinds = unit.parse.decls.items(.kind);
    const name_ids = unit.parse.decls.items(.name_id);
    const name_toks = unit.parse.decls.items(.name_tok);
    const body_starts = unit.parse.decls.items(.body_start_tok);
    const end_toks = unit.parse.decls.items(.end_tok);
    const caps = unit.parse.decls.items(.capacity);
    const policies = unit.parse.decls.items(.policy);
    const tags = unit.tokens.items(.tag);

    try out.print(gpa, "{{\"state_rev\":{d},\"tables\":[", .{state_rev});

    var first_table = true;
    for (kinds, 0..) |k, idx| {
        if (k != .hull) continue;
        if (!first_table) try out.append(gpa, ',');
        first_table = false;

        try out.appendSlice(gpa, "{\"name\":");
        try appendJsonEscaped(gpa, &out, unit.pool.slice(name_ids[idx]));
        try out.print(gpa, ",\"capacity\":{d},\"policy\":\"{s}\",\"fields\":[", .{ caps[idx], policyName(policies[idx]) });

        var fields: std.ArrayList([]const u8) = .empty;
        defer fields.deinit(gpa);
        var indexes: std.ArrayList([]const u8) = .empty;
        defer indexes.deinit(gpa);
        var derived: std.ArrayList([]const u8) = .empty;
        defer derived.deinit(gpa);

        const body_lo: usize = body_starts[idx] + 1;
        const body_hi: usize = if (end_toks[idx] > 0) end_toks[idx] - 1 else body_lo;
        try scanTableMembers(gpa, source, unit, tags, body_lo, body_hi, &fields, &indexes, &derived);

        try appendStringArray(gpa, &out, fields.items);
        try out.appendSlice(gpa, "],\"indexes\":[");
        try appendStringArray(gpa, &out, indexes.items);
        try out.appendSlice(gpa, "],\"derived\":[");
        try appendStringArray(gpa, &out, derived.items);
        try out.appendSlice(gpa, "]}");
    }

    try out.appendSlice(gpa, "],\"actions\":[");
    var first_action = true;
    for (kinds, 0..) |k, idx| {
        if (k != .action) continue;
        if (!first_action) try out.append(gpa, ',');
        first_action = false;

        try out.appendSlice(gpa, "{\"name\":");
        try appendJsonEscaped(gpa, &out, unit.pool.slice(name_ids[idx]));
        try out.appendSlice(gpa, ",\"params\":[");
        try appendActionParams(gpa, &out, source, unit, tags, name_toks[idx] + 1, body_starts[idx]);
        try out.appendSlice(gpa, "]}");
    }

    try out.appendSlice(gpa, "],\"views\":[");
    var first_view = true;
    for (kinds, 0..) |k, idx| {
        if (k != .view) continue;
        if (!first_view) try out.append(gpa, ',');
        first_view = false;

        try out.appendSlice(gpa, "{\"name\":");
        try appendJsonEscaped(gpa, &out, unit.pool.slice(name_ids[idx]));
        try out.append(gpa, '}');
    }

    try out.appendSlice(gpa, "]}");
    return out.toOwnedSlice(gpa);
}

/// Generates a compact JSON state projection of a live `TableSlab`.
pub fn uiQueryJson(gpa: std.mem.Allocator, slab: *const TableSlab) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    try out.print(gpa, "{{\"state_rev\":{d},\"count\":{d},\"active_count\":{d},\"selected\":", .{
        slab.state_rev,
        slab.count,
        slab.derived_active_count,
    });
    if (slab.selected) |sel| {
        try out.print(gpa, "{{\"slot\":{d},\"gen\":{d}}}", .{ sel.slot, sel.gen });
    } else {
        try out.appendSlice(gpa, "null");
    }
    try out.print(gpa, ",\"dirty_mask\":{d}}}", .{slab.dirty_mask});
    return out.toOwnedSlice(gpa);
}

pub fn commitResultJson(gpa: std.mem.Allocator, res: CommitResult) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);
    try out.print(gpa, "{{\"ok\":{},\"code\":\"{s}\",\"dry_run\":{},\"state_rev\":{d},\"dirty_mask\":{d}", .{
        res.ok,
        res.code,
        res.dry_run,
        res.state_rev,
        res.dirty_mask,
    });
    if (res.handle) |h| try out.print(gpa, ",\"handle\":{{\"slot\":{d},\"gen\":{d}}}", .{ h.slot, h.gen });
    try out.append(gpa, '}');
    return out.toOwnedSlice(gpa);
}

fn scanTableMembers(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    tags: []const Tag,
    body_lo: usize,
    body_hi: usize,
    fields: *std.ArrayList([]const u8),
    indexes: *std.ArrayList([]const u8),
    derived: *std.ArrayList([]const u8),
) !void {
    var t = body_lo;
    var brace_depth: usize = 0;
    while (t < body_hi) {
        const tag = tags[t];
        if (tag == .comment) {
            t += 1;
            continue;
        }
        if (tag == .l_brace) {
            brace_depth += 1;
            t += 1;
            continue;
        }
        if (tag == .r_brace) {
            if (brace_depth > 0) brace_depth -= 1;
            t += 1;
            continue;
        }
        if (brace_depth == 0) {
            if (tag == .kw_index or tag == .kw_derived) {
                const nt = types.skipComments(tags, t + 1, body_hi);
                if (nt < body_hi and isNameLikeTag(tags[nt])) {
                    const dst = if (tag == .kw_index) indexes else derived;
                    try dst.append(gpa, lexer.sliceOf(source, &unit.tokens, nt));
                }
                t = types.skipToNextLine(source, &unit.tokens, t, body_hi);
                continue;
            }
            if (isNameLikeTag(tag)) {
                const nt = types.skipComments(tags, t + 1, body_hi);
                if (nt < body_hi and tags[nt] == .colon) {
                    try fields.append(gpa, lexer.sliceOf(source, &unit.tokens, t));
                    t = types.skipToNextLine(source, &unit.tokens, t, body_hi);
                    continue;
                }
            }
        }
        t += 1;
    }
}

fn appendActionParams(
    gpa: std.mem.Allocator,
    out: *std.ArrayList(u8),
    source: []const u8,
    unit: *const syntax.ParsedUnit,
    tags: []const Tag,
    start: usize,
    body_start: usize,
) !void {
    var first_param = true;
    var p = types.skipComments(tags, start, body_start);
    if (p < body_start and tags[p] == .l_paren) {
        p += 1;
        var depth: usize = 1;
        while (p < body_start and depth > 0) : (p += 1) {
            if (tags[p] == .l_paren) {
                depth += 1;
            } else if (tags[p] == .r_paren) {
                depth -= 1;
            } else if (depth == 1 and isNameLikeTag(tags[p])) {
                const nxt = types.skipComments(tags, p + 1, body_start);
                if (nxt < body_start and tags[nxt] == .colon) {
                    if (!first_param) try out.append(gpa, ',');
                    first_param = false;
                    try appendJsonEscaped(gpa, out, lexer.sliceOf(source, &unit.tokens, p));
                }
            }
        }
    }
}

fn appendStringArray(gpa: std.mem.Allocator, out: *std.ArrayList(u8), items: []const []const u8) !void {
    for (items, 0..) |s, i| {
        if (i > 0) try out.append(gpa, ',');
        try appendJsonEscaped(gpa, out, s);
    }
}

fn policyName(policy: ast.OverflowPolicy) []const u8 {
    return switch (policy) {
        .reject => "reject",
        .ring => "ring",
        .lru => "lru",
        .drop_newest => "drop_newest",
    };
}

fn isNameLikeTag(tag: Tag) bool {
    return switch (tag) {
        .ident, .kw_active, .kw_selected, .kw_checked, .kw_disabled, .kw_open, .kw_hover, .kw_dark, .kw_focus_visible, .kw_group_hover, .kw_container, .kw_at, .kw_on => true,
        else => false,
    };
}

pub fn appendJsonEscaped(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(gpa, '"');
    for (s) |c| {
        switch (c) {
            '"' => try out.appendSlice(gpa, "\\\""),
            '\\' => try out.appendSlice(gpa, "\\\\"),
            '\n' => try out.appendSlice(gpa, "\\n"),
            '\r' => try out.appendSlice(gpa, "\\r"),
            '\t' => try out.appendSlice(gpa, "\\t"),
            else => try out.append(gpa, c),
        }
    }
    try out.append(gpa, '"');
}

test "uiIndexJson emits valid compact JSON catalog of tables, fields, actions, views" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Tasks[1024] {
        \\  selected: ?Handle(Tasks)
        \\  done_flags: [1024]u8
        \\  priority: [1024]u8
        \\  index active where done_flags == 0
        \\  index by_priority on (priority asc)
        \\  derived active_count: u16 = count(active)
        \\}
        \\action select_row(tasks: mut Tasks, row: Handle(Tasks)) effects pure {
        \\  tasks.selected = some(row)
        \\}
        \\view TaskBoard(tasks: Tasks) {
        \\  @dom Stack(dir: Col) {}
        \\}
    ;

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    const json_bytes = try uiIndexJson(gpa, src, &unit);
    defer gpa.free(json_bytes);

    var parsed = try std.json.parseFromSlice(std.json.Value, gpa, json_bytes, .{});
    defer parsed.deinit();

    const root = parsed.value.object;
    try std.testing.expectEqual(@as(i64, 0), root.get("state_rev").?.integer);
    const tbl = root.get("tables").?.array.items[0].object;
    try std.testing.expectEqualStrings("Tasks", tbl.get("name").?.string);
    try std.testing.expectEqual(@as(i64, 1024), tbl.get("capacity").?.integer);
    try std.testing.expectEqualStrings("reject", tbl.get("policy").?.string);
    try std.testing.expectEqual(@as(usize, 3), tbl.get("fields").?.array.items.len);
    try std.testing.expectEqual(@as(usize, 2), tbl.get("indexes").?.array.items.len);
    try std.testing.expectEqual(@as(usize, 1), tbl.get("derived").?.array.items.len);
    try std.testing.expectEqualStrings("select_row", root.get("actions").?.array.items[0].object.get("name").?.string);
    try std.testing.expectEqualStrings("TaskBoard", root.get("views").?.array.items[0].object.get("name").?.string);
}
