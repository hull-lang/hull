//! Pure Layer 1 extractor and strict token-level validator for `// @hull-tune-meta {...}` comments in WGSL.
//! Imports ONLY `std`, `wgsl_layout.zig`, and `wgsl_bindings.zig` (zero external deps, zero `hull_sys`).

const std = @import("std");
const layout = @import("wgsl_layout.zig");
const bnd_chk = @import("wgsl_bindings.zig");

const Token = layout.Token;

pub const TuneSpaceMeta = struct {
    entry_point: []const u8,
    items_entry_point: ?[]const u8 = null,
    vec4_entry_point: ?[]const u8 = null,
    workgroups: [8]u32 = @splat(0),
    workgroups_len: u8 = 0,
    items: [4]u8 = @splat(0),
    items_len: u8 = 0,
    vecs: [2]u8 = @splat(0),
    vecs_len: u8 = 0,
    default_workgroup: u32 = 64,
    default_items: u8 = 1,
    default_vec: u8 = 1,
    wg_marker: []const u8,
    items_marker: []const u8,
    bit_exact: bool = true,

    pub fn wgSlice(self: *const TuneSpaceMeta) []const u32 {
        return self.workgroups[0..self.workgroups_len];
    }
    pub fn itemSlice(self: *const TuneSpaceMeta) []const u8 {
        return self.items[0..self.items_len];
    }
    pub fn vecSlice(self: *const TuneSpaceMeta) []const u8 {
        return self.vecs[0..self.vecs_len];
    }
};

fn findComputeFunc(funcs: []const bnd_chk.FuncSpan, name: []const u8) ?bnd_chk.FuncSpan {
    for (funcs) |f| if (f.is_compute and std.mem.eql(u8, f.name, name)) return f;
    return null;
}

fn hasEntryTuneMeta(rep: anytype, name: []const u8) bool {
    for (rep.tune_spaces.items) |ts| if (std.mem.eql(u8, ts.entry_point, name)) return true;
    return false;
}

fn jsonInt(v: std.json.Value) ?i64 {
    return switch (v) { .integer => |n| n, else => null };
}

fn jsonStr(v: std.json.Value) ?[]const u8 {
    return switch (v) { .string => |s| s, else => null };
}

fn containsVal(comptime T: type, slice: []const T, v: T) bool {
    for (slice) |x| if (x == v) return true;
    return false;
}

fn countOccurrences(haystack: []const u8, needle: []const u8) usize {
    if (needle.len == 0) return 0;
    var count: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, needle)) |idx| {
        count += 1;
        pos = idx + needle.len;
    }
    return count;
}

fn countOutsideLine(wgsl: []const u8, line_start: usize, line_end: usize, needle: []const u8) usize {
    return countOccurrences(wgsl[0..line_start], needle) +
        (if (line_end < wgsl.len) countOccurrences(wgsl[line_end..], needle) else 0);
}

/// Verifies `items_marker` exists as a real top-level `const _hull_items_<ep>: u32 = <N>u;` token sequence.
fn hasRealItemsConst(wgsl: []const u8, toks: []const Token, ep: []const u8, def_items: u8, items_marker: []const u8) bool {
    var name_buf: [160]u8 = undefined;
    const want_name = std.fmt.bufPrint(&name_buf, "_hull_items_{s}", .{ep}) catch return false;
    var val_buf: [16]u8 = undefined;
    const want_val = std.fmt.bufPrint(&val_buf, "{d}u", .{def_items}) catch return false;

    var depth: usize = 0;
    var i: usize = 0;
    while (i < toks.len) : (i += 1) {
        if (toks[i].kind == .l_brace) { depth += 1; continue; }
        if (toks[i].kind == .r_brace) { depth -|= 1; continue; }
        if (depth != 0 or i + 6 >= toks.len) continue;
        if (toks[i].kind == .ident and std.mem.eql(u8, toks[i].text, "const") and
            toks[i + 1].kind == .ident and std.mem.eql(u8, toks[i + 1].text, want_name) and
            toks[i + 2].kind == .colon and
            toks[i + 3].kind == .ident and std.mem.eql(u8, toks[i + 3].text, "u32") and
            toks[i + 4].kind == .eq and
            toks[i + 5].kind == .number and std.mem.eql(u8, toks[i + 5].text, want_val) and
            toks[i + 6].kind == .semi)
        {
            const slice = wgsl[toks[i].offset .. toks[i + 6].offset + 1];
            if (std.mem.eql(u8, slice, items_marker)) return true;
        }
    }
    return false;
}

/// Verifies `wg_marker` starts at the real `@workgroup_size(<def_wg>)` attribute attached to `fn_span`.
fn hasAttachedWgMarker(wgsl: []const u8, toks: []const Token, fn_span: bnd_chk.FuncSpan, def_wg: u32, wg_marker: []const u8) bool {
    var attr_start = fn_span.fn_kw;
    while (attr_start > 0) {
        const prev = toks[attr_start - 1];
        if (prev.kind == .r_brace or prev.kind == .semi) break;
        attr_start -= 1;
    }
    var i = attr_start;
    while (i + 4 < fn_span.fn_kw) : (i += 1) {
        if (toks[i].kind != .at or toks[i + 1].kind != .ident) continue;
        if (!std.mem.eql(u8, toks[i + 1].text, "workgroup_size")) continue;
        if (toks[i + 2].kind != .l_paren) continue;
        const rp = layout.findClose(toks, i + 2, .l_paren, .r_paren) orelse continue;
        if (rp >= fn_span.fn_kw) continue;
        const parsed_wg = layout.parseSingleUintAttr(toks, i + 2, rp) orelse continue;
        if (parsed_wg != def_wg) continue;
        const off = toks[i].offset;
        if (off + wg_marker.len <= wgsl.len and std.mem.eql(u8, wgsl[off .. off + wg_marker.len], wg_marker)) {
            return true;
        }
    }
    return false;
}

const CompanionMatch = struct {
    name: ?[]const u8 = null,
    span: ?bnd_chk.FuncSpan = null,
};

fn parseOptionalCompanion(
    gpa: std.mem.Allocator,
    obj: std.json.ObjectMap,
    field: []const u8,
    ep_name: []const u8,
    other_name: ?[]const u8,
    fn_spans: []const bnd_chk.FuncSpan,
    loc: layout.Loc,
    rep: anytype,
    addDiagFn: anytype,
) !?CompanionMatch {
    const val = obj.get(field) orelse return .{};
    switch (val) {
        .null => return .{},
        .string => |s| {
            const distinct = s.len > 0 and !std.mem.eql(u8, s, ep_name) and
                (other_name == null or !std.mem.eql(u8, s, other_name.?));
            const sp = if (distinct) findComputeFunc(fn_spans, s) else null;
            if (sp == null) {
                try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta {s} '{s}' does not match a distinct @compute entry point", .{ field, s });
                return null;
            }
            return .{ .name = s, .span = sp };
        },
        else => {
            try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta '{s}' must be a string or null", .{field});
            return null;
        },
    }
}

fn parseIntArray(
    comptime T: type,
    gpa: std.mem.Allocator,
    obj: std.json.ObjectMap,
    field: []const u8,
    dst: []T,
    comptime validFn: fn (i64) bool,
    valid_msg: []const u8,
    loc: layout.Loc,
    rep: anytype,
    addDiagFn: anytype,
) !?u8 {
    const arr = switch (obj.get(field) orelse {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta missing '{s}' array", .{field});
        return null;
    }) {
        .array => |a| a.items,
        else => {
            try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta '{s}' must be an array", .{field});
            return null;
        },
    };
    if (arr.len == 0 or arr.len > dst.len) {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta '{s}' must have 1..{d} entries", .{ field, dst.len });
        return null;
    }
    var len: u8 = 0;
    for (arr) |el| {
        const n = jsonInt(el) orelse {
            try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta '{s}' elements must be integers", .{field});
            return null;
        };
        if (!validFn(n)) {
            try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "{s}", .{valid_msg});
            return null;
        }
        const v: T = @intCast(n);
        if (containsVal(T, dst[0..len], v)) {
            try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta '{s}' contains duplicate value {d}", .{ field, v });
            return null;
        }
        dst[len] = v;
        len += 1;
    }
    return len;
}

fn isValidWg(n: i64) bool { return n >= 1 and n <= 256; }
fn isValidItems(n: i64) bool { return n == 1 or n == 2 or n == 4 or n == 8; }
fn isValidVec(n: i64) bool { return n == 1 or n == 4; }

fn parseMetaLine(
    gpa: std.mem.Allocator,
    wgsl: []const u8,
    toks: []const Token,
    fn_spans: []const bnd_chk.FuncSpan,
    line_start: usize,
    line_end: usize,
    json_text: []const u8,
    loc: layout.Loc,
    rep: anytype,
    addDiagFn: anytype,
) !void {
    if (json_text.len == 0) {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta comment is missing JSON payload", .{});
        return;
    }
    var parsed = std.json.parseFromSlice(std.json.Value, gpa, json_text, .{}) catch {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta contains invalid JSON", .{});
        return;
    };
    defer parsed.deinit();

    const obj = switch (parsed.value) {
        .object => |o| o,
        else => {
            try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta payload must be a JSON object", .{});
            return;
        },
    };

    const ep_raw = if (obj.get("entryPoint")) |v| jsonStr(v) else null;
    if (ep_raw == null or ep_raw.?.len == 0) {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta missing string field 'entryPoint'", .{});
        return;
    }
    const ep_span = findComputeFunc(fn_spans, ep_raw.?) orelse {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta entryPoint '{s}' does not match a @compute entry point", .{ep_raw.?});
        return;
    };
    if (hasEntryTuneMeta(rep, ep_raw.?)) {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "duplicate @hull-tune-meta for entryPoint '{s}'", .{ep_raw.?});
        return;
    }

    const items_comp = try parseOptionalCompanion(gpa, obj, "itemsEntryPoint", ep_raw.?, null, fn_spans, loc, rep, addDiagFn) orelse return;
    const vec4_comp = try parseOptionalCompanion(gpa, obj, "vec4EntryPoint", ep_raw.?, items_comp.name, fn_spans, loc, rep, addDiagFn) orelse return;

    var wgs: [8]u32 = @splat(0);
    const wgs_len = try parseIntArray(u32, gpa, obj, "workgroups", &wgs, isValidWg, "@hull-tune-meta workgroup value must be in 1..256", loc, rep, addDiagFn) orelse return;

    var items_buf: [4]u8 = @splat(0);
    const items_len = try parseIntArray(u8, gpa, obj, "items", &items_buf, isValidItems, "@hull-tune-meta 'items' elements must be 1, 2, 4, or 8", loc, rep, addDiagFn) orelse return;

    var vecs_buf: [2]u8 = @splat(0);
    const vecs_len = try parseIntArray(u8, gpa, obj, "vecs", &vecs_buf, isValidVec, "@hull-tune-meta 'vecs' elements must be 1 or 4", loc, rep, addDiagFn) orelse return;

    if (containsVal(u8, vecs_buf[0..vecs_len], 4) and vec4_comp.name == null) {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta includes vec=4 without a valid 'vec4EntryPoint'", .{});
        return;
    }

    const def_wg_i = if (obj.get("defaultWorkgroup")) |v| jsonInt(v) else null;
    const def_it_i = if (obj.get("defaultItems")) |v| jsonInt(v) else null;
    const def_vec_i = if (obj.get("defaultVec")) |v| jsonInt(v) else null;
    if (def_wg_i == null or !isValidWg(def_wg_i.?) or !containsVal(u32, wgs[0..wgs_len], @intCast(def_wg_i.?))) {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta 'defaultWorkgroup' must be present in 'workgroups'", .{});
        return;
    }
    if (def_it_i == null or !isValidItems(def_it_i.?) or !containsVal(u8, items_buf[0..items_len], @intCast(def_it_i.?))) {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta 'defaultItems' must be present in 'items'", .{});
        return;
    }
    if (def_vec_i == null or !isValidVec(def_vec_i.?) or !containsVal(u8, vecs_buf[0..vecs_len], @intCast(def_vec_i.?))) {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta 'defaultVec' must be present in 'vecs'", .{});
        return;
    }
    const def_wg: u32 = @intCast(def_wg_i.?);
    const def_it: u8 = @intCast(def_it_i.?);
    var has_items_gt1 = false;
    for (items_buf[0..items_len]) |it| if (it > 1) { has_items_gt1 = true; break; };
    if (def_it == 1 and has_items_gt1 and items_comp.name == null) {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta includes items>1 with defaultItems=1 without a valid 'itemsEntryPoint'", .{});
        return;
    }

    const wg_marker = if (obj.get("wgMarker")) |v| jsonStr(v) else null;
    const items_marker = if (obj.get("itemsMarker")) |v| jsonStr(v) else null;
    const want_wg = try std.fmt.allocPrint(gpa, "@workgroup_size({d}) /* @hull-tune:{s} */", .{ def_wg, ep_raw.? });
    defer gpa.free(want_wg);
    const want_items = try std.fmt.allocPrint(gpa, "const _hull_items_{s}: u32 = {d}u;", .{ ep_raw.?, def_it });
    defer gpa.free(want_items);

    if (wg_marker == null or !std.mem.eql(u8, wg_marker.?, want_wg)) {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta 'wgMarker' must equal '{s}'", .{want_wg});
        return;
    }
    if (items_marker == null or !std.mem.eql(u8, items_marker.?, want_items)) {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta 'itemsMarker' must equal '{s}'", .{want_items});
        return;
    }

    const expected_wg_sites: usize = 1 +
        @as(usize, if (items_comp.span != null) 1 else 0) +
        @as(usize, if (vec4_comp.span != null) 1 else 0);
    if (!hasAttachedWgMarker(wgsl, toks, ep_span, def_wg, wg_marker.?) or
        (items_comp.span != null and !hasAttachedWgMarker(wgsl, toks, items_comp.span.?, def_wg, wg_marker.?)) or
        (vec4_comp.span != null and !hasAttachedWgMarker(wgsl, toks, vec4_comp.span.?, def_wg, wg_marker.?)) or
        countOutsideLine(wgsl, line_start, line_end, wg_marker.?) != expected_wg_sites)
    {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta 'wgMarker' must be uniquely attached to '{s}' and its companion entry points", .{ep_raw.?});
        return;
    }
    if (!hasRealItemsConst(wgsl, toks, ep_raw.?, def_it, items_marker.?) or
        countOutsideLine(wgsl, line_start, line_end, items_marker.?) != 1)
    {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta 'itemsMarker' must match a unique top-level const declaration", .{});
        return;
    }

    const bit_exact = switch (obj.get("bitExact") orelse std.json.Value{ .bool = false }) {
        .bool => |b| b,
        else => false,
    };
    if (!bit_exact) {
        try addDiagFn(gpa, rep, .invalid_tune_meta, .err, loc, "@hull-tune-meta 'bitExact' must be true", .{});
        return;
    }

    try rep.tune_spaces.append(gpa, .{
        .entry_point = try rep.dupeOwned(gpa, ep_raw.?),
        .items_entry_point = if (items_comp.name) |s| try rep.dupeOwned(gpa, s) else null,
        .vec4_entry_point = if (vec4_comp.name) |s| try rep.dupeOwned(gpa, s) else null,
        .workgroups = wgs,
        .workgroups_len = wgs_len,
        .items = items_buf,
        .items_len = items_len,
        .vecs = vecs_buf,
        .vecs_len = vecs_len,
        .default_workgroup = def_wg,
        .default_items = def_it,
        .default_vec = @intCast(def_vec_i.?),
        .wg_marker = try rep.dupeOwned(gpa, wg_marker.?),
        .items_marker = try rep.dupeOwned(gpa, items_marker.?),
        .bit_exact = true,
    });
}

/// Extracts and validates all top-level `// @hull-tune-meta {...}` lines from `wgsl`.
pub fn extractTuneMeta(
    gpa: std.mem.Allocator,
    wgsl: []const u8,
    toks: []const Token,
    fn_spans: []const bnd_chk.FuncSpan,
    rep: anytype,
    addDiagFn: anytype,
) !void {
    const marker = "@hull-tune-meta";
    var i: usize = 0;
    var line: u32 = 1;
    var block_depth: u32 = 0;

    while (i < wgsl.len) {
        const line_start = i;
        while (i < wgsl.len and wgsl[i] != '\n') : (i += 1) {}
        const line_end = i;
        if (i < wgsl.len and wgsl[i] == '\n') i += 1;

        const raw_line = wgsl[line_start..line_end];
        if (block_depth == 0) {
            const trimmed = std.mem.trimStart(u8, raw_line, " \t\r");
            if (std.mem.startsWith(u8, trimmed, "//")) {
                const after_slashes = std.mem.trimStart(u8, trimmed[2..], " \t");
                if (std.mem.startsWith(u8, after_slashes, marker) and
                    (after_slashes.len == marker.len or std.ascii.isWhitespace(after_slashes[marker.len])))
                {
                    const payload = std.mem.trim(u8, after_slashes[marker.len..], " \t\r");
                    const col: u32 = @intCast((raw_line.len - trimmed.len) + 1);
                    try parseMetaLine(
                        gpa,
                        wgsl,
                        toks,
                        fn_spans,
                        line_start,
                        line_end,
                        payload,
                        .{ .offset = line_start + (raw_line.len - trimmed.len), .line = line, .col = col },
                        rep,
                        addDiagFn,
                    );
                    line += 1;
                    continue;
                }
            }
        }

        var k: usize = 0;
        while (k < raw_line.len) : (k += 1) {
            if (block_depth == 0 and raw_line[k] == '/' and k + 1 < raw_line.len and raw_line[k + 1] == '/') break;
            if (raw_line[k] == '/' and k + 1 < raw_line.len and raw_line[k + 1] == '*') {
                block_depth += 1;
                k += 1;
            } else if (block_depth > 0 and raw_line[k] == '*' and k + 1 < raw_line.len and raw_line[k + 1] == '/') {
                block_depth -= 1;
                k += 1;
            }
        }
        line += 1;
    }
}
