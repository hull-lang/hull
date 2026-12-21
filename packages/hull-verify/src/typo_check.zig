//! Pass 17g: Semantic Typo & Reference Integrity Verifier (`typo_check`):
//! - `E_UNKNOWN_THEME_TOKEN`: `Theme.tok` in `style`/`view` not declared in `theme Theme`
//! - `E_UNKNOWN_COLUMN`: `tbl.col` on a typed `slab` param referencing an undeclared column
//! - `E_UNKNOWN_ACTION`: `action:`/`on_click:`/`on_press:`/`on_change:`/`on_submit:`/`on_keydown:`
//!   referencing an undeclared `action` in `view`
//! - `E_UNKNOWN_TABLE`: mistyped `slab` table in `Handle(...)`, `@gpu Canvas(table: ...)`,
//!   or `action`/`view` parameter type
//! - `E_UNKNOWN_MACHINE` / `E_UNKNOWN_MACHINE_EVENT`: mistyped machine name or event in
//!   `data_hull_machine:` / `data_hull_send: "Machine:EVENT"`
//! Every diagnostic provides Levenshtein "Did you mean `...`?" + unambiguous byte-span `fix`.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, `slab_ir`, `layout`, `preventer`, `scan`, `suggest`.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const layout = @import("layout.zig");
const preventer = @import("preventer.zig");
const scan = @import("scan.zig");
const suggest = @import("suggest.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;
const SlabLayout = layout.SlabLayout;
const MachineSpec = ir_mod.machine_ir.MachineSpec;

const ThemeDecl = struct {
    name: []const u8,
    tokens: std.ArrayList([]const u8) = .empty,
    fn deinit(self: *ThemeDecl, gpa: std.mem.Allocator) void { self.tokens.deinit(gpa); }
    fn has(self: *const ThemeDecl, tok: []const u8) bool { for (self.tokens.items) |t| if (eql(t, tok)) return true; return false; }
    fn addUnique(self: *ThemeDecl, gpa: std.mem.Allocator, tok: []const u8) !void { if (!self.has(tok)) try self.tokens.append(gpa, tok); }
};

const BUILTIN_SLAB_PROPS = [_][]const u8{
    "state_rev", "count", "len", "capacity", "cap", "free_head", "write_head",
    "order", "gen", "phase", "loading", "error", "is_loading", "is_error", "dirty",
};
const HANDLER_PROPS = [_][]const u8{ "action", "on_click", "on_press", "on_change", "on_submit", "on_keydown" };
const BUILTIN_TYPES = [_][]const u8{
    "Str", "Style", "Action", "Px", "Ms", "Bytes", "Frames", "Handle", "Arena", "Utf8", "Untrusted",
    "Result", "VideoFrame", "WebSocket", "EventSource", "GPUDevice", "GPUBuffer", "ReadableStream", "AudioContext",
    "Vec2", "Vec3", "Vec4", "Quat", "Mat4", "Aabb",
};

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, slabs: []const SlabLayout, sink: DiagSink) !void {
    const tokens, const decls = .{ &unit.tokens, &unit.parse.decls };
    const tags = tokens.items(.tag);
    const kinds, const name_ids = .{ decls.items(.kind), decls.items(.name_id) };
    const start_toks, const body_starts, const end_toks = .{ decls.items(.start_tok), decls.items(.body_start_tok), decls.items(.end_tok) };

    var themes: std.ArrayList(ThemeDecl) = .empty;
    defer { for (themes.items) |*t| t.deinit(gpa); themes.deinit(gpa); }
    var action_names: std.ArrayList([]const u8) = .empty; defer action_names.deinit(gpa);
    var slab_names: std.ArrayList([]const u8) = .empty; defer slab_names.deinit(gpa);
    var other_types: std.ArrayList([]const u8) = .empty; defer other_types.deinit(gpa);
    var has_uses, var has_machines = .{ false, false };

    for (kinds, 0..) |k, di| {
        const dname = unit.pool.slice(name_ids[di]);
        switch (k) {
            .use_decl => has_uses = true,
            .theme => {
                var td: ThemeDecl = .{ .name = dname };
                errdefer td.deinit(gpa);
                if (body_starts[di] + 1 < end_toks[di]) try collectThemeTokens(gpa, source, tokens, body_starts[di] + 1, end_toks[di] - 1, &td);
                try themes.append(gpa, td);
                if (dname.len > 0) try other_types.append(gpa, dname);
            },
            .action => if (dname.len > 0) try action_names.append(gpa, dname),
            .hull => if (dname.len > 0) try slab_names.append(gpa, dname),
            .machine => { has_machines = true; if (dname.len > 0) try other_types.append(gpa, dname); },
            .enum_decl, .style, .wire, .query, .stream, .hitch, .spec => if (dname.len > 0) try other_types.append(gpa, dname),
            else => {},
        }
    }

    var machines: std.ArrayList(MachineSpec) = .empty;
    defer { for (machines.items) |*m| m.deinit(gpa); machines.deinit(gpa); }
    var machine_names: std.ArrayList([]const u8) = .empty; defer machine_names.deinit(gpa);
    if (has_machines) {
        try ir_mod.machine_ir.extract(gpa, source, unit, &machines);
        for (machines.items) |m| try machine_names.append(gpa, m.name);
    }

    var view_params: std.ArrayList([]const u8) = .empty; defer view_params.deinit(gpa);
    for (kinds, 0..) |k, di| {
        const st: usize, const bs: usize = .{ start_toks[di], body_starts[di] };
        const et: usize = @min(@as(usize, end_toks[di]), tags.len);
        const has_body = bs < et and tags[bs] == .l_brace and et >= bs + 2;

        if ((k == .action or k == .view) and slab_names.items.len > 0) try checkParamTableTypos(gpa, source, tokens, st, @min(bs, et), slab_names.items, other_types.items, sink);
        if (has_body and slab_names.items.len > 0) try checkHandleTableTypos(gpa, source, tokens, bs + 1, et - 1, slab_names.items, sink);
        if (has_body and (k == .style or k == .view) and themes.items.len > 0) try checkThemeTokenRefs(gpa, source, tokens, bs + 1, et - 1, themes.items, sink);
        if (has_body and slabs.len > 0 and (k == .action or k == .view or k == .test_block or k == .fuzz_block or k == .bench_block)) {
            var params: std.ArrayList(preventer.ParamBinding) = .empty; defer params.deinit(gpa);
            try preventer.parseDeclParams(gpa, source, tokens, start_toks[di], body_starts[di], &params);
            if (params.items.len > 0) try checkColumnRefs(gpa, source, tokens, bs + 1, et - 1, params.items, slabs, sink);
        }
        if (has_body and k == .view) {
            view_params.clearRetainingCapacity();
            try collectParamNames(gpa, source, tokens, st, @min(bs, et), &view_params);
            try checkViewBindings(gpa, source, tokens, bs + 1, et - 1, action_names.items, view_params.items, slab_names.items, machines.items, machine_names.items, has_uses, sink);
        }
    }
}

fn checkThemeTokenRefs(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, themes: []const ThemeDecl, sink: DiagSink) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var i = start;
    while (i + 2 < end) : (i += 1) {
        if (tags[i] != .ident or tags[i + 1] != .dot or !scan.isWordTag(tags[i + 2])) continue;
        if (scan.prevNonComment(tags, i, start)) |p| if (tags[p] == .dot) continue;
        const tname = lexer.sliceOf(source, tokens, i);
        const theme = for (themes) |*t| { if (eql(t.name, tname)) break t; } else continue;
        const tok_name = lexer.sliceOf(source, tokens, i + 2);
        if (!theme.has(tok_name)) {
            const full_bs = starts[i];
            const tok_bs = starts[i + 2];
            const tok_be: u32 = @intCast(lexer.tokenEnd(source, tags[i + 2], tok_bs));
            if (hasDiagAt(sink.list.items, "E_GPU_UNKNOWN_TOKEN", full_bs)) { i += 2; continue; }
            const m = suggest.findClosest(tok_name, theme.tokens.items);
            const fix = try suggest.makeFix(gpa, sink, tok_bs, tok_be, m);
            const msg = try sink.allocPrint(gpa, "unknown theme token `{s}.{s}`", .{ tname, tok_name });
            const ce = try sink.allocPrint(gpa, "token '{s}' is not declared in theme '{s}'", .{ tok_name, tname });
            const prefix = try sink.allocPrint(gpa, "{s}.", .{tname});
            const fallback = try sink.allocPrint(gpa, "Declare `{s}: ...` in `theme {s}` or use an existing token from `{s}`.", .{ tok_name, tname, tname });
            const tip = try suggest.tipWithSuggestion(gpa, sink, prefix, fallback, m);
            try sink.emit(gpa, source, full_bs, tok_be, "E_UNKNOWN_THEME_TOKEN", msg, ce, tip, fix);
        }
        i += 2;
    }
}

fn checkColumnRefs(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, params: []const preventer.ParamBinding, slabs: []const SlabLayout, sink: DiagSink) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var col_names: std.ArrayList([]const u8) = .empty;
    defer col_names.deinit(gpa);

    var i = start;
    while (i + 2 < end) : (i += 1) {
        if (tags[i] != .ident or tags[i + 1] != .dot or !scan.isWordTag(tags[i + 2])) continue;
        if (scan.prevNonComment(tags, i, start)) |p| if (tags[p] == .dot) continue;
        const after_fld = scan.skipComments(tags, i + 3, end);
        if (after_fld < end and tags[after_fld] == .l_paren) continue; // method call like `t.push(...)`

        const base = lexer.sliceOf(source, tokens, i);
        const slab = resolveParamSlab(base, params, slabs) orelse continue;
        const fld = lexer.sliceOf(source, tokens, i + 2);
        if (slab.findField(fld) != null or isBuiltinSlabProp(fld)) continue;

        col_names.clearRetainingCapacity();
        for (slab.fields.items) |f| try col_names.append(gpa, f.name);
        try col_names.append(gpa, "count");
        try col_names.append(gpa, "state_rev");

        const fld_bs = starts[i + 2];
        const fld_be: u32 = @intCast(lexer.tokenEnd(source, tags[i + 2], fld_bs));
        const m = suggest.findClosest(fld, col_names.items);
        const fix = try suggest.makeFix(gpa, sink, fld_bs, fld_be, m);
        const msg = try sink.allocPrint(gpa, "unknown column `{s}` on slab table `{s}`", .{ fld, slab.name });
        const ce = try sink.allocPrint(gpa, "'{s}.{s}' does not match any field on slab '{s}'", .{ base, fld, slab.name });
        const fallback = try sink.allocPrint(gpa, "Check fields declared on `hull {s}` or add `{s}: ...` to the table.", .{ slab.name, fld });
        const tip = try suggest.tipWithSuggestion(gpa, sink, "", fallback, m);
        try sink.emit(gpa, source, fld_bs, fld_be, "E_UNKNOWN_COLUMN", msg, ce, tip, fix);
        i += 2;
    }
}

fn checkViewBindings(
    gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize,
    actions: []const []const u8, view_params: []const []const u8, slabs: []const []const u8,
    machines: []const MachineSpec, machine_names: []const []const u8, has_uses: bool, sink: DiagSink,
) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] != .ident) continue;
        const elem = lexer.sliceOf(source, tokens, i);
        if (elem.len == 0 or !std.ascii.isUpper(elem[0])) continue;
        if (scan.prevNonComment(tags, i, start)) |p| if (tags[p] == .dot or tags[p] == .eq) continue;
        const lp = scan.skipComments(tags, i + 1, end);
        if (lp >= end or tags[lp] != .l_paren) continue;
        const rp = scan.findMatchingParen(tags, lp, end) orelse continue;

        var d: [3]usize = .{ 0, 0, 0 };
        var j = lp + 1;
        while (j < rp) {
            if (tags[j] == .comment or stepDepth(tags[j], &d) or d[0] != 0 or d[1] != 0 or d[2] != 0) { j += 1; continue; }
            if (scan.isWordTag(tags[j])) {
                var name_end = j;
                var col = scan.skipComments(tags, j + 1, rp);
                while (col + 1 < rp and tags[col] == .minus and scan.isWordTag(tags[col + 1])) {
                    name_end = col + 1;
                    col = scan.skipComments(tags, name_end + 1, rp);
                }
                if (col < rp and tags[col] == .colon) {
                    const raw_prop = source[starts[j]..lexer.tokenEnd(source, tags[name_end], starts[name_end])];
                    const vs = scan.skipComments(tags, col + 1, rp);
                    const ve = scan.findPropValueEnd(tags, vs, rp);
                    try checkPropBinding(gpa, source, tokens, raw_prop, vs, ve, actions, view_params, slabs, machines, machine_names, has_uses, sink);
                    j = if (ve < rp and tags[ve] == .comma) ve + 1 else ve;
                    continue;
                }
            }
            j += 1;
        }
    }
}

fn checkPropBinding(
    gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, raw_prop: []const u8, vs: usize, ve: usize,
    actions: []const []const u8, view_params: []const []const u8, slabs: []const []const u8,
    machines: []const MachineSpec, machine_names: []const []const u8, has_uses: bool, sink: DiagSink,
) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    if (vs >= ve) return;

    // 1. Action handler props: `action:`, `on_click:`, `on_press:`, `on_change:`, `on_submit:`, `on_keydown:`
    if (matchesAnyNorm(raw_prop, &HANDLER_PROPS) and tags[vs] == .ident and (actions.len > 0 or !has_uses)) {
        const after = scan.skipComments(tags, vs + 1, ve);
        if (after >= ve or tags[after] == .l_paren) {
            const hname = lexer.sliceOf(source, tokens, vs);
            if (hname.len > 0 and !std.ascii.isUpper(hname[0]) and !inList(actions, hname) and !inList(view_params, hname)) {
                const bs = starts[vs];
                const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
                const m = suggest.findClosest(hname, actions);
                const fix = try suggest.makeFix(gpa, sink, bs, be, m);
                const msg = try sink.allocPrint(gpa, "unknown action handler `{s}` in `{s}:`", .{ hname, raw_prop });
                const ce = try sink.allocPrint(gpa, "{s}: {s} has no matching `action {s}` declaration", .{ raw_prop, hname, hname });
                const fallback = try sink.allocPrint(gpa, "Declare `action {s}(...) effects pure {{ ... }}` or bind an existing action.", .{hname});
                const tip = try suggest.tipWithSuggestion(gpa, sink, "", fallback, m);
                try sink.emit(gpa, source, bs, be, "E_UNKNOWN_ACTION", msg, ce, tip, fix);
            }
        }
        return;
    }

    // 2. `@gpu Canvas(table: TableName)`
    if (propEqlNorm(raw_prop, "table") and slabs.len > 0 and tags[vs] == .ident and scan.skipComments(tags, vs + 1, ve) >= ve) {
        const tname = lexer.sliceOf(source, tokens, vs);
        if (tname.len > 0 and std.ascii.isUpper(tname[0]) and !inList(slabs, tname) and !inList(view_params, tname)) {
            const bs = starts[vs];
            const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
            const m = suggest.findClosest(tname, slabs);
            const fix = try suggest.makeFix(gpa, sink, bs, be, m);
            const msg = try sink.allocPrint(gpa, "unknown slab table `{s}` in `table:` prop", .{tname});
            const ce = try sink.allocPrint(gpa, "table: {s} has no matching `hull {s}` declaration", .{ tname, tname });
            const tip = try suggest.tipWithSuggestion(gpa, sink, "", "Declare `hull <Name>[Cap] { ... }` or fix the table name.", m);
            try sink.emit(gpa, source, bs, be, "E_UNKNOWN_TABLE", msg, ce, tip, fix);
        }
        return;
    }

    // 3. `data_hull_machine: "Machine"` and `data_hull_send: "Machine:EVENT"`
    if (machines.len == 0 or tags[vs] != .string or scan.skipComments(tags, vs + 1, ve) < ve) return;
    const raw = lexer.sliceOf(source, tokens, vs);
    const inner = scan.unquote(raw);
    if (inner.len == 0 or std.mem.indexOfScalar(u8, inner, '{') != null) return;
    const str_bs = starts[vs];

    if (propEqlNorm(raw_prop, "data_hull_machine")) {
        if (findMachine(machines, inner) == null) {
            const m = suggest.findClosest(inner, machine_names);
            const bs, const be = .{ str_bs + 1, str_bs + 1 + @as(u32, @intCast(inner.len)) };
            const fix = try suggest.makeFix(gpa, sink, bs, be, m);
            const msg = try sink.allocPrint(gpa, "unknown state machine `{s}` in `{s}:`", .{ inner, raw_prop });
            const ce = try sink.allocPrint(gpa, "{s}: \"{s}\" does not match any declared `machine`", .{ raw_prop, inner });
            const tip = try suggest.tipWithSuggestion(gpa, sink, "", "Declare `machine <Name> { ... }` or fix the machine name.", m);
            try sink.emit(gpa, source, bs, be, "E_UNKNOWN_MACHINE", msg, ce, tip, fix);
        }
    } else if (propEqlNorm(raw_prop, "data_hull_send")) {
        const colon = std.mem.indexOfScalar(u8, inner, ':') orelse return;
        const mname = inner[0..colon];
        const evname = inner[colon + 1 ..];
        if (mname.len == 0) return;
        const mach = findMachine(machines, mname) orelse {
            const m = suggest.findClosest(mname, machine_names);
            const bs, const be = .{ str_bs + 1, str_bs + 1 + @as(u32, @intCast(mname.len)) };
            const fix = try suggest.makeFix(gpa, sink, bs, be, m);
            const msg = try sink.allocPrint(gpa, "unknown state machine `{s}` in `{s}:`", .{ mname, raw_prop });
            const ce = try sink.allocPrint(gpa, "{s}: \"{s}\" references undeclared machine '{s}'", .{ raw_prop, inner, mname });
            const tip = try suggest.tipWithSuggestion(gpa, sink, "", "Declare `machine <Name> { ... }` or fix the machine name.", m);
            try sink.emit(gpa, source, bs, be, "E_UNKNOWN_MACHINE", msg, ce, tip, fix);
            return;
        };
        if (evname.len > 0 and mach.findEvent(evname) == null) {
            const m = suggest.findClosest(evname, mach.events.items);
            const bs = str_bs + 1 + @as(u32, @intCast(colon + 1));
            const be = bs + @as(u32, @intCast(evname.len));
            const fix = try suggest.makeFix(gpa, sink, bs, be, m);
            const msg = try sink.allocPrint(gpa, "unknown event `{s}` on machine `{s}`", .{ evname, mname });
            const ce = try sink.allocPrint(gpa, "{s}: \"{s}\" sends undeclared event '{s}' to machine '{s}'", .{ raw_prop, inner, evname, mname });
            const fallback = try sink.allocPrint(gpa, "Add `on {s} -> <Target>` to `machine {s}` or send a declared event.", .{ evname, mname });
            const tip = try suggest.tipWithSuggestion(gpa, sink, "", fallback, m);
            try sink.emit(gpa, source, bs, be, "E_UNKNOWN_MACHINE_EVENT", msg, ce, tip, fix);
        }
    }
}

fn checkParamTableTypos(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, limit: usize, slabs: []const []const u8, other_types: []const []const u8, sink: DiagSink) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var lp = start;
    while (lp < limit and tags[lp] != .l_paren) : (lp += 1) {}
    if (lp >= limit) return;
    const rp = scan.findMatchingParen(tags, lp, limit) orelse return;
    var depth: usize = 0;
    var i = lp + 1;
    while (i < rp) : (i += 1) {
        if (tags[i] == .l_paren or tags[i] == .l_bracket) { depth += 1; continue; }
        if (tags[i] == .r_paren or tags[i] == .r_bracket) { depth -|= 1; continue; }
        if (depth != 0 or tags[i] != .colon) continue;
        var t = scan.skipComments(tags, i + 1, rp);
        if (t < rp and (tags[t] == .kw_mut or tags[t] == .kw_borrow or tags[t] == .kw_consume)) t = scan.skipComments(tags, t + 1, rp);
        if (t < rp and tags[t] == .question) t = scan.skipComments(tags, t + 1, rp);
        if (t >= rp or tags[t] != .ident) continue;
        const tname = lexer.sliceOf(source, tokens, t);
        if (tname.len == 0 or !std.ascii.isUpper(tname[0]) or inList(slabs, tname) or inList(other_types, tname) or isBuiltinType(tname)) continue;
        const m = suggest.findClosest(tname, slabs) orelse continue;
        const bs = starts[t];
        const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
        const fix = try suggest.makeFix(gpa, sink, bs, be, m);
        const msg = try sink.allocPrint(gpa, "unknown slab table `{s}` in parameter type", .{tname});
        const ce = try sink.allocPrint(gpa, "parameter type '{s}' does not match any declared `slab` table", .{tname});
        const tip = try suggest.tipWithSuggestion(gpa, sink, "", "Declare `hull <Name> { ... }` or fix the parameter type name.", m);
        try sink.emit(gpa, source, bs, be, "E_UNKNOWN_TABLE", msg, ce, tip, fix);
    }
}

fn checkHandleTableTypos(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, slabs: []const []const u8, sink: DiagSink) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var i = start;
    while (i + 2 < end) : (i += 1) {
        if (tags[i] != .ident or !eql(lexer.sliceOf(source, tokens, i), "Handle")) continue;
        const lp = scan.skipComments(tags, i + 1, end);
        if (lp >= end or tags[lp] != .l_paren) continue;
        const arg = scan.skipComments(tags, lp + 1, end);
        if (arg >= end or tags[arg] != .ident) continue;
        const tname = lexer.sliceOf(source, tokens, arg);
        if (inList(slabs, tname)) continue;
        const m = suggest.findClosest(tname, slabs);
        const bs = starts[arg];
        const be: u32 = @intCast(lexer.tokenEnd(source, .ident, bs));
        const fix = try suggest.makeFix(gpa, sink, bs, be, m);
        const msg = try sink.allocPrint(gpa, "unknown slab table `{s}` in `Handle({s})`", .{ tname, tname });
        const ce = try sink.allocPrint(gpa, "Handle({s}) references undeclared slab table '{s}'", .{ tname, tname });
        const tip = try suggest.tipWithSuggestion(gpa, sink, "", "Declare `hull <Name>[Cap] { ... }` or fix the `Handle(...)` target table.", m);
        try sink.emit(gpa, source, bs, be, "E_UNKNOWN_TABLE", msg, ce, tip, fix);
    }
}

fn collectThemeTokens(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, limit: usize, td: *ThemeDecl) !void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < limit) {
        if (tags[i] == .comment) { i += 1; continue; }
        if (tags[i] == .kw_dark) {
            const lb = scan.skipComments(tags, i + 1, limit);
            if (lb < limit and tags[lb] == .l_brace) {
                const rb = scan.findMatchingBrace(tags, lb, limit + 1) orelse limit;
                try collectThemeTokens(gpa, source, tokens, lb + 1, rb, td);
                i = rb + 1;
                continue;
            }
        }
        if (scan.isWordTag(tags[i])) {
            const c = scan.skipComments(tags, i + 1, limit);
            if (c < limit and tags[c] == .colon) {
                try td.addUnique(gpa, lexer.sliceOf(source, tokens, i));
                var pdepth: usize = 0;
                var j = c + 1;
                while (j < limit) : (j += 1) {
                    if (j > c + 1 and pdepth == 0 and lexer.hasNewlineBetween(source, tokens, j - 1, j)) break;
                    if (tags[j] == .l_paren) pdepth += 1 else if (tags[j] == .r_paren and pdepth > 0) pdepth -= 1 else if (tags[j] == .comma and pdepth == 0) { j += 1; break; }
                }
                i = j;
                continue;
            }
        }
        i += 1;
    }
}

fn collectParamNames(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, limit: usize, out: *std.ArrayList([]const u8)) !void {
    const tags = tokens.items(.tag);
    var lp = start;
    while (lp < limit and tags[lp] != .l_paren) : (lp += 1) {}
    if (lp >= limit) return;
    const rp = scan.findMatchingParen(tags, lp, limit) orelse return;
    var d: usize = 0;
    for (lp + 1..rp) |i| switch (tags[i]) {
        .l_paren, .l_bracket, .l_brace => d += 1,
        .r_paren, .r_bracket, .r_brace => d -|= 1,
        .ident => if (d == 0) {
            const c = scan.skipComments(tags, i + 1, rp);
            if (c < rp and tags[c] == .colon) try out.append(gpa, lexer.sliceOf(source, tokens, i));
        },
        else => {},
    };
}

fn resolveParamSlab(ident: []const u8, params: []const preventer.ParamBinding, slabs: []const SlabLayout) ?*const SlabLayout {
    for (params) |p| if (eql(p.param_name, ident)) {
        for (slabs) |*s| if (eql(s.name, p.type_name)) return s;
    };
    return null;
}

fn findMachine(machines: []const MachineSpec, name: []const u8) ?*const MachineSpec {
    for (machines) |*m| if (eql(m.name, name)) return m;
    return null;
}
fn isBuiltinSlabProp(w: []const u8) bool { return inList(&BUILTIN_SLAB_PROPS, w); }
fn isBuiltinType(w: []const u8) bool { return inList(&BUILTIN_TYPES, w); }
fn inList(list: []const []const u8, needle: []const u8) bool { for (list) |s| if (eql(s, needle)) return true; return false; }
fn hasDiagAt(list: []const syntax.ast.Diagnostic, code: []const u8, bs: u32) bool { for (list) |d| if (d.byte_start == bs and eql(d.code, code)) return true; return false; }
fn propEqlNorm(raw: []const u8, canon: []const u8) bool { if (raw.len != canon.len) return false; for (raw, canon) |a, b| if ((if (a == '-') '_' else a) != b) return false; return true; }
fn matchesAnyNorm(raw: []const u8, list: []const []const u8) bool { for (list) |p| if (propEqlNorm(raw, p)) return true; return false; }
fn stepDepth(t: lexer.Tag, d: *[3]usize) bool {
    switch (t) {
        .l_paren => d[0] += 1, .r_paren => d[0] -|= 1,
        .l_brace => d[1] += 1, .r_brace => d[1] -|= 1,
        .l_bracket => d[2] += 1, .r_bracket => d[2] -|= 1,
        else => return false,
    }
    return true;
}
fn eql(a: []const u8, b: []const u8) bool { return std.mem.eql(u8, a, b); }
