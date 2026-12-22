//! Rich `hull-lsp` language intelligence: Hover, Go-to-Definition, Completions, and Code Actions.
//! Pure over `slab_syntax` and `slab_verify` (zero OS I/O).

const std = @import("std");
const syntax = @import("hull_syntax");
const verify_mod = @import("hull_verify");
const extra = @import("lsp_hover_extra.zig");
const code_actions = @import("lsp_code_actions.zig");
const lsp_budget = @import("lsp_budget.zig");
const lsp_audit = @import("lsp_audit.zig");
const a11y_color = @import("lsp_a11y_color.zig");

const lexer = syntax.lexer;
const ast = syntax.ast;
const TokenList = lexer.TokenList;

pub const DefLocation = struct {
    uri: []u8, line: u32, start_char: u32, end_char: u32,
    pub fn deinit(self: *DefLocation, gpa: std.mem.Allocator) void { gpa.free(self.uri); }
};

pub fn lineColToByte(src: []const u8, line0: u32, col0: u32) usize {
    var line: u32, var i: usize, var col: u32 = .{ 0, 0, 0 };
    while (i < src.len and line < line0) : (i += 1) if (src[i] == '\n') { line += 1; };
    while (i < src.len and src[i] != '\n' and col < col0) : ({ i += 1; col += 1; }) {}
    return i;
}

pub fn appendJsonEscaped(gpa: std.mem.Allocator, out: *std.ArrayList(u8), s: []const u8) !void {
    try out.append(gpa, '"');
    for (s) |c| switch (c) {
        '"' => try out.appendSlice(gpa, "\\\""), '\\' => try out.appendSlice(gpa, "\\\\"),
        '\n' => try out.appendSlice(gpa, "\\n"), '\r' => try out.appendSlice(gpa, "\\r"),
        '\t' => try out.appendSlice(gpa, "\\t"),
        else => if (c < 0x20) try out.print(gpa, "\\u{x:0>4}", .{c}) else try out.append(gpa, c),
    };
    try out.append(gpa, '"');
}

const CursorSym = struct { tok_idx: usize, word: []const u8, left: ?[]const u8 = null, right: ?[]const u8 = null };
const ThemeTokenVals = struct { light: []const u8 = "", dark: []const u8 = "", def_tok: ?usize = null };

fn isWord(tag: lexer.Tag) bool {
    return tag == .ident or (@intFromEnum(tag) >= @intFromEnum(lexer.Tag.kw_pub) and @intFromEnum(tag) <= @intFromEnum(lexer.Tag.kw_none));
}

fn findTokenAt(src: []const u8, tokens: *const TokenList, off: usize) ?CursorSym {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    for (tags, starts, 0..) |tag, s, idx| {
        if (tag == .eof) break;
        if (off < s or off > lexer.tokenEnd(src, tag, s)) continue;
        if (tag == .dot and idx > 0 and idx + 1 < tags.len) return .{ .tok_idx = idx, .word = lexer.sliceOf(src, tokens, idx + 1), .left = lexer.sliceOf(src, tokens, idx - 1), .right = lexer.sliceOf(src, tokens, idx + 1) };
        const w = lexer.sliceOf(src, tokens, idx);
        if (idx >= 2 and tags[idx - 1] == .dot and isWord(tags[idx - 2])) return .{ .tok_idx = idx, .word = w, .left = lexer.sliceOf(src, tokens, idx - 2), .right = w };
        if (idx + 2 < tags.len and tags[idx + 1] == .dot and isWord(tags[idx + 2])) return .{ .tok_idx = idx, .word = w, .left = w, .right = lexer.sliceOf(src, tokens, idx + 2) };
        return .{ .tok_idx = idx, .word = w };
    }
    return null;
}

fn findCloseBrace(tags: []const lexer.Tag, open_idx: usize, limit: usize) usize {
    var depth: usize = 0;
    for (open_idx..limit) |i| if (tags[i] == .l_brace) { depth += 1; } else if (tags[i] == .r_brace) { depth -= 1; if (depth == 0) return i; };
    return limit;
}

fn lookupThemeToken(src: []const u8, unit: *const syntax.ParsedUnit, theme_name: []const u8, tok_name: []const u8) ThemeTokenVals {
    const d, const tokens = .{ &unit.parse.decls, &unit.tokens };
    var res: ThemeTokenVals = .{};
    for (d.items(.kind), d.items(.name_id), d.items(.body_start_tok), d.items(.end_tok)) |k, nid, bs, et| {
        if (k != .theme or !std.mem.eql(u8, unit.pool.slice(nid), theme_name)) continue;
        scanThemeRange(src, tokens, tokens.items(.tag), bs + 1, et -| 1, tok_name, false, &res);
        break;
    }
    return res;
}

fn scanThemeRange(src: []const u8, tokens: *const TokenList, tags: []const lexer.Tag, start: usize, end: usize, target: []const u8, is_dark: bool, out: *ThemeTokenVals) void {
    var i = start;
    while (i < end) : (i += 1) {
        if (!is_dark and tags[i] == .kw_dark and i + 1 < end and tags[i + 1] == .l_brace) {
            const rb = findCloseBrace(tags, i + 1, end);
            scanThemeRange(src, tokens, tags, i + 2, rb, target, true, out);
            i = rb;
            continue;
        }
        if (isWord(tags[i]) and i + 2 < end and tags[i + 1] == .colon) {
            if (std.mem.eql(u8, lexer.sliceOf(src, tokens, i), target)) {
                const val = lexer.sliceOf(src, tokens, i + 2);
                if (is_dark) out.dark = val else { out.light = val; if (out.def_tok == null) out.def_tok = i; }
            }
            i += 2;
        }
    }
}

fn resolveParamTable(src: []const u8, unit: *const syntax.ParsedUnit, name: []const u8, vrep: *const verify_mod.VerifyReport) ?*const verify_mod.layout.SlabLayout {
    for (vrep.slabs.items) |*s| if (std.mem.eql(u8, s.name, name)) return s;
    const tokens, const tags = .{ &unit.tokens, unit.tokens.items(.tag) };
    for (0..tags.len) |i| {
        if (tags[i] != .ident or !std.mem.eql(u8, lexer.sliceOf(src, tokens, i), name) or i + 2 >= tags.len or tags[i + 1] != .colon) continue;
        const ti = if (tags[i + 2] == .kw_mut and i + 3 < tags.len) i + 3 else i + 2;
        if (tags[ti] == .ident) for (vrep.slabs.items) |*s| if (std.mem.eql(u8, s.name, lexer.sliceOf(src, tokens, ti))) return s;
    }
    return null;
}

fn enclosingDeclIdx(unit: *const syntax.ParsedUnit, tok_idx: usize) ?usize {
    const d = &unit.parse.decls;
    for (d.items(.start_tok), d.items(.end_tok), 0..) |st, et, di| if (tok_idx >= st and tok_idx < et) return di;
    return null;
}

pub fn hoverMarkdown(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, vrep: *const verify_mod.VerifyReport, line0: u32, col0: u32) !?[]u8 {
    return hoverMarkdownWithBudget(gpa, src, unit, vrep, .{}, line0, col0);
}

pub fn hoverMarkdownWithBudget(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, vrep: *const verify_mod.VerifyReport, cfg_budget: verify_mod.budget_proof.BudgetConfig, line0: u32, col0: u32) !?[]u8 {
    const sym = findTokenAt(src, &unit.tokens, lineColToByte(src, line0, col0)) orelse return try formatModuleHover(gpa, unit, vrep);
    if (try lsp_budget.tryBudgetHover(gpa, src, unit, vrep, cfg_budget, sym.tok_idx)) |md| return md;
    if (try lsp_audit.tryUseCapHover(gpa, src, unit, sym.tok_idx)) |md| return md;
    if (try extra.tryCrdtHover(gpa, src, &unit.tokens, sym.tok_idx)) |md| return md;
    if (try extra.tryEmbedHover(gpa, src, &unit.tokens, sym.tok_idx)) |md| return md;
    if (try extra.tryUnitAnnotationHover(gpa, src, unit, vrep, sym.tok_idx)) |md| return md;
    if (try a11y_color.tryHexLiteralHover(gpa, src, unit, sym.tok_idx)) |md| return md;
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    if (sym.left) |tn| if (sym.right) |tok| {
        const tv = lookupThemeToken(src, unit, tn, tok);
        if (tv.light.len > 0 or tv.dark.len > 0) { try formatThemeHover(gpa, &out, src, unit, tn, tok, tv); return try out.toOwnedSlice(gpa); }
        if (resolveParamTable(src, unit, tn, vrep)) |slab| if (slab.findField(tok)) |f| return try extra.formatColHoverRich(gpa, &out, src, unit, slab, f);
        if (extra.findMachineDeclByName(unit, tn)) |mdi| {
            const focus: ?[]const u8 = if (extra.machineHasState(src, unit, mdi, tok)) tok else null;
            try extra.formatMachineRichHover(gpa, &out, src, unit, mdi, focus);
            return try out.toOwnedSlice(gpa);
        }
    };
    if (enclosingDeclIdx(unit, sym.tok_idx)) |di| {
        const k, const dname = .{ unit.parse.decls.items(.kind)[di], unit.pool.slice(unit.parse.decls.items(.name_id)[di]) };
        if (k == .theme) {
            const tv = lookupThemeToken(src, unit, dname, sym.word);
            if (tv.light.len > 0 or tv.dark.len > 0) { try formatThemeHover(gpa, &out, src, unit, dname, sym.word, tv); return try out.toOwnedSlice(gpa); }
        } else if (k == .style) {
            if (findDeclUsesTheme(src, unit, di)) |tn| {
                const tags = unit.tokens.items(.tag);
                if (sym.tok_idx + 1 >= tags.len or tags[sym.tok_idx + 1] != .colon) {
                    const tv = lookupThemeToken(src, unit, tn, sym.word);
                    if (tv.light.len > 0 or tv.dark.len > 0) { try formatThemeHover(gpa, &out, src, unit, tn, sym.word, tv); return try out.toOwnedSlice(gpa); }
                }
            }
        } else if (k == .hull) {
            for (vrep.slabs.items) |*slab| if (std.mem.eql(u8, slab.name, dname)) if (slab.findField(sym.word)) |f| return try extra.formatColHoverRich(gpa, &out, src, unit, slab, f);
        } else if (k == .machine) {
            if (extra.machineHasState(src, unit, di, sym.word)) {
                try extra.formatMachineRichHover(gpa, &out, src, unit, di, sym.word);
                return try out.toOwnedSlice(gpa);
            }
        }
    }
    for (vrep.slabs.items) |*slab| if (std.mem.eql(u8, slab.name, sym.word)) {
        var max_a: u32 = 4;
        for (slab.fields.items) |f| max_a = @max(max_a, f.alignment);
        try out.print(gpa, "**slab** `{s}[{d}, {s}]`\n- Capacity: `{d}` · Overflow: `{s}` · Alignment: `{d}B`\n- SoA Slab Size: `{d}B` · Fields: `{d}`", .{
            slab.name, slab.capacity, @tagName(slab.policy), slab.capacity, @tagName(slab.policy), max_a, slab.hull_bytes, slab.fields.items.len,
        });
        return try out.toOwnedSlice(gpa);
    };
    const d = &unit.parse.decls;
    for (d.items(.kind), d.items(.name_id), d.items(.start_tok), d.items(.body_start_tok), 0..) |k, nid, st, bs, di| {
        const dname = unit.pool.slice(nid);
        if (!std.mem.eql(u8, dname, sym.word)) continue;
        if (k == .view or k == .action) {
            const hdr = std.mem.trim(u8, src[unit.tokens.items(.start)[st]..unit.tokens.items(.start)[bs]], " \t\r\n");
            const eff = if (k == .view) "pure (declarative view)" else if (std.mem.indexOf(u8, hdr, "effects ")) |ix| std.mem.trim(u8, hdr[ix + 8 ..], " \t\r\n") else "pure";
            try out.print(gpa, "**{s}** `{s}`\n- Effects: `{s}`", .{ @tagName(k), hdr, eff });
            return try out.toOwnedSlice(gpa);
        }
        if (k == .machine) { try extra.formatMachineRichHover(gpa, &out, src, unit, di, null); return try out.toOwnedSlice(gpa); }
    }
    if (extra.findMachineForState(src, unit, sym.word)) |mdi| {
        try extra.formatMachineRichHover(gpa, &out, src, unit, mdi, sym.word);
        return try out.toOwnedSlice(gpa);
    }
    return try formatModuleHover(gpa, unit, vrep);
}

fn findDeclUsesTheme(src: []const u8, unit: *const syntax.ParsedUnit, di: usize) ?[]const u8 {
    const d, const tokens = .{ &unit.parse.decls, &unit.tokens };
    const tags = tokens.items(.tag);
    const st: usize, const bst: usize = .{ d.items(.start_tok)[di], @min(@as(usize, d.items(.body_start_tok)[di]), tags.len) };
    var i = st;
    while (i < bst) : (i += 1) if (tags[i] == .kw_uses) {
        var nxt = i + 1;
        while (nxt < bst and tags[nxt] == .comment) : (nxt += 1) {}
        if (nxt < bst and tags[nxt] == .ident) return lexer.sliceOf(src, tokens, nxt);
    };
    return null;
}

fn formatThemeHover(gpa: std.mem.Allocator, out: *std.ArrayList(u8), src: []const u8, unit: *const syntax.ParsedUnit, tn: []const u8, tok: []const u8, tv: ThemeTokenVals) !void {
    try a11y_color.formatThemeTokenDetails(gpa, out, tn, tok, tv.light, tv.dark);
    for ([_][]const u8{ "bg", "surface" }) |bg_name| {
        if (std.mem.eql(u8, tok, bg_name)) continue;
        const bgv = lookupThemeToken(src, unit, tn, bg_name);
        try a11y_color.appendThemePairContrast(gpa, out, bg_name, "light", tv.light, bgv.light);
        if (tv.dark.len > 0 or bgv.dark.len > 0) try a11y_color.appendThemePairContrast(gpa, out, bg_name, "dark", if (tv.dark.len > 0) tv.dark else tv.light, if (bgv.dark.len > 0) bgv.dark else bgv.light);
    }
}

fn formatModuleHover(gpa: std.mem.Allocator, unit: *const syntax.ParsedUnit, vrep: *const verify_mod.VerifyReport) ![]u8 {
    const sig_hex = std.fmt.bytesToHex(unit.parse.file_sig_hash, .lower);
    return std.fmt.allocPrint(gpa, "**Slab Module** · `{d}` decls · `{d}` tokens · `{d}` nodes · `slab={d}B` · `sig={s}`", .{
        unit.parse.decls.len, unit.tokens.len, unit.parse.nodes.items.len, vrep.total_hull_bytes, sig_hex[0..12],
    });
}

pub fn findDefinition(gpa: std.mem.Allocator, doc_uri: []const u8, src: []const u8, unit: *const syntax.ParsedUnit, line0: u32, col0: u32) !?DefLocation {
    const tokens = &unit.tokens;
    const sym = findTokenAt(src, tokens, lineColToByte(src, line0, col0)) orelse return null;
    if (enclosingDeclIdx(unit, sym.tok_idx)) |di| if (unit.parse.decls.items(.kind)[di] == .use_decl) {
        for (unit.parse.decls.items(.start_tok)[di]..unit.parse.decls.items(.end_tok)[di]) |ti| if (tokens.items(.tag)[ti] == .string) {
            const raw = lexer.sliceOf(src, tokens, ti);
            if (raw.len >= 2) if (try resolveImportUri(gpa, doc_uri, raw[1 .. raw.len - 1])) |u| return .{ .uri = u, .line = 0, .start_char = 0, .end_char = 0 };
        };
        return null;
    };
    if (sym.left) |tn| if (sym.right) |tok| if (lookupThemeToken(src, unit, tn, tok).def_tok) |dtok| return try tokLocation(gpa, doc_uri, src, tokens, dtok);
    for (unit.parse.decls.items(.name_id), unit.parse.decls.items(.name_tok)) |nid, ntok| {
        if (std.mem.eql(u8, unit.pool.slice(nid), sym.word)) return try tokLocation(gpa, doc_uri, src, tokens, ntok);
    }
    return null;
}

fn tokLocation(gpa: std.mem.Allocator, uri: []const u8, src: []const u8, tokens: *const TokenList, ti: usize) !DefLocation {
    const s = tokens.items(.start)[ti];
    const lc = lexer.lineCol(src, s);
    return .{ .uri = try gpa.dupe(u8, uri), .line = lc.line -| 1, .start_char = lc.col -| 1, .end_char = (lc.col -| 1) + @as(u32, @intCast(lexer.tokenEnd(src, tokens.items(.tag)[ti], s) - s)) };
}

fn isSafeImportSpec(spec: []const u8) bool {
    if (spec.len == 0 or spec[0] == '/') return false;
    for (spec, 0..) |c, i| {
        if (c < 0x20 or c == 0x7f or c == '\\' or c == ':' or c == '?' or c == '#') return false;
        if (c == '%' and i + 2 < spec.len) {
            const p = spec[i + 1 .. i + 3];
            if (std.ascii.eqlIgnoreCase(p, "2e") or std.ascii.eqlIgnoreCase(p, "2f") or std.ascii.eqlIgnoreCase(p, "5c") or std.ascii.eqlIgnoreCase(p, "00")) return false;
        }
    }
    var it = std.mem.splitScalar(u8, spec, '/');
    while (it.next()) |seg| if (std.mem.eql(u8, seg, "..")) return false;
    return true;
}

fn resolveImportUri(gpa: std.mem.Allocator, doc_uri: []const u8, spec: []const u8) !?[]u8 {
    if (!isSafeImportSpec(spec)) return null;
    const scheme = if (std.mem.startsWith(u8, doc_uri, "file://")) "file://" else "";
    const with_ext = if (std.mem.endsWith(u8, spec, ".hull")) try gpa.dupe(u8, spec) else try std.fmt.allocPrint(gpa, "{s}.hull", .{spec});
    defer gpa.free(with_ext);
    const resolved = try std.fs.path.resolve(gpa, &.{ std.fs.path.dirname(doc_uri[scheme.len..]) orelse ".", with_ext });
    defer gpa.free(resolved);
    return try std.fmt.allocPrint(gpa, "{s}{s}", .{ scheme, resolved });
}

const KEYWORDS = [_][]const u8{ "slab", "view", "action", "theme", "style", "machine", "state", "initial", "on", "route", "wire", "query", "stream", "hitch" };
const GPU_MARKS = [_][]const u8{ "Canvas", "Path", "Rect", "Segment", "Circle", "Arc", "MediaQuad", "ShaderPass", "ComputePass", "Camera2D" };
const UNITS = [_][]const u8{ "@unit(Knots)", "@unit(Meters)", "@unit(Rad)", "@unit(Deg)", "@unit(Seconds)", "@unit(Ms)" };
const ANNOTATIONS = [_][]const u8{ "@budget", "@never", "@boundary", "@offline_queue", "@crdt(lww)", "@terminal" };
const BEHAVIORS = [_][]const u8{ "roving_focus", "focus_trap", "dismiss_layer", "popup_anchor", "selection", "typeahead", "disclosure", "toast_queue", "slider", "resize_split", "command" };
const MOTIONS = [_][]const u8{ "dialog", "sheet_right", "popover", "tooltip", "toast", "collapse" };

pub fn buildCompletionsJson(gpa: std.mem.Allocator, src: []const u8, unit: *const syntax.ParsedUnit, line0: u32, col0: u32) ![]u8 {
    var out: std.ArrayList(u8) = .empty; errdefer out.deinit(gpa);
    try out.append(gpa, '[');
    var count: usize = 0;
    const off = lineColToByte(src, line0, col0);
    var dot_theme: ?[]const u8 = null;
    if (off >= 2 and src[off - 1] == '.') {
        var s = off - 1;
        while (s > 0 and (std.ascii.isAlphanumeric(src[s - 1]) or src[s - 1] == '_')) : (s -= 1) {}
        if (s < off - 1) dot_theme = src[s .. off - 1];
    }
    if (dot_theme == null) {
        for (KEYWORDS) |kw| try appendComp(gpa, &out, &count, kw, 14, "Slab keyword");
        for (GPU_MARKS) |m| try appendComp(gpa, &out, &count, m, 7, "@canvas mark");
        for (UNITS) |u| try appendComp(gpa, &out, &count, u, 11, "dimensional unit (zero-cost)");
        for (ANNOTATIONS) |a| try appendComp(gpa, &out, &count, a, 14, "Slab annotation");
        for (BEHAVIORS) |b| try appendComp(gpa, &out, &count, b, 12, "atomic behavior");
        for (MOTIONS) |m| try appendComp(gpa, &out, &count, m, 21, "motion preset");
    }
    const d, const tokens = .{ &unit.parse.decls, &unit.tokens };
    const tags = tokens.items(.tag);
    for (d.items(.kind), d.items(.name_id), d.items(.body_start_tok), d.items(.end_tok)) |k, nid, bs, et| {
        if (k != .theme) continue;
        const tname = unit.pool.slice(nid);
        if (dot_theme) |dt| if (!std.mem.eql(u8, dt, tname)) continue;
        var i: usize = bs + 1;
        const lim: usize = et -| 1;
        while (i < lim) : (i += 1) {
            if (tags[i] == .kw_dark and i + 1 < lim and tags[i + 1] == .l_brace) { i = findCloseBrace(tags, i + 1, lim); continue; }
            if (isWord(tags[i]) and i + 2 < lim and tags[i + 1] == .colon) {
                const ttok, const val = .{ lexer.sliceOf(src, tokens, i), lexer.sliceOf(src, tokens, i + 2) };
                const lbl = if (dot_theme != null) try gpa.dupe(u8, ttok) else try std.fmt.allocPrint(gpa, "{s}.{s}", .{ tname, ttok });
                defer gpa.free(lbl);
                try appendComp(gpa, &out, &count, lbl, 16, val);
                i += 2;
            }
        }
    }
    try out.append(gpa, ']');
    return out.toOwnedSlice(gpa);
}

fn appendComp(gpa: std.mem.Allocator, out: *std.ArrayList(u8), count: *usize, label: []const u8, kind: u8, detail: []const u8) !void {
    if (count.* > 0) try out.append(gpa, ',');
    count.* += 1;
    try out.appendSlice(gpa, "{\"label\":"); try appendJsonEscaped(gpa, out, label);
    try out.print(gpa, ",\"kind\":{d},\"detail\":", .{kind}); try appendJsonEscaped(gpa, out, detail);
    try out.append(gpa, '}');
}

pub fn buildCodeActionsJson(gpa: std.mem.Allocator, doc_uri: []const u8, src: []const u8, unit: *const syntax.ParsedUnit, vrep: *const verify_mod.VerifyReport, sline: u32, eline: u32) ![]u8 {
    return buildCodeActionsJsonWithContext(gpa, doc_uri, src, unit, vrep, sline, eline, &.{});
}

pub fn buildCodeActionsJsonWithContext(gpa: std.mem.Allocator, doc_uri: []const u8, src: []const u8, unit: *const syntax.ParsedUnit, vrep: *const verify_mod.VerifyReport, sline: u32, eline: u32, ctx_diags: []const std.json.Value) ![]u8 {
    var out: std.ArrayList(u8) = .empty; errdefer out.deinit(gpa);
    var emitted: std.ArrayList(a11y_color.EmittedEditKey) = .empty; defer emitted.deinit(gpa);
    try out.append(gpa, '[');
    var count: usize = 0;
    for ([_][]const ast.Diagnostic{ unit.parse.diagnostics.items, vrep.diagnostics.items }) |diags| for (diags) |diag| {
        const fix = diag.fix orelse {
            try code_actions.appendSynthesizedCodeAction(gpa, &out, &count, doc_uri, src, unit, vrep, diag, sline, eline, &emitted, appendJsonEscaped);
            continue;
        };
        if (std.mem.eql(u8, diag.code, "E_A11Y_CONTRAST") and fix.start_byte < fix.end_byte and fix.end_byte <= src.len and a11y_color.parseHexColor(src[fix.start_byte..fix.end_byte]) != null and a11y_color.parseHexColor(fix.replacement) != null) {
            try a11y_color.emitContrastQuickFix(gpa, &out, &count, doc_uri, src, .{ .bs = fix.start_byte, .be = fix.end_byte, .failing_hex = src[fix.start_byte..fix.end_byte], .suggested_hex = fix.replacement }, sline, eline, &emitted, appendJsonEscaped);
            continue;
        }
        const slc, const elc = .{ lexer.lineCol(src, fix.start_byte), lexer.lineCol(src, fix.end_byte) };
        const fl0, const fl1 = .{ slc.line -| 1, elc.line -| 1 };
        if (fl1 < sline or fl0 > eline) continue;
        if (a11y_color.hasEmittedEdit(emitted.items, fix.start_byte, fix.end_byte, fix.replacement)) continue;
        try emitted.append(gpa, .{ .bs = fix.start_byte, .be = fix.end_byte, .replacement = fix.replacement });
        if (count > 0) try out.append(gpa, ',');
        count += 1;
        const title = if (fix.replacement.len == 0) try std.fmt.allocPrint(gpa, "Fix {s}: remove unexpected token", .{diag.code}) else try std.fmt.allocPrint(gpa, "Fix {s}: replace with `{s}`", .{ diag.code, fix.replacement });
        defer gpa.free(title);
        try out.appendSlice(gpa, "{\"title\":"); try appendJsonEscaped(gpa, &out, title);
        try out.appendSlice(gpa, ",\"kind\":\"quickfix\",\"isPreferred\":true,\"edit\":{\"changes\":{");
        try appendJsonEscaped(gpa, &out, doc_uri);
        try out.print(gpa, ":[{{\"range\":{{\"start\":{{\"line\":{d},\"character\":{d}}},\"end\":{{\"line\":{d},\"character\":{d}}}}},\"newText\":", .{ fl0, slc.col -| 1, fl1, elc.col -| 1 });
        try appendJsonEscaped(gpa, &out, fix.replacement);
        try out.appendSlice(gpa, "}]}}}");
    };
    if (ctx_diags.len > 0) try a11y_color.appendContextContrastCodeActions(gpa, &out, &count, doc_uri, src, unit, ctx_diags, sline, eline, &emitted, appendJsonEscaped);
    try out.append(gpa, ']');
    return out.toOwnedSlice(gpa);
}

test "lsp_features hover, dot-completion, and theme-token definition" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Base { bg: #ffffff, surface: #f4f4f5, primary: #2563eb, dark { bg: #09090b, primary: #60a5fa } }
        \\hull Tasks[64, ring] { done: [64]u8 }
        \\machine Dialog { initial: Closed, state Closed { on OPEN -> Open do open_cb }, state Open { on CLOSE -> Closed } }
        \\action toggle(t: mut Tasks) effects pure { t.done[0] ^= 1 }
        \\view App(t: Tasks) uses Base { @dom Stack(bg: Base.primary, role: Main) { Button(action: toggle, label: "Go") } }
    ;
    var unit = try syntax.parseUnit(gpa, src); defer unit.deinit(gpa);
    var vrep = try verify_mod.verify(gpa, src, &unit); defer vrep.deinit(gpa);

    const h_tok = (try hoverMarkdown(gpa, src, &unit, &vrep, 4, 52)).?; defer gpa.free(h_tok);
    try std.testing.expect(std.mem.indexOf(u8, h_tok, "#2563eb") != null and std.mem.indexOf(u8, h_tok, "#60a5fa") != null and std.mem.indexOf(u8, h_tok, "WCAG") != null);
    const h_tbl = (try hoverMarkdown(gpa, src, &unit, &vrep, 1, 7)).?; defer gpa.free(h_tbl);
    try std.testing.expect(std.mem.indexOf(u8, h_tbl, "Capacity: `64`") != null and std.mem.indexOf(u8, h_tbl, "ring") != null);
    const h_col = (try hoverMarkdown(gpa, src, &unit, &vrep, 3, 45)).?; defer gpa.free(h_col);
    try std.testing.expect(std.mem.indexOf(u8, h_col, "Tasks.done") != null and std.mem.indexOf(u8, h_col, "Alignment") != null);
    const h_act = (try hoverMarkdown(gpa, src, &unit, &vrep, 3, 8)).?; defer gpa.free(h_act);
    try std.testing.expect(std.mem.indexOf(u8, h_act, "Effects: `pure`") != null);
    const h_view = (try hoverMarkdown(gpa, src, &unit, &vrep, 4, 6)).?; defer gpa.free(h_view);
    try std.testing.expect(std.mem.indexOf(u8, h_view, "view App") != null);
    const h_mac = (try hoverMarkdown(gpa, src, &unit, &vrep, 2, 9)).?; defer gpa.free(h_mac);
    try std.testing.expect(std.mem.indexOf(u8, h_mac, "Initial: `Closed`") != null and std.mem.indexOf(u8, h_mac, "open_cb") != null);

    // Dot-triggered completion right after `Base.`
    const dot_c = try buildCompletionsJson(gpa, src, &unit, 4, 51); defer gpa.free(dot_c);
    try std.testing.expect(std.mem.indexOf(u8, dot_c, "\"primary\"") != null and std.mem.indexOf(u8, dot_c, "\"machine\"") == null);

    // Theme.token definition jumps to line 0 (`primary:` inside `theme Base`)
    var tok_def = (try findDefinition(gpa, "file:///app.hull", src, &unit, 4, 52)).?; defer tok_def.deinit(gpa);
    try std.testing.expectEqual(@as(u32, 0), tok_def.line);
}
