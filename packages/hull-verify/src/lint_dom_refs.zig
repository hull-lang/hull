//! Pass 17c: oxlint / jsx-a11y DOM & ARIA Reference Integrity Linter (`lint_dom_refs`):
//! - `E_DUPLICATE_ID`: two static `id: "..."` elements in the same `view` sharing the same literal ID
//! - `E_BROKEN_ARIA_REF`: static literal ID in `aria_controls` / `aria_labelledby` / `aria_describedby` /
//!   `data_hull_open_target` / `data_hull_close_target` not declared anywhere in the module
//! - `E_POSITIVE_TABINDEX`: positive `tabindex` (`> 0`) breaking natural DOM keyboard focus order
//! - `E_CONFLICTING_ROLE`: contradictory semantic ARIA `role:` on a native element (e.g. `Button(role: Link)`)
//! Pure Layer 1 module: imports ONLY `std`, `slab_syntax`, `layout.zig`, `scan.zig`.

const std = @import("std");
const syntax = @import("hull_syntax");
const layout = @import("layout.zig");
const scan = @import("scan.zig");
const suggest = @import("suggest.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;
const DiagSink = layout.DiagSink;

const PendingRef = struct { prop: []const u8, raw_val: []const u8, byte_start: u32, byte_end: u32, is_list: bool };
const IdPropKind = enum { none, exact_id, component_id, id_prefix };

const NON_DECL_ID_PROPS = [_][]const u8{
    "anchor_id", "target_id", "ref_id", "for_id", "labelledby_id", "describedby_id", "controls_id",
};
const BUTTON_ALLOWED_ROLES = [_][]const u8{
    "button", "checkbox", "combobox", "menuitem", "menuitemcheckbox", "menuitemradio", "option", "radio", "switch", "tab", "treeitem",
};
const LINK_ALLOWED_ROLES = [_][]const u8{
    "link", "menuitem", "tab", "treeitem", "doc-backlink", "doc-biblioref", "doc-glossref", "doc-noteref",
};
const INTERACTIVE_ROLES = [_][]const u8{
    "button", "link", "checkbox", "radio", "switch", "slider", "textbox", "searchbox", "combobox", "spinbutton", "option", "menuitem", "tab",
};
const NON_HEADING_ROLES = [_][]const u8{
    "main", "navigation", "banner", "complementary", "contentinfo", "region", "dialog", "alertdialog",
    "listbox", "menu", "menubar", "tablist", "tabpanel", "table", "img", "status", "alert", "tooltip", "progressbar", "separator",
};
const LANDMARK_ROLES = [_][]const u8{ "main", "navigation", "banner", "complementary", "contentinfo" };

pub fn check(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, sink: DiagSink) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const decls = &unit.parse.decls;
    const kinds, const body_starts, const end_toks = .{ decls.items(.kind), decls.items(.body_start_tok), decls.items(.end_tok) };

    var declared_ids: std.StringHashMapUnmanaged(void) = .empty;
    defer declared_ids.deinit(gpa);
    var id_prefixes: std.ArrayList([]const u8) = .empty;
    defer id_prefixes.deinit(gpa);
    var refs: std.ArrayList(PendingRef) = .empty;
    defer refs.deinit(gpa);
    var view_ids: std.StringHashMapUnmanaged(u32) = .empty;
    defer view_ids.deinit(gpa);

    for (kinds, 0..) |kind, di| {
        if (kind != .view) continue;
        const bs: usize = body_starts[di];
        const et: usize = @min(@as(usize, end_toks[di]), tags.len);
        if (bs >= et or tags[bs] != .l_brace or et < bs + 2) continue;

        view_ids.clearRetainingCapacity();
        try scanView(gpa, source, tokens, bs + 1, et - 1, &view_ids, &declared_ids, &id_prefixes, &refs, sink);
    }

    var id_cands: std.ArrayList([]const u8) = .empty;
    defer id_cands.deinit(gpa);
    var id_it = declared_ids.keyIterator();
    while (id_it.next()) |k| try id_cands.append(gpa, k.*);

    for (refs.items) |ref| {
        if (ref.is_list) {
            var it = std.mem.tokenizeAny(u8, ref.raw_val, " \t\r\n");
            while (it.next()) |tid| if (!isDeclaredId(&declared_ids, id_prefixes.items, tid)) try emitBrokenRef(gpa, source, ref, tid, id_cands.items, sink);
        } else {
            const tid = std.mem.trim(u8, ref.raw_val, " \t\r\n");
            if (tid.len > 0 and !isDeclaredId(&declared_ids, id_prefixes.items, tid)) try emitBrokenRef(gpa, source, ref, tid, id_cands.items, sink);
        }
    }
}

fn scanView(
    gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize,
    view_ids: *std.StringHashMapUnmanaged(u32), declared_ids: *std.StringHashMapUnmanaged(void),
    id_prefixes: *std.ArrayList([]const u8), refs: *std.ArrayList(PendingRef), sink: DiagSink,
) !void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] != .ident) continue;
        const elem = lexer.sliceOf(source, tokens, i);
        if (elem.len == 0 or !std.ascii.isUpper(elem[0])) continue;
        if (scan.prevNonComment(tags, i, start)) |prev| {
            if (tags[prev] == .dot or tags[prev] == .colon or tags[prev] == .eq) continue;
        }
        const lp = scan.skipComments(tags, i + 1, end);
        if (lp >= end or tags[lp] != .l_paren) continue;
        const rp = scan.findMatchingParen(tags, lp, end) orelse continue;

        try scanElemProps(gpa, source, tokens, elem, lp + 1, rp, view_ids, declared_ids, id_prefixes, refs, sink);
        i = rp;
    }
}

fn scanElemProps(
    gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, elem: []const u8, start: usize, end: usize,
    view_ids: *std.StringHashMapUnmanaged(u32), declared_ids: *std.StringHashMapUnmanaged(void),
    id_prefixes: *std.ArrayList([]const u8), refs: *std.ArrayList(PendingRef), sink: DiagSink,
) !void {
    const tags, const starts = .{ tokens.items(.tag), tokens.items(.start) };
    var pdepth: usize, var bdepth: usize, var kdepth: usize = .{ 0, 0, 0 };
    var j = start;
    while (j < end) {
        switch (tags[j]) {
            .comment => { j += 1; continue; },
            .l_paren => { pdepth += 1; j += 1; continue; },
            .r_paren => { if (pdepth > 0) pdepth -= 1; j += 1; continue; },
            .l_brace => { bdepth += 1; j += 1; continue; },
            .r_brace => { if (bdepth > 0) bdepth -= 1; j += 1; continue; },
            .l_bracket => { kdepth += 1; j += 1; continue; },
            .r_bracket => { if (kdepth > 0) kdepth -= 1; j += 1; continue; },
            else => {},
        }
        if (pdepth == 0 and bdepth == 0 and kdepth == 0 and scan.isWordTag(tags[j])) {
            var name_end = j;
            var col = scan.skipComments(tags, j + 1, end);
            while (col + 1 < end and tags[col] == .minus and scan.isWordTag(tags[col + 1])) {
                name_end = col + 1;
                col = scan.skipComments(tags, name_end + 1, end);
            }
            if (col < end and tags[col] == .colon) {
                const raw_prop = source[starts[j]..lexer.tokenEnd(source, tags[name_end], starts[name_end])];
                const vs = scan.skipComments(tags, col + 1, end);
                const ve = scan.findPropValueEnd(tags, vs, end);

                switch (classifyIdProp(raw_prop)) {
                    .exact_id => if (extractStaticString(source, tokens, vs, ve)) |lit| {
                        try declared_ids.put(gpa, lit, {});
                        const bs = starts[vs];
                        const be: u32 = @intCast(lexer.tokenEnd(source, .string, bs));
                        const gop = try view_ids.getOrPut(gpa, lit);
                        if (gop.found_existing) {
                            const first_line = lexer.lineCol(source, gop.value_ptr.*).line;
                            const msg = try sink.allocPrint(gpa, "duplicate static DOM id \"{s}\" in the same view", .{lit});
                            const ce = try sink.allocPrint(gpa, "id: \"{s}\" duplicates earlier id: \"{s}\" on line {d}", .{ lit, lit, first_line });
                            const tip = try sink.allocPrint(gpa, "Assign a unique `id:` to each element in this view (first declared on line {d}).", .{first_line});
                            try sink.emit(gpa, source, bs, be, "E_DUPLICATE_ID", msg, ce, tip, null);
                        } else gop.value_ptr.* = bs;
                    },
                    .component_id => if (extractStaticString(source, tokens, vs, ve)) |lit| try declared_ids.put(gpa, lit, {}),
                    .id_prefix => if (extractStaticString(source, tokens, vs, ve)) |lit| {
                        try declared_ids.put(gpa, lit, {});
                        try id_prefixes.append(gpa, lit);
                    },
                    .none => {},
                }

                if (refPropKind(raw_prop)) |is_list| {
                    if (extractStaticString(source, tokens, vs, ve)) |lit| {
                        const bs = starts[vs];
                        try refs.append(gpa, .{ .prop = raw_prop, .raw_val = lit, .byte_start = bs, .byte_end = @intCast(lexer.tokenEnd(source, .string, bs)), .is_list = is_list });
                    }
                } else if (propEqlNorm(raw_prop, "tabindex") or propEqlNorm(raw_prop, "tab_index")) {
                    if (parsePositiveTabindex(source, tokens, vs, ve)) |val| {
                        const last = scan.prevNonComment(tags, ve, vs) orelse vs;
                        const msg = try sink.allocPrint(gpa, "positive `{s}: {d}` breaks natural DOM keyboard focus order", .{ raw_prop, val });
                        const ce = try sink.allocPrint(gpa, "{s} = {d} > 0 (only 0 and -1 are valid)", .{ raw_prop, val });
                        try sink.emit(gpa, source, starts[j], @intCast(lexer.tokenEnd(source, tags[last], starts[last])), "E_POSITIVE_TABINDEX", msg, ce, "Use `tabindex: \"0\"` (natural DOM order) or `tabindex: \"-1\"` (programmatic focus only).", null);
                    }
                } else if (propEqlNorm(raw_prop, "role")) {
                    if (extractStaticRole(source, tokens, vs, ve)) |role_val| if (isConflictingRole(elem, role_val)) {
                        const last = scan.prevNonComment(tags, ve, vs) orelse vs;
                        const msg = try sink.allocPrint(gpa, "conflicting ARIA role `{s}` on `{s}` element", .{ role_val, elem });
                        const ce = try sink.allocPrint(gpa, "{s}(role: {s}) contradicts native `{s}` semantics", .{ elem, role_val, elem });
                        const tip = try sink.allocPrint(gpa, "Remove `role: {s}` or switch `{s}` to the semantic element matching `{s}`.", .{ role_val, elem, role_val });
                        try sink.emit(gpa, source, starts[j], @intCast(lexer.tokenEnd(source, tags[last], starts[last])), "E_CONFLICTING_ROLE", msg, ce, tip, null);
                    };
                }

                j = if (ve < end and tags[ve] == .comma) ve + 1 else ve;
                continue;
            }
        }
        j += 1;
    }
}

fn emitBrokenRef(gpa: std.mem.Allocator, source: []const u8, ref: PendingRef, tid: []const u8, id_cands: []const []const u8, sink: DiagSink) !void {
    const m = suggest.findClosest(tid, id_cands);
    var fix: ?syntax.ast.Fix = null;
    if (ref.byte_start + 1 < ref.byte_end) {
        const inner_start = ref.byte_start + 1;
        if (std.mem.indexOf(u8, ref.raw_val, tid)) |off| {
            const tbs = inner_start + @as(u32, @intCast(off));
            const tbe = tbs + @as(u32, @intCast(tid.len));
            fix = try suggest.makeFix(gpa, sink, tbs, tbe, m);
        }
    }
    const msg = try sink.allocPrint(gpa, "dangling ARIA/DOM target `{s}` in `{s}` has no matching `id:` in this module", .{ tid, ref.prop });
    const ce = try sink.allocPrint(gpa, "{s}: \"{s}\" references missing id \"{s}\"", .{ ref.prop, ref.raw_val, tid });
    const base_tip = try sink.allocPrint(gpa, "Declare `id: \"{s}\"` (or the matching component `*_id: \"{s}\"`) on the target element, or fix the typo.", .{ tid, tid });
    const tip = try suggest.tipWithSuggestion(gpa, sink, "", base_tip, m);
    try sink.emit(gpa, source, ref.byte_start, ref.byte_end, "E_BROKEN_ARIA_REF", msg, ce, tip, fix);
}

fn isDeclaredId(declared: *const std.StringHashMapUnmanaged(void), prefixes: []const []const u8, tid: []const u8) bool {
    if (declared.contains(tid)) return true;
    for (prefixes) |pfx| {
        if (tid.len > pfx.len and std.mem.startsWith(u8, tid, pfx) and (tid[pfx.len] == '-' or tid[pfx.len] == '_')) return true;
    }
    return false;
}

fn classifyIdProp(raw: []const u8) IdPropKind {
    if (propEqlNorm(raw, "id")) return .exact_id;
    if (propEqlNorm(raw, "id_prefix")) return .id_prefix;
    if (raw.len >= 3 and (raw[raw.len - 3] == '_' or raw[raw.len - 3] == '-') and raw[raw.len - 2] == 'i' and raw[raw.len - 1] == 'd') {
        for (NON_DECL_ID_PROPS) |skip| if (propEqlNorm(raw, skip)) return .none;
        return .component_id;
    }
    return .none;
}

fn refPropKind(raw: []const u8) ?bool {
    if (propEqlNorm(raw, "aria_controls") or propEqlNorm(raw, "aria_labelledby") or propEqlNorm(raw, "aria_describedby")) return true;
    if (propEqlNorm(raw, "data_hull_open_target") or propEqlNorm(raw, "data_hull_close_target")) return false;
    return null;
}

fn extractStaticString(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) ?[]const u8 {
    const tags = tokens.items(.tag);
    if (vs >= ve or tags[vs] != .string or scan.skipComments(tags, vs + 1, ve) < ve) return null;
    const unq = scan.unquote(lexer.sliceOf(source, tokens, vs));
    return if (unq.len == 0 or std.mem.indexOfScalar(u8, unq, '{') != null) null else unq;
}

fn parsePositiveTabindex(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) ?i64 {
    const tags = tokens.items(.tag);
    if (vs >= ve) return null;
    if (tags[vs] == .string) {
        if (scan.skipComments(tags, vs + 1, ve) < ve) return null;
        const val = std.fmt.parseInt(i64, std.mem.trim(u8, scan.unquote(lexer.sliceOf(source, tokens, vs)), " \t\r\n"), 10) catch return null;
        return if (val > 0) val else null;
    }
    var num_tok = vs;
    if (tags[num_tok] == .plus) num_tok = scan.skipComments(tags, num_tok + 1, ve);
    if (num_tok >= ve or tags[num_tok] != .number or scan.skipComments(tags, num_tok + 1, ve) < ve) return null;
    const val = std.fmt.parseInt(i64, lexer.sliceOf(source, tokens, num_tok), 10) catch return null;
    return if (val > 0) val else null;
}

fn extractStaticRole(source: []const u8, tokens: *const TokenList, vs: usize, ve: usize) ?[]const u8 {
    const tags = tokens.items(.tag);
    if (vs >= ve) return null;
    if (tags[vs] == .string) {
        const trimmed = std.mem.trim(u8, extractStaticString(source, tokens, vs, ve) orelse return null, " \t\r\n");
        return if (trimmed.len > 0) trimmed else null;
    }
    if (tags[vs] == .kw_none and scan.skipComments(tags, vs + 1, ve) >= ve) return "none";
    if (tags[vs] == .ident) {
        const nxt = scan.skipComments(tags, vs + 1, ve);
        if (nxt >= ve) {
            const w = lexer.sliceOf(source, tokens, vs);
            return if (w.len > 0 and std.ascii.isUpper(w[0])) w else null;
        }
        if (tags[nxt] == .dot) {
            const rhs = scan.skipComments(tags, nxt + 1, ve);
            if (rhs < ve and tags[rhs] == .ident and scan.skipComments(tags, rhs + 1, ve) >= ve) return lexer.sliceOf(source, tokens, rhs);
        }
    }
    return null;
}

fn isConflictingRole(elem: []const u8, role_raw: []const u8) bool {
    if (std.mem.eql(u8, elem, "Button")) return !inListCI(&BUTTON_ALLOWED_ROLES, role_raw);
    if (std.mem.eql(u8, elem, "Link")) return !inListCI(&LINK_ALLOWED_ROLES, role_raw);
    if (std.mem.eql(u8, elem, "Heading")) return inListCI(&INTERACTIVE_ROLES, role_raw) or inListCI(&NON_HEADING_ROLES, role_raw);
    if (std.mem.eql(u8, elem, "Input")) return inListCI(&.{ "button", "link", "heading", "img", "dialog", "alertdialog", "table", "presentation", "none" }, role_raw) or inListCI(&LANDMARK_ROLES, role_raw);
    if (std.mem.eql(u8, elem, "Textarea")) return !std.ascii.eqlIgnoreCase(role_raw, "textbox");
    if (std.mem.eql(u8, elem, "Select")) return !inListCI(&.{ "combobox", "listbox", "menu" }, role_raw);
    if (std.mem.eql(u8, elem, "Checkbox")) return !std.ascii.eqlIgnoreCase(role_raw, "checkbox");
    if (std.mem.eql(u8, elem, "Switch")) return !inListCI(&.{ "switch", "checkbox" }, role_raw);
    if (std.mem.eql(u8, elem, "Slider")) return !std.ascii.eqlIgnoreCase(role_raw, "slider");
    if (std.mem.eql(u8, elem, "Dialog")) return inListCI(&INTERACTIVE_ROLES, role_raw) or inListCI(&.{ "heading", "img", "presentation", "none" }, role_raw) or inListCI(&LANDMARK_ROLES, role_raw);
    if (std.mem.eql(u8, elem, "Nav")) return inListCI(&INTERACTIVE_ROLES, role_raw) or (inListCI(&LANDMARK_ROLES, role_raw) and !std.ascii.eqlIgnoreCase(role_raw, "navigation"));
    if (std.mem.eql(u8, elem, "Header")) return inListCI(&INTERACTIVE_ROLES, role_raw) or (inListCI(&LANDMARK_ROLES, role_raw) and !std.ascii.eqlIgnoreCase(role_raw, "banner"));
    if (std.mem.eql(u8, elem, "Aside")) return inListCI(&INTERACTIVE_ROLES, role_raw) or (inListCI(&LANDMARK_ROLES, role_raw) and !std.ascii.eqlIgnoreCase(role_raw, "complementary"));
    if (std.mem.eql(u8, elem, "Main")) return inListCI(&INTERACTIVE_ROLES, role_raw) or (inListCI(&LANDMARK_ROLES, role_raw) and !std.ascii.eqlIgnoreCase(role_raw, "main"));
    if (std.mem.eql(u8, elem, "Footer")) return inListCI(&INTERACTIVE_ROLES, role_raw) or (inListCI(&LANDMARK_ROLES, role_raw) and !std.ascii.eqlIgnoreCase(role_raw, "contentinfo"));
    if (std.mem.eql(u8, elem, "Img") or std.mem.eql(u8, elem, "Image")) return inListCI(&INTERACTIVE_ROLES, role_raw) or inListCI(&.{ "heading", "dialog", "alertdialog" }, role_raw) or inListCI(&LANDMARK_ROLES, role_raw);
    if (std.mem.eql(u8, elem, "Table")) return inListCI(&INTERACTIVE_ROLES, role_raw) or inListCI(&.{ "heading", "img", "dialog", "alertdialog" }, role_raw) or inListCI(&LANDMARK_ROLES, role_raw);
    return false;
}

fn inListCI(list: []const []const u8, needle: []const u8) bool {
    for (list) |item| if (std.ascii.eqlIgnoreCase(item, needle)) return true;
    return false;
}

fn propEqlNorm(raw: []const u8, canonical: []const u8) bool {
    if (raw.len != canonical.len) return false;
    for (raw, canonical) |a, b| if ((if (a == '-') '_' else a) != b) return false;
    return true;
}

test "lint_dom_refs: E_DUPLICATE_ID, E_BROKEN_ARIA_REF, E_POSITIVE_TABINDEX, E_CONFLICTING_ROLE & strict_lint" {
    const gpa = std.testing.allocator;
    const root = @import("root.zig");

    for ([_]struct { src: []const u8, code: []const u8 }{
        // 1. E_DUPLICATE_ID: duplicate static id inside same view
        .{ .src = "view V() { @dom Stack(role: Main) { Text(id: \"dup\", value: \"A\") Text(id: \"dup\", value: \"B\") } }", .code = "E_DUPLICATE_ID" },
        // 2. E_BROKEN_ARIA_REF: dangling refs, space-separated typo, anchor_id is not a declaration
        .{ .src = "view V() { @dom Stack(role: Main) { Button(aria_controls: \"missing-panel\", label: \"Open\") } }", .code = "E_BROKEN_ARIA_REF" },
        .{ .src = "view V() { @dom Stack(role: Main) { Text(id: \"lbl-a\", value: \"A\") Textarea(aria_labelledby: \"lbl-a lbl-typo\") } }", .code = "E_BROKEN_ARIA_REF" },
        .{ .src = "view V() { @dom Stack(role: Main) { Button(aria_describedby: \"no-tip\", disabled: true, label: \"Info\") } }", .code = "E_BROKEN_ARIA_REF" },
        .{ .src = "view V() { @dom Stack(role: Main) { Button(data_hull_open_target: \"ghost-modal\", label: \"Open\") } }", .code = "E_BROKEN_ARIA_REF" },
        .{ .src = "view V() { @dom Stack(role: Main) { Button(data-hull-close-target: \"ghost-sheet\", label: \"Close\") } }", .code = "E_BROKEN_ARIA_REF" },
        .{ .src = "view Pop(anchor_id: Str) { @dom Popover(label: \"P\") { Text(value: anchor_id) } }\nview V() { @dom Stack(role: Main) { Pop(anchor_id: \"not-decl\") Button(aria_controls: \"not-decl\", label: \"Open\") } }", .code = "E_BROKEN_ARIA_REF" },
        // 3. E_POSITIVE_TABINDEX: string, integer, and unary-plus positive tabindex
        .{ .src = "view V() { @dom Stack(role: Main) { Stack(tabindex: \"1\") { Text(value: \"A\") } } }", .code = "E_POSITIVE_TABINDEX" },
        .{ .src = "view V() { @dom Stack(role: Main) { Stack(tabindex: 2) { Text(value: \"A\") } } }", .code = "E_POSITIVE_TABINDEX" },
        .{ .src = "view V() { @dom Stack(role: Main) { Stack(tab_index: +3) { Text(value: \"A\") } } }", .code = "E_POSITIVE_TABINDEX" },
        // 4. E_CONFLICTING_ROLE: semantic ARIA contradictions
        .{ .src = "view V() { @dom Stack(role: Main) { Button(disabled: true, label: \"Go\", role: Link) } }", .code = "E_CONFLICTING_ROLE" },
        .{ .src = "view V() { @dom Stack(role: Main) { Link(href: \"/a\", label: \"Go\", role: Button) } }", .code = "E_CONFLICTING_ROLE" },
        .{ .src = "view V() { @dom Stack(role: Main) { Heading(label: \"Title\", level: 1, role: Button) } }", .code = "E_CONFLICTING_ROLE" },
        .{ .src = "view V() { @dom Stack(role: Main) { Input(label: \"Name\", role: \"link\") } }", .code = "E_CONFLICTING_ROLE" },
        .{ .src = "view V() { @dom Stack(role: Main) { Nav(role: Main) { Link(href: \"/a\", label: \"A\") } } }", .code = "E_CONFLICTING_ROLE" },
        .{ .src = "view V() { @dom Stack(role: Main) { Dialog(label: \"D\", role: Button) { Text(value: \"Hi\") } } }", .code = "E_CONFLICTING_ROLE" },
    }) |c| {
        var u = try syntax.parseUnit(gpa, c.src);
        defer u.deinit(gpa);
        var r = try root.verify(gpa, c.src, &u);
        defer r.deinit(gpa);
        try std.testing.expect(r.hasCode(c.code));
        var r_off = try root.verifyWithOptions(gpa, c.src, &u, .{ .strict_lint = false });
        defer r_off.deinit(gpa);
        try std.testing.expect(!r_off.hasCode(c.code));
    }

    const clean = [_][]const u8{
        // Same ID in two DIFFERENT views + interpolated IDs + reusable view params
        "view A() { @dom Stack(role: Main) { Text(id: \"hero\", value: \"A\") } }\nview B() { @dom Stack(role: Main) { Text(id: \"hero\", value: \"B\") } }",
        "view Reusable(item_id: Str, panel_id: Str, tab_idx: Str, alert_role: Str) {\n  @dom Stack(role: alert_role, tabindex: tab_idx) {\n    Button(aria_controls: panel_id, id: \"#{item_id}-btn\", label: \"Toggle\")\n    Button(aria_controls: \"{item_id}-panel\", id: \"{item_id}-btn2\", label: \"Toggle2\")\n  }\n}",
        // Space-separated aria_labelledby, component *_id props, id_prefix, tabindex 0 & -1, valid interactive roles
        "view Modal(dialog_id: Str) { @dom Dialog(id: dialog_id, label: \"M\", role: Dialog) { Text(value: \"Body\") } }\nview Page() {\n  @dom Stack(role: Main, tabindex: \"0\") {\n    Nav(role: Navigation) { Link(href: \"/docs\", label: \"Docs\", role: Link) }\n    Heading(id: \"h-main\", label: \"Title\", level: 1)\n    Text(id: \"h-sub\", value: \"Sub\")\n    Textarea(aria_labelledby: \"h-main h-sub\", aria_describedby: \"h-sub\")\n    Button(data_hull_open_target: \"my-dlg\", label: \"Open\", tabindex: \"-1\")\n    Button(data_hull_close_target: \"my-dlg\", label: \"Close\", tabindex: 0)\n    Button(aria_controls: \"sec-1\", label: \"Tab\", role: Tab, tabindex: -1)\n    Stack(behavior: \"roving_focus selection\", label: \"Opts\", role: RadioGroup) { Button(aria_checked: \"true\", label: \"R\", role: Radio) }\n    Stack(id_prefix: \"sec\") { Text(value: \"S\") }\n    Modal(dialog_id: \"my-dlg\")\n  }\n}",
    };
    for (clean) |src| {
        var u = try syntax.parseUnit(gpa, src);
        defer u.deinit(gpa);
        var r = try root.verify(gpa, src, &u);
        defer r.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), r.diagnostics.items.len);
    }
}
