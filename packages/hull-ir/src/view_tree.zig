//! Flat indexed `ViewNode` arena lowering for `view` declarations.
//! Pure Layer 1 module: imports ONLY `std` and `slab_syntax`.

const std = @import("std");
const syntax = @import("hull_syntax");
const tu = @import("tok_util.zig");
const view_plan = @import("view_plan.zig");

const lexer = syntax.lexer;
const ast = syntax.ast;
const TokenList = lexer.TokenList;

pub const ViewNodeKind = enum(u8) {
    stack, grid, header, aside, section,
    text, heading, button, input, badge,
    dialog, popover, when, each_window, each_list,
    canvas, slot, textarea, label, checkbox,
    switch_el, slider, select_el, separator, progress,
    avatar, nav, table_el, custom_view,
};

pub const TextPart = struct { is_expr: bool, text: []const u8 };

pub const PropBinding = struct {
    name: []const u8,
    value_raw: []const u8,
    tok_start: u32,
    tok_end: u32,
    is_string_literal: bool = false,
    depends_mask: u32 = 0,
    depends_mask_hi: u32 = 0,
};

pub const ActionBinding = struct {
    prop_name: []const u8,
    action_name: []const u8,
    args_raw: []const u8,
};

pub const WindowConfig = struct {
    slots: u32 = 24,
    overscan: u32 = 4,
    row_height: u32 = 40,
    source_expr: []const u8 = "",
    item_var: []const u8 = "",
};

pub const ViewNode = struct {
    kind: ViewNodeKind,
    tag_name: []const u8,
    parent: ?u32 = null,
    first_child: ?u32 = null,
    next_sibling: ?u32 = null,
    child_count: u16 = 0,
    props_start: u32 = 0,
    props_len: u16 = 0,
    text_parts_start: u32 = 0,
    text_parts_len: u16 = 0,
    actions_start: u32 = 0,
    actions_len: u16 = 0,
    style_ref: []const u8 = "",
    class_ref: []const u8 = "",
    condition_raw: []const u8 = "",
    window: ?WindowConfig = null,
    depends_mask: u32 = 0,
    depends_mask_hi: u32 = 0,
    has_o1_selector: bool = false,
    selector_field: []const u8 = "",
    is_gpu_canvas: bool = false,
    gpu_canvas_id: ?u32 = null,
    body_start_tok: u32 = 0,
    body_end_tok: u32 = 0,
};

pub const ViewSpec = struct {
    name: []const u8,
    uses_theme: []const u8 = "",
    params: std.ArrayList(tu.ParamSpec) = .empty,
    root_node: ?u32 = null,
    node_start: u32 = 0,
    node_count: u32 = 0,
    body_start_tok: u32 = 0,
    end_tok: u32 = 0,
    is_dom: bool = false,

    pub fn deinit(self: *ViewSpec, gpa: std.mem.Allocator) void {
        self.params.deinit(gpa);
    }
};

pub const LocalBinding = struct {
    parent_node: ?u32 = null,
    name: []const u8,
    col_name: []const u8 = "",
    true_label: []const u8 = "",
    false_label: []const u8 = "",
};

pub const ViewTree = struct {
    views: std.ArrayList(ViewSpec) = .empty,
    nodes: std.ArrayList(ViewNode) = .empty,
    props: std.ArrayList(PropBinding) = .empty,
    text_parts: std.ArrayList(TextPart) = .empty,
    actions: std.ArrayList(ActionBinding) = .empty,
    locals: std.ArrayList(LocalBinding) = .empty,

    pub fn deinit(self: *ViewTree, gpa: std.mem.Allocator) void {
        for (self.views.items) |*v| v.deinit(gpa);
        self.views.deinit(gpa);
        self.nodes.deinit(gpa);
        self.props.deinit(gpa);
        self.text_parts.deinit(gpa);
        self.actions.deinit(gpa);
        self.locals.deinit(gpa);
    }

    pub fn nodeProps(self: *const ViewTree, node: *const ViewNode) []const PropBinding {
        return self.props.items[node.props_start .. node.props_start + node.props_len];
    }
    pub fn nodePropsMut(self: *ViewTree, node: *const ViewNode) []PropBinding {
        return self.props.items[node.props_start .. node.props_start + node.props_len];
    }
    pub fn nodeTextParts(self: *const ViewTree, node: *const ViewNode) []const TextPart {
        return self.text_parts.items[node.text_parts_start .. node.text_parts_start + node.text_parts_len];
    }
    pub fn nodeActions(self: *const ViewTree, node: *const ViewNode) []const ActionBinding {
        return self.actions.items[node.actions_start .. node.actions_start + node.actions_len];
    }
};

pub fn lowerViews(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, out: *ViewTree) !void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const decls = &unit.parse.decls;
    const kinds = decls.items(.kind);
    const name_ids = decls.items(.name_id);
    const start_toks = decls.items(.start_tok);
    const body_starts = decls.items(.body_start_tok);
    const end_toks = decls.items(.end_tok);

    for (kinds, 0..) |k, di| {
        if (k != .view) continue;
        var spec: ViewSpec = .{
            .name = unit.pool.slice(name_ids[di]),
            .node_start = @intCast(out.nodes.items.len),
            .body_start_tok = body_starts[di],
            .end_tok = end_toks[di],
        };
        errdefer spec.deinit(gpa);

        var hi: usize = start_toks[di];
        while (hi < body_starts[di]) : (hi += 1) {
            if (tags[hi] == .l_paren) {
                const rp = tu.findMatchingParen(tags, hi, body_starts[di]) orelse body_starts[di];
                try tu.parseParams(gpa, source, tokens, hi + 1, rp, &spec.params);
                hi = rp;
            } else if (tags[hi] == .kw_uses) {
                const ti = tu.skipComments(tags, hi + 1, body_starts[di]);
                if (ti < body_starts[di] and tags[ti] == .ident) spec.uses_theme = lexer.sliceOf(source, tokens, ti);
            }
        }

        const b_start: usize = body_starts[di] + 1;
        const b_end: usize = end_toks[di] -| 1;
        for (b_start..b_end) |ci| {
            if (tags[ci] == .annotation and std.mem.eql(u8, lexer.sliceOf(source, tokens, ci), "@dom")) {
                spec.is_dom = true;
                break;
            }
        }

        try lowerBlockChildren(gpa, source, unit, b_start, b_end, null, out);
        spec.node_count = @as(u32, @intCast(out.nodes.items.len)) - spec.node_start;
        if (spec.node_count > 0) spec.root_node = spec.node_start;
        try out.views.append(gpa, spec);
    }
}

fn lowerBlockChildren(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, start: usize, end: usize, parent: ?u32, out: *ViewTree) std.mem.Allocator.Error!void {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    var i = start;
    var pending_gpu = false;
    while (i < end) {
        const tag = tags[i];
        if (tag == .comment) { i += 1; continue; }
        if (tag == .annotation) {
            const ann = lexer.sliceOf(source, tokens, i);
            if (std.mem.eql(u8, ann, "@canvas")) pending_gpu = true else if (std.mem.eql(u8, ann, "@dom")) pending_gpu = false;
            i += 1;
            continue;
        }
        const was_gpu = pending_gpu;
        pending_gpu = false;
        if (tag == .kw_let) { i = try view_plan.lowerLetBinding(gpa, source, tokens, i + 1, end, parent, out); continue; }
        if (tag == .kw_when or tag == .kw_if) { i = try lowerWhenNode(gpa, source, unit, i, end, parent, out); continue; }
        if (tag == .kw_each) { i = try lowerEachNode(gpa, source, unit, i, end, parent, out); continue; }
        if (tag == .ident) {
            const word = lexer.sliceOf(source, tokens, i);
            if (word.len > 0 and word[0] >= 'A' and word[0] <= 'Z') {
                i = try lowerElementNode(gpa, source, unit, i, word, was_gpu and isGpuCanvasTag(word), end, parent, out);
                continue;
            }
        }
        i += 1;
    }
}

fn lowerWhenNode(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, start: usize, end: usize, parent: ?u32, out: *ViewTree) std.mem.Allocator.Error!usize {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const cond_start = tu.skipComments(tags, start + 1, end);
    var brace_i = cond_start;
    var pdepth: usize = 0;
    while (brace_i < end) : (brace_i += 1) {
        if (tags[brace_i] == .l_paren) pdepth += 1 else if (tags[brace_i] == .r_paren and pdepth > 0) pdepth -= 1 else if (tags[brace_i] == .l_brace and pdepth == 0) break;
    }
    const node_idx = try appendNode(gpa, out, parent, .{
        .kind = .when,
        .tag_name = lexer.sliceOf(source, tokens, start),
        .condition_raw = tu.sliceRange(source, tokens, cond_start, brace_i),
    });
    if (brace_i < end and tags[brace_i] == .l_brace) {
        const rb = tu.findMatchingBrace(tags, brace_i, end) orelse end;
        try lowerBlockChildren(gpa, source, unit, brace_i + 1, rb, node_idx, out);
        return rb + 1;
    }
    return brace_i + 1;
}

fn lowerEachNode(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, start: usize, end: usize, parent: ?u32, out: *ViewTree) std.mem.Allocator.Error!usize {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    var i = tu.skipComments(tags, start + 1, end);
    var cfg: WindowConfig = .{};
    if (i < end and tu.isWordTag(tags[i])) {
        cfg.item_var = lexer.sliceOf(source, tokens, i);
        i = tu.skipComments(tags, i + 1, end);
    }
    if (i < end and tags[i] == .kw_in) i = tu.skipComments(tags, i + 1, end);
    const src_start = i;
    var src_end = i;
    var has_window = false;
    var brace_i = i;
    var pdepth: usize = 0;
    while (brace_i < end) : (brace_i += 1) {
        if (tags[brace_i] == .l_paren) pdepth += 1 else if (tags[brace_i] == .r_paren and pdepth > 0) pdepth -= 1 else if (tags[brace_i] == .annotation and pdepth == 0) {
            if (src_end == src_start) src_end = brace_i;
            if (std.mem.eql(u8, lexer.sliceOf(source, tokens, brace_i), "@window")) {
                has_window = true;
                const lp = tu.skipComments(tags, brace_i + 1, end);
                if (lp < end and tags[lp] == .l_paren) {
                    const rp = tu.findMatchingParen(tags, lp, end) orelse end;
                    parseWindowArgs(source, tokens, lp + 1, rp, &cfg);
                    brace_i = rp;
                }
            }
        } else if (tags[brace_i] == .l_brace and pdepth == 0) {
            if (src_end == src_start) src_end = brace_i;
            break;
        }
    }
    cfg.source_expr = tu.sliceRange(source, tokens, src_start, src_end);
    const has_body = brace_i < end and tags[brace_i] == .l_brace;
    const rb = if (has_body) (tu.findMatchingBrace(tags, brace_i, end) orelse end) else brace_i;
    const node_idx = try appendNode(gpa, out, parent, .{
        .kind = if (has_window) .each_window else .each_list,
        .tag_name = "each",
        .window = cfg,
        .body_start_tok = if (has_body) @intCast(brace_i + 1) else 0,
        .body_end_tok = if (has_body) @intCast(rb) else 0,
    });
    if (has_body) {
        try lowerBlockChildren(gpa, source, unit, brace_i + 1, rb, node_idx, out);
        return rb + 1;
    }
    return brace_i + 1;
}

fn lowerElementNode(gpa: std.mem.Allocator, source: []const u8, unit: *const syntax.ParsedUnit, elem_i: usize, tag_name: []const u8, is_gpu_canvas: bool, end: usize, parent: ?u32, out: *ViewTree) std.mem.Allocator.Error!usize {
    const tokens = &unit.tokens;
    const tags = tokens.items(.tag);
    const kind: ViewNodeKind = if (is_gpu_canvas) .canvas else mapElementKind(tag_name) orelse if (isDeclaredView(unit, tag_name)) .custom_view else .section;
    var node: ViewNode = .{ .kind = kind, .tag_name = tag_name, .is_gpu_canvas = is_gpu_canvas };
    var cur = tu.skipComments(tags, elem_i + 1, end);
    const props_start: u32 = @intCast(out.props.items.len);
    const parts_start: u32 = @intCast(out.text_parts.items.len);
    const acts_start: u32 = @intCast(out.actions.items.len);

    if (cur < end and tags[cur] == .l_paren) {
        const rp = tu.findMatchingParen(tags, cur, end) orelse end;
        try parseElementProps(gpa, source, tokens, cur + 1, rp, &node, out);
        cur = tu.skipComments(tags, rp + 1, end);
    }
    node.props_start = props_start;
    node.props_len = @intCast(out.props.items.len - props_start);
    node.text_parts_start = parts_start;
    node.text_parts_len = @intCast(out.text_parts.items.len - parts_start);
    node.actions_start = acts_start;
    node.actions_len = @intCast(out.actions.items.len - acts_start);

    if (cur < end and tags[cur] == .l_brace) {
        const rb = tu.findMatchingBrace(tags, cur, end) orelse end;
        node.body_start_tok = @intCast(cur + 1);
        node.body_end_tok = @intCast(rb);
        const node_idx = try appendNode(gpa, out, parent, node);
        if (!is_gpu_canvas) try lowerBlockChildren(gpa, source, unit, cur + 1, rb, node_idx, out);
        return rb + 1;
    }
    _ = try appendNode(gpa, out, parent, node);
    return cur;
}

fn parseElementProps(gpa: std.mem.Allocator, source: []const u8, tokens: *const TokenList, start: usize, end: usize, node: *ViewNode, out: *ViewTree) std.mem.Allocator.Error!void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) {
        if (tags[i] == .comment or tags[i] == .comma) {
            i += 1;
            continue;
        }
        if (tu.isWordTag(tags[i])) {
            const c = tu.skipComments(tags, i + 1, end);
            if (c < end and tags[c] == .colon) {
                const pname = lexer.sliceOf(source, tokens, i);
                const vs = tu.skipComments(tags, c + 1, end);
                const ve = tu.findPropValueEnd(tags, vs, end);
                const raw = tu.sliceRange(source, tokens, vs, ve);
                const is_str = vs < ve and tags[vs] == .string and ve == vs + 1;

                try out.props.append(gpa, .{ .name = pname, .value_raw = raw, .tok_start = @intCast(vs), .tok_end = @intCast(ve), .is_string_literal = is_str });
                if (std.mem.eql(u8, pname, "style")) node.style_ref = raw else if (std.mem.eql(u8, pname, "class")) node.class_ref = raw;

                if (isActionProp(pname) and vs < ve and tags[vs] == .ident) {
                    var args_raw: []const u8 = "";
                    const lp = tu.skipComments(tags, vs + 1, ve);
                    if (lp < ve and tags[lp] == .l_paren) {
                        const rp = tu.findMatchingParen(tags, lp, ve) orelse ve;
                        args_raw = tu.sliceRange(source, tokens, lp + 1, rp);
                    }
                    try out.actions.append(gpa, .{ .prop_name = pname, .action_name = lexer.sliceOf(source, tokens, vs), .args_raw = args_raw });
                }
                if (is_str and isTextTemplateProp(pname)) try parseTextTemplate(gpa, tu.unquote(raw), &out.text_parts);
                i = if (ve < end and tags[ve] == .comma) ve + 1 else ve;
                continue;
            }
        }
        i += 1;
    }
}

pub fn parseTextTemplate(gpa: std.mem.Allocator, content: []const u8, out: *std.ArrayList(TextPart)) std.mem.Allocator.Error!void {
    var cursor: usize = 0;
    var i: usize = 0;
    while (i < content.len) {
        if (content[i] == '{') {
            if (std.mem.indexOfScalarPos(u8, content, i + 1, '}')) |close| {
                if (i > cursor) try out.append(gpa, .{ .is_expr = false, .text = content[cursor..i] });
                const expr = std.mem.trim(u8, content[i + 1 .. close], " \t");
                if (expr.len > 0) try out.append(gpa, .{ .is_expr = true, .text = expr });
                cursor = close + 1;
                i = cursor;
                continue;
            }
        }
        i += 1;
    }
    if (cursor < content.len or content.len == 0) try out.append(gpa, .{ .is_expr = false, .text = content[cursor..] });
}

fn parseWindowArgs(source: []const u8, tokens: *const TokenList, start: usize, end: usize, cfg: *WindowConfig) void {
    const tags = tokens.items(.tag);
    var i = start;
    while (i < end) : (i += 1) {
        if (tags[i] != .ident) continue;
        const k = lexer.sliceOf(source, tokens, i);
        const c = tu.skipComments(tags, i + 1, end);
        if (c >= end or tags[c] != .colon) continue;
        const v = tu.skipComments(tags, c + 1, end);
        if (v >= end or tags[v] != .number) continue;
        const n = ast.parseUnsignedStripUnderscore(lexer.sliceOf(source, tokens, v)) orelse continue;
        if (std.mem.eql(u8, k, "slots")) cfg.slots = n else if (std.mem.eql(u8, k, "overscan")) cfg.overscan = n else if (std.mem.eql(u8, k, "row_height")) cfg.row_height = n;
        i = v;
    }
}

fn appendNode(gpa: std.mem.Allocator, out: *ViewTree, parent_opt: ?u32, node: ViewNode) std.mem.Allocator.Error!u32 {
    const idx: u32 = @intCast(out.nodes.items.len);
    var n = node;
    n.parent = parent_opt;
    try out.nodes.append(gpa, n);
    if (parent_opt) |pidx| {
        const p = &out.nodes.items[pidx];
        p.child_count +|= 1;
        if (p.first_child == null) p.first_child = idx else {
            var cur = p.first_child.?;
            while (out.nodes.items[cur].next_sibling) |nxt| cur = nxt;
            out.nodes.items[cur].next_sibling = idx;
        }
    }
    return idx;
}

fn mapElementKind(name: []const u8) ?ViewNodeKind {
    const map = .{
        .{ "Stack", ViewNodeKind.stack },       .{ "Grid", ViewNodeKind.grid },         .{ "Header", ViewNodeKind.header },
        .{ "Aside", ViewNodeKind.aside },       .{ "Section", ViewNodeKind.section },   .{ "Text", ViewNodeKind.text },
        .{ "Heading", ViewNodeKind.heading },   .{ "Button", ViewNodeKind.button },     .{ "Input", ViewNodeKind.input },
        .{ "TextInput", ViewNodeKind.input },   .{ "Badge", ViewNodeKind.badge },       .{ "Dialog", ViewNodeKind.dialog },
        .{ "Popover", ViewNodeKind.popover },   .{ "Canvas", ViewNodeKind.canvas },     .{ "Slot", ViewNodeKind.slot },
        .{ "Textarea", ViewNodeKind.textarea }, .{ "TextArea", ViewNodeKind.textarea }, .{ "Label", ViewNodeKind.label },
        .{ "Checkbox", ViewNodeKind.checkbox }, .{ "CheckBox", ViewNodeKind.checkbox }, .{ "Switch", ViewNodeKind.switch_el },
        .{ "Slider", ViewNodeKind.slider },     .{ "Select", ViewNodeKind.select_el },  .{ "Separator", ViewNodeKind.separator },
        .{ "Divider", ViewNodeKind.separator }, .{ "Progress", ViewNodeKind.progress }, .{ "Avatar", ViewNodeKind.avatar },
        .{ "Nav", ViewNodeKind.nav },           .{ "Table", ViewNodeKind.table_el },
    };
    inline for (map) |e| if (std.mem.eql(u8, name, e[0])) return e[1];
    return null;
}

pub fn isGpuCanvasTag(name: []const u8) bool {
    return std.mem.eql(u8, name, "Canvas") or std.mem.eql(u8, name, "Chart");
}

fn isDeclaredView(unit: *const syntax.ParsedUnit, name: []const u8) bool {
    const decls = &unit.parse.decls;
    for (decls.items(.kind), decls.items(.name_id)) |k, nid| {
        if (k == .view and std.mem.eql(u8, unit.pool.slice(nid), name)) return true;
    }
    return false;
}

fn isActionProp(name: []const u8) bool {
    return std.mem.eql(u8, name, "action") or std.mem.eql(u8, name, "on_click") or
        std.mem.eql(u8, name, "on_close") or std.mem.eql(u8, name, "on_change") or
        std.mem.eql(u8, name, "on_input") or std.mem.eql(u8, name, "on_submit") or
        std.mem.eql(u8, name, "on_keydown") or std.mem.eql(u8, name, "on_focus") or
        std.mem.eql(u8, name, "on_blur");
}

fn isTextTemplateProp(name: []const u8) bool {
    return std.mem.eql(u8, name, "label") or std.mem.eql(u8, name, "value") or std.mem.eql(u8, name, "text") or std.mem.eql(u8, name, "title");
}
