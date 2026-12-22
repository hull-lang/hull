//! Ultra-fast zero-browser flat-arena `HeadlessDom` instantiated directly from `slab_ir.IrModule`.
//! Expands inline composable `view` + `Slot()`, `when` conditionals, `@window` virtualized pools,
//! `@canvas Canvas` placeholders, semantic ARIA roles, behaviors, motion tags, and theme styles.

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const style_resolve = @import("style_resolve.zig");
const dom_props = @import("dom_props.zig");
const interact = @import("interact.zig");

const ViewNodeKind = ir_mod.view_tree.ViewNodeKind;
const ViewSpec = ir_mod.view_tree.ViewSpec;

pub const BoxStyle = style_resolve.BoxStyle;
pub const Key = interact.Key;

pub const Rect = struct { x: f32 = 0, y: f32 = 0, w: f32 = 0, h: f32 = 0 };
pub const Viewport = struct { w: f32 = 1280, h: f32 = 800 };

pub const BuildOptions = struct {
    viewport: Viewport = .{},
    is_dark: bool = false,
    window_sample_rows: u32 = 3,
};

pub const BehaviorFlags = packed struct(u16) {
    roving_focus: bool = false,
    focus_trap: bool = false,
    dismiss_layer: bool = false,
    popup_anchor: bool = false,
    selection: bool = false,
    disclosure: bool = false,
    slider: bool = false,
    command: bool = false,
    _pad: u8 = 0,
};

pub const HeadlessNode = struct {
    id: u32,
    parent: ?u32 = null,
    first_child: ?u32 = null,
    next_sibling: ?u32 = null,
    child_count: u16 = 0,
    kind: ViewNodeKind,
    tag_name: []const u8,
    dom_id: []const u8 = "",
    role: []const u8 = "",
    name: []const u8 = "",
    value_text: []const u8 = "",
    behavior_raw: []const u8 = "",
    behaviors: BehaviorFlags = .{},
    motion_raw: []const u8 = "",
    aria_controls: []const u8 = "",
    aria_labelledby: []const u8 = "",
    aria_describedby: []const u8 = "",
    aria_live: []const u8 = "",
    aria_haspopup: []const u8 = "",
    aria_current: []const u8 = "",
    open_target: []const u8 = "",
    close_target: []const u8 = "",
    tab_group: []const u8 = "",
    tab_panel: []const u8 = "",
    accordion_mode: []const u8 = "",
    modal_kind: []const u8 = "",
    data_ui: []const u8 = "",
    orientation: []const u8 = "",
    tabindex: ?i8 = null,
    focusable: bool = false,
    disabled: bool = false,
    aria_hidden: bool = false,
    aria_modal: ?bool = null,
    hidden: bool = false,
    open: bool = false,
    expanded: ?bool = null,
    selected: ?bool = null,
    checked: ?bool = null,
    pressed: ?bool = null,
    val_min: f32 = 0,
    val_max: f32 = 100,
    val_step: f32 = 1,
    val_now: f32 = 0,
    is_gpu_canvas: bool = false,
    has_slab_send: bool = false,
    has_dynamic_text: bool = false,
    gpu_canvas_id: ?u32 = null,
    window_slots: u32 = 0,
    window_row_height: u32 = 0,
    style: BoxStyle = .{},
    rect: Rect = .{},
};

pub const HeadlessDom = struct {
    arena: std.heap.ArenaAllocator,
    nodes: std.ArrayList(HeadlessNode) = .empty,
    root_nodes: std.ArrayList(u32) = .empty,
    focused_node: ?u32 = null,
    layer_stack: std.ArrayList(u32) = .empty,
    prev_focus: std.ArrayList(?u32) = .empty,
    viewport: Viewport = .{},
    is_dark: bool = false,
    active_theme: []const u8 = "",
    canvas_bg_hex: []const u8 = "",
    canvas_fg_hex: []const u8 = "",
    canvas_border_hex: []const u8 = "",
    canvas_primary_hex: []const u8 = "",
    canvas_ring_hex: []const u8 = "",

    pub fn deinit(self: *HeadlessDom, gpa: std.mem.Allocator) void {
        self.nodes.deinit(gpa);
        self.root_nodes.deinit(gpa);
        self.layer_stack.deinit(gpa);
        self.prev_focus.deinit(gpa);
        self.arena.deinit();
    }

    pub fn build(
        gpa: std.mem.Allocator,
        source: []const u8,
        unit: *const syntax.ParsedUnit,
        ir: *const ir_mod.IrModule,
        opts: BuildOptions,
    ) !HeadlessDom {
        var styles = try style_resolve.StyleTable.extract(gpa, source, unit, &ir.themes, opts.is_dark);
        defer styles.deinit(gpa);
        return buildWithStyles(gpa, ir, &styles, opts);
    }

    pub fn buildWithStyles(
        gpa: std.mem.Allocator,
        ir: *const ir_mod.IrModule,
        styles: *const style_resolve.StyleTable,
        opts: BuildOptions,
    ) !HeadlessDom {
        var dom: HeadlessDom = .{
            .arena = std.heap.ArenaAllocator.init(gpa),
            .viewport = opts.viewport,
            .is_dark = opts.is_dark,
        };
        errdefer dom.deinit(gpa);

        var ctx: Builder = .{ .gpa = gpa, .dom = &dom, .ir = ir, .styles = styles, .opts = opts };
        try ctx.selectAndBuildRoots();
        ctx.resolveAriaLabelledBy();
        ctx.resolveThemePalette();
        try ctx.initOpenLayers();
        return dom;
    }

    pub fn findById(self: *const HeadlessDom, dom_id: []const u8) ?u32 {
        if (dom_id.len == 0) return null;
        for (self.nodes.items) |*n| if (std.mem.eql(u8, n.dom_id, dom_id)) return n.id;
        return null;
    }

    pub fn findByRole(self: *const HeadlessDom, role: []const u8) ?u32 {
        for (self.nodes.items) |*n| if (std.ascii.eqlIgnoreCase(n.role, role)) return n.id;
        return null;
    }

    pub fn findByLabel(self: *const HeadlessDom, label: []const u8) ?u32 {
        for (self.nodes.items) |*n| if (std.mem.eql(u8, n.name, label)) return n.id;
        return null;
    }

    pub fn isNodeVisible(self: *const HeadlessDom, node_id: u32) bool {
        var cur: ?u32 = node_id;
        while (cur) |cid| {
            if (self.nodes.items[cid].hidden) return false;
            cur = self.nodes.items[cid].parent;
        }
        return true;
    }

    pub fn isAriaHidden(self: *const HeadlessDom, node_id: u32) bool {
        var cur: ?u32 = node_id;
        while (cur) |cid| {
            if (self.nodes.items[cid].aria_hidden) return true;
            cur = self.nodes.items[cid].parent;
        }
        return false;
    }

    pub fn isDescendant(self: *const HeadlessDom, ancestor_id: u32, node_id: u32) bool {
        var cur: ?u32 = node_id;
        while (cur) |cid| {
            if (cid == ancestor_id) return true;
            cur = self.nodes.items[cid].parent;
        }
        return false;
    }

    pub fn focus(self: *HeadlessDom, node_id: u32) bool {
        return interact.focus(self, node_id);
    }
    pub fn click(self: *HeadlessDom, gpa: std.mem.Allocator, node_id: u32) !void {
        try interact.click(self, gpa, node_id);
    }
    pub fn keydown(self: *HeadlessDom, gpa: std.mem.Allocator, key: Key) !void {
        try interact.keydown(self, gpa, key);
    }
    pub fn openLayer(self: *HeadlessDom, gpa: std.mem.Allocator, layer_id: u32, trigger: ?u32) !void {
        try interact.openLayer(self, gpa, layer_id, trigger);
    }
    pub fn closeLayer(self: *HeadlessDom, layer_id: u32) void {
        interact.closeLayer(self, layer_id);
    }
};

const MAX_COMPOSE_DEPTH: usize = 16;

const Builder = struct {
    gpa: std.mem.Allocator,
    dom: *HeadlessDom,
    ir: *const ir_mod.IrModule,
    styles: *const style_resolve.StyleTable,
    opts: BuildOptions,

    fn selectAndBuildRoots(self: *Builder) !void {
        const views = self.ir.views.views.items;
        if (views.len == 0) return;

        var built_any = false;
        if (self.ir.routes.items.len > 0) {
            if (self.findView(self.ir.routes.items[0].view_name)) |v| {
                self.dom.active_theme = v.uses_theme;
                try self.instantiateViewRoot(v, null, null, 0);
                built_any = true;
            }
        }
        if (!built_any) {
            for (views) |*v| {
                if (!v.is_dom) continue;
                if (self.dom.active_theme.len == 0) self.dom.active_theme = v.uses_theme;
                try self.instantiateViewRoot(v, null, null, 0);
                built_any = true;
            }
        }
        if (!built_any) {
            const v = &views[views.len - 1];
            self.dom.active_theme = v.uses_theme;
            try self.instantiateViewRoot(v, null, null, 0);
        }
    }

    fn resolveThemePalette(self: *Builder) void {
        const th = self.dom.active_theme;
        const d = self.dom.is_dark;
        if (self.ir.themes.resolveRef("bg", th, d)) |t| self.dom.canvas_bg_hex = t.raw;
        if (self.ir.themes.resolveRef("fg", th, d)) |t| self.dom.canvas_fg_hex = t.raw;
        if (self.ir.themes.resolveRef("border", th, d)) |t| self.dom.canvas_border_hex = t.raw;
        if (self.ir.themes.resolveRef("primary", th, d)) |t| self.dom.canvas_primary_hex = t.raw;
        if (self.ir.themes.resolveRef("ring", th, d)) |t| self.dom.canvas_ring_hex = t.raw;
        if (self.dom.canvas_primary_hex.len == 0) {
            if (self.ir.themes.resolveRef("accent", th, d)) |t| self.dom.canvas_primary_hex = t.raw;
        }
    }

    fn resolveAriaLabelledBy(self: *Builder) void {
        for (self.dom.nodes.items) |*n| {
            if (n.name.len > 0 or n.aria_labelledby.len == 0) continue;
            var it = std.mem.tokenizeAny(u8, n.aria_labelledby, " \t");
            while (it.next()) |ref_id| {
                if (self.dom.findById(ref_id)) |tid| {
                    const tn = &self.dom.nodes.items[tid];
                    const lbl = if (tn.name.len > 0) tn.name else tn.value_text;
                    if (lbl.len > 0) {
                        n.name = lbl;
                        break;
                    }
                }
            }
        }
    }

    fn initOpenLayers(self: *Builder) !void {
        for (self.dom.nodes.items) |*n| {
            if ((n.behaviors.dismiss_layer or n.behaviors.focus_trap or n.kind == .dialog or n.kind == .popover) and n.open and self.dom.isNodeVisible(n.id)) {
                try self.dom.layer_stack.append(self.gpa, n.id);
                try self.dom.prev_focus.append(self.gpa, null);
            }
        }
    }

    fn findView(self: *const Builder, name: []const u8) ?*const ViewSpec {
        for (self.ir.views.views.items) |*v| if (std.mem.eql(u8, v.name, name)) return v;
        return null;
    }

    fn instantiateViewRoot(self: *Builder, v: *const ViewSpec, parent: ?u32, frame: ?*const dom_props.Frame, depth: usize) std.mem.Allocator.Error!void {
        if (v.node_count == 0 or depth >= MAX_COMPOSE_DEPTH) return;
        const v_end = v.node_start + v.node_count;
        var ni = v.node_start;
        while (ni < v_end) : (ni += 1) {
            if (self.ir.views.nodes.items[ni].parent == null) {
                try self.instantiateNode(ni, parent, frame, v.uses_theme, depth);
            }
        }
    }

    fn instantiateNode(
        self: *Builder,
        vnode_idx: u32,
        parent: ?u32,
        frame: ?*const dom_props.Frame,
        theme_name: []const u8,
        depth: usize,
    ) std.mem.Allocator.Error!void {
        if (depth >= MAX_COMPOSE_DEPTH) return;
        const vn = &self.ir.views.nodes.items[vnode_idx];
        const aa = self.dom.arena.allocator();

        if (vn.kind == .slot) {
            if (frame) |fr| if (fr.slot_owner_view_node) |owner_idx| {
                var ch = self.ir.views.nodes.items[owner_idx].first_child;
                while (ch) |cid| : (ch = self.ir.views.nodes.items[cid].next_sibling) {
                    const ptheme = if (fr.slot_parent_frame) |pf| pf.theme_name else self.dom.active_theme;
                    try self.instantiateNode(cid, parent, fr.slot_parent_frame, ptheme, depth + 1);
                }
            };
            return;
        }

        if (vn.kind == .custom_view) {
            if (self.findView(vn.tag_name)) |target| {
                const props = self.ir.views.nodeProps(vn);
                const binds = try aa.alloc(dom_props.ParamVal, props.len);
                for (props, 0..) |p, pi| {
                    const resolved = try dom_props.resolveExpr(aa, p.value_raw, frame);
                    binds[pi] = .{ .name = p.name, .val = resolved.val, .is_dynamic = resolved.is_dynamic };
                }
                const child_frame: dom_props.Frame = .{
                    .bindings = binds,
                    .slot_owner_view_node = vnode_idx,
                    .slot_parent_frame = frame,
                    .theme_name = if (target.uses_theme.len > 0) target.uses_theme else theme_name,
                    .parent = frame,
                };
                try self.instantiateViewRoot(target, parent, &child_frame, depth + 1);
                return;
            }
        }

        if (vn.kind == .when) {
            if (std.mem.eql(u8, std.mem.trim(u8, vn.condition_raw, " \t"), "false")) return;
            var ch = vn.first_child;
            while (ch) |cid| : (ch = self.ir.views.nodes.items[cid].next_sibling) {
                try self.instantiateNode(cid, parent, frame, theme_name, depth + 1);
            }
            return;
        }

        if (vn.kind == .each_window or vn.kind == .each_list) {
            const win = vn.window orelse ir_mod.view_tree.WindowConfig{};
            const pool_id = try self.appendNode(parent, .{
                .id = 0,
                .kind = vn.kind,
                .tag_name = if (vn.kind == .each_window) "WindowPool" else "List",
                .role = "list",
                .window_slots = win.slots,
                .window_row_height = win.row_height,
                .style = .{ .dir = .col, .has_dir = true, .gap = 4 },
            });
            const sample_n = @min(if (win.slots > 0) win.slots else 3, self.opts.window_sample_rows);
            for (0..sample_n) |_| {
                var ch = vn.first_child;
                while (ch) |cid| : (ch = self.ir.views.nodes.items[cid].next_sibling) {
                    try self.instantiateNode(cid, pool_id, frame, theme_name, depth + 1);
                }
            }
            return;
        }

        var hnode: HeadlessNode = .{
            .id = 0,
            .kind = vn.kind,
            .tag_name = vn.tag_name,
            .role = dom_props.defaultRoleForNode(vn.kind, vn.tag_name),
            .is_gpu_canvas = vn.is_gpu_canvas,
            .gpu_canvas_id = vn.gpu_canvas_id,
        };
        if (vn.kind == .grid) hnode.style.is_grid = true;

        var has_open = false;
        var data_state: []const u8 = "";
        for (self.ir.views.nodeProps(vn)) |p| {
            const resolved = try dom_props.resolveExpr(aa, p.value_raw, frame);
            dom_props.applyProp(self.styles, &self.ir.themes, self.opts.is_dark, p.name, resolved.val, resolved.is_dynamic, theme_name, &hnode, &has_open, &data_state);
        }

        if (vn.kind == .dialog or vn.kind == .popover) {
            if (std.mem.eql(u8, data_state, "closed") or (!std.mem.eql(u8, data_state, "open") and (!has_open or !hnode.open))) {
                hnode.open = false;
                hnode.hidden = true;
            } else {
                hnode.open = true;
                hnode.hidden = false;
            }
        }
        dom_props.finalizeInteractiveDefaults(&hnode);

        const nid = try self.appendNode(parent, hnode);
        if (!vn.is_gpu_canvas) {
            var ch = vn.first_child;
            while (ch) |cid| : (ch = self.ir.views.nodes.items[cid].next_sibling) {
                try self.instantiateNode(cid, nid, frame, theme_name, depth + 1);
            }
        }
    }

    fn appendNode(self: *Builder, parent_opt: ?u32, node_in: HeadlessNode) std.mem.Allocator.Error!u32 {
        const idx: u32 = @intCast(self.dom.nodes.items.len);
        var n = node_in;
        n.id = idx;
        n.parent = parent_opt;
        try self.dom.nodes.append(self.gpa, n);
        if (parent_opt) |pidx| {
            const p = &self.dom.nodes.items[pidx];
            p.child_count +|= 1;
            if (p.first_child == null) {
                p.first_child = idx;
            } else {
                var cur = p.first_child.?;
                while (self.dom.nodes.items[cur].next_sibling) |nxt| cur = nxt;
                self.dom.nodes.items[cur].next_sibling = idx;
            }
        } else {
            try self.dom.root_nodes.append(self.gpa, idx);
        }
        return idx;
    }
};
