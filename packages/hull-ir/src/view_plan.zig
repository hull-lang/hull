//! Canonical ordered view emission plan shared by `gpu_scene.zig` and `hull-emit-web`.
//! Guarantees 1-for-1 `data-hull-gpu="0..N"` <-> `SCENES[0..N]` ordering across
//! standalone views, composed helpers, single `Outlet` shells, multiple `layout:` shells,
//! and mixed layout + bare routes.
//! Pure Layer 1 module: imports ONLY `std` and sibling IR modules.

const std = @import("std");
const syntax = @import("hull_syntax");
const tu = @import("tok_util.zig");
const view_tree = @import("view_tree.zig");
const route_graph = @import("route_graph.zig");

const lexer = syntax.lexer;
const TokenList = lexer.TokenList;

pub const MAX_COMPOSE_DEPTH: usize = 16;

pub const RootEntryKind = enum(u8) {
    standalone,
    bare_route,
    layout_shell,
};

pub const RootEntry = struct {
    kind: RootEntryKind,
    view_idx: usize,
    outlet_views: []usize = &.{},
};

pub const ViewPlan = struct {
    entries: []RootEntry,
    first_view_name: []const u8,
    first_layout_name: []const u8 = "",
    multi_route_views: bool = false,
    multi_shell: bool = false,

    pub fn deinit(self: *ViewPlan, gpa: std.mem.Allocator) void {
        for (self.entries) |e| {
            if (e.outlet_views.len > 0) gpa.free(e.outlet_views);
        }
        if (self.entries.len > 0) gpa.free(self.entries);
    }
};

const EntryBuilder = struct {
    kind: RootEntryKind,
    view_idx: usize,
    outlets: std.ArrayList(usize) = .empty,

    fn deinit(self: *EntryBuilder, gpa: std.mem.Allocator) void {
        self.outlets.deinit(gpa);
    }
};

pub fn plan(
    gpa: std.mem.Allocator,
    views: *const view_tree.ViewTree,
    routes: []const route_graph.RouteSpec,
) !ViewPlan {
    const vlist = views.views.items;
    if (vlist.len == 0) {
        return .{ .entries = &.{}, .first_view_name = "SlabApp" };
    }

    const called = try gpa.alloc(bool, vlist.len);
    defer gpa.free(called);
    @memset(called, false);

    const has_outlet = try gpa.alloc(bool, vlist.len);
    defer gpa.free(has_outlet);
    @memset(has_outlet, false);

    for (vlist, 0..) |*v, vi| {
        for (v.node_start .. v.node_start + v.node_count) |ni| {
            const n = &views.nodes.items[ni];
            if (std.mem.eql(u8, n.tag_name, "Outlet")) {
                has_outlet[vi] = true;
            }
            if (n.kind == .custom_view) {
                if (findViewIdx(vlist, n.tag_name)) |ci| {
                    if (ci != vi) called[ci] = true;
                }
            }
        }
    }

    // Propagate Outlet reachability through composed helper views
    var pass: usize = 0;
    var changed = true;
    while (changed and pass < MAX_COMPOSE_DEPTH) : (pass += 1) {
        changed = false;
        for (vlist, 0..) |*v, vi| {
            if (has_outlet[vi]) continue;
            for (v.node_start .. v.node_start + v.node_count) |ni| {
                const n = &views.nodes.items[ni];
                if (n.kind != .custom_view) continue;
                if (findViewIdx(vlist, n.tag_name)) |ci| {
                    if (ci != vi and has_outlet[ci]) {
                        has_outlet[vi] = true;
                        changed = true;
                        break;
                    }
                }
            }
        }
    }

    if (routes.len > 0) {
        if (try planRouted(gpa, vlist, routes, called, has_outlet)) |vp| return vp;
    }

    var list: std.ArrayList(RootEntry) = .empty;
    errdefer list.deinit(gpa);
    for (0..vlist.len) |vi| {
        if (!called[vi]) try list.append(gpa, .{ .kind = .standalone, .view_idx = vi });
    }
    if (list.items.len == 0) {
        try list.append(gpa, .{ .kind = .standalone, .view_idx = 0 });
    }
    const first_name = vlist[list.items[0].view_idx].name;
    return .{
        .entries = try list.toOwnedSlice(gpa),
        .first_view_name = first_name,
    };
}

fn planRouted(
    gpa: std.mem.Allocator,
    vlist: []const view_tree.ViewSpec,
    routes: []const route_graph.RouteSpec,
    called: []const bool,
    has_outlet: []const bool,
) !?ViewPlan {
    const is_route_view = try gpa.alloc(bool, vlist.len);
    defer gpa.free(is_route_view);
    @memset(is_route_view, false);

    var matched_any = false;
    var has_explicit_layout = false;
    var first_view_name: []const u8 = "";
    var first_layout_name: []const u8 = "";

    for (routes) |r| {
        const r_vi = findViewIdx(vlist, r.view_name) orelse continue;
        is_route_view[r_vi] = true;
        if (!matched_any) {
            matched_any = true;
            first_view_name = vlist[r_vi].name;
            if (r.layout_name.len > 0) {
                if (findViewIdx(vlist, r.layout_name)) |svi| {
                    if (has_outlet[svi]) first_layout_name = vlist[svi].name;
                }
            }
        }
        if (r.layout_name.len > 0) {
            if (findViewIdx(vlist, r.layout_name)) |svi| {
                if (has_outlet[svi]) has_explicit_layout = true;
            }
        }
    }
    if (!matched_any) return null;

    // 1. Explicit `layout:` on one or more routes: group routes per layout shell + bare routes
    if (has_explicit_layout) {
        var builders: std.ArrayList(EntryBuilder) = .empty;
        defer {
            for (builders.items) |*b| b.deinit(gpa);
            builders.deinit(gpa);
        }

        for (routes) |r| {
            const r_vi = findViewIdx(vlist, r.view_name) orelse continue;
            var attached_shell = false;
            if (r.layout_name.len > 0) {
                if (findViewIdx(vlist, r.layout_name)) |svi| {
                    if (has_outlet[svi]) {
                        attached_shell = true;
                        var found_bi: ?usize = null;
                        for (builders.items, 0..) |*b, bi| {
                            if (b.kind == .layout_shell and b.view_idx == svi) {
                                found_bi = bi;
                                break;
                            }
                        }
                        const bi = found_bi orelse blk: {
                            try builders.append(gpa, .{ .kind = .layout_shell, .view_idx = svi });
                            break :blk builders.items.len - 1;
                        };
                        if (r_vi != svi and std.mem.indexOfScalar(usize, builders.items[bi].outlets.items, r_vi) == null) {
                            try builders.items[bi].outlets.append(gpa, r_vi);
                        }
                    }
                }
            }
            if (!attached_shell) {
                var dup = false;
                for (builders.items) |*b| {
                    if (b.kind == .bare_route and b.view_idx == r_vi) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) try builders.append(gpa, .{ .kind = .bare_route, .view_idx = r_vi });
            }
        }

        const entries = try gpa.alloc(RootEntry, builders.items.len);
        errdefer {
            for (entries) |e| if (e.outlet_views.len > 0) gpa.free(e.outlet_views);
            gpa.free(entries);
        }
        for (entries) |*e| e.* = .{ .kind = .standalone, .view_idx = 0 };
        for (builders.items, 0..) |*b, bi| {
            entries[bi] = .{
                .kind = b.kind,
                .view_idx = b.view_idx,
                .outlet_views = try b.outlets.toOwnedSlice(gpa),
            };
        }
        return .{
            .entries = entries,
            .first_view_name = first_view_name,
            .first_layout_name = first_layout_name,
            .multi_route_views = false,
            .multi_shell = entries.len > 1,
        };
    }

    // 2. Implicit single Outlet shell (no explicit `layout:`, one unrouted Outlet shell view)
    var implicit_svi: ?usize = null;
    for (0..vlist.len) |vi| {
        if (!is_route_view[vi] and !called[vi] and has_outlet[vi]) {
            implicit_svi = vi;
            break;
        }
    }
    if (implicit_svi == null) {
        for (0..vlist.len) |vi| {
            if (!is_route_view[vi] and has_outlet[vi]) {
                implicit_svi = vi;
                break;
            }
        }
    }
    if (implicit_svi) |svi| {
        var outlets: std.ArrayList(usize) = .empty;
        errdefer outlets.deinit(gpa);
        for (routes) |r| {
            const r_vi = findViewIdx(vlist, r.view_name) orelse continue;
            if (r_vi == svi) continue;
            if (std.mem.indexOfScalar(usize, outlets.items, r_vi) == null) {
                try outlets.append(gpa, r_vi);
            }
        }
        if (outlets.items.len > 0) {
            const entries = try gpa.alloc(RootEntry, 1);
            errdefer gpa.free(entries);
            entries[0] = .{
                .kind = .layout_shell,
                .view_idx = svi,
                .outlet_views = try outlets.toOwnedSlice(gpa),
            };
            return .{
                .entries = entries,
                .first_view_name = vlist[entries[0].outlet_views[0]].name,
                .first_layout_name = vlist[svi].name,
                .multi_route_views = false,
                .multi_shell = false,
            };
        }
        outlets.deinit(gpa);
    }

    // 3. Plain routed views (no Outlet shell) in deterministic radix route order
    var list: std.ArrayList(RootEntry) = .empty;
    errdefer list.deinit(gpa);
    for (routes) |r| {
        const r_vi = findViewIdx(vlist, r.view_name) orelse continue;
        var dup = false;
        for (list.items) |e| if (e.view_idx == r_vi) {
            dup = true;
            break;
        };
        if (!dup) try list.append(gpa, .{ .kind = .bare_route, .view_idx = r_vi });
    }
    const multi = list.items.len > 1;
    if (!multi and list.items.len == 1) list.items[0].kind = .standalone;
    return .{
        .entries = try list.toOwnedSlice(gpa),
        .first_view_name = first_view_name,
        .multi_route_views = multi,
        .multi_shell = false,
    };
}

fn findViewIdx(vlist: []const view_tree.ViewSpec, name: []const u8) ?usize {
    for (vlist, 0..) |*v, vi| {
        if (std.mem.eql(u8, v.name, name)) return vi;
    }
    return null;
}

pub fn lowerLetBinding(
    gpa: std.mem.Allocator,
    source: []const u8,
    tokens: *const TokenList,
    start: usize,
    end: usize,
    parent: ?u32,
    out: *view_tree.ViewTree,
) std.mem.Allocator.Error!usize {
    const tags = tokens.items(.tag);
    const next_i = skipLetStatement(source, tokens, start, end);
    const ni = tu.skipComments(tags, start, next_i);
    if (ni >= next_i or !tu.isWordTag(tags[ni])) return next_i;
    const eq = tu.skipComments(tags, ni + 1, next_i);
    if (eq >= next_i or tags[eq] != .eq) return next_i;
    var lb: view_tree.LocalBinding = .{ .parent_node = parent, .name = lexer.sliceOf(source, tokens, ni) };
    const rhs = tu.skipComments(tags, eq + 1, next_i);
    if (rhs < next_i and tags[rhs] == .kw_match) {
        const cond_i = tu.skipComments(tags, rhs + 1, next_i);
        const cond_name = if (cond_i < next_i and tu.isWordTag(tags[cond_i])) lexer.sliceOf(source, tokens, cond_i) else "";
        for (out.locals.items) |prev| {
            if (prev.parent_node == parent and std.mem.eql(u8, prev.name, cond_name) and prev.col_name.len > 0) {
                lb.col_name = prev.col_name;
                break;
            }
        }
        var k = cond_i + 1;
        while (k < next_i) : (k += 1) {
            if (tags[k] != .kw_true and tags[k] != .kw_false) continue;
            const fa = tu.skipComments(tags, k + 1, next_i);
            if (fa >= next_i or tags[fa] != .fat_arrow) continue;
            const sv = tu.skipComments(tags, fa + 1, next_i);
            if (sv < next_i and tags[sv] == .string) {
                const txt = tu.unquote(lexer.sliceOf(source, tokens, sv));
                if (tags[k] == .kw_true) lb.true_label = txt else lb.false_label = txt;
                k = sv;
            }
        }
    } else if (rhs + 2 < next_i and tags[rhs] == .ident and tags[rhs + 1] == .dot and tu.isWordTag(tags[rhs + 2])) {
        lb.col_name = lexer.sliceOf(source, tokens, rhs + 2);
    }
    if (lb.col_name.len > 0 or lb.true_label.len > 0 or lb.false_label.len > 0) try out.locals.append(gpa, lb);
    return next_i;
}

fn skipLetStatement(source: []const u8, tokens: *const TokenList, start: usize, end: usize) usize {
    const tags = tokens.items(.tag);
    var i = start;
    var bdepth: usize = 0;
    var pdepth: usize = 0;
    while (i < end) : (i += 1) {
        if (tags[i] == .l_brace) {
            bdepth += 1;
        } else if (tags[i] == .r_brace and bdepth > 0) {
            bdepth -= 1;
            if (bdepth == 0 and pdepth == 0) return i + 1;
        } else if (tags[i] == .l_paren) {
            pdepth += 1;
        } else if (tags[i] == .r_paren and pdepth > 0) {
            pdepth -= 1;
        } else if (bdepth == 0 and pdepth == 0 and i > start and lexer.hasNewlineBetween(source, tokens, i - 1, i)) {
            return i;
        }
    }
    return end;
}

test "view_plan orders shell canvases before outlet canvases and groups multiple layouts + bare routes" {
    const gpa = std.testing.allocator;
    const ir = @import("root.zig");
    const src =
        \\hull Series[32, ring] { values: [32]f32 }
        \\view DocsShell(s: Series) {
        \\  @dom Stack(dir: Row) {
        \\    @canvas Canvas(label: "ShellMini", role: Img) { Path(data: s.values, reduce: minmax(16)) }
        \\    Outlet()
        \\  }
        \\}
        \\view AdminShell(s: Series) { @dom Stack(dir: Col) { Outlet() } }
        \\view Home(s: Series) {
        \\  @canvas Canvas(label: "HomePlot", role: Img) { Path(data: s.values, reduce: minmax(16)) }
        \\}
        \\view Admin(s: Series) {
        \\  @canvas Canvas(label: "AdminPlot", role: Img) { Path(data: s.values, reduce: minmax(16)) }
        \\}
        \\view Login(s: Series) { @dom Section { Text(value: "Sign in") } }
        \\route "/" { view: Home, layout: DocsShell }
        \\route "/admin" { view: Admin, layout: AdminShell }
        \\route "/login" { view: Login }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var mod = try ir.lower(gpa, src, &unit);
    defer mod.deinit(gpa);

    var vp = try plan(gpa, &mod.views, mod.routes.items);
    defer vp.deinit(gpa);
    try std.testing.expect(vp.multi_shell);
    try std.testing.expectEqual(@as(usize, 3), vp.entries.len);
    try std.testing.expectEqual(RootEntryKind.layout_shell, vp.entries[0].kind);
    try std.testing.expectEqual(RootEntryKind.layout_shell, vp.entries[1].kind);
    try std.testing.expectEqual(RootEntryKind.bare_route, vp.entries[2].kind);
    try std.testing.expectEqual(@as(usize, 3), mod.gpu_canvases.items.len);
    try std.testing.expectEqualStrings("ShellMini", mod.gpu_canvases.items[0].aria_label);
    try std.testing.expectEqualStrings("HomePlot", mod.gpu_canvases.items[1].aria_label);
    try std.testing.expectEqualStrings("AdminPlot", mod.gpu_canvases.items[2].aria_label);
}
