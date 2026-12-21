//! Pure Layer 1 `hull-ir` compiler package.
//! Lowers `slab_syntax.ParsedUnit` into a flat, emitter-ready `IrModule`:
//! - `schema`: SoA `SlabTable` layouts, `EnumSpec`, `WireSpec`, `QuerySpec`, `StreamSpec`
//! - `view_tree`: flat indexed `ViewNode` arena with `{expr}` text templates & `@window`
//! - `dataflow`: per-column dirty bits + special bits, O(1) selector & swap_op detection,
//!   exact action `writes_mask` and `ViewNode` `depends_mask`
//! - `route_graph`: sorted static radix route table with typed params/search/preload/budgets
//!
//! Enforced by `build.zig`: imports ONLY `std` and `slab_syntax` (NEVER `slab_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");

pub const tok_util = @import("tok_util.zig");
pub const schema = @import("schema.zig");
pub const view_tree = @import("view_tree.zig");
pub const dataflow = @import("dataflow.zig");
pub const route_graph = @import("route_graph.zig");
pub const view_plan = @import("view_plan.zig");
pub const theme_ir = @import("theme_ir.zig");
pub const gpu_scene = @import("gpu_scene.zig");
pub const machine_ir = @import("machine_ir.zig");

pub const IrModule = struct {
    enums: std.ArrayList(schema.EnumSpec) = .empty,
    tables: std.ArrayList(schema.SlabTable) = .empty,
    wires: std.ArrayList(schema.WireSpec) = .empty,
    queries: std.ArrayList(schema.QuerySpec) = .empty,
    streams: std.ArrayList(schema.StreamSpec) = .empty,
    themes: theme_ir.ThemeTable = .{},
    views: view_tree.ViewTree = .{},
    gpu_canvases: std.ArrayList(gpu_scene.GpuCanvasIr) = .empty,
    gpu_features: gpu_scene.GpuFeatures = .{},
    actions: std.ArrayList(dataflow.ActionIr) = .empty,
    routes: std.ArrayList(route_graph.RouteSpec) = .empty,
    machines: std.ArrayList(machine_ir.MachineSpec) = .empty,

    pub fn deinit(self: *IrModule, gpa: std.mem.Allocator) void {
        for (self.enums.items) |*e| e.deinit(gpa);
        self.enums.deinit(gpa);
        for (self.tables.items) |*t| t.deinit(gpa);
        self.tables.deinit(gpa);
        for (self.wires.items) |*w| w.deinit(gpa);
        self.wires.deinit(gpa);
        for (self.queries.items) |*q| q.deinit(gpa);
        self.queries.deinit(gpa);
        self.streams.deinit(gpa);
        self.themes.deinit(gpa);
        self.views.deinit(gpa);
        for (self.gpu_canvases.items) |*c| c.deinit(gpa);
        self.gpu_canvases.deinit(gpa);
        for (self.actions.items) |*a| a.deinit(gpa);
        self.actions.deinit(gpa);
        for (self.routes.items) |*r| r.deinit(gpa);
        self.routes.deinit(gpa);
        for (self.machines.items) |*m| m.deinit(gpa);
        self.machines.deinit(gpa);
    }

    pub fn findAction(self: *const IrModule, name: []const u8) ?*const dataflow.ActionIr {
        for (self.actions.items) |*a| if (std.mem.eql(u8, a.name, name)) return a;
        return null;
    }

    pub fn findTable(self: *const IrModule, name: []const u8) ?*const schema.SlabTable {
        for (self.tables.items) |*t| if (std.mem.eql(u8, t.name, name)) return t;
        return null;
    }

    pub fn findMachine(self: *const IrModule, name: []const u8) ?*const machine_ir.MachineSpec {
        for (self.machines.items) |*m| if (std.mem.eql(u8, m.name, name)) return m;
        return null;
    }
};

pub fn lower(
    gpa: std.mem.Allocator,
    source: []const u8,
    unit: *const syntax.ParsedUnit,
) !IrModule {
    var ir: IrModule = .{};
    errdefer ir.deinit(gpa);

    try schema.extract(gpa, source, unit, &ir.enums, &ir.tables, &ir.wires, &ir.queries, &ir.streams);
    try theme_ir.extract(gpa, source, unit, &ir.themes);
    try view_tree.lowerViews(gpa, source, unit, &ir.views);
    try route_graph.lowerRoutes(gpa, source, unit, &ir.routes);
    try gpu_scene.lower(gpa, source, unit, ir.tables.items, &ir.themes, &ir.views, ir.routes.items, &ir.gpu_canvases, &ir.gpu_features);
    try dataflow.analyze(gpa, source, unit, ir.tables.items, &ir.views, &ir.actions);
    try machine_ir.extract(gpa, source, unit, &ir.machines);

    return ir;
}

test {
    _ = dataflow;
    _ = route_graph;
    _ = view_plan;
    _ = theme_ir;
    _ = gpu_scene;
    _ = machine_ir;
    _ = @import("tests_ir_stress.zig");
    _ = @import("tests_math_types.zig");
}

test "lower lowers full-stack app syntax into exact IR with zero leaks" {
    const gpa = std.testing.allocator;
    const src =
        \\enum FilterMode {
        \\  All
        \\  Active
        \\  Done
        \\}
        \\
        \\hull Tasks[256, ring] persist {
        \\  filter: FilterMode
        \\  selected: ?Handle(Tasks)
        \\  done_flags: [256]u8
        \\  priority: [256]u8
        \\  titles: Untrusted(Arena(4096))
        \\  index active where done_flags == 0
        \\  index by_priority on (priority asc)
        \\  derived active_count: u16 = count(active)
        \\}
        \\
        \\wire Api {
        \\  base_url: "/api"
        \\  get list_tasks "/tasks" (limit: u16) -> [256]Tasks @idempotent
        \\  post toggle_task "/tasks/:id/toggle" (id: u32) -> unit
        \\  ws events "/ws/tasks" -> TaskEvent
        \\}
        \\
        \\query AllTasks(org_id: u32) from Api.list_tasks -> Tasks {
        \\  key_by: id
        \\  @stale(30s)
        \\  @gc(5m)
        \\  @dedupe
        \\  @retry(3)
        \\  @revalidate
        \\  @cursor(next_cursor)
        \\}
        \\
        \\stream TaskEvents from Api.events -> Tasks {
        \\  decode: TaskEvent
        \\  @batch(1r)
        \\  @reconnect(500ms)
        \\}
        \\
        \\action rollback_toggle(tasks: mut Tasks) effects pure {
        \\  tasks.done_flags[0] ^= 1
        \\}
        \\
        \\action toggle_done(tasks: mut Tasks, row: Handle(Tasks))
        \\  optimistic
        \\  effects Api.toggle_task @serial(row.slot) on_err: rollback_toggle
        \\{
        \\  tasks.done_flags[row.slot] ^= 1
        \\}
        \\
        \\action swap_rows(tasks: mut Tasks, a: u16, b: u16) effects pure {
        \\  let tmp = tasks.order[a]
        \\  tasks.order[a] = tasks.order[b]
        \\  tasks.order[b] = tmp
        \\}
        \\
        \\action clear_batch(tasks: mut Tasks, n: u16) effects pure {
        \\  for i in 0..n {
        \\    tasks.done_flags[i] = 0
        \\  }
        \\}
        \\
        \\view TaskBoard(tasks: Tasks) {
        \\  @dom Stack(dir: Col, role: Main) {
        \\    Heading(label: "Tasks ({tasks.active_count} active)")
        \\    when tasks.filter == FilterMode.Active {
        \\      Badge(label: "Filtered")
        \\    }
        \\    each row in tasks.by_priority @window(slots: 24, overscan: 4, row_height: 40px) {
        \\      let is_done = tasks.done_flags[row.slot] == 1
        \\      Stack(dir: Row, selected: tasks.selected == some(row)) {
        \\        Button(action: toggle_done(row), label: "Toggle", pressed: is_done)
        \\      }
        \\    }
        \\  }
        \\}
        \\
        \\route "/tasks/*rest" { view: TaskBoard, chunk: "fallback", budget: 8KB }
        \\route "/tasks/:id" {
        \\  params { id: u32 }
        \\  search { tab: ?FilterMode }
        \\  preload: AllTasks
        \\  view: TaskBoard
        \\  chunk: "task-detail"
        \\  budget: 16KB
        \\}
        \\route "/tasks/new" { view: TaskBoard, chunk: "task-new", budget: 12KB }
        \\route "/" { view: TaskBoard }
    ;

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var ir = try lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    // 1. Schema checks
    try std.testing.expectEqual(@as(usize, 1), ir.enums.items.len);
    const tbl = ir.findTable("Tasks").?;
    try std.testing.expect(tbl.persist);
    try std.testing.expectEqual(@as(u32, 256), tbl.capacity);
    try std.testing.expectEqual(@as(usize, 5), tbl.columns.items.len);
    try std.testing.expectEqual(@as(usize, 2), tbl.indexes.items.len);
    try std.testing.expectEqual(@as(usize, 1), tbl.derived.items.len);
    // Alignment-descending offsets: selected (4B) before 1B cols, arena at tail
    try std.testing.expectEqualStrings("selected", tbl.columns.items[0].name);
    try std.testing.expectEqualStrings("titles", tbl.columns.items[4].name);

    // Wire, Query, Stream checks
    try std.testing.expectEqual(@as(usize, 1), ir.wires.items.len);
    try std.testing.expectEqual(@as(usize, 3), ir.wires.items[0].endpoints.items.len);
    try std.testing.expect(ir.wires.items[0].endpoints.items[0].idempotent);
    try std.testing.expectEqual(schema.HttpMethod.ws, ir.wires.items[0].endpoints.items[2].method);

    const q = &ir.queries.items[0];
    try std.testing.expectEqualStrings("Tasks", q.target_table);
    try std.testing.expectEqualStrings("Api", q.wire_name);
    try std.testing.expectEqualStrings("list_tasks", q.endpoint_name);
    try std.testing.expectEqualStrings("id", q.key_by);
    try std.testing.expectEqual(@as(u32, 30_000), q.stale_ms);
    try std.testing.expectEqual(@as(u32, 300_000), q.gc_ms);
    try std.testing.expect(q.dedupe);
    try std.testing.expectEqual(@as(u8, 3), q.retry_count);
    try std.testing.expect(q.revalidate_on_focus);
    try std.testing.expectEqualStrings("next_cursor", q.cursor_field);

    const st = &ir.streams.items[0];
    try std.testing.expectEqualStrings("TaskEvent", st.decode_type);
    try std.testing.expectEqual(@as(u16, 1), st.batch_frames);
    try std.testing.expect(st.reconnect);
    try std.testing.expectEqual(@as(u32, 500), st.reconnect_backoff_ms);

    // 2. Dataflow & action checks
    const toggle = ir.findAction("toggle_done").?;
    const done_col = tbl.findColumn("done_flags").?;
    try std.testing.expect(toggle.is_optimistic);
    try std.testing.expectEqualStrings("Api.toggle_task", toggle.effect_target);
    try std.testing.expectEqualStrings("row.slot", toggle.serial_by);
    try std.testing.expectEqualStrings("rollback_toggle", toggle.on_err_action);
    try std.testing.expect((toggle.writes_mask & (@as(u32, 1) << done_col.dirty_bit)) != 0);
    try std.testing.expect((toggle.writes_mask & dataflow.DIRTY_COUNTS) != 0);

    const swap = ir.findAction("swap_rows").?;
    try std.testing.expect(swap.touches_order);
    try std.testing.expect(swap.swap_op != null);
    try std.testing.expectEqualStrings("a", swap.swap_op.?.lhs_idx);
    try std.testing.expectEqualStrings("b", swap.swap_op.?.rhs_idx);

    const clear = ir.findAction("clear_batch").?;
    try std.testing.expect(clear.has_for_loop);

    // 3. View tree + text template + O(1) selector + depends_mask checks
    try std.testing.expectEqual(@as(usize, 1), ir.views.views.items.len);
    var saw_heading_expr = false;
    var saw_o1_selector = false;
    var saw_window = false;
    var saw_btn_done_dep = false;
    for (ir.views.nodes.items) |*n| {
        if (n.kind == .heading) {
            const parts = ir.views.nodeTextParts(n);
            try std.testing.expectEqual(@as(usize, 3), parts.len);
            try std.testing.expect(parts[1].is_expr);
            try std.testing.expectEqualStrings("tasks.active_count", parts[1].text);
            try std.testing.expect((n.depends_mask & dataflow.DIRTY_COUNTS) != 0);
            saw_heading_expr = true;
        }
        if (n.has_o1_selector) {
            try std.testing.expectEqualStrings("selected", n.selector_field);
            try std.testing.expect((n.depends_mask & dataflow.DIRTY_SELECT) != 0);
            saw_o1_selector = true;
        }
        if (n.kind == .each_window) {
            try std.testing.expectEqual(@as(u32, 24), n.window.?.slots);
            try std.testing.expectEqual(@as(u32, 40), n.window.?.row_height);
            saw_window = true;
        }
        if (n.kind == .button and (n.depends_mask & (@as(u32, 1) << done_col.dirty_bit)) != 0) {
            saw_btn_done_dep = true;
        }
    }
    try std.testing.expect(saw_heading_expr and saw_o1_selector and saw_window and saw_btn_done_dep);

    // 4. Route graph radix ordering: "/" < "/tasks/new" < "/tasks/:id" < "/tasks/*rest"
    try std.testing.expectEqual(@as(usize, 4), ir.routes.items.len);
    try std.testing.expectEqualStrings("/", ir.routes.items[0].path);
    try std.testing.expectEqualStrings("/tasks/new", ir.routes.items[1].path);
    try std.testing.expectEqualStrings("/tasks/:id", ir.routes.items[2].path);
    try std.testing.expectEqualStrings("/tasks/*rest", ir.routes.items[3].path);
    try std.testing.expectEqual(@as(u32, 16 * 1024), ir.routes.items[2].chunk_budget_bytes);
    try std.testing.expectEqualStrings("AllTasks", ir.routes.items[2].preload_query);
    try std.testing.expectEqual(@as(?usize, 1), route_graph.matchPath(ir.routes.items, "/tasks/new"));
    try std.testing.expectEqual(@as(?usize, 2), route_graph.matchPath(ir.routes.items, "/tasks/42"));
    try std.testing.expectEqual(@as(?usize, 3), route_graph.matchPath(ir.routes.items, "/tasks/42/comments/1"));
}

test "lower lowers golden tests/fixtures/task_board.hull cleanly" {
    const gpa = std.testing.allocator;
    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/task_board.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(src);
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), ir.tables.items.len);
    try std.testing.expectEqual(@as(usize, 6), ir.actions.items.len);
    try std.testing.expect(ir.findAction("swap_rows").?.swap_op != null);
}

test "lower supports composable views, new DOM primitives, Path/Arc/when marks, and legacy GPU examples" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Brand {
        \\  bull: #16a34a
        \\  bear: #ef4444
        \\  surface: #fafafa
        \\  dark { surface: #111114 }
        \\}
        \\hull Series[512, ring] { ts: [512]u32, val: [512]f32 }
        \\view MetricCard(s: Series) uses Brand {
        \\  @dom Section {
        \\    Label(text: "Series")
        \\    Slot
        \\    @gpu Canvas(label: "Wave", role: Img, bg: Brand.surface, pad_top: 4px, pad_bottom: 8px) {
        \\      Path(data: s.val, x: s.ts, y: s.val, reduce: minmax(256), stroke: Brand.bull, stroke_width: 2px, hover: s.val)
        \\      Path(data: s.val, reduce: bin(32), stroke: Brand.bear)
        \\      when s.val > 0 { Rect(x: 0, y: 0, w: 10, h: 10, fill: Brand.bull) }
        \\      Arc(cx: 50, cy: 50, r_inner: 10, r_outer: 40, start: 0, end: 3.14, fill: Brand.bull)
        \\    }
        \\  }
        \\}
        \\view App(s: Series) uses Brand {
        \\  @dom Nav {
        \\    Avatar
        \\    MetricCard(s: s)
        \\    Textarea
        \\    Checkbox
        \\    Switch
        \\    Slider
        \\    Select
        \\    Separator
        \\    Progress
        \\    Table
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try lower(gpa, src, &unit);
    defer ir.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), ir.themes.themes.items.len);
    try std.testing.expectEqualStrings("#16a34a", ir.themes.resolveToken("Brand", "bull", true).?.raw);
    try std.testing.expectEqual(@as(usize, 1), ir.gpu_canvases.items.len);
    const cv = &ir.gpu_canvases.items[0];
    try std.testing.expectEqualStrings("Series", cv.table_name);
    try std.testing.expectEqual([4]f32{ 4, 0, 8, 0 }, cv.padding_px);
    try std.testing.expect(cv.features.uses_path and cv.features.uses_rect and cv.features.uses_arc);
    try std.testing.expect(cv.features.uses_compute_minmax and cv.features.uses_compute_bin);
    try std.testing.expect(!cv.features.uses_segment and !cv.features.uses_circle and !cv.features.uses_media_quad);
    try std.testing.expectEqual(@as(u32, 256), cv.marks.items[0].path.reduce_buckets);
    try std.testing.expectEqual(gpu_scene.ReduceMode.bin, cv.marks.items[1].path.reduce_mode);
    try std.testing.expectEqualStrings("s.val > 0", cv.marks.items[2].rect.cond_expr);
    try std.testing.expectEqualStrings("3.14", cv.marks.items[3].arc.end_expr);
    try std.testing.expect(ir.gpu_features.uses_compute_minmax and ir.gpu_features.uses_compute_bin and ir.gpu_features.uses_arc);

    var saw_custom = false;
    var saw_slot = false;
    var saw_canvas = false;
    var saw_table = false;
    for (ir.views.nodes.items) |n| {
        if (n.kind == .custom_view and std.mem.eql(u8, n.tag_name, "MetricCard")) saw_custom = true;
        if (n.kind == .slot) saw_slot = true;
        if (n.kind == .canvas and n.is_gpu_canvas and n.gpu_canvas_id.? == 0) saw_canvas = true;
        if (n.kind == .table_el) saw_table = true;
    }
    try std.testing.expect(saw_custom and saw_slot and saw_canvas and saw_table);

    // Verify legacy tests/fixtures/gpu_chart.hull and tests/fixtures/gpu_media_wall.hull lower cleanly
    const chart_src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/gpu_chart.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(chart_src);
    var chart_u = try syntax.parseUnit(gpa, chart_src);
    defer chart_u.deinit(gpa);
    var chart_ir = try lower(gpa, chart_src, &chart_u);
    defer chart_ir.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), chart_ir.gpu_canvases.items.len);
    try std.testing.expectEqualStrings("Samples", chart_ir.gpu_canvases.items[0].table_name);
    try std.testing.expect(chart_ir.gpu_features.uses_path and chart_ir.gpu_features.uses_compute_minmax);
    try std.testing.expect(!chart_ir.gpu_features.uses_media_quad);
    try std.testing.expectEqualStrings("#f4f4f5", chart_ir.gpu_canvases.items[0].bg_token.light.?.raw);
    try std.testing.expectEqualStrings("#141821", chart_ir.gpu_canvases.items[0].bg_token.dark.?.raw);

    const wall_src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/gpu_media_wall.hull", gpa, .limited(1024 * 1024));
    defer gpa.free(wall_src);
    var wall_u = try syntax.parseUnit(gpa, wall_src);
    defer wall_u.deinit(gpa);
    var wall_ir = try lower(gpa, wall_src, &wall_u);
    defer wall_ir.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 1), wall_ir.gpu_canvases.items.len);
    try std.testing.expectEqualStrings("Streams", wall_ir.gpu_canvases.items[0].table_name);
    try std.testing.expect(wall_ir.gpu_features.uses_media_quad and !wall_ir.gpu_features.uses_path);
}

test "gpu_scene expands composed chart views in rendered order and tree-shakes unused views" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Palette {
        \\  s1: #2563eb
        \\  s2: #10b981
        \\  surface: #f4f4f5
        \\}
        \\hull Series[64, ring] { values: [64]f32 }
        \\view UnusedArc() uses Palette {
        \\  @gpu Canvas(label: "Unused", role: Img) { Arc(fill: Palette.s1) }
        \\}
        \\view Spark(title: Str, data: Series, stroke_col: Str) uses Palette {
        \\  @gpu Canvas(bg: Palette.surface, label: title, role: Img) {
        \\    Path(data: data.values, reduce: minmax(64), stroke: stroke_col)
        \\  }
        \\}
        \\view Gallery(s: Series) uses Palette {
        \\  @dom Stack(dir: Col, role: Main) {
        \\    Spark(data: s, stroke_col: Palette.s1, title: "Latency")
        \\    Spark(data: s, stroke_col: Palette.s2, title: "Throughput")
        \\  }
        \\}
        \\route "/" { view: Gallery }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 2), ir.gpu_canvases.items.len);
    try std.testing.expect(!ir.gpu_features.uses_arc and ir.gpu_features.uses_path);
    try std.testing.expectEqualStrings("Latency", ir.gpu_canvases.items[0].aria_label);
    try std.testing.expectEqualStrings("Palette.s1", ir.gpu_canvases.items[0].marks.items[0].path.stroke_expr);
    try std.testing.expectEqualStrings("Throughput", ir.gpu_canvases.items[1].aria_label);
    try std.testing.expectEqualStrings("Palette.s2", ir.gpu_canvases.items[1].marks.items[0].path.stroke_expr);
}
