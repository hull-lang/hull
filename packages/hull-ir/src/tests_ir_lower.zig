//! `lower` tests over full fixtures: golden task board, composable views, and chart scenes.

const std = @import("std");
const syntax = @import("hull_syntax");
const root = @import("root.zig");

const gpu_scene = root.gpu_scene;
const lower = root.lower;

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
        \\    @canvas Canvas(label: "Wave", role: Img, bg: Brand.surface, pad_top: 4px, pad_bottom: 8px) {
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
        \\  @canvas Canvas(label: "Unused", role: Img) { Arc(fill: Palette.s1) }
        \\}
        \\view Spark(title: Str, data: Series, stroke_col: Str) uses Palette {
        \\  @canvas Canvas(bg: Palette.surface, label: title, role: Img) {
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
