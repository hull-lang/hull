//! M126 Adversarial `hull-ir` Stress Suite.
//! Pure Layer 1: imports ONLY `std`, `slab_syntax`, and `root.zig` (ZERO `slab_sys`).

const std = @import("std");
const syntax = @import("hull_syntax");
const ir = @import("root.zig");
const schema = ir.schema;
const dataflow = ir.dataflow;
const route_graph = ir.route_graph;
const tu = ir.tok_util;

const MEGA_IR_SRC =
    \\enum Mode { Idle, Active, Done }
    \\theme Palette {
    \\  bg: #ffffff, fg: #09090b, accent: #38bdf8ff, radius_sm: 6px
    \\  elev: shadow(0px, 2px, 8px, 0px, rgba(0, 0, 0, 0.2))
    \\  dark { bg: #09090b, fg: #fafafa }
    \\}
    \\style Pill(mode: Mode) uses Palette { padding: 8px, hover { opacity: 0.9 } }
    \\hull Metrics[64, ring] persist {
    \\  flag: [64]bool, prio: [64]u8, delta: [64]i8, code: [64]u16, temp: [64]i16
    \\  hits: [64]u32, bias: [64]i32, seq: [64]u64, epoch: [64]i64
    \\  score: [64]f32, precise: [64]f64, label: [64]str
    \\  mode: Mode, selected: ?Handle(Metrics), notes: Untrusted(Arena(1024, ring)), tag_utf8: Utf8(32)
    \\  index active where flag == 1
    \\  index by_score on (score desc, prio asc)
    \\  derived active_count: u32 = count(active)
    \\}
    \\hull Cache[32, lru] { key: [32]u64, ttl: [32]u16, live: [32]bool }
    \\hull Telemetry[16, drop_newest] @crdt(lww) { ts: [16]i64, val: [16]f64, src: [16]str }
    \\hull Ledger[8, reject] { amt: [8]i32, fee: [8]u8 }
    \\pub machine SyncFlow {
    \\  initial: Idle
    \\  state Idle { on START -> Syncing do kick_sync }
    \\  state Syncing { entry: begin_sync, exit: end_sync, on OK -> Done, on FAIL -> Idle }
    \\  @terminal state Done {}
    \\}
    \\wire Api {
    \\  base_url: "/api"
    \\  get fetch_metrics "/metrics" (limit: u16) -> [64]Metrics @idempotent
    \\  post mark_metric "/metrics/:id" (id: u32) -> unit
    \\  ws live "/ws/metrics" -> MetricEvt
    \\}
    \\query AllMetrics(org: u32) from Api.fetch_metrics -> Metrics {
    \\  key_by: seq, @stale(15s), @gc(2m), @dedupe, @retry(2), @revalidate, @cursor(next)
    \\}
    \\stream LiveMetrics from Api.live -> Metrics { decode: MetricEvt, @batch(2r), @reconnect(250ms) }
    \\hitch Vault { op flush(buf: consume Frame) -> Result(unit, IoErr) requires capability(opfs) ensures released(buf) }
    \\action kick_sync(m: mut Metrics, row: Handle(Metrics)) optimistic effects Api.mark_metric @serial(row.slot) { m.flag[row.slot] ^= 1 }
    \\action swap_metrics(m: mut Metrics, a: u16, b: u16) effects pure {
    \\  let tmp = m.order[a]
    \\  m.order[a] = m.order[b]
    \\  m.order[b] = tmp
    \\}
    \\view Dashboard(m: Metrics) uses Palette {
    \\  @dom Stack(dir: Col, role: Main, style: Pill) {
    \\    Heading(label: "Metrics ({m.active_count} active)")
    \\    when m.mode == Mode.Active { Badge(label: "Live") }
    \\    each row in m.by_score @window(slots: 16, overscan: 2, row_height: 36px) {
    \\      Stack(dir: Row, selected: m.selected == some(row)) { Button(action: kick_sync(row), label: "Toggle") }
    \\    }
    \\    @canvas Canvas(label: "Trend", role: Img, bg: Palette.bg) {
    \\      Path(data: m.score, x: m.hits, y: m.score, reduce: minmax(64), stroke: Palette.accent)
    \\    }
    \\  }
    \\}
    \\route "/metrics/*rest" { view: Dashboard, chunk: "fallback", budget: 8KB }
    \\route "/metrics/:id" { params { id: u32 } search { mode: ?Mode } preload: AllMetrics view: Dashboard chunk: "detail" budget: 16KB }
    \\route "/metrics/new" { view: Dashboard, chunk: "new", budget: 12KB }
    \\route "/" { view: Dashboard }
;

const Span = struct { start: u64, end: u64 };
fn alignUpU64(off: u64, alignment: u64) u64 {
    const a: u64 = if (alignment == 0) 1 else alignment;
    const rem = off % a;
    return if (rem == 0) off else off + (a - rem);
}
fn expectNoOverlaps(spans: []const Span) !void {
    for (spans, 0..) |a, i| for (spans[i + 1 ..]) |b| if (a.start < a.end and b.start < b.end) try std.testing.expect(a.end <= b.start or b.end <= a.start);
}

fn verifyTableSoaLayout(gpa: std.mem.Allocator, tbl: *const schema.SlabTable) !u32 {
    const cap: u64 = tbl.capacity;
    const policy_bytes: u64 = switch (tbl.policy) { .reject, .drop_newest => 0, .ring => 4, .lru => 4 * cap + 4 };
    var expected_hdr: u64 = if (schema.hasCompactGpuHeader(tbl)) 8 else 8 + 4 * cap;
    if (!schema.hasCompactGpuHeader(tbl) and policy_bytes > 0) expected_hdr = alignUpU64(expected_hdr, if (tbl.policy == .ring) 4 else 2) + policy_bytes;
    try std.testing.expectEqual(@as(u32, @intCast(expected_hdr)), tbl.header_bytes);

    var spans: std.ArrayList(Span) = .empty;
    defer spans.deinit(gpa);
    try spans.append(gpa, .{ .start = 0, .end = tbl.header_bytes });

    var max_align: u32 = 4;
    var cursor: u64 = expected_hdr;
    var saw_arena = false;
    const stagger = schema.shouldStaggerTable(tbl);
    var placed_qual: u32 = 0;
    for (tbl.columns.items) |*c| {
        try std.testing.expect(c.alignment >= 1 and @popCount(c.alignment) == 1 and c.byte_offset % c.alignment == 0);
        if (c.kind == .string_arena) saw_arena = true else try std.testing.expect(!saw_arena);
        if (c.alignment > max_align) max_align = c.alignment;
        if (stagger and schema.isStaggerColumn(c)) {
            if (placed_qual > 0) cursor += schema.COLUMN_STAGGER_BYTES;
            placed_qual += 1;
        }
        cursor = alignUpU64(cursor, c.alignment);
        try std.testing.expectEqual(@as(u32, @intCast(cursor)), c.byte_offset);
        const col_end: u64 = @as(u64, c.byte_offset) + c.byte_size;
        try std.testing.expect(col_end <= tbl.dirty_offset);
        try spans.append(gpa, .{ .start = c.byte_offset, .end = col_end });
        cursor = col_end;
    }
    for (tbl.indexes.items) |ix| {
        cursor = alignUpU64(cursor, 2);
        try std.testing.expect(ix.byte_offset % 2 == 0 and ix.byte_offset == @as(u32, @intCast(cursor)) and ix.byte_size == @as(u32, @intCast(2 * cap + 2)));
        const ix_end: u64 = @as(u64, ix.byte_offset) + ix.byte_size;
        try spans.append(gpa, .{ .start = ix.byte_offset, .end = ix_end });
        cursor = ix_end;
    }
    for (tbl.derived.items) |d| {
        const da: u64 = @max(@min(d.byte_size, 8), 1);
        cursor = alignUpU64(cursor, da);
        try std.testing.expect(d.byte_offset % da == 0 and d.byte_offset == @as(u32, @intCast(cursor)));
        const d_end: u64 = @as(u64, d.byte_offset) + d.byte_size;
        try spans.append(gpa, .{ .start = d.byte_offset, .end = d_end });
        cursor = d_end;
    }
    cursor = alignUpU64(cursor, 4);
    try std.testing.expect(tbl.dirty_offset % 4 == 0 and tbl.dirty_offset == @as(u32, @intCast(cursor)));
    try spans.append(gpa, .{ .start = tbl.dirty_offset, .end = @as(u64, tbl.dirty_offset) + 4 });
    const expected_total = alignUpU64(cursor + 4, max_align);
    try std.testing.expect(tbl.total_bytes % max_align == 0 and tbl.total_bytes == @as(u32, @intCast(expected_total)));
    try expectNoOverlaps(spans.items);
    return max_align;
}

fn hashU32(h: *std.crypto.hash.Blake3, v: u32) void {
    var b: [4]u8 = undefined;
    std.mem.writeInt(u32, &b, v, .little);
    h.update(&b);
}
fn hashU32s(h: *std.crypto.hash.Blake3, vs: []const u32) void { for (vs) |v| hashU32(h, v); }
fn hashStr(h: *std.crypto.hash.Blake3, s: []const u8) void { hashU32(h, @intCast(s.len)); h.update(s); }
fn hashStrs(h: *std.crypto.hash.Blake3, ss: []const []const u8) void { for (ss) |s| hashStr(h, s); }
fn hashParams(h: *std.crypto.hash.Blake3, ps: []const tu.ParamSpec) void {
    hashU32(h, @intCast(ps.len));
    for (ps) |p| { hashStrs(h, &.{ p.name, p.type_name }); h.update(&.{ @intFromBool(p.is_optional), @intFromBool(p.is_mut) }); }
}

fn digestIrModule(m: *const ir.IrModule) [32]u8 {
    var h = std.crypto.hash.Blake3.init(.{});
    hashU32(&h, @intCast(m.enums.items.len));
    for (m.enums.items) |e| { hashStr(&h, e.name); hashU32s(&h, &.{ e.byte_size, @intCast(e.variants.items.len) }); hashStrs(&h, e.variants.items); }
    hashU32(&h, @intCast(m.tables.items.len));
    for (m.tables.items) |t| {
        hashStr(&h, t.name);
        hashU32s(&h, &.{ t.capacity, @intFromEnum(t.policy), @intFromBool(t.persist), t.header_bytes, t.dirty_offset, t.total_bytes, @intCast(t.columns.items.len) });
        for (t.columns.items) |c| {
            hashStrs(&h, &.{ c.name, c.type_name });
            hashU32s(&h, &.{ @intFromEnum(c.kind), @intFromEnum(c.elem_type), c.elem_size, c.alignment, c.len, c.byte_size, c.byte_offset, c.dirty_bit, @intFromBool(c.is_optional), @intFromBool(c.is_untrusted), @intFromBool(c.is_ring_arena) });
        }
        hashU32(&h, @intCast(t.indexes.items.len));
        for (t.indexes.items) |ix| { hashStrs(&h, &.{ ix.name, ix.where_col, ix.where_op, ix.where_val, ix.order_col, ix.secondary_col }); hashU32s(&h, &.{ @intFromBool(ix.order_desc), @intFromBool(ix.secondary_desc), ix.byte_offset, ix.byte_size }); }
        hashU32(&h, @intCast(t.derived.items.len));
        for (t.derived.items) |d| { hashStrs(&h, &.{ d.name, d.type_name, d.agg_op, d.target }); hashU32s(&h, &.{ d.byte_offset, d.byte_size }); }
    }
    hashU32(&h, @intCast(m.wires.items.len));
    for (m.wires.items) |w| {
        hashStrs(&h, &.{ w.name, w.base_url });
        hashU32(&h, @intCast(w.endpoints.items.len));
        for (w.endpoints.items) |ep| { h.update(&.{ @intFromEnum(ep.method), @intFromBool(ep.idempotent) }); hashStrs(&h, &.{ ep.name, ep.path, ep.return_type }); hashParams(&h, ep.params.items); }
    }
    hashU32(&h, @intCast(m.queries.items.len));
    for (m.queries.items) |q| { hashStrs(&h, &.{ q.name, q.target_table, q.wire_name, q.endpoint_name, q.key_by, q.cursor_field }); hashU32s(&h, &.{ q.stale_ms, q.gc_ms, q.retry_count, @intFromBool(q.dedupe), @intFromBool(q.revalidate_on_focus) }); hashParams(&h, q.params.items); }
    hashU32(&h, @intCast(m.streams.items.len));
    for (m.streams.items) |s| { hashStrs(&h, &.{ s.name, s.target_table, s.wire_name, s.endpoint_name, s.decode_type }); hashU32s(&h, &.{ s.batch_frames, @intFromBool(s.reconnect), s.reconnect_backoff_ms }); }
    hashU32(&h, @intCast(m.themes.themes.items.len));
    for (m.themes.themes.items) |th| {
        hashStr(&h, th.name);
        hashU32(&h, @intCast(th.tokens.items.len));
        for (th.tokens.items) |tk| {
            hashStrs(&h, &.{ tk.name, tk.raw });
            h.update(&.{ @intFromBool(tk.is_dark), @intFromEnum(tk.kind) });
            for ([_]f32{ tk.px_val, tk.rgba.r, tk.rgba.g, tk.rgba.b, tk.rgba.a, tk.shadow.dx, tk.shadow.dy, tk.shadow.blur, tk.shadow.spread }) |f| hashU32(&h, @bitCast(f));
        }
    }
    hashU32(&h, @intCast(m.views.views.items.len));
    for (m.views.views.items) |v| { hashStrs(&h, &.{ v.name, v.uses_theme }); hashU32s(&h, &.{ v.root_node orelse 0xFFFF_FFFF, v.node_start, v.node_count, @intFromBool(v.is_dom) }); hashParams(&h, v.params.items); }
    hashU32(&h, @intCast(m.views.nodes.items.len));
    for (m.views.nodes.items) |n| {
        hashStrs(&h, &.{ n.tag_name, n.style_ref, n.class_ref, n.condition_raw, n.selector_field });
        hashU32s(&h, &.{ @intFromEnum(n.kind), n.parent orelse 0xFFFF_FFFF, n.first_child orelse 0xFFFF_FFFF, n.next_sibling orelse 0xFFFF_FFFF, n.child_count, n.props_start, n.props_len, n.text_parts_start, n.text_parts_len, n.actions_start, n.actions_len, n.depends_mask, @intFromBool(n.has_o1_selector), @intFromBool(n.is_gpu_canvas), n.gpu_canvas_id orelse 0xFFFF_FFFF });
        if (n.window) |w| { hashU32s(&h, &.{ w.slots, w.overscan, w.row_height }); hashStrs(&h, &.{ w.source_expr, w.item_var }); }
    }
    for (m.views.props.items) |p| { hashStrs(&h, &.{ p.name, p.value_raw }); hashU32s(&h, &.{ @intFromBool(p.is_string_literal), p.depends_mask }); }
    for (m.views.text_parts.items) |tp| { h.update(&.{@intFromBool(tp.is_expr)}); hashStr(&h, tp.text); }
    for (m.views.actions.items) |ab| hashStrs(&h, &.{ ab.prop_name, ab.action_name, ab.args_raw });
    hashU32s(&h, &.{ @as(u16, @bitCast(m.gpu_features)), @intCast(m.gpu_canvases.items.len) });
    for (m.gpu_canvases.items) |c| { hashStrs(&h, &.{ c.view_name, c.uses_theme, c.aria_label, c.aria_role, c.table_name, c.bg_token.token_ref }); hashU32(&h, @intCast(c.marks.items.len)); for (c.marks.items) |mk| hashU32(&h, @intFromEnum(mk)); }
    hashU32(&h, @intCast(m.actions.items.len));
    for (m.actions.items) |a| {
        hashStrs(&h, &.{ a.name, a.target_table, a.target_param, a.effect_target, a.serial_by, a.on_err_action });
        hashU32s(&h, &.{ a.id, a.writes_mask, @intFromBool(a.touches_order), @intFromBool(a.is_optimistic), @intFromBool(a.is_pure), @intFromBool(a.latest), @intFromBool(a.has_for_loop) });
        if (a.swap_op) |sw| hashStrs(&h, &.{ sw.lhs_idx, sw.rhs_idx });
        hashParams(&h, a.params.items);
    }
    hashU32(&h, @intCast(m.routes.items.len));
    for (m.routes.items) |r| { hashStrs(&h, &.{ r.name, r.path, r.preload_query, r.view_name, r.chunk_name }); hashU32s(&h, &.{ r.chunk_budget_bytes, @intCast(r.segments.items.len) }); for (r.segments.items) |sg| { h.update(&.{@intFromEnum(sg.kind)}); hashStr(&h, sg.text); } hashParams(&h, r.params.items); hashParams(&h, r.search.items); }
    hashU32(&h, @intCast(m.machines.items.len));
    for (m.machines.items) |mc| {
        hashStrs(&h, &.{ mc.name, mc.initial_state });
        h.update(&.{ @intFromBool(mc.initial_found), mc.initial_idx });
        hashU32(&h, @intCast(mc.states.items.len));
        for (mc.states.items) |st| { hashStrs(&h, &.{ st.name, st.entry_action, st.exit_action }); h.update(&.{ st.ordinal, @intFromBool(st.is_terminal) }); }
        hashU32(&h, @intCast(mc.events.items.len));
        hashStrs(&h, mc.events.items);
        hashU32(&h, @intCast(mc.transitions.items.len));
        for (mc.transitions.items) |tr| { h.update(&.{ tr.from_state, tr.event_idx, tr.to_state orelse 0xFF }); hashStrs(&h, &.{ tr.to_state_name, tr.action_name }); }
    }
    var out: [32]u8 = undefined;
    h.final(&out);
    return out;
}

test "M126.1 full-feature lowering & strict SoA alignment/non-overlap proof" {
    const gpa = std.testing.allocator;
    var unit = try syntax.parseUnit(gpa, MEGA_IR_SRC);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var mod = try ir.lower(gpa, MEGA_IR_SRC, &unit);
    defer mod.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 4), mod.tables.items.len);
    try std.testing.expect(mod.tables.items[0].policy == .ring and mod.tables.items[0].persist);
    try std.testing.expect(mod.tables.items[1].policy == .lru and mod.tables.items[2].policy == .drop_newest and mod.tables.items[3].policy == .reject);
    const metrics = mod.findTable("Metrics").?;
    try std.testing.expectEqual(@as(usize, 16), metrics.columns.items.len);
    for ([_][]const u8{ "flag", "prio", "delta", "code", "temp", "hits", "bias", "seq", "epoch", "score", "precise", "label", "mode", "selected", "notes", "tag_utf8" }) |cn| try std.testing.expect(metrics.findColumn(cn) != null);

    var slab_spans: std.ArrayList(Span) = .empty;
    defer slab_spans.deinit(gpa);
    var slab_cursor: u64 = 0;
    for (mod.tables.items) |*tbl| {
        const tbl_align = try verifyTableSoaLayout(gpa, tbl);
        slab_cursor = alignUpU64(slab_cursor, tbl_align);
        const base = slab_cursor;
        for (tbl.columns.items) |c| {
            const abs_off = base + c.byte_offset;
            try std.testing.expectEqual(@as(u64, 0), abs_off % c.alignment);
            try slab_spans.append(gpa, .{ .start = abs_off, .end = abs_off + c.byte_size });
        }
        slab_cursor += tbl.total_bytes;
    }
    try expectNoOverlaps(slab_spans.items);

    try std.testing.expect(mod.findMachine("SyncFlow").?.initial_found and mod.routes.items.len == 4);
    try std.testing.expectEqual(@as(?usize, 1), route_graph.matchPath(mod.routes.items, "/metrics/new"));
    try std.testing.expectEqual(@as(?usize, 2), route_graph.matchPath(mod.routes.items, "/metrics/42"));
    try std.testing.expectEqualStrings("#ffffff", mod.themes.resolveToken("Palette", "bg", false).?.raw);
    try std.testing.expectEqualStrings("#09090b", mod.themes.resolveToken("Palette", "bg", true).?.raw);
    try std.testing.expectEqualStrings("#fafafa", mod.themes.resolveToken("Palette", "fg", true).?.raw);
    try std.testing.expect(mod.wires.items.len == 1 and mod.queries.items.len == 1 and mod.streams.items.len == 1 and mod.views.views.items.len == 1 and mod.gpu_canvases.items.len == 1);
    try std.testing.expect(mod.findAction("swap_metrics").?.swap_op != null and (mod.findAction("kick_sync").?.writes_mask & dataflow.DIRTY_COUNTS) != 0);
}

test "M126.2 large-capacity 1M-row SoA offset math stress" {
    const gpa = std.testing.allocator;
    for ([_]u32{ 1, 16, 4096, 65536, 250000, 1000000 }) |cap| {
        const src = try std.fmt.allocPrint(gpa, "hull Big[{d}, lru] {{ b: [{d}]u8, s: [{d}]u16, w: [{d}]u32, f: [{d}]f32, d: [{d}]f64 }}\n", .{ cap, cap, cap, cap, cap, cap });
        defer gpa.free(src);
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
        var mod = try ir.lower(gpa, src, &unit);
        defer mod.deinit(gpa);
        const tbl = &mod.tables.items[0];
        try std.testing.expectEqual(cap, tbl.capacity);
        _ = try verifyTableSoaLayout(gpa, tbl);
        var prev_end: u64 = tbl.header_bytes;
        for (tbl.columns.items) |c| {
            try std.testing.expect(c.byte_size == @as(u64, cap) * c.elem_size and c.byte_offset >= prev_end);
            prev_end = @as(u64, c.byte_offset) + c.byte_size;
        }
        try std.testing.expect(tbl.total_bytes > prev_end);
    }
}

test "M126.3 40-variant malformed/incomplete AST lowering safety" {
    const gpa = std.testing.allocator;
    const cases = [_][]const u8{
        "", "// comment only\n", "hull Broken[16, ring] { a: [16]u32", "hull Bad[0, bogus] { x: [0]u8 }",
        "hull Huge[2000000000, lru] { x: [2000000000]f64, y: [2000000000]u64 }",
        "hull BigArena[8] { a: Arena(99999999999999999999GB, ring), b: Arena(4294967295, ring) }",
        "hull Cyc[8] { index a where b == 1\n index b where a == 1 }\naction f(c: mut Cyc) { c.a = 1 }\nview V(c: Cyc) { Text(label: \"{c.a}\") }",
        "hull Dup[4] { x: u8, x: f64 }\nhull Dup[8, lru] { x: i16 }",
        "hull Cols[4] { a: ?, b: [, c: [abc]u8, d: Untrusted(, e: Arena(, f: Handle(, g: ???u32 }",
        "hull Idx[4] { index\n index 123\n index x where\n index y on (\n derived\n derived : u8\n derived d: [3]u8 = count( }",
        "enum E {}\nenum Bad { 123, , @ }\nhull T[2] { e: E, f: MissingEnum }",
        "route \"/a/:x/*y\" { budget: 9GB, params {, search (, preload:, view:, @budget(99999999999999999999GB), @chunk( }",
        "route \"\" {}\nroute \"///\" { view: A }\nroute \"/a//b\" { view: B }\nroute \"/a/:id\" { view: C }",
        "wire W { base_url: 123\n @idempotent\n get \"/x\" (a: -> \n post p (x: u8\n ws -> [16]u8 }",
        "query Q(a: u32 from W. @stale(99999999999999999999m) @retry(99999) @gc() @cursor()\nstream S from -> @batch(99999999) @reconnect(bad)",
        "theme T { a: #12, b: shadow(1px, rgba(1, 2, c: -px, d: rgba(, dark { e: #gggggg, f: }",
        "view A() { B() }\nview B() { A() }\nview C() { @canvas Canvas { Path(data: missing.x) } }",
        "view V(t: Missing) { @dom Stack(a: == some(r), label: \"{unclosed\", text: \"{}\", action: f() { when { each in @window(slots: bad { Button( } } }",
        "view G() { @canvas Canvas(pad: (bad, 1px, 2px, 3px, 4px), bg: NoTheme.tok) { each x in {\n when {\n Path(reduce: minmax(, stroke_width: bad)\n Rect(\n Circle()\n UnknownMark(a: 1) } }",
        "action a(x: mut Missing) effects @serial( on_err: { = 1\n ] = 2\n let\n let tmp = x.order[\n x.order[0] = x.order[\n insert( }",
        "machine M { initial: Ghost\n state A { on -> \n on E -> Missing do \n entry: \n exit: }\n @terminal state }\n state B {",
        "machine M { state S { on E -> S, on E -> Nope } }\nmachine M { initial: X }",
        ";;; slab A[4] { x: u32; }; view V() { Text(label: \"hi\"); }; route \"/\" { view: V; };",
        "slab \x00A[4] { x: u32 }\ntheme T { c: \"\xff\xfe\" }\nview V() { Text(label: \"\x00\xff\") }",
        "pub \n@budget(\nuse foo.*\nbudget\nhull Ok[4] { a: u8 }",
        "}}}}))))]]]] slab A[4] { x: u8 }",
        "hull Opt[8] { a: ?[8]u64, b: ?Untrusted(Arena(64)), c: ?Handle(Opt), d: ?unit }",
        "hull Wide[4] { c0: u8, c1: u8, c2: u8, c3: u8, c4: u8, c5: u8, c6: u8, c7: u8, c8: u8, c9: u8, c10: u8, c11: u8, c12: u8, c13: u8, c14: u8, c15: u8, c16: u8, c17: u8, c18: u8, c19: u8, c20: u8, c21: u8, c22: u8, c23: u8, c24: u8, c25: u8, c26: u8, c27: u8, c28: u8, c29: u8 }\naction w(t: mut Wide) { t.c29 = 1 }\nview Wv(t: Wide) { Text(label: \"{t.c29}\") }",
        "view Legacy() { @canvas Chart(data: bad, timestamps: .) @canvas MediaWall(fps: ., speaking: x) }",
    };
    comptime std.debug.assert(cases.len == 29);
    for (0..40) |idx| {
        const src = if (idx < cases.len) cases[idx] else MEGA_IR_SRC[0 .. ((idx - cases.len + 1) * MEGA_IR_SRC.len) / 12];
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        var mod = try ir.lower(gpa, src, &unit);
        defer mod.deinit(gpa);
    }
}

test "M126.4 10x fresh-allocator 32-byte BLAKE3 IR determinism" {
    var baseline: [32]u8 = [_]u8{0} ** 32;
    for (0..10) |iter| {
        var dbg: std.heap.DebugAllocator(.{}) = .init;
        {
            const a = dbg.allocator();
            var unit = try syntax.parseUnit(a, MEGA_IR_SRC);
            defer unit.deinit(a);
            try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
            var mod = try ir.lower(a, MEGA_IR_SRC, &unit);
            defer mod.deinit(a);
            const digest = digestIrModule(&mod);
            if (iter == 0) baseline = digest else try std.testing.expectEqualSlices(u8, &baseline, &digest);
        }
        try std.testing.expectEqual(std.heap.Check.ok, dbg.deinit());
    }
    const hex = std.fmt.bytesToHex(baseline, .lower);
    try std.testing.expectEqualStrings("1a35c9aac085cabed8b09529a72aba50000021e1fd1e52ab4eccc11310069eb6", &hex);
}

test "L1d anti-aliasing column stagger (+384B) applies only to qualifying CPU tables" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Small[512] { a: [512]f32, b: [512]f32, c: [512]f32, d: [512]f32 }
        \\hull ThreeCols[1024] { a: [1024]f32, b: [1024]f32, c: [1024]f32 }
        \\uniform hull Params { a: [1024]f32, b: [1024]f32, c: [1024]f32, d: [1024]f32 }
        \\gpu hull GpuParticles[2048] { x: [2048]f32, y: [2048]f32, vx: [2048]f32, vy: [2048]f32 }
        \\hull Wide1024[1024] { x: [1024]f32, y: [1024]f32, vx: [1024]f32, vy: [1024]f32 }
        \\hull WideVec4[256] { a: [256]Vec4, b: [256]Vec4, c: [256]Vec4, d: [256]Vec4 }
        \\hull Wide16K[16384] { x: [16384]f32, y: [16384]f32, vx: [16384]f32, vy: [16384]f32 }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var mod = try ir.lower(gpa, src, &unit);
    defer mod.deinit(gpa);

    // Non-qualifying tables get 0 stagger bytes.
    for ([_][]const u8{ "Small", "ThreeCols", "Params", "GpuParticles" }) |tname| {
        const tbl = mod.findTable(tname).?;
        try std.testing.expect(!schema.shouldStaggerTable(tbl));
        _ = try verifyTableSoaLayout(gpa, tbl);
        for (tbl.columns.items[1..], tbl.columns.items[0 .. tbl.columns.items.len - 1]) |cur, prev| {
            try std.testing.expectEqual(prev.byte_offset + prev.byte_size, cur.byte_offset);
        }
    }

    // Qualifying wide power-of-2 CPU tables get exact +384B stagger between qualifying columns.
    for ([_][]const u8{ "Wide1024", "WideVec4", "Wide16K" }) |tname| {
        const tbl = mod.findTable(tname).?;
        try std.testing.expect(schema.shouldStaggerTable(tbl));
        _ = try verifyTableSoaLayout(gpa, tbl);
        for (tbl.columns.items[1..], tbl.columns.items[0 .. tbl.columns.items.len - 1]) |cur, prev| {
            try std.testing.expectEqual(prev.byte_offset + prev.byte_size + schema.COLUMN_STAGGER_BYTES, cur.byte_offset);
            try std.testing.expectEqual(@as(u32, 0), schema.COLUMN_STAGGER_BYTES % 16);
        }
    }
    const wv = mod.findTable("WideVec4").?;
    for (wv.columns.items) |c| try std.testing.expectEqual(@as(u32, 0), c.byte_offset % 16);
}
