//! Comprehensive unit tests for `hull-emit-web` (Waves 6–8).
//! Pure Layer 1 test suite: verifies golden examples, multi-route code splitting,
//! `.esm` output format, full-stack `wire`/`query`/`optimistic`/`stream`/`persist`,
//! and zero memory leaks under `std.testing.allocator`.

const std = @import("std");
const syntax = @import("hull_syntax");
const web = @import("root.zig");

fn readExample(gpa: std.mem.Allocator, rel_path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, rel_path, gpa, .limited(1024 * 1024));
}

fn checkJsWithNode(js: []const u8) !void {
    var child = try std.process.spawn(std.testing.io, .{
        .argv = &.{ "node", "--input-type=module", "--check" },
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    errdefer child.kill(std.testing.io);

    if (child.stdin) |*stdin_file| {
        var wbuf: [4096]u8 = undefined;
        var w = stdin_file.writer(std.testing.io, &wbuf);
        try w.interface.writeAll(js);
        try w.interface.flush();
        stdin_file.close(std.testing.io);
        child.stdin = null;
    }

    var err_buf: [2048]u8 = undefined;
    var err_len: usize = 0;
    if (child.stderr) |*ef| {
        var rbuf: [1024]u8 = undefined;
        var r = ef.reader(std.testing.io, &rbuf);
        err_len = r.interface.readSliceShort(&err_buf) catch 0;
    }

    const term = try child.wait(std.testing.io);
    if (term != .exited or term.exited != 0) {
        std.debug.print("node --check failed: {s}\n", .{err_buf[0..err_len]});
        return error.JsSyntaxError;
    }
}

test "golden tests/fixtures/counter.hull: ARIA HTML, atomic CSS, compact SoA JS, node --check, zero leaks" {
    const gpa = std.testing.allocator;
    const src = try readExample(gpa, "tests/fixtures/counter.hull");
    defer gpa.free(src);

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<!DOCTYPE html>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "role=\"region\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "aria-label=\"Counter\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-action=\"0\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<script id=\"__hull\" type=\"application/json\">") != null);

    try std.testing.expect(bundle.atomic_class_count >= 4);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, ":root{") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "[data-theme=\"dark\"]{") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, ".b-sel{") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "!important") == null);

    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "window.__hull") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "Int32Array") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "exportSlab") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "restoreSlab") != null);
    try checkJsWithNode(bundle.js);
}

test "golden tests/fixtures/task_board.hull: template clone, O(1) select, swap_op, containment, node --check" {
    const gpa = std.testing.allocator;
    const src = try readExample(gpa, "tests/fixtures/task_board.hull");
    defer gpa.free(src);

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-window=\"by_priority\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-slots=\"24\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "contain:strict;will-change:transform") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, ".b-done{") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, ".b-p0{") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-theme-toggle") == null);

    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "createElement('template')") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "cloneNode(true)") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "translate3d(0,") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "slotToPool") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "dirtySwapA") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "sortScratch") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "pool:32") != null);
    // Zero dataset proxy writes inside hot row patcher
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "dataset.slabSlot") == null);
    try checkJsWithNode(bundle.js);
}

test "golden tests/fixtures/styled_controls.hull: deduplicated CSS, dark theme, top-layer overlays, node --check" {
    const gpa = std.testing.allocator;
    const src = try readExample(gpa, "tests/fixtures/styled_controls.hull");
    defer gpa.free(src);

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);

    var css_check = try web.emit_css.emitCss(gpa, src, &unit);
    defer css_check.deinit(gpa);
    try std.testing.expect(css_check.total_rule_count > css_check.unique_class_count);
    try std.testing.expect(css_check.dark_token_count >= 11);

    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<dialog class=\"b") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<div popover=\"manual\" hidden class=\"b") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "--danger:#7f1d1d;") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "prefers-reduced-motion: reduce") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "showModal") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "showPopover") != null);
    try checkJsWithNode(bundle.js);
}

test "golden tests/fixtures/telemetry_ring.hull: ring bitmask & lru touch slab, node --check" {
    const gpa = std.testing.allocator;
    const src = try readExample(gpa, "tests/fixtures/telemetry_ring.hull");
    defer gpa.free(src);

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);

    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "TABLES[\"Alerts\"]") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "TABLES[\"ThumbCache\"]") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "lruTouch") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "t.meta[4]&t.meta[5]") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "touchSlot") != null);
    try checkJsWithNode(bundle.js);
}

test "empty source and XSS HTML escaping safety" {
    const gpa = std.testing.allocator;
    var empty_unit = try syntax.parseUnit(gpa, "");
    defer empty_unit.deinit(gpa);
    var empty_bundle = try web.emitWebBundle(gpa, "", &empty_unit);
    defer empty_bundle.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, empty_bundle.html, "<!DOCTYPE html>") != null);
    try std.testing.expect(std.mem.indexOf(u8, empty_bundle.js, "window.__hull") != null);
    try checkJsWithNode(empty_bundle.js);

    const xss_src =
        \\hull S { v: i32 }
        \\view V(s: S) {
        \\  @dom Stack(label: "A <script> & B", role: Main) {
        \\    Text(label: "Msg", role: Status, value: "<img src=x>")
        \\  }
        \\}
    ;
    var xss_unit = try syntax.parseUnit(gpa, xss_src);
    defer xss_unit.deinit(gpa);
    var xss_bundle = try web.emitWebBundle(gpa, xss_src, &xss_unit);
    defer xss_bundle.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, xss_bundle.html, "A &lt;script&gt; &amp; B") != null);
    try std.testing.expect(std.mem.indexOf(u8, xss_bundle.html, "&lt;img src=x&gt;") != null);
}

test "multi-route code splitting, modulepreload, budgets, manifest_json, and .esm format" {
    const gpa = std.testing.allocator;
    const src =
        \\enum Tab { Info Logs }
        \\hull AppState[64] { active: u8 }
        \\wire Api {
        \\  base_url: "/api"
        \\  get get_item "/items/:id" (id: u32) -> [64]AppState
        \\}
        \\query ItemDetail(id: u32) from Api.get_item -> AppState {
        \\  @stale(10s)
        \\  @dedupe
        \\}
        \\view HomeView(s: AppState) {
        \\  @dom Stack(role: Main, label: "Home") { Heading(label: "Home") }
        \\}
        \\view DetailView(s: AppState) {
        \\  @dom Stack(role: Main, label: "Detail") { Heading(label: "Detail") }
        \\}
        \\route "/" { view: HomeView, chunk: "home", budget: 8KB }
        \\route "/items/:id" {
        \\  params { id: u32 }
        \\  search { tab: ?Tab }
        \\  preload: ItemDetail
        \\  view: DetailView
        \\  chunk: "detail"
        \\  budget: 128B
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);

    var app_b = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .app });
    defer app_b.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 2), app_b.chunks.len);
    try std.testing.expect(std.mem.startsWith(u8, app_b.chunks[0].name, "route-home."));
    try std.testing.expect(std.mem.endsWith(u8, app_b.chunks[0].name, ".js"));
    try std.testing.expect(!app_b.chunks[0].over_budget);
    // 128B tight budget triggers over_budget = true
    try std.testing.expect(app_b.chunks[1].over_budget);

    try std.testing.expect(std.mem.indexOf(u8, app_b.html, "<link rel=\"modulepreload\" href=\"./route-home.") != null);
    try std.testing.expect(std.mem.indexOf(u8, app_b.html, "<script type=\"module\" src=\"./app.js\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, app_b.manifest_json, "\"routes\":[") != null);
    try std.testing.expect(std.mem.indexOf(u8, app_b.manifest_json, "\"over_budget\":true") != null);
    try std.testing.expect(std.mem.indexOf(u8, app_b.js, "Promise.all([pPreload,pChunk])") != null);
    try checkJsWithNode(app_b.js);
    for (app_b.chunks) |ch| try checkJsWithNode(ch.content);

    var esm_b = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer esm_b.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, esm_b.js, "export const manifest=") != null);
    try std.testing.expect(std.mem.indexOf(u8, esm_b.js, "export const routes=ROUTES,queries=QUERIES,actions=ACTIONS;") != null);
    try std.testing.expect(std.mem.indexOf(u8, esm_b.js, "export{mount,buf,s,") != null);
    try checkJsWithNode(esm_b.js);
}

test "full-stack wire + query + optimistic + stream + persist emits valid JS passing node --check" {
    const gpa = std.testing.allocator;
    const src =
        \\enum FilterMode { All Active Done }
        \\hull Tasks[256, lru] persist {
        \\  filter: FilterMode
        \\  selected: ?Handle(Tasks)
        \\  done_flags: [256]u8
        \\  priority: [256]u8
        \\  title_off: [256]u32
        \\  title_len: [256]u16
        \\  titles: Untrusted(Arena(4096))
        \\  index active where done_flags == 0
        \\  index by_priority on (priority asc)
        \\  derived active_count: u16 = count(active)
        \\}
        \\wire Api {
        \\  base_url: "/api"
        \\  get list_tasks "/tasks" (limit: u16) -> [256]Tasks @idempotent
        \\  post toggle_task "/tasks/:id/toggle" (id: u32) -> unit
        \\  ws events "/ws/tasks" -> TaskEvent
        \\}
        \\query AllTasks(org_id: u32) from Api.list_tasks -> Tasks {
        \\  key_by: id
        \\  @stale(30s)
        \\  @gc(5m)
        \\  @dedupe
        \\  @retry(3)
        \\  @revalidate
        \\  @cursor(next_cursor)
        \\}
        \\stream TaskEvents from Api.events -> Tasks {
        \\  decode: TaskEvent
        \\  @batch(1r)
        \\  @reconnect(500ms)
        \\}
        \\action rollback_toggle(tasks: mut Tasks) effects pure {
        \\  tasks.done_flags[0] ^= 1
        \\}
        \\action toggle_done(tasks: mut Tasks, row: Handle(Tasks))
        \\  optimistic
        \\  effects Api.toggle_task @serial(row.slot) on_err: rollback_toggle
        \\{
        \\  tasks.done_flags[row.slot] ^= 1
        \\}
        \\action clear_batch(tasks: mut Tasks, n: u16) effects pure {
        \\  for i in 0..n {
        \\    tasks.done_flags[i] = 0
        \\  }
        \\}
        \\view TaskBoard(tasks: Tasks) {
        \\  @dom Stack(dir: Col, role: Main, label: "Tasks") {
        \\    Heading(label: "Tasks ({tasks.active_count} active)")
        \\    when tasks.filter == FilterMode.Active {
        \\      Badge(label: "Filtered")
        \\    }
        \\    each row in tasks.by_priority @window(slots: 24, overscan: 4, row_height: 40px) {
        \\      Stack(dir: Row, selected: tasks.selected == some(row)) {
        \\        Button(action: toggle_done(row), label: "Toggle")
        \\      }
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    // Direct-to-SoA decoder + wire + query + stream + optimistic + persist
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "const DECODERS={") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "Number.isFinite") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "const WIRE={") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "Q_IDLE=0,Q_LOADING=1,Q_READY=2,Q_STALE=3,Q_ERROR=4") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "fetchNext(") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "requestAnimationFrame(drain)") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "const MUT_CAP=64") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "function _rebase(") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "dispatchOptimistic") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "savePersist") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "loadPersist") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "pendingCount") != null);
    try checkJsWithNode(bundle.js);
}

fn evalJsWithNode(gpa: std.mem.Allocator, module_js: []const u8, test_tail: []const u8) !void {
    const combined = try std.fmt.allocPrint(gpa, "{s}\n{s}\n", .{ module_js, test_tail });
    defer gpa.free(combined);
    var child = try std.process.spawn(std.testing.io, .{
        .argv = &.{ "node", "--input-type=module" },
        .stdin = .pipe,
        .stdout = .pipe,
        .stderr = .pipe,
    });
    errdefer child.kill(std.testing.io);
    if (child.stdin) |*sf| {
        var wbuf: [4096]u8 = undefined;
        var w = sf.writer(std.testing.io, &wbuf);
        try w.interface.writeAll(combined);
        try w.interface.flush();
        sf.close(std.testing.io);
        child.stdin = null;
    }
    var err_buf: [2048]u8 = undefined;
    var err_len: usize = 0;
    if (child.stderr) |*ef| {
        var rbuf: [1024]u8 = undefined;
        var r = ef.reader(std.testing.io, &rbuf);
        err_len = r.interface.readSliceShort(&err_buf) catch 0;
    }
    const term = try child.wait(std.testing.io);
    if (term != .exited or term.exited != 0) {
        std.debug.print("node runtime test failed: {s}\n", .{err_buf[0..err_len]});
        return error.JsRuntimeError;
    }
}

test "live Node execution: ui.commit CAS/dryRun, swap_rows O(1), HMR slab export/restore, radix router" {
    const gpa = std.testing.allocator;
    const tb_src = try readExample(gpa, "tests/fixtures/task_board.hull");
    defer gpa.free(tb_src);
    var tb_unit = try syntax.parseUnit(gpa, tb_src);
    defer tb_unit.deinit(gpa);
    var tb_b = try web.emitWebBundleOpts(gpa, tb_src, &tb_unit, .{ .format = .esm });
    defer tb_b.deinit(gpa);

    try evalJsWithNode(gpa, tb_b.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\assert(ingest(s, [{done_flags:0,priority:2},{done_flags:1,priority:0}]) === 2, 'ingest');
        \\const q0 = ui.query();
        \\assert(typeof q0.rev === 'number', 'q0.rev');
        \\assert(ui.commit(0, 12, 999999, false).error === 'E_REV_MISMATCH', 'stale rev');
        \\const dry = ui.commit('toggle_done', {slot:0}, q0.rev, true);
        \\assert(dry.ok && dry.dryRun && s.done_flags[0] === 0 && s.state_rev === q0.rev, 'dryRun');
        \\const snap = hmr.exportSlab();
        \\const c1 = ui.commit('swap_rows', {a:0, b:1}, q0.rev, false);
        \\assert(c1.ok && s.order[0] === 1 && s.order[1] === 0, 'swap_rows');
        \\assert(hmr.restoreSlab(snap) && s.order[0] === 0 && s.order[1] === 1, 'hmr restore');
    );
}

test "modern focus-visible base CSS, dialog viewport cap, and translucent ring + ring_offset lowering" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  bg: #ffffff
        \\  fg: #09090b
        \\  ring: #2563eb
        \\  dark {
        \\    bg: #09090b
        \\    fg: #fafafa
        \\    ring: #60a5fa
        \\  }
        \\}
        \\style ActionBtn {
        \\  cursor: Pointer
        \\  focus_visible {
        \\    outline: None
        \\    ring_offset: 2px Ui.bg
        \\    ring: 2px Ui.ring
        \\  }
        \\}
        \\style DefaultRingBtn {
        \\  cursor: Pointer
        \\  focus_visible {
        \\    outline: None
        \\    ring: 3px
        \\  }
        \\}
        \\hull S { n: u8 }
        \\view V(s: S) uses Ui { @dom Stack(role: Main, label: "App") { Button(style: ActionBtn, label: "Go") } }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var css_out = try web.emit_css.emitCss(gpa, src, &unit);
    defer css_out.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, css_out.css, ":focus-visible{outline:2px solid var(--ring,#18181b);outline-offset:2px}\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, css_out.css, "input:focus-visible,textarea:focus-visible,select:focus-visible{outline:none;border-color:var(--ring,#18181b);box-shadow:0 0 0 3px color-mix(in srgb,var(--ring,#18181b) 24%,transparent)}\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, css_out.css, "dialog{max-width:calc(100vw - 24px);box-sizing:border-box}\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, css_out.css, ":focus-visible{--b-ring-off:2px;--b-ring-off-c:var(--bg)}\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, css_out.css, ":focus-visible{box-shadow:0 0 0 var(--b-ring-off,0px) var(--b-ring-off-c,transparent),0 0 0 calc(2px + var(--b-ring-off,0px)) color-mix(in srgb,var(--ring) 32%,transparent),inset 0 0 0 1px var(--ring)}\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, css_out.css, ":focus-visible{box-shadow:0 0 0 var(--b-ring-off,0px) var(--b-ring-off-c,transparent),0 0 0 calc(3px + var(--b-ring-off,0px)) color-mix(in srgb,var(--ring) 32%,transparent),inset 0 0 0 1px var(--ring)}\n") != null);
}
