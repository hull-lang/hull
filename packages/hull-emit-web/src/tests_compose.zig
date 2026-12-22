//! Tests for 250k+ Row SoA Scaling, Generic Enum Column Lookup, Zero-Overhead Inline `view`
//! Composition + `Slot()`, Semantic HTML Primitives, and `@canvas Canvas` Placeholders (`tests_compose.zig`).

const std = @import("std");
const syntax = @import("hull_syntax");
const web = @import("root.zig");
const hot = @import("tests_hotpath.zig");

test "250k-row @window scaling: Uint32Array order/activeIdx/sortScratch, Int32Array slotToPool, generic enum lookup, scroll to 249,990" {
    const gpa = std.testing.allocator;
    const src =
        \\enum FilterMode { All Active }
        \\enum TicketStatus { Open InProgress Blocked Closed }
        \\hull BigGrid[250000] {
        \\  filter: FilterMode
        \\  selected: ?Handle(BigGrid)
        \\  row_id: [250000]u32
        \\  status: [250000]TicketStatus
        \\  done_flags: [250000]u8
        \\  title: [250000]Str
        \\  index active where done_flags == 0
        \\  index by_status on (status asc, row_id asc)
        \\  derived active_count: u32 = count(active)
        \\}
        \\action select_row(rows: mut BigGrid, row: Handle(BigGrid)) effects pure { rows.selected = some(row) }
        \\action swap_rows(rows: mut BigGrid, a: u32, b: u32) effects pure {
        \\  let tmp = rows.order[a]
        \\  rows.order[a] = rows.order[b]
        \\  rows.order[b] = tmp
        \\}
        \\action sort_status(rows: mut BigGrid) effects pure { sort(rows.by_status) }
        \\view BigGridApp(rows: BigGrid) { @dom Stack(dir: Col, role: Main, label: "BigGrid") {
        \\  each row in rows.by_status @window(slots: 24, overscan: 4, row_height: 40px) {
        \\    Stack(dir: Row, role: ListItem, selected: rows.selected == some(row)) {
        \\      Text(label: "#{row.id}") Text(value: rows.title[row.slot]) Badge(value: rows.status[row.slot]) Button(action: select_row(row), label: "Select")
        \\    }
        \\  }
        \\} }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);

    // 32-bit index arrays for 250k capacity + 32-bit slotToPool + 32-bit counting sort scratch
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "order:new Uint32Array(") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "activeIdx:new Uint32Array(") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "sortScratch:new Uint32Array(") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "const slotToPool=new Int32Array(ws.cap);") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "const _cnt=new Uint32Array(256);") != null);
    // Generic enum table from ir.enums (zero hardcoded domain tables)
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "const _E1=[\"Open\",\"InProgress\",\"Blocked\",\"Closed\"];") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "_PRIO") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "_SEV") == null);

    try hot.evalJsWithNode(gpa, hot.mock_dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\const winEl = document.createElement('div'); winEl.setAttribute('data-hull-window', 'by_status'); _docRoot.appendChild(winEl);
        \\const N = 250000;
        \\assert(s.order instanceof Uint32Array && s.activeIdx instanceof Uint32Array && s.sortScratch instanceof Uint32Array, '32-bit index arrays');
        \\const row_id = new Uint32Array(N), status = new Uint8Array(N), done_flags = new Uint8Array(N), title = new Array(N);
        \\for (let i = 0; i < N; i++) { row_id[i] = i + 1; status[i] = i & 3; done_flags[i] = i & 1; title[i] = 'Row ' + i; }
        \\assert(ingestSoA(s, { row_id, status, done_flags, title }, N) === N && s.order[249990] === 249990, 'ingestSoA 250k');
        \\mount(_docRoot);
        \\const spacer = winEl.firstChild, inner = spacer.firstChild;
        \\assert(spacer.style.height === '10000000px' && inner.children[0].children[0].firstChild.data === '#1' && inner.children[0].children[2].firstChild.data === 'Open', '250k initial window');
        \\winEl.scrollTop = 249990 * 40; winEl.listeners.scroll[0]();
        \\let found = -1; for (let pi = 0; pi < inner.children.length; pi++) if (inner.children[pi].children[0].firstChild.data === '#249991') { found = pi; break; }
        \\assert(found >= 0 && inner.children[found].children[1].firstChild.data === 'Row 249990' && inner.children[found].children[2].firstChild.data === 'Blocked', 'row 249990 rendered');
        \\dispatch(0, { slot: 249990 }); assert(inner.children[found].getAttribute('aria-selected') === 'true', 'row 249990 selected via slotToPool');
        \\dispatch(1, { a: 0, b: 249990 }); assert(s.order[0] === 249990 && s.order[249990] === 0, 'swap_rows 32-bit exact');
        \\dispatch(2, null); assert(s.status[s.order[0]] === 0 && s.status[s.order[249999]] === 3, '250k counting sort endpoints');
    );
}

test "zero-overhead inline view composition, Slot() splicing, nested params, root-only rendering, and cycle guard" {
    const gpa = std.testing.allocator;
    const src =
        \\hull State { count: u32 }
        \\view Card(title: Str) { Section { Heading(label: title) Slot() } }
        \\view Panel(heading: Str) { Card(title: heading) { Slot() } }
        \\view App(s: State) { @dom Stack(dir: Col, role: Main, label: "App") { Panel(heading: "Overview") { Text(value: "Body copy") } } }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    // Entry view is App (not helper Card/Panel)
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-view=\"App\"") != null);
    // Zero wrapper <div> around Card/Panel: <section> sits directly inside <main>
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "role=\"main\" aria-label=\"App\">\n      <section>\n        <h2>Overview</h2>\n        <span>Body copy</span>\n      </section>\n    </main>") != null);
    // Helper views are NOT duplicated at top level: only one <section> and one <h2>Overview</h2>
    const first_sec = std.mem.indexOf(u8, bundle.html, "<section>").?;
    try std.testing.expect(std.mem.indexOfPos(u8, bundle.html, first_sec + 1, "<section>") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<h2>title</h2>") == null);

    // Cycle/depth guard terminates cleanly on recursive view
    const rec_src =
        \\hull S { x: u32 }
        \\view Loop(s: S) { Section { Loop(s: s) } }
    ;
    var rec_unit = try syntax.parseUnit(gpa, rec_src);
    defer rec_unit.deinit(gpa);
    var rec_bundle = try web.emitWebBundle(gpa, rec_src, &rec_unit);
    defer rec_bundle.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, rec_bundle.html, "<section>") != null);
}

test "semantic HTML primitives, standard pass-through attributes, and @canvas Canvas placeholder without mark leaks" {
    const gpa = std.testing.allocator;
    const src =
        \\hull FormState { accepted: bool, busy: bool, menu_open: bool, volume: u32 }
        \\action submit(s: mut FormState) effects pure { s.volume += 1 }
        \\action toggle_accept(s: mut FormState) effects pure { s.accepted = not s.accepted }
        \\view PrimitivesDemo(s: FormState) {
        \\  @dom Stack(dir: Col, role: Main, label: "Form") {
        \\    Nav(label: "Main nav") { Button(action: submit, label: "Go", behavior: PressBehavior, motion: Spring) }
        \\    Label(for: "email-in", label: "Email")
        \\    Input(id: "email-in", type: "email", placeholder: "you@example.com", value: s.volume, disabled: s.busy, label: "Email address", action: submit, aria_describedby: "email-hint", data_testid: "email-field", behavior: FieldBehavior, motion: FadeIn)
        \\    Textarea(placeholder: "Add notes", value: "Hello", label: "Notes")
        \\    Checkbox(label: "Accept", checked: s.accepted, action: toggle_accept)
        \\    Switch(label: "Alerts", checked: true, action: toggle_accept)
        \\    Slider(label: "Volume", min: 0, max: 100, step: 5, value: 42)
        \\    Select(label: "Region", placeholder: "Pick region", open: s.menu_open) { Text(role: Option, value: "US-West") }
        \\    Combobox(label: "Filter", open: false) { Text(role: Option, value: "Alpha") }
        \\    Separator(orientation: Vertical) Progress(label: "Upload", value: 65) Avatar(label: "User avatar", fallback: "UA")
        \\    Table(label: "Metrics") { Text(role: Row, value: "Row 1") }
        \\    @canvas Canvas(label: "Telemetry sparkline", role: Img, data_chart: "cpu") { Rect(x: 0, y: 0) Path(d: "M0 0 L10 10") MediaQuad(slot: 0) }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    // Core UI primitives
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<nav aria-label=\"Main nav\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-behavior=\"PressBehavior\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-motion=\"Spring\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<label for=\"email-in\">Email</label>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<input type=\"email\" placeholder=\"you@example.com\" aria-label=\"Email address\" aria-disabled=\"false\" data-hull-disabled=\"busy\" data-hull-input=\"volume\" data-hull-action=\"0\" id=\"email-in\" aria-describedby=\"email-hint\" data-testid=\"email-field\" data-hull-behavior=\"FieldBehavior\" data-hull-motion=\"FadeIn\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<textarea placeholder=\"Add notes\" aria-label=\"Notes\" data-hull-input=\"1\">Hello</textarea>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<button type=\"button\" role=\"checkbox\" aria-checked=\"false\" data-hull-checked=\"accepted\" aria-label=\"Accept\" data-hull-action=\"1\">Accept</button>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<button type=\"button\" role=\"switch\" aria-checked=\"true\" aria-label=\"Alerts\" data-hull-action=\"1\">Alerts</button>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<div role=\"slider\" tabindex=\"0\" aria-valuemin=\"0\" aria-valuemax=\"100\" aria-valuenow=\"42\" aria-label=\"Volume\" min=\"0\" max=\"100\" step=\"5\"></div>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<button type=\"button\" role=\"combobox\" aria-expanded=\"false\" data-hull-expanded=\"menu_open\" aria-haspopup=\"listbox\" aria-label=\"Region\">Pick region</button>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<div role=\"listbox\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<div role=\"separator\" aria-orientation=\"vertical\"></div>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<div role=\"progressbar\" aria-valuemin=\"0\" aria-valuemax=\"100\" aria-valuenow=\"65\" aria-label=\"Upload\"></div>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<span role=\"img\" aria-label=\"User avatar\">UA</span>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<div role=\"table\" aria-label=\"Metrics\">") != null);

    // @canvas Canvas placeholder emits <canvas data-hull-gpu="0" ...> without leaking internal GPU marks
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<canvas data-hull-gpu=\"0\" role=\"img\" aria-label=\"Telemetry sparkline\" tabindex=\"0\" data-chart=\"cpu\"></canvas>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "Rect") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "Path") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "MediaQuad") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "M0 0 L10 10") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "[role=\"slider\"]{background-image:linear-gradient(") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "[hidden][hidden]{display:none}") != null);
}

test "variant-wins atomic CSS dedup, extended CSS props/keywords, and u16 radix sort" {
    const gpa = std.testing.allocator;
    const src =
        \\theme T {
        \\  border: #e4e4e7
        \\  surface: #ffffff
        \\  fg: #09090b
        \\}
        \\enum Kind { Primary Outline }
        \\style Btn(k: Kind) uses T {
        \\  border: 1px Solid Transparent
        \\  white_space: NoWrap
        \\  shrink: 0
        \\  justify: Center
        \\  match k {
        \\    Kind.Primary => { bg: T.fg }
        \\    Kind.Outline => {
        \\      bg: T.surface
        \\      border: 1px Solid T.border
        \\    }
        \\  }
        \\}
        \\style Row uses T {
        \\  wrap: Wrap
        \\  border_top: 1px Solid T.border
        \\  text_align: Left
        \\  bottom: 0px
        \\  right: 0px
        \\}
        \\hull Items[1024] { latency: [1024]u16, index by_lat on (latency asc) }
        \\action sort_lat(it: mut Items) effects pure { sort(it.by_lat) }
        \\view App(it: Items) uses T {
        \\  @dom Stack(style: Row) { Button(id: "out", label: "Out", justify: Between, min_w: 180px, style: Btn(Kind.Outline)) }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var css = try web.emit_css.emitCss(gpa, src, &unit);
    defer css.deinit(gpa);
    const transp_id = css.lookupClass(.none, "border:1px solid transparent").?;
    const solid_id = css.lookupClass(.none, "border:1px solid var(--border)").?;
    const center_id = css.lookupClass(.none, "justify-content:center").?;
    const between_id = css.lookupClass(.none, "justify-content:space-between").?;

    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    // Extended properties & keywords emitted
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "white-space:nowrap") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "flex-shrink:0") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "flex-wrap:wrap") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "border-top:1px solid var(--border)") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "text-align:left") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "bottom:0px") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "right:0px") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "!important") == null);

    // Variant border & inline justify win cleanly over base declarations
    const root_pos = std.mem.indexOf(u8, bundle.html, "data-hull-view=\"App\"").?;
    const btn_pos = std.mem.indexOfPos(u8, bundle.html, root_pos, "<button").?;
    const btn_end = std.mem.indexOfPos(u8, bundle.html, btn_pos, ">").?;
    const btn_tag = bundle.html[btn_pos..btn_end];
    var b1: [16]u8 = undefined; var b2: [16]u8 = undefined; var b3: [16]u8 = undefined; var b4: [16]u8 = undefined;
    try std.testing.expect(std.mem.indexOf(u8, btn_tag, std.fmt.bufPrint(&b1, "b{d}", .{solid_id}) catch unreachable) != null);
    try std.testing.expect(std.mem.indexOf(u8, btn_tag, std.fmt.bufPrint(&b2, "b{d}", .{transp_id}) catch unreachable) == null);
    try std.testing.expect(std.mem.indexOf(u8, btn_tag, std.fmt.bufPrint(&b3, "b{d}", .{between_id}) catch unreachable) != null);
    try std.testing.expect(std.mem.indexOf(u8, btn_tag, std.fmt.bufPrint(&b4, "b{d}", .{center_id}) catch unreachable) == null);

    // 1-pass bounded counting sort + 2-pass LSD radix sort fallback for Uint16Array
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "instanceof Uint16Array") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "_cnt12") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "v>>>8") != null);
}

test "u16 1-pass counting (<4096) & 2-pass radix (>=4096), lazy _activeStale rebuild, fast ingestSoA, and O(1) DIRTY_SELECT short-circuit" {
    const gpa = std.testing.allocator;
    const src =
        \\enum FilterMode { All Active }
        \\hull Ev[2048] {
        \\  filter: FilterMode
        \\  selected: ?Handle(Ev)
        \\  latency_ms: [2048]u16
        \\  done_flags: [2048]u8
        \\  index active where done_flags == 0
        \\  index by_lat on (latency_ms asc)
        \\  derived active_count: u32 = count(active)
        \\}
        \\action select_row(e: mut Ev, row: Handle(Ev)) effects pure { e.selected = some(row) }
        \\action set_filter(e: mut Ev, mode: FilterMode) effects pure { e.filter = mode }
        \\action sort_lat(e: mut Ev) effects pure { sort(e.by_lat) }
        \\view App(e: Ev) {
        \\  @dom Stack(role: Main, label: "Ev") {
        \\    Text(value: e.active_count)
        \\    Button(action: set_filter(FilterMode.Active), pressed: e.filter == FilterMode.Active, label: "Active")
        \\    when e.filter == FilterMode.Active { Badge(label: "Filtered") }
        \\    each row in e.by_lat @window(slots: 8, overscan: 2, row_height: 32px) {
        \\      Stack(role: ListItem, selected: e.selected == some(row)) { Text(label: "{row.latency_ms} ms") Button(action: select_row(row), label: "Sel") }
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "gen.fill(1,0,len)") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "if(!f&&(m&WIN.selBit)&&!(m&~WIN.selBit)){patchWindow(m,!1);") != null);

    try hot.evalJsWithNode(gpa, hot.mock_dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\const _oQ = _docRoot.constructor.prototype.querySelectorAll;
        \\_docRoot.constructor.prototype.querySelectorAll = function(sel) { const m = sel.match(/^\[([^\]]+)\]$/); if (!m) return _oQ.call(this, sel); const out = [], w = n => { for (const c of n.children) { if (c.nodeType !== 3 && m[1] in c.attrs) out.push(c); if (c.nodeType !== 3) w(c); } }; w(this); return out; };
        \\const bindEl = document.createElement('span'); bindEl.setAttribute('data-hull-bind', 'active_count');
        \\const prEl = document.createElement('button'); prEl.setAttribute('data-hull-pressed', 'filter==1');
        \\const whEl = document.createElement('div'); whEl.setAttribute('data-hull-when', 'filter==1');
        \\const winEl = document.createElement('div'); winEl.setAttribute('data-hull-window', 'by_lat');
        \\for (const x of [bindEl, prEl, whEl, winEl]) _docRoot.appendChild(x);
        \\const N = 1000, lat = new Uint16Array(N), done = new Uint8Array(N); let expAct = 0;
        \\for (let i = 0; i < N; i++) { lat[i] = (i * 997) % 3000; done[i] = i % 3 === 0 ? 1 : 0; if (!done[i]) expAct++; }
        \\assert(ingestSoA(s, { latency_ms: lat, done_flags: done }, N) === N && s.gen[0] === 1 && s.gen[N - 1] === 1 && s._activeStale === 1 && s.meta[7] === expAct, 'fast ingestSoA');
        \\mount(_docRoot);
        \\dispatch(2, null); assert(s._activeStale === 1, 'sortIndex deferred activeIdx');
        \\for (let i = 1; i < N; i++) assert(s.latency_ms[s.order[i - 1]] <= s.latency_ms[s.order[i]], '1-pass <4096 order');
        \\dispatch(1, 1); assert(s._activeStale === 0 && s.meta[7] === expAct && !whEl.hidden && prEl.getAttribute('aria-pressed') === 'true', 'filter rebuild');
        \\for (let i = 1; i < expAct; i++) assert(s.done_flags[s.activeIdx[i]] === 0 && s.latency_ms[s.activeIdx[i - 1]] <= s.latency_ms[s.activeIdx[i]], 'active sorted');
        \\dispatch(1, 0); s.latency_ms[5] = 60000; s.latency_ms[7] = 4096; dispatch(2, null);
        \\assert(s.latency_ms[s.order[N - 1]] === 60000 && s.latency_ms[s.order[0]] <= 4096, '2-pass radix >=4096');
        \\for (let i = 1; i < N; i++) assert(s.latency_ms[s.order[i - 1]] <= s.latency_ms[s.order[i]], '2-pass order');
        \\let swept = 0; const origSet = prEl.setAttribute.bind(prEl); prEl.setAttribute = (...a) => { swept++; return origSet(...a); };
        \\dispatch(0, { slot: s.order[0] }); dispatch(0, { slot: s.order[1] });
        \\assert(swept === 0 && winEl.firstChild.firstChild.children[1].getAttribute('aria-selected') === 'true', 'DIRTY_SELECT O(1) short-circuit');
    );
}

test "multi-route navigation (to:, route-link/view/section) and tree-shaken Hitch boundary (counter < 3050 B)" {
    const gpa = std.testing.allocator;
    const c_src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/counter.hull", gpa, .limited(64 * 1024));
    defer gpa.free(c_src);
    var c_unit = try syntax.parseUnit(gpa, c_src);
    defer c_unit.deinit(gpa);
    var c_bundle = try web.emitWebBundle(gpa, c_src, &c_unit);
    defer c_bundle.deinit(gpa);
    try std.testing.expect(c_bundle.js.len < 3050);
    try std.testing.expect(std.mem.indexOf(u8, c_bundle.js, "__hullHitch") == null);

    const src =
        \\hitch MapWidget { props { zoom: u32 } }
        \\hull S { x: u32 }
        \\view Home(s: S) { @dom Stack(role: Main, label: "Home") {
        \\  Nav(label: "Nav") { Button(to: "/", label: "Home") Link(to: "/map", label: "Map") }
        \\  Section(data_hull_route_section: "/") { Text(value: "Overview") }
        \\  Section(data_hull_route_section: "/map") { Hitch(name: "ChartEmbed", mode: "live", count: 4) MapWidget(zoom: 12, label: "City map") }
        \\} }
        \\view Details(s: S) { @dom Stack(role: Main, label: "Details") { Text(value: "Details") } }
        \\route "/" { view: Home }
        \\route "/map" { view: Home }
        \\route "/details" { view: Details }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var b = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer b.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, b.html, "data-hull-route-link=\"/\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, b.html, "<a href=\"/map\" aria-label=\"Map\" data-hull-route-link=\"/map\">Map</a>") != null);
    try std.testing.expect(std.mem.indexOf(u8, b.html, "<div data-hull-hitch=\"ChartEmbed\" data-hull-hitch-props=\"{&quot;mode&quot;:&quot;live&quot;,&quot;count&quot;:4}\"></div>") != null);
    try std.testing.expect(std.mem.indexOf(u8, b.html, "<div data-hull-hitch=\"MapWidget\" data-hull-hitch-props=\"{&quot;zoom&quot;:12}\" aria-label=\"City map\"></div>") != null);
    try std.testing.expect(std.mem.indexOf(u8, b.css, "[data-hull-route-link][aria-current=\"page\"]") != null);

    try hot.evalJsWithNode(gpa, hot.mock_dom_prelude, b.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\const P = _docRoot.constructor.prototype; P.removeAttribute = function(k) { delete this.attrs[k]; };
        \\P.closest = function(sel) { const m = sel.match(/^\[([^\]]+)\]$/); let cur = this; while (cur) { if (m && m[1] in cur.attrs) return cur; cur = cur.parentNode; } return null; };
        \\const _oA = P.appendChild; P.appendChild = function(c) { c.parentNode = this; return _oA.call(this, c); };
        \\const _oQ = P.querySelectorAll; P.querySelectorAll = function(sel) { const m = sel.match(/^\[([^\]]+)\]$/); if (!m) return _oQ.call(this, sel); const out = [], w = n => { for (const c of n.children) { if (c.nodeType !== 3 && m[1] in c.attrs) out.push(c); if (c.nodeType !== 3) w(c); } }; w(this); return out; };
        \\globalThis.location = { protocol: 'https:', pathname: '/demos/command-center/index.html', search: '', hash: '' };
        \\const mk = (t, a) => { const e = document.createElement(t); for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); _docRoot.appendChild(e); return e; };
        \\const bHome = mk('button', { 'data-hull-route-link': '/' }), bMap = mk('button', { 'data-hull-route-link': '/map' }), bDet = mk('button', { 'data-hull-route-link': '/details' });
        \\const vHome = mk('section', { 'data-hull-route-view': 'Home' }), vDet = mk('section', { 'data-hull-route-view': 'Details' }); vDet.hidden = true;
        \\const sHome = mk('section', { 'data-hull-route-section': '/' }), sMap = mk('section', { 'data-hull-route-section': '/map' });
        \\mk('div', { 'data-hull-hitch': 'MapWidget', 'data-hull-hitch-props': '{"zoom":12}' });
        \\let mounted = 0, unmounted = 0, gotZoom = 0;
        \\globalThis.__hullHitch.register('MapWidget', (el, props) => { mounted++; gotZoom = props.zoom; return () => { unmounted++; }; });
        \\mount(_docRoot);
        \\assert(mounted === 1 && gotZoom === 12 && s.x[0] === 0 && bHome.getAttribute('aria-current') === 'page' && !sHome.hidden && !sMap.hidden, 'boot');
        \\_docRoot.listeners.click[0]({ target: bMap, preventDefault() {} });
        \\assert(globalThis.location.hash === '#/map' && bMap.getAttribute('aria-current') === 'page' && bHome.getAttribute('aria-current') === null && sHome.hidden && !sMap.hidden, 'section click');
        \\_docRoot.listeners.click[0]({ target: bDet, preventDefault() {} });
        \\assert(bDet.getAttribute('aria-current') === 'page' && vHome.hidden && !vDet.hidden, 'view click');
        \\globalThis.__hullHitch.unmountAll(); assert(unmounted === 1, 'hitch unmountAll');
    );
}

test "regression: sorted @window row Toggle sends real row_id & version, unwraps {task}, syncs .b-done on recycle & filter" {
    const gpa = std.testing.allocator;
    const src =
        \\enum FilterMode { All Active }
        \\enum Priority { Critical High Normal Low }
        \\hull Tasks[64] {
        \\  filter: FilterMode
        \\  row_id: [64]u32, version: [64]u16, priority: [64]Priority, done_flags: [64]u8, title: [64]Str
        \\  index active where done_flags == 0
        \\  index by_priority on (priority asc, row_id asc)
        \\  derived active_count: u16 = count(active)
        \\}
        \\wire Api { base_url: "/api", post toggle_task "/tasks/:id/toggle" (id: u32) -> Tasks @idempotent }
        \\action set_filter(t: mut Tasks, mode: FilterMode) effects pure { t.filter = mode }
        \\action sort_priority(t: mut Tasks) effects pure { sort(t.by_priority) }
        \\action toggle_task(t: mut Tasks, row: Handle(Tasks)) effects Api.toggle_task @serial(by: row) { optimistic { t.done_flags[row.slot] ^= 1 } }
        \\view App(t: Tasks) { @dom Stack(dir: Col, role: Main, label: "Tasks") {
        \\  each row in t.by_priority @window(slots: 8, overscan: 2, row_height: 40px) {
        \\    Stack(dir: Row, role: ListItem) {
        \\      Text(label: "#{row.id}") Text(value: t.title[row.slot]) Badge(value: t.priority[row.slot]) Button(action: toggle_task(row), label: "Toggle")
        \\    }
        \\  }
        \\} }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);

    try hot.evalJsWithNode(gpa, hot.mock_dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\const P = _docRoot.constructor.prototype;
        \\P.closest = function(sel) { const m = sel.match(/^\[([^\]]+)\]$/); let cur = this; while (cur) { if (m && m[1] in cur.attrs) return cur; cur = cur.parentNode; } return null; };
        \\const _oA = P.appendChild; P.appendChild = function(c) { c.parentNode = this; return _oA.call(this, c); };
        \\const winEl = document.createElement('div'); winEl.setAttribute('data-hull-window', 'by_priority'); _docRoot.appendChild(winEl);
        \\const calls = []; let resolveFetch;
        \\const hdr = new Map([['content-type', 'application/json']]);
        \\globalThis.fetch = (url, init) => {
        \\  calls.push({ url, body: init?.body ? JSON.parse(init.body) : null });
        \\  return new Promise(res => { resolveFetch = res; });
        \\};
        \\assert(ingestSoA(s, { row_id: [101, 102, 103, 104, 105], version: [1, 1, 1, 1, 1], priority: [3, 1, 2, 0, 2], done_flags: [0, 0, 0, 0, 0], title: ['A', 'B', 'C', 'D', 'E'] }, 5) === 5, 'ingest 5');
        \\mount(_docRoot);
        \\dispatch(actions.indexOf('sort_priority'), null);
        \\const inner = winEl.firstChild.firstChild;
        \\assert(s.order[0] === 3 && inner.children[0].children[0].firstChild.data === '#104', 'visual row 0 is slot 3 (#104)');
        \\const btn0 = inner.children[0].children[3];
        \\_docRoot.onclick({ target: btn0 });
        \\await Promise.resolve();
        \\assert(calls.length === 1 && calls[0].url === '/api/tasks/104/toggle', 'expected /api/tasks/104/toggle, got ' + calls[0]?.url);
        \\assert(calls[0].body.id === 104 && calls[0].body.version === 1, 'wire payload carries real id & version');
        \\assert(s.done_flags[3] === 1 && [0, 1, 2, 4].every(i => s.done_flags[i] === 0), 'only slot 3 done optimistically');
        \\assert(inner.children[0].getAttribute('data-hull-toggle') === 'true' && [1, 2, 3, 4].every(i => inner.children[i].getAttribute('data-hull-toggle') !== 'true'), 'only visual row 0 has data-hull-toggle=true');
        \\resolveFetch({ ok: true, status: 200, headers: hdr, json: async () => ({ ok: true, task: { id: 104, done: 1, version: 2 } }) });
        \\for (let k = 0; k < 10 && ui.pendingCount() > 0; k++) await Promise.resolve();
        \\assert(ui.pendingCount() === 0 && s.count === 5 && s.version[3] === 2, 'no duplicate slot allocated; version updated');
        \\assert(s.done_flags[3] === 1 && [0, 1, 2, 4].every(i => s.done_flags[i] === 0), 'only slot 3 done after confirm');
        \\assert(inner.children[0].getAttribute('data-hull-toggle') === 'true' && [1, 2, 3, 4].every(i => inner.children[i].getAttribute('data-hull-toggle') !== 'true'), 'data-hull-toggle preserved after confirm');
        \\dispatch(actions.indexOf('set_filter'), 1);
        \\assert(s.meta[7] === 4 && inner.children[4].hidden === true, 'Active filter hides #104');
        \\const visIds = [0, 1, 2, 3].map(i => inner.children[i].children[0].firstChild.data);
        \\assert(!visIds.includes('#104') && visIds[0] === '#102' && [0, 1, 2, 3].every(i => inner.children[i].getAttribute('data-hull-toggle') !== 'true'), 'Active filter removes only #104 & clears stale toggle');
        \\const p2 = dispatch(actions.indexOf('toggle_task'), { slot: 1 });
        \\for (let k = 0; k < 10 && calls.length < 2; k++) await Promise.resolve();
        \\assert(calls.length === 2 && calls[1].url === '/api/tasks/102/toggle' && calls[1].body.id === 102 && calls[1].body.version === 1, 'programmatic dispatch({slot}) enriches id & version');
        \\resolveFetch({ ok: true, status: 200, headers: hdr, json: async () => ({ ok: true, task: { id: 102, done: 1, version: 2 } }) });
        \\await p2;
        \\assert(s.count === 5 && s.done_flags[1] === 1 && s.version[1] === 2, 'programmatic toggle confirmed in-place');
    );
}
