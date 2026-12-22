//! Wave 1B regression tests for P0 #12-#13, P1 #14-#20, and Invariant 10 Standard #3 (`tests_wave1b.zig`).

const std = @import("std");
const syntax = @import("hull_syntax");
const ir_mod = @import("hull_ir");
const web = @import("root.zig");
const hot = @import("tests_hotpath.zig");

const mini_dom =
    \\globalThis.window = globalThis;
    \\globalThis.location = { protocol: 'https:', pathname: '/index.html', search: '', hash: '' };
    \\function matchOne(el, sel) {
    \\  sel = sel.trim(); if (!sel) return false;
    \\  if (sel.startsWith('#')) return el.attrs.id === sel.slice(1);
    \\  if (sel.startsWith('[')) {
    \\    const m = sel.match(/^\[([^=\]]+)(?:="([^"]*)")?\]$/);
    \\    if (!m) return false;
    \\    return m[2] == null ? (m[1] in el.attrs) : el.attrs[m[1]] === m[2];
    \\  }
    \\  return el.tagName === sel.toUpperCase();
    \\}
    \\class El {
    \\  constructor(tag) {
    \\    this.tagName = tag.toUpperCase(); this.children = []; this.attrs = {}; this.listeners = {};
    \\    this.parentNode = null; this.hidden = false; this.disabled = false; this.dataset = {};
    \\  }
    \\  appendChild(c) { c.parentNode = this; this.children.push(c); return c; }
    \\  setAttribute(k, v) { this.attrs[k] = String(v); }
    \\  removeAttribute(k) { delete this.attrs[k]; }
    \\  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
    \\  closest(sel) { let c = this; while (c) { if (matchOne(c, sel)) return c; c = c.parentNode; } return null; }
    \\  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
    \\  querySelectorAll(sel) { const out = [], w = n => { for (const c of n.children) { if (matchOne(c, sel)) out.push(c); w(c); } }; w(this); return out; }
    \\}
    \\const _docRoot = new El('div'); _docRoot.setAttribute('id', 'hull-root');
    \\globalThis.document = {
    \\  documentElement: new El('html'), createElement: t => new El(t), getElementById: id => id === 'hull-root' ? _docRoot : null,
    \\  querySelectorAll: sel => sel === '#hull-root' ? [_docRoot] : _docRoot.querySelectorAll(sel),
    \\};
    \\const mk = (t, a) => { const e = new El(t); if (a) for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); return e; };
;

test "P0 #12: counter.hull first click increments 0 -> 1; multi-table + Str dryRun snapshot/restore" {
    const gpa = std.testing.allocator;
    const c_src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/counter.hull", gpa, .limited(64 * 1024));
    defer gpa.free(c_src);
    var c_unit = try syntax.parseUnit(gpa, c_src);
    defer c_unit.deinit(gpa);
    var c_bundle = try web.emitWebBundleOpts(gpa, c_src, &c_unit, .{ .format = .esm });
    defer c_bundle.deinit(gpa);

    try hot.evalJsWithNode(gpa, mini_dom, c_bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\assert(s.value[0] === 0 && s.step[0] === 0, 'fresh slab starts at 0');
        \\dispatch(actions.indexOf('increment'), null);
        \\assert(s.value[0] === 1 && s.step[0] === 1, 'first increment click advances 0 -> 1');
        \\dispatch(actions.indexOf('increment'), null);
        \\assert(s.value[0] === 2, 'second increment click advances 1 -> 2');
    );

    const multi_src =
        \\hull Primary { count: u32, label: Str }
        \\hull Audit { writes: u32, note: Str }
        \\action bump_both(p: mut Primary, a: mut Audit, msg: Str) effects pure {
        \\  p.count += 1
        \\  p.label = msg
        \\  a.writes += 1
        \\  a.note = msg
        \\}
        \\view App(p: Primary, a: Audit) {
        \\  @dom Stack(role: Main, label: "Multi") { Text(value: p.label) }
        \\}
    ;
    var m_unit = try syntax.parseUnit(gpa, multi_src);
    defer m_unit.deinit(gpa);
    var m_bundle = try web.emitWebBundleOpts(gpa, multi_src, &m_unit, .{ .format = .esm });
    defer m_bundle.deinit(gpa);

    try hot.evalJsWithNode(gpa, mini_dom, m_bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\TABLES.Primary.label[0] = 'orig'; TABLES.Audit.note[0] = 'init';
        \\const dry = ui.commit('bump_both', 'draft', null, true);
        \\assert(dry.ok && dry.dryRun, 'dryRun succeeded');
        \\assert(TABLES.Primary.count[0] === 0 && TABLES.Primary.label[0] === 'orig', 'Primary buffer + Str restored');
        \\assert(TABLES.Audit.writes[0] === 0 && TABLES.Audit.note[0] === 'init', 'Audit buffer + Str restored');
        \\const real = ui.commit('bump_both', 'saved', null, false);
        \\assert(real.ok, 'real commit succeeded');
        \\assert(TABLES.Primary.count[0] === 1 && TABLES.Primary.label[0] === 'saved', 'Primary written');
        \\assert(TABLES.Audit.writes[0] === 1 && TABLES.Audit.note[0] === 'saved', 'Audit written');
    );
}

test "P0 #13 & P1 #14 & P1 #17: strict @canvas Canvas predicate, canonical GPU order, and single Button type" {
    const gpa = std.testing.allocator;
    const src =
        \\hull S[16, ring] { vals: [16]f32 }
        \\view Shell(s: S) {
        \\  @dom Stack(role: Main, label: "Shell") {
        \\    @canvas Canvas(label: "ShellMini", role: Img) { Path(data: s.vals, reduce: minmax(8)) }
        \\    Canvas(label: "Plain2D")
        \\    @canvas Stack(label: "GpuStack") { Text(value: "KeptChild") }
        \\    Button(type: "Submit", label: "Send")
        \\    Outlet()
        \\  }
        \\}
        \\view PageA(s: S) {
        \\  @canvas Canvas(label: "PageAPlot", role: Img) { Path(data: s.vals, reduce: minmax(8)) }
        \\}
        \\route "/" { view: PageA, layout: Shell }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var ir = try ir_mod.lower(gpa, src, &unit);
    defer ir.deinit(gpa);
    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    // Canonical 1-to-1 ordering: ShellMini is 0, PageAPlot is 1; Plain2D has NO data-hull-gpu
    try std.testing.expectEqual(@as(usize, 2), ir.gpu_canvases.items.len);
    try std.testing.expectEqualStrings("ShellMini", ir.gpu_canvases.items[0].aria_label);
    try std.testing.expectEqualStrings("PageAPlot", ir.gpu_canvases.items[1].aria_label);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<canvas data-hull-gpu=\"0\" role=\"img\" aria-label=\"ShellMini\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<canvas data-hull-gpu=\"1\" role=\"img\" aria-label=\"PageAPlot\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-gpu=\"2\"") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<canvas role=\"img\" aria-label=\"Plain2D\"></canvas>") != null);
    // @canvas Stack must keep its children instead of collapsing into an empty <canvas>
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "KeptChild") != null);
    // Button(type: "Submit") emits ONE lowercased type="submit" attribute
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<button type=\"submit\" aria-label=\"Send\">Send</button>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "type=\"button\" type=") == null);
}

test "P1 #15 & P1 #16: multi-layout + bare routes, strict _parseTyped, decodeURIComponent guard, per-arg isFresh, navId race, static route priority" {
    const gpa = std.testing.allocator;
    const src =
        \\enum Mode { Fast Safe }
        \\hull Items[16] { id: [16]u32 }
        \\wire Api { base_url: "/api", get get_item "/items/:id" (id: u8) -> Items @idempotent }
        \\query item_q(id: u8) from Api.get_item -> Items { @stale(60s) }
        \\view DocsLayout(s: Items) { @dom Stack(label: "Docs") { Outlet() } }
        \\view AdminLayout(s: Items) { @dom Stack(label: "Admin") { Outlet() } }
        \\view ItemView(s: Items) { @dom Section(label: "Item") { Text(value: "Item") } }
        \\view EditView(s: Items) { @dom Section(label: "Edit") { Text(value: "Edit") } }
        \\view TabView(s: Items) { @dom Section(label: "Tab") { Text(value: "Tab") } }
        \\view LoginView(s: Items) { @dom Section(label: "Login") { Text(value: "Login") } }
        \\route "/items/:id" { params { id: u8 } search { mode: Mode } preload: item_q view: ItemView layout: DocsLayout }
        \\route "/p/:a/:tab" { view: TabView layout: AdminLayout }
        \\route "/p/:z/edit" { view: EditView layout: AdminLayout }
        \\route "/login" { view: LoginView }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);

    // /login is a static route so it sorts first (bare route initially visible; layouts start hidden)
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<div data-hull-layout=\"DocsLayout\" hidden>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<div data-hull-layout=\"AdminLayout\" hidden>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<section data-hull-route-view=\"LoginView\">") != null);

    try hot.evalJsWithNode(gpa, mini_dom, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\const layDocs = mk('div', { 'data-hull-layout': 'DocsLayout' });
        \\const vItem = mk('section', { 'data-hull-route-view': 'ItemView' }); layDocs.appendChild(vItem);
        \\const layAdmin = mk('div', { 'data-hull-layout': 'AdminLayout' }); layAdmin.hidden = true;
        \\const vEdit = mk('section', { 'data-hull-route-view': 'EditView' }); vEdit.hidden = true; layAdmin.appendChild(vEdit);
        \\const vTab = mk('section', { 'data-hull-route-view': 'TabView' }); vTab.hidden = true; layAdmin.appendChild(vTab);
        \\const vLogin = mk('section', { 'data-hull-route-view': 'LoginView' }); vLogin.hidden = true;
        \\_docRoot.appendChild(layDocs); _docRoot.appendChild(layAdmin); _docRoot.appendChild(vLogin);
        \\// 1. Static segment beats dynamic segment even when :z > :a
        \\assert(router.match('/p/42/edit')?.route.view === 'EditView', '/p/:z/edit beats /p/:a/:tab');
        \\assert(router.match('/p/42/info')?.route.view === 'TabView', '/p/:a/:tab matches dynamic');
        \\// 2. Malformed percent-encoding returns null without throwing URIError
        \\assert(router.match('/p/%E0%A4%A/edit') === null, 'malformed URI returns null');
        \\// 3. Strict _parseTyped validation: rejects -1, >255, float, non-digit, overflow, invalid enum
        \\assert(router.match('/items/-1') === null, 'reject -1 for u8');
        \\assert(router.match('/items/256') === null, 'reject 256 for u8');
        \\assert(router.match('/items/1.2') === null, 'reject float for u8');
        \\assert(router.match('/items/abc') === null, 'reject alpha for u8');
        \\assert(router.match('/items/4294967296') === null, 'reject overflow');
        \\assert(router.match('/items/5?mode=Bogus') === null, 'reject invalid enum');
        \\const okM = router.match('/items/5?mode=Safe');
        \\assert(okM && okM.params.id === 5 && okM.search.mode === 'Safe', 'valid u8 + enum');
        \\// 4. Per-args isFresh + monotonic navId race guard + multi-layout/bare switching
        \\const hdr = new Map([['content-type', 'application/json']]);
        \\const pending = [];
        \\globalThis.fetch = url => new Promise(res => pending.push({ url, res }));
        \\mount(_docRoot);
        \\const p1 = router.navigate('/items/1?mode=Fast', false);
        \\assert(pending.length === 1 && pending[0].url.includes('/items/1'), 'fetch /items/1 started');
        \\pending[0].res({ ok: true, status: 200, headers: hdr, json: async () => ({ id: 1 }) });
        \\await p1;
        \\assert(queries.item_q.isFresh({ id: 1 }) && !queries.item_q.isFresh({ id: 2 }), 'isFresh keyed by args');
        \\// Start slow /items/2 then race with /login -> stale /items/2 must not overwrite /login!
        \\const p2 = router.navigate('/items/2?mode=Fast', false);
        \\assert(pending.length === 2 && pending[1].url.includes('/items/2'), '/items/2 NOT suppressed by /items/1 cache');
        \\await router.navigate('/login', false);
        \\assert(layDocs.hidden && layAdmin.hidden && !vLogin.hidden, 'bare /login hides both layouts');
        \\pending[1].res({ ok: true, status: 200, headers: hdr, json: async () => ({ id: 2 }) });
        \\const staleRes = await p2;
        \\assert(staleRes === null && router.current.route.view === 'LoginView' && !vLogin.hidden && layDocs.hidden, 'stale nav ignored');
        \\await router.navigate('/p/7/edit', false);
        \\assert(layDocs.hidden && !layAdmin.hidden && !vEdit.hidden && vTab.hidden && vLogin.hidden, 'AdminLayout shown');
    );
}

test "P1 #18 & P1 #20: custom @window toggle labels, zero backslash leak, and machine Object.prototype guard" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Notes[16] {
        \\  pinned: [16]u8
        \\  title: [16]Str
        \\}
        \\action toggle_pin(n: mut Notes, row: Handle(Notes)) effects pure { n.pinned[row.slot] ^= 1 }
        \\action on_exit(n: mut Notes) effects pure { n.pinned[0] = 99 }
        \\machine Lock {
        \\  initial: Open
        \\  state Open { exit: on_exit, on LOCK -> Closed }
        \\  state Closed { on UNLOCK -> Open }
        \\}
        \\view App(n: Notes) {
        \\  @dom Stack(role: Main, label: "Notes") {
        \\    each row in n @window(slots: 4, overscan: 1, row_height: 36px) {
        \\      let is_pinned = n.pinned[row.slot] == 1
        \\      let pin_label = match is_pinned { true => "Unpin", false => "Pin" }
        \\      Stack(dir: Row, role: ListItem) {
        \\        Text(value: n.title[row.slot])
        \\        Button(action: toggle_pin(row), label: pin_label, pressed: is_pinned)
        \\        Button(label: "Say \"hi\"")
        \\      }
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "Mark active") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "Mark done") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "Say &quot;hi&quot;") != null);

    try hot.evalJsWithNode(gpa, hot.mock_dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\const winEl = document.createElement('div'); winEl.setAttribute('data-hull-window', 'n'); _docRoot.appendChild(winEl);
        \\ingestSoA(s, { pinned: [0, 1], title: ['Alpha', 'Beta'] }, 2);
        \\mount(_docRoot);
        \\const rows = winEl.firstChild.firstChild.children;
        \\assert(rows[0].children[1].firstChild.data === 'Pin' && rows[1].children[1].firstChild.data === 'Unpin', 'user-declared toggle labels');
        \\assert(rows[0].children[1].getAttribute('aria-pressed') === 'false' && rows[1].children[1].getAttribute('aria-pressed') === 'true', 'aria-pressed synced');
        \\dispatch(actions.indexOf('toggle_pin'), { slot: 0 });
        \\assert(rows[0].children[1].firstChild.data === 'Unpin', 'toggle flips Pin -> Unpin');
        \\// Machine Object.prototype guard: toString / constructor / __proto__ must return false with zero exit hook
        \\for (const bad of ['toString', 'constructor', '__proto__', 'valueOf']) {
        \\  assert(MACHINES.Lock.can(bad) === false, 'can(' + bad + ') === false');
        \\  assert(MACHINES.Lock.send(bad) === false, 'send(' + bad + ') === false');
        \\}
        \\assert(MACHINES.Lock.state() === 'Open' && s.pinned[0] === 1, 'no exit hook or state reset on prototype keys');
    );
}
