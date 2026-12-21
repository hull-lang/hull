//! Hot-path, Tree-Shaking, Multi-Column `@window`, and 2,000-Card Telemetry Tests (`tests_hotpath.zig`).
//! Verifies real DOM mutation counts, O(1) fast paths, guarded `syncDerived`, and zero leaks.

const std = @import("std");
const syntax = @import("hull_syntax");
const web = @import("root.zig");

fn readFile(gpa: std.mem.Allocator, rel_path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, rel_path, gpa, .limited(1024 * 1024));
}

pub fn evalJsWithNode(gpa: std.mem.Allocator, prelude: []const u8, module_js: []const u8, test_tail: []const u8) !void {
    const combined = try std.fmt.allocPrint(gpa, "{s}\n{s}\n{s}\n", .{ prelude, module_js, test_tail });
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
    var err_buf: [4096]u8 = undefined;
    var err_len: usize = 0;
    if (child.stderr) |*ef| {
        var rbuf: [1024]u8 = undefined;
        var r = ef.reader(std.testing.io, &rbuf);
        err_len = r.interface.readSliceShort(&err_buf) catch 0;
    }
    const term = try child.wait(std.testing.io);
    if (term != .exited or term.exited != 0) {
        std.debug.print("node hotpath test failed: {s}\n", .{err_buf[0..err_len]});
        return error.JsRuntimeError;
    }
}

pub const mock_dom_prelude =
    \\const _M = { spacerH: 0, innerT: 0, rowT: 0, slotTouched: new Set(), cardTouched: 0 };
    \\class MockText {
    \\  constructor(v, owner) { this._d = String(v); this.nodeType = 3; this._owner = owner; }
    \\  get data() { return this._d; }
    \\  set data(v) {
    \\    this._d = String(v);
    \\    if (this._owner && this._owner._poolIdx >= 0) _M.slotTouched.add(this._owner._poolIdx);
    \\    if (this._owner && this._owner._isCard) _M.cardTouched++;
    \\  }
    \\}
    \\class MockClassList {
    \\  constructor(el) { this.el = el; this.set = new Set(); }
    \\  _mark() { if (this.el._poolIdx >= 0) _M.slotTouched.add(this.el._poolIdx); }
    \\  add(c) { this.set.add(c); this._mark(); }
    \\  remove(c) { this.set.delete(c); this._mark(); }
    \\  toggle(c, f) { const on = f == null ? !this.set.has(c) : !!f; if (on) this.set.add(c); else this.set.delete(c); this._mark(); return on; }
    \\  contains(c) { return this.set.has(c); }
    \\}
    \\class MockEl {
    \\  constructor(tag) {
    \\    this.tagName = tag.toUpperCase(); this.children = []; this.attrs = {}; this.listeners = {};
    \\    this.hidden = false; this.disabled = false; this.scrollTop = 0; this._poolIdx = -1; this._isCard = false;
    \\    this.classList = new MockClassList(this);
    \\    const self = this;
    \\    this.style = {
    \\      _h: '', _t: '', _p: '',
    \\      get height() { return this._h; }, set height(v) { this._h = v; if (self._isSpacer) _M.spacerH++; },
    \\      get transform() { return this._t; }, set transform(v) { this._t = v; if (self._isInner) _M.innerT++; else if (self._poolIdx >= 0) _M.rowT++; },
    \\      get position() { return this._p; }, set position(v) { this._p = v; if (v === 'relative') self._isSpacer = true; }
    \\    };
    \\  }
    \\  get className() { return this.attrs.class || ''; }
    \\  set className(v) {
    \\    this.attrs.class = v;
    \\    if (v === 'b-win-in') this._isInner = true;
    \\    if (this._poolIdx >= 0) _M.slotTouched.add(this._poolIdx);
    \\    if (this._isCard) _M.cardTouched++;
    \\  }
    \\  get firstChild() { return this.children[0] || null; }
    \\  get nextSibling() { return this._next || null; }
    \\  get textContent() { return this.children.map(c => c.nodeType === 3 ? c.data : c.textContent).join(''); }
    \\  set textContent(v) { this.children = v ? [new MockText(v, this)] : []; }
    \\  appendChild(c) {
    \\    if (c.isFrag) { for (const ch of c.children) this.appendChild(ch); c.children = []; return c; }
    \\    if (this.children.length > 0) this.children[this.children.length - 1]._next = c;
    \\    c._next = null; this.children.push(c); return c;
    \\  }
    \\  setAttribute(k, v) { this.attrs[k] = String(v); if (this._poolIdx >= 0) _M.slotTouched.add(this._poolIdx); }
    \\  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
    \\  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
    \\  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
    \\  querySelectorAll(sel) {
    \\    const out = [];
    \\    const walk = n => {
    \\      for (const c of n.children) {
    \\        if (c.nodeType === 3) continue;
    \\        if (sel === '[data-hull-window]' && 'data-hull-window' in c.attrs) out.push(c);
    \\        else if (sel === '[data-hull-list]' && 'data-hull-list' in c.attrs) out.push(c);
    \\        else if (sel === '[data-hull-bind]' && 'data-hull-bind' in c.attrs) out.push(c);
    \\        else if (sel.startsWith('#') && c.attrs.id === sel.slice(1)) out.push(c);
    \\        walk(c);
    \\      }
    \\    };
    \\    walk(this); return out;
    \\  }
    \\  cloneNode() {
    \\    const c = new MockEl(this.tagName); c.attrs = { ...this.attrs };
    \\    for (const ch of this.children) {
    \\      c.appendChild(ch.nodeType === 3 ? new MockText(ch._d, c) : ch.cloneNode());
    \\    }
    \\    return c;
    \\  }
    \\}
    \\function parseTpl(html) {
    \\  const root = new MockEl('div');
    \\  const m = html.match(/class="([^"]+)"/);
    \\  if (m) root.attrs.class = m[1];
    \\  const re = /<(button|span)([^>]*)>([^<]*)<\/\1>/g;
    \\  let x;
    \\  while ((x = re.exec(html))) {
    \\    const ch = new MockEl(x[1]);
    \\    const cm = x[2].match(/class="([^"]+)"/); if (cm) ch.attrs.class = cm[1];
    \\    const am = x[2].match(/data-hull-action="([^"]+)"/); if (am) ch.attrs['data-hull-action'] = am[1];
    \\    ch.appendChild(new MockText(x[3] || ' ', ch));
    \\    root.appendChild(ch);
    \\  }
    \\  return root;
    \\}
    \\globalThis.window = globalThis;
    \\const _docRoot = new MockEl('div'); _docRoot.attrs.id = 'hull-root';
    \\globalThis.document = {
    \\  documentElement: new MockEl('html'),
    \\  createElement(tag) {
    \\    if (tag === 'template') {
    \\      const t = { content: { firstChild: null } };
    \\      Object.defineProperty(t, 'innerHTML', { set(h) { t.content.firstChild = parseTpl(h); } });
    \\      return t;
    \\    }
    \\    return new MockEl(tag);
    \\  },
    \\  createDocumentFragment() { return { isFrag: true, children: [], appendChild(c) { this.children.push(c); return c; } }; },
    \\  createTextNode(v) { return new MockText(v, null); },
    \\  querySelectorAll(sel) { return sel === '#hull-root' ? [_docRoot] : _docRoot.querySelectorAll(sel); },
    \\  getElementById(id) { return id === 'hull-root' ? _docRoot : null; }
    \\};
;

test "subsystem tree-shaking: counter.hull stays < 3.5 KB raw with zero router/net/sort/alloc bloat" {
    const gpa = std.testing.allocator;
    const src = try readFile(gpa, "tests/fixtures/counter.hull");
    defer gpa.free(src);
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(bundle.js.len < 3500);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "ROUTES") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "sortIndex") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "DECODERS") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "const WIRE=") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "QUERIES") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "STREAMS") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "syncDerived") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "allocSlot") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "window.__hull") != null);
}

test "10k multi-column @window hot paths: O(1) select (2 slots, 0 sync), swap(1,9998) (1 slot), partial10th (4 slots), single winInner transform, filter & sort" {
    const gpa = std.testing.allocator;
    const src =
        \\enum FilterMode { All Active }
        \\enum Priority { P0 P1 P2 P3 }
        \\hull GridRows[10000] {
        \\  filter: FilterMode
        \\  selected: ?Handle(GridRows)
        \\  row_id: [10000]u32
        \\  latency_ms: [10000]u16
        \\  priority: [10000]Priority
        \\  done_flags: [10000]u8
        \\  title: [10000]Str
        \\  owner: [10000]Str
        \\  index active where done_flags == 0
        \\  index by_priority on (priority asc, row_id asc)
        \\  derived active_count: u16 = count(active)
        \\}
        \\action select_row(rows: mut GridRows, row: Handle(GridRows)) effects pure {
        \\  rows.selected = some(row)
        \\}
        \\action set_filter(rows: mut GridRows, mode: FilterMode) effects pure {
        \\  rows.filter = mode
        \\}
        \\action swap_rows(rows: mut GridRows, a: u16, b: u16) effects pure {
        \\  let tmp = rows.order[a]
        \\  rows.order[a] = rows.order[b]
        \\  rows.order[b] = tmp
        \\}
        \\action toggle_done(rows: mut GridRows, row: Handle(GridRows)) effects pure {
        \\  rows.done_flags[row.slot] ^= 1
        \\}
        \\action partial_update_10th(rows: mut GridRows) effects pure {
        \\  for i in 0..1000 {
        \\    let sl = rows.order[i * 10]
        \\    rows.done_flags[sl] ^= 1
        \\  }
        \\}
        \\action sort_priority(rows: mut GridRows) effects pure {
        \\  sort(rows.by_priority)
        \\}
        \\view DataGridApp(rows: GridRows) {
        \\  @dom Stack(dir: Col, role: Main, label: "Grid") {
        \\    each row in rows.by_priority @window(slots: 24, overscan: 4, row_height: 40px) {
        \\      Stack(dir: Row, role: ListItem, selected: rows.selected == some(row)) {
        \\        Text(label: "#{row.id}")
        \\        Text(value: rows.title[row.slot])
        \\        Text(value: rows.owner[row.slot])
        \\        Badge(value: rows.priority[row.slot])
        \\        Badge(value: rows.done_flags[row.slot])
        \\        Text(label: "{row.latency_ms} ms")
        \\        Button(action: toggle_done(row), label: "Toggle")
        \\        Button(action: select_row(row), label: "Select")
        \\      }
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);

    // Verify hoisted counting sort scratch & single winInner container
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "const _cnt=new Uint16Array(256);") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "winInner.style.transform='translate3d(0,'+wy+'px,0)'") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "lastSpacerH!==sh") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "lastWinY!==wy") != null);

    try evalJsWithNode(gpa, mock_dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\const winEl = document.createElement('div');
        \\winEl.setAttribute('data-hull-window', 'by_priority');
        \\_docRoot.appendChild(winEl);
        \\const N = 10000;
        \\const row_id = new Uint32Array(N), latency_ms = new Uint16Array(N), priority = new Uint8Array(N), done_flags = new Uint8Array(N);
        \\const title = new Array(N), owner = new Array(N);
        \\for (let i = 0; i < N; i++) {
        \\  row_id[i] = i + 1; latency_ms[i] = (i * 7) % 500; priority[i] = i & 3;
        \\  done_flags[i] = i % 3 === 0 ? 1 : 0; title[i] = 'Task ' + (i + 1); owner[i] = 'Dev ' + (i % 8);
        \\}
        \\assert(ingestSoA(s, { row_id, latency_ms, priority, done_flags, title, owner }, N) === N, 'ingestSoA 10k');
        \\mount(_docRoot);
        \\// Tag each cloned pool row and its child cells with its pool index for mutation tracking
        \\const spacer = winEl.firstChild, inner = spacer.firstChild;
        \\assert(inner.children.length === 32, '32 pool rows');
        \\inner.children.forEach((r, pi) => {
        \\  r._poolIdx = pi;
        \\  for (const ch of r.children) { ch._poolIdx = pi; if (ch.firstChild) ch.firstChild._owner = ch; }
        \\});
        \\// Check multi-column rendering of row 0
        \\assert(inner.children[0].children[0].firstChild.data === '#1', 'id col');
        \\assert(inner.children[0].children[1].firstChild.data === 'Task 1', 'title col');
        \\assert(inner.children[0].children[2].firstChild.data === 'Dev 0', 'owner col');
        \\assert(inner.children[0].children[3].firstChild.data === 'P0', 'prio col');
        \\assert(inner.children[0].children[4].firstChild.data === '1', 'raw u8 col renders value, not hardcoded Done');
        \\assert(inner.children[0].children[5].firstChild.data === '0 ms', 'latency col');
        \\assert(_M.rowT === 0, 'zero per-row transforms');
        \\// 1. O(1) select_row: touches ONLY 2 pool slots, 0 layout writes, 0 syncDerived loops
        \\dispatch(0, { slot: 0 });
        \\_M.spacerH = 0; _M.innerT = 0; _M.rowT = 0; _M.slotTouched.clear();
        \\const prevActStale = s._activeStale;
        \\dispatch(0, { slot: 5 });
        \\assert(_M.slotTouched.size === 2 && _M.slotTouched.has(0) && _M.slotTouched.has(5), 'selectRow touched ONLY 2 slots, got ' + [..._M.slotTouched]);
        \\assert(_M.spacerH === 0 && _M.innerT === 0 && _M.rowT === 0, 'selectRow 0 layout writes');
        \\assert(s._activeStale === prevActStale, 'selectRow skipped syncDerived');
        \\// 2. O(1) range-clipped swapRows(1, 9998): touches ONLY 1 pool slot, 0 layout writes, 0 syncDerived loops
        \\_M.spacerH = 0; _M.innerT = 0; _M.rowT = 0; _M.slotTouched.clear();
        \\dispatch(2, { a: 1, b: 9998 });
        \\assert(_M.slotTouched.size === 1 && _M.slotTouched.has(1), 'swapRows(1,9998) touched ONLY slot 1, got ' + [..._M.slotTouched]);
        \\assert(inner.children[1].children[0].firstChild.data === '#9999', 'slot 1 updated to #9999');
        \\assert(_M.spacerH === 0 && _M.innerT === 0 && _M.rowT === 0, 'swapRows 0 layout writes');
        \\assert(s._activeStale === 1, 'swapRows in filter=0 deferred activeIdx rebuild');
        \\// 3. partial_update_10th: touches ONLY 4 visible pool slots (0, 10, 20, 30)
        \\_M.spacerH = 0; _M.innerT = 0; _M.rowT = 0; _M.slotTouched.clear();
        \\dispatch(4, null);
        \\assert(_M.slotTouched.size === 4 && _M.slotTouched.has(0) && _M.slotTouched.has(10) && _M.slotTouched.has(20) && _M.slotTouched.has(30), 'partialUpdate10th touched ONLY 4 slots, got ' + [..._M.slotTouched]);
        \\assert(_M.spacerH === 0 && _M.innerT === 0 && _M.rowT === 0, 'partialUpdate10th 0 layout writes');
        \\// 4. Scroll: 0 spacer writes, EXACTLY 1 outer winInner transform, 0 per-row transforms
        \\_M.spacerH = 0; _M.innerT = 0; _M.rowT = 0;
        \\winEl.scrollTop = 400; winEl.listeners.scroll[0]();
        \\assert(_M.spacerH === 0 && _M.innerT === 1 && _M.rowT === 0, 'scroll 1 outer transform, 0 spacer/row writes');
        \\// 5. Counting sort on 10k rows by (priority asc, slot asc)
        \\dispatch(5, null);
        \\for (let i = 1; i < N; i++) {
        \\  const a = s.order[i - 1], b = s.order[i];
        \\  assert(s.priority[a] < s.priority[b] || (s.priority[a] === s.priority[b] && a < b), 'sorted order at ' + i);
        \\}
        \\// 6. Filter-aware window (0=All, 1=Active)
        \\winEl.scrollTop = 0;
        \\dispatch(1, 1);
        \\assert(spacer.style.height === (s.meta[7] * 40) + 'px', 'active spacer height');
        \\assert(s.done_flags[s.activeIdx[0]] === 0, 'first active row is active');
        \\dispatch(1, 0);
        \\assert(spacer.style.height === '400000px', 'all spacer height restored');
        \\// 7. Full window.__hull control plane hooks
        \\for (const k of ['ui','hmr','router','queries','streams','dispatch','flush','ingest','ingestSoA']) assert(k in window.__hull, 'hook ' + k);
    );
}

test "non-windowed each 2,000-card Telemetry grid: single template clone, surgical dirtyCards (200/2000), pre-interned _DELTA, ring alerts" {
    const gpa = std.testing.allocator;
    const src =
        \\hull Alerts[1024, ring] {
        \\  code: [1024]u16
        \\  severity: [1024]u8
        \\}
        \\hull Metrics[2000] {
        \\  name: [2000]Str
        \\  value: [2000]i32
        \\  delta: [2000]i16
        \\  status: [2000]u8
        \\}
        \\action push_alert(alerts: mut Alerts, code: u16, severity: u8) effects pure {
        \\  let row = insert(alerts)
        \\  alerts.code[row.slot] = code
        \\  alerts.severity[row.slot] = severity
        \\}
        \\view TelemetryApp(alerts: Alerts, metrics: Metrics) {
        \\  @dom Stack(dir: Col, role: Main, label: "Telemetry") {
        \\    each m in metrics {
        \\      Stack(dir: Row) {
        \\        Text(value: metrics.name[m.slot])
        \\        Text(value: metrics.value[m.slot])
        \\        Text(value: metrics.delta[m.slot])
        \\      }
        \\    }
        \\    each row in alerts @window(slots: 16, overscan: 4, row_height: 32px) {
        \\      Stack(dir: Row, role: ListItem) {
        \\        Badge(value: alerts.severity[row.slot])
        \\        Text(value: alerts.code[row.slot])
        \\      }
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-list=\"metrics\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "const _DELTA=new Array(201)") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "dirtyCards=new Int32Array") != null);

    try evalJsWithNode(gpa, mock_dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\const listEl = document.createElement('div'); listEl.setAttribute('data-hull-list', 'metrics');
        \\const winEl = document.createElement('div'); winEl.setAttribute('data-hull-window', 'alerts');
        \\_docRoot.appendChild(listEl); _docRoot.appendChild(winEl);
        \\const M = 2000;
        \\const name = new Array(M), value = new Int32Array(M), delta = new Int16Array(M), status = new Uint8Array(M);
        \\for (let i = 0; i < M; i++) { name[i] = 'm' + i; value[i] = 100 + i; delta[i] = 0; status[i] = 0; }
        \\ingestSoA(TABLES.Metrics, { name, value, delta, status }, M);
        \\mount(_docRoot);
        \\assert(listEl.children.length === 2000, '2000 cards mounted');
        \\for (let i = 0; i < M; i++) {
        \\  const c = listEl.children[i]; c._isCard = true;
        \\  for (const ch of c.children) { ch._isCard = true; if (ch.firstChild) ch.firstChild._owner = ch; }
        \\}
        \\_M.cardTouched = 0;
        \\for (let i = 0; i < 200; i++) {
        \\  const idx = i * 7;
        \\  TABLES.Metrics.value[idx] = 500 + i;
        \\  TABLES.Metrics.delta[idx] = (i % 2 === 0) ? 12 : -5;
        \\  markCardDirty(idx);
        \\}
        \\flush(false);
        \\// Each dirty card touches valT + deltaT = 2 writes -> 200 * 2 = 400 writes (vs 4000 for full scan!)
        \\assert(_M.cardTouched === 400, 'expected 400 surgical Text.data writes for 200 cards, got ' + _M.cardTouched);
        \\assert(listEl.children[0].children[1].firstChild.data === '500', 'card 0 val');
        \\assert(listEl.children[0].children[2].firstChild.data === '+12', 'card 0 +delta');
        \\assert(listEl.children[7].children[2].firstChild.data === '-5', 'card 7 -delta');
        \\// Ring buffer alerts bounded at 1024
        \\for (let a = 0; a < 1200; a++) dispatch(0, [200 + (a % 50), a % 3]);
        \\assert(TABLES.Alerts.count === 1024, 'ring bounded at 1024');
    );
}
