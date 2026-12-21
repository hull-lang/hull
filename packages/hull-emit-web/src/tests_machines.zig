//! Tests for First-Class `machine` 1-Byte `Uint8Array` Jump Tables, Deep CSS Parity
//! (`group_hover`, `@container`, layout/surface props), and End-to-End `wire` + `query` +
//! `optimistic` Rollback + Typed `route` Params/Search (`tests_machines.zig`).

const std = @import("std");
const syntax = @import("hull_syntax");
const web = @import("root.zig");
const hot = @import("tests_hotpath.zig");

const dom_prelude =
    \\const _winL = {}, _docL = {};
    \\globalThis.window = globalThis;
    \\globalThis.addEventListener = (t, f) => (_winL[t] ||= []).push(f);
    \\globalThis.dispatchEvent = ev => { for (const f of (_winL[ev.type] || [])) f(ev); return true; };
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
    \\function matchSel(el, sel) { return sel.split(',').some(s => matchOne(el, s)); }
    \\class El {
    \\  constructor(tag) {
    \\    this.tagName = tag.toUpperCase(); this.children = []; this.attrs = {}; this.listeners = {};
    \\    this.parentNode = null; this.hidden = false; this.disabled = false; this.dataset = {};
    \\  }
    \\  get id() { return this.attrs.id || ''; }
    \\  set id(v) { this.attrs.id = v; }
    \\  get firstChild() { return this.children[0] || null; }
    \\  get textContent() { return this._txt != null ? this._txt : this.children.map(c => c.textContent).join(''); }
    \\  set textContent(v) { this._txt = String(v); }
    \\  appendChild(c) { c.parentNode = this; this.children.push(c); return c; }
    \\  setAttribute(k, v) { this.attrs[k] = String(v); }
    \\  removeAttribute(k) { delete this.attrs[k]; }
    \\  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
    \\  closest(sel) { let cur = this; while (cur) { if (matchSel(cur, sel)) return cur; cur = cur.parentNode; } return null; }
    \\  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
    \\  click() { this.dispatch({ type: 'click' }); }
    \\  dispatch(ev) {
    \\    ev.target ||= this; ev.preventDefault ||= () => { ev.defaultPrevented = true; };
    \\    for (let cur = this; cur; cur = cur.parentNode) for (const fn of [...(cur.listeners[ev.type] || [])]) fn(ev);
    \\    for (const fn of [...(_docL[ev.type] || [])]) fn(ev);
    \\  }
    \\  querySelectorAll(sel) { const out = [], w = n => { for (const c of n.children) { if (matchSel(c, sel)) out.push(c); w(c); } }; w(this); return out; }
    \\}
    \\const _docRoot = new El('div'); _docRoot.id = 'hull-root';
    \\globalThis.document = {
    \\  documentElement: new El('html'), createElement: tag => new El(tag), getElementById: id => id === 'hull-root' ? _docRoot : null,
    \\  addEventListener: (ev, fn) => (_docL[ev] ||= []).push(fn), querySelectorAll: sel => sel === '#hull-root' ? [_docRoot] : _docRoot.querySelectorAll(sel),
    \\};
    \\const mk = (tag, attrs, txt) => { const e = new El(tag); if (attrs) for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); if (txt != null) e.textContent = txt; return e; };
;

test "tree-shaking: counter.hull emits ZERO machine JS (< 3050 B)" {
    const gpa = std.testing.allocator;
    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/counter.hull", gpa, .limited(64 * 1024));
    defer gpa.free(src);
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(bundle.js.len < 3050);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "_mBuf") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "_mState") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "MACHINES") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "__hullMachines") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "initMachines") == null);
}

test "live Node ESM: DialogMachine & ToastQueueMachine 1-byte Uint8Array slab, hooks, DOM sync, data-hull-send" {
    const gpa = std.testing.allocator;
    const src =
        \\hull UiState {
        \\  do_count: u32
        \\  open_count: u32
        \\  close_count: u32
        \\}
        \\action on_open_do(st: mut UiState) effects pure { st.do_count += 1 }
        \\action focus_first(st: mut UiState) effects pure { st.open_count += 1 }
        \\action restore_focus(st: mut UiState) effects pure { st.close_count += 1 }
        \\machine DialogMachine {
        \\  initial: Closed
        \\  state Closed { on OPEN -> Open do on_open_do }
        \\  state Open {
        \\    entry: focus_first
        \\    exit: restore_focus
        \\    on CLOSE -> Closed
        \\    on ESC -> Closed
        \\  }
        \\}
        \\machine ToastQueueMachine {
        \\  initial: Idle
        \\  state Idle { on ENQUEUE -> Active }
        \\  state Active { on PAUSE -> HoverPaused, on DISMISS -> Dismissed }
        \\  state HoverPaused { on RESUME -> Active, on DISMISS -> Dismissed }
        \\  @terminal state Dismissed {}
        \\}
        \\view App(st: UiState) {
        \\  @dom Stack(label: "App", role: Main) {
        \\    Stack(label: "DialogWrap", data_hull_machine: "DialogMachine") {
        \\      Button(label: "Open", data_hull_send: "DialogMachine:OPEN")
        \\      Button(label: "Close", data_hull_send: "DialogMachine:CLOSE")
        \\    }
        \\    Stack(label: "ToastWrap", data_hull_machine: "ToastQueueMachine") {}
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-machine=\"DialogMachine\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-send=\"DialogMachine:OPEN\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "new Int8Array([") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "const _mBuf=new ArrayBuffer(2),_mState=new Uint8Array(_mBuf)") != null);

    try hot.evalJsWithNode(gpa, dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\assert(_mBuf instanceof ArrayBuffer && _mBuf.byteLength === 2, '1 byte per machine');
        \\assert(_mState instanceof Uint8Array && _mState.length === 2, 'Uint8Array slab');
        \\assert(window.__hullMachines === MACHINES && ui.machines === MACHINES && window.__hull.machineBuf === _mBuf, 'public APIs');
        \\const dlgEl = mk('div', { 'data-hull-machine': 'DialogMachine' });
        \\const openBtn = mk('button', { 'data-hull-send': 'DialogMachine:OPEN' }, 'Open');
        \\const closeBtn = mk('button', { 'data-hull-send': 'DialogMachine:CLOSE' }, 'Close');
        \\dlgEl.appendChild(openBtn); dlgEl.appendChild(closeBtn);
        \\const toastEl = mk('div', { 'data-hull-machine': 'ToastQueueMachine' });
        \\_docRoot.appendChild(dlgEl); _docRoot.appendChild(toastEl);
        \\const evs = [];
        \\window.addEventListener('slab:machine', e => evs.push(e.detail));
        \\mount(_docRoot);
        \\assert(dlgEl.getAttribute('data-machine-state') === 'Closed', 'init DialogMachine sync');
        \\assert(toastEl.getAttribute('data-machine-state') === 'Idle', 'init ToastQueueMachine sync');
        \\// Invalid transitions rejected cleanly with zero side effects
        \\assert(MACHINES.DialogMachine.can('OPEN') && !MACHINES.DialogMachine.can('CLOSE') && !MACHINES.DialogMachine.can('BOGUS'), 'can()');
        \\assert(MACHINES.DialogMachine.send('CLOSE') === false && MACHINES.DialogMachine.send('BOGUS') === false, 'reject invalid');
        \\assert(s.do_count[0] === 0 && s.open_count[0] === 0 && s.close_count[0] === 0 && evs.length === 0, 'no hook side effects');
        \\// Declarative click triggers OPEN + do/entry hooks + DOM sync + slab:machine event
        \\openBtn.click();
        \\assert(MACHINES.DialogMachine.state() === 'Open' && MACHINES.DialogMachine.ordinal() === 1 && _mState[0] === 1, 'OPEN state');
        \\assert(s.do_count[0] === 1 && s.open_count[0] === 1 && s.close_count[0] === 0, 'do + entry hooks');
        \\assert(dlgEl.getAttribute('data-machine-state') === 'Open', 'DOM synced to Open');
        \\assert(evs.length === 1 && evs[0].machine === 'DialogMachine' && evs[0].from === 'Closed' && evs[0].to === 'Open' && evs[0].event === 'OPEN', 'slab:machine event');
        \\// Keyboard Enter on data-hull-send triggers CLOSE + exit hook
        \\closeBtn.dispatch({ type: 'keydown', key: 'Enter' });
        \\assert(MACHINES.DialogMachine.state() === 'Closed' && MACHINES.DialogMachine.ordinal() === 0, 'Enter CLOSE');
        \\assert(s.close_count[0] === 1 && dlgEl.getAttribute('data-machine-state') === 'Closed', 'exit hook + DOM sync');
        \\// Re-open then Escape inside data-hull-machine closes via ESC
        \\assert(MACHINES.DialogMachine.send('OPEN') === true && MACHINES.DialogMachine.state() === 'Open', 're-open');
        \\dlgEl.dispatch({ type: 'keydown', key: 'Escape' });
        \\assert(MACHINES.DialogMachine.state() === 'Closed' && s.close_count[0] === 2, 'Escape -> ESC');
        \\// ToastQueueMachine lifecycle + terminal state + reset()
        \\const tm = MACHINES.ToastQueueMachine;
        \\assert(tm.send('ENQUEUE') && tm.state() === 'Active' && _mState[1] === 1, 'Idle -> Active');
        \\assert(tm.send('PAUSE') && tm.state() === 'HoverPaused' && toastEl.getAttribute('data-machine-state') === 'HoverPaused', 'Active -> HoverPaused');
        \\assert(tm.send('RESUME') && tm.state() === 'Active', 'HoverPaused -> Active');
        \\assert(tm.send('DISMISS') && tm.state() === 'Dismissed' && _mState[1] === 3, 'Active -> Dismissed');
        \\assert(tm.send('RESUME') === false && !tm.can('DISMISS') && tm.state() === 'Dismissed', 'terminal rejects');
        \\tm.reset();
        \\assert(tm.state() === 'Idle' && tm.ordinal() === 0 && _mState[1] === 0 && toastEl.getAttribute('data-machine-state') === 'Idle', 'reset()');
    );
}

test "deep CSS parity: group_hover, @container, @media, and modern layout/surface props with zero !important" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Ui {
        \\  accent: #6366f1
        \\  primary: #0ea5e9
        \\}
        \\style CardStyle uses Ui {
        \\  backdrop_blur: 12px
        \\  bg_gradient: linear(135deg, Ui.primary, Ui.accent)
        \\  box_sizing: BorderBox
        \\  container_type: InlineSize
        \\  object_fit: Cover
        \\  transform: translateY(-2px) scale(1.02)
        \\
        \\  group_hover {
        \\    fg: Ui.primary
        \\    opacity: 1
        \\  }
        \\
        \\  container (min_w >= 480px) {
        \\    gap: 16px
        \\    grid_cols: 3
        \\  }
        \\
        \\  container min_w(640px) {
        \\    grid_rows: 2
        \\  }
        \\
        \\  at (min_w >= 1024px) {
        \\    max_w: 1200px
        \\  }
        \\}
        \\hull S { x: u32 }
        \\view App(s: S) uses Ui {
        \\  @dom Grid(group: true, grid_cols: 3, container_type: InlineSize, style: CardStyle) {
        \\    Stack(col_span: 2, object_fit: Contain) { Text(value: "Hero") }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "!important") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, ".b-grp:hover .b") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "{color:var(--primary)}") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "container-type:inline-size") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "@container (min-width:480px){.b") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "{grid-template-columns:repeat(3,minmax(0,1fr))}}") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "{gap:16px}}") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "@container (min-width:640px){.b") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "{grid-template-rows:repeat(2,minmax(0,1fr))}}") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "@media (min-width:1024px){.b") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "{max-width:1200px}}") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "background-image:linear-gradient(135deg,var(--primary),var(--accent))") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "backdrop-filter:blur(12px)") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "transform:translateY(-2px) scale(1.02)") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "box-sizing:border-box") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "object-fit:cover") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "object-fit:contain") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "grid-column:span 2 / span 2") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "b-grp") != null);
}

test "live Node ESM: wire + query (@stale/@cursor) + optimistic rollback (on_err) + typed route params/search" {
    const gpa = std.testing.allocator;
    const src =
        \\enum FilterMode { All Active Done }
        \\hull Tasks[64, lru] {
        \\  sync_errors: u32
        \\  id: [64]u32
        \\  done_flags: [64]u8
        \\  priority: [64]u8
        \\  index active where done_flags == 0
        \\  derived active_count: u16 = count(active)
        \\}
        \\wire Api {
        \\  base_url: "/api"
        \\  get fetch_tasks "/projects/:project_id/tasks" (project_id: u32) -> [64]Tasks @idempotent
        \\  put toggle_task "/tasks/:slot/done" (slot: u32) -> Tasks @idempotent
        \\}
        \\query tasks_query(project_id: u32) from Api.fetch_tasks -> Tasks {
        \\  @stale(30s)
        \\  @dedupe
        \\  @cursor(next_cursor)
        \\}
        \\action mark_sync_failed(t: mut Tasks) effects pure { t.sync_errors += 1 }
        \\action toggle_done(t: mut Tasks, row: Handle(Tasks))
        \\  effects Api.toggle_task @serial(by: row) on_err: mark_sync_failed
        \\{
        \\  optimistic {
        \\    let slot = row.slot
        \\    t.done_flags[slot] ^= 1
        \\  }
        \\}
        \\view ProjectView(t: Tasks) {
        \\  @dom Stack(label: "Project", role: Main) { Text(value: t.active_count) }
        \\}
        \\route "/projects/:project_id" {
        \\  params { project_id: u32 }
        \\  search { filter: FilterMode, page: u16, dense: ?bool }
        \\  preload: tasks_query
        \\  view: ProjectView
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);

    try hot.evalJsWithNode(gpa, dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\let failNextPut = false;
        \\const calls = [];
        \\const hdr = new Map([['content-type', 'application/json']]);
        \\globalThis.fetch = async (url, init) => {
        \\  calls.push({ url, method: init?.method || 'GET' });
        \\  if ((init?.method || 'GET') === 'GET') {
        \\    return { ok: true, status: 200, headers: hdr, json: async () => ({ next_cursor: 'cur_2', items: [{ id: 101, done_flags: 0, priority: 1 }, { id: 102, done_flags: 0, priority: 2 }] }) };
        \\  }
        \\  if (failNextPut) return { ok: false, status: 500, headers: hdr, json: async () => ({ error: 'server_down' }) };
        \\  return { ok: true, status: 200, headers: hdr, json: async () => ({ id: 101, done_flags: 1, priority: 1 }) };
        \\};
        \\mount(_docRoot);
        \\// 1. Route typed params + search parsing & parallel preload query
        \\const m = await router.navigate('/projects/42?filter=Active&page=3&dense=true', false);
        \\assert(m && m.params.project_id === 42 && typeof m.params.project_id === 'number', 'u32 param');
        \\assert(m.search.filter === 'Active' && m.search.page === 3 && m.search.dense === true, 'typed search');
        \\assert(calls.length === 1 && calls[0].url.startsWith('/api/projects/42/tasks'), 'preload GET fired');
        \\assert(s.count === 2 && s.id[0] === 101 && s.id[1] === 102 && s.active_count[0] === 2, 'direct-to-SoA decode');
        \\assert(queries.tasks_query.phase === 2 && queries.tasks_query.cursor === 'cur_2', 'query Ready + cursor');
        \\// @stale cache hit skips duplicate network fetch
        \\await queries.tasks_query.fetch({ project_id: 42 });
        \\assert(queries.tasks_query.fetchCount === 1 && queries.tasks_query.cacheHits === 1, '@stale cache hit');
        \\// 2. Optimistic success path
        \\const toggleId = actions.indexOf('toggle_done');
        \\const p1 = dispatch(toggleId, { slot: 0 });
        \\assert(s.done_flags[0] === 1 && s.active_count[0] === 1 && ui.pendingCount() === 1, 'immediate optimistic apply');
        \\await p1;
        \\assert(s.done_flags[0] === 1 && ui.pendingCount() === 0 && s.sync_errors[0] === 0, 'optimistic commit');
        \\// 3. Optimistic failure path -> automatic rollback + on_err action
        \\failNextPut = true;
        \\const p2 = dispatch(toggleId, { slot: 1 });
        \\assert(s.done_flags[1] === 1 && s.active_count[0] === 0 && ui.pendingCount() === 1, 'optimistic speculative flip');
        \\await p2;
        \\assert(s.done_flags[1] === 0 && s.active_count[0] === 1 && ui.pendingCount() === 0, 'automatic rollback');
        \\assert(ui.lastError() === 'server_down' && s.sync_errors[0] === 1, 'on_err mark_sync_failed ran');
    );
}

test "first-class typography/surface/interaction CSS props compile to exact standard CSS with zero !important" {
    const gpa = std.testing.allocator;
    const src =
        \\style MetricsStyle {
        \\  tabular_nums: true
        \\  white_space: Nowrap
        \\  user_select: None
        \\  pointer_events: None
        \\  overscroll: Contain
        \\  backdrop_blur: 12px
        \\  aspect: "16/9"
        \\  letter_spacing: -0.01em
        \\  line_height: 1.5
        \\  shrink: 0
        \\  grow: 1
        \\  truncate: true
        \\}
        \\style CodeStyle {
        \\  tabular_nums: false
        \\  white_space: Pre
        \\  user_select: Text
        \\  pointer_events: Auto
        \\  overscroll: None
        \\  backdrop_blur: None
        \\  aspect: 16/9
        \\  letter_spacing: 0.04em
        \\  line_height: 20px
        \\  truncate: false
        \\}
        \\style ExtraVariants {
        \\  white_space: PreWrap
        \\  user_select: All
        \\  overscroll: Auto
        \\  aspect: 1
        \\}
        \\style ResetVariants {
        \\  white_space: Normal
        \\  user_select: Auto
        \\}
        \\hull S { x: u32 }
        \\view App(s: S) {
        \\  @dom Stack(role: Main, style: MetricsStyle) {
        \\    Stack(style: CodeStyle, tabular_nums: true, white_space: PreWrap, user_select: All, pointer_events: None, overscroll: Contain, backdrop_blur: 8px, aspect: 4/3, letter_spacing: -0.02em, line_height: 1.25, shrink: 0, grow: 2, truncate: true) {
        \\      Text(style: ExtraVariants, value: "KPI")
        \\      Text(style: ResetVariants, value: "Reset")
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "!important") == null);
    const expected = [_][]const u8{
        "{font-variant-numeric:tabular-nums}\n",
        "{font-variant-numeric:normal}\n",
        "{white-space:nowrap}\n",
        "{white-space:pre}\n",
        "{white-space:pre-wrap}\n",
        "{white-space:normal}\n",
        "{user-select:none}\n",
        "{user-select:text}\n",
        "{user-select:all}\n",
        "{user-select:auto}\n",
        "{pointer-events:none}\n",
        "{pointer-events:auto}\n",
        "{overscroll-behavior:contain}\n",
        "{overscroll-behavior:none}\n",
        "{overscroll-behavior:auto}\n",
        "{backdrop-filter:blur(12px);-webkit-backdrop-filter:blur(12px)}\n",
        "{backdrop-filter:blur(8px);-webkit-backdrop-filter:blur(8px)}\n",
        "{backdrop-filter:none;-webkit-backdrop-filter:none}\n",
        "{aspect-ratio:16/9}\n",
        "{aspect-ratio:4/3}\n",
        "{aspect-ratio:1}\n",
        "{letter-spacing:-0.01em}\n",
        "{letter-spacing:-0.02em}\n",
        "{letter-spacing:0.04em}\n",
        "{line-height:1.5}\n",
        "{line-height:20px}\n",
        "{line-height:1.25}\n",
        "{flex-shrink:0}\n",
        "{flex-grow:1}\n",
        "{flex-grow:2}\n",
        "{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}\n",
    };
    for (expected) |needle| {
        if (std.mem.indexOf(u8, bundle.css, needle) == null) {
            std.debug.print("Missing CSS rule: {s}\nFull CSS:\n{s}\n", .{ needle, bundle.css });
            return error.MissingExpectedCssRule;
        }
    }
}
