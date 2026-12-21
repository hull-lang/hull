//! Tests for First-Class Interactive Event Callbacks (`on_click`, `on_input`, `on_change`,
//! `on_submit`, `on_keydown`, `on_focus`, `on_blur`), Payload Binding, Composed Callback
//! Forwarding, `Str` Scalar Bindings, and Tree-Shaking (`tests_events.zig`).

const std = @import("std");
const syntax = @import("hull_syntax");
const web = @import("root.zig");
const hot = @import("tests_hotpath.zig");

const ev_dom_prelude =
    \\globalThis.window = globalThis;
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
    \\class Txt { constructor(v) { this.data = String(v); this.nodeType = 3; } }
    \\class El {
    \\  constructor(tag) {
    \\    this.tagName = tag.toUpperCase(); this.children = []; this.attrs = {}; this.listeners = {};
    \\    this.parentNode = null; this.hidden = false; this.disabled = false; this.value = ''; this.checked = false;
    \\    this.style = { _p: {}, setProperty(k, v) { this._p[k] = v; this[k] = v; }, getPropertyValue(k) { return this._p[k] || ''; } };
    \\  }
    \\  get type() { return this.attrs.type || ''; }
    \\  get firstChild() { return this.children[0] || null; }
    \\  get textContent() { return this.children.map(c => c.nodeType === 3 ? c.data : c.textContent).join(''); }
    \\  set textContent(v) { this.children = v !== '' ? [new Txt(v)] : []; }
    \\  appendChild(c) { c.parentNode = this; this.children.push(c); return c; }
    \\  setAttribute(k, v) { this.attrs[k] = String(v); }
    \\  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
    \\  closest(sel) { let cur = this; while (cur) { if (matchSel(cur, sel)) return cur; cur = cur.parentNode; } return null; }
    \\  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
    \\  dispatchEvent(ev) {
    \\    Object.defineProperty(ev, 'target', { value: this, configurable: true });
    \\    if (!ev.preventDefault) ev.preventDefault = () => { ev.defaultPrevented = true; };
    \\    let cur = this;
    \\    while (cur) {
    \\      const h = cur['on' + ev.type]; if (typeof h === 'function') h(ev);
    \\      for (const fn of [...(cur.listeners[ev.type] || [])]) fn(ev);
    \\      if (ev.bubbles === false) break;
    \\      cur = cur.parentNode;
    \\    }
    \\    return !ev.defaultPrevented;
    \\  }
    \\  querySelectorAll(sel) {
    \\    const out = [];
    \\    const walk = n => { for (const c of n.children) { if (c.nodeType === 3) continue; if (matchSel(c, sel)) out.push(c); walk(c); } };
    \\    walk(this); return out;
    \\  }
    \\}
    \\const _docRoot = new El('div'); _docRoot.setAttribute('id', 'hull-root');
    \\globalThis.document = {
    \\  documentElement: new El('html'), activeElement: null,
    \\  createElement: tag => new El(tag),
    \\  addEventListener: () => {},
    \\  querySelectorAll: sel => sel === '#hull-root' ? [_docRoot] : _docRoot.querySelectorAll(sel),
    \\};
    \\function mk(tag, attrs, txt) {
    \\  const e = new El(tag);
    \\  if (attrs) for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
    \\  if (txt != null) e.textContent = txt;
    \\  return e;
    \\}
;

test "tree-shaking: counter.hull < 3,050 B raw with ZERO unused event listeners" {
    const gpa = std.testing.allocator;
    const src = try std.Io.Dir.cwd().readFileAlloc(std.testing.io, "tests/fixtures/counter.hull", gpa, .limited(64 * 1024));
    defer gpa.free(src);

    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(bundle.js.len < 3050);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "oninput") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "onchange") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "onkeydown") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "onsubmit") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "onfocusin") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "onfocusout") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "slab:change") == null);
}

test "event attribute emission across primitives, containers, payloads, and composed forwarding" {
    const gpa = std.testing.allocator;
    const src =
        \\enum Mode { Light Dark }
        \\hull AppState {
        \\  count: u32
        \\  mode: Mode
        \\  query: Str
        \\  enabled: bool
        \\  volume: u32
        \\  submits: u32
        \\  last_key: Str
        \\  focused: bool
        \\}
        \\action inc(st: mut AppState) effects pure { st.count += 1 }
        \\action set_mode(st: mut AppState, m: Mode) effects pure { st.mode = m }
        \\action set_query(st: mut AppState, val: Str) effects pure { st.query = val }
        \\action set_enabled(st: mut AppState, val: bool) effects pure { st.enabled = val }
        \\action set_vol(st: mut AppState, val: u32) effects pure { st.volume = val }
        \\action do_submit(st: mut AppState) effects pure { st.submits += 1 }
        \\action on_key(st: mut AppState, k: Str) effects pure { st.last_key = k }
        \\action on_foc(st: mut AppState) effects pure { st.focused = true }
        \\action on_bl(st: mut AppState) effects pure { st.focused = false }
        \\view CardButton(label: Str, on_click: Action) {
        \\  Button(label: label, on_click: on_click)
        \\}
        \\view UiInput(on_input: Action) {
        \\  Input(placeholder: "Search", on_input: on_input)
        \\}
        \\view App(st: AppState) {
        \\  @dom Stack(role: Main, label: "Events", on_submit: do_submit) {
        \\    CardButton(label: "Go", on_click: inc)
        \\    CardButton(label: "Dark", on_click: set_mode(Mode.Dark))
        \\    Card(on_click: inc) { Badge(label: "Tag", on_click: inc) }
        \\    UiInput(on_input: set_query)
        \\    Input(on_keydown: on_key, on_focus: on_foc, on_blur: on_bl)
        \\    Switch(label: "Alerts", behavior: "selection", on_change: set_enabled)
        \\    Slider(label: "Vol", min: 0, max: 100, step: 5, value: 20, behavior: "slider", on_change: set_vol)
        \\    Text(value: st.query)
        \\    Text(value: st.count)
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-on-submit=\"5\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-action=\"0\">Go</button>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-action=\"1\" data-hull-payload=\"1\">Dark</button>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<div data-hull-action=\"0\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<span aria-label=\"Tag\" data-hull-action=\"0\">Tag</span>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "placeholder=\"Search\" data-hull-input=\"1\" data-hull-on-input=\"2\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-on-keydown=\"6\" data-hull-on-focus=\"7\" data-hull-on-blur=\"8\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "role=\"switch\" aria-checked=\"false\" aria-label=\"Alerts\" data-hull-on-change=\"3\" data-hull-behavior=\"selection\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "role=\"slider\" tabindex=\"0\" aria-valuemin=\"0\" aria-valuemax=\"100\" aria-valuenow=\"20\" aria-label=\"Vol\" data-hull-on-change=\"4\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<span data-hull-bind=\"query\"></span>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "\"query\":\"\"") != null);
}

test "live Node ESM: composed on_click, Str on_input, Switch/Slider slab:change, on_submit, on_keydown, on_focus/on_blur" {
    const gpa = std.testing.allocator;
    const src =
        \\enum Mode { Light Dark }
        \\hull AppState {
        \\  count: u32
        \\  mode: Mode
        \\  query: Str
        \\  num_val: u32
        \\  enabled: bool
        \\  volume: u32
        \\  submits: u32
        \\  last_key: Str
        \\  focused: bool
        \\}
        \\action inc(st: mut AppState) effects pure { st.count += 1 }
        \\action set_mode(st: mut AppState, m: Mode) effects pure { st.mode = m }
        \\action set_query(st: mut AppState, val: Str) effects pure { st.query = val }
        \\action set_num(st: mut AppState, val: u32) effects pure { st.num_val = val }
        \\action set_enabled(st: mut AppState, val: bool) effects pure { st.enabled = val }
        \\action set_vol(st: mut AppState, val: u32) effects pure { st.volume = val }
        \\action do_submit(st: mut AppState) effects pure { st.submits += 1 }
        \\action on_key(st: mut AppState, k: Str) effects pure { st.last_key = k }
        \\action on_foc(st: mut AppState) effects pure { st.focused = true }
        \\action on_bl(st: mut AppState) effects pure { st.focused = false }
        \\view CardButton(label: Str, on_click: Action) {
        \\  Button(label: label, on_click: on_click)
        \\}
        \\view UiInput(on_input: Action) {
        \\  Input(on_input: on_input)
        \\}
        \\view App(st: AppState) {
        \\  @dom Stack(role: Main, label: "App", on_submit: do_submit) {
        \\    CardButton(label: "Go", on_click: inc)
        \\    CardButton(label: "Dark", on_click: set_mode(Mode.Dark))
        \\    UiInput(on_input: set_query)
        \\    Input(type: "number", on_input: set_num, on_keydown: on_key, on_focus: on_foc, on_blur: on_bl)
        \\    Switch(label: "Alerts", behavior: "selection", on_change: set_enabled)
        \\    Slider(label: "Vol", min: 0, max: 100, step: 5, value: 20, behavior: "slider", on_change: set_vol)
        \\    Text(value: st.count)
        \\    Text(value: st.query)
        \\    Text(value: st.volume)
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);

    try hot.evalJsWithNode(gpa, ev_dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\const form = mk('div', { 'data-hull-on-submit': '6' });
        \\const goBtn = mk('button', { 'data-hull-action': '0' }, 'Go');
        \\const darkBtn = mk('button', { 'data-hull-action': '1', 'data-hull-payload': '1' }, 'Dark');
        \\const qInp = mk('input', { type: 'text', 'data-hull-on-input': '2' });
        \\const nInp = mk('input', { type: 'number', 'data-hull-on-input': '3', 'data-hull-on-keydown': '7', 'data-hull-on-focus': '8', 'data-hull-on-blur': '9' });
        \\const sw = mk('button', { role: 'switch', 'aria-checked': 'false', 'data-hull-behavior': 'selection', 'data-hull-on-change': '4' }, 'Alerts');
        \\const sl = mk('div', { role: 'slider', tabindex: '0', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': '20', step: '5', 'data-hull-behavior': 'slider', 'data-hull-on-change': '5' });
        \\const cntTxt = mk('span', { 'data-hull-bind': 'count' }, '0');
        \\const qTxt = mk('span', { 'data-hull-bind': 'query' });
        \\const volTxt = mk('span', { 'data-hull-bind': 'volume' }, '0');
        \\for (const c of [goBtn, darkBtn, qInp, nInp, sw, sl, cntTxt, qTxt, volTxt]) form.appendChild(c);
        \\_docRoot.appendChild(form);
        \\mount(_docRoot);
        \\assert(qTxt.firstChild.data === '', 'Str initial bind patched to empty');
        \\// 1. Composed on_click & payload binding
        \\goBtn.dispatchEvent({ type: 'click', bubbles: true });
        \\goBtn.dispatchEvent({ type: 'click', bubbles: true });
        \\assert(s.count[0] === 2 && cntTxt.firstChild.data === '2', 'on_click increments SoA & patches Text');
        \\darkBtn.dispatchEvent({ type: 'click', bubbles: true });
        \\assert(s.mode[0] === 1, 'on_click payload sets enum ordinal');
        \\// 2. on_input updates Str column & patches bound Text, plus numeric input coercion
        \\qInp.value = 'hello';
        \\qInp.dispatchEvent({ type: 'input', bubbles: true });
        \\assert(s.query[0] === 'hello' && qTxt.firstChild.data === 'hello', 'on_input Str live patch');
        \\nInp.value = '77';
        \\nInp.dispatchEvent({ type: 'input', bubbles: true });
        \\assert(s.num_val[0] === 77, 'on_input number coercion');
        \\// 3. on_change via Switch (selection -> slab:change) & Slider (slider -> slab:change)
        \\sw.dispatchEvent({ type: 'click', bubbles: true });
        \\assert(sw.getAttribute('aria-checked') === 'true' && s.enabled[0] === 1, 'Switch slab:change enables');
        \\sw.dispatchEvent({ type: 'click', bubbles: true });
        \\assert(sw.getAttribute('aria-checked') === 'false' && s.enabled[0] === 0, 'Switch slab:change disables');
        \\sl.dispatchEvent({ type: 'keydown', key: 'ArrowRight', bubbles: true });
        \\assert(sl.getAttribute('aria-valuenow') === '25' && s.volume[0] === 25 && volTxt.firstChild.data === '25', 'Slider ArrowRight slab:change');
        \\sl.dispatchEvent({ type: 'keydown', key: 'End', bubbles: true });
        \\assert(s.volume[0] === 100 && volTxt.firstChild.data === '100', 'Slider End slab:change');
        \\// 4. on_keydown + Enter on_submit + explicit submit
        \\const kEv = { type: 'keydown', key: 'Enter', bubbles: true };
        \\nInp.dispatchEvent(kEv);
        \\assert(s.last_key[0] === 'Enter' && s.submits[0] === 1 && kEv.defaultPrevented, 'Enter triggers on_keydown & on_submit');
        \\const sEv = { type: 'submit', bubbles: true };
        \\form.dispatchEvent(sEv);
        \\assert(s.submits[0] === 2 && sEv.defaultPrevented, 'submit event triggers on_submit');
        \\// 5. on_focus / on_blur
        \\nInp.dispatchEvent({ type: 'focusin', bubbles: true });
        \\assert(s.focused[0] === 1, 'focusin sets focused=1');
        \\nInp.dispatchEvent({ type: 'focusout', bubbles: true });
        \\assert(s.focused[0] === 0, 'focusout sets focused=0');
    );
}
