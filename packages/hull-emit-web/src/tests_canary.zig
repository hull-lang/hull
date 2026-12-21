//! Zero-Sidecar Canary tests (Steps 1a, 1b, and 4a):
//! - Step 1a: Slab string-literal unescaping (`\"`, `\\`, `\n`, `\t`, `\r`) before HTML escaping (zero `\&quot;` leak)
//! - Step 1b: `<title>` emission from root `@dom` container `title:` prop or route `title:` metadata (with fallback)
//! - Step 4a: Compiled 1-byte `machine` state reflection via `data-hull-state`, `dataset.hullState`, and `slab:machine`

const std = @import("std");
const syntax = @import("hull_syntax");
const web = @import("root.zig");
const hot = @import("tests_hotpath.zig");
const u = web.emit_util;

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

test "Step 1a: Slab string-literal escapes unescape before HTML escaping with zero \\&quot; leak" {
    const gpa = std.testing.allocator;

    // Direct helper check
    var direct: std.ArrayList(u8) = .empty;
    defer direct.deinit(gpa);
    try u.appendHtmlUnescapedStr(gpa, &direct, "Use \\\"slab\\\" \\\\ fast\\n\\t<tag>&'x'");
    try std.testing.expectEqualStrings("Use &quot;slab&quot; \\ fast\n\t&lt;tag&gt;&amp;&#39;x&#39;", direct.items);

    const src =
        \\hull State { n: u32 }
        \\action log_msg(s: mut State, msg: Str) effects pure { s.n += 1 }
        \\view QuoteCard(who: Str) {
        \\  Text(label: "Say \"{who}\" \\ ok")
        \\}
        \\view App(s: State) {
        \\  @dom Stack(role: Main, aria_label: "Say \"hi\" \\ now") {
        \\    Text(label: "Use \"slab\" \\ fast")
        \\    Text(text: "Line1\n\t\"Quoted\" \\ end")
        \\    Button(label: "Run \"cmd\"", action: log_msg("arg \"1\" \\ x"))
        \\    QuoteCard(who: "a\\b")
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "\\&quot;") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, ">Use &quot;slab&quot; \\ fast</span>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "aria-label=\"Use &quot;slab&quot; \\ fast\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "aria-label=\"Say &quot;hi&quot; \\ now\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, ">Line1\n\t&quot;Quoted&quot; \\ end</span>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-payload=\"arg &quot;1&quot; \\ x\"") != null);
    // Composed param substitution must not double-unescape `who: "a\\b"` -> `a\b`
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, ">Say &quot;a\\b&quot; \\ ok</span>") != null);
}

test "Step 1b: <title> honors root @dom title: prop, route title:, and preserves ViewName fallback" {
    const gpa = std.testing.allocator;

    // 1. Root @dom container title: prop (with escapes + HTML special chars)
    {
        const src =
            \\hull S { x: u32 }
            \\view App(s: S) {
            \\  @dom Stack(role: Main, title: "Slab \"Docs\" & Guide") {
            \\    Stack(title: "Child title must not override") {
            \\      Text(label: "Hello")
            \\    }
            \\  }
            \\}
        ;
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
        var bundle = try web.emitWebBundle(gpa, src, &unit);
        defer bundle.deinit(gpa);

        try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<title>Slab &quot;Docs&quot; &amp; Guide</title>") != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-view=\"App\"") != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.html, "\\&quot;") == null);
    }

    // 2. Route metadata title: when root @dom omits title:
    {
        const src =
            \\hull S { x: u32 }
            \\view DocsHome(s: S) {
            \\  @dom Stack(role: Main) { Text(label: "Docs") }
            \\}
            \\route "/" { view: DocsHome, title: "Zero-Sidecar Docs" }
        ;
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);
        var bundle = try web.emitWebBundle(gpa, src, &unit);
        defer bundle.deinit(gpa);

        try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<title>Zero-Sidecar Docs</title>") != null);
        try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-view=\"DocsHome\"") != null);
    }

    // 3. Fallback to view name when omitted (nested child title: does not hijack)
    {
        const src =
            \\hull S { x: u32 }
            \\view FallbackView(s: S) {
            \\  @dom Stack(role: Main) {
            \\    Stack(title: "Nested Card Title") { Text(label: "Body") }
            \\  }
            \\}
        ;
        var unit = try syntax.parseUnit(gpa, src);
        defer unit.deinit(gpa);
        var bundle = try web.emitWebBundle(gpa, src, &unit);
        defer bundle.deinit(gpa);

        try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<title>FallbackView</title>") != null);
    }
}

test "Step 4a: live Node ESM reflects SidebarMachine 1-byte state to data-hull-state & dataset.hullState" {
    const gpa = std.testing.allocator;
    const src =
        \\hull UiState { dummy: u8 }
        \\machine SidebarMachine {
        \\  initial: Closed
        \\  state Closed { on OPEN_MOBILE -> MobileOpen }
        \\  state MobileOpen {
        \\    on CLOSE_MOBILE -> Closed
        \\    on ESC -> Closed
        \\  }
        \\}
        \\view App(st: UiState) {
        \\  @dom Stack(role: Main, title: "Docs Shell") {
        \\    Stack(data_hull_machine: "SidebarMachine") {
        \\      Button(label: "Menu", data_hull_send: "SidebarMachine:OPEN_MOBILE")
        \\      Button(label: "Close", data_hull_send: "SidebarMachine:CLOSE_MOBILE")
        \\    }
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);

    // SSR HTML carries initial data-hull-state for zero-FOUC CSS styling
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-machine=\"SidebarMachine\" data-hull-state=\"Closed\"") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-send=\"SidebarMachine:OPEN_MOBILE\"") != null);

    try hot.evalJsWithNode(gpa, dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\const sidebarA = mk('aside', { 'data-hull-machine': 'SidebarMachine' });
        \\const sidebarB = mk('div', { 'data-hull-machine': 'SidebarMachine' });
        \\const openBtn = mk('button', { 'data-hull-send': 'SidebarMachine:OPEN_MOBILE' }, 'Menu');
        \\const closeBtn = mk('button', { 'data-hull-send': 'SidebarMachine:CLOSE_MOBILE' }, 'Close');
        \\sidebarA.appendChild(openBtn); sidebarA.appendChild(closeBtn);
        \\_docRoot.appendChild(sidebarA); _docRoot.appendChild(sidebarB);
        \\const events = [];
        \\window.addEventListener('slab:machine', e => events.push(e.detail));
        \\mount(_docRoot);
        \\// Boot reflection on every [data-hull-machine="SidebarMachine"] element
        \\assert(sidebarA.getAttribute('data-hull-state') === 'Closed' && sidebarA.dataset.hullState === 'Closed', 'boot A Closed');
        \\assert(sidebarB.getAttribute('data-hull-state') === 'Closed' && sidebarB.dataset.hullState === 'Closed', 'boot B Closed');
        \\// Click [data-hull-send="SidebarMachine:OPEN_MOBILE"] -> 1-byte transition + DOM data-hull-state="MobileOpen"
        \\openBtn.click();
        \\assert(_mState[0] === 1 && MACHINES.SidebarMachine.state() === 'MobileOpen', '1-byte slab transitioned');
        \\assert(sidebarA.getAttribute('data-hull-state') === 'MobileOpen' && sidebarA.dataset.hullState === 'MobileOpen', 'A MobileOpen');
        \\assert(sidebarB.getAttribute('data-hull-state') === 'MobileOpen' && sidebarB.dataset.hullState === 'MobileOpen', 'B MobileOpen');
        \\assert(events.length === 1 && events[0].machine === 'SidebarMachine' && events[0].state === 'MobileOpen' && events[0].event === 'OPEN_MOBILE', 'CustomEvent slab:machine');
        \\// Close transitions back to Closed
        \\closeBtn.click();
        \\assert(_mState[0] === 0 && sidebarA.getAttribute('data-hull-state') === 'Closed' && sidebarA.dataset.hullState === 'Closed', 'close back to Closed');
        \\assert(events.length === 2 && events[1].state === 'Closed' && events[1].event === 'CLOSE_MOBILE', 'second event');
    );
}
