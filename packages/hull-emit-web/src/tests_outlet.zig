//! Zero-Sidecar Canary Step 2: Persistent Shared Route Shell (`Outlet()`) tests (`tests_outlet.zig`).
//! Verifies:
//! - Single persistent shell (Sidebar + TopBar + CommandPalette + Toaster) wrapping `<div data-hull-outlet="1">`
//! - Zero shell duplication across 4 routed pages + measurable HTML size savings vs. stamped shells
//! - Live Node ESM router navigation keeping exact Sidebar/CommandPalette/Toaster DOM nodes & machine state mounted
//! - Composed helper shell (`DocsApp -> AppChrome -> Outlet()`), explicit `layout:`, duplicate view dedup, recursion guard
//! - 100% backwards-compatibility for non-`Outlet()` multi-route apps

const std = @import("std");
const syntax = @import("hull_syntax");
const web = @import("root.zig");
const hot = @import("tests_hotpath.zig");

fn countOccurrences(haystack: []const u8, needle: []const u8) usize {
    var n: usize = 0;
    var pos: usize = 0;
    while (std.mem.indexOfPos(u8, haystack, pos, needle)) |idx| {
        n += 1;
        pos = idx + needle.len;
    }
    return n;
}

const dom_prelude =
    \\const _winL = {}, _docL = {};
    \\globalThis.window = globalThis;
    \\globalThis.location = { protocol: 'https:', pathname: '/docs/index.html', search: '', hash: '' };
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
    \\  querySelector(sel) { return this.querySelectorAll(sel)[0] || null; }
    \\  querySelectorAll(sel) { const out = [], w = n => { for (const c of n.children) { if (matchSel(c, sel)) out.push(c); w(c); } }; w(this); return out; }
    \\}
    \\const _docRoot = new El('div'); _docRoot.id = 'hull-root';
    \\globalThis.document = {
    \\  documentElement: new El('html'), createElement: tag => new El(tag), getElementById: id => id === 'hull-root' ? _docRoot : null,
    \\  addEventListener: (ev, fn) => (_docL[ev] ||= []).push(fn), querySelectorAll: sel => sel === '#hull-root' ? [_docRoot] : _docRoot.querySelectorAll(sel),
    \\};
    \\const mk = (tag, attrs, txt) => { const e = new El(tag); if (attrs) for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); if (txt != null) e.textContent = txt; return e; };
;

const shared_shell_defs =
    \\theme DocsTheme {
    \\  bg: #ffffff
    \\  fg: #09090b
    \\  surface: #f4f4f5
    \\  fg_muted: #52525b
    \\  primary: #18181b
    \\  primary_fg: #fafafa
    \\  border: #e4e4e7
    \\  ring: #18181b
    \\}
    \\hull DocsState { visits: u32 }
    \\machine SidebarMachine {
    \\  initial: Closed
    \\  state Closed { on OPEN_MOBILE -> MobileOpen }
    \\  state MobileOpen {
    \\    on CLOSE_MOBILE -> Closed
    \\    on ESC -> Closed
    \\  }
    \\}
    \\style NavLink uses DocsTheme {
    \\  cursor: Pointer
    \\  h: 32px
    \\  fg: DocsTheme.fg
    \\  hover { bg: DocsTheme.surface }
    \\  focus_visible { outline: None, ring: 2px DocsTheme.ring }
    \\}
    \\view Sidebar(s: DocsState) uses DocsTheme {
    \\  Aside(id: "docs-sidebar", data_hull_machine: "SidebarMachine", label: "Docs sidebar") {
    \\    Nav(label: "Docs navigation") {
    \\      Link(to: "/", style: NavLink, label: "Overview")
    \\      Link(to: "/page2", style: NavLink, label: "Page 2")
    \\      Link(to: "/page3", style: NavLink, label: "Page 3")
    \\      Link(to: "/page4", style: NavLink, label: "Page 4")
    \\    }
    \\    Button(label: "Close sidebar", data_hull_send: "SidebarMachine:CLOSE_MOBILE")
    \\  }
    \\}
    \\view TopBar(s: DocsState) uses DocsTheme {
    \\  Header(id: "docs-topbar", label: "Top bar") {
    \\    Button(label: "Menu", data_hull_send: "SidebarMachine:OPEN_MOBILE")
    \\    Button(label: "Search", data_hull_open_target: "cmd-palette")
    \\  }
    \\}
    \\view CommandPalette(s: DocsState) uses DocsTheme {
    \\  Dialog(id: "cmd-palette", label: "Command palette") {
    \\    Text(value: "Quick jump")
    \\    Button(role: Option, to: "/page2", label: "Jump to Page 2")
    \\    Button(role: Option, to: "/page3", label: "Jump to Page 3")
    \\    Button(role: Option, to: "/page4", label: "Jump to Page 4")
    \\  }
    \\}
    \\view Toaster(s: DocsState) uses DocsTheme {
    \\  Section(id: "docs-toaster", data_hull_toast_region: "1", label: "Notifications") {
    \\    Text(value: "Toast host")
    \\  }
    \\}
;

test "Step 2: 4-route Outlet() app emits Sidebar/TopBar/CommandPalette/Toaster ONCE, houses all 4 routes inside data-hull-outlet, saves HTML bytes, and navigates live in Node ESM" {
    const gpa = std.testing.allocator;

    const outlet_src = shared_shell_defs ++
        \\view DocsApp(s: DocsState) uses DocsTheme {
        \\  @dom Stack(dir: Row, title: "Slab Docs Shell") {
        \\    Sidebar(s: s)
        \\    Stack(dir: Col) {
        \\      TopBar(s: s)
        \\      Main { Outlet() }
        \\    }
        \\    CommandPalette(s: s)
        \\    Toaster(s: s)
        \\  }
        \\}
        \\view HomePage(s: DocsState) uses DocsTheme { @dom Section(label: "Overview") { Heading(level: 1, label: "Overview") Text(value: s.visits) } }
        \\view Page2(s: DocsState) uses DocsTheme { @dom Section(label: "Page 2") { Heading(level: 1, label: "Language Guide") Text(value: "Page 2 body") } }
        \\view Page3(s: DocsState) uses DocsTheme { @dom Section(label: "Page 3") { Heading(level: 1, label: "Verifier") Text(value: "Page 3 body") } }
        \\view Page4(s: DocsState) uses DocsTheme { @dom Section(label: "Page 4") { Heading(level: 1, label: "Runtime") Text(value: "Page 4 body") } }
        \\route "/" { view: HomePage }
        \\route "/page2" { view: Page2 }
        \\route "/page3" { view: Page3 }
        \\route "/page4" { view: Page4 }
    ;

    const stamped_src = shared_shell_defs ++
        \\view HomePage(s: DocsState) uses DocsTheme { @dom Stack(dir: Row, title: "Slab Docs Shell") { Sidebar(s: s) Stack(dir: Col) { TopBar(s: s) Main { Section(label: "Overview") { Heading(level: 1, label: "Overview") Text(value: s.visits) } } } CommandPalette(s: s) Toaster(s: s) } }
        \\view Page2(s: DocsState) uses DocsTheme { @dom Stack(dir: Row) { Sidebar(s: s) Stack(dir: Col) { TopBar(s: s) Main { Section(label: "Page 2") { Heading(level: 1, label: "Language Guide") Text(value: "Page 2 body") } } } CommandPalette(s: s) Toaster(s: s) } }
        \\view Page3(s: DocsState) uses DocsTheme { @dom Stack(dir: Row) { Sidebar(s: s) Stack(dir: Col) { TopBar(s: s) Main { Section(label: "Page 3") { Heading(level: 1, label: "Verifier") Text(value: "Page 3 body") } } } CommandPalette(s: s) Toaster(s: s) } }
        \\view Page4(s: DocsState) uses DocsTheme { @dom Stack(dir: Row) { Sidebar(s: s) Stack(dir: Col) { TopBar(s: s) Main { Section(label: "Page 4") { Heading(level: 1, label: "Runtime") Text(value: "Page 4 body") } } } CommandPalette(s: s) Toaster(s: s) } }
        \\route "/" { view: HomePage }
        \\route "/page2" { view: Page2 }
        \\route "/page3" { view: Page3 }
        \\route "/page4" { view: Page4 }
    ;

    var unit = try syntax.parseUnit(gpa, outlet_src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var bundle = try web.emitWebBundleOpts(gpa, outlet_src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);

    var s_unit = try syntax.parseUnit(gpa, stamped_src);
    defer s_unit.deinit(gpa);
    var s_bundle = try web.emitWebBundle(gpa, stamped_src, &s_unit);
    defer s_bundle.deinit(gpa);

    // 1. Shell components appear EXACTLY ONCE (not 4x!)
    try std.testing.expectEqual(@as(usize, 1), countOccurrences(bundle.html, "id=\"docs-sidebar\""));
    try std.testing.expectEqual(@as(usize, 1), countOccurrences(bundle.html, "id=\"docs-topbar\""));
    try std.testing.expectEqual(@as(usize, 1), countOccurrences(bundle.html, "id=\"cmd-palette\""));
    try std.testing.expectEqual(@as(usize, 1), countOccurrences(bundle.html, "id=\"docs-toaster\""));
    try std.testing.expectEqual(@as(usize, 1), countOccurrences(bundle.html, "data-hull-machine=\"SidebarMachine\""));
    try std.testing.expectEqual(@as(usize, 1), countOccurrences(bundle.html, "<div data-hull-outlet=\"1\">"));
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "<title>Slab Docs Shell</title>") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.html, "data-hull-view=\"HomePage\"") != null);

    // Confirm stamped baseline had 4x duplication and Outlet() dramatically shrinks index.html
    try std.testing.expectEqual(@as(usize, 4), countOccurrences(s_bundle.html, "id=\"docs-sidebar\""));
    try std.testing.expectEqual(@as(usize, 4), countOccurrences(s_bundle.html, "id=\"cmd-palette\""));
    try std.testing.expect(bundle.html.len * 2 < s_bundle.html.len);

    // 2. All 4 <section data-hull-route-view="..."> live INSIDE <div data-hull-outlet="1">...</div>
    const outlet_open = std.mem.indexOf(u8, bundle.html, "<div data-hull-outlet=\"1\">").?;
    const main_close = std.mem.indexOfPos(u8, bundle.html, outlet_open, "</main>").?;
    const outlet_region = bundle.html[outlet_open..main_close];
    try std.testing.expectEqual(@as(usize, 4), countOccurrences(bundle.html, "data-hull-route-view="));
    try std.testing.expectEqual(@as(usize, 4), countOccurrences(outlet_region, "data-hull-route-view="));
    try std.testing.expect(std.mem.indexOf(u8, outlet_region, "<section data-hull-route-view=\"HomePage\">") != null);
    try std.testing.expect(std.mem.indexOf(u8, outlet_region, "<section data-hull-route-view=\"Page2\" hidden>") != null);
    try std.testing.expect(std.mem.indexOf(u8, outlet_region, "<section data-hull-route-view=\"Page3\" hidden>") != null);
    try std.testing.expect(std.mem.indexOf(u8, outlet_region, "<section data-hull-route-view=\"Page4\" hidden>") != null);

    // 3. Live Node ESM test: persistent shell stays mounted across route clicks + preserves SidebarMachine state
    try hot.evalJsWithNode(gpa, dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\const sidebar = mk('aside', { id: 'docs-sidebar', 'data-hull-machine': 'SidebarMachine' });
        \\const aHome = mk('a', { 'data-hull-route-link': '/' }, 'Overview');
        \\const aP2 = mk('a', { 'data-hull-route-link': '/page2' }, 'Page 2');
        \\const aP3 = mk('a', { 'data-hull-route-link': '/page3' }, 'Page 3');
        \\const aP4 = mk('a', { 'data-hull-route-link': '/page4' }, 'Page 4');
        \\for (const l of [aHome, aP2, aP3, aP4]) sidebar.appendChild(l);
        \\const topbar = mk('header', { id: 'docs-topbar' });
        \\const menuBtn = mk('button', { 'data-hull-send': 'SidebarMachine:OPEN_MOBILE' }, 'Menu');
        \\topbar.appendChild(menuBtn);
        \\const main = mk('main', {});
        \\const outlet = mk('div', { 'data-hull-outlet': '1' });
        \\const vHome = mk('section', { 'data-hull-route-view': 'HomePage' });
        \\const vP2 = mk('section', { 'data-hull-route-view': 'Page2' }); vP2.hidden = true;
        \\const vP3 = mk('section', { 'data-hull-route-view': 'Page3' }); vP3.hidden = true;
        \\const vP4 = mk('section', { 'data-hull-route-view': 'Page4' }); vP4.hidden = true;
        \\for (const v of [vHome, vP2, vP3, vP4]) outlet.appendChild(v);
        \\main.appendChild(outlet);
        \\const cmdPalette = mk('dialog', { id: 'cmd-palette' });
        \\const cmdOpt3 = mk('button', { role: 'option', 'data-hull-route-link': '/page3' }, 'Jump to Page 3');
        \\cmdPalette.appendChild(cmdOpt3);
        \\const toaster = mk('section', { id: 'docs-toaster', 'data-hull-toast-region': '1' });
        \\for (const n of [sidebar, topbar, main, cmdPalette, toaster]) _docRoot.appendChild(n);
        \\mount(_docRoot);
        \\assert(!vHome.hidden && vP2.hidden && vP3.hidden && vP4.hidden, 'boot shows HomePage inside outlet');
        \\assert(aHome.getAttribute('aria-current') === 'page' && aP2.getAttribute('aria-current') === null, 'boot aria-current');
        \\assert(sidebar.getAttribute('data-hull-state') === 'Closed', 'boot machine Closed');
        \\// Open mobile sidebar before navigating -> state MUST persist across route transitions!
        \\menuBtn.click();
        \\assert(sidebar.getAttribute('data-hull-state') === 'MobileOpen' && MACHINES.SidebarMachine.state() === 'MobileOpen', 'sidebar MobileOpen');
        \\// Click /page2 in persistent Sidebar
        \\aP2.click();
        \\assert(vHome.hidden && !vP2.hidden && vP3.hidden && vP4.hidden, 'outlet switched to Page2');
        \\assert(aP2.getAttribute('aria-current') === 'page' && aHome.getAttribute('aria-current') === null, 'nav link aria-current moved to /page2');
        \\assert(_docRoot.querySelector('#docs-sidebar') === sidebar, 'exact same Sidebar DOM node mounted');
        \\assert(_docRoot.querySelector('#cmd-palette') === cmdPalette, 'exact same CommandPalette DOM node mounted');
        \\assert(_docRoot.querySelector('#docs-toaster') === toaster, 'exact same Toaster DOM node mounted');
        \\assert(sidebar.getAttribute('data-hull-state') === 'MobileOpen' && MACHINES.SidebarMachine.state() === 'MobileOpen', 'SidebarMachine preserved across route click');
        \\// Navigate via CommandPalette option to /page3 (no aria-current on role=option!)
        \\cmdOpt3.click();
        \\assert(vHome.hidden && vP2.hidden && !vP3.hidden && vP4.hidden, 'outlet switched to Page3');
        \\assert(aP3.getAttribute('aria-current') === 'page' && cmdOpt3.getAttribute('aria-current') === null, 'Page3 active, option clean');
        \\// Navigate to /page4 and back to /
        \\aP4.click(); assert(!vP4.hidden && vP3.hidden && aP4.getAttribute('aria-current') === 'page', 'Page4 active');
        \\aHome.click(); assert(!vHome.hidden && vP4.hidden && aHome.getAttribute('aria-current') === 'page', 'back to HomePage');
        \\assert(_docRoot.querySelectorAll('[data-hull-outlet]').length === 1 && _docRoot.querySelectorAll('#docs-sidebar').length === 1, 'still 1 outlet & 1 sidebar');
    );
}

test "Step 2: composed helper Outlet(), explicit route layout:, bare Outlet, duplicate view dedup, recursion guard, and non-Outlet backwards-compatibility" {
    const gpa = std.testing.allocator;

    // 1. Composed helper view containing bare `Outlet` + explicit `layout:` + two routes sharing one view + nested Outlet() recursion guard
    const composed_src =
        \\hull S { n: u32 }
        \\view Chrome(s: S) {
        \\  Stack(id: "chrome-frame") {
        \\    Aside(id: "shared-nav", label: "Nav") { Link(to: "/", label: "Home") Link(to: "/alt", label: "Alt") Link(to: "/about", label: "About") }
        \\    Main { Outlet }
        \\  }
        \\}
        \\view AppShell(s: S) { @dom Stack(dir: Col) { Chrome(s: s) } }
        \\view Home(s: S) { @dom Section(label: "Home") { Text(value: "Home body") Outlet() } }
        \\view About(s: S) { @dom Section(label: "About") { Text(value: "About body") } }
        \\route "/" { view: Home, layout: AppShell, title: "Composed Docs" }
        \\route "/alt" { view: Home, layout: AppShell }
        \\route "/about" { view: About, layout: AppShell }
    ;
    var c_unit = try syntax.parseUnit(gpa, composed_src);
    defer c_unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), c_unit.parse.diagnostics.items.len);

    var c_bundle = try web.emitWebBundle(gpa, composed_src, &c_unit);
    defer c_bundle.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 1), countOccurrences(c_bundle.html, "id=\"shared-nav\""));
    try std.testing.expectEqual(@as(usize, 2), countOccurrences(c_bundle.html, "data-hull-route-view="));
    try std.testing.expectEqual(@as(usize, 1), countOccurrences(c_bundle.html, "<section data-hull-route-view=\"Home\">"));
    try std.testing.expectEqual(@as(usize, 1), countOccurrences(c_bundle.html, "<section data-hull-route-view=\"About\" hidden>"));
    // Route title fallback resolves from initial route "/"
    try std.testing.expect(std.mem.indexOf(u8, c_bundle.html, "<title>Composed Docs</title>") != null);
    // Nested Outlet() inside Home hits recursion guard and emits empty <div data-hull-outlet="1"></div> without duplicating sections
    try std.testing.expect(std.mem.indexOf(u8, c_bundle.html, "<div data-hull-outlet=\"1\"></div>") != null);

    // 2. Non-Outlet() multi-route app stays 100% backwards-compatible (top-level sections, zero data-hull-outlet)
    const legacy_src =
        \\hull S { x: u32 }
        \\view PageA(s: S) { @dom Stack(role: Main, label: "A") { Text(value: "A") } }
        \\view PageB(s: S) { @dom Stack(role: Main, label: "B") { Text(value: "B") } }
        \\route "/" { view: PageA }
        \\route "/b" { view: PageB }
    ;
    var l_unit = try syntax.parseUnit(gpa, legacy_src);
    defer l_unit.deinit(gpa);
    var l_bundle = try web.emitWebBundle(gpa, legacy_src, &l_unit);
    defer l_bundle.deinit(gpa);

    try std.testing.expectEqual(@as(usize, 0), countOccurrences(l_bundle.html, "data-hull-outlet"));
    try std.testing.expect(std.mem.indexOf(u8, l_bundle.html, "    <section data-hull-route-view=\"PageA\">\n") != null);
    try std.testing.expect(std.mem.indexOf(u8, l_bundle.html, "    <section data-hull-route-view=\"PageB\" hidden>\n") != null);
}
