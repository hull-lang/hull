//! Tests for WAI-ARIA 1.2 router `aria-current` gating, zero-specificity `:where(...)`
//! route-link fallback CSS, and explicit `current { ... }` style state blocks (`tests_router_css.zig`).

const std = @import("std");
const syntax = @import("hull_syntax");
const web = @import("root.zig");
const hot = @import("tests_hotpath.zig");

test "router_js skips aria-current on role=option/menuitem while keeping click navigation, and CSS uses :where(...) fallback" {
    const gpa = std.testing.allocator;
    const src =
        \\hull S { x: u32 }
        \\view Home(s: S) { @dom Stack(role: Main, label: "Home") {
        \\  Nav(label: "Primary") {
        \\    Link(to: "/", label: "Home")
        \\    Link(to: "/language", label: "Language")
        \\    Button(to: "/language", label: "Lang Nav")
        \\  }
        \\  Button(role: Option, to: "/language", label: "Jump to Language")
        \\  Button(role: MenuItem, to: "/language", label: "Menu Language")
        \\} }
        \\view Language(s: S) { @dom Stack(role: Main, label: "Language") { Text(value: "Language") } }
        \\route "/" { view: Home }
        \\route "/language" { view: Language }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var b = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer b.deinit(gpa);

    // Zero-specificity :where(...) rule excludes [role="option"] and [role="menuitem"]
    try std.testing.expect(std.mem.indexOf(
        u8,
        b.css,
        ":where([data-hull-route-link][aria-current=\"page\"]:not([role=\"option\"]):not([role=\"menuitem\"])){background:var(--primary,#18181b);color:var(--primary-fg,#fafafa);border-color:var(--primary,#18181b)}\n",
    ) != null);
    // Must never emit the bare high-specificity (0,2,0) selector
    try std.testing.expect(std.mem.indexOf(u8, b.css, "\n[data-hull-route-link][aria-current=\"page\"]{") == null);

    try hot.evalJsWithNode(gpa, hot.mock_dom_prelude, b.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\const P = _docRoot.constructor.prototype; P.removeAttribute = function(k) { delete this.attrs[k]; };
        \\P.closest = function(sel) { const m = sel.match(/^\[([^\]]+)\]$/); let cur = this; while (cur) { if (m && m[1] in cur.attrs) return cur; cur = cur.parentNode; } return null; };
        \\const _oA = P.appendChild; P.appendChild = function(c) { c.parentNode = this; return _oA.call(this, c); };
        \\const _oQ = P.querySelectorAll; P.querySelectorAll = function(sel) { const m = sel.match(/^\[([^\]]+)\]$/); if (!m) return _oQ.call(this, sel); const out = [], w = n => { for (const c of n.children) { if (c.nodeType !== 3 && m[1] in c.attrs) out.push(c); if (c.nodeType !== 3) w(c); } }; w(this); return out; };
        \\globalThis.location = { protocol: 'https:', pathname: '/app/index.html', search: '', hash: '' };
        \\const mk = (t, a) => { const e = document.createElement(t); for (const [k, v] of Object.entries(a)) e.setAttribute(k, v); _docRoot.appendChild(e); return e; };
        \\const aHome = mk('a', { 'data-hull-route-link': '/' });
        \\const aLang = mk('a', { 'data-hull-route-link': '/language' });
        \\const bLang = mk('button', { 'data-hull-route-link': '/language' });
        \\const optLang = mk('button', { role: 'option', 'data-hull-route-link': '/language' });
        \\const miLang = mk('button', { role: 'menuitem', 'data-hull-route-link': '/language' });
        \\const vHome = mk('section', { 'data-hull-route-view': 'Home' });
        \\const vLang = mk('section', { 'data-hull-route-view': 'Language' }); vLang.hidden = true;
        \\mount(_docRoot);
        \\assert(aHome.getAttribute('aria-current') === 'page', 'initial home link has aria-current=page');
        \\assert(optLang.getAttribute('aria-current') === null && miLang.getAttribute('aria-current') === null, 'option/menuitem have no aria-current on boot');
        \\// Clicking a role=option route-link MUST still navigate to /language
        \\_docRoot.listeners.click[0]({ target: optLang, preventDefault() {} });
        \\assert(globalThis.location.hash === '#/language', 'option click navigates to /language');
        \\assert(vHome.hidden && !vLang.hidden, 'option click switches route view to Language');
        \\assert(aLang.getAttribute('aria-current') === 'page', 'regular <a> nav link gets aria-current=page');
        \\assert(bLang.getAttribute('aria-current') === 'page', 'regular nav <button> gets aria-current=page');
        \\assert(aHome.getAttribute('aria-current') === null, 'inactive home link clears aria-current');
        \\assert(optLang.getAttribute('aria-current') === null, 'role=option NEVER receives aria-current=page');
        \\assert(miLang.getAttribute('aria-current') === null, 'role=menuitem NEVER receives aria-current=page');
        \\// Clicking a role=menuitem route-link navigates back to / after moving away and back
        \\_docRoot.listeners.click[0]({ target: aHome, preventDefault() {} });
        \\assert(globalThis.location.hash === '#/' && !vHome.hidden && vLang.hidden, 'navigate back home');
        \\_docRoot.listeners.click[0]({ target: miLang, preventDefault() {} });
        \\assert(globalThis.location.hash === '#/language' && vHome.hidden && !vLang.hidden, 'menuitem click navigates to /language');
        \\assert(optLang.getAttribute('aria-current') === null && miLang.getAttribute('aria-current') === null, 'option/menuitem still have no aria-current');
    );
}

test "style current { ... } state block compiles to .bN[aria-current=\"page\"] and attaches classes" {
    const gpa = std.testing.allocator;
    const src =
        \\theme Base {
        \\  primary: #4f46e5
        \\  primary_fg: #ffffff
        \\  fg: #09090b
        \\}
        \\style NavItem uses Base {
        \\  fg: Base.fg
        \\  current {
        \\    bg: Base.primary
        \\    fg: Base.primary_fg
        \\  }
        \\}
        \\hull S { n: u8 }
        \\view App(s: S) uses Base {
        \\  @dom Nav(label: "Main") {
        \\    Link(to: "/language", style: NavItem, label: "Language")
        \\  }
        \\}
        \\route "/language" { view: App }
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    try std.testing.expectEqual(@as(usize, 0), unit.parse.diagnostics.items.len);

    var css = try web.emit_css.emitCss(gpa, src, &unit);
    defer css.deinit(gpa);

    const bg_id = css.lookupClass(.current, "background-color:var(--primary)").?;
    const fg_id = css.lookupClass(.current, "color:var(--primary-fg)").?;

    var rule_bg: [64]u8 = undefined;
    var rule_fg: [64]u8 = undefined;
    const exp_bg = std.fmt.bufPrint(&rule_bg, ".b{d}[aria-current=\"page\"]{{background-color:var(--primary)}}\n", .{bg_id}) catch unreachable;
    const exp_fg = std.fmt.bufPrint(&rule_fg, ".b{d}[aria-current=\"page\"]{{color:var(--primary-fg)}}\n", .{fg_id}) catch unreachable;
    try std.testing.expect(std.mem.indexOf(u8, css.css, exp_bg) != null);
    try std.testing.expect(std.mem.indexOf(u8, css.css, exp_fg) != null);

    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);
    const a_pos = std.mem.indexOf(u8, bundle.html, "<a ").?;
    const a_end = std.mem.indexOfPos(u8, bundle.html, a_pos, ">").?;
    const a_tag = bundle.html[a_pos..a_end];
    var c1: [16]u8 = undefined;
    var c2: [16]u8 = undefined;
    try std.testing.expect(std.mem.indexOf(u8, a_tag, std.fmt.bufPrint(&c1, "b{d}", .{bg_id}) catch unreachable) != null);
    try std.testing.expect(std.mem.indexOf(u8, a_tag, std.fmt.bufPrint(&c2, "b{d}", .{fg_id}) catch unreachable) != null);
}
