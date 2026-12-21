//! Tests for Tree-Shaking, Analytical RK4 Spring Motion CSS, and Live Node ESM Execution
//! of All Atomic Headless UI Behaviors (`tests_behaviors.zig`).

const std = @import("std");
const syntax = @import("hull_syntax");
const web = @import("root.zig");
const hot = @import("tests_hotpath.zig");

fn readFile(gpa: std.mem.Allocator, rel_path: []const u8) ![]u8 {
    return std.Io.Dir.cwd().readFileAlloc(std.testing.io, rel_path, gpa, .limited(1024 * 1024));
}

const beh_dom_prelude =
    \\const _winL = {};
    \\globalThis.window = globalThis;
    \\globalThis.innerWidth = 1024; globalThis.innerHeight = 768;
    \\globalThis.addEventListener = (t, f) => (_winL[t] ||= []).push(f);
    \\globalThis.dispatchEvent = ev => { for (const f of (_winL[ev.type] || [])) f(ev); return true; };
    \\function matchOne(el, sel) {
    \\  sel = sel.trim(); if (!sel) return false;
    \\  if (sel.startsWith('#')) return el.attrs.id === sel.slice(1);
    \\  let rest = sel;
    \\  const tm = rest.match(/^[a-zA-Z][\w-]*/);
    \\  if (tm) { if (el.tagName !== tm[0].toUpperCase()) return false; rest = rest.slice(tm[0].length); }
    \\  while (rest.length) {
    \\    if (rest.startsWith(':popover-open')) { if (!el._popOpen) return false; rest = rest.slice(13); continue; }
    \\    const am = rest.match(/^\[([^=\]]+)(?:="([^"]*)")?\]/);
    \\    if (!am) return false;
    \\    const ok = am[2] == null ? (am[1] in el.attrs) : el.attrs[am[1]] === am[2];
    \\    if (!ok) return false;
    \\    rest = rest.slice(am[0].length);
    \\  }
    \\  return true;
    \\}
    \\function matchSel(el, sel) { return sel.split(',').some(s => matchOne(el, s)); }
    \\class El {
    \\  constructor(tag) {
    \\    this.tagName = tag.toUpperCase(); this.children = []; this.attrs = {}; this.listeners = {};
    \\    this.parentNode = null; this.hidden = false; this.disabled = false; this.open = false; this.value = '';
    \\    this.style = { _p: {}, setProperty(k, v) { this._p[k] = v; this[k] = v; }, getPropertyValue(k) { return this._p[k] || ''; } };
    \\  }
    \\  get id() { return this.attrs.id || ''; }
    \\  set id(v) { this.attrs.id = v; }
    \\  get textContent() { return this._txt != null ? this._txt : this.children.map(c => c.textContent).join(''); }
    \\  set textContent(v) { this._txt = String(v); }
    \\  appendChild(c) { c.parentNode = this; this.children.push(c); return c; }
    \\  removeChild(c) { const i = this.children.indexOf(c); if (i >= 0) { this.children.splice(i, 1); c.parentNode = null; } }
    \\  remove() { this.parentNode?.removeChild(this); }
    \\  setAttribute(k, v) { this.attrs[k] = String(v); if (k === 'hidden') this.hidden = true; }
    \\  removeAttribute(k) { delete this.attrs[k]; if (k === 'hidden') this.hidden = false; }
    \\  getAttribute(k) { return k in this.attrs ? this.attrs[k] : null; }
    \\  contains(t) { let cur = t; while (cur) { if (cur === this) return true; cur = cur.parentNode; } return false; }
    \\  closest(sel) { let cur = this; while (cur) { if (matchSel(cur, sel)) return cur; cur = cur.parentNode; } return null; }
    \\  focus() { document.activeElement = this; this.dispatch({ type: 'focus' }); }
    \\  blur() { if (document.activeElement === this) document.activeElement = null; this.dispatch({ type: 'blur' }); }
    \\  click() { this._clicked = (this._clicked || 0) + 1; this.dispatch({ type: 'click' }); }
    \\  showModal() { this.open = true; this.hidden = false; this.setAttribute('open', ''); }
    \\  close() { this.open = false; this.removeAttribute('open'); }
    \\  showPopover() { this._popOpen = true; this.hidden = false; }
    \\  hidePopover() { this._popOpen = false; }
    \\  getBoundingClientRect() { return this._rect || { left: 100, top: 100, right: 200, bottom: 132, width: 100, height: 32 }; }
    \\  addEventListener(ev, fn) { (this.listeners[ev] ||= []).push(fn); }
    \\  dispatch(ev) {
    \\    ev.target ||= this; ev.preventDefault ||= () => { ev.defaultPrevented = true; };
    \\    let cur = this;
    \\    while (cur) { for (const fn of [...(cur.listeners[ev.type] || [])]) fn(ev); cur = cur.parentNode; }
    \\    for (const fn of [...(_docL[ev.type] || [])]) fn(ev);
    \\  }
    \\  querySelectorAll(sel) {
    \\    const out = [];
    \\    const walk = n => { for (const c of n.children) { if (matchSel(c, sel)) out.push(c); walk(c); } };
    \\    walk(this); return out;
    \\  }
    \\}
    \\const _docL = {}, _docRoot = new El('div'); _docRoot.id = 'hull-root';
    \\const _htmlEl = new El('html'); _htmlEl.setAttribute('data-theme', 'light');
    \\globalThis.document = {
    \\  documentElement: _htmlEl, activeElement: null,
    \\  createElement: tag => new El(tag),
    \\  addEventListener: (ev, fn) => (_docL[ev] ||= []).push(fn),
    \\  dispatchDoc: ev => { ev.preventDefault ||= () => { ev.defaultPrevented = true; }; for (const fn of [...(_docL[ev.type] || [])]) fn(ev); },
    \\  querySelectorAll: sel => sel === '#hull-root' ? [_docRoot] : _docRoot.querySelectorAll(sel),
    \\};
    \\function mk(tag, attrs, txt) {
    \\  const e = new El(tag);
    \\  if (attrs) for (const [k, v] of Object.entries(attrs)) { if (k === 'hidden') e.hidden = !!v; else e.setAttribute(k, v); }
    \\  if (txt != null) e.textContent = txt;
    \\  return e;
    \\}
;

test "tree-shaking: counter.hull emits ZERO motion CSS and ZERO behavior JS (<= 3,100 B raw)" {
    const gpa = std.testing.allocator;
    const src = try readFile(gpa, "tests/fixtures/counter.hull");
    defer gpa.free(src);
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(bundle.js.len <= 3100);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "data-hull-motion") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "data-hull-toast") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "input::placeholder,textarea::placeholder{color:var(--fg-muted,var(--muted-fg,#71717a));opacity:1}") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "linear(") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "@starting-style") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "initBehaviors") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "__hullToast") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "_rovC") == null);

    // Partial tree-shaking: slider-only view omits toast_queue, command, and roving_focus
    const sl_src =
        \\hull S { v: u32 }
        \\view V(s: S) {
        \\  @dom Stack(label: "Main", role: Main) {
        \\    Slider(label: "Vol", min: 0, max: 100, value: 25, behavior: slider)
        \\  }
        \\}
    ;
    var sl_u = try syntax.parseUnit(gpa, sl_src);
    defer sl_u.deinit(gpa);
    var sl_b = try web.emitWebBundle(gpa, sl_src, &sl_u);
    defer sl_b.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, sl_b.js, "initBehaviors") != null);
    try std.testing.expect(std.mem.indexOf(u8, sl_b.js, "--b-val") != null);
    try std.testing.expect(std.mem.indexOf(u8, sl_b.js, "__hullToast") == null);
    try std.testing.expect(std.mem.indexOf(u8, sl_b.js, "data-hull-command") == null);
    try std.testing.expect(std.mem.indexOf(u8, sl_b.js, "_rovC") == null);
}

test "analytical RK4 spring solver & tree-shaken GPU-composited motion CSS" {
    const gpa = std.testing.allocator;
    const sp = web.emit_motion_css.solveSpring(380, 28, 1);
    try std.testing.expectEqual(@as(f64, 0.0), sp.samples[0]);
    try std.testing.expectEqual(@as(f64, 1.0), sp.samples[23]);
    try std.testing.expect(sp.duration_ms >= 200 and sp.duration_ms <= 900);
    // Slightly underdamped (zeta ~ 0.718): peaks slightly > 1.0 then smoothly damps back to 1.0
    var max_s: f64 = 0;
    for (sp.samples) |v| if (v > max_s) { max_s = v; };
    try std.testing.expect(max_s > 1.01 and max_s < 1.10);
    try std.testing.expect(@abs(sp.samples[22] - 1.0) < 0.01);

    var lin: std.ArrayList(u8) = .empty;
    defer lin.deinit(gpa);
    try web.emit_motion_css.solveSpringLinearCss(gpa, &lin, 380, 28, 1);
    try std.testing.expect(std.mem.startsWith(u8, lin.items, "linear(0,"));
    try std.testing.expect(std.mem.endsWith(u8, lin.items, ",1)"));
    var commas: usize = 0;
    for (lin.items) |ch| if (ch == ',') { commas += 1; };
    try std.testing.expectEqual(@as(usize, 23), commas);

    const src =
        \\hull S { x: u32 }
        \\view V(s: S) {
        \\  @dom Stack(label: "M", role: Main) {
        \\    Dialog(label: "D", motion: dialog) {}
        \\    Stack(label: "C", motion: collapse) {}
        \\    Stack(label: "Sh", motion: shimmer) {}
        \\    Stack(label: "Sp", motion: spin) {}
        \\    Stack(label: "Cs", motion: spring(380, 28)) {}
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var bundle = try web.emitWebBundle(gpa, src, &unit);
    defer bundle.deinit(gpa);

    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "[data-hull-motion=\"dialog\"]") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "[data-hull-motion=\"collapse\"]{will-change:clip-path,opacity;transition:clip-path ") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "[data-hull-motion=\"spring(380,28)\"]") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "@starting-style{") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "@keyframes b-shimmer") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "@keyframes b-spin") != null);
    const rm_pos = std.mem.indexOf(u8, bundle.css, "@media (prefers-reduced-motion:reduce)") orelse return error.MissingReducedMotion;
    const rm_glob = std.mem.indexOf(u8, bundle.css, "@media (prefers-reduced-motion: reduce)") orelse return error.MissingReducedMotion;
    const last_motion = std.mem.lastIndexOf(u8, bundle.css, "[data-hull-motion=\"") orelse return error.MissingMotionRule;
    try std.testing.expect(rm_pos > last_motion);
    try std.testing.expect(rm_glob > last_motion);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css[rm_pos..], "transition-duration:0.01ms;animation-duration:0.01ms") != null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "sheet_left") == null);
}

test "live Node ESM: roving_focus, focus_trap, dismiss_layer (LIFO + alert), selection, typeahead, disclosure" {
    const gpa = std.testing.allocator;
    const src =
        \\hull S { x: u32 }
        \\view V(s: S) {
        \\  @dom Stack(label: "App", role: Main) {
        \\    Stack(data_hull_tab_group: "g", behavior: roving_focus) {}
        \\    Dialog(label: "D", behavior: "focus_trap dismiss_layer") {}
        \\    Stack(label: "Sel", behavior: selection) {}
        \\    Stack(label: "Ta", behavior: typeahead) {}
        \\    Stack(label: "Acc", data_hull_accordion: "single", behavior: disclosure) {}
        \\    Button(label: "Open", data_hull_open_target: "dlg1")
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);

    try hot.evalJsWithNode(gpa, beh_dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\// 1. roving_focus + tab panel switching
        \\const tg = mk('div', { 'data-hull-tab-group': 't' });
        \\const tl = mk('div', { role: 'tablist', 'data-hull-behavior': 'roving_focus' });
        \\const t0 = mk('button', { role: 'tab', 'aria-controls': 'p0', 'aria-selected': 'true' }, 'One');
        \\const t1 = mk('button', { role: 'tab', 'aria-controls': 'p1', 'aria-selected': 'false' }, 'Two');
        \\const t2 = mk('button', { role: 'tab', 'aria-controls': 'p2', 'aria-selected': 'false' }, 'Three');
        \\tl.appendChild(t0); tl.appendChild(t1); tl.appendChild(t2);
        \\const p0 = mk('div', { id: 'p0', 'data-hull-tab-panel': '0' });
        \\const p1 = mk('div', { id: 'p1', 'data-hull-tab-panel': '1', hidden: true });
        \\const p2 = mk('div', { id: 'p2', 'data-hull-tab-panel': '2', hidden: true });
        \\tg.appendChild(tl); tg.appendChild(p0); tg.appendChild(p1); tg.appendChild(p2);
        \\_docRoot.appendChild(tg);
        \\// 2. focus_trap + dismiss_layer (LIFO + alert modal)
        \\const open1 = mk('button', { 'data-hull-open-target': 'dlg1' }, 'Open 1');
        \\const open2 = mk('button', { 'data-hull-open-target': 'dlg2' }, 'Open 2');
        \\const openA = mk('button', { 'data-hull-open-target': 'alrt' }, 'Open Alert');
        \\const dlg1 = mk('dialog', { id: 'dlg1', role: 'dialog', 'data-hull-behavior': 'focus_trap dismiss_layer', hidden: true });
        \\const d1a = mk('button', {}, 'First'); const d1b = mk('button', {}, 'Last');
        \\dlg1.appendChild(d1a); dlg1.appendChild(d1b);
        \\const dlg2 = mk('div', { id: 'dlg2', role: 'dialog', 'data-hull-behavior': 'focus_trap dismiss_layer', hidden: true });
        \\const d2a = mk('button', {}, 'TopBtn'); dlg2.appendChild(d2a);
        \\const alrt = mk('div', { id: 'alrt', role: 'alertdialog', 'data-hull-modal': 'alert', 'data-hull-behavior': 'focus_trap dismiss_layer', hidden: true });
        \\const alBtn = mk('button', {}, 'Confirm'); alrt.appendChild(alBtn);
        \\const outside = mk('div', {}, 'Outside');
        \\_docRoot.appendChild(open1); _docRoot.appendChild(open2); _docRoot.appendChild(openA);
        \\_docRoot.appendChild(dlg1); _docRoot.appendChild(dlg2); _docRoot.appendChild(alrt); _docRoot.appendChild(outside);
        \\// 3. selection (checkbox, switch, radiogroup)
        \\const selBox = mk('div', { 'data-hull-behavior': 'selection' });
        \\const cb = mk('button', { role: 'checkbox', 'aria-checked': 'false' });
        \\const sw = mk('button', { role: 'switch', 'aria-checked': 'false' });
        \\const rg = mk('div', { role: 'radiogroup' });
        \\const r1 = mk('button', { role: 'radio', 'aria-checked': 'true' });
        \\const r2 = mk('button', { role: 'radio', 'aria-checked': 'false' });
        \\rg.appendChild(r1); rg.appendChild(r2);
        \\selBox.appendChild(cb); selBox.appendChild(sw); selBox.appendChild(rg);
        \\_docRoot.appendChild(selBox);
        \\// 4. typeahead
        \\const ta = mk('div', { role: 'listbox', 'data-hull-behavior': 'typeahead' });
        \\const oA = mk('div', { role: 'option', tabindex: '0' }, 'Alpha');
        \\const oB = mk('div', { role: 'option', tabindex: '-1' }, 'Beta');
        \\const oG = mk('div', { role: 'option', tabindex: '-1' }, 'Gamma');
        \\ta.appendChild(oA); ta.appendChild(oB); ta.appendChild(oG);
        \\_docRoot.appendChild(ta);
        \\// 5. disclosure single accordion
        \\const acc = mk('div', { 'data-hull-accordion': 'single' });
        \\const ab1 = mk('button', { 'aria-controls': 'ap1', 'aria-expanded': 'false' });
        \\const ap1 = mk('div', { id: 'ap1', hidden: true });
        \\const ab2 = mk('button', { 'aria-controls': 'ap2', 'aria-expanded': 'false' });
        \\const ap2 = mk('div', { id: 'ap2', hidden: true });
        \\acc.appendChild(ab1); acc.appendChild(ap1); acc.appendChild(ab2); acc.appendChild(ap2);
        \\_docRoot.appendChild(acc);
        \\mount(_docRoot);
        \\// Assert roving_focus
        \\t0.focus();
        \\tl.dispatch({ type: 'keydown', key: 'ArrowRight' });
        \\assert(document.activeElement === t1 && t1.getAttribute('aria-selected') === 'true' && !p1.hidden && p0.hidden, 'ArrowRight tab switch');
        \\tl.dispatch({ type: 'keydown', key: 'End' });
        \\assert(document.activeElement === t2 && t2.getAttribute('tabindex') === '0' && !p2.hidden && p1.hidden, 'End tab');
        \\tl.dispatch({ type: 'keydown', key: 'Home' });
        \\assert(document.activeElement === t0 && !p0.hidden, 'Home tab');
        \\// Assert focus_trap + LIFO dismiss_layer
        \\open1.focus(); open1.click();
        \\assert(!dlg1.hidden && dlg1.getAttribute('data-state') === 'open' && document.activeElement === d1a, 'dlg1 open & autofocus');
        \\d1b.focus(); document.dispatchDoc({ type: 'keydown', key: 'Tab', shiftKey: false });
        \\assert(document.activeElement === d1a, 'Tab wraps to first');
        \\document.dispatchDoc({ type: 'keydown', key: 'Tab', shiftKey: true });
        \\assert(document.activeElement === d1b, 'Shift+Tab wraps to last');
        \\open2.click();
        \\assert(!dlg2.hidden && document.activeElement === d2a, 'dlg2 stacked on top');
        \\document.dispatchDoc({ type: 'keydown', key: 'Escape' });
        \\assert(dlg2.hidden && !dlg1.hidden, 'LIFO Esc closes dlg2 first, keeps dlg1 open');
        \\document.dispatchDoc({ type: 'pointerdown', target: outside });
        \\assert(dlg1.hidden && document.activeElement === open1, 'outside click closes dlg1 & restores focus');
        \\openA.click();
        \\document.dispatchDoc({ type: 'pointerdown', target: outside });
        \\assert(!alrt.hidden, 'alert modal blocks outside click');
        \\document.dispatchDoc({ type: 'keydown', key: 'Escape' });
        \\assert(alrt.hidden, 'Esc closes alert modal');
        \\// Assert selection
        \\cb.click(); sw.click(); r2.click();
        \\assert(cb.getAttribute('aria-checked') === 'true' && cb.getAttribute('data-state') === 'checked', 'checkbox');
        \\assert(sw.getAttribute('aria-checked') === 'true', 'switch');
        \\assert(r1.getAttribute('aria-checked') === 'false' && r2.getAttribute('aria-checked') === 'true', 'radio exclusive');
        \\// Assert typeahead
        \\ta.dispatch({ type: 'keydown', key: 'b' }); ta.dispatch({ type: 'keydown', key: 'e' });
        \\assert(document.activeElement === oB && oB.getAttribute('tabindex') === '0', 'typeahead Beta');
        \\// Assert disclosure single accordion
        \\ab1.click(); assert(ab1.getAttribute('aria-expanded') === 'true' && !ap1.hidden, 'acc1 open');
        \\ab2.click(); assert(ab2.getAttribute('aria-expanded') === 'true' && !ap2.hidden && ab1.getAttribute('aria-expanded') === 'false' && ap1.hidden, 'acc2 closes acc1');
    );
}

test "live Node ESM: slider, resize_split, command (Ctrl+K), popup_anchor, explicit theme-toggle (zero toast leakage)" {
    const gpa = std.testing.allocator;
    const src =
        \\hull S { x: u32 }
        \\view V(s: S) {
        \\  @dom Stack(label: "App", role: Main) {
        \\    Slider(label: "Vol", min: 0, max: 100, step: 5, value: 20, behavior: slider)
        \\    Separator(orientation: Vertical, behavior: resize_split)
        \\    Stack(label: "Cmd", data_hull_command: "1", behavior: command) {}
        \\    Stack(label: "Pop", data_hull_anchor: "tip_btn", behavior: popup_anchor) {}
        \\    Button(label: "Theme", data_hull_theme_toggle: "1")
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);
    try std.testing.expect(std.mem.indexOf(u8, bundle.css, "[data-hull-toast]") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "__hullToast") == null);
    try std.testing.expect(std.mem.indexOf(u8, bundle.js, "'Dismiss'") == null);

    try hot.evalJsWithNode(gpa, beh_dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\const sl = mk('div', { role: 'slider', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': '20', step: '5', 'data-hull-behavior': 'slider' });
        \\_docRoot.appendChild(sl);
        \\const splitWrap = mk('div', {});
        \\const sep = mk('div', { role: 'separator', 'aria-orientation': 'vertical', 'aria-valuenow': '50', 'data-hull-behavior': 'resize_split' });
        \\splitWrap.appendChild(sep); _docRoot.appendChild(splitWrap);
        \\const cmd = mk('div', { 'data-hull-command': '1', 'data-hull-behavior': 'command', hidden: true });
        \\const cinp = mk('input', {});
        \\const c1 = mk('div', { role: 'option' }, 'Build');
        \\const c2 = mk('div', { role: 'option' }, 'Deploy');
        \\cmd.appendChild(cinp); cmd.appendChild(c1); cmd.appendChild(c2);
        \\_docRoot.appendChild(cmd);
        \\const tipBtn = mk('button', { id: 'tip_btn' }, 'Info');
        \\const tip = mk('div', { role: 'tooltip', 'data-hull-anchor': 'tip_btn', 'data-hull-behavior': 'popup_anchor', hidden: true });
        \\_docRoot.appendChild(tipBtn); _docRoot.appendChild(tip);
        \\const themeBtn = mk('button', { 'data-hull-theme-toggle': '1', 'aria-pressed': 'false' }, 'Theme');
        \\_docRoot.appendChild(themeBtn);
        \\mount(_docRoot);
        \\assert(sl.style.getPropertyValue('--b-val') === '20%', 'slider init --b-val');
        \\sl.dispatch({ type: 'keydown', key: 'ArrowRight' });
        \\assert(sl.getAttribute('aria-valuenow') === '25' && sl.style.getPropertyValue('--b-val') === '25%', 'slider ArrowRight');
        \\sl.dispatch({ type: 'keydown', key: 'End' });
        \\assert(sl.getAttribute('aria-valuenow') === '100' && sl.style.getPropertyValue('--b-val') === '100%', 'slider End');
        \\sep.dispatch({ type: 'keydown', key: 'ArrowRight' });
        \\assert(sep.getAttribute('aria-valuenow') === '55' && splitWrap.style.getPropertyValue('--b-split') === '55%', 'split +5');
        \\sep.dispatch({ type: 'keydown', key: 'End' });
        \\assert(sep.getAttribute('aria-valuenow') === '85' && splitWrap.style.getPropertyValue('--b-split') === '85%', 'split clamp 85');
        \\sep.dispatch({ type: 'keydown', key: 'Home' });
        \\assert(sep.getAttribute('aria-valuenow') === '15', 'split clamp 15');
        \\document.dispatchDoc({ type: 'keydown', key: 'k', ctrlKey: true });
        \\assert(!cmd.hidden && document.activeElement === cinp, 'Ctrl+K opens & focuses input');
        \\cinp.value = 'dep'; cinp.dispatch({ type: 'input' });
        \\assert(c1.hidden && !c2.hidden && c2.getAttribute('aria-selected') === 'true', 'command filter matches Deploy');
        \\cmd.dispatch({ type: 'keydown', key: 'Enter' });
        \\assert(c2._clicked === 1 && cmd.hidden, 'command Enter invokes item & closes');
        \\tipBtn.dispatch({ type: 'pointerenter' });
        \\assert(!tip.hidden && tip.style.transform.startsWith('translate3d('), 'tooltip positioned with translate3d');
        \\tipBtn.dispatch({ type: 'pointerleave' });
        \\assert(tip.hidden, 'tooltip hidden on leave');
        \\let themeEvs = [];
        \\window.addEventListener('hull:theme', e => themeEvs.push(e.detail.dark));
        \\themeBtn.click();
        \\assert(document.documentElement.getAttribute('data-theme') === 'dark' && themeEvs.length === 1 && themeEvs[0] === true, 'theme dark event');
        \\themeBtn.click();
        \\assert(document.documentElement.getAttribute('data-theme') === 'light' && themeEvs.length === 2 && themeEvs[1] === false, 'theme light event');
    );
}

test "live Node ESM: Escape-key LIFO dismiss_layer closes top modal cleanly" {
    const gpa = std.testing.allocator;
    const src =
        \\hull S { x: u32 }
        \\view V(s: S) {
        \\  @dom Stack(label: "App", role: Main) {
        \\    Dialog(label: "D1", behavior: "focus_trap dismiss_layer") {}
        \\    Dialog(label: "D2", behavior: "focus_trap dismiss_layer") {}
        \\    Button(label: "Open1", data_hull_open_target: "m1")
        \\    Button(label: "Open2", data_hull_open_target: "m2")
        \\  }
        \\}
    ;
    var unit = try syntax.parseUnit(gpa, src);
    defer unit.deinit(gpa);
    var bundle = try web.emitWebBundleOpts(gpa, src, &unit, .{ .format = .esm });
    defer bundle.deinit(gpa);

    try hot.evalJsWithNode(gpa, beh_dom_prelude, bundle.js,
        \\const assert = (c, m) => { if (!c) throw new Error('ASSERT: ' + m); };
        \\const ob1 = mk('button', { 'data-hull-open-target': 'm1' }, 'Open1');
        \\const ob2 = mk('button', { 'data-hull-open-target': 'm2' }, 'Open2');
        \\const d1 = mk('dialog', { id: 'm1', role: 'dialog', 'data-hull-behavior': 'focus_trap dismiss_layer', hidden: true });
        \\const d2 = mk('dialog', { id: 'm2', role: 'dialog', 'data-hull-behavior': 'focus_trap dismiss_layer', hidden: true });
        \\for (const n of [ob1, ob2, d1, d2]) _docRoot.appendChild(n);
        \\mount(_docRoot);
        \\const esc = () => document.dispatchDoc({ type: 'keydown', key: 'Escape' });
        \\ob1.click(); ob2.click();
        \\assert(!d1.hidden && !d2.hidden, 'both layers open');
        \\esc(); assert(d2.hidden && !d1.hidden, '1st Esc closes top layer d2');
        \\esc(); assert(d1.hidden && d2.hidden, '2nd Esc closes d1');
    );
}
