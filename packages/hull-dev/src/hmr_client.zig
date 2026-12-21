//! Tiny (< 1.5 KB) Injected HMR Client & HTML Injector for `hull-dev`.
//! Supports 4 hot-update tiers:
//! 1. `css` / `css_hot`: zero-state-loss `<style>` hot-swap
//! 2. `gpu_hot`: WGSL shader hot-swap via `window.__hullGpu` without losing SoA slabs
//! 3. `slab_hot` / `slab-swap`: `exportSlab()` -> JS swap -> `restoreSlab()`, preserving open `[data-state="open"]` & `dialog[open]` overlays
//! 4. `reload` / `full_reload`: full page reload on slab `sig_hash` change, plus non-intrusive diagnostic error overlay.

const std = @import("std");

pub const STYLE_TAG_ID = "slab-hmr-css";
pub const OVERLAY_ID = "slab-hmr-err";
pub const WGSL_TAG_ID = "__hull_wgsl";
pub const WS_PATH = "/__hull_hmr";

/// Minified ESM HMR client strictly under 1.5 KB (1536 bytes).
pub const client_js: []const u8 =
    "(()=>{const d=document,W=window,g=i=>d.getElementById(i),e=t=>d.createElement(t),S='slab-hmr-css',R='slab-hmr-err';" ++
    "const clr=()=>g(R)?.remove(),err=ds=>{clr();const b=e('pre');b.id=R;" ++
    "b.style.cssText='position:fixed;right:12px;bottom:12px;z-index:9999;margin:0;background:#111;color:#fff;border:1px solid #e44;padding:10px;font:12px monospace';" ++
    "b.textContent=ds.map(x=>`[${x.code}] ${x.message}`+(x.tip?` (${x.tip})`:'')).join('\\n');d.body.append(b)};" ++
    "const c=()=>{const w=new WebSocket('ws'+(location.protocol[4]==='s'?'s':'')+'://'+location.host+'/__hull_hmr');" ++
    "w.onmessage=async ev=>{const m=JSON.parse(ev.data),t=m.type;" ++
    "if(t==='css'||t==='css_hot'){clr();(g(S)||d.head.appendChild(Object.assign(e('style'),{id:S}))).textContent=m.css}" ++
    "else if(t==='gpu_hot'){clr();const s=g('__hull_wgsl');if(s)s.textContent=m.wgsl;const G=W.__hullGpu;G?.hotSwap?G.hotSwap(m.wgsl):G?.syncTables?.()}" ++
    "else if(t==='slab_hot'||t==='slab-swap'){clr();const b=W.__hull?.hmr?.exportSlab?.(),o=[...d.querySelectorAll('[data-state=\"open\"],dialog[open]')].map(n=>n.id).filter(Boolean);" ++
    "await import(m.url+'?t='+m.rev);b&&W.__hull?.hmr?.restoreSlab?.(b);" ++
    "for(const i of o){const n=g(i);if(n){n.dataset&&(n.dataset.state='open');if(n.tagName==='DIALOG'&&!n.open)n.showModal?.()}}}" ++
    "else if(t==='reload'||t==='full_reload')location.reload();else if(t==='error')err(m.diagnostics||[])};" ++
    "w.onclose=()=>setTimeout(c,400)};c()})();";

comptime {
    std.debug.assert(client_js.len < 1536);
}

/// Injects `<style id="slab-hmr-css"></style>` into `<head>` and the `< 1 KB` HMR
/// client `<script type="module">` before `</body>` without altering semantic markup.
pub fn injectIntoHtml(gpa: std.mem.Allocator, html: []const u8) ![]u8 {
    var out: std.ArrayList(u8) = .empty;
    errdefer out.deinit(gpa);

    const style_tag = "  <style id=\"" ++ STYLE_TAG_ID ++ "\"></style>\n";
    const script_open = "  <script type=\"module\">";
    const script_close = "</script>\n";

    var cursor: usize = 0;
    if (std.mem.indexOf(u8, html, "</head>")) |head_pos| {
        try out.appendSlice(gpa, html[cursor..head_pos]);
        try out.appendSlice(gpa, style_tag);
        cursor = head_pos;
    }

    if (std.mem.indexOfPos(u8, html, cursor, "</body>")) |body_pos| {
        try out.appendSlice(gpa, html[cursor..body_pos]);
        try out.appendSlice(gpa, script_open);
        try out.appendSlice(gpa, client_js);
        try out.appendSlice(gpa, script_close);
        try out.appendSlice(gpa, html[body_pos..]);
    } else {
        try out.appendSlice(gpa, html[cursor..]);
        try out.appendSlice(gpa, style_tag);
        try out.appendSlice(gpa, script_open);
        try out.appendSlice(gpa, client_js);
        try out.appendSlice(gpa, script_close);
    }

    return out.toOwnedSlice(gpa);
}

test "HMR client JS is strictly under 1.5 KB and handles css, gpu_hot, slab_hot with overlay preservation, reload, and error" {
    try std.testing.expect(client_js.len < 1536);
    try std.testing.expect(std.mem.indexOf(u8, client_js, WS_PATH) != null);
    try std.testing.expect(std.mem.indexOf(u8, client_js, STYLE_TAG_ID) != null);
    try std.testing.expect(std.mem.indexOf(u8, client_js, "gpu_hot") != null);
    try std.testing.expect(std.mem.indexOf(u8, client_js, "__hullGpu") != null);
    try std.testing.expect(std.mem.indexOf(u8, client_js, WGSL_TAG_ID) != null);
    try std.testing.expect(std.mem.indexOf(u8, client_js, "slab_hot") != null);
    try std.testing.expect(std.mem.indexOf(u8, client_js, "exportSlab") != null);
    try std.testing.expect(std.mem.indexOf(u8, client_js, "restoreSlab") != null);
    try std.testing.expect(std.mem.indexOf(u8, client_js, "[data-state=\"open\"]") != null);
    try std.testing.expect(std.mem.indexOf(u8, client_js, "dialog[open]") != null);
    try std.testing.expect(std.mem.indexOf(u8, client_js, "showModal") != null);
    try std.testing.expect(std.mem.indexOf(u8, client_js, "location.reload()") != null);
    try std.testing.expect(std.mem.indexOf(u8, client_js, OVERLAY_ID) != null);
}

test "injectIntoHtml inserts slab-hmr-css in head and client script before </body>" {
    const gpa = std.testing.allocator;
    const raw =
        \\<!DOCTYPE html>
        \\<html><head><link rel="stylesheet" href="app.css"></head>
        \\<body><main>hi</main></body></html>
    ;
    const injected = try injectIntoHtml(gpa, raw);
    defer gpa.free(injected);

    const style_pos = std.mem.indexOf(u8, injected, "<style id=\"slab-hmr-css\"></style>").?;
    const head_end = std.mem.indexOf(u8, injected, "</head>").?;
    const script_pos = std.mem.indexOf(u8, injected, "/__hull_hmr").?;
    const body_end = std.mem.indexOf(u8, injected, "</body>").?;

    try std.testing.expect(style_pos < head_end);
    try std.testing.expect(script_pos > head_end);
    try std.testing.expect(script_pos < body_end);
}
