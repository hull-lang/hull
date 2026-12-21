//! Pure Layer 1 Slab-to-Standalone-HTML5 Interactive App Compiler Source for M113
//! (`html_from_gen3`).
//!
//! Reuses `core_gen3_wasm_parse_src.PASS12_GEN3_SOURCE` with ZERO duplication and adds
//! Pass 3 (full-stack HTML5 + CSS variables + declarative DOM + `<script type="module">`
//! SoA TypedArray runtime + `compile_slab_v3_to_macho` CLI entry).
//! Every function uses `<= 6` parameters and `<= 8` total locals (`params + unique locals`),
//! compiling cleanly under unmodified bare-metal `gen3` (`SHA-256 = 2449e287...`, 0 `.dylib`).

const parse_src = @import("core_gen3_wasm_parse_src.zig");

fn packWord(comptime slice: []const u8) u64 {
    var word: u64 = 0;
    for (slice, 0..) |b, j| {
        if (b >= 128) @compileError("packWord requires 7-bit ASCII");
        word |= @as(u64, b) << @intCast(j * 8);
    }
    return word;
}

fn writeDec(buf: []u8, pos: usize, val: u64) usize {
    var tmp: [20]u8 = undefined;
    var ti: usize = 20;
    var v = val;
    if (v == 0) {
        ti -= 1;
        tmp[ti] = '0';
    } else while (v > 0) {
        ti -= 1;
        tmp[ti] = @intCast('0' + (v % 10));
        v /= 10;
    }
    const dlen = 20 - ti;
    @memcpy(buf[pos..][0..dlen], tmp[ti..20]);
    return pos + dlen;
}

fn packEmit(comptime bytes: []const u8) []const u8 {
    @setEvalBranchQuota(200_000);
    const max_len = ((bytes.len + 7) / 8) * 64 + 65;
    comptime var buf: [max_len]u8 = undefined;
    buf[0] = '\n';
    comptime var out_len: usize = 1;
    comptime var i: usize = 0;
    while (i < bytes.len) {
        if (bytes.len - i >= 32) {
            const pfx = "  p = emit32(out_ptr, p";
            @memcpy(buf[out_len..][0..pfx.len], pfx);
            out_len += pfx.len;
            for (0..4) |k| {
                buf[out_len..][0..2].* = ", ".*;
                out_len += 2;
                out_len = writeDec(&buf, out_len, packWord(bytes[i + k * 8 ..][0..8]));
            }
            buf[out_len..][0..2].* = ")\n".*;
            out_len += 2;
            i += 32;
        } else {
            const n: usize = @min(8, bytes.len - i);
            const pfx = if (n == 8) "  p = emit8(out_ptr, p, " else "  p = emit_packed(out_ptr, p, ";
            @memcpy(buf[out_len..][0..pfx.len], pfx);
            out_len += pfx.len;
            out_len = writeDec(&buf, out_len, packWord(bytes[i..][0..n]));
            if (n == 8) {
                buf[out_len..][0..2].* = ")\n".*;
                out_len += 2;
            } else {
                buf[out_len..][0..5].* = .{ ',', ' ', @intCast('0' + n), ')', '\n' };
                out_len += 5;
            }
            i += n;
        }
    }
    const final = buf[0..out_len].*;
    return &final;
}

const HTML_HEAD =
    \\<!DOCTYPE html>
    \\<!-- Compiled by html_from_gen3 (bare-metal ARM64, 0 dylib) -->
    \\<html lang="en">
    \\<head>
    \\<meta charset="utf-8">
    \\<meta name="viewport" content="width=device-width,initial-scale=1">
    \\<link rel="icon" href="data:,">
    \\<title>Slab App</title>
    \\<style>
    \\:root{--bg:#0b0f17;--surface:#131a26;--border:#243044;--fg:#f3f5f8;--muted:#94a3b8;--accent:#38bdf8}
    \\*{box-sizing:border-box}
    \\body{margin:0;padding:24px;font:15px/1.5 system-ui,sans-serif;background:var(--bg);color:var(--fg)}
    \\main{max-width:960px;margin:0 auto;display:grid;gap:16px}
    \\header,.actions,.hd,.row{display:flex;flex-wrap:wrap;gap:8px;align-items:center;justify-content:space-between}
    \\header{border-bottom:1px solid var(--border);padding-bottom:10px}
    \\h1,h2,p,dl,dd{margin:0}
    \\#slab-meta,#slab-status,dt,.ty{color:var(--muted);font-size:.88rem}
    \\button{background:var(--surface);color:var(--fg);border:1px solid var(--border);border-radius:8px;padding:8px 14px;font:600 .9rem system-ui,sans-serif;cursor:pointer}
    \\button:hover{border-color:var(--accent);color:var(--accent)}
    \\button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
    \\.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:12px}
    \\.card{background:var(--surface);border:1px solid var(--border);border-radius:10px;padding:12px}
    \\.badge,code,.ty{font:500 .82rem ui-monospace,monospace}
    \\.badge,code{color:var(--accent)}
    \\.row{border-top:1px solid var(--border);padding-top:6px;margin-top:6px}
    \\</style>
    \\</head>
    \\<body>
    \\<main id="slab-app">
    \\<header><h1>Slab App</h1><p id="slab-meta"></p><span id="slab-status" role="status">Ready</span></header>
    \\<section class="actions" aria-label="Actions">
    \\
;

const HTML_RUNTIME =
    \\function render(m) {
    \\  for (const e of document.querySelectorAll("[data-cell]")) {
    \\    const [t, c] = e.dataset.cell.split(".");
    \\    if (TABLES[t]?.[c]) e.textContent = String(TABLES[t][c][0]);
    \\  }
    \\  const mt = document.getElementById("slab-meta");
    \\  if (mt) mt.textContent = `${TABLE_NAMES.length} tables | ${ACTION_NAMES.length} actions | ${totalSlabBytes()} B`;
    \\  const st = m && document.getElementById("slab-status");
    \\  if (st) st.textContent = m;
    \\}
    \\function dispatch(a) {
    \\  if (!ACTION_NAMES.includes(a)) return false;
    \\  if (/reset|clear/i.test(a)) { resetSlabs(); render("Action: " + a); return true; }
    \\  for (const tn of TABLE_NAMES) {
    \\    const t = TABLES[tn], ks = Object.keys(t).filter((k) => k !== "capacity" && k !== "count");
    \\    if (!ks.length) continue;
    \\    const col = t[ks.includes("value") ? "value" : ks[0]], big = typeof col[0] === "bigint";
    \\    if (/toggle/i.test(a)) col[0] = col[0] ? (big ? 0n : 0) : (big ? 1n : 1);
    \\    else {
    \\      const s = (t.step ? Number(t.step[0]) || 1 : 1) * (/dec|sub|port|trim_in/i.test(a) ? -1 : 1);
    \\      col[0] = big ? col[0] + BigInt(s) : col[0] + s;
    \\    }
    \\    t.count = Math.min(t.capacity, Math.max(t.count, 1));
    \\    break;
    \\  }
    \\  render("Action: " + a);
    \\  return true;
    \\}
    \\for (const b of document.querySelectorAll("[data-action]")) b.addEventListener("click", () => dispatch(b.dataset.action));
    \\window.__SLAB__ = { TABLES, TABLE_NAMES, ACTION_NAMES, totalSlabBytes, resetSlabs, dispatch };
    \\render();
    \\</script>
    \\</body>
    \\</html>
    \\
;

/// 1 MiB RW slab layout (`slab_ptr`, passed in `X2` by `gen3`'s CLI `_start`):
/// - `hull + 0..65535`:       emitted standalone HTML5 document (`out_ptr`)
/// - `hull + 65536..65791`:   compiler state `st[0..19]`
/// - `hull + 65792..102655`:  tables (256 x 5 x i64) + columns (1024 x 3 x i64) + actions (256 x i64)
/// - `hull + 131072..917503`: SoA token arrays (`kinds/starts/lens[32768]`)
pub const PASS3_GEN3_HTML_SOURCE =
    \\// --- Pass 3: Standalone HTML5+CSS+JS App Emitter (each fn <= 6 params, <= 8 locals) ---
    \\fn emit_packed(out_ptr: i64, pos: i64, w: i64, n: i64) -> i64 {
    \\  let mut i: i64 = 0
    \\  let mut v: i64 = w
    \\  while (i < n) {
    \\    byte_set(out_ptr, pos + i, v & 255)
    \\    v = v >> 8
    \\    i += 1
    \\  }
    \\  return pos + n
    \\}
    \\fn emit8(out_ptr: i64, pos: i64, w: i64) -> i64 { return emit_packed(out_ptr, pos, w, 8) }
    \\fn emit32(out_ptr: i64, pos: i64, w0: i64, w1: i64, w2: i64, w3: i64) -> i64 {
    \\  let mut p: i64 = emit8(out_ptr, pos, w0)
    \\  p = emit8(out_ptr, p, w1)
    \\  p = emit8(out_ptr, p, w2)
    \\  return emit8(out_ptr, p, w3)
    \\}
    \\fn emit_tok(st: i64, pos: i64, tok_idx: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let src_ptr: i64 = i64_at(st, 0)
    \\  let s: i64 = i64_at(i64_at(st, 4), tok_idx)
    \\  let l: i64 = i64_at(i64_at(st, 5), tok_idx)
    \\  let mut i: i64 = 0
    \\  while (i < l) {
    \\    byte_set(out_ptr, pos + i, byte_at(src_ptr, s + i))
    \\    i += 1
    \\  }
    \\  return pos + l
    \\}
    \\fn emit_u64(out_ptr: i64, pos: i64, val: i64) -> i64 {
    \\  if (val == 0) { byte_set(out_ptr, pos, 48) return pos + 1 }
    \\  let mut n: i64 = val
    \\  let mut end: i64 = pos
    \\  while (n > 0) { byte_set(out_ptr, end, 48 + (n % 10)) n = n / 10 end += 1 }
    \\  let mut lo: i64 = pos
    \\  let mut hi: i64 = end - 1
    \\  let mut tmp: i64 = 0
    \\  while (lo < hi) {
    \\    tmp = byte_at(out_ptr, lo)
    \\    byte_set(out_ptr, lo, byte_at(out_ptr, hi))
    \\    byte_set(out_ptr, hi, tmp)
    \\    lo += 1 hi -= 1
    \\  }
    \\  return end
    \\}
    \\fn emit_type_ctor(out_ptr: i64, pos: i64, tid: i64) -> i64 {
    \\  let mut p: i64 = pos
    \\  if (tid == 1) {
++ packEmit("Int32Array") ++ "    return p\n  }\n  if (tid == 2) {\n"
++ packEmit("Uint32Array") ++ "    return p\n  }\n  if (tid == 3) {\n"
++ packEmit("Float32Array") ++ "    return p\n  }\n  if (tid == 4) {\n"
++ packEmit("Float64Array") ++ "    return p\n  }\n  if (tid == 5) {\n"
++ packEmit("Uint8Array") ++ "    return p\n  }\n  if (tid == 6) {\n"
++ packEmit("Int8Array") ++ "    return p\n  }\n  if (tid == 7) {\n"
++ packEmit("Int16Array") ++ "    return p\n  }\n  if (tid == 8) {\n"
++ packEmit("Uint16Array") ++ "    return p\n  }\n  if (tid == 9) {\n"
++ packEmit("BigInt64Array") ++ "    return p\n  }\n"
++ packEmit("BigUint64Array") ++ "  return p\n}\n"
++ "fn emit_html_head(out_ptr: i64) -> i64 {\n  let mut p: i64 = 0\n"
++ packEmit(HTML_HEAD) ++ "  return p\n}\n"
++ "fn emit_html_runtime(out_ptr: i64, pos: i64) -> i64 {\n  let mut p: i64 = pos\n"
++ packEmit(HTML_RUNTIME) ++ "  return p\n}\n" ++
    \\fn emit_html_actions(st: i64, pos: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let mut p: i64 = pos
    \\  let mut ai: i64 = 0
    \\  let mut atok: i64 = 0
    \\  while (ai < i64_at(st, 9)) {
    \\    atok = i64_at(i64_at(st, 19), ai)
++ packEmit("<button type=\"button\" data-action=\"") ++
    \\    p = emit_tok(st, p, atok)
++ packEmit("\">") ++
    \\    p = emit_tok(st, p, atok)
++ packEmit("</button>\n") ++
    \\    ai += 1
    \\  }
++ packEmit("</section>\n<section class=\"grid\" aria-label=\"Tables\">\n") ++
    \\  return p
    \\}
    \\fn emit_html_col_row(st: i64, pos: i64, ti: i64, ci: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let mut p: i64 = pos
++ packEmit("<div class=\"row\"><dt>") ++
    \\  p = emit_tok(st, p, i64_at(i64_at(st, 18), ci))
++ packEmit(" <span class=\"ty\">") ++
    \\  p = emit_type_ctor(out_ptr, p, i64_at(i64_at(st, 15), ci))
    \\  byte_set(out_ptr, p, 91)
    \\  p = emit_u64(out_ptr, p + 1, i64_at(i64_at(st, 16), ci))
++ packEmit("]</span></dt><dd><code data-cell=\"") ++
    \\  p = emit_tok(st, p, i64_at(i64_at(st, 17), ti))
    \\  byte_set(out_ptr, p, 46)
    \\  p = emit_tok(st, p + 1, i64_at(i64_at(st, 18), ci))
++ packEmit("\">0</code></dd></div>\n") ++
    \\  return p
    \\}
    \\fn emit_html_table_card(st: i64, pos: i64, ti: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let mut p: i64 = pos
++ packEmit("<article class=\"card\" data-table=\"") ++
    \\  p = emit_tok(st, p, i64_at(i64_at(st, 17), ti))
++ packEmit("\"><div class=\"hd\"><h2>") ++
    \\  p = emit_tok(st, p, i64_at(i64_at(st, 17), ti))
++ packEmit("</h2><span class=\"badge\">cap ") ++
    \\  p = emit_u64(out_ptr, p, i64_at(i64_at(st, 11), ti))
++ packEmit("</span></div><dl>\n") ++
    \\  let mut ci: i64 = i64_at(i64_at(st, 12), ti)
    \\  let c_end: i64 = ci + i64_at(i64_at(st, 13), ti)
    \\  while (ci < c_end) {
    \\    p = emit_html_col_row(st, p, ti, ci)
    \\    ci += 1
    \\  }
++ packEmit("</dl></article>\n") ++
    \\  return p
    \\}
    \\fn emit_html_body(st: i64, pos: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let mut p: i64 = emit_html_actions(st, pos)
    \\  let mut ti: i64 = 0
    \\  while (ti < i64_at(st, 7)) {
    \\    p = emit_html_table_card(st, p, ti)
    \\    ti += 1
    \\  }
++ packEmit("</section>\n</main>\n<script type=\"module\">\n// Compiled by html_from_gen3 (bare-metal ARM64, 0 dylib)\nconst TABLES = {\n") ++
    \\  return p
    \\}
    \\fn emit_script_table(st: i64, pos: i64, ti: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let mut p: i64 = pos
++ packEmit("  ") ++
    \\  p = emit_tok(st, p, i64_at(i64_at(st, 17), ti))
++ packEmit(": {\n    capacity: ") ++
    \\  p = emit_u64(out_ptr, p, i64_at(i64_at(st, 11), ti))
++ packEmit(",\n    count: 0,\n") ++
    \\  let mut ci: i64 = i64_at(i64_at(st, 12), ti)
    \\  let c_end: i64 = ci + i64_at(i64_at(st, 13), ti)
    \\  while (ci < c_end) {
++ packEmit("    ") ++
    \\    p = emit_tok(st, p, i64_at(i64_at(st, 18), ci))
++ packEmit(": new ") ++
    \\    p = emit_type_ctor(out_ptr, p, i64_at(i64_at(st, 15), ci))
    \\    byte_set(out_ptr, p, 40)
    \\    p = emit_u64(out_ptr, p + 1, i64_at(i64_at(st, 16), ci))
++ packEmit("),\n") ++
    \\    ci += 1
    \\  }
++ packEmit("  },\n") ++
    \\  return p
    \\}
    \\fn emit_script_name_list(st: i64, pos: i64, ntok_ptr: i64, count: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let mut p: i64 = pos
    \\  let mut i: i64 = 0
    \\  while (i < count) {
    \\    if (i > 0) {
    \\      byte_set(out_ptr, p, 44)
    \\      byte_set(out_ptr, p + 1, 32)
    \\      p += 2
    \\    }
    \\    byte_set(out_ptr, p, 34)
    \\    p = emit_tok(st, p + 1, i64_at(ntok_ptr, i))
    \\    byte_set(out_ptr, p, 34)
    \\    p += 1
    \\    i += 1
    \\  }
    \\  return p
    \\}
    \\fn emit_script_names(st: i64, pos: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let mut p: i64 = pos
++ packEmit("};\nconst TABLE_NAMES = [") ++
    \\  p = emit_script_name_list(st, p, i64_at(st, 17), i64_at(st, 7))
++ packEmit("];\nconst ACTION_NAMES = [") ++
    \\  p = emit_script_name_list(st, p, i64_at(st, 19), i64_at(st, 9))
++ packEmit("];\nfunction totalSlabBytes() {\n  return ") ++
    \\  return p
    \\}
    \\fn emit_script_slab_terms(st: i64, pos: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let mut p: i64 = pos
    \\  let mut ti: i64 = 0
    \\  let mut ci: i64 = 0
    \\  let mut c_end: i64 = 0
    \\  let mut terms: i64 = 0
    \\  while (ti < i64_at(st, 7)) {
    \\    ci = i64_at(i64_at(st, 12), ti)
    \\    c_end = ci + i64_at(i64_at(st, 13), ti)
    \\    while (ci < c_end) {
    \\      if (terms > 0) {
++ packEmit(" + ") ++
    \\      }
++ packEmit("TABLES.") ++
    \\      p = emit_tok(st, p, i64_at(i64_at(st, 17), ti))
    \\      byte_set(out_ptr, p, 46)
    \\      p = emit_tok(st, p + 1, i64_at(i64_at(st, 18), ci))
++ packEmit(".byteLength") ++
    \\      terms += 1
    \\      ci += 1
    \\    }
    \\    ti += 1
    \\  }
    \\  if (terms == 0) {
    \\    byte_set(out_ptr, p, 48)
    \\    p += 1
    \\  }
    \\  return p
    \\}
    \\fn emit_script_reset(st: i64, pos: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let mut p: i64 = pos
++ packEmit(";\n}\nfunction resetSlabs() {\n") ++
    \\  let mut ti: i64 = 0
    \\  let mut ci: i64 = 0
    \\  let mut c_end: i64 = 0
    \\  while (ti < i64_at(st, 7)) {
++ packEmit("  TABLES.") ++
    \\    p = emit_tok(st, p, i64_at(i64_at(st, 17), ti))
++ packEmit(".count = 0;\n") ++
    \\    ci = i64_at(i64_at(st, 12), ti)
    \\    c_end = ci + i64_at(i64_at(st, 13), ti)
    \\    while (ci < c_end) {
++ packEmit("  TABLES.") ++
    \\      p = emit_tok(st, p, i64_at(i64_at(st, 17), ti))
    \\      byte_set(out_ptr, p, 46)
    \\      p = emit_tok(st, p + 1, i64_at(i64_at(st, 18), ci))
    \\      if (i64_at(i64_at(st, 15), ci) >= 9) {
++ packEmit(".fill(0n);\n") ++
    \\      } else {
++ packEmit(".fill(0);\n") ++
    \\      }
    \\      ci += 1
    \\    }
    \\    ti += 1
    \\  }
++ packEmit("  render();\n}\n") ++
    \\  return p
    \\}
    \\fn emit_html_doc(st: i64) -> i64 {
    \\  let mut p: i64 = emit_html_head(i64_at(st, 2))
    \\  p = emit_html_body(st, p)
    \\  let mut ti: i64 = 0
    \\  while (ti < i64_at(st, 7)) {
    \\    p = emit_script_table(st, p, ti)
    \\    ti += 1
    \\  }
    \\  p = emit_script_names(st, p)
    \\  p = emit_script_slab_terms(st, p)
    \\  p = emit_script_reset(st, p)
    \\  return emit_html_runtime(i64_at(st, 2), p)
    \\}
    \\fn init_html_state(st: i64, src_ptr: i64, src_len: i64, slab_ptr: i64) -> i64 {
    \\  i64_set(st, 0, src_ptr) i64_set(st, 1, src_len) i64_set(st, 2, slab_ptr)
    \\  i64_set(st, 3, slab_ptr + 131072) i64_set(st, 4, slab_ptr + 393216) i64_set(st, 5, slab_ptr + 655360)
    \\  i64_set(st, 6, 0) i64_set(st, 7, 0) i64_set(st, 8, 0) i64_set(st, 9, 0) i64_set(st, 10, 0)
    \\  i64_set(st, 11, slab_ptr + 65792) i64_set(st, 12, slab_ptr + 67840) i64_set(st, 13, slab_ptr + 69888)
    \\  i64_set(st, 14, slab_ptr + 71936) i64_set(st, 15, slab_ptr + 73984) i64_set(st, 16, slab_ptr + 82176)
    \\  i64_set(st, 17, slab_ptr + 90368) i64_set(st, 18, slab_ptr + 92416) i64_set(st, 19, slab_ptr + 100608)
    \\  return st
    \\}
    \\fn compile_slab_v3_to_macho(in_ptr: i64, in_len: i64, slab_ptr: i64) -> i64 {
    \\  let st: i64 = slab_ptr + 65536
    \\  init_html_state(st, in_ptr, in_len, slab_ptr)
    \\  lex_all(st)
    \\  extract_all(st)
    \\  return emit_html_doc(st)
    \\}
;

pub const SLAB_GEN3_HTML_SOURCE = parse_src.PASS12_GEN3_SOURCE ++ "\n" ++ PASS3_GEN3_HTML_SOURCE;
