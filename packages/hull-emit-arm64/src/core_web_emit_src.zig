//! Pure Layer 1 Slab Core Pass 3 Full-Stack HTML+CSS+JS App Emitter source for M73
//! (`slab-arm64-web`).
//!
//! Reuses Pass 1 (`lex_into_soa`) + Pass 2 (`extract_tables_and_actions`) directly from
//! `core_e2e_src.PASS12_SOURCE` with ZERO duplication, concatenating `SLAB_WEB_PASS3_SOURCE`
//! to form `SLAB_WEB_CORE_SOURCE`.

const e2e_src = @import("core_e2e_src.zig");

/// Compiles a 7-bit ASCII string literal at Zig comptime into pure Slab Core
/// `emit48` / `emit8` / `emit_packed` calls (up to 48 bytes per call for compact ARM64 codegen).
fn packEmit(comptime text: []const u8) []const u8 {
    @setEvalBranchQuota(200_000);
    const max_len = ((text.len + 7) / 8) * 64 + 65;
    comptime var buf: [max_len]u8 = undefined;
    buf[0] = '\n';
    comptime var out_len: usize = 1;
    comptime var i: usize = 0;
    while (i < text.len) {
        if (text.len - i >= 48) {
            const pfx = "  p = emit48(out_ptr, p";
            @memcpy(buf[out_len..][0..pfx.len], pfx);
            out_len += pfx.len;
            for (0..6) |k| {
                buf[out_len] = ',';
                buf[out_len + 1] = ' ';
                out_len += 2;
                out_len = writeDec(&buf, out_len, packWord(text[i + k * 8 ..][0..8]));
            }
            buf[out_len] = ')';
            buf[out_len + 1] = '\n';
            out_len += 2;
            i += 48;
        } else {
            const n: usize = @min(8, text.len - i);
            const pfx = if (n == 8) "  p = emit8(out_ptr, p, " else "  p = emit_packed(out_ptr, p, ";
            @memcpy(buf[out_len..][0..pfx.len], pfx);
            out_len += pfx.len;
            out_len = writeDec(&buf, out_len, packWord(text[i..][0..n]));
            if (n == 8) {
                buf[out_len] = ')';
                buf[out_len + 1] = '\n';
                out_len += 2;
            } else {
                buf[out_len] = ',';
                buf[out_len + 1] = ' ';
                buf[out_len + 2] = @intCast('0' + n);
                buf[out_len + 3] = ')';
                buf[out_len + 4] = '\n';
                out_len += 5;
            }
            i += n;
        }
    }
    const final = buf[0..out_len].*;
    return &final;
}

fn packWord(comptime slice: []const u8) u64 {
    var word: u64 = 0;
    for (slice, 0..) |b, j| {
        if (b >= 128) @compileError("packEmit requires 7-bit ASCII");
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
    } else {
        while (v > 0) {
            ti -= 1;
            tmp[ti] = @intCast('0' + (v % 10));
            v /= 10;
        }
    }
    const dlen = 20 - ti;
    @memcpy(buf[pos..][0..dlen], tmp[ti..20]);
    return pos + dlen;
}

const HTML_HEAD =
    \\<!DOCTYPE html>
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

const HELPERS_SRC =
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
    \\fn emit8(out_ptr: i64, pos: i64, w: i64) -> i64 {
    \\  return emit_packed(out_ptr, pos, w, 8)
    \\}
    \\fn emit48(out_ptr: i64, pos: i64, w0: i64, w1: i64, w2: i64, w3: i64, w4: i64, w5: i64) -> i64 {
    \\  let mut p: i64 = emit8(out_ptr, pos, w0)
    \\  p = emit8(out_ptr, p, w1)
    \\  p = emit8(out_ptr, p, w2)
    \\  p = emit8(out_ptr, p, w3)
    \\  p = emit8(out_ptr, p, w4)
    \\  return emit8(out_ptr, p, w5)
    \\}
    \\fn emit_slice(out_ptr: i64, pos: i64, src_ptr: i64, start: i64, len: i64) -> i64 {
    \\  let mut i: i64 = 0
    \\  while (i < len) {
    \\    byte_set(out_ptr, pos + i, byte_at(src_ptr, start + i))
    \\    i += 1
    \\  }
    \\  return pos + len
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
++ packEmit("Int32Array") ++ "  return p }\n  else if (tid == 2) {\n"
++ packEmit("Uint32Array") ++ "  return p }\n  else if (tid == 3) {\n"
++ packEmit("Float32Array") ++ "  return p }\n  else if (tid == 4) {\n"
++ packEmit("Float64Array") ++ "  return p }\n  else if (tid == 5) {\n"
++ packEmit("Uint8Array") ++ "  return p }\n  else if (tid == 6) {\n"
++ packEmit("Int8Array") ++ "  return p }\n  else if (tid == 7) {\n"
++ packEmit("Int16Array") ++ "  return p }\n  else if (tid == 8) {\n"
++ packEmit("Uint16Array") ++ "  return p }\n  else if (tid == 9) {\n"
++ packEmit("BigInt64Array") ++ "  return p }\n"
++ packEmit("BigUint64Array") ++ "  return p\n}\n"
++ "fn emit_html_head(out_ptr: i64, pos: i64) -> i64 {\n  let mut p: i64 = pos\n"
++ packEmit(HTML_HEAD) ++ "  return p\n}\n"
++ "fn emit_html_runtime(out_ptr: i64, pos: i64) -> i64 {\n  let mut p: i64 = pos\n"
++ packEmit(HTML_RUNTIME) ++ "  return p\n}\n";

const BODY_AND_DATA_SRC =
    \\fn emit_html_body(src_ptr: i64, meta_ptr: i64, out_ptr: i64, pos: i64) -> i64 {
    \\  let tbl_ns: i64 = meta_ptr
    \\  let tbl_nl: i64 = meta_ptr + 2048
    \\  let tbl_cap: i64 = meta_ptr + 4096
    \\  let tbl_cf: i64 = meta_ptr + 6144
    \\  let tbl_cc: i64 = meta_ptr + 8192
    \\  let col_ns: i64 = meta_ptr + 10240
    \\  let col_nl: i64 = meta_ptr + 18432
    \\  let col_tid: i64 = meta_ptr + 26624
    \\  let col_len: i64 = meta_ptr + 34816
    \\  let act_ns: i64 = meta_ptr + 43008
    \\  let act_nl: i64 = meta_ptr + 45056
    \\  let counts: i64 = meta_ptr + 47104
    \\  let tbl_count: i64 = i64_at(counts, 0)
    \\  let act_count: i64 = i64_at(counts, 2)
    \\  let mut p: i64 = pos
    \\  let mut ai: i64 = 0
    \\  while (ai < act_count) {
++ packEmit("<button type=\"button\" data-action=\"") ++
    \\    p = emit_slice(out_ptr, p, src_ptr, i64_at(act_ns, ai), i64_at(act_nl, ai))
++ packEmit("\">") ++
    \\    p = emit_slice(out_ptr, p, src_ptr, i64_at(act_ns, ai), i64_at(act_nl, ai))
++ packEmit("</button>\n") ++
    \\    ai += 1
    \\  }
++ packEmit("</section>\n<section class=\"grid\" aria-label=\"Tables\">\n") ++
    \\  let mut ti: i64 = 0
    \\  let mut ci: i64 = 0
    \\  let mut c_end: i64 = 0
    \\  while (ti < tbl_count) {
++ packEmit("<article class=\"card\" data-table=\"") ++
    \\    p = emit_slice(out_ptr, p, src_ptr, i64_at(tbl_ns, ti), i64_at(tbl_nl, ti))
++ packEmit("\"><div class=\"hd\"><h2>") ++
    \\    p = emit_slice(out_ptr, p, src_ptr, i64_at(tbl_ns, ti), i64_at(tbl_nl, ti))
++ packEmit("</h2><span class=\"badge\">cap ") ++
    \\    p = emit_u64(out_ptr, p, i64_at(tbl_cap, ti))
++ packEmit("</span></div><dl>\n") ++
    \\    ci = i64_at(tbl_cf, ti)
    \\    c_end = ci + i64_at(tbl_cc, ti)
    \\    while (ci < c_end) {
++ packEmit("<div class=\"row\"><dt>") ++
    \\      p = emit_slice(out_ptr, p, src_ptr, i64_at(col_ns, ci), i64_at(col_nl, ci))
++ packEmit(" <span class=\"ty\">") ++
    \\      p = emit_type_ctor(out_ptr, p, i64_at(col_tid, ci))
    \\      byte_set(out_ptr, p, 91)
    \\      p += 1
    \\      p = emit_u64(out_ptr, p, i64_at(col_len, ci))
++ packEmit("]</span></dt><dd><code data-cell=\"") ++
    \\      p = emit_slice(out_ptr, p, src_ptr, i64_at(tbl_ns, ti), i64_at(tbl_nl, ti))
    \\      byte_set(out_ptr, p, 46)
    \\      p += 1
    \\      p = emit_slice(out_ptr, p, src_ptr, i64_at(col_ns, ci), i64_at(col_nl, ci))
++ packEmit("\">0</code></dd></div>\n") ++
    \\      ci += 1
    \\    }
++ packEmit("</dl></article>\n") ++
    \\    ti += 1
    \\  }
++ packEmit("</section>\n</main>\n<script type=\"module\">\n") ++
    \\  return p
    \\}
    \\fn emit_html_script_data(src_ptr: i64, meta_ptr: i64, out_ptr: i64, pos: i64) -> i64 {
    \\  let tbl_ns: i64 = meta_ptr
    \\  let tbl_nl: i64 = meta_ptr + 2048
    \\  let tbl_cap: i64 = meta_ptr + 4096
    \\  let tbl_cf: i64 = meta_ptr + 6144
    \\  let tbl_cc: i64 = meta_ptr + 8192
    \\  let col_ns: i64 = meta_ptr + 10240
    \\  let col_nl: i64 = meta_ptr + 18432
    \\  let col_tid: i64 = meta_ptr + 26624
    \\  let col_len: i64 = meta_ptr + 34816
    \\  let act_ns: i64 = meta_ptr + 43008
    \\  let act_nl: i64 = meta_ptr + 45056
    \\  let counts: i64 = meta_ptr + 47104
    \\  let tbl_count: i64 = i64_at(counts, 0)
    \\  let act_count: i64 = i64_at(counts, 2)
    \\  let mut p: i64 = pos
++ packEmit("const TABLES = {\n") ++
    \\  let mut ti: i64 = 0
    \\  let mut ci: i64 = 0
    \\  let mut c_end: i64 = 0
    \\  while (ti < tbl_count) {
++ packEmit("  ") ++
    \\    p = emit_slice(out_ptr, p, src_ptr, i64_at(tbl_ns, ti), i64_at(tbl_nl, ti))
++ packEmit(": {\n    capacity: ") ++
    \\    p = emit_u64(out_ptr, p, i64_at(tbl_cap, ti))
++ packEmit(",\n    count: 0,\n") ++
    \\    ci = i64_at(tbl_cf, ti)
    \\    c_end = ci + i64_at(tbl_cc, ti)
    \\    while (ci < c_end) {
++ packEmit("    ") ++
    \\      p = emit_slice(out_ptr, p, src_ptr, i64_at(col_ns, ci), i64_at(col_nl, ci))
++ packEmit(": new ") ++
    \\      p = emit_type_ctor(out_ptr, p, i64_at(col_tid, ci))
    \\      byte_set(out_ptr, p, 40)
    \\      p += 1
    \\      p = emit_u64(out_ptr, p, i64_at(col_len, ci))
++ packEmit("),\n") ++
    \\      ci += 1
    \\    }
++ packEmit("  },\n") ++
    \\    ti += 1
    \\  }
++ packEmit("};\nconst TABLE_NAMES = [") ++
    \\  ti = 0
    \\  while (ti < tbl_count) {
    \\    if (ti > 0) {
++ packEmit(", ") ++
    \\    }
    \\    byte_set(out_ptr, p, 34) p += 1
    \\    p = emit_slice(out_ptr, p, src_ptr, i64_at(tbl_ns, ti), i64_at(tbl_nl, ti))
    \\    byte_set(out_ptr, p, 34) p += 1
    \\    ti += 1
    \\  }
++ packEmit("];\nconst ACTION_NAMES = [") ++
    \\  let mut ai: i64 = 0
    \\  while (ai < act_count) {
    \\    if (ai > 0) {
++ packEmit(", ") ++
    \\    }
    \\    byte_set(out_ptr, p, 34) p += 1
    \\    p = emit_slice(out_ptr, p, src_ptr, i64_at(act_ns, ai), i64_at(act_nl, ai))
    \\    byte_set(out_ptr, p, 34) p += 1
    \\    ai += 1
    \\  }
++ packEmit("];\nfunction totalSlabBytes() {\n  return ") ++
    \\  let mut terms: i64 = 0
    \\  ti = 0
    \\  while (ti < tbl_count) {
    \\    ci = i64_at(tbl_cf, ti)
    \\    c_end = ci + i64_at(tbl_cc, ti)
    \\    while (ci < c_end) {
    \\      if (terms > 0) {
++ packEmit(" + ") ++
    \\      }
++ packEmit("TABLES.") ++
    \\      p = emit_slice(out_ptr, p, src_ptr, i64_at(tbl_ns, ti), i64_at(tbl_nl, ti))
    \\      byte_set(out_ptr, p, 46) p += 1
    \\      p = emit_slice(out_ptr, p, src_ptr, i64_at(col_ns, ci), i64_at(col_nl, ci))
++ packEmit(".byteLength") ++
    \\      terms += 1 ci += 1
    \\    }
    \\    ti += 1
    \\  }
    \\  if (terms == 0) { byte_set(out_ptr, p, 48) p += 1 }
++ packEmit(";\n}\nfunction resetSlabs() {\n") ++
    \\  ti = 0
    \\  while (ti < tbl_count) {
++ packEmit("  TABLES.") ++
    \\    p = emit_slice(out_ptr, p, src_ptr, i64_at(tbl_ns, ti), i64_at(tbl_nl, ti))
++ packEmit(".count = 0;\n") ++
    \\    ci = i64_at(tbl_cf, ti)
    \\    c_end = ci + i64_at(tbl_cc, ti)
    \\    while (ci < c_end) {
++ packEmit("  TABLES.") ++
    \\      p = emit_slice(out_ptr, p, src_ptr, i64_at(tbl_ns, ti), i64_at(tbl_nl, ti))
    \\      byte_set(out_ptr, p, 46) p += 1
    \\      p = emit_slice(out_ptr, p, src_ptr, i64_at(col_ns, ci), i64_at(col_nl, ci))
    \\      if (i64_at(col_tid, ci) >= 9) {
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
    \\fn compile_slab_to_html(src_ptr: i64, src_len: i64, slab_ptr: i64) -> i64 {
    \\  let out_ptr: i64 = slab_ptr
    \\  let meta_ptr: i64 = slab_ptr + 65536
    \\  let stride: i64 = (src_len + 16) << 3
    \\  let kinds_ptr: i64 = slab_ptr + 131072
    \\  let starts_ptr: i64 = kinds_ptr + stride
    \\  let lens_ptr: i64 = starts_ptr + stride
    \\  let tok_count: i64 = lex_into_soa(src_ptr, src_len, kinds_ptr, starts_ptr, lens_ptr)
    \\  extract_tables_and_actions(src_ptr, kinds_ptr, starts_ptr, lens_ptr, tok_count, meta_ptr)
    \\  let mut p: i64 = 0
    \\  p = emit_html_head(out_ptr, p)
    \\  p = emit_html_body(src_ptr, meta_ptr, out_ptr, p)
    \\  p = emit_html_script_data(src_ptr, meta_ptr, out_ptr, p)
    \\  p = emit_html_runtime(out_ptr, p)
    \\  return p
    \\}
;

pub const SLAB_WEB_PASS3_SOURCE = HELPERS_SRC ++ "\n" ++ BODY_AND_DATA_SRC;
pub const SLAB_WEB_CORE_SOURCE = e2e_src.PASS12_SOURCE ++ "\n" ++ SLAB_WEB_PASS3_SOURCE;
