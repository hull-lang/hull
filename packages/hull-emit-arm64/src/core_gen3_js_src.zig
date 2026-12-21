//! Pure Layer 1 Slab-to-JS ES Module Compiler Source for M108 (`js_from_gen3`).
//!
//! Reuses `core_gen3_wasm_parse_src.PASS12_GEN3_SOURCE` with ZERO duplication and adds
//! Pass 3 (ES module JS SoA store emitter + `compile_slab_v3_to_macho` CLI entry).
//! Every function uses `<= 4` parameters and `<= 8` total locals (`params + unique locals`),
//! compiling cleanly under unmodified bare-metal `gen3` (`SHA-256 = 2449e287...`, 0 `.dylib`).

const parse_src = @import("core_gen3_wasm_parse_src.zig");

fn packWord(comptime slice: []const u8) u64 {
    var word: u64 = 0;
    for (slice, 0..) |b, j| {
        if (j == 7 and b >= 128) @compileError("packWord high byte must have bit 7 clear for i64 literal");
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

fn packBytes(comptime bytes: []const u8) []const u8 {
    @setEvalBranchQuota(50_000);
    const max_len = ((bytes.len + 7) / 8) * 64 + 65;
    comptime var buf: [max_len]u8 = undefined;
    buf[0] = '\n';
    comptime var out_len: usize = 1;
    comptime var i: usize = 0;
    while (i < bytes.len) {
        const n: usize = @min(8, bytes.len - i);
        const pfx = if (n == 8) "  p = emit8(out_ptr, p, " else "  p = emit_packed(out_ptr, p, ";
        @memcpy(buf[out_len..][0..pfx.len], pfx);
        out_len += pfx.len;
        out_len = writeDec(&buf, out_len, packWord(bytes[i..][0..n]));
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
    const final = buf[0..out_len].*;
    return &final;
}

/// 1 MiB RW slab layout (`slab_ptr`, passed in `X2` by `gen3`'s CLI `_start`):
/// - `hull + 0..65535`:       emitted ES module JS bytes (`out_ptr`)
/// - `hull + 65536..65791`:   compiler state `st[0..19]`:
///     0=src_ptr, 1=src_len, 2=slab_ptr, 3=kinds, 4=starts, 5=lens, 6=tok_count,
///     7=tbl_count, 8=col_count, 9=act_count, 10=unused,
///     11=tbl_cap, 12=tbl_cf, 13=tbl_cc, 14=tbl_stride, 15=col_tid, 16=col_len,
///     17=tbl_ntok, 18=col_ntok, 19=act_ntok
/// - `hull + 65792..102655`:  tables (256 x 5 x i64) + columns (1024 x 3 x i64) + actions (256 x i64)
/// - `hull + 131072..917503`: SoA token arrays (`kinds/starts/lens[32768]`)
pub const PASS3_GEN3_JS_SOURCE =
    \\// --- Pass 3: ES Module JS SoA Store Emitter (each fn <= 4 params, <= 8 locals) ---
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
    \\  if (val == 0) {
    \\    byte_set(out_ptr, pos, 48)
    \\    return pos + 1
    \\  }
    \\  let mut n: i64 = val
    \\  let mut end: i64 = pos
    \\  while (n > 0) {
    \\    byte_set(out_ptr, end, 48 + (n % 10))
    \\    n = n / 10
    \\    end += 1
    \\  }
    \\  let mut lo: i64 = pos
    \\  let mut hi: i64 = end - 1
    \\  let mut tmp: i64 = 0
    \\  while (lo < hi) {
    \\    tmp = byte_at(out_ptr, lo)
    \\    byte_set(out_ptr, lo, byte_at(out_ptr, hi))
    \\    byte_set(out_ptr, hi, tmp)
    \\    lo += 1
    \\    hi -= 1
    \\  }
    \\  return end
    \\}
    \\fn emit_type_ctor(out_ptr: i64, pos: i64, tid: i64) -> i64 {
    \\  let mut p: i64 = pos
    \\  if (tid == 1) {
++ packBytes("Int32Array(") ++
    \\    return p
    \\  }
    \\  if (tid == 2) {
++ packBytes("Uint32Array(") ++
    \\    return p
    \\  }
    \\  if (tid == 3) {
++ packBytes("Float32Array(") ++
    \\    return p
    \\  }
    \\  if (tid == 4) {
++ packBytes("Float64Array(") ++
    \\    return p
    \\  }
    \\  if (tid == 5) {
++ packBytes("Uint8Array(") ++
    \\    return p
    \\  }
    \\  if (tid == 6) {
++ packBytes("Int8Array(") ++
    \\    return p
    \\  }
    \\  if (tid == 7) {
++ packBytes("Int16Array(") ++
    \\    return p
    \\  }
    \\  if (tid == 8) {
++ packBytes("Uint16Array(") ++
    \\    return p
    \\  }
    \\  if (tid == 9) {
++ packBytes("BigInt64Array(") ++
    \\    return p
    \\  }
++ packBytes("BigUint64Array(") ++
    \\  return p
    \\}
    \\fn emit_js_header(out_ptr: i64) -> i64 {
    \\  let mut p: i64 = 0
++ packBytes("// Compiled by js_from_gen3 (bare-metal ARM64, 0 dylib)\nexport const TABLES = {\n") ++
    \\  return p
    \\}
    \\fn emit_js_table(st: i64, pos: i64, ti: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let mut p: i64 = pos
++ packBytes("  ") ++
    \\  p = emit_tok(st, p, i64_at(i64_at(st, 17), ti))
++ packBytes(": {\n    capacity: ") ++
    \\  p = emit_u64(out_ptr, p, i64_at(i64_at(st, 11), ti))
++ packBytes(",\n    count: 0,\n") ++
    \\  let mut ci: i64 = i64_at(i64_at(st, 12), ti)
    \\  let c_end: i64 = ci + i64_at(i64_at(st, 13), ti)
    \\  while (ci < c_end) {
++ packBytes("    ") ++
    \\    p = emit_tok(st, p, i64_at(i64_at(st, 18), ci))
++ packBytes(": new ") ++
    \\    p = emit_type_ctor(out_ptr, p, i64_at(i64_at(st, 15), ci))
    \\    p = emit_u64(out_ptr, p, i64_at(i64_at(st, 16), ci))
++ packBytes("),\n") ++
    \\    ci += 1
    \\  }
++ packBytes("  },\n") ++
    \\  return p
    \\}
    \\fn emit_js_name_list(st: i64, pos: i64, ntok_ptr: i64, count: i64) -> i64 {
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
    \\fn emit_js_names_sections(st: i64, pos: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let mut p: i64 = pos
++ packBytes("};\nexport const TABLE_NAMES = [") ++
    \\  p = emit_js_name_list(st, p, i64_at(st, 17), i64_at(st, 7))
++ packBytes("];\nexport const ACTION_NAMES = [") ++
    \\  p = emit_js_name_list(st, p, i64_at(st, 19), i64_at(st, 9))
++ packBytes("];\nexport function totalSlabBytes() {\n  return ") ++
    \\  return p
    \\}
    \\fn emit_js_slab_terms(st: i64, pos: i64) -> i64 {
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
++ packBytes(" + ") ++
    \\      }
++ packBytes("TABLES.") ++
    \\      p = emit_tok(st, p, i64_at(i64_at(st, 17), ti))
    \\      byte_set(out_ptr, p, 46)
    \\      p = emit_tok(st, p + 1, i64_at(i64_at(st, 18), ci))
++ packBytes(".byteLength") ++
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
    \\fn emit_js_reset(st: i64, pos: i64) -> i64 {
    \\  let out_ptr: i64 = i64_at(st, 2)
    \\  let mut p: i64 = pos
++ packBytes(";\n}\nexport function resetSlabs() {\n") ++
    \\  let mut ti: i64 = 0
    \\  let mut ci: i64 = 0
    \\  let mut c_end: i64 = 0
    \\  while (ti < i64_at(st, 7)) {
++ packBytes("  TABLES.") ++
    \\    p = emit_tok(st, p, i64_at(i64_at(st, 17), ti))
++ packBytes(".count = 0;\n") ++
    \\    ci = i64_at(i64_at(st, 12), ti)
    \\    c_end = ci + i64_at(i64_at(st, 13), ti)
    \\    while (ci < c_end) {
++ packBytes("  TABLES.") ++
    \\      p = emit_tok(st, p, i64_at(i64_at(st, 17), ti))
    \\      byte_set(out_ptr, p, 46)
    \\      p = emit_tok(st, p + 1, i64_at(i64_at(st, 18), ci))
    \\      if (i64_at(i64_at(st, 15), ci) >= 9) {
++ packBytes(".fill(0n);\n") ++
    \\      } else {
++ packBytes(".fill(0);\n") ++
    \\      }
    \\      ci += 1
    \\    }
    \\    ti += 1
    \\  }
++ packBytes("}\n") ++
    \\  return p
    \\}
    \\fn emit_js_module(st: i64) -> i64 {
    \\  let mut p: i64 = emit_js_header(i64_at(st, 2))
    \\  let mut ti: i64 = 0
    \\  while (ti < i64_at(st, 7)) {
    \\    p = emit_js_table(st, p, ti)
    \\    ti += 1
    \\  }
    \\  p = emit_js_names_sections(st, p)
    \\  p = emit_js_slab_terms(st, p)
    \\  return emit_js_reset(st, p)
    \\}
    \\fn init_js_state(st: i64, src_ptr: i64, src_len: i64, slab_ptr: i64) -> i64 {
    \\  i64_set(st, 0, src_ptr)
    \\  i64_set(st, 1, src_len)
    \\  i64_set(st, 2, slab_ptr)
    \\  i64_set(st, 3, slab_ptr + 131072)
    \\  i64_set(st, 4, slab_ptr + 393216)
    \\  i64_set(st, 5, slab_ptr + 655360)
    \\  i64_set(st, 6, 0)
    \\  i64_set(st, 7, 0)
    \\  i64_set(st, 8, 0)
    \\  i64_set(st, 9, 0)
    \\  i64_set(st, 10, 0)
    \\  i64_set(st, 11, slab_ptr + 65792)
    \\  i64_set(st, 12, slab_ptr + 67840)
    \\  i64_set(st, 13, slab_ptr + 69888)
    \\  i64_set(st, 14, slab_ptr + 71936)
    \\  i64_set(st, 15, slab_ptr + 73984)
    \\  i64_set(st, 16, slab_ptr + 82176)
    \\  i64_set(st, 17, slab_ptr + 90368)
    \\  i64_set(st, 18, slab_ptr + 92416)
    \\  i64_set(st, 19, slab_ptr + 100608)
    \\  return st
    \\}
    \\fn compile_slab_v3_to_macho(in_ptr: i64, in_len: i64, slab_ptr: i64) -> i64 {
    \\  let st: i64 = slab_ptr + 65536
    \\  init_js_state(st, in_ptr, in_len, slab_ptr)
    \\  lex_all(st)
    \\  extract_all(st)
    \\  return emit_js_module(st)
    \\}
;

pub const SLAB_GEN3_JS_SOURCE = parse_src.PASS12_GEN3_SOURCE ++ "\n" ++ PASS3_GEN3_JS_SOURCE;
