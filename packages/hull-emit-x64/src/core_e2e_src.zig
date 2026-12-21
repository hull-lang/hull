//! Pure Layer 1 Slab Core Pass 1 + Pass 2 source for the M72 Direct Linux x86-64 ELF64
//! End-to-End 3-Pass Slab-to-JS SoA Compiler (`lex_into_soa` + `extract_tables_and_actions`).
//! Concatenates `core_e2e_emit_src.PASS3_SOURCE` into `SLAB_E2E_CORE_SOURCE`.

pub const PASS3_SOURCE = @import("core_e2e_emit_src.zig").PASS3_SOURCE;

pub const PASS12_SOURCE =
    \\fn lex_into_soa(src_ptr: i64, src_len: i64, kinds_ptr: i64, starts_ptr: i64, lens_ptr: i64) -> i64 {
    \\  let mut i: i64 = 0
    \\  let mut tok_count: i64 = 0
    \\  let mut c: i64 = 0
    \\  let mut sc: i64 = 0
    \\  let mut scan: i64 = 0
    \\  let mut tok_start: i64 = 0
    \\  let mut tok_kind: i64 = 0
    \\
    \\  while (i < src_len) {
    \\    c = byte_at(src_ptr, i)
    \\    tok_start = i
    \\    tok_kind = 0
    \\
    \\    if (c == 32 or c == 10 or c == 9 or c == 13) {
    \\      i += 1
    \\    } else if ((c >= 97 and c <= 122) or (c >= 65 and c <= 90) or c == 95) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < src_len) {
    \\        sc = byte_at(src_ptr, i)
    \\        if ((sc >= 97 and sc <= 122) or sc == 95 or (sc >= 65 and sc <= 90) or (sc >= 48 and sc <= 57)) {
    \\          i += 1
    \\        } else { scan = 0 }
    \\      }
    \\      tok_kind = 1
    \\    } else if (c == 34) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < src_len) {
    \\        sc = byte_at(src_ptr, i)
    \\        if (sc == 34) { i += 1 scan = 0 }
    \\        else if (sc == 92 and i + 1 < src_len) { i += 2 }
    \\        else if (sc == 10) { scan = 0 }
    \\        else { i += 1 }
    \\      }
    \\      tok_kind = 2
    \\    } else if (c >= 48 and c <= 57) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < src_len) {
    \\        sc = byte_at(src_ptr, i)
    \\        if ((sc >= 48 and sc <= 57) or sc == 95) { i += 1 } else { scan = 0 }
    \\      }
    \\      if (i + 1 < src_len and byte_at(src_ptr, i) == 46) {
    \\        sc = byte_at(src_ptr, i + 1)
    \\        if (sc >= 48 and sc <= 57) {
    \\          i += 2
    \\          scan = 1
    \\          while (scan == 1 and i < src_len) {
    \\            sc = byte_at(src_ptr, i)
    \\            if ((sc >= 48 and sc <= 57) or sc == 95) { i += 1 } else { scan = 0 }
    \\          }
    \\        }
    \\      }
    \\      scan = 1
    \\      while (scan == 1 and i < src_len) {
    \\        sc = byte_at(src_ptr, i)
    \\        if ((sc >= 97 and sc <= 122) or (sc >= 65 and sc <= 90)) { i += 1 } else { scan = 0 }
    \\      }
    \\      tok_kind = 3
    \\    } else if (c == 47 and i + 1 < src_len and byte_at(src_ptr, i + 1) == 47) {
    \\      i += 2
    \\      while (i < src_len and byte_at(src_ptr, i) != 10) { i += 1 }
    \\      tok_kind = 4
    \\    } else if (c == 35) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < src_len) {
    \\        sc = byte_at(src_ptr, i)
    \\        if ((sc >= 48 and sc <= 57) or (sc >= 97 and sc <= 102) or (sc >= 65 and sc <= 70)) { i += 1 } else { scan = 0 }
    \\      }
    \\      tok_kind = 5
    \\    } else if (c == 64) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < src_len) {
    \\        sc = byte_at(src_ptr, i)
    \\        if ((sc >= 97 and sc <= 122) or sc == 95 or (sc >= 65 and sc <= 90) or (sc >= 48 and sc <= 57)) { i += 1 } else { scan = 0 }
    \\      }
    \\      tok_kind = 6
    \\    } else if (c == 123) { i += 1 tok_kind = 7 }
    \\    else if (c == 125) { i += 1 tok_kind = 8 }
    \\    else if (c == 40) { i += 1 tok_kind = 9 }
    \\    else if (c == 41) { i += 1 tok_kind = 10 }
    \\    else if (c == 91) { i += 1 tok_kind = 11 }
    \\    else if (c == 93) { i += 1 tok_kind = 12 }
    \\    else if (c == 58) { i += 1 tok_kind = 13 }
    \\    else if (c == 59) { i += 1 tok_kind = 14 }
    \\    else if (c == 44) { i += 1 tok_kind = 15 }
    \\    else {
    \\      if (i + 1 < src_len) {
    \\        sc = byte_at(src_ptr, i + 1)
    \\        if ((c == 46 and sc == 46) or (c == 45 and (sc == 62 or sc == 61)) or (c == 61 and (sc == 61 or sc == 62)) or (sc == 61 and (c == 33 or c == 60 or c == 62 or c == 43 or c == 94))) {
    \\          i += 2
    \\        } else { i += 1 }
    \\      } else { i += 1 }
    \\      tok_kind = 16
    \\    }
    \\
    \\    if (tok_kind != 0) {
    \\      i64_set(kinds_ptr, tok_count, tok_kind)
    \\      i64_set(starts_ptr, tok_count, tok_start)
    \\      i64_set(lens_ptr, tok_count, i - tok_start)
    \\      tok_count += 1
    \\    }
    \\  }
    \\  return tok_count
    \\}
    \\
    \\fn parse_uint(src_ptr: i64, start: i64, len: i64) -> i64 {
    \\  let mut i: i64 = 0
    \\  let mut acc: i64 = 0
    \\  let mut c: i64 = 0
    \\  while (i < len) {
    \\    c = byte_at(src_ptr, start + i)
    \\    if (c >= 48 and c <= 57) { acc = acc * 10 + (c - 48) }
    \\    i += 1
    \\  }
    \\  return acc
    \\}
    \\
    \\fn classify_top_kw(src_ptr: i64, start: i64, len: i64) -> i64 {
    \\  let c0: i64 = byte_at(src_ptr, start)
    \\  if (len == 4 and c0 == 104 and byte_at(src_ptr, start + 1) == 117 and byte_at(src_ptr, start + 2) == 108 and byte_at(src_ptr, start + 3) == 108) {
    \\    return 1
    \\  } else if (len == 6 and c0 == 97 and byte_at(src_ptr, start + 1) == 99 and byte_at(src_ptr, start + 2) == 116 and byte_at(src_ptr, start + 3) == 105 and byte_at(src_ptr, start + 4) == 111 and byte_at(src_ptr, start + 5) == 110) {
    \\    return 2
    \\  } else if (len == 3) {
    \\    if (c0 == 112 and byte_at(src_ptr, start + 1) == 117 and byte_at(src_ptr, start + 2) == 98) { return 3 }
    \\    if (c0 == 117 and byte_at(src_ptr, start + 1) == 115 and byte_at(src_ptr, start + 2) == 101) { return 4 }
    \\  }
    \\  return 0
    \\}
    \\
    \\fn is_col_skip_kw(src_ptr: i64, start: i64, len: i64) -> i64 {
    \\  let c0: i64 = byte_at(src_ptr, start)
    \\  if (len == 5 and c0 == 105 and byte_at(src_ptr, start + 1) == 110 and byte_at(src_ptr, start + 2) == 100 and byte_at(src_ptr, start + 3) == 101 and byte_at(src_ptr, start + 4) == 120) {
    \\    return 1
    \\  } else if (len == 7 and c0 == 100 and byte_at(src_ptr, start + 1) == 101 and byte_at(src_ptr, start + 2) == 114 and byte_at(src_ptr, start + 3) == 105 and byte_at(src_ptr, start + 4) == 118 and byte_at(src_ptr, start + 5) == 101 and byte_at(src_ptr, start + 6) == 100) {
    \\    return 1
    \\  }
    \\  return 0
    \\}
    \\
    \\fn classify_type(src_ptr: i64, start: i64, len: i64) -> i64 {
    \\  let c0: i64 = byte_at(src_ptr, start)
    \\  if (len == 3) {
    \\    let c1: i64 = byte_at(src_ptr, start + 1)
    \\    let c2: i64 = byte_at(src_ptr, start + 2)
    \\    if (c0 == 105 and c1 == 51 and c2 == 50) { return 1 }
    \\    if (c0 == 117 and c1 == 51 and c2 == 50) { return 2 }
    \\    if (c0 == 102 and c1 == 51 and c2 == 50) { return 3 }
    \\    if (c0 == 102 and c1 == 54 and c2 == 52) { return 4 }
    \\    if (c0 == 105 and c1 == 49 and c2 == 54) { return 7 }
    \\    if (c0 == 117 and c1 == 49 and c2 == 54) { return 8 }
    \\    if (c0 == 105 and c1 == 54 and c2 == 52) { return 9 }
    \\    if (c0 == 117 and c1 == 54 and c2 == 52) { return 10 }
    \\  } else if (len == 2) {
    \\    let c1: i64 = byte_at(src_ptr, start + 1)
    \\    if (c0 == 117 and c1 == 56) { return 5 }
    \\    if (c0 == 105 and c1 == 56) { return 6 }
    \\  } else if (len == 4) {
    \\    if (c0 == 98 and byte_at(src_ptr, start + 1) == 111 and byte_at(src_ptr, start + 2) == 111 and byte_at(src_ptr, start + 3) == 108) { return 5 }
    \\  }
    \\  return 2
    \\}
    \\
    \\fn skip_balanced(kinds_ptr: i64, idx: i64, tok_count: i64, open_k: i64, close_k: i64) -> i64 {
    \\  let mut i: i64 = idx + 1
    \\  let mut depth: i64 = 1
    \\  let mut k: i64 = 0
    \\  while (i < tok_count and depth > 0) {
    \\    k = i64_at(kinds_ptr, i)
    \\    if (k == open_k) { depth += 1 }
    \\    else if (k == close_k) { depth -= 1 }
    \\    i += 1
    \\  }
    \\  return i
    \\}
    \\
    \\fn skip_to_newline(src_ptr: i64, starts_ptr: i64, lens_ptr: i64, idx: i64, tok_count: i64) -> i64 {
    \\  let mut i: i64 = idx
    \\  let mut scan: i64 = 1
    \\  let mut p: i64 = 0
    \\  let mut c_start: i64 = 0
    \\  while (scan == 1 and i < tok_count) {
    \\    p = i64_at(starts_ptr, i - 1) + i64_at(lens_ptr, i - 1)
    \\    c_start = i64_at(starts_ptr, i)
    \\    if (byte_at(src_ptr, c_start) == 125) {
    \\      scan = 0
    \\    } else {
    \\      while (p < c_start and scan == 1) {
    \\        if (byte_at(src_ptr, p) == 10) { scan = 0 }
    \\        p += 1
    \\      }
    \\      if (scan == 1) { i += 1 }
    \\    }
    \\  }
    \\  return i
    \\}
    \\
    \\fn extract_tables_and_actions(src_ptr: i64, kinds_ptr: i64, starts_ptr: i64, lens_ptr: i64, tok_count: i64, meta_ptr: i64) -> i64 {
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
    \\
    \\  let mut tbl_count: i64 = 0
    \\  let mut col_count: i64 = 0
    \\  let mut act_count: i64 = 0
    \\  let mut idx: i64 = 0
    \\  let mut k: i64 = 0
    \\  let mut kw: i64 = 0
    \\  let mut t_start: i64 = 0
    \\  let mut t_len: i64 = 0
    \\  let mut cap: i64 = 1
    \\  let mut c_first: i64 = 0
    \\  let mut depth: i64 = 0
    \\  let mut nxt: i64 = 0
    \\  let mut arr_len: i64 = 0
    \\  let mut tid: i64 = 0
    \\  let mut c_start: i64 = 0
    \\  let mut c_len: i64 = 0
    \\
    \\  while (idx < tok_count) {
    \\    k = i64_at(kinds_ptr, idx)
    \\    if (k == 4) {
    \\      idx += 1
    \\    } else if (k == 7) {
    \\      idx = skip_balanced(kinds_ptr, idx, tok_count, 7, 8)
    \\    } else if (k == 9) {
    \\      idx = skip_balanced(kinds_ptr, idx, tok_count, 9, 10)
    \\    } else if (k == 1) {
    \\      kw = classify_top_kw(src_ptr, i64_at(starts_ptr, idx), i64_at(lens_ptr, idx))
    \\      if (kw == 3) {
    \\        idx += 1
    \\      } else if (kw == 4) {
    \\        idx = skip_to_newline(src_ptr, starts_ptr, lens_ptr, idx + 1, tok_count)
    \\      } else if (kw == 1) {
    \\        idx += 1
    \\        while (idx < tok_count and i64_at(kinds_ptr, idx) == 4) { idx += 1 }
    \\        if (idx < tok_count and i64_at(kinds_ptr, idx) == 1) {
    \\          t_start = i64_at(starts_ptr, idx)
    \\          t_len = i64_at(lens_ptr, idx)
    \\          idx += 1
    \\          cap = 1
    \\          while (idx < tok_count and i64_at(kinds_ptr, idx) != 7) {
    \\            if (i64_at(kinds_ptr, idx) == 11) {
    \\              idx += 1
    \\              while (idx < tok_count and i64_at(kinds_ptr, idx) == 4) { idx += 1 }
    \\              if (idx < tok_count and i64_at(kinds_ptr, idx) == 3) {
    \\                cap = parse_uint(src_ptr, i64_at(starts_ptr, idx), i64_at(lens_ptr, idx))
    \\                if (cap < 1) { cap = 1 }
    \\              }
    \\              while (idx < tok_count and i64_at(kinds_ptr, idx) != 12 and i64_at(kinds_ptr, idx) != 7) { idx += 1 }
    \\              if (idx < tok_count and i64_at(kinds_ptr, idx) == 12) { idx += 1 }
    \\            } else { idx += 1 }
    \\          }
    \\          if (idx < tok_count and i64_at(kinds_ptr, idx) == 7) {
    \\            c_first = col_count
    \\            idx += 1
    \\            depth = 1
    \\            while (idx < tok_count and depth > 0) {
    \\              k = i64_at(kinds_ptr, idx)
    \\              if (k == 4) { idx += 1 }
    \\              else if (k == 7) { depth += 1 idx += 1 }
    \\              else if (k == 8) { depth -= 1 idx += 1 }
    \\              else if (depth == 1 and k == 1) {
    \\                nxt = idx + 1
    \\                while (nxt < tok_count and i64_at(kinds_ptr, nxt) == 4) { nxt += 1 }
    \\                if (nxt < tok_count and i64_at(kinds_ptr, nxt) == 13) {
    \\                  c_start = i64_at(starts_ptr, idx)
    \\                  c_len = i64_at(lens_ptr, idx)
    \\                  idx = nxt + 1
    \\                  while (idx < tok_count and i64_at(kinds_ptr, idx) == 4) { idx += 1 }
    \\                  if (idx < tok_count and i64_at(kinds_ptr, idx) == 16 and byte_at(src_ptr, i64_at(starts_ptr, idx)) == 63) {
    \\                    idx += 1
    \\                    while (idx < tok_count and i64_at(kinds_ptr, idx) == 4) { idx += 1 }
    \\                  }
    \\                  arr_len = cap
    \\                  if (idx < tok_count and i64_at(kinds_ptr, idx) == 11) {
    \\                    idx += 1
    \\                    while (idx < tok_count and i64_at(kinds_ptr, idx) == 4) { idx += 1 }
    \\                    if (idx < tok_count and i64_at(kinds_ptr, idx) == 3) {
    \\                      arr_len = parse_uint(src_ptr, i64_at(starts_ptr, idx), i64_at(lens_ptr, idx))
    \\                      if (arr_len < 1) { arr_len = 1 }
    \\                    }
    \\                    while (idx < tok_count and i64_at(kinds_ptr, idx) != 12 and i64_at(kinds_ptr, idx) != 8) { idx += 1 }
    \\                    if (idx < tok_count and i64_at(kinds_ptr, idx) == 12) { idx += 1 }
    \\                    while (idx < tok_count and i64_at(kinds_ptr, idx) == 4) { idx += 1 }
    \\                  }
    \\                  tid = 2
    \\                  if (idx < tok_count and i64_at(kinds_ptr, idx) == 1) {
    \\                    tid = classify_type(src_ptr, i64_at(starts_ptr, idx), i64_at(lens_ptr, idx))
    \\                    idx += 1
    \\                  }
    \\                  if (col_count < 1024) {
    \\                    i64_set(col_ns, col_count, c_start)
    \\                    i64_set(col_nl, col_count, c_len)
    \\                    i64_set(col_tid, col_count, tid)
    \\                    i64_set(col_len, col_count, arr_len)
    \\                    col_count += 1
    \\                  }
    \\                  while (idx < tok_count and i64_at(kinds_ptr, idx) == 6) {
    \\                    idx += 1
    \\                    if (idx < tok_count and i64_at(kinds_ptr, idx) == 9) {
    \\                      idx = skip_balanced(kinds_ptr, idx, tok_count, 9, 10)
    \\                    }
    \\                  }
    \\                } else if (is_col_skip_kw(src_ptr, i64_at(starts_ptr, idx), i64_at(lens_ptr, idx)) == 1) {
    \\                  idx = skip_to_newline(src_ptr, starts_ptr, lens_ptr, idx + 1, tok_count)
    \\                } else { idx += 1 }
    \\              } else { idx += 1 }
    \\            }
    \\            if (tbl_count < 256) {
    \\              i64_set(tbl_ns, tbl_count, t_start)
    \\              i64_set(tbl_nl, tbl_count, t_len)
    \\              i64_set(tbl_cap, tbl_count, cap)
    \\              i64_set(tbl_cf, tbl_count, c_first)
    \\              i64_set(tbl_cc, tbl_count, col_count - c_first)
    \\              tbl_count += 1
    \\            }
    \\          }
    \\        }
    \\      } else if (kw == 2) {
    \\        idx += 1
    \\        while (idx < tok_count and i64_at(kinds_ptr, idx) == 4) { idx += 1 }
    \\        if (idx < tok_count and i64_at(kinds_ptr, idx) == 1) {
    \\          if (act_count < 256) {
    \\            i64_set(act_ns, act_count, i64_at(starts_ptr, idx))
    \\            i64_set(act_nl, act_count, i64_at(lens_ptr, idx))
    \\            act_count += 1
    \\          }
    \\          idx += 1
    \\        }
    \\        while (idx < tok_count and i64_at(kinds_ptr, idx) != 7) { idx += 1 }
    \\        if (idx < tok_count and i64_at(kinds_ptr, idx) == 7) {
    \\          idx = skip_balanced(kinds_ptr, idx, tok_count, 7, 8)
    \\        }
    \\      } else { idx += 1 }
    \\    } else { idx += 1 }
    \\  }
    \\
    \\  i64_set(counts, 0, tbl_count)
    \\  i64_set(counts, 1, col_count)
    \\  i64_set(counts, 2, act_count)
    \\  return tbl_count
    \\}
;

pub const SLAB_E2E_CORE_SOURCE = PASS12_SOURCE ++ "\n" ++ PASS3_SOURCE;
