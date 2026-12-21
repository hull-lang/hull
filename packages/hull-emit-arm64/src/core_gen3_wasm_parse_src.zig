//! Pure Layer 1 Slab Core Pass 1 (Lexer) + Pass 2 (Table/Column/Action Extractor)
//! shared by M104 (`wasm_from_gen3`) and M108 (`js_from_gen3`), decomposed so every
//! function uses `<= 4` parameters and `<= 8` total locals (`params + unique locals`),
//! compiling cleanly under unmodified bare-metal `gen3` (`SHA-256 = 2449e287...`, 0 `.dylib`).
//! Optional name-token index arrays `st[17]` (`tbl_ntok`), `st[18]` (`col_ntok`), and
//! `st[19]` (`act_ntok`) are populated whenever non-zero.

/// Pass 1 + Pass 2 Slab Core source operating over `st[0..16]` in `gen3`'s 1 MiB slab.
pub const PASS12_GEN3_SOURCE =
    \\// --- Pass 1: Slab Lexer into SoA Token Arrays (each fn <= 7 locals) ---
    \\fn is_ident_start(c: i64) -> i64 {
    \\  if ((c >= 97 and c <= 122) or (c >= 65 and c <= 90) or c == 95) { return 1 }
    \\  return 0
    \\}
    \\fn is_ident_cont(c: i64) -> i64 {
    \\  if (is_ident_start(c) == 1 or (c >= 48 and c <= 57)) { return 1 }
    \\  return 0
    \\}
    \\fn is_digit_us(c: i64) -> i64 {
    \\  if ((c >= 48 and c <= 57) or c == 95) { return 1 }
    \\  return 0
    \\}
    \\fn is_alpha(c: i64) -> i64 {
    \\  if ((c >= 97 and c <= 122) or (c >= 65 and c <= 90)) { return 1 }
    \\  return 0
    \\}
    \\fn is_hex(c: i64) -> i64 {
    \\  if ((c >= 48 and c <= 57) or (c >= 97 and c <= 102) or (c >= 65 and c <= 70)) { return 1 }
    \\  return 0
    \\}
    \\fn is_two_op(c: i64, sc: i64) -> i64 {
    \\  if (c == 46 and sc == 46) { return 1 }
    \\  if (c == 45 and (sc == 62 or sc == 61)) { return 1 }
    \\  if (c == 61 and (sc == 61 or sc == 62)) { return 1 }
    \\  if (sc == 61 and (c == 33 or c == 60 or c == 62 or c == 43 or c == 94)) { return 1 }
    \\  return 0
    \\}
    \\fn punct_kind(c: i64) -> i64 {
    \\  if (c == 123) { return 7 }
    \\  if (c == 125) { return 8 }
    \\  if (c == 40) { return 9 }
    \\  if (c == 41) { return 10 }
    \\  if (c == 91) { return 11 }
    \\  if (c == 93) { return 12 }
    \\  if (c == 58) { return 13 }
    \\  if (c == 59) { return 14 }
    \\  if (c == 44) { return 15 }
    \\  return 0
    \\}
    \\fn skip_ident(p: i64, n: i64, start: i64) -> i64 {
    \\  let mut i: i64 = start + 1
    \\  while (i < n and is_ident_cont(byte_at(p, i)) == 1) { i += 1 }
    \\  return i
    \\}
    \\fn skip_str(p: i64, n: i64, start: i64) -> i64 {
    \\  let mut i: i64 = start + 1
    \\  let mut sc: i64 = 0
    \\  while (i < n) {
    \\    sc = byte_at(p, i)
    \\    if (sc == 34) { return i + 1 }
    \\    if (sc == 92 and i + 1 < n) { i += 2 }
    \\    else if (sc == 10) { return i }
    \\    else { i += 1 }
    \\  }
    \\  return i
    \\}
    \\fn skip_num(p: i64, n: i64, start: i64) -> i64 {
    \\  let mut i: i64 = start + 1
    \\  while (i < n and is_digit_us(byte_at(p, i)) == 1) { i += 1 }
    \\  if (i + 1 < n and byte_at(p, i) == 46) {
    \\    let sc: i64 = byte_at(p, i + 1)
    \\    if (sc >= 48 and sc <= 57) {
    \\      i += 2
    \\      while (i < n and is_digit_us(byte_at(p, i)) == 1) { i += 1 }
    \\    }
    \\  }
    \\  while (i < n and is_alpha(byte_at(p, i)) == 1) { i += 1 }
    \\  return i
    \\}
    \\fn skip_hex(p: i64, n: i64, start: i64) -> i64 {
    \\  let mut i: i64 = start + 1
    \\  while (i < n and is_hex(byte_at(p, i)) == 1) { i += 1 }
    \\  return i
    \\}
    \\fn skip_comment(p: i64, n: i64, start: i64) -> i64 {
    \\  let mut i: i64 = start + 2
    \\  while (i < n and byte_at(p, i) != 10) { i += 1 }
    \\  return i
    \\}
    \\fn push_tok(st: i64, tk: i64, ts: i64, tl: i64) -> i64 {
    \\  let n: i64 = i64_at(st, 6)
    \\  if (n < 32768) {
    \\    i64_set(i64_at(st, 3), n, tk)
    \\    i64_set(i64_at(st, 4), n, ts)
    \\    i64_set(i64_at(st, 5), n, tl)
    \\    i64_set(st, 6, n + 1)
    \\  }
    \\  return i64_at(st, 6)
    \\}
    \\fn lex_all(st: i64) -> i64 {
    \\  let p: i64 = i64_at(st, 0)
    \\  let n: i64 = i64_at(st, 1)
    \\  let mut i: i64 = 0
    \\  let mut c: i64 = 0
    \\  let mut ts: i64 = 0
    \\  let mut tk: i64 = 0
    \\  while (i < n) {
    \\    c = byte_at(p, i)
    \\    ts = i
    \\    tk = 0
    \\    if (c == 32 or c == 10 or c == 9 or c == 13) { i += 1 }
    \\    else if (is_ident_start(c) == 1) { i = skip_ident(p, n, i) tk = 1 }
    \\    else if (c == 34) { i = skip_str(p, n, i) tk = 2 }
    \\    else if (c >= 48 and c <= 57) { i = skip_num(p, n, i) tk = 3 }
    \\    else if (c == 47 and i + 1 < n and byte_at(p, i + 1) == 47) { i = skip_comment(p, n, i) tk = 4 }
    \\    else if (c == 35) { i = skip_hex(p, n, i) tk = 5 }
    \\    else if (c == 64) { i = skip_ident(p, n, i) tk = 6 }
    \\    else {
    \\      tk = punct_kind(c)
    \\      if (tk != 0) { i += 1 }
    \\      else {
    \\        if (i + 1 < n and is_two_op(c, byte_at(p, i + 1)) == 1) { i += 2 } else { i += 1 }
    \\        tk = 16
    \\      }
    \\    }
    \\    if (tk != 0) { push_tok(st, tk, ts, i - ts) }
    \\  }
    \\  return i64_at(st, 6)
    \\}
    \\// --- Pass 2: Extract Slab Tables, Columns & Actions (each fn <= 8 locals) ---
    \\fn parse_uint(p: i64, start: i64, len: i64) -> i64 {
    \\  let mut i: i64 = 0
    \\  let mut acc: i64 = 0
    \\  let mut c: i64 = 0
    \\  while (i < len) {
    \\    c = byte_at(p, start + i)
    \\    if (c >= 48 and c <= 57) { acc = acc * 10 + (c - 48) }
    \\    i += 1
    \\  }
    \\  return acc
    \\}
    \\fn classify_top_kw(p: i64, s: i64, l: i64) -> i64 {
    \\  let c0: i64 = byte_at(p, s)
    \\  if (l == 4 and c0 == 104 and byte_at(p, s + 1) == 117 and byte_at(p, s + 2) == 108 and byte_at(p, s + 3) == 108) { return 1 }
    \\  if (l == 6 and c0 == 97 and byte_at(p, s + 1) == 99 and byte_at(p, s + 2) == 116 and byte_at(p, s + 3) == 105 and byte_at(p, s + 4) == 111 and byte_at(p, s + 5) == 110) { return 2 }
    \\  if (l == 3 and c0 == 112 and byte_at(p, s + 1) == 117 and byte_at(p, s + 2) == 98) { return 3 }
    \\  if (l == 3 and c0 == 117 and byte_at(p, s + 1) == 115 and byte_at(p, s + 2) == 101) { return 4 }
    \\  return 0
    \\}
    \\fn is_col_skip_kw(p: i64, s: i64, l: i64) -> i64 {
    \\  let c0: i64 = byte_at(p, s)
    \\  if (l == 5 and c0 == 105 and byte_at(p, s + 1) == 110 and byte_at(p, s + 2) == 100 and byte_at(p, s + 3) == 101 and byte_at(p, s + 4) == 120) { return 1 }
    \\  if (l == 7 and c0 == 100 and byte_at(p, s + 1) == 101 and byte_at(p, s + 2) == 114 and byte_at(p, s + 3) == 105 and byte_at(p, s + 4) == 118 and byte_at(p, s + 5) == 101 and byte_at(p, s + 6) == 100) { return 1 }
    \\  return 0
    \\}
    \\fn classify_type(p: i64, s: i64, l: i64) -> i64 {
    \\  let c0: i64 = byte_at(p, s)
    \\  if (l == 3) {
    \\    let c1: i64 = byte_at(p, s + 1)
    \\    let c2: i64 = byte_at(p, s + 2)
    \\    if (c0 == 105 and c1 == 51 and c2 == 50) { return 1 }
    \\    if (c0 == 117 and c1 == 51 and c2 == 50) { return 2 }
    \\    if (c0 == 102 and c1 == 51 and c2 == 50) { return 3 }
    \\    if (c0 == 102 and c1 == 54 and c2 == 52) { return 4 }
    \\    if (c0 == 105 and c1 == 49 and c2 == 54) { return 7 }
    \\    if (c0 == 117 and c1 == 49 and c2 == 54) { return 8 }
    \\    if (c0 == 105 and c1 == 54 and c2 == 52) { return 9 }
    \\    if (c0 == 117 and c1 == 54 and c2 == 52) { return 10 }
    \\  } else if (l == 2) {
    \\    let c1: i64 = byte_at(p, s + 1)
    \\    if (c0 == 117 and c1 == 56) { return 5 }
    \\    if (c0 == 105 and c1 == 56) { return 6 }
    \\  } else if (l == 4 and c0 == 98 and byte_at(p, s + 1) == 111 and byte_at(p, s + 2) == 111 and byte_at(p, s + 3) == 108) {
    \\    return 5
    \\  }
    \\  return 2
    \\}
    \\fn tk_at(st: i64, idx: i64) -> i64 {
    \\  if (idx >= i64_at(st, 6)) { return 0 }
    \\  return i64_at(i64_at(st, 3), idx)
    \\}
    \\fn skip_comments(st: i64, idx: i64) -> i64 {
    \\  let mut i: i64 = idx
    \\  while (tk_at(st, i) == 4) { i += 1 }
    \\  return i
    \\}
    \\fn skip_balanced(st: i64, idx: i64, open_k: i64, close_k: i64) -> i64 {
    \\  let mut i: i64 = idx + 1
    \\  let mut depth: i64 = 1
    \\  let mut k: i64 = 0
    \\  while (i < i64_at(st, 6) and depth > 0) {
    \\    k = i64_at(i64_at(st, 3), i)
    \\    if (k == open_k) { depth += 1 }
    \\    else if (k == close_k) { depth -= 1 }
    \\    i += 1
    \\  }
    \\  return i
    \\}
    \\fn skip_to_newline(st: i64, idx: i64) -> i64 {
    \\  let src: i64 = i64_at(st, 0)
    \\  let mut i: i64 = idx
    \\  let mut scan: i64 = 1
    \\  let mut p: i64 = 0
    \\  let mut cs: i64 = 0
    \\  while (scan == 1 and i < i64_at(st, 6)) {
    \\    p = i64_at(i64_at(st, 4), i - 1) + i64_at(i64_at(st, 5), i - 1)
    \\    cs = i64_at(i64_at(st, 4), i)
    \\    if (byte_at(src, cs) == 125) { scan = 0 }
    \\    else {
    \\      while (p < cs and scan == 1) {
    \\        if (byte_at(src, p) == 10) { scan = 0 }
    \\        p += 1
    \\      }
    \\      if (scan == 1) { i += 1 }
    \\    }
    \\  }
    \\  return i
    \\}
    \\fn parse_col(st: i64, start_idx: i64, cap: i64) -> i64 {
    \\  let src: i64 = i64_at(st, 0)
    \\  let mut i: i64 = skip_comments(st, start_idx)
    \\  if (tk_at(st, i) == 16 and byte_at(src, i64_at(i64_at(st, 4), i)) == 63) {
    \\    i = skip_comments(st, i + 1)
    \\  }
    \\  let mut arr_len: i64 = cap
    \\  if (tk_at(st, i) == 11) {
    \\    i = skip_comments(st, i + 1)
    \\    if (tk_at(st, i) == 3) {
    \\      arr_len = parse_uint(src, i64_at(i64_at(st, 4), i), i64_at(i64_at(st, 5), i))
    \\      if (arr_len < 1) { arr_len = 1 }
    \\    }
    \\    while (tk_at(st, i) != 0 and tk_at(st, i) != 12 and tk_at(st, i) != 8) { i += 1 }
    \\    if (tk_at(st, i) == 12) { i += 1 }
    \\    i = skip_comments(st, i)
    \\  }
    \\  let mut tid: i64 = 2
    \\  if (tk_at(st, i) == 1) {
    \\    tid = classify_type(src, i64_at(i64_at(st, 4), i), i64_at(i64_at(st, 5), i))
    \\    i += 1
    \\  }
    \\  let cc: i64 = i64_at(st, 8)
    \\  if (cc < 1024) {
    \\    i64_set(i64_at(st, 15), cc, tid)
    \\    i64_set(i64_at(st, 16), cc, arr_len)
    \\    i64_set(st, 8, cc + 1)
    \\  }
    \\  while (tk_at(st, i) == 6) {
    \\    i += 1
    \\    if (tk_at(st, i) == 9) { i = skip_balanced(st, i, 9, 10) }
    \\  }
    \\  return i
    \\}
    \\fn parse_table_body(st: i64, start_idx: i64, cap: i64) -> i64 {
    \\  let c_first: i64 = i64_at(st, 8)
    \\  let mut i: i64 = start_idx + 1
    \\  let mut depth: i64 = 1
    \\  let mut k: i64 = 0
    \\  let mut nxt: i64 = 0
    \\  while (i < i64_at(st, 6) and depth > 0) {
    \\    k = i64_at(i64_at(st, 3), i)
    \\    if (k == 4) { i += 1 }
    \\    else if (k == 7) { depth += 1 i += 1 }
    \\    else if (k == 8) { depth -= 1 i += 1 }
    \\    else if (depth == 1 and k == 1) {
    \\      nxt = skip_comments(st, i + 1)
    \\      if (tk_at(st, nxt) == 13) {
    \\        if (i64_at(st, 18) != 0 and i64_at(st, 8) < 1024) { i64_set(i64_at(st, 18), i64_at(st, 8), i) }
    \\        i = parse_col(st, nxt + 1, cap)
    \\      }
    \\      else if (is_col_skip_kw(i64_at(st, 0), i64_at(i64_at(st, 4), i), i64_at(i64_at(st, 5), i)) == 1) {
    \\        i = skip_to_newline(st, i + 1)
    \\      } else { i += 1 }
    \\    } else { i += 1 }
    \\  }
    \\  nxt = i64_at(st, 7)
    \\  if (nxt < 256) {
    \\    i64_set(i64_at(st, 11), nxt, cap)
    \\    i64_set(i64_at(st, 12), nxt, c_first)
    \\    i64_set(i64_at(st, 13), nxt, i64_at(st, 8) - c_first)
    \\    i64_set(st, 7, nxt + 1)
    \\  }
    \\  return i
    \\}
    \\fn parse_table(st: i64, start_idx: i64) -> i64 {
    \\  let mut i: i64 = skip_comments(st, start_idx)
    \\  if (tk_at(st, i) != 1) { return i }
    \\  let nt: i64 = i
    \\  i += 1
    \\  let mut cap: i64 = 1
    \\  while (tk_at(st, i) != 0 and tk_at(st, i) != 7) {
    \\    if (tk_at(st, i) == 11) {
    \\      i = skip_comments(st, i + 1)
    \\      if (tk_at(st, i) == 3) {
    \\        cap = parse_uint(i64_at(st, 0), i64_at(i64_at(st, 4), i), i64_at(i64_at(st, 5), i))
    \\        if (cap < 1) { cap = 1 }
    \\      }
    \\      while (tk_at(st, i) != 0 and tk_at(st, i) != 12 and tk_at(st, i) != 7) { i += 1 }
    \\      if (tk_at(st, i) == 12) { i += 1 }
    \\    } else { i += 1 }
    \\  }
    \\  if (tk_at(st, i) == 7) {
    \\    if (i64_at(st, 17) != 0 and i64_at(st, 7) < 256) { i64_set(i64_at(st, 17), i64_at(st, 7), nt) }
    \\    return parse_table_body(st, i, cap)
    \\  }
    \\  return i
    \\}
    \\fn parse_action(st: i64, start_idx: i64) -> i64 {
    \\  let mut i: i64 = skip_comments(st, start_idx)
    \\  if (tk_at(st, i) == 1) {
    \\    let ac: i64 = i64_at(st, 9)
    \\    if (ac < 256) {
    \\      if (i64_at(st, 19) != 0) { i64_set(i64_at(st, 19), ac, i) }
    \\      i64_set(st, 9, ac + 1)
    \\    }
    \\    i += 1
    \\  }
    \\  while (tk_at(st, i) != 0 and tk_at(st, i) != 7) { i += 1 }
    \\  if (tk_at(st, i) == 7) { return skip_balanced(st, i, 7, 8) }
    \\  return i
    \\}
    \\fn extract_all(st: i64) -> i64 {
    \\  let tc: i64 = i64_at(st, 6)
    \\  let mut i: i64 = 0
    \\  let mut k: i64 = 0
    \\  let mut kw: i64 = 0
    \\  while (i < tc) {
    \\    k = i64_at(i64_at(st, 3), i)
    \\    if (k == 4) { i += 1 }
    \\    else if (k == 7) { i = skip_balanced(st, i, 7, 8) }
    \\    else if (k == 9) { i = skip_balanced(st, i, 9, 10) }
    \\    else if (k == 1) {
    \\      kw = classify_top_kw(i64_at(st, 0), i64_at(i64_at(st, 4), i), i64_at(i64_at(st, 5), i))
    \\      if (kw == 3) { i += 1 }
    \\      else if (kw == 4) { i = skip_to_newline(st, i + 1) }
    \\      else if (kw == 1) { i = parse_table(st, i + 1) }
    \\      else if (kw == 2) { i = parse_action(st, i + 1) }
    \\      else { i += 1 }
    \\    } else { i += 1 }
    \\  }
    \\  return i64_at(st, 7)
    \\}
;
