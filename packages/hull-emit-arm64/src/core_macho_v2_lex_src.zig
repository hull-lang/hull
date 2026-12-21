//! Pure Layer 1 Slab Core Lexer, Keyword/Token Helpers, Per-Function Symbol Table,
//! and Pass 1 Module Function Table Scanner (`scan_funcs`) for M93 (`slab-arm64-macho-v2`).

pub const LEXER_AND_SYMTAB_V2_SOURCE =
    \\fn lex_core(st: i64) -> i64 {
    \\  let src_ptr: i64 = i64_at(st, 0)
    \\  let src_len: i64 = i64_at(st, 1)
    \\  let kinds_ptr: i64 = i64_at(st, 3)
    \\  let starts_ptr: i64 = i64_at(st, 4)
    \\  let lens_ptr: i64 = i64_at(st, 5)
    \\  let mut i: i64 = 0
    \\  let mut n: i64 = 0
    \\  let mut c: i64 = 0
    \\  let mut sc: i64 = 0
    \\  let mut scan: i64 = 0
    \\  let mut ts: i64 = 0
    \\  let mut tk: i64 = 0
    \\  while (i < src_len) {
    \\    c = byte_at(src_ptr, i)
    \\    ts = i
    \\    tk = 0
    \\    if (c == 32 or c == 10 or c == 9 or c == 13) { i += 1 }
    \\    else if (c == 47 and i + 1 < src_len and byte_at(src_ptr, i + 1) == 47) {
    \\      i += 2
    \\      while (i < src_len and byte_at(src_ptr, i) != 10) { i += 1 }
    \\    } else if ((c >= 97 and c <= 122) or (c >= 65 and c <= 90) or c == 95) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < src_len) {
    \\        sc = byte_at(src_ptr, i)
    \\        if ((sc >= 97 and sc <= 122) or sc == 95 or (sc >= 65 and sc <= 90) or (sc >= 48 and sc <= 57)) { i += 1 } else { scan = 0 }
    \\      }
    \\      tk = 1
    \\    } else if (c >= 48 and c <= 57) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < src_len) {
    \\        sc = byte_at(src_ptr, i)
    \\        if ((sc >= 48 and sc <= 57) or sc == 95) { i += 1 } else { scan = 0 }
    \\      }
    \\      tk = 2
    \\    } else if (c == 123) { i += 1 tk = 7 }
    \\    else if (c == 125) { i += 1 tk = 8 }
    \\    else if (c == 40) { i += 1 tk = 9 }
    \\    else if (c == 41) { i += 1 tk = 10 }
    \\    else if (c == 58) { i += 1 tk = 13 }
    \\    else if (c == 59) { i += 1 tk = 14 }
    \\    else if (c == 44) { i += 1 tk = 15 }
    \\    else if (c == 37) { i += 1 tk = 34 }
    \\    else {
    \\      sc = 0
    \\      if (i + 1 < src_len) { sc = byte_at(src_ptr, i + 1) }
    \\      if (c == 61 and sc == 61) { i += 2 tk = 24 }
    \\      else if (c == 33 and sc == 61) { i += 2 tk = 25 }
    \\      else if (c == 60 and sc == 61) { i += 2 tk = 27 }
    \\      else if (c == 62 and sc == 61) { i += 2 tk = 29 }
    \\      else if (c == 45 and sc == 62) { i += 2 tk = 30 }
    \\      else if (c == 43 and sc == 61) { i += 2 tk = 31 }
    \\      else if (c == 45 and sc == 61) { i += 2 tk = 32 }
    \\      else if (c == 61) { i += 1 tk = 20 }
    \\      else if (c == 43) { i += 1 tk = 21 }
    \\      else if (c == 45) { i += 1 tk = 22 }
    \\      else if (c == 42) { i += 1 tk = 23 }
    \\      else if (c == 60) { i += 1 tk = 26 }
    \\      else if (c == 62) { i += 1 tk = 28 }
    \\      else if (c == 47) { i += 1 tk = 33 }
    \\      else { i += 1 }
    \\    }
    \\    if (tk != 0 and n < 4096) {
    \\      i64_set(kinds_ptr, n, tk)
    \\      i64_set(starts_ptr, n, ts)
    \\      i64_set(lens_ptr, n, i - ts)
    \\      n += 1
    \\    }
    \\  }
    \\  i64_set(st, 6, n)
    \\  return n
    \\}
    \\
    \\fn tok_kind(st: i64, idx: i64) -> i64 {
    \\  if (idx >= i64_at(st, 6)) { return 0 }
    \\  return i64_at(i64_at(st, 3), idx)
    \\}
    \\
    \\fn peek(st: i64) -> i64 { return tok_kind(st, i64_at(st, 7)) }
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
    \\fn kw_id(src_ptr: i64, s: i64, l: i64) -> i64 {
    \\  let c0: i64 = byte_at(src_ptr, s)
    \\  if (l == 2) {
    \\    let c1: i64 = byte_at(src_ptr, s + 1)
    \\    if (c0 == 102 and c1 == 110) { return 1 }
    \\    if (c0 == 105 and c1 == 102) { return 5 }
    \\  } else if (l == 3) {
    \\    let c1: i64 = byte_at(src_ptr, s + 1)
    \\    let c2: i64 = byte_at(src_ptr, s + 2)
    \\    if (c0 == 108 and c1 == 101 and c2 == 116) { return 2 }
    \\    if (c0 == 109 and c1 == 117 and c2 == 116) { return 3 }
    \\    if (c0 == 112 and c1 == 117 and c2 == 98) { return 8 }
    \\  } else if (l == 4) {
    \\    if (c0 == 101 and byte_at(src_ptr, s + 1) == 108 and byte_at(src_ptr, s + 2) == 115 and byte_at(src_ptr, s + 3) == 101) { return 6 }
    \\  } else if (l == 5) {
    \\    if (c0 == 119 and byte_at(src_ptr, s + 1) == 104 and byte_at(src_ptr, s + 2) == 105 and byte_at(src_ptr, s + 3) == 108 and byte_at(src_ptr, s + 4) == 101) { return 4 }
    \\  } else if (l == 6) {
    \\    if (c0 == 114 and byte_at(src_ptr, s + 1) == 101 and byte_at(src_ptr, s + 2) == 116 and byte_at(src_ptr, s + 3) == 117 and byte_at(src_ptr, s + 4) == 114 and byte_at(src_ptr, s + 5) == 110) { return 7 }
    \\  }
    \\  return 0
    \\}
    \\
    \\fn peek_kw(st: i64) -> i64 {
    \\  let pos: i64 = i64_at(st, 7)
    \\  if (tok_kind(st, pos) != 1) { return 0 }
    \\  return kw_id(i64_at(st, 0), i64_at(i64_at(st, 4), pos), i64_at(i64_at(st, 5), pos))
    \\}
    \\
    \\fn str_eq(src_ptr: i64, s1: i64, l1: i64, s2: i64, l2: i64) -> i64 {
    \\  if (l1 != l2) { return 0 }
    \\  let mut i: i64 = 0
    \\  while (i < l1) {
    \\    if (byte_at(src_ptr, s1 + i) != byte_at(src_ptr, s2 + i)) { return 0 }
    \\    i += 1
    \\  }
    \\  return 1
    \\}
    \\
    \\fn get_or_add_var(st: i64, start: i64, len: i64) -> i64 {
    \\  let src_ptr: i64 = i64_at(st, 0)
    \\  let vc: i64 = i64_at(st, 9)
    \\  let vs: i64 = i64_at(st, 10)
    \\  let vl: i64 = i64_at(st, 11)
    \\  let mut i: i64 = 0
    \\  while (i < vc) {
    \\    if (str_eq(src_ptr, i64_at(vs, i), i64_at(vl, i), start, len) == 1) { return 19 + i }
    \\    i += 1
    \\  }
    \\  let mut idx: i64 = vc
    \\  if (idx > 8) { idx = 8 }
    \\  i64_set(vs, idx, start)
    \\  i64_set(vl, idx, len)
    \\  if (vc < 9) { i64_set(st, 9, vc + 1) }
    \\  return 19 + idx
    \\}
    \\
    \\// --- Pass 1: Module Function Table & Call-Site Fixup Recorder ---
    \\
    \\fn find_func(st: i64, start: i64, len: i64) -> i64 {
    \\  let src_ptr: i64 = i64_at(st, 0)
    \\  let fc: i64 = i64_at(st, 14)
    \\  let fs: i64 = i64_at(st, 15)
    \\  let fl: i64 = i64_at(st, 16)
    \\  let mut i: i64 = 0
    \\  while (i < fc) {
    \\    if (str_eq(src_ptr, i64_at(fs, i), i64_at(fl, i), start, len) == 1) { return i }
    \\    i += 1
    \\  }
    \\  return 0
    \\}
    \\
    \\fn record_call_fixup(st: i64, cp: i64, fi: i64) -> i64 {
    \\  let cc: i64 = i64_at(st, 18)
    \\  if (cc < 256) {
    \\    i64_set(i64_at(st, 19), cc, cp)
    \\    i64_set(i64_at(st, 20), cc, fi)
    \\    i64_set(st, 18, cc + 1)
    \\  }
    \\  return cc
    \\}
    \\
    \\fn scan_funcs(st: i64) -> i64 {
    \\  let src_ptr: i64 = i64_at(st, 0)
    \\  let starts_ptr: i64 = i64_at(st, 4)
    \\  let lens_ptr: i64 = i64_at(st, 5)
    \\  let tc: i64 = i64_at(st, 6)
    \\  let fs: i64 = i64_at(st, 15)
    \\  let fl: i64 = i64_at(st, 16)
    \\  let fcp: i64 = i64_at(st, 17)
    \\  let mut i: i64 = 0
    \\  let mut depth: i64 = 0
    \\  let mut fc: i64 = 0
    \\  let mut k: i64 = 0
    \\  let mut ns: i64 = 0
    \\  let mut nl: i64 = 0
    \\  while (i < tc) {
    \\    k = tok_kind(st, i)
    \\    if (k == 7) { depth += 1 }
    \\    else if (k == 8) { depth -= 1 }
    \\    else if (depth == 0 and k == 1 and kw_id(src_ptr, i64_at(starts_ptr, i), i64_at(lens_ptr, i)) == 1 and i + 1 < tc) {
    \\      ns = i64_at(starts_ptr, i + 1)
    \\      nl = i64_at(lens_ptr, i + 1)
    \\      if (fc < 64) {
    \\        i64_set(fs, fc, ns)
    \\        i64_set(fl, fc, nl)
    \\        i64_set(fcp, fc, 0)
    \\        if (nl == 4 and byte_at(src_ptr, ns) == 109 and byte_at(src_ptr, ns + 1) == 97 and byte_at(src_ptr, ns + 2) == 105 and byte_at(src_ptr, ns + 3) == 110) {
    \\          i64_set(st, 21, fc)
    \\        }
    \\        fc += 1
    \\      }
    \\      i += 1
    \\    }
    \\    i += 1
    \\  }
    \\  i64_set(st, 14, fc)
    \\  return fc
    \\}
    \\
    \\fn cmp_op_to_cond(k: i64) -> i64 {
    \\  if (k == 24) { return 0 }
    \\  if (k == 25) { return 1 }
    \\  if (k == 26) { return 11 }
    \\  if (k == 27) { return 13 }
    \\  if (k == 28) { return 12 }
    \\  if (k == 29) { return 10 }
    \\  return -1
    \\}
    \\
;
