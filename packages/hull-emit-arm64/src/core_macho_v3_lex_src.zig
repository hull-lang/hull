//! Pure Layer 1 Slab Core Lexer (full operators + bitwise + shifts + logical keywords),
//! Per-Function Register Symbol Table (`X19..X28`), Intrinsic/Operator Tables, and
//! Pass 1 Module Function Table Scanner (`scan_funcs`, detecting both `main` and
//! `compile_slab_v3_to_macho`) for M96 (`slab-arm64-macho-v3`).

pub const LEXER_AND_SYMTAB_V3_SOURCE =
    \\fn is_ident_start(c: i64) -> i64 {
    \\  if ((c >= 97 and c <= 122) or (c >= 65 and c <= 90) or c == 95) { return 1 }
    \\  return 0
    \\}
    \\
    \\fn is_ident_cont(c: i64) -> i64 {
    \\  if (is_ident_start(c) == 1 or (c >= 48 and c <= 57)) { return 1 }
    \\  return 0
    \\}
    \\
    \\fn is_digit_or_us(c: i64) -> i64 {
    \\  if ((c >= 48 and c <= 57) or c == 95) { return 1 }
    \\  return 0
    \\}
    \\
    \\fn lex_two_op(c: i64, sc: i64) -> i64 {
    \\  if (c == 61 and sc == 61) { return 24 }
    \\  if (c == 33 and sc == 61) { return 25 }
    \\  if (c == 60 and sc == 61) { return 27 }
    \\  if (c == 62 and sc == 61) { return 29 }
    \\  if (c == 60 and sc == 60) { return 39 }
    \\  if (c == 62 and sc == 62) { return 40 }
    \\  if (c == 45 and sc == 62) { return 30 }
    \\  if (c == 43 and sc == 61) { return 31 }
    \\  if (c == 45 and sc == 61) { return 32 }
    \\  return 0
    \\}
    \\
    \\fn lex_one_op(c: i64) -> i64 {
    \\  if (c == 123) { return 7 }
    \\  if (c == 125) { return 8 }
    \\  if (c == 40) { return 9 }
    \\  if (c == 41) { return 10 }
    \\  if (c == 58) { return 13 }
    \\  if (c == 59) { return 14 }
    \\  if (c == 44) { return 15 }
    \\  if (c == 61) { return 20 }
    \\  if (c == 43) { return 21 }
    \\  if (c == 45) { return 22 }
    \\  if (c == 42) { return 23 }
    \\  if (c == 60) { return 26 }
    \\  if (c == 62) { return 28 }
    \\  if (c == 47) { return 33 }
    \\  if (c == 37) { return 34 }
    \\  if (c == 38) { return 36 }
    \\  if (c == 124) { return 37 }
    \\  if (c == 94) { return 38 }
    \\  return 0
    \\}
    \\
    \\fn push_tok(st: i64, tk: i64, ts: i64, tl: i64) -> i64 {
    \\  let n: i64 = i64_at(st, 6)
    \\  if (tk != 0 and n < 16384) {
    \\    i64_set(i64_at(st, 3), n, tk)
    \\    i64_set(i64_at(st, 4), n, ts)
    \\    i64_set(i64_at(st, 5), n, tl)
    \\    i64_set(st, 6, n + 1)
    \\  }
    \\  return i64_at(st, 6)
    \\}
    \\
    \\fn lex_core(st: i64) -> i64 {
    \\  let src_ptr: i64 = i64_at(st, 0)
    \\  let src_len: i64 = i64_at(st, 1)
    \\  let mut i: i64 = 0
    \\  let mut c: i64 = 0
    \\  let mut ts: i64 = 0
    \\  let mut tk: i64 = 0
    \\  let mut sc: i64 = 0
    \\  while (i < src_len) {
    \\    c = byte_at(src_ptr, i)
    \\    ts = i
    \\    tk = 0
    \\    if (c == 32 or c == 10 or c == 9 or c == 13) { i += 1 }
    \\    else if (c == 47 and i + 1 < src_len and byte_at(src_ptr, i + 1) == 47) {
    \\      i += 2
    \\      while (i < src_len and byte_at(src_ptr, i) != 10) { i += 1 }
    \\    } else if (is_ident_start(c) == 1) {
    \\      i += 1
    \\      while (i < src_len and is_ident_cont(byte_at(src_ptr, i)) == 1) { i += 1 }
    \\      tk = 1
    \\    } else if (c >= 48 and c <= 57) {
    \\      i += 1
    \\      while (i < src_len and is_digit_or_us(byte_at(src_ptr, i)) == 1) { i += 1 }
    \\      tk = 2
    \\    } else {
    \\      sc = 0
    \\      if (i + 1 < src_len) { sc = byte_at(src_ptr, i + 1) }
    \\      tk = lex_two_op(c, sc)
    \\      if (tk != 0) {
    \\        i += 2
    \\      } else {
    \\        tk = lex_one_op(c)
    \\        i += 1
    \\      }
    \\    }
    \\    if (tk != 0) { push_tok(st, tk, ts, i - ts) }
    \\  }
    \\  return i64_at(st, 6)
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
    \\    if (c0 == 111 and c1 == 114) { return 9 }
    \\  } else if (l == 3) {
    \\    let c1: i64 = byte_at(src_ptr, s + 1)
    \\    let c2: i64 = byte_at(src_ptr, s + 2)
    \\    if (c0 == 108 and c1 == 101 and c2 == 116) { return 2 }
    \\    if (c0 == 109 and c1 == 117 and c2 == 116) { return 3 }
    \\    if (c0 == 112 and c1 == 117 and c2 == 98) { return 8 }
    \\    if (c0 == 97 and c1 == 110 and c2 == 100) { return 10 }
    \\    if (c0 == 110 and c1 == 111 and c2 == 116) { return 11 }
    \\  } else if (l == 4) {
    \\    if (c0 == 101 and byte_at(src_ptr, s + 1) == 108 and byte_at(src_ptr, s + 2) == 115 and byte_at(src_ptr, s + 3) == 101) { return 6 }
    \\    if (c0 == 116 and byte_at(src_ptr, s + 1) == 114 and byte_at(src_ptr, s + 2) == 117 and byte_at(src_ptr, s + 3) == 101) { return 12 }
    \\  } else if (l == 5) {
    \\    if (c0 == 119 and byte_at(src_ptr, s + 1) == 104 and byte_at(src_ptr, s + 2) == 105 and byte_at(src_ptr, s + 3) == 108 and byte_at(src_ptr, s + 4) == 101) { return 4 }
    \\    if (c0 == 102 and byte_at(src_ptr, s + 1) == 97 and byte_at(src_ptr, s + 2) == 108 and byte_at(src_ptr, s + 3) == 115 and byte_at(src_ptr, s + 4) == 101) { return 13 }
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
    \\  if (idx > 9) { idx = 9 }
    \\  i64_set(vs, idx, start)
    \\  i64_set(vl, idx, len)
    \\  if (vc < 10) { i64_set(st, 9, vc + 1) }
    \\  return 19 + idx
    \\}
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
    \\  if (cc < 2048) {
    \\    i64_set(i64_at(st, 19), cc, cp)
    \\    i64_set(i64_at(st, 20), cc, fi)
    \\    i64_set(st, 18, cc + 1)
    \\  }
    \\  return cc
    \\}
    \\
    \\fn is_cli_entry_name(p: i64, s: i64, l: i64) -> i64 {
    \\  if (l != 24) { return 0 }
    \\  if (byte_at(p, s) != 99 or byte_at(p, s + 1) != 111 or byte_at(p, s + 2) != 109 or byte_at(p, s + 3) != 112) { return 0 }
    \\  if (byte_at(p, s + 4) != 105 or byte_at(p, s + 5) != 108 or byte_at(p, s + 6) != 101 or byte_at(p, s + 7) != 95) { return 0 }
    \\  if (byte_at(p, s + 8) != 115 or byte_at(p, s + 9) != 108 or byte_at(p, s + 10) != 97 or byte_at(p, s + 11) != 98) { return 0 }
    \\  if (byte_at(p, s + 12) != 95 or byte_at(p, s + 13) != 118 or byte_at(p, s + 14) != 51 or byte_at(p, s + 15) != 95) { return 0 }
    \\  if (byte_at(p, s + 16) != 116 or byte_at(p, s + 17) != 111 or byte_at(p, s + 18) != 95 or byte_at(p, s + 19) != 109) { return 0 }
    \\  if (byte_at(p, s + 20) != 97 or byte_at(p, s + 21) != 99 or byte_at(p, s + 22) != 104 or byte_at(p, s + 23) != 111) { return 0 }
    \\  return 1
    \\}
    \\
    \\fn register_func(st: i64, ns: i64, nl: i64) -> i64 {
    \\  let fc: i64 = i64_at(st, 14)
    \\  let p: i64 = i64_at(st, 0)
    \\  if (fc < 128) {
    \\    i64_set(i64_at(st, 15), fc, ns)
    \\    i64_set(i64_at(st, 16), fc, nl)
    \\    i64_set(i64_at(st, 17), fc, 0)
    \\    if (nl == 4 and byte_at(p, ns) == 109 and byte_at(p, ns + 1) == 97 and byte_at(p, ns + 2) == 105 and byte_at(p, ns + 3) == 110) {
    \\      i64_set(st, 21, fc)
    \\    }
    \\    if (is_cli_entry_name(p, ns, nl) == 1) { i64_set(st, 22, fc) }
    \\    i64_set(st, 14, fc + 1)
    \\  }
    \\  return i64_at(st, 14)
    \\}
    \\
    \\fn scan_funcs(st: i64) -> i64 {
    \\  let p: i64 = i64_at(st, 0)
    \\  let tc: i64 = i64_at(st, 6)
    \\  let mut i: i64 = 0
    \\  let mut depth: i64 = 0
    \\  let mut k: i64 = 0
    \\  while (i < tc) {
    \\    k = tok_kind(st, i)
    \\    if (k == 7) { depth += 1 }
    \\    else if (k == 8) { depth -= 1 }
    \\    else if (depth == 0 and k == 1 and kw_id(p, i64_at(i64_at(st, 4), i), i64_at(i64_at(st, 5), i)) == 1 and i + 1 < tc) {
    \\      register_func(st, i64_at(i64_at(st, 4), i + 1), i64_at(i64_at(st, 5), i + 1))
    \\      i += 1
    \\    }
    \\    i += 1
    \\  }
    \\  return i64_at(st, 14)
    \\}
    \\
    \\fn mem_intrinsic_id(p: i64, s: i64, l: i64) -> i64 {
    \\  if (l == 6 and byte_at(p, s) == 105 and byte_at(p, s + 1) == 54 and byte_at(p, s + 2) == 52 and byte_at(p, s + 3) == 95 and byte_at(p, s + 4) == 97 and byte_at(p, s + 5) == 116) { return 3 }
    \\  if (l == 7) {
    \\    if (byte_at(p, s) == 98 and byte_at(p, s + 1) == 121 and byte_at(p, s + 2) == 116 and byte_at(p, s + 3) == 101 and byte_at(p, s + 4) == 95 and byte_at(p, s + 5) == 97 and byte_at(p, s + 6) == 116) { return 1 }
    \\    if (byte_at(p, s) == 105 and byte_at(p, s + 1) == 54 and byte_at(p, s + 2) == 52 and byte_at(p, s + 3) == 95 and byte_at(p, s + 4) == 115 and byte_at(p, s + 5) == 101 and byte_at(p, s + 6) == 116) { return 4 }
    \\  }
    \\  if (l == 8 and byte_at(p, s) == 98 and byte_at(p, s + 1) == 121 and byte_at(p, s + 2) == 116 and byte_at(p, s + 3) == 101 and byte_at(p, s + 4) == 95 and byte_at(p, s + 5) == 115 and byte_at(p, s + 6) == 101 and byte_at(p, s + 7) == 116) { return 2 }
    \\  return 0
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
    \\fn bin_prec(st: i64) -> i64 {
    \\  let k: i64 = peek(st)
    \\  if (k == 1) {
    \\    let kw: i64 = peek_kw(st)
    \\    if (kw == 9) { return 1 }
    \\    if (kw == 10) { return 2 }
    \\    return 0
    \\  }
    \\  if (k == 37) { return 3 }
    \\  if (k == 38) { return 4 }
    \\  if (k == 36) { return 5 }
    \\  if (k == 24 or k == 25) { return 6 }
    \\  if (k == 26 or k == 27 or k == 28 or k == 29) { return 7 }
    \\  if (k == 39 or k == 40) { return 8 }
    \\  if (k == 21 or k == 22) { return 9 }
    \\  if (k == 23 or k == 33 or k == 34) { return 10 }
    \\  return 0
    \\}
    \\
;
