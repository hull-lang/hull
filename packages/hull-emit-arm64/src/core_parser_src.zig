//! Pure Layer 1 Slab Core source for the M59 Multi-Pass Native ARM64 Slab SoA
//! Lexer + Top-Level Declaration Parser (`parse_slab_file` -> `lex_into_soa` ->
//! `parse_decl_stats` -> `classify_decl_kw`).
//!
//! Exercises 1-instruction `byte_at` (`LDRB`), `i64_set` (`STR Xt, [Xn, Xm, LSL #3]`),
//! and `i64_at` (`LDR Xt, [Xn, Xm, LSL #3]`) across 3 parallel `i64` SoA token arrays
//! (`kinds[]`, `starts[]`, `lens[]`) in a `SYS_mmap` slab.

/// Two-pass Slab SoA Lexer + Top-Level Declaration Parser in pure Slab Core:
/// - Pass 1 (`lex_into_soa`): lexes source into 3 parallel `i64` SoA arrays (`kinds`, `starts`, `lens`)
///   using `byte_at` (`LDRB`) and `i64_set` (`STR Xt, [Xn, Xm, LSL #3]`).
///   Token kinds: 1=ident, 2=string, 3=number, 4=comment, 5=hex_color, 6=at,
///   7=lbrace, 8=rbrace, 9=lparen, 10=rparen, 11=lbracket, 12=rbracket,
///   13=colon, 14=semi, 15=comma, 16=op.
/// - Pass 2 (`parse_decl_stats` + `classify_decl_kw`): walks the SoA token stream with `i64_at`
///   (`LDR Xt, [Xn, Xm, LSL #3]`), tracks balanced `{`/`}` depth, counts exact top-level Slab
///   declarations (`slab`, `view`, `action`, `style`, `theme`, `machine`, `route`, `use`, `fn`,
///   and other block decls `budget`/`test`/`bench`/`fuzz`/`enum`/`hitch`/`spec`/`wire`/`query`/`stream`),
///   and returns a deterministic bit-packed 63-bit summary.
pub const SLAB_PARSER_CORE_SOURCE =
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
    \\        } else {
    \\          scan = 0
    \\        }
    \\      }
    \\      tok_kind = 1
    \\    } else if (c == 34) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < src_len) {
    \\        sc = byte_at(src_ptr, i)
    \\        if (sc == 34) {
    \\          i += 1
    \\          scan = 0
    \\        } else if (sc == 92 and i + 1 < src_len) {
    \\          i += 2
    \\        } else if (sc == 10) {
    \\          scan = 0
    \\        } else {
    \\          i += 1
    \\        }
    \\      }
    \\      tok_kind = 2
    \\    } else if (c >= 48 and c <= 57) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < src_len) {
    \\        sc = byte_at(src_ptr, i)
    \\        if ((sc >= 48 and sc <= 57) or sc == 95) {
    \\          i += 1
    \\        } else {
    \\          scan = 0
    \\        }
    \\      }
    \\      if (i + 1 < src_len and byte_at(src_ptr, i) == 46) {
    \\        sc = byte_at(src_ptr, i + 1)
    \\        if (sc >= 48 and sc <= 57) {
    \\          i += 2
    \\          scan = 1
    \\          while (scan == 1 and i < src_len) {
    \\            sc = byte_at(src_ptr, i)
    \\            if ((sc >= 48 and sc <= 57) or sc == 95) {
    \\              i += 1
    \\            } else {
    \\              scan = 0
    \\            }
    \\          }
    \\        }
    \\      }
    \\      scan = 1
    \\      while (scan == 1 and i < src_len) {
    \\        sc = byte_at(src_ptr, i)
    \\        if ((sc >= 97 and sc <= 122) or (sc >= 65 and sc <= 90)) {
    \\          i += 1
    \\        } else {
    \\          scan = 0
    \\        }
    \\      }
    \\      tok_kind = 3
    \\    } else if (c == 47 and i + 1 < src_len and byte_at(src_ptr, i + 1) == 47) {
    \\      i += 2
    \\      while (i < src_len and byte_at(src_ptr, i) != 10) {
    \\        i += 1
    \\      }
    \\      tok_kind = 4
    \\    } else if (c == 35) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < src_len) {
    \\        sc = byte_at(src_ptr, i)
    \\        if ((sc >= 48 and sc <= 57) or (sc >= 97 and sc <= 102) or (sc >= 65 and sc <= 70)) {
    \\          i += 1
    \\        } else {
    \\          scan = 0
    \\        }
    \\      }
    \\      tok_kind = 5
    \\    } else if (c == 64) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < src_len) {
    \\        sc = byte_at(src_ptr, i)
    \\        if ((sc >= 97 and sc <= 122) or sc == 95 or (sc >= 65 and sc <= 90) or (sc >= 48 and sc <= 57)) {
    \\          i += 1
    \\        } else {
    \\          scan = 0
    \\        }
    \\      }
    \\      tok_kind = 6
    \\    } else if (c == 123) {
    \\      i += 1
    \\      tok_kind = 7
    \\    } else if (c == 125) {
    \\      i += 1
    \\      tok_kind = 8
    \\    } else if (c == 40) {
    \\      i += 1
    \\      tok_kind = 9
    \\    } else if (c == 41) {
    \\      i += 1
    \\      tok_kind = 10
    \\    } else if (c == 91) {
    \\      i += 1
    \\      tok_kind = 11
    \\    } else if (c == 93) {
    \\      i += 1
    \\      tok_kind = 12
    \\    } else if (c == 58) {
    \\      i += 1
    \\      tok_kind = 13
    \\    } else if (c == 59) {
    \\      i += 1
    \\      tok_kind = 14
    \\    } else if (c == 44) {
    \\      i += 1
    \\      tok_kind = 15
    \\    } else {
    \\      if (i + 1 < src_len) {
    \\        sc = byte_at(src_ptr, i + 1)
    \\        if ((c == 46 and sc == 46) or (c == 45 and (sc == 62 or sc == 61)) or (c == 61 and (sc == 61 or sc == 62)) or (sc == 61 and (c == 33 or c == 60 or c == 62 or c == 43 or c == 94))) {
    \\          i += 2
    \\        } else {
    \\          i += 1
    \\        }
    \\      } else {
    \\        i += 1
    \\      }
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
    \\
    \\  return tok_count
    \\}
    \\
    \\fn classify_decl_kw(src_ptr: i64, start: i64, len: i64) -> i64 {
    \\  let c0: i64 = byte_at(src_ptr, start)
    \\  if (len == 5) {
    \\    if (c0 == 98) {
    \\      if (byte_at(src_ptr, start + 1) == 101 and byte_at(src_ptr, start + 2) == 110 and byte_at(src_ptr, start + 3) == 99 and byte_at(src_ptr, start + 4) == 104) { return 10 }
    \\    } else if (c0 == 115 and byte_at(src_ptr, start + 1) == 116 and byte_at(src_ptr, start + 2) == 121 and byte_at(src_ptr, start + 3) == 108 and byte_at(src_ptr, start + 4) == 101) {
    \\      return 4
    \\    } else if (c0 == 116 and byte_at(src_ptr, start + 1) == 104 and byte_at(src_ptr, start + 2) == 101 and byte_at(src_ptr, start + 3) == 109 and byte_at(src_ptr, start + 4) == 101) {
    \\      return 5
    \\    } else if (c0 == 114 and byte_at(src_ptr, start + 1) == 111 and byte_at(src_ptr, start + 2) == 117 and byte_at(src_ptr, start + 3) == 116 and byte_at(src_ptr, start + 4) == 101) {
    \\      return 7
    \\    } else if (c0 == 104 and byte_at(src_ptr, start + 1) == 105 and byte_at(src_ptr, start + 2) == 116 and byte_at(src_ptr, start + 3) == 99 and byte_at(src_ptr, start + 4) == 104) {
    \\      return 10
    \\    } else if (c0 == 113 and byte_at(src_ptr, start + 1) == 117 and byte_at(src_ptr, start + 2) == 101 and byte_at(src_ptr, start + 3) == 114 and byte_at(src_ptr, start + 4) == 121) {
    \\      return 10
    \\    }
    \\    return 0
    \\  } else if (len == 6) {
    \\    if (c0 == 97 and byte_at(src_ptr, start + 1) == 99 and byte_at(src_ptr, start + 2) == 116 and byte_at(src_ptr, start + 3) == 105 and byte_at(src_ptr, start + 4) == 111 and byte_at(src_ptr, start + 5) == 110) {
    \\      return 3
    \\    } else if (c0 == 98 and byte_at(src_ptr, start + 1) == 117 and byte_at(src_ptr, start + 2) == 100 and byte_at(src_ptr, start + 3) == 103 and byte_at(src_ptr, start + 4) == 101 and byte_at(src_ptr, start + 5) == 116) {
    \\      return 10
    \\    } else if (c0 == 115 and byte_at(src_ptr, start + 1) == 116 and byte_at(src_ptr, start + 2) == 114 and byte_at(src_ptr, start + 3) == 101 and byte_at(src_ptr, start + 4) == 97 and byte_at(src_ptr, start + 5) == 109) {
    \\      return 10
    \\    }
    \\    return 0
    \\  } else if (len == 4) {
    \\    if (c0 == 104 and byte_at(src_ptr, start + 1) == 117 and byte_at(src_ptr, start + 2) == 108 and byte_at(src_ptr, start + 3) == 108) { return 1 }
    \\    if (c0 == 118 and byte_at(src_ptr, start + 1) == 105 and byte_at(src_ptr, start + 2) == 101 and byte_at(src_ptr, start + 3) == 119) { return 2 }
    \\    if (c0 == 116 and byte_at(src_ptr, start + 1) == 101 and byte_at(src_ptr, start + 2) == 115 and byte_at(src_ptr, start + 3) == 116) { return 10 }
    \\    if (c0 == 102 and byte_at(src_ptr, start + 1) == 117 and byte_at(src_ptr, start + 2) == 122 and byte_at(src_ptr, start + 3) == 122) { return 10 }
    \\    if (c0 == 101 and byte_at(src_ptr, start + 1) == 110 and byte_at(src_ptr, start + 2) == 117 and byte_at(src_ptr, start + 3) == 109) { return 10 }
    \\    if (c0 == 115 and byte_at(src_ptr, start + 1) == 112 and byte_at(src_ptr, start + 2) == 101 and byte_at(src_ptr, start + 3) == 99) { return 10 }
    \\    if (c0 == 119 and byte_at(src_ptr, start + 1) == 105 and byte_at(src_ptr, start + 2) == 114 and byte_at(src_ptr, start + 3) == 101) { return 10 }
    \\    return 0
    \\  } else if (len == 7) {
    \\    if (c0 == 109 and byte_at(src_ptr, start + 1) == 97 and byte_at(src_ptr, start + 2) == 99 and byte_at(src_ptr, start + 3) == 104 and byte_at(src_ptr, start + 4) == 105 and byte_at(src_ptr, start + 5) == 110 and byte_at(src_ptr, start + 6) == 101) {
    \\      return 6
    \\    }
    \\    return 0
    \\  } else if (len == 3) {
    \\    if (c0 == 117 and byte_at(src_ptr, start + 1) == 115 and byte_at(src_ptr, start + 2) == 101) { return 8 }
    \\    if (c0 == 112 and byte_at(src_ptr, start + 1) == 117 and byte_at(src_ptr, start + 2) == 98) { return 11 }
    \\    return 0
    \\  } else if (len == 2) {
    \\    if (c0 == 102 and byte_at(src_ptr, start + 1) == 110) { return 9 }
    \\    return 0
    \\  }
    \\  return 0
    \\}
    \\
    \\fn parse_decl_stats(src_ptr: i64, kinds_ptr: i64, starts_ptr: i64, lens_ptr: i64, tok_count: i64) -> i64 {
    \\  let mut idx: i64 = 0
    \\  let mut k: i64 = 0
    \\  let mut kw: i64 = 0
    \\  let mut depth: i64 = 0
    \\  let mut scan: i64 = 0
    \\  let mut unbalanced: i64 = 0
    \\  let mut p_end: i64 = 0
    \\  let mut c_start: i64 = 0
    \\  let mut c_slab: i64 = 0
    \\  let mut c_view: i64 = 0
    \\  let mut c_action: i64 = 0
    \\  let mut c_style: i64 = 0
    \\  let mut c_theme: i64 = 0
    \\  let mut c_machine: i64 = 0
    \\  let mut c_route: i64 = 0
    \\  let mut c_use: i64 = 0
    \\  let mut c_fn: i64 = 0
    \\  let mut c_other: i64 = 0
    \\
    \\  while (idx < tok_count) {
    \\    k = i64_at(kinds_ptr, idx)
    \\    if (k == 4) {
    \\      idx += 1
    \\    } else if (k == 1) {
    \\      kw = classify_decl_kw(src_ptr, i64_at(starts_ptr, idx), i64_at(lens_ptr, idx))
    \\      if (kw == 11) {
    \\        idx += 1
    \\      } else if (kw == 8) {
    \\        c_use += 1
    \\        idx += 1
    \\        scan = 1
    \\        while (scan == 1 and idx < tok_count) {
    \\          p_end = i64_at(starts_ptr, idx - 1) + i64_at(lens_ptr, idx - 1)
    \\          c_start = i64_at(starts_ptr, idx)
    \\          while (p_end < c_start and scan == 1) {
    \\            if (byte_at(src_ptr, p_end) == 10) {
    \\              scan = 0
    \\            }
    \\            p_end += 1
    \\          }
    \\          if (scan == 1) {
    \\            idx += 1
    \\          }
    \\        }
    \\      } else if (kw >= 1 and kw <= 10) {
    \\        if (kw == 1) { c_slab += 1 }
    \\        else if (kw == 2) { c_view += 1 }
    \\        else if (kw == 3) { c_action += 1 }
    \\        else if (kw == 4) { c_style += 1 }
    \\        else if (kw == 5) { c_theme += 1 }
    \\        else if (kw == 6) { c_machine += 1 }
    \\        else if (kw == 7) { c_route += 1 }
    \\        else if (kw == 9) { c_fn += 1 }
    \\        else { c_other += 1 }
    \\
    \\        idx += 1
    \\        scan = 1
    \\        while (scan == 1 and idx < tok_count) {
    \\          k = i64_at(kinds_ptr, idx)
    \\          if (k == 7) {
    \\            depth = 1
    \\            idx += 1
    \\            while (idx < tok_count and depth > 0) {
    \\              k = i64_at(kinds_ptr, idx)
    \\              if (k == 7) { depth += 1 }
    \\              else if (k == 8) { depth -= 1 }
    \\              idx += 1
    \\            }
    \\            if (depth != 0) { unbalanced = 1 }
    \\            scan = 0
    \\          } else if (k == 8) {
    \\            unbalanced = 1
    \\            idx += 1
    \\            scan = 0
    \\          } else {
    \\            idx += 1
    \\          }
    \\        }
    \\        if (scan == 1) { unbalanced = 1 }
    \\      } else {
    \\        idx += 1
    \\      }
    \\    } else if (k == 7) {
    \\      depth = 1
    \\      idx += 1
    \\      while (idx < tok_count and depth > 0) {
    \\        k = i64_at(kinds_ptr, idx)
    \\        if (k == 7) { depth += 1 }
    \\        else if (k == 8) { depth -= 1 }
    \\        idx += 1
    \\      }
    \\      if (depth != 0) { unbalanced = 1 }
    \\    } else if (k == 8) {
    \\      unbalanced = 1
    \\      idx += 1
    \\    } else {
    \\      idx += 1
    \\    }
    \\  }
    \\
    \\  let mut packed: i64 = c_slab & 31
    \\  packed = packed | ((c_view & 31) << 5)
    \\  packed = packed | ((c_action & 31) << 10)
    \\  packed = packed | ((c_style & 63) << 15)
    \\  packed = packed | ((c_theme & 15) << 21)
    \\  packed = packed | ((c_machine & 15) << 25)
    \\  packed = packed | ((c_route & 15) << 29)
    \\  packed = packed | ((c_use & 15) << 33)
    \\  packed = packed | ((c_fn & 15) << 37)
    \\  packed = packed | ((c_other & 31) << 41)
    \\  packed = packed | ((1 - unbalanced) << 46)
    \\  packed = packed | ((tok_count & 65535) << 47)
    \\  return packed
    \\}
    \\
    \\fn parse_slab_file(src_ptr: i64, src_len: i64, slab_ptr: i64) -> i64 {
    \\  let stride: i64 = (src_len + 16) << 3
    \\  let kinds_ptr: i64 = slab_ptr
    \\  let starts_ptr: i64 = slab_ptr + stride
    \\  let lens_ptr: i64 = starts_ptr + stride
    \\  let tok_count: i64 = lex_into_soa(src_ptr, src_len, kinds_ptr, starts_ptr, lens_ptr)
    \\  return parse_decl_stats(src_ptr, kinds_ptr, starts_ptr, lens_ptr, tok_count)
    \\}
;
