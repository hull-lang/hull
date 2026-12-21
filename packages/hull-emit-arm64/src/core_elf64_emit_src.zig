//! Pure Layer 1 Slab Core ARM64-to-Linux-x86-64 ELF64 Cross-Compiler (`slab-arm64-elf64`).
//! Lexes/parses Slab Core, maps locals 0..4 to `rbx,r12..r15` and 5..15 to `[rbp - off]`,
//! emits x86-64 machine code + Linux `SYS_write`(1)/`SYS_exit`(60) epilogue in a static ELF64.

const enc_src = @import("core_elf64_enc_src.zig");

/// 256 KiB slab (`slab_ptr` in `X2`): 0..16383 child ELF64; 16400..16655 state `st[0..13]`;
/// 16656..16911 vars[16]; 16912..17423 ret_fixups[64]; 32768..131071 SoA tokens[4096].
pub const COMPILER_FRONTEND_SOURCE =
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
    \\
    \\  while (i < src_len) {
    \\    c = byte_at(src_ptr, i)
    \\    ts = i
    \\    tk = 0
    \\    if (c == 32 or c == 10 or c == 9 or c == 13) {
    \\      i += 1
    \\    } else if (c == 47 and i + 1 < src_len and byte_at(src_ptr, i + 1) == 47) {
    \\      i += 2
    \\      while (i < src_len and byte_at(src_ptr, i) != 10) { i += 1 }
    \\    } else if ((c >= 97 and c <= 122) or (c >= 65 and c <= 90) or c == 95) {
    \\      i += 1
    \\      scan = 1
    \\      while (scan == 1 and i < src_len) {
    \\        sc = byte_at(src_ptr, i)
    \\        if ((sc >= 97 and sc <= 122) or sc == 95 or (sc >= 65 and sc <= 90) or (sc >= 48 and sc <= 57)) {
    \\          i += 1
    \\        } else { scan = 0 }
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
    \\fn peek(st: i64) -> i64 { return tok_kind(st, i64_at(st, 7)) }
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
    \\    if (str_eq(src_ptr, i64_at(vs, i), i64_at(vl, i), start, len) == 1) { return i }
    \\    i += 1
    \\  }
    \\  let mut idx: i64 = vc
    \\  if (idx > 15) { idx = 15 }
    \\  i64_set(vs, idx, start)
    \\  i64_set(vl, idx, len)
    \\  if (vc < 16) { i64_set(st, 9, vc + 1) }
    \\  return idx
    \\}
    \\
    \\fn cmp_op_to_cond(k: i64) -> i64 {
    \\  if (k == 24) { return 4 }
    \\  if (k == 25) { return 5 }
    \\  if (k == 26) { return 12 }
    \\  if (k == 27) { return 14 }
    \\  if (k == 28) { return 15 }
    \\  if (k == 29) { return 13 }
    \\  return -1
    \\}
    \\
    \\// --- Recursive-Descent x86-64 Expression Codegen ---
    \\
    \\fn emit_primary(st: i64, d: i64) -> i64 {
    \\  let rd: i64 = scratch_reg(d)
    \\  let pos: i64 = i64_at(st, 7)
    \\  let k: i64 = tok_kind(st, pos)
    \\  if (k == 2) {
    \\    let val: i64 = parse_uint(i64_at(st, 0), i64_at(i64_at(st, 4), pos), i64_at(i64_at(st, 5), pos))
    \\    i64_set(st, 7, pos + 1)
    \\    return emit_mov_imm(st, rd, val)
    \\  }
    \\  if (k == 1) {
    \\    let vidx: i64 = get_or_add_var(st, i64_at(i64_at(st, 4), pos), i64_at(i64_at(st, 5), pos))
    \\    i64_set(st, 7, pos + 1)
    \\    return emit_load_var(st, rd, vidx)
    \\  }
    \\  if (k == 9) {
    \\    i64_set(st, 7, pos + 1)
    \\    emit_expr(st, d)
    \\    if (peek(st) == 10) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    return i64_at(st, 8)
    \\  }
    \\  i64_set(st, 7, pos + 1)
    \\  return emit_mov_imm(st, rd, 0)
    \\}
    \\
    \\fn emit_unary(st: i64, d: i64) -> i64 {
    \\  if (peek(st) == 22) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_unary(st, d)
    \\    return emit_unary64(st, 247, 3, scratch_reg(d))
    \\  }
    \\  return emit_primary(st, d)
    \\}
    \\
    \\fn emit_mul(st: i64, d: i64) -> i64 {
    \\  emit_unary(st, d)
    \\  let rd: i64 = scratch_reg(d)
    \\  let rr: i64 = scratch_reg(d + 1)
    \\  let mut opk: i64 = peek(st)
    \\  while (opk == 23 or opk == 33) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_unary(st, d + 1)
    \\    if (opk == 23) { emit_imul_rr(st, rd, rr) } else {
    \\      emit_alu_rr(st, 137, 0, rd)
    \\      emit_cqo(st)
    \\      emit_unary64(st, 247, 7, rr)
    \\      emit_alu_rr(st, 137, rd, 0)
    \\    }
    \\    opk = peek(st)
    \\  }
    \\  return i64_at(st, 8)
    \\}
    \\fn emit_add(st: i64, d: i64) -> i64 {
    \\  emit_mul(st, d)
    \\  let rd: i64 = scratch_reg(d)
    \\  let rr: i64 = scratch_reg(d + 1)
    \\  let mut opk: i64 = peek(st)
    \\  while (opk == 21 or opk == 22) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_mul(st, d + 1)
    \\    if (opk == 21) { emit_alu_rr(st, 1, rd, rr) } else { emit_alu_rr(st, 41, rd, rr) }
    \\    opk = peek(st)
    \\  }
    \\  return i64_at(st, 8)
    \\}
    \\
    \\fn emit_expr(st: i64, d: i64) -> i64 {
    \\  emit_add(st, d)
    \\  let cond: i64 = cmp_op_to_cond(peek(st))
    \\  if (cond >= 0) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_add(st, d + 1)
    \\    let rd: i64 = scratch_reg(d)
    \\    emit_alu_rr(st, 57, rd, scratch_reg(d + 1))
    \\    emit_setcc_zext(st, cond, rd)
    \\  }
    \\  return i64_at(st, 8)
    \\}
    \\
    \\fn is_outer_cond_paren(st: i64) -> i64 {
    \\  let pos: i64 = i64_at(st, 7)
    \\  if (tok_kind(st, pos) != 9) { return 0 }
    \\  let tc: i64 = i64_at(st, 6)
    \\  let mut i: i64 = pos + 1
    \\  let mut depth: i64 = 1
    \\  let mut k: i64 = 0
    \\  while (i < tc and depth > 0) {
    \\    k = tok_kind(st, i)
    \\    if (k == 9) { depth += 1 }
    \\    else if (k == 10) { depth -= 1 }
    \\    i += 1
    \\  }
    \\  if (depth == 0 and tok_kind(st, i) == 7) { return 1 }
    \\  return 0
    \\}
    \\
    \\fn emit_cond_branch_false(st: i64) -> i64 {
    \\  let wrap: i64 = is_outer_cond_paren(st)
    \\  if (wrap == 1) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  emit_add(st, 0)
    \\  let cond: i64 = cmp_op_to_cond(peek(st))
    \\  if (cond >= 0) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_add(st, 1)
    \\    if (wrap == 1 and peek(st) == 10) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    emit_alu_rr(st, 57, 8, 9)
    \\    return emit_jcc_rel32(st, cond ^ 1, 0)
    \\  }
    \\  if (wrap == 1 and peek(st) == 10) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  emit_alu_imm32(st, 129, 7, 8, 0)
    \\  return emit_jcc_rel32(st, 4, 0)
    \\}
    \\
    \\// --- Statements, Control-Flow Backpatching & Top-Level Entry ---
    \\
    \\fn emit_assign_var(st: i64, vidx: i64, opk: i64) -> i64 {
    \\  let vr: i64 = var_reg(vidx)
    \\  if (opk == 20) { return emit_store_var(st, vidx, 8) }
    \\  if (vr >= 0) {
    \\    if (opk == 31) { return emit_alu_rr(st, 1, vr, 8) }
    \\    if (opk == 32) { return emit_alu_rr(st, 41, vr, 8) }
    \\    return i64_at(st, 8)
    \\  }
    \\  emit_load_var(st, 9, vidx)
    \\  if (opk == 31) { emit_alu_rr(st, 1, 9, 8) }
    \\  else if (opk == 32) { emit_alu_rr(st, 41, 9, 8) }
    \\  return emit_store_var(st, vidx, 9)
    \\}
    \\
    \\fn parse_stmt(st: i64) -> i64 {
    \\  let kw: i64 = peek_kw(st)
    \\  if (kw == 2 or kw == 3) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    if (kw == 2 and peek_kw(st) == 3) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    let p: i64 = i64_at(st, 7)
    \\    let vidx: i64 = get_or_add_var(st, i64_at(i64_at(st, 4), p), i64_at(i64_at(st, 5), p))
    \\    i64_set(st, 7, p + 1)
    \\    if (peek(st) == 13) { i64_set(st, 7, i64_at(st, 7) + 2) }
    \\    if (peek(st) == 20) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    emit_expr(st, 0)
    \\    return emit_store_var(st, vidx, 8)
    \\  }
    \\  if (kw == 4) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    let loop_head: i64 = i64_at(st, 8)
    \\    let cfix: i64 = emit_cond_branch_false(st)
    \\    parse_block(st)
    \\    let back_cp: i64 = emit_jmp_rel32(st, 0)
    \\    patch_jmp(st, back_cp, loop_head)
    \\    return patch_jcc(st, cfix, i64_at(st, 8))
    \\  }
    \\  if (kw == 5) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    let cfix: i64 = emit_cond_branch_false(st)
    \\    parse_block(st)
    \\    if (peek_kw(st) == 6) {
    \\      let jmp_end: i64 = emit_jmp_rel32(st, 0)
    \\      patch_jcc(st, cfix, i64_at(st, 8))
    \\      i64_set(st, 7, i64_at(st, 7) + 1)
    \\      if (peek_kw(st) == 5) { parse_stmt(st) } else { parse_block(st) }
    \\      return patch_jmp(st, jmp_end, i64_at(st, 8))
    \\    }
    \\    return patch_jcc(st, cfix, i64_at(st, 8))
    \\  }
    \\  if (kw == 7) {
    \\    i64_set(st, 7, i64_at(st, 7) + 1)
    \\    emit_expr(st, 0)
    \\    emit_alu_rr(st, 137, 0, 8)
    \\    let rcp: i64 = emit_jmp_rel32(st, 0)
    \\    let rc: i64 = i64_at(st, 13)
    \\    if (rc < 64) {
    \\      i64_set(i64_at(st, 12), rc, rcp)
    \\      i64_set(st, 13, rc + 1)
    \\    }
    \\    return rcp
    \\  }
    \\  if (peek(st) == 1) {
    \\    let p: i64 = i64_at(st, 7)
    \\    let vidx: i64 = get_or_add_var(st, i64_at(i64_at(st, 4), p), i64_at(i64_at(st, 5), p))
    \\    let opk: i64 = tok_kind(st, p + 1)
    \\    i64_set(st, 7, p + 2)
    \\    emit_expr(st, 0)
    \\    return emit_assign_var(st, vidx, opk)
    \\  }
    \\  i64_set(st, 7, i64_at(st, 7) + 1)
    \\  return i64_at(st, 8)
    \\}
    \\
    \\fn parse_block(st: i64) -> i64 {
    \\  if (peek(st) == 7) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  let tc: i64 = i64_at(st, 6)
    \\  while (i64_at(st, 7) < tc and peek(st) != 8) {
    \\    if (peek(st) == 14) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    else { parse_stmt(st) }
    \\  }
    \\  if (peek(st) == 8) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  return i64_at(st, 8)
    \\}
    \\
    \\fn compile_slab_to_elf64(src_ptr: i64, src_len: i64, slab_ptr: i64) -> i64 {
    \\  let mut zi: i64 = 0
    \\  while (zi < 16) {
    \\    i64_set(slab_ptr, zi, 0)
    \\    zi += 1
    \\  }
    \\  let st: i64 = slab_ptr + 16400
    \\  i64_set(st, 0, src_ptr)
    \\  i64_set(st, 1, src_len)
    \\  i64_set(st, 2, slab_ptr)
    \\  i64_set(st, 3, slab_ptr + 32768)
    \\  i64_set(st, 4, slab_ptr + 65536)
    \\  i64_set(st, 5, slab_ptr + 98304)
    \\  i64_set(st, 6, 0)
    \\  i64_set(st, 7, 0)
    \\  i64_set(st, 8, 0)
    \\  i64_set(st, 9, 0)
    \\  i64_set(st, 10, slab_ptr + 16656)
    \\  i64_set(st, 11, slab_ptr + 16784)
    \\  i64_set(st, 12, slab_ptr + 16912)
    \\  i64_set(st, 13, 0)
    \\
    \\  lex_core(st)
    \\  if (peek_kw(st) == 8) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  if (peek_kw(st) == 1) { i64_set(st, 7, i64_at(st, 7) + 2) }
    \\  if (peek(st) == 9) {
    \\    let tc: i64 = i64_at(st, 6)
    \\    while (i64_at(st, 7) < tc and peek(st) != 10) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\    if (peek(st) == 10) { i64_set(st, 7, i64_at(st, 7) + 1) }
    \\  }
    \\  if (peek(st) == 30) { i64_set(st, 7, i64_at(st, 7) + 2) }
    \\
    \\  // Frame prologue: mov rbp, rsp; sub rsp, 128
    \\  emit_alu_rr(st, 137, 5, 4)
    \\  emit_alu_imm32(st, 129, 5, 4, 128)
    \\
    \\  parse_block(st)
    \\  emit_mov_imm(st, 0, 0)
    \\
    \\  let epi_cp: i64 = i64_at(st, 8)
    \\  let rc: i64 = i64_at(st, 13)
    \\  let rptr: i64 = i64_at(st, 12)
    \\  let mut ri: i64 = 0
    \\  while (ri < rc) {
    \\    patch_jmp(st, i64_at(rptr, ri), epi_cp)
    \\    ri += 1
    \\  }
    \\
    \\  emit_x64_epilogue(st)
    \\  return emit_elf64_file(slab_ptr, i64_at(st, 8))
    \\}
    \\
;

pub const SLAB_ELF64_CORE_SOURCE = enc_src.ENCODER_AND_ELF64_SOURCE ++ "\n" ++ COMPILER_FRONTEND_SOURCE;
